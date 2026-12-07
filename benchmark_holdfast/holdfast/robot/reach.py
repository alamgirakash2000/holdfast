"""Reach model of the robot (UR30-class arm on a tracked base) in one hold.

The question this module answers: with the base standing at (bx, by) and
facing +x, can the suction plate hold a bag at a given pose and stay under the
ceiling, off the floor, clear of the walls and the deck, and inside the joint
torque limits with the bag weight?

Two grips are checked:

- "side": the plate on the door-facing face of the bag (plate normal +x). The
  TCP sits at the center of that face, so the bag center is ex / 2 deeper.
- "top": the plate on the top face (plate normal -z). The TCP sits at the
  center of the top face.

A direct check runs damped least-squares IK from a few seeds, one per arm
configuration branch, then RobotController.pose_ok (3 cm ceiling margin) and a
static torque check. Doing this for every candidate slot of a load is far too
slow, so a table is precomputed over TCP poses relative to the base:

    dx = TCP x - base x,  dy = TCP y - base y,  z = TCP height,

for a few base y positions in the hold, both grips, four mass classes and eight
lever classes. The lever is the distance from the plate to the bag center of
mass along the plate normal (ex / 2 for the side grip). The torque part is
cheap: for each IK solution the arm torque and the payload Jacobian terms are
kept, so the torque for any mass and lever is a linear formula.

The tabulated ratio holds the worst bag CoM inside a box of COM_SLACK along
the plate normal and COM_LAT across it. The lookup also applies the payload
envelope of the UR30 chart and the foam plate grip rule (holdfast.robot.payload).
The final pose after the push is looked up without the bag weight, because
the executor hands the weight to the support before the push.

The tables are stored as .npz files in benchmark_holdfast/assets/reach_tables,
keyed by hold, robot and gripper. To build them:

    python -m holdfast.robot.reach --holds all [--gripper plate] [--procs N] [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np

from holdfast.bags.build import default_spec
from holdfast.hold import add_hold
from holdfast.hold.specs import HOLDS
from holdfast.paths import REACH_TABLES
from holdfast.robot import RobotController, add_robot
from holdfast.robot import payload as PL
from holdfast.robot.control import tool_down_mat, tool_facing_mat
from holdfast.robot.specs import ARMS, BaseSpec

CACHE_DIR = REACH_TABLES
VERSION = 4  # table version, part of the table key

STEP = 0.05
DX = np.round(np.arange(0.45, 1.60 + 1e-9, STEP), 4)
MASS_BOUNDS = np.array([8.0, 16.0, 23.0, 32.0])
LEVER_BOUNDS = np.array([0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.70])
TORQUE_FRAC = 0.90  # static torque must stay under 90 % of each joint limit
CEILING_MARGIN = 0.03  # same 3 cm rule as the robot module
COM_SLACK = 0.04  # the bag CoM may sit this far off along the plate normal (8 % of a side)
COM_LAT = 0.064  # and this far off across it, in any direction (8 % of a 0.80 m side)
FACES = ("side", "top")
WORLD_X = 2.0  # base x in the reach world, far from both end walls
GRAV = 9.81
IK_ITERS = 120
SHOULDER_Z = BaseSpec().height + ARMS["ur30"].d[0]
MAX_TCP_DIST = 1.75  # from the shoulder, beyond this IK cannot reach

SIDE_MAT = tool_facing_mat([1.0, 0.0, 0.0], up=[0.0, 0.0, 1.0])
TOP_MAT = tool_down_mat(0.0)
FACE_MAT = {"side": SIDE_MAT, "top": TOP_MAT}
FACE_NORMAL = {"side": np.array([1.0, 0.0, 0.0]), "top": np.array([0.0, 0.0, -1.0])}


def wrap(a):
    """Angles wrapped to [-pi, pi) [rad]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------------------
# reach world
# ---------------------------------------------------------------------------
class ReachWorld:
    """Hold collision geometry plus the robot, no bags. Used for IK checks."""

    def __init__(self, hold_name: str, arm: str = "ur30"):
        """Build the hold (without visual detail) and the robot with its base at (WORLD_X, 0, 0)."""
        self.hold_name = hold_name
        self.hold = HOLDS[hold_name]
        spec = default_spec(f"reach_{hold_name}")
        add_hold(spec, self.hold, visual_detail=False, set_visual=False, n_lights=1)
        add_robot(spec, prefix="robot", base_pose=(WORLD_X, 0.0, 0.0), arm=arm)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.rc = RobotController(self.model, self.data, "robot")
        self.ceiling = float(self.hold.height)
        self.base_y = 0.0

    def set_base_y(self, by: float):
        """Put the base at y = by [m] (x = WORLD_X, facing +x) with the arm in the stow pose."""
        self.base_y = float(by)
        self.rc.reset(q_arm=self.rc.Q_STOW, base_pose=(WORLD_X, self.base_y, 0.0))


def solve_pose(
    rc: RobotController, pos, mat, ceiling: float, seeds, early_stop: int = 3, return_clearance: bool = False
):
    """All distinct valid IK solutions for a TCP pose, from the given seeds.

    A solution is valid if it passes RobotController.pose_ok with
    CEILING_MARGIN, and distinct if it differs from every earlier converged
    solution by at least 0.05 rad in some joint. The search stops early when
    `early_stop` seeds end more than 5 cm from the target before any seed
    converges. Returns the solutions, and also their ceiling clearances [m]
    when return_clearance is True.
    """
    pos = np.asarray(pos, float)
    seen, sols, clrs = [], [], []
    far = 0
    for s in seeds:
        q, err = rc._ik_solve(pos, mat, np.asarray(s, float), IK_ITERS, 2e-4, 2e-3, 0.03)
        if err[0] > 1e-3 or err[1] > 1e-2:
            if err[0] > 0.05:
                far += 1
                if far >= early_stop and not seen:
                    break
            continue
        qw = wrap(q)
        if any(np.max(np.abs(wrap(qw - s2))) < 0.05 for s2 in seen):
            continue
        seen.append(qw)
        ok, clr = rc.pose_ok(q, ceiling, CEILING_MARGIN)
        if ok:
            sols.append(q.copy())
            clrs.append(clr)
    if return_clearance:
        return sols, clrs
    return sols


def torque_terms(rc: RobotController, q, normal):
    """Static torque of the arm alone [N m], and the payload terms A and B.

    For a payload of mass m [kg] with its CoM a distance l [m] out along the
    plate normal, the holding torque is tau0 + m * (A + l * B).
    """
    m = rc.model
    tau0 = rc.static_torque(q)
    sd = rc._scratch  # static_torque left kinematics and comPos at q in here
    jacp = np.zeros((3, m.nv))
    jacr = np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, sd, jacp, jacr, rc.tcp_site)
    jp = jacp[:, rc.arm_dadr]
    jr = jacr[:, rc.arm_dadr]
    zhat = np.array([0.0, 0.0, 1.0])
    A = GRAV * jp.T @ zhat
    B = GRAV * jr.T @ np.cross(normal, zhat)
    return tau0, A, B


def torque_terms_v2(rc: RobotController, q, normal):
    """torque_terms plus the lateral CoM term Lat.

    A CoM that sits up to COM_SLACK off along the plate normal and up to
    COM_LAT off across it, in any direction, adds at most
    m * (COM_SLACK |B| + COM_LAT Lat) to each joint. Returns (tau0, A, B, Lat).
    """
    tau0, A, B = torque_terms(rc, q, normal)
    m = rc.model
    jacr = np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, rc._scratch, None, jacr, rc.tcp_site)
    jr = jacr[:, rc.arm_dadr]
    zhat = np.array([0.0, 0.0, 1.0])
    n = np.asarray(normal, float)
    lat = np.zeros(6)
    for e in np.eye(3):
        if abs(e @ n) < 0.5:  # the two axes across the plate normal
            lat += np.abs(GRAV * jr.T @ np.cross(e, zhat))
    return tau0, A, B, lat


def ratio_grid_v2(rc, terms, masses=MASS_BOUNDS, levers=LEVER_BOUNDS):
    """Best (lowest) peak torque ratio over the solutions, per mass and lever.

    The ratio is the largest |joint torque| over its limit, for the worst CoM
    inside the COM_SLACK and COM_LAT box. terms come from torque_terms_v2, one
    entry per IK solution. Returns an array of shape (masses, levers).
    """
    lim = rc.torque_limit
    best = np.full((len(masses), len(levers)), np.inf)
    for tau0, A, B, lat in terms:
        tau = tau0[None, None, :] + masses[:, None, None] * (
            A[None, None, :] + levers[None, :, None] * B[None, None, :]
        )
        margin = masses[:, None, None] * (COM_SLACK * np.abs(B) + COM_LAT * lat)[None, None, :]
        r = np.max((np.abs(tau) + margin) / lim, axis=-1)
        best = np.minimum(best, r)
    return best


def branch_key(q, p):
    """Configuration branch of a joint vector: shoulder side, elbow sign, wrist 2 sign.

    p is the bearing of the target [rad]. The shoulder side is 0 when the
    shoulder pan points within 90 degrees of the bearing.
    """
    return (int(abs(float(wrap(q[0] - p))) > math.pi / 2), int(np.sign(q[2])), int(np.sign(float(wrap(q[4])))))


# Under every hold ceiling the arm cannot change its shoulder family: that
# needs the upper arm to pass vertical, which puts the elbow at about 1.17 m
# plus its housing. The robot works in the family of its ready pose, with the
# shoulder turned toward the target (branch_key(...)[0] == 0).
WORK_FAMILY = 0


def in_family(q, dx, dy, family=WORK_FAMILY):
    """True if q is in the shoulder family `family` for a target at (dx, dy) [m] from the base."""
    return branch_key(q, math.atan2(dy, dx))[0] == family


def branch_seeds(rel_seeds, dx, dy, prev=None):
    """Absolute seeds for a target at (dx, dy) [m] from the base.

    rel_seeds are branch seeds with the pan angle relative to the target
    bearing. prev holds solutions of the neighbor cell. They go first, and
    the branch seeds of the branches they already cover are dropped.
    """
    p = math.atan2(dy, dx)
    out = []
    covered = set()
    for q in prev or []:
        out.append(np.asarray(q, float))
        covered.add(branch_key(q, p))
    for r in rel_seeds:
        s = np.array(r, float)
        s[0] = p + r[0]
        if branch_key(s, p) in covered:
            continue
        out.append(s)
    return out


def discover_seeds(world: ReachWorld, face: str, n_targets: int = 18, rng_seed: int = 0):
    """Find one seed per arm configuration branch for this grip.

    IK runs from a dense grid of 540 joint seeds on n_targets random targets.
    The valid solutions are grouped by branch (shoulder side, elbow sign,
    wrist 2 sign), and one medoid per branch is kept, stored relative to the
    target bearing. Returns the seeds and the number of solutions per branch.
    """
    rc = world.rc
    mat = FACE_MAT[face]
    H = world.ceiling
    rng = np.random.default_rng(rng_seed)
    lifts = [-1.6, -1.2, -0.8, -0.4, 0.0, 0.4]
    elbows = [-2.4, -1.6, -0.8, 0.8, 1.6, 2.4]
    w1s = [-2.4, -1.2, 0.0, 1.2, 2.4]
    w2s = [-1.5708, 0.0, 1.5708]
    grid = [np.array([0.0, a, b, c, e, 0.0]) for a in lifts for b in elbows for c in w1s for e in w2s]
    groups = {}
    world.set_base_y(0.0)
    for _ in range(n_targets):
        dx = rng.uniform(0.7, 1.3)
        dy = rng.uniform(-0.5, 0.5)
        if face == "side":
            z = rng.uniform(0.25, H - 0.2)
        else:
            z = rng.uniform(0.25, max(0.3, H - 0.4))
        pos = np.array([WORLD_X + dx, dy, z])
        p = math.atan2(dy, dx)
        seeds = []
        for g in grid:
            s = g.copy()
            s[0] = p
            seeds.append(s)
        for q in solve_pose(rc, pos, mat, H, seeds, early_stop=10**6):
            rel = wrap(q)
            rel[0] = wrap(q[0] - p)
            key = branch_key(q, p)
            groups.setdefault(key, []).append(rel)
    seeds = []
    for key in sorted(groups):
        arr = np.array(groups[key])
        mean = arr.mean(axis=0)
        k = int(np.argmin(np.abs(wrap(arr - mean)).sum(axis=1)))
        seeds.append(arr[k])
    return seeds, {str(k): len(v) for k, v in groups.items()}


# ---------------------------------------------------------------------------
# table
# ---------------------------------------------------------------------------
def robot_key(arm: str = "ur30") -> str:
    """Hash of everything that shapes a table: arm, base, active gripper and grid."""
    key = {
        "arm": asdict(ARMS[arm]),
        "base": asdict(BaseSpec()),
        "grip": asdict(PL.gripper_spec()),
        "v": VERSION,
        "grid": [DX.tolist(), MASS_BOUNDS.tolist(), LEVER_BOUNDS.tolist(), TORQUE_FRAC, CEILING_MARGIN, STEP],
        "model": "v2",
        "com": [COM_SLACK, COM_LAT],
    }
    payload = json.dumps(key, sort_keys=True, default=str)
    return f"{arm}_{hashlib.sha1(payload.encode()).hexdigest()[:10]}"


def cache_path(hold_name: str, arm: str = "ur30") -> Path:
    """File of the table of one hold for the active gripper."""
    return CACHE_DIR / f"reach_{hold_name}_{robot_key(arm)}_{PL.gripper_name()}.npz"


def base_y_slices(hold_name: str):
    """Base y positions [m] of the table of a hold. The base must stand on the flat floor."""
    h = HOLDS[hold_name]
    ymax = h.floor_width / 2 - BaseSpec().width / 2 - 0.01
    ymax = math.floor(ymax / STEP) * STEP
    if ymax < 0.12:
        return np.array([0.0])
    return np.array([-ymax, 0.0, ymax])


def grid_axes(hold_name: str):
    """Table axes of a hold [m]: dx and dy of the TCP from the base, and the TCP height z."""
    h = HOLDS[hold_name]
    ymax = math.floor((float(h.half_width_at(h.height)) - 0.10) / STEP) * STEP
    ys = np.round(np.arange(-ymax, ymax + 1e-9, STEP), 4)
    zs = np.round(np.arange(0.10, h.height - 0.05 + 1e-9, STEP), 4)
    return DX.copy(), ys, zs


def _cell_inside(hold, face, by, dy, z):
    """Cheap filters: the TCP must sit where a bag can be, and within reach."""
    y = by + dy
    if face == "side":
        if abs(y) > float(hold.half_width_at(z)) - 0.10 or z > hold.height - 0.10:
            return False
    else:
        if abs(y) > float(hold.half_width_at(max(z - 0.20, 0.0))) - 0.10 or z < 0.20:
            return False
    return True


def build_face(hold_name: str, face: str, by: float, rel_seeds, arm: str = "ur30", log=None):
    """Table slice for one grip and one base y position by [m].

    Returns a dict with the torque ratio per mass, lever and cell (ratio),
    the cells with a valid IK solution (kin), one stored solution per cell
    (qbest), the best ceiling clearance per cell [m] (clr), the number of
    solved cells (n_eval) and the time taken [s] (seconds).
    """
    world = ReachWorld(hold_name, arm)
    world.set_base_y(by)
    rc = world.rc
    hold = world.hold
    H = world.ceiling
    dxs, ys, zs = grid_axes(hold_name)
    mat = FACE_MAT[face]
    nrm = FACE_NORMAL[face]
    nm, nl = len(MASS_BOUNDS), len(LEVER_BOUNDS)
    ratio = np.full((nm, nl, len(dxs), len(ys), len(zs)), np.inf, dtype=np.float32)
    kin = np.zeros((len(dxs), len(ys), len(zs)), dtype=bool)
    qbest = np.zeros((len(dxs), len(ys), len(zs), 6), dtype=np.float32)
    clr = np.full((len(dxs), len(ys), len(zs)), -1.0, dtype=np.float32)
    im23 = int(np.searchsorted(MASS_BOUNDS, 23.0))
    il30 = int(np.searchsorted(LEVER_BOUNDS, 0.30))
    t0 = time.time()
    n_eval = 0
    for iz, z in enumerate(zs):
        for iy, dy in enumerate(ys):
            prev = None
            for ix, dx in enumerate(dxs):
                if not _cell_inside(hold, face, by, dy, z):
                    continue
                if math.sqrt(dx * dx + dy * dy + (z - SHOULDER_Z) ** 2) > MAX_TCP_DIST:
                    continue
                pos = np.array([WORLD_X + dx, by + dy, z])
                seeds = branch_seeds(rel_seeds, dx, dy, prev)
                sols, clrs = solve_pose(rc, pos, mat, H, seeds, return_clearance=True)
                n_eval += 1
                prev = sols if sols else None
                if not sols:
                    continue
                kin[ix, iy, iz] = True
                terms = [torque_terms_v2(rc, q, nrm) for q in sols]
                r = ratio_grid_v2(rc, terms)
                ratio[:, :, ix, iy, iz] = r
                # Stored seed: the solution with the lowest ratio for a 23 kg bag at a 0.30 m lever.
                best_k, best_r = 0, np.inf
                for k, (tau0, A, B) in enumerate(t[:3] for t in terms):
                    tau = tau0 + MASS_BOUNDS[im23] * (A + LEVER_BOUNDS[il30] * B)
                    rr = float(np.max(np.abs(tau) / rc.torque_limit))
                    if rr < best_r:
                        best_k, best_r = k, rr
                qbest[ix, iy, iz] = sols[best_k]
                clr[ix, iy, iz] = max(clrs)
        if log is not None:
            log(f"{hold_name} {face} by={by:+.2f} z={z:.2f} done, {n_eval} cells, {time.time() - t0:.0f} s")
    return dict(ratio=ratio, kin=kin, qbest=qbest, clr=clr, n_eval=n_eval, seconds=time.time() - t0)


def _job(args):
    """Worker job: build one table slice with the given gripper and log the progress to a file in CACHE_DIR."""
    hold_name, face, by, rel_seeds, arm, gripper = args
    PL.set_gripper(gripper)
    logf = CACHE_DIR / f"build_{gripper}_{hold_name}_{face}_{by:+.2f}.log"

    def log(msg):
        """Append one line to the log file of the job."""
        with open(logf, "a") as f:
            f.write(msg + "\n")

    out = build_face(hold_name, face, by, rel_seeds, arm, log=log)
    return (hold_name, face, by), out


def build_tables(hold_names, arm: str = "ur30", procs: int = 2, force: bool = False):
    """Build and store the tables of several holds for the active gripper, with up to `procs` processes.

    Tables that already exist are kept unless force is True.
    """
    from multiprocessing import Pool

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    todo = [h for h in hold_names if force or not cache_path(h, arm).exists()]
    if not todo:
        return
    seeds = {}
    seed_stats = {}
    for h in todo:
        w = ReachWorld(h, arm)
        for face in FACES:
            s, st = discover_seeds(w, face)
            seeds[(h, face)] = s
            seed_stats[(h, face)] = st
    jobs = [
        (h, face, float(by), seeds[(h, face)], arm, PL.gripper_name())
        for h in todo
        for face in FACES
        for by in base_y_slices(h)
    ]
    # Big jobs first, so the processes finish at about the same time.
    jobs.sort(key=lambda j: -len(grid_axes(j[0])[1]) * len(grid_axes(j[0])[2]))
    t0 = time.time()
    if procs > 1:
        with Pool(procs) as pool:
            results = dict(pool.map(_job, jobs, chunksize=1))
    else:
        results = dict(_job(j) for j in jobs)
    for h in todo:
        dxs, ys, zs = grid_axes(h)
        bys = base_y_slices(h)
        nm, nl = len(MASS_BOUNDS), len(LEVER_BOUNDS)
        ratio = np.full((len(bys), 2, nm, nl, len(dxs), len(ys), len(zs)), np.inf, np.float32)
        kin = np.zeros((len(bys), 2, len(dxs), len(ys), len(zs)), bool)
        qbest = np.zeros((len(bys), 2, len(dxs), len(ys), len(zs), 6), np.float32)
        clr = np.full((len(bys), 2, len(dxs), len(ys), len(zs)), -1.0, np.float32)
        n_eval, secs = 0, 0.0
        for ib, by in enumerate(bys):
            for jf, face in enumerate(FACES):
                r = results[(h, face, float(by))]
                ratio[ib, jf] = r["ratio"]
                kin[ib, jf] = r["kin"]
                qbest[ib, jf] = r["qbest"]
                clr[ib, jf] = r["clr"]
                n_eval += r["n_eval"]
                secs += r["seconds"]
        meta = dict(
            hold=h,
            arm=arm,
            robot_key=robot_key(arm),
            version=VERSION,
            torque_frac=TORQUE_FRAC,
            ceiling_margin=CEILING_MARGIN,
            com_slack=COM_SLACK,
            n_eval=int(n_eval),
            cpu_seconds=float(secs),
            wall_seconds=float(time.time() - t0),
            seeds={f: [list(map(float, s)) for s in seeds[(h, f)]] for f in FACES},
            seed_branches={f: seed_stats[(h, f)] for f in FACES},
        )
        meta.update(model="v2", com_lat=COM_LAT)
        meta["gripper"] = PL.gripper_name()
        out = cache_path(h, arm)
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            ratio=ratio,
            kin=kin,
            qbest=qbest,
            clr=clr,
            dx=dxs,
            y=ys,
            z=zs,
            by=bys,
            mass_bounds=MASS_BOUNDS,
            lever_bounds=LEVER_BOUNDS,
            meta=json.dumps(meta),
        )
        tmp.replace(out)


# ---------------------------------------------------------------------------
# lookup
# ---------------------------------------------------------------------------
def payload_rules_table(face, dx, dy, mass, lever, plate_h=None, vacuum=None):
    """Payload rules on top of the joint torque table, vectorized.

    The rules are the payload envelope of the UR30 chart and the foam plate
    grip rule at the planning vacuum. face is 0 (side) or 1 (top), dx and dy
    the TCP offset from the base [m], mass in kg and lever in m. The bag CoM
    may sit COM_SLACK further out along the plate normal and COM_LAT off
    across it (the table CoM box). vacuum is the vacuum share of the bag
    (payload.plan_vacuum, the executor level of its material), or None for
    PL.PLAN_VACUUM. Returns a boolean array.
    """
    f = np.asarray(face)
    lv = np.asarray(lever, float)
    m = np.asarray(mass, float)
    out = np.ones(np.broadcast(f, m, lv, np.asarray(dx), np.asarray(dy)).shape, bool)
    reach_xy = np.hypot(np.asarray(dx, float), np.asarray(dy, float))
    side = PL.envelope_ok_table(0, m, lv, COM_SLACK, COM_LAT)
    top = PL.envelope_ok_table(1, m, lv, COM_SLACK, COM_LAT, reach_xy=reach_xy)
    out &= np.where(f == 0, side, top)
    if PL.GRIP_RULE:
        F = PL.gripper_spec().suction_force * (PL.PLAN_VACUUM if vacuum is None else np.asarray(vacuum, float))
        side = PL.grip_ok_table(0, m, lv + COM_SLACK, F, plate_h=plate_h)
        top = PL.grip_ok_table(1, m, lv + COM_SLACK, F, lat=COM_LAT)
        out &= np.where(f == 0, side, top)
    return out


class ReachTable:
    """Fast nearest-cell lookup of the stored reach table of one hold."""

    def __init__(self, hold_name: str, arm: str = "ur30", build: bool = False, path: Path | None = None):
        """Load the table of a hold from path, or from the default file of the active gripper.

        A missing table raises FileNotFoundError, or is built first (slow)
        when build is True.
        """
        if path is None:
            path = cache_path(hold_name, arm)
        path = Path(path)
        if not path.exists():
            if not build:
                raise FileNotFoundError(
                    f"no reach table at {path}: download the assets with scripts/download_assets.py "
                    f"or build it with python -m holdfast.robot.reach --holds {hold_name} "
                    f"(about 10 to 40 CPU minutes)"
                )
            build_tables([hold_name], arm, procs=1)
        self.path = path
        z = np.load(path, allow_pickle=False)
        self.hold_name = hold_name
        self.hold = HOLDS[hold_name]
        self.ratio = z["ratio"]
        self.kin = z["kin"]
        self.qbest = z["qbest"]
        self.clr = z["clr"]
        self.dx, self.y, self.z, self.by = z["dx"], z["y"], z["z"], z["by"]
        self.mass_bounds = z["mass_bounds"]
        self.lever_bounds = z["lever_bounds"]
        self.meta = json.loads(str(z["meta"]))
        self.gripper = self.meta.get("gripper", "plate")
        self.torque_frac = float(self.meta["torque_frac"])
        self.seeds = {f: [np.array(s) for s in self.meta["seeds"][f]] for f in FACES}
        # Feasibility with the torque rule, computed once.
        self.ok_table = self.ratio <= self.torque_frac

    @staticmethod
    def _idx(axis, v):
        """Nearest grid index of v on an axis, and whether v lies inside the axis."""
        i = np.rint((np.asarray(v, float) - axis[0]) / STEP).astype(int)
        inside = (i >= 0) & (i < len(axis))
        return np.clip(i, 0, len(axis) - 1), inside

    def mass_class(self, mass):
        """Mass class (first mass bound at or above the mass [kg]) and whether the mass is within the last bound."""
        m = np.asarray(mass, float)
        i = np.searchsorted(self.mass_bounds, m - 1e-9)
        return np.clip(i, 0, len(self.mass_bounds) - 1), i < len(self.mass_bounds)

    def lever_class(self, lever):
        """Lever class (first lever bound at or above the lever [m]) and whether the lever is within the last bound."""
        # The CoM margin is inside the tabulated ratio (ratio_grid_v2).
        lv = np.asarray(lever, float)
        i = np.searchsorted(self.lever_bounds, lv - 1e-9)
        return np.clip(i, 0, len(self.lever_bounds) - 1), i < len(self.lever_bounds)

    def base_slice(self, by):
        """Index of the nearest tabulated base y position."""
        b = np.asarray(by, float)
        return np.argmin(np.abs(b[..., None] - self.by), axis=-1)

    def ok(self, face, by, dx, dy, z, mass, lever, plate_h=None, vacuum=None):
        """Vectorized feasibility. face is 0 (side) or 1 (top) or a name.

        by is the base y [m], (dx, dy) the TCP offset from the base [m], z the
        TCP height [m] and mass the bag mass [kg]. lever is the plate to bag
        center distance along the plate normal [m] (ex / 2 for the side grip).
        Poses, masses and levers outside the table are not feasible. The CoM
        margin is inside the table, and the payload envelope and the grip rule
        are applied here with the exact mass and lever. plate_h is the
        vertical plate size of a side grip [m] (payload.plate_h_side), used by
        the grip rule. vacuum is the vacuum share of the bag
        (payload.plan_vacuum), None for PL.PLAN_VACUUM. Returns a boolean array.
        """
        f = np.asarray(FACES.index(face) if isinstance(face, str) else face)
        ib = self.base_slice(by)
        ix, okx = self._idx(self.dx, dx)
        iy, oky = self._idx(self.y, dy)
        iz, okz = self._idx(self.z, z)
        im, okm = self.mass_class(mass)
        il, okl = self.lever_class(lever)
        val = self.ok_table[ib, f, im, il, ix, iy, iz]
        val = val & payload_rules_table(f, dx, dy, mass, lever, plate_h, vacuum)
        return val & okx & oky & okz & okm & okl

    def ratio_at(self, face, by, dx, dy, z, mass, lever):
        """Tabulated peak torque ratio at the nearest cell (no range checks and no payload rules)."""
        f = FACES.index(face) if isinstance(face, str) else face
        ib = self.base_slice(by)
        ix, _ = self._idx(self.dx, dx)
        iy, _ = self._idx(self.y, dy)
        iz, _ = self._idx(self.z, z)
        im, _ = self.mass_class(mass)
        il, _ = self.lever_class(lever)
        return self.ratio[ib, f, im, il, ix, iy, iz]

    def seed_at(self, face, by, dx, dy, z):
        """Stored IK solution of the nearest cell, or None outside the table or for a cell with no solution.

        The stored solution has the lowest torque ratio for a 23 kg bag at a 0.30 m lever.
        """
        f = FACES.index(face) if isinstance(face, str) else face
        ib = int(self.base_slice(by))
        ix, okx = self._idx(self.dx, dx)
        iy, oky = self._idx(self.y, dy)
        iz, okz = self._idx(self.z, z)
        if not (okx and oky and okz) or not self.kin[ib, f, ix, iy, iz]:
            return None
        return self.qbest[ib, f, ix, iy, iz].astype(float)


def direct_check(
    world: ReachWorld,
    table: ReachTable | None,
    face: str,
    by: float,
    dx: float,
    dy: float,
    z: float,
    mass: float,
    lever: float,
    rel_seeds=None,
    plate_h=None,
    vacuum=None,
):
    """IK, pose_ok and torque check at one exact pose, with no table lookup.

    The arguments are those of ReachTable.ok for one pose. It uses the same
    branch seeds as the table build (rel_seeds, or the seeds stored in table
    when rel_seeds is None). The torque check uses the exact mass and lever
    with the same CoM margin box. The payload envelope and the grip rule
    apply as in ReachTable.ok, with the vacuum share of the bag
    (payload.plan_vacuum, None for PL.PLAN_VACUUM). Returns (ok, best ratio,
    solutions).
    """
    world.set_base_y(by)
    rc = world.rc
    if rel_seeds is None:
        rel_seeds = table.seeds[face]
    pos = np.array([WORLD_X + dx, by + dy, z])
    sols = solve_pose(rc, pos, FACE_MAT[face], world.ceiling, branch_seeds(rel_seeds, dx, dy))
    if not sols:
        return False, math.inf, sols
    terms = [torque_terms_v2(rc, q, FACE_NORMAL[face]) for q in sols]
    r = ratio_grid_v2(rc, terms, np.array([float(mass)]), np.array([float(lever)]))
    best = float(r.min())
    ok = best <= TORQUE_FRAC and bool(
        payload_rules_table(FACES.index(face), dx, dy, float(mass), float(lever), plate_h, vacuum)
    )
    return ok, best, sols


# ---------------------------------------------------------------------------
# reachable bag centers (for plots and analysis)
# ---------------------------------------------------------------------------
REF_BAG = (0.51, 0.75, 0.31)  # a 23 kg large hard shell lying flat, long side across the hold


def bag_reach_map(table: ReachTable, mass: float = 23.0, dims=REF_BAG, by: float = 0.0, push: float = 0.07):
    """Reachable bag centers for one bag (mass [kg], size dims [m]) with the base at (0, by), facing +x.

    Returns the axes of bag center x (ahead of the base center), y, z [m],
    two boolean grids (side grip, top grip) and the grid of centers where the
    bag fits. A center counts only if the bag fits inside the cross-section
    and under the ceiling, and the TCP is feasible at the final pose and at
    the pre-push pose `push` [m] closer to the base. The final pose holds no
    bag weight (the executor hands the weight to the support before the
    push), and the pre-push pose holds all of it.
    """
    ex, ey, ez = dims
    hold = table.hold
    H = hold.height
    front = BaseSpec().length / 2
    xs = np.round(np.arange(front + ex / 2, 1.60 + ex / 2 + 1e-9, STEP), 4)
    ys = table.y
    zs = np.round(np.arange(ez / 2, H - ez / 2 + 1e-9, STEP), 4)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    zb = Z - ez / 2
    fits = (np.abs(by + Y) + ey / 2 <= hold.half_width_at(zb)) & (Z + ez / 2 <= H)
    side = np.zeros_like(fits)
    top = np.zeros_like(fits)
    ph = PL.plate_h_side(dims)
    for p in (0.0, push):
        m = mass if p else 0.0
        s = table.ok("side", by, X - ex / 2 - p, Y, Z, m, ex / 2, plate_h=ph)
        t = table.ok("top", by, X - p, Y, Z + ez / 2, m, ez / 2)
        side = s if p == 0.0 else side & s
        top = t if p == 0.0 else top & t
    return xs, ys, zs, side & fits, top & fits, fits


def max_height_curve(table: ReachTable, mass: float, dims=REF_BAG, by: float = 0.0):
    """Highest reachable bag top [m] as a function of the gap [m] between the base front and the near face of the bag.

    Only bags within 0.3 m of the base centerline count. Returns (gaps, tops),
    with NaN where no height is reachable.
    """
    xs, ys, zs, side, top, fits = bag_reach_map(table, mass, dims, by)
    ex, ey, ez = dims
    front = BaseSpec().length / 2
    gaps = xs - ex / 2 - front
    near = np.abs(ys) <= 0.30 + 1e-9
    reach = (side | top)[:, near, :]
    tops = zs + ez / 2
    best = np.full(len(xs), np.nan)
    for i in range(len(xs)):
        any_z = reach[i].any(axis=0)
        if any_z.any():
            best[i] = tops[np.flatnonzero(any_z).max()]
    return gaps, best


def main():
    """Command line entry point: build the reach tables (python -m holdfast.robot.reach --help)."""
    ap = argparse.ArgumentParser(description="Build the reach tables of the robot in the holds.")
    ap.add_argument("--holds", default="all", help="comma-separated hold names, or all (default)")
    ap.add_argument(
        "--gripper",
        default=PL.GRIPPER_DEFAULT,
        choices=sorted(PL.GRIPPERS),
        help="gripper of the tables (default: %(default)s)",
    )
    ap.add_argument("--procs", type=int, default=2, help="worker processes (default: %(default)s)")
    ap.add_argument("--force", action="store_true", help="rebuild tables that already exist")
    a = ap.parse_args()
    PL.set_gripper(a.gripper)
    holds = list(HOLDS) if a.holds == "all" else a.holds.split(",")
    t0 = time.time()
    build_tables(holds, procs=a.procs, force=a.force)
    print(f"built the {a.gripper} gripper tables of {holds} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
