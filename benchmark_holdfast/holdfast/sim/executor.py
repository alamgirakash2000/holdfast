"""Executor: moves one bag with the robot in the simulated scene.

One call runs a full pick, carry and place cycle that places bag k at a
target pose:

1. Choose a pick pose for the base on free floor near the load face, with the
   same y as the stand pose. If the base has to move sideways it slides (a
   tracked base would turn, drive and turn back, which the narrow floor does
   not always allow, so this is a simplification).
2. Put the feeder pad (the belt end) in front of the base and spawn the bag on
   it, already in its planned orientation: the belt presents the bag that
   way. Then grip it on the door-facing face or on the top face.
3. Lift it 3 cm off the pad and move the pad away, as if the belt end dropped
   down. Move the bag to its carry pose: the pose it will have relative to the
   base at the stand pose, 7 cm short of the target and just above its support
   (or above the stack in front, for a top grip).
4. Drive straight to the stand pose. The bag travels along its own corridor,
   which the planner keeps free at that height.
5. Lower the bag onto its support, hand its weight to the support, push it
   7 cm plus 1 cm of overshoot so it seats against its neighbor or the end
   wall, release, back the plate off, fold the arm and back the base off.

execute() plans every free-space arm move with RRT-Connect
(holdfast.sim.motion): from the folded arm to the pre-grasp, from the lift to
the carry pose with the bag on the plate, and the fold after the release.
Straight TCP lines are used only for the approach, the 3 cm lift, the
lowering, the push and the retreat. It plans the whole cycle before anything
moves, over the planned grip and stand pose, the other grip face and a few
other stand poses. When none works, it falls back to the scripted cycle of
execute_scripted() (straight TCP lines and checked straight joint moves).

The stand pose is chosen with the final pose unloaded, the planned motion
takes the box center and the worst corner of the bag CoM box instead of the
true CoM, the planned carry move is slowed until its inverse-dynamics torque
stays under the joint limits, and the vacuum follows the bag material while a
seal monitor drops the bag when the grip rule breaks with its true CoM.

execute() plans each bag within a budget of validity checks, not of wall
time. Beyond the stand candidates it tries other grip points on a top face, a
lowered belt end for top grips of tall bags under a low ceiling, staged
straight carry lines before the random search, and carry poses moved up or
sideways when the drive into the slot would scrape a neighbor.

Both paths grip the real surface of the bag (grip_at_face): over the tube of
a golf bag the plate goes below the face of the bounding box until it meets
the tube. execute() also places the floor corner lean poses of
holdfast.planners.core.placements: the bag lies flat on the belt end, the
plate grips its door-facing face, the carry move rolls the wrist by the lean
angle about the plate normal, and the bag goes down into the floor corner
against the wall. headroom_ok and feasible_fill give the headroom rule of the
executor to the planners and the result tables.
"""

from __future__ import annotations

import math
import time

import mujoco
import numpy as np

from holdfast.planners.heightmap import PUSH, grip_geometry, perm_quat
from holdfast.robot import payload as PL
from holdfast.robot import reach as R
from holdfast.robot.control import RobotController, mat_from_quat, tool_down_mat
from holdfast.robot.reach import wrap
from holdfast.robot.specs import BaseSpec
from holdfast.sim import capability as CAP
from holdfast.sim import motion as M
from holdfast.sim.scene import PAD_SIZE, PAD_TOP, Scene

OVERSHOOT = 0.01  # m, the push goes this far past the planned pose
OUT_AND_BACK = (0.15, 0.30)  # m, reach-out distances of the out-and-back lift path
CARRY_LIFT = 0.025  # m, least height of the carried bag bottom over its slot bottom
APPROACH = 0.04  # m, pre-grasp distance from the grip face along the plate normal
PICK_LIFT = 0.03  # m, lift of the gripped bag off the pad
SLOW = 0.05  # m/s, TCP speed of the approach, lift, lowering and push lines
MID = 0.12  # m/s, TCP speed of the other straight lines
BASE = BaseSpec()


class PlanError(RuntimeError):
    """The executor found no feasible plan, or a phase of the cycle failed."""


def sync_mocap(rc: RobotController):
    """Copy the mocap poses (the feeder pad) of the live data into the
    planning scratch data of the controller. RobotController._fk also does
    this on every call."""
    rc._scratch.mocap_pos[:] = rc.data.mocap_pos
    rc._scratch.mocap_quat[:] = rc.data.mocap_quat


class PadAway:
    """Context manager: plan as if the feeder pad had already dropped away.
    RobotController._fk copies the mocap poses from data, so the pad is moved
    in data for the planning calls and put back afterwards. Nothing steps in
    between."""

    def __init__(self, rc: RobotController):
        self.rc = rc
        self.mid = int(rc.model.body_mocapid[rc.model.body("feeder_pad").id])

    def __enter__(self):
        self.saved = self.rc.data.mocap_pos[self.mid].copy()
        self.rc.data.mocap_pos[self.mid] = (-30.0, 0.0, -1.0)
        return self

    def __exit__(self, *a):
        self.rc.data.mocap_pos[self.mid] = self.saved
        return False


def set_pad(scene: Scene, rc: RobotController, x: float, y: float, top: float = PAD_TOP):
    """Move the feeder pad (belt end) to (x, y) with its top at height top
    (m), copy the pose into the planning data and update the scene."""
    scene.set_pad(x, y)
    if top != PAD_TOP:
        # a lowered belt end (PICK_PAD_TOPS)
        scene.data.mocap_pos[scene.pad_mocap][2] = top - PAD_SIZE[2]
    sync_mocap(rc)
    mujoco.mj_forward(scene.model, scene.data)


def _quat_to_mat(q):
    """Rotation matrix of a quaternion (w, x, y, z)."""
    return mat_from_quat(np.asarray(q, float))


def _pick_quat(t: dict):
    """Pose of the bag on the pad: its planned pose, or for a lean pose the
    pose before the roll (the bag lies flat on the belt)."""
    return t["quat_pick"] if t.get("lean") else t["quat"]


def _rot_x(phi: float) -> np.ndarray:
    """Rotation matrix about x by phi (rad)."""
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


FACE_TOL = 0.002  # m, a smaller gap between the box face and the real surface is ignored
FACE_RAY = 0.10  # m, the rays start this far in front of the box face
FOAM_ROLL = 0.04  # m, rolling friction of the foam on a curved face (see foam_conforms)


def face_hits(model, bag_body: int, quat, mat, tcp_rel, size) -> np.ndarray:
    """Distances (m) from the box face of a bag to its real collision surface,
    along the plate normal, at 9 points of the plate (nan where a ray meets
    nothing). grip_geometry puts the plate on the face of the bounding box.
    That is the real surface of a box bag, but a golf bag is a capsule along
    its tube plus a box over the hood, so over the tube the surface lies 1 to
    6 cm behind the box face. A depth camera over the belt end would see it."""
    ex, ey, ez = (float(v) for v in size)
    Rb = _quat_to_mat(quat)
    n = mat[:, 2]
    c = np.array([tcp_rel[0], tcp_rel[1], tcp_rel[2] - ez / 2]) - n * FACE_RAY  # from the bag center
    r = 0.35 * min(PL.gripper_spec().plate_size)
    starts = [c + mat[:, 0] * a + mat[:, 1] * b for a in (-r, 0.0, r) for b in (-r, 0.0, r)]
    out = np.full(len(starts), np.inf)
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != bag_body or not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        pos = Rb @ model.geom_pos[g]
        gm = (Rb @ mat_from_quat(model.geom_quat[g])).reshape(-1)
        for i, p in enumerate(starts):
            d = mujoco.mju_rayGeom(pos, gm, model.geom_size[g], p, n, int(model.geom_type[g]))
            if d >= 0.0:
                out[i] = min(out[i], d)
    out = out - FACE_RAY
    out[~np.isfinite(out)] = np.nan
    return out


def face_gap(model, bag_body: int, quat, mat, tcp_rel, size) -> float:
    """How far (m) the plate must go past the box face to meet the bag: the
    first real surface under the plate (0 for a box bag)."""
    h = face_hits(model, bag_body, quat, mat, tcp_rel, size)
    if not np.isfinite(h).any():
        return 0.0
    gap = float(np.nanmin(h))
    return float(min(gap, FACE_RAY)) if gap > FACE_TOL else 0.0


def grip_at_face(scene: Scene, k: int, face: str, size, quat):
    """grip_geometry with the TCP moved onto the real surface of bag k (see
    face_hits). Returns (mat, tcp_rel, com_tool, gap, curved): curved is True
    when the surface under the plate is not flat (the tube of a golf bag).
    For a box bag the gap is 0, curved is False, and the grip is exactly the
    one of grip_geometry."""
    mat, tcp, com = grip_geometry(face, size)
    h = face_hits(scene.model, int(scene.bag_body[k]), quat, mat, tcp, size)
    ok = np.isfinite(h)
    curved = bool(ok.any() and float(np.nanmax(h) - np.nanmin(h)) > FACE_TOL)
    gap = float(np.nanmin(h)) if ok.any() else 0.0
    gap = float(min(gap, FACE_RAY)) if gap > FACE_TOL else 0.0
    if gap <= 0.0:
        return mat, tcp, com, 0.0, curved
    tcp = tcp + mat[:, 2] * gap
    com = mat.T @ (np.array([0.0, 0.0, float(size[2]) / 2]) - tcp)
    return mat, tcp, com, gap, curved


class foam_conforms:
    """Context manager: while the plate holds a bag on a curved face, the
    foam contact gets torsional and rolling friction (condim 6).

    A foam face pressed onto a tube holds it on a band, but in MuJoCo a box on
    a capsule touches on one line, so without this the tube rolls off the
    plate. For d = 5 mm of foam pressed onto a tube of radius r = 0.16 m the
    band half width is sqrt(2 r d) = 0.04 m, and the band can hold a torque of
    up to the normal force times this half width (FOAM_ROLL). Flat faces keep
    the plain foam contact (on is False), so box bags are not affected. The
    original values are restored on exit, also after an error."""

    def __init__(self, rc: RobotController, on: bool):
        m = rc.model
        self.m = m
        self.on = bool(on)
        self.g = [g for g in range(m.ngeom) if m.geom_bodyid[g] == rc.suction_body]

    def __enter__(self):
        if self.on:
            self.saved = [(int(self.m.geom_condim[g]), self.m.geom_friction[g].copy()) for g in self.g]
            for g in self.g:
                self.m.geom_condim[g] = 6
                self.m.geom_friction[g][2] = max(float(self.m.geom_friction[g][2]), FOAM_ROLL)
        return self

    def __exit__(self, *a):
        if self.on:
            for g, (cd, fr) in zip(self.g, self.saved):
                self.m.geom_condim[g] = cd
                self.m.geom_friction[g] = fr
        return False


def normalize_target(scene: Scene, k: int, target, table: R.ReachTable | None = None) -> dict:
    """Turn a planner placement dict or a (pos, quat) pair into a full target.

    Fills in quat, size (oriented box size, m), zb (bottom height, m) and
    carry_bottom, checks a lean pose and fills in its pick orientation, and
    takes the grip face and stand pose from the reach table when the target
    has none. Raises PlanError when the target cannot be completed.
    """
    bag = scene.bags[k]
    if isinstance(target, dict):
        t = dict(target)
        if "quat" not in t:
            t["quat"] = perm_quat(t["perm"])
        pos = np.asarray(t["center"], float)
    else:
        pos, quat = target
        pos = np.asarray(pos, float)
        t = dict(center=tuple(pos), quat=np.asarray(quat, float))
    Rm = _quat_to_mat(t["quat"])
    size = np.abs(Rm) @ np.asarray(bag.dims, float)
    t.setdefault("size", tuple(size))
    ex, ey, ez = t["size"]
    t.setdefault("zb", float(pos[2] - ez / 2))
    t.setdefault("carry_bottom", t["zb"] + CARRY_LIFT)
    if t.get("lean"):
        # a lean-to-wall pose of holdfast.planners.core.placements: size and
        # perm are the bag before the roll, quat is the rolled pose
        if not t.get("on_floor", False):
            raise PlanError("lean pose off the floor: the executor places floor corner lean poses only")
        if "face" not in t or "stand" not in t:
            raise PlanError("a lean target needs its stand pose")
        t["face"] = "side"
        t["phi"] = float(t["phi"])
        t["quat_pick"] = perm_quat(t["perm"])
        t["z_top"] = float(max(c[1] for c in t["corners"]))
    if "face" not in t or "stand" not in t:
        if table is None:
            raise PlanError("a target without face and stand pose needs a reach table")
        t.update(_choose_stand(scene, bag, t, table))
    return t


def carry_top(t: dict) -> float:
    """Top height (m) of the carried bag at the carry pose: the carry bottom
    (at least CARRY_LIFT over the slot bottom) plus the bag height. For a lean
    pose the height is that of the rolled bag."""
    zb = float(t["zb"]) if "zb" in t else float(t["center"][2]) - float(t["size"][2]) / 2
    cb = float(t["carry_bottom"]) if t.get("carry_bottom") is not None else zb + CARRY_LIFT
    if t.get("lean"):
        z_top = t.get("z_top")
        if z_top is None:
            z_top = max(c[1] for c in t["corners"])
        return max(cb, zb + CARRY_LIFT) + (float(z_top) - zb)
    return max(cb, zb + CARRY_LIFT) + float(t["size"][2])


def headroom_ok(t: dict, H: float, margin: float = M.CEILING_MARGIN) -> bool:
    """The headroom rule of execute(): True when the carried bag top stays
    margin (m) under the ceiling height H (m). The executor refuses a slot
    that breaks it before the robot moves."""
    return carry_top(t) <= H - margin


def feasible_fill(placed, hold) -> float:
    """Fill (share of the section volume) of the placements that pass the
    headroom rule of execute(), so that no planner gets credit for a slot the
    arm cannot reach. placed: the placement records of a planner (center,
    size, zb, carry_bottom, and for a lean pose lean, corners). hold: a hold
    name or HoldSpec."""
    from holdfast.hold.specs import HOLDS

    h = HOLDS[hold] if isinstance(hold, str) else hold
    H = float(h.height)
    vol = float(h.area) * float(h.section_length)
    v = sum(float(np.prod(p["size"])) for p in placed if headroom_ok(p, H))
    return v / vol


def _choose_stand(scene, bag, t, table: R.ReachTable):
    """Grip face and stand pose straight behind the bag: the base y nearest
    to the bag y (clipped to the floor), then the nearest base x the reach
    table accepts, top grip first."""
    ex, ey, ez = t["size"]
    cx, cy, cz = t["center"]
    zb = t["zb"]
    hold = scene.hold
    ymax = hold.floor_width / 2 - BASE.width / 2 - 0.01
    by = float(np.clip(cy, -ymax, ymax))
    for face in ("top", "side"):
        for back in np.arange(0.0, 0.9, 0.05):
            tcp = grip_geometry(face, (ex, ey, ez))[1]
            tx, tz = cx + tcp[0], zb + tcp[2]
            lever = ex / 2 if face == "side" else ez / 2
            bx = (cx - ex / 2) - BASE.length / 2 - back
            # the final pose holds no bag weight, and the grip rule takes the
            # vacuum of the bag material
            kw = dict(vacuum=PL.plan_vacuum(bag))
            if face == "side":
                kw["plate_h"] = PL.plate_h_side((ex, ey, ez))
            ok = all(
                bool(table.ok(face, by, tx - p - bx, cy - by, tz, bag.mass if p else 0.0, lever, **kw))
                for p in (0.0, PUSH)
            )
            if ok:
                return dict(face=face, stand=(float(bx), by))
    raise PlanError("no stand pose found in the reach table")


class _Runner:
    """Steps the simulation and records the metrics of one executor call."""

    def __init__(self, scene: Scene, rc: RobotController, k: int, frame_cb=None):
        self.s = scene
        self.m, self.d = scene.model, scene.data
        self.rc = rc
        self.k = k
        self.bag_body = int(scene.bag_body[k])
        self.ceiling_ids = {self.m.geom(n).id for n in scene.meta["geoms"]["collision"] if "ceiling" in n}
        self.robot_geoms = set(rc.robot_geoms.tolist())
        self.bag_geoms = {g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == self.bag_body}
        self.max_ratio = np.zeros(6)
        self.ceiling_contact = False
        self.frame_cb = frame_cb
        self.phases = []
        self.phase_ratio = {}
        self.seal_lost = False

    def step(self, seconds: float = 0.0, until_done: bool = False, phase: str = "", stop=None):
        """Step for `seconds`, or until the moves are done (and at least
        `seconds`) with until_done. Every 5 steps it records the torque demand
        ratio, ceiling contact and the seal monitor. stop(), when given, is
        checked every 5 steps, and a true value holds the arm where it is.
        Raises PlanError when a phase does not finish within `seconds` plus 90 s."""
        m, d, rc = self.m, self.d, self.rc
        n = int(round(seconds / m.opt.timestep))
        k = 0
        limit = n + int(90.0 / m.opt.timestep)
        self.stopped = False
        while True:
            rc.update()
            mujoco.mj_step(m, d)
            k += 1
            if k % 5 == 0:
                dr = rc.demand_ratio()
                self.max_ratio = np.maximum(self.max_ratio, dr)
                key = phase or "hold"
                self.phase_ratio[key] = max(self.phase_ratio.get(key, 0.0), float(dr.max()))
                if not self.ceiling_contact:
                    self.ceiling_contact = self._ceiling_hit()
                if PL.GRIP_RULE and not self.seal_lost and not self._grip_holds():
                    # a real foam plate leaks here, the vacuum is lost
                    rc.suction(False, ramp=0.05)
                    self.seal_lost = True
                if stop is not None and stop():
                    rc.hold()
                    rc.reset_integral()
                    self.stopped = True
                    break
            if until_done:
                if rc.is_done() and k >= n:
                    break
                if k > limit:
                    raise PlanError(f"phase {phase} did not finish")
            elif k >= n:
                break
        if phase:
            self.phases.append((phase, float(d.time)))
            if self.frame_cb is not None:
                self.frame_cb(phase, self.s)

    def _grip_holds(self) -> bool:
        """Seal monitor: the grip rule for the bag on the plate, with its true
        CoM, once the controller carries its full weight (not during the lift
        ramp, the push or the release)."""
        rc, m, d = self.rc, self.m, self.d
        if rc.held is None or rc.suction_level() <= 0.0:
            return True
        bid = rc.held[0]
        mass = float(m.body_mass[bid])
        if rc.payload_mass() < 0.99 * mass:
            return True
        p, Rt = rc.tcp_pose()
        force = float(m.actuator_gainprm[rc.suction_act, 0]) * rc.suction_level()
        return PL.grip_ok(mass, d.xipos[bid] - p, Rt, force)

    def _ceiling_hit(self) -> bool:
        """True when a robot geom or the bag touches the ceiling."""
        d = self.d
        for c in d.contact[: d.ncon]:
            if c.dist > 0:
                continue
            g1, g2 = c.geom1, c.geom2
            if g1 in self.ceiling_ids or g2 in self.ceiling_ids:
                other = g2 if g1 in self.ceiling_ids else g1
                if other in self.robot_geoms or other in self.bag_geoms:
                    return True
        return False


START_POS_SD = 0.0005  # m, start-pose change of a repeat (holdfast.runner.RunOptions.repeat)
START_YAW_SD = 0.05  # deg, start yaw change of a repeat


def _start_perturb(scene: Scene, k: int, pos, quat):
    """Repeat option (off by default): scene.start_perturb = (repeat, stream
    seed) shifts the start pose of the arriving bag by a seeded draw,
    x and y ~ N(0, 0.5 mm), yaw ~ N(0, 0.05 deg). Nothing else changes."""
    sp = getattr(scene, "start_perturb", None)
    if not sp:
        return pos, quat
    rng = np.random.default_rng([int(sp[0]), int(sp[1]), int(k), 6062])
    dx, dy = rng.normal(0.0, START_POS_SD, 2)
    a = math.radians(float(rng.normal(0.0, START_YAW_SD))) / 2
    qz = np.array([math.cos(a), 0.0, 0.0, math.sin(a)])
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, qz, np.asarray(quat, dtype=float))
    return (float(pos[0]) + dx, float(pos[1]) + dy, float(pos[2])), tuple(map(float, q))


def _bring(scene: Scene, run: _Runner, k: int, pos, quat, info: dict):
    """Put bag k on the belt end (at its start pose, see _start_perturb)."""
    pos, quat = _start_perturb(scene, k, pos, quat)
    scene.spawn(k, pos=pos, quat=quat)


def _note_seal(run: _Runner, info: dict):
    """Record a vacuum loss of the seal monitor in the info."""
    info["seal_lost"] = bool(run.seal_lost)
    if run.seal_lost and "error" in info:
        info["error"] = "suction seal lost by the grip rule, then " + info["error"]


def _bag_clear(rc: RobotController, q, bag_body: int, tol: float = 0.003) -> bool:
    """True if the held bag at arm pose q touches nothing but the plate."""
    m = rc.model
    sd = rc._fk(q)
    mujoco.mj_collision(m, sd)
    rg = rc.robot_geom_set
    for c in sd.contact[: sd.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if bag_body not in (b1, b2):
            continue
        other = c.geom2 if b1 == bag_body else c.geom1
        if other in rg and m.geom_bodyid[other] == rc.suction_body:
            continue
        if c.dist < -tol:
            return False
    return True


class _BaseAt:
    """Context manager: put the base at (x, y, 0) in data.qpos for planning only."""

    def __init__(self, rc: RobotController, x: float, y: float):
        self.rc, self.x, self.y = rc, x, y

    def __enter__(self):
        rc = self.rc
        self.saved = rc.data.qpos[rc.base_qadr].copy()
        rc.data.qpos[rc.base_qadr] = np.array([self.x, self.y, 0.0]) - rc.base_pose0
        return self

    def __exit__(self, *a):
        self.rc.data.qpos[self.rc.base_qadr] = self.saved
        return False


class _VirtualHold:
    """Context manager: plan as if the bag already hung on the plate.
    RobotController._fk then carries it, so IK, pose_ok and the route checks
    see it."""

    def __init__(self, rc: RobotController, bag_body: int, mat, tcp_rel, quat, size):
        m = rc.model
        ex, ey, ez = size
        rel = np.array([-tcp_rel[0], 0.0, ez / 2 - tcp_rel[2]])
        adr = int(m.jnt_qposadr[m.body_jntadr[bag_body]])
        self.rc = rc
        self.held = (bag_body, adr, mat.T @ rel, mat.T @ mat_from_quat(np.asarray(quat, float)))

    def __enter__(self):
        self.saved = self.rc.held
        self.rc.held = self.held
        return self

    def __exit__(self, *a):
        self.rc.held = self.saved
        return False


def _solutions(rc, pos, mat, H, seeds, payload, max_ratio=0.95):
    """All valid IK solutions at a pose within the torque limit, best first,
    in the working shoulder family only (see reach.WORK_FAMILY)."""
    out = []
    bp = rc.base_pose()
    dx, dy = pos[0] - bp[0], pos[1] - bp[1]
    for q in R.solve_pose(rc, pos, mat, H, seeds):
        if not R.in_family(q, dx, dy):
            continue
        r = float(np.max(np.abs(rc.static_torque(q, payload[0], payload[1])) / rc.torque_limit))
        if r <= max_ratio:
            out.append((r, q))
    out.sort(key=lambda x: x[0])
    return [q for _, q in out]


def joint_route(rc, q0, q1, H, held_body=None, n_random=40, seed=0):
    """Joint waypoints from q0 to q1 (q1 last) whose straight joint segments
    pass the ceiling, floor and collision checks under the ceiling height H
    (m), with the held bag checked too when held_body is given. Tries the
    direct path, two mixed waypoints (arm of one pose, wrist of the other),
    then n_random random midpoints. Returns None if nothing works."""
    q0 = np.asarray(q0, float)
    q1 = np.asarray(q1, float)

    def seg_ok(a, b):
        if not rc.check_joint_path(a, b, H, 0.015):
            return False
        if held_body is not None:
            return all(_bag_clear(rc, a + (b - a) * u, held_body) for u in np.linspace(0, 1, 10))
        return True

    if seg_ok(q0, q1):
        return [q1]
    mids = [np.concatenate([q1[:3], q0[3:]]), np.concatenate([q0[:3], q1[3:]])]
    rng = np.random.default_rng(seed)
    for _ in range(n_random):
        mids.append(q0 + (q1 - q0) * rng.uniform(0.2, 0.8) + rng.normal(0.0, 0.6, 6))
    for qm in mids:
        qm = np.clip(qm, rc.q_lo, rc.q_hi)
        if not rc.pose_ok(qm, H, 0.015)[0]:
            continue
        if seg_ok(q0, qm) and seg_ok(qm, q1):
            return [qm, q1]
    return None


def _follow_route(run, route, H, phase):
    """Run the joint waypoints of a route as straight joint moves."""
    for i, q in enumerate(route):
        run.rc.move_joints(q)
        run.step(0.0, until_done=True, phase=phase if i == len(route) - 1 else phase + "_via")


def _line_from(rc, q_start, pos, mat, H, ignore=()):
    """Joint path of a straight TCP line from q_start, with a 3 cm ceiling
    margin, then 1.5 cm. Returns None when neither works."""
    for mg in (0.03, 0.015):
        path, ok = rc.plan_line(
            pos, mat, q_start=q_start, ceiling_z=H, ceiling_margin=mg, ignore_bodies=ignore, prefer="closest"
        )
        if ok:
            return path
    return None


# Hub poses (TCP x ahead of the base center, TCP height) in m, tried in order
# by _hub_route and fold. The height is capped 0.45 m under the ceiling.
HUB_POINTS = [
    (0.85, 0.55),
    (0.95, 0.45),
    (0.75, 0.55),
    (0.85, 0.45),
    (0.95, 0.35),
    (1.05, 0.55),
    (1.05, 0.35),
    (0.85, 0.65),
]


def _hub_route(rc, table, q_now, q_pre, pre_w, mat, H, ign):
    """Through a hub pose in front of the base with the plate already in its
    grip orientation: a joint move from the current pose to the hub (the plate
    turns there, high and clear of the deck), then straight lines to the
    pre-grasp, then a short joint bridge into the planned branch."""
    bp = rc.base_pose()
    face = "side" if abs(mat[2, 2]) < 0.5 else "top"
    for hdx, hz in HUB_POINTS:
        hub = np.array([bp[0] + hdx, bp[1], min(hz, H - 0.45)])
        seeds = _seeds(table, None, bp[1], np.array([hdx, 0.0, hub[2]]), face)
        for q_h in [q for q in R.solve_pose(rc, hub, mat, H, seeds) if R.in_family(q, hdx, 0.0)]:
            r1 = joint_route(rc, q_now, q_h, H, n_random=20)
            if r1 is None:
                continue
            q, ok = q_h, True
            pts = [np.array([pre_w[0], pre_w[1], hub[2]]), pre_w]
            for pt in pts:
                pth = _line_from(rc, q, pt, mat, H, ignore=ign)
                if pth is None:
                    ok = False
                    break
                q = pth[-1]
            if not ok:
                continue
            bridge = joint_route(rc, q, q_pre, H, n_random=10)
            if bridge is not None:
                return ("hub", r1, pts, bridge)
    return None


def _cartesian_route(rc, q_now, q_pre, pre_w, mat, H, ign):
    """From the current pose to the pre-grasp by straight TCP lines (with the
    plate turning on the way), directly or through a raised point, then a
    short joint bridge into the planned branch."""
    z_mid = min(0.62, H - 0.45)
    for pts in ([pre_w], [np.array([pre_w[0], pre_w[1], max(z_mid, pre_w[2])]), pre_w]):
        q, ok = q_now, True
        for pt in pts:
            pth = _line_from(rc, q, pt, mat, H, ignore=ign)
            if pth is None:
                ok = False
                break
            q = pth[-1]
        if not ok:
            continue
        bridge = joint_route(rc, q, q_pre, H, n_random=10)
        if bridge is not None:
            return ("cart", pts, bridge)
    return None


def plan_branch(
    rc, table, H, mat, face, payload, pick_base, stand_base, rel_carry, pick_pts, place_rels, q_now, bag_body, hold
):
    """Choose one arm plan of the scripted cycle before anything moves.

    pick_pts: world points lift, grip and pre-grasp at the pick base pose.
    place_rels: TCP points relative to the stand base, in the order the
    executor visits them after the drive (straight lines from the carry pose).
    hold: a _VirtualHold. Wherever the bag hangs on the plate (carry, place,
    the moves between carry and lift) the plan has it attached, so the bag
    counts in every check. The pad is hidden there, because it leaves right
    after the lift. For the grip and pre-grasp lines the bag sits on the pad
    and only the foam may touch it.

    Returns a dict with the carry and lift arm poses (q_carry, q_lift), the
    route from the lift to the carry pose and the pre-grasp pose with its
    route. Raises PlanError when no carry solution works on both sides.
    """
    carry_w = np.array([pick_base[0], pick_base[1], 0.0]) + rel_carry
    seeds = _seeds(table, None, pick_base[1], rel_carry, face)
    pad_away = PadAway(rc)
    ign = (bag_body,)

    with pad_away, _BaseAt(rc, pick_base[0], pick_base[1]), hold:
        cands = _solutions(rc, carry_w, mat, H, seeds, payload)
    reasons = []
    lift_w, grip_w, pre_w = pick_pts
    for q_c in cands:
        ok = True
        with pad_away, _BaseAt(rc, stand_base[0], stand_base[1]), hold:
            q = q_c
            for rel in place_rels:
                path = _line_from(rc, q, np.array([stand_base[0], stand_base[1], 0.0]) + rel, mat, H)
                if path is None:
                    ok = False
                    break
                q = path[-1]
        if not ok:
            reasons.append("place side")
            continue
        with _BaseAt(rc, pick_base[0], pick_base[1]):
            options = []
            with pad_away, hold:
                path = _line_from(rc, q_c, lift_w, mat, H)
                if path is not None and not all(_bag_clear(rc, qq, bag_body) for qq in path[::3]):
                    path = None
                if path is not None:
                    options.append((path[-1], None))
                else:
                    # L path: down at the pick distance, then back at the carry
                    # height. Out and back: stretch the arm first (the elbow
                    # drops), move up or down out there, then come back. Each
                    # is planned from the carry pose and run in reverse.
                    paths = [[np.array([lift_w[0], lift_w[1], carry_w[2]]), lift_w]]
                    for out in OUT_AND_BACK:
                        paths.append([carry_w + np.array([out, 0.0, 0.0]), lift_w + np.array([out, 0.0, 0.0]), lift_w])
                    for wps in paths:
                        q, ok_p = q_c, True
                        for wp in wps:
                            pth = _line_from(rc, q, wp, mat, H)
                            if pth is None or not all(_bag_clear(rc, qq, bag_body) for qq in pth[::3]):
                                ok_p = False
                                break
                            q = pth[-1]
                        if ok_p:
                            back = [w for w in reversed(wps[:-1])] + [carry_w]
                            options.append((q, ("pts", back)))
                            break
                for q_l in _solutions(rc, lift_w, mat, H, [q_c] + seeds, payload):
                    if path is not None and np.max(np.abs(wrap(q_l - path[-1]))) < 0.05:
                        continue
                    route = joint_route(rc, q_l, q_c, H, held_body=bag_body, n_random=30)
                    if route is not None:
                        options.append((q_l, route))
            sync_mocap(rc)
            plan = None
            for q_l, route_up in options:
                p1 = _line_from(rc, q_l, grip_w, mat, H, ignore=ign)
                p2 = _line_from(rc, p1[-1], pre_w, mat, H, ignore=ign) if p1 is not None else None
                if p2 is None:
                    continue
                q_pre = p2[-1]
                route_pre = joint_route(rc, q_now, q_pre, H)
                if route_pre is None:
                    route_pre = _cartesian_route(rc, q_now, q_pre, pre_w, mat, H, ign)
                if route_pre is None:
                    route_pre = _hub_route(rc, table, q_now, q_pre, pre_w, mat, H, ign)
                if route_pre is None:
                    continue
                plan = dict(q_carry=q_c, q_lift=q_l, route_lift_carry=route_up, q_pre=q_pre, route_pre=route_pre)
                break
        if plan is not None:
            sync_mocap(rc)
            mujoco.mj_forward(rc.model, rc.data)
            return plan
        reasons.append("pick side")
    sync_mocap(rc)
    mujoco.mj_forward(rc.model, rc.data)
    raise PlanError(
        f"no arm plan works for the whole cycle ({len(cands)} carry solutions, "
        f"{', '.join(sorted(set(reasons))) or 'none'})"
    )


def _seeds(table, t, by, rel_tcp, face):
    """IK seeds for a TCP point relative to the base: the reach table seed
    there, then the branch seeds of the table (none without a table)."""
    out = []
    if table is not None:
        q = table.seed_at(face, by, rel_tcp[0], rel_tcp[1], rel_tcp[2])
        if q is not None:
            out.append(q)
        out += R.branch_seeds(table.seeds[face], rel_tcp[0], rel_tcp[1])
    return out


def _ik(rc, pos, mat, H, seeds, ignore=(), payload=(0.0, (0.0, 0.0, 0.0)), margins=(0.03, 0.015)):
    """Lowest torque valid IK solution at a TCP pose, trying the ceiling
    margins (m) in order. Raises PlanError when none is found."""
    for mg in margins:
        q, ok, err = rc.ik(
            pos,
            mat,
            seeds=seeds,
            ceiling_z=H,
            ceiling_margin=mg,
            ignore_bodies=ignore,
            prefer="torque",
            payload=payload,
        )
        if ok:
            return q
    raise PlanError(f"no IK at {np.round(pos, 3)}")


def _tcp_line(run: _Runner, pos, mat, H, speed, ignore=(), payload=(0.0, (0.0, 0.0, 0.0)), check_bag=False, phase=""):
    """Straight TCP move (IK every 1 cm) at most at speed (m/s). Falls back to
    a smaller ceiling margin. Raises PlanError when no line is found."""
    rc = run.rc
    last = None
    for mg in (0.03, 0.015):
        path, ok = rc.plan_line(
            pos, mat, ceiling_z=H, ceiling_margin=mg, ignore_bodies=ignore, prefer="closest", payload=payload
        )
        if ok and check_bag and rc.held is not None:
            ok = all(_bag_clear(rc, q, rc.held[0]) for q in path[::3])
            if not ok:
                last = "held bag hits something"
                continue
        if ok:
            break
        last = "no IK along the line"
    else:
        raise PlanError(f"{phase}: {last} to {np.round(pos, 3)}")
    p0 = rc._fk_tcp(rc._arm_setpoint())[0]
    dist = float(np.linalg.norm(np.asarray(pos) - p0))
    T = rc.move_path(path)
    t_lin = 1.875 * dist / speed
    if t_lin > T:
        rc.move_path(path, duration=t_lin)
    run.step(0.0, until_done=True, phase=phase)


def _joint_move(run: _Runner, q, H, phase="", via=None):
    """Checked straight joint move to q, through the via pose when the direct
    move is blocked. Raises PlanError when the path is blocked."""
    rc = run.rc
    q0 = rc._arm_setpoint()
    for mg in (0.03, 0.015):
        if rc.check_joint_path(q0, q, H, mg) and (
            rc.held is None or all(_bag_clear(rc, q0 + (q - q0) * s, rc.held[0]) for s in np.linspace(0, 1, 12))
        ):
            rc.move_joints(q)
            run.step(0.0, until_done=True, phase=phase)
            return
    if via is not None:
        _joint_move(run, via, H, phase=phase + "_via")
        _joint_move(run, q, H, phase=phase)
        return
    raise PlanError(f"{phase}: joint path blocked")


def _goto(
    run: _Runner, pos, mat, H, table, rel_for_seed, face, phase, payload=(0.0, (0.0, 0.0, 0.0)), speed=MID, z_mid=None
):
    """Reach a TCP pose from wherever the arm is: a straight TCP line with
    orientation slerp, then a route through a raised pose above the target,
    then IK and a joint move."""
    rc = run.rc
    tries = []
    try:
        _tcp_line(run, pos, mat, H, speed, payload=payload, check_bag=True, phase=phase)
        return
    except PlanError as e:
        tries.append(str(e))
    if z_mid is None:
        z_mid = min(0.62, H - 0.45)
    if z_mid > pos[2] + 0.02:
        mid = np.array([pos[0], pos[1], z_mid])
        try:
            _tcp_line(run, mid, mat, H, speed, payload=payload, check_bag=True, phase=phase + "_up")
            _tcp_line(run, pos, mat, H, speed, payload=payload, check_bag=True, phase=phase)
            return
        except PlanError as e:
            tries.append(str(e))
    try:
        by = rc.base_pose()[1]
        seeds = _seeds(table, None, by, rel_for_seed, face) + [rc.arm_q()]
        q = _ik(rc, pos, mat, H, seeds, payload=payload)
        _joint_move(run, q, H, phase=phase)
        return
    except PlanError as e:
        tries.append(str(e))
    raise PlanError(f"{phase}: " + " | ".join(tries))


def _drive(run: _Runner, dx: float, phase: str):
    """Drive the base straight by dx (m) at 0.3 m/s."""
    if abs(dx) < 1e-3:
        return
    run.rc.move_base(forward=dx, speed=0.3)
    run.step(0.2, until_done=True, phase=phase)


def _slide(run: _Runner, x: float, y: float, phase: str):
    """Slide the base to (x, y) in m at yaw 0, with a peak speed of 0.2 m/s
    (at least 1 s)."""
    rc = run.rc
    p = rc.base_pose()
    dist = math.hypot(x - p[0], y - p[1])
    if dist < 1e-3:
        return
    rc.move_base_to(x, y, 0.0, duration=max(1.0, 1.875 * dist / 0.2))
    run.step(0.2, until_done=True, phase=phase)


def free_x(scene: Scene, skip: int) -> float:
    """Smallest x (m) of any bag inside the hold except bag skip (the free
    floor ends there), or the section length when the hold is empty."""
    xs = [scene.hold.section_length]
    for j in np.flatnonzero(scene.spawned):
        if j == skip:
            continue
        b = scene.bag_body[j]
        p = scene.data.xpos[b]
        if p[0] < -0.3 or p[2] < -1.0:
            continue
        Rm = scene.data.xmat[b].reshape(3, 3)
        ext = np.abs(Rm) @ (np.asarray(scene.bags[j].dims) / 2)
        xs.append(float(p[0] - ext[0]))
    return min(xs)


def pick_base_x(bx: float, x_free: float, far_rel: float) -> float:
    """Base x (m) for the pick from the belt end: at most the stand x bx, and
    far enough behind the load face (x_free) that the bag and the belt end,
    the out-and-back move and 8 cm of slack fit in front of the base center
    (far_rel + 0.08). The base must then still stand on the floor, or there
    is no free floor to pick the bag. With capability.pick_floor_scale() s,
    the free floor needed in front of the base (far_rel + 0.08 - half the
    base length) is s times as long."""
    s = CAP.pick_floor_scale()
    if s == 1.0:
        return min(bx, x_free - far_rel - 0.08)
    need = s * (far_rel + 0.08 - BASE.length / 2)
    return min(bx, x_free - BASE.length / 2 - need)


def ready_pose(rc: RobotController, table, H):
    """Arm configuration of the ready pose where the base stands: a folded
    pose with the plate down 0.70 m ahead of the base center, for driving."""
    sync_mocap(rc)
    by = rc.base_pose()[1]
    rel = (0.70, 0.0, min(0.62, H - 0.42))
    p = rc.base_pose()
    seeds = _seeds(table, None, by, rel, "top") + [rc.Q_STOW]
    pos = np.array([p[0] + rel[0], p[1] + rel[1], rel[2]])
    return _ik(rc, pos, tool_down_mat(0.0), H, seeds)


def at_ready(rc, H):
    """True when the arm setpoint puts the TCP within 3 cm of the ready pose."""
    p = rc.base_pose()
    tcp = rc._fk_tcp(rc._arm_setpoint())[0]
    return abs(tcp[2] - min(0.62, H - 0.42)) < 0.03 and abs(tcp[0] - p[0] - 0.70) < 0.03 and abs(tcp[1] - p[1]) < 0.03


def fold(run: _Runner, table, H, min_x=None):
    """Scripted move back to the ready pose (plate down in front of the deck).
    If the arm cannot fold where the base stands, back the base up (not
    behind min_x) and try again. Raises PlanError when all attempts fail."""
    rc = run.rc
    for attempt in range(4):
        p = rc.base_pose()
        rel = np.array([0.70, 0.0, min(0.62, H - 0.42)])
        pos = np.array([p[0] + rel[0], p[1], rel[2]])
        try:
            _goto(run, pos, tool_down_mat(0.0), H, table, rel, "top", "fold")
            return
        except PlanError as e:
            last = e
        try:
            q = _ik(rc, pos, tool_down_mat(0.0), H, _seeds(table, None, p[1], rel, "top") + [rc.Q_STOW])
            route = joint_route(rc, rc._arm_setpoint(), q, H)
            if route is not None:
                _follow_route(run, route, H, "fold")
                return
        except PlanError as e:
            last = e
        try:
            q_r = _ik(rc, pos, tool_down_mat(0.0), H, _seeds(table, None, p[1], rel, "top") + [rc.Q_STOW])
            cur = rc._fk_tcp(rc._arm_setpoint())[1]
            for hdx, hz in HUB_POINTS:
                hub = np.array([p[0] + hdx, p[1], min(hz, H - 0.45)])
                pth = _line_from(rc, rc._arm_setpoint(), hub, cur, H)
                if pth is None:
                    continue
                route = joint_route(rc, pth[-1], q_r, H, n_random=20)
                if route is None:
                    continue
                _tcp_line(run, hub, cur, H, MID, phase="fold_hub")
                _follow_route(run, route, H, "fold")
                return
        except PlanError as e:
            last = e
        back = 0.4
        if min_x is not None:
            back = min(back, p[0] - min_x)
        if back < 0.05:
            break
        _drive(run, -back, "fold_back_up")
    raise last


def execute_scripted(scene: Scene, controller: RobotController, k: int, target_pose, table=None, frame_cb=None):
    """Place bag k at target_pose with the scripted cycle (the fallback of
    execute()).

    target_pose: a planner placement dict (center, perm or quat, size, face,
    stand, carry_bottom) or a (pos, quat) pair, in which case the grip face
    and the stand pose come from the reach table. frame_cb(phase, scene),
    when given, runs at the end of every phase. Returns a metrics dict:
    success, time (s), max_torque_ratio, ceiling_contact, final_pose_error
    (m) and info. A placement succeeds when the cycle ran, the bag ends
    within 5 cm and 10 degrees of its target, nothing touched the ceiling and
    no joint asked for more than its torque limit.
    """
    rc = controller
    d = scene.data
    t_start = float(d.time)
    run = _Runner(scene, rc, k, frame_cb)
    info = {}
    success = False
    t = None
    try:
        t = normalize_target(scene, k, target_pose, table)
        if t.get("lean"):
            raise PlanError("the scripted cycle has no rolled grip for a lean pose")
        curved = grip_at_face(scene, k, t["face"], t["size"], t["quat"])[4]
        with foam_conforms(rc, curved):
            _cycle(scene, rc, run, k, t, table, info)
        success = True
    except PlanError as e:
        info["error"] = str(e)
    except RuntimeError as e:  # controller planning errors
        info["error"] = f"controller: {e}"
    _note_seal(run, info)
    # outcome
    pos = d.xpos[scene.bag_body[k]].copy()
    err = math.inf
    tilt = math.inf
    if t is not None:
        err = float(np.linalg.norm(pos - np.asarray(t["center"])))
        Rt = _quat_to_mat(t["quat"])
        Rb = d.xmat[scene.bag_body[k]].reshape(3, 3)
        tilt = float(np.degrees(np.arccos(np.clip(abs(Rt[:, 2] @ Rb[:, 2]), -1, 1))))
        info.update(face=t["face"], stand=tuple(map(float, t["stand"])), target=tuple(map(float, t["center"])))
    info.update(
        final_pos=tuple(map(float, pos)),
        tilt_deg=tilt,
        phases=run.phases,
        phase_ratio={k: round(v, 2) for k, v in run.phase_ratio.items()},
        peak_ratio_per_joint=run.max_ratio.tolist(),
    )
    max_ratio = float(run.max_ratio.max())
    ok = success and err < 0.05 and tilt < 10.0 and not run.ceiling_contact and max_ratio <= 1.0
    if success and not ok:
        info.setdefault(
            "error",
            f"placed but out of tolerance (error {err:.3f} m, tilt {tilt:.1f} deg, "
            f"ceiling {run.ceiling_contact}, ratio {max_ratio:.2f})",
        )
    return dict(
        success=bool(ok),
        time=float(d.time - t_start),
        max_torque_ratio=max_ratio,
        ceiling_contact=bool(run.ceiling_contact),
        final_pose_error=err,
        info=info,
    )


def _cycle(scene: Scene, rc: RobotController, run: _Runner, k: int, t: dict, table, info: dict):
    """The scripted cycle for bag k and the full target t: drive to the pick
    pose, plan with plan_branch, then grip, lift, carry, place, push, release
    and fold. Raises PlanError when a step fails."""
    hold = scene.hold
    H = float(hold.height)
    bag = scene.bags[k]
    bag_body = int(scene.bag_body[k])
    ex, ey, ez = t["size"]
    cx, cy, cz = t["center"]
    zb = t["zb"]
    bx, by = t["stand"]
    face = t["face"]
    # the plate meets the real surface of the bag, not its box face
    mat, tcp_rel, com_tool, gap, curved = grip_at_face(scene, k, face, (ex, ey, ez), t["quat"])
    if gap > 0.0:
        info["face_gap"] = gap
    tcp_dx_bag, tcp_dz_bottom = float(tcp_rel[0]), float(tcp_rel[2])
    lever = ex / 2 if face == "side" else ez / 2
    payload = (float(bag.mass), tuple(com_tool))
    final_tcp = np.array([cx + tcp_dx_bag, cy, zb + tcp_dz_bottom])
    carry_bottom = max(t["carry_bottom"], zb + CARRY_LIFT)
    lift_over = carry_bottom > zb + CARRY_LIFT + 0.01
    # Push distance. A lift-over bag must come down inside its own window,
    # because the cells in front of it hold a taller stack.
    push = PUSH
    if lift_over:
        slack = 0.02
        if "cell" in t:
            slack = (cx - ex / 2) - t["cell"][0] * 0.05
        push = float(np.clip(slack - 0.005, 0.0, PUSH))
    info["push"] = push
    rel_carry = np.array([final_tcp[0] - PUSH - bx, cy - by, carry_bottom + tcp_dz_bottom])

    # ---- pick options: distances along x at which the table accepts the grip on the pad
    hw_pad = float(hold.half_width_at(PAD_TOP))
    y_pick = float(np.clip(cy, -(hw_pad - ey / 2 - 0.03), hw_pad - ey / 2 - 0.03))
    front = BASE.length / 2
    z_pick_tcp = PAD_TOP + tcp_dz_bottom
    picks = []
    for ddx in (0.20, 0.15, 0.25, 0.10, 0.30, 0.40, 0.05, 0.0):
        rx = rel_carry[0] + ddx
        bag_cx_rel = rx - tcp_dx_bag
        if bag_cx_rel - ex / 2 < front + 0.02:
            continue
        kw = dict(vacuum=PL.plan_vacuum(bag))
        if table is not None and not bool(table.ok(face, by, rx, y_pick - by, z_pick_tcp, bag.mass, lever, **kw)):
            continue
        if face == "side":
            # the bag overhangs the near edge of the pad a little, so the wrist
            # below the plate works in free space in front of the pad
            overhang = max(0.0, min(0.05, ex / 2 - 0.06))
            pad_cx_rel = bag_cx_rel - ex / 2 + overhang + PAD_SIZE[0]
        else:
            pad_cx_rel = max(bag_cx_rel, front + PAD_SIZE[0] + 0.01)
        if abs(pad_cx_rel - bag_cx_rel) > PAD_SIZE[0] - 0.05:
            continue
        picks.append((rx, bag_cx_rel, pad_cx_rel))
    if not picks:
        raise PlanError("no reachable pick pose on the pad")
    far_rel = max(max(b + ex / 2, pc + PAD_SIZE[0]) for _, b, pc in picks)
    far_rel = max(far_rel, rel_carry[0] - tcp_dx_bag + ex / 2) + max(OUT_AND_BACK)
    x_free = free_x(scene, k)
    xp = pick_base_x(bx, x_free, far_rel)
    x_min_base = -hold.bay_length + BASE.length / 2 + 0.03
    if xp < x_min_base:
        raise PlanError("no free floor to pick the bag")
    info["pick_base_x"] = float(xp)

    # ---- drive to the pick pose (back up, slide sideways, drive forward)
    sync_mocap(rc)
    p = rc.base_pose()
    x_safe = min(p[0], xp)
    if not at_ready(rc, H):
        # the arm is still out after the last bag: back straight away from the
        # load first, then fold
        if p[0] > x_safe + 1e-3:
            _drive(run, x_safe - p[0], "back_up")
        fold(run, table, H, min_x=x_min_base)
        p = rc.base_pose()
        x_safe = min(p[0], xp)
    if p[0] > x_safe + 1e-3:
        _drive(run, x_safe - p[0], "back_up")
    if abs(rc.base_pose()[1] - by) > 1e-3:
        _slide(run, x_safe, by, "slide")
    if xp > rc.base_pose()[0] + 1e-3:
        _drive(run, xp - rc.base_pose()[0], "to_pick")
    bp = rc.base_pose()

    # ---- feeder pad and one arm plan for the whole cycle, over the pick options
    x_place_rel = final_tcp[0] - push - bx
    place_rels = []
    if lift_over:
        if PUSH - push > 1e-3:
            place_rels.append(np.array([x_place_rel, rel_carry[1], rel_carry[2]]))
        place_rels.append(np.array([x_place_rel, rel_carry[1], zb + CARRY_LIFT + tcp_dz_bottom]))
    place_rels.append(np.array([x_place_rel, rel_carry[1], zb + 0.004 + tcp_dz_bottom]))
    place_rels.append(np.array([x_place_rel + push + OVERSHOOT, rel_carry[1], zb + 0.004 + tcp_dz_bottom]))
    normal = mat[:, 2]
    plan, last = None, None
    for rx, bag_cx_rel, pad_cx_rel in picks:
        set_pad(scene, rc, bp[0] + pad_cx_rel, y_pick)
        bag_pos = (bp[0] + bag_cx_rel, y_pick, PAD_TOP + ez / 2 + 0.003)
        scene.spawn(k, pos=bag_pos, quat=t["quat"])
        sync_mocap(rc)
        pick_tcp = np.array([bp[0] + rx, y_pick, z_pick_tcp])
        pre = pick_tcp - normal * APPROACH
        if face == "top":
            pre = pick_tcp + np.array([0.0, 0.0, max(0.015, min(APPROACH, H - 0.40 - pick_tcp[2]))])
        grip = pick_tcp - normal * 0.001
        lift_pt = grip + np.array([0.0, 0.0, PICK_LIFT])
        try:
            hold = _VirtualHold(rc, bag_body, mat, tcp_rel, t["quat"], (ex, ey, ez))
            plan = plan_branch(
                rc,
                table,
                H,
                mat,
                face,
                payload,
                bp,
                (bx, by),
                rel_carry,
                [lift_pt, grip, pre],
                place_rels,
                rc._arm_setpoint(),
                bag_body,
                hold,
            )
            break
        except PlanError as e:
            last = e
    if plan is None:
        set_pad(scene, rc, -30.0, 0.0)
        scene.park(k)
        mujoco.mj_forward(scene.model, scene.data)
        raise last
    run.step(0.4, phase="spawn")
    info["pick_dx"] = float(rx)
    rp = plan["route_pre"]
    if isinstance(rp, tuple) and rp[0] == "hub":
        _follow_route(run, rp[1], H, "to_hub")
        for pt in rp[2]:
            _tcp_line(run, pt, mat, H, MID, ignore=(bag_body,), phase="pre_grasp_line")
        _follow_route(run, rp[3], H, "pre_grasp")
        info["route_pre"] = "hub"
    elif isinstance(rp, tuple):
        for i, pt in enumerate(rp[1]):
            _tcp_line(run, pt, mat, H, MID, ignore=(bag_body,), phase="pre_grasp_line")
        _follow_route(run, rp[2], H, "pre_grasp")
        info["route_pre"] = "cartesian"
    else:
        _follow_route(run, rp, H, "pre_grasp")
        info["route_pre"] = f"joint, {len(rp)} points"
    rc.tare_ft()
    sink = (PAD_TOP + ez / 2 + 0.003) - float(scene.data.xpos[bag_body][2])
    if abs(sink) > 0.002:
        # soft bags settle into the pad, so the grip goes where the face really is
        grip = grip - np.array([0.0, 0.0, sink])
        lift_pt = lift_pt - np.array([0.0, 0.0, sink])
        info["pad_sink"] = float(sink)
    _tcp_line(run, grip, mat, H, SLOW, ignore=(bag_body,), phase="approach")
    # vacuum per bag material, times the plate area on the bag face
    rc.suction(True, level=PL.grip_level(bag, mat, tcp_rel, (ex, ey, ez)))
    run.step(0.4, phase="grip")
    if not rc.suction_in_contact():
        raise PlanError("suction found no contact")
    rc.attach(bag_body)
    rc.set_payload(bag.mass, payload[1], ramp=0.6)
    _tcp_line(run, lift_pt, mat, H, SLOW, payload=payload, phase="lift")
    set_pad(scene, rc, -30.0, 0.0)
    run.step(0.2)
    info["payload_estimate"] = rc.estimate_payload_mass()

    # ---- move to the carry pose
    carry_tcp = np.array([bp[0] + rel_carry[0], bp[1] + rel_carry[1], rel_carry[2]])
    if plan["route_lift_carry"] is None:
        try:
            _tcp_line(run, carry_tcp, mat, H, MID, payload=payload, check_bag=True, phase="to_carry")
        except PlanError:
            route = joint_route(rc, rc._arm_setpoint(), plan["q_carry"], H, held_body=bag_body)
            if route is None:
                raise
            _follow_route(run, route, H, "to_carry")
    elif isinstance(plan["route_lift_carry"], tuple):
        # waypoints planned at the nominal pick height: shift them by the
        # pad sink, except the carry pose itself
        wps = plan["route_lift_carry"][1]
        sink = info.get("pad_sink", 0.0)
        for i, wp in enumerate(wps):
            wp = np.array(wp, float)
            if i < len(wps) - 1:
                wp[2] -= sink
            _tcp_line(
                run,
                wp,
                mat,
                H,
                MID,
                payload=payload,
                check_bag=True,
                phase="to_carry" if i == len(wps) - 1 else "to_carry_via",
            )
    else:
        route = joint_route(rc, rc._arm_setpoint(), plan["q_lift"], H, held_body=bag_body)
        route = (route or []) + list(plan["route_lift_carry"])
        _follow_route(run, route, H, "to_carry")

    # ---- drive to the stand pose
    _drive(run, bx - rc.base_pose()[0], "carry")
    run.step(0.3)
    sp = rc.base_pose()
    tcp_now = rc._fk_tcp(rc._arm_setpoint())[0]
    # ---- lower, place, push (the lines checked in plan_branch)
    x_place = final_tcp[0] - push
    if lift_over:
        if PUSH - push > 1e-3:
            _tcp_line(
                run, np.array([x_place, tcp_now[1], tcp_now[2]]), mat, H, SLOW, payload=payload, phase="over_front"
            )
        _tcp_line(
            run,
            np.array([x_place, tcp_now[1], zb + CARRY_LIFT + tcp_dz_bottom]),
            mat,
            H,
            SLOW,
            payload=payload,
            phase="lower",
        )
    place = np.array([x_place, tcp_now[1], zb + 0.004 + tcp_dz_bottom])
    _tcp_line(run, place, mat, H, SLOW, payload=payload, phase="place")
    rc.set_payload(0.0, payload[1], ramp=0.5)
    run.step(0.6, phase="unload")
    push_to = place + np.array([push + OVERSHOOT, 0.0, 0.0])
    _tcp_line(run, push_to, mat, H, SLOW, phase="push")
    run.step(0.3)
    rc.suction(False)
    rc.detach()
    run.step(0.5, phase="release")
    # ---- retract the plate, fold the arm, back off
    if face == "side":
        back = push_to - np.array([0.06, 0.0, 0.0])
        _tcp_line(run, back, mat, H, MID, ignore=(bag_body,), phase="retract")
    else:
        up = min(0.05, max(0.0, H - 0.35 - push_to[2]))
        p1 = push_to + np.array([0.0, 0.0, up])
        if up > 0.005:
            _tcp_line(run, p1, mat, H, SLOW, ignore=(bag_body,), phase="retract_up")
        _tcp_line(run, p1 - np.array([0.10, 0.0, 0.0]), mat, H, MID, ignore=(bag_body,), phase="retract")
    _drive(run, -0.15, "back_off")
    try:
        fold(run, table, H, min_x=x_min_base)
    except PlanError as e:
        info["fold"] = f"skipped: {e}"
    run.step(0.4, phase="settle")
    info["stand_reached"] = (float(sp[0]), float(sp[1]))


# ===========================================================================
# execute(): every free-space arm move is planned with RRT-Connect
# (holdfast.sim.motion). Straight TCP lines are used only for the short
# approach, lift, lowering, push and retreat moves. The whole cycle is planned
# before anything moves, over the planned grip and stand pose, the other grip
# face and a few other stand poses. If none of them works, the scripted cycle
# above runs.
# ===========================================================================
BAG_PLAN_TIME = None  # optional wall-clock cap on all planning for one bag (s), off
BAG_PLAN_CHECKS = 800_000  # validity checks for all planning of one bag
RRT_BUDGETS = (30_000, 60_000)  # checks of one RRT query and of its retry from a new seed
# Heights of the belt end top for a pick. A belt loader can lower its belt
# end. A tall bag in a top grip under a low ceiling cannot be lifted from the
# 0.20 m belt end, because the wrist above the plate meets the ceiling. Then
# the belt end comes down. Side grips keep the 0.20 m belt end (the wrist
# works below the plate there).
PICK_PAD_TOPS = (PAD_TOP, 0.14, 0.08)
PICK_DX_ORDER = (0.20, 0.15, 0.25, 0.10, 0.30, 0.40, 0.05, 0.0)  # pick x past the carry x (m), in order
PICK_DX_ORDER_LOW = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)  # the same with a lowered belt end
PUSH_FORCE = 250.0  # N, the push stops when the plate presses harder than this
PUSH_RATIO = 0.90  # or when a joint asks for this share of its torque limit
SLIP_ABORT = 0.035  # m, the cycle stops if the bag slid this far on the plate after the lift
MAX_PICKS = 3  # pick positions on the pad tried per stand pose
MAX_LIFT = 2  # arm solutions at the lift pose tried per pick
MAX_PLACE = 3  # arm solutions at the carry pose kept per stand pose
BACK_OFF = 0.15  # base retreat after the release (m)
FOLD_BACK = 0.30  # base retreat before a new fold attempt (m)
READY_DX = 0.70  # m, TCP of the ready pose this far ahead of the base center
# s, the arm waits this long after the grip while the payload compensation
# ramps up (0.6 s) before it lifts. A lift that starts during the ramp tips
# the plate by up to 1 degree, and a grip whose plate crosses the top face
# then peels off along one plate edge.
PAYLOAD_SETTLE = 0.7
CROSS_SPEED = 0.10  # m/s, fastest bag corner on the carry move of a crossing top grip


def _ready_target(rc, H):
    """TCP position of the ready pose in the world and relative to the base."""
    p = rc.base_pose()
    rel = np.array([READY_DX, 0.0, min(0.62, H - 0.42)])
    return np.array([p[0] + rel[0], p[1], rel[2]]), rel


def stand_candidates(scene: Scene, t: dict):
    """Candidate (face, base x, base y, label) tuples in the order they are
    tried: the planned grip and stand pose first, then the other grip face,
    then a few other stand poses: 0.10 m and 0.20 m further back, 0.15 m to
    either side (on the floor), and 0.05 m closer. A lean pose keeps its
    rolled side grip."""
    face0 = t["face"]
    other = "top" if face0 == "side" else "side"
    bx0, by0 = map(float, t["stand"])
    ymax = scene.hold.floor_width / 2 - BASE.width / 2 - 0.01
    out = [
        (face0, bx0, by0, "planned"),
        (other, bx0, by0, "other face"),
        (face0, bx0 - 0.10, by0, "back 0.10"),
        (other, bx0 - 0.10, by0, "other face, back 0.10"),
    ]
    if t.get("lean"):
        # a lean pose is placed with the rolled side grip only
        out = [c for c in out if c[0] == face0]
    for dy in (0.15, -0.15):
        y = float(np.clip(by0 + dy, -ymax, ymax))
        if abs(y - by0) > 0.05:
            out.append((face0, bx0, y, f"y {y - by0:+.2f}"))
    out += [(face0, bx0 - 0.20, by0, "back 0.20"), (face0, bx0 + 0.05, by0, "forward 0.05")]
    seen, res = set(), []
    for c in out:
        key = (c[0], round(c[1], 3), round(c[2], 3))
        if key not in seen:
            seen.add(key)
            res.append(c)
    return res


# Other grip points of a top grip, as distances (m) toward the door from the
# grip of grip_geometry. Near an end wall the wrist of a top grip sits over the
# wall side of the plate and can touch the wall at the end of the push. A grip
# point closer to the door keeps it clear. The TCP stays GRIP_SHIFT_KEEP inside
# the near edge of the top face, and the payload, envelope and grip checks
# (with the smaller contact area, payload.contact_frac) decide the rest.
GRIP_SHIFTS = (0.04, 0.08, 0.12)
GRIP_SHIFT_KEEP = 0.05


def plate_crosses(mat, tcp, size) -> bool:
    """True when a top grip (plate axes mat, TCP tcp relative to the bag
    bottom center, oriented bag size in m) crosses the top face: the plate
    sticks out over one pair of face edges while the face sticks out past the
    plate on the other pair. The foam then holds on a strip that is shorter
    than the plate, and the bag can peel off along one plate edge after the
    lift when the plate tips by about one degree."""
    hx, hy = PL.gripper_spec().plate_size
    Rm = np.abs(mat)
    half = Rm[:, 0] * hx / 2 + Rm[:, 1] * hy / 2
    ex, ey = float(size[0]), float(size[1])
    out = [
        tcp[0] - half[0] < -ex / 2 - 1e-6 or tcp[0] + half[0] > ex / 2 + 1e-6,
        tcp[1] - half[1] < -ey / 2 - 1e-6 or tcp[1] + half[1] > ey / 2 + 1e-6,
    ]
    inside = [half[0] * 2 < ex - 1e-6, half[1] * 2 < ey - 1e-6]
    return bool((out[0] and inside[1]) or (out[1] and inside[0]))


def _crossing_top(size) -> bool:
    """True when the top grip of grip_geometry crosses the top face and a
    side grip has its whole plate on the door-facing face, where it seals on
    the whole plate."""
    mat, tcp, _ = grip_geometry("top", size)
    if not plate_crosses(mat, tcp, size):
        return False
    ms, ts, _ = grip_geometry("side", size)
    return PL.contact_frac(ms, ts, size) >= 0.999


def cycle_candidates(scene: Scene, k: int, t: dict):
    """(face, base x, base y, label, grip shift) in the order plan_cycle
    tries them: the stand candidates with the planned grip, then the top grip
    candidates again with the plate moved toward the door (GRIP_SHIFTS)."""
    base = [(f, bx, by, lab, 0.0) for f, bx, by, lab in stand_candidates(scene, t)]
    if t.get("lean"):
        return base
    size = t["size"]
    if t["face"] == "top" and _crossing_top(size):
        # the side grip seals on its whole plate here, the top grip does not
        base = [c for c in base if c[0] == "side"] + [c for c in base if c[0] != "side"]
    ex = float(size[0])
    tcp_x = float(grip_geometry("top", size)[1][0])
    if grip_at_face(scene, k, "top", size, t["quat"])[4]:
        return base  # a curved top face keeps its grip point
    out = list(base)
    for sh in GRIP_SHIFTS:
        if tcp_x - sh < -(ex / 2 - GRIP_SHIFT_KEEP):
            break
        out += [
            (f, bx, by, f"{lab}, grip {100 * sh:.0f} cm to the door", sh) for f, bx, by, lab, _ in base if f == "top"
        ]
    return out


def _geometry(
    scene: Scene, k: int, t: dict, face: str, bx: float, by: float, H: float, grip_shift: float = 0.0
) -> dict:
    """Grip, payload and every TCP target of one cycle for one grip face and
    stand pose (world frame, base at the stand pose). grip_shift moves the
    plate of a top grip this far toward the door on the top face (see
    GRIP_SHIFTS)."""
    m = scene.model
    bag = scene.bags[k]
    bag_body = int(scene.bag_body[k])
    ex, ey, ez = t["size"]
    cx, cy, cz = t["center"]
    zb = float(t["zb"])
    lean = bool(t.get("lean"))
    # The bag lies on the pad in quat_pick. That is its planned pose, except
    # for a lean pose, which lies flat on the pad and is rolled by phi about
    # the plate normal (+x) during the carry.
    q_pick = t["quat_pick"] if lean else t["quat"]
    # the plate meets the real surface of the bag, not its box face
    mat, tcp_rel, com_tool, gap, curved = grip_at_face(scene, k, face, (ex, ey, ez), q_pick)
    if grip_shift > 0.0:
        # another grip point on the same flat top face: the plate moves toward
        # the door, the payload terms follow it
        tcp_rel = np.asarray(tcp_rel, float) - np.array([grip_shift, 0.0, 0.0])
        com_tool = mat.T @ (np.array([0.0, 0.0, ez / 2]) - tcp_rel)
    mat_pick = mat
    tcp_dz = float(tcp_rel[2])
    tcp_dx_bag = float(tcp_rel[0])
    # the planner does not know the true center of mass before the lift, so
    # its checks take the worst CoM in the CoM box around the box center
    # (holdfast.robot.payload.com_half_tool)
    payload_plan = (float(bag.mass), tuple(com_tool), tuple(PL.com_half_tool(mat, (ex, ey, ez))))
    held = M.held_from_grip(m, bag_body, mat, tcp_rel, q_pick, (ex, ey, ez))
    carry_bottom = max(t["carry_bottom"], zb + CARRY_LIFT)
    lift_over = carry_bottom > zb + CARRY_LIFT + 0.01
    push = PUSH
    if lean:
        # Rolled side grip: the plate turns about its normal by the roll, so
        # the TCP sits on the rolled face. The bag comes in 7 cm short of its
        # pose and 2.5 cm over it, goes down into the floor corner against
        # the wall and is pushed to seat, as a flat bag is.
        Rr = _rot_x(t["phi"])
        mat = Rr @ mat_pick
        final_tcp = np.asarray(t["center"], float) + Rr @ (tcp_rel - np.array([0.0, 0.0, ez / 2]))
        lift_over = False
        x_place = final_tcp[0] - push
        carry = final_tcp + np.array([-PUSH, 0.0, carry_bottom - zb])
        place_pts = [("place", final_tcp + np.array([-push, 0.0, 0.004]), SLOW)]
        push_to = final_tcp + np.array([OVERSHOOT, 0.0, 0.004])
    else:
        final_tcp = np.array([cx + tcp_dx_bag, cy, zb + tcp_dz])
        if lift_over:
            slack = 0.02
            if "cell" in t:
                slack = (cx - ex / 2) - t["cell"][0] * 0.05
            push = float(np.clip(slack - 0.005, 0.0, PUSH))
        x_place = final_tcp[0] - push
        carry = np.array([final_tcp[0] - PUSH, cy, carry_bottom + tcp_dz])
        place_pts = []
        if lift_over:
            if PUSH - push > 1e-3:
                place_pts.append(("over_front", np.array([x_place, cy, carry[2]]), SLOW))
            place_pts.append(("lower", np.array([x_place, cy, zb + CARRY_LIFT + tcp_dz]), SLOW))
        place_pts.append(("place", np.array([x_place, cy, zb + 0.004 + tcp_dz]), SLOW))
        push_to = np.array([x_place + push + OVERSHOOT, cy, zb + 0.004 + tcp_dz])
    if face == "side":
        retreats = [[("retract", push_to - np.array([0.06, 0.0, 0.0]), MID)]]
    else:
        room = max(0.0, H - 0.35 - push_to[2])
        retreats = []
        for up in sorted({round(min(0.05, room), 4), round(min(0.02, room), 4)}, reverse=True):
            p1 = push_to + np.array([0.0, 0.0, up])
            opt = [("retract_up", p1, SLOW)] if up > 0.005 else []
            opt.append(("retract", p1 - np.array([0.10, 0.0, 0.0]), MID))
            retreats.append(opt)
    offsets = []
    for opt in retreats:
        prev, rel = push_to, []
        for phase, pt, speed in opt:
            rel.append((phase, pt - prev, speed))
            prev = pt
        offsets.append(rel)
    crossing = face == "top" and not lean and plate_crosses(mat_pick, tcp_rel, (ex, ey, ez))
    return dict(
        face=face,
        stand=(float(bx), float(by)),
        grip_shift=float(grip_shift),
        crossing=crossing,
        mat=mat,
        mat_pick=mat_pick,
        tcp_rel=tcp_rel,
        tcp_dz=tcp_dz,
        retreat_offsets=offsets,
        tcp_dx_bag=tcp_dx_bag,
        lever=ex / 2 if face == "side" else ez / 2,
        payload_ctrl=(float(bag.mass), tuple(com_tool)),
        payload_plan=payload_plan,
        held=held,
        carry=carry,
        place_pts=place_pts,
        push=push,
        push_to=push_to,
        retreats=retreats,
        lift_over=lift_over,
        bag_body=bag_body,
        face_gap=gap,
        curved=curved,
        lean=lean,
    )


def _fam(bp, pos):
    """Filter that keeps the IK solutions of the working arm branch for a TCP
    at pos with the base at bp."""
    dx, dy = float(pos[0] - bp[0]), float(pos[1] - bp[1])
    return lambda q: R.in_family(q, dx, dy)


def _place_options(world: M.ArmWorld, g: dict, t: dict, table, q_ref, offset=(0.0, 0.0)):
    """Arm solutions at the carry pose (at the stand pose) whose lowering,
    push, retreat and back-off all pass the checks. The carry pose is also
    the pose the arm keeps while the base drives in.

    offset (dy, dz) moves the carry pose sideways and up, so that the bag
    travels clear of the bags beside and under its corridor. Then the bag
    first moves back over its slot (align) and down to the planned carry
    pose before the planned lowering. Returns (options, reason of the last
    failure)."""
    bx, by = g["stand"]
    mat = g["mat"]
    bag_body = g["bag_body"]
    dy, dz = (float(v) for v in offset)
    carry = np.asarray(g["carry"], float) + np.array([0.0, dy, dz])
    pre_pts = []
    if abs(dy) > 1e-9:
        pre_pts.append(("align", np.asarray(g["carry"], float) + np.array([0.0, 0.0, dz]), SLOW))
    if dz > 1e-9:
        pre_pts.append(("down", np.asarray(g["carry"], float), SLOW))
    world.setup(base=(bx, by), held=g["held"], payload=g["payload_plan"], pad_away=True)
    rel = carry - np.array([bx, by, 0.0])
    seeds = _seeds(table, None, by, rel, g["face"]) + [q_ref]
    sols = world.ik(carry, mat, seeds, family=_fam((bx, by), carry), n_keep=MAX_PLACE)
    sols = [M.unwrap_near(q, q_ref, world.lo, world.hi) for q in sols]
    why = "" if sols else f"no arm pose at the carry pose ({world.last_reason or 'IK'})"
    out = []
    for q_pp in sols:
        world.setup(base=(bx, by), held=g["held"], payload=g["payload_plan"], pad_away=True, bag_tol=M.BAG_TOL_PLACE)
        q, paths, ok = q_pp, [], True
        for phase, pt, speed in pre_pts + list(g["place_pts"]):
            pth = world.line(q, pt, mat)
            if pth is None:
                ok, why = False, f"{phase} line ({world.last_reason})"
                break
            paths.append((phase, pth, speed))
            q = pth[-1]
        if not ok:
            continue
        # The bag slides on its support and seats on its neighbor, so the push
        # checks the arm only. The payload is ramped out before the push.
        world.setup(base=(bx, by), held=g["held"], pad_away=True, check_held=False)
        push = world.line(q, g["push_to"], mat)
        if push is None:
            why = f"push line ({world.last_reason})"
            continue
        # Retreat with the bag at its target, then the base backs off.
        world.setup(base=(bx, by), pad_away=True, ignore=(bag_body,), bag_poses=[(bag_body, t["center"], t["quat"])])
        ret = None
        for oi, opt in enumerate(g["retreats"]):
            qq, pp, okr = push[-1], [], True
            for phase, pt, speed in opt:
                pth = world.line(qq, pt, mat)
                if pth is None:
                    okr = False
                    break
                pp.append((phase, pth, speed))
                qq = pth[-1]
            if okr and world.drive_ok(qq, bx, bx - BACK_OFF, by):
                ret = (pp, qq, g["retreat_offsets"][oi])
                break
        if ret is None:
            why = f"retreat ({world.last_reason})"
            continue
        out.append(
            dict(
                q_pp=q_pp,
                place=paths,
                push=push,
                retreat=ret[0],
                q_ret=ret[1],
                retreat_offsets=ret[2],
                carry=carry,
                offset=(dy, dz),
            )
        )
    return out, why


# Carry pose offsets (dy, dz) in m, tried when the base cannot drive in with
# the bag clear of its neighbors (see _drive_places).
CARRY_OFFSETS = ((0.0, 0.02), (0.0, 0.04), (0.03, 0.0), (-0.03, 0.0), (0.03, 0.02), (-0.03, 0.02))


def _drive_places(world: M.ArmWorld, g: dict, t: dict, table, q_now, places, xp: float, cache: dict):
    """Place options whose carry drive from the pick base x to the stand pose
    keeps the carried bag clear: no more than BAG_TOL of penetration with
    anything, as on every other carry move. A drive that only passes with the
    placing tolerance lets the bag scrape along a neighbor for the whole
    drive, which turns the wrist and drags the bag off its line. So the carry
    pose offsets are tried first, and the placing tolerance is accepted only
    when no offset gives a clear drive. Returns (places, strict), where strict
    is False when only the placing tolerance passed."""
    bx, by = g["stand"]

    def drives(pls, tol):
        world.setup(base=(xp, by), held=g["held"], payload=g["payload_plan"], pad_away=True, bag_tol=tol)
        return [pl for pl in pls if world.drive_ok(pl["q_pp"], xp, bx, by)]

    strict = drives(places, M.BAG_TOL)
    if strict:
        return strict, True
    if "offsets" not in cache:
        cache["offsets"] = []
        for off in CARRY_OFFSETS:
            cache["offsets"] += _place_options(world, g, t, table, q_now, offset=off)[0]
    strict = drives(cache["offsets"], M.BAG_TOL)
    if strict:
        return strict, True
    return drives(places, M.BAG_TOL_PLACE), False


def _pick_options(scene: Scene, k: int, t: dict, g: dict, table, pad_top: float = PAD_TOP):
    """Pick positions on the pad (as in the scripted cycle) and the pick base
    x, for a belt end top at pad_top (m). Returns (picks, base x, pick y,
    reason): picks are (TCP x, bag center x, pad center x) relative to the
    base, and reason is empty unless picks is empty."""
    bag = scene.bags[k]
    hold = scene.hold
    face = g["face"]
    ex, ey, ez = t["size"]
    cy = float(t["center"][1])
    bx, by = g["stand"]
    hw_pad = float(hold.half_width_at(pad_top))
    y_pick = float(np.clip(cy, -(hw_pad - ey / 2 - 0.03), hw_pad - ey / 2 - 0.03))
    front = BASE.length / 2
    z_pick_tcp = pad_top + g["tcp_dz"]
    rel_x = float(g["carry"][0] - bx)
    picks, rejected = [], []
    # With a lowered belt end the pick right behind the carry pose comes
    # first: the carry move is then a short straight line, which keeps the arm
    # in one branch under the ceiling.
    order = PICK_DX_ORDER if pad_top == PAD_TOP else PICK_DX_ORDER_LOW
    for ddx in order:
        rx = rel_x + ddx
        bag_cx_rel = rx - g["tcp_dx_bag"]
        if bag_cx_rel - ex / 2 < front + 0.02:
            continue
        if face == "side":
            overhang = max(0.0, min(0.05, ex / 2 - 0.06))
            pad_cx_rel = bag_cx_rel - ex / 2 + overhang + PAD_SIZE[0]
        else:
            pad_cx_rel = max(bag_cx_rel, front + PAD_SIZE[0] + 0.01)
        if abs(pad_cx_rel - bag_cx_rel) > PAD_SIZE[0] - 0.05:
            continue
        opt = (rx, bag_cx_rel, pad_cx_rel)
        kw = dict(vacuum=PL.plan_vacuum(bag))  # vacuum of the bag material
        if face == "side":
            kw["plate_h"] = PL.plate_h_side(t["size"])
        if table is not None and not bool(table.ok(face, by, rx, y_pick - by, z_pick_tcp, bag.mass, g["lever"], **kw)):
            rejected.append(opt)
            continue
        picks.append(opt)
    # the table is a 5 cm grid: if it rejects every pick, the direct checks decide
    if not picks:
        picks = rejected
    if not picks:
        return [], None, y_pick, "no pick pose on the pad"
    far_rel = max(max(b + ex / 2, pc + PAD_SIZE[0]) for _, b, pc in picks)
    far_rel = max(far_rel, rel_x - g["tcp_dx_bag"] + ex / 2) + max(OUT_AND_BACK)
    xp = pick_base_x(bx, free_x(scene, k), far_rel)
    if xp < -hold.bay_length + BASE.length / 2 + 0.03:
        return [], None, y_pick, "no free floor to pick the bag"
    return picks, float(xp), y_pick, ""


def _approach_drive_ok(world: M.ArmWorld, scene: Scene, k: int, q_now, p_now, xp, by) -> bool:
    """The folded arm stays clear while the base backs up, slides and drives
    to the pick pose (before the bag arrives on the pad)."""
    world.setup(pad_away=True, bag_poses=[(int(scene.bag_body[k]), scene.park_pos(k), (1, 0, 0, 0))])
    x_safe = min(float(p_now[0]), xp)
    if not world.drive_ok(q_now, float(p_now[0]), x_safe, float(p_now[1])):
        return False
    n = max(1, int(math.ceil(abs(by - p_now[1]) / 0.03)))
    for y in np.linspace(float(p_now[1]), by, n + 1):
        world.set_base(x_safe, y)
        if not world.ok(q_now):
            return False
    return world.drive_ok(q_now, x_safe, xp, by)


def _shift_paths(plan: dict, shift, lo, hi, keys):
    """Add a 2 pi joint shift to the stored joint paths of plan under keys
    (the same arm poses). Returns False when a shifted path leaves the joint
    limits lo and hi."""
    if shift is None or not np.any(np.abs(shift) > 1e-9):
        return True
    for key in keys:
        val = plan[key]
        if isinstance(val, np.ndarray):
            plan[key] = val + shift
        elif isinstance(val, list):
            plan[key] = [(ph, pth + shift, sp) for ph, pth, sp in val]
        elif isinstance(val, M.PlanResult):
            val.path = val.path + shift
    for key in keys:
        val = plan[key]
        arrs = (
            [val] if isinstance(val, np.ndarray) else ([p for _, p, _ in val] if isinstance(val, list) else [val.path])
        )
        for a in arrs:
            if (np.atleast_2d(a) < lo - 1e-9).any() or (np.atleast_2d(a) > hi + 1e-9).any():
                return False
    return True


def _line_carry(world: M.ArmWorld, q_l, lift_pt, g: dict, places, max_dq: float = 0.05):
    """Staged carry move: straight TCP lines from the lift pose to the carry
    pose (straight, or first across at the lift height and then down, or
    first down and then across), with the plate orientation kept. The last
    point must meet one of the place options in the same arm branch. Returns
    a PlanResult or None. Call it with the world set up for the carry."""
    lift_pt = np.asarray(lift_pt, float)
    c0 = world.n_checks
    routes = []
    for pl in places:
        # the carry pose relative to the base, with the base at the pick pose
        carry = np.asarray(pl.get("carry", g["carry"]), float) + np.array([world.base[0] - g["stand"][0], 0.0, 0.0])
        for wps in (
            [carry],
            [np.array([carry[0], carry[1], lift_pt[2]]), carry],
            [np.array([lift_pt[0], lift_pt[1], carry[2]]), carry],
        ):
            if not any(all(np.allclose(a, b) for a, b in zip(wps, r)) for r in routes if len(r) == len(wps)):
                routes.append(wps)
    for wps in routes:
        q, pts = np.asarray(q_l, float), [np.asarray(q_l, float)]
        for wp in wps:
            pth = world.line(q, wp, g["mat"])
            if pth is None:
                pts = None
                break
            pts += list(pth[1:])
            q = pth[-1]
        if pts is None:
            continue
        for j, pl in enumerate(places):
            goal = M.unwrap_near(pl["q_pp"], q, world.lo, world.hi)
            if np.max(np.abs(goal - q)) > max_dq or not world.edge_ok(q, goal):
                continue
            pts.append(goal)
            path = M.shortcut(world, pts, np.random.default_rng(0), 0)
            mode, out = M.executable(world, path, M.smooth(world, path, 6))
            res = M.PlanResult(
                ok=True,
                path=out,
                mode="line " + mode,
                checks=world.n_checks - c0,
                raw_len=M._poly_len(pts),
                len=M._poly_len(list(out)),
                goal_index=j,
                goal_shift=goal - pl["q_pp"],
            )
            return res
    return None


def _plan_picks(
    scene: Scene,
    rc: RobotController,
    world: M.ArmWorld,
    k: int,
    t: dict,
    g: dict,
    table,
    picks,
    xp: float,
    y_pick: float,
    pad_top: float,
    places,
    q_now,
    rrt,
    over,
    cand_why,
    lvl: str = "",
    seed_base: int = 0,
    paired_only: bool = False,
):
    """The pick part of plan_cycle for one grip, stand pose and belt end
    height: lift and approach lines at the pad, the carry path S2 (bag on the
    plate) and the path S1 from the folded arm to the pre-grasp. Returns
    (plan or None, lift_found): lift_found tells whether any arm pose reached
    the lift pose. With paired_only only the lift poses in the arm branch of
    a place option are tried, so the carry needs no change of branch under
    the ceiling."""
    H = float(scene.hold.height)
    face = g["face"]
    bx, by = g["stand"]
    bag_body = g["bag_body"]
    ex, ey, ez = t["size"]
    lift_found = False
    for pi, pk in enumerate(picks[:MAX_PICKS]):
        if over():
            break
        rx, bag_cx_rel, pad_cx_rel = pk
        mat_pk, q_bag = g["mat_pick"], _pick_quat(t)
        pad_xy = (xp + pad_cx_rel, y_pick)
        bag_pos = (xp + bag_cx_rel, y_pick, pad_top + ez / 2 + 0.003)
        pick_tcp = np.array([xp + rx, y_pick, pad_top + g["tcp_dz"]])
        set_pad(scene, rc, *pad_xy, top=pad_top)
        scene.spawn(k, pos=bag_pos, quat=q_bag)
        normal = mat_pk[:, 2]
        pre = pick_tcp - normal * APPROACH
        if face == "top":
            pre = pick_tcp + np.array([0.0, 0.0, max(0.015, min(APPROACH, H - 0.40 - pick_tcp[2]))])
        grip = pick_tcp - normal * 0.001
        lift_pt = grip + np.array([0.0, 0.0, PICK_LIFT])
        world.setup(base=(xp, by), held=g["held"], payload=g["payload_plan"])
        # one lift solution per carry solution, seeded from it, so that the
        # two ends of the carry path sit in the same arm branch
        fam = _fam((xp, by), lift_pt)
        lifts, pair = [], []
        for j, pl in enumerate(places):
            sol = world.ik(lift_pt, mat_pk, [pl["q_pp"]], family=fam, n_keep=1)
            if sol and not any(np.max(np.abs(sol[0] - q)) < 0.05 for q in lifts):
                lifts.append(M.unwrap_near(sol[0], pl["q_pp"], world.lo, world.hi))
                pair.append(j)
        seeds = _seeds(table, None, by, lift_pt - np.array([xp, by, 0.0]), face) + [q_now]
        for q in world.ik(lift_pt, mat_pk, seeds, family=fam, n_keep=MAX_LIFT):
            if len(lifts) >= MAX_LIFT + 1:
                break
            if not any(np.max(np.abs(M.wrap(q - q2))) < 0.05 for q2 in lifts):
                lifts.append(M.unwrap_near(q, q_now, world.lo, world.hi))
                pair.append(None)
        if not lifts:
            cand_why.append(lvl + f"pick {pi}: no arm pose at the lift ({world.last_reason or 'IK'})")
            continue
        lift_found = True
        for li, q_l in enumerate(lifts):
            if over():
                break
            if paired_only and pair[li] is None:
                continue
            world.setup(base=(xp, by), held=g["held"], payload=g["payload_plan"], held_ignore=(world.pad_body,))
            lift_rev = world.line(q_l, grip, mat_pk)
            if lift_rev is None:
                cand_why.append(lvl + f"pick {pi}.{li}: lift line ({world.last_reason})")
                continue
            world.setup(base=(xp, by), ignore=(bag_body,))
            appr_rev = world.line(lift_rev[-1], pre, mat_pk)
            if appr_rev is None:
                cand_why.append(lvl + f"pick {pi}.{li}: approach line ({world.last_reason})")
                continue
            sd = (seed_base + pi * 31 + li * 7 + int(round(100 * pad_top)) * 101) % (2**31)
            q_s2 = q_l
            # S2: from the lift pose down to the carry pose, bag on the plate,
            # pad gone
            world.setup(
                base=(xp, by),
                held=g["held"],
                payload=g["payload_plan"],
                pad_away=True,
                tilt=M.carry_tilt(g["mat_pick"]),
            )
            goals = [pl["q_pp"] for pl in places]
            s2 = None
            if not any(world.edge_ok(q_l, M.unwrap_near(q, q_l, world.lo, world.hi)) for q in goals):
                # no straight joint move: straight TCP lines before the random search
                s2 = _line_carry(world, q_l, lift_pt, g, places)
            if s2 is None and pair[li] is not None and len(places) > 1:
                s2 = rrt(q_s2, [goals[pair[li]]], sd)
                if s2.ok:
                    s2.goal_index = pair[li]
            if s2 is None or not s2.ok:
                s2 = rrt(q_s2, goals, sd + 2)
            if not s2.ok:
                cand_why.append(lvl + f"pick {pi}.{li}: carry path ({s2.reason})")
                continue
            pl = places[s2.goal_index]
            plan = dict(
                face=face,
                stand=(bx, by),
                pick_base=(xp, by),
                pad_top=float(pad_top),
                pad_xy=pad_xy,
                bag_pos=bag_pos,
                mat_pick_w=mat_pk,
                grip=grip,
                lift_pt=lift_pt,
                pre=pre,
                approach=appr_rev[::-1].copy(),
                lift=lift_rev[::-1].copy(),
                s2=s2,
                place=list(pl["place"]),
                push=pl["push"],
                retreat=list(pl["retreat"]),
                retreat_offsets=pl["retreat_offsets"],
                g=g,
                pick_index=pi,
            )
            if not _shift_paths(plan, s2.goal_shift, world.lo, world.hi, ("place", "push", "retreat")):
                cand_why.append(lvl + f"pick {pi}.{li}: joint range after unwrap")
                continue
            # S1: from the folded arm to the pre-grasp, bag on the pad. If the
            # folded arm itself overlaps a tall bag on the pad, the belt end
            # delivers the bag once the arm waits at the pre-grasp.
            world.setup(base=(xp, by))
            plan["spawn_after_s1"] = False
            if not world.ok(q_now):
                world.setup(base=(xp, by), bag_poses=[(bag_body, scene.park_pos(k), (1.0, 0.0, 0.0, 0.0))])
                plan["spawn_after_s1"] = True
            s1 = rrt(q_now, [plan["approach"][0]], sd + 1)
            if not s1.ok:
                cand_why.append(lvl + f"pick {pi}.{li}: path to the pre-grasp ({s1.reason})")
                continue
            plan["s1"] = s1
            if not _shift_paths(
                plan, s1.goal_shift, world.lo, world.hi, ("approach", "lift", "s2", "place", "push", "retreat")
            ):
                cand_why.append(lvl + f"pick {pi}.{li}: joint range after unwrap")
                continue
            return plan, True
    return None, lift_found


def plan_cycle(
    scene: Scene,
    rc: RobotController,
    world: M.ArmWorld,
    k: int,
    t: dict,
    table,
    seed: int = 0,
    time_cap: float | None = BAG_PLAN_TIME,
    max_checks: int = BAG_PLAN_CHECKS,
    faces=None,
):
    """Plan the whole cycle of bag k for the full target t before anything
    moves, over the candidates of cycle_candidates. Returns (plan, stats):
    the plan holds the grip, the pick, the planned paths and the candidate
    label, and stats the candidates tried, the RRT calls, time (s) and
    validity checks. Raises PlanError with the reason of each candidate when
    nothing works.

    The search is bounded by max_checks validity checks for the whole bag,
    so the result does not depend on how fast the machine is. time_cap (s)
    is an optional extra wall-clock cap, off by default. faces, when given,
    keeps only the candidates with these grip faces."""
    H = float(scene.hold.height)
    q_now = rc._arm_setpoint()
    p_now = rc.base_pose()
    t0 = time.perf_counter()
    c0 = world.n_checks
    stats = dict(tried=[], rrt_calls=0, rrt_time=0.0, rrt_checks=0)
    reasons = []

    def over():
        if world.n_checks - c0 > max_checks:
            return True
        return time_cap is not None and time.perf_counter() - t0 > time_cap

    def rrt(q0, goals, sd):
        """RRT-Connect with retries: a query that runs out of checks is
        tried again from a new random seed with a larger budget, as long as
        the budget of the bag lasts."""
        r = None
        for i, budget in enumerate(RRT_BUDGETS):
            left = max_checks - (world.n_checks - c0)
            if left < 1000:
                break
            r = M.plan(world, q0, goals, seed=sd + 7_000_003 * i, max_checks=min(budget, left))
            stats["rrt_calls"] += 1
            stats["rrt_time"] += r.time
            stats["rrt_checks"] += r.checks
            if r.ok or not r.reason.startswith("no path"):
                break
        if r is None:
            r = M.PlanResult(ok=False, reason="no path within budget")
        return r

    def finish():
        stats["time"] = time.perf_counter() - t0
        stats["checks"] = world.n_checks - c0

    cands = [c for c in cycle_candidates(scene, k, t) if faces is None or c[0] in faces]
    for ci, (face, bx, by, label, shift) in enumerate(cands):
        if over():
            reasons.append("planning budget")
            break
        if bx < -scene.hold.bay_length + BASE.length / 2 + 0.03:
            reasons.append(f"{label}: base off the floor")
            continue
        g = _geometry(scene, k, t, face, bx, by, H, grip_shift=shift)
        # vacuum per bag material, times the plate area on the bag face
        world.grip_level = PL.grip_level(scene.bags[k], g["mat_pick"], g["tcp_rel"], t["size"])
        scene.park(k)
        set_pad(scene, rc, -30.0, 0.0)
        top_carry = carry_top(t)
        if top_carry > H - world.margin:
            # the same for every candidate, and the scripted cycle refuses it too
            finish()
            raise PlanError(
                f"found no plan: slot headroom, the carried bag top is "
                f"{100 * (H - top_carry):.1f} cm under the ceiling, the rule needs "
                f"{100 * world.margin:.0f} cm"
            )
        places, why = _place_options(world, g, t, table, q_now)
        off_cache = {}
        if not places:
            # the carry pose itself may touch a neighbor: try the offsets
            off_cache["offsets"] = [
                pl for off in CARRY_OFFSETS for pl in _place_options(world, g, t, table, q_now, offset=off)[0]
            ]
            places = off_cache["offsets"]
        if not places:
            reasons.append(f"{label} ({face}): place side, {why}")
            continue
        cand_why = []
        # First the lift poses in the branch of a place option at every belt
        # end height, then the other lift poses where an arm pose reached the
        # lift.
        later, plan = [], None
        for pad_top in PICK_PAD_TOPS if face == "top" else PICK_PAD_TOPS[:1]:
            lvl = "" if pad_top == PAD_TOP else f"belt end at {100 * pad_top:.0f} cm, "
            picks, xp, y_pick, why = _pick_options(scene, k, t, g, table, pad_top=pad_top)
            sets = [(picks, xp, y_pick)] if picks else []
            if not sets:
                cand_why.append(lvl + why)
                continue
            for picks, xp, y_pick in sets:
                places_d, _ = _drive_places(world, g, t, table, q_now, places, xp, off_cache)
                if not places_d:
                    cand_why.append(lvl + f"carry drive ({world.last_reason})")
                    continue
                if not _approach_drive_ok(world, scene, k, q_now, p_now, xp, by):
                    cand_why.append(lvl + f"drive to the pick pose ({world.last_reason})")
                    continue
                args = (
                    scene,
                    rc,
                    world,
                    k,
                    t,
                    g,
                    table,
                    picks,
                    xp,
                    y_pick,
                    pad_top,
                    places_d,
                    q_now,
                    rrt,
                    over,
                    cand_why,
                    lvl,
                    seed * 1_000_003 + k * 7919 + ci * 541,
                )
                plan, lift_found = _plan_picks(*args, paired_only=True)
                if plan is None and lift_found:
                    later.append(args)
                if plan is not None or over():
                    break
            if plan is not None or over():
                break
        for args in later:
            if plan is not None or over():
                break
            plan, _ = _plan_picks(*args, paired_only=False)
        if plan is not None:
            plan.update(label=label, ci=ci)
            stats["tried"].append(label)
            finish()
            return plan, stats
        stats["tried"].append(label)
        reasons.append(f"{label} ({face}): " + ("; ".join(cand_why[:8]) or "planning budget"))
        scene.park(k)
        set_pad(scene, rc, -30.0, 0.0)
    finish()
    scene.park(k)
    set_pad(scene, rc, -30.0, 0.0)
    mujoco.mj_forward(scene.model, scene.data)
    raise PlanError("found no plan: " + " | ".join(reasons))


def _follow(run: _Runner, res: M.PlanResult, phase: str, world: M.ArmWorld | None = None, speed: float | None = None):
    """Run a planned joint path from where the arm is. With a world and a
    speed, no corner of the held bag (or the TCP) moves faster than speed."""
    rc = run.rc
    path = np.array(res.path, float)
    cur = rc._arm_setpoint()
    if np.max(np.abs(path[0] - cur)) > 2e-3:
        raise PlanError(f"{phase}: planned path does not start at the arm")
    path[0] = cur
    if world is not None:
        _follow_timed(run, res, path, phase, world, speed)
        return
    if res.mode == "segments" or len(path) == 2:
        for i, q in enumerate(path[1:]):
            T = rc.joint_move_time(path[i], q)
            if world is not None and speed:
                T = max(T, M.path_duration(world, [path[i], q], speed))
            rc.move_joints(q, duration=T)
            run.step(0.0, until_done=True, phase=phase if i == len(path) - 2 else phase + "_via")
    else:
        T = rc.move_path(path)
        if world is not None and speed:
            T2 = M.path_duration(world, path, speed)
            if T2 > T:
                rc.move_path(path, duration=T2)
        run.step(0.0, until_done=True, phase=phase)


def _follow_timed(run: _Runner, res: M.PlanResult, path, phase: str, world: M.ArmWorld, speed):
    """_follow with the arm world: the move is also slowed until the
    inverse-dynamics torque of the loaded arm stays under its limits."""
    rc = run.rc
    if res.mode == "segments" or len(path) == 2:
        for i, q in enumerate(path[1:]):
            T = rc.joint_move_time(path[i], q)
            if speed:
                T = max(T, M.path_duration(world, [path[i], q], speed))
            T = M.stretch_for_dynamics(world, [path[i], q], T)
            rc.move_joints(q, duration=T)
            run.step(0.0, until_done=True, phase=phase if i == len(path) - 2 else phase + "_via")
    else:
        T = rc.move_path(path)
        if speed:
            T = max(T, M.path_duration(world, path, speed))
        T = M.stretch_for_dynamics(world, path, T)
        rc.move_path(path, duration=T)
        run.step(0.0, until_done=True, phase=phase)


def _exec_line(run: _Runner, path, speed: float, phase: str, stop=None):
    """Run a straight TCP line found by ArmWorld.line, at a TCP speed limit.
    Returns True if stop() ended it early."""
    rc = run.rc
    path = np.array(path, float)
    cur = rc._arm_setpoint()
    if np.max(np.abs(path[0] - cur)) > 2e-3:
        raise PlanError(f"{phase}: line does not start at the arm")
    path[0] = cur
    p0 = rc._fk_tcp(path[0])[0]
    p1 = rc._fk_tcp(path[-1])[0]
    T = rc.move_path(path)
    t_lin = 1.875 * float(np.linalg.norm(p1 - p0)) / speed
    if t_lin > T:
        rc.move_path(path, duration=t_lin)
    run.step(0.0, until_done=True, phase=phase, stop=stop)
    return bool(getattr(run, "stopped", False))


def ready_goals(world: M.ArmWorld, rc: RobotController, table, H, q_ref):
    """Arm solutions of the ready pose (plate down 0.70 m ahead) where the base stands."""
    pos, rel = _ready_target(rc, H)
    p = rc.base_pose()
    seeds = _seeds(table, None, p[1], rel, "top") + [rc.Q_STOW, q_ref]
    sols = world.ik(pos, tool_down_mat(0.0), seeds, family=_fam(p, pos), n_keep=4)
    return [M.unwrap_near(q, q_ref, world.lo, world.hi) for q in sols]


def fold_planned(run: _Runner, world: M.ArmWorld, table, H, min_x=None, seed: int = 0):
    """Planned move back to the ready pose. If no path exists where the base
    stands, back the base up (checked, not behind min_x) and plan again.
    Returns the PlanResult that ran. Raises PlanError when all attempts fail."""
    rc = run.rc
    last = "no attempt"
    for attempt in range(4):
        q = rc._arm_setpoint()
        p = rc.base_pose()
        world.setup()
        goals = ready_goals(world, rc, table, H, q)
        if goals:
            res = M.plan(world, q, goals, seed=seed + attempt)
            if res.ok:
                _follow(run, res, "fold")
                return res
            last = res.reason
        else:
            last = f"no ready pose ({world.last_reason})"
        back = FOLD_BACK if min_x is None else min(FOLD_BACK, p[0] - min_x)
        if back < 0.05:
            break
        world.setup()
        if not world.drive_ok(q, p[0], p[0] - back, p[1]):
            last += f", back-up blocked ({world.last_reason})"
            break
        _drive(run, -back, "fold_back_up")
    raise PlanError(f"fold: {last}")


def execute(
    scene: Scene,
    controller: RobotController,
    k: int,
    target_pose,
    table=None,
    frame_cb=None,
    seed: int = 0,
    fallback: bool = True,
    world: M.ArmWorld | None = None,
):
    """Place bag k at target_pose with planned free-space motion.

    target_pose: a planner placement dict (center, perm or quat, size, face,
    stand, carry_bottom) or a (pos, quat) pair, in which case the grip face
    and the stand pose come from the reach table. frame_cb(phase, scene),
    when given, runs at the end of every phase. seed makes the planning
    repeatable. fallback allows the scripted cycle when planning fails
    (never for a headroom refusal or a lean pose). world: an ArmWorld to
    reuse, built when None.

    Returns a metrics dict: success, time (s), max_torque_ratio,
    ceiling_contact, final_pose_error (m) and info. A placement succeeds when
    the cycle ran, the bag ends within 5 cm and 10 degrees of its target,
    nothing touched the ceiling and no joint asked for more than its torque
    limit. The info dict also tells which path ran ("planned" or "scripted
    fallback"), the planning time and checks, the stand candidate that worked
    and the two planned segments of the cycle.
    """
    rc = controller
    d = scene.data
    H = float(scene.hold.height)
    if world is None:
        world = M.ArmWorld(rc, H)
    t_start = float(d.time)
    run = _Runner(scene, rc, k, frame_cb)
    info = {"executor": "planned"}
    t = None
    plan = None
    try:
        t = normalize_target(scene, k, target_pose, table)
        if t.get("lean"):
            info["lean"] = True
        x_min_base = -scene.hold.bay_length + BASE.length / 2 + 0.03
        if not at_ready(rc, H):
            p = rc.base_pose()
            x_safe = min(p[0], t["stand"][0])
            world.setup()
            if p[0] > x_safe + 1e-3 and world.drive_ok(rc._arm_setpoint(), p[0], x_safe, p[1]):
                _drive(run, x_safe - p[0], "back_up")
            try:
                fold_planned(run, world, table, H, min_x=x_min_base, seed=seed)
            except PlanError:
                fold(run, table, H, min_x=x_min_base)
        tp = time.perf_counter()
        try:
            plan, stats = plan_cycle(scene, rc, world, k, t, table, seed=seed)
        except PlanError as e:
            info["plan_time"] = time.perf_counter() - tp
            info["plan_error"] = str(e)
            if not fallback or "slot headroom" in str(e) or t.get("lean"):
                # the scripted cycle has no rolled grip, so a lean pose has no fallback
                raise
        else:
            info.update(
                plan_time=stats["time"],
                plan_checks=stats["checks"],
                rrt_calls=stats["rrt_calls"],
                rrt_time=stats["rrt_time"],
                candidate=plan["label"],
                candidate_index=plan["ci"],
                tried=stats["tried"],
            )
    except PlanError as e:
        info["error"] = str(e)
    if plan is None and "error" not in info:
        # scripted fallback: its own drive, plan and cycle
        res = execute_scripted(scene, rc, k, target_pose, table=table, frame_cb=frame_cb)
        res["info"].update({kk: v for kk, v in info.items() if kk != "executor"})
        res["info"]["executor"] = "scripted fallback"
        res["time"] = float(d.time - t_start)
        # a fold that ran before the planning gave up counts too
        res["max_torque_ratio"] = max(res["max_torque_ratio"], float(run.max_ratio.max()))
        if run.ceiling_contact and not res["ceiling_contact"]:
            res["ceiling_contact"] = True
            res["success"] = False
        return res
    success = False
    if plan is not None:
        try:
            with foam_conforms(rc, plan["g"]["curved"]):
                _execute_plan(scene, rc, run, world, k, t, plan, table, info, seed)
            success = True
        except PlanError as e:
            info["error"] = str(e)
        except RuntimeError as e:
            info["error"] = f"controller: {e}"
    _note_seal(run, info)
    info.pop("_bag_ref", None)
    pos = d.xpos[scene.bag_body[k]].copy()
    err, tilt = math.inf, math.inf
    if t is not None:
        err = float(np.linalg.norm(pos - np.asarray(t["center"])))
        Rt = _quat_to_mat(t["quat"])
        Rb = d.xmat[scene.bag_body[k]].reshape(3, 3)
        tilt = float(np.degrees(np.arccos(np.clip(abs(Rt[:, 2] @ Rb[:, 2]), -1, 1))))
        info.update(target=tuple(map(float, t["center"])))
        if plan is not None:
            info.update(face=plan["face"], stand=tuple(map(float, plan["stand"])))
        else:
            info.update(face=t["face"], stand=tuple(map(float, t["stand"])))
    info.update(
        final_pos=tuple(map(float, pos)),
        tilt_deg=tilt,
        phases=run.phases,
        phase_ratio={kk: round(v, 2) for kk, v in run.phase_ratio.items()},
        peak_ratio_per_joint=run.max_ratio.tolist(),
    )
    max_ratio = float(run.max_ratio.max())
    ok = success and err < 0.05 and tilt < 10.0 and not run.ceiling_contact and max_ratio <= 1.0
    if success and not ok:
        info.setdefault(
            "error",
            f"placed but out of tolerance (error {err:.3f} m, tilt {tilt:.1f} deg, "
            f"ceiling {run.ceiling_contact}, ratio {max_ratio:.2f})",
        )
    return dict(
        success=bool(ok),
        time=float(d.time - t_start),
        max_torque_ratio=max_ratio,
        ceiling_contact=bool(run.ceiling_contact),
        final_pose_error=err,
        info=info,
    )


def _bag_in_plate(rc: RobotController):
    """Position of the held bag in the TCP frame (m)."""
    bid = rc.held[0]
    p, R = rc.tcp_pose()
    return R.T @ (rc.data.xpos[bid] - p)


def _slip_check(rc: RobotController, info: dict, phase: str):
    """Record the distance (m) the held bag slid on the plate since the end of
    the lift (the soft contact has sagged by then). A real cell would see this
    with the vacuum sensor or a camera. Past SLIP_ABORT the planned place
    moves no longer fit, so the cycle stops with a PlanError."""
    slip = float(np.linalg.norm(_bag_in_plate(rc) - info["_bag_ref"]))
    info[f"slip_{phase}"] = slip
    if slip > SLIP_ABORT:
        raise PlanError(f"{phase}: bag slipped {1000 * slip:.0f} mm on the plate")


def _execute_plan(
    scene: Scene,
    rc: RobotController,
    run: _Runner,
    world: M.ArmWorld,
    k: int,
    t: dict,
    plan: dict,
    table,
    info: dict,
    seed: int,
):
    """Run a cycle planned by plan_cycle: drive to the pick pose, bring the
    bag, follow the planned paths with the seal monitor and the slip checks,
    place with a guarded push, release, retreat and fold. Raises PlanError
    when a step fails."""
    H = float(scene.hold.height)
    g = plan["g"]
    mat = g["mat"]  # plate at the place (rolled for a lean pose)
    mat_pick = g["mat_pick"]  # plate at the pick
    mat_pick_w = plan.get("mat_pick_w", mat_pick)
    q_bag = _pick_quat(t)
    bag = scene.bags[k]
    bag_body = int(scene.bag_body[k])
    xp, by = plan["pick_base"]
    bx, _ = plan["stand"]
    x_min_base = -scene.hold.bay_length + BASE.length / 2 + 0.03
    # ---- drive to the pick pose with the arm folded (checked in planning)
    scene.park(k)
    set_pad(scene, rc, -30.0, 0.0)
    p = rc.base_pose()
    x_safe = min(p[0], xp)
    if p[0] > x_safe + 1e-3:
        _drive(run, x_safe - p[0], "back_up")
    if abs(rc.base_pose()[1] - by) > 1e-3:
        _slide(run, x_safe, by, "slide")
    if xp > rc.base_pose()[0] + 1e-3:
        _drive(run, xp - rc.base_pose()[0], "to_pick")
    # ---- the belt end brings the bag
    set_pad(scene, rc, *plan["pad_xy"], top=plan.get("pad_top", PAD_TOP))
    if not plan["spawn_after_s1"]:
        _bring(scene, run, k, plan["bag_pos"], q_bag, info)
        run.step(0.4, phase="spawn")
    info["pick_base_x"] = float(xp)
    info["spawn_after_s1"] = plan["spawn_after_s1"]
    if g["face_gap"] > 0.0:
        info["face_gap"] = g["face_gap"]
    if g["curved"]:
        info["curved_face"] = True
    info["s1"] = dict(
        mode=plan["s1"].mode,
        time=round(plan["s1"].time, 3),
        checks=plan["s1"].checks,
        nodes=plan["s1"].nodes,
        len=round(plan["s1"].len, 3),
    )
    info["s2"] = dict(
        mode=plan["s2"].mode,
        time=round(plan["s2"].time, 3),
        checks=plan["s2"].checks,
        nodes=plan["s2"].nodes,
        len=round(plan["s2"].len, 3),
    )
    _follow(run, plan["s1"], "pre_grasp")
    if plan["spawn_after_s1"]:
        _bring(scene, run, k, plan["bag_pos"], q_bag, info)
        run.step(0.4, phase="spawn")
    rc.tare_ft()
    # soft bags settle into the pad, so the grip goes where the face really is
    sink = (plan["bag_pos"][2]) - float(scene.data.xpos[bag_body][2])
    grip, lift_pt = plan["grip"].copy(), plan["lift_pt"].copy()
    approach, lift = plan["approach"], None
    if abs(sink) > 0.002:
        grip[2] -= sink
        lift_pt[2] -= sink
        info["pad_sink"] = float(sink)
        world.setup(ignore=(bag_body,))
        approach = world.line(rc._arm_setpoint(), grip, mat_pick_w)
        if approach is None:
            raise PlanError(f"approach: line to the settled bag ({world.last_reason})")
    _exec_line(run, approach, SLOW, "approach")
    # vacuum per bag material, times the plate area on the bag face
    rc.suction(True, level=PL.grip_level(bag, mat_pick, g["tcp_rel"], t["size"]))
    run.step(0.4, phase="grip")
    if not rc.suction_in_contact():
        raise PlanError("suction found no contact")
    rc.attach(bag_body)
    rc.set_payload(bag.mass, g["payload_ctrl"][1], ramp=0.6)
    # the arm holds still until the payload ramp is done, so the plate does
    # not tip while the controller takes up the weight (see PAYLOAD_SETTLE)
    run.step(PAYLOAD_SETTLE, phase="take_weight")
    if abs(sink) > 0.002:
        # One straight lift from the settled grip up to the planned lift pose,
        # where the planned carry path starts. A lift by 3 cm from the settled
        # grip would need a short extra joint move to the planned start, and
        # that quick move can peel a crossing grip off the plate.
        world.setup(held=rc.held, payload=g["payload_plan"], held_ignore=(world.pad_body,))
        lift = world.line(rc._arm_setpoint(), plan["lift_pt"], mat_pick_w)
        if lift is None:
            lift = world.line(rc._arm_setpoint(), lift_pt, mat_pick_w)
        if lift is None:
            raise PlanError(f"lift: line ({world.last_reason})")
    else:
        lift = plan["lift"]
    _exec_line(run, lift, SLOW, "lift")
    set_pad(scene, rc, -30.0, 0.0)
    run.step(0.2)
    info["payload_estimate"] = rc.estimate_payload_mass()
    info["_bag_ref"] = _bag_in_plate(rc)
    # ---- to the carry pose (planned), with a checked bridge if the grip moved
    s2 = plan["s2"]
    world.setup(held=rc.held, payload=g["payload_plan"], pad_away=True, tilt=M.carry_tilt(mat))
    q = rc._arm_setpoint()
    # A plate that crosses the top face holds on a strip only, so the bag
    # moves slower until it is over its slot (CROSS_SPEED).
    carry_speed = CROSS_SPEED if g.get("crossing") else M.BAG_SPEED
    if np.max(np.abs(q - s2.path[0])) > 2e-3:
        if world.edge_ok(q, s2.path[0]):
            T = max(rc.joint_move_time(q, s2.path[0]), M.path_duration(world, [q, s2.path[0]], carry_speed))
            rc.move_joints(s2.path[0], duration=T)
            run.step(0.0, until_done=True, phase="to_carry_via")
        else:
            goal = s2.path[-1]
            s2 = M.plan(world, q, [goal], seed=seed + 17)
            info["s2_replanned"] = s2.ok
            if not s2.ok:
                raise PlanError(f"to_carry: replan from the real grip failed ({s2.reason})")
    _follow(run, s2, "to_carry", world=world, speed=carry_speed)
    _slip_check(rc, info, "to_carry")
    # ---- drive to the stand pose
    _drive(run, bx - rc.base_pose()[0], "carry")
    run.step(0.3)
    _slip_check(rc, info, "carry")
    sp = rc.base_pose()
    for phase, path, speed in plan["place"]:
        _exec_line(run, path, speed, phase)
    rc.set_payload(0.0, g["payload_ctrl"][1], ramp=0.5)
    run.step(0.6, phase="unload")
    # Guarded push: it stops when the plate presses harder than PUSH_FORCE
    # sideways or a joint asks for PUSH_RATIO of its limit (the bag is seated).
    f0 = rc.wrist_wrench_world()[0].copy()

    def blocked():
        f = rc.wrist_wrench_world()[0] - f0
        return float(np.linalg.norm(f[:2])) > PUSH_FORCE or float(rc.demand_ratio().max()) > PUSH_RATIO

    stopped = _exec_line(run, plan["push"], SLOW, "push", stop=blocked)
    info["push_stopped"] = stopped
    run.step(0.3)
    rc.suction(False)
    rc.detach()
    run.step(0.5, phase="release")
    if not stopped:
        for phase, path, speed in plan["retreat"]:
            _exec_line(run, path, speed, phase)
    else:
        # The arm stopped short of the planned push end. The retreat is
        # planned again from where the plate is, against the scene as it is
        # now: the planned retreat first, then the other retreat options, and
        # for a top grip also a 1 cm rise before backing off.
        world.setup(ignore=(bag_body,))
        options = [plan["retreat_offsets"]] + [o for o in g["retreat_offsets"] if o is not plan["retreat_offsets"]]
        if g["face"] == "top":
            options.append(
                [("retract_up", np.array([0.0, 0.0, 0.01]), SLOW), ("retract", np.array([-0.10, 0.0, 0.0]), MID)]
            )
        q0 = rc._arm_setpoint()
        p0 = rc._fk_tcp(q0)[0]
        chosen = None
        for opt in options:
            q, pt, paths = q0, p0, []
            for phase, delta, speed in opt:
                pt = pt + delta
                path = world.line(q, pt, mat)
                if path is None:
                    break
                paths.append((phase, path, speed))
                q = path[-1]
            else:
                chosen = paths
                break
        if chosen is None:
            raise PlanError(f"retract: retreat after a stopped push ({world.last_reason})")
        for phase, path, speed in chosen:
            _exec_line(run, path, speed, phase)
    _drive(run, -BACK_OFF, "back_off")
    try:
        fold_planned(run, world, table, H, min_x=x_min_base, seed=seed + 101)
    except PlanError as e:
        info["fold"] = f"skipped: {e}"
    run.step(0.4, phase="settle")
    info["stand_reached"] = (float(sp[0]), float(sp[1]))
    info["push"] = g["push"]
