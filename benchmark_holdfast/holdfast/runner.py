"""Run loads of the HoldFast benchmark: executed loads, planned loads and a worker pool.

A job is a dict:

    dict(mode="exec",            # "exec": the robot executes every placement
                                 # "plan": planning only, no robot motion (kinematic load)
         out="outputs/run",      # result folder, the result goes to <out>/<mode>/<hold>_<planner>_s<seed>.json
         hold="a320_aft", seed=0, split="train",
         planner="halo",         # the name written into the result
         kind="halo", config={...},   # planner class and its settings (see holdfast.planners.registry)
         n_bags="full",          # "full": the load runs until the hold is full, or a number of bags
         options={...})          # run options, see RunOptions

An executed full load moves every arriving bag with the robot until the hold
is full. The hold counts as full when FULL_STOP arriving bags in a row get no
slot. After a failed cycle an operator takes the bag out (if it ended more
than 5 cm from its target), folds the arm, and the planner forgets the slot.
After every executed placement the planner gets the settled pose of each bag
that moved by more than 5 mm (see `holdfast.sim.settled`), so the next plan
works on the hold as it is and not on the planned poses.

Every job writes one JSON file, so a stopped run resumes where it stopped.
"""

from __future__ import annotations

import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from dataclasses import asdict, dataclass, fields  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from holdfast.planners import heightmap as P  # noqa: E402

N_EXEC_BAGS = 12  # bags of an executed load when the job gives no number
FULL_STOP = 8  # arriving bags in a row without a slot that end a full load


@dataclass
class RunOptions:
    """Options of one job. The defaults are the settings of the paper runs.

    repeat: start-pose perturbation of the arriving bags (0 = none). Repeat r
        moves the start pose of every bag at the belt end by x, y ~ N(0, 0.5 mm)
        and yaw ~ N(0, 0.05 deg), seeded by (r, stream, bag).
    replay: also save the replay of the load (bag poses, base pose and arm
        joints every 0.1 s of simulated time). It does not change the load.
    gripper: "baggage" (the gripper of the paper) or "plate" (the small
        suction plate of the component analysis).
    pick_floor_scale: scale of the free floor the executor needs in front of
        the base at the pick (pick-floor experiment). The planner is unchanged.
    world: a physics setting of `holdfast.sim.world` (friction or fabric
        vacuum), or None for the world as built. Only the simulated world changes.
    """

    repeat: int = 0
    replay: bool = False
    gripper: str = "baggage"
    pick_floor_scale: float = 1.0
    world: str | None = None

    @classmethod
    def of(cls, d) -> RunOptions:
        """Options from a dict (or None for the defaults). Raises ValueError on an unknown key."""
        if isinstance(d, RunOptions):
            return d
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        bad = set(d) - known
        if bad:
            raise ValueError(f"unknown run options {sorted(bad)}, known: {sorted(known)}")
        return cls(**d)

    def changed(self) -> dict:
        """Options that differ from the defaults, written into the result row (repeat and replay excluded)."""
        base = RunOptions()
        return {k: v for k, v in asdict(self).items() if v != getattr(base, k) and k not in ("repeat", "replay")}


# ---------------------------------------------------------------------- reach tables and planners
_TABLES = {}


def reach_table(hold):
    """Reach table of a hold for the active gripper, loaded once per process and cached."""
    from holdfast.robot import payload as PL
    from holdfast.robot.reach import ReachTable

    key = (hold, PL.gripper_name())
    if key not in _TABLES:
        _TABLES[key] = ReachTable(hold)
    return _TABLES[key]


def _one_thread():
    """Limit torch (if installed) to one thread, so parallel workers do not compete for cores."""
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass


@contextmanager
def applied(options: RunOptions):
    """Apply the run options in this process for the length of one job.

    Sets the gripper, the pick-floor scale and the world perturbation, yields
    the perturbation record of `holdfast.sim.world.perturb`, and restores the
    previous gripper and pick-floor scale on exit.
    """
    from holdfast.robot import payload as PL
    from holdfast.sim import capability as CAP
    from holdfast.sim import world as W

    old = (PL.gripper_name(), CAP.pick_floor_scale())
    PL.set_gripper(options.gripper)
    CAP.set_pick_floor_scale(options.pick_floor_scale)
    try:
        with W.perturb(options.world) as hits:
            yield hits
    finally:
        PL.set_gripper(old[0])
        CAP.set_pick_floor_scale(old[1])


def _dec_stats(planner):
    """Count, mean, 90th percentile and maximum of the decision times of a planner (s)."""
    d = np.asarray(getattr(planner, "dec_times", []) or [], float)
    if d.size == 0:
        return dict(dec_n=0, dec_mean=math.nan, dec_p90=math.nan, dec_max=math.nan)
    return dict(
        dec_n=int(d.size), dec_mean=float(d.mean()), dec_p90=float(np.percentile(d, 90)), dec_max=float(d.max())
    )


def write_json(out, obj):
    """Write obj as JSON to out atomically (through a temporary file), creating the folder if needed."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, default=float), encoding="utf-8")
    tmp.replace(out)


def result_name(hold, planner, seed):
    """File name of the result of one load."""
    return f"{hold}_{planner}_s{seed}.json"


def job_file(job) -> Path:
    """Path of the result file of a job: <out>/<mode>/<hold>_<planner>_s<seed>.json."""
    return Path(job["out"]) / job["mode"] / result_name(job["hold"], job["planner"], job["seed"])


# ---------------------------------------------------------------------- jobs
def run_job(job) -> str:
    """Run one job (see the module docstring) and return a status line.

    A job whose result file exists is skipped. An error is written to
    <out>/errors.log and returned as the status line, so a pool keeps going.
    """
    try:
        out = job_file(job)
        if out.exists():
            return str(out)
        options = RunOptions.of(job.get("options"))
        split = job.get("split", "train")
        if split not in ("train", "test"):
            raise ValueError(f"split must be train or test, got {split!r}")
        _one_thread()
        with applied(options) as hits:
            if job["mode"] == "plan":
                plan_load(job, out, split)
            elif job["mode"] == "exec":
                run_load(job, out, split, options)
            else:
                raise ValueError(f"unknown mode {job['mode']!r}")
        if options.world and out.exists():
            d = json.loads(out.read_text(encoding="utf-8"))
            d["row"].update(world=options.world, world_hits=hits)
            write_json(out, d)
        return str(out)
    except Exception as e:
        err = Path(job["out"]) / "errors.log"
        err.parent.mkdir(parents=True, exist_ok=True)
        with open(err, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {job_label(job)}: {traceback.format_exc()}\n")
        return f"error {job_label(job)}: {type(e).__name__}: {e}"


def job_label(job) -> str:
    """Short label of a job for logs: mode, hold, planner and seed."""
    return f"{job['mode']} {job['hold']} {job['planner']} s{job['seed']}"


def plan_load(job, out, split):
    """Plan one stream without robot motion (kinematic load) and test the result.

    The planned load then settles and goes through the 0.4 g load-shift test.
    When n_bags is "full" the stream stops at the hold-full point. The result
    row, the placed and rejected bags and the planner config go to `out`.
    """
    from holdfast.planners import registry as REG
    from holdfast.planners.common import BufferStream
    from holdfast.planners.core import search as S
    from holdfast.sim import measures as MS
    from holdfast.sim.executor import feasible_fill, headroom_ok
    from holdfast.sim.loadtest import load_test

    hold, seed, kind, cfg = job["hold"], int(job["seed"]), job["kind"], job["config"]
    full = job.get("n_bags") == "full"
    table = reach_table(hold)
    bags = P.stream_for(hold, seed, split=split)
    if not full and job.get("n_bags"):
        bags = bags[: int(job["n_bags"])]
    tracker = S.AccessTracker(P.SectionMap(hold, reach=table), table)
    BufferStream.STOP_AFTER = FULL_STOP if full else None
    try:
        t0 = time.time()
        planner = REG.build(kind, cfg, hold, table, seed)
        sm, rej, info = planner.pack(bags, tracker=tracker)
        t_pack = time.time() - t0
    finally:
        BufferStream.STOP_AFTER = None
    byid = {b.uid: b for b in bags}
    t1 = time.time()
    phys = load_test(hold, sm.placed, byid)
    faces = [p.get("face") for p in sm.placed]
    H = float(P.HOLDS[hold].height)
    row = dict(
        mode="plan",
        hold=hold,
        seed=seed,
        planner=job["planner"],
        split=split,
        n_stream=len(bags),
        n_placed=len(sm.placed),
        n_rejected=len(rej),
        fill=sm.fill_rate(),
        feasible_fill=feasible_fill(sm.placed, hold),
        n_headroom_refused=sum(not headroom_ok(p, H) for p in sm.placed),
        loaded_share=len(sm.placed) / len(bags),
        n_lean=sum(bool(p.get("lean")) for p in sm.placed),
        side_grips=faces.count("side"),
        top_grips=faces.count("top"),
        t_pack=t_pack,
        t_phys=time.time() - t1,
        **_dec_stats(planner),
        **phys,
        **tracker.summary(),
        **{k: v for k, v in info.items() if isinstance(v, (int, float)) and not isinstance(v, bool)},
    )
    ls = MS.load_shares(bags, sm.placed)
    row.update(
        loaded_full=ls["loaded_full"],
        loaded_last=ls["loaded_last"],
        n_window=ls["n_window"],
        n_rejected_full=len(ls["rejected_full"]),
    )
    for hb, v in MS.mass_split(sm.placed, sm.C).items():
        row.update(
            {
                f"mass_share_{hb}": v["mass_share"],
                f"mean_mass_{hb}": v["mean_mass"],
                f"n_{hb}": v["n"],
                f"n_over_20_{hb}": v["n_over_20"],
            }
        )
    lay = [
        dict(
            id=p["id"],
            center=p["center"],
            size=p["size"],
            perm=p["perm"],
            face=p.get("face"),
            lean=bool(p.get("lean")),
            quat=p.get("quat"),
            zb=p.get("zb"),
            carry_bottom=p.get("carry_bottom"),
        )
        for p in sm.placed
    ]
    write_json(out, dict(row=row, placed=lay, rejected=rej, rejected_full=ls["rejected_full"], config=cfg, kind=kind))


def placed_ok(r) -> bool:
    """Whether a bag row of an executed load counts as placed.

    A bag counts as placed when it ended within 5 cm of its target, tilted
    less than 10 degrees, without ceiling contact and within the torque limits.
    """

    def f(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return math.inf

    return (
        f(r.get("final_pose_error")) < 0.05
        and f(r.get("tilt")) < 10.0
        and r.get("ceiling_contact") in (False, "False")
        and f(r.get("max_torque_ratio")) <= 1.0
    )


def run_load(job, out, split, options: RunOptions):
    """Execute one load with the robot.

    The load is n_bags bags of a stream (or the whole stream up to the
    hold-full point). The planner chooses each placement online and the robot
    moves the bag. The offline order search first plans the whole stream
    (cached in <out>/plan_offline/) and then executes its plan in its own order.
    """
    from holdfast.planners.common import BufferStream

    hold, seed, kind, cfg = job["hold"], int(job["seed"]), job["kind"], dict(job["config"])
    n_bags = job.get("n_bags", "full")
    if kind == "offline":
        cfg, n_bags = offline_plan(job, split)
    full = n_bags == "full"
    n_bags = None if full else (int(n_bags) if n_bags else N_EXEC_BAGS)
    BufferStream.STOP_AFTER = FULL_STOP if full else None
    try:
        return _run_load(job, hold, seed, kind, cfg, n_bags, split, full, out, options)
    finally:
        BufferStream.STOP_AFTER = None


def offline_plan(job, split):
    """Plan of the offline order search for one stream.

    Returns (config of the replay planner, number of bags to execute). The
    plan is made once and kept in <out>/plan_offline/.
    """
    from holdfast.planners.offline import search as OFF

    hold, seed, cfg = job["hold"], int(job["seed"]), job["config"]
    path = Path(job["out"]) / "plan_offline" / f"{hold}_{job['planner']}_s{seed}.json"
    if not path.exists():
        table = reach_table(hold)
        bags = P.stream_for(hold, seed, split=split)
        recs, info = OFF.plan(
            hold,
            bags,
            table,
            cfg["halo"],
            beam=cfg["beam"],
            window=cfg["window"],
            branch=cfg["branch"],
            check_mult=cfg["check_mult"],
        )
        write_json(path, dict(hold=hold, seed=seed, split=split, info=info, n_stream=len(bags), plan=OFF.to_json(recs)))
    d = json.loads(path.read_text(encoding="utf-8"))
    n = max([int(x["id"]) for x in d["plan"]] or [0]) + 1
    return dict(plan=d["plan"], halo=cfg["halo"]), n


def _run_load(job, hold, seed, kind, cfg, n_bags, split, full, out, options):
    """Body of run_load: build the scene and robot, pack with execution, test the end state, write the result."""
    import mujoco

    from holdfast.planners import registry as REG
    from holdfast.planners.common import BufferStream
    from holdfast.robot import RobotController
    from holdfast.sim import executor as EX
    from holdfast.sim import motion as M
    from holdfast.sim import scene as SC
    from holdfast.sim import settled as ST
    from holdfast.sim.loadtest import load_test

    t_start = time.time()
    table = reach_table(hold)
    stream = P.stream_for(hold, seed, split=split)
    bags = stream if full else stream[:n_bags]
    for i, b in enumerate(bags):
        b.uid = i
    scene = SC.build_scene(hold, bags=bags, bag_visual=False, visual_detail=False)
    if options.repeat:
        # seeded noise on the start pose of each arriving bag
        scene.start_perturb = (int(options.repeat), int(seed))
    rc = RobotController(scene.model, scene.data, "robot")
    x0 = 0.6
    base0 = (x0, 0.0, 0.0)
    rc.reset(q_arm=rc.Q_STOW, base_pose=base0)
    rc.reset(q_arm=EX.ready_pose(rc, table, scene.ceiling), base_pose=base0)
    world = M.ArmWorld(rc, scene.ceiling)
    rows, recs = {}, {}
    last = [None]  # the bag of the last executed placement
    cur = [None]  # the bag the executor moves now
    replay = bool(options.replay)
    path = []  # (sim time, bag, base pose, arm joints, carried bag pose) every 0.1 s of a replay run
    snaps = []  # the pose of every bag in the hold just before each executed placement
    nan7 = [float("nan")] * 7
    if replay:
        upd, t_next = rc.update, [0.0]

        def update():
            """Controller update that also records one replay row every 0.1 s of simulated time."""
            t = float(scene.data.time)
            if t >= t_next[0]:
                t_next[0] = t + 0.1
                k = cur[0]
                held = (
                    [*map(float, scene.data.xpos[scene.bag_body[k]]), *map(float, scene.data.xquat[scene.bag_body[k]])]
                    if k is not None and scene.spawned[k]
                    else nan7
                )
                path.append([t, -1 if k is None else k, *map(float, rc.base_pose()), *map(float, rc.arm_q()), *held])
            return upd()

        rc.update = update
    moves = []  # (last placed bag, moved bag, how far it moved) of every settle update

    def on_place(_planner, rec):
        """Execute one planned placement and return whether the bag stays in the hold.

        After a failed cycle the gripper releases, the bag is taken out if it
        ended more than 5 cm from its target, and the arm goes back to the
        ready pose.
        """
        k = int(rec["id"])
        if replay:
            snaps.append(
                dict(
                    t=float(scene.data.time),
                    next_bag=k,
                    bags={
                        str(j): [
                            *map(float, scene.data.xpos[scene.bag_body[j]]),
                            *map(float, scene.data.xquat[scene.bag_body[j]]),
                        ]
                        for j in np.flatnonzero(scene.spawned)
                        if j != k
                    },
                )
            )
        last[0] = cur[0] = k
        t0 = time.time()
        try:
            res = EX.execute(scene, rc, k, rec, table=table, seed=seed, world=world)
        except Exception as e:  # a crash counts as a failed bag
            res = dict(
                success=False,
                time=0.0,
                max_torque_ratio=0.0,
                ceiling_contact=False,
                final_pose_error=math.inf,
                info=dict(error=f"crash: {type(e).__name__}: {e}"),
            )
        cur[0] = None
        inf = res["info"]
        b = bags[k]
        rows[k] = dict(
            k=k,
            kind=b.kind,
            mass=b.mass,
            volume=b.volume,
            planned=True,
            success=res["success"],
            time=res["time"],
            max_torque_ratio=res["max_torque_ratio"],
            ceiling_contact=res["ceiling_contact"],
            final_pose_error=res["final_pose_error"],
            tilt=inf.get("tilt_deg"),
            face=inf.get("face"),
            planned_face=rec.get("face"),
            lean=bool(rec.get("lean")),
            error=str(inf.get("error", ""))[:200],
            exec_wall=time.time() - t0,
            order=len(rows),
        )
        recs[k] = rec
        if res["success"]:
            return True
        rc.suction(False, ramp=0.0)
        rc.detach()
        rc.set_payload(0.0)
        keep = res["final_pose_error"] <= 0.05
        if not keep:
            scene.park(k)
        bp = rc.base_pose()
        home = (min(bp[0], x0), bp[1], 0.0)
        rc.reset(q_arm=rc.Q_STOW, base_pose=home)
        try:
            rc.reset(q_arm=EX.ready_pose(rc, table, scene.ceiling), base_pose=home)
        except Exception:
            pass
        mujoco.mj_forward(scene.model, scene.data)
        return keep

    def on_settled(sm):
        """Give the planner the settled poses of the bags in the hold (a depth camera in a real cell)."""
        moved = ST.observe(sm, scene)
        moves.extend((last[0], k, d) for k, d in moved.items())
        if last[0] in rows:
            rows[last[0]]["n_moved_after"] = len(moved)

    planner = REG.build(kind, cfg, hold, table, seed)
    planner.pack(bags, on_place=on_place, on_settled=on_settled)
    if full:
        # The arrived bags are the bags the planner decided on before the stop
        # (a slot or no slot). Bags still in the buffer at the stop do not count.
        bs = BufferStream.last
        decided = set(recs) | {int(u) for u in bs.rejected}
        n_seen, stopped = bs.n_in, bs.stopped
        bags = [b for b in bags if int(b.uid) in decided]
    # load-shift test on the bags as they ended up in the hold
    final = []
    for k, rec in recs.items():
        if scene.spawned[k]:
            b = scene.bag_body[k]
            final.append(
                dict(
                    id=k,
                    center=tuple(map(float, scene.data.xpos[b])),
                    quat=[float(x) for x in scene.data.xquat[b]],
                    size=rec["size"],
                    perm=rec["perm"],
                )
            )
    phys = load_test(hold, final, {b.uid: b for b in bags}) if final else {}
    from holdfast.hold.specs import HOLDS

    vol = float(HOLDS[hold].area) * float(HOLDS[hold].section_length)
    bag_rows = [
        rows.get(i, dict(k=i, kind=b.kind, mass=b.mass, volume=b.volume, planned=False, success=False))
        for i, b in enumerate(bags)
    ]
    planned = [r for r in bag_rows if r["planned"]]
    placed = [r for r in planned if placed_ok(r)]
    row = dict(
        mode="exec",
        hold=hold,
        seed=seed,
        planner=job["planner"],
        split=split,
        repeat=int(options.repeat),
        n_bags=len(bags),
        n_planned=len(planned),
        n_placed=len(placed),
        n_lean_planned=sum(bool(r.get("lean")) for r in planned),
        n_lean_placed=sum(bool(r.get("lean")) for r in placed),
        exec_fill=sum(r["volume"] for r in placed) / vol,
        planned_fill=sum(r["volume"] for r in planned) / vol,
        success=len(placed) / max(1, len(planned)),
        loaded_share=len(placed) / max(1, len(bags)),
        peak_torque=max([float(r["max_torque_ratio"]) for r in placed] or [0.0]),
        ceiling_contacts=sum(bool(r.get("ceiling_contact")) for r in planned),
        n_in_hold=int(sum(bool(scene.spawned[k]) for k in recs)),
        wall=time.time() - t_start,
        settle_update=True,
        n_settle_moves=len(moves),
        settle_move_max=max((m[2] for m in moves), default=0.0),
        **_dec_stats(planner),
        arm_checks=int((getattr(planner, "stats", None) or {}).get("arm_checks", -1)),
        **{k: v for k, v in phys.items() if isinstance(v, (int, float)) and k != "n_bags"},
    )
    if full:
        row.update(_full_stats(scene, hold, bags, recs, planned, placed, row, n_seen, stopped))
    row.update(options.changed())
    if replay:
        _save_replay(Path(job["out"]) / "replay" / f"{hold}_{job['planner']}_s{seed}", scene, recs, rows, path, snaps)
    write_json(
        out,
        dict(
            row=row,
            bags=bag_rows,
            config=cfg if kind != "offline" else dict(cfg, plan="see plan_offline"),
            kind=kind,
            settle_moves=moves,
        ),
    )


def _tilt_deg(q_plan, q_now):
    """Angle (deg, 0 to 90) between the body z axis of a bag as planned and as it is now (quaternions w, x, y, z)."""
    import mujoco

    a, b = np.zeros(9), np.zeros(9)
    mujoco.mju_quat2Mat(a, np.asarray(q_plan, float))
    mujoco.mju_quat2Mat(b, np.asarray(q_now, float))
    za, zb = a.reshape(3, 3)[:, 2], b.reshape(3, 3)[:, 2]
    return float(np.degrees(np.arccos(np.clip(abs(float(za @ zb)), -1.0, 1.0))))


def _full_stats(scene, hold, bags, recs, planned, placed, row, n_seen, stopped, tip_deg=20.0):
    """Extra result columns of a full load.

    The columns are: arrived bags, the stop, the tipped share of the bags in
    the hold at the end (more than tip_deg degrees from the planned
    orientation), the mass by height thirds of the bags as they ended up, and
    the time per bag (s).
    """
    from holdfast.sim import measures as MS

    end, n_tip = [], 0
    by = {int(b.uid): b for b in bags}
    for k, rec in recs.items():
        if not scene.spawned[k]:
            continue
        bd = scene.bag_body[k]
        q = rec.get("quat") if rec.get("quat") is not None else P.perm_quat(rec["perm"])
        n_tip += _tilt_deg(q, scene.data.xquat[bd]) > tip_deg
        end.append(dict(id=k, center=tuple(map(float, scene.data.xpos[bd])), mass=float(by[k].mass), size=rec["size"]))
    out = dict(
        full=True,
        stop_rule=FULL_STOP,
        stopped=bool(stopped),
        n_arrived=len(bags),
        n_seen=int(n_seen),
        n_rejected=len(bags) - len(planned),
        end_tipped_frac=n_tip / max(1, len(end)),
        time_per_bag=row["wall"] / max(1, len(bags)),
        exec_time_mean=float(np.mean([float(r["time"]) for r in planned])) if planned else 0.0,
    )
    ok = [recs[r["k"]] for r in placed]
    ls = MS.load_shares(bags, ok)
    out.update(loaded_full=ls["loaded_full"], n_window=ls["n_window"])
    for hb, v in MS.mass_split(end, float(P.HOLDS[hold].height)).items():
        out.update(
            {
                f"mass_share_{hb}": v["mass_share"],
                f"mean_mass_{hb}": v["mean_mass"],
                f"n_{hb}": v["n"],
                f"n_over_20_{hb}": v["n_over_20"],
            }
        )
    return out


def _save_replay(stem, scene, recs, rows, path, snaps=()):
    """Save what a render needs to replay a load.

    <stem>.json holds the bags in the order they were moved, their planned and
    final poses and the hold snapshots. <stem>_path.npy holds the base pose,
    arm joints and carried bag pose every 0.1 s of simulated time.
    """
    stem.parent.mkdir(parents=True, exist_ok=True)
    order = sorted(rows, key=lambda k: rows[k]["order"])
    bags = []
    for k in order:
        rec, bd = recs[k], scene.bag_body[k]
        q = rec.get("quat") if rec.get("quat") is not None else P.perm_quat(rec["perm"])
        bags.append(
            dict(
                id=int(k),
                success=bool(rows[k]["success"]),
                in_hold=bool(scene.spawned[k]),
                size=[float(x) for x in rec["size"]],
                plan_center=[float(x) for x in rec["center"]],
                plan_quat=[float(x) for x in q],
                face=rec.get("face"),
                lean=bool(rec.get("lean")),
                final_center=[float(x) for x in scene.data.xpos[bd]] if scene.spawned[k] else None,
                final_quat=[float(x) for x in scene.data.xquat[bd]] if scene.spawned[k] else None,
            )
        )
    write_json(
        Path(str(stem) + ".json"),
        dict(
            bags=bags,
            snapshots=list(snaps),
            path_columns=[
                "t",
                "bag",
                "base_x",
                "base_y",
                "base_yaw",
                "q1",
                "q2",
                "q3",
                "q4",
                "q5",
                "q6",
                "held_x",
                "held_y",
                "held_z",
                "held_qw",
                "held_qx",
                "held_qy",
                "held_qz",
            ],
        ),
    )
    np.save(str(stem) + "_path.npy", np.asarray(path, dtype=np.float32))


# ---------------------------------------------------------------------- jobs of a test set and the pool
def make_jobs(out, holds, seeds, planners, mode="exec", split="train", n_bags="full", options=None):
    """Jobs of several planners on several holds and streams.

    planners: public names of `holdfast.planners.registry` or (name, kind,
    config) triples. Returns a list of job dicts (see the module docstring).
    """
    from holdfast.planners import registry as REG

    jobs = []
    for h in holds:
        for s in seeds:
            for p in planners:
                name, kind, cfg = REG.spec(p) if isinstance(p, str) else p
                jobs.append(
                    dict(
                        mode=mode,
                        out=str(out),
                        hold=h,
                        seed=int(s),
                        split=split,
                        planner=name,
                        kind=kind,
                        config=cfg,
                        n_bags=n_bags,
                        options=dict(options or {}),
                    )
                )
    return jobs


def log(msg, path):
    """Append a time-stamped line to a log file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


def run_jobs(jobs, procs, log_path, hours=None, worker=None):
    """Run the jobs that have no result file yet on `procs` processes.

    Executed jobs run first, then HALO jobs, then the rest, so the long jobs
    do not end up last. After `hours` no new job starts and the running ones
    finish. `worker` runs one job (run_job by default). Progress goes to
    log_path. Returns True when every job has its result file.
    """
    worker = worker or run_job
    todo = [j for j in jobs if not job_file(j).exists()]
    todo.sort(key=lambda j: (j["mode"] != "exec", j["kind"] != "halo" or j["planner"] != "halo"))
    log(f"start: {len(todo)} of {len(jobs)} jobs to run on {procs} processes", log_path)
    t0 = time.time()
    deadline = t0 + 3600.0 * hours if hours else math.inf
    if todo and procs <= 1:
        for j in todo:
            if time.time() > deadline:
                break
            log(f"{time.time() - t0:.0f} s {worker(j)}", log_path)
    elif todo:
        import multiprocessing as mp
        from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

        it = iter(todo)
        running = set()
        with ProcessPoolExecutor(procs, mp_context=mp.get_context("spawn"), max_tasks_per_child=4) as ex:

            def submit():
                """Fill the pool up to `procs` running jobs until the deadline."""
                while len(running) < procs and time.time() < deadline:
                    j = next(it, None)
                    if j is None:
                        return
                    running.add(ex.submit(worker, j))

            try:
                submit()
                while running:
                    done, _ = wait(running, return_when=FIRST_COMPLETED)
                    for f in done:
                        running.discard(f)
                        try:
                            r = f.result()
                        except Exception as e:  # a worker process died
                            r = f"worker died: {type(e).__name__}: {e}"
                        log(f"{time.time() - t0:.0f} s {r}", log_path)
                    submit()
            except Exception as e:
                log(f"pool stopped ({type(e).__name__}: {e}). Run the same command again to resume.", log_path)
    left = sum(not job_file(j).exists() for j in jobs)
    log(f"done: {time.time() - t0:.0f} s, {left} of {len(jobs)} jobs still without a result", log_path)
    return left == 0
