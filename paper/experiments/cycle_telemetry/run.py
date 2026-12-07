"""Cycle telemetry of the paper (Fig. 4): one executed cycle of HALO, logged every 0.05 s.

The cycle: among the executed full loads of HALO with replays (the component
analysis, development streams 100 to 109 of the A320 and 737-800 aft holds),
the heaviest top-grip placement on the highest layer (bag bottom at least
0.45 m above the hold floor, where the third layer of top grips starts). In the
paper loads this is bag 16 of stream 100 in the A320 hold, a 25.4 kg carton
with its bottom 0.49 m above the floor, out of 24 candidate placements.

The load is run again up to that cycle (executed loads are deterministic on
one machine), and the cycle is logged every 0.05 s of simulated time: the
largest joint torque over its limit (applied and demanded by the servo) and
its joint, the smallest ceiling clearance of the arm and of the carried bag,
the suction command, contact and pull force of the plate, the pull and shear
margins of the grip rule (holdfast.robot.payload.grip_need, the rule with
which the executor watches the grip), the grip slip (the move of the center of
mass of the bag in the plate frame since the robot first carried its full
weight), and the positions of the bag and of the robot base. The rerun stops
at the start of the cycle after the logged one, so it writes no result file.
Each run starts the rerun in an empty folder <out>/rerun/.

The loads come from the component analysis, so run python paper/reproduce.py
components first, or download the raw outputs and give their folder:

    python paper/reproduce.py cycle_telemetry
    python paper/reproduce.py cycle_telemetry outputs/raw/components

The script runs in one process and has no --procs option. --smoke logs the
first successful cycle of the first HALO load in the folder, whatever its
grip and height. It runs on the smoke run of the component analysis
(outputs/smoke/components, the default with --smoke) or on any folder with
HALO loads and replays, such as outputs/raw/components.

Results in --out:

- telemetry_cycle.csv (1,065 rows in the paper run): one row per sample
- telemetry_summary.json: the selected cycle, its record in the saved load
  and in the rerun, whether the rerun reproduced the saved cycle, and the
  extremes of the logged values
- rerun/: the folder of the rerun (empty unless the logged cycle was the last
  one of the load)

The rerun reproduces the saved cycle only on the machine that ran the load. On
another machine, with other floating-point rounding in the physics, the load
can take a different path before it reaches the selected bag (a rerun of the
paper load on a second machine took another path from the fourth bag on). The
key reproduced of telemetry_summary.json says whether the rerun gave the same
cycle as the saved load (the same final pose error of the bag, within
1e-6 m). When it is false, the logged cycle is the cycle of the same bag in
the rerun, not the cycle of the paper, and when the rerun never executes that
bag, the script stops with the message "the cycle was not reached". The
shipped files come from the machine that ran the load (reproduced is true).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

TOP_LAYER_Z = 0.45
DT = 0.05


class Stop(BaseException):
    """Raised at the start of the cycle after the logged one. The runner
    counts an Exception in a cycle as a failed cycle and goes on, so Stop
    derives from BaseException: it ends the run there."""


def quat_R(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def pick(loads: Path, smoke: bool = False):
    """(file name, bag id, mass, bottom z, order, bag entry) of the selected cycle, and the candidate count."""
    best, n = None, 0
    for p in sorted((loads / "replay").glob("*_halo_s*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        e = json.loads((loads / "exec" / p.name).read_text(encoding="utf-8"))
        eb = {int(b["k"]): b for b in e["bags"] if "k" in b}
        for b in r["bags"]:
            x = eb.get(int(b["id"]))
            if not x or not b["success"] or not b.get("final_center"):
                continue
            if not smoke and x.get("face") != "top":
                continue
            bottom = b["final_center"][2] - 0.5 * np.abs(quat_R(b["final_quat"])[2, :]) @ np.array(b["size"])
            if not smoke and bottom < TOP_LAYER_Z:
                continue
            n += 1
            c = (p.name, int(b["id"]), float(x["mass"]), float(bottom), int(x["order"]), x)
            if best is None or (c[4] < best[4] if smoke else c[2] > best[2]):
                best = c
    return best, n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Telemetry of one executed cycle of HALO.", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    ap.add_argument(
        "loads",
        nargs="?",
        default=None,
        help="folder with exec/ and replay/ of HALO loads of the component analysis "
        "(default outputs/components, with --smoke outputs/smoke/components)",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="output folder (default outputs/cycle_telemetry, with --smoke outputs/smoke/cycle_telemetry)",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="log the first successful cycle of the first HALO load, whatever its grip and height",
    )
    a = ap.parse_args(argv)
    if a.loads is None:
        a.loads = str(common.default_out("components", a.smoke))
    if a.out is None:
        a.out = str(common.default_out("cycle_telemetry", a.smoke))
    common.check_install()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    found, n = pick(Path(a.loads), a.smoke)
    if found is None:
        sys.exit(
            f"no HALO load with a replay and a matching cycle in {a.loads}: "
            "run python paper/reproduce.py components first, or give the folder of the loads"
        )
    name, k_t, mass, bottom, order, row0 = found
    hold = name.split("_halo_")[0]
    seed = int(name.split("_s")[-1].split(".")[0])
    print(
        f"cycle: {name} bag {k_t} ({row0['kind']}, {mass:.1f} kg, bottom {bottom:.3f} m, order {order}), "
        f"{n} candidate placements",
        flush=True,
    )

    from holdfast import runner as RUN
    from holdfast.robot import payload as PL
    from holdfast.sim import executor as EX

    real = EX.execute
    rows, summary, done = [], {}, [False]

    def logged(scene, rc, k, rec, **kw):
        if done[0]:
            raise Stop("telemetry cycle done")
        if k != k_t:
            return real(scene, rc, k, rec, **kw)
        m, d = scene.model, scene.data
        H = float(scene.hold.height)
        bid = int(scene.bag_body[k])
        bag_geoms = np.array(
            [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid and (m.geom_contype[g] or m.geom_conaffinity[g])], int
        )
        upd, t_next, ref = rc.update, [float(d.time)], [None]
        t0 = float(d.time)

        def update():
            t = float(d.time)
            if t >= t_next[0]:
                t_next[0] = t + DT
                tr, dr = rc.torque_ratio(), rc.demand_ratio()
                arm_cl, arm_g = rc.ceiling_clearance(H)
                bag_cl = float(H - rc._geom_tops(d, bag_geoms).max()) if len(bag_geoms) else math.nan
                lvl = float(rc.suction_level())
                pull = float(m.actuator_gainprm[rc.suction_act, 0]) * lvl
                p, Rt = rc.tcp_pose()
                held = rc.held is not None and int(rc.held[0]) == bid
                carried = held and rc.payload_mass() >= 0.99 * float(m.body_mass[bid])
                need = shear = w_n = math.nan
                slip = math.nan
                if held:
                    r = d.xipos[bid] - p
                    need, shear, w_n = PL.grip_need(float(m.body_mass[bid]), r, Rt)
                    com_plate = Rt.T @ r
                    if carried and ref[0] is None:
                        ref[0] = com_plate.copy()
                    if ref[0] is not None:
                        slip = float(np.linalg.norm(com_plate - ref[0]))
                rows.append(
                    dict(
                        t=round(t - t0, 3),
                        held=int(held),
                        full_weight_carried=int(carried),
                        torque_ratio_max=float(tr.max()),
                        torque_ratio_joint=int(tr.argmax()) + 1,
                        demand_ratio_max=float(dr.max()),
                        over_limit=int(dr.max() > 1.0),
                        arm_ceiling_clearance=arm_cl,
                        arm_closest_geom=arm_g,
                        bag_ceiling_clearance=bag_cl,
                        suction_level=lvl,
                        suction_contact=int(rc.suction_in_contact()),
                        suction_pull_N=pull,
                        grip_need_N=need,
                        grip_shear_N=shear,
                        pull_margin=pull / need if need and need == need and need > 0 else math.nan,
                        shear_margin=(PL.GRIP_MU * max(pull - w_n, 0.0) / shear)
                        if shear and shear == shear and shear > 0
                        else math.nan,
                        slip_m=slip,
                        bag_x=float(d.xpos[bid][0]),
                        bag_y=float(d.xpos[bid][1]),
                        bag_z=float(d.xpos[bid][2]),
                        base_x=float(rc.base_pose()[0]),
                        base_y=float(rc.base_pose()[1]),
                    )
                )
            return upd()

        rc.update = update
        try:
            res = real(scene, rc, k, rec, **kw)
        finally:
            rc.update = upd
            done[0] = True
        summary.update(
            success=res["success"],
            time=res["time"],
            max_torque_ratio=res["max_torque_ratio"],
            ceiling_contact=res["ceiling_contact"],
            final_pose_error=res["final_pose_error"],
            info={x: y for x, y in res["info"].items() if isinstance(y, (int, float, str, bool))},
        )
        return res

    EX.execute = logged
    try:
        shutil.rmtree(out / "rerun", ignore_errors=True)  # a result file there would make the runner skip the load
        job = RUN.make_jobs(out / "rerun", [hold], [seed], ["halo"])[0]
        try:
            print(RUN.run_job(job), flush=True)
        except Stop:
            print("the run stopped after the logged cycle", flush=True)
    finally:
        EX.execute = real
    if not rows:
        sys.exit("the cycle was not reached")
    with open(out / "telemetry_cycle.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    def col(key):
        return np.array([r[key] for r in rows], float)

    car = col("full_weight_carried") > 0
    summ = dict(
        load=name,
        hold=hold,
        seed=seed,
        bag=k_t,
        kind=row0["kind"],
        mass_kg=mass,
        bottom_z_m=bottom,
        order=order,
        candidates_top_layer_top_grip=n,
        samples=len(rows),
        dt_s=DT,
        saved_load=dict(
            success=row0["success"],
            time=row0["time"],
            max_torque_ratio=row0["max_torque_ratio"],
            final_pose_error=row0["final_pose_error"],
            ceiling_contact=row0["ceiling_contact"],
        ),
        rerun=summary,
        reproduced=bool(abs(float(row0["final_pose_error"]) - float(summary.get("final_pose_error", math.nan))) < 1e-6),
        torque_ratio_max=float(np.nanmax(col("torque_ratio_max"))),
        demand_ratio_max=float(np.nanmax(col("demand_ratio_max"))),
        samples_over_limit=int(col("over_limit").sum()),
        min_arm_ceiling_clearance_m=float(np.nanmin(col("arm_ceiling_clearance"))),
        min_bag_ceiling_clearance_m=float(np.nanmin(col("bag_ceiling_clearance"))),
        min_pull_margin_carried=float(np.nanmin(col("pull_margin")[car])) if car.any() else math.nan,
        min_shear_margin_carried=float(np.nanmin(col("shear_margin")[car])) if car.any() else math.nan,
        max_slip_m=float(np.nanmax(col("slip_m"))) if np.isfinite(col("slip_m")).any() else math.nan,
    )
    (out / "telemetry_summary.json").write_text(json.dumps(summ, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in summ.items() if k not in ("rerun", "saved_load")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
