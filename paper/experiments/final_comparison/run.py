"""Final comparison of the paper (Table 3, Fig. 5, Fig. 7d, Online Resource 2 T2.1, F2.1, F2.2): run the loads.

Executed full loads of the 12 planners of the benchmark (HALO and the 11
reference planners: halo, far_to_near, deepest_bottom_left, extreme_points,
ems_best_fit, heightmap_min, ramp_agent_rules, tsaw, pct, gopt,
hierarchical_rl and offline_order_search) with the settings of
benchmark_holdfast/configs/planners/<name>.toml. The learned planners use the
trained weights of the benchmark assets. The settings were fixed before the
loads ran, in the record frozen_record/frozen_methods.json of this folder,
shipped unchanged with the planner names of the code of the paper runs.

The three test sets of benchmark_holdfast/configs/test_sets.toml:

    report  A320 and 737-800 aft holds, streams 0 to 19, train bag split,
            12 planners x 2 holds x 20 streams x 2 repeats = 960 loads
    a220    A220-300 aft hold, streams 1000 to 1029, test bag split,
            12 x 30 x 2 = 720 loads
    a321    A321neo aft hold, streams 2000 to 2029, test bag split,
            12 x 30 x 2 = 720 loads

Every stream runs in repeats 1 and 2, each with its own perturbation of the
start pose of the arriving bags (see common.py). The offline order search
first plans every stream once into the plan_offline/ folder of the first
repeat (the plan does not depend on the repeat), the plan is copied to the
other repeats, and then it is executed in each repeat like the loads of the
other planners.

    python paper/reproduce.py final_comparison --procs 24
    python paper/reproduce.py final_comparison --test-sets report --planners halo,tsaw --procs 8

--smoke runs HALO, deepest-bottom-left fill and PCT (when --planners is all)
on stream 0 of the A320 hold of the test set report, 2 bags each, in repeat 1.

Results in --out:

- <test set>/repeat_<r>/exec/<hold>_<planner>_s<seed>.json: one load
- <test set>/repeat_<r>/plan_offline/<hold>_offline_order_search_s<seed>.json:
  the plan of the offline order search for one stream
- <test set>/run.log, and <test set>/repeat_<r>/errors.log when a load failed
  with an error

The paper run took about 17.5 h per repeat of all three test sets on a
24-core workstation with 24 processes. The raw outputs of the paper hold every
load in outputs/raw/final_comparison/<test set>/repeat_<r>/exec/ and the
offline plans in repeat_1/plan_offline/. The report folders also hold the
replays of the HALO loads on stream 0 of both holds in both repeats, which
run.py does not write.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

TEST_SETS = ["report", "a220", "a321"]


def plan_worker(job) -> str:
    """Make the offline plan of one stream (a job of the offline order search)."""
    from holdfast import runner as RUN

    try:
        RUN._one_thread()
        RUN.offline_plan(job, job["split"])
        return f"plan {job['hold']} s{job['seed']}"
    except Exception as e:  # logged by the pool, the run goes on
        return f"error plan {job['hold']} s{job['seed']}: {type(e).__name__}: {e}"


def main(argv=None) -> int:
    ap = common.parser("Final comparison: executed full loads of the 12 planners.", "final_comparison")
    ap.add_argument("--test-sets", default=",".join(TEST_SETS), help="comma-separated test sets")
    ap.add_argument("--planners", default="all", help="comma-separated public planner names, or all")
    ap.add_argument("--repeats", default=None, help="comma-separated repeats (default: those of the test set, 1,2)")
    a = ap.parse_args(argv)
    common.check_install()
    from holdfast import runner as RUN
    from holdfast import test_sets as TS
    from holdfast.planners import registry as REG

    names = list(REG.REFERENCE_PLANNERS) if a.planners == "all" else a.planners.split(",")
    sets = a.test_sets.split(",")
    n_bags, seeds_cut = "full", None
    if a.smoke:
        # three planners (HALO, one heuristic, one learned) on one A320 stream, 2 bags, one repeat
        sets, n_bags, seeds_cut = ["report"], 2, 1
        if a.planners == "all":
            names = ["halo", "deepest_bottom_left", "pct"]
    ok = True
    for name in sets:
        ts = TS.get(name)
        holds = ts.holds[:1] if a.smoke else ts.holds
        seeds = ts.seeds[:seeds_cut] if seeds_cut else ts.seeds
        repeats = (
            [int(r) for r in a.repeats.split(",")]
            if a.repeats
            else (list(ts.repeats)[:1] if a.smoke else list(ts.repeats))
        )
        out = Path(a.out) / name
        specs = [REG.spec(n) for n in names]
        online = [s for s in specs if s[1] != "offline"]
        offline = [s for s in specs if s[1] == "offline"]
        if offline:
            first = out / f"repeat_{repeats[0]}"
            plans = RUN.make_jobs(first, holds, seeds, offline, mode="exec", split=ts.split, n_bags=n_bags)
            todo = [
                j
                for j in plans
                if not (first / "plan_offline" / RUN.result_name(j["hold"], j["planner"], j["seed"])).exists()
            ]
            print(f"{name}: offline plans of {len(todo)} streams", flush=True)
            if todo:
                ok &= RUN.run_jobs(todo, a.procs, out / "run.log", hours=a.hours, worker=plan_worker)
            for r in repeats[1:]:
                for p in (first / "plan_offline").glob("*.json"):
                    dst = out / f"repeat_{r}" / "plan_offline" / p.name
                    if not dst.exists():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(p, dst)
        jobs = []
        for r in repeats:
            jobs += RUN.make_jobs(
                out / f"repeat_{r}",
                holds,
                seeds,
                online + offline,
                mode="exec",
                split=ts.split,
                n_bags=n_bags,
                options=dict(repeat=r),
            )
        print(
            f"{name}: {len(jobs)} loads ({len(specs)} planners, {len(holds)} holds, {len(seeds)} streams, "
            f"repeats {repeats})",
            flush=True,
        )
        ok &= common.run(jobs, a.procs, out, hours=a.hours)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
