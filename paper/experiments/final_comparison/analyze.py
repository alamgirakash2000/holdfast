"""Final comparison of the paper (Table 3, Fig. 5, Fig. 7d, Online Resource 2 T2.1, F2.1, F2.2): measures of the loads.

Reads <runs>/<test set>/repeat_<r>/exec/*.json. Each stream is first averaged
over its repeats. Writes to --results (rows of the paper run):

- loads.csv (2,400): the measures of every executed full load
  (holdfast.sim.measures): the capacity (bags placed before the hold-full
  point), the loaded share, the bags placed among the first 40 arrivals, the
  volume use, the success of the cycles, the failed cycles by reason, the
  throughput, the cycles per placed bag, the decision time and the exact arm
  checks per bag
- streams.csv (1,200): per test set, hold, planner and stream, the mean over
  the repeats
- summary.csv (48): per test set, hold and planner, every measure as mean and
  95% t half width over the streams, the pooled success, the failed cycles by
  reason, and the paired difference to HALO on the same streams with the
  two-sided paired t-test p value of the capacity and its Holm adjustment over
  the 11 comparisons with HALO in the hold
- offline_plans.csv (100): plan time and planned bags of the offline order
  search, one row per stream

paper/analysis/make_tables.py builds Table 3 from streams.csv and T2.1a, T2.1b
and T2.1c from summary.csv, streams.csv and offline_plans.csv.
paper/analysis/make_figures.py draws Fig. 5 (fig5_final_comparison), Fig. 7d
(fig7d_failures), F2.1 (F2_1_failures) and F2.2 (F2_2_paired_capacity).
python paper/reproduce.py compare prints, for every test set, hold and
planner, the new and the published capacity and whether the new mean lies
within the published interval.

    python paper/reproduce.py final_comparison --analyze-only --runs outputs/raw/final_comparison
    python paper/reproduce.py tables --results outputs/final_comparison/results
    python paper/reproduce.py compare --results outputs/final_comparison/results
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Measures of the final comparison loads.", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    ap.add_argument(
        "runs",
        nargs="?",
        default=str(common.OUTPUTS / "final_comparison"),
        help="output folder of run.py, or the downloaded raw outputs",
    )
    ap.add_argument("--results", default=None, help="folder for the CSV files (default <runs>/results)")
    a = ap.parse_args(argv)
    common.check_install()
    from holdfast.planners import registry as REG
    from holdfast.sim import measures as MS

    runs = Path(a.runs)
    res = Path(a.results) if a.results else runs / "results"
    loads, streams, summary, plans = [], [], [], []
    order = list(REG.REFERENCE_PLANNERS)
    for ts in sorted(p.name for p in runs.iterdir() if p.is_dir() and any(p.glob("repeat_*/exec/*.json"))):
        rows = []
        for folder in sorted((runs / ts).glob("repeat_*/exec")):
            rows += MS.read_loads(folder)
        if not rows:
            print(f"{ts}: no executed full loads (a smoke run has loads of a few bags only)")
            continue
        loads += common.load_rows(rows, dict(test_set=ts))
        streams += [dict(test_set=ts, **r) for r in common.stream_rows(rows)]
        planners = sorted({r["planner"] for r in rows}, key=lambda m: order.index(m) if m in order else len(order))
        summary += [dict(test_set=ts, **r) for r in MS.summarize(rows, ref="halo", planners=planners)]
        for p in sorted((runs / ts).glob("repeat_*/plan_offline/*.json")):
            if p.parent.parent.name != sorted((runs / ts).glob("repeat_*"))[0].name:
                continue  # the same plan is copied into every repeat
            d = json.loads(p.read_text(encoding="utf-8"))
            plans.append(
                dict(
                    test_set=ts,
                    hold=d["hold"],
                    seed=d["seed"],
                    n_stream=d["n_stream"],
                    n_planned=d["info"].get("n_placed"),
                    t_plan=d["info"].get("t_plan"),
                )
            )
        print(f"{ts}: {len(rows)} executed full loads, {len(planners)} planners")
    if not loads:
        print("no executed full loads found, nothing to summarize")
        return 0
    common.write_csv(res / "loads.csv", loads, ["test_set"] + common.LOAD_FIELDS)
    common.write_csv(res / "streams.csv", streams, ["test_set"] + common.STREAM_FIELDS)
    common.write_csv(res / "summary.csv", summary, ["test_set"] + common.summary_fields())
    if plans:
        common.write_csv(res / "offline_plans.csv", plans)
    print(f"{'test set':8s} {'hold':10s} {'planner':22s} {'capacity':>14s} {'difference to HALO':>20s}")
    for r in summary:
        d = "" if r["planner"] == "halo" else f"{r['d_placed_mean']:+.2f} +/- {r['d_placed_ci']:.2f}"
        print(
            f"{r['test_set']:8s} {r['hold']:10s} {r['planner']:22s} {r['placed_mean']:6.2f} +/- {r['placed_ci']:5.2f} "
            f"{d:>20s}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
