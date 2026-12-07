"""Pick-floor experiment of the paper (Fig. 7c, Online Resource 2 T2.3a and T2.3b): measures of the loads of run.py.

Writes to --results (rows of the paper run):

- loads.csv (80): the measures of every executed full load, with its scale in
  the column pick_floor_scale
- summary.csv (8): per hold and scale, every measure as mean and 95% t half
  width over the 10 streams, the pooled success, the failed cycles by reason,
  and the paired difference to the scale 1.0 (as built) on the same streams
  with its p value (Holm adjustment over the 3 other scales of the hold)

Without the loads at scale 1.0, the difference and p value columns of
summary.csv stay empty and paper/analysis/make_tables.py does not build T2.3a
and T2.3b, which it builds from summary.csv and loads.csv.
paper/analysis/make_figures.py draws Fig. 7c (fig7c_pick_floor) from
summary.csv.

    python paper/reproduce.py pick_floor --analyze-only --runs outputs/raw/pick_floor
    python paper/reproduce.py figures --only fig7c_pick_floor
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Measures of the pick-floor loads.", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    ap.add_argument(
        "runs",
        nargs="?",
        default=str(common.OUTPUTS / "pick_floor"),
        help="output folder of run.py, or the downloaded raw outputs",
    )
    ap.add_argument("--results", default=None, help="folder for the CSV files (default <runs>/results)")
    a = ap.parse_args(argv)
    common.check_install()
    from holdfast.sim import measures as MS

    runs = Path(a.runs)
    res = Path(a.results) if a.results else runs / "results"
    rows = []
    for folder in sorted(runs.glob("scale_*")):
        for r in MS.read_loads(folder / "exec"):
            r["planner"] = folder.name  # one group per scale
            rows.append(r)
    if not rows:
        print("no executed full loads found (a smoke run has loads of a few bags only)")
        return 0
    order = sorted({r["planner"] for r in rows}, key=lambda n: float(n.split("_")[1]))
    loads = common.load_rows(rows)
    for d in loads:
        d["pick_floor_scale"] = float(d.pop("planner").split("_")[1])
    common.write_csv(res / "loads.csv", loads, ["pick_floor_scale"] + [f for f in common.LOAD_FIELDS if f != "planner"])
    summary = MS.summarize(rows, ref="scale_1.0", planners=order)
    for d in summary:
        d["pick_floor_scale"] = float(d.pop("planner").split("_")[1])
    fields = ["pick_floor_scale" if f == "planner" else f for f in common.summary_fields()]
    common.write_csv(res / "summary.csv", summary, fields)
    for r in summary:
        print(
            f"{r['hold']:10s} scale {r['pick_floor_scale']:.1f}: capacity {r['placed_mean']:5.1f} "
            f"+/- {r['placed_ci']:.1f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
