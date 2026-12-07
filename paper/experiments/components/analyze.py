"""Component analysis of the paper (Fig. 8, Online Resource 2 T2.4a and T2.4b): measures of the loads of run.py.

Writes to --results (row counts of the paper run):

- loads.csv (200 rows): the measures of every executed full load
  (holdfast.sim.measures), the column planner holds the variant
- summary.csv (20 rows): per hold and variant, every measure as mean and 95% t
  half width over the 10 streams, the pooled success, the failed cycles by
  reason, and the paired difference to HALO on the same streams with its
  p value (Holm adjustment over the 9 other variants of the hold). The order
  of the variants in --config sets the row order.

paper/analysis/make_tables.py builds T2.4a and T2.4b from summary.csv and
loads.csv, and paper/analysis/make_figures.py draws Fig. 8 (fig8_components)
from summary.csv with the labels of config.toml:

    python paper/reproduce.py components --analyze-only --runs outputs/raw/components
    python paper/reproduce.py figures --only fig8_components
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Measures of the component analysis loads.", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    ap.add_argument(
        "runs",
        nargs="?",
        default=str(common.OUTPUTS / "components"),
        help="output folder of run.py, or the downloaded raw outputs",
    )
    ap.add_argument("--results", default=None, help="folder for the CSV files (default <runs>/results)")
    ap.add_argument(
        "--config",
        default=str(common.COMPONENTS_CONFIG),
        help="the variant file (it sets the row order of summary.csv)",
    )
    a = ap.parse_args(argv)
    common.check_install()
    from holdfast.sim import measures as MS

    runs = Path(a.runs)
    res = Path(a.results) if a.results else runs / "results"
    rows = MS.read_loads(runs / "exec")
    if not rows:
        print("no executed full loads found (a smoke run has loads of a few bags only)")
        return 0
    order = list(common.load_variants(a.config)["variants"])
    found = sorted({r["planner"] for r in rows}, key=lambda m: order.index(m) if m in order else len(order))
    common.write_csv(res / "loads.csv", common.load_rows(rows), common.LOAD_FIELDS)
    summary = MS.summarize(rows, ref="halo", planners=found)
    common.write_csv(res / "summary.csv", summary, common.summary_fields())
    for r in summary:
        d = "" if r["planner"] == "halo" else f"{r['d_placed_mean']:+.1f} +/- {r['d_placed_ci']:.1f}"
        print(f"{r['hold']:10s} {r['planner']:24s} capacity {r['placed_mean']:5.1f} {d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
