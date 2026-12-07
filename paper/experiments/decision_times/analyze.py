"""Decision-time pass of the paper (Online Resource 2 T2.4c): table of the planned loads of run.py.

Writes decision_times.csv (10 rows in the paper run) to --results: per hold
and setting, the loads, the decision time per bag (mean over the loads of the
per-load mean and of the per-load 90th percentile, and the largest over all
decisions), the exact arm checks per decision (pooled over the loads) and the
bags placed in the planned load up to the hold-full point (mean over the
loads). paper/analysis/make_tables.py builds T2.4c from it. The raw outputs
keep the decision times measured in the paper run, so the table written from
them is identical to the shipped file.

    python paper/reproduce.py decision_times --analyze-only --runs outputs/raw/decision_times
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
from run import SETTINGS  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Table of the decision-time pass.", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    ap.add_argument(
        "runs",
        nargs="?",
        default=str(common.OUTPUTS / "decision_times"),
        help="output folder of run.py, or the downloaded raw outputs",
    )
    ap.add_argument("--results", default=None, help="folder for the CSV file (default <runs>/results)")
    a = ap.parse_args(argv)
    runs = Path(a.runs)
    res = Path(a.results) if a.results else runs / "results"
    rows = [json.loads(p.read_text(encoding="utf-8"))["row"] for p in sorted((runs / "plan").glob("*.json"))]
    out = []
    for h in sorted({r["hold"] for r in rows}):
        for m in SETTINGS:
            r = [x for x in rows if x["hold"] == h and x["planner"] == m]
            if not r:
                continue
            out.append(
                dict(
                    hold=h,
                    setting=m,
                    loads=len(r),
                    decision_s_mean=float(np.mean([x["dec_mean"] for x in r])),
                    decision_s_p90=float(np.mean([x["dec_p90"] for x in r])),
                    decision_s_max=float(max(x["dec_max"] for x in r)),
                    exact_checks_per_decision=sum(x["arm_checks"] for x in r) / sum(x["decisions"] for x in r),
                    placed_planned_to_stop=float(np.mean([x["n_placed"] for x in r])),
                )
            )
    if not out:
        print("no planned loads found")
        return 0
    common.write_csv(res / "decision_times.csv", out, nd=6)
    for d in out:
        print(
            f"{d['hold']:10s} {d['setting']:24s} {d['decision_s_mean']:6.2f} s per bag, "
            f"{d['exact_checks_per_decision']:5.1f} exact checks per decision"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
