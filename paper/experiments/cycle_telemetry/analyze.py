"""Cycle telemetry of the paper (Fig. 4): the result files of the logged cycle.

run.py writes the telemetry of the cycle into its output folder. This script
checks the two files, copies them into --results and prints the cycle and its
extremes:

- telemetry_cycle.csv: one row per sample of 0.05 s of simulated time
- telemetry_summary.json: the cycle, the extremes, and whether the rerun
  reproduced the saved cycle

No script of paper/analysis/ draws Fig. 4, which shows the numbers of this
cycle.

    python paper/reproduce.py cycle_telemetry --analyze-only --runs paper/results/cycle_telemetry
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

FILES = ("telemetry_cycle.csv", "telemetry_summary.json")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Cycle telemetry: check and copy the result files of run.py.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("runs", nargs="?", default=str(common.OUTPUTS / "cycle_telemetry"), help="output folder of run.py")
    ap.add_argument("--results", default=None, help="folder for the result files (default <runs>/results)")
    a = ap.parse_args(argv)
    runs = Path(a.runs)
    res = Path(a.results) if a.results else runs / "results"
    missing = [f for f in FILES if not (runs / f).exists()]
    if missing:
        sys.exit(f"{runs} has no {', '.join(missing)}: run the experiment first")
    res.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        if (runs / f).resolve() != (res / f).resolve():
            shutil.copyfile(runs / f, res / f)
    with open(runs / FILES[0], encoding="utf-8") as f:
        n = sum(1 for _ in f) - 1
    summ = json.loads((runs / FILES[1]).read_text(encoding="utf-8"))
    print(f"{n} samples, result files in {res}")
    print(json.dumps({k: v for k, v in summ.items() if k not in ("rerun", "saved_load")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
