"""Training of the learned reference planners (Online Resource 1 F1.1): summary of the runs of run.py.

Includes a planner only when its folder holds best.json, the result of the
checkpoint selection. Writes to --results (rows of the paper run):

- <planner>/train_log.csv (179 for PCT, 383 for GOPT, 752 for hierarchical
  RL): copy of the training curve
- <planner>/select.csv (40 per planner, 4 snapshots x 2 holds x 5 streams):
  copy of the snapshot scores
- <planner>/selection.json: copy of best.json
- selection.csv (12): per planner and scored snapshot, the mean planned fill
  on the development streams and whether it was chosen

The shipped files in paper/results/policy_training/ are the records of the
paper training. paper/analysis/make_figures.py draws F1.1
(F1_1_training_curves) from train_log.csv and selection.json of each planner:

    python paper/reproduce.py policy_training --analyze-only --runs outputs/policy_training
    python paper/reproduce.py figures --only F1_1_training_curves
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

PLANNERS = ["pct", "gopt", "hierarchical_rl"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Summary of the training runs.", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    ap.add_argument("runs", nargs="?", default=str(common.OUTPUTS / "policy_training"), help="output folder of run.py")
    ap.add_argument("--results", default=None, help="folder for the results (default <runs>/results)")
    a = ap.parse_args(argv)
    runs = Path(a.runs)
    res = Path(a.results) if a.results else runs / "results"
    rows = []
    for p in PLANNERS:
        src = runs / p
        if not (src / "best.json").exists():
            continue
        (res / p).mkdir(parents=True, exist_ok=True)
        for f in ("train_log.csv", "select.csv"):
            if (src / f).exists():
                shutil.copyfile(src / f, res / p / f)
        sel = json.loads((src / "best.json").read_text(encoding="utf-8"))
        shutil.copyfile(src / "best.json", res / p / "selection.json")
        for ck, fill in sel["all"].items():
            rows.append(dict(planner=p, snapshot=ck, mean_planned_fill=fill, chosen=int(ck == sel["best"])))
    if not rows:
        print("no finished training run found")
        return 0
    common.write_csv(res / "selection.csv", rows, nd=6)
    return 0


if __name__ == "__main__":
    sys.exit(main())
