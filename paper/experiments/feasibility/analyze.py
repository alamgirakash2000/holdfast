"""Feasibility analysis of the paper (Fig. 7b, Online Resource 2 T2.2a to T2.2d): write the tables.

Reads <runs>/states/ (the state files of run.py) and writes the row files and
the tables into --results. When <runs> has no states/ folder, it reads the
row files <runs>/probe_rows.csv and <runs>/unchecked_rows.csv instead, such as
the shipped copies in paper/results/feasibility/. Results (rows of the paper
run):

- probe_rows.csv (600): one row per state and probe, the count of candidates
  per first failing rule, the feasible candidates per level and whether at
  least one is feasible
- level_table.csv (36) and level_table.md: per level, stage, hold and planner,
  the share of probes with a feasible candidate, the mean number of feasible
  candidates and the share of candidates removed by each rule
- unchecked_rows.csv (120): one row per state, the decision of the planner and
  the candidates it left unchecked, and unchecked_table.md with their means
  per stage, hold and planner
- timing.md: run times and the number of exact checks (only from state files)

paper/analysis/make_tables.py builds T2.2a and T2.2b from level_table.csv,
T2.2c from probe_rows.csv and T2.2d from unchecked_rows.csv, and
paper/analysis/make_figures.py draws Fig. 7b (fig7b_feasibility) from
level_table.csv. From the shipped row files, the level_table.csv written is
identical to the shipped file:

    python paper/reproduce.py feasibility --analyze-only --runs paper/results/feasibility
    python paper/reproduce.py figures --only fig7b_feasibility
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402

ROW_FILES = ("probe_rows.csv", "unchecked_rows.csv")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Feasibility analysis: tables from the state files or the row files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "runs",
        nargs="?",
        default=str(common.OUTPUTS / "feasibility"),
        help="output folder of run.py, or a folder with the row files",
    )
    ap.add_argument("--results", default=None, help="folder for the tables (default: <runs>)")
    a = ap.parse_args(argv)
    common.check_install()
    sys.path.insert(0, str(HERE))
    import feasibility as F

    runs = Path(a.runs)
    out = Path(a.results) if a.results else runs
    if not (runs / "states").is_dir():
        missing = [f for f in ROW_FILES if not (runs / f).exists()]
        if missing:
            sys.exit(f"{runs} has neither a states/ folder nor the row files {', '.join(missing)}")
        if out.resolve() != runs.resolve():
            out.mkdir(parents=True, exist_ok=True)
            for f in ROW_FILES:
                shutil.copyfile(runs / f, out / f)
    elif out.resolve() != runs.resolve():
        out.mkdir(parents=True, exist_ok=True)
        shutil.copytree(runs / "states", out / "states", dirs_exist_ok=True)
    F.summarize(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
