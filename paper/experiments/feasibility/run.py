"""Feasibility analysis of the paper (Fig. 7b, Online Resource 2 T2.2a to T2.2d): compute the states.

At saved states of the executed full loads of HALO and deepest-bottom-left
fill, every candidate slot of five probe bags is counted under the first
planner or executor rule that it fails. The rules form three feasibility
levels: geometry (level 1), robot capability (level 2) and operation
(level 3). The analysis also counts the candidates that the planner of the
load left unchecked because its budget of exact arm checks ran out. It runs no
physics simulation. feasibility.py does the work, and its docstring gives the
states, the probes, every rule and the unchecked candidates in detail.

The loads are those of the component analysis with their replays, on the
development streams 100 to 109 of the A320 and 737-800 aft holds: a new run
(outputs/components, the default, so run python paper/reproduce.py components
first) or the downloaded loads of the paper (outputs/raw/components). Three
states per load (p25, p50 and full): 2 planners x 2 holds x 10 streams x
3 stages = 120 states in the paper run. The exact part checks every candidate
in the paper run, without sampling.

    python paper/reproduce.py feasibility --procs 8
    python paper/reproduce.py feasibility outputs/raw/components --procs 8

A stopped run resumes when the same command runs again: the states that
already have a file in states/ are skipped. At the end the command writes the
tables of analyze.py into --out. The other options of feasibility.py (--holds,
--seeds, --planners, --stages, --sample, --limit, --no-unchecked) are passed
on, see python paper/experiments/feasibility/feasibility.py --help.

--smoke takes the first hold, planner and stream of the lists (A320, HALO,
stream 100), the stage full and the probe heavy_hard, a few minutes on one
core. Any folder with the loads and replays of the component analysis works as
input, also the output of the smoke run of the component analysis (the default
with --smoke).

Results in --out (rows of the paper run): states/<hold>_<planner>_s<seed>_<stage>.json
(120 files, one per state, with the counts of every probe, the unchecked
candidates and the timing), probe_rows.csv (600), level_table.csv (36) and
level_table.md, unchecked_rows.csv (120), unchecked_table.md and timing.md.
analyze.py describes them.

The raw outputs hold the loads and replays of the component analysis but not
the state files of this analysis, so the shipped tables are rebuilt either by
this command on outputs/raw/components (about 1 h on 8 processes), or, for the
level table only, by analyze.py from the shipped row files. The column
t_decision of unchecked_rows.csv is a wall-clock time and differs from run to
run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402


def main(argv=None) -> int:
    ap = common.Parser(
        out_name="feasibility",
        description="Feasibility analysis: first failing rule of every candidate slot at saved states.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="The other options of feasibility.py (--holds, --seeds, --planners, --stages, --sample, --limit, "
        "--no-unchecked) are passed on, see python paper/experiments/feasibility/feasibility.py --help.",
    )
    ap.add_argument(
        "loads",
        nargs="?",
        default=None,
        help="result folder with exec/ and replay/ of the component analysis "
        "(default outputs/components, with --smoke outputs/smoke/components)",
    )
    ap.add_argument("--procs", type=int, default=1, help="worker processes")
    ap.add_argument(
        "--out",
        default=None,
        help="output folder (default outputs/feasibility, with --smoke outputs/smoke/feasibility)",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="a short version: the A320 hold, HALO, stream 100, the stage full and the probe heavy_hard",
    )
    a, rest = ap.parse_known_args(argv)
    if a.loads is None:
        a.loads = str(common.default_out("components", a.smoke))
    common.check_install()
    if not (Path(a.loads) / "exec").is_dir():
        sys.exit(f"no exec/ folder in {a.loads}: run python paper/reproduce.py components first, or give the folder")
    sys.path.insert(0, str(HERE))
    import feasibility as F

    F.main([a.loads, "--out", a.out, "--procs", str(a.procs)] + (["--smoke"] if a.smoke else []) + rest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
