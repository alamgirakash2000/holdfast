"""A minimal new planner, run through the benchmark protocol on one stream.

DeepestLowest places a visible bag in the candidate slot that is deepest in
the hold (largest x2) and then lowest (smallest z1), and prefers the first
visible bag (lowest buffer index) when two bags tie. It subclasses
CandidatePlanner, so the stream protocol, the exact arm checks and the robot
execution come from the benchmark, and the planner only orders the
candidates.

    python examples/custom_planner.py                 # one executed full load (about 20 to 40 minutes)
    python examples/custom_planner.py --n-bags 3      # a quick check

Options: --hold (default a320_aft), --seed (stream seed, default 100),
--n-bags ("full" or a number) and --out (result folder).

To run it on a whole test set with scripts/run_benchmark.py, put the class in
an importable module and write a planner config with kind
"my_module:DeepestLowest" (see docs/planner_api.md).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from holdfast import paths
from holdfast import runner as RUN
from holdfast.planners import registry as REG
from holdfast.planners.base import CandidatePlanner


class DeepestLowest(CandidatePlanner):
    """Deepest slot first, then the lowest, then the earliest visible bag."""

    def order(self, sm, buffer, candidates):
        """All (bag index, candidate index) pairs, sorted by largest x2, then smallest z1, then bag index."""
        pairs = [(bi, ci) for bi, cs in enumerate(candidates) for ci in range(len(cs))]
        return sorted(pairs, key=lambda p: (-candidates[p[0]][p[1]].box[3], candidates[p[0]][p[1]].box[2], p[0]))


REG.register("deepest_lowest", DeepestLowest)


def main(argv=None) -> int:
    """Run DeepestLowest on one stream in this process, print the result and return the exit code."""
    ap = argparse.ArgumentParser(description="Run a minimal custom planner on one stream.")
    ap.add_argument("--hold", default="a320_aft")
    ap.add_argument("--seed", type=int, default=100, help="stream seed (100 is a development stream)")
    ap.add_argument("--n-bags", default="full", help='"full" or a number of bags')
    ap.add_argument("--out", default=str(paths.OUTPUTS / "custom_planner"))
    a = ap.parse_args(argv)
    n_bags = "full" if a.n_bags == "full" else int(a.n_bags)
    job = RUN.make_jobs(
        a.out, [a.hold], [a.seed], [("deepest_lowest", "deepest_lowest", dict(K=2))], mode="exec", n_bags=n_bags
    )[0]
    res = RUN.run_job(job)  # in this process, so the registration above holds
    if res.startswith("error"):
        print(res, file=sys.stderr)
        return 1
    row = json.loads(Path(res).read_text(encoding="utf-8"))["row"]
    print(
        f"{row['planner']} on {row['hold']} stream {row['seed']}: {row['n_placed']} of {row['n_planned']} "
        f"planned bags placed, {row['n_bags']} bags arrived, executed fill {100 * row['exec_fill']:.1f}%"
    )
    print(f"result: {res}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
