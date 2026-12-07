"""Repeatability study of the paper (Online Resource 2 T2.6a to T2.6c): run the loads.

How much a load changes when the same inputs run twice, and when the start
pose of the arriving bags changes by less than 1 mm. Two parts, executed full
loads on the A320 and 737-800 aft holds up to the hold-full point:

- determinism: HALO on development stream 100, run twice with identical
  inputs and no start-pose perturbation (determinism_a, determinism_b),
  2 runs x 2 holds = 4 loads
- perturbed repeats: HALO and deepest-bottom-left fill on development streams
  100 to 104 in repeats 1 to 5 (repeat_<r>), 2 planners x 2 holds x 5 streams
  x 5 repeats = 100 loads. Repeat r moves the start pose of every arriving bag
  on the belt end by x, y ~ N(0, 0.5 mm) and yaw ~ N(0, 0.05 deg), seeded by
  (r, stream, bag).

The within-stream spread of the capacity of HALO over the repeats set the
number of repeats (2) of the final comparison. The perturbed repeats show
that a start-pose change below 1 mm can move a single load by up to 11 bags.
The paper run took 3.1 h on 16 processes of a 24-core workstation.

    python paper/reproduce.py repeatability --procs 16

--smoke runs HALO on stream 100 of the A320 hold, 2 bags per load: the
determinism pair and repeat 1 (3 loads). analyze.py writes determinism.csv
from these short loads (the capacity columns then hold the bags placed in the
short load) and no repeat table, because the repeat table needs full loads.

Results in --out: <part>/exec/<hold>_<planner>_s<seed>.json, with <part> one
of determinism_a, determinism_b and repeat_1 to repeat_5, and run.log. The raw
outputs of the paper hold the 104 loads in outputs/raw/repeatability/<part>/exec/.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

PLANNERS = ["halo", "deepest_bottom_left"]
REPEATS = [1, 2, 3, 4, 5]


def jobs(out: Path, smoke: bool):
    from holdfast import runner as RUN

    holds = ["a320_aft"] if smoke else common.DEV_HOLDS
    n_bags = 2 if smoke else "full"
    J = []
    for part in ("determinism_a", "determinism_b"):
        J += RUN.make_jobs(out / part, holds, [100], ["halo"], n_bags=n_bags)
    if smoke:
        J += RUN.make_jobs(out / "repeat_1", holds, [100], ["halo"], n_bags=n_bags, options=dict(repeat=1))
        return J
    for r in REPEATS:
        J += RUN.make_jobs(
            out / f"repeat_{r}", holds, common.SHORT_STREAMS, PLANNERS, n_bags=n_bags, options=dict(repeat=r)
        )
    return J


def main(argv=None) -> int:
    ap = common.parser("Repeatability: determinism pair and perturbed repeats.", "repeatability")
    a = ap.parse_args(argv)
    common.check_install()
    return 0 if common.run(jobs(Path(a.out), a.smoke), a.procs, a.out, hours=a.hours) else 1


if __name__ == "__main__":
    sys.exit(main())
