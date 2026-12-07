"""Pick-floor experiment of the paper (Fig. 7c, Online Resource 2 T2.3a and T2.3b): run the loads.

HALO with the free floor that the executor needs in front of the robot base
at the pick scaled by 0.6, 0.8, 1.0 (as built) and 1.2. Only the executor
rule changes, the planner is unchanged. Executed full loads on development
streams 100 to 109 of the A320 and 737-800 aft holds, one load per stream and
scale, without start-pose perturbation: 4 scales x 2 holds x 10 streams =
80 loads with the default scales.

The loads at scale 1.0 are the HALO loads of the component analysis: 1.0 is
the scale of every other run, and the replay that the component analysis
saves does not change a load. The paper run therefore ran the 60 loads of the
scales 0.6, 0.8 and 1.2 and took the 20 loads at scale 1.0 from the component
analysis. To do the same, run with --scales 0.6,0.8,1.2 and copy
outputs/components/exec/<hold>_halo_s<seed>.json into
outputs/pick_floor/scale_1.0/exec/, or run the four default scales. The loads
at scale 1.0 are the reference of the paired differences.

    python paper/reproduce.py pick_floor --procs 16
    python paper/reproduce.py pick_floor --scales 0.6,0.8,1.2 --procs 16

--smoke runs HALO at the scales 0.6 and 1.0 on stream 100 of the A320 hold,
2 bags each.

Results in --out: scale_<x>/exec/<hold>_halo_s<seed>.json (for example
scale_0.6/exec/a320_aft_halo_s100.json) and run.log. The raw outputs of the
paper hold the 80 loads in outputs/raw/pick_floor/scale_<x>/exec/, and the
loads at scale 1.0 there are copies of the HALO loads of the component
analysis.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

SCALES = [0.6, 0.8, 1.0, 1.2]


def main(argv=None) -> int:
    ap = common.parser("Pick-floor experiment: HALO with the required pick floor scaled.", "pick_floor")
    ap.add_argument("--scales", default=",".join(str(s) for s in SCALES), help="comma-separated pick-floor scales")
    a = ap.parse_args(argv)
    common.check_install()
    from holdfast import runner as RUN

    scales = [float(s) for s in a.scales.split(",")]
    holds, streams, n_bags = common.DEV_HOLDS, common.DEV_STREAMS, "full"
    if a.smoke:
        holds, streams, n_bags, scales = holds[:1], streams[:1], 2, [0.6, 1.0]
    jobs = []
    for s in scales:
        jobs += RUN.make_jobs(
            Path(a.out) / f"scale_{s}", holds, streams, ["halo"], n_bags=n_bags, options=dict(pick_floor_scale=s)
        )
    return 0 if common.run(jobs, a.procs, a.out, hours=a.hours) else 1


if __name__ == "__main__":
    sys.exit(main())
