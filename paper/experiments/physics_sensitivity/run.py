"""Physics sensitivity of the paper (Online Resource 2 T2.5): run the loads.

HALO and deepest-bottom-left fill in the simulated world as built and with one
physics value changed:

    as_built                               no change
    friction_0.5, friction_0.8, friction_1.2
                                           the friction of every bag contact
                                           times 0.5, 0.8 or 1.2 (also in the
                                           settle check of HALO)
    fabric_vacuum_0.6, fabric_vacuum_0.8   the vacuum share of polyester and
                                           nylon bags set to 0.6 or 0.8 (0.7 as
                                           built)

Only the simulated world changes. The planners, the reach tables and the
exact arm checks keep the values as built. Executed full loads on development
streams 100 to 104 of the A320 and 737-800 aft holds, one load per stream and
setting, without start-pose perturbation: 6 settings x 2 planners x 5 streams
x 2 holds = 120 loads. The paper run took about 13 h on 14 processes of an
AMD Ryzen 9 7940HS CPU.

    python paper/reproduce.py physics_sensitivity --procs 14

--smoke runs HALO in the settings as_built and friction_0.5 on stream 100 of
the A320 hold, 2 bags each.

Results in --out: <setting>/exec/<hold>_<planner>_s<seed>.json and run.log.
The raw outputs of the paper hold the 120 loads in
outputs/raw/physics_sensitivity/<setting>/exec/.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

PLANNERS = ["halo", "deepest_bottom_left"]
SETTINGS = ["as_built", "friction_0.5", "friction_0.8", "friction_1.2", "fabric_vacuum_0.6", "fabric_vacuum_0.8"]


def main(argv=None) -> int:
    ap = common.parser(
        "Physics sensitivity: HALO and deepest-bottom-left fill in changed worlds.", "physics_sensitivity"
    )
    ap.add_argument("--settings", default=",".join(SETTINGS), help="comma-separated world settings")
    a = ap.parse_args(argv)
    common.check_install()
    from holdfast import runner as RUN

    settings = a.settings.split(",")
    holds, streams, planners, n_bags = common.DEV_HOLDS, common.SHORT_STREAMS, PLANNERS, "full"
    if a.smoke:
        holds, streams, planners, n_bags, settings = holds[:1], streams[:1], ["halo"], 2, ["as_built", "friction_0.5"]
    jobs = []
    for s in settings:
        world = None if s == "as_built" else s
        jobs += RUN.make_jobs(Path(a.out) / s, holds, streams, planners, n_bags=n_bags, options=dict(world=world))
    return 0 if common.run(jobs, a.procs, a.out, hours=a.hours) else 1


if __name__ == "__main__":
    sys.exit(main())
