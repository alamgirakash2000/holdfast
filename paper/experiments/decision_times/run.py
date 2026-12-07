"""Decision-time pass of the paper (Online Resource 2 T2.4c): run the planned loads.

HALO with five look-ahead settings, variants of the component analysis
(paper/experiments/components/config.toml):

    halo_no_lookahead_term  HALO without the look-ahead term
    halo                    HALO (3 visible bags, depth 2)
    halo_w3_d3              HALO, 3 visible bags, depth 3
    halo_w5_d2              HALO, 5 visible bags, depth 2
    halo_w5_d3              HALO, 5 visible bags, depth 3

Each setting plans the loads of development streams 100 to 104 of the A320
and 737-800 aft holds up to the hold-full point: 5 settings x 5 streams x
2 holds = 50 planned loads. A planned load is planning only, without robot
motion (a kinematic load). The decision time does not depend on the physics
executor, so planned loads measure it without the work of the simulation.

The decision time is a wall-clock time. Keep the default of one process and
run nothing else on the machine. With --procs above 1 the script prints a
note, because the processes share the CPU and slow every decision. The paper
pass took 3 h on one process of an AMD Ryzen 9 7940HS CPU.

    python paper/reproduce.py decision_times

--smoke plans 3 bags of stream 100 of the A320 hold with the settings
halo_no_lookahead_term and halo. analyze.py also writes a table from these
short loads.

Results in --out: plan/<hold>_<setting>_s<seed>.json, one result file per
planned load, and run.log. The raw outputs of the paper hold the 50 planned
loads in outputs/raw/decision_times/plan/.

On one machine the planned loads are deterministic: the same command gives the
same placements and the same exact checks. The decision times depend on the
CPU and on the other work on the machine, so a new pass gives other times.
python paper/reproduce.py compare prints the times of a new pass next to those
of the paper, with their ratio.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

SETTINGS = ["halo_no_lookahead_term", "halo", "halo_w3_d3", "halo_w5_d2", "halo_w5_d3"]


def main(argv=None) -> int:
    ap = common.parser("Decision-time pass: planned loads of five look-ahead settings of HALO.", "decision_times")
    a = ap.parse_args(argv)
    common.check_install()
    from holdfast import runner as RUN

    variants = common.load_variants()["variants"]
    holds, streams, n_bags, settings = common.DEV_HOLDS, common.SHORT_STREAMS, "full", SETTINGS
    if a.smoke:
        holds, streams, n_bags, settings = holds[:1], streams[:1], 3, ["halo_no_lookahead_term", "halo"]
    specs = [common.variant_spec(n, variants[n])[0] for n in settings]
    jobs = RUN.make_jobs(a.out, holds, streams, specs, mode="plan", n_bags=n_bags)
    if a.procs != 1:
        print("note: the paper pass ran in one process, more processes share the CPU and slow every decision")
    return 0 if common.run(jobs, a.procs, a.out, hours=a.hours) else 1


if __name__ == "__main__":
    sys.exit(main())
