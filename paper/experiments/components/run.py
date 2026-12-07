"""Component analysis of the paper (Fig. 8, Online Resource 2 T2.4a and T2.4b): run the loads.

HALO with one of its components removed or changed, with more visible bags or
a deeper look-ahead, and with the small plate gripper, next to
deepest-bottom-left fill as a reference. analyze.py measures the change in
capacity against HALO on the same streams. The variants are listed in
config.toml. Each one is a planner of the benchmark (HALO unless base names
another one) with the settings of benchmark_holdfast/configs/planners/<base>.toml
and some of them changed. K is the number of visible bags after the bag on the
belt end.

    halo                    HALO (3 visible bags, depth 2), no change
    halo_no_mass            without mass-aware placement: mass_grip = false,
                            lam_hi = 0, spread = 0, pick_cache = false,
                            budget_top = 0, lean_check = false, lean_rule = false
    halo_no_lean            without the lean pose: lean = "off"
    halo_no_lookahead       without look-ahead (1 visible bag, no beam search):
                            K = 0, lam_la = 0
    halo_no_lookahead_term  without the look-ahead term: lam_la = 0
    halo_w3_d3              3 visible bags, depth 3: depth = 3
    halo_w5_d2              5 visible bags, depth 2: K = 4
    halo_w5_d3              5 visible bags, depth 3: K = 4, depth = 3
    halo_plate              the small suction plate instead of the baggage gripper
    deepest_bottom_left     deepest-bottom-left fill (reference), no change

Every variant runs one executed full load on each of the development streams
100 to 109 of the A320 and 737-800 aft holds, without start-pose
perturbation: 10 variants x 2 holds x 10 streams = 200 loads. The loads of
halo and deepest_bottom_left also save their replay (bag poses, base pose and
arm joints every 0.1 s of simulated time), which the feasibility analysis and
the cycle telemetry read. The HALO loads are also the scale 1.0 loads of the
pick-floor experiment. The plate gripper variant runs in its own worker pool,
after the variants with the baggage gripper.

The published T2.4a and T2.4b also list two variants without the learned
feasibility model, with the baggage gripper and with the small plate gripper.
The weight of that model in HALO is 0, so these variants give the same loads
as HALO, and they are not run here.

    python paper/reproduce.py components --procs 16
    python paper/reproduce.py components --variants halo,halo_no_lean --procs 8

--smoke runs halo, halo_no_lean and halo_plate (when --variants is all) on
stream 100 of the A320 hold, 2 bags each. Its HALO load saves the replay, so
the smoke run of the cycle telemetry can use it.

Results in --out: exec/<hold>_<variant>_s<seed>.json, and
replay/<hold>_<variant>_s<seed>.json with replay/<hold>_<variant>_s<seed>_path.npy
for halo and deepest_bottom_left. The raw outputs of the paper hold the 200
loads in outputs/raw/components/exec/ and the 40 replays in
outputs/raw/components/replay/.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402


def main(argv=None) -> int:
    ap = common.parser("Component analysis: HALO variants and a reference planner.", "components")
    ap.add_argument("--variants", default="all", help="comma-separated variants of config.toml, or all")
    ap.add_argument(
        "--config", default=str(common.COMPONENTS_CONFIG), help="the variant file (holds, streams and variants)"
    )
    a = ap.parse_args(argv)
    common.check_install()
    from holdfast import runner as RUN

    cfg = common.load_variants(a.config)
    names = list(cfg["variants"]) if a.variants == "all" else a.variants.split(",")
    holds, streams, n_bags = cfg["holds"], cfg["streams"], "full"
    if a.smoke:
        holds, streams, n_bags = holds[:1], streams[:1], 2
        if a.variants == "all":
            names = ["halo", "halo_no_lean", "halo_plate"]
    groups = {}
    for n in names:
        spec, opts = common.variant_spec(n, cfg["variants"][n])
        jobs = RUN.make_jobs(a.out, holds, streams, [spec], n_bags=n_bags, options=opts)
        groups.setdefault(opts["gripper"], []).extend(jobs)
    ok = True
    for gripper, jobs in groups.items():  # one worker pool per gripper
        print(f"gripper {gripper}:", flush=True)
        ok &= common.run(jobs, a.procs, a.out, hours=a.hours)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
