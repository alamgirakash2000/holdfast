# Frozen record of the final comparison

`frozen_methods.json` is the record that fixed every planner of the final comparison before its loads ran. It is shipped exactly as it was written, so its contents still use the names and paths of the development code. `SHA256SUMS.txt` holds the SHA-256 of the file.

What the record holds:

- `R`: the number of perturbed repeats per stream (2), set from the within-stream spread of HALO in the repeatability study (`s_halo_within`, 3.274 bags).
- `package_tree_sha256` and `package_files`: the hash of the code tree that ran the final comparison. The released code in `benchmark_holdfast/` is a cleaned copy of that tree, and the equivalence check of the release reproduced its loads exactly (see `experiments/README.md`).
- `weights`: the tuned weights of HALO. The look-ahead weight `lam_la` is 0.1. The weight of the learned feasibility model, `lam_m2`, is 0, so that model has no effect and is not part of the release.
- `methods`: every planner with its kind and all of its settings. The released planner configs in `benchmark_holdfast/configs/planners/` hold the same settings under the public names.
- `checkpoints`: the SHA-256 of the trained weights of the learned planners. The benchmark assets (`benchmark_holdfast/assets/checkpoints/`) are these files: `pct.pt`, `gopt.pt` and `hierarchical_rl.pt` have the hashes of `PCT:best.pt`, `GOPT` and `WANG`.
- `test_sets`: the three test sets of the final comparison.

Names in the record and in the release:

| Frozen record | Release | Label in the paper |
|---|---|---|
| M1 | halo | HALO |
| F2N_EQ | far_to_near | far-to-near |
| DBL_EQ | deepest_bottom_left | deepest-bottom-left fill |
| EP_EQ | extreme_points | extreme points |
| EMS_EQ | ems_best_fit | EMS best fit |
| HM_EQ | heightmap_min | heightmap minimization |
| RAMP_EQ | ramp_agent_rules | ramp-agent rules |
| TSAW | tsaw | TSAW |
| PCT | pct | PCT |
| GOPT | gopt | GOPT |
| WANG | hierarchical_rl | hierarchical RL |
| OFFLINE | offline_order_search | offline order search |
