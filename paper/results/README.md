# Results of the paper

One folder per experiment of [`paper/reproduce.py`](../reproduce.py), with the CSV files that its analysis writes, and the published tables of Online Resource 2 in [`online_resource_2/`](online_resource_2). `python paper/reproduce.py tables` and `figures` build every table and figure of the paper from these files.

Conventions: bag counts in bags, shares as fractions from 0 to 1, times in s, masses in kg, lengths in m. Holds: `a320_aft` (A320), `b737_aft` (737-800), `a220_aft` (A220-300), `a321_aft` (A321neo). Planners and variants carry their public names. A column ending in `_ci` or `_hw95` is the half width of the 95% t interval over the streams. An empty cell is a missing value. The files keep 5 decimals (6 in `decision_times.csv` and `policy_training/selection.csv`).

## Shared columns

The executed full loads of `final_comparison`, `components`, `pick_floor` and `physics_sensitivity` use the same three files.

| File | Column | Meaning |
|---|---|---|
| `loads.csv`, one row per load | `hold`, `planner`, `seed` | hold, planner (or variant), stream seed |
| | `repeat` | repeat of the start-pose perturbation (0: none), as stored in the result file |
| | `i` | arriving bags before the hold-full point |
| | `placed` | capacity: bags placed before the hold-full point |
| | `planned` | bags that got a slot before the hold-full point (one robot cycle each) |
| | `p40` | bags placed among the first 40 arriving bags |
| | `loaded` | loaded share, `placed / i` |
| | `success_load` | `placed / planned` |
| | `vol_full`, `vol_end` | volume use at the hold-full point and at the end of the load |
| | `mass` | loaded bag mass of the whole load |
| | `n_cycles`, `robot_s` | robot cycles before the hold-full point and their simulated time |
| | `throughput` | placed bags per robot hour |
| | `cycles_per_placed` | robot cycles per placed bag |
| | `dec` | mean decision time per bag (wall clock) |
| | `checks_per_bag` | exact arm checks per decided bag, empty where a planner does not record them |
| | `failed_headroom`, `failed_tolerance`, `failed_no_pick_floor`, `failed_no_arm_plan`, `failed_other` | failed cycles before the hold-full point by reason |
| `streams.csv`, one row per hold, planner and stream | `n_rep` | loads of the stream |
| | measures of `loads.csv` | mean over the repeats (`success` is the mean of `success_load`), failed cycles summed |
| `summary.csv`, one row per hold and group | `streams`, `repeats` | streams of the group and loads per stream |
| | `<measure>_mean`, `<measure>_ci` | mean and half width over the streams of `loaded`, `placed`, `p40`, `success`, `vol_full`, `vol_end`, `dec`, `mass`, `checks_per_bag`, `throughput`, `cycles_per_placed` |
| | `success_pooled`, `loaded_pooled` | the shares with numerator and denominator summed over all loads of the group |
| | `failed_<reason>` | failed cycles by reason, summed over all loads of the group |
| | `d_<measure>_mean`, `d_<measure>_ci` | paired difference to the reference of the experiment on the same streams, for `loaded`, `placed`, `p40`, `success`, `vol_full`, `vol_end` |
| | `p_placed`, `p_placed_holm` | two-sided paired t-test p value of the capacity against the reference, and its Holm adjustment within the hold |

## final_comparison

| File | Rows | Content |
|---|---|---|
| `loads.csv` | 2,400 | `test_set` (`report`, `a220` or `a321`), then the shared load columns. `repeat` is 0 in every row because the result files of the paper runs do not store it: within a test set, the rows of repeat 1 come first, then those of repeat 2 |
| `streams.csv` | 1,200 | `test_set`, then the shared stream columns |
| `summary.csv` | 48 | `test_set`, then the shared summary columns. Reference: `halo`, Holm adjustment over the 11 comparisons of the hold |
| `offline_plans.csv` | 100 | offline order search, one row per stream: `test_set`, `hold`, `seed`, `n_stream` (bags in the stream), `n_planned` (bags placed in the plan), `t_plan` (plan time, s) |

For `offline_order_search`, `dec` is the time of the replay of the plan, and the plan time is in `offline_plans.csv`.

## components

| File | Rows | Content |
|---|---|---|
| `loads.csv` | 200 | the shared load columns, with the variant name of [`components/config.toml`](../experiments/components/config.toml) in `planner` |
| `summary.csv` | 20 | the shared summary columns. Reference: `halo`, Holm adjustment over the 9 other variants of the hold |

## pick_floor

| File | Rows | Content |
|---|---|---|
| `loads.csv` | 80 | `pick_floor_scale` (0.6, 0.8, 1.0 or 1.2), then the shared load columns without `planner` (every load is HALO) |
| `summary.csv` | 8 | the shared summary columns with `pick_floor_scale` in place of `planner`. Reference: the scale 1.0 |

## physics_sensitivity

| File | Rows | Content |
|---|---|---|
| `loads.csv` | 120 | `setting`, then the shared load columns. Settings: `as_built`, `friction_0.5`, `friction_0.8`, `friction_1.2` (bag contact friction times the factor), `fabric_vacuum_0.6`, `fabric_vacuum_0.8` (vacuum share of polyester and nylon bags, 0.7 as built) |
| `summary.csv` | 24 | `hold`, `planner`, `setting`, then the shared summary columns. Reference: the same planner `as_built`, Holm adjustment over the 5 other settings |
| `disturbance.csv` | 24 | per hold, planner and setting, summed over the loads: `loads`, `placements` (robot cycles before the hold-full point), `disturbing_placements` (placements after which an earlier bag moved more than 2 cm), `moves_gt_2cm`, `max_move_m`, `loads_stopped_early` (hold-full point at most the 10th arriving bag) |

## repeatability

| File | Column | Meaning |
|---|---|---|
| `determinism.csv` (2 rows) | `hold`, `planner`, `stream` | HALO on stream 100, run twice with identical inputs |
| | `placed_run_a`, `placed_run_b` | capacity of both runs |
| | `arriving_bags` | bag entries of the result file |
| | `bag_rows_identical`, `load_row_identical` | `yes` when the bag entries and the load rows of both runs are equal, wall-clock fields left out |
| `repeats.csv` (20 rows) | `hold`, `planner`, `stream` | HALO and deepest-bottom-left fill, streams 100 to 104 |
| | `repeat_1` to `repeat_5`, `mean`, `sd` | capacity of each perturbed repeat, mean and sample SD |
| `noise_components.csv` (6 rows) | `planner`, `hold` | per planner and hold, or `both` holds |
| | `streams`, `repeats` | streams and mean repeats per stream (n) |
| | `within_stream_sd` | square root of the pooled within-stream variance sw² |
| | `between_stream_sd_of_means` | SD of the stream means |
| | `between_stream_sd_component` | one-way ANOVA component sb, the square root of max(0, variance of the stream means minus sw² / n) |
| | `noise_share_of_variance` | sw² / (sw² + sb²) |

## feasibility

Saved states of the HALO and deepest-bottom-left fill loads of `components` (2 holds, 10 streams) at three stages: `p25`, `p50` (after 25% and 50% of the bags were placed) and `full` (the hold-full point). Each candidate slot of five probe bags counts under the first of 13 rules that it fails: `ceiling`, `support` (level L1), `door_lift`, `carry_headroom`, `base_pose`, `reach`, `arm_over_front`, `torque`, `payload_envelope`, `grip`, `exact_arm` (L2), `stand_floor`, `pick_floor` (L3).

| File | Column | Meaning |
|---|---|---|
| `level_table.csv` (36 rows) | `level`, `stage`, `hold`, `planner` | the group |
| | `loads`, `probes` | states, and probe and state pairs |
| | `share_any` | share of the pairs with a feasible candidate at the level |
| | `mean_feasible`, `mean_feasible_hw` | feasible candidates per probe, mean and half width over the loads |
| | `sampled` | 1 when the exact part checked a random sample (0 in the paper run) |
| | `share_<rule>`, `share_feasible` | share of all candidates whose first failing rule is this rule, or that are feasible at the level (a row sums to 1) |
| `probe_rows.csv` (600 rows) | `hold`, `planner`, `seed`, `stage`, `probe` | state and probe (`light_hard`, `medium_hard`, `heavy_hard`, `duffel`, `carton`) |
| | `P`, `n_done`, `n_bags` | capacity of the load, placements before the state, bags in the hold |
| | `n_total`, `n_<rule>` | all candidates of the probe, and those whose first failing rule is this rule |
| | `feas_L1` to `feas_L3`, `any_L1` to `any_L3`, `any_exhaustive` | feasible candidates per level, 1 when there is one, 1 when exact |
| | `n_pool_exact`, `n_sampled`, `sampled` | candidates that pass the first 10 rules, those checked by the exact part, 1 when sampled |
| `unchecked_rows.csv` (120 rows) | `hold`, `planner`, `seed`, `stage` | the state |
| | `next_id`, `next_kind`, `next_mass`, `needs_top` | the next bag that the planner decides on |
| | `max_checks` | its budget of exact checks (48, or 96 for a top grip) |
| | `n_first`, `n_cands`, `n_eligible`, `n_checked`, `n_exact_checks` | first actions searched, all candidates, candidates eligible for an exact check, eligible ones checked, exact checks run |
| | `budget_hit`, `fallback`, `n_actions` | budget ran out, HALO used its far-to-near fallback, actions returned |
| | `n_unchecked_budget`, `n_unchecked_not_needed`, `spread_skip` | eligible candidates left unchecked because the budget ran out or because an action was found, and candidates skipped by the spread rule |
| | `share_unchecked`, `share_unchecked_eligible` | `n_unchecked_budget` over `n_cands` and over `n_eligible` |
| | `t_decision` | wall-clock time of the decision, s |

## decision_times

`decision_times.csv` (10 rows): planned loads of HALO with five look-ahead settings, streams 100 to 104, both development holds, one process.

| Column | Meaning |
|---|---|
| `hold`, `setting` | hold and variant (`halo_no_lookahead_term`, `halo`, `halo_w3_d3`, `halo_w5_d2`, `halo_w5_d3`) |
| `loads` | planned loads |
| `decision_s_mean`, `decision_s_p90`, `decision_s_max` | decision time per bag: mean of the load means, mean of the load 90th percentiles, largest |
| `exact_checks_per_decision` | exact arm checks per decision |
| `placed_planned_to_stop` | bags placed up to the hold-full point, mean over the loads |

## cycle_telemetry

One executed HALO cycle (bag 16 of stream 100 in the A320 hold, a 25.4 kg carton in a top grip on the highest layer), sampled every 0.05 s of simulated time.

| File | Column or key | Meaning |
|---|---|---|
| `telemetry_cycle.csv` (1,065 rows) | `t` | time since the start of the cycle, s |
| | `held`, `full_weight_carried` | 1 when the gripper holds the bag, and when the robot carries at least 99% of its mass |
| | `torque_ratio_max`, `torque_ratio_joint` | largest applied joint torque over its limit, and its joint (1 to 6) |
| | `demand_ratio_max`, `over_limit` | largest demanded torque over its limit, and 1 when it is over 1 |
| | `arm_ceiling_clearance`, `arm_closest_geom` | smallest gap between the robot and the ceiling, and the robot part with that gap |
| | `bag_ceiling_clearance` | gap between the bag top and the ceiling (large in the first 7.5 s, before the bag reaches the belt end) |
| | `suction_level`, `suction_contact`, `suction_pull_N` | suction command (0 to 1), plate contact, pull force |
| | `grip_need_N`, `grip_shear_N` | pull and shear that the grip rule needs (empty when not held) |
| | `pull_margin`, `shear_margin` | pull over need, and available friction (coefficient 0.5) over shear |
| | `slip_m` | move of the bag center of mass in the plate frame since the full weight was first carried |
| | `bag_x`, `bag_y`, `bag_z`, `base_x`, `base_y` | positions of the bag and of the robot base |
| `telemetry_summary.json` | `load`, `hold`, `seed`, `bag`, `kind`, `mass_kg`, `bottom_z_m`, `order` | the cycle and its bag |
| | `saved_load`, `rerun`, `reproduced` | the cycle as saved and as rerun, `true` when the final pose errors agree within 1e-6 m |
| | `torque_ratio_max`, `demand_ratio_max`, `samples_over_limit`, `min_arm_ceiling_clearance_m`, `min_bag_ceiling_clearance_m`, `min_pull_margin_carried`, `min_shear_margin_carried`, `max_slip_m` | the extremes of the cycle |

## policy_training

One subfolder per learned planner (`pct/`, `gopt/`, `hierarchical_rl/`).

| File | Column or key | Meaning |
|---|---|---|
| `selection.csv` (12 rows) | `planner`, `snapshot`, `mean_planned_fill`, `chosen` | each scored snapshot, its mean planned fill on streams 100 to 104 of both development holds, 1 for the selected one |
| `<planner>/select.csv` | `ckpt`, `hold`, `seed`, `fill`, `placed`, `time` | one planned load per snapshot, hold and stream |
| `<planner>/selection.json` | `best`, `mean_fill`, `all`, `holds`, `seeds`, `K` | the selection. The PCT file has no `K`: its snapshots were scored with `K = 0` |
| `<planner>/train_log.csv` | `updates`, `steps`, `episodes`, `minutes`, `steps_per_s` | progress of the training |
| | `ep_fill_mean`, `ep_placed_mean`, `ep_reward_mean` | means over the last 20 finished episodes |
| | PCT: `value_loss`, `action_loss`, `entropy`, `skipped`. GOPT: `value_loss`, `clip_loss`, `entropy`. Hierarchical RL: `loss_m`, `loss_w` | losses of the last update (hierarchical RL: mean over the last 50 updates) |

## online_resource_2

The tables of Online Resource 2 as published, with the public names. They are the reference of `python paper/reproduce.py tables --check`, which rebuilds files with the same names and columns and compares them cell by cell. Labels are the names of the paper, codes (`method_code`, `variant_code`, `setting_code`) the public names. Failed attempts are failed cycles before the hold-full point.

| File | Rows | Source |
|---|---|---|
| `T2_1a_capacity.csv` | 48 | `final_comparison/summary.csv`, `streams.csv`: capacity, difference to HALO, p values, first 40, loaded share, pooled success. `test_set` holds the hold label of the published table |
| `T2_1b_volume_time.csv` | 48 | `final_comparison/summary.csv`, `offline_plans.csv`: volume use, decision time, exact checks, throughput, cycles per placed bag, offline plan time per bag |
| `T2_1c_failures.csv` | 48 | `final_comparison/summary.csv`: failed attempts by reason, summed and per load |
| `T2_2a_removal_shares.csv` | 28 | `feasibility/level_table.csv`: share of candidates removed by each rule at level 3 |
| `T2_2b_level_shares.csv` | 12 | `feasibility/level_table.csv`: probes with a feasible window and feasible windows per probe, per level |
| `T2_2c_probe_shares.csv` | 5 | `feasibility/probe_rows.csv`: states at the hold-full point with a feasible window, per probe |
| `T2_2d_unchecked.csv` | 12 | `feasibility/unchecked_rows.csv`: budget hits and unchecked candidates |
| `T2_3a_pick_floor.csv`, `T2_3b_pick_floor_effort.csv` | 8 each | `pick_floor/summary.csv`, `loads.csv`: capacity and effort per scale |
| `T2_4a_components.csv`, `T2_4b_components_effort.csv` | 24 each | `components/summary.csv`, `loads.csv`. The 4 rows of `halo_no_feasibility_model` and `halo_plate_no_feasibility_model` are not rebuilt: the weight of this model in HALO is 0, so these variants give the loads of HALO |
| `T2_4c_decision_times.csv` | 10 | `decision_times/decision_times.csv` |
| `T2_5_physics.csv` | 24 | `physics_sensitivity/summary.csv`, `loads.csv`, `disturbance.csv` |
| `T2_6a_determinism.csv`, `T2_6b_repeats.csv`, `T2_6c_noise_components.csv` | 2, 20, 6 | the files of `repeatability/` |
