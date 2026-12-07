# Reproducing the paper

This folder holds the experiments, analysis and results of the paper "Capability-aware planning and benchmarking for robotic baggage loading in confined aircraft holds". It uses the benchmark only through the installed `holdfast` package, so install the benchmark first as described in the [main README](../README.md#installation). Run every command from the repository root.

## One entry point

```bash
python paper/reproduce.py --list                         # all experiments and targets
python paper/reproduce.py <experiment> [--procs N] [--out DIR] [--smoke]
```

An experiment runs its loads into `outputs/<experiment>/` and then writes its tables into `outputs/<experiment>/results/`. A stopped run continues where it stopped when the same command runs again, because loads with a result file are skipped. `--smoke` runs a short version of a few minutes into `outputs/smoke/<experiment>/` to check the setup. `python paper/reproduce.py <experiment> --help` lists the options of each experiment, such as a subset of planners, holds or test sets.

## Experiments

| Experiment | Paper result | What runs | Run time of the paper runs |
|---|---|---|---|
| `final_comparison` | Table 3, Fig. 5, Fig. 7d, Online Resource 2 (T2.1) | the 12 planners on the test sets `report`, `a220` and `a321`, 2 perturbed repeats, 2,400 loads | 35 h on a 24-core workstation |
| `components` | Fig. 8, Online Resource 2 (T2.4a, T2.4b) | HALO with one component removed or changed, the small plate gripper, and deepest-bottom-left fill, on the development streams | 9 h together with `pick_floor`, 16 processes |
| `pick_floor` | Fig. 7c, Online Resource 2 (T2.3) | HALO with the pick floor of the robot scaled by 0.6, 0.8, 1.0 and 1.2 | see `components` |
| `feasibility` | Fig. 7b, Online Resource 2 (T2.2) | feasible slots of five probe bags at three stages of the component-analysis loads | 1 h, 8 processes |
| `physics_sensitivity` | Online Resource 2 (T2.5) | HALO and deepest-bottom-left fill under changed friction and a changed vacuum share on fabric bags | 13 h, 14 processes |
| `repeatability` | Online Resource 2 (T2.6) | a determinism pair and five perturbed repeats of HALO and deepest-bottom-left fill | 3 h, 16 processes |
| `decision_times` | Online Resource 2 (T2.4c) | planning time of HALO for five look-ahead settings, in one process | 3 h, one process |
| `cycle_telemetry` | the cycle of Fig. 4 | one executed HALO cycle logged every 0.05 s | a few minutes |
| `policy_training` | Online Resource 1 (F1.1), the released weights | training and checkpoint selection of PCT, GOPT and hierarchical RL | 8 h per planner |

`feasibility` reads the loads of `components`, and `cycle_telemetry` replays one load of `components`, so run `components` first, or download the raw outputs (below).

The development streams (100 to 109) were used for the analyses and for tuning, and the test sets `report`, `a220` and `a321` only for the final comparison, with every planner frozen before it ran. The frozen settings are in `benchmark_holdfast/configs/planners/`, and the original record of the paper runs is kept unchanged in [`experiments/final_comparison/frozen_record/`](experiments/final_comparison/frozen_record).

## Tables and figures

The tables and figures of the paper are built from the shipped results in a few seconds, without running any load:

```bash
python paper/reproduce.py tables --check   # Table 3 and the Online Resource 2 tables, compared cell by cell with the paper
python paper/reproduce.py figures          # Figs. 2, 5, 7b, 7c, 7d and 8, and the Online Resource figures
```

Both write into `outputs/`. To build them from a new run instead, pass its folder, for example `python paper/reproduce.py tables --results outputs/final_comparison/results`. To compare a new run with the paper:

```bash
python paper/reproduce.py compare --results outputs/final_comparison/results
```

This prints each difference to the paper next to the reported interval.

The figures as published, including the rendered scenes of Figs. 1, 2, 3, 4, 6 and 7a, are in [`figures/`](figures).

## Raw outputs of the paper runs

```bash
python paper/reproduce.py download-raw
```

downloads every executed load of the paper runs as JSON (about 86 MB) into `outputs/raw/`. Each experiment with loads in the archive rebuilds its shipped tables from them, for example `python paper/reproduce.py final_comparison --analyze-only --runs outputs/raw/final_comparison`.

## Results

[`results/`](results) holds the results reported in the paper, one folder per experiment, as stream-level and summary CSV files. [`results/README.md`](results/README.md) describes every file and column.

## Planner names

The paper, the tables and the code use the public names below. The frozen record of the paper runs uses the names of the last column.

| Public name | Label in the paper | Name in the frozen record |
|---|---|---|
| `halo` | HALO | M1 |
| `far_to_near` | Far-to-near | F2N_EQ |
| `deepest_bottom_left` | Deepest-bottom-left fill | DBL_EQ |
| `extreme_points` | Extreme points | EP_EQ |
| `ems_best_fit` | EMS best fit | EMS_EQ |
| `heightmap_min` | Heightmap minimization | HM_EQ |
| `ramp_agent_rules` | Ramp-agent rules | RAMP_EQ |
| `tsaw` | TSAW | TSAW |
| `pct` | PCT | PCT |
| `gopt` | GOPT | GOPT |
| `hierarchical_rl` | Hierarchical RL | WANG |
| `offline_order_search` | Offline order search | OFFLINE |

## Reproducibility

The runs are deterministic on one machine: the same command gives the same loads bit for bit. A start-pose change below 1 mm can move a single load by up to 11 bags, so another machine, with other floating-point rounding in the physics, gives other single loads but the same means within the reported intervals.

The released code is a cleaned version of the code of the paper runs. On the same machine, both codes gave identical results bag by bag, including the robot path, on four full loads (HALO on A320 stream 100 with and without perturbation, HALO on A220-300 stream 1000, and the offline order search on A320 stream 100). The test suite also compares a short HALO decision and a 12-bag executed load with recorded results of the paper code.
