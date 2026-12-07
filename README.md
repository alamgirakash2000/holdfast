<div align="center">

# HoldFast

### Capability-aware planning and benchmarking for robotic baggage loading in confined aircraft holds

**Alamgir Hossain**<br>
Department of Computer Science and Engineering, University of California, Riverside

[![Paper](https://img.shields.io/badge/Paper-under%20review-b31b1b.svg)](#citation)
[![Video](https://img.shields.io/badge/Video-MP4-red.svg)](https://github.com/alamgirakash2000/holdfast/releases/download/v1.0.0/holdfast-video-v1.0.0.mp4)
[![Python](https://img.shields.io/badge/Python-3.11-3776ab.svg)](benchmark_holdfast/environment.yml)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-4.0.1-1f6feb.svg)](https://mujoco.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<img src="benchmark_holdfast/docs/media/holdfast_halo_a320.gif" width="88%" alt="HALO loads a stream of checked bags into the A320 aft hold">

<sub>HALO loads a stream of checked bags into the A320 aft bulk hold in HoldFast, shown at 120 times real time.</sub>

</div>

## Overview

On many narrow-body aircraft, checked bags are still stowed by hand in bulk holds less than 1.25 m high. A mobile manipulator that takes over this work fills the space that it works in, so a placement that fits the hold may still be one that the robot cannot load. This repository contains the code, models and results of our study of this problem:

- **HoldFast**, a physics-based benchmark for robotic baggage loading. A mobile UR30-class manipulator executes every placement as a full pick, carry and place cycle in MuJoCo, inside models of four aircraft holds.
- **HALO** (headroom- and load-aware online placement), a training-free planner that checks candidate placements against the payload, grip, reach and headroom limits of the robot, ranks them with a mass term, and chooses which of three waiting bags to place next.
- **Reference results** of 12 planning methods from 2,400 simulated loading trials, and the scripts that reproduce every table and figure of the paper.

## Highlights

| | |
|---|---|
| **Holds** | A320, 737-800 and A220-300 aft bulk holds, plus a held-out A321neo hold, with ceilings of 1.05 to 1.24 m |
| **Robot** | Tracked base, UR30-class arm, foam vacuum gripper, with the payload chart, a grip model and reach tables |
| **Execution** | Every placement is planned and executed with torque, ceiling, grip and placement checks, then the bags settle in physics |
| **Planners** | HALO and 11 reference planners behind one interface: 6 rule-based heuristics, a tree search, 3 learned policies and an offline order search |
| **Protocol** | Seeded bag streams, fixed test sets, perturbed repeats, paired statistics with Holm correction |
| **Release** | Frozen planner settings, trained policy weights, stream-level results and one command per paper result |

## Main results

Loading capacity, the number of bags placed before loading stops (eight arriving bags in a row not placed), as the mean ± 95% interval half-width over streams. Each stream value is the mean of two loads with perturbed start poses. The A321neo is the held-out test hold.

| Planner | A320 (n = 20) | 737-800 (n = 20) | A220-300 (n = 30) | A321neo (n = 30) |
|---|:---:|:---:|:---:|:---:|
| **HALO (ours)** | **40.0 ± 2.0** | **48.9 ± 1.8** | **16.7 ± 1.4** | **52.6 ± 1.5** |
| TSAW | 36.9 ± 2.8 | 46.4 ± 3.2 | 14.7 ± 1.0 | 50.2 ± 1.5 |
| Deepest-bottom-left fill | 35.4 ± 1.9 | 45.8 ± 3.2 | 15.0 ± 1.0 | 47.6 ± 2.0 |
| Far-to-near | 35.2 ± 2.4 | 39.4 ± 4.4 | 12.9 ± 1.2 | 41.9 ± 4.4 |
| Ramp-agent rules | 32.0 ± 1.7 | 40.4 ± 2.1 | 13.4 ± 0.8 | 40.6 ± 2.6 |
| EMS best fit | 32.6 ± 2.2 | 39.2 ± 2.3 | 14.1 ± 0.8 | 39.1 ± 4.0 |
| Extreme points | 25.8 ± 1.3 | 30.0 ± 1.3 | 11.5 ± 0.5 | 32.0 ± 1.2 |
| Heightmap minimization | 23.6 ± 1.5 | 28.6 ± 1.6 | 10.8 ± 0.5 | 32.8 ± 1.2 |
| PCT | 30.3 ± 1.6 | 34.2 ± 2.2 | 11.1 ± 0.8 | 37.8 ± 1.8 |
| GOPT | 34.8 ± 1.9 | 41.3 ± 3.0 | 11.2 ± 0.8 | 43.8 ± 1.6 |
| Hierarchical RL | 34.7 ± 3.2 | 41.6 ± 3.0 | 7.2 ± 0.9 | 42.6 ± 2.2 |
| Offline order search | 32.9 ± 2.0 | 42.0 ± 1.9 | 10.8 ± 0.9 | 45.4 ± 2.1 |

HALO's lead is significant against all 11 methods in the A320, A220-300 and A321neo holds, and against 9 of them in the 737-800 hold (paired 95% t intervals, Holm correction). The full table, with volume use, is Table 3 of the paper and [`paper/results/final_comparison/`](paper/results/final_comparison).

## Installation

The code was tested on Linux and Windows with Python 3.11 and conda.

```bash
git clone https://github.com/alamgirakash2000/holdfast.git
cd holdfast
conda env create -f benchmark_holdfast/environment.yml
conda activate holdfast
pip install -e benchmark_holdfast
python benchmark_holdfast/scripts/download_assets.py
```

The environment file pins the exact package versions of the paper runs. The last command downloads the reach tables of the robot and the trained weights of the learned planners (about 57 MB) from the GitHub release and checks their SHA-256 sums.

## Quick start

Check the installation with a short run (about 3 minutes):

```bash
python benchmark_holdfast/scripts/run_benchmark.py --smoke
```

Run HALO on one full load of the A320 hold (about 20 to 40 minutes on one CPU core):

```bash
python benchmark_holdfast/scripts/run_benchmark.py --planners halo --test-set development --holds a320_aft --seeds 100
```

Compare several planners on a whole test set with 16 worker processes:

```bash
python benchmark_holdfast/scripts/run_benchmark.py --planners halo,tsaw,deepest_bottom_left --test-set report --procs 16
```

To evaluate your own planner, subclass one base class and register it, as shown in [`benchmark_holdfast/docs/planner_api.md`](benchmark_holdfast/docs/planner_api.md) and [`benchmark_holdfast/examples/custom_planner.py`](benchmark_holdfast/examples/custom_planner.py). The benchmark itself is documented in [`benchmark_holdfast/README.md`](benchmark_holdfast/README.md).

## Reproducing the paper

Every result of the paper has one command. Each command runs the loads into `outputs/` and then writes the tables. Add `--smoke` for a run of a few minutes that checks the setup, and `--procs N` to set the number of worker processes.

| Paper result | Command | Run time of the paper runs |
|---|---|---|
| Table 3, Fig. 5, Fig. 7d | `python paper/reproduce.py final_comparison --procs 24` | 35 h, 24-core workstation |
| Fig. 7b, feasibility analysis | `python paper/reproduce.py feasibility --procs 8` | 1 h, 8 processes |
| Fig. 7c, pick-floor sensitivity | `python paper/reproduce.py pick_floor --procs 16` | 9 h together with the component analysis |
| Fig. 8, component analysis | `python paper/reproduce.py components --procs 16` | see above |
| Physics sensitivity (Online Resource 2) | `python paper/reproduce.py physics_sensitivity --procs 14` | 13 h, 14 processes |
| Repeatability (Online Resource 2) | `python paper/reproduce.py repeatability --procs 16` | 3 h, 16 processes |
| Decision times (Online Resource 2) | `python paper/reproduce.py decision_times` | 3 h, one process |
| Cycle telemetry, Fig. 4 | `python paper/reproduce.py cycle_telemetry` | a few minutes |
| Training of the learned planners | `python paper/reproduce.py policy_training` | 8 h per planner |

The tables and figures can also be rebuilt from the shipped results in seconds, without running any load:

```bash
python paper/reproduce.py tables --check   # Table 3 and Online Resource 2, checked cell by cell against the paper
python paper/reproduce.py figures          # Figs. 2, 5, 7b, 7c, 7d and 8
```

The figures as published in the paper, including the rendered scenes, are in [`paper/figures/`](paper/figures). The video of the paper is a [release file](https://github.com/alamgirakash2000/holdfast/releases/download/v1.0.0/holdfast-video-v1.0.0.mp4).

Runs are deterministic on one machine. On another machine, floating-point differences in the physics change single loads, so the means agree with the paper within the reported intervals rather than exactly. [`paper/README.md`](paper/README.md) gives the details of each experiment, its outputs and how to compare a new run with the paper.

## Repository structure

```
holdfast/
├── benchmark_holdfast/     the HoldFast benchmark, a self-contained Python package
│   ├── holdfast/           holds, bags, robot, simulation, executor, planners, training
│   ├── configs/            frozen settings of the 12 planners and the test sets
│   ├── scripts/            download_assets.py, run_benchmark.py, train_policy.py
│   ├── examples/           a minimal custom planner
│   ├── docs/               benchmark, protocol, planner interface and planner documentation
│   └── tests/              test suite
└── paper/                  everything specific to the paper
    ├── reproduce.py        one entry point for every experiment, table and figure
    ├── experiments/        the code of each experiment
    ├── analysis/           statistics, tables and figures
    ├── results/            the results reported in the paper, as CSV
    └── figures/            the figures of the paper as published
```

`benchmark_holdfast/` does not depend on anything outside its folder and can be used on its own. `paper/` uses the benchmark only through the installed `holdfast` package.

## Citation

If you find HoldFast or HALO useful in your research, please cite:

```bibtex
@article{hossain2026holdfast,
  title   = {Capability-aware planning and benchmarking for robotic baggage loading in confined aircraft holds},
  author  = {Hossain, Alamgir},
  note    = {Manuscript under review},
  year    = {2026}
}
```

## License

The code is released under the [MIT License](LICENSE). Code adapted from other projects and the sources of the hold, robot and bag data are listed in [`benchmark_holdfast/THIRD_PARTY_NOTICES.md`](benchmark_holdfast/THIRD_PARTY_NOTICES.md).

## Contact

For questions, please open an issue or contact Alamgir Hossain (mhoss060@ucr.edu).
