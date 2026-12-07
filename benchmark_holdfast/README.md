# HoldFast benchmark

HoldFast is a physics-based benchmark for robotic baggage loading in the bulk cargo holds of narrow-body aircraft. Bags arrive one by one at the end of a belt loader. A planner decides which of the three waiting bags to place next and where, and a mobile manipulator executes every placement as a full pick, carry and place cycle in MuJoCo. A load ends when eight arriving bags in a row cannot be placed, and the main measure is the number of bags placed by then.

This folder is self-contained. It installs as the Python package `holdfast` and does not depend on anything outside it.

<p align="center">
  <img src="docs/media/hold_inside.jpg" width="80%" alt="The robot places a hard case in a top grip on the floor of the A320 aft hold">
</p>

<table>
  <tr>
    <td width="25%"><img src="docs/media/robot_in_hold.jpg" alt="The mobile manipulator in the A320 aft hold"></td>
    <td width="25%"><img src="docs/media/top_grip_close.jpg" alt="The vacuum gripper holds a hard case in a top grip"></td>
    <td width="25%"><img src="docs/media/hold_cutaway.jpg" alt="Cutaway view of a partly loaded hold"></td>
    <td width="25%"><img src="docs/media/bag_library.jpg" alt="Bag kinds of the benchmark"></td>
  </tr>
  <tr align="center">
    <td><sub>The robot in the hold</sub></td>
    <td><sub>A top grip on a hard case</sub></td>
    <td><sub>A partly loaded hold</sub></td>
    <td><sub>Bag kinds</sub></td>
  </tr>
</table>

## Contents

- **Four aft bulk holds**, built from airport planning documents, with a held-out test hold:

  | Hold | Ceiling (m) | Floor width (m) | Ceiling width (m) | Length (m) | Volume (m³) | Use |
  |---|:---:|:---:|:---:|:---:|:---:|---|
  | A320 | 1.24 | 1.43 | 3.10 | 4.48 | 14.2 | development and report |
  | 737-800 | 1.19 | 1.22 | 2.92 | 7.00 | 19.7 | development and report |
  | A220-300 | 1.05 | 0.85 | 2.24 | 5.20 | 9.6 | test |
  | A321neo | 1.24 | 1.43 | 3.10 | 6.02 | 19.1 | held-out test |

- **A bag library** of hard-shell cases, soft duffels, cartons and other kinds, with training and test splits and seeded bag streams.
- **A mobile manipulator**: a tracked base, a UR30-class arm and a foam vacuum gripper, with the payload chart of the arm, a grip model and precomputed reach tables.
- **An executor** that plans and runs each cycle with joint-torque, ceiling, grip and placement checks, and lets the bags settle in physics.
- **12 planners behind one interface**: HALO and 11 reference planners, with the frozen settings and trained weights of the paper.
- **Test sets, measures and statistics** of the evaluation protocol, and a runner with repeats, worker processes and resume.

## Installation

From this folder, with conda:

```bash
conda env create -f environment.yml
conda activate holdfast
pip install -e .
python scripts/download_assets.py
```

The environment pins the package versions of the paper runs (Python 3.11, MuJoCo 4.0.1, NumPy, SciPy, PyTorch). The download script fetches the reach tables and the trained policy weights (about 57 MB) from the GitHub release, checks their SHA-256 sums and unpacks them into [`assets/`](assets). For training the learned planners, install `pip install -e ".[train]"` as well. The reach tables can also be rebuilt from code, see [`assets/README.md`](assets/README.md).

## Quick start

```bash
# check the installation: plan and execute 3 bags with HALO (about 3 minutes)
python scripts/run_benchmark.py --smoke

# one full load of HALO in the A320 hold (about 20 to 40 minutes on one core)
python scripts/run_benchmark.py --planners halo --test-set development --holds a320_aft --seeds 100

# several planners on a test set, 16 worker processes
python scripts/run_benchmark.py --planners halo,tsaw,gopt --test-set report --procs 16 --out outputs/report
```

Each load writes one JSON file with every decision, cycle outcome and settled pose, and the script prints a summary table (capacity, loaded share, placement success, volume use) and writes it to `summary.csv` in the output folder. A stopped run resumes when the same command runs again. All options are listed by `python scripts/run_benchmark.py --help` and described in [`docs/benchmark.md`](docs/benchmark.md).

## Test sets

| Test set | Holds | Streams | Bags | Repeats |
|---|---|---|---|---|
| `development` | A320, 737-800 | 100 to 109 | training split | 1 |
| `report` | A320, 737-800 | 0 to 19 | training split | 2 |
| `a220` | A220-300 | 1000 to 1029 | test split | 2 |
| `a321` | A321neo | 2000 to 2029 | test split | 2 |
| `smoke` | A320 | 100 | training split | 1 |

Use `development` to design and tune a planner, and run `report`, `a220` and `a321` once with the final settings. Each repeat perturbs the start pose of every arriving bag by about half a millimetre, so the repeats measure the effect of execution noise. Report the capacity as the mean and 95% t interval over streams, with paired differences to the reference planners. The full protocol is in [`docs/protocol.md`](docs/protocol.md).

## Evaluate your own planner

A planner subclasses `CandidatePlanner` and implements one method, `order`, which ranks the candidate placements of the waiting bags. The benchmark lists the candidates, runs the stream protocol, checks the chosen placement with the arm and executes it with the robot.

```python
# my_planner.py
from holdfast.planners.base import CandidatePlanner


class DeepestLowest(CandidatePlanner):
    """Place a waiting bag in the deepest slot, then the lowest one."""

    def order(self, sm, buffer, candidates):
        # candidates[b][c].box = (x1, y1, z1, x2, y2, z2) of waiting bag b in candidate slot c
        pairs = [(b, c) for b, cands in enumerate(candidates) for c in range(len(cands))]
        return sorted(pairs, key=lambda p: (-candidates[p[0]][p[1]].box[3], candidates[p[0]][p[1]].box[2]))
```

```toml
# my_planner.toml
name = "deepest_lowest"
label = "Deepest, then lowest"
kind = "my_planner:DeepestLowest"

[settings]
K = 2   # two waiting bags after the one on the belt end, as in the protocol
```

```bash
export PYTHONPATH=/path/to/folder/of/my_planner   # PowerShell: $env:PYTHONPATH = "C:\path\to\folder"
python scripts/run_benchmark.py --config my_planner.toml --test-set development --procs 8 --out outputs/dev
python scripts/run_benchmark.py --planners halo --test-set development --procs 8 --out outputs/dev
```

The second command adds HALO to the same folder, and the summary then shows the paired difference of your planner to HALO. [`docs/planner_api.md`](docs/planner_api.md) describes the interface, the map and candidate objects, planners with their own search loop, and learned planners. A complete runnable example is [`examples/custom_planner.py`](examples/custom_planner.py).

## Reference planners

| Name | Planner | Type | Source |
|---|---|---|---|
| `halo` | HALO | rule-based, capability-aware, three waiting bags | this work |
| `far_to_near` | Far-to-near | rule-based heuristic | fill order of robotic loader patents |
| `deepest_bottom_left` | Deepest-bottom-left fill | rule-based heuristic | Karabulut and İnceoğlu, 2004 |
| `extreme_points` | Extreme points | rule-based heuristic | Crainic, Perboli and Tadei, 2008 |
| `ems_best_fit` | EMS best fit | rule-based heuristic | Lai and Chan, 1997 |
| `heightmap_min` | Heightmap minimization | rule-based heuristic | Wang and Hauser, 2019 |
| `ramp_agent_rules` | Ramp-agent rules | rule-based heuristic | practice of ramp agents |
| `tsaw` | TSAW | tree search for wall building | Jiao et al., 2024 |
| `pct` | PCT | learned policy, trained on HoldFast | Zhao et al., 2022 |
| `gopt` | GOPT | learned policy, trained on HoldFast | Xiong et al., 2024 |
| `hierarchical_rl` | Hierarchical RL | learned policy, trained on HoldFast | Wang et al., 2026 |
| `offline_order_search` | Offline order search | sees the whole stream, a reference and not an online method | this work |

Each planner has one config file with its frozen settings in [`configs/planners/`](configs/planners). [`docs/planners.md`](docs/planners.md) describes every planner, its adaptation to the hold and the training of the learned planners (`scripts/train_policy.py`).

## Documentation

| Document | Content |
|---|---|
| [`docs/benchmark.md`](docs/benchmark.md) | holds, bags, robot, executor cycle, result files and run options |
| [`docs/protocol.md`](docs/protocol.md) | test sets, measures, statistics and how to report results |
| [`docs/planner_api.md`](docs/planner_api.md) | how to write, register and run a planner |
| [`docs/planners.md`](docs/planners.md) | HALO and the 11 reference planners, and their training |
| [`assets/README.md`](assets/README.md) | reach tables and checkpoints, download and rebuild |

## Tests

```bash
pip install -e ".[dev]"
pytest -m "not slow"   # quick tests, about 6 minutes
pytest                 # all tests, about 20 minutes
```

## Citation and license

If you use HoldFast, please cite the paper listed in the [main README](../README.md#citation). The code is released under the [MIT License](LICENSE), and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) lists the adapted code and data sources with their licenses.
