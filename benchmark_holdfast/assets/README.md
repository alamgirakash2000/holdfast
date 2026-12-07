# Assets

This folder holds the binary assets of the benchmark: the reach tables of the robot and the trained weights of the three learned reference planners. They are not in git (only this file is). Get them with the download script, or rebuild the reach tables from code.

## Contents

After the download the folder holds:

```
assets/
  SHA256SUMS.txt                                   SHA-256 of every file below
  reach_tables/
    reach_a320_aft_ur30_1d2fe1cd04_baggage.npz     A320 aft hold, baggage gripper
    reach_b737_aft_ur30_1d2fe1cd04_baggage.npz     737-800 aft hold, baggage gripper
    reach_a220_aft_ur30_1d2fe1cd04_baggage.npz     A220-300 aft hold, baggage gripper
    reach_a321_aft_ur30_1d2fe1cd04_baggage.npz     A321neo aft hold, baggage gripper
    reach_a320_aft_ur30_38b2054c81_plate.npz       A320 aft hold, plate gripper
    reach_b737_aft_ur30_38b2054c81_plate.npz       737-800 aft hold, plate gripper
  checkpoints/
    pct.pt                                         PCT policy
    gopt.pt                                        GOPT policy
    hierarchical_rl.pt                             hierarchical RL manager and worker networks
```

About 57 MB in all.

Reach tables. A reach table tells the planners and the executor, for a tool pose relative to the robot base, a grip face, a bag mass and a lever, whether the arm reaches the pose under the ceiling and within its torque, payload and grip limits ([holdfast/robot/reach.py](../holdfast/robot/reach.py), described in [docs/benchmark.md](../docs/benchmark.md#robot)). Every executed or planned load needs the table of its hold for the active gripper. The plate gripper tables exist for the A320 and 737-800 holds only, the holds where the paper used that gripper.

The file name is `reach_<hold>_<robot key>_<gripper>.npz`. The robot key (`ur30_` and 10 hex digits) is a hash of everything that shapes a table: the arm, the base, the gripper, the grid and the table rules (`holdfast.robot.reach.robot_key`). The code looks a table up by this name, so a change to any of these numbers gives a new key and needs new tables.

Checkpoints. The trained weights of PCT, GOPT and hierarchical RL, the checkpoints of the paper runs. The planner configs point to them (`model = "assets/checkpoints/<name>.pt"` in [configs/planners/](../configs/planners/)) and store their SHA-256 as `model_sha256`. They can be retrained with `scripts/train_policy.py` ([docs/planners.md](../docs/planners.md#training-the-learned-planners)).

## Download

From `benchmark_holdfast/`:

```
python scripts/download_assets.py
```

The script downloads the asset archive attached to release 1.0.0 of the HoldFast repository on GitHub, checks its SHA-256, unpacks it into this folder and checks the SHA-256 of every unpacked file against `SHA256SUMS.txt`. A mismatch stops the script with an error.

With a copy of the archive on disk (for example on a machine without internet access):

```
python scripts/download_assets.py --archive path/to/holdfast-assets-v1.0.0.zip
```

Other options: `--url` (another download address) and `--no-check` (skip the check of the archive itself, the files are still checked).

The tests that need the assets are skipped when they are missing. A load without its reach table fails with an error (in the `errors.log` of the run) that names the missing file and how to get it.

## Rebuilding the reach tables

The reach tables can be rebuilt from code:

```
python -m holdfast.robot.reach --holds all --procs 8
python -m holdfast.robot.reach --holds a320_aft,b737_aft --gripper plate --procs 8
```

| Option | Default | Meaning |
|---|---|---|
| `--holds` | `all` | comma-separated hold names, or `all` |
| `--gripper` | `baggage` | gripper of the tables, `baggage` or `plate` |
| `--procs` | 2 | worker processes |
| `--force` | | rebuild tables that already exist |

A table takes about 10 to 40 CPU minutes. A rebuilt table can differ from the downloaded one in the last digits of the inverse kinematics solutions on another machine, so the downloaded tables are the reference for the results of the paper.
