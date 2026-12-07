# The HoldFast simulation

This page describes what the benchmark simulates: the cargo holds, the bags, the robot, the cycle that moves each bag, the result file of a load and the run options. The evaluation protocol is in [protocol.md](protocol.md), the planner interface in [planner_api.md](planner_api.md) and the planners in [planners.md](planners.md).

Everything runs in MuJoCo (version 4.0.1 in the paper runs) with a time step of 2 ms, the implicitfast integrator, elliptic friction cones and a friction impedance ratio of 10 (`holdfast.bags.build.default_spec`).

## Frame and units

All modules share one frame:

- x = 0 at the door-side end of the section to be filled, +x toward the end wall of the hold,
- y = 0 on the aircraft centerline, +y to the left when looking toward +x,
- z = 0 on the top of the cargo floor, +z up.

Lengths are in meters, masses in kilograms, forces in newtons, times in seconds and angles in degrees unless a name says otherwise.

## Holds

The benchmark has four narrow-body aft bulk cargo holds. All four are registered the same way, in `HOLDS` of [holdfast/hold/specs.py](../holdfast/hold/specs.py).

| Hold | Aircraft | Section length (m) | Ceiling height (m) | Floor width (m) | Ceiling width (m) | Wall radius (m) | Cross-section (m²) | Section volume (m³) | Door, width x height (m) |
|---|---|---|---|---|---|---|---|---|---|
| `a320_aft` | Airbus A320 | 4.48 | 1.24 | 1.43 | 3.10 | 1.57 | 3.18 | 14.2 | 1.82 x 1.23 |
| `b737_aft` | Boeing 737-800 | 7.00 | 1.19 | 1.22 | 2.92 | 1.57 | 2.82 | 19.7 | 1.22 x 0.84 |
| `a220_aft` | Airbus A220-300 | 5.20 | 1.05 | 0.85 | 2.24 | 1.57 | 1.84 | 9.6 | 1.10 x 0.81 |
| `a321_aft` | Airbus A321neo | 6.02 | 1.24 | 1.43 | 3.10 | 1.57 | 3.18 | 19.1 | 1.82 x 1.23 |

Each hold is a straight tube with a flat floor, a flat ceiling and two side walls that follow a circular arc from the floor edge up to the ceiling corner. The hold runs from x = -bay_length to x = section_length. The door bay (x < 0) holds the side cargo door, and the section to be filled (0 <= x <= section_length) ends at the end wall. The A321neo hold has the cross-section of the A320 (same fuselage), and its length follows from the water volume of its aft compartment.

Geometry sources. The numbers come from the airport planning documents of Airbus and Boeing and from airline cargo pages. In `specs.py` every value has a status ("sourced": taken from a document, "read": printed in a source figure without a label, so its meaning is a reading, "estimated": chosen, with the reason in a note) and every hold lists the URLs of its sources. [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) lists the same documents. The values are approximate and meant for simulation only.

## Bags

The bag library is in [holdfast/bags/spec.py](../holdfast/bags/spec.py). It has nine kinds. Sizes are the full bounding box with wheels and handles.

| Kind | Length (cm) | Width (cm) | Height (cm) | Mass, mean (sd) (kg) | Mass range (kg) | Body | Material | Friction | Train share (%) | Test share (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| `hard_large` | 72 to 79 | 49 to 54 | 27 to 34 | 21 (5.3) | 6 to 32 | rigid | polycarbonate | 0.30 to 0.42 | 24 | 17 |
| `hard_medium` | 64 to 70 | 43 to 48 | 24 to 30 | 17 (4.8) | 4 to 28 | rigid | polycarbonate | 0.30 to 0.42 | 26 | 26 |
| `hard_small` | 53 to 58 | 36 to 42 | 20 to 25 | 11 (3.5) | 3 to 18 | rigid | polycarbonate | 0.30 to 0.42 | 9 | 9 |
| `hard_trunk` | 74 to 80 | 41 to 45 | 33 to 38 | 19 (5.5) | 6 to 32 | rigid | polycarbonate | 0.30 to 0.42 | 0 | 7 |
| `duffel` | 60 to 80 | 34 to 48 | 30 to 46 | 15 (5.8) | 3 to 30 | soft | polyester | 0.38 to 0.55 | 15 | 15 |
| `backpack` | 62 to 80 | 32 to 40 | 24 to 34 | 13 (4.5) | 3 to 24 | soft | nylon | 0.38 to 0.55 | 8 | 8 |
| `golf` | 120 to 134 | 31 to 36 | 33 to 40 | 15 (3.5) | 8 to 23 | rigid | polyester | 0.38 to 0.55 | 3 | 3 |
| `carton` | 40 to 62 | 30 to 48 | 28 to 46 | 17 (6.5) | 3 to 29.5 | rigid | cardboard | 0.40 to 0.55 | 11 | 11 |
| `child_seat` | 55 to 70 | 40 to 48 | 32 to 44 | 8 (2) | 3.5 to 13 | rigid | nylon | 0.40 to 0.55 | 4 | 4 |

How a bag is drawn (`make_bag`):

- One uniform draw sets the length, and the width follows it with some noise, so a bigger case is longer and wider.
- The mass is a truncated normal, bounded by the mass range of the kind, by 2 to 32 kg and by a density of 30 to 600 kg/m³.
- Sides that break the airline limits are shrunk by one common factor: at most 158 cm for the sum of the three sides and 91.5 cm for the longest side of a standard bag, and at most 292 cm for the sum of a golf bag.
- The center of mass sits up to 8 % of each side off the box center, and for a wheeled hard case it moves another 2 cm along the length.
- The friction coefficient is drawn from the range of the kind.

The size and mass ranges come from product pages and airline baggage rules (the URLs are in `SOURCES` of `spec.py`). The friction ranges and the shares of the kinds are estimated, because no public source gives them.

Train and test splits. The test split differs from the train split in three ways: the trunk case (`hard_trunk`) appears only in the test split, test bags draw their height from the upper 30 % of the height range of their kind (expanded or overfilled bags) while train bags draw it from the lower 70 %, and test bags use the held-out visual mesh design.

In the simulation a bag is one free rigid body with its mass, center of mass and box inertia. Most bags collide as one box. A golf bag collides as a capsule along its tube plus a box over its hood end. Soft bags (duffels and backpacks) have softer contacts that let them squash by about 2 to 3 cm under a 20 kg case. The detailed visual meshes are generated only for renders.

Streams. A stream is the sequence of bags that arrives at the belt end in one load. `holdfast.planners.heightmap.stream_for(hold, seed, split)` draws bags from a generator seeded with the stream seed until their volume reaches 1.4 times the section volume of the hold. The same seed gives the same bag sequence in every hold, cut at a length that depends on the hold volume. A stream of the A320 hold holds about 220 bags of the train split, a stream of the 737-800 hold about 310. Streams 0 to 19 and 100 to 109 use the train split, streams 1000 to 1029 and 2000 to 2029 the test split (see [protocol.md](protocol.md)). The learned planners train on streams with seeds 10000 and up.

## Robot

The robot is built in code from published numbers ([holdfast/robot/specs.py](../holdfast/robot/specs.py)), with simple shapes for the links:

- Base: a low tracked base, 0.95 m long, 0.62 m wide, deck 0.30 m high, 250 kg, at most 0.5 m/s. All base numbers are estimated. Base moves are straight drives and turns on the spot (the executor slides the base sideways where a tracked base would turn, drive and turn back, a simplification).
- Arm: a Universal Robots UR30 on the base deck, with the published DH table, link masses and inertias, a rated payload of 30 kg (35 kg for a hanging load), a reach of 1.3 m and joint torque limits of 738, 738, 433, 107, 107 and 107 N m. The controller uses position servos with a feed-forward torque, and the actuator force range is the published joint torque limit.
- Gripper: a foam vacuum plate. The baggage gripper of the paper is a 400 x 280 mm foam plate on a high-flow blower, 4.5 kg, with a full pull of 1792 N on an airtight face, after public Schmalz product data. The plate gripper (`gripper="plate"`) is a small 250 x 200 mm plate of 3.0 kg with 1500 N, used in the component analysis of the paper. The vacuum depends on the bag material:

| Material | Baggage gripper | Plate gripper |
|---|---|---|
| polycarbonate | 1.0 | 1.0 |
| cardboard | 0.75 | 0.6 |
| polyester | 0.7 | 0.4 |
| nylon | 0.7 | 0.4 |

The values are shares of the full pull (`holdfast.robot.payload.SUCTION_LEVELS`), estimated.

The robot stands in the hold at the front end of the belt loader. The end of the belt is a pad (top 0.20 m above the floor) that comes to the robot, and every bag arrives on it in the orientation the planner chose for it. The base starts at x = 0.6 m. For each bag it drives to a stand pose behind the load face, which moves toward the door as the hold fills.

Payload chart and grip rule. [holdfast/robot/payload.py](../holdfast/robot/payload.py) holds the rules that every check of the benchmark applies (the reach tables, the exact arm checks of the planners, the motion planner and the executor):

- The payload chart of the UR30 user manual (section 9.1, page 99), digitized into [holdfast/robot/data/ur30_payload_chart.csv](../holdfast/robot/data/ur30_payload_chart.csv): the allowed payload (gripper plus bag) against the offset of the center of gravity from the tool flange, with the full performance curve and the expanded curve. The expanded curve applies only when the tool points down (within 20 degrees) and the center of gravity lies within the reach of the arm. So a top grip may hold about 30.5 kg of bag, and a side grip, which holds the bag out from the flange, only about 11 to 18 kg.
- A grip rule for the foam plate: the pull must cover the load along the plate normal plus the moments about the two plate axes (factor 6, estimated for a real foam plate).
- The planner cannot know where the center of mass of a bag sits, so the planning checks take the worst corner of a box around the box center that reaches 8 % of each side plus 2 cm.
- Static joint torques stay under 90 % of each limit, and every part of the robot and of the carried bag stays 3 cm under the ceiling.

The digitized chart is an approximation for simulation only, not a safety limit for a real robot.

Reach tables. Exact inverse kinematics for every candidate slot of a load would be far too slow, so [holdfast/robot/reach.py](../holdfast/robot/reach.py) precomputes a table per hold and gripper. It covers tool poses relative to the base (forward offset 0.45 to 1.60 m in 5 cm steps, lateral offset and height) for a few base positions across the floor, both grips (side and top), four mass classes (up to 8, 16, 23 and 32 kg) and eight lever classes. For each cell it keeps whether inverse kinematics found a pose under the ceiling and clear of the walls and the deck, and the torque terms, so the torque for any mass and lever is a linear formula. The lookup also applies the payload chart and the grip rule. The planners use the table to filter candidate slots before the exact arm check. The tables are downloaded with the assets or rebuilt from code (see [assets/README.md](../assets/README.md)).

## The executor cycle

[holdfast/sim/executor.py](../holdfast/sim/executor.py) moves one bag with the robot in the simulated hold. One call runs a full pick, carry and place cycle:

1. Pick pose. The base goes to a pick pose on free floor near the load face, with the same y as its stand pose for the slot. If no such pose leaves room for the belt end and the bag in front of the base, the cycle fails with "no free floor to pick the bag".
2. Pick. The belt end comes in front of the base and the bag arrives on it in its planned orientation. The plate grips the door-facing face of the bag (side grip) or its top face (top grip). For a floor lean pose the bag lies flat on the belt and the carry move later rolls it by the lean angle.
3. Lift and carry pose. The arm lifts the bag 3 cm, the belt end drops away, and the arm moves the bag to its carry pose: 7 cm short of the target and 2.5 cm over its support (or over the stack in front, for a top grip).
4. Drive. The base drives straight to the stand pose. The bag travels along its own corridor, which the planner keeps free at that height.
5. Place. The arm lowers the bag onto its support, hands its weight to the support, pushes it 7 cm plus 1 cm of overshoot so that it seats against its neighbor or the end wall, releases it, backs the plate off, folds and backs the base off.

The executor plans the whole cycle before anything moves. Free-space arm moves are planned with RRT-Connect in the six arm joints ([holdfast/sim/motion.py](../holdfast/sim/motion.py)), with the bag on the plate where it is carried. Straight tool lines are used for the approach, the 3 cm lift, the lowering, the push and the retreat. The planner tries the planned grip and stand pose, the other grip face and a few other stand poses, and when none works it falls back to a scripted cycle of straight tool lines and checked joint moves. Its budget is a number of validity checks, not of wall time, so the plan does not depend on the load of the machine.

While the cycle runs, the carry move is slowed until its inverse-dynamics torque stays under the joint limits, the vacuum follows the bag material, and a grip monitor drops the bag when the grip rule breaks with the true center of mass of the bag. Before any motion, the executor refuses a slot whose carried bag top would come within 3 cm of the ceiling (the headroom rule).

Success. A cycle succeeds when it ran to the end, the bag ended within 5 cm and 10 degrees of its target, nothing touched the ceiling and no joint asked for more than its torque limit. After a failed cycle the gripper releases, an operator takes the bag out if it ended more than 5 cm from its target, the arm folds, and the planner forgets the slot.

Failure reasons. The measures sort every failed cycle into one reason by its error text (`holdfast.sim.measures.reason`):

| Reason | Meaning |
|---|---|
| headroom | the executor refused the slot by the headroom rule before the robot moved |
| tolerance | the cycle ran, but the bag ended more than 5 cm or 10 degrees from its target, touched the ceiling, or a joint went over its torque limit |
| no pick floor | no free floor for the base to pick the bag from the belt end |
| no arm plan | no arm motion was found for the cycle (pick pose, lift, carry path, place, drive) |
| other | any other error, for example a bag that slipped on the plate or was dropped by the grip monitor |

Settle update. After every executed placement the planner gets the settled pose of each bag that moved by more than 5 mm ([holdfast/sim/settled.py](../holdfast/sim/settled.py)), as a depth camera over the hold would give it in a real cell. So the next plan works on the hold as it is and not on the planned poses.

Load test. At the end of a load the bags as they ended up go through a short physics test ([holdfast/sim/loadtest.py](../holdfast/sim/loadtest.py)): 1 s of settling, then a steady 0.4 g toward the door for 1 s and 0.5 s of recovery, once open and once with a net at the door end (x = 0).

## Result file of a load

`holdfast.runner` writes one JSON file per load, `<out>/<mode>/<hold>_<planner>_s<seed>.json`. `scripts/run_benchmark.py` puts each repeat in its own folder, so a file there is `<out>/repeat_<r>/exec/<hold>_<planner>_s<seed>.json`. A file that exists is not run again, so a stopped run resumes where it stopped.

An executed load (mode `exec`) holds:

- `row`: the load as one row. The main keys:
  - `mode`, `hold`, `seed`, `planner`, `split`, `repeat`,
  - `n_bags` (arriving bags), `n_planned` (bags with a planned slot), `n_placed` (bags that passed the success test of the cycle), `success` (`n_placed / n_planned`), `loaded_share` (`n_placed / n_bags`),
  - `exec_fill` and `planned_fill` (placed and planned bag volume over the section volume),
  - `n_lean_planned`, `n_lean_placed`, `peak_torque` (largest torque ratio of a placed bag), `ceiling_contacts`, `n_in_hold`,
  - `wall` (wall-clock seconds of the load), `n_settle_moves` and `settle_move_max` (bags moved by the settle update and the largest move in m),
  - `dec_n`, `dec_mean`, `dec_p90`, `dec_max` (decision times of the planner in seconds, without the executor), `arm_checks` (exact arm checks, -1 where a planner does not count them),
  - the load test: `settle_mean`, `settle_max`, `settle_moved_frac`, `settled_fill`, and per test `open_0.4_*` and `net_0.4_*` (`tipped_frac`, `moved_frac`, `mean_disp`, `max_disp`),
  - for a full load: `full`, `stop_rule` (8), `stopped` (whether the stop rule ended the load), `n_arrived`, `n_seen`, `n_rejected`, `end_tipped_frac` (bags more than 20 degrees from their planned orientation at the end), `time_per_bag`, `exec_time_mean` (mean simulated cycle time), `loaded_full` (share of placed bags among the bags that arrived before the placed volume reached 95 % of its final value) and `n_window` (the number of these bags), and the mass by height thirds of the hold (`mass_share_low`, `mean_mass_low`, `n_low`, `n_over_20_low`, and the same for `middle` and `high`),
  - the run options that differ from the defaults (`gripper`, `pick_floor_scale`, `world` and `world_hits`).
- `bags`: one entry per arriving bag, in arrival order: `k` (index in the stream), `kind`, `mass`, `volume`, `planned`, `success`, and for a planned bag `time` (simulated cycle time in s), `max_torque_ratio`, `ceiling_contact`, `final_pose_error` (m), `tilt` (degrees), `face` and `planned_face`, `lean`, `error` (the error text of a failed cycle), `exec_wall`, `order` (position in the order of execution) and `n_moved_after`.
- `config` and `kind`: the planner settings and kind of the load.
- `settle_moves`: the moves of the settle update as (last placed bag, moved bag, distance in m).

The measures of the protocol ([protocol.md](protocol.md)) are computed from `bags` and a few row keys by `holdfast.sim.measures.load_measures`.

A planned load (mode `plan`, no robot motion) holds `row` (with `n_stream`, `n_placed`, `n_rejected`, `fill`, `feasible_fill` (fill of the slots that pass the headroom rule), `n_headroom_refused`, `side_grips`, `top_grips`, the decision times, the load test, access measures and the counters of the planner), `placed` (one record per placed bag with `id`, `center`, `size`, `perm`, `face`, `lean`, `quat`, `zb`, `carry_bottom`), `rejected`, `rejected_full`, `config` and `kind`.

With the replay option a load also writes (with `<out>` the result folder of the job, `<out>/repeat_<r>` in `run_benchmark.py`) `<out>/replay/<hold>_<planner>_s<seed>.json` (the bags in the order they were moved, with planned and final poses, and the hold before each placement) and `..._path.npy` (time, bag, base pose, arm joints and carried bag pose every 0.1 s of simulated time). The offline order search keeps its plan of each stream in `<out>/plan_offline/`.

## Run options

`scripts/run_benchmark.py` takes these options (`--help` lists them with their defaults):

| Option | Default | Meaning |
|---|---|---|
| `--planners` | `halo` (none when `--config` is given) | comma-separated public planner names, or `all` |
| `--config` | | a planner config file (TOML with `name`, `kind` and `[settings]`), may be given more than once |
| `--planner-module` | | a module to import in every worker process before the run, for example one that registers a planner kind |
| `--test-set` | `development` | a test set of [configs/test_sets.toml](../configs/test_sets.toml) |
| `--holds`, `--seeds`, `--repeats` | those of the test set | comma-separated holds, stream seeds and repeats |
| `--mode` | `exec` | `exec` (the robot moves every bag) or `plan` (planning only, no robot motion) |
| `--n-bags` | `full` | `full` (until the hold is full) or a number of bags |
| `--gripper` | `baggage` | `baggage` or `plate` |
| `--replay` | off | also save the replay of every load |
| `--procs` | 1 | worker processes |
| `--hours` | none | start no new load after this many hours |
| `--out` | `outputs/benchmark` | result folder |
| `--smoke` | off | a quick check: the planners (HALO by default) on the smoke test set, 3 bags, planned and then executed, into `outputs/smoke` unless `--out` is given |

`holdfast.runner.RunOptions` holds the options of one load. The defaults are the settings of the paper runs.

| Option | Default | Meaning |
|---|---|---|
| `repeat` | 0 | Start-pose perturbation of the arriving bags. Repeat r moves the start pose of every bag on the belt end by x, y ~ N(0, 0.5 mm) and yaw ~ N(0, 0.05 degrees), seeded by (r, stream, bag). 0 means no perturbation. |
| `replay` | False | Also save the replay of the load (see above). It does not change the load. |
| `gripper` | `"baggage"` | `"baggage"` (the gripper of the paper) or `"plate"` (the small plate of the component analysis). The plate tables exist for the A320 and 737-800 holds only. |
| `pick_floor_scale` | 1.0 | Scale of the free floor the executor needs in front of the base for the pick. The planner is unchanged. |
| `world` | None | A physics setting of `holdfast.sim.world`, or None for the world as built: `friction_0.5`, `friction_0.8`, `friction_1.2` (sliding friction of every bag contact times the factor), `fabric_vacuum_0.6`, `fabric_vacuum_0.8` (vacuum share of polyester and nylon bags with the baggage gripper), `torque_0.9`, `torque_1.1` (joint torque limits of the executed arm times the factor). Only the simulated world changes, the planners and reach tables keep the values as built. |

`scripts/run_benchmark.py` sets `repeat` (`--repeats`), `gripper` (`--gripper`) and `replay` (`--replay`). The other options are set through the Python API, as the experiments of the paper do:

```python
from holdfast import runner as RUN

if __name__ == "__main__":
    jobs = RUN.make_jobs(
        "outputs/friction_check",
        ["a320_aft"],
        [100, 101],
        ["halo"],
        mode="exec",
        split="train",
        n_bags="full",
        options=dict(repeat=0, world="friction_0.8"),
    )
    RUN.run_jobs(jobs, procs=2, log_path="outputs/friction_check/run.log")
```

`make_jobs(out, holds, seeds, planners, mode, split, n_bags, options)` returns one job per hold, stream and planner (a planner is a public name or a `(name, kind, settings)` triple), `run_job(job)` runs one job in the current process and returns the path of its result file (or an error line), and `run_jobs(jobs, procs, log_path, hours=None)` runs the jobs that have no result file yet on worker processes. Keep the `if __name__ == "__main__":` guard when `procs` is more than 1, because the workers are started with the spawn method.
