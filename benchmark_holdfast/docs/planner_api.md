# Evaluating a new planner

A planner of HoldFast decides, for the bags visible at the belt end, which bag goes next and where it goes. The benchmark does the rest: it runs the stream protocol, checks every chosen placement with the exact arm check, moves the bag with the simulated robot, and measures the load. This page shows how to write a planner, register it and run it on the test sets.

The interface lives in [holdfast/planners/base.py](../holdfast/planners/base.py) and [holdfast/planners/registry.py](../holdfast/planners/registry.py). A complete minimal planner is [examples/custom_planner.py](../examples/custom_planner.py).

## How the runner uses a planner

For each load, the runner (`holdfast.runner`) builds one planner object with a builder function

```python
planner = builder(hold, settings, table, seed)
```

and calls

```python
sm, rejected, info = planner.pack(bags, tracker=None, on_place=None, on_settled=None)
```

- `hold`: the hold name, for example `"a320_aft"`.
- `settings`: the `[settings]` table of the planner config (a dict).
- `table`: the reach table of the hold for the active gripper (`holdfast.robot.reach.ReachTable`).
- `seed`: the stream seed of the load.
- `bags`: the bag stream, a list of `holdfast.bags.spec.BagSpec` in arrival order.
- `on_place(planner, record)`: in an executed load, moves the bag of one placement record with the robot and returns False when the bag did not end in place.
- `on_settled(sm)`: in an executed load, writes the settled poses of the bags into the map.
- `tracker`: in a planned load, the access tracker that gets the heightmap after every placement.

`pack` returns the final map, the ids of the rejected bags and a dict of counters. The planner keeps its decision times in seconds in the list `planner.dec_times`.

## The simple way: subclass CandidatePlanner

`holdfast.planners.base.CandidatePlanner` implements all of the above. A new planner subclasses it and implements one method, `order`, which ranks the candidate placements of the visible bags.

At every decision the base class:

1. fills the buffer of visible bags (the bag on the belt end and the next K bags, `K` from the settings, default 2) by the buffer protocol of `holdfast.planners.common.BufferStream`,
2. lists the candidate placements of every visible bag: every slot of the 5 cm heightmap of the curved section where the bag, in one of its six orientations, rests at a corner of the free space and passes the reach table of the robot (base stand, final pose, pre-push pose, carry height and pick from the belt end), at most 150 per bag,
3. turns away the visible bags without any candidate,
4. calls `order(sm, buffer, candidates)` and tries the returned pairs in order with the exact arm check, up to 12 exact checks per bag, as TSAW and the learned reference planners do (HALO and the rule-based heuristics use 48, or 96 for a bag that needs a top grip),
5. places the bag of the first pair that passes. When no pair passes, the bags that could go are turned away.

In an executed load the placement then goes to the robot, a failed placement is taken out of the map again, and the settled poses of the bags are written back into the map before the next decision. The decision times are recorded for you.

### What order gets and returns

```python
def order(self, sm, buffer, candidates):
    ...
    return [(bag_index, candidate_index), ...]  # best first
```

- `sm`: the section map of the hold (`holdfast.planners.heightmap.SectionMap`). `sm.H` is the heightmap, an array of shape `(nx, ny)` with the top height in m of every 5 cm cell (rows along x from the door end, columns along y), `sm.H0` the heightmap of the empty section, `sm.placed` the placement records so far (with `id`, `kind`, `mass`, `size`, `perm`, `center`, `zb`, `face` and more), `sm.fill_rate()` the placed bag volume over the section volume, `sm.C` the ceiling height, `sm.L` the section length, `sm.res` the cell size and `sm.y0` the y of the first column.
- `buffer`: the visible bags, index 0 is the bag on the belt end. Each is a `BagSpec` with `dims` (length, width, height in m), `mass` (kg), `volume` (m³), `kind`, `material`, `softness`, `friction` and `uid` (its index in the stream).
- `candidates`: for each visible bag, its list of `Candidate` objects (empty when the bag has no slot). A `Candidate` has:
  - `box`: `(x1, y1, z1, x2, y2, z2)` of the bag in m. x runs from the door end of the section (0) to the end wall, z up from the floor, and y from the edge of the section at `sm.y0` (the hold frame y is `y + sm.y0`).
  - `size`: the bag size in this orientation, along x, y and z.
  - `faces`: the grip faces the reach table allows, `"side"` and `"top"`.
  - `carry`: the height of the bag bottom while it is carried in.
  - `leaf`: the internal record of the candidate, used by the base class.

`order` returns `(bag index, candidate index)` pairs, best first. Pairs left out are not tried. When the protocol forces a bag (it has waited for 2 (K + 1) placements), only the pairs of that bag are tried. An index outside the candidate list raises an `IndexError`.

The planner object also has `self.hold` (hold name), `self.settings` (the settings dict), `self.K`, `self.table` (reach table), `self.seed` and `self.rng` (a NumPy generator seeded with the stream seed, for random choices). `self.candidates(bag, sm)` lists the candidates of a bag on another map, for example a copy for look-ahead.

### Example

This planner sends heavy bags first to their lowest slots and light bags to their deepest slots. The mass limit is a setting.

```python
# heavy_low.py
from holdfast.planners.base import CandidatePlanner


class HeavyLow(CandidatePlanner):
    """Heavy visible bags first, each in its lowest slot. Light bags in their deepest slot."""

    def order(self, sm, buffer, candidates):
        heavy_kg = float(self.settings.get("heavy_kg", 20.0))
        ranked = []
        for bi, cands in enumerate(candidates):
            heavy = buffer[bi].mass >= heavy_kg
            for ci, c in enumerate(cands):
                x1, y1, z1, x2, y2, z2 = c.box
                if heavy:
                    key = (0, z1, -x2, bi)  # heavy bags first: lowest slot, then deepest
                else:
                    key = (1, -x2, z1, bi)  # light bags: deepest slot, then lowest
                ranked.append((key, (bi, ci)))
        ranked.sort()
        return [pair for _, pair in ranked]
```

Its config file names the class as its kind, `"module:ClassName"`:

```toml
# heavy_low.toml
name = "heavy_low"
label = "Heavy low"
kind = "heavy_low:HeavyLow"

[settings]
K = 2
heavy_kg = 20.0
```

`name` is the planner name in the result files, `kind` tells the registry how to build the planner, and `[settings]` is passed to the constructor. `K` is the number of extra visible bags: keep `K = 2` to follow the protocol.

## Registering a planner

The registry (`holdfast.planners.registry.build`) accepts two kinds of planner:

1. A kind `"package.module:ClassName"`. The class is imported in each worker process and built as `ClassName(hold, settings, table, seed)`. This is the way of the example above. No other step is needed.
2. A kind registered with `registry.register(kind, builder)`, where `builder(hold, settings, table, seed)` returns the planner object. The worker processes must run the registration too, so put it in a module and pass that module to `run_benchmark.py` with `--planner-module`:

```python
# my_planners.py
from holdfast.planners import registry

from heavy_low import HeavyLow


def build_heavy_low(hold, settings, table, seed):
    return HeavyLow(hold, settings, table, seed)


registry.register("heavy_low", build_heavy_low)
```

and a config with `kind = "heavy_low"`.

In both cases the module must be importable by the worker processes: put it in a folder on `PYTHONPATH` or in an installed package. The working folder is not enough, because the workers start from the script folder.

## Running it

From `benchmark_holdfast/`, with the folder of `heavy_low.py` on `PYTHONPATH` (in bash `export PYTHONPATH=/path/to/folder`, in PowerShell `$env:PYTHONPATH = "C:\path\to\folder"`):

```
python scripts/run_benchmark.py --smoke --config heavy_low.toml
python scripts/run_benchmark.py --config heavy_low.toml --test-set development --procs 8 --out outputs/dev
```

The first command runs the smoke check (3 bags of development stream 100 in the A320 hold, planned and then executed). The second runs the 20 executed full loads of the development set. With `--planner-module my_planners` added, the registered kind works the same way.

When `--config` is given and `--planners` keeps its default (`halo`), only the config planners run. To compare with HALO, run HALO into the same result folder:

```
python scripts/run_benchmark.py --planners halo --test-set development --procs 8 --out outputs/dev
```

Loads that have a result file are skipped, so the commands can run in any order and resume after a stop. The summary at the end of each run covers every load in the folder, with the paired difference of the capacity to HALO on the same streams. For the final runs use the test sets `report`, `a220` and `a321` with their repeats ([protocol.md](protocol.md)).

## Running it from Python

A planner registered in the current process can run one load directly, without worker processes, as [examples/custom_planner.py](../examples/custom_planner.py) does:

```python
from holdfast import runner as RUN
from holdfast.planners import registry

from heavy_low import HeavyLow

registry.register("heavy_low", HeavyLow)  # the class itself is a valid builder
job = RUN.make_jobs(
    "outputs/heavy_low",
    ["a320_aft"],
    [100],
    [("heavy_low", "heavy_low", dict(K=2, heavy_kg=20.0))],
    mode="exec",
    n_bags=3,
)[0]
print(RUN.run_job(job))  # the path of the result file, or an error line
```

`make_jobs` and `run_jobs` (worker pool) are described in [benchmark.md](benchmark.md#run-options).

## A planner without CandidatePlanner

A planner that needs its own candidates or its own search loop can implement `pack` itself. It must then:

- run the stream with `holdfast.planners.common.BufferStream(bags, K)` (`refill`, `forced`, `placed`, `reject`), because the runner sets the stop rule of full loads on that class and reads its counts after the load,
- call `on_place(self, record)` for every placement it commits, and take the placement out of its map when the call returns False, then call `on_settled(sm)` and `tracker.update(sm.H)` when they are given,
- give each record at least `id` (the bag uid), `center`, `size` and `perm` (and `quat` for a pose that is not axis-aligned), and normally `face`, `stand` and `carry_bottom` (without them the executor takes a grip and stand pose from the reach table),
- return `(sm, rejected, info)`, where `sm` has `placed`, `fill_rate()` and `C` (a `SectionMap` has them), and keep `dec_times` (and optionally a dict `stats` with `arm_checks`).

The wrappers of TSAW ([holdfast/planners/tsaw/runner.py](../holdfast/planners/tsaw/runner.py)) and PCT ([holdfast/planners/learned/pct/runner.py](../holdfast/planners/learned/pct/runner.py)) are templates for this.

## Learned planners

A learned planner reads its weights from a path in its settings. The configs of PCT, GOPT and hierarchical RL use `model = "assets/checkpoints/<name>.pt"`, a path relative to `benchmark_holdfast/` (an absolute path works too). To evaluate a retrained policy, copy the config, change `name` and point `model` to the new checkpoint. Training is described in [planners.md](planners.md#training-the-learned-planners).
