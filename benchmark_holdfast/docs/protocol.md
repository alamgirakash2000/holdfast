# Evaluation protocol

This page gives the protocol of the HoldFast benchmark: what a load is, when the hold counts as full, the test sets, the repeats, the measures and the statistics, and how to report results. The simulation itself is described in [benchmark.md](benchmark.md).

## Executed full loads

Every load of a test set is an executed full load:

- The bags of one stream arrive one by one at the front end of the belt loader.
- The planner sees the bag on the belt end and the next K bags. The protocol gives three visible bags (K = 2). The far-to-near reference planner of the paper uses one visible bag (K = 0, see [planners.md](planners.md)). The planner may place any visible bag, and it may turn a bag away when it has no slot for it. A bag that has waited for 2 (K + 1) = 6 placements must go next if it can. This buffer protocol is `holdfast.planners.common.BufferStream`, and every planner of the benchmark runs through it.
- Every chosen placement passes the exact arm check of the planner, and then the robot executes it as a physical pick, carry and place cycle ([benchmark.md](benchmark.md#the-executor-cycle)). After a failed cycle the bag is taken out if it ended more than 5 cm from its target, and the planner forgets the slot. After every cycle the planner gets the settled poses of the bags that moved.
- The load runs until 8 arriving bags in a row get no slot, or until the stream ends (a stream holds bags of 1.4 times the section volume).

The hold-full point. The measures count everything up to the hold-full point: the first of 8 arriving bags in a row that are not placed, either because they got no slot or because their cycle failed (`holdfast.sim.measures.hold_full`). Bags that arrive after this point do not count.

A planned load (`--mode plan`) runs the same planner and protocol without robot motion. It is useful for fast checks and for decision times, but the measures of the protocol are defined on executed loads only.

## Test sets

The test sets are in [configs/test_sets.toml](../configs/test_sets.toml) and are read by `holdfast.test_sets`.

| Test set | Holds | Streams | Bag split | Repeats | Loads per planner |
|---|---|---|---|---|---|
| `report` | `a320_aft`, `b737_aft` | 0 to 19 | train | 1, 2 | 80 |
| `a220` | `a220_aft` | 1000 to 1029 | test | 1, 2 | 60 |
| `a321` | `a321_aft` | 2000 to 2029 | test | 1, 2 | 60 |
| `development` | `a320_aft`, `b737_aft` | 100 to 109 | train | 0 | 20 |
| `smoke` | `a320_aft` | 100 | train | 0 | 1 |

`report`, `a220` and `a321` are the test sets of the final comparison of the paper. `development` is for tuning and checks, and `smoke` is a quick check that a planner runs (`run_benchmark.py --smoke` runs it with 3 bags, planned and executed).

Bag splits. The test split holds bags that the train split never has: the trunk case, bag heights from the upper 30 % of each height range, and a held-out mesh design ([benchmark.md](benchmark.md#bags)). The learned planners train on the A320 and 737-800 holds only, on streams with seeds 10000 and up, which never meet the streams of the test sets.

Development streams. Use the development streams (100 to 109) to tune a new planner, and keep the report, A220 and A321neo streams for the final runs. The learned reference planners chose their checkpoints on development streams 100 to 104.

## Repeats and start-pose perturbation

Each stream of a test set runs twice, as repeats 1 and 2. Repeat r moves the start pose of every arriving bag on the belt end by x, y ~ N(0, 0.5 mm) and yaw ~ N(0, 0.05 degrees), drawn from a generator seeded by (r, stream, bag). Nothing else changes. Repeat 0 is one load without perturbation, as in the development set.

The repeats are needed because a full load is sensitive to tiny changes: a start-pose change below 1 mm can move a single load by up to 11 bags. The statistics therefore average the repeats of a stream first.

## Measures

`holdfast.sim.measures.load_measures` gives the measures of one executed full load:

| Measure | Key | Definition |
|---|---|---|
| capacity | `placed` | bags placed before the hold-full point |
| arriving bags | `i` | bags that arrived before the hold-full point |
| loaded share | `loaded` | `placed / i` |
| success | `success_load` | placed bags over planned bags before the hold-full point. Tables pool it over the loads of a group (`success_pooled`). |
| placed among the first 40 | `p40` | placed bags among the first 40 arriving bags |
| volume use | `vol_full`, `vol_end` | placed bag volume over the section volume, at the hold-full point and at the end of the load |
| loaded mass | `mass` | mass of the placed bags of the whole load (kg) |
| failed cycles by reason | `fails` | failed cycles before the hold-full point, by reason: headroom, tolerance, no pick floor, no arm plan, other ([benchmark.md](benchmark.md#the-executor-cycle)) |
| throughput | `throughput` | placed bags per robot hour up to the hold-full point. The robot time is the simulated duration of every cycle, failed ones included. |
| cycles per placed bag | `cycles_per_placed` | robot cycles per placed bag up to the hold-full point |
| decision time | `dec` | mean decision time of the planner per bag (s, wall clock, without the executor) |
| exact checks per bag | `checks_per_bag` | exact arm checks per decided bag (empty where a planner does not count them) |

The capacity is the main measure. The loaded share and the success show how a planner loses bags: by turning them away or by planning cycles that fail.

## Statistics

A group is one planner on one hold. `holdfast.sim.measures.summarize` computes, for each group:

1. the mean of every measure over the repeats of each stream (stream means),
2. the mean and the 95 % t half width of every measure over the stream means,
3. the pooled success (placed bags over planned bags, summed over all loads of the group) and the pooled loaded share,
4. the failed cycles by reason, summed over the loads,
5. for every main measure, the paired difference to HALO on the same streams, with its 95 % t half width,
6. the two-sided paired t-test of the capacity against HALO over the streams (`p_placed`), and its Holm adjustment over the planners of the hold (`p_placed_holm`). With all twelve planners in the comparison, that is 11 comparisons per hold.

The Holm adjustment covers the planners in the summary. A summary with fewer planners adjusts over fewer comparisons.

## Running the test sets

From `benchmark_holdfast/`, with the assets downloaded:

```
python scripts/run_benchmark.py --planners all --test-set report --procs 24
python scripts/run_benchmark.py --planners all --test-set a220 --procs 24
python scripts/run_benchmark.py --planners all --test-set a321 --procs 24
```

With all twelve planners these are 960, 720 and 720 loads, 2,400 in total. In the paper they took about 17.5 h per repeat on a 24-core workstation with 24 worker processes, about 35 h for both repeats. An executed full load takes about 20 to 40 minutes on one CPU core. Use `--out` to give each test set its own result folder, `--hours` to stop starting new loads after a time, and run the same command again to resume: loads that have a result file are skipped.

Each load writes one JSON file ([benchmark.md](benchmark.md#result-file-of-a-load)) under `<out>/repeat_<r>/exec/`. The run writes its progress to `<out>/run.log`, and the errors of failed loads to `<out>/repeat_<r>/errors.log`.

## How to report

`run_benchmark.py` ends with a summary of every executed full load in its result folder. It prints a table and writes `<out>/summary.csv` with one row per hold and planner:

| Column | Meaning |
|---|---|
| `hold`, `planner` | the group |
| `streams`, `repeats` | number of streams and repeats per stream |
| `placed_mean`, `placed_ci` | capacity, mean and 95 % t half width over the streams |
| `loaded_mean`, `loaded_ci` | loaded share, mean and half width |
| `success_pooled` | pooled success |
| `vol_full_mean`, `vol_full_ci` | volume use at the hold-full point, mean and half width |
| `d_placed_mean`, `d_placed_ci` | paired difference of the capacity to HALO on the same streams, mean and half width |
| `p_placed_holm` | Holm-adjusted p value of the paired t-test of the capacity against HALO |

The differences to HALO need HALO loads of the same streams and repeats in the same result folder. Run HALO and the planners to compare into one folder (one command, or several commands with the same `--out`).

A report of new results should state:

- the test set, the holds, the streams and the repeats, and any option that differs from the defaults (gripper, mode, number of bags),
- per hold the capacity (mean and 95 % t half width over the streams), the loaded share, the pooled success and the volume use,
- the paired difference of the capacity to HALO with its half width and the Holm-adjusted p value,
- the failed cycles by reason, from `summarize`,
- the version of the package and the CPU of the machine that ran the loads.

The full set of measures, including the failed cycles by reason, the throughput and the decision time, comes from the Python API:

```python
from pathlib import Path

from holdfast.sim import measures as MS

out = Path("outputs/benchmark")
rows = [m for folder in sorted(out.glob("repeat_*/exec")) for m in MS.read_loads(folder)]
for t in MS.summarize(rows, ref="halo"):
    print(t["hold"], t["planner"], t["placed_mean"], t["failed_headroom"], t["throughput_mean"])
```

Each dict of `summarize` holds `hold`, `planner`, `streams` and `repeats`, the mean and half width (`<measure>_mean`, `<measure>_ci`) of `placed`, `loaded`, `success`, `p40`, `vol_full`, `vol_end`, `mass`, `throughput`, `cycles_per_placed`, `dec` and `checks_per_bag`, then `success_pooled`, `loaded_pooled`, the failed cycles `failed_headroom`, `failed_tolerance`, `failed_no_pick_floor`, `failed_no_arm_plan` and `failed_other`, the paired differences to the reference planner (`d_<measure>_mean`, `d_<measure>_ci`) of `placed`, `loaded`, `success`, `p40`, `vol_full` and `vol_end`, and `p_placed` and `p_placed_holm`.

## Reproducibility

The runs are deterministic on one machine: the same command gives the same loads bit for bit. A start-pose change below 1 mm can move a single load by up to 11 bags, so another machine (other floating-point rounding in the physics) gives other single loads but the same means within the reported intervals. Compare results of different machines through the means and their intervals, not load by load.
