# Planners

HoldFast ships twelve planners: HALO, the planner of the article, and eleven reference planners. All twelve use the same robot, gripper, reach tables, exact arm checks, executor and stream protocol, so they differ only in how they choose placements. Each has one config file in [configs/planners/](../configs/planners/) with its kind (the planner class) and every setting of the paper runs.

## Names

| Public name | Label in tables | Frozen record name | Config | Kind |
|---|---|---|---|---|
| `halo` | HALO | M1 | [halo.toml](../configs/planners/halo.toml) | `halo` |
| `far_to_near` | far-to-near | F2N_EQ | [far_to_near.toml](../configs/planners/far_to_near.toml) | `halo` |
| `deepest_bottom_left` | deepest-bottom-left fill | DBL_EQ | [deepest_bottom_left.toml](../configs/planners/deepest_bottom_left.toml) | `halo` |
| `extreme_points` | extreme points | EP_EQ | [extreme_points.toml](../configs/planners/extreme_points.toml) | `halo` |
| `ems_best_fit` | EMS best fit | EMS_EQ | [ems_best_fit.toml](../configs/planners/ems_best_fit.toml) | `halo` |
| `heightmap_min` | heightmap minimization | HM_EQ | [heightmap_min.toml](../configs/planners/heightmap_min.toml) | `halo` |
| `ramp_agent_rules` | ramp-agent rules | RAMP_EQ | [ramp_agent_rules.toml](../configs/planners/ramp_agent_rules.toml) | `halo` |
| `tsaw` | TSAW (Jiao et al. 2024) | TSAW | [tsaw.toml](../configs/planners/tsaw.toml) | `tsaw` |
| `pct` | PCT (Zhao et al. 2022, 2025) | PCT | [pct.toml](../configs/planners/pct.toml) | `pct` |
| `gopt` | GOPT (Xiong et al. 2024) | GOPT | [gopt.toml](../configs/planners/gopt.toml) | `gopt` |
| `hierarchical_rl` | hierarchical RL (Wang et al. 2026) | WANG | [hierarchical_rl.toml](../configs/planners/hierarchical_rl.toml) | `hierarchical_rl` |
| `offline_order_search` | offline order search | OFFLINE | [offline_order_search.toml](../configs/planners/offline_order_search.toml) | `offline` |

The public name is the name used everywhere in this package: in `run_benchmark.py --planners`, in the config file names and in the result files. The label is the name in the tables of the article. The frozen record name is the name of the planner in the record of the paper runs, the file that fixed every planner and its settings before the final comparison ran. That record and the raw outputs of the paper runs keep these names, and the configs store them as `frozen_name`. The registered planners and their frozen record names are also listed in `holdfast.planners.registry.REFERENCE_PLANNERS`.

Run one or several planners by public name:

```
python scripts/run_benchmark.py --planners halo,tsaw,pct --test-set development --procs 8
python scripts/run_benchmark.py --planners all --test-set report --procs 24
```

## Parts that every planner shares

- Candidate slots. The planners work on a heightmap of the real curved cross-section with 5 cm cells (`holdfast.planners.heightmap.SectionMap`). A slot holds a bag in one of its six orientations, with at least 70 % of its footprint supported. Columns over the curved side walls start at the height where the wall reaches them.
- Robot access. A slot counts only if the base can stand on free floor behind the load face, the arm can reach over the strip in front of the slot, and the reach table accepts the grip at the final pose, at the pre-push pose 7 cm closer to the door, at the carry height and at the pick from the belt end.
- Exact arm check. Before a placement counts, inverse kinematics at the exact grip pose, with the base at its stand pose in the real hold, must find an arm pose under the ceiling and clear of the placed bags and of the carried bag, at the final pose and at the carry pose, with the static torques under 90 % of every limit and the payload chart and grip rule met at the worst corner of the center-of-mass box. The planners have a budget of exact checks per bag (12 for TSAW, PCT, GOPT and hierarchical RL, 48 for HALO and the heuristic planners, 96 for a bag that needs a top grip).
- Protocol. Every planner runs the buffer protocol of [protocol.md](protocol.md): K + 1 visible bags, a bag with no feasible slot is turned away, a bag that has waited for 2 (K + 1) placements must go next.

## HALO

Config [halo.toml](../configs/planners/halo.toml), kind `halo`, code in [holdfast/planners/halo/](../holdfast/planners/halo/) on top of the placement search of [holdfast/planners/core/](../holdfast/planners/core/). Reference: Hossain, "Capability-aware planning and benchmarking for robotic baggage loading in confined aircraft holds", manuscript under review.

HALO ranks the slots of each visible bag from the end wall toward the door (the far-to-near order: deepest slot, then lowest, then closest to a side wall) and adds the following parts:

- Hard limits of the whole cycle. Candidates go through the reach table and the carry headroom rule of the executor (the carried bag top stays 3 cm under the ceiling, with the bag carried 2.5 cm over its support). Side grips of bags of 18 kg and more need a torque margin in the reach table. The checks use the true center of mass of the bag and check the lift from the belt end exactly.
- Exact arm checks. The best candidates go through the exact arm check in order, with 48 checks per bag and 96 for a bag that needs a top grip. After 4 failed checks in one row and level of slots HALO moves on, because such slots often fail together, and it keeps the result of each lift check, which depends only on the bag, the grip and the offset of the stand pose. If no candidate passes, HALO falls back to the far-to-near order under the same hard limits.
- Mass-aware placement. The payload chart allows only about 11 to 18 kg of bag in a side grip and about 30.5 kg in a top grip. Bags over the side-grip limit take top grips only, and light bags try side grips first. A score term sends light bags high and heavy bags low, so the low space where top grips fit stays free for the heavy bags ([holdfast/planners/halo/mass.py](../holdfast/planners/halo/mass.py)).
- Lean pose. HALO can lean a rigid bag against the curved lower side wall, with its lower edge in the corner of the floor and the wall, so that the space over the wall does not stay empty. The executor places this pose with a side grip that rolls the bag during the carry. Golf bags and cartons get no lean pose, and a lean pose is kept only for bags that stay leaned ([holdfast/planners/core/placements.py](../holdfast/planners/core/placements.py)).
- Look-ahead over the visible bags. A short beam search over the order of the three visible bags: the first placement of every visible bag passes the exact check, then the beam places the other visible bags on the heightmap (reach table only) and adds a weighted cost for what each of them loses against its own best slot now, or a penalty for a bag left without a slot.
- Settle check. A short physics settle of every chosen placement with its neighbors catches supports that do not hold.

Settings ([halo.toml](../configs/planners/halo.toml), fields of `holdfast.planners.halo.planner.HaloConfig`):

| Setting | Value | Meaning |
|---|---|---|
| `K` | 2 | extra visible bags (three visible bags) |
| `L1` | true | hard limits of the cycle: headroom rule, heavy side-grip cut, true center of mass, exact lift check |
| `settle` | true | physics settle check of every chosen placement |
| `lean` | `"floor"` | floor corner lean poses (`"off"` for none) |
| `lam_la` | 0.1 | weight of the look-ahead term |
| `beam`, `branch`, `depth` | 3, 2, 2 | states kept per beam level, slots per bag and state, look-ahead placements after the first one |
| `lost` | 10.0 | penalty in depth cells per 0.1 m³ of a visible bag left without a slot |
| `window` | 16 | candidates that pass the reach table, re-ranked together |
| `budget`, `budget_l1`, `budget_top` | 12, 48, 96 | exact checks per bag without the hard limits, with them, and for a bag that needs a top grip |
| `fallback` | true | the far-to-near order under the same hard limits when no slot passes |
| `mass_grip` | true | bags over the side-grip limit take top grips only, light bags try side grips first |
| `lam_hi`, `z_ref` | 2.0, 0.5 | weight of the mass term in depth cells, and the height in m over which it reaches its full value |
| `spread` | 4 | most exact checks per slot row and level before the next one |
| `headroom` | false | the headroom rule without the hard limits (HALO has it through `L1`) |
| `pick_cache` | true | keep the result of each lift check per bag, grip and stand offset |
| `lean_check`, `lean_rule` | true, true | the lean check follows the lean cycle of the executor, and lean poses only for bags that stay leaned |
| `heuristic` | `"FAR2NEAR"` | slot order |

The settings of the config are those of the paper runs.

## Heuristic reference planners

Six slot-order rules run through the HALO class (kind `halo`) with the HALO parts switched off: no hard limits of the cycle (`L1 = false`), no settle check, no lean pose, no look-ahead, no mass terms, and 48 exact arm checks per bag (96 for a bag that needs a top grip). All except far-to-near use three visible bags and the carry headroom rule of the executor (`headroom = true`), so they do not plan slots that the executor would refuse before it moves. Each places the visible bag whose best slot ranks first under its rule, and its config differs from the others only in `name`, `heuristic`, `K` and `headroom`. The slot scores are in `holdfast.planners.heightmap.scores`.

| Planner | `heuristic` | `K` | `headroom` | Rule | Reference |
|---|---|---|---|---|---|
| `far_to_near` | `FAR2NEAR` | 0 | false | deepest slot, then lowest, then closest to a side wall, with one visible bag | the fill order of robotic loader patents (Durand and Guering 2016, Weaver 2023) |
| `deepest_bottom_left` | `DBL` | 2 | true | deepest slot, then lowest, then leftmost | Karabulut and İnceoğlu 2004 |
| `extreme_points` | `EP` | 2 | true | corner slots first (far, left and right faces against a wall or a bag up to half the bag height), then deepest-bottom-left | Crainic, Perboli and Tadei 2008 |
| `ems_best_fit` | `EMS` | 2 | true | best fit on empty maximal spaces: the slot that leaves the least height over the bag, then deepest, lowest, leftmost | Lai and Chan 1997, Gonçalves and Resende 2013 |
| `heightmap_min` | `HM` | 2 | true | the slot that raises the heightmap volume least | Wang and Hauser 2019 |
| `ramp_agent_rules` | `RAMP` | 2 | true | see below | common practice of ramp agents, no published source |

Ramp-agent rules ([holdfast/planners/heuristics/ramp.py](../holdfast/planners/heuristics/ramp.py)): among the visible bags, rigid bags of at least 20 kg or 0.09 m³ go first, then the other rigid bags, and soft bags (duffels, backpacks, golf bags and child seats) last. Rigid bags build full-height walls in slices 0.6 m deep from the end wall, each slice bottom up. Soft bags fill the gaps by best fit.

Far-to-near is the first term of the HALO score, so it shows what the HALO parts add. Its config uses one visible bag and no headroom rule, the variant that the final comparison of the paper used.

## TSAW

Config [tsaw.toml](../configs/planners/tsaw.toml) (`K = 2`), kind `tsaw`, code in [holdfast/planners/tsaw/](../holdfast/planners/tsaw/). Reference: Jiao, Huang, Song, Li and Wang 2024.

TSAW plans loads wall by wall from the end wall toward the door under the position constraint of a robotic loader: a wall adds at most the longest bag side (1.35 m) to the loaded length, and a bag may not go below or behind a placed bag. Its tree search builds walls with a greedy wall builder over sorted extreme points (four sort rules and the first 5 orientations of the first bag, `n_bf = 5`), keeps the wall with the largest gain in volume utilization, and repeats this for 8 orders of the bags (`n_iter = 8`). The online form runs the search over the three visible bags at every decision and places the first bag of the best wall after the exact arm check (12 checks per bag). The local search of the paper reloads earlier walls, which a robot that cannot unload does not do, so it is left out.

## PCT

Config [pct.toml](../configs/planners/pct.toml) (`K = 2`, `model = "assets/checkpoints/pct.pt"`), kind `pct`, code in [holdfast/planners/learned/pct/](../holdfast/planners/learned/pct/). References: Zhao, Yu and Xu 2022, and Zhao et al. 2025.

PCT describes the packing state as a packing configuration tree: internal nodes for the placed bags (with the curved side walls, the end wall and the ceiling as fixed structure nodes), leaf nodes for the candidate placements and one node for the current bag. A graph attention network scores the leaves. In HoldFast the leaves are the robot-feasible slots at corners of the empty maximal spaces in all six orientations (at most 150), so the robot access check is the feasibility mask. At test time the policy takes the most likely leaf, and a leaf that fails the exact arm check is masked and the policy chooses again (12 checks per bag). With three visible bags, PCT runs the Tree of Packing search of the extended paper over the orders of the visible bags, valued by the rewards of the placed bags plus the critic value of the map at the end. The network is adapted from the MIT-licensed PCT code (see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)).

## GOPT

Config [gopt.toml](../configs/planners/gopt.toml) (`K = 2`, `model = "assets/checkpoints/gopt.pt"`), kind `gopt`, code in [holdfast/planners/learned/gopt/](../holdfast/planners/learned/gopt/). Reference: Xiong et al. 2024.

GOPT scores pairs of item orientations and placements with a Packing Transformer. In HoldFast a bag has six orientation tokens, the placements are the same robot-feasible leaves as for PCT (at most 80), and each placement row is the slot box with the ceiling height. GOPT is a one-item method: with three visible bags it ranks the bags by the probability of their best leaf and tries them in that order. Failed exact checks mask the leaf as for PCT (12 checks per bag). The network is written from the paper, with attention blocks from MIT-licensed code (see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)).

## Hierarchical RL

Config [hierarchical_rl.toml](../configs/planners/hierarchical_rl.toml) (`K = 2`, `model = "assets/checkpoints/hierarchical_rl.pt"`), kind `hierarchical_rl`, code in [holdfast/planners/learned/hierarchical_rl/](../holdfast/planners/learned/hierarchical_rl/). Reference: Wang et al. 2026. No code was released with the paper, so the method is written from the paper.

A manager network chooses one of the visible bags and a worker network chooses a leaf for it. Both are dueling deep Q-networks with noisy linear layers on top of a Transformer encoder (three layers, model width 128) over the placed bags, the visible bags and the leaves. The leaves are the robot-feasible leaves of the PCT adapter (at most 100). A leaf that fails the exact arm check is masked and the worker chooses again (12 checks per bag). When all leaves of a bag fail, the manager chooses again without that bag.

## Offline order search

Config [offline_order_search.toml](../configs/planners/offline_order_search.toml), kind `offline`, code in [holdfast/planners/offline/search.py](../holdfast/planners/offline/search.py).

This planner sees the whole stream and may load the bags in any order. A beam search over the loading order keeps 8 states per step (`beam`). From a state, the next bag is any of the first 10 bags of the stream not yet placed (`window`), each with HALO's 2 best slots (`branch`), using HALO's candidates, hard limits and exact checks with 4 times its check budget (`check_mult`) and without its look-ahead. States are ranked by placed bags, then placed volume, then HALO's slot scores. The best final state is the plan, and the robot then executes it in its own order with the same executor and settle updates as every other planner. `[settings.halo]` holds the HALO settings it uses. The plan of each stream is computed once and kept in `<out>/plan_offline/`.

It is a reference for what the robot can load from a stream with HALO's slots and the same hard limits, not a method a ramp could run: it needs the whole stream in advance and free access to every bag, and a beam search over the order is not a proven bound.

## Training the learned planners

The trained weights of PCT, GOPT and hierarchical RL come with the assets (`assets/checkpoints/pct.pt`, `gopt.pt`, `hierarchical_rl.pt`, see [assets/README.md](../assets/README.md)). Each config stores the SHA-256 of its checkpoint as `model_sha256` for reference.

[scripts/train_policy.py](../scripts/train_policy.py) trains one of them with the settings of the paper and then selects its checkpoint:

```
python scripts/train_policy.py pct
python scripts/train_policy.py gopt --out outputs/train/gopt
python scripts/train_policy.py hierarchical_rl --minutes 30 --select-only
```

| Option | Default | Meaning |
|---|---|---|
| `planner` | | `pct`, `gopt` or `hierarchical_rl` |
| `--out` | `outputs/train/<planner>` | training folder |
| `--minutes` | 480 | total training time, also over resumed runs |
| `--workers` | paper setting | worker processes |
| `--device` | paper setting | `auto`, `cuda` or `cpu` (without CUDA the CPU is used) |
| `--select-only` | | skip the training, only select the checkpoint |
| `--no-select` | | train only |
| `--last` | 4 | snapshots scored in the selection |

Training runs on the A320 and 737-800 aft holds, on training streams with seeds 10000 and up, for 480 minutes by default. The reward of a placement is 10 times the bag volume over the section volume, as in PCT. A training episode is one stream and ends after 15 rejected bags in a row. A leaf refused by the exact arm check is masked and the policy chooses again from the same state. A snapshot is saved every 60 minutes, and the same command resumes from `<out>/ckpt_latest.pt` after a stop. After the training the last four snapshots are scored by their mean planned fill on development streams 100 to 104 of both holds, and the best is copied to `<out>/best.pt` (with `best.json` and `select.csv`). To use it, point `model` in a copy of the planner config to that file.

Paper settings of `train_policy.py`:

- PCT: ACKTR (K-FAC), 8 worker processes with 8 environments each (64 environments, as in the extended PCT paper), 5 rollout steps per update, discount 1, a GPU when one is available. The checkpoint is chosen with one visible bag.
- GOPT: PPO with the settings of the GOPT configuration (clip 0.3, GAE lambda 0.96, discount 1, Adam learning rate 7e-5, minibatches of 128), 8 worker processes with 6 environments each and 13 rollout steps on the CPU. The checkpoint is chosen with three visible bags.
- Hierarchical RL: the settings of the paper (16 parallel environments, n-step returns with n = 3 and discount 0.99, batches of 64, a replay buffer of 100,000 transitions, Adam learning rate 6.25e-5, target networks synchronized every 1,000 steps), a GPU when one is available. The checkpoint is chosen with three visible bags.

In the paper each planner trained for 8 hours (480 minutes), PCT and hierarchical RL on an NVIDIA GeForce RTX 4060 mobile GPU and GOPT on 8 CPU worker processes of a 24-core workstation. A retrained policy will differ from the shipped one, so the shipped checkpoints are the reference for the results of the paper.

## References

- Crainic, T. G., Perboli, G., Tadei, R. (2008). Extreme point-based heuristics for three-dimensional bin packing. INFORMS Journal on Computing, 20(3), 368-384.
- Durand, Y., Guering, B. (2016). Method for automated and orderly processing of luggage in an aircraft. U.S. Patent 9,452,835 B2.
- Gonçalves, J. F., Resende, M. G. C. (2013). A biased random key genetic algorithm for 2D and 3D bin packing problems. International Journal of Production Economics, 145(2), 500-510.
- Hossain, A. Capability-aware planning and benchmarking for robotic baggage loading in confined aircraft holds. Manuscript under review.
- Jiao, G., Huang, M., Song, Y., Li, H., Wang, X. (2024). Container loading problem based on robotic loader system: An optimization approach. Expert Systems with Applications, 236, 121222.
- Karabulut, K., İnceoğlu, M. M. (2004). A hybrid genetic algorithm for packing in 3D with deepest bottom left with fill method. Advances in Information Systems (ADVIS 2004), Lecture Notes in Computer Science 3261, 441-450.
- Lai, K. K., Chan, J. W. M. (1997). Developing a simulated annealing algorithm for the cutting stock problem. Computers and Industrial Engineering, 32(1), 115-127.
- Wang, F., Hauser, K. (2019). Stable bin packing of non-convex 3D objects with a robot manipulator. IEEE International Conference on Robotics and Automation (ICRA), 8698-8704.
- Wang et al. (2026). Robotic bin packing via hierarchical reinforcement learning. IEEE Transactions on Automation Science and Engineering, 23, 8634-8646.
- Weaver, D. W. (2023). Autonomous loading/unloading of cargo. U.S. Patent 11,572,238 B2.
- Xiong, H., Guo, C., Peng, J., Ding, K., Chen, W., Qiu, X., Bai, L., Xu, J. (2024). GOPT: Generalizable online 3D bin packing via transformer-based deep reinforcement learning. IEEE Robotics and Automation Letters, 9(11), 10335-10342.
- Zhao, H., Yu, Y., Xu, K. (2022). Learning efficient online 3D bin packing on packing configuration trees. International Conference on Learning Representations (ICLR).
- Zhao, H., Xu, J., Yu, K., Hu, R., Zhu, C., Du, B., Xu, K. (2025). Deliberate planning of 3D bin packing on packing configuration trees. arXiv:2504.04421.
