"""PCT evaluation on HoldFast streams, and checkpoint selection.

pack_pct runs a trained policy on one stream with the buffer protocol of
common.BufferStream. The policy takes the leaf with the highest probability,
as PCT does at test time (arXiv 2504.04421, Section 3.2). If the exact arm
check refuses it, the leaf is masked and the policy chooses again, up to the
budget of 12 arm checks per bag of heightmap.choose. A bag with no feasible
leaf is rejected.

With a look-ahead buffer (K > 0) the planner follows the Tree of Packing
(ToP) of the extended PCT paper (arXiv 2504.04421, Section 3.4). All K + 1 visible bags
are selectable (s = K + 1, no preview-only bags, p = 0). The search
enumerates the orders of the selectable bags. Along an order each bag goes to
the most likely leaf of the same pre-trained policy, on a copy of the map. The
value of an order is the sum of the rewards of the placed bags plus the state
value V of the map at its end, where the next bag is still unknown. The first
bag of the best order is placed for real and the search runs again at the
next decision. With at most 3 bags all 6 orders are enumerated, so the MCTS
of the paper, which only cuts the cost of large buffers, is not needed. A
cache keeps the orders by their prefix, as the paper keeps a cache of
visited item sequences.

Section 3.4 does not say which item stands in the current item node when V
values the unknown next item, or what an order does with a bag that has no
leaf. The choices made here: V is the mean critic value over three fixed reference bags
(the bags at the 25th, 50th and 75th volume percentile of 400 train bags
drawn with seed 999), each with its own leaves on the end map, and a
reference bag without any leaf counts as 0. A bag without a leaf inside an
order adds nothing and the order goes on. Rewards and V share the PCT reward
unit, 10 times the bag volume over the section volume.

select_checkpoint runs the last snapshots of a training folder on tuning
streams (seeds 100 and up) and copies the best one by mean fill to best.pt.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from holdfast.planners import heightmap as P
from holdfast.planners.common import BufferStream, check_hold, clone_map
from holdfast.robot.payload import gripper_name

REF_SEED = 999


def reference_bags():
    """Three fixed train bags that stand in for the unknown next bag."""
    from holdfast.bags import sample_bags

    bags = sample_bags(np.random.default_rng(REF_SEED), 400, "train")
    order = np.argsort([b.volume for b in bags], kind="stable")
    return [bags[order[int(round(q * (len(order) - 1)))]] for q in (0.25, 0.5, 0.75)]


def load_model(path, device="cpu"):
    """Load a PCT checkpoint on device and return the policy in evaluation mode (its tag names the snapshot)."""
    import torch

    from holdfast.planners.learned.pct.model import PCTPolicy

    if path is None:
        raise ValueError("PCT needs a checkpoint (--model)")
    ck = torch.load(path, map_location=device, weights_only=False)
    m = PCTPolicy(**ck["config"])
    m.load_state_dict(ck["model"])
    m.eval()
    m.tag = f"{Path(path).name} u{ck['state']['updates']} steps{ck['state']['steps']}"
    return m


def _argmax_leaf(model, env, bag, lv, sm=None, valid=None):
    import torch

    with torch.no_grad():
        logp, _, _ = model(torch.from_numpy(env.obs(bag, lv, valid, sm=sm)[None]), evaluate=True)
    return int(logp[0].argmax())


def _value(model, env, sm, refs, rng):
    """Mean critic value of a map over the reference bags (0 for a bag without leaves)."""
    import torch

    obs = []
    n = 0
    for b in refs:
        lv = env.leaves(b, rng, sm=sm)
        n += 1
        if lv:
            obs.append(env.obs(b, lv, sm=sm))
    if not obs:
        return 0.0
    with torch.no_grad():
        _, _, v = model(torch.from_numpy(np.stack(obs)), evaluate=True)
    return float(v.sum()) / n


def top_rank(model, env, buf, cand, leaves, first, refs, rng, stats):
    """Tree of Packing over the selectable bags cand (buffer indices). Returns
    [(order value, first bag)], best first, for the first bags in first."""
    vol = env.sm.volume
    memo = {(): (env.sm, 0.0)}

    def prefix(seq):
        if seq in memo:
            return memo[seq]
        base, r = prefix(seq[:-1])
        bi = seq[-1]
        bag = buf[bi]
        lv = leaves[bi] if len(seq) == 1 else env.leaves(bag, rng, sm=base)
        if not lv:
            memo[seq] = (base, r)
            return memo[seq]
        i = _argmax_leaf(model, env, bag, lv, sm=base)
        m2 = clone_map(base)
        m2.place(lv[i]["cand"], lv[i]["k"], bag, dict(face=("side", "top")[lv[i]["options"][0][0]]))
        stats["plan_places"] += 1
        memo[seq] = (m2, r + 10.0 * bag.volume / vol)
        return memo[seq]

    best = {}
    for seq in itertools.permutations(cand):
        if seq[0] not in first:
            continue
        m, r = prefix(seq)
        v = r + _value(model, env, m, refs, rng)
        stats["plan_orders"] += 1
        if v > best.get(seq[0], -math.inf):
            best[seq[0]] = v
    return sorted(((v, bi) for bi, v in best.items()), key=lambda t: -t[0])


def pack_pct(hold, bags, model, table=None, K=0, seed=0, env=None, refs=None):
    """Pack one stream with a PCT policy. Returns (SectionMap, rejected uids, info).

    K: extra visible bags. seed: seed of the leaf shuffle. env: a HoldPCT to
    reuse (built when None). refs: the reference bags of the look-ahead value
    (reference_bags() when None and K > 0)."""
    from holdfast.planners.learned.pct.env import HoldPCT

    hold = check_hold(hold)
    if env is None:
        cfg = getattr(model, "config", {})
        env = HoldPCT(hold, table=table, **{k: cfg[k] for k in ("internal", "leaves") if k in cfg})
    env.reset()
    rng = np.random.default_rng(seed)
    refs = refs if refs is not None else (reference_bags() if K > 0 else [])
    bs = BufferStream(bags, K)
    t0 = time.time()
    stats = dict(
        decisions=0,
        arm_checks=0,
        retries=0,
        plan_places=0,
        plan_orders=0,
        model_tag=getattr(model, "tag", ""),
        gripper=gripper_name(),
    )
    while bs:
        buf = bs.refill()
        stats["decisions"] += 1
        forced = bs.forced()
        order = list(range(len(buf)))
        leaves = {bi: env.leaves(buf[bi], rng) for bi in order}
        none = [bi for bi in order if not leaves[bi]]
        if forced is not None and forced in none:
            bs.reject([forced])
            continue
        if len(none) == len(order):
            bs.reject(order)
            continue
        cand = [bi for bi in order if leaves[bi]]
        first = [forced] if forced is not None else cand
        if len(cand) > 1:
            ranked = [bi for _, bi in top_rank(model, env, buf, tuple(cand), leaves, first, refs, rng, stats)]
        else:
            ranked = list(first)
        placed = None
        for bi in ranked:
            bag, lv = buf[bi], leaves[bi]
            valid = np.ones(len(lv), bool)
            env.arm.n_checks = 0
            while valid.any() and env.budget_left():
                i = _argmax_leaf(model, env, bag, lv, valid=valid)
                before = env.arm.n_checks
                rec = env.try_leaf(bag, lv[i])
                stats["arm_checks"] += env.arm.n_checks - before
                if rec is not None:
                    placed = bi
                    break
                valid[i] = False
                stats["retries"] += 1
            if placed is not None:
                break
        if placed is None:
            # the bags that could go first failed their exact checks: reject
            # them, and the bags without any leaf
            bs.reject(list(first) + [bi for bi in none if bi not in first])
            continue
        bs.placed(placed)
        # bags without any leaf are rejected now (the buffer rule), with the
        # indices shifted past the placed bag
        bs.reject([g - (1 if g > placed else 0) for g in none])
    info = dict(stats, time=time.time() - t0)
    return env.sm, bs.rejected, info


def select_checkpoint(folder, holds=("a320_aft", "b737_aft"), seeds=(100, 101, 102, 103, 104), K=0, last=4):
    """Score the last snapshots of a training folder by mean fill on tuning streams and copy the best to best.pt.

    Results are cached in select.csv and the choice is written to best.json.
    Returns (best snapshot name, mean fill by snapshot), or (None, {}) when
    no snapshot has a full set of scores."""
    from holdfast.robot.reach import ReachTable

    folder = Path(folder)
    seeds = [int(s) for s in seeds]
    out = folder / "select.csv"
    done = {}
    if out.exists():
        for r in csv.DictReader(open(out, encoding="utf-8")):
            done[(r["ckpt"], r["hold"], int(r["seed"]))] = float(r["fill"])
    snaps = sorted(folder.glob("ckpt_u*.pt"))[-last:]
    tables = {h: ReachTable(check_hold(h)) for h in holds}
    for snap in snaps:
        model = None
        for h in holds:
            for s in seeds:
                if (snap.name, h, s) in done:
                    continue
                model = model or load_model(snap)
                sm, rej, info = pack_pct(h, P.stream_for(h, s), model, tables[h], K=K, seed=s)
                new = not out.exists()
                with open(out, "a", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=["ckpt", "hold", "seed", "fill", "placed", "time"])
                    if new:
                        w.writeheader()
                    w.writerow(
                        dict(
                            ckpt=snap.name,
                            hold=h,
                            seed=s,
                            fill=sm.fill_rate(),
                            placed=len(sm.placed),
                            time=round(info["time"], 1),
                        )
                    )
                done[(snap.name, h, s)] = sm.fill_rate()
    score = {}
    for (ck, h, s), f in done.items():
        score.setdefault(ck, []).append(f)
    names = {s.name for s in snaps}
    full = {ck: float(np.mean(v)) for ck, v in score.items() if ck in names and len(v) == len(holds) * len(seeds)}
    if not full:
        return None, {}
    best = max(full, key=full.get)
    shutil.copy(folder / best, folder / "best.pt")
    (folder / "best.json").write_text(
        json.dumps(dict(best=best, mean_fill=full[best], all=full, holds=list(holds), seeds=list(seeds)), indent=1),
        encoding="utf-8",
    )
    return best, full


def plot_training(folder):
    """Episode fill and losses against training steps, from train_log.csv."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = Path(folder)
    rows = [r for r in csv.DictReader(open(folder / "train_log.csv", encoding="utf-8")) if r["ep_fill_mean"]]
    steps = np.array([float(r["steps"]) for r in rows])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(steps, [float(r["ep_fill_mean"]) for r in rows], lw=1.2)
    ax[0].set_xlabel("training steps")
    ax[0].set_ylabel("fill, mean of the last 20 episodes")
    ax[1].plot(steps, [float(r["value_loss"]) for r in rows], lw=1.0, label="value loss")
    ax[1].plot(steps, [float(r["entropy"]) for r in rows], lw=1.0, label="entropy")
    ax[1].set_xlabel("training steps")
    ax[1].legend(frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(folder / "training_curve.png", dpi=150)
    plt.close(fig)
    return folder / "training_curve.png"


def main(argv=None):
    """Command line: select the best PCT snapshot of a training folder, or draw its training curve (--plot)."""
    ap = argparse.ArgumentParser(description="PCT checkpoint selection on tuning streams.")
    ap.add_argument("folder")
    ap.add_argument("--seeds", default="100,101,102,103,104")
    ap.add_argument("--last", type=int, default=4, help="number of most recent snapshots to score")
    ap.add_argument("--plot", action="store_true", help="only draw training_curve.png")
    a = ap.parse_args(argv)
    if a.plot:
        print(plot_training(a.folder))
        return 0
    best, full = select_checkpoint(a.folder, seeds=[int(s) for s in a.seeds.split(",")], last=a.last)
    print(json.dumps(dict(best=best, scores=full), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
