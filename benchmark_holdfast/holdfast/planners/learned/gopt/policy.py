"""GOPT evaluation on HoldFast streams, checkpoint selection, and the runner
of the benchmark (planner kind "gopt").

pack_gopt runs a trained policy on one stream with the buffer protocol of
common.BufferStream (K + 1 visible bags). GOPT is a one-item method. With
several visible bags, the bags are ranked by the probability of their best
leaf (the confidence of the policy) and tried in that order. For a bag the
policy takes the leaf with the highest probability (greedy, as GOPT at test
time). If the exact arm check refuses it, the leaf is masked and the policy
chooses again, up to the budget of 12 arm checks per bag. A bag with no
feasible leaf is rejected.

select_checkpoint scores the last snapshots on tuning streams 100 to 104
(both holds, mean fill, as for PCT) and copies the best to best.pt.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from holdfast.planners import heightmap as P
from holdfast.planners.common import BufferStream, check_hold

_MODELS: dict = {}


def load_model(path, device="cpu"):
    """Load a GOPT checkpoint on device and return the policy in evaluation mode (its tag names the snapshot)."""
    import torch

    from holdfast.planners.learned.gopt.model import GOPTPolicy

    ck = torch.load(path, map_location=device, weights_only=False)
    m = GOPTPolicy(**ck["config"])
    m.load_state_dict(ck["model"])
    m.eval()
    m.tag = f"{Path(path).name} u{ck['state']['updates']} steps{ck['state']['steps']}"
    return m


def _probs(model, env, bag, lv, valid=None):
    import torch

    with torch.no_grad():
        logits, _ = model(torch.from_numpy(env.obs(bag, lv, valid)[None]))
        return torch.softmax(logits[0], -1).numpy()


def pack_gopt(hold, bags, model, table=None, K=0, seed=0, env=None):
    """Pack one stream with a GOPT policy (see the module docstring). Returns (SectionMap, rejected uids, info).

    K: extra visible bags. seed is accepted for the common interface and not
    used (the policy is greedy). env: a HoldGOPT to reuse (built when None)."""
    from holdfast.planners.learned.gopt.env import HoldGOPT

    hold = check_hold(hold)
    env = env or HoldGOPT(hold, table=table)
    env.reset()
    bs = BufferStream(bags, K)
    t0 = time.time()
    stats = dict(decisions=0, arm_checks=0, retries=0, model_tag=getattr(model, "tag", ""))
    while bs:
        buf = bs.refill()
        stats["decisions"] += 1
        forced = bs.forced()
        order = list(range(len(buf)))
        leaves = {bi: env.leaves(buf[bi]) for bi in order}
        none = [bi for bi in order if not leaves[bi]]
        if forced is not None and forced in none:
            bs.reject([forced])
            continue
        if len(none) == len(order):
            bs.reject(order)
            continue
        first = [forced] if forced is not None else [bi for bi in order if leaves[bi]]
        conf = {bi: float(_probs(model, env, buf[bi], leaves[bi]).max()) for bi in first}
        ranked = sorted(first, key=lambda bi: (-conf[bi], bi))
        placed = None
        for bi in ranked:
            bag, lv = buf[bi], leaves[bi]
            valid = np.ones(len(lv), bool)
            env.arm.n_checks = 0
            while valid.any() and env.budget_left():
                p = _probs(model, env, bag, lv, valid)
                i = int(np.argmax(p[: len(lv)]))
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
            bs.reject(list(first) + [bi for bi in none if bi not in first])
            continue
        bs.placed(placed)
        bs.reject([g - (1 if g > placed else 0) for g in none])
    return env.sm, bs.rejected, dict(stats, time=time.time() - t0)


class GOPTRunner:
    """GOPT with the callbacks of the runner (pack(bags, tracker, on_place, on_settled))."""

    def __init__(self, hold, cfg, table, seed):
        """cfg: the planner settings (K and model, the checkpoint path). table: the reach table. seed: random seed."""
        from holdfast.planners.learned.gopt.env import HoldGOPT
        from holdfast.planners.learned.pct.runner import model_path

        key = str(model_path(cfg["model"]).resolve())
        if key not in _MODELS:
            _MODELS[key] = load_model(key)
        self.model = _MODELS[key]
        self.hold, self.table, self.seed = hold, table, int(seed)
        self.K = int(cfg.get("K", 2))
        self.env = HoldGOPT(hold, table=table)
        self.dec_times = []

    def pack(self, bags, tracker=None, on_place=None, settle_bags=None, on_settled=None):
        """Pack one stream with GOPT and the callbacks of the runner. Returns (section map, rejected uids, info).

        settle_bags is accepted for the common interface and not used."""
        from holdfast.planners.learned.pct.runner import wrap_try_leaf

        with wrap_try_leaf(self, self.env, tracker, on_place, on_settled):
            return pack_gopt(self.hold, bags, self.model, table=self.table, K=self.K, seed=self.seed, env=self.env)


def select_checkpoint(folder, holds=("a320_aft", "b737_aft"), seeds=(100, 101, 102, 103, 104), K=2, last=4):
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
                sm, rej, info = pack_gopt(h, P.stream_for(h, s), model, tables[h], K=K, seed=s)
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
        json.dumps(
            dict(best=best, mean_fill=full[best], all=full, holds=list(holds), seeds=list(seeds), K=K), indent=1
        ),
        encoding="utf-8",
    )
    return best, full


def main(argv=None):
    """Command line: select the best GOPT snapshot of a training folder."""
    ap = argparse.ArgumentParser(description="GOPT checkpoint selection on tuning streams.")
    ap.add_argument("folder")
    ap.add_argument("--last", type=int, default=4)
    a = ap.parse_args(argv)
    best, full = select_checkpoint(a.folder, last=a.last)
    print(json.dumps(dict(best=best, scores=full), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
