"""Plain heightmap planner loops that the tests compare the planners of the package with.

pack_stream places each bag in arrival order at the slot that one heuristic
of holdfast.planners.heightmap picks, pack_buffer adds the look-ahead buffer
protocol of holdfast.planners.common.BufferStream to the far-to-near order,
and pack_lean adds the lean-to-wall poses of holdfast.planners.core.placements.
They follow the loops of the paper runs line by line.
"""

from __future__ import annotations

from holdfast.planners import heightmap as P
from holdfast.planners.common import BufferStream


def pack_stream(bags, hold, mode, heuristic, reach=None, arm_check=True, max_checks=12):
    """Pack one bag stream with one heuristic and one access mode.

    Returns the SectionMap, the rejected bag ids and the index of the first rejected bag."""
    if mode == "robot" and reach is None:
        raise ValueError("robot access needs a reach table")
    sm = P.SectionMap(hold, reach=reach if mode == "robot" else None)
    if mode == "robot" and arm_check:
        sm.arm = P.ArmChecker(sm.hold.name, reach, max_checks=max_checks)
    rejected, first = [], None
    for n, bag in enumerate(bags):
        cands = sm.candidates(bag.dims, mode)
        pick = P.choose(heuristic, cands, sm, mode, bag.mass, vacuum=P.plan_vacuum(bag))
        if pick is None:
            rejected.append(int(bag.uid))
            if first is None:
                first = n
            continue
        ci, k, info = pick
        sm.place(cands[ci], k, bag, info)
    return sm, rejected, first


def pack_buffer(hold, bags, K, table, max_checks=12):
    """Far-to-near with K + 1 visible bags: each visible bag gets its own
    far-to-near slot, and the bag whose slot scores best goes (the oldest on
    a tie). A bag that has waited for 2 (K + 1) placements must go next if it
    can, and a bag without a slot is rejected.

    Returns the SectionMap and the rejected bag ids."""
    sm = P.SectionMap(hold, reach=table)
    sm.arm = P.ArmChecker(hold, table, max_checks=max_checks)
    bs = BufferStream(bags, K)
    while bs:
        buf = bs.refill()
        forced = bs.forced()
        order = [forced] if forced is not None else list(range(len(buf)))
        picks = {}
        for bi in order:
            cands = sm.candidates(buf[bi].dims, "robot")
            pk = P.choose("FAR2NEAR", cands, sm, "robot", buf[bi].mass, vacuum=P.plan_vacuum(buf[bi]))
            if pk is not None:
                ci, k, info = pk
                picks[bi] = (float(P.scores("FAR2NEAR", cands[ci], sm)[k]), cands, ci, k, info)
        if not picks:
            bs.reject(order)
            continue
        bi = min(picks, key=lambda b: (picks[b][0], b))
        _, cands, ci, k, info = picks[bi]
        sm.place(cands[ci], k, buf[bi], info)
        gone = [b for b in order if b not in picks]
        bs.placed(bi)
        bs.reject([g - (1 if g > bi else 0) for g in gone])
    return sm, bs.rejected


def pack_lean(bags, hold, max_bags=None):
    """Pack one stream with side access, axis-aligned slots and every resting
    lean-to-wall pose, in far-to-near order, without robot checks.

    Returns the LeanSectionMap and the rejected bag ids."""
    import numpy as np

    from holdfast.planners.core import placements as LP

    sm = LP.LeanSectionMap(hold)
    rejected = []
    for bag in bags:
        if max_bags is not None and len(sm.placed) >= max_bags:
            break
        cands = sm.candidates(bag.dims, "side")
        lcs = sm.lean_candidates(bag.dims, "all")
        scores = [P.scores("FAR2NEAR", c, sm) for c in cands] + [LP.lean_scores("FAR2NEAR", lcs, sm)]
        owner = np.concatenate([np.full(len(s), ci) for ci, s in enumerate(scores[:-1])] + [np.full(len(lcs), -1)])
        entry = np.concatenate([np.arange(len(s)) for s in scores])
        allscores = np.concatenate(scores)
        if allscores.size == 0:
            rejected.append(int(bag.uid))
            continue
        best = int(np.argsort(allscores, kind="stable")[0])
        if owner[best] < 0:
            sm.place_lean(sm.refine(lcs[int(entry[best])]), bag, None)
        else:
            sm.place(cands[int(owner[best])], int(entry[best]), bag, None)
    return sm, rejected
