"""Planner interface of the benchmark.

The runner (holdfast.runner) builds a planner for one load and calls

    sm, rejected, info = planner.pack(bags, tracker=None, on_place=None, on_settled=None)

pack runs the online stream protocol (common.BufferStream): the robot sees the
bag on the belt end and the next K bags, may place any visible bag, and must
place or reject a bag at the latest after 2 (K + 1) decisions. Every chosen
placement goes through the exact arm check before it counts. on_place(planner,
record) executes the placement with the robot and returns False when the bag
did not end in place, and on_settled(sm) writes the settled bag poses back
into the map. The planner keeps the list dec_times of its decision times in
seconds.

CandidatePlanner implements all of this. A new planner only orders the
candidate placements: it subclasses CandidatePlanner and implements order().
The candidates are the leaves of the PCT adapter
(holdfast.planners.learned.pct.env): every slot of the 5 cm heightmap of the
curved section where a bag in one of its six orientations rests at a corner
of the free space and passes the reach table of the robot (base stand, final
pose, pre-push pose, carry height and pick from the belt end). The base class
then tries the candidates in the given order with the exact arm check, 12
checks per bag, as TSAW and the learned reference planners do (HALO and the
rule-based heuristics use 48, or 96 for a bag that needs a top grip). See
examples/custom_planner.py.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from holdfast.planners.common import BufferStream, check_hold


@dataclass
class Candidate:
    """One candidate placement of one visible bag.

    box: (x1, y1, z1, x2, y2, z2) of the bag in meters. x runs from the door
    (0) to the end wall, y from the -y edge of the section at the ceiling,
    z up from the floor.
    size: the bag size in this orientation (along x, y, z).
    faces: the grip faces the reach table allows ("side", "top").
    carry: the height of the bag bottom in meters while it is carried in.
    leaf: the raw leaf of the candidate environment (used by the base class).
    """

    box: tuple
    size: tuple
    faces: tuple
    carry: float
    leaf: dict


class CandidatePlanner:
    """Base class of a planner that orders candidate placements.

    settings: the [settings] table of the planner config (K, the number of
    extra visible bags, defaults to 2, and any setting of the subclass).
    """

    K_DEFAULT = 2
    ARM_BUDGET = 12  # exact arm checks per bag

    def __init__(self, hold, settings, table, seed):
        """Set up the planner for one load.

        hold: hold name or HoldSpec. settings: the [settings] table of the
        planner config. table: the reach table of the hold. seed: random seed
        of the load (self.rng is seeded with it)."""
        from holdfast.planners.learned.pct.env import HoldPCT

        self.hold = check_hold(hold)
        self.settings = dict(settings or {})
        self.K = int(self.settings.get("K", self.K_DEFAULT))
        self.table, self.seed = table, int(seed)
        self.env = HoldPCT(self.hold, table=table, arm_budget=self.ARM_BUDGET)
        self.rng = np.random.default_rng(self.seed)
        self.dec_times = []
        self.stats = dict(decisions=0, arm_checks=0, retries=0)

    # ------------------------------------------------------------------ to implement
    def order(self, sm, buffer, candidates):
        """Return (bag index, candidate index) pairs, best first.

        sm: the section map of the hold (heightmap sm.H, placed bags
        sm.placed, fill sm.fill_rate()). buffer: the visible bags (BagSpec,
        with dims, mass, volume, kind, material). candidates: for each visible
        bag, its list of Candidate objects (empty when the bag has no slot).
        Pairs left out are not tried. When the protocol forces a bag, only its
        pairs are tried."""
        raise NotImplementedError

    # ------------------------------------------------------------------ protocol
    def candidates(self, bag, sm=None):
        """List the Candidate placements of one bag on the current map (or on sm)."""
        out = []
        for lf in self.env.leaves(bag, None, sm=sm):
            box = tuple(float(v) for v in self.env.leaf_box(lf, sm))
            faces = tuple(("side", "top")[o[0]] for o in lf["options"])
            out.append(
                Candidate(
                    box=box,
                    size=tuple(float(v) for v in lf["cand"]["o"]),
                    faces=tuple(dict.fromkeys(faces)),
                    carry=float(lf["carry"]),
                    leaf=lf,
                )
            )
        return out

    def pack(self, bags, tracker=None, on_place=None, settle_bags=None, on_settled=None):
        """Run the stream protocol on bags and return (section map, rejected bag ids, info).

        tracker, on_place and on_settled are the callbacks of the runner (see
        the module docstring). settle_bags is accepted for the common
        interface and not used here."""
        from holdfast.planners.learned.pct.runner import wrap_try_leaf

        with wrap_try_leaf(self, self.env, tracker, on_place, on_settled):
            return self._pack(bags)

    def _pack(self, bags):
        env = self.env
        env.reset()
        bs = BufferStream(bags, self.K)
        t0 = time.time()
        while bs:
            buf = bs.refill()
            self.stats["decisions"] += 1
            forced = bs.forced()
            idx = list(range(len(buf)))
            cands = [self.candidates(buf[bi]) for bi in idx]
            none = [bi for bi in idx if not cands[bi]]
            if forced is not None and forced in none:
                bs.reject([forced])
                continue
            if len(none) == len(idx):
                bs.reject(idx)
                continue
            first = [forced] if forced is not None else [bi for bi in idx if cands[bi]]
            pairs = [(int(b), int(c)) for b, c in self.order(env.sm, buf, cands) if b in first]
            placed, tried = None, {}
            for bi, ci in pairs:
                if not (0 <= ci < len(cands[bi])):
                    raise IndexError(f"order() returned candidate {ci} of bag {bi}, which has {len(cands[bi])}")
                if tried.get(bi, 0) == 0:
                    env.arm.n_checks = 0
                if not env.budget_left():
                    continue
                before = env.arm.n_checks
                tried[bi] = tried.get(bi, 0) + 1
                rec = env.try_leaf(buf[bi], cands[bi][ci].leaf)
                self.stats["arm_checks"] += env.arm.n_checks - before
                if rec is None:
                    self.stats["retries"] += 1
                    continue
                placed = bi
                break
            if placed is None:
                bs.reject(list(first) + [bi for bi in none if bi not in first])
                continue
            bs.placed(placed)
            bs.reject([g - (1 if g > placed else 0) for g in none])
        return env.sm, bs.rejected, dict(self.stats, time=time.time() - t0)
