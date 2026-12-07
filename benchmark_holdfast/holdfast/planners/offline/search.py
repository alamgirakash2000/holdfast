"""Offline order search, a reference planner.

The planner sees the whole stream and may load the bags in any order. Beam
search over the order:

- a state is a planned layout (HALO's map with lean poses) and the set of
  placed bags,
- from a state, the next bag is any of the first WINDOW not yet placed bags
  of the stream (in arrival order), each with HALO's best BRANCH slots
  (HALO's candidates, hard limits and exact checks, with CHECK_MULT times
  HALO's check budget),
- states are ranked by placed bags, then placed volume, then the sum of
  HALO's slot scores, and BEAM states are kept per step,
- a state ends when no bag of its window has a slot. The best final state
  is the plan.

The plan is then executed in its own order with the same executor and
settle updates as every other planner (Replay, kind "offline" in
holdfast.planners.registry). It is a reference for what the robot can load
from the stream with HALO's slots and the same hard limits (beam search over
the order is not a proven bound), not a method a ramp could run (it needs
the whole stream in advance and free access to every bag).
"""

from __future__ import annotations

import json
import time
from dataclasses import replace

import numpy as np

from holdfast.sim import settled as ST

BEAM = 8  # states kept per step
WINDOW = 10  # first not yet placed bags of the stream that may go next
BRANCH = 2  # best HALO slots per bag and state
CHECK_MULT = 4  # factor on HALO's exact check budget


def halo(hold, table, cfg, check_mult=CHECK_MULT):
    """HALO's planner with check_mult times its exact check budget and no beam look-ahead.

    cfg is a HaloConfig or a dict of its settings."""
    from holdfast.planners.halo.planner import Halo, HaloConfig

    m = HaloConfig(**cfg) if isinstance(cfg, dict) else cfg
    m = replace(
        m,
        budget=m.budget * check_mult,
        budget_l1=m.budget_l1 * check_mult,
        budget_top=(m.budget_top or m.budget_l1) * check_mult,
        lam_la=0.0,
    )
    return Halo(hold, m, table=table)


def _key(s, ids):
    return (frozenset(ids), hash(np.round(s.H, 3).tobytes()))


def plan(hold, bags, table, cfg, beam=BEAM, window=WINDOW, branch=BRANCH, log=None, check_mult=CHECK_MULT):
    """Beam search over the loading order of a whole stream (see the module docstring).

    bags: the stream (BagSpec list in arrival order). table: the reach table
    of the hold. cfg: HALO's settings. beam, window, branch: see BEAM, WINDOW
    and BRANCH. log: optional function that takes a progress line.
    check_mult: factor on HALO's exact check budget. Returns (records of the
    best plan in its order, info)."""
    from holdfast.planners.core.search import clone_map, place_action

    pl = halo(hold, table, cfg, check_mult)
    t0 = time.time()
    states = [(0, 0.0, 0.0, pl.sm, (), [])]  # placed, volume, q sum, map, ids, records
    final = []
    n_calls = 0
    step = 0
    while states:
        step += 1
        nxt = []
        for n, vol, qs, s, ids, recs in states:
            done = set(ids)
            win = [b for b in bags if int(b.uid) not in done][:window]
            grown = False
            for bi, bag in enumerate(win):
                n_calls += 1
                acts = pl.actions(s, s.candidates(bag.dims, "robot"), bag, bi, branch, exact=True)
                for a in acts:
                    s2 = clone_map(s)
                    rec = place_action(s2, a.cands, a, bag)
                    nxt.append(
                        (n + 1, vol + float(bag.volume), qs + float(a.q), s2, ids + (int(bag.uid),), recs + [rec])
                    )
                    grown = True
            if not grown:
                final.append((n, vol, qs, s, ids, recs))
        nxt.sort(key=lambda t: (-t[0], -t[1], -t[2]))
        seen, states = set(), []
        for t in nxt:
            k = _key(t[3], t[4])
            if k in seen:
                continue
            seen.add(k)
            states.append(t)
            if len(states) >= beam:
                break
        if log is not None and states:
            log(f"step {step}: best {states[0][0]} placed, {n_calls} slot searches, {time.time() - t0:.0f} s")
    best = max(final, key=lambda t: (t[0], t[1], t[2]))
    info = dict(
        n_placed=best[0],
        volume=best[1],
        steps=step,
        slot_searches=n_calls,
        t_plan=time.time() - t0,
        beam=beam,
        window=window,
        branch=branch,
        check_mult=check_mult,
    )
    return best[5], info


def to_json(recs):
    """Return the plan records with numpy values turned into plain Python values, ready for JSON."""

    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        raise TypeError(type(o))

    return json.loads(json.dumps(recs, default=conv))


class Replay:
    """Executes a fixed plan in its order (planner kind "offline" of holdfast.planners.registry)."""

    def __init__(self, hold, cfg, table):
        """cfg: plan (list of placement records) and halo (HALO's settings, for its map type)."""
        from holdfast.planners.halo.planner import Halo, HaloConfig

        self.sm = Halo(hold, HaloConfig(**cfg["halo"]), table=table).sm
        self.plan = [dict(r) for r in cfg["plan"]]
        self.dec_times = []
        self.failed = []

    def pack(self, bags, settle_bags=None, tracker=None, on_place=None, on_settled=None):
        """Place the planned records in order, with the callbacks of the runner.

        A record whose bag the robot did not put in place (on_place returns
        False) is taken out of the map again. Returns (section map, [], info).
        bags, settle_bags and tracker are accepted for the common interface
        and not used."""
        for rec in self.plan:
            self.sm.placed.append(rec)
            ST.rebuild(self.sm)
            self.dec_times.append(0.0)
            if on_place is not None and not on_place(self, rec):
                self.sm.placed.remove(rec)
                ST.rebuild(self.sm)
                self.failed.append(int(rec["id"]))
            if on_settled is not None:
                on_settled(self.sm)
        return self.sm, [], dict(failed=len(self.failed))
