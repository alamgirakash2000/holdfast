"""HALO, the online placement planner of the paper.

At each step HALO sees the bag on the belt end and the next K bags (K = 2,
three visible bags) and returns one placement or turns a bag away. It builds
on the placement search with exact arm checks of holdfast.planners.core.search:

1. Candidates: the slots and grips of the heightmap (holdfast.planners.heightmap),
   plus the floor corner lean-to-wall pose (holdfast.planners.core.placements).
2. Hard limits: candidates go through the reach table and the carry headroom
   rule, heavy side grips are cut, and the exact arm check runs on the best
   candidates in order (a budget of exact checks per bag).
3. Score: q = -S / 1e6 plus the mass term, where S is the far-to-near score
   (1e6 per 5 cm depth cell). Bags over the side grip limit of the payload
   chart take top grips, and the mass term sends light bags high and heavy
   bags low (holdfast.planners.halo.mass). The exact checks spread over slot
   rows and levels.
4. Look-ahead: a short beam over the order of the visible bags. The first
   placement of every visible bag passes the exact arm check. From the best
   few, the beam places the other visible bags on the heightmap (reach table
   only) and adds lam_la times what each of them loses against its own best
   slot now, or a penalty for a bag left without a slot. If no slot of a bag
   passes the exact check in HALO's order, the bag gets the far-to-near
   choice under the same hard limits.

The heuristic reference planners use the same class with these parts off
and their own slot order (HaloConfig.heuristic).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np

from holdfast.planners import heightmap as P
from holdfast.planners.common import check_hold
from holdfast.planners.core import placements as LP
from holdfast.planners.core import search as S
from holdfast.planners.core.checks import OracleArmChecker
from holdfast.planners.halo import mass as MS
from holdfast.sim import executor as EX

LEAN_MODES = ("off", "floor")
NO_LEAN_KINDS = ("golf",)  # bags that never get a lean pose (see Halo._lean_items)


@dataclass
class HaloConfig:
    """Settings of HALO. The heuristic reference planners use the same class
    with the HALO parts switched off and their own slot order (heuristic)."""

    name: str = "halo"
    K: int = 2  # extra visible bags (the planner sees K + 1 bags)
    L1: bool = True  # headroom rule, heavy side grip cut, true CoM, exact pick check
    settle: bool = True  # short physics settle of every chosen placement
    lean: str = "floor"  # lean-to-wall poses: off, or floor (the floor corner pose only)
    lam_la: float = 0.0  # weight of the beam look-ahead, 0 = no beam
    beam: int = 3  # states kept per beam level
    branch: int = 2  # slots tried per bag and state
    depth: int = 2  # look-ahead placements after the first one
    lost: float = 10.0  # depth cells per 0.1 m3 for a visible bag left without a slot
    window: int = 16  # table-feasible candidates re-ranked together
    budget: int = 12  # exact arm checks per bag without L1
    budget_l1: int = 48  # exact arm checks per bag with L1
    fallback: bool = True  # the far-to-near choice when no slot passes in HALO's order
    # mass-aware placement (holdfast.planners.halo.mass)
    mass_grip: bool = False  # bags over the side grip limit take top grips only, light bags try side grips first
    lam_hi: float = 0.0  # light bags pay for low slots and heavy bags for high slots, in depth cells
    z_ref: float = 0.5  # height [m] over which the mass term goes from 0 to its full value
    spread: int = 0  # most exact checks per slot row and level before the next one, 0 = no limit
    headroom: bool = False  # the carry headroom rule of the executor also without L1 (heuristic planners)
    # check budget
    pick_cache: bool = False  # keep the lift check at the belt end per bag, grip and stand offset
    budget_top: int = 0  # exact checks for a bag that needs a top grip, 0 = budget_l1 or budget
    # lean poses
    lean_check: bool = False  # the lean check follows the lean cycle of the executor
    lean_rule: bool = False  # lean poses only for bags that stay leaned (placements.lean_bag_ok)
    # slot order: FAR2NEAR (HALO's), DBL, EP, EMS, HM (heightmap.scores) or RAMP (heuristics.ramp)
    heuristic: str = "FAR2NEAR"

    def to_dict(self):
        """Return the settings as a dict."""
        return asdict(self)

    def oracle_config(self) -> S.OracleConfig:
        """Return the settings of the underlying placement search (OracleConfig)."""
        return S.OracleConfig(
            name=self.name,
            L1=self.L1,
            K=self.K,
            settle=self.settle,
            beam=self.beam,
            budget=self.budget,
            budget_l1=self.budget_l1,
            weights=S.Weights(lam_la=self.lam_la, lost=self.lost, window=self.window),
        )


def exec_headroom(zb, h, carry, C):
    """The carry headroom rule of the executor (holdfast.sim.executor.headroom_ok) for one candidate.

    The carried bag top stays 3 cm under the ceiling. zb is the bag bottom
    in the slot, h the bag height, carry the bag bottom during the carry and
    C the ceiling height, all in meters."""
    return EX.headroom_ok(dict(zb=float(zb), size=(0.0, 0.0, float(h)), carry_bottom=float(carry)), C)


# ---------------------------------------------------------------------- map and checker
class HaloMap(LP.LeanSectionMap):
    """LeanSectionMap that also places lean candidates given in the planner's
    candidate format (a dict with the key "lean")."""

    def place(self, cand, k, bag, extra=None):
        """Place bag at entry k of candidate cand and return its record. A lean candidate is refined and leaned."""
        if "lean" in cand:
            return self.place_lean(self.refine(cand["lean"]), bag, extra)
        return super().place(cand, k, bag, extra)


class HaloArmChecker(OracleArmChecker, LP.LeanArmChecker):
    """The exact arm check of the placement search (OracleArmChecker) with the rolled side grip of lean poses."""

    def _lean_lift_ok(self, by, tcp_c, mat0, mass, com, q_seed, size, com_half, key, vacuum=None):
        """With the L1 extras the lift of a lean bag from the belt end is the
        lift of a plain side grip of the same oriented size: the bag lies flat
        on the belt and rolls only during the carry. So it uses the same check
        and the same lift cache."""
        if not self.extras:
            return True
        ok = self.pick_ok("side", by, tcp_c, mat0, mass, com, q_seed, size, com_half=com_half, vacuum=vacuum)
        if ok and key is not None:
            self.pick_cache[key] = True
        return ok


# ---------------------------------------------------------------------- planner
class Halo(S.Oracle):
    """HALO (see the module docstring), built on the placement search with exact arm checks (core.search.Oracle)."""

    def __init__(self, hold, cfg: HaloConfig, table=None, bags_by_id=None):
        """Set up HALO for one hold.

        cfg: HaloConfig. table: the reach table of the hold (built when None).
        bags_by_id: BagSpec by bag id, for the settle check."""
        hold = check_hold(hold)
        if cfg.lean not in LEAN_MODES:
            raise ValueError(f"lean must be one of {LEAN_MODES}")
        self.mcfg = cfg
        super().__init__(hold, cfg.oracle_config(), table=table, bags_by_id=bags_by_id)
        self.lean_on = cfg.lean != "off"
        if self.lean_on:
            self.sm = HaloMap(self.hold, reach=self.table, occupancy=False)
            self.chk = HaloArmChecker(self.hold, self.table, max_checks=cfg.budget, extras=cfg.L1)
            self.chk.lean_cycle = cfg.lean_check
            self.sm.arm = self.chk
        self.stats.update(fallback=0, lean_cands=0, side_dropped=0, spread_skip=0)
        self.mass_on = cfg.mass_grip or cfg.lam_hi > 0
        if cfg.pick_cache:
            self.chk.pick_cache = {}
        self.stats.update(top_budget=0, lean_rule_cut=0)

    def pack(self, bags, *args, **kw):
        """Pack one stream as Oracle.pack does, and add the count of lift checks taken from the cache (pick_cached)."""
        sm, rej, info = super().pack(bags, *args, **kw)
        info["pick_cached"] = self.chk.n_pick_cached
        return sm, rej, info

    # -------------------------------------------------------------- mass-aware placement
    def _heavy(self, bag):
        """True when no side grip of any orientation may hold the bag by the
        payload chart (mass.bag_side_limit), so it needs a top grip."""
        return MS.needs_top(bag)

    def _mass_term(self, heavy, zb):
        """Mass term of the score, in depth cells: a light bag pays up to
        lam_hi for a low slot (full at the floor, none from z_ref up), and a
        heavy bag pays up to lam_hi for a high slot (none at the floor, full
        from z_ref up). So low space goes to the bags that need a top grip."""
        m = self.mcfg
        u = min(max(float(zb) / m.z_ref, 0.0), 1.0)
        return -m.lam_hi * (u if heavy else (1.0 - u))

    def _grip_rule(self, heavy, opts):
        """Grip options under the payload chart rule: a heavy bag keeps only
        top grips, and a light bag tries its side grips first."""
        if heavy:
            keep = [o for o in opts if o[0] == 1]
            self.stats["side_dropped"] += len(opts) - len(keep)
            return keep
        return [o for o in opts if o[0] == 0] + [o for o in opts if o[0] != 0]

    # -------------------------------------------------------------- candidates
    def _lean_items(self, sm, bag):
        """Lean poses of one bag in the planner's candidate format. A golf
        bag gets none: the rolled side grip would hold it by the round end of
        its tube, and in executed runs it slid off the plate. With lean_rule
        a pose must also pass placements.lean_bag_ok (rigid bags only, no
        cartons, and the CoM outboard of the edge that carries the bag)."""
        out = []
        if bag.kind in NO_LEAN_KINDS:
            return out
        for lc in sm.lean_candidates(bag.dims, "floor"):
            if self.mcfg.lean_rule and not LP.lean_bag_ok(bag, lc):
                self.stats["lean_rule_cut"] += 1
                continue
            i0, i1, js, tops, lows = sm.cells_of(lc)
            if not len(js):
                continue
            out.append(
                dict(
                    lean=lc,
                    I=np.array([i0]),
                    J=np.array([int(js.min())]),
                    zb=np.array([lc.z_low]),
                    a=max(1, i1 - i0),
                    b=int(js.max() - js.min() + 1),
                    h=lc.z_top - lc.z_low,
                    o=tuple(float(v) for v in lc.size),
                    perm=tuple(lc.perm),
                    front=np.zeros(1),
                    wsum=np.zeros(1),
                    supp=np.ones(1),
                )
            )
        self.stats["lean_cands"] += len(out)
        return out

    def _f2n(self, sm, c):
        if "lean" in c:
            return LP.lean_scores("FAR2NEAR", [c["lean"]], sm)
        h = self.mcfg.heuristic
        if h == "FAR2NEAR":
            return P.scores("FAR2NEAR", c, sm)
        if h == "RAMP":
            from holdfast.planners.heuristics.ramp import ramp_scores

            return ramp_scores(c, sm, self._bag_now)
        return P.scores(h, c, sm)

    # -------------------------------------------------------------- actions
    def actions(self, sm, cands, bag, bi, n_want, exact=True, banned=(), f0=None, plain=False):
        """Up to n_want feasible actions for one bag, best first (see the module docstring).

        exact=False skips the exact arm check (reach table only). banned holds
        slot keys that may not be used again. plain=True is the far-to-near
        order under the same hard rules and without lean poses."""
        cfg, m = self.cfg, self.mcfg
        cands = list(cands or [])
        if cands and self.bad.any():
            cands = self._drop_bad(sm, cands)
        n_axis = len(cands)
        if self.lean_on and not plain:
            cands = cands + self._lean_items(sm, bag)
        if not cands:
            return []
        use_mass = self.mass_on and not plain
        heavy = self._heavy(bag) if use_mass else False
        rerank = use_mass and m.lam_hi > 0
        hroom = cfg.L1 or m.headroom
        spread = m.spread if not plain else 0
        tried = {}
        allc, alle = S.flat(cands)
        self.chk.n_checks = 0
        self.chk.max_checks = cfg.budget_l1 if cfg.L1 else cfg.budget
        if m.budget_top > 0 and MS.needs_top(bag):
            # a bag that needs a top grip has few valid slots, so it gets more checks
            self.chk.max_checks = max(self.chk.max_checks, m.budget_top)
            self.stats["top_budget"] += int(exact and not plain)
        self._bag_now = bag
        Ssc = np.concatenate([self._f2n(sm, c) for c in cands])
        order = np.argsort(Ssc, kind="stable")
        W = m.window if rerank else P.BATCH
        # The mass term is worth at most lam_hi depth cells, so it can only
        # reorder slots within lam_hi cells of the deepest feasible one. All of
        # these slots are re-ranked together (at most 256), not in windows of 16.
        band = (m.lam_hi + 1.0) * S.F2N_SCALE if (use_mass and m.lam_hi > 0) else None
        if band is not None:
            W = 256
        out, pending = [], []
        n_feas = 0

        def flush():
            items = pending[:]
            pending.clear()
            scored = []
            for rank, fi, ci, k, options, carry in items:
                q = -Ssc[fi] / S.F2N_SCALE
                if m.heuristic == "RAMP":
                    from holdfast.planners.heuristics.ramp import bag_priority

                    q += bag_priority(bag)
                opts = list(options)
                if use_mass:
                    if m.lam_hi > 0:
                        q += self._mass_term(heavy, cands[ci]["zb"][k])
                    if m.mass_grip:
                        opts = self._grip_rule(heavy, opts)
                        if not opts:
                            continue
                scored.append((q, rank, ci, k, opts, carry))
            if rerank:
                scored.sort(key=lambda t: (-t[0], t[1]))
            for q, rank, ci, k, opts, carry in scored:
                if spread and exact:
                    # a slot row and level whose first checks failed is left for the next one
                    c = cands[ci]
                    g = (int(c["I"][k]) + int(c["a"]), int(round(float(c["zb"][k]) * 100)))
                    if tried.get(g, 0) >= spread:
                        self.stats["spread_skip"] += 1
                        continue
                    n0 = self.chk.n_checks
                if "lean" in cands[ci]:
                    a = self._try_lean(sm, cands, bag, bi, ci, opts, exact, q, rank)
                else:
                    a = self._try(sm, cands, bag, bi, ci, k, opts, carry, exact, q, rank)
                if spread and exact and a is None:
                    tried[g] = tried.get(g, 0) + self.chk.n_checks - n0
                if a is None:
                    if exact and self.chk.n_checks >= self.chk.max_checks:
                        return True
                    continue
                out.append(a)
                if len(out) >= n_want:
                    return True
            return False

        done = False
        for bstart in range(0, order.size, P.BATCH):
            chunk = order[bstart : bstart + P.BATCH]
            feas = []
            for ci in np.unique(allc[chunk]):
                pos = np.flatnonzero(allc[chunk] == ci)
                selc = chunk[pos]
                idx = alle[selc]
                c = cands[ci]
                if "lean" in c:
                    opts = LP.lean_robot_options(
                        sm, c["lean"], bag.mass, lean_cycle=m.lean_check, vacuum=P.plan_vacuum(bag)
                    )
                    ok, options, carry = np.array([bool(opts)]), [opts], np.array([c["lean"].z_low + 0.025])
                else:
                    ok, options, carry = sm.robot_check(c, idx, bag.mass, P.plan_vacuum(bag))
                for kk in np.flatnonzero(ok):
                    k = int(idx[kk])
                    if (int(ci), int(c["I"][k]), int(c["J"][k]), c["o"]) in banned:
                        continue
                    if hroom and not exec_headroom(c["zb"][k], c["h"], carry[kk], sm.C):
                        self.stats["headroom_cut"] += 1
                        continue
                    feas.append((bstart + int(pos[kk]), int(selc[kk]), int(ci), k, options[kk], float(carry[kk])))
            feas.sort(key=lambda f: f[0])
            n_feas += len(feas)
            for f in feas:
                if band is not None and pending and Ssc[f[1]] - Ssc[pending[0][1]] > band and flush():
                    done = True
                    break
                pending.append(f)
                if len(pending) >= W and flush():
                    done = True
                    break
            if done:
                break
            if not rerank and pending and flush():
                break
        else:
            if pending:
                flush()
        if exact and not out and not plain and m.fallback and n_feas > 0 and (self.lean_on or use_mass):
            # no slot passed in HALO's order: the far-to-near choice under the same hard rules
            self.stats["fallback"] += 1
            return self.actions(sm, cands[:n_axis], bag, bi, n_want, exact, banned, f0, plain=True)
        return self._with_cands(out, cands)

    def _try_lean(self, sm, cands, bag, bi, ci, options, exact, q, rank):
        """First grip option of a lean pose that passes the checks (a side
        grip with the plate turned by the roll, LeanArmChecker)."""
        c = cands[ci]
        lc = c["lean"]
        opts = list(options)
        if self.cfg.L1 and bag.mass >= S.HEAVY:
            keep = []
            for f, bx, by in opts:
                r = float(
                    self.table.ratio_at(
                        0, by, lc.x_near - bx, float(lc.center[1]) - by, float(lc.center[2]), bag.mass, lc.size[0] / 2.0
                    )
                )
                if r > S.SIDE_MARGIN:
                    self.stats["heavy_side_cut"] += 1
                    continue
                keep.append((f, bx, by))
            opts = keep
        for f, bx, by in opts:
            if exact:
                if self.chk.n_checks >= self.chk.max_checks:
                    return None
                self.stats["arm_checks"] += 1
                if not self.chk.clear_lean(sm, bx, by, lc, bag.mass, vacuum=P.plan_vacuum(bag)):
                    continue
            return S.Action(
                bi=bi,
                ci=ci,
                k=0,
                face="side",
                stand=(bx, by),
                carry_bottom=lc.z_low + 0.025,
                q=q,
                key=(int(ci), int(c["I"][0]), int(c["J"][0]), c["o"]),
                rank=rank,
            )
        return None

    # -------------------------------------------------------------- beam over the buffer
    def choose(self, first, buf):
        """The action to take now.

        first maps each visible bag index to its feasible first actions, and
        buf is the list of visible bags. Without the beam (lam_la = 0) it is
        the best q over the visible bags, the older bag on a tie, which is the
        far-to-near rule over the buffer when every weight is zero. With the
        beam, the best few first actions are expanded on map copies over the
        other visible bags (reach table only), and the first action of the
        best state is returned."""
        m = self.mcfg
        acts = [a for v in first.values() for a in v]
        key = lambda a: (a.q, -a.bi, -a.rank)  # noqa: E731
        if m.lam_la <= 0 or len(first) < 2:
            return max(acts, key=key)
        t0 = time.perf_counter()
        ref = {bi: max(a.q for a in v) for bi, v in first.items()}
        states = []
        for a in sorted(acts, key=key, reverse=True)[: m.beam]:
            s1 = S.clone_map(self.sm)
            S.place_action(s1, a.cands, a, buf[a.bi])
            states.append((a.q, a, s1, [b for b in first if b != a.bi]))
        for _ in range(m.depth):
            if not any(st[3] for st in states):
                break
            nxt = []
            for v, a0, s, rem in states:
                if not rem:
                    nxt.append((v, a0, s, rem))
                    continue
                for bj in rem:
                    bag = buf[bj]
                    rest = [b for b in rem if b != bj]
                    acts_j = self.actions(s, s.candidates(bag.dims, "robot"), bag, bj, m.branch, exact=False)
                    if not acts_j:
                        nxt.append((v - m.lam_la * m.lost * bag.volume / S.V0, a0, s, rest))
                        continue
                    for b in acts_j:
                        s2 = S.clone_map(s)
                        S.place_action(s2, b.cands, b, bag)
                        nxt.append((v + m.lam_la * (b.q - ref[bj]), a0, s2, rest))
            nxt.sort(key=lambda t: (-t[0],) + tuple(-x for x in key(t[1])))
            states = nxt[: m.beam]
        self.stats["t_beam"] += time.perf_counter() - t0
        return states[0][1]
