"""Placement search with exact arm checks and switchable levers (class Oracle).

HALO builds on this search. It is a reference search, not an upper bound: it
has a finite budget of exact checks, so a better search could still do
better.

The search works on the heightmap of the real curved section
(holdfast.planners.heightmap.SectionMap) with the robot access model of the
benchmark: the reach table, then the exact arm check. Every chosen placement
can also go through a short physics settle (checks.SettleChecker), which is
switched on and off on its own.

Levers:
- L1 feasibility-aware slot and grip-face choice: the carry headroom rule of
  the executor, the true center of mass and an exact check of the lift from
  the pad, heavy bags (18 kg and up) use a side grip only with a torque margin
  in the reach table, and 48 exact arm checks per bag instead of 12.
- L2 score terms: the reachable free volume a placement wastes beyond the
  bag itself (rfv.ReachMap) and the side contact share of the bag.
- L3 buffer and look-ahead: the robot sees the next K bags (K = 1, 2, 3) and
  may place any of the K + 1 visible bags. With lam_la > 0 the choice also
  looks one placement ahead for the other visible bags (reach table only).
- L4 lean-to-wall placements: not supported by this class. HALO adds lean
  poses itself (holdfast.planners.halo.planner).
- L5 mass ordering: heavy bags to low, easy slots (a penalty on mass times
  height and on mass times the torque ratio of the grip), used with L3.
- L6 preserve access: a penalty on the reachable free space a placement cuts
  off outside its own cells, so the base and the arm keep a way to the
  remaining space.

Scoring: every lever is a small additive term on the far-to-near ranking,
q = -S / 1e6 + sum of lam_i times lever_i, where S is the far-to-near score
(1e6 per depth cell). With every lam at zero and the settle check off, the
search is the far-to-near rule exactly (far-to-near over the buffer with the
buffer on). Candidates are re-ranked only inside windows of 16 table-feasible
candidates in far-to-near order, so each lever is a change from the
far-to-near rule.

The buffer protocol is holdfast.planners.common.BufferStream, so this search
and the reference planners see exactly the same bags: a bag without a
feasible slot is rejected, and a bag that has waited for 2 (K + 1)
placements must go next if it can. Far-to-near over the buffer picks the bag
and slot by its own rule (deepest, then lowest, then nearest the wall).
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from holdfast.planners import heightmap as P
from holdfast.planners.common import check_hold
from holdfast.planners.core.checks import OracleArmChecker, SettleChecker, headroom_ok
from holdfast.planners.core.rfv import ReachMap, access_metrics
from holdfast.robot import reach as R

HEAVY = 18.0  # kg, L1: side grips of heavier bags need a table torque margin
SIDE_MARGIN = 0.80  # L1: table torque ratio a heavy side grip must stay under


V0 = 0.1  # m^3, the volume unit of the lever terms (about one bag)
F2N_SCALE = 1e6  # heightmap.scores("FAR2NEAR") per depth cell


@dataclass
class Weights:
    """Weights of the lever terms, in depth cells of the far-to-near rank term.

    The value of a placement is q = -S / 1e6 + the lever terms, where S is the
    far-to-near score of heightmap.scores (1e6 per 5 cm depth cell, then the
    bottom height in cm times 1e3, then the wall gap in cm). With every weight
    at zero, the search is the far-to-near rule (over the buffer when the
    buffer is on)."""

    lam_rfv: float = 0.0  # L2: minus the reachable free volume wasted beyond the bag itself, per V0
    lam_contact: float = 0.0  # L2: side contact share of the bag (0 to 1)
    lam_block: float = 0.0  # L6: minus the reachable free volume cut off outside the bag cells, per V0
    lam_mass: float = 0.0  # L5: minus (mass / 20 kg) times (bottom height / 0.5 m)
    lam_easy: float = 0.0  # L5: minus (mass / 20 kg) times the table torque ratio of the grip
    lam_la: float = 0.0  # L3: weight of the look-ahead value of the other visible bags
    lost: float = 10.0  # L3: depth cells per V0 for a visible bag left without a slot
    window: int = 16  # table-feasible candidates re-ranked together


@dataclass
class OracleConfig:
    """Settings of the placement search: the levers L1 to L6 (see the module
    docstring), the settle check, the look-ahead width, the exact check budget
    and the lever weights."""

    name: str = "O0"
    L1: bool = False
    L2: bool = False
    K: int = 0  # L3: extra visible bags, 0 = off
    L4: bool = False
    L5: bool = False
    L6: bool = False
    settle: bool = True  # short physics settle of every chosen placement
    beam: int = 3  # best first actions the look-ahead expands
    budget: int = 12  # exact arm checks per bag and call
    budget_l1: int = 48  # exact arm checks per bag and call with L1
    settle_retries: int = 3  # new action searches for a bag whose settle checks failed
    weights: Weights = field(default_factory=Weights)

    def to_dict(self):
        """Return the settings as a dict."""
        return asdict(self)

    @property
    def lookahead(self):
        """True when the look-ahead is on (K > 0 and lam_la > 0)."""
        return self.K > 0 and self.weights.lam_la > 0


@dataclass
class Action:
    """One feasible placement of a visible bag.

    bi, ci, k: buffer index of the bag, candidate index and entry in that
    candidate. face: "side" or "top". stand: base stand (x, y) in meters.
    carry_bottom: bag bottom height during the carry [m]. q: value of the
    placement. key: slot key (ci, I, J, orientation). rank: position in the
    far-to-near order. ratio: table torque ratio of the grip (L5).
    blocked: reachable free volume cut off outside the bag cells [m^3] (L6).
    cands: the candidate list that ci refers to.
    """

    bi: int  # index of the bag in the buffer
    ci: int
    k: int
    face: str
    stand: tuple
    carry_bottom: float
    q: float
    key: tuple
    rank: int = 0
    ratio: float = math.nan
    blocked: float = 0.0
    cands: list = None


# ---------------------------------------------------------------------- helpers
def clone_map(sm: P.SectionMap) -> P.SectionMap:
    """Return a cheap copy of a section map for look-ahead. Unlike common.clone_map it keeps the arm checker."""
    s = copy.copy(sm)
    s.H = sm.H.copy()
    s.placed = list(sm.placed)
    s._strip = None
    s._levels = None
    s._bagH = None
    return s


def place_action(sm, cands, a: Action, bag):
    """Place bag on map sm by action a (cands is its candidate list) and return the placement record."""
    return sm.place(cands[a.ci], a.k, bag, dict(face=a.face, stand=a.stand, carry_bottom=a.carry_bottom))


def flat(cands):
    """Flatten a candidate list: for every entry, its candidate index (allc) and its index in that candidate (alle)."""
    allc = np.concatenate([np.full(len(c["I"]), ci) for ci, c in enumerate(cands)])
    alle = np.concatenate([np.arange(len(c["I"])) for c in cands])
    return allc, alle


def contact_share(H, nx, ny, I, J, a, b, zb, h):
    """Side contact share of a slot, from 0 to 1.

    The mean over the far, left and right faces of the share of neighbor
    cells that reach half the bag height or more (a section boundary counts
    as full contact). H is the heightmap, (I, J) the window start, (a, b) the
    window size in cells, zb the bottom and h the bag height in meters."""
    thr = zb + 0.5 * h
    left = 1.0 if J - 1 < 0 else float((H[I : I + a, J - 1] >= thr).mean())
    right = 1.0 if J + b >= ny else float((H[I : I + a, J + b] >= thr).mean())
    far = 1.0 if I + a >= nx else float((H[I + a, J : J + b] >= thr).mean())
    return (left + right + far) / 3.0


class AccessTracker:
    """Future accessibility after each placement: reachable free volume, the
    usable free space no base pose can serve, and whether free floor is left
    that the base cannot get to and the arm cannot reach."""

    def __init__(self, sm, table):
        """sm: an empty section map of the hold. table: the reach table of the hold."""
        self.rm = ReachMap(sm, table)
        self.vol = sm.volume
        self.rows = []

    def update(self, H):
        """Add the access metrics (rfv.access_metrics) of heightmap H. Called after each placement."""
        self.rows.append(access_metrics(self.rm, H))

    def summary(self):
        """Summary over all placements, as a dict (NaN values before the first placement).

        access_route_share: share of placements after which the route to the
        free floor stays open. access_rfv_mean, access_rfv_end: mean and final
        reachable free volume, and access_sealed_mean, access_sealed_end: mean
        and final usable free volume that no base pose can serve, all as
        shares of the section volume. access_floor_sealed_max: largest free
        floor area the robot cannot get to [m^2]."""
        if not self.rows:
            return dict(
                access_route_share=math.nan,
                access_rfv_mean=math.nan,
                access_floor_sealed_max=math.nan,
                access_sealed_mean=math.nan,
                access_sealed_end=math.nan,
                access_rfv_end=math.nan,
            )
        r = np.array([[x["rfv"], x["sealed"], float(x["route_ok"]), x["floor_sealed"]] for x in self.rows])
        return dict(
            access_route_share=float(r[:, 2].mean()),
            access_rfv_mean=float(r[:, 0].mean() / self.vol),
            access_floor_sealed_max=float(r[:, 3].max()),
            access_sealed_mean=float(r[:, 1].mean() / self.vol),
            access_sealed_end=float(r[-1, 1] / self.vol),
            access_rfv_end=float(r[-1, 0] / self.vol),
        )


# ---------------------------------------------------------------------- placement search
class Oracle:
    """The placement search with exact arm checks that HALO builds on (see the module docstring)."""

    def __init__(self, hold, cfg: OracleConfig, table=None, bags_by_id=None):
        """Set up the search for one hold.

        cfg: OracleConfig. table: the reach table of the hold (built when
        None). bags_by_id: BagSpec by bag id, for the settle check."""
        self.hold = check_hold(hold)
        self.cfg = cfg
        if cfg.L4:
            raise NotImplementedError(
                "L4 (lean-to-wall placements) is not supported by this class, see holdfast.planners.halo"
            )
        self.table = table if table is not None else R.ReachTable(self.hold)
        self.sm = P.SectionMap(self.hold, reach=self.table)
        self.chk = OracleArmChecker(self.hold, self.table, max_checks=cfg.budget, extras=cfg.L1)
        self.sm.arm = self.chk
        self.rm = ReachMap(self.sm, self.table)
        self.settler = SettleChecker(self.hold, bags_by_id or {}) if cfg.settle else None
        # cells whose top did not hold a bag in a settle check (for example the
        # round top of a golf bag): later bags may not rest on them at that level
        self.bad = np.zeros((self.sm.nx, self.sm.ny), dtype=bool)
        self.stats = dict(
            arm_checks=0,
            settle_calls=0,
            settle_fail=0,
            decisions=0,
            t_first=0.0,
            t_beam=0.0,
            t_settle=0.0,
            headroom_cut=0,
            heavy_side_cut=0,
            bad_support_cut=0,
            reranked=0,
        )
        w = cfg.weights
        self.lam = dict(
            rfv=w.lam_rfv if cfg.L2 else 0.0,
            contact=w.lam_contact if cfg.L2 else 0.0,
            block=w.lam_block if cfg.L6 else 0.0,
            mass=w.lam_mass if cfg.L5 else 0.0,
            easy=w.lam_easy if cfg.L5 else 0.0,
        )

    @property
    def needs_map(self):
        """True when a lever term needs the reachable free map (the L2 waste or the L6 block weight is not zero)."""
        return self.lam["rfv"] != 0.0 or self.lam["block"] != 0.0

    # -------------------------------------------------------------- scoring
    def _terms(self, sm, c, k, bag, f0):
        """Lever terms of one candidate, without the grip ratio (which needs the option)."""
        lam = self.lam
        I, J, zb = int(c["I"][k]), int(c["J"][k]), float(c["zb"][k])
        a, b, h = c["a"], c["b"], c["h"]
        q, blocked = 0.0, 0.0
        if f0 is not None and self.needs_map:
            H1 = sm.H.copy()
            H1[I : I + a, J : J + b] = zb + h
            diff = f0 - self.rm.free(H1)
            r2 = sm.res * sm.res
            tot = float(diff.sum()) * r2
            own = float(diff[I : I + a, J : J + b].sum()) * r2
            blocked = max(tot - own, 0.0)
            waste = max(tot - bag.volume, 0.0)
            q -= lam["rfv"] * waste / V0
            q -= lam["block"] * blocked / V0
        if lam["contact"]:
            q += lam["contact"] * contact_share(sm.H, sm.nx, sm.ny, I, J, a, b, zb, h)
        if lam["mass"]:
            q -= lam["mass"] * (bag.mass / 20.0) * (zb / 0.5)
        return q, blocked

    def _ratio(self, sm, c, k, face, bx, by, mass):
        """Table torque ratio of a grip at the final pose (for L1 and L5)."""
        dx, dy, dz = c["o"]
        I, J, zb = int(c["I"][k]), int(c["J"][k]), float(c["zb"][k])
        cx = (I + c["a"]) * sm.res - dx / 2.0
        cy = sm.y0 + (J + c["b"] / 2.0) * sm.res
        if face == 0:
            tz = zb + P.grip_geometry("side", (dx, dy, dz))[1][2]
            return float(self.table.ratio_at(0, by, cx - dx / 2 - bx, cy - by, tz, mass, dx / 2.0))
        tx = cx + P.grip_geometry("top", (dx, dy, dz))[1][0]
        return float(self.table.ratio_at(1, by, tx - bx, cy - by, zb + dz, mass, dz / 2.0))

    # -------------------------------------------------------------- actions
    def actions(self, sm, cands, bag, bi, n_want, exact=True, banned=(), f0=None):
        """Up to n_want feasible actions for one bag, best first.

        Candidates go through the reach table in far-to-near order, a batch of
        48 at a time (as heightmap.choose). The table-feasible ones are taken a
        window at a time, re-ranked by q = far-to-near rank term + lever terms,
        and checked exactly in that order. With every lever weight at zero the
        order and the budget rule are those of heightmap.choose. exact=False
        skips the exact arm check, banned holds slot keys that may not be
        used again, and f0 is the reachable free map before the placement."""
        cfg = self.cfg
        if not cands:
            return []
        if self.bad.any():
            cands = self._drop_bad(sm, cands)
            if not cands:
                return []
        allc, alle = flat(cands)
        self.chk.n_checks = 0
        self.chk.max_checks = cfg.budget_l1 if cfg.L1 else cfg.budget
        if self.needs_map and f0 is None:
            f0 = self.rm.free(sm.H)
        S = np.concatenate([P.scores("FAR2NEAR", c, sm) for c in cands])
        order = np.argsort(S, kind="stable")
        rerank = any(v != 0.0 for v in self.lam.values())
        W = cfg.weights.window if rerank else P.BATCH
        out, pending = [], []

        def flush():
            items = pending[:]
            pending.clear()
            if rerank:
                scored = []
                for rank, ci, k, options, carry in items:
                    tq, blk = self._terms(sm, cands[ci], k, bag, f0)
                    scored.append((-S[rank_index[rank]] / F2N_SCALE + tq, rank, ci, k, options, carry, blk))
                scored.sort(key=lambda t: (-t[0], t[1]))
                if scored and scored[0][1] != min(t[1] for t in scored):
                    self.stats["reranked"] += 1
            else:
                scored = [
                    (-S[rank_index[rank]] / F2N_SCALE, rank, ci, k, options, carry, 0.0)
                    for rank, ci, k, options, carry in items
                ]
            for q, rank, ci, k, options, carry, blk in scored:
                a = self._try(sm, cands, bag, bi, ci, k, options, carry, exact, q, rank, blk)
                if a is None:
                    if exact and self.chk.n_checks >= self.chk.max_checks:
                        return True
                    continue
                out.append(a)
                if len(out) >= n_want:
                    return True
            return False

        rank_index = {}
        for bstart in range(0, order.size, P.BATCH):
            chunk = order[bstart : bstart + P.BATCH]
            feas = []
            for ci in np.unique(allc[chunk]):
                pos = np.flatnonzero(allc[chunk] == ci)
                selc = chunk[pos]
                idx = alle[selc]
                ok, options, carry = sm.robot_check(cands[ci], idx, bag.mass, P.plan_vacuum(bag))
                c = cands[ci]
                for kk in np.flatnonzero(ok):
                    k = int(idx[kk])
                    if (int(ci), int(c["I"][k]), int(c["J"][k]), c["o"]) in banned:
                        continue
                    if cfg.L1 and not headroom_ok(c["zb"][k], c["h"], max(carry[kk], c["zb"][k] + 0.025), sm.C):
                        self.stats["headroom_cut"] += 1
                        continue
                    rank = bstart + int(pos[kk])
                    rank_index[rank] = int(selc[kk])
                    feas.append((rank, int(ci), k, options[kk], float(carry[kk])))
            feas.sort(key=lambda f: f[0])
            for f in feas:
                pending.append(f)
                if len(pending) >= W:
                    if flush():
                        return self._with_cands(out, cands)
            if not rerank and pending:
                # heightmap.choose checks every batch on its own
                if flush():
                    return self._with_cands(out, cands)
        if pending:
            flush()
        return self._with_cands(out, cands)

    @staticmethod
    def _with_cands(out, cands):
        for a in out:
            a.cands = cands
        return out

    def _drop_bad(self, sm, cands):
        """Candidates without a bad support cell at their bottom level."""
        bad = self.bad & (sm.H > sm.H0 + 1e-6)
        if not bad.any():
            return cands
        out = []
        for c in cands:
            a, b = c["a"], c["b"]
            wb = P.window_max(P.window_max(bad.astype(np.int8), a, 0), b, 1)
            hit = np.flatnonzero(wb[c["I"], c["J"]] > 0)
            keep = np.ones(c["I"].size, dtype=bool)
            for k in hit:
                I, J, zb = c["I"][k], c["J"][k], c["zb"][k]
                win = bad[I : I + a, J : J + b] & (np.abs(sm.H[I : I + a, J : J + b] - zb) <= sm.tol + 1e-9)
                if win.any():
                    keep[k] = False
            if not keep.all():
                self.stats["bad_support_cut"] += int((~keep).sum())
                if not keep.any():
                    continue
                c = dict(c)
                for key in ("I", "J", "zb", "wsum", "supp", "front"):
                    c[key] = c[key][keep]
            out.append(c)
        return out

    def _try(self, sm, cands, bag, bi, ci, k, options, carry, exact, q, rank, blocked=0.0):
        """First grip option of one candidate that passes the checks."""
        cfg = self.cfg
        c = cands[ci]
        dxo, dyo, dzo = c["o"]
        r = sm.res
        bottom = ((c["I"][k] + c["a"]) * r - dxo / 2, sm.y0 + (c["J"][k] + c["b"] / 2) * r, float(c["zb"][k]))
        opts = list(options)
        if cfg.L1 and bag.mass >= HEAVY:
            keep = []
            for f, bx, by in opts:
                if f == 0 and self._ratio(sm, c, k, 0, bx, by, bag.mass) > SIDE_MARGIN:
                    self.stats["heavy_side_cut"] += 1
                    continue
                keep.append((f, bx, by))
            opts = keep
        for f, bx, by in opts:
            if exact:
                if self.chk.n_checks >= self.chk.max_checks:
                    return None
                self.stats["arm_checks"] += 1
                if not self.chk.clear_exact(
                    sm,
                    f,
                    bx,
                    by,
                    c["o"],
                    bottom,
                    bag.mass,
                    carry_bottom=max(carry, bottom[2] + 0.025),
                    vacuum=P.plan_vacuum(bag),
                ):
                    continue
            ratio = math.nan
            qq = q
            if self.lam["easy"]:
                ratio = self._ratio(sm, c, k, f, bx, by, bag.mass)
                qq = q - self.lam["easy"] * (bag.mass / 20.0) * ratio
            return Action(
                bi=bi,
                ci=ci,
                k=k,
                face=("side", "top")[f],
                stand=(bx, by),
                carry_bottom=carry,
                q=qq,
                key=(int(ci), int(c["I"][k]), int(c["J"][k]), c["o"]),
                rank=rank,
                ratio=ratio,
                blocked=blocked,
            )
        return None

    # -------------------------------------------------------------- buffer choice
    def choose(self, first, buf):
        """The action to take now. Without look-ahead: the best q over the
        visible bags, the older bag on a tie (the far-to-near rule over the
        buffer when every weight is zero). With look-ahead (L3, lam_la > 0): q plus lam_la
        times the best q of each other visible bag after this placement (reach
        table only), or a penalty for a bag that would be left without a slot."""
        cfg, w = self.cfg, self.cfg.weights
        acts = [a for acts in first.values() for a in acts]
        key = lambda a: (a.q, -a.bi, -a.rank)  # noqa: E731
        if not cfg.lookahead or len(first) < 2:
            return max(acts, key=key)
        t0 = time.perf_counter()
        top = sorted(acts, key=key, reverse=True)[: cfg.beam]
        best, best_v = None, -math.inf
        for a in top:
            s1 = clone_map(self.sm)
            place_action(s1, a.cands, a, buf[a.bi])
            f1 = self.rm.free(s1.H) if self.needs_map else None
            la = 0.0
            for bj in first:
                if bj == a.bi:
                    continue
                bag = buf[bj]
                cands = s1.candidates(bag.dims, "robot")
                nxt = self.actions(s1, cands, bag, bj, 1, exact=False, f0=f1)
                la += nxt[0].q if nxt else -w.lost * bag.volume / V0
            v = a.q + w.lam_la * la
            if v > best_v + 1e-12:
                best, best_v = a, v
        self.stats["t_beam"] += time.perf_counter() - t0
        return best

    # -------------------------------------------------------------- stream
    def pack(self, bags, settle_bags=None, tracker=None, on_place=None, on_settled=None):
        """Pack one stream. Returns (SectionMap, rejected uids, info).

        settle_bags: BagSpec by bag id for the settle check (the stream bags
        when None). tracker: an AccessTracker updated after every placement.
        on_place(planner, rec) is called after every placement. The executed
        run uses it to move the bag with the robot. It returns False when the
        bag did not end in place, and then the placement is undone.
        on_settled(map) is called after that, also after a failed placement
        was undone. The executed run uses it to put the settled poses of the
        bags into the map (holdfast.sim.settled)."""
        cfg = self.cfg
        if self.settler is not None:
            self.settler.bags = settle_bags or {b.uid: b for b in bags}
        from holdfast.planners.common import BufferStream

        bs = BufferStream(bags, cfg.K)
        self.failed = []
        self.dec_times = []  # decision time of every bag, without the executor
        n_first = 2 if cfg.lookahead else 1
        t0 = time.time()
        while bs:
            td = time.perf_counter()
            buf = bs.refill()
            forced = bs.forced()
            order = [forced] if forced is not None else list(range(len(buf)))
            self.stats["decisions"] += 1
            tf = time.perf_counter()
            f0 = self.rm.free(self.sm.H) if self.needs_map else None
            first = {}
            for bi in order:
                bag = buf[bi]
                cands = self.sm.candidates(bag.dims, "robot")
                acts = self.actions(self.sm, cands, bag, bi, n_first, exact=True, f0=f0)
                if acts:
                    first[bi] = acts
            self.stats["t_first"] += time.perf_counter() - tf
            if not first:
                bs.reject(order)
                self.dec_times.append(time.perf_counter() - td)
                continue
            gone = [bi for bi in order if bi not in first]
            placed_bi = None
            banned = {bi: set() for bi in first}
            tries = 0
            while first and placed_bi is None:
                a = self.choose(first, buf)
                cands = a.cands
                bag = buf[a.bi]
                ok = True
                if self.settler is not None:
                    ts = time.perf_counter()
                    rec = place_action(clone_map(self.sm), cands, a, bag)
                    ok = self.settler.ok(self.sm.placed, rec)
                    self.stats["settle_calls"] += 1
                    self.stats["t_settle"] += time.perf_counter() - ts
                c = cands[a.ci]
                I, J, zb = int(c["I"][a.k]), int(c["J"][a.k]), float(c["zb"][a.k])
                if ok:
                    H_before = self.sm.H.copy()
                    rec = place_action(self.sm, cands, a, bag)
                    self.bad[I : I + c["a"], J : J + c["b"]] = False
                    placed_bi = a.bi
                    self.dec_times.append(time.perf_counter() - td)
                    if on_place is not None and not on_place(self, rec):
                        # the robot failed this bag: an operator takes it out
                        # and the search forgets the slot
                        self.sm.H[:] = H_before
                        rec_gone = self.sm.placed.pop()
                        self.sm._strip = self.sm._levels = self.sm._bagH = None
                        if hasattr(self.sm, "pop_box"):
                            # a LeanSectionMap (the map of HALO) also keeps the cross-section of every bag
                            self.sm.pop_box(rec_gone)
                        self.failed.append(int(bag.uid))
                    if on_settled is not None:
                        on_settled(self.sm)
                    if tracker is not None:
                        tracker.update(self.sm.H)
                    break
                self.stats["settle_fail"] += 1
                win = self.sm.H[I : I + c["a"], J : J + c["b"]]
                sup = (np.abs(win - zb) <= self.sm.tol + 1e-9) & (
                    win > self.sm.H0[I : I + c["a"], J : J + c["b"]] + 1e-6
                )
                self.bad[I : I + c["a"], J : J + c["b"]] |= sup
                banned[a.bi].add(a.key)
                rest = [x for x in first[a.bi] if x.key not in banned[a.bi]]
                tries += 1
                if not rest and tries <= cfg.settle_retries:
                    cands2 = self.sm.candidates(bag.dims, "robot")
                    rest = self.actions(self.sm, cands2, bag, a.bi, n_first, exact=True, banned=banned[a.bi], f0=f0)
                if rest:
                    first[a.bi] = rest
                else:
                    # no slot of this bag holds in the settle check
                    del first[a.bi]
                    gone.append(a.bi)
            if placed_bi is None:
                bs.reject(order)
                self.dec_times.append(time.perf_counter() - td)
                continue
            bs.placed(placed_bi)
            bs.reject([g - (1 if g > placed_bi else 0) for g in gone])
        rejected = bs.rejected
        info = dict(
            self.stats,
            time=time.time() - t0,
            settle_time=(self.settler.time if self.settler else 0.0),
            pick_fail=self.chk.n_pick_fail,
        )
        return self.sm, rejected, info
