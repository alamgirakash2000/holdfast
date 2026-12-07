"""TSAW and its iterative form ITSAW, after Jiao, Huang, Song, Li and Wang,
"Container loading problem based on robotic loader system: An optimization
approach", Expert Systems with Applications 236 (2024) 121222,
doi 10.1016/j.eswa.2023.121222. Section numbers below refer to that paper.

What the paper does (Section 4), and what this online version keeps on the
5 cm heightmap of the real curved section (holdfast.planners.heightmap.SectionMap):

- Robot position constraint C6 (Section 3): the robot loads wall by wall from
  the far end toward the door. A wall may add at most delta to the loaded
  length, and delta is the longest box length (Section 3). A box may not be
  placed below or behind (deeper than, from the robot) a placed box, and
  extreme points hidden by a placed box are deleted (Section 4.2.1, formula 3).
  Adjacent walls are staggered, so a new wall may fill the ragged face of
  the walls before it (Fig. 7, Appendix C). All of this is kept: a bag slides
  into its slot at its final height (nothing in front of it in its columns
  is higher than its bottom), its near face is at most delta in front of the
  loaded length at the start of the open wall, and it may go deeper into
  any free, reachable space. delta is the longest side of a train bag
  (1.339 m on tuning streams 100 to 109, so 1.35 m on the 5 cm grid).
- Extreme points and the sort rules LD (Section 4.2.1): EP is sorted by
  (z, x, y), (z, y, x), (x, y, z) or at random. On the heightmap, the z of
  the paper is the depth from the end wall, x the column from one side and y
  the bottom height, so the rules become (depth, column, height), (depth, height, column),
  (column, height, depth) and random. On a heightmap every resting window is
  a candidate, and the first window in such an order is a corner window, the
  heightmap form of an extreme point.
- GH, the greedy wall builder (Section 4.2.2, Algorithm 2): the first block
  goes to the first feasible extreme point in the sort order, then each next
  pallet goes to the first feasible (extreme point, block) pair, extreme
  points outer and blocks inner, until a pallet does not fit. Here a pallet
  is one bag and its blocks are its orientations.
- The tree search (Section 4.2.1, Algorithm 1): for each sort rule and each
  of the first n_bf blocks of the first pallet, GH builds a wall, and the wall
  with the largest V = U(after) - U(before) is kept, where U is the placed
  volume over the cross-section times the loaded length (formulas 4 to 6).
  n_bf = 5 (Section 5).
- IAS (Section 4.3, Algorithm 4): TSAW runs again for n_iter = 8 orders of
  the pallets (bso1 by bottom area, descending, bso2 by bottom area,
  alternating by drop-off point, and n_iter - 2 random orders), and the best
  plan is kept.

The online form: the robot sees K + 1 bags. At every decision the search
above runs over the visible bags: for each IAS order of the visible bags,
each sort rule and each of the first n_bf orientations of the first bag, GH
builds the wall node from the visible bags, and the node with the largest V
wins. The first bag of the best node is placed, after the exact arm check,
and the search runs again when the next bag arrives. A wall ends when no
visible bag fits in it. Then the next wall starts at the current loaded
length. LS, the local search of Section 4.2.3, goes back to earlier walls and
loads them again, so it needs the whole plan before loading and has no
online form. It is left out.

Robot checks: exactly those of holdfast.planners.heightmap. Every slot passes
SectionMap.robot_check (strip rule, base stand, reach table at the final and
pre-push poses and on the feeder pad), and the placed slot must pass the
exact ArmChecker with the same budget of 12 checks per bag.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np

from holdfast.planners import heightmap as P
from holdfast.planners.common import BufferStream, arm_clear, check_hold, clone_map, filter_cand
from holdfast.robot.reach import ReachTable

LD_RULES = ("zxy", "zyx", "xyz", "random")


@dataclass
class TSAWConfig:
    """Settings of TSAW (see the module docstring)."""

    name: str = "TSAW"
    K: int = 0  # extra visible bags (the buffer holds K + 1)
    n_bf: int = 5  # first blocks per wall node (Section 5: n_bf = 5)
    n_iter: int = 8  # IAS orders (Section 5: n_iter = 8), bso1, bso2, then random orders
    ld_rules: tuple = LD_RULES
    delta: float = 1.35  # m, longest wall, the longest train bag side (Section 3: delta = longest box)
    max_scan: int = 1920  # windows a first-fit scan may check against the table (40 batches of 48)
    budget: int = 12  # exact arm checks per visible bag and search (as heightmap.choose, 12 per bag)

    def to_dict(self):
        """Return the settings as a dict (ld_rules as a list)."""
        d = asdict(self)
        d["ld_rules"] = list(d["ld_rules"])
        return d


class _Feas:
    """Table feasibility of the windows of one bag on one map, inside the
    open wall and slide-in only, checked lazily with SectionMap.robot_check."""

    def __init__(self, sm, bag, x_min, orank):
        self.sm, self.bag = sm, bag
        self.cands, self.ok, self.opts, self.carry = [], [], [], []
        for c in sm.candidates(bag.dims, "robot"):
            near = (c["I"] + c["a"]) * sm.res - c["o"][0]
            keep = (c["front"] <= c["zb"] + sm.tol) & (near >= x_min - 1e-9)
            if keep.any():
                cc = filter_cand(c, keep)
                cc["orank"] = orank[tuple(cc["o"])]
                self.cands.append(cc)
                n = cc["I"].size
                self.ok.append(np.full(n, -1, np.int8))
                self.opts.append({})
                self.carry.append(np.zeros(n))
        self.n_checked = 0

    def keys(self, rule, rng):
        """Sort keys (lower first) per candidate dict for one rule."""
        out = []
        sm = self.sm
        for c in self.cands:
            depth = (sm.nx - (c["I"] + c["a"])).astype(float)
            col = c["J"].astype(float)
            hgt = np.round(c["zb"] * 100.0)
            if rule == "zxy":
                k = depth * 1e6 + col * 1e3 + hgt
            elif rule == "zyx":
                k = depth * 1e6 + hgt * 1e3 + col
            elif rule == "xyz":
                k = col * 1e6 + hgt * 1e3 + depth
            else:
                k = rng.random(c["I"].size) * 1e9
            out.append(k + 0.01 * c["orank"])  # extreme points outer, blocks inner
        return out

    def first(self, rule, rng, orient=None, limit=1920):
        """First table-feasible window in the order of one rule, or None.
        Returns (candidate index, element index)."""
        if not self.cands:
            return None
        ks = self.keys(rule, rng)
        ci_all = np.concatenate([np.full(k.size, ci) for ci, k in enumerate(ks)])
        el_all = np.concatenate([np.arange(k.size) for k in ks])
        key = np.concatenate(ks)
        if orient is not None:
            m = np.array([tuple(self.cands[ci]["o"]) == orient for ci in ci_all])
            ci_all, el_all, key = ci_all[m], el_all[m], key[m]
        order = np.argsort(key, kind="stable")[:limit]
        for start in range(0, order.size, P.BATCH):
            chunk = order[start : start + P.BATCH]
            for ci in np.unique(ci_all[chunk]):
                ci = int(ci)
                idx = el_all[chunk][ci_all[chunk] == ci]
                todo = idx[self.ok[ci][idx] < 0]
                if todo.size:
                    ok, options, carry = self.sm.robot_check(
                        self.cands[ci], todo, self.bag.mass, P.plan_vacuum(self.bag)
                    )
                    self.n_checked += todo.size
                    self.ok[ci][todo] = ok.astype(np.int8)
                    self.carry[ci][todo] = carry
                    for kk in np.flatnonzero(ok):
                        self.opts[ci][int(todo[kk])] = options[kk]
            for j in chunk:
                ci, k = int(ci_all[j]), int(el_all[j])
                if self.ok[ci][k] == 1:
                    return ci, k
        return None


class TSAW:
    """Online TSAW on one hold (see the module docstring)."""

    def __init__(self, hold, cfg: TSAWConfig | None = None, table=None, rng_seed=0):
        """cfg: TSAWConfig (defaults when None). table: the reach table (built when None). rng_seed: random seed."""
        self.hold = check_hold(hold)
        self.cfg = cfg or TSAWConfig()
        self.table = table if table is not None else ReachTable(self.hold)
        self.sm = P.SectionMap(self.hold, reach=self.table)
        self.sm.arm = P.ArmChecker(self.hold, self.table, max_checks=self.cfg.budget)
        self.rng = np.random.default_rng(rng_seed)
        self.area = float(self.sm.hold.area)
        self.wall_start = self.sm.L  # loaded length end when the open wall started (x, door at 0)
        self.walls = [dict(start=self.sm.L)]
        self.stats = dict(
            decisions=0, nodes=0, gh_places=0, table_checks=0, arm_checks=0, arm_fail=0, walls=1, forced=0
        )

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def loaded_end(sm):
        """x of the nearest bag face to the door (the end of the loaded length)."""
        if not sm.placed:
            return sm.L
        return min(p["center"][0] - p["size"][0] / 2.0 for p in sm.placed)

    def utilization(self, sm):
        """U of formula 5 on the curved section: placed volume over the
        section area times the loaded length."""
        length = sm.L - self.loaded_end(sm)
        if length <= 1e-9:
            return 0.0
        v = sum(p["size"][0] * p["size"][1] * p["size"][2] for p in sm.placed)
        return v / (self.area * length)

    @staticmethod
    def blocks(bag):
        """Orientations of a bag as its block list, largest bottom area first."""
        out = [tuple(o) for o, _ in P.orientations(bag.dims)]
        out.sort(key=lambda o: -o[0] * o[1])
        return out

    def ias_orders(self, buf, forced):
        """IAS sort operators over the visible bags (Section 4.3): bso1 by
        bottom area descending, bso2 the same with one drop-off point (it
        alternates only between drop-off points), then random orders. A bag
        that must go next stays first. Duplicate orders are dropped."""

        def bottom(b):
            s = sorted(b.dims)
            return s[1] * s[2]

        idx = list(range(len(buf)))
        orders = []
        base = sorted(idx, key=lambda i: -bottom(buf[i]))
        orders.append(base)
        orders.append(list(base))
        for _ in range(max(0, self.cfg.n_iter - 2)):
            orders.append(list(self.rng.permutation(idx)))
        # a bag that leads no order could never be placed first, so the bso1
        # order with that bag moved to the front is added (not in the paper)
        firsts = {int(o[0]) for o in orders}
        for i in base:
            if i not in firsts:
                orders.append([i] + [j for j in base if j != i])
        out, seen = [], set()
        for o in orders:
            if forced is not None:
                o = [forced] + [i for i in o if i != forced]
            t = tuple(int(i) for i in o)
            if t not in seen:
                seen.add(t)
                out.append(t)
        return out

    # ------------------------------------------------------------------ search
    def search(self, buf, forced):
        """All wall nodes of the visible bags in the open wall. Returns a list
        of (V, loop position, first placement) with first placement
        (bi, candidate dict, element, options, carry)."""
        cfg = self.cfg
        x_min = self.wall_start - cfg.delta
        root = self.sm
        u0 = self.utilization(root)
        oranks = {bi: {o: r for r, o in enumerate(self.blocks(b))} for bi, b in enumerate(buf)}
        feas_root = {}
        memo = {}  # (rule, placement keys) -> map after them
        nodes = []
        pos = 0

        def feas(sm, bi, key):
            if key is None:
                if bi not in feas_root:
                    feas_root[bi] = _Feas(root, buf[bi], x_min, oranks[bi])
                return feas_root[bi]
            return _Feas(sm, buf[bi], x_min, oranks[bi])

        for order in self.ias_orders(buf, forced):
            first_bag = order[0]
            for rule in cfg.ld_rules:
                for b in self.blocks(buf[first_bag])[: cfg.n_bf]:
                    pos += 1
                    f0 = feas(root, first_bag, None)
                    hit = f0.first(rule, self.rng, orient=b, limit=cfg.max_scan)
                    if hit is None:
                        continue
                    ci, k = hit
                    c0 = f0.cands[ci]
                    first = (first_bag, c0, k, f0.opts[ci][k], float(f0.carry[ci][k]))
                    hist = ((first_bag, tuple(c0["o"]), int(c0["I"][k]), int(c0["J"][k])),)
                    mkey = (rule, hist)
                    if mkey not in memo:
                        m = clone_map(root)
                        m.place(c0, k, buf[first_bag], dict(face=("side", "top")[first[3][0][0]]))
                        memo[mkey] = m
                        self.stats["gh_places"] += 1
                    m = memo[mkey]
                    for bi in order[1:]:  # GH: next pallets until one does not fit
                        nkey = (rule, hist, bi)
                        if nkey in memo:
                            res = memo[nkey]
                        else:
                            f = feas(m, bi, hist)
                            h = f.first(rule, self.rng, limit=cfg.max_scan)
                            self.stats["table_checks"] += f.n_checked
                            res = None
                            if h is not None:
                                c, kk = f.cands[h[0]], h[1]
                                m2 = clone_map(m)
                                m2.place(c, kk, buf[bi], dict(face=("side", "top")[f.opts[h[0]][kk][0][0]]))
                                self.stats["gh_places"] += 1
                                res = (m2, (bi, tuple(c["o"]), int(c["I"][kk]), int(c["J"][kk])))
                            memo[nkey] = res
                        if res is None:
                            break
                        m, step = res
                        hist = hist + (step,)
                    v = self.utilization(m) - u0
                    nodes.append((v, pos, first))
                    self.stats["nodes"] += 1
        for f in feas_root.values():
            self.stats["table_checks"] += f.n_checked
        nodes.sort(key=lambda t: (-t[0], t[1]))
        return nodes

    def commit(self, nodes, buf):
        """Exact arm check of the first placements in node order, place the
        first that passes. Each visible bag has its own budget of exact
        checks, as heightmap.choose gives each bag. Returns the buffer index
        placed, or None."""
        sm = self.sm
        tried = set()
        used = {}
        for v, pos, (bi, c, k, options, carry) in nodes:
            key = (bi, tuple(c["o"]), int(c["I"][k]), int(c["J"][k]))
            if key in tried or used.get(bi, 0) >= self.cfg.budget:
                continue
            tried.add(key)
            sm.arm.n_checks = used.get(bi, 0)
            opt = arm_clear(sm, c, k, options, carry, buf[bi].mass, vacuum=P.plan_vacuum(buf[bi]))
            self.stats["arm_checks"] += sm.arm.n_checks - used.get(bi, 0)
            used[bi] = sm.arm.n_checks
            if opt is None:
                self.stats["arm_fail"] += 1
                continue
            f, bx, by = opt
            sm.place(
                c,
                k,
                buf[bi],
                dict(face=("side", "top")[f], stand=(bx, by), carry_bottom=carry, wall=len(self.walls) - 1),
            )
            return bi
        return None

    # ------------------------------------------------------------------ stream
    def pack(self, bags):
        """Pack one stream. Returns (SectionMap, rejected uids, info)."""
        bs = BufferStream(bags, self.cfg.K)
        t0 = time.time()
        while bs:
            buf = bs.refill()
            self.stats["decisions"] += 1
            forced = bs.forced()
            if forced is not None:
                self.stats["forced"] += 1
            placed = None
            for attempt in range(2):
                self.sm.arm.n_checks = 0
                placed = self.commit(self.search(buf, forced), buf)
                if placed is not None or attempt == 1:
                    break
                # nothing visible fits the open wall: the next wall starts at
                # the current loaded length, if the load has moved forward
                end = self.loaded_end(self.sm)
                if end >= self.wall_start - 1e-9:
                    break
                self.wall_start = end
                self.walls.append(dict(start=end))
                self.stats["walls"] += 1
            if placed is not None:
                bs.placed(placed)
                continue
            bs.reject([forced] if forced is not None else list(range(len(buf))))
        info = dict(self.stats, time=time.time() - t0, walls_list=self.walls)
        return self.sm, bs.rejected, info
