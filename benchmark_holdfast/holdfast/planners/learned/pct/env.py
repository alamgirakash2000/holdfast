"""The HoldFast section as a packing configuration tree (PCT, Zhao, Yu and Xu,
ICLR 2022, MIT code at github.com/alexfrom0815/Online-3D-BPP-PCT).

PCT describes a packing state as a graph with three kinds of nodes, each a
row of 9 numbers:

- internal nodes: the packed items, [x1, y1, z1, x2, y2, z2, extra...] and a
  last column of 1,
- leaf nodes: the candidate placements of the current item after an
  orientation, [x1, y1, z1, x2, y2, z2, 0, 0, 1], where the last column marks
  a feasible leaf (padded rows are all zero),
- the current item: [density, 0, 0, sorted sizes, 0, 0, 1].

This adapter keeps that layout on the 5 cm heightmap of the real curved section
(holdfast.planners.heightmap.SectionMap):

- Internal nodes are the placed bags, [x1, y1, z1, x2, y2, z2, mass / 32 kg,
  0], plus fixed structure nodes for the curved side walls (one box per run
  of wall columns with the same start height), the end wall and the ceiling,
  marked with a 1 in column 7. PCT works in an open box, so it needs nothing
  like these.
- Leaf nodes are candidate slots in all six orientations, the heightmap form
  of the leaf node expansion schemes of PCT (arXiv 2504.04421, Section 3.1
  and Appendix B). The default "EMS" scheme takes the corners of the empty
  maximal spaces: a window whose bottom rests at its level and that touches
  a higher cell or a section boundary on its deep or near side (x) and on one
  lateral side (y). The "CP" scheme keeps only the deep side, which is the
  corner point form (the envelope seen from the door). A leaf is listed only
  if it passes SectionMap.robot_check (strip rule, base stand, reach table at
  the final and pre-push poses, at the carry height for a lift over a stack,
  and on the feeder pad), so the robot access check is the feasibility mask,
  as PCT provides only leaves that satisfy the placement constraints
  (Section 3.2, Appendix A). As in PCT, the leaves are shuffled and a random
  subset is kept when there are more than the leaf holder size, which is
  25 times the 6 orientations (Appendix A, "Choice of PCT Length").
- The chosen leaf must then pass the exact ArmChecker (the same budget of 12
  checks per bag as heightmap.choose). A leaf that fails is masked and the
  policy chooses again.
- The current item is [mass / 32 kg, 0, 0, sorted sizes, 0, 0, 1].

All lengths are scaled by NORM (0.5 per meter), the role of the normFactor of
PCT. x runs from the door (0) to the end wall, y from the -y edge of the
section at the ceiling.
"""

from __future__ import annotations

import numpy as np

from holdfast.planners import heightmap as P
from holdfast.planners.common import arm_clear, bottom_center, check_hold, filter_cand
from holdfast.robot.reach import ReachTable

NODE = 9  # numbers per node row
INTERNAL = 130  # the paper pads to 80 (Appendix A). A 737 load holds up to about 80 bags
# and the 737 section has 38 structure nodes, so more internal rows are needed
LEAVES = 150  # 25 x |O| with |O| = 6 orientations (arXiv 2504.04421, Appendix A)
SCHEMES = ("EMS", "CP")
INTERNAL_LEN = 8  # numbers of an internal node the policy reads
NORM = 0.5  # length scale (per meter)
MASS_SCALE = 32.0  # mass scale (kg)


class HoldPCT:
    """One hold as a PCT environment. reset() starts a stream, leaves(bag)
    lists the feasible leaves, obs(bag, leaves) gives the PCT graph, and
    try_leaf() runs the exact arm check and places the bag."""

    def __init__(self, hold, table=None, internal=INTERNAL, leaves=LEAVES, arm_budget=12, scheme="EMS"):
        """table: the reach table (built when None). internal, leaves: number of internal and leaf node rows.
        arm_budget: exact arm checks per bag. scheme: leaf scheme, "EMS" or "CP"."""
        if scheme not in SCHEMES:
            raise ValueError(f"scheme must be one of {SCHEMES}")
        self.scheme = scheme
        self.hold = check_hold(hold)
        self.table = table if table is not None else ReachTable(self.hold)
        self.n_int = int(internal)
        self.n_leaf = int(leaves)
        self.arm = P.ArmChecker(self.hold, self.table, max_checks=arm_budget)
        self.sm = None
        self.struct = None

    # ------------------------------------------------------------------ setup
    def reset(self):
        """Start a new stream on an empty section map and return the map."""
        self.sm = P.SectionMap(self.hold, reach=self.table)
        self.sm.arm = self.arm
        self.arm.n_checks = 0
        if self.struct is None:
            self.struct = self._structure_nodes()
        return self.sm

    def _structure_nodes(self):
        sm = self.sm
        r, L, C = sm.res, sm.L, sm.C
        W = sm.ny * r
        rows = []
        zw = sm.z_wall
        j = 0
        while j < sm.ny:
            if zw[j] <= 0:
                j += 1
                continue
            k = j
            while k + 1 < sm.ny and abs(zw[k + 1] - zw[j]) < 1e-9:
                k += 1
            rows.append([0.0, j * r, 0.0, L, (k + 1) * r, float(zw[j])])
            j = k + 1
        rows.append([L, 0.0, 0.0, L + 0.10, W, C])  # end wall
        rows.append([0.0, 0.0, C, L, W, C + 0.05])  # ceiling
        out = np.zeros((len(rows), NODE), np.float32)
        out[:, :6] = np.array(rows) * NORM
        out[:, 7] = 1.0
        out[:, 8] = 1.0
        return out

    # ------------------------------------------------------------------ leaves
    def corner_mask(self, c, sm=None):
        """True for the leaf windows of the scheme. EMS: the window touches a
        higher cell or a section boundary on its deep or near side and on one
        lateral side, at the bottom height of the bag. CP: deep side only."""
        sm = self.sm if sm is None else sm
        H, tol = sm.H, sm.tol
        a, b = c["a"], c["b"]
        I, J, zb = c["I"], c["J"], c["zb"]
        R = P.window_max(H, b, 1)  # max over b columns, (nx, ny - b + 1)
        far = I + a
        deep = far >= sm.nx
        inside = ~deep
        deep[inside] = R[far[inside], J[inside]] > zb[inside] + tol
        xs = deep
        if self.scheme == "EMS":
            near = I == 0
            m = ~near
            near[m] = R[I[m] - 1, J[m]] > zb[m] + tol
            xs = deep | near
        Cm = P.window_max(H, a, 0)  # max over a rows, (nx - a + 1, ny)
        left = J == 0
        m = ~left
        left[m] = Cm[I[m], J[m] - 1] > zb[m] + tol
        right = J + b >= sm.ny
        m = ~right
        right[m] = Cm[I[m], J[m] + b] > zb[m] + tol
        return xs & (left | right)

    def leaves(self, bag, rng, sm=None):
        """Feasible leaves of one bag (table level), shuffled and cut. sm is
        the live map by default, or a copy for planning."""
        sm = self.sm if sm is None else sm
        out = []
        for c in sm.candidates(bag.dims, "robot"):
            keep = self.corner_mask(c, sm)
            if not keep.any():
                continue
            cc = filter_cand(c, keep)
            idx = np.arange(cc["I"].size)
            ok, options, carry = sm.robot_check(cc, idx, bag.mass, P.plan_vacuum(bag))
            for kk in np.flatnonzero(ok):
                out.append(dict(cand=cc, k=int(kk), options=options[kk], carry=float(carry[kk])))
        if rng is not None and len(out) > 1:
            order = rng.permutation(len(out))
            out = [out[i] for i in order]
        return out[: self.n_leaf]

    def leaf_box(self, lf, sm=None):
        """Box [x1, y1, z1, x2, y2, z2] of a leaf in meters, with y from the -y edge of the section."""
        sm = self.sm if sm is None else sm
        c, k = lf["cand"], lf["k"]
        dx, dy, dz = c["o"]
        bx, by, bz = bottom_center(c, k, sm.res, sm.y0)
        y = by - sm.y0
        return [bx - dx / 2, y - dy / 2, bz, bx + dx / 2, y + dy / 2, bz + dz]

    # ------------------------------------------------------------------ graph
    def obs(self, bag, leaves, valid=None, sm=None):
        """PCT graph of shape (internal + leaves + 1, 9) for bag and its leaves.

        valid: optional boolean mask, leaves where it is False are left out
        (masked after a failed exact check). sm: the map (the live map by
        default)."""
        sm = self.sm if sm is None else sm
        g = np.zeros((self.n_int + self.n_leaf + 1, NODE), np.float32)
        ns = len(self.struct)
        g[:ns] = self.struct
        placed = sm.placed[-(self.n_int - ns) :] if self.n_int > ns else []
        for i, p in enumerate(placed):
            (cx, cy, cz), (sx, sy, sz) = p["center"], p["size"]
            y = cy - sm.y0
            g[ns + i, :6] = (
                np.array([cx - sx / 2, y - sy / 2, cz - sz / 2, cx + sx / 2, y + sy / 2, cz + sz / 2]) * NORM
            )
            g[ns + i, 6] = p["mass"] / MASS_SCALE
            g[ns + i, 8] = 1.0
        o = self.n_int
        for i, lf in enumerate(leaves):
            if valid is not None and not valid[i]:
                continue
            g[o + i, :6] = np.array(self.leaf_box(lf, sm)) * NORM
            g[o + i, 8] = 1.0
        nx = o + self.n_leaf
        g[nx, 0] = bag.mass / MASS_SCALE
        g[nx, 3:6] = np.array(sorted(bag.dims)) * NORM
        g[nx, 8] = 1.0
        return g

    # ------------------------------------------------------------------ place
    def try_leaf(self, bag, lf):
        """Exact arm check of one leaf, then place. Returns the placement
        record or None (failed or out of budget)."""
        sm = self.sm
        opt = arm_clear(sm, lf["cand"], lf["k"], lf["options"], lf["carry"], bag.mass, vacuum=P.plan_vacuum(bag))
        if opt is None:
            return None
        f, bx, by = opt
        return sm.place(
            lf["cand"], lf["k"], bag, dict(face=("side", "top")[f], stand=(bx, by), carry_bottom=lf["carry"])
        )

    def budget_left(self):
        """True while the exact arm check budget of the current bag is not used up."""
        return self.arm.n_checks < self.arm.max_checks
