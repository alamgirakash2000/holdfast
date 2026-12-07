"""Lean-to-wall placements for the curved lower side walls of the hold.

Real ramp handlers lean bags against the slanted lower side walls, so that the
space over the walls does not stay empty. This module adds these placements
next to the axis-aligned placements of holdfast.planners.heightmap.

Geometry. Every bag in the load keeps one box axis along the hold axis x, both
axis-aligned bags and leaning bags, because a lean only rolls the bag about x.
So every bag is a prism along x with a rectangle as its cross-section in the
y-z plane, and all the checks below are exact 2D checks on these rectangles
plus intervals along x.

A leaning bag has one face flat against the wall. The wall of the model is a
polygon (the hold model of holdfast.hold.specs uses five segments per side),
and a flat face longer than a segment cannot follow it. So the face lies on a chord of the wall chain: its
lower outer edge c0 sits on the wall at arc length s from the floor edge, and
its upper outer edge c1 sits on the wall further up, at the distance u (the
bag side along the wall). The roll of the bag is the slope of this chord,
which is the local wall slope over the length of the bag. The face stays
LEAN_GAP inboard of the chord. For a given orientation and side, s alone fixes
the cross-section, and the hold is convex, so the bag is inside the hold when
its two inner corners are.

Placement. The robot slides a bag in from the door along +x at its final
cross-section. It stops at the first bag whose cross-section overlaps its own
(or at the end wall), which gives the deepest x for each s. After the release
it slides down the wall, so a candidate is a pose where it rests: s = 0 (its
lower edge in the corner of the floor and the wall), or a pose where a bag in
its own x range blocks it 1 cm lower down the wall.

Occupancy. The 5 cm heightmap of the planner starts each wall column at the
height where the wall reaches its outer edge, so it cannot hold a bag that
lies flat on the wall. Leaning bags therefore use the exact cross-sections,
and after a placement the heightmap cell takes the top of the bag over the
cell. OccupancyGrid keeps a fine voxel grid (1 cm in y and z) of the whole
section for the fill and void accounting over the walls.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from holdfast.hold.specs import HOLDS, HoldSpec
from holdfast.planners import heightmap as P

RES = P.RES
LEAN_GAP = 0.004  # face to wall chord (m)
CLEAR = 0.003  # free gap needed between two cross-sections (m)
DS = 0.02  # step of the wall arc length s (m), refined by bisection
CEIL_MARGIN = 0.01  # free gap under the ceiling (m)
WALL_MARGIN = 0.005  # inner corners stay this far inside the walls (m)
CONTACT_TOL = 0.025  # a corner within this of a supporting bag counts as a contact (m)
MIN_STACK_Z = 0.05  # "stack" mode: lowest point of a leaning bag at least this high (m)


def check_hold(hold) -> str:
    """Return the name of a registered hold, given a name or a HoldSpec. Raises KeyError for an unknown hold."""
    name = hold if isinstance(hold, str) else getattr(hold, "name", str(hold))
    if name not in HOLDS:
        raise KeyError(f"unknown hold {name!r}")
    return name


# ---------------------------------------------------------------------- small math
def rot_x(phi: float) -> np.ndarray:
    """Rotation matrix about +x by the angle phi [rad]."""
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def perm_mat(perm) -> np.ndarray:
    """Rotation matrix of heightmap.perm_quat (bag axis perm[k] along world axis k)."""
    R = np.zeros((3, 3))
    for k, p in enumerate(perm):
        R[k, p] = 1.0
    if np.linalg.det(R) < 0:
        R[2, :] *= -1.0
    return R


def mat_quat(R) -> np.ndarray:
    """Quaternion (w, x, y, z) of the rotation matrix R."""
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(-1))
    return q


def rect_corners(y0, y1, z0, z1) -> np.ndarray:
    """Axis-aligned rectangle with the corner order the SAT test expects
    (edge 0-1 and edge 0-3 are the two axes)."""
    return np.array([[y0, z0], [y1, z0], [y1, z1], [y0, z1]], float)


def _sat_pairs(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Separating axis test for matched pairs of rectangles (M, 4, 2)."""
    ax = np.concatenate(
        [
            np.stack([A[:, 1] - A[:, 0], A[:, 3] - A[:, 0]], axis=1),
            np.stack([B[:, 1] - B[:, 0], B[:, 3] - B[:, 0]], axis=1),
        ],
        axis=1,
    )
    ax /= np.linalg.norm(ax, axis=-1, keepdims=True)
    pA = np.einsum("mck,mak->mac", A, ax)
    pB = np.einsum("mck,mak->mac", B, ax)
    d = np.minimum(pA.max(-1), pB.max(-1)) - np.maximum(pA.min(-1), pB.min(-1))
    return d.min(-1)


def sat_depth(A: np.ndarray, B: np.ndarray, margin: float = CLEAR) -> np.ndarray:
    """Overlap depth of rectangles A (S, 4, 2) with rectangles B (N, 4, 2).

    Separating axis test on the two edge normals of each rectangle. Returns
    (S, N): the smallest overlap over the four axes, so a value of zero or
    less means the rectangles are apart. Pairs whose bounding boxes are
    more than `margin` apart skip the test and get -1."""
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if A.ndim == 2:
        A = A[None]
    out = np.full((len(A), len(B)), -1.0)
    if len(B) == 0 or len(A) == 0:
        return out
    alo, ahi = A.min(axis=1), A.max(axis=1)
    blo, bhi = B.min(axis=1), B.max(axis=1)
    near = ((alo[:, None, :] <= bhi[None] + margin) & (ahi[:, None, :] >= blo[None] - margin)).all(-1)
    ia, ib = np.nonzero(near)
    if ia.size:
        out[ia, ib] = _sat_pairs(A[ia], B[ib])
    return out


def slab_zrange(corners, ya, yb):
    """Lowest and highest z of a convex polygon over the slab ya <= y <= yb
    (nan, nan if the polygon misses the slab)."""
    c = np.asarray(corners, float)
    pts = [p for p in c if ya - 1e-12 <= p[0] <= yb + 1e-12]
    n = len(c)
    for k in range(n):
        p, q = c[k], c[(k + 1) % n]
        for yy in (ya, yb):
            if (p[0] - yy) * (q[0] - yy) < 0:
                t = (yy - p[0]) / (q[0] - p[0])
                pts.append(p + t * (q - p))
    if not pts:
        return math.nan, math.nan
    z = np.array([p[1] for p in pts])
    return float(z.min()), float(z.max())


def point_rect_dist(p, corners) -> float:
    """Distance from a 2D point to a rectangle given by its corners (0 inside)."""
    c = np.asarray(corners, float)
    o = c[0]
    e1 = c[1] - c[0]
    e2 = c[3] - c[0]
    l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2)
    d = np.asarray(p, float) - o
    a = d @ (e1 / l1)
    b = d @ (e2 / l2)
    da = max(0.0, -a, a - l1)
    db = max(0.0, -b, b - l2)
    return math.hypot(da, db)


def point_seg_dist(p, a, b) -> float:
    """Distance from a 2D point p to the segment from a to b."""
    p, a, b = (np.asarray(v, float) for v in (p, a, b))
    ab = b - a
    t = float(np.clip((p - a) @ ab / max(ab @ ab, 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


# ---------------------------------------------------------------------- wall chain
class WallChain:
    """The right (+y) side wall of a hold as a polyline from the floor edge to
    the ceiling corner. The left wall is its mirror image."""

    def __init__(self, hold: HoldSpec):
        """Build the chain from the right wall points (y, z) of the hold."""
        self.hold = hold
        self.pts = np.asarray(hold.right_wall, float)
        seg = np.diff(self.pts, axis=0)
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.dirs = seg / self.seg_len[:, None]
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.total = float(self.cum[-1])
        self.slopes = np.degrees(np.arctan2(seg[:, 1], seg[:, 0]))

    def seg_index(self, s):
        """Index of the wall segment at arc length s [m] from the floor edge (clipped to the chain)."""
        k = np.searchsorted(self.cum, np.asarray(s, float), side="right") - 1
        return np.clip(k, 0, len(self.seg_len) - 1)

    def point(self, s):
        """Point (y, z) on the chain at arc length s [m] from the floor edge."""
        s = np.asarray(s, float)
        k = self.seg_index(s)
        t = s - self.cum[k]
        return self.pts[k] + t[..., None] * self.dirs[k]

    def chord_end(self, s, u):
        """For each s, the point on the chain above point(s) at straight
        distance u. NaN where the chain ends first."""
        s = np.atleast_1d(np.asarray(s, float))
        p0 = self.point(s)
        k0 = self.seg_index(s)
        out = np.full((len(s), 2), np.nan)
        done = np.zeros(len(s), bool)
        for k in range(len(self.seg_len)):
            act = (~done) & (k0 <= k)
            if not act.any():
                continue
            Pk, dk, Lk = self.pts[k], self.dirs[k], self.seg_len[k]
            w = Pk[None] - p0[act]
            b = w @ dk
            c = (w * w).sum(axis=1) - u * u
            disc = b * b - c
            t = -b + np.sqrt(np.maximum(disc, 0.0))
            t_lo = np.where(k0[act] == k, s[act] - self.cum[k], 0.0)
            good = (disc >= 0) & (t >= t_lo - 1e-9) & (t <= Lk + 1e-9)
            idx = np.flatnonzero(act)[good]
            out[idx] = Pk[None] + t[good, None] * dk[None]
            done[idx] = True
        return out

    def half_width(self, z):
        """Half width of the hold [m] at height z."""
        return np.asarray(self.hold.half_width_at(z), float)


# ---------------------------------------------------------------------- candidates
@dataclass
class LeanCand:
    """A lean-to-wall pose of one bag (see the module docstring for the geometry)."""

    perm: tuple  # orientation before the roll (heightmap.orientations convention)
    size: tuple  # (ex, u, v): along x, along the wall, into the hold
    side: int  # +1 right (+y) wall, -1 left wall
    s: float  # arc length of the lower outer edge along the wall chain (m)
    phi: float  # roll about +x (rad)
    corners: np.ndarray  # (4, 2) cross-section [c0, c1, c3, c2]
    x_far: float  # deep face x
    z_low: float  # lowest point
    z_top: float  # highest point
    center: np.ndarray  # (3,) box center
    on_floor: bool  # rests in the corner of the floor and the wall
    supports: tuple  # placed indices it rests on
    stable: bool  # kinematic tipping rule (see lean_candidates)
    com_margin: float  # COM outboard of the innermost support (m), positive is stable

    @property
    def ex(self):
        """Bag length along x [m]."""
        return self.size[0]

    @property
    def x_near(self):
        """x of the door-facing face [m]."""
        return self.x_far - self.size[0]

    @property
    def lean_deg(self):
        """Lean angle in degrees (the absolute roll)."""
        return abs(math.degrees(self.phi))

    def quat(self) -> np.ndarray:
        """Quaternion of the bag body: the orientation perm, then the roll about +x."""
        return mat_quat(rot_x(self.phi) @ perm_mat(self.perm))

    def aabb(self):
        """Axis-aligned bounding box (lo, hi) of the pose, each (x, y, z) in meters."""
        lo = np.array([self.x_near, self.corners[:, 0].min(), self.corners[:, 1].min()])
        hi = np.array([self.x_far, self.corners[:, 0].max(), self.corners[:, 1].max()])
        return lo, hi


def lean_section(wall: WallChain, s, u, v, side):
    """Cross-sections of a leaning bag for an array of s. Returns corners
    (S, 4, 2), roll angles (S,), the chord ends (S, 2) and a valid mask."""
    s = np.atleast_1d(np.asarray(s, float))
    c0 = wall.point(s)
    c1 = wall.chord_end(s, u)
    ok = np.isfinite(c1[:, 0])
    c1 = np.where(ok[:, None], c1, c0 + np.array([[0.0, u]]))
    e = (c1 - c0) / u
    n = np.stack([-e[:, 1], e[:, 0]], axis=1)  # inward and up for the right wall
    if side < 0:
        c0 = c0 * np.array([-1.0, 1.0])
        c1 = c1 * np.array([-1.0, 1.0])
        e = e * np.array([-1.0, 1.0])
        n = n * np.array([-1.0, 1.0])
    a0 = c0 + LEAN_GAP * n
    a1 = c1 + LEAN_GAP * n
    a2 = a0 + v * n
    a3 = a1 + v * n
    corners = np.stack([a0, a1, a3, a2], axis=1)
    beta = np.arctan2(np.abs(e[:, 1]), np.abs(e[:, 0]))
    phi = beta if side > 0 else -beta
    H = float(wall.hold.height)
    for p in (a2, a3):
        ok &= np.abs(p[:, 0]) <= wall.half_width(p[:, 1]) - WALL_MARGIN
    ok &= corners[:, :, 1].max(axis=1) <= H - CEIL_MARGIN
    ok &= corners[:, :, 1].min(axis=1) >= 0.0
    return corners, phi, c0, ok


# ---------------------------------------------------------------------- occupancy
class OccupancyGrid:
    """Voxel occupancy of one hold section: RES along x, `pix` in y and z.

    A voxel holds the share of its volume that bags fill (x coverage of the
    box times the y-z coverage of its cross-section, from 3 x 3 samples per
    pixel). The inside mask holds the share of each pixel inside the hold
    cross-section. Every bag is a prism along x, so a bag costs one 2D raster.
    """

    def __init__(self, hold: HoldSpec, pix: float = 0.01, sub: int = 3):
        """hold: HoldSpec. pix: pixel size in y and z [m]. sub: coverage samples per pixel side."""
        self.hold = hold
        self.pix = float(pix)
        self.sub = int(sub)
        self.L = float(hold.section_length)
        self.nx = int(math.ceil(self.L / RES - 1e-9))
        self.x_edges = np.minimum(np.arange(self.nx + 1) * RES, self.L)
        half = float(hold.half_width_at(hold.height))
        self.ny = int(math.ceil(2 * half / pix - 1e-9))
        self.nz = int(math.ceil(float(hold.height) / pix - 1e-9))
        self.y0 = -self.ny * pix / 2
        o = (np.arange(sub) + 0.5) / sub
        ys = self.y0 + (np.arange(self.ny)[:, None] + o[None]) * pix  # (ny, sub)
        zs = (np.arange(self.nz)[:, None] + o[None]) * pix  # (nz, sub)
        self._ys, self._zs = ys, zs
        Y = ys[:, None, :, None]
        Z = zs[None, :, None, :]
        hw = np.asarray(hold.half_width_at(np.clip(Z, 0, hold.height)), float)
        inside = (np.abs(Y) <= hw) & (Z <= hold.height)
        self.inside = inside.mean(axis=(2, 3))  # (ny, nz)
        self.fill = np.zeros((self.nx, self.ny, self.nz), np.float32)
        self.cell_vol = RES * pix * pix
        dx = np.diff(self.x_edges)
        self.dx = dx
        self.section_volume = float((self.inside.sum() * pix * pix) * self.L)
        # wall region: outside the vertical planes through the floor edges
        yc = self.y0 + (np.arange(self.ny) + 0.5) * pix
        self.wall_cols = np.abs(yc) > hold.floor_width / 2

    def raster(self, corners) -> np.ndarray:
        """Coverage share (ny, nz) of a convex quad with the SAT corner order."""
        c = np.asarray(corners, float)
        j0 = max(0, int(math.floor((c[:, 0].min() - self.y0) / self.pix)))
        j1 = min(self.ny, int(math.ceil((c[:, 0].max() - self.y0) / self.pix)))
        k0 = max(0, int(math.floor(c[:, 1].min() / self.pix)))
        k1 = min(self.nz, int(math.ceil(c[:, 1].max() / self.pix)))
        out = np.zeros((self.ny, self.nz))
        if j1 <= j0 or k1 <= k0:
            return out
        Y = self._ys[j0:j1][:, None, :, None]
        Z = self._zs[k0:k1][None, :, None, :]
        o = c[0]
        e1, e2 = c[1] - c[0], c[3] - c[0]
        l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2)
        a = ((Y - o[0]) * e1[0] + (Z - o[1]) * e1[1]) / l1
        b = ((Y - o[0]) * e2[0] + (Z - o[1]) * e2[1]) / l2
        hit = (a >= 0) & (a <= l1) & (b >= 0) & (b <= l2)
        out[j0:j1, k0:k1] = hit.mean(axis=(2, 3))
        return out

    def add(self, x_lo, x_hi, corners):
        """Add one bag. Returns the voxel volume it added (m3)."""
        cov = self.raster(corners)
        fx = np.clip(np.minimum(self.x_edges[1:], x_hi) - np.maximum(self.x_edges[:-1], x_lo), 0, None)
        fx = fx / RES
        sel = np.flatnonzero(fx > 0)
        before = float(self.fill[sel].sum())
        self.fill[sel] += (fx[sel, None, None] * cov[None]).astype(np.float32)
        return (float(self.fill[sel].sum()) - before) * self.cell_vol

    def occupied_volume(self) -> float:
        """Sum of the bag volume added to the grid [m^3], without clipping overlaps."""
        return float(self.fill.sum()) * self.cell_vol

    def stats(self) -> dict:
        """Fill and voids, over the whole section and over the wall region."""
        f = np.minimum(self.fill, self.inside[None])
        vol_in = self.inside[None] * self.dx[:, None, None] / RES
        wall = self.wall_cols[None, :, None]
        occ = float(f.sum()) * self.cell_vol
        occ_w = float((f * wall).sum()) * self.cell_vol
        tot_w = float((vol_in * wall).sum()) * self.cell_vol
        # voids under the top of the bags in each (x, y) column count as trapped
        has = self.fill > 1e-3
        top = np.where(has.any(axis=2), self.nz - np.argmax(has[:, :, ::-1], axis=2), 0)
        kk = np.arange(self.nz)[None, None, :]
        under = kk < top[:, :, None]
        trapped = float(((vol_in - f) * under).sum()) * self.cell_vol
        trapped_w = float(((vol_in - f) * under * wall).sum()) * self.cell_vol
        return dict(
            fill=occ / self.section_volume,
            occupied=occ,
            section=self.section_volume,
            wall_region=tot_w,
            wall_fill=occ_w / max(tot_w, 1e-9),
            trapped_void=trapped,
            trapped_void_wall=trapped_w,
        )


# ---------------------------------------------------------------------- section map
def record_box(p):
    """x range and cross-section corners of a placed record."""
    if p.get("lean"):
        return (p["x_lo"], p["x_hi"]), np.asarray(p["corners"], float)
    (cx, cy, cz), (sx, sy, sz) = p["center"], p["size"]
    return (cx - sx / 2, cx + sx / 2), rect_corners(cy - sy / 2, cy + sy / 2, cz - sz / 2, cz + sz / 2)


def record_quat(p) -> np.ndarray:
    """Quaternion of a placed record: its quat when it has one, else the quaternion of its perm."""
    if p.get("quat") is not None:
        return np.asarray(p["quat"], float)
    return P.perm_quat(p["perm"])


class LeanSectionMap(P.SectionMap):
    """SectionMap with exact bag cross-sections, leaning bags and the fine
    occupancy grid. The axis-aligned candidates and robot checks of the
    planner stay unchanged, they see leaning bags through the heightmap."""

    def __init__(self, hold, occupancy: bool = True, **kw):
        """hold: hold name or HoldSpec. occupancy: keep the fine occupancy grid. Other keywords go to SectionMap."""
        check_hold(hold)
        super().__init__(hold, **kw)
        self.wall = WallChain(self.hold)
        self._xr = np.zeros((0, 2))
        self._cs = np.zeros((0, 4, 2))
        self.occ = OccupancyGrid(self.hold) if occupancy else None
        self.n_lean = 0

    # ------------------------------------------------------------------ boxes
    def boxes(self):
        """x ranges (N, 2) and cross-section corners (N, 4, 2) of the placed bags."""
        return self._xr, self._cs

    def _add_box(self, xr, corners):
        self._xr = np.vstack([self._xr, np.asarray(xr, float)[None]])
        self._cs = np.concatenate([self._cs, np.asarray(corners, float)[None]], axis=0)
        if self.occ is not None:
            self.occ.add(xr[0], xr[1], corners)

    def pop_box(self, rec=None):
        """Forget the cross-section of the last placed bag, after its
        placement was undone (an executed run where the robot failed). The
        fine occupancy grid cannot be undone, so a map with one refuses."""
        if self.occ is not None:
            raise RuntimeError("pop_box needs a map without the occupancy grid")
        self._xr = self._xr[:-1]
        self._cs = self._cs[:-1]
        if rec is not None and rec.get("lean"):
            self.n_lean -= 1

    def _invalidate(self):
        self._strip = None
        self._levels = None
        self._bagH = None

    def seat_x(self, x_near, y_lo, y_hi, z_lo, z_hi, dx, window_far):
        """Push to seat with exact cross-sections, so leaning bags count."""
        x_far = min(self.L, window_far + self.res)
        xr, cs = self.boxes()
        if len(xr):
            me = rect_corners(y_lo, y_hi, z_lo, z_hi)
            dep = sat_depth(me[None], cs)[0]
            hit = (dep > 1e-3) & (xr[:, 0] >= x_near + dx - 1e-6)
            if hit.any():
                x_far = min(x_far, float(xr[hit, 0].min()))
        return max(x_far, x_near + dx)

    def place(self, cand, k, bag, extra=None):
        """Place an axis-aligned bag as SectionMap.place does, keep its exact cross-section and return its record."""
        rec = super().place(cand, k, bag, extra)
        rec["lean"] = False
        rec["soft"] = bag.softness == "soft"
        xr, cs = record_box(rec)
        self._add_box(xr, cs)
        return rec

    # ------------------------------------------------------------------ lean
    def lean_candidates(self, dims, mode: str = "all", stable_only: bool = True, rigid_support: bool = False):
        """All resting lean-to-wall poses for a bag.

        mode "all" allows every rest, "stack" only rests whose lowest point is
        at least MIN_STACK_Z high (the voids over a stack edge), and "floor"
        only the rest in the corner of the floor and the wall. With
        rigid_support a pose may not rest on a soft bag (duffel, backpack),
        because those squash by up to 3 cm and a column of bags leaning on the
        wall above them then slides down."""
        out = []
        xr, cs = self.boxes()
        L = self.L
        for o, perm in P.orientations(dims):
            ex, u, v = o
            if ex > L or u < 0.10 or v < 0.10:
                continue
            s = np.arange(0.0, self.wall.total, DS)
            for side in (1, -1):
                corners, phi, c0, ok = lean_section(self.wall, s, u, v, side)
                if not ok.any():
                    continue
                if len(xr):
                    blk = sat_depth(corners, cs) > -CLEAR  # (S, N)
                    xfar = np.where(blk, xr[None, :, 0], L).min(axis=1)
                    xfar = np.minimum(xfar, L)
                    xa = xfar - ex
                    xov = (xr[None, :, 0] < xfar[:, None] - 1e-6) & (xr[None, :, 1] > xa[:, None] + 1e-6)
                    rest = np.zeros(len(s), bool)
                    rest[1:] = (blk[:-1] & xov[1:]).any(axis=1)
                else:
                    blk = np.zeros((len(s), 0), bool)
                    xfar = np.full(len(s), L)
                    xa = xfar - ex
                    xov = np.zeros((len(s), 0), bool)
                    rest = np.zeros(len(s), bool)
                rest[0] = True
                good = rest & ok & (xa >= -1e-9)
                zlow = corners[:, :, 1].min(axis=1)
                if mode == "stack":
                    good &= zlow >= MIN_STACK_Z
                elif mode == "floor":
                    good &= np.arange(len(s)) == 0
                for i in np.flatnonzero(good):
                    sup = tuple(int(b) for b in np.flatnonzero(blk[i - 1] & xov[i])) if i > 0 else ()
                    lc = self._make_lean(
                        perm, o, side, float(s[i]), float(phi[i]), corners[i], float(xfar[i]), i == 0, sup
                    )
                    if stable_only and not lc.stable:
                        continue
                    if rigid_support and any(self.placed[b].get("soft") for b in sup):
                        continue
                    out.append(lc)
        return out

    def _make_lean(self, perm, o, side, s, phi, corners, xfar, on_floor, sup):
        ex, u, v = o
        cyz = corners.mean(axis=0)
        center = np.array([xfar - ex / 2, cyz[0], cyz[1]])
        a0, a1, a3, a2 = corners
        # Contacts that carry the bag from below: the floor corner, or corners
        # of a supporting bag on the lower end face, or the inner lower corner
        # on a supporting bag. The bag tips inward (away from the wall) if its
        # center of mass is inboard of the innermost contact.
        pts = []
        if on_floor:
            pts.append(a0)
        _, cs = self.boxes()
        for b in sup:
            rb = cs[b]
            for p in (a0, a2):
                if point_rect_dist(p, rb) <= CONTACT_TOL:
                    pts.append(p)
            for q in rb:
                if point_seg_dist(q, a0, a2) <= CONTACT_TOL:
                    pts.append(q)
        if pts:
            ys = np.array([p[0] for p in pts])
            inner = ys.min() if side > 0 else ys.max()
            margin = float((cyz[0] - inner) * side)
        else:
            margin = -1.0
        return LeanCand(
            perm=tuple(int(p) for p in perm),
            size=(float(ex), float(u), float(v)),
            side=int(side),
            s=s,
            phi=phi,
            corners=corners.copy(),
            x_far=xfar,
            z_low=float(corners[:, 1].min()),
            z_top=float(corners[:, 1].max()),
            center=center,
            on_floor=bool(on_floor),
            supports=sup,
            stable=bool(margin > 0.0),
            com_margin=margin,
        )

    def refine(self, lc: LeanCand) -> LeanCand:
        """Lower a chosen lean pose by bisection (to about 1 mm of s) onto
        what carries it, keeping its x range."""
        if lc.on_floor or lc.s <= 0:
            return lc
        xr, cs = self.boxes()
        lo, hi = max(0.0, lc.s - DS), lc.s
        xa, xb = lc.x_near, lc.x_far
        inx = (xr[:, 0] < xb - 1e-6) & (xr[:, 1] > xa + 1e-6)
        for _ in range(5):
            mid = 0.5 * (lo + hi)
            corners, phi, _, ok = lean_section(self.wall, [mid], lc.size[1], lc.size[2], lc.side)
            dep = sat_depth(corners, cs[inx])[0] if inx.any() else np.zeros(0)
            if ok[0] and not (dep > -CLEAR).any():
                hi = mid
            else:
                lo = mid
        if hi == lc.s:
            return lc
        corners, phi, _, _ = lean_section(self.wall, [hi], lc.size[1], lc.size[2], lc.side)
        new = self._make_lean(lc.perm, lc.size, lc.side, hi, float(phi[0]), corners[0], lc.x_far, False, lc.supports)
        return new if new.stable or not lc.stable else lc

    def cells_of(self, lc: LeanCand):
        """Rows, columns and per-column top and bottom of a lean pose on the heightmap."""
        r = self.res
        i0 = max(0, int(math.floor(lc.x_near / r + 1e-9)))
        i1 = min(self.nx, int(math.ceil(lc.x_far / r - 1e-9)))
        ylo, yhi = lc.corners[:, 0].min(), lc.corners[:, 0].max()
        j0 = max(0, int(math.floor((ylo - self.y0) / r)))
        j1 = min(self.ny, int(math.ceil((yhi - self.y0) / r)))
        js, tops, lows = [], [], []
        for j in range(j0, j1):
            a, b = self.y0 + j * r, self.y0 + (j + 1) * r
            zl, zt = slab_zrange(lc.corners, a, b)
            if math.isfinite(zt):
                js.append(j)
                tops.append(zt)
                lows.append(zl)
        return i0, i1, np.array(js, int), np.array(tops), np.array(lows)

    def place_lean(self, lc: LeanCand, bag, extra=None):
        """Place a bag in lean pose lc and return its record.

        The heightmap cells under the bag take its top, and the map keeps its
        exact cross-section. extra holds more record entries (grip, stand)."""
        i0, i1, js, tops, lows = self.cells_of(lc)
        if len(js):
            self.H[i0:i1, js] = np.maximum(self.H[i0:i1, js], tops[None, :])
        self._invalidate()
        rec = dict(
            id=int(bag.uid),
            kind=bag.kind,
            mass=float(bag.mass),
            size=tuple(lc.size),
            perm=tuple(lc.perm),
            center=tuple(float(c) for c in lc.center),
            seat=0.0,
            cell=(i0, int(js.min()) if len(js) else 0, i1 - i0, len(js)),
            zb=lc.z_low,
            front=0.0,
            lean=True,
            side=lc.side,
            s=lc.s,
            phi=lc.phi,
            lean_deg=lc.lean_deg,
            quat=[float(q) for q in lc.quat()],
            corners=lc.corners.tolist(),
            x_lo=lc.x_near,
            x_hi=lc.x_far,
            on_floor=lc.on_floor,
            com_margin=lc.com_margin,
            soft=bag.softness == "soft",
        )
        if extra:
            rec.update(extra)
        self.placed.append(rec)
        self.n_lean += 1
        self._add_box((lc.x_near, lc.x_far), lc.corners)
        return rec


# ---------------------------------------------------------------------- scoring
def lean_depth_gap(sm: P.SectionMap, x_far):
    """Gap in whole cells between the far face x_far [m] and the end of the map."""
    return np.maximum(np.floor((sm.nx * sm.res - np.asarray(x_far, float)) / sm.res + 1e-6), 0)


def lean_scores(name, lcs, sm: LeanSectionMap):
    """Scores of lean candidates lcs for the heuristic name, on the scale of heightmap.scores (lower wins)."""
    if not lcs:
        return np.zeros(0)
    xf = np.array([c.x_far for c in lcs])
    gap = lean_depth_gap(sm, xf)
    zcm = np.round(np.array([c.z_low for c in lcs]) * 100)
    J = np.array([max(0, int(math.floor((c.corners[:, 0].min() - sm.y0) / sm.res))) for c in lcs])
    if name == "FAR2NEAR":
        return gap * 1e6 + zcm * 1e3
    if name == "DBL":
        return gap * 1e6 + zcm * 1e3 + J
    if name == "BLD":
        return zcm * 1e6 + gap * 1e3 + J
    if name == "WALL":
        return (gap // 12) * 1e9 + zcm * 1e6 + gap * 1e3 + J
    if name == "HM":
        dH = []
        for c in lcs:
            i0, i1, js, tops, _ = sm.cells_of(c)
            dH.append(float((np.maximum(tops[None, :] - sm.H[i0:i1, js], 0)).sum()) if len(js) else 0.0)
        return np.array(dH) + 1e-4 * gap + 1e-6 * J
    raise ValueError(name)


# ---------------------------------------------------------------------- robot
def lean_grip(lc: LeanCand):
    """The rolled side grip of the executor for a lean pose (executor._geometry):
    the plate grips the door-facing face of the bag as it lies flat on the belt
    (grip_geometry of the side grip for the size before the roll), and the
    carry turns it about its normal by the roll. Returns the plate at the pick,
    the rolled plate, the TCP at the final pose, the CoM in the tool frame and
    the half size of the CoM box in the tool frame."""
    from holdfast.robot import payload as PL

    size = tuple(float(v) for v in lc.size)
    mat0, tcp_rel, com = P.grip_geometry("side", size)
    Rr = rot_x(lc.phi)
    tcp = np.asarray(lc.center, float) + Rr @ (np.asarray(tcp_rel, float) - np.array([0.0, 0.0, size[2] / 2]))
    return mat0, Rr @ mat0, tcp, com, PL.com_half_tool(mat0, size)


# The lean rule (lean_bag_ok). A floor corner lean pose stays leaned only when
# the center of mass sits outboard of the lower edge that carries the bag. The
# rule takes the worst CoM in the CoM box (payload.com_half_tool), because the
# planner does not know the true CoM. Cartons and golf bags never lean. Soft
# bags (duffels, backpacks) do not lean either: on the slanted wall their soft
# contact creeps, by 3 to 6 cm in 60 s and still growing, into the slots of
# the bags next to them. Rigid bags stay within 4 mm.
LEAN_NO_KINDS = ("carton", "golf")
LEAN_MIN_MARGIN = 0.0  # m, least CoM margin over the worst CoM of the box


def lean_com_margin(bag, lc: LeanCand) -> float:
    """CoM margin of a lean pose for the worst CoM in the CoM box of
    payload.com_half_tool (COM_REL of each side plus COM_ABS around the box
    center): com_margin minus the largest inward shift of the CoM."""
    from holdfast.robot import payload as PL

    Rm = rot_x(lc.phi) @ perm_mat(lc.perm)
    half = PL.COM_REL * np.asarray(bag.dims, float) + PL.COM_ABS
    return float(lc.com_margin - np.abs(Rm[1, :]) @ half)


def lean_bag_ok(bag, lc: LeanCand, min_margin: float = LEAN_MIN_MARGIN) -> bool:
    """True when a lean pose suits the bag: a rigid bag that is not a carton
    or a golf bag, and the CoM margin at the worst CoM of the box is at least
    min_margin [m]. In executed tests every pose whose true CoM sat inboard
    of the edge fell over or slid, and leaned soft bags crept down the wall."""
    if bag.kind in LEAN_NO_KINDS or bag.softness != "rigid":
        return False
    return lean_com_margin(bag, lc) >= min_margin - 1e-9


class LeanArmChecker(P.ArmChecker):
    """ArmChecker for a side grip on a rolled bag: the plate presses on the
    door-facing face, whose normal stays +x, and is turned about its normal by
    the roll. That changes only wrist 3, so the reach table of the side grip
    holds, and the exact IK check uses the rolled plate.

    With lean_cycle on, clear_lean follows the real lean cycle of the
    executor (see _clear_lean_cycle). HALO turns it on (HaloConfig.lean_check)."""

    lean_cycle = False

    def _lean_lift_ok(self, by, tcp_c, mat0, mass, com, q_seed, size, com_half, key, vacuum=None):
        """The lift of the bag from the belt end. The plain checker has no
        lift check. Subclasses that also derive from OracleArmChecker (the
        checker of HALO) check it with the L1 extras."""
        return True

    def _clear_lean_cycle(self, sm, bx, by, lc: LeanCand, mass, vacuum=None):
        """The lean cycle of the executor under the rules of heightmap.ArmChecker.

        The grip is the rolled side grip of executor._geometry (lean_grip),
        with the TCP where the executor puts it, not at the face center. The
        final pose and the end of the push (OVERSHOOT past it) hold no bag
        weight, as the bag sits on the floor and the wall there. The place
        pose (PUSH back, 4 mm up) and the carry pose (PUSH back, CARRY_LIFT
        up) hold the whole bag with the CoM anywhere in the CoM box, and must
        pass the torque bound, the payload envelope and the grip rule. The
        retreat pose (6 cm back from the end of the push) holds no weight.
        Then the lift from the belt end (_lean_lift_ok)."""
        from holdfast.planners.core.checks import CARRY_LIFT
        from holdfast.robot import reach as R
        from holdfast.sim.executor import OVERSHOOT

        if self.n_checks >= self.max_checks:
            return False
        rc = self.rc
        size = tuple(float(v) for v in lc.size)
        mat0, mat, tcp, com, half = lean_grip(lc)
        # the loaded checks take the bag vacuum times the plate area on the face (as the executor)
        from holdfast.robot import payload as RPL

        tcp_rel0 = P.grip_geometry("side", size)[1]
        vac = (RPL.PLAN_VACUUM if vacuum is None else float(vacuum)) * RPL.contact_frac(mat0, tcp_rel0, size)
        # what the lift at the belt end depends on, with the pick y of the
        # executor (from the bag center)
        tcp_c = tcp + np.array([-P.PUSH - bx, 0.0, CARRY_LIFT])
        tcp_c[1] = float(lc.center[1])
        key = None
        cache = getattr(self, "pick_cache", None)
        if cache is not None and getattr(self, "extras", False):
            key = self.pick_key("side", by, tcp_c, mass, com, size, vacuum)
            if cache.get(key) is False:
                self.n_pick_cached += 1
                return False
        self.n_checks += 1
        rc.data.qpos[rc.base_qadr] = np.array([bx, by, 0.0]) - rc.base_pose0
        dx, dy = tcp[0] - bx, tcp[1] - by
        seeds = []
        q0 = self.table.seed_at("side", by, dx, dy, tcp[2])
        if q0 is not None:
            seeds.append(q0)
        seeds += R.branch_seeds(self.table.seeds["side"], dx, dy)
        seeds = [q for q in seeds if R.in_family(q, dx, dy)]
        box_lo, box_hi = lc.aabb()
        unloaded = [np.array([OVERSHOOT, 0.0, 0.004]), np.array([OVERSHOOT - 0.06, 0.0, 0.004])]
        loaded = [np.array([-P.PUSH, 0.0, 0.004]), np.array([-P.PUSH, 0.0, CARRY_LIFT])]
        lift_failed = False

        def solve(pos, q_from, fx):
            q, err = rc._ik_solve(pos, mat, q_from, 80, 2e-4, 2e-3, 0.03)
            if err[0] > 1e-3 or err[1] > 1e-2 or not R.in_family(q, fx, dy):
                return None
            return q

        for qs in seeds:
            q = solve(tcp, qs, dx)
            if q is None or not self._pose_clear(sm, q, 0.0, com, box_lo, box_hi):
                continue
            ok = True
            for off in unloaded:
                qe = solve(tcp + off, q, dx + off[0])
                if qe is None or not self._pose_clear(sm, qe, 0.0, com, box_lo, box_hi):
                    ok = False
                    break
            qc = q
            for off in loaded if ok else ():
                qc = solve(tcp + off, qc, dx + off[0])
                if qc is None or not self._pose_clear(sm, qc, mass, com, box_lo + off, box_hi + off, half, vac):
                    ok = False
                    break
            if not ok:
                continue
            if key is not None and cache.get(key):
                return True
            okl = self._lean_lift_ok(by, tcp_c, mat0, mass, com, qc, size, half, key, vac)
            rc.data.qpos[rc.base_qadr] = np.array([bx, by, 0.0]) - rc.base_pose0
            if not okl:
                lift_failed = True
                continue
            return True
        if key is not None and lift_failed:
            cache[key] = False
        self.n_fail += 1
        return False

    def clear_lean(self, sm, bx, by, lc: LeanCand, mass, vacuum=None):
        """Exact arm check of lean pose lc with the base at (bx, by).

        With lean_cycle on it is the full lean cycle of the executor
        (_clear_lean_cycle). Otherwise the rolled side grip must pass at the
        final pose and at the carry pose. mass is the bag mass [kg] and vacuum
        the vacuum share of the bag (None for payload.PLAN_VACUUM)."""
        from holdfast.robot import reach as R

        if self.lean_cycle:
            return self._clear_lean_cycle(sm, bx, by, lc, mass, vacuum)
        if self.n_checks >= self.max_checks:
            return False
        self.n_checks += 1
        rc = self.rc
        ex, u, v = lc.size
        mat0, _, _ = P.grip_geometry("side", (ex, u, v))
        mat = rot_x(lc.phi) @ mat0
        # the pull of the plate area on the face (the roll keeps it)
        from holdfast.robot import payload as RPL

        tcp_rel0 = P.grip_geometry("side", (ex, u, v))[1]
        vacuum = (RPL.PLAN_VACUUM if vacuum is None else float(vacuum)) * RPL.contact_frac(mat0, tcp_rel0, (ex, u, v))
        tcp = np.array([lc.x_near, lc.center[1], lc.center[2]])
        com = mat.T @ np.array([ex / 2, 0.0, 0.0])
        rc.data.qpos[rc.base_qadr] = np.array([bx, by, 0.0]) - rc.base_pose0
        dx, dy = tcp[0] - bx, tcp[1] - by
        seeds = []
        q0 = self.table.seed_at("side", by, dx, dy, tcp[2])
        if q0 is not None:
            seeds.append(q0)
        seeds += R.branch_seeds(self.table.seeds["side"], dx, dy)
        seeds = [q for q in seeds if R.in_family(q, dx, dy)]
        box_lo, box_hi = lc.aabb()
        shift = np.array([-P.PUSH, 0.0, 0.025])
        for qs in seeds:
            q, err = rc._ik_solve(tcp, mat, qs, 80, 2e-4, 2e-3, 0.03)
            if err[0] > 1e-3 or err[1] > 1e-2 or not R.in_family(q, dx, dy):
                continue
            if not self._pose_clear(sm, q, mass, com, box_lo, box_hi, None, vacuum):
                continue
            qc, errc = rc._ik_solve(tcp + shift, mat, q, 80, 2e-4, 2e-3, 0.03)
            if errc[0] > 1e-3 or errc[1] > 1e-2 or not R.in_family(qc, dx - P.PUSH, dy):
                continue
            if not self._pose_clear(sm, qc, mass, com, box_lo + shift, box_hi + shift, None, vacuum):
                continue
            return True
        self.n_fail += 1
        return False


def lean_robot_options(sm: LeanSectionMap, lc: LeanCand, mass, lean_cycle: bool = False, vacuum=None):
    """Robot options (face, base x, base y) for one lean pose, best first,
    with the same rules as SectionMap.robot_check for a side grip:
    base on free floor behind the face, the strip in front of the slot no
    higher than the lowest point of the bag plus 2 cm in the base band, the
    reach table at the final pose, at the pre-push pose and on the pad.

    With lean_cycle the table is asked as the executor runs the
    cycle: at the TCP of the rolled grip (lean_grip), with no bag weight at
    the final pose and the vertical plate size for the grip rule."""
    reach = sm.reach
    r = sm.res
    ex, u, v = lc.size
    from holdfast.robot import payload as PL
    from holdfast.robot.payload import gripper_spec

    lean_cycle = bool(lean_cycle)
    plate = gripper_spec().plate_size  # (0.25, 0.20) m for the plate gripper
    if max(u, v) < plate[0] - 1e-9 or min(u, v) < plate[1] - 1e-9:
        return []
    ST, run_band = sm._strip_tables()
    I = max(0, int(math.floor(lc.x_near / r + 1e-9)))
    face_x = lc.x_near
    cy, cz = float(lc.center[1]), float(lc.center[2])
    nb = len(sm.bands)
    setb = np.array(P.SETBACKS)
    xf = np.minimum(I, run_band)[:, None] - setb[None, :]  # (nb, ns)
    base_ok = xf * r >= sm.base_min_front - 1e-9
    if lc.z_low < P.DECK_CLEAR:
        base_ok &= xf * r <= face_x - P.PUSH - 0.02
    bx = xf * r - sm.base_len / 2.0
    by = np.broadcast_to(sm.band_y[:, None], xf.shape)
    rows = np.full(nb, I)
    strip = sm._range_max(ST, rows, sm.bands, sm.bands + sm.bw)[:, None]
    ok = base_ok & (strip <= lc.z_low + sm.tol)
    if not ok.any():
        return []
    m = np.full(xf.shape, mass)
    # the grip rule takes the vacuum of the bag material (heightmap.plan_vacuum)
    kw = dict(vacuum=vacuum)
    if lean_cycle:
        _, _, tcp, _, _ = lean_grip(lc)
        kw = dict(plate_h=PL.plate_h_side((ex, u, v)), **kw)
        for p in (0.0, P.PUSH):
            ok &= reach.ok(
                0,
                by,
                float(tcp[0]) - p - bx,
                float(tcp[1]) - by,
                np.full(xf.shape, float(tcp[2])),
                m if p else np.zeros(xf.shape),
                ex / 2.0,
                **kw,
            )
    else:
        for p in (0.0, P.PUSH):
            ok &= reach.ok(0, by, face_x - p - bx, cy - by, np.full(xf.shape, cz), m, ex / 2.0, **kw)
    side_dz = P.grip_geometry("side", (ex, u, v))[1][2]
    hw_pad = float(sm.hold.half_width_at(P.PAD_TOP))
    y_pick = float(np.clip(cy, -(hw_pad - u / 2 - 0.03), hw_pad - u / 2 - 0.03))
    pk = np.zeros(xf.shape, bool)
    for d in P.PICK_DX:
        pk |= reach.ok(
            0, by, face_x - P.PUSH - bx + d, y_pick - by, np.full(xf.shape, P.PAD_TOP + side_dz), m, ex / 2.0, **kw
        )
    ok &= pk
    cost = np.abs(by - cy) * 100.0 + setb[None, :] * 0.01
    order = np.argsort(np.where(ok, cost, np.inf), axis=None)
    opts, seen = [], set()
    for k in order:
        ib, isb = np.unravel_index(k, ok.shape)
        if not ok[ib, isb]:
            break
        key = round(float(by[ib, isb]), 3)
        if key in seen:
            continue
        seen.add(key)
        opts.append((0, float(bx[ib, isb]), float(by[ib, isb])))
        if len(opts) >= 4:
            break
    return opts


# ---------------------------------------------------------------------- physics
def build_load_scene_any(hold_name: str, placed, bags_by_id, net_on: bool = False, extra=None):
    """A load scene as holdfast.sim.loadcheck.build_load_scene builds it, for records with any roll (record quat).

    The door net collides only with net_on. extra: list of (BagSpec, name)
    for bags parked far away, to be moved in later. Returns (model, data,
    body ids of the placed bags, body ids of the extra bags) when extra is
    given, else (model, data, body ids of the placed bags, geom id of the
    door net)."""
    import mujoco

    from holdfast.bags import add_bag, default_spec
    from holdfast.hold import add_hold
    from holdfast.sim.loadcheck import NET_T

    hold = HOLDS[check_hold(hold_name)]
    spec = default_spec(f"load_{hold_name}")
    add_hold(spec, hold, visual_detail=False, set_visual=False, n_lights=1)
    H = float(hold.height)
    half = float(hold.half_width_at(H)) + 0.05
    net = spec.worldbody.add_geom(
        name="door_net", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-NET_T - 0.002, 0.0, H / 2], size=[NET_T, half, H / 2]
    )
    net.contype = 1 if net_on else 0
    net.conaffinity = 1 if net_on else 0
    net.friction = [0.5, 0.005, 0.0001]
    net.rgba = [0.9, 0.5, 0.1, 0.3]
    names = []
    for k, p in enumerate(placed):
        bag = bags_by_id[p["id"]]
        c = np.asarray(p["center"], float) + np.array([0.0, 0.0, 0.002])
        body = add_bag(spec, bag, f"L{k:03d}", pos=c, quat=record_quat(p), visual=False)
        names.append(body.name)
    extra_names = []
    for k, (bag, nm) in enumerate(extra or []):
        body = add_bag(spec, bag, nm, pos=park_pos(k), visual=False)
        body.gravcomp = 1.0  # parked bags float, and setting body_gravcomp to 0 drops one in
        extra_names.append(body.name)
    model = spec.compile()
    data = mujoco.MjData(model)
    ids = np.array([model.body(n).id for n in names], dtype=int)
    if extra is not None:
        xids = np.array([model.body(n).id for n in extra_names], dtype=int)
        return model, data, ids, xids
    return model, data, ids, model.geom("door_net").id


def park_pos(k: int):
    """Parking spot of extra bag k, far from the hold."""
    return [200.0 + 4.0 * k, 0.0, -50.0]
