"""Reachable free volume of a heightmap (the L2 score term of holdfast.planners.core.search).

For every 5 cm column of the section map, this module estimates how much free
space above the column a future bag could still use with the robot:

- reach: the base stands on a floor band with its front at most at the first
  occupied row of the band (or right in front of the column if the band is
  free in front of it), and up to 0.7 m further back. The reach table gives
  the highest bag top the arm can serve at that distance and offset, for a
  reference bag (16 kg class, top grip or side grip, whichever reaches
  higher). The column counts up to that height.
- access from the door: if nothing in front of the column (same column, rows
  nearer the door) is higher than the column top plus 2 cm, a bag can slide
  in, and the space counts up to the ceiling less the 5.5 cm carry headroom.
  Otherwise a bag must be lifted over the stack in front, so only a bag lower
  than the ceiling minus that stack minus 8 cm fits.
- size: free height below the smallest bag side (0.20 m) does not count.

The reachable free volume (RFV) is the sum over columns. A placement that
consumes, wastes or blocks reachable space lowers it. The heightmap and the
reach table both use 5 cm cells, so this is a coarse estimate.
"""

from __future__ import annotations

import numpy as np

from holdfast.planners import heightmap as P
from holdfast.robot import reach as R

H_MIN = 0.20  # smallest bag side in the train split (m)
HEADROOM = 0.055  # carry lift 2.5 cm plus the 3 cm ceiling margin
LIFT_HEAD = 0.08  # lift-over: 5 cm over the stack plus 3 cm under the ceiling
TCP_BACK = 0.15  # TCP sits about this far nearer the door than the column center
REF_MASS = 16.0  # mass of the reference bag (kg)
REF_LEVER_TOP = 0.15  # plate to CoM distance of the reference bag, top grip (m)
REF_LEVER_SIDE = 0.25  # the same for the side grip (m)
SIDE_TOP_EXTRA = 0.12  # a side grip holds the bag about this far below its top


def ref_grids(table: R.ReachTable, ref_mass=REF_MASS):
    """Reachable TCP cells of the reference bag, (ok_side, ok_top), each on the
    full table grid (nb, ndx, ny, nz).

    They come from ReachTable.ok, the lookup of the planner, so every rule of
    the table applies: the CoM margin inside the table, the payload envelope
    and the grip rule. The reference bag has no known face or material, so the
    side grip rule takes the smaller plate size and the grip rule takes
    payload.PLAN_VACUUM."""
    by = table.by[:, None, None, None]
    dx = table.dx[None, :, None, None]
    dy = table.y[None, None, :, None]
    z = table.z[None, None, None, :]
    return (table.ok(0, by, dx, dy, z, ref_mass, REF_LEVER_SIDE), table.ok(1, by, dx, dy, z, ref_mass, REF_LEVER_TOP))


class ReachMap:
    """Usable free height per column of a heightmap, with and without the reach of the arm.

    The table U holds, for every base band and every row distance ahead of
    the first occupied row of the band, the highest bag top [m] the arm can
    serve for the reference bag."""

    def __init__(self, sm: P.SectionMap, table: R.ReachTable, ref_mass=REF_MASS):
        """sm: a section map of the hold. table: its reach table. ref_mass: mass of the reference bag [kg]."""
        self.res = sm.res
        self.nx, self.ny = sm.nx, sm.ny
        self.C = sm.C
        self.H0 = sm.H0
        self.bands = sm.bands
        self.bw = sm.bw
        ok_side, ok_top = ref_grids(table, ref_mass)  # (nb, ndx, ny, nz)
        z = table.z
        zt = np.where(ok_top.any(-1), z[np.argmax(np.where(ok_top, np.arange(len(z)), -1), axis=-1)], -np.inf)
        zs = np.where(ok_side.any(-1), z[np.argmax(np.where(ok_side, np.arange(len(z)), -1), axis=-1)], -np.inf)
        hi = np.maximum(zt, zs + SIDE_TOP_EXTRA)  # (nb, ndx, ny)
        hi = np.where(np.isfinite(hi), np.minimum(hi, self.C), 0.0)
        r = self.res
        nb = len(self.bands)
        nd = self.nx + max(P.SETBACKS) + 2
        col_y = sm.col_y(np.arange(self.ny))
        T = np.zeros((nb, nd, self.ny))
        d = np.arange(nd)
        for b in range(nb):
            by = sm.band_y[b]
            ib = int(table.base_slice(by))
            dx = (d + 0.5) * r - TCP_BACK + sm.base_len / 2.0
            ix, okx = table._idx(table.dx, dx)
            iy, oky = table._idx(table.y, col_y - by)
            T[b] = np.where(okx[:, None] & oky[None, :], hi[ib][ix[:, None], iy[None, :]], 0.0)
        U = np.zeros((nb, self.nx + 1, self.ny))
        for s in P.SETBACKS:
            U = np.maximum(U, T[:, s : s + self.nx + 1, :])
        self.U = U
        self.rows = np.arange(self.nx)

    def first_rows(self, H):
        """First occupied row of each base band of heightmap H (nx when the band is free)."""
        occ = H > self.H0 + 1e-6
        first = np.where(occ.any(axis=0), occ.argmax(axis=0), self.nx)
        # same as heightmap.SectionMap._strip_tables: first occupied row of each base band
        csum = np.lib.stride_tricks.sliding_window_view(first, self.bw)
        return csum.min(axis=1)[self.bands]

    def reach_hi(self, H):
        """Highest bag top [m] the arm can serve per column (nx, ny) of heightmap H, over all base bands."""
        xf = self.first_rows(H)  # (nb,)
        dd = np.clip(self.rows[None, :] - xf[:, None], 0, self.nx)  # (nb, nx)
        nb = len(self.bands)
        vals = self.U[np.arange(nb)[:, None], dd, :]  # (nb, nx, ny)
        return vals.max(axis=0)

    def free(self, H, reach=True):
        """Usable free height per column (nx, ny). With reach=False the arm
        limit is left out (door access, headroom and size rules only)."""
        hi = self.reach_hi(H) if reach else np.full(H.shape, self.C)
        front = np.empty_like(H)
        front[0] = H[0]
        front[1:] = np.maximum.accumulate(H[:-1], axis=0)
        front = np.maximum(front, H)
        top = np.minimum(self.C - HEADROOM, hi)
        lift = front > H + 0.02
        top = np.where(lift, np.minimum(top, H + (self.C - LIFT_HEAD - front)), top)
        f = top - H
        return np.where(f >= H_MIN, f, 0.0)

    def rfv(self, H):
        """Reachable free volume of heightmap H [m^3]."""
        return float(self.free(H).sum() * self.res * self.res)


ARM_CELLS = int((1.60 - 0.475 + TCP_BACK) / 0.05)  # deepest TCP row ahead of the base front
ROUTE_AREA = 0.05  # m^2, about the footprint of the smallest bag


def usable_floor(free, cells=(4, 6)):
    """Free floor cells that lie inside a free window of the smallest bag
    footprint (0.20 m by 0.30 m, either way round). Narrow gaps between bags
    do not count. free is a boolean (nx, ny) map of free floor cells and
    cells the footprint in cells."""
    from holdfast.planners.heightmap import window_max

    nx, ny = free.shape
    out = np.zeros_like(free)
    blocked = (~free).astype(np.int8)
    for a, b in (cells, cells[::-1]):
        if a > nx or b > ny:
            continue
        ok = window_max(window_max(blocked, a, 0), b, 1) == 0
        for di in range(a):
            for dj in range(b):
                out[di : di + ok.shape[0], dj : dj + ok.shape[1]] |= ok
    return out


def access_metrics(rm: ReachMap, H):
    """Future accessibility of one heightmap.

    rfv: reachable free volume (m^3).
    sealed: free volume that the robot can no longer reach, that is usable
    free volume (door access, headroom and size rules) that no base pose can
    serve with the arm (m^3).
    floor_sealed: free floor (flat floor cells with nothing on them) that the
    base cannot drive onto, because every base band over it is blocked nearer
    the door, and that the arm cannot reach from where the base can get (m^2).
    route_ok: floor_sealed is below the footprint of the smallest bag. In the
    planners of this package the base only stands in front of the first bag
    of its band, so the way back to the door is always free. What a placement
    can break is the way in to free floor that is still empty.
    """
    f_reach = rm.free(H)
    f_all = rm.free(H, reach=False)
    r2 = rm.res * rm.res
    rfv = float(f_reach.sum() * r2)
    fv = float(f_all.sum() * r2)
    xf = rm.first_rows(H)
    limit = np.full(rm.ny, -1)
    for b, j0 in enumerate(rm.bands):
        limit[j0 : j0 + rm.bw] = np.maximum(limit[j0 : j0 + rm.bw], xf[b])
    floor = usable_floor((rm.H0 <= 1e-9) & (H <= rm.H0 + 1e-6))
    rows = np.arange(rm.nx)[:, None]
    sealed_floor = floor & (limit[None, :] >= 0) & (rows >= limit[None, :] + ARM_CELLS)
    floor_sealed = float(sealed_floor.sum() * r2)
    return dict(rfv=rfv, sealed=max(fv - rfv, 0.0), floor_sealed=floor_sealed, route_ok=bool(floor_sealed < ROUTE_AREA))
