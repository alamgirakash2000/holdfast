"""Settled poses of placed bags in the planner map (executed runs).

In an executed run a placed bag does not end exactly at its planned pose. The
executor accepts it within 5 cm, and it can move a little more while it
settles or when the next bag is pushed in next to it. A map that kept the
planned pose of every placed bag would no longer match the hold, so the next
carry or slot check could pass while the arm hits a neighbor that has moved.
A real robot cell sees where each bag ended, for example with a depth camera
over the hold. So after every executed placement, after the settle at the end
of the cycle, observe() reads the pose of every bag in the hold and gives the
planner the settled pose of each bag that moved by more than SETTLE_TOL.

A bag that turned by less than TURN_KEEP keeps its planned orientation and
gets the move of its center in x and y. It also keeps its planned height
when it sank by less than SINK_KEEP. The box of a round or soft bag rolls
and sinks by a few mm in the simulation (a golf bag that rolls by 1.4
degrees puts one end of its box 2 cm into the floor), and a top that drops
at one end would let the support rule accept slots that hang over the curved
wall, where bags slide off. A bag that turned more, for example one that
tipped over, gets its full settled pose.

A moved bag keeps its record, with the new center and quaternion, the x
range and cross-section of its box at the new pose, and its outline seen
along x. Then the heightmap is built again from all records, and for a map
with cross-sections (holdfast.planners.core.placements.LeanSectionMap, the
map of HALO) also the boxes. A bag that did not move keeps its planned record
as it is, and when no bag moved the map does not change at all. Kinematic
runs never call this module.
"""

from __future__ import annotations

import math

import numpy as np

from holdfast.planners import heightmap as P

SETTLE_TOL = 0.005  # m, a bag that moved less than this keeps its record
CELL_MARGIN = 0.005  # m, a settled bag covers a cell when it reaches more than this into it
TURN_KEEP = 5.0  # degrees, a bag that turned less keeps its planned orientation
SINK_KEEP = 0.02  # m, a bag that turned less and sank less keeps its planned height

_SIGNS = np.array([[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)])


def _mat(quat) -> np.ndarray:
    """Rotation matrix of a quaternion (w, x, y, z)."""
    import mujoco

    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat, float))
    return R.reshape(3, 3)


def box_corners(center, R, half) -> np.ndarray:
    """The 8 corners, as an (8, 3) array, of a box at center with rotation R
    and half sizes `half` in its own frame."""
    return np.asarray(center, float) + (_SIGNS * np.asarray(half, float)) @ np.asarray(R, float).T


def record_pose(p):
    """Center and rotation of a placed record as the planner holds it."""
    q = p.get("quat")
    if q is None:
        q = P.perm_quat(p["perm"])
    return np.asarray(p["center"], float), _mat(q)


def moved_by(p, center, R, half) -> float:
    """How far (m) the box of record p moved: for each corner of the box at
    the pose of the record, the distance to the nearest corner of the box at
    the new pose (center, R), and the largest of these. Nearest corners make
    the answer the same for poses that differ only by a symmetry of the box."""
    c0, R0 = record_pose(p)
    a = box_corners(c0, R0, half)
    b = box_corners(center, R, half)
    return float(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2).min(axis=1).max())


def turned_by(R0, R1) -> float:
    """Largest angle (degrees) between a box axis at rotation R0 and the same
    axis at R1, up to the sign of the axis, so a half turn that leaves the box
    as it was counts as no turn."""
    c = np.abs(np.sum(np.asarray(R0) * np.asarray(R1), axis=0))
    return float(np.degrees(np.arccos(np.clip(c, 0.0, 1.0))).max())


def _hull(pts) -> np.ndarray:
    """Convex hull of 2D points, counterclockwise (monotone chain)."""
    pts = sorted({(round(float(x), 9), round(float(y), 9)) for x, y in pts})
    if len(pts) <= 2:
        return np.array(pts, float)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1], float)


def settle_record(p, center, quat, half):
    """Put the settled pose (center in m, quat, box half sizes) into record p:
    center, quat, x range, bottom height, outline seen along x and
    cross-section corners. The record keeps its planned center under
    planned_center (the first time only) and gets settled = True."""
    R = _mat(quat)
    pts = box_corners(center, R, half)
    p.setdefault("planned_center", tuple(float(v) for v in p["center"]))
    p["center"] = tuple(float(v) for v in center)
    p["quat"] = [float(v) for v in quat]
    p["x_lo"], p["x_hi"] = float(pts[:, 0].min()), float(pts[:, 0].max())
    p["zb"] = float(pts[:, 2].min())
    # the outline of the box seen along x, for the heightmap
    p["hull"] = _hull(pts[:, 1:]).tolist()
    # the cross-section for the boxes of a lean map: the box seen along its own
    # axis that lies closest to x, as 4 corners in the order of lean_section
    ax = int(np.argmax(np.abs(R[0])))
    u, v = [i for i in range(3) if i != ax]
    c = np.asarray(center, float)[1:]
    eu, ev = R[1:, u] * half[u], R[1:, v] * half[v]
    p["corners"] = [
        list(map(float, c - eu - ev)),
        list(map(float, c + eu - ev)),
        list(map(float, c + eu + ev)),
        list(map(float, c - eu + ev)),
    ]
    p["settled"] = True


def _paint(sm, H, p):
    """Raise the heightmap H to the top of record p, exactly as the planner
    wrote it for a planned record (SectionMap.place, LeanSectionMap.place_lean),
    and from the outline at the settled pose for a settled record."""
    r = sm.res
    if not p.get("settled") and not p.get("lean"):
        i, j, a, b = (int(x) for x in p["cell"])
        H[i : i + a, j : j + b] = np.maximum(H[i : i + a, j : j + b], float(p["zb"]) + float(p["size"][2]))
        return
    from holdfast.planners.core.placements import slab_zrange

    if p.get("settled"):
        poly = np.asarray(p["hull"], float)
        m = CELL_MARGIN
    else:
        poly = np.asarray(p["corners"], float)
        m = 0.0
    if m:
        i0 = int(math.floor((p["x_lo"] + m) / r))
        i1 = int(math.ceil((p["x_hi"] - m) / r))
    else:
        i0 = int(math.floor(p["x_lo"] / r + 1e-9))
        i1 = int(math.ceil(p["x_hi"] / r - 1e-9))
    i0, i1 = max(0, i0), min(sm.nx, i1)
    ylo, yhi = poly[:, 0].min(), poly[:, 0].max()
    j0 = max(0, int(math.floor((ylo + m - sm.y0) / r)))
    j1 = min(sm.ny, int(math.ceil((yhi - m - sm.y0) / r)))
    if i1 <= i0:
        return
    for j in range(j0, j1):
        _, zt = slab_zrange(poly, sm.y0 + j * r, sm.y0 + (j + 1) * r)
        if math.isfinite(zt):
            H[i0:i1, j] = np.maximum(H[i0:i1, j], zt)


def rebuild(sm):
    """Build the heightmap again from all records, and for a map with
    cross-sections also the boxes."""
    H = sm.H0.copy()
    for p in sm.placed:
        _paint(sm, H, p)
    sm.H[:] = H
    if hasattr(sm, "_add_box"):
        from holdfast.planners.core import placements as LP

        sm._xr = np.zeros((0, 2))
        sm._cs = np.zeros((0, 4, 2))
        if sm.occ is not None:
            sm.occ = LP.OccupancyGrid(sm.hold)
        for p in sm.placed:
            if p.get("settled"):
                sm._add_box((p["x_lo"], p["x_hi"]), np.asarray(p["corners"], float))
            else:
                sm._add_box(*LP.record_box(p))
    sm._strip = sm._levels = sm._bagH = None


def update_map(sm, poses, tol=SETTLE_TOL):
    """poses: {bag id: (center, quat, dims)} of the bags as they are now.
    Every placed record whose bag moved by more than tol gets its pose, and
    then the map is built again. Returns {bag id: how far it moved} of the
    moved bags (empty when nothing moved and the map is unchanged)."""
    moved = {}
    for p in sm.placed:
        k = int(p["id"])
        if k not in poses:
            continue
        center, quat, dims = poses[k]
        center = np.asarray(center, float)
        half = np.asarray(dims, float) / 2.0
        R1 = _mat(quat)
        d = moved_by(p, center, R1, half)
        if d <= tol:
            continue
        c0, R0 = record_pose(p)
        if turned_by(R0, R1) < TURN_KEEP:
            # a small turn: the planned orientation with the move of the center
            z = c0[2] if c0[2] - SINK_KEEP < center[2] <= c0[2] else center[2]
            center = np.array([center[0], center[1], z])
            quat = p.get("quat") if p.get("quat") is not None else P.perm_quat(p["perm"])
            d = float(np.linalg.norm(center - c0))
            if d <= tol:
                continue
        settle_record(p, center, quat, half)
        moved[k] = d
    if moved:
        rebuild(sm)
    return moved


def scene_poses(scene) -> dict:
    """{bag index: (center, quat, dims)} of every bag in the scene."""
    out = {}
    for k in np.flatnonzero(scene.spawned):
        pos, quat = scene.bag_pose(int(k))
        out[int(k)] = (pos, quat, scene.bags[int(k)].dims)
    return out


def observe(sm, scene, tol=SETTLE_TOL):
    """The settle update of an executed run: the poses of the bags in the
    scene go into the map. Record ids are scene bag indices."""
    return update_map(sm, scene_poses(scene), tol)
