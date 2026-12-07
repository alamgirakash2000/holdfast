"""Procedural visual meshes for the bag library.

Every bag lives in its own local frame with the origin at the center of its
bounding box. x runs along the length l (for a suitcase the wheels sit at -x
and the top handle at +x), y runs along the width w and z along the height h
(the thinnest side for suitcases, so a suitcase with identity orientation lies
flat on its back). Each mesh stays inside the box [-l/2, l/2] x [-w/2, w/2] x
[-h/2, h/2], which is also the collision box, so the picture and the physics
agree.

A bag mesh is split into material groups (for example "body", "trim" and
"zip"). Each group becomes one OBJ file with texture coordinates and normals.
Files are cached under assets/bags/meshes: the same shape family, rounded
size, design and recipe version always give the same file name, and the file
is written only once.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh

from holdfast.paths import BAG_ASSETS

MESH_DIR = BAG_ASSETS / "meshes"  # generated on first use (renders only)

# Recipe version, part of every cache key, so a changed recipe writes new files.
MESH_VERSION = 14

# Relative step of the size grid used for caching. Each side is rounded to a log
# grid and the small rest is applied as a mesh scale in `holdfast.bags.build`.
# Shapes with small parts that would look wrong when stretched (wheels on hard
# shells) get a fine grid, plain shapes get a coarse one. With these steps the
# stretch stays under 4 percent for hard shells, 10 percent for soft bags and
# 17 percent for cartons, and the whole cache holds at most about 400 mesh sets.
SIZE_STEP_REL = {"hard": 0.08, "duffel": 0.20, "backpack": 0.20, "golf": 0.15, "carton": 0.35, "child_seat": 0.20}


# ---------------------------------------------------------------------------
# small math helpers
# ---------------------------------------------------------------------------


def _smoothstep(e0, e1, x):
    """Cubic smoothstep from 0 at e0 to 1 at e1 (e1 < e0 gives a falling step)."""
    t = np.clip((np.asarray(x, dtype=float) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _norm(v, axis=-1):
    """Vectors scaled to unit length along axis (zero vectors stay near zero)."""
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(n, 1e-12)


def _vertex_normals(V, F):
    """Unit vertex normals, the area-weighted sum of the adjacent face normals."""
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return _norm(vn)


def _rotation_to(axis_from, axis_to):
    """3x3 rotation matrix that turns axis_from into axis_to (Rodrigues formula)."""
    a = _norm(np.asarray(axis_from, float))
    b = _norm(np.asarray(axis_to, float))
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        perp = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
        v = _norm(np.cross(a, perp))
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        return np.eye(3) + 2 * K @ K
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1.0 / (1.0 + c))


class Mesh:
    """Plain triangle mesh. uv is optional (explicit decal coordinates)."""

    def __init__(self, V, F, uv=None):
        """V: (n, 3) vertices in m, F: (m, 3) vertex indices, uv: optional (n, 2) texture coordinates."""
        self.V = np.asarray(V, dtype=float)
        self.F = np.asarray(F, dtype=np.int64)
        self.uv = None if uv is None else np.asarray(uv, dtype=float)

    def transformed(self, R=None, t=None):
        """New mesh with the vertices rotated by R (3x3) and then moved by t."""
        V = self.V
        if R is not None:
            V = V @ np.asarray(R).T
        if t is not None:
            V = V + np.asarray(t)
        return Mesh(V, self.F.copy(), None if self.uv is None else self.uv.copy())


def _concat(meshes):
    """One mesh from several. UVs are kept only when every part has them."""
    Vs, Fs, UVs, off = [], [], [], 0
    has_uv = all(m.uv is not None for m in meshes)
    for m in meshes:
        Vs.append(m.V)
        Fs.append(m.F + off)
        if has_uv:
            UVs.append(m.uv)
        off += len(m.V)
    return Mesh(np.vstack(Vs), np.vstack(Fs), np.vstack(UVs) if has_uv else None)


# ---------------------------------------------------------------------------
# primitives
# ---------------------------------------------------------------------------


def _axis_coords(H, r, spacing, n_round, extra=()):
    """1D sample positions on [-H, H]: tan spaced in the rounded bands of radius r, about `spacing` apart elsewhere."""
    r = min(r, H)
    inner = H - r
    th = np.linspace(0.0, np.pi / 4.0, n_round + 1)
    band = inner + r * np.tan(th)
    if inner > 1e-6:
        nf = max(2, int(np.ceil(2 * inner / spacing)) + 1)
        flat = np.linspace(-inner, inner, nf)[1:-1]
        extra = [e for e in extra if -inner < e < inner]
        flat = np.unique(np.concatenate([flat, np.asarray(extra, float)])) if len(extra) else flat
        coords = np.concatenate([-band[::-1], flat, band])
    else:
        coords = np.concatenate([-band[::-1], band[1:]])
    return coords


class RoundedBox:
    """Box with ellipsoidal rounding. radii can differ per axis."""

    def __init__(self, half, radii, center=(0.0, 0.0, 0.0)):
        """half: half sizes (m), radii: rounding radius per axis (capped at half), center: box center."""
        self.half = np.asarray(half, float)
        self.radii = np.minimum(np.asarray(radii, float), self.half)
        self.center = np.asarray(center, float)
        self.inner = self.half - self.radii

    def map(self, q):
        """Map points q on the cube surface (half size self.half) to the shape."""
        q = np.atleast_2d(q)
        c = np.clip(q, -self.inner, self.inner)
        d = (q - c) / self.radii
        n = np.linalg.norm(d, axis=1, keepdims=True)
        p = c + self.radii * d / np.maximum(n, 1e-12)
        return p + self.center

    def mesh(self, spacing=(0.02, 0.02, 0.02), n_round=6, extra=((), (), ())):
        """Triangulated cube surface (Q, F) to pass to map().

        spacing: sample distance per axis on the flat parts (m), n_round:
        samples per rounded band, extra: added sample positions per axis.
        Duplicate points on the cube edges are merged.
        """
        coords = [_axis_coords(self.half[i], self.radii[i], spacing[i], n_round, extra[i]) for i in range(3)]
        Qs, Fs, off = [], [], 0
        for a in range(3):
            b, c = (a + 1) % 3, (a + 2) % 3
            cb, cc = coords[b], coords[c]
            nb, nc = len(cb), len(cc)
            B, C = np.meshgrid(cb, cc, indexing="ij")
            for s in (-1.0, 1.0):
                q = np.zeros((nb * nc, 3))
                q[:, a] = s * self.half[a]
                q[:, b] = B.ravel()
                q[:, c] = C.ravel()
                idx = np.arange(nb * nc).reshape(nb, nc)
                v0 = idx[:-1, :-1].ravel()
                v1 = idx[1:, :-1].ravel()
                v2 = idx[1:, 1:].ravel()
                v3 = idx[:-1, 1:].ravel()
                f = np.vstack([np.stack([v0, v1, v2], 1), np.stack([v0, v2, v3], 1)])
                if s < 0:
                    f = f[:, ::-1]
                Qs.append(q)
                Fs.append(f + off)
                off += len(q)
        Q = np.vstack(Qs)
        F = np.vstack(Fs)
        key = np.round(Q * 1e7).astype(np.int64)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inv = inv.ravel()
        Q = Q[first]
        F = inv[F]
        good = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
        F = F[good]
        return Q, F


class SlabBox:
    """Rounded rectangle prism with rounded edges.

    The outline in the xy plane has corner radius `corner`. Every edge that
    meets the top or bottom face (and the corner columns) is rounded with the
    smaller radius `edge`, with a circular profile. This is the Minkowski sum
    of a rounded rectangle prism and a ball of radius `edge`.
    """

    def __init__(self, half, edge, corner, center=(0.0, 0.0, 0.0)):
        """half: half sizes (m), edge: edge radius, corner: corner radius of the xy outline, center: box center."""
        self.half = np.asarray(half, float)
        self.edge = float(min(edge, self.half.min()))
        self.corner = float(np.clip(corner, self.edge, min(self.half[0], self.half[1])))
        self.center = np.asarray(center, float)
        self.ax = self.half[0] - self.edge
        self.ay = self.half[1] - self.edge
        self.az = self.half[2] - self.edge
        self.rc = self.corner - self.edge

    def closest_inner(self, q):
        """Closest point of the inner rounded rectangle prism (the shape shrunk by `edge`) to each point of q."""
        c = np.empty_like(q)
        c[:, 2] = np.clip(q[:, 2], -self.az, self.az)
        x = np.clip(q[:, 0], -self.ax, self.ax)
        y = np.clip(q[:, 1], -self.ay, self.ay)
        if self.rc > 1e-9:
            ccx = np.sign(q[:, 0]) * (self.ax - self.rc)
            ccy = np.sign(q[:, 1]) * (self.ay - self.rc)
            in_corner = (np.abs(q[:, 0]) > self.ax - self.rc) & (np.abs(q[:, 1]) > self.ay - self.rc)
            dx = q[:, 0] - ccx
            dy = q[:, 1] - ccy
            dn = np.hypot(dx, dy)
            out = in_corner & (dn > self.rc)
            x = np.where(out, ccx + self.rc * dx / np.maximum(dn, 1e-12), x)
            y = np.where(out, ccy + self.rc * dy / np.maximum(dn, 1e-12), y)
        c[:, 0] = x
        c[:, 1] = y
        return c

    def map(self, q):
        """Map points q on the cube surface (half size self.half) to the shape."""
        q = np.atleast_2d(q)
        c = self.closest_inner(q)
        d = q - c
        n = np.linalg.norm(d, axis=1, keepdims=True)
        return c + self.edge * d / np.maximum(n, 1e-12) + self.center

    def _coords(self, H, spacing, n_round, corner_pts, extra=()):
        """1D sample positions on [-H, H] with extra samples in the edge bands and the corner columns."""
        e = self.edge
        th = np.linspace(0.0, np.pi / 4.0, n_round + 1)
        band = (H - e) + e * np.tan(th)
        pieces = [band]
        if corner_pts and self.corner > e + 1e-6:
            pieces.append(np.linspace(H - self.corner, H - e, corner_pts + 1)[:-1])
            flat_hi = H - self.corner
        else:
            flat_hi = H - e
        nf = max(2, int(np.ceil(2 * flat_hi / spacing)) + 1)
        flat = np.linspace(-flat_hi, flat_hi, nf)
        pos = np.concatenate(pieces)
        coords = np.concatenate([-pos, pos, flat, np.asarray(extra, float)])
        return np.unique(np.round(coords, 9))

    def mesh(self, spacing=(0.02, 0.02, 0.02), n_round=6, corner_pts=8, extra=((), (), ())):
        """Triangulated cube surface (Q, F) to pass to map(), with corner_pts samples per corner column in x and y."""
        coords = [
            self._coords(self.half[0], spacing[0], n_round, corner_pts, extra[0]),
            self._coords(self.half[1], spacing[1], n_round, corner_pts, extra[1]),
            self._coords(self.half[2], spacing[2], n_round, 0, extra[2]),
        ]
        return _grid_cube(self.half, coords)


def _grid_cube(half, coords):
    """Triangulated cube surface with the given sample positions per axis. Duplicate edge points are merged."""
    Qs, Fs, off = [], [], 0
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        cb, cc = coords[b], coords[c]
        nb, nc = len(cb), len(cc)
        B, C = np.meshgrid(cb, cc, indexing="ij")
        for s in (-1.0, 1.0):
            q = np.zeros((nb * nc, 3))
            q[:, a] = s * half[a]
            q[:, b] = B.ravel()
            q[:, c] = C.ravel()
            idx = np.arange(nb * nc).reshape(nb, nc)
            v0 = idx[:-1, :-1].ravel()
            v1 = idx[1:, :-1].ravel()
            v2 = idx[1:, 1:].ravel()
            v3 = idx[:-1, 1:].ravel()
            f = np.vstack([np.stack([v0, v1, v2], 1), np.stack([v0, v2, v3], 1)])
            if s < 0:
                f = f[:, ::-1]
            Qs.append(q)
            Fs.append(f + off)
            off += len(q)
    Q = np.vstack(Qs)
    F = np.vstack(Fs)
    key = np.round(Q * 1e7).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    Q = Q[first]
    F = inv[F]
    good = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    return Q, F[good]


def rounded_box(center, half, radius, n_round=2, spacing=None):
    """Small rounded box Mesh (for handles, buckles, plates) at center with half sizes half and rounding radius."""
    half = np.asarray(half, float)
    r = np.minimum(np.broadcast_to(np.asarray(radius, float), (3,)), half)
    rb = RoundedBox(half, r, center)
    sp = spacing or tuple(max(h, 1e-3) for h in half)
    Q, F = rb.mesh(spacing=sp, n_round=n_round)
    return Mesh(rb.map(Q), F)


def sweep(path, a, b, n=16, up=None, power=2.0, cap=True):
    """Tube along a 3D path with a superellipse cross-section.

    a is the half size along the frame normal (set by `up`), b along the
    binormal. power = 2 gives an ellipse, larger values give a rounded
    rectangle. a and b can be arrays with one value per path point. Without
    `up` the frame is carried along the path from a start normal. n is the
    number of points per cross-section, cap closes both ends.
    """
    P = np.asarray(path, float)
    N_pts = len(P)
    T = np.gradient(P, axis=0)
    T = _norm(T)
    if up is None:
        ref = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(T[0], ref)) > 0.9:
            ref = np.array([0.0, 1.0, 0.0])
        Nv = np.zeros_like(P)
        n0 = _norm(ref - np.dot(ref, T[0]) * T[0])
        Nv[0] = n0
        for i in range(1, N_pts):
            v = Nv[i - 1] - np.dot(Nv[i - 1], T[i]) * T[i]
            Nv[i] = _norm(v)
    else:
        up = np.broadcast_to(np.asarray(up, float), P.shape)
        Nv = _norm(up - np.sum(up * T, axis=1, keepdims=True) * T)
    Bv = np.cross(T, Nv)
    a = np.broadcast_to(np.asarray(a, float), (N_pts,))
    b = np.broadcast_to(np.asarray(b, float), (N_pts,))
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ct, st = np.cos(th), np.sin(th)
    e = 2.0 / power
    cy = np.sign(ct) * np.abs(ct) ** e
    sz = np.sign(st) * np.abs(st) ** e
    V = (
        P[:, None, :]
        + a[:, None, None] * cy[None, :, None] * Nv[:, None, :]
        + b[:, None, None] * sz[None, :, None] * Bv[:, None, :]
    ).reshape(-1, 3)
    F = []
    for i in range(N_pts - 1):
        for j in range(n):
            j2 = (j + 1) % n
            p0, p1 = i * n + j, i * n + j2
            q0, q1 = (i + 1) * n + j, (i + 1) * n + j2
            F.append([p0, q0, q1])
            F.append([p0, q1, p1])
    F = np.asarray(F)
    if cap:
        c0 = len(V)
        c1 = c0 + 1
        V = np.vstack([V, P[0], P[-1]])
        cap0 = [[c0, (j + 1) % n, j] for j in range(n)]
        last = (N_pts - 1) * n
        cap1 = [[c1, last + j, last + (j + 1) % n] for j in range(n)]
        F = np.vstack([F, cap0, cap1])
    m = Mesh(V, F)
    _orient_outward(m, P)
    return m


def _orient_outward(m, axis_pts):
    """Flip faces if most of them point toward the sweep axis."""
    V, F = m.V, m.F
    fc = V[F].mean(axis=1)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    # nearest axis point per face, searched among about 64 evenly picked path points
    tree_pts = np.asarray(axis_pts)
    d2 = ((fc[:, None, :] - tree_pts[None, :: max(1, len(tree_pts) // 64), :]) ** 2).sum(-1)
    nearest = tree_pts[:: max(1, len(tree_pts) // 64)][np.argmin(d2, axis=1)]
    out = np.sum(fn * (fc - nearest), axis=1)
    if np.sum(out < 0) > np.sum(out > 0):
        m.F = F[:, ::-1]


def revolve_profile(profile_rz, sections=24):
    """Revolve (r, z) points around z (thin wrapper on trimesh)."""
    tm = trimesh.creation.revolve(np.asarray(profile_rz, float), sections=sections)
    return Mesh(tm.vertices, tm.faces)


def wheel(center, axis, radius, width, hub_ratio=0.45, sections=28):
    """Spinner wheel Mesh: rounded tire plus a recessed hub, with its rotation axis along `axis`."""
    r0 = radius * hub_ratio
    hw = width / 2
    k = min(hw, radius - r0) * 0.6
    prof = [(0.0, -hw * 0.6), (r0, -hw * 0.6), (r0, -hw), (radius - k, -hw)]
    for t in np.linspace(-np.pi / 2, np.pi / 2, 7)[1:-1]:
        prof.append((radius - k + k * np.cos(t), hw * 0 + k * np.sin(t) * (hw / k)))
    prof += [(radius - k, hw), (r0, hw), (r0, hw * 0.6), (0.0, hw * 0.6)]
    m = revolve_profile(prof, sections)
    R = _rotation_to([0, 0, 1], axis)
    return m.transformed(R, center)


def cylinder(p0, p1, radius, sections=20):
    """Closed cylinder Mesh from point p0 to point p1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    h = np.linalg.norm(p1 - p0)
    tm = trimesh.creation.cylinder(radius=radius, height=h, sections=sections)
    R = _rotation_to([0, 0, 1], p1 - p0)
    return Mesh(tm.vertices, tm.faces).transformed(R, (p0 + p1) / 2)


def decal(center, u_dir, v_dir, size_u, size_v, thickness=0.0006, bend=None):
    """Flat textured card with explicit UVs in [0, 1] (labels, stickers).

    The card is size_u x size_v (m) in the plane of u_dir and v_dir, two
    sided, and `bend` can map its points onto a curved surface.
    """
    u = _norm(np.asarray(u_dir, float))
    v = _norm(np.asarray(v_dir, float))
    nrm = np.cross(u, v)
    c = np.asarray(center, float)
    nu, nv = 8, 4
    us = np.linspace(-0.5, 0.5, nu + 1)
    vs = np.linspace(-0.5, 0.5, nv + 1)
    U, Vv = np.meshgrid(us, vs, indexing="ij")
    P = c + U.ravel()[:, None] * size_u * u + Vv.ravel()[:, None] * size_v * v
    if bend is not None:
        P = bend(P)
    P_top = P + nrm * thickness
    uv = np.stack([U.ravel() + 0.5, Vv.ravel() + 0.5], 1)
    idx = np.arange((nu + 1) * (nv + 1)).reshape(nu + 1, nv + 1)
    f = []
    for i in range(nu):
        for j in range(nv):
            f.append([idx[i, j], idx[i + 1, j], idx[i + 1, j + 1]])
            f.append([idx[i, j], idx[i + 1, j + 1], idx[i, j + 1]])
    f = np.asarray(f)
    n0 = len(P)
    V = np.vstack([P_top, P])
    F = np.vstack([f, f[:, ::-1] + n0])
    UV = np.vstack([uv, uv])
    return Mesh(V, F, UV)


def _poly_resample(pts, step, closed=False):
    """Points evenly spaced (about `step` apart) along a 3D polyline, optionally closed."""
    pts = np.asarray(pts, float)
    if closed:
        pts = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(2, int(np.ceil(s[-1] / step)) + 1)
    t = np.linspace(0, s[-1], n)
    out = np.stack([np.interp(t, s, pts[:, k]) for k in range(3)], 1)
    if closed:
        out = out[:-1]
    return out


def rounded_rect_loop(cx, cy, hx, hy, r, n_corner=10):
    """Closed rounded rectangle in the xy plane, counter clockwise, as an (n, 2) array of points."""
    r = min(r, hx, hy)
    pts = []
    for sx, sy, a0 in ((1, 1, 0.0), (-1, 1, 90.0), (-1, -1, 180.0), (1, -1, 270.0)):
        ccx = cx + sx * (hx - r)
        ccy = cy + sy * (hy - r)
        for t in np.radians(np.linspace(a0, a0 + 90.0, n_corner)):
            pts.append((ccx + r * np.cos(t), ccy + r * np.sin(t)))
    return np.asarray(pts)


def band_ring(loop_xy, z_lo, z_hi, out_offset, in_offset):
    """Closed band around an xy loop, between z_lo and z_hi (zipper tape).

    The band reaches out_offset outside and in_offset inside the loop.
    """
    P = np.asarray(loop_xy, float)
    n = len(P)
    Tn = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    Nn = _norm(np.stack([Tn[:, 1], -Tn[:, 0]], 1))
    # make normals point outward
    cen = P.mean(0)
    if np.mean(np.sum(Nn * (P - cen), 1)) < 0:
        Nn = -Nn
    Po = P + Nn * out_offset
    Pi = P - Nn * in_offset
    rings = [
        np.c_[Pi, np.full(n, z_lo)],
        np.c_[Po, np.full(n, z_lo)],
        np.c_[Po, np.full(n, z_hi)],
        np.c_[Pi, np.full(n, z_hi)],
    ]
    V = np.vstack(rings)
    F = []
    for k in range(3):
        for j in range(n):
            j2 = (j + 1) % n
            a0, a1 = k * n + j, k * n + j2
            b0, b1 = (k + 1) * n + j, (k + 1) * n + j2
            F.append([a0, a1, b1])
            F.append([a0, b1, b0])
    m = Mesh(V, np.asarray(F))
    return m


# ---------------------------------------------------------------------------
# texture coordinates and OBJ output
# ---------------------------------------------------------------------------


def _write_obj(path: Path, mesh: Mesh):
    """Write a mesh as OBJ with vertex normals and texture coordinates (box projection in m if it has no UVs)."""
    V, F = mesh.V, mesh.F
    vn = _vertex_normals(V, F)
    lines = ["# HoldFast bag mesh"]
    lines += [f"v {x:.4f} {y:.4f} {z:.4f}" for x, y, z in V]
    lines += [f"vn {x:.3f} {y:.3f} {z:.3f}" for x, y, z in vn]
    if mesh.uv is not None:
        lines += [f"vt {u:.4f} {v:.4f}" for u, v in mesh.uv]
        lines += [f"f {a + 1}/{a + 1}/{a + 1} {b + 1}/{b + 1}/{b + 1} {c + 1}/{c + 1}/{c + 1}" for a, b, c in F]
    else:
        # box projection: each face takes the two coordinates across its main normal axis
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        ax = np.argmax(np.abs(fn), axis=1)
        keys = F * 3 + ax[:, None]
        uniq, inv = np.unique(keys.ravel(), return_inverse=True)
        inv = inv.reshape(F.shape)
        vid = uniq // 3
        vax = uniq % 3
        pu = np.where(vax == 0, V[vid, 1], np.where(vax == 1, V[vid, 2], V[vid, 0]))
        pv = np.where(vax == 0, V[vid, 2], np.where(vax == 1, V[vid, 0], V[vid, 1]))
        lines += [f"vt {u:.4f} {v:.4f}" for u, v in zip(pu, pv)]
        lines += [
            f"f {a + 1}/{ta + 1}/{a + 1} {b + 1}/{tb + 1}/{b + 1} {c + 1}/{tc + 1}/{c + 1}"
            for (a, b, c), (ta, tb, tc) in zip(F, inv)
        ]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# bag shapes
# ---------------------------------------------------------------------------


def hard_shell(l, w, h, design=0):
    """Hard shell spinner suitcase of size l x w x h (m). Returns a dict from group name to Mesh.

    Designs 0 to 3 differ in the ribs on the front face and the edge radius.
    Design 1 has no bag tag.
    """
    wheel_h = float(np.clip(0.050 + 0.08 * (l - 0.50), 0.050, 0.075))
    top_h = 0.028
    side_h = 0.024
    rib = 0.0045
    x0, x1 = -l / 2 + wheel_h, l / 2 - top_h
    y0, y1 = -w / 2, w / 2 - side_h
    z0, z1 = -h / 2 + rib, h / 2 - rib
    cx, cy, cz = (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2
    hx, hy, hz = (x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2
    r_xy = min(0.085, 0.22 * min(2 * hx, 2 * hy))
    r_e = min(0.6 * hz, 0.028 + 0.01 * (design == 2))
    rb = SlabBox((hx, hy, hz), r_e, r_xy, (cx, cy, cz))
    z_seam = cz - 0.12 * h
    seam_local = z_seam - cz
    extra_z = [seam_local + d for d in (-0.012, -0.009, -0.006, -0.003, 0.0, 0.003, 0.006, 0.009, 0.012)]
    Q, F = rb.mesh(spacing=(0.035, 0.008, 0.02), n_round=5, corner_pts=6, extra=((), (), extra_z))
    P = rb.map(Q)
    N = _vertex_normals(P, F)

    # ribs on the front (+z) face and rails on the back (-z) face
    yl = P[:, 1] - cy
    xl = P[:, 0] - cx
    flat_y = hy - r_xy
    fade_x = _smoothstep(hx - 0.02, hx - 0.09, np.abs(xl))
    if design == 0:
        centers = np.linspace(-0.62, 0.62, 4) * flat_y
        half_w = np.full(4, 0.15 * flat_y)
        sign = 1.0
    elif design == 1:
        centers = np.linspace(-0.75, 0.75, 6) * flat_y
        half_w = np.full(6, 0.045 * flat_y)
        sign = -1.0
    elif design == 2:
        centers = np.array([-0.45, 0.45]) * flat_y
        half_w = np.full(2, 0.33 * flat_y)
        sign = 1.0
    else:
        centers = np.linspace(-0.8, 0.8, 9) * flat_y
        half_w = np.full(9, 0.035 * flat_y)
        sign = 1.0
    prof = np.zeros(len(P))
    for c0, hw in zip(centers, half_w):
        e = min(0.006, 0.5 * hw)
        prof = np.maximum(prof, _smoothstep(hw + e, hw - e, np.abs(yl - c0)))
    front = _smoothstep(0.80, 0.97, N[:, 2])
    back = _smoothstep(0.80, 0.97, -N[:, 2])
    disp = sign * rib * prof * fade_x * front
    if sign < 0:
        disp += rib * front * fade_x * 0.0
    # back rails over the trolley tubes
    rails = np.zeros(len(P))
    for c0 in (-0.55 * flat_y, 0.55 * flat_y):
        rails = np.maximum(rails, _smoothstep(0.024, 0.016, np.abs(yl - c0)))
    rail_fade = _smoothstep(hx - 0.01, hx - 0.05, xl) * _smoothstep(-hx + 0.03, -hx + 0.12, xl)
    disp += rib * rails * rail_fade * back
    # gentle dome on both faces
    dome = (1 - (xl / hx) ** 2).clip(0) * (1 - (yl / hy) ** 2).clip(0)
    disp += 0.25 * rib * dome * (front + back) * (1 - prof * (sign < 0))
    # groove where the two shell halves meet
    side = 1.0 - _smoothstep(0.3, 0.6, np.abs(N[:, 2]))
    groove = _smoothstep(0.010, 0.006, np.abs(P[:, 2] - z_seam)) * side
    disp -= 0.0035 * groove
    P = P + disp[:, None] * N
    body = Mesh(P, F)

    trim = []
    # zipper tape ring inside the groove
    loop = rounded_rect_loop(cx, cy, hx, hy, r_xy, n_corner=12)
    zip_ring = band_ring(loop, z_seam - 0.0065, z_seam + 0.0065, -0.0015, 0.006)
    # zipper pull near the top corner on the +y side
    pull = rounded_box((x1 - 0.13, y1 + 0.004, z_seam), (0.016, 0.004, 0.006), 0.003)
    trim.append(pull)

    # top handle along y on the +x end face
    L = min(0.17, 0.42 * w)
    zh = cz + 0.18 * hz
    t = np.linspace(0, 1, 40)
    lift = _smoothstep(0.0, 0.22, t) * _smoothstep(1.0, 0.78, t)
    pth = np.stack([x1 - 0.004 + (top_h - 0.004 - 0.011) * lift + 0.004, cy - L / 2 + L * t, np.full_like(t, zh)], 1)
    trim.append(sweep(pth, 0.011, 0.016, n=18, up=[1, 0, 0], power=2.4))
    for s in (-1, 1):
        trim.append(rounded_box((x1 + 0.004, cy + s * (L / 2 - 0.012), zh), (0.007, 0.022, 0.024), 0.006))

    # telescopic handle housing and its retracted grip
    zt = cz - 0.45 * hz
    hy_t = min(0.36 * hy, 0.15)
    trim.append(rounded_box((x1 + 0.004, cy, zt), (0.008, hy_t, min(0.03, 0.4 * hz)), 0.006))
    trim.append(rounded_box((x1 + 0.016, cy, zt), (0.008, hy_t * 0.82, min(0.017, 0.3 * hz)), 0.0075))
    button = rounded_box((x1 + 0.0235, cy, zt), (0.0015, 0.022, 0.008), 0.0015)

    # side handle along x on the +y face
    Ls = min(0.16, 0.25 * l)
    xs = cx + 0.12 * hx
    zs = cz + 0.25 * hz
    pth = np.stack([xs - Ls / 2 + Ls * t, y1 - 0.004 + (side_h - 0.004 - 0.010) * lift + 0.004, np.full_like(t, zs)], 1)
    trim.append(sweep(pth, 0.010, 0.015, n=18, up=[0, 1, 0], power=2.4))
    for s in (-1, 1):
        trim.append(rounded_box((xs + s * (Ls / 2 - 0.012), y1 + 0.004, zs), (0.022, 0.007, 0.022), 0.006))

    # four double spinner wheels at the -x end
    rw = (wheel_h - 0.022) / 2
    rw = max(0.018, min(rw, 0.027))
    for sy in (-1, 1):
        for sz in (-1, 1):
            yc = cy + sy * (hy - 0.05)
            zc = cz + sz * (hz - 0.045)
            trim.append(rounded_box((x0 + 0.002, yc, zc), (0.012, 0.03, 0.028), 0.008))
            trim.append(rounded_box((x0 - 0.012, yc, zc), (0.012, 0.010, 0.016), 0.005))
            for dy in (-0.0105, 0.0105):
                trim.append(wheel((-l / 2 + rw, yc + dy, zc), [0, 1, 0], rw, 0.0135, sections=16))
            # axle through both wheels
            trim.append(cylinder((-l / 2 + rw, yc - 0.019, zc), (-l / 2 + rw, yc + 0.019, zc), 0.005, 12))

    # small corner guards on the bottom end, darker plastic
    for sy in (-1, 1):
        for sz in (-1, 1):
            p = rb.map(np.array([[-hx, sy * hy * 0.999, sz * hz]]))[0]
            trim.append(rounded_box((p[0] + 0.012, p[1] - sy * 0.012, p[2] - sz * 0.012), (0.018, 0.018, 0.018), 0.012))

    # brand plate on the front face
    plate_z = z1 + rib * (1.25 if design == 2 else 0.9)
    plate = rounded_box((cx + 0.62 * hx, cy, plate_z), (0.007, 0.024, 0.0016), 0.0012)

    # bag tag hanging from the top handle
    tag = decal((x1 + 0.006, cy + 0.03, zh + 0.025), [0, -1, 0], [0, 0, -1], 0.12, 0.03, thickness=0.0008)

    out = {
        "body": body,
        "trim": _concat(trim),
        "zip": zip_ring,
        "metal": _concat([plate, button]),
    }
    if design != 1:
        out["label"] = tag
    return out


def _wrinkles(P, rng, amp, scale=0.08, n=7):
    """Sum of random plane waves, used for fabric wrinkles."""
    out = np.zeros(len(P))
    for _ in range(n):
        k = _norm(rng.normal(size=3)) * (2 * np.pi / (scale * rng.uniform(0.6, 1.6)))
        out += np.sin(P @ k + rng.uniform(0, 2 * np.pi))
    return amp * out / np.sqrt(n)


def _fit_bbox(P, lo, hi):
    """Function that maps points linearly so the bounding box of P becomes the box [lo, hi]."""
    pmin, pmax = P.min(0), P.max(0)
    s = (np.asarray(hi) - np.asarray(lo)) / np.maximum(pmax - pmin, 1e-9)
    return lambda X: (X - pmin) * s + np.asarray(lo)


def duffel(l, w, h, design=0):
    """Soft duffel of size l x w x h (m) with a sagging top, piping, zipper and strap handles.

    Returns a dict from group name to Mesh. The design sets the wrinkle seed
    and the depth of the sag.
    """
    rng = np.random.default_rng(1000 + design)
    top_room = min(0.05, 0.14 * h)
    end_room = 0.012
    lo = np.array([-l / 2 + end_room, -w / 2, -h / 2])
    hi = np.array([l / 2 - end_room, w / 2, h / 2 - top_room])
    hx, hy, hz = (hi - lo) / 2
    rb = RoundedBox((hx, hy, hz), (min(0.13, 0.5 * hy), 0.46 * hy, 0.48 * hz))
    sag = (0.10 + 0.03 * (design % 2)) * hz

    def deform(P):
        """Bulge the sides, sag the top and pinch the ends of the rounded box."""
        P = P.copy()
        u = P[:, 0] / hx
        v = P[:, 1] / hy
        s = P[:, 2] / hz
        bulge = 0.06 * (1 - u**2).clip(0) * (1 - s**2).clip(0)
        P[:, 1] *= 1 + bulge
        P[:, 2] -= sag * (1 - u**2).clip(0) * _smoothstep(-0.2, 1.0, s) * (1 - 0.6 * v**2)
        pinch = 1 - 0.07 * np.abs(u) ** 6
        P[:, 1] *= pinch
        P[:, 2] = np.where(P[:, 2] > -0.7 * hz, (P[:, 2] + hz) * pinch - hz, P[:, 2])
        return P

    Q, F = rb.mesh(spacing=(0.025, 0.02, 0.02), n_round=6)
    P0 = deform(rb.map(Q))
    fit = _fit_bbox(P0, lo, hi)
    surf = lambda q: fit(deform(rb.map(q)))
    P = fit(P0)
    N = _vertex_normals(P, F)
    top_w = _smoothstep(-0.5, 0.8, N[:, 2])
    wr = _wrinkles(P, rng, 0.0035, scale=0.16, n=9) * (0.4 + 0.6 * top_w)
    wr += _wrinkles(P, rng, 0.0012, scale=0.07)
    # a few long creases across the top, where the fabric folds over the contents
    for k in range(3):
        xc = rng.uniform(-0.6, 0.6) * hx
        ang = rng.uniform(-0.5, 0.5)
        dist = (P[:, 0] - xc) * np.cos(ang) + P[:, 1] * np.sin(ang)
        wr -= 0.004 * np.exp(-((dist / 0.012) ** 2)) * top_w
    bottom = _smoothstep(-0.85, -0.97, N[:, 2])
    wr *= 1 - bottom
    P = P + wr[:, None] * N
    body = Mesh(P, F)
    # keep it inside the box after wrinkles
    body.V = np.clip(body.V, [-l / 2, -w / 2, -h / 2], [l / 2, w / 2, h / 2])

    trim, zips = [], []
    # piping around both end panels: image of the cube edge loops at x = +-hx
    for sx in (-1, 1):
        sq = []
        n = 120
        for t in np.linspace(0, 1, n, endpoint=False):
            ang = 2 * np.pi * t
            c, s_ = np.cos(ang), np.sin(ang)
            m = max(abs(c), abs(s_))
            sq.append((sx * hx, hy * c / m, hz * s_ / m))
        loop = surf(np.asarray(sq))
        loop = np.vstack([loop, loop[:1]])
        trim.append(sweep(loop, 0.0045, 0.0045, n=8, cap=False))
    # zipper along the top center line
    xs = np.linspace(-0.78 * hx, 0.78 * hx, 60)
    line = surf(np.stack([xs, np.zeros_like(xs), np.full_like(xs, hz)], 1))
    line[:, 2] += 0.002
    zips.append(sweep(line, 0.013, 0.0022, n=10, up=[0, 1, 0], power=6))
    pull = rounded_box(line[-6] + [0, 0.012, 0.004], (0.018, 0.006, 0.003), 0.0025)

    # carry straps that run under the bag and form two handles on top
    a = 0.30 * hy
    handle_pts = []
    for xs_ in (-0.36 * hx, 0.36 * hx):
        sq = []
        n = 90
        for t in np.linspace(0, 1, n):
            # walk the cross section loop from the top at y = -a, down, under, up to y = +a
            ang = np.pi / 2 + np.arcsin(a / hy) + t * (2 * np.pi - 2 * np.arcsin(a / hy))
            c, s_ = np.cos(ang), np.sin(ang)
            m = max(abs(c), abs(s_))
            sq.append((xs_, hy * c / m, hz * s_ / m))
        strap = surf(np.asarray(sq))
        nrm = _norm(strap - np.array([xs_, 0, strap[:, 2].mean()]))
        nrm[:, 0] = 0
        nrm = _norm(nrm)
        strap = strap + nrm * 0.004
        trim.append(sweep(strap, 0.019, 0.0022, n=10, up=[1, 0, 0], power=6))
        # handle loop that leaves the top at y = -a and y = +a and flops toward the middle
        s1, s2 = strap[-1], strap[0]
        apex = np.array([0.10 * xs_, 0.0, hi[2] + top_room - 0.020])
        tt = np.linspace(0, 1, 50)[:, None]
        mid = (s1 + s2) / 2
        ctrl = 2 * apex - mid
        arc = (1 - tt) ** 2 * s1 + 2 * (1 - tt) * tt * ctrl + tt**2 * s2
        handle_pts.append(arc)
        trim.append(sweep(arc, 0.012, 0.0075, n=12, up=[0, 0, 1], power=2.5))
    # padded sleeve that wraps the two handles together
    ys = np.linspace(-0.055, 0.055, 12)
    sleeve = np.stack([np.zeros_like(ys), ys, np.full_like(ys, hi[2] + top_room - 0.021)], 1)
    trim.append(sweep(sleeve, 0.030, 0.014, n=16, up=[1, 0, 0], power=2.6))
    # shoulder strap from one end to the other, lying loose over the top
    ends = [surf(np.array([[sx * hx, 0.35 * hy, 0.55 * hz]]))[0] for sx in (-1, 1)]
    tt = np.linspace(0, 1, 70)
    xs_ = ends[0][0] + (ends[1][0] - ends[0][0]) * tt
    ys_ = 0.35 * hy + 0.30 * hy * np.sin(np.pi * tt) * np.cos(2.2 * np.pi * tt)
    q = np.stack([np.clip(xs_, -hx * 0.999, hx * 0.999), np.clip(ys_, -hy, hy), np.full_like(tt, hz)], 1)
    top_line = surf(q)
    rise = 0.004 + 0.012 * _smoothstep(0.0, 0.08, tt) * _smoothstep(1.0, 0.92, tt)
    strap_path = top_line + np.c_[np.zeros_like(tt), np.zeros_like(tt), rise]
    strap_path[0] = ends[0] + [0.0, 0.0, 0.0]
    strap_path[-1] = ends[1]
    trim.append(sweep(strap_path, 0.016, 0.0022, n=8, up=[0, 1, 0], power=6))
    # shoulder pad in the middle of the strap
    k0, k1 = 28, 42
    pad_a = np.concatenate([np.linspace(0.016, 0.030, 3), np.full(k1 - k0 - 6, 0.030), np.linspace(0.030, 0.016, 3)])
    trim.append(sweep(strap_path[k0:k1] + [0, 0, 0.003], pad_a, 0.006, n=12, up=[0, 1, 0], power=3))
    # D rings where the strap meets the end panels
    for e, sx in zip(ends, (-1, 1)):
        th = np.linspace(0, 2 * np.pi, 20)
        ring = e + np.stack([sx * 0.006 * np.ones_like(th), 0.016 * np.cos(th), 0.012 * np.sin(th)], 1)
        trim.append(sweep(ring, 0.0025, 0.0025, n=6, cap=False))
    # flat end handles stitched on the end panels
    for sx in (-1, 1):
        p = surf(np.array([[sx * hx, 0.0, 0.1 * hz]]))[0]
        trim.append(rounded_box(p + [sx * 0.002, 0, 0], (0.004, 0.06, 0.016), 0.003))
    return {"body": body, "trim": _concat(trim), "zip": _concat(zips + [pull])}


def backpack(l, w, h, design=0):
    """Travel backpack of size l x w x h (m) lying on its back panel, top at +x.

    Returns a dict from group name to Mesh. The design sets the wrinkle seed.
    """
    rng = np.random.default_rng(2000 + design)
    strap_t = 0.03
    lid_x = 0.11 * l
    lo = np.array([-l / 2, -w / 2 + 0.012, -h / 2 + strap_t])
    hi = np.array([l / 2 - 0.5 * lid_x, w / 2 - 0.012, h / 2 - 0.035])
    hx, hy, hz = (hi - lo) / 2
    rb = RoundedBox((hx, hy, hz), (0.10, 0.42 * hy, 0.45 * hz))

    def deform(P):
        """Bulge the front and sides of the rounded box and taper it toward the top."""
        P = P.copy()
        u = P[:, 0] / hx
        v = P[:, 1] / hy
        s = P[:, 2] / hz
        P[:, 2] += 0.05 * hz * (1 - u**2).clip(0) * (1 - v**2).clip(0) * _smoothstep(-0.2, 1, s)
        P[:, 1] *= 1 + 0.06 * (1 - u**2).clip(0) * (1 - s**2).clip(0)
        # slight taper toward the top
        P[:, 1] *= 1 - 0.06 * (u + 1) / 2
        return P

    Q, F = rb.mesh(spacing=(0.025, 0.02, 0.02), n_round=6)
    P0 = deform(rb.map(Q))
    fit = _fit_bbox(P0, lo, hi)
    surf = lambda q: fit(deform(rb.map(q)))
    P = fit(P0)
    N = _vertex_normals(P, F)
    P = P + (_wrinkles(P, rng, 0.003, 0.08) + _wrinkles(P, rng, 0.001, 0.03))[:, None] * N
    body = Mesh(P, F)

    acc = []
    # top lid, a pillow over the top end
    lid_lo = np.array([l / 2 - lid_x * 1.6, -w / 2 + 0.02, -h / 2 + strap_t + 0.02])
    lid_hi = np.array([l / 2, w / 2 - 0.02, h / 2 - 0.02])
    lhx, lhy, lhz = (lid_hi - lid_lo) / 2
    lrb = RoundedBox((lhx, lhy, lhz), (0.85 * lhx, 0.5 * lhy, 0.6 * lhz), (lid_lo + lid_hi) / 2)
    Q2, F2 = lrb.mesh(spacing=(0.02, 0.02, 0.02), n_round=5)
    P2 = lrb.map(Q2)
    P2 = P2 + _wrinkles(P2, rng, 0.002, 0.06)[:, None] * _vertex_normals(P2, F2)
    acc.append(Mesh(P2, F2))
    # front pocket
    front_z = surf(np.array([[-0.2 * hx, 0, hz]]))[0, 2]
    pk_lo = np.array([-l / 2 + 0.05, -0.68 * hy, front_z - 0.03])
    pk_hi = np.array([0.15 * l, 0.68 * hy, h / 2 - 0.003])
    phx, phy, phz = (pk_hi - pk_lo) / 2
    prb = RoundedBox((phx, phy, phz), (0.06, 0.6 * phy, 0.9 * phz), (pk_lo + pk_hi) / 2)
    Q3, F3 = prb.mesh(spacing=(0.02, 0.02, 0.015), n_round=5)
    acc.append(Mesh(prb.map(Q3), F3))

    trim = []
    back_z = -h / 2 + strap_t
    # padded shoulder straps on the back panel
    t = np.linspace(0, 1, 50)
    for sy in (-1, 1):
        xs = 0.42 * l - 0.62 * l * t
        ys = sy * (0.22 * hy + 0.30 * hy * t**1.5)
        zs = back_z - 0.013 + 0.004 * np.sin(np.pi * t)
        pth = np.stack([xs, ys, zs], 1)
        trim.append(sweep(pth, 0.034, 0.012, n=16, up=[0, 1, 0], power=3.0))
        # webbing from the strap end to the bottom corner
        p_end = pth[-1]
        q_end = np.array([-l / 2 + 0.04, sy * (hy - 0.02), back_z - 0.004])
        web = np.linspace(p_end, q_end, 12)
        trim.append(sweep(web, 0.011, 0.002, n=8, up=[0, 0, 1], power=6))
        # hip belt wing
        trim.append(rounded_box((-0.30 * l, sy * 0.78 * hy, back_z - 0.012), (0.06, 0.20 * hy, 0.012), 0.011))
        # side compression straps with buckles
        for xc in (-0.18 * l, 0.12 * l):
            ys_side = surf(np.array([[xc, sy * hy, 0.0]]))[0, 1]
            zz = np.linspace(-hz * 0.85, hz * 0.85, 12) + (lo[2] + hi[2]) / 2
            web = np.stack([np.full_like(zz, xc), np.full_like(zz, ys_side + sy * 0.003), zz], 1)
            web[:, 1] = np.clip(web[:, 1], -w / 2 + 0.003, w / 2 - 0.003)
            trim.append(sweep(web, 0.012, 0.0025, n=8, up=[1, 0, 0], power=6))
            trim.append(
                rounded_box(
                    (xc, np.clip(ys_side + sy * 0.006, -w / 2 + 0.006, w / 2 - 0.006), 0.1 * hz),
                    (0.016, 0.005, 0.02),
                    0.004,
                )
            )
    # lid straps down the front with buckles
    for sy in (-1, 1):
        x_a, x_b = l / 2 - 0.02, l / 2 - lid_x * 2.4
        xx = np.linspace(x_a, x_b, 20)
        zz = np.array([surf(np.array([[min(x, hx * 0.99), sy * 0.45 * hy, hz]]))[0, 2] for x in xx])
        zz = np.maximum(zz, lid_hi[2] * (xx > lid_lo[0])) + 0.004
        zz = np.minimum(zz, h / 2 - 0.003)
        web = np.stack([xx, np.full_like(xx, sy * 0.45 * hy), zz], 1)
        trim.append(sweep(web, 0.012, 0.002, n=8, up=[0, 1, 0], power=6))
        trim.append(rounded_box((x_b + 0.02, sy * 0.45 * hy, zz[-1] + 0.001), (0.02, 0.016, 0.004), 0.003))
    # top grab handle
    tt = np.linspace(0, 1, 30)
    lift = np.sin(np.pi * tt)
    pth = np.stack([l / 2 - 0.035 + 0.02 * lift, -0.06 + 0.12 * tt, np.full_like(tt, back_z + 0.006)], 1)
    trim.append(sweep(pth, 0.011, 0.003, n=8, up=[0, 0, 1], power=6))
    # zipper around the front pocket
    loop = rounded_rect_loop((pk_lo[0] + pk_hi[0]) / 2, 0.0, phx * 0.92, phy * 0.92, 0.05)
    zl = np.c_[loop, np.full(len(loop), pk_hi[2] - 0.004)]
    zl = np.vstack([zl, zl[:1]])
    zips = [sweep(zl, 0.006, 0.003, n=8, cap=False)]
    return {"body": body, "accent": _concat(acc), "trim": _concat(trim), "zip": _concat(zips)}


def golf_bag(l, w, h, design=0):
    """Golf travel cover of size l x w x h (m): long tube with a larger hood over the club heads.

    Returns a dict from group name to Mesh. The design sets the wrinkle seed.
    """
    rng = np.random.default_rng(3000 + design)
    r_main = 0.5 * min(w, h) * 0.94
    hood_len = 0.33
    end_r = 0.09
    xs = np.concatenate(
        [
            -l / 2 + end_r * (1 - np.cos(np.linspace(0, np.pi / 2, 10))),
            np.linspace(-l / 2 + end_r, l / 2 - end_r, 70)[1:-1],
            l / 2 - end_r * (1 - np.cos(np.linspace(np.pi / 2, 0, 10))),
        ]
    )
    hood_t = _smoothstep(l / 2 - hood_len - 0.03, l / 2 - hood_len + 0.03, xs)
    a = (1 - hood_t) * r_main + hood_t * (w / 2)
    b = (1 - hood_t) * r_main + hood_t * (h / 2)
    d_end = np.maximum(np.maximum(-l / 2 + end_r - xs, xs - (l / 2 - end_r)), 0) / end_r
    sc = (1 - np.clip(d_end, 0, 1) ** 3.0) ** (1 / 3.0)
    sc = np.maximum(sc, 0.0)
    a_s = a * np.maximum(sc, 1e-3)
    b_s = b * np.maximum(sc, 1e-3)
    zc = -h / 2 + b
    nth = 48
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    pw = 2.0 + 0.8 * hood_t
    V = []
    for i, x in enumerate(xs):
        e = 2.0 / pw[i]
        cy_ = np.sign(np.cos(th)) * np.abs(np.cos(th)) ** e
        sz_ = np.sign(np.sin(th)) * np.abs(np.sin(th)) ** e
        V.append(np.stack([np.full(nth, x), a_s[i] * cy_, zc[i] + b_s[i] * sz_], 1))
    V = np.vstack(V)
    F = []
    n_r = len(xs)
    for i in range(n_r - 1):
        for j in range(nth):
            j2 = (j + 1) % nth
            p0, p1 = i * nth + j, i * nth + j2
            q0, q1 = (i + 1) * nth + j, (i + 1) * nth + j2
            F += [[p0, p1, q1], [p0, q1, q0]]
    c0 = len(V)
    V = np.vstack([V, [[-l / 2, 0, zc[0]], [l / 2, 0, zc[-1]]]])
    F += [[c0, (j + 1) % nth, j] for j in range(nth)]
    last = (n_r - 1) * nth
    F += [[c0 + 1, last + j, last + (j + 1) % nth] for j in range(nth)]
    F = np.asarray(F)
    m = Mesh(V, F)
    _orient_outward(m, np.stack([xs, np.zeros_like(xs), zc], 1))
    N = _vertex_normals(m.V, m.F)
    wr = _wrinkles(m.V, rng, 0.0025, 0.10) + _wrinkles(m.V, rng, 0.001, 0.035)
    m.V = m.V + wr[:, None] * N
    m.V = np.clip(m.V, [-l / 2, -w / 2, -h / 2], [l / 2, w / 2, h / 2])
    body = m

    trim, zips = [], []
    # zipper ring where the hood meets the tube
    xh = l / 2 - hood_len
    i_h = int(np.argmin(np.abs(xs - xh)))
    ring = V[i_h * nth : (i_h + 1) * nth].copy()
    cen = np.array([xh, 0, zc[i_h]])
    ring = cen + (ring - cen) * 1.02
    ring[:, 0] = xh
    ring = np.vstack([ring, ring[:1]])
    zips.append(sweep(ring, 0.009, 0.004, n=8, up=[1, 0, 0], power=4, cap=False))
    # two compression straps around the tube
    for xr in (-0.30 * l, 0.05 * l):
        i_r = int(np.argmin(np.abs(xs - xr)))
        ring = V[i_r * nth : (i_r + 1) * nth].copy()
        cen = np.array([xs[i_r], 0, zc[i_r]])
        ring = cen + (ring - cen) * 1.025
        ring[:, 0] = xs[i_r]
        ring = np.vstack([ring, ring[:1]])
        trim.append(sweep(ring, 0.019, 0.0025, n=8, up=[1, 0, 0], power=6, cap=False))
        trim.append(rounded_box((xs[i_r], 0.0, zc[i_r] + b[i_r] * 1.03 + 0.002), (0.022, 0.03, 0.005), 0.004))
    # carry handle on top of the tube
    tt = np.linspace(0, 1, 40)
    lift = _smoothstep(0, 0.25, tt) * _smoothstep(1, 0.75, tt)
    top = -h / 2 + 2 * r_main
    room = h / 2 - top
    pth = np.stack([-0.13 + 0.26 * tt, np.zeros_like(tt), top + 0.004 + (room - 0.014) * lift], 1)
    trim.append(sweep(pth, 0.016, 0.009, n=12, up=[0, 1, 0], power=2.5))
    # skid plate and two wheels at the -x end
    rwh = 0.04
    trim.append(rounded_box((-l / 2 + 0.05, 0, -h / 2 + 0.03), (0.045, 0.6 * r_main, 0.03), 0.02))
    for sy in (-1, 1):
        trim.append(wheel((-l / 2 + 0.045, sy * (r_main * 0.78), -h / 2 + rwh), [0, 1, 0], rwh, 0.025))
    # end cap trim
    trim.append(sweep(np.vstack([V[3 * nth : 4 * nth], V[3 * nth : 3 * nth + 1]]), 0.004, 0.004, n=6, cap=False))
    return {"body": body, "trim": _concat(trim), "zip": _concat(zips)}


def carton(l, w, h, design=0):
    """Corrugated carton of size l x w x h (m) with flap seams, packing tape and a shipping label.

    Returns a dict from group name to Mesh. Designs 1 and 3 add cross tape,
    design 2 adds edge tape, and designs 2 and 3 add two straps.
    """
    rng = np.random.default_rng(4000 + design)
    hx, hy, hz = l / 2 - 0.002, w / 2 - 0.002, h / 2 - 0.0015
    rb = RoundedBox((hx, hy, hz), (0.006, 0.006, 0.006))
    extra_y = [d for d in (-0.003, -0.0015, 0.0, 0.0015, 0.003)]
    Q, F = rb.mesh(spacing=(0.02, 0.02, 0.02), n_round=3, extra=((), extra_y, ()))
    P = rb.map(Q)
    N = _vertex_normals(P, F)
    disp = np.zeros(len(P))
    # faces bulge a little, the top sags a little
    for ax, hh in ((0, hx), (1, hy), (2, hz)):
        o1, o2 = [k for k in range(3) if k != ax]
        hs = (hx, hy, hz)
        f = (1 - (P[:, o1] / hs[o1]) ** 2).clip(0) * (1 - (P[:, o2] / hs[o2]) ** 2).clip(0)
        on = _smoothstep(0.9, 0.99, np.abs(N[:, ax]))
        amp = 0.0025 if ax != 2 else -0.002
        disp += amp * f * on * (1 if ax != 2 else np.sign(N[:, 2]))
    # flap seam on top and bottom
    seam = _smoothstep(0.0025, 0.001, np.abs(P[:, 1])) * _smoothstep(0.9, 0.99, np.abs(N[:, 2]))
    disp -= 0.0016 * seam
    disp += _wrinkles(P, rng, 0.0006, 0.2)
    P = P + disp[:, None] * N
    body = Mesh(P, F)

    tapes = []
    tw = 0.024
    tz = h / 2 - 0.0012

    def tape_path(axis):
        """Tape center line along x (axis 0) over the top seam and down both ends, or along y, and its up vector."""
        if axis == 0:
            down = min(0.08, 0.35 * h)
            pts = [
                (-l / 2 + 0.0005, 0, tz - down),
                (-l / 2 + 0.0005, 0, tz - 0.004),
                (-l / 2 + 0.004, 0, tz),
                (l / 2 - 0.004, 0, tz),
                (l / 2 - 0.0005, 0, tz - 0.004),
                (l / 2 - 0.0005, 0, tz - down),
            ]
            up = [1, 0, 0]
        else:
            down = min(0.08, 0.35 * h)
            pts = [
                (0, -w / 2 + 0.0005, tz - down),
                (0, -w / 2 + 0.0005, tz - 0.004),
                (0, -w / 2 + 0.004, tz),
                (0, w / 2 - 0.004, tz),
                (0, w / 2 - 0.0005, tz - 0.004),
                (0, w / 2 - 0.0005, tz - down),
            ]
            up = [0, 1, 0]
        return _poly_resample(pts, 0.01), up

    pth, _ = tape_path(0)
    # strip width lies along y, thickness along the surface normal
    wdir = np.tile([0.0, 1.0, 0.0], (len(pth), 1))
    tapes.append(sweep(pth, tw, 0.0006, n=8, up=wdir, power=10))
    if design in (1, 3):
        pth, _ = tape_path(1)
        wdir = np.tile([1.0, 0.0, 0.0], (len(pth), 1))
        tapes.append(sweep(pth, tw, 0.0006, n=8, up=wdir, power=10))
    if design == 2:
        # edge tape along both x ends of the top
        for sx in (-1, 1):
            pts = [(sx * (l / 2 - 0.0005), -w / 2 + 0.02, tz - 0.02), (sx * (l / 2 - 0.0005), w / 2 - 0.02, tz - 0.02)]
            pth = _poly_resample(pts, 0.02)
            tapes.append(sweep(pth, 0.024, 0.0006, n=8, up=[0, 0, 1], power=10))

    straps = []
    if design == 3 or design == 2:
        # polypropylene strap around the box, as on many cartons sent by air
        for xr in (-0.25 * l, 0.25 * l):
            loop = []
            for y_, z_ in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
                loop.append((xr, y_ * 1.0 + np.sign(y_) * 0.0012, z_ + np.sign(z_) * 0.0012))
            loop = _poly_resample(loop, 0.01, closed=True)
            loop = np.vstack([loop, loop[:1]])
            straps.append(sweep(loop, 0.0075, 0.0007, n=8, up=[1, 0, 0], power=10, cap=False))

    label = decal((0.18 * l, -0.22 * w, h / 2 + 0.0004), [1, 0, 0], [0, 1, 0], min(0.15, 0.4 * l), min(0.11, 0.3 * w))
    out = {"body": body, "tape": _concat(tapes), "sticker": label}
    if straps:
        out["strap"] = _concat(straps)
    return out


def child_seat(l, w, h, design=0):
    """Child car seat packed in a padded travel bag.

    The bag of size l x w x h (m) follows the seat: full depth at the seat
    base (low x), then the front steps back to the thinner backrest, which
    ends in a wide rounded headrest at +x. Backpack straps sit on the back
    panel (-z). Returns a dict from group name to Mesh.
    """
    rng = np.random.default_rng(5000 + design)
    strap_t = 0.022
    lo = np.array([-l / 2, -w / 2, -h / 2 + strap_t])
    hi = np.array([l / 2 - 0.018, w / 2, h / 2])
    hx, hy, hz = (hi - lo) / 2
    sb = SlabBox((hx, hy, hz), min(0.045, 0.4 * hz), min(0.13, 0.6 * hy))

    def depth(t):
        """Fraction of the full depth along the height of the seat (t = 0 bottom, 1 top)."""
        return 1.0 - 0.42 * _smoothstep(0.30, 0.58, t) + 0.04 * _smoothstep(0.85, 1.0, t)

    def deform(P):
        """Scale the depth along the seat height and narrow the base."""
        P = P.copy()
        t = (P[:, 0] / hx + 1) / 2
        zb = -hz
        P[:, 2] = zb + (P[:, 2] - zb) * depth(t)
        # base a little narrower than the headrest wings
        P[:, 1] *= 0.93 + 0.07 * _smoothstep(0.35, 0.8, t)
        return P

    Q, F = sb.mesh(spacing=(0.02, 0.02, 0.02), n_round=6, corner_pts=6)
    P0 = deform(sb.map(Q))
    fit = _fit_bbox(P0, lo, hi)
    surf = lambda q: fit(deform(sb.map(q)))
    P = fit(P0)
    N = _vertex_normals(P, F)
    # quilted padding on the front of the backrest and the seat
    qx = np.cos(2 * np.pi * P[:, 0] / 0.085)
    qy = np.cos(2 * np.pi * P[:, 1] / 0.085)
    quilt = (0.5 + 0.25 * (qx + qy)).clip(0, 1) ** 2 * _smoothstep(0.55, 0.85, N[:, 2])
    puff = (1 - (P[:, 1] / (w / 2)) ** 2).clip(0) * _smoothstep(0.3, 0.8, N[:, 2])
    P = P + (0.0035 * quilt + 0.006 * puff + _wrinkles(P, rng, 0.0015, 0.09))[:, None] * N
    body = Mesh(P, F)

    trim = []
    # piping along the side seams: image of the cube edges at z = +hz on both sides
    for sy in (-1, 1):
        xs = np.linspace(-hx, hx, 80)
        q = np.stack([xs, np.full_like(xs, sy * hy), np.full_like(xs, hz)], 1)
        trim.append(sweep(surf(q), 0.005, 0.005, n=8))
    xs = np.linspace(-hy, hy, 50)
    q = np.stack([np.full_like(xs, hx), xs, np.full_like(xs, hz)], 1)
    trim.append(sweep(surf(q), 0.005, 0.005, n=8))
    # zipper around the side at the back panel
    sq = []
    for t in np.linspace(0, 1, 160, endpoint=False):
        ang = 2 * np.pi * t
        c, s_ = np.cos(ang), np.sin(ang)
        m = max(abs(c), abs(s_))
        sq.append((hx * c / m, hy * s_ / m, -0.55 * hz))
    loop = surf(np.asarray(sq))
    loop = np.vstack([loop, loop[:1]])
    zips = [sweep(loop, 0.006, 0.006, n=8, cap=False)]
    # top carry handle across the headrest
    tt = np.linspace(0, 1, 30)
    lift = _smoothstep(0, 0.25, tt) * _smoothstep(1, 0.75, tt)
    ztop = surf(np.array([[hx, 0.0, -0.3 * hz]]))[0, 2]
    pth = np.stack([hi[0] + 0.003 + 0.010 * lift, -0.08 + 0.16 * tt, np.full_like(tt, ztop)], 1)
    trim.append(sweep(pth, 0.009, 0.016, n=12, up=[1, 0, 0], power=2.5))
    # backpack straps on the back panel
    back_z = lo[2]
    t = np.linspace(0, 1, 40)
    for sy in (-1, 1):
        xs = 0.35 * l - 0.7 * l * t
        ys = sy * (0.25 * hy + 0.25 * hy * t)
        zs = back_z - 0.011 + 0.003 * np.sin(np.pi * t)
        trim.append(sweep(np.stack([xs, ys, zs], 1), 0.03, 0.01, n=14, up=[0, 1, 0], power=3.0))
    return {"body": body, "trim": _concat(trim), "zip": _concat(zips)}


# Mesh builder of each shape family: f(l, w, h, design) -> {group: Mesh}.
BUILDERS = {
    "hard": hard_shell,
    "duffel": duffel,
    "backpack": backpack,
    "golf": golf_bag,
    "carton": carton,
    "child_seat": child_seat,
}


# ---------------------------------------------------------------------------
# cache front end
# ---------------------------------------------------------------------------


def shape_family(kind: str) -> str:
    """Shape family of a bag kind: "hard" for every hard_* kind, else the kind itself."""
    return "hard" if kind.startswith("hard") else kind


def quantize_dims(dims, kind: str = "hard"):
    """Dims rounded to the log size grid of the shape family (m, 4 decimals), the size the cached mesh is built at."""
    step = np.log1p(SIZE_STEP_REL[shape_family(kind)])
    return tuple(float(round(np.exp(np.round(np.log(d) / step) * step), 4)) for d in dims)


def clear_cache(keep_current: bool = True) -> int:
    """Delete cached mesh files and return how many were deleted.

    With keep_current, files listed in a manifest of the cache are kept, so
    only files that no manifest lists (for example from older recipe
    versions) are deleted.
    """
    n = 0
    if not MESH_DIR.exists():
        return 0
    current = set()
    if keep_current:
        for man in MESH_DIR.glob("*.json"):
            try:
                current.update(json.loads(man.read_text()).values())
                current.add(man.name)
            except (OSError, ValueError):
                pass
    for f in MESH_DIR.iterdir():
        if f.name not in current and not f.name.startswith("."):
            f.unlink()
            n += 1
    return n


def mesh_key(kind: str, dims, design: int) -> str:
    """Cache key of a mesh set: shape family plus a hash of the quantized dims, design and recipe version."""
    q = quantize_dims(dims, kind)
    blob = json.dumps(
        {"f": shape_family(kind), "d": [round(x, 3) for x in q], "s": int(design), "v": MESH_VERSION}, sort_keys=True
    )
    return f"{shape_family(kind)}_{hashlib.sha1(blob.encode()).hexdigest()[:12]}"


def manifest_path(kind: str, dims, design: int) -> Path:
    """Path of the JSON manifest (group name to OBJ file name) of a mesh set."""
    return MESH_DIR / f"{mesh_key(kind, dims, design)}.json"


def ensure_meshes(kind: str, dims, design: int) -> dict[str, Path]:
    """Return a dict from group name to OBJ path, building and caching the files if needed.

    The meshes are built at the quantized dims (see quantize_dims) and fit
    inside that box.
    """
    man = manifest_path(kind, dims, design)
    if man.exists():
        groups = json.loads(man.read_text())
        paths = {g: MESH_DIR / p for g, p in groups.items()}
        if all(p.exists() for p in paths.values()):
            return paths
    q = quantize_dims(dims, kind)
    parts = BUILDERS[shape_family(kind)](q[0], q[1], q[2], design)
    _fit_parts(parts, np.asarray(q))
    key = mesh_key(kind, dims, design)
    out = {}
    for g, m in parts.items():
        p = MESH_DIR / f"{key}_{g}.obj"
        _write_obj(p, m)
        out[g] = p
    man.parent.mkdir(parents=True, exist_ok=True)
    man.write_text(json.dumps({g: p.name for g, p in out.items()}, indent=1))
    return out


def _fit_parts(parts: dict, q: np.ndarray):
    """Squeeze all groups together so they stay inside the bounding box."""
    lo = np.min([m.V.min(0) for m in parts.values()], axis=0)
    hi = np.max([m.V.max(0) for m in parts.values()], axis=0)
    tlo = np.maximum(lo, -q / 2)
    thi = np.minimum(hi, q / 2)
    s = (thi - tlo) / np.maximum(hi - lo, 1e-9)
    for m in parts.values():
        m.V = (m.V - lo) * s + tlo


def mesh_bounds(paths: dict[str, Path]):
    """Axis-aligned bounds (lo, hi) in m of all vertices in a set of OBJ files."""
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for p in paths.values():
        V = np.array([list(map(float, ln.split()[1:4])) for ln in p.read_text().splitlines() if ln.startswith("v ")])
        lo = np.minimum(lo, V.min(0))
        hi = np.maximum(hi, V.max(0))
    return lo, hi
