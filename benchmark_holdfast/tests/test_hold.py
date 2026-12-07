"""Cargo hold scenes: spec numbers, walls, door, geom roles, the A321neo geometry and the paper hold fingerprint."""

from __future__ import annotations

import math

import fingerprint as FP
import mujoco
import numpy as np
import pytest

from holdfast.hold import HOLDS, add_hold
from holdfast.hold import specs as S
from holdfast.hold import textures as T
from holdfast.hold.build import COLLISION_GROUP, VISUAL_GROUP

NAMES = list(HOLDS)
BOX = 0.5  # edge of the test box (m)


def _build(hold, with_box=None, nets=True, visual_detail=True):
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    meta = add_hold(spec, hold, nets=nets, visual_detail=visual_detail)
    if with_box is not None:
        pos, quat, vel = with_box
        b = spec.worldbody.add_body(name="test_box", pos=list(pos), quat=list(quat))
        b.add_freejoint(name="test_box_free")
        g = b.add_geom(name="test_box_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[BOX / 2] * 3)
        g.mass = 15.0
        g.friction = [0.5, 0.005, 0.0001]
    model = spec.compile()
    return model, meta


def _polygon_width(poly, z):
    """Width of the closed polygon at height z, from every edge it crosses."""
    ys = []
    n = len(poly)
    for i in range(n):
        (y0, z0), (y1, z1) = poly[i], poly[(i + 1) % n]
        if min(z0, z1) - 1e-12 <= z <= max(z0, z1) + 1e-12:
            if abs(z1 - z0) < 1e-12:
                ys += [y0, y1]
            else:
                t = (z - z0) / (z1 - z0)
                ys.append(y0 + t * (y1 - y0))
    return max(ys) - min(ys)


@pytest.mark.parametrize("name", NAMES)
def test_hold_compiles(name):
    model, meta = _build(HOLDS[name])
    assert model.ngeom == len(meta["geoms"]["collision"]) + len(meta["geoms"]["visual"])
    for key in ("door", "overview"):
        cam = meta["cameras"][key]
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam["name"]) >= 0
    # the classic MuJoCo renderer draws at most 8 lights, the headlight included
    assert model.nlight <= 7
    for k in ("dims", "width_at", "door", "cameras", "geoms", "lights"):
        assert k in meta
    # the plain version (no textures) compiles too
    model2, _ = _build(HOLDS[name], nets=False, visual_detail=False)
    assert model2.ngeom > 0


def test_textures_written():
    T.ensure_textures()
    for key in T.TEXTURES:
        assert (T.TEXTURE_DIR / f"{key}.png").exists()


@pytest.mark.parametrize("name", NAMES)
def test_spec_numbers(name):
    h = HOLDS[name]
    poly = np.asarray(h.polygon)
    # symmetric about y = 0
    mirrored = {(round(-y, 9), round(z, 9)) for y, z in poly}
    assert mirrored == {(round(y, 9), round(z, 9)) for y, z in poly}
    assert math.isclose(h.width_at(0.0), h.floor_width, rel_tol=1e-9)
    assert math.isclose(h.width_at(h.height), h.top_width, rel_tol=1e-9)
    assert 0.95 <= h.height <= 1.30
    assert h.door_sill + h.door_height <= h.height + 1e-9
    assert h.x_min < h.door_x - h.door_width / 2 and h.door_x + h.door_width / 2 < 0.0
    assert all(u.startswith("https://") for u in h.sources)
    for f in ("compartment_length", "height", "floor_width", "top_width", "door_width", "section_length"):
        assert h.status[f] in ("sourced", "read", "estimated")


def test_a321_geometry_against_the_airbus_document():
    """The A321neo aft hold against the values of the Airbus A321 Aircraft
    Characteristics document. It is a registered hold like the others."""
    assert "a321_aft" in HOLDS and HOLDS["a321_aft"] is S.A321_AFT
    h = S.A321_AFT
    vol = h.area * h.compartment_length
    assert abs(vol - 25.69) / 25.69 < 0.02  # AC 2-1-1 page 5, water volume aft
    assert abs(h.area - 25.42 / 8.15) / (25.42 / 8.15) < 0.02  # A321 forward compartment section
    assert abs(h.door_width - 1.82) / 1.82 < 0.02  # AC 2-7-0 page 12
    assert abs(h.door_height - 1.23) / 1.23 < 0.02
    assert abs(h.height - 1.24) / 1.24 < 0.02
    assert h.door_height <= h.height + 1e-9
    assert h.section_length == pytest.approx(h.compartment_length - h.bay_length, abs=1e-3)
    assert float(h.half_width_at(0.0)) * 2 == pytest.approx(1.43, rel=0.02)


@pytest.mark.parametrize("name", NAMES)
def test_width_at_matches_polygon(name):
    h = HOLDS[name]
    model, meta = _build(h, nets=False)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    width_at = meta["width_at"]
    for z in np.linspace(0.0, h.height, 61):
        assert abs(width_at(z) - _polygon_width(h.polygon, z)) < 1e-9
    # the collision walls sit on the polygon: rays cast from the centerline
    groups = np.zeros(6, np.uint8)
    groups[COLLISION_GROUP] = 1
    geomid = np.zeros(1, np.int32)
    x = 0.5 * h.section_length
    for z in np.linspace(0.02, h.height - 0.02, 25):
        for s in (-1.0, 1.0):
            d = mujoco.mj_ray(model, data, np.array([x, 0.0, z]), np.array([0.0, s, 0.0]), groups, 1, -1, geomid)
            assert d > 0
            assert abs(d - 0.5 * width_at(z)) < 1e-6, (z, s, d, width_at(z))
    # floor and ceiling
    mid = np.array([x, 0.0, 0.5 * h.height])
    up = mujoco.mj_ray(model, data, mid, np.array([0.0, 0.0, 1.0]), groups, 1, -1, geomid)
    down = mujoco.mj_ray(model, data, mid, np.array([0.0, 0.0, -1.0]), groups, 1, -1, geomid)
    assert abs(up - 0.5 * h.height) < 1e-6 and abs(down - 0.5 * h.height) < 1e-6
    # deep end wall
    d = mujoco.mj_ray(
        model, data, np.array([0.0, 0.0, 0.5 * h.height]), np.array([1.0, 0.0, 0.0]), groups, 1, -1, geomid
    )
    assert abs(d - h.section_length) < 1e-6


@pytest.mark.parametrize("name", NAMES)
def test_door_opening_is_open(name):
    h = HOLDS[name]
    model, meta = _build(h)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    groups = np.zeros(6, np.uint8)
    groups[COLLISION_GROUP] = 1
    geomid = np.zeros(1, np.int32)
    zc = h.door_sill + 0.5 * h.door_height
    side = np.array([0.0, float(h.door_side), 0.0])
    d = mujoco.mj_ray(model, data, np.array([h.door_x, 0.0, zc]), side, groups, 1, -1, geomid)
    assert d < 0, "a collision geom blocks the door opening"
    # beside the door the wall is closed
    x_beside = h.door_x + h.door_width / 2 + 0.3
    d = mujoco.mj_ray(model, data, np.array([x_beside, 0.0, zc]), side, groups, 1, -1, geomid)
    assert d > 0


@pytest.mark.parametrize("name", NAMES)
def test_geom_roles(name):
    model, meta = _build(HOLDS[name])
    col = set(meta["geoms"]["collision"])
    vis = set(meta["geoms"]["visual"])
    assert col and vis and not (col & vis)
    simple = {int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_PLANE)}
    for i in range(model.ngeom):
        n = model.geom(i).name
        if n in col:
            assert model.geom_contype[i] != 0 or model.geom_conaffinity[i] != 0, n
            assert model.geom_group[i] == COLLISION_GROUP, n
            assert int(model.geom_type[i]) in simple, n
        else:
            assert n in vis, n
            assert model.geom_contype[i] == 0 and model.geom_conaffinity[i] == 0, n
            assert model.geom_group[i] == VISUAL_GROUP, n


def _box_corners(data, bid):
    c = data.xpos[bid]
    R = data.xmat[bid].reshape(3, 3)
    s = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float) * BOX / 2
    return c + s @ R.T


def _inside(h, p, tol=0.006):
    x, y, z = p
    if not (h.x_min - tol <= x <= h.x_max + tol):
        return False
    if not (-tol <= z <= h.height + tol):
        return False
    return abs(y) <= float(h.half_width_at(min(max(z, 0.0), h.height))) + tol


def _drop_cases(h):
    """Start poses near each wall: deep end, door-end bulkhead, both side
    walls (away from the door), and a tilted throw at a side wall."""
    L = h.section_length
    zb = 0.03  # gap under the box
    zc = zb + BOX / 2
    hw = float(h.half_width_at(zb)) - BOX / 2 - 0.02
    yaw = 0.3
    q_yaw = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    q_id = [1, 0, 0, 0]
    return {
        "end_wall": ((L - BOX / 2 - 0.03, 0.0, zc), q_id, (0.8, 0, 0)),
        "bulkhead": ((h.x_min + BOX / 2 + 0.03, -h.door_side * 0.05, zc), q_id, (-0.8, 0, 0)),
        "left_wall": ((0.5 * L, hw, zc), q_id, (0, 0.8, 0)),
        "right_wall": ((0.5 * L, -hw, zc), q_id, (0, -0.8, 0)),
        "side_throw": ((0.6 * L, h.door_side * (hw - 0.12), zc + 0.12), q_yaw, (0.3, h.door_side * 1.5, 0.5)),
    }


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("case", ["end_wall", "bulkhead", "left_wall", "right_wall", "side_throw"])
def test_box_settles_inside(name, case):
    h = HOLDS[name]
    pos, quat, vel = _drop_cases(h)[case]
    model, meta = _build(h, with_box=(pos, quat, vel), nets=False, visual_detail=False)
    data = mujoco.MjData(model)
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "test_box")
    jadr = model.jnt_qposadr[model.body_jntadr[bid]]
    vadr = model.jnt_dofadr[model.body_jntadr[bid]]
    data.qvel[vadr : vadr + 3] = vel
    mujoco.mj_forward(model, data)
    for p in _box_corners(data, bid):
        assert _inside(h, p), f"start pose not inside: {p}"
    for _ in range(int(2.5 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        assert np.all(np.isfinite(data.qpos[jadr : jadr + 7]))
    for p in _box_corners(data, bid):
        assert _inside(h, p), f"box corner left the hold: {p}"
    speed = float(np.linalg.norm(data.qvel[vadr : vadr + 6]))
    assert speed < 0.02, f"box still moving: {speed}"
    # resting on the floor or on a wall, not sunk into it
    assert data.xpos[bid][2] > BOX / 2 - 0.01


@pytest.mark.parametrize("name", FP.HOLD_NAMES)
def test_paper_holds_unchanged(name):
    """The A320 and 737 holds build the same model as in the paper runs:
    the spec numbers, the polygon and the compiled model with and without
    visual detail match the stored fingerprint."""
    now = FP.normalized(FP.hold_fingerprint(name))
    bad = FP.diff(FP.reference("holds")[name], now)
    assert not bad, f"{name} changed at {bad[:10]}"
