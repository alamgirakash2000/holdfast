"""Lean-to-wall placements: lean poses touch the wall without overlap, and the occupancy grid holds the bag volume."""

from __future__ import annotations

import math

import numpy as np
import pytest
from reference_loops import pack_lean

from holdfast.planners import heightmap as P
from holdfast.planners.core import placements as LP


def _seg_dist(p, a, b):
    ab = b - a
    t = np.clip((p - a) @ ab / (ab @ ab), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


def _wall_dist(hold, p, side):
    chain = np.asarray(hold.right_wall, float) * np.array([side, 1.0])
    return min(_seg_dist(np.asarray(p, float), chain[k], chain[k + 1]) for k in range(len(chain) - 1))


@pytest.fixture(scope="module")
def lean_map():
    hold = "a320_aft"
    bags = P.stream_for(hold, 101)  # a development stream
    sm, _ = pack_lean(bags, hold, max_bags=30)
    return sm


def test_lean_poses_touch_wall_without_overlap(lean_map):
    sm = lean_map
    lean = [p for p in sm.placed if p.get("lean")]
    assert len(lean) >= 3
    for p in lean:
        c = np.asarray(p["corners"], float)
        side = p["side"]
        # the two outer corners sit LEAN_GAP inboard of the wall, the inner ones well inside
        for k in (0, 1):
            assert abs(_wall_dist(sm.hold, c[k], side) - LP.LEAN_GAP) < 1.5e-3
        for k in (2, 3):
            hw = float(sm.hold.half_width_at(min(max(c[k, 1], 0.0), sm.hold.height)))
            assert abs(c[k, 0]) <= hw - LP.WALL_MARGIN + 1e-6
        # the roll matches the slope of the face on the wall
        e = c[1] - c[0]
        slope = math.degrees(math.atan2(abs(e[1]), abs(e[0])))
        assert abs(slope - p["lean_deg"]) < 1e-6
        assert c[:, 1].min() >= -1e-9 and c[:, 1].max() <= sm.C - LP.CEIL_MARGIN + 1e-9
    xr, cs = sm.boxes()
    dep = LP.sat_depth(cs, cs, margin=0.0)
    for i in range(len(xr)):
        for j in range(i + 1, len(xr)):
            ox = min(xr[i, 1], xr[j, 1]) - max(xr[i, 0], xr[j, 0])
            assert not (ox > 1e-3 and dep[i, j] > 1e-3), (i, j, ox, dep[i, j])


def test_occupancy_matches_bag_volume(lean_map):
    sm = lean_map
    st = sm.occ.stats()
    vol = sum(float(np.prod(p["size"])) for p in sm.placed)
    assert abs(st["occupied"] - vol) / vol < 0.01
    assert abs(st["fill"] - sm.fill_rate()) < 0.005
    # one leaning bag alone: its voxels hold its own volume, and part of it lies over the wall
    occ = LP.OccupancyGrid(sm.hold)
    p = next(p for p in sm.placed if p.get("lean"))
    added = occ.add(p["x_lo"], p["x_hi"], p["corners"])
    v = float(np.prod(p["size"]))
    assert abs(added - v) / v < 0.02
    assert occ.stats()["wall_fill"] > 0
