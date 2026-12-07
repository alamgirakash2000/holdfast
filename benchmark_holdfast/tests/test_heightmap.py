"""Heightmap planners: placements stay inside the hold, the settle update of the map, and the paper fingerprint."""

from __future__ import annotations

import copy

import fingerprint as FP
import numpy as np
import pytest
from reference_loops import pack_stream

from holdfast.planners import heightmap as P
from holdfast.sim import settled as ST
from holdfast.sim.scene import build_scene


def _check_inside(sm: P.SectionMap):
    hold = sm.hold
    for p in sm.placed:
        (cx, cy, cz), (ex, ey, ez) = p["center"], p["size"]
        zb = cz - ez / 2
        assert zb >= -1e-9
        assert zb + ez <= hold.height + 1e-6, "bag above the ceiling"
        assert abs(cy) + ey / 2 <= float(hold.half_width_at(zb)) + 1e-6, "bag in the side wall"
        assert cx - ex / 2 >= -1e-9 and cx + ex / 2 <= hold.section_length + 1e-6


# robot access runs the arm checks of every slot, which takes minutes
MODES = [pytest.param(m, marks=pytest.mark.slow) if m == "robot" else m for m in P.ACCESS]


@pytest.mark.parametrize("mode", MODES)
def test_heuristics_place_inside_walls_and_under_ceiling(mode, reach):
    table = reach("a220_aft") if mode == "robot" else None
    bags = P.stream_for("a220_aft", 3)[:40]
    for heur in P.HEURISTICS:
        sm, rej, _ = pack_stream(bags, "a220_aft", mode, heur, reach=table)
        assert len(sm.placed) >= 10, f"{heur} {mode} placed only {len(sm.placed)} bags"
        _check_inside(sm)
        if mode == "robot":
            assert all(p["face"] in ("side", "top") for p in sm.placed)


def test_displaced_bag_is_seen_in_the_next_plan():
    """Settle update of executed runs: a placed bag that ends a few cm off its
    planned pose is where the next plan sees it. A move under 5 mm leaves the
    map as it is."""
    hold = "b737_aft"
    bags = P.stream_for(hold, 0)[:3]
    for i, b in enumerate(bags):
        b.uid = i
    sm = P.SectionMap(hold)

    def place(sm, bag):
        cands = sm.candidates(bag.dims, "top")
        ci, k, info = P.choose("FAR2NEAR", cands, sm, "top", bag.mass)
        return sm.place(cands[ci], k, bag, info)

    for b in bags[:2]:
        place(sm, b)
    scene = build_scene(hold, bags=bags, bag_visual=False, visual_detail=False)
    for p in sm.placed:
        scene.spawn(p["id"], pos=p["center"], quat=P.perm_quat(p["perm"]))
    a = sm.placed[0]
    c0 = np.asarray(a["center"], float)
    quat = P.perm_quat(a["perm"])
    H0 = sm.H.copy()
    # 3 mm is under the threshold: nothing changes
    scene.spawn(0, pos=c0 + [0.0, 0.003, 0.0], quat=quat)
    assert ST.observe(sm, scene) == {} and np.array_equal(sm.H, H0) and "settled" not in a
    # 3 cm toward the door and 4 cm toward the middle of the hold
    stale = copy.deepcopy(sm)
    c1 = c0 + [-0.03, 0.04 * -np.sign(c0[1]), 0.0]
    scene.spawn(0, pos=c1, quat=quat)
    moved = ST.observe(sm, scene)
    assert list(moved) == [0] and abs(moved[0] - 0.05) < 1e-6
    assert np.allclose(a["center"], c1) and np.allclose(a["planned_center"], c0)
    lo, hi = c1 - np.asarray(a["size"]) / 2, c1 + np.asarray(a["size"]) / 2
    # the heightmap covers the moved bag where it is now (the planned map had holes there)
    m, r = ST.CELL_MARGIN, sm.res
    i0, i1 = int(np.floor((lo[0] + m) / r)), int(np.ceil((hi[0] - m) / r))
    j0, j1 = int(np.floor((lo[1] + m - sm.y0) / r)), int(np.ceil((hi[1] - m - sm.y0) / r))
    assert stale.H[i0:i1, j0:j1].min() < hi[2] - 0.1
    assert sm.H[i0:i1, j0:j1].min() >= hi[2] - 1e-9

    def worst_overlap(mp, bag):
        # deepest overlap of any slot of the next bag with the moved bag
        worst = 0.0
        for c in mp.candidates(bag.dims, "top"):
            dx, dy, dz = c["o"]
            x1 = (c["I"] + c["a"]) * mp.res
            y0 = mp.y0 + (c["J"] + c["b"] / 2) * mp.res - dy / 2
            ov = np.minimum.reduce(
                [
                    np.minimum(x1, hi[0]) - np.maximum(x1 - dx, lo[0]),
                    np.minimum(y0 + dy, hi[1]) - np.maximum(y0, lo[1]),
                    np.minimum(c["zb"] + dz, hi[2]) - np.maximum(c["zb"], lo[2]),
                ]
            )
            worst = max(worst, float(ov.max(initial=0.0)))
        return worst

    # the planned map offers slots that cut into the moved bag, the next plan does not
    assert worst_overlap(stale, bags[2]) > 0.008
    assert worst_overlap(sm, bags[2]) <= m + 1e-9


@pytest.mark.parametrize("name", FP.HOLD_NAMES)
def test_heightmap_loads_unchanged(name):
    """Far-to-near and deepest-bottom-left loads of 60 bags of development
    stream 100 with top and side access match the stored fingerprint."""
    now = FP.normalized(FP.planner_fingerprint(name))
    bad = FP.diff(FP.reference("planner")[name], now)
    assert not bad, f"{name} changed at {bad[:10]}"
