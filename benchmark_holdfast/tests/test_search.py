"""Placement search with exact arm checks: lever settings, the far-to-near limit case and placements inside the hold."""

from __future__ import annotations

import math

import pytest
from reference_loops import pack_buffer, pack_stream

from holdfast.hold.specs import HOLDS
from holdfast.planners import heightmap as P
from holdfast.planners.core import search as S

HOLD = "b737_aft"


def test_unknown_lever_refused():
    with pytest.raises(NotImplementedError):
        S.Oracle(HOLD, S.OracleConfig(L4=True), table=object())


def test_levers_change_the_checker(reach):
    table = reach(HOLD)
    o0 = S.Oracle(HOLD, S.OracleConfig(name="O0"), table=table)
    l1 = S.Oracle(HOLD, S.OracleConfig(name="L1", L1=True, settle=False), table=table)
    assert not o0.chk.extras and l1.chk.extras
    assert o0.settler is not None
    assert S.Oracle(HOLD, S.OracleConfig(name="O0_nosettle", settle=False), table=table).settler is None


@pytest.mark.slow
def test_zero_weights_are_far2near(reach):
    """With every lever weight at zero and the settle check off, the search is
    far-to-near, and with the buffer on it is far-to-near with the buffer."""
    table = reach(HOLD)
    bags = P.stream_for(HOLD, 100)[:25]
    f2n, _, _ = pack_stream(bags, HOLD, "robot", "FAR2NEAR", reach=table)
    zero = S.OracleConfig(L2=True, L6=True, settle=False)
    o0, _, _ = S.Oracle(HOLD, zero, table=table).pack(bags)
    assert [p["id"] for p in o0.placed] == [p["id"] for p in f2n.placed]
    assert math.isclose(o0.fill_rate(), f2n.fill_rate())
    buf, buf_rej = pack_buffer(HOLD, bags, 2, table)
    o3, o3_rej, _ = S.Oracle(HOLD, S.OracleConfig(K=2, L5=True, settle=False), table=table).pack(bags)
    assert [p["id"] for p in o3.placed] == [p["id"] for p in buf.placed]
    assert [p["center"] for p in o3.placed] == [p["center"] for p in buf.placed]
    assert sorted(o3_rej) == sorted(buf_rej)


@pytest.mark.parametrize("name", ["L1L2_K0", "FULL_K1"])
def test_search_places_inside_the_hold(name, reach):
    table = reach(HOLD)
    hold = HOLDS[HOLD]
    w = S.Weights(lam_rfv=0.1, lam_contact=0.1, lam_block=0.1, lam_mass=0.1, lam_easy=0.1, lam_la=0.1)
    if name == "L1L2_K0":
        cfg = S.OracleConfig(name=name, L1=True, L2=True, weights=w)
    else:
        cfg = S.OracleConfig(name=name, L1=True, L2=True, K=1, L5=True, L6=True, weights=w)
    cfg.settle = True
    bags = P.stream_for(HOLD, 100)[:14]
    sm, rej, info = S.Oracle(HOLD, cfg, table=table).pack(bags)
    assert len(sm.placed) >= 4
    assert len(sm.placed) + len(rej) == len(bags)
    for p in sm.placed:
        (cx, cy, cz), (sx, sy, sz) = p["center"], p["size"]
        zb, top = cz - sz / 2, cz + sz / 2
        assert top <= hold.height + 1e-6  # under the ceiling
        assert -1e-6 <= cx - sx / 2 and cx + sx / 2 <= hold.section_length + 1e-6
        # the walls flare outward, so the outer bottom edge is the binding point
        assert abs(cy) + sy / 2 <= float(hold.half_width_at(zb)) + 1e-6
        if cfg.L1:
            assert max(p["carry_bottom"], zb + 0.025) + sz <= hold.height - 0.03 + 1e-6
        assert p["face"] in ("side", "top")
