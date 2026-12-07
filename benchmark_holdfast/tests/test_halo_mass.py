"""Mass-aware placement of HALO: stored loads, heavy bags low in top grips, chart limits and check budget options."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from holdfast.planners import heightmap as P
from holdfast.planners.core.checks import OracleArmChecker, headroom_ok
from holdfast.planners.halo import mass as MS
from holdfast.planners.halo.planner import Halo, HaloConfig, exec_headroom
from holdfast.robot import reach as R
from holdfast.sim import measures as ME

HOLD = "b737_aft"
DATA = Path(__file__).resolve().parent / "data"


def _zero_config(K):
    """HALO with every part off: far-to-near with K extra visible bags."""
    return HaloConfig(name=f"halo_zero_K{K}", K=K, L1=False, settle=False, lean="off", lam_la=0.0)


def _same_as_stored(reach, cfg_dict, placed, rejected, hold, seed, n_bags):
    table = reach(hold)
    bags = P.stream_for(hold, seed)[:n_bags]
    cfg = HaloConfig(**cfg_dict)
    sm, rej, _ = Halo(hold, cfg, table=table).pack(bags)
    got = [
        dict(id=int(p["id"]), center=[float(v) for v in p["center"]], face=p.get("face"), lean=bool(p.get("lean")))
        for p in sm.placed
    ]
    # same bags, faces and lean flags exactly. The centers may differ in the
    # last bit between Linux (the reference) and Windows, so 1e-9 m is allowed
    assert [(g["id"], g["face"], g["lean"]) for g in got] == [(r["id"], r["face"], r["lean"]) for r in placed]
    for g, r in zip(got, placed):
        assert g["center"] == pytest.approx(r["center"], abs=1e-9)
    assert sorted(int(r) for r in rejected) == rejected
    assert sorted(int(r) for r in rej) == rejected


@pytest.mark.slow
def test_mass_options_off_keep_the_stored_load(reach):
    """HALO with the mass options off (settle check off, first 20 bags of 737
    stream 100) places the same bags at the same centers as the stored load."""
    ref = json.loads((DATA / "halo_mass_off_reference.json").read_text(encoding="utf-8"))
    cfg = ref["config"]
    assert not cfg["mass_grip"] and cfg["lam_hi"] == 0 and cfg["spread"] == 0
    _same_as_stored(reach, cfg, ref["placed"], ref["rejected"], ref["hold"], ref["seed"], ref["n_bags"])


@pytest.mark.slow
def test_budget_options_off_keep_the_stored_load(reach):
    """HALO with the mass options on and the check budget options off (settle
    check off, first 16 bags of 737 stream 100) places the same bags at the
    same centers as the stored load."""
    ref = json.loads((DATA / "halo_mass_reference.json").read_text(encoding="utf-8"))
    for run in ref["runs"]:
        cfg = HaloConfig(**run["config"])
        assert cfg.mass_grip and cfg.lam_hi > 0 and cfg.spread > 0
        assert not cfg.pick_cache and cfg.budget_top == 0
        _same_as_stored(reach, run["config"], run["placed"], run["rejected"], ref["hold"], ref["seed"], ref["n_bags"])


def _pair():
    from holdfast.bags import example_bag

    heavy = example_bag("hard_large", seed=1)
    heavy.mass, heavy.uid = 25.0, 0
    light = example_bag("hard_medium", seed=2)
    light.mass, light.uid = 7.0, 1
    return light, heavy


def test_heavy_low_top_grip_and_light_high(reach):
    """A light bag and then a heavy bag in the 3-bag buffer of an empty 737
    hold. Without the mass options the buffer takes the light bag first and
    puts both on the floor. With them the heavy bag goes first, to the floor
    in a top grip, and the light bag is still loaded."""
    table = reach(HOLD)
    light, heavy = _pair()
    assert MS.needs_top(heavy) and not MS.needs_top(light)
    sm0, rej0, _ = Halo(HOLD, _zero_config(2), table=table).pack([light, heavy])
    assert not rej0 and sm0.placed[0]["id"] == light.uid
    assert all(p["zb"] == 0.0 for p in sm0.placed)
    cfg = _zero_config(2)
    cfg.mass_grip, cfg.lam_hi = True, 6.0
    sm, rej, _ = Halo(HOLD, cfg, table=table).pack([light, heavy])
    assert not rej
    first, second = sm.placed
    assert first["id"] == heavy.uid and first["face"] == "top" and first["zb"] < cfg.z_ref
    assert second["id"] == light.uid


def test_mass_helpers_follow_the_chart():
    lims = [MS.side_limit(lv, 0.28) for lv in (0.10, 0.20, 0.30, 0.40)]
    assert lims == sorted(lims, reverse=True) and 17.0 < lims[0] < 20.0 and 10.0 < lims[-1] < 12.0
    # a top grip: 35 kg hanging minus the 4.5 kg gripper
    grid = np.round(np.arange(0.0, 40.0 + 1e-9, 0.1), 3)
    top = float(grid[R.payload_rules_table(1, 1.0, 0.0, grid, 0.15)].max())
    assert 30.0 <= top <= 31.0
    # a 0.30 m deep bag: a 20 kg bag needs a top grip, a 12 kg bag does not
    assert 12.0 < MS.side_limit(0.15, 0.28) < 20.0
    pol = object.__new__(Halo)
    pol.mcfg = HaloConfig(lam_hi=2.0)
    assert pol._mass_term(True, 0.0) == 0.0 and pol._mass_term(False, 0.0) == -2.0
    assert pol._mass_term(True, 0.6) == -2.0 and pol._mass_term(False, 0.6) == 0.0
    pol.stats = dict(side_dropped=0)
    opts = [(1, 0.0, 0.0), (0, 0.1, 0.0), (1, 0.2, 0.0)]
    assert pol._grip_rule(True, opts) == [(1, 0.0, 0.0), (1, 0.2, 0.0)]
    assert pol._grip_rule(False, opts)[0] == (0, 0.1, 0.0)


def test_exec_headroom_and_load_shares():
    for zb, h, carry in ((0.0, 0.3, 0.015), (0.6, 0.5, 0.65), (0.5, 0.55, 0.52)):
        assert exec_headroom(zb, h, carry, 1.19) == bool(headroom_ok(zb, h, max(carry, zb + 0.025), 1.19))

    class B:
        def __init__(self, uid):
            self.uid = uid

    bags = [B(i) for i in range(6)]
    placed = [dict(id=0, size=(1, 1, 1)), dict(id=2, size=(1, 1, 1)), dict(id=3, size=(1, 1, 2))]
    ls = ME.load_shares(bags, placed)
    assert ls["n_window"] == 4 and ls["rejected_full"] == [1] and ls["loaded_full"] == 0.75
    assert abs(ls["loaded_last"] - 0.75) < 1e-12
    split = ME.mass_split([dict(mass=20.0, center=(0, 0, 0.1)), dict(mass=5.0, center=(0, 0, 1.0))], 1.2)
    assert split["low"]["mass_share"] == 0.8 and split["high"]["n"] == 1


def test_failed_lift_uses_no_more_checks(reach):
    """With the lift cache on, a slot whose lift (same bag, grip and stand
    offset) already failed is refused without using a check, and a slot with
    another stand offset still gets its exact check."""
    table = reach(HOLD)
    chk = OracleArmChecker(HOLD, table, max_checks=5, extras=True)
    chk.pick_cache = {}
    sm = P.SectionMap(HOLD, reach=table)
    size, bottom, mass, bx, by = (0.4, 0.5, 0.3), (5.0, 0.0, 0.0), 20.0, 4.0, 0.0
    _, tcp_rel, com = P.grip_geometry(1, size)
    tcp_c = np.asarray(bottom) + tcp_rel + np.array([-P.PUSH, 0.0, 0.025]) - np.array([bx, 0.0, 0.0])
    chk.pick_cache[chk.pick_key(1, by, tcp_c, mass, com, size)] = False
    assert not chk.clear_exact(sm, 1, bx, by, size, bottom, mass)
    assert chk.n_checks == 0 and chk.n_pick_cached == 1
    chk.clear_exact(sm, 1, bx - 0.1, by, size, bottom, mass)
    assert chk.n_checks == 1 and chk.n_pick_cached == 1


def test_top_grip_bag_gets_its_budget(reach):
    """budget_top sets the exact check budget of a bag that needs a top grip,
    and a light bag keeps the budget of the headroom rule."""
    table = reach(HOLD)
    light, heavy = _pair()
    cfg = _zero_config(0)
    cfg.L1, cfg.budget_top = True, 96
    pol = Halo(HOLD, cfg, table=table)
    sm = pol.sm
    assert pol.actions(sm, sm.candidates(heavy.dims, "robot"), heavy, 0, 1)
    assert pol.chk.max_checks == 96
    assert pol.actions(sm, sm.candidates(light.dims, "robot"), light, 0, 1)
    assert pol.chk.max_checks == cfg.budget_l1
