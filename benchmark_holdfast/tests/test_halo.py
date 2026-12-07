"""HALO: with its parts off it is far-to-near, a planned load through the runner, lean poses placed by the executor."""

from __future__ import annotations

import json
import math

import mujoco
import numpy as np
import pytest
from reference_loops import pack_buffer, pack_stream

from holdfast import runner
from holdfast.hold.specs import HOLDS
from holdfast.planners import heightmap as P
from holdfast.planners import registry as REG
from holdfast.planners.core import placements as LP
from holdfast.planners.core import search as S
from holdfast.planners.halo.planner import NO_LEAN_KINDS, Halo, HaloConfig
from holdfast.robot import RobotController
from holdfast.sim import executor as E
from holdfast.sim import motion as M
from holdfast.sim.scene import build_scene

HOLD = "b737_aft"


def _zero_config(K):
    """HALO with every part off: far-to-near (K = 0) or far-to-near with the look-ahead buffer (K > 0)."""
    return HaloConfig(name=f"halo_zero_K{K}", K=K, L1=False, settle=False, lean="off", lam_la=0.0)


@pytest.mark.slow
def test_zero_config_is_far_to_near_and_buffer(reach):
    table = reach(HOLD)
    bags = P.stream_for(HOLD, 100)[:25]
    f2n, f2n_rej, _ = pack_stream(bags, HOLD, "robot", "FAR2NEAR", reach=table)
    m0, m0_rej, _ = Halo(HOLD, _zero_config(0), table=table).pack(bags)
    assert [p["id"] for p in m0.placed] == [p["id"] for p in f2n.placed]
    assert [p["center"] for p in m0.placed] == [p["center"] for p in f2n.placed]
    assert sorted(m0_rej) == sorted(f2n_rej)
    buf, buf_rej = pack_buffer(HOLD, bags, 2, table)
    m2, m2_rej, _ = Halo(HOLD, _zero_config(2), table=table).pack(bags)
    assert [p["id"] for p in m2.placed] == [p["id"] for p in buf.placed]
    assert [p["center"] for p in m2.placed] == [p["center"] for p in buf.placed]
    assert sorted(m2_rej) == sorted(buf_rej)


@pytest.mark.slow
def test_planned_halo_load_end_to_end(tmp_path):
    """HALO (headroom rule, settle check, buffer, beam, floor corner lean) on
    the first 10 bags of a development stream, through the planned job of the runner."""
    name, kind, cfg = REG.spec("halo")
    assert kind == "halo" and cfg["lean"] == "floor" and cfg["L1"] and cfg["settle"]
    (job,) = runner.make_jobs(tmp_path, [HOLD], [100], ["halo"], mode="plan", n_bags=10)
    path = runner.run_job(job)
    assert not path.startswith("error"), path
    d = json.loads(runner.job_file(job).read_text(encoding="utf-8"))
    row = d["row"]
    assert row["planner"] == "halo" and d["kind"] == "halo" and d["config"] == cfg
    assert row["n_placed"] >= 4 and row["n_placed"] + row["n_rejected"] == 10
    assert row["dec_n"] >= row["n_placed"] and math.isfinite(row["dec_max"])
    assert 0.0 < row["feasible_fill"] <= row["fill"] + 1e-12
    hold = HOLDS[HOLD]
    for p in d["placed"]:
        (cx, cy, cz), (sx, sy, sz) = p["center"], p["size"]
        if not p["lean"]:
            assert cz + sz / 2 + 0.025 <= hold.height - 0.03 + 1e-6  # carry headroom
            assert abs(cy) + sy / 2 <= float(hold.half_width_at(cz - sz / 2)) + 1e-6
        assert -1e-6 <= cx - sx / 2 and cx + sx / 2 <= hold.section_length + 1e-6


def _execute_and_settle(bag, rec, table, seed):
    """Place one bag at rec with the planned cycle in an empty 737, then let it settle for 1 s more."""
    scene = build_scene(HOLD, bags=[bag], bag_visual=False, visual_detail=False)
    rc = RobotController(scene.model, scene.data, "robot")
    rc.reset(q_arm=rc.Q_STOW, base_pose=(0.6, 0.0, 0.0))
    rc.reset(q_arm=E.ready_pose(rc, table, scene.ceiling), base_pose=(0.6, 0.0, 0.0))
    res = E.execute(scene, rc, 0, rec, table=table, seed=seed, world=M.ArmWorld(rc, scene.ceiling))
    for _ in range(int(round(1.0 / scene.model.opt.timestep))):
        rc.update()
        mujoco.mj_step(scene.model, scene.data)
    pos = scene.data.xpos[scene.bag_body[0]]
    return res, float(np.linalg.norm(pos - np.asarray(rec["center"])))


def test_floor_corner_lean_is_placed_by_the_executor(reach):
    """A bag of development stream 100 in a floor corner lean pose of the empty
    737 hold: the planned cycle carries it in the rolled side grip, places it,
    and after 1 s more of settling it is within 3 cm of its planned pose."""
    table = reach(HOLD)
    sm = LP.LeanSectionMap(HOLD, reach=table, occupancy=False)
    chk = LP.LeanArmChecker(HOLD, table)
    pick = None
    for bag in P.stream_for(HOLD, 100)[:20]:
        if bag.kind in NO_LEAN_KINDS:
            continue
        for lc in sm.lean_candidates(bag.dims, "floor"):
            opts = [o for o in LP.lean_robot_options(sm, lc, bag.mass) if chk.clear_lean(sm, o[1], o[2], lc, bag.mass)]
            if opts:
                pick = (bag, lc, opts[0])
                break
        if pick:
            break
    assert pick is not None
    bag, lc, (_, bx, by) = pick
    bag.uid = 0
    rec = sm.place_lean(lc, bag, dict(face="side", stand=(bx, by), carry_bottom=lc.z_low + 0.025))
    assert rec["lean"] and rec["on_floor"] and rec["lean_deg"] > 10.0
    res, err = _execute_and_settle(bag, rec, table, seed=100)
    assert res["success"], res["info"].get("error")
    assert res["info"]["executor"] == "planned" and res["info"]["lean"]
    assert err <= 0.03


def _lean_halo(table):
    cfg = HaloConfig(name="halo_lean", lean_check=True, lean_rule=True, mass_grip=True)
    m = Halo(HOLD, cfg, table=table)
    assert m.chk.lean_cycle
    return m


def test_carton_gets_no_lean_pose(reach):
    """A 15 kg carton of development stream 101. Without the lean rule HALO
    offers it floor corner lean poses. With the rule it gets none."""
    table = reach(HOLD)
    carton = P.stream_for(HOLD, 101)[0]
    assert carton.kind == "carton"
    plain = Halo(HOLD, HaloConfig(name="halo_plain"), table=table)
    assert plain._lean_items(plain.sm, carton)
    m = _lean_halo(table)
    assert m._lean_items(m.sm, carton) == []
    assert m.stats["lean_rule_cut"] > 0
    assert not any(LP.lean_bag_ok(carton, lc) for lc in m.sm.lean_candidates(carton.dims, "floor"))


def test_suitcase_lean_is_planned_and_placed(reach):
    """A 13 kg hard suitcase of development stream 101 in the empty 737 hold.
    HALO with the lean options plans a floor corner lean pose for it (the lean
    rule and the lean check of the executor cycle pass), the executor places
    it, and after 1 s more of settling it is within 3 cm of its planned pose."""
    table = reach(HOLD)
    bag = P.stream_for(HOLD, 101)[3]
    assert bag.kind.startswith("hard_")
    bag.uid = 0
    m = _lean_halo(table)
    items = m._lean_items(m.sm, bag)
    assert items and all(LP.lean_bag_ok(bag, c["lean"]) for c in items)
    m.chk.n_checks, m.chk.max_checks = 0, 48
    act = None
    for ci, c in enumerate(items):
        opts = LP.lean_robot_options(m.sm, c["lean"], bag.mass, lean_cycle=True)
        act = m._try_lean(m.sm, items, bag, 0, ci, opts, True, 0.0, 0)
        if act is not None:
            break
    assert act is not None
    rec = S.place_action(m.sm, items, act, bag)
    assert rec["lean"] and rec["on_floor"] and rec["lean_deg"] > 10.0
    res, err = _execute_and_settle(bag, rec, table, seed=101)
    assert res["success"], res["info"].get("error")
    assert res["info"]["lean"]
    assert err <= 0.03
