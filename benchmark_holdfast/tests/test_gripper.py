"""Gripper option: defaults, model and payload numbers, foam cells, cache names, contact area, lift, end wall grip."""

from __future__ import annotations

import dataclasses
import math

import mujoco
import numpy as np
import pytest

from holdfast.robot import RobotController, add_robot
from holdfast.robot import payload as PL
from holdfast.robot.specs import BAGGAGE_GRIPPER, GripperSpec


def test_gripper_option(gripper):
    from holdfast.runner import RunOptions

    assert PL.gripper_name() == "baggage" and PL.gripper_spec() is BAGGAGE_GRIPPER
    assert RunOptions().gripper == "baggage"
    gripper(" Plate ")
    assert PL.gripper_name() == "plate" and PL.gripper_spec() == GripperSpec()
    with pytest.raises(ValueError):
        gripper("claw")
    assert PL.gripper_name() == "plate"
    gripper("baggage")
    assert PL.gripper_name() == "baggage"


def test_baggage_gripper_numbers():
    g = BAGGAGE_GRIPPER
    assert g.plate_size == (0.40, 0.28)
    assert g.mass == pytest.approx(4.5)
    assert g.suction_force == pytest.approx(0.4 * 40e3 * 0.40 * 0.28)
    assert PL.SUCTION_LEVELS["baggage"]["polyester"] == 0.7 > PL.SUCTION_LEVELS["plate"]["polyester"]


def _robot():
    s = mujoco.MjSpec()
    s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
    info = add_robot(s, prefix="robot")
    m = s.compile()
    return m, info


@pytest.mark.parametrize("name", ["plate", "baggage"])
def test_gripper_in_the_model_and_the_payload(gripper, name):
    gripper(name)
    g = PL.gripper_spec()
    m, info = _robot()
    size = m.geom_size[m.geom("robot/suction_pad").id]
    assert np.allclose(2 * size[:2], g.plate_size)
    assert np.allclose(2 * m.geom_size[m.geom("robot/plate").id][:2], g.plate_size)
    sub = m.body_subtreemass[m.body("robot/gripper").id]
    assert sub == pytest.approx(g.mass) and info["gripper_mass"] == pytest.approx(g.mass)
    assert float(m.actuator_gainprm[m.actuator("robot/act_suction").id, 0]) == pytest.approx(g.suction_force)
    # the gripper mass counts against the UR30 chart
    mt, _ = PL.combined_cog(20.0, (0.0, 0.0, 0.2))
    assert mt == pytest.approx(20.0 + g.mass)


def test_foam_cells(gripper):
    from holdfast.robot import build as B

    gripper("plate")
    m, _ = _robot()
    pad = m.geom("robot/suction_pad").id
    assert m.geom_contype[pad] and m.geom_solref[pad][0] == pytest.approx(B.FOAM_TIMECONST)
    assert not any(m.geom(i).name.startswith("robot/suction_cell") for i in range(m.ngeom))
    gripper("baggage")
    m, _ = _robot()
    g = BAGGAGE_GRIPPER
    pad = m.geom("robot/suction_pad").id
    sb = m.geom_bodyid[pad]
    # the full foam box is only drawn, the cells take the contacts
    assert m.geom_contype[pad] == 0 and m.geom_conaffinity[pad] == 0
    cells = [i for i in range(m.ngeom) if m.geom(i).name.startswith("robot/suction_cell")]
    nx, ny = B.FOAM_CELLS
    assert len(cells) == nx * ny
    area = 0.0
    for i in cells:
        assert m.geom_bodyid[i] == sb and m.geom_contype[i] and m.geom_priority[i] == 3
        assert m.geom_friction[i][0] == pytest.approx(g.foam_friction)
        assert m.geom_gap[i] == pytest.approx(g.reach_gap)
        assert m.geom_solref[i][0] == pytest.approx(B.FOAM_TIMECONST * math.sqrt(nx * ny))
        assert m.geom_size[i][2] == pytest.approx(g.foam_thickness / 2)
        area += 4 * m.geom_size[i][0] * m.geom_size[i][1]
        lo = np.abs(m.geom_pos[i][:2]) + m.geom_size[i][:2]
        assert np.all(lo <= np.array(g.plate_size) / 2 + 1e-9)
    # the cells tile the plate
    assert area == pytest.approx(g.plate_size[0] * g.plate_size[1])


def test_gripper_mass_lowers_the_side_grip_limit(gripper):
    masses = np.arange(5.0, 30.0, 0.05)
    best = {}
    for name in ("plate", "baggage"):
        gripper(name)
        ok = PL.envelope_ok_table(0, masses, 0.255, 0.04, 0.064)
        best[name] = float(masses[ok].max())
    assert best["baggage"] < best["plate"]


def test_cache_names_differ(gripper):
    from holdfast.robot import reach as R

    bag = R.cache_path("b737_aft").name
    assert bag == "reach_b737_aft_ur30_1d2fe1cd04_baggage.npz"
    gripper("plate")
    plate = R.cache_path("b737_aft").name
    assert plate == "reach_b737_aft_ur30_38b2054c81_plate.npz"
    assert bag != plate
    gripper("baggage")
    assert R.cache_path("b737_aft").name == bag


def test_contact_area_is_the_overlap():
    from holdfast.planners.heightmap import grip_geometry

    big = (0.70, 0.44, 0.32)
    for face in ("side", "top"):
        mat, tcp, _ = grip_geometry(face, big)
        assert PL.contact_frac(mat, tcp, big) == pytest.approx(1.0)
    # side grip of a low, narrow face: 0.35 m of the 0.40 m plate width and
    # 0.185 m of its 0.28 m height lie on the face
    small = (0.25, 0.35, 0.20)
    mat, tcp, _ = grip_geometry("side", small)
    assert PL.contact_frac(mat, tcp, small) == pytest.approx(0.35 * 0.185 / (0.40 * 0.28))
    bag = dataclasses.replace(_fabric_bag(), dims=small)
    assert PL.grip_level(bag, mat, tcp, small) == pytest.approx(0.7 * 0.35 * 0.185 / (0.40 * 0.28))


def _fabric_bag():
    from holdfast.bags.spec import example_bag

    b = example_bag("duffel", seed=1)
    # 25 kg, CoM 4 cm and 3 cm off the box center across the top face
    return dataclasses.replace(b, mass=25.0, com_offset=(0.04, 0.03, 0.0), uid=0)


def _seed_list(pan_center: float = 0.0):
    """Joint seeds for the first inverse kinematics around a pan angle."""
    seeds = []
    for pan in (pan_center - 0.25, pan_center + 0.25):
        for lift in (0.3, -0.3, -0.7):
            for elbow in (1.0, -1.0, 1.8, -1.8):
                for w1 in (2.3, -2.3, 1.0, -1.0):
                    for w2 in (-1.5708, 1.5708):
                        seeds.append([pan, lift, elbow, w1, w2, 0.0])
    return seeds


def _top_lift(name, gripper):
    """Grip the fabric bag on its top face on the belt end and lift it 5 cm.
    Returns (seal lost, bag rise, plate pull, (number of pad contacts, their total pull))."""
    from holdfast.planners.heightmap import grip_geometry
    from holdfast.sim import executor as E
    from holdfast.sim.scene import build_scene

    gripper(name)
    bag = _fabric_bag()
    assert bag.material in ("polyester", "nylon")
    scene = build_scene("b737_aft", bags=[bag], visual_detail=False, bag_visual=False)
    m, d = scene.model, scene.data
    rc = RobotController(m, d, "robot")
    bid = int(scene.bag_body[0])
    x0 = float(rc.base_pose()[0])
    scene.set_pad(x0 + 1.0, 0.0)
    scene.spawn(0)
    H = scene.ceiling
    ik_kw = dict(ceiling_z=H, ceiling_margin=0.03, ignore_bodies=(bid,))
    size = tuple(bag.dims)
    mat, tcp_rel, com_tool = grip_geometry("top", size)
    run = E._Runner(scene, rc, 0)
    run.step(0.5)
    top = d.xpos[bid] + np.array([tcp_rel[0], 0.0, size[2] / 2])
    pre = top + np.array([0.0, 0.0, 0.06])
    seeds = [np.array(s) for s in _seed_list(math.atan2(pre[1] - d.xpos[bid][1], 1.0))]
    q, ok, err = rc.ik(pre, mat, q_init=seeds[0], seeds=seeds[1:], prefer="clearance", **ik_kw)
    assert ok, err
    d.qpos[rc.arm_qadr] = q
    d.ctrl[rc.arm_act] = q
    mujoco.mj_forward(m, d)
    rc.hold()
    run.step(0.3)
    rc.move_tcp(top - np.array([0.0, 0.0, 0.001]), mat, max_lin_speed=0.05, **ik_kw)
    run.step(0.0, until_done=True, phase="approach")
    level = PL.grip_level(bag, mat, tcp_rel, size)
    rc.suction(True, level=level)
    run.step(0.4, phase="grip")
    assert rc.suction_in_contact()
    z0 = float(d.xpos[bid][2])
    rc.attach(bid)
    rc.set_payload(bag.mass, tuple(com_tool), ramp=0.6)
    run.step(0.7, phase="payload")
    rc.move_tcp(top + np.array([0.0, 0.0, 0.05]), mat, max_lin_speed=0.05, **ik_kw)
    run.step(0.0, until_done=True, phase="lift")
    run.step(1.0, phase="hold")
    force = float(m.actuator_gainprm[rc.suction_act, 0]) * level
    # the pull spread over the pad contacts adds up to the suction command
    pull = rc.adhesion_forces()
    spread = (len(pull), float(np.linalg.norm(sum(f for _, f in pull))) if pull else 0.0)
    return run.seal_lost, float(d.xpos[bid][2]) - z0, force, spread


def test_baggage_gripper_lifts_25kg_fabric_bag_the_plate_drops(gripper):
    lost_p, rise_p, f_p, _ = _top_lift("plate", gripper)
    lost_b, rise_b, f_b, (n_pull, pull) = _top_lift("baggage", gripper)
    assert f_p == pytest.approx(1500.0 * 0.4) and f_b == pytest.approx(1792.0 * 0.7)
    assert lost_p and rise_p < 0.02
    assert not lost_b and rise_b > 0.04
    assert n_pull > 4 and pull == pytest.approx(f_b, rel=0.02)


def test_top_grip_against_the_737_end_wall_is_placed(reach):
    """A hard case of 0.41 x 0.38 x 0.20 m and 12 kg in a top grip, placed
    against the 737 end wall with the baggage gripper. The plate edge stays
    3 cm inside the far face (heightmap.TOP_EDGE_IN), so the push line keeps
    the plate and the wrist off the wall, and the bag is placed."""
    from holdfast.planners import heightmap as P
    from holdfast.sim import executor as E
    from holdfast.sim import motion as M
    from holdfast.sim.scene import build_scene

    assert PL.gripper_name() == "baggage"
    table = reach("b737_aft")
    size = (0.41, 0.38, 0.20)
    base = next(b for b in P.stream_for("b737_aft", 0) if b.kind == "hard_small")
    bag = dataclasses.replace(base, dims=size, mass=12.0, com_offset=(0.0, 0.0, 0.0), uid=0)
    mat, tcp, _ = P.grip_geometry("top", size)
    hx = abs(mat[0, 0]) * 0.40 + abs(mat[0, 1]) * 0.28  # plate length along x
    assert size[0] / 2 - (tcp[0] + hx / 2) == pytest.approx(P.TOP_EDGE_IN["baggage"])
    assert PL.contact_frac(mat, tcp, size) == pytest.approx((0.41 - 0.03) * 0.28 / (0.40 * 0.28))

    scene = build_scene("b737_aft", bags=[bag], visual_detail=False, bag_visual=False)
    rc = RobotController(scene.model, scene.data, "robot")
    rc.reset(q_arm=rc.Q_STOW, base_pose=(0.6, 0.0, 0.0))
    rc.reset(q_arm=E.ready_pose(rc, table, scene.ceiling), base_pose=(0.6, 0.0, 0.0))
    world = M.ArmWorld(rc, scene.ceiling)
    sm = P.SectionMap("b737_aft", reach=table)
    sm.arm = P.ArmChecker("b737_aft", table)
    # this orientation and the top grip only
    cands = [c for c in sm.candidates(size, "robot") if np.allclose(c["o"], size)]
    check = sm.robot_check

    def top_only(cand, idx, mass, vacuum=None):
        ok, options, carry = check(cand, idx, mass, vacuum)
        options = [[o for o in opts if o[0] == 1] for opts in options]
        return ok & np.array([bool(o) for o in options], bool), options, carry

    sm.robot_check = top_only
    pick = P.choose("FAR2NEAR", cands, sm, "robot", bag.mass)
    assert pick is not None
    rec = sm.place(cands[pick[0]], pick[1], bag, pick[2])
    assert rec["face"] == "top"
    assert rec["center"][0] + size[0] / 2 == pytest.approx(sm.nx * sm.res, abs=1e-6)  # at the end wall
    res = E.execute(scene, rc, 0, rec, table=table, seed=0, world=world)
    assert res["success"], res["info"].get("plan_error") or res["info"].get("error")
    assert res["info"]["face"] == "top"
