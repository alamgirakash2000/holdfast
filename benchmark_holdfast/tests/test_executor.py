"""Executor and motion planner: one bag placed in a 737 hold, free-space paths, grips on curved faces, the belt end."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from holdfast.planners import heightmap as P
from holdfast.robot import RobotController, add_robot
from holdfast.robot.control import tool_down_mat
from holdfast.robot.reach import branch_key, in_family
from holdfast.sim import executor as E
from holdfast.sim import motion as M
from holdfast.sim.scene import PAD_SIZE, PAD_TOP, build_scene

HOLD = "b737_aft"


def _one_bag_case(table):
    """First bag of train stream 0 in an empty 737, planned with deepest-bottom-left."""
    bag = P.stream_for(HOLD, 0)[0]
    bag.uid = 0
    scene = build_scene(HOLD, bags=[bag], bag_visual=False, visual_detail=False)
    rc = RobotController(scene.model, scene.data, "robot")
    rc.reset(q_arm=rc.Q_STOW, base_pose=(0.6, 0.0, 0.0))
    rc.reset(q_arm=E.ready_pose(rc, table, scene.ceiling), base_pose=(0.6, 0.0, 0.0))
    sm = P.SectionMap(HOLD, reach=table)
    sm.arm = P.ArmChecker(HOLD, table)
    cands = sm.candidates(bag.dims, "robot")
    ci, k, info = P.choose("DBL", cands, sm, "robot", bag.mass)
    rec = sm.place(cands[ci], k, bag, info)
    return scene, rc, rec


@pytest.mark.slow
def test_scripted_cycle_places_one_bag_in_737(reach):
    table = reach(HOLD)
    scene, rc, rec = _one_bag_case(table)
    res = E.execute_scripted(scene, rc, 0, rec, table=table)
    assert res["success"], res["info"].get("error")
    assert res["final_pose_error"] < 0.05
    assert not res["ceiling_contact"]
    assert res["max_torque_ratio"] <= 1.0


@pytest.mark.slow
def test_planned_cycle_places_one_bag_in_737(reach):
    table = reach(HOLD)
    scene, rc, rec = _one_bag_case(table)
    res = E.execute(scene, rc, 0, rec, table=table, fallback=False)
    assert res["info"]["executor"] == "planned"
    assert res["success"], res["info"].get("error")
    assert res["final_pose_error"] < 0.05
    assert not res["ceiling_contact"]
    assert res["max_torque_ratio"] <= 1.0


def _open_world(ceiling):
    """A floor, a ceiling box and the robot (no hold walls)."""
    s = mujoco.MjSpec()
    s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
    s.worldbody.add_geom(
        name="ceiling", type=mujoco.mjtGeom.mjGEOM_BOX, size=[5, 5, 0.025], pos=[0, 0, ceiling + 0.025]
    )
    add_robot(s, prefix="robot", base_pose=(0.0, 0.0, 0.0))
    m = s.compile()
    rc = RobotController(m, mujoco.MjData(m))
    rc.reset(q_arm=rc.Q_STOW)
    return rc, M.ArmWorld(rc, ceiling)


def _plate_down_solutions(world, pos):
    seeds = [
        np.array([a, b, c, d, e, 0.0])
        for a in (0.0, math.pi)
        for b in (-2.6, -2.0, -1.2, -0.4)
        for c in (-1.6, 1.6)
        for d in (-1.5, 1.5)
        for e in (-1.57, 1.57)
    ]
    return world.ik(pos, tool_down_mat(0.0), seeds, n_keep=20)


def test_motion_planner_finds_simple_path():
    rc, w = _open_world(1.19)
    # a plate-down pose ahead, in the shoulder family of the stow pose
    goal = [q for q in _plate_down_solutions(w, [0.9, 0.3, 0.4]) if in_family(q, 0.9, 0.3)][0]
    res = M.plan(w, rc.Q_STOW, [goal], seed=0)
    assert res.ok, res.reason
    assert np.allclose(res.path[0], rc.Q_STOW)
    assert np.allclose(M.wrap(res.path[-1] - goal), 0.0, atol=1e-9)
    # the spline the controller follows stays clear (3 cm under the ceiling)
    assert M.spline_ok(w, res.path) or res.mode == "segments"


def test_motion_planner_refuses_path_through_ceiling():
    rc, w = _open_world(1.19)
    # a goal with the arm pointing straight up is inside the ceiling
    up = np.array([0.0, -np.pi / 2, 0.0, -np.pi / 2, 0.0, 0.0])
    res = M.plan(w, rc.Q_STOW, [up], seed=0)
    assert not res.ok and "no valid goal" in res.reason
    # the same plate pose in the other shoulder family: both ends are valid,
    # but every path between them lifts the elbow through a 1.19 m ceiling
    sols = _plate_down_solutions(w, [0.9, 0.0, 0.45])
    f0 = [q for q in sols if branch_key(q, 0.0)[0] == 0]
    f1 = [q for q in sols if branch_key(q, 0.0)[0] == 1]
    assert f0 and f1
    res = M.plan(w, f0[0], f1, seed=0, max_checks=6000)
    assert not res.ok
    # with a 2.5 m ceiling the same switch is easy
    rc2, w2 = _open_world(2.5)
    res2 = M.plan(w2, f0[0], f1, seed=0, max_checks=6000)
    assert res2.ok, res2.reason


@pytest.mark.slow
def test_motion_planner_is_bounded_by_checks_only():
    """With the default budget the search ends on validity checks, never on
    the wall clock, so two runs give the same path."""
    assert M.TIME_LIMIT is None
    rc, w = _open_world(1.19)
    goal = [q for q in _plate_down_solutions(w, [0.9, 0.3, 0.4]) if in_family(q, 0.9, 0.3)][0]
    a = M.plan(w, rc.Q_STOW, [goal], seed=3)
    b = M.plan(w, rc.Q_STOW, [goal], seed=3)
    assert a.ok and b.ok
    assert a.checks == b.checks and np.array_equal(a.path, b.path)


def test_grip_goes_to_the_real_surface_of_a_golf_bag():
    """The plate of a top grip meets the tube of a golf bag, which lies under
    the face of its bounding box. For a box bag the grip stays as planned."""
    bags = P.stream_for(HOLD, 100)[:2]  # a golf bag, then a child seat
    assert bags[0].kind == "golf" and bags[1].kind != "golf"
    scene = build_scene(HOLD, bags=bags, bag_visual=False, visual_detail=False)
    quat = P.perm_quat((0, 2, 1))
    size = tuple(np.abs(E._quat_to_mat(quat)) @ np.asarray(bags[0].dims))
    mat0, tcp0, com0 = P.grip_geometry("top", size)
    mat, tcp, com, gap, curved = E.grip_at_face(scene, 0, "top", size, quat)
    r = 0.47 * min(bags[0].dims[1], bags[0].dims[2])
    assert gap == pytest.approx(size[2] / 2 - r, abs=2e-3)  # tube top under the box top
    assert curved and tcp[2] == pytest.approx(tcp0[2] - gap) and np.allclose(mat, mat0)
    q1 = P.perm_quat((0, 1, 2))
    _, tcp1, com1, gap1, curved1 = E.grip_at_face(scene, 1, "top", bags[1].dims, q1)
    _, tcp2, com2 = P.grip_geometry("top", bags[1].dims)
    assert gap1 == 0.0 and not curved1 and np.array_equal(tcp1, tcp2) and np.array_equal(com1, com2)
    # the foam gets condim 6 only while it holds a curved face, and gets its values back
    rc = RobotController(scene.model, scene.data, "robot")
    pad = [g for g in range(scene.model.ngeom) if scene.model.geom_bodyid[g] == rc.suction_body]
    before = [(int(scene.model.geom_condim[g]), scene.model.geom_friction[g].copy()) for g in pad]
    with E.foam_conforms(rc, True):
        assert all(scene.model.geom_condim[g] == 6 for g in pad)
    with E.foam_conforms(rc, False):
        assert [int(scene.model.geom_condim[g]) for g in pad] == [b[0] for b in before]
    assert all(
        int(scene.model.geom_condim[g]) == b[0] and np.array_equal(scene.model.geom_friction[g], b[1])
        for g, b in zip(pad, before)
    )


def test_crossing_top_grip_rule(gripper):
    """A top grip crosses the top face when the baggage plate sticks out over
    one pair of edges and the face sticks out past it on the other pair."""
    gripper("baggage")
    for size, cross in [
        ((0.242, 0.62, 0.32), True),
        ((0.46, 0.257, 0.67), True),
        ((0.50, 0.40, 0.30), False),
        ((0.25, 0.25, 0.30), False),
    ]:
        mat, tcp, _ = P.grip_geometry("top", size)
        assert E.plate_crosses(mat, tcp, size) == cross, size
    # the side face of the first bag holds the whole plate, so the side grip goes first
    assert E._crossing_top((0.242, 0.62, 0.32))
    # the side face of the second bag is narrower than the plate
    assert not E._crossing_top((0.46, 0.257, 0.67))


def test_belt_end_can_come_down():
    bag = P.stream_for(HOLD, 0)[0]
    bag.uid = 0
    scene = build_scene(HOLD, bags=[bag], bag_visual=False, visual_detail=False)
    rc = RobotController(scene.model, scene.data, "robot")
    E.set_pad(scene, rc, 1.5, 0.0, top=0.08)
    assert abs(scene.data.mocap_pos[scene.pad_mocap][2] - (0.08 - PAD_SIZE[2])) < 1e-12
    E.set_pad(scene, rc, 1.5, 0.0)
    assert abs(scene.data.mocap_pos[scene.pad_mocap][2] - (PAD_TOP - PAD_SIZE[2])) < 1e-12
    assert E.PICK_PAD_TOPS[0] == PAD_TOP and all(np.diff(E.PICK_PAD_TOPS) < 0)
