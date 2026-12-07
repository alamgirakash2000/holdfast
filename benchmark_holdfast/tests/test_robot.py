"""Robot model: UR30 numbers, kinematics against the DH table, inverse kinematics, ceiling checks and base motion."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from holdfast.robot import UR30, RobotController, add_robot
from holdfast.robot.control import tool_down_mat

CEILING = 1.10
BOX_DIMS = (0.50, 0.75, 0.30)  # along x, along y, height [m]


def _fresh(degree: bool = True, prefix: str = "robot", base_pose=(0.0, 0.0, 0.0)):
    s = mujoco.MjSpec()
    s.compiler.degree = degree
    s.option.timestep = 0.002
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
    info = add_robot(s, prefix=prefix, base_pose=base_pose)
    m = s.compile()
    return m, mujoco.MjData(m), info


def _box_world(base_pose=(-0.05, -0.80, 0.0), ceiling=CEILING, box_xy=(0.30, 0.0), pad_height=0.10):
    """A low box room (floor, ceiling, side walls and end wall) with a pad near
    the door end, one 23 kg box on the pad and the robot."""
    s = mujoco.MjSpec()
    s.option.timestep = 0.002
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    s.option.gravity = [0, 0, -9.81]
    wb = s.worldbody
    x0, x1, width = -1.4, 4.0, 2.6
    cx, hx, hw = (x0 + x1) / 2, (x1 - x0) / 2, width / 2
    box_geom = mujoco.mjtGeom.mjGEOM_BOX
    wb.add_geom(name="floor", type=box_geom, pos=[cx, 0, -0.05], size=[hx, hw, 0.05], friction=[0.4, 0.005, 0.0001])
    wb.add_geom(name="ceiling", type=box_geom, pos=[cx, 0, ceiling + 0.02], size=[hx, hw, 0.02], group=2)
    for sy in (1, -1):
        wb.add_geom(type=box_geom, pos=[cx, sy * (hw + 0.02), ceiling / 2], size=[hx, 0.02, ceiling / 2], group=2)
    wb.add_geom(name="end_wall", type=box_geom, pos=[x1 + 0.02, 0, ceiling / 2], size=[0.02, hw, ceiling / 2], group=2)
    bx, by = box_xy
    lx, ly, lz = BOX_DIMS
    wb.add_geom(
        name="pad",
        type=box_geom,
        pos=[bx, by, pad_height / 2],
        size=[lx / 2 + 0.05, ly / 2 + 0.05, pad_height / 2],
        friction=[0.45, 0.005, 0.0001],
    )
    box = wb.add_body(name="box", pos=[bx, by, pad_height + lz / 2])
    box.add_freejoint(name="box_free")
    box.add_geom(
        name="box_geom", type=box_geom, size=[lx / 2, ly / 2, lz / 2], mass=23.0, friction=[0.45, 0.005, 0.0001]
    )
    add_robot(s, prefix="robot", base_pose=base_pose)
    m = s.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d, m.body("box").id


def _dh_fk(q, arm=UR30):
    T = np.eye(4)
    for k in range(6):
        ct, st = math.cos(q[k]), math.sin(q[k])
        ca, sa = math.cos(arm.alpha[k]), math.sin(arm.alpha[k])
        A = np.array(
            [
                [ct, -st * ca, st * sa, arm.a[k] * ct],
                [st, ct * ca, -ct * sa, arm.a[k] * st],
                [0, sa, ca, arm.d[k]],
                [0, 0, 0, 1],
            ]
        )
        T = T @ A
    return T


@pytest.mark.parametrize("degree", [True, False])
def test_build_compiles_with_real_numbers(degree):
    m, d, info = _fresh(degree=degree)
    arm_mass = sum(m.body_mass[m.body(n).id] for n in ["robot/arm_base"] + info["link_bodies"])
    assert arm_mass == pytest.approx(UR30.weight, abs=1e-6)
    for jn, (lo, hi) in zip(info["arm_joints"], UR30.joint_range):
        assert tuple(m.joint(jn).range) == pytest.approx((lo, hi))
    for an, lim in zip(info["arm_actuators"], UR30.torque_limit):
        assert tuple(m.actuator(an).forcerange) == pytest.approx((-lim, lim))
    for name in info["sensors"].values():
        m.sensor(name)
    m.site(info["ee_site"])
    m.actuator(info["suction_actuator"])


def test_two_robots_do_not_clash():
    s = mujoco.MjSpec()
    s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
    a = add_robot(s, prefix="door", base_pose=(0.0, 0.0, 0.0))
    b = add_robot(s, prefix="deep", base_pose=(3.0, 0.0, math.pi))
    m = s.compile()
    assert m.nu == 2 * 10
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    rb = RobotController(m, d, "deep")
    assert rb.base_pose() == pytest.approx([3.0, 0.0, math.pi], abs=1e-9)
    assert a["ee_site"] != b["ee_site"]


def test_forward_kinematics_matches_dh_table():
    m, d, info = _fresh()
    rc = RobotController(m, d)
    ab = m.body("robot/arm_base").id
    l6 = m.body("robot/link6").id
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.uniform(-math.pi, math.pi, 6)
        d.qpos[rc.arm_qadr] = q
        mujoco.mj_kinematics(m, d)
        R0 = d.xmat[ab].reshape(3, 3)
        p = R0.T @ (d.xpos[l6] - d.xpos[ab])
        R = R0.T @ d.xmat[l6].reshape(3, 3)
        T = _dh_fk(q)
        assert p == pytest.approx(T[:3, 3], abs=1e-9)
        assert R == pytest.approx(T[:3, :3], abs=1e-9)


def test_ik_round_trip():
    m, d, info = _fresh()
    rc = RobotController(m, d)
    rng = np.random.default_rng(1)
    hits = 0
    tried = 0
    while tried < 15:
        q_true = np.array(
            [
                rng.uniform(-1, 1),
                rng.uniform(-1.2, 0.2),
                rng.uniform(0.4, 1.8),
                rng.uniform(-2, 2),
                rng.uniform(-2, 2),
                rng.uniform(-2, 2),
            ]
        )
        # only poses that keep the arm above the floor count
        if not rc.pose_ok(q_true, check_collisions=False)[0]:
            continue
        tried += 1
        p, R = rc._fk_tcp(q_true)
        q0 = q_true + rng.normal(0, 0.15, 6)
        q, ok, err = rc.ik(p, R, q_init=q0, check_collisions=False)
        if ok:
            hits += 1
            p2, R2 = rc._fk_tcp(q)
            assert np.linalg.norm(p2 - p) < 1e-3
    assert hits >= 13


def test_ceiling_check_blocks_high_poses():
    m, d, box_body = _box_world()
    rc = RobotController(m, d)
    # the plate 0.7 m above the floor and facing down puts the wrist about
    # 0.3 m higher, which leaves less than 3 cm under a 1.10 m ceiling
    q, ok, _ = rc.ik(
        [0.3, 0.0, 0.80],
        tool_down_mat(math.pi / 2),
        ceiling_z=CEILING,
        ceiling_margin=0.03,
        seeds=[[0.93, -0.6, 0.9, 1.3, 1.57, 0.93]],
    )
    assert not ok
    q, ok, _ = rc.ik(
        [0.3, 0.0, 0.50],
        tool_down_mat(math.pi / 2),
        ceiling_z=CEILING,
        ceiling_margin=0.03,
        prefer="clearance",
        seeds=[[0.93, -0.6, 0.9, 1.3, 1.57, 0.93]],
        ignore_bodies=(box_body,),
    )
    assert ok
    clr, _ = rc.ceiling_clearance(CEILING, d=rc._fk(q))
    assert clr >= 0.03
    # the clearance agrees with the geom bounding boxes that MuJoCo computes
    sd = rc._fk(q)
    tops = []
    for g in rc.robot_geoms:
        aabb = m.geom_aabb[g]
        R = sd.geom_xmat[g].reshape(3, 3)
        c = sd.geom_xpos[g] + R @ aabb[:3]
        tops.append(c[2] + np.abs(R[2, :]) @ aabb[3:])
    assert CEILING - max(tops) <= clr + 1e-9


def test_base_drive_and_turn():
    # base in the middle of the room, so the turn has space
    m, d, _ = _box_world(base_pose=(1.6, 0.0, 0.0))
    rc = RobotController(m, d)
    # arm folded for driving
    rc.reset(q_arm=rc.Q_STOW)
    assert rc.check_ceiling(CEILING, 0.03)

    def run_until_done():
        for _ in range(int(30 / m.opt.timestep)):
            rc.update()
            mujoco.mj_step(m, d)
            if rc.is_done():
                break
        for _ in range(250):
            rc.update()
            mujoco.mj_step(m, d)

    rc.move_base(turn=math.pi / 2)
    run_until_done()
    rc.move_base(forward=0.4)
    run_until_done()
    x, y, yaw = rc.base_pose()
    assert yaw == pytest.approx(math.pi / 2, abs=math.radians(1))
    assert x == pytest.approx(1.6, abs=0.01)
    assert y == pytest.approx(0.4, abs=0.01)
    assert rc.check_ceiling(CEILING, 0.03)
    # a reset to a new base pose holds there
    rc.reset(base_pose=(2.0, 0.3, 0.5))
    for _ in range(500):
        rc.update()
        mujoco.mj_step(m, d)
    assert rc.base_pose() == pytest.approx([2.0, 0.3, 0.5], abs=1e-3)


def test_fk_copies_mocap_poses():
    # a mocap box (like the belt end) moved after compile must be where the
    # planning checks see it, both its position and its orientation
    s = mujoco.MjSpec()
    s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
    box = s.worldbody.add_body(name="obstacle", mocap=True, pos=[4.0, 4.0, 0.5])
    box.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.08, 0.08, 0.08])
    add_robot(s, prefix="robot", base_pose=(0.0, 0.0, 0.0))
    m = s.compile()
    d = mujoco.MjData(m)
    rc = RobotController(m, d)
    rc.reset(q_arm=rc.Q_STOW)
    q = rc.Q_STOW.copy()
    bid = m.body("obstacle").id
    assert rc.pose_ok(q)[0]
    tcp, _ = rc._fk_tcp(q)
    yaw = 0.4
    d.mocap_pos[0] = tcp
    d.mocap_quat[0] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    sd = rc._fk(q)
    assert sd.xpos[bid] == pytest.approx(tcp, abs=1e-9)
    assert sd.xquat[bid] == pytest.approx(d.mocap_quat[0], abs=1e-9)
    assert not rc.pose_ok(q)[0], "the moved mocap box sits on the plate"
    d.mocap_pos[0] = [4.0, 4.0, 0.5]
    assert rc.pose_ok(q)[0]


def test_joint_path_check_refuses_ceiling():
    m, d, info = _fresh()
    rc = RobotController(m, d)
    # folding the elbow straight up from the stretched pose would hit a
    # 1.10 m ceiling, so the move is refused
    with pytest.raises(RuntimeError):
        rc.move_joints(rc.Q_STOW, ceiling_z=CEILING)
