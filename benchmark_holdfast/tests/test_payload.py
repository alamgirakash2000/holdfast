"""Payload rules: the UR30 chart, the CoM margin box, inverse dynamics of a move, grip rule and vacuum per material."""

from __future__ import annotations

import dataclasses
import math

import mujoco
import numpy as np
import pytest

from holdfast.robot import RobotController, add_robot
from holdfast.robot import payload as PL
from holdfast.robot.specs import UR30, GripperSpec

G = 9.81
GRIP = GripperSpec()
MANUAL_FULL = {0.0: 30.0, 0.1: 30.0, 0.2: 25.0, 0.3: 20.0, 0.4: 16.1, 0.6: 12.1, 0.8: 10.0}
MANUAL_EXPANDED = {0.0: 35.0, 0.1: 35.0, 0.2: 25.0, 0.3: 20.0, 0.4: 16.1, 0.6: 12.1, 0.8: 10.0}
DOWN = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])  # tool z straight down
SIDE = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # tool z along +x, tool x down
HOLD = "b737_aft"


@pytest.fixture(autouse=True)
def _plate_gripper(gripper):
    """These tests check the payload rules with the small foam plate (3 kg,
    1500 N). The baggage gripper has its own tests (test_gripper.py)."""
    gripper("plate")


def _robot():
    s = mujoco.MjSpec()
    s.option.timestep = 0.002
    s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
    add_robot(s, prefix="robot", base_pose=(0.4, -0.3, 0.6))
    m = s.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d, RobotController(m, d, "robot")


def _rot(axis, ang):
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.asarray(axis, float), ang)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


# ---------------------------------------------------------------------------
# static torque
# ---------------------------------------------------------------------------
def test_static_torque_23kg_matches_hand_calculation():
    """Arm stretched flat (all joints at zero): the upper arm, forearm and
    wrist lie along -x of the arm base, and the shoulder lift, elbow and
    wrist 1 axes are horizontal along -y. Each of these joints holds g times
    the sum of mass times horizontal distance of everything after it. The
    23 kg bag hangs 0.255 m out from the plate along the arm, as in a side
    grip of a 0.51 m deep case."""
    m, d, rc = _robot()
    q = np.zeros(6)
    mb, mg = 23.0, GripperSpec().mass
    lm = UR30.link_mass
    lever = 0.255
    # horizontal positions (x in the arm base frame) from the UR DH table:
    # elbow at a2 = -0.637, wrist 1 at a2 + a3 = -1.1407, link CoMs from the
    # UR page. Links 4 to 6 and the gripper sit on the wrist line (x = -1.1407)
    # in this pose, and the bag is `lever` further out.
    x_elbow, x_w = -0.637, -1.1407
    x2 = x_elbow + UR30.link_com[1][0]
    x3 = x_w + UR30.link_com[2][0]
    x_bag = x_w - lever
    wrist_mass = lm[3] + lm[4] + lm[5] + mg
    hand = np.array(
        [
            0.0,
            G * (lm[1] * x2 + lm[2] * x3 + wrist_mass * x_w + mb * x_bag),
            G * (lm[2] * (x3 - x_elbow) + wrist_mass * (x_w - x_elbow) + mb * (x_bag - x_elbow)),
            G * mb * (x_bag - x_w),
            0.0,
            G * mb * (x_bag - x_w),
        ]
    )
    # the tool frame at this pose: tool x is the arm base x, so the bag
    # offset is (-lever, 0, 0) in the TCP frame
    tau = rc.static_torque(q, mb, (-lever, 0.0, 0.0))
    for j in (1, 2, 3, 5):
        assert tau[j] == pytest.approx(hand[j], rel=0.05), (j, tau[j], hand[j])
    assert abs(tau[0]) < 1.0 and abs(tau[4]) < 1.0
    # the shoulder holds about 562 N m, 76 percent of its 738 N m limit
    assert abs(tau[1]) == pytest.approx(561.6, rel=0.01)


def test_reach_table_lever_has_no_effect_on_top_grips():
    """The table puts the payload a lever out along the plate normal. For a
    top grip the normal is vertical, so the lever changes no torque."""
    from holdfast.robot import reach as R

    m, d, rc = _robot()
    q = np.array([0.1, -0.9, 1.9, -2.6, -1.5708, 0.0])
    B_top = R.torque_terms(rc, q, R.FACE_NORMAL["top"])[2]
    assert np.max(np.abs(B_top)) < 1e-9
    B_side = R.torque_terms(rc, q, R.FACE_NORMAL["side"])[2]
    assert np.max(np.abs(B_side)) > 1.0


# ---------------------------------------------------------------------------
# payload chart
# ---------------------------------------------------------------------------
def test_chart_is_read_from_the_csv_and_exact_at_the_knots():
    lines = PL.CHART_FILE.read_text(encoding="utf-8").splitlines()
    rows = [ln for ln in lines if ln.strip() and not ln.startswith("#")]
    assert rows[0] == "offset_m,full_kg,expanded_kg" and len(rows) == 8
    for d, kg in MANUAL_FULL.items():
        assert float(PL.chart_full(d)) == kg
    for d, kg in MANUAL_EXPANDED.items():
        assert float(PL.chart_expanded(d)) == kg


def test_chart_is_linear_between_knots():
    knots = sorted(MANUAL_FULL)
    for a, b in zip(knots[:-1], knots[1:]):
        for u in (0.25, 0.5, 0.9):
            d = a + u * (b - a)
            assert float(PL.chart_full(d)) == pytest.approx(MANUAL_FULL[a] + u * (MANUAL_FULL[b] - MANUAL_FULL[a]))
            assert float(PL.chart_expanded(d)) == pytest.approx(
                MANUAL_EXPANDED[a] + u * (MANUAL_EXPANDED[b] - MANUAL_EXPANDED[a])
            )
    assert float(PL.chart_full(0.5)) == pytest.approx(14.1)
    assert float(PL.chart_expanded(0.15)) == pytest.approx(30.0)


def test_chart_refuses_offsets_beyond_its_end():
    assert float(PL.chart_full(0.8)) == 10.0
    assert float(PL.chart_full(0.8001)) == 0.0 and float(PL.chart_expanded(0.9)) == 0.0
    # a long vertical offset is no problem for a hanging load in reach
    assert float(PL.allowed_total(1.0, 0.05, True)) == 35.0
    assert float(PL.allowed_total(1.0, 0.05, False)) == 0.0
    assert float(PL.allowed_total(1.0, 0.05, True, in_reach=False)) == 0.0


def test_hanging_rule_against_side_rule():
    # 32 kg bag hanging 0.20 m under the face with a 5 cm horizontal CoM offset
    com = (0.05, 0.0, 0.20)
    assert PL.envelope_ok(32.0, com, DOWN)  # 35 kg total, expanded curve
    assert not PL.envelope_ok(32.0, com, SIDE)  # tool horizontal: full curve at 0.37 m
    # 30 kg: still hanging at 19 degrees of tilt (the tilt moves the CoG 0.107 m
    # sideways, expanded curve 34.3 kg), no longer hanging at 25 degrees
    assert PL.envelope_ok(30.0, com, _rot((1, 0, 0), math.radians(19.0)) @ DOWN)
    assert not PL.envelope_ok(30.0, com, _rot((1, 0, 0), math.radians(25.0)) @ DOWN)
    # hanging, but the CoG outside the 1.3 m horizontal reach: full curve
    tcp = np.array([1.35, 0.0, 0.5])
    assert not PL.envelope_ok(32.0, com, DOWN, tcp_pos=tcp, arm_axis_xy=(0.0, 0.0))
    assert PL.envelope_ok(32.0, com, DOWN, tcp_pos=tcp - [0.2, 0, 0], arm_axis_xy=(0.0, 0.0))
    # hanging, horizontal offset 0.15 m: the expanded curve gives 30 kg, so a 26.9 kg bag passes, 28.5 kg not
    mt, cog = PL.combined_cog(27.0, (0.0, 0.0, 0.2))
    off = 0.15 * mt / 27.0  # bag offset that puts the combined CoG 0.15 m off
    assert PL.envelope_ok(26.9, (off, 0.0, 0.2), DOWN)
    assert not PL.envelope_ok(28.5, (off, 0.0, 0.2), DOWN)


def test_side_grip_uses_full_curve_at_3d_offset():
    for mass, lever in ((8.0, 0.2), (16.0, 0.255), (23.0, 0.255), (12.0, 0.4)):
        mt, cog = PL.combined_cog(mass, (0.0, 0.0, lever))
        allowed = float(PL.chart_full(np.linalg.norm(cog)))
        assert PL.envelope_ok(mass, (0.0, 0.0, lever), SIDE) == (mt <= allowed + 1e-9)
    # table form: the same numbers on the plate normal
    for mass in (8.0, 16.0, 23.0, 32.0):
        mt, cog = PL.combined_cog(mass, (0.0, 0.0, 0.295))
        exp = mt <= float(PL.chart_full(cog[2])) + 1e-9
        assert bool(PL.envelope_ok_table(0, mass, 0.255, slack=0.04)) == exp
    # the reference case (0.51 m deep): 8 kg side grip allowed, 16 and 23 kg not, top grip to 32 kg
    assert bool(PL.envelope_ok_table(0, 8.0, 0.255, 0.04, 0.064))
    assert not bool(PL.envelope_ok_table(0, 16.0, 0.255, 0.04, 0.064))
    assert not bool(PL.envelope_ok_table(0, 23.0, 0.255, 0.04, 0.064))
    assert bool(PL.envelope_ok_table(1, 32.0, 0.155, 0.04, 0.064, reach_xy=1.0))
    assert not bool(PL.envelope_ok_table(1, 32.0, 0.155, 0.04, 0.064, reach_xy=1.29))


# ---------------------------------------------------------------------------
# CoM margin box of the reach table and the unloaded final pose
# ---------------------------------------------------------------------------
def test_margin_box_is_the_worst_corner_per_joint():
    from holdfast.robot import reach as R

    m, d, rc = _robot()
    rng = np.random.default_rng(3)
    for normal in (R.FACE_NORMAL["side"], R.FACE_NORMAL["top"]):
        for _ in range(4):
            q = rng.uniform(-math.pi, math.pi, 6)
            tau0, A, B, lat = R.torque_terms_v2(rc, q, normal)
            mass, lever = 23.0, 0.25
            bound = np.abs(tau0 + mass * (A + lever * B)) + mass * (R.COM_SLACK * np.abs(B) + R.COM_LAT * lat)
            Rt = rc._fk_tcp(q)[1]
            e = [ax for ax in np.eye(3) if abs(ax @ normal) < 0.5]
            worst = np.zeros(6)
            for s0 in (-1, 1):
                for s1 in (-1, 1):
                    for s2 in (-1, 1):
                        r = (lever + s0 * R.COM_SLACK) * normal + s1 * R.COM_LAT * e[0] + s2 * R.COM_LAT * e[1]
                        worst = np.maximum(worst, np.abs(rc.static_torque(q, mass, Rt.T @ r)))
            assert np.allclose(bound, worst, atol=1e-8)


class _FakeTable:
    """Records the masses of every lookup and accepts everything."""

    def __init__(self, base):
        self.calls = []
        self.y, self.hold, self.seeds, self.by = base.y, base.hold, base.seeds, base.by

    def ok(self, face, by, dx, dy, z, mass, lever, **kw):
        self.calls.append((face, np.asarray(mass, float).copy(), kw))
        return np.ones(np.broadcast(np.asarray(dx), np.asarray(z), np.asarray(mass, float)).shape, bool)

    def seed_at(self, *a):
        return None


def test_final_pose_is_unloaded(reach):
    """The reach lookups at the final pose hold no bag weight (the executor
    hands the weight to the support before the push), the pre-push pose and
    the pick hold all of it, and side grips pass the vertical plate size."""
    from holdfast.planners import heightmap as P
    from holdfast.robot import reach as R

    fake = _FakeTable(reach(HOLD))
    R.bag_reach_map(fake, 23.0)
    assert [float(c[1].max()) for c in fake.calls] == [0.0, 0.0, 23.0, 23.0]
    sm = P.SectionMap(HOLD, reach=fake)
    cands = sm.candidates((0.75, 0.51, 0.31), "robot")
    fake.calls.clear()
    sm.robot_check(cands[0], np.arange(min(5, len(cands[0]["I"]))), 23.0)
    masses = [float(np.max(c[1])) for c in fake.calls]
    assert 0.0 in masses and 23.0 in masses
    assert all("plate_h" in c[2] for c in fake.calls if c[0] == 0)


def test_table_lookup_applies_the_payload_rules(reach):
    """The 23 kg side grip of the reference case passes the joint torque
    table in many cells but never the payload rules of the lookup. An 8 kg
    bag passes the rules, so there the lookup is the torque table."""
    t = reach(HOLD)
    ib = int(np.argmin(np.abs(t.by)))
    il = int(t.lever_class(0.255)[0])
    cells = np.argwhere(t.ok_table[ib, 0, 2, il])
    assert len(cells) > 10
    il8, im8 = int(t.lever_class(0.215)[0]), int(t.mass_class(8.0)[0])
    for ix, iy, iz in cells[:: max(1, len(cells) // 20)]:
        args = (0, float(t.by[ib]), float(t.dx[ix]), float(t.y[iy]), float(t.z[iz]))
        assert not bool(t.ok(*args, 23.0, 0.255))
        assert bool(t.ok(*args, 8.0, 0.215)) == bool(t.ok_table[ib, 0, im8, il8, ix, iy, iz])


# ---------------------------------------------------------------------------
# CoM box in the planning checks
# ---------------------------------------------------------------------------
def test_com_box_half_size_and_torque_bound():
    mat = SIDE
    half = PL.com_half_tool(mat, (0.51, 0.75, 0.31))
    assert np.allclose(half, np.abs(mat.T) @ (0.08 * np.array([0.51, 0.75, 0.31]) + 0.02))
    m, d, rc = _robot()
    rng = np.random.default_rng(5)
    for _ in range(4):
        q = rng.uniform(-math.pi, math.pi, 6)
        com = np.array([0.02, -0.01, 0.25])
        bound = rc.static_torque_bound(q, 23.0, com, half)
        worst = np.zeros(6)
        for s in np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]):
            worst = np.maximum(worst, np.abs(rc.static_torque(q, 23.0, com + s * half)))
        assert np.allclose(bound, worst, atol=1e-8)
        assert np.allclose(rc.static_torque_bound(q, 23.0, com), np.abs(rc.static_torque(q, 23.0, com)))


@pytest.fixture
def scene737(_plate_gripper):
    from holdfast.bags.spec import example_bag
    from holdfast.sim.scene import build_scene

    bags = [example_bag("hard_large", seed=3), example_bag("duffel", seed=1)]
    return build_scene(HOLD, bags=bags, visual_detail=False, bag_visual=False)


def test_executor_payload_plan_uses_the_box(scene737):
    from holdfast.sim import executor as E

    bag = scene737.bags[0]
    ex, ey, ez = bag.dims
    t = dict(
        center=(2.5, 0.0, ez / 2), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=tuple(bag.dims), zb=0.0, carry_bottom=0.025
    )
    H = float(scene737.hold.height)
    g = E._geometry(scene737, 0, t, "side", 1.2, 0.0, H)
    assert len(g["payload_plan"]) == 3
    assert np.allclose(g["payload_plan"][1], g["payload_ctrl"][1])
    assert np.allclose(g["payload_plan"][2], PL.com_half_tool(g["mat"], bag.dims))


def test_armworld_checks_envelope_and_grip(scene737):
    from holdfast.sim import motion as M

    rc = RobotController(scene737.model, scene737.data, "robot")
    w = M.ArmWorld(rc, scene737.ceiling)
    q = np.array([0.0, -1.2, 1.9, -0.7, -1.5708, 0.0])
    w.torque_frac = 100.0  # only the payload rules decide here
    # 23 kg bag 0.3 m out along the tool axis, whatever the arm pose
    pl = (23.0, (0.0, 0.0, 0.30), (0.05, 0.05, 0.05))
    w.setup(payload=pl)
    w.fk(q)
    Rt = w.sd.site_xmat[w.tcp].reshape(3, 3)
    hanging = -Rt[2, 2] >= PL.HANGING_COS
    assert np.all(w.torque_bound(q) >= np.abs(w.static_torque(q)) - 1e-9)
    ok = w._payload_ok(q, w.sd)
    assert ok == PL.envelope_ok(23.0, pl[1], Rt, w.sd.site_xpos[w.tcp], w.sd.xanchor[w.axis_jnt][:2], pl[2])
    if not hanging:
        assert not ok and w.last_reason == "payload envelope"


# ---------------------------------------------------------------------------
# inverse dynamics along a move
# ---------------------------------------------------------------------------
def test_dynamic_ratio_and_stretch(scene737):
    from holdfast.sim import motion as M

    rc = RobotController(scene737.model, scene737.data, "robot")
    w = M.ArmWorld(rc, scene737.ceiling)
    w.setup(payload=(20.0, (0.0, 0.0, 0.2)))
    q0 = np.array([0.0, -1.2, 1.9, -0.7, -1.5708, 0.0])
    q1 = q0 + np.array([0.8, 0.3, -0.4, 0.2, 0.0, 0.5])
    slow = M.dynamic_ratio(w, [q0, q1], 1e4)
    stat = 0.0
    for s in np.linspace(0, 1, 60):
        q = q0 + (q1 - q0) * s
        w.fk(q)
        stat = max(stat, float(np.max(np.abs(w.static_torque(q)) / w.limit)))
    assert slow == pytest.approx(stat, abs=1e-3)
    fast = M.dynamic_ratio(w, [q0, q1], 0.3)
    assert fast > slow + 0.05
    T = M.stretch_for_dynamics(w, [q0, q1], 0.3, frac=slow + 0.05)
    assert T > 0.3 and M.dynamic_ratio(w, [q0, q1], T) <= slow + 0.05


# ---------------------------------------------------------------------------
# grip rule, vacuum, seal monitor, foam priority
# ---------------------------------------------------------------------------
def test_grip_rule_side_and_top():
    F, K = 1500.0, 6.0
    W = 16.0 * G
    tall = SIDE  # tool x vertical: 0.25 m upright
    wide = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # tool y vertical: 0.20 m upright
    for mat, h in ((tall, 0.25), (wide, 0.20)):
        assert np.allclose(mat[:, 2], [1.0, 0.0, 0.0])
        lmax = F * h / (K * W)  # largest lever the rule allows
        assert PL.grip_ok(16.0, [0.98 * lmax, 0.0, 0.0], mat, F)
        assert not PL.grip_ok(16.0, [1.02 * lmax, 0.0, 0.0], mat, F)
        assert bool(PL.grip_ok_table(0, 16.0, 0.98 * lmax, F, plate_h=h))
        assert not bool(PL.grip_ok_table(0, 16.0, 1.02 * lmax, F, plate_h=h))
    assert PL.plate_h_side((0.5, 0.4, 0.6)) == 0.25 and PL.plate_h_side((0.5, 0.75, 0.31)) == 0.20
    # without the face the table takes the smaller plate size
    assert bool(PL.grip_ok_table(0, 16.0, 0.3, F)) == bool(PL.grip_ok_table(0, 16.0, 0.3, F, plate_h=0.20))
    # top grip: weight on the face, and a CoM offset across the normal
    assert PL.grip_ok(30.0, [0.0, 0.0, -0.2], DOWN, F)
    assert not PL.grip_ok(30.0, [0.2, 0.0, -0.2], DOWN, F)  # needs 1707 N
    need = 20.0 * G * (1 + K * 0.06 / 0.25)
    assert PL.grip_ok(20.0, [0.06, 0.0, -0.2], DOWN, need + 1.0)
    assert not PL.grip_ok(20.0, [0.06, 0.0, -0.2], DOWN, need - 1.0)
    # the box version takes the worst corner
    assert PL.grip_ok_box(20.0, (0.0, 0.0, 0.2), DOWN, need + 1.0, com_half=(0.0, 0.0, 0.0))
    assert not PL.grip_ok_box(20.0, (0.0, 0.0, 0.2), DOWN, need + 1.0, com_half=(0.06, 0.06, 0.0))


def test_vacuum_per_material():
    from holdfast.bags.spec import example_bag

    hard = example_bag("hard_large", seed=3)
    duffel = example_bag("duffel", seed=1)
    assert PL.suction_level(hard) == 1.0
    assert PL.suction_level(duffel) == PL.vacuum_table()[duffel.material] < 1.0


def test_foam_priority():
    m, d, rc = _robot()
    assert m.geom_priority[m.geom("robot/suction_pad").id] == 3


def test_seal_monitor(scene737):
    from holdfast.sim import executor as E

    scene = scene737
    rc = RobotController(scene.model, scene.data, "robot")
    bid = int(scene.bag_body[0])
    run = E._Runner(scene, rc, 0)
    assert run._grip_holds()  # nothing held
    mujoco.mj_forward(scene.model, scene.data)
    rc.attach(bid)
    mass = float(scene.model.body_mass[bid])
    rc.set_payload(mass, ramp=0.0)
    rc.suction(True, level=1.0, ramp=0.0)
    p, Rt = rc.tcp_pose()
    expect = PL.grip_ok(mass, scene.data.xipos[bid] - p, Rt, 1500.0)
    assert run._grip_holds() == expect
    rc.set_payload(0.5 * mass, ramp=0.0)
    assert run._grip_holds()  # the weight is not yet on the controller
    rc.detach()
    rc.set_payload(0.0)
    rc.suction(False, ramp=0.0)


def test_executor_runs_one_bag(reach):
    """The whole planned cycle on one bag with the plate gripper."""
    from holdfast.planners import heightmap as P
    from holdfast.sim import executor as E
    from holdfast.sim import motion as M
    from holdfast.sim.scene import build_scene

    table = reach(HOLD)
    bags = P.stream_for(HOLD, 0)[:1]
    bags[0].uid = 0
    scene = build_scene(HOLD, bags=bags, visual_detail=False, bag_visual=False)
    rc = RobotController(scene.model, scene.data, "robot")
    rc.reset(q_arm=rc.Q_STOW, base_pose=(0.6, 0.0, 0.0))
    rc.reset(q_arm=E.ready_pose(rc, table, scene.ceiling), base_pose=(0.6, 0.0, 0.0))
    world = M.ArmWorld(rc, scene.ceiling)
    sm = P.SectionMap(HOLD, reach=table)
    sm.arm = P.ArmChecker(HOLD, table)
    pick = P.choose("FAR2NEAR", sm.candidates(bags[0].dims, "robot"), sm, "robot", bags[0].mass)
    assert pick is not None
    ci, k, extra = pick
    rec = sm.place(sm.candidates(bags[0].dims, "robot")[ci], k, bags[0], extra)
    res = E.execute(scene, rc, 0, rec, table=table, seed=0, world=world)
    assert "seal_lost" in res["info"]
    assert np.isfinite(res["time"]) and res["time"] > 0.0


# ---------------------------------------------------------------------------
# one reachability and one vacuum for every planner
# ---------------------------------------------------------------------------
def test_reference_grids_equal_the_planner_lookup(reach):
    """2,000 queries: the reachable cells of the reference bag of the free
    volume score (core/rfv.py) are the planner lookup ReachTable.ok."""
    from holdfast.planners.core import rfv as RFV

    t = reach(HOLD)
    rng = np.random.default_rng(11)
    side, top = RFV.ref_grids(t)
    raw_diff = 0
    il = {0: int(t.lever_class(RFV.REF_LEVER_SIDE)[0]), 1: int(t.lever_class(RFV.REF_LEVER_TOP)[0])}
    im = int(t.mass_class(RFV.REF_MASS)[0])
    # half of the queries at cells the torque table accepts, so that the payload rules decide
    accepted = {f: np.argwhere(t.ok_table[:, f, im, il[f]]) for f in (0, 1)}
    for n in range(2000):
        f = n % 2
        if n % 4 < 2:
            ib, ix, iy, iz = accepted[f][rng.integers(len(accepted[f]))]
        else:
            ib, ix, iy, iz = (rng.integers(len(a)) for a in (t.by, t.dx, t.y, t.z))
        lever = RFV.REF_LEVER_SIDE if f == 0 else RFV.REF_LEVER_TOP
        want = bool(t.ok(f, float(t.by[ib]), float(t.dx[ix]), float(t.y[iy]), float(t.z[iz]), RFV.REF_MASS, lever))
        assert bool((side if f == 0 else top)[ib, ix, iy, iz]) == want
        raw_diff += int(want != bool(t.ok_table[ib, f, im, il[f], ix, iy, iz]))
    assert raw_diff > 0  # the payload rules do change the reference grids


def _fabric_side_case():
    """A 14 kg polyester duffel, side grip on its 0.40 m deep side (lever 0.20 m)."""
    from holdfast.bags.spec import example_bag

    bag = dataclasses.replace(
        example_bag("duffel", seed=1),
        material="polyester",
        mass=14.0,
        dims=(0.70, 0.40, 0.36),
        com_offset=(0.0, 0.0, 0.0),
    )
    return bag, (0.40, 0.70, 0.36)  # oriented: 0.40 m along the hold axis


class _SideOnly:
    """A reach table that refuses every top grip, so the planner lists its side grips."""

    def __init__(self, table):
        self._table = table

    def __getattr__(self, name):
        return getattr(self._table, name)

    def ok(self, face, *args, **kw):
        out = self._table.ok(face, *args, **kw)
        return np.zeros_like(out, dtype=bool) if face == 1 else out


@pytest.mark.slow
def test_planner_rejects_a_fabric_bag_the_executor_would_drop(reach):
    from holdfast.planners import heightmap as P
    from holdfast.robot import reach as R

    bag, size = _fabric_side_case()
    vac = PL.plan_vacuum(bag)
    assert vac == PL.suction_level(bag) == 0.4
    mat, _, com = P.grip_geometry("side", size)
    force = GRIP.suction_force * PL.suction_level(bag)
    # the executor drops it: its seal monitor rule with the true CoM and its vacuum ...
    assert not PL.grip_ok(bag.mass, mat @ com, mat, force)
    # ... but a full-vacuum planner would have accepted the same grip
    assert PL.grip_ok_box(bag.mass, com, mat, GRIP.suction_force, PL.com_half_tool(mat, size))
    assert not PL.grip_ok_box(bag.mass, com, mat, force, PL.com_half_tool(mat, size))

    # reach table grip rule and direct_check: side grip poses that only the vacuum decides
    t = reach(HOLD)
    lever, ph = size[0] / 2.0, PL.plate_h_side(size)
    ib = int(np.argmin(np.abs(t.by)))
    by = float(t.by[ib])
    cells = np.argwhere(t.ok_table[ib, 0, int(t.mass_class(bag.mass)[0]), int(t.lever_class(lever)[0])])
    world = R.ReachWorld(HOLD)
    found = 0
    for ix, iy, iz in cells[:: max(1, len(cells) // 200)]:
        pose = (by, float(t.dx[ix]), float(t.y[iy]), float(t.z[iz]))
        if not bool(t.ok(0, *pose, bag.mass, lever, plate_h=ph, vacuum=1.0)):
            continue
        assert not bool(t.ok(0, *pose, bag.mass, lever, plate_h=ph, vacuum=vac))
        if R.direct_check(world, t, "side", *pose, bag.mass, lever, plate_h=ph, vacuum=1.0)[0]:
            assert not R.direct_check(world, t, "side", *pose, bag.mass, lever, plate_h=ph, vacuum=vac)[0]
            found += 1
        if found >= 3:
            break
    assert found >= 1

    # planner and ArmChecker on an empty 737: side slots that a full-vacuum planner accepts
    # (the planner lists top grips first, so a second map whose table refuses top grips gives the side stands)
    sm = P.SectionMap(HOLD, reach=t)
    side_sm = P.SectionMap(HOLD, reach=_SideOnly(t))
    arm = P.ArmChecker(HOLD, t, max_checks=10**6)
    side_full, arm_full = 0, 0
    for c in sm.candidates(bag.dims, "robot"):
        if not np.allclose(c["o"], size):
            continue
        idx = np.arange(len(c["I"]))
        ok_full, opt_full, carry = side_sm.robot_check(c, idx, bag.mass, 1.0)
        ok_fabric, _, _ = side_sm.robot_check(c, idx, bag.mass, vac)
        assert not ok_fabric.any()  # no side grip at 0.4 vacuum
        side_full += int(ok_full.sum())
        # the planner itself: every option it offers for the fabric bag is a top grip
        _, opt_fabric, _ = sm.robot_check(c, idx, bag.mass, vac)
        assert not any(f == 0 for o in opt_fabric for f, _, _ in o)
        for i in np.flatnonzero(ok_full)[::10]:
            if arm_full >= 3:
                break
            f, bx, sby = opt_full[i][0]
            assert f == 0
            bottom = (
                (c["I"][i] + c["a"]) * sm.res - c["o"][0] / 2,
                sm.y0 + (c["J"][i] + c["b"] / 2) * sm.res,
                float(c["zb"][i]),
            )
            kw = dict(carry_bottom=max(float(carry[i]), bottom[2] + 0.025))
            if arm.clear(sm, 0, bx, sby, c["o"], bottom, bag.mass, vacuum=1.0, **kw):
                assert not arm.clear(sm, 0, bx, sby, c["o"], bottom, bag.mass, vacuum=vac, **kw)
                arm_full += 1
    assert side_full > 0 and arm_full >= 1

    # whatever the planner picks for this bag, the rule of the executor holds it
    cands = sm.candidates(bag.dims, "robot")
    pick = P.choose("FAR2NEAR", cands, sm, "robot", bag.mass, vacuum=vac)
    if pick is not None:
        ci, _, info = pick
        m2, _, c2 = P.grip_geometry(info["face"], cands[ci]["o"])
        assert PL.grip_ok(bag.mass, m2 @ c2, m2, force)
