"""Scripted controller of the HoldFast robot.

The controller is simple and transparent:
- Damped least-squares IK for the pose of the suction plate, with a few seeds
  and a check against the ceiling, the floor and collisions.
- Joint-space trajectories with a minimum-jerk time law, slowed down so that
  no joint goes over a set fraction of its published speed limit.
- Position servos with damping in MuJoCo. The gravity and Coriolis torque of
  the arm (qfrc_bias), the payload weight (J^T F) and an integral term enter
  as a feed-forward torque through a shift of the servo setpoint. The
  actuator force is then the full motor torque, and its force range is the
  published joint torque limit.
- Base moves as straight drives and turns on the spot, as a tracked base
  makes them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline

from holdfast.robot.specs import ARMS

GRAVITY = 9.81


def min_jerk(tau: np.ndarray | float):
    """Minimum-jerk profile s(tau), ds/dtau and d2s/dtau2, with tau clipped to [0, 1]."""
    t = np.clip(tau, 0.0, 1.0)
    s = 10 * t**3 - 15 * t**4 + 6 * t**5
    ds = 30 * t**2 - 60 * t**3 + 30 * t**4
    dds = 60 * t - 180 * t**2 + 120 * t**3
    return s, ds, dds


def quat_from_mat(mat: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z) of a 3 x 3 rotation matrix."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(mat, float).reshape(-1))
    return q


def mat_from_quat(q) -> np.ndarray:
    """3 x 3 rotation matrix of a quaternion (w, x, y, z)."""
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def rot_error(target_mat: np.ndarray, cur_mat: np.ndarray) -> np.ndarray:
    """Rotation vector [rad] in the world frame that turns cur_mat into target_mat."""
    r = target_mat @ cur_mat.T
    q = quat_from_mat(r)
    if q[0] < 0:
        q = -q
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def tool_down_mat(yaw: float = 0.0) -> np.ndarray:
    """TCP axes (as columns) of the plate facing down, with the plate x axis at angle yaw [rad] in the floor plane."""
    c, s = math.cos(yaw), math.sin(yaw)
    x = np.array([c, s, 0.0])
    z = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def tool_facing_mat(direction, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """TCP axes (as columns) with the tool z axis along `direction`, for a side-face grip.

    The plate y axis is the part of `up` that is normal to `direction`.
    """
    z = np.asarray(direction, float)
    z /= np.linalg.norm(z)
    upv = np.asarray(up, float)
    y = upv - z * (upv @ z)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=1)


@dataclass
class _ArmTraj:
    """Arm trajectory with a minimum-jerk time law.

    The path is the straight line from q0 to q1, or a cubic spline through
    joint waypoints. t0 and duration are in seconds.
    """

    t0: float
    duration: float
    spline: CubicSpline | None = None
    q0: np.ndarray | None = None
    q1: np.ndarray | None = None

    def sample(self, t: float):
        """Setpoint at time t [s]: joint angles, joint speeds and a done flag."""
        tau = (t - self.t0) / self.duration if self.duration > 0 else 1.0
        s, ds, _ = min_jerk(tau)
        sdot = ds / self.duration if (0.0 < tau < 1.0 and self.duration > 0) else 0.0
        if self.spline is None:
            q = self.q0 + (self.q1 - self.q0) * s
            qd = (self.q1 - self.q0) * sdot
        else:
            q = self.spline(s)
            qd = self.spline(s, 1) * sdot
        return q, qd, tau >= 1.0


@dataclass
class _BaseTraj:
    """Base trajectory from p0 to p1 with a minimum-jerk time law."""

    t0: float
    duration: float
    p0: np.ndarray  # (x, y, yaw) in joint coordinates
    p1: np.ndarray

    def sample(self, t: float):
        """Setpoint at time t [s]: base joint position, base joint speed and a done flag."""
        tau = (t - self.t0) / self.duration if self.duration > 0 else 1.0
        s, ds, _ = min_jerk(tau)
        sdot = ds / self.duration if (0.0 < tau < 1.0 and self.duration > 0) else 0.0
        p = self.p0 + (self.p1 - self.p0) * s
        v = (self.p1 - self.p0) * sdot
        return p, v, tau >= 1.0


class RobotController:
    """Scripted controller of one robot added with add_robot(prefix=...).

    Call update() once before every mj_step. The commands (move_joints,
    move_path, move_tcp, move_base, suction) set trajectories and ramps that
    update() follows. Units are m, rad, s, kg, N and N m.
    """

    # Folded pose for driving: upper arm tilted back, forearm folded forward,
    # plate down over the front of the deck. Top of the arm about 1.0 m.
    Q_STOW = np.array([0.0, -0.6, -2.5, -1.5, math.pi / 2, 0.0])

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        prefix: str = "robot",
        arm: str | None = None,
        speed_scale: float = 0.35,
    ):
        """Look up the robot elements in a compiled model.

        prefix is the name prefix given to add_robot. arm is "ur30" or "ur20",
        or None to tell them apart by the upper arm mass. speed_scale is the
        share of the published joint speed limits that moves use by default.
        """
        self.model = model
        self.data = data
        self.prefix = prefix
        n = lambda s: f"{prefix}/{s}"  # noqa: E731
        self.n = n
        if arm is None:
            # Tell the UR20 from the UR30 by the upper arm mass.
            m2 = model.body_mass[model.body(n("link2")).id]
            arm = min(ARMS, key=lambda k: abs(ARMS[k].link_mass[1] - m2))
        self.arm = ARMS[arm]
        self.speed_scale = speed_scale

        self.arm_joint_ids = [model.joint(n(j)).id for j in self.arm.joint_names]
        self.arm_qadr = np.array([model.jnt_qposadr[j] for j in self.arm_joint_ids])
        self.arm_dadr = np.array([model.jnt_dofadr[j] for j in self.arm_joint_ids])
        self.arm_act = np.array([model.actuator(n(f"act_{j}")).id for j in self.arm.joint_names])
        self.base_joint_ids = [model.joint(n(j)).id for j in ("base_x", "base_y", "base_yaw")]
        self.base_qadr = np.array([model.jnt_qposadr[j] for j in self.base_joint_ids])
        self.base_dadr = np.array([model.jnt_dofadr[j] for j in self.base_joint_ids])
        self.base_act = np.array([model.actuator(n(f"act_{j}")).id for j in ("base_x", "base_y", "base_yaw")])
        self.base_actadr = np.array([model.actuator_actadr[a] for a in self.base_act])
        self.suction_act = model.actuator(n("act_suction")).id
        self.tcp_site = model.site(n("tcp")).id
        self.ft_site = model.site(n("ft_site")).id
        self.base_site = model.site(n("base_site")).id
        self.suction_body = model.body(n("suction")).id
        self.base_body = model.body(n("base")).id

        self.kp = model.actuator_gainprm[self.arm_act, 0].copy()
        self.kv = -model.actuator_biasprm[self.arm_act, 2].copy()
        self.torque_limit = np.array(self.arm.torque_limit)
        self.speed_limit = np.array(self.arm.speed_limit)
        self.q_lo = model.jnt_range[self.arm_joint_ids, 0].copy()
        self.q_hi = model.jnt_range[self.arm_joint_ids, 1].copy()

        # Every geom on a robot body, for the ceiling check and IK checks.
        root = self.base_body
        self.robot_bodies = [b for b in range(model.nbody) if self._is_desc(b, root)]
        bset = set(self.robot_bodies)
        self.robot_geoms = np.array([g for g in range(model.ngeom) if model.geom_bodyid[g] in bset])
        self.robot_geom_set = set(self.robot_geoms.tolist())
        self.arm_geoms = np.array([g for g in self.robot_geoms if model.geom_bodyid[g] != self.base_body])

        # Base start pose, read from the compiled model at qpos = 0.
        self.base_pose0 = self._base_pose0()

        self._scratch = mujoco.MjData(model)
        self._sensor_cache = {}
        self.arm_traj: _ArmTraj | None = None
        self.base_traj: _BaseTraj | None = None
        self.q_hold = data.qpos[self.arm_qadr].copy()
        self.base_hold = data.qpos[self.base_qadr].copy()
        self.suction_cmd = 0.0
        self._suc_from = self._suc_to = 0.0
        self._suc_t0 = self._suc_T = 0.0
        # Payload model: mass, CoM in the TCP frame, linear ramp in time.
        self._pl_from = 0.0
        self._pl_to = 0.0
        self._pl_t0 = 0.0
        self._pl_T = 0.0
        self.payload_com = np.zeros(3)
        self._ft_tare = None
        self.last_demand = np.zeros(6)
        self.held = None  # (body id, qpos address, p in TCP frame, R in TCP frame)
        # Integral action on the joint error removes the steady error under
        # loads that the feed-forward does not know (pushing, friction).
        self.ki = 2.0 * self.kp
        self.int_limit = 0.15 * self.torque_limit
        self._int = np.zeros(6)
        self._t_last = None

    # ------------------------------------------------------------------ utils
    def _is_desc(self, b: int, root: int) -> bool:
        """True if body b is root or lies below root in the body tree."""
        while b != 0:
            if b == root:
                return True
            b = self.model.body_parentid[b]
        return False

    def _base_pose0(self):
        """World pose (x, y, yaw) of the base site at qpos = 0."""
        sd = mujoco.MjData(self.model)
        mujoco.mj_kinematics(self.model, sd)
        p = sd.site_xpos[self.base_site].copy()
        R = sd.site_xmat[self.base_site].reshape(3, 3)
        return np.array([p[0], p[1], math.atan2(R[1, 0], R[0, 0])])

    def sensor(self, name: str) -> np.ndarray:
        """Copy of the current reading of a robot sensor, named without the prefix."""
        sid = self._sensor_cache.get(name)
        if sid is None:
            sid = self.model.sensor(self.n(name)).id
            self._sensor_cache[name] = sid
        adr = self.model.sensor_adr[sid]
        return self.data.sensordata[adr : adr + self.model.sensor_dim[sid]].copy()

    # ------------------------------------------------------------- state API
    def arm_q(self) -> np.ndarray:
        """Arm joint angles [rad]."""
        return self.data.qpos[self.arm_qadr].copy()

    def arm_qd(self) -> np.ndarray:
        """Arm joint speeds [rad/s]."""
        return self.data.qvel[self.arm_dadr].copy()

    def base_pose(self) -> np.ndarray:
        """(x, y, yaw) of the base in the world [m, m, rad]."""
        q = self.data.qpos[self.base_qadr]
        return np.array([self.base_pose0[0] + q[0], self.base_pose0[1] + q[1], self.base_pose0[2] + q[2]])

    def tcp_pose(self):
        """TCP position [m] and rotation matrix in the world frame."""
        return (self.data.site_xpos[self.tcp_site].copy(), self.data.site_xmat[self.tcp_site].reshape(3, 3).copy())

    def adhesion_forces(self):
        """Points [m] and forces [N] with which the suction pulls on the pad, in the world frame.

        MuJoCo spreads the adhesion actuator force evenly over the contacts of
        the suction body (also the ones in the gap band) along their normals.
        Returns a list of (point, force) pairs, empty when the suction is off.
        """
        d = self.data
        f_tot = d.actuator_force[self.suction_act]
        if f_tot == 0.0:
            return []
        cons = []
        for c in d.contact[: d.ncon]:
            if c.exclude not in (0, 1):
                continue
            b1 = self.model.geom_bodyid[c.geom1]
            b2 = self.model.geom_bodyid[c.geom2]
            if b1 == self.suction_body:
                cons.append((c.pos.copy(), c.frame[:3].copy()))
            elif b2 == self.suction_body:
                cons.append((c.pos.copy(), -c.frame[:3].copy()))
        if not cons:
            return []
        f = f_tot / len(cons)
        return [(p, f * nrm) for p, nrm in cons]

    def _sensor_wrench_world(self, site: int, fname: str, tname: str):
        """Force and torque sensor reading in world axes, with the adhesion pull included.

        The MuJoCo force and torque sensors see the contact force between pad
        and bag but not the adhesion pull, because the pull is an actuator
        force. A real sensor sees both, so the pull forces of adhesion_forces
        are subtracted here. The result is the force and torque that the
        parent body applies on the subtree below the site, taken about the site.
        """
        R = self.data.site_xmat[site].reshape(3, 3)
        o = self.data.site_xpos[site]
        f = R @ self.sensor(fname)
        tq = R @ self.sensor(tname)
        for p, fa in self.adhesion_forces():
            f = f - fa
            tq = tq - np.cross(p - o, fa)
        return f, tq

    def wrist_wrench_world(self):
        """Wrist force [N] and torque [N m] in world axes that the flange applies on the gripper."""
        return self._sensor_wrench_world(self.ft_site, "wrist_force", "wrist_torque")

    def base_wrench_world(self):
        """Floor reaction force [N] and torque [N m] on the base in world axes, taken about the base site."""
        return self._sensor_wrench_world(self.base_site, "base_force", "base_torque")

    def tip_margin(self, length: float, width: float) -> float:
        """Distance [m] from the center of pressure under the base to the nearest edge of the track footprint.

        length and width are the footprint size [m]. A negative value means
        the base would tip. Returns -inf when the floor carries no load.
        """
        f, tq = self.base_wrench_world()
        if f[2] <= 1e-6:
            return -math.inf
        cx, cy = -tq[1] / f[2], tq[0] / f[2]
        R = self.data.site_xmat[self.base_site].reshape(3, 3)
        cl = R.T @ np.array([cx, cy, 0.0])
        return float(min(length / 2 - abs(cl[0]), width / 2 - abs(cl[1])))

    def suction_in_contact(self, threshold: float = 1.0) -> bool:
        """True if the pad has a contact or the touch sensor of the pad reads more than threshold [N]."""
        return bool(self.sensor("suction_contact")[0] > 0.5 or self.sensor("suction_touch")[0] > threshold)

    def tare_ft(self):
        """Store the present wrist force as the zero of estimate_payload_mass (nothing on the plate)."""
        self._ft_tare = self.wrist_wrench_world()[0]

    def estimate_payload_mass(self) -> float:
        """Payload mass [kg] from the change in the vertical wrist force since tare_ft()."""
        if self._ft_tare is None:
            raise RuntimeError("call tare_ft() first, with nothing on the plate")
        f = self.wrist_wrench_world()[0]
        return float((f[2] - self._ft_tare[2]) / GRAVITY)

    # ------------------------------------------------------------- payload
    def payload_mass(self, t: float | None = None) -> float:
        """Payload mass [kg] that the feed-forward compensates at time t [s] (now by default)."""
        t = self.data.time if t is None else t
        if self._pl_T <= 0 or t >= self._pl_t0 + self._pl_T:
            return self._pl_to
        a = max(0.0, (t - self._pl_t0) / self._pl_T)
        return self._pl_from + (self._pl_to - self._pl_from) * a

    def set_payload(self, mass: float, com_tcp=(0.0, 0.0, 0.0), ramp: float = 0.0):
        """Set the payload the arm compensates (like the payload setting on a UR controller).

        mass is in kg. com_tcp is the payload CoM in the TCP frame [m] (z
        points out of the plate). The compensated mass changes linearly from
        its present value to mass over ramp seconds.
        """
        self._pl_from = self.payload_mass()
        self._pl_to = float(mass)
        self._pl_t0 = self.data.time
        self._pl_T = float(ramp)
        self.payload_com = np.asarray(com_tcp, float)

    def _payload_torque(self) -> np.ndarray:
        """Arm joint torques [N m] that hold the weight of the compensated payload (J^T F)."""
        m = self.payload_mass()
        if m == 0.0:
            return np.zeros(6)
        p, R = self.tcp_pose()
        point = p + R @ self.payload_com
        jacp = np.zeros((3, self.model.nv))
        mujoco.mj_jac(self.model, self.data, jacp, None, point, self.suction_body)
        f = np.array([0.0, 0.0, m * GRAVITY])
        return jacp[:, self.arm_dadr].T @ f

    # ------------------------------------------------------------- commands
    def suction(self, on: bool, level: float = 1.0, ramp: float | None = None):
        """Turn the vacuum on or off.

        level is the suction command as a share of the full pull (0 to 1).
        The force ramps like a real vacuum that needs time to build up, over
        ramp seconds (default 0.3 s on, 0.1 s off).
        """
        target = float(level) if on else 0.0
        if ramp is None:
            ramp = 0.3 if on else 0.1
        self._suc_from = self.suction_level()
        self._suc_to = target
        self._suc_t0 = self.data.time
        self._suc_T = float(ramp)
        self.suction_cmd = target

    def suction_level(self, t: float | None = None) -> float:
        """Suction command (share of the full pull) at time t [s] (now by default)."""
        t = self.data.time if t is None else t
        if self._suc_T <= 0 or t >= self._suc_t0 + self._suc_T:
            return self._suc_to
        a = max(0.0, (t - self._suc_t0) / self._suc_T)
        return self._suc_from + (self._suc_to - self._suc_from) * a

    def attach(self, body: int | str):
        """Mark a free body (id or name) as held: it now moves with the plate.

        IK, the collision check and the ceiling check then carry it along at
        its present offset from the TCP.
        """
        m = self.model
        bid = m.body(body).id if isinstance(body, str) else int(body)
        jadr = m.body_jntadr[bid]
        if jadr < 0 or m.jnt_type[jadr] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("attach() needs a body with a free joint")
        p, R = self.tcp_pose()
        bp = self.data.xpos[bid]
        bR = self.data.xmat[bid].reshape(3, 3)
        self.held = (bid, int(m.jnt_qposadr[jadr]), R.T @ (bp - p), R.T @ bR)

    def detach(self):
        """Forget the held body (see attach)."""
        self.held = None

    def reset(self, q_arm=None, base_pose=None):
        """Put the robot at rest in a pose (for episode resets).

        q_arm is the arm joint vector [rad] and base_pose a world pose
        (x, y, yaw). None keeps the present value. The base servo activations
        are set too, so the base does not jump back to its old setpoint. The
        payload, the suction, the held body and the integral term are cleared.
        """
        d = self.data
        if base_pose is not None:
            qb = np.asarray(base_pose, float) - self.base_pose0
            d.qpos[self.base_qadr] = qb
            d.qvel[self.base_dadr] = 0.0
            d.act[self.base_actadr] = qb
        if q_arm is not None:
            d.qpos[self.arm_qadr] = np.asarray(q_arm, float)
            d.qvel[self.arm_dadr] = 0.0
        mujoco.mj_forward(self.model, d)
        self.reset_integral()
        self.set_payload(0.0)
        self.suction(False, ramp=0.0)
        self.detach()
        self.hold()
        d.ctrl[self.arm_act] = np.clip(self.q_hold, self.q_lo, self.q_hi)

    def reset_integral(self):
        """Clear the integral term of the joint servos."""
        self._int[:] = 0.0
        self._t_last = None

    def hold(self):
        """Stop where the arm and base are now."""
        self.arm_traj = None
        self.base_traj = None
        self.q_hold = self.arm_q()
        self.base_hold = self.data.act[self.base_actadr].copy()

    def joint_move_time(self, q0, q1, speed_scale=None) -> float:
        """Duration [s] of a minimum-jerk joint move from q0 to q1.

        No joint goes over speed_scale (default: the controller setting) times
        its speed limit. The duration is at least 0.3 s.
        """
        sc = self.speed_scale if speed_scale is None else speed_scale
        dq = np.abs(np.asarray(q1) - np.asarray(q0))
        # Peak speed of the minimum-jerk law is 1.875 * dq / T.
        return float(max(0.3, np.max(1.875 * dq / (sc * self.speed_limit))))

    def check_joint_path(self, q0, q1, ceiling_z: float, margin: float = 0.03, n: int = 40, ignore_bodies=()):
        """True if the straight joint-space path from q0 to q1 stays clear.

        The path is checked with pose_ok at n evenly spaced points.
        """
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        for s in np.linspace(0.0, 1.0, n):
            if not self.pose_ok(q0 + (q1 - q0) * s, ceiling_z, margin, ignore_bodies=ignore_bodies)[0]:
                return False
        return True

    def move_joints(
        self,
        q_target,
        duration: float | None = None,
        speed_scale=None,
        ceiling_z: float | None = None,
        margin: float = 0.03,
    ):
        """Start a joint-space move to q_target and return its duration [s].

        With ceiling_z [m] the path is checked first (check_joint_path), and a
        path that is not clear raises RuntimeError.
        """
        q0 = self._arm_setpoint()
        q1 = np.clip(np.asarray(q_target, float), self.q_lo, self.q_hi)
        if ceiling_z is not None and not self.check_joint_path(q0, q1, ceiling_z, margin):
            raise RuntimeError("joint path hits the ceiling, the floor or the robot")
        T = duration if duration is not None else self.joint_move_time(q0, q1, speed_scale)
        self.arm_traj = _ArmTraj(self.data.time, T, q0=q0, q1=q1)
        self.q_hold = q1.copy()
        return T

    def move_path(self, q_path: np.ndarray, duration: float | None = None, speed_scale=None):
        """Follow joint waypoints (for example from plan_line) in one smooth move.

        Returns the duration [s]. Without a duration, the move is as fast as
        the speed limits scaled by speed_scale allow (at least 0.3 s).
        """
        q_path = np.asarray(q_path, float)
        s = np.linspace(0.0, 1.0, len(q_path))
        spline = CubicSpline(s, q_path, axis=0)
        sc = self.speed_scale if speed_scale is None else speed_scale
        if duration is None:
            ss = np.linspace(0, 1, 200)
            dqds = np.abs(spline(ss, 1)).max(axis=0)
            duration = float(max(0.3, np.max(1.875 * dqds / (sc * self.speed_limit))))
        self.arm_traj = _ArmTraj(self.data.time, duration, spline=spline)
        self.q_hold = q_path[-1].copy()
        return duration

    def move_tcp(
        self, pos, mat, duration: float | None = None, linear: bool = True, max_lin_speed: float = 0.25, **ik_kw
    ):
        """Move the suction plate (TCP) to the pose pos [m], mat (rotation matrix).

        With linear=True the TCP follows a straight line (plan_line) with a
        peak speed of at most max_lin_speed [m/s], else it makes a joint move
        to one IK solution. Returns the duration [s] and raises RuntimeError
        when no IK solution is found.
        """
        if linear:
            path, ok = self.plan_line(pos, mat, **ik_kw)
            if not ok:
                raise RuntimeError(f"no IK along the line to {pos}")
            p0 = self._fk_tcp(self._arm_setpoint())[0]
            dist = float(np.linalg.norm(np.asarray(pos) - p0))
            t_lin = 1.875 * dist / max_lin_speed
            T = self.move_path(path)
            if duration is None and t_lin > T:
                T = self.move_path(path, duration=t_lin)
            elif duration is not None:
                T = self.move_path(path, duration=duration)
            return T
        q, ok, err = self.ik(pos, mat, **ik_kw)
        if not ok:
            raise RuntimeError(f"no IK for {pos} (error {err})")
        return self.move_joints(q, duration)

    def move_base(
        self,
        forward: float = 0.0,
        turn: float = 0.0,
        speed: float = 0.3,
        yaw_rate: float = 0.4,
        duration: float | None = None,
    ):
        """Drive forward [m] along the heading and turn [rad] on the spot, in one move.

        speed [m/s] and yaw_rate [rad/s] are the peak speeds. Returns the duration [s].
        """
        p0 = self._base_setpoint()
        heading = self.base_pose0[2] + p0[2]
        p1 = p0 + np.array([forward * math.cos(heading), forward * math.sin(heading), turn])
        if duration is None:
            duration = max(0.5, 1.875 * abs(forward) / speed, 1.875 * abs(turn) / yaw_rate)
        self.base_traj = _BaseTraj(self.data.time, duration, p0, p1)
        self.base_hold = p1.copy()
        return duration

    def move_base_to(self, x: float, y: float, yaw: float, duration: float):
        """Holonomic move to a world pose (x, y, yaw) in duration seconds (for resets and tests only)."""
        p0 = self._base_setpoint()
        p1 = np.array([x, y, yaw]) - self.base_pose0
        self.base_traj = _BaseTraj(self.data.time, duration, p0, p1)
        self.base_hold = p1.copy()
        return duration

    def is_done(self) -> bool:
        """True when the arm and the base trajectories have both ended."""
        t = self.data.time
        arm_done = self.arm_traj is None or t >= self.arm_traj.t0 + self.arm_traj.duration
        base_done = self.base_traj is None or t >= self.base_traj.t0 + self.base_traj.duration
        return arm_done and base_done

    def _arm_setpoint(self) -> np.ndarray:
        """Arm joint setpoint now."""
        if self.arm_traj is not None:
            return self.arm_traj.sample(self.data.time)[0]
        return self.q_hold.copy()

    def _base_setpoint(self) -> np.ndarray:
        """Base joint setpoint now."""
        if self.base_traj is not None:
            return self.base_traj.sample(self.data.time)[0]
        return self.base_hold.copy()

    # ------------------------------------------------------------- control
    def update(self):
        """Write the arm, base and suction controls for this step. Call it once before every mj_step."""
        d = self.data
        t = d.time
        if self.arm_traj is not None:
            q_des, qd_des, done = self.arm_traj.sample(t)
            if done:
                self.q_hold = q_des.copy()
                self.arm_traj = None
        else:
            q_des, qd_des = self.q_hold, np.zeros(6)
        dt = 0.0 if self._t_last is None else max(0.0, t - self._t_last)
        self._t_last = t
        self._int = np.clip(self._int + self.ki * (q_des - self.arm_q()) * dt, -self.int_limit, self.int_limit)
        tau_ff = d.qfrc_bias[self.arm_dadr] + self._payload_torque() + self._int
        ctrl = q_des + (self.kv * qd_des + tau_ff) / self.kp
        d.ctrl[self.arm_act] = np.clip(ctrl, self.q_lo, self.q_hi)
        # Motor torque the servo asks for before the force range clips it.
        q, qd = self.arm_q(), self.arm_qd()
        self.last_demand = self.kp * (d.ctrl[self.arm_act] - q) - self.kv * qd

        if self.base_traj is not None:
            p_des, v_des, done = self.base_traj.sample(t)
            if done:
                self.base_hold = p_des.copy()
                self.base_traj = None
        else:
            p_des, v_des = self.base_hold, np.zeros(3)
        act = d.act[self.base_actadr]
        d.ctrl[self.base_act] = v_des + 5.0 * (p_des - act)
        d.ctrl[self.suction_act] = self.suction_level(t)

    def torque_ratio(self) -> np.ndarray:
        """Applied motor torque over the published limit, per joint."""
        return np.abs(self.data.actuator_force[self.arm_act]) / self.torque_limit

    def demand_ratio(self) -> np.ndarray:
        """Motor torque the servo asked for, before the force range clips it, over the published limit, per joint."""
        return np.abs(self.last_demand) / self.torque_limit

    # ------------------------------------------------------------- geometry
    def _geom_tops(self, d: mujoco.MjData, geoms: np.ndarray) -> np.ndarray:
        """Height [m] of the highest point of each geom (bounding sphere for other shapes)."""
        m = self.model
        top = np.empty(len(geoms))
        for i, g in enumerate(geoms):
            R = d.geom_xmat[g].reshape(3, 3)
            c = d.geom_xpos[g][2]
            sz = m.geom_size[g]
            gt = m.geom_type[g]
            if gt == mujoco.mjtGeom.mjGEOM_BOX:
                top[i] = c + np.abs(R[2, :]) @ sz
            elif gt == mujoco.mjtGeom.mjGEOM_CYLINDER:
                az = abs(R[2, 2])
                top[i] = c + az * sz[1] + sz[0] * math.sqrt(max(0.0, 1 - az * az))
            elif gt == mujoco.mjtGeom.mjGEOM_CAPSULE:
                top[i] = c + abs(R[2, 2]) * sz[1] + sz[0]
            elif gt == mujoco.mjtGeom.mjGEOM_SPHERE:
                top[i] = c + sz[0]
            else:
                top[i] = c + m.geom_rbound[g]
        return top

    def _geom_bottoms(self, d: mujoco.MjData, geoms: np.ndarray) -> np.ndarray:
        # The shapes are symmetric, so bottom = 2 * centre - top.
        tops = self._geom_tops(d, geoms)
        return 2 * d.geom_xpos[geoms, 2] - tops

    def ceiling_clearance(self, ceiling_z: float, d: mujoco.MjData | None = None, extra_bodies=()):
        """Smallest gap [m] between any robot geom and the ceiling at height ceiling_z, and the name of that geom.

        d is the data to read (the live data by default). The collision geoms
        of extra_bodies (for example a held bag) count too.
        """
        d = self.data if d is None else d
        geoms = self.robot_geoms
        if extra_bodies:
            eb = set(extra_bodies)
            # Collision geoms only: the visual meshes of a held bag are bounded
            # by their sphere here, which would reject good carry poses.
            extra = [
                g
                for g in range(self.model.ngeom)
                if self.model.geom_bodyid[g] in eb and (self.model.geom_contype[g] or self.model.geom_conaffinity[g])
            ]
            geoms = np.concatenate([geoms, np.array(extra, int)])
        tops = self._geom_tops(d, geoms)
        i = int(np.argmax(tops))
        return float(ceiling_z - tops[i]), self.model.geom(int(geoms[i])).name

    def check_ceiling(self, ceiling_z: float, margin: float = 0.03, **kw) -> bool:
        """True if the ceiling clearance (ceiling_clearance) is at least margin [m]."""
        return self.ceiling_clearance(ceiling_z, **kw)[0] >= margin

    def _fk(self, q: np.ndarray) -> mujoco.MjData:
        """Scratch data with the arm at q, the rest of the world as now and a held body moved along."""
        sd = self._scratch
        sd.qpos[:] = self.data.qpos
        # Mocap bodies (for example a feeder pad) move only through
        # mocap_pos and mocap_quat, so those are copied too. Without this the
        # checks see every mocap body at its compile-time pose.
        sd.mocap_pos[:] = self.data.mocap_pos
        sd.mocap_quat[:] = self.data.mocap_quat
        sd.qpos[self.arm_qadr] = q
        mujoco.mj_kinematics(self.model, sd)
        if self.held is not None:
            bid, adr, rp, rR = self.held
            p = sd.site_xpos[self.tcp_site]
            R = sd.site_xmat[self.tcp_site].reshape(3, 3)
            sd.qpos[adr : adr + 3] = p + R @ rp
            sd.qpos[adr + 3 : adr + 7] = quat_from_mat(R @ rR)
            mujoco.mj_kinematics(self.model, sd)
        return sd

    def _fk_tcp(self, q: np.ndarray):
        """TCP position and rotation matrix with the arm at q."""
        sd = self._fk(q)
        return sd.site_xpos[self.tcp_site].copy(), sd.site_xmat[self.tcp_site].reshape(3, 3).copy()

    def pose_ok(
        self,
        q: np.ndarray,
        ceiling_z: float | None = None,
        margin: float = 0.03,
        floor_margin: float = 0.01,
        ignore_bodies=(),
        check_collisions: bool = True,
    ):
        """Check the arm pose q against the ceiling, the floor and collisions.

        The pose is clear if every robot geom (and the held body) stays margin
        [m] under ceiling_z, every arm geom stays floor_margin [m] above the
        floor, and the robot touches nothing (with check_collisions=True). The
        foam pad may touch the held body and the bodies in ignore_bodies.
        Returns (ok, ceiling clearance [m]), with an infinite clearance when
        ceiling_z is None.
        """
        sd = self._fk(q)
        clr = math.inf
        if ceiling_z is not None:
            extra = (self.held[0],) if self.held is not None else ()
            clr = self.ceiling_clearance(ceiling_z, d=sd, extra_bodies=extra)[0]
            if clr < margin:
                return False, clr
        # Only arm geoms must clear the floor. The tracks sit on it.
        if self._geom_bottoms(sd, self.arm_geoms).min() < floor_margin:
            return False, clr
        if check_collisions:
            mujoco.mj_collision(self.model, sd)
            ign = set(ignore_bodies)
            if self.held is not None:
                ign.add(self.held[0])
            for c in sd.contact[: sd.ncon]:
                g1, g2 = c.geom1, c.geom2
                r1, r2 = g1 in self.robot_geom_set, g2 in self.robot_geom_set
                if not (r1 or r2):
                    continue
                b1, b2 = self.model.geom_bodyid[g1], self.model.geom_bodyid[g2]
                pad = self.suction_body in (b1, b2)
                # The foam pad may touch the bag it holds or is about to hold.
                if pad and (b1 in ign or b2 in ign):
                    continue
                # Anything else inside the suction gap band would also be
                # sucked on, so for the pad that band counts as a hit.
                if c.dist > 0.0 and not pad:
                    continue
                return False, clr
        return True, clr

    def static_torque(self, q, payload_mass: float = 0.0, com_tcp=(0.0, 0.0, 0.0)) -> np.ndarray:
        """Joint torques [N m] that hold the arm still at q with a payload.

        payload_mass is in kg and com_tcp is the payload CoM in the TCP frame [m].
        """
        m = self.model
        sd = self._fk(q)
        sd.qvel[:] = 0.0
        mujoco.mj_comPos(m, sd)
        mujoco.mj_comVel(m, sd)
        tau = np.zeros(m.nv)
        mujoco.mj_rne(m, sd, 0, tau)
        out = tau[self.arm_dadr].copy()
        if payload_mass:
            p = sd.site_xpos[self.tcp_site]
            R = sd.site_xmat[self.tcp_site].reshape(3, 3)
            jacp = np.zeros((3, m.nv))
            mujoco.mj_jac(m, sd, jacp, None, p + R @ np.asarray(com_tcp, float), self.suction_body)
            out += jacp[:, self.arm_dadr].T @ np.array([0.0, 0.0, payload_mass * GRAVITY])
        return out

    def static_torque_bound(
        self, q, payload_mass: float = 0.0, com_tcp=(0.0, 0.0, 0.0), com_half_tcp=(0.0, 0.0, 0.0)
    ) -> np.ndarray:
        """Largest |joint torque| [N m] that holds the arm still at q for a payload
        whose CoM lies anywhere in the box com_tcp +- com_half_tcp (TCP frame, m).

        The torque is linear in the CoM, so the worst corner adds
        sum_i h_i |J_r^T ((R e_i) x m g z)| to each joint.
        """
        out = np.abs(self.static_torque(q, payload_mass, com_tcp))
        half = np.asarray(com_half_tcp, float)
        if not payload_mass or not np.any(half > 0):
            return out
        m, sd = self.model, self._scratch
        R = sd.site_xmat[self.tcp_site].reshape(3, 3)
        jacr = np.zeros((3, m.nv))
        mujoco.mj_jac(m, sd, None, jacr, sd.site_xpos[self.tcp_site], self.suction_body)
        jr = jacr[:, self.arm_dadr]
        f = np.array([0.0, 0.0, payload_mass * GRAVITY])
        for i in range(3):
            if half[i] > 0:
                out += half[i] * np.abs(jr.T @ np.cross(R[:, i], f))
        return out

    # ------------------------------------------------------------- IK
    def ik(
        self,
        pos,
        mat,
        q_init=None,
        iters: int = 300,
        tol_pos: float = 2e-4,
        tol_rot: float = 2e-3,
        damping: float = 0.03,
        seeds=None,
        ceiling_z=None,
        ceiling_margin: float = 0.03,
        ignore_bodies=(),
        check_collisions: bool = True,
        prefer: str = "closest",
        payload=(0.0, (0.0, 0.0, 0.0)),
    ):
        """Damped least-squares IK for the TCP site at pos [m] with rotation matrix mat.

        Tries q_init (or the current setpoint) first, then the extra seeds.
        A solution is valid if it reaches the pose within 5 times the
        tolerances and passes pose_ok. prefer="closest" returns the valid
        solution closest to the start, prefer="clearance" the one with the
        most room under the ceiling, prefer="torque" the one with the lowest
        static torque ratio for the payload (mass [kg], CoM in the TCP frame
        [m]). Returns (q, ok, err), where err is the (position [m], rotation
        [rad]) error.
        """
        pos = np.asarray(pos, float)
        mat = np.asarray(mat, float).reshape(3, 3)
        start = self._arm_setpoint() if q_init is None else np.asarray(q_init, float)
        tries = [start] + [np.asarray(s, float) for s in (seeds or [])]
        best = None
        for q0 in tries:
            q, err = self._ik_solve(pos, mat, q0, iters, tol_pos, tol_rot, damping)
            if err[0] > tol_pos * 5 or err[1] > tol_rot * 5:
                continue
            ok, clr = self.pose_ok(
                q, ceiling_z, ceiling_margin, ignore_bodies=ignore_bodies, check_collisions=check_collisions
            )
            if not ok:
                continue
            if prefer == "clearance" and ceiling_z is not None:
                cost = -clr + 1e-3 * float(np.sum((q - start) ** 2))
            elif prefer == "torque":
                ratio = np.abs(self.static_torque(q, *payload)) / self.torque_limit
                cost = float(ratio.max()) + 1e-3 * float(np.sum((q - start) ** 2))
            else:
                cost = float(np.sum((q - start) ** 2))
            if best is None or cost < best[0]:
                best = (cost, q, err)
        if best is None:
            q, err = self._ik_solve(pos, mat, start, iters, tol_pos, tol_rot, damping)
            return q, False, err
        return best[1], True, best[2]

    def _ik_solve(self, pos, mat, q0, iters, tol_pos, tol_rot, damping):
        """Damped least-squares iterations from q0, with steps of at most 0.25 rad. Returns (q, err)."""
        m = self.model
        sd = self._scratch
        sd.qpos[:] = self.data.qpos
        q = np.clip(q0.copy(), self.q_lo, self.q_hi)
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        err = (math.inf, math.inf)
        for _ in range(iters):
            sd.qpos[self.arm_qadr] = q
            mujoco.mj_kinematics(m, sd)
            mujoco.mj_comPos(m, sd)
            x = sd.site_xpos[self.tcp_site]
            R = sd.site_xmat[self.tcp_site].reshape(3, 3)
            ep = pos - x
            er = rot_error(mat, R)
            err = (float(np.linalg.norm(ep)), float(np.linalg.norm(er)))
            if err[0] < tol_pos and err[1] < tol_rot:
                break
            mujoco.mj_jacSite(m, sd, jacp, jacr, self.tcp_site)
            J = np.vstack([jacp[:, self.arm_dadr], jacr[:, self.arm_dadr]])
            e = np.concatenate([ep, er])
            lam2 = damping**2
            dq = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(6), e)
            nrm = np.linalg.norm(dq)
            if nrm > 0.25:
                dq *= 0.25 / nrm
            q = np.clip(q + dq, self.q_lo, self.q_hi)
        return q, err

    def plan_line(self, pos, mat, n: int | None = None, q_start=None, **ik_kw):
        """IK along a straight line (and a slerp of the orientation) from the start to the target pose.

        The start is q_start or the current setpoint. Without n, the line is
        split into steps of at most 1 cm and 0.05 rad (at least 4 steps).
        Each step starts the IK from the previous solution. Returns
        (joint path, ok). On a failure the path ends at the last good step.
        """
        q0 = self._arm_setpoint() if q_start is None else np.asarray(q_start, float)
        p0, R0 = self._fk_tcp(q0)
        p1 = np.asarray(pos, float)
        R1 = np.asarray(mat, float).reshape(3, 3)
        dist = float(np.linalg.norm(p1 - p0))
        rv = rot_error(R1, R0)
        if n is None:
            n = int(max(4, math.ceil(dist / 0.01), math.ceil(np.linalg.norm(rv) / 0.05)))
        path = [q0]
        q = q0
        ik_kw = dict(ik_kw)
        ik_kw.pop("seeds", None)
        for k in range(1, n + 1):
            s = k / n
            p = p0 + (p1 - p0) * s
            Rk = np.zeros(9)
            qrv = np.zeros(4)
            mujoco.mju_axisAngle2Quat(qrv, rv / (np.linalg.norm(rv) + 1e-12), float(np.linalg.norm(rv)) * s)
            mujoco.mju_quat2Mat(Rk, qrv)
            Rs = Rk.reshape(3, 3) @ R0
            q, ok, err = self.ik(p, Rs, q_init=q, **ik_kw)
            if not ok:
                return np.array(path), False
            path.append(q)
        return np.array(path), True
