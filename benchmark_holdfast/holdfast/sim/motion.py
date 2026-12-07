"""Joint-space motion planning for the HoldFast arm, with or without a carried bag.

ArmWorld is a planning view of the live scene. It keeps its own MjData, copies
the live state into it (every bag, the feeder pad and the robot) and sets the
base pose, a bag held on the plate, a payload, a hidden pad and bag poses for
one planning query. Its validity check covers, at one arm configuration:

- joint limits,
- the static holding torque with the payload, at most 90 % of every joint
  limit (TORQUE_FRAC, the same rule as the reach table),
- every robot geom and every geom of the carried bag at least 3 cm under the
  ceiling (CEILING_MARGIN),
- every arm geom at least 1 cm above the floor,
- no contact of a robot geom with anything (side walls, end wall, ceiling,
  floor, other bags, the feeder pad, the base deck), except the foam plate on
  the bag it holds or is about to grip, and nothing else inside the 5 mm
  suction band (the same rules as RobotController.pose_ok),
- no contact of the carried bag with anything but the plate, beyond 3 mm of
  penetration (BAG_TOL, the same tolerance as the scripted executor cycle),
- optionally, limits on the plate normal while a bag hangs on the plate
  (carry_tilt). In the simulation a path that tilts a side grip 31 degrees
  downward lets a 19 kg duffel slide 5 cm down the foam. A side grip may turn
  sideways or tilt up (the bag then rests on the foam), but tilt down at most
  15 degrees. A top grip stays within 20 degrees of straight down, because
  any tilt there turns part of the weight into shear on the foam.

The check runs in about 0.1 ms, against 0.8 ms for pose_ok, because the geom
tops are computed in one vectorized step.

plan() is RRT-Connect in the 6 arm joints, followed by random partial
shortcuts, a greedy shortcut pass, corner smoothing and a final check of the
exact cubic spline that RobotController.move_path will follow. It is
deterministic for a given seed. Its bound is a number of validity checks, so
the result does not depend on the load of the machine. A wall-clock cap is
optional (time_limit) and off by default.

The validity check of a loaded pose also takes (after the geometry, because
it costs more) the worst CoM inside the bag CoM box for the torque, the UR30
payload envelope and the foam plate grip rule at the vacuum of the bag
material (holdfast.robot.payload). dynamic_ratio and stretch_for_dynamics
give the inverse-dynamics torque along a planned move.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline

from holdfast.robot import payload as PL
from holdfast.robot.control import RobotController, mat_from_quat, min_jerk, quat_from_mat, rot_error

CEILING_MARGIN = 0.03  # m, free gap of robot and carried bag under the ceiling
TORQUE_FRAC = 0.90  # largest static holding torque as a share of each joint limit
FLOOR_MARGIN = 0.01  # m, free gap of every arm geom above the floor
BAG_TOL = 0.003  # m, penetration the carried bag may have with the scene
BAG_TOL_PLACE = 0.015  # m, the same for the short lowering lines next to settled neighbors
GRAV = 9.81  # m/s2
# Upper bound of how far (m) a point of the arm or of a carried bag moves per
# radian of each joint. Edges are checked so that no point moves more than RES
# between two checks.
REACH_W = np.array([1.5, 1.5, 1.1, 0.8, 0.8, 0.6])
RES = 0.015

# Default budget of one planning query (one free-space segment).
MAX_CHECKS = 30000
TIME_LIMIT = None  # optional wall-clock cap (s) of one query, off: the check budget bounds it
TOP_TILT = math.radians(20.0)  # top grip: plate normal cone around straight down
SIDE_CONE = math.radians(60.0)  # side grip: cone around the grip normal
SIDE_DOWN = math.radians(15.0)  # side grip: largest downward tilt of the normal
BAG_SPEED = 0.25  # m/s, fastest corner of a carried bag on a planned path
DYN_FRAC = 1.0  # motor torque from inverse dynamics must stay under the limit

_BOX = mujoco.mjtGeom.mjGEOM_BOX
_CYL = mujoco.mjtGeom.mjGEOM_CYLINDER
_CAP = mujoco.mjtGeom.mjGEOM_CAPSULE
_SPH = mujoco.mjtGeom.mjGEOM_SPHERE
PAD_AWAY_POS = (-30.0, 0.0, -1.0)  # m, where the hidden feeder pad goes, far from the hold


def wrap(a):
    """Angles wrapped to [-pi, pi) (rad)."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def wdist(a, b):
    """Weighted joint distance, roughly the largest motion of any point (m)."""
    return float(np.abs(np.asarray(b) - np.asarray(a)) @ REACH_W)


def held_from_grip(model, bag_body: int, mat, tcp_rel, quat, size):
    """The held-bag tuple of RobotController (body, qpos address, bag position
    and rotation in the TCP frame) for a bag gripped as
    holdfast.planners.heightmap.grip_geometry gives it: plate axes mat, TCP
    offset tcp_rel from the bag bottom center, bag quat and oriented size (m)."""
    ex, ey, ez = size
    rel = np.array([-tcp_rel[0], 0.0, ez / 2 - tcp_rel[2]])
    adr = int(model.jnt_qposadr[model.body_jntadr[bag_body]])
    return (int(bag_body), adr, mat.T @ rel, mat.T @ mat_from_quat(np.asarray(quat, float)))


class _Shapes:
    """Geom ids and shape data for the vectorized top computation."""

    def __init__(self, model, geoms):
        g = np.asarray(geoms, int)
        t = model.geom_type[g]
        self.g = g
        self.size = model.geom_size[g].copy()
        self.rb = model.geom_rbound[g].copy()
        self.box = t == _BOX
        self.cyl = t == _CYL
        self.cap = t == _CAP
        self.sph = t == _SPH

    def tops(self, d):
        """Height (m) of the highest point of every geom in data d."""
        g = self.g
        c = d.geom_xpos[g, 2]
        az = np.abs(d.geom_xmat[g, 6:9])
        s = self.size
        top = c + self.rb
        if self.box.any():
            top[self.box] = c[self.box] + (az[self.box] * s[self.box]).sum(axis=1)
        if self.cyl.any():
            a = az[self.cyl, 2]
            top[self.cyl] = c[self.cyl] + a * s[self.cyl, 1] + s[self.cyl, 0] * np.sqrt(np.clip(1.0 - a * a, 0.0, 1.0))
        if self.cap.any():
            top[self.cap] = c[self.cap] + az[self.cap, 2] * s[self.cap, 1] + s[self.cap, 0]
        if self.sph.any():
            top[self.sph] = c[self.sph] + s[self.sph, 0]
        return top


class ArmWorld:
    """Planning view of the live scene for one RobotController.

    ceiling: ceiling height of the hold (m). margin, floor_margin, torque_frac
    and bag_tol are the limits of the validity check (see the module
    docstring). n_checks counts the validity checks, and last_reason tells
    why the last check failed.
    """

    def __init__(
        self,
        rc: RobotController,
        ceiling: float,
        margin: float = CEILING_MARGIN,
        floor_margin: float = FLOOR_MARGIN,
        torque_frac: float = TORQUE_FRAC,
        bag_tol: float = BAG_TOL,
    ):
        m = rc.model
        self.rc, self.m = rc, m
        self.sd = mujoco.MjData(m)
        self.H = float(ceiling)
        self.margin = margin
        self.floor_margin = floor_margin
        self.torque_frac = torque_frac
        self.bag_tol0 = self.bag_tol = bag_tol
        self.lo, self.hi = rc.q_lo.copy(), rc.q_hi.copy()
        self.limit = np.asarray(rc.torque_limit, float)
        self.qadr, self.dadr = rc.arm_qadr, rc.arm_dadr
        rg = np.asarray(rc.robot_geoms, int)
        self.robot = _Shapes(m, rg)
        self.arm = _Shapes(m, rg[m.geom_bodyid[rg] != rc.base_body])
        self.is_robot = np.zeros(m.ngeom, bool)
        self.is_robot[rg] = True
        self.gbody = m.geom_bodyid.copy()
        self.suction = int(rc.suction_body)
        self.tcp = rc.tcp_site
        try:
            self.pad_body = int(m.body("feeder_pad").id)
            self.pad_mid = int(m.body_mocapid[self.pad_body])
        except KeyError:
            self.pad_body = self.pad_mid = -1
        self.jacp = np.zeros((3, m.nv))
        self.jacr = np.zeros((3, m.nv))
        self.tau = np.zeros(m.nv)
        self.n_checks = 0
        self.last_reason = ""
        # vacuum share for the grip rule, set per bag by the executor
        self.grip_level = 1.0
        self.grip_gain = float(m.actuator_gainprm[rc.suction_act, 0])
        self.axis_jnt = int(rc.arm_joint_ids[0])
        self.setup()

    # ------------------------------------------------------------ state
    def setup(
        self,
        base=None,
        held=None,
        payload=None,
        ignore=(),
        pad_away: bool = False,
        bag_poses=(),
        check_held: bool = True,
        torque: bool = True,
        held_ignore=(),
        tilt=None,
        bag_tol=None,
    ):
        """Copy the live state and set the query conditions.

        base: (x, y) of the base in m, or None for where it stands now.
        held: a held-bag tuple (see held_from_grip), carried with the plate.
        payload: (mass, CoM in the TCP frame) for the torque check, with an
        optional third item, the CoM box half size in the TCP frame. The
        checks then take the worst CoM inside the box.
        ignore: bodies the foam plate may touch (the bag it is about to grip).
        pad_away: hide the feeder pad (it drops away after the lift).
        bag_poses: (body, pos, quat) overrides, for example a bag at its
        final pose before it is really there.
        check_held: check the carried bag against the scene (off for a push,
        where the bag slides on its support and seats on its neighbor).
        held_ignore: bodies the carried bag may touch (the pad it leaves
        during the 3 cm lift).
        tilt: (reference plate normal, largest angle in rad, largest
        downward tilt in rad or None), see carry_tilt, or None.
        bag_tol: penetration the carried bag may have in m (default BAG_TOL).
        Returns self.
        """
        rc, m, sd = self.rc, self.m, self.sd
        sd.qpos[:] = rc.data.qpos
        sd.qvel[:] = 0.0
        sd.mocap_pos[:] = rc.data.mocap_pos
        sd.mocap_quat[:] = rc.data.mocap_quat
        if pad_away and self.pad_mid >= 0:
            sd.mocap_pos[self.pad_mid] = PAD_AWAY_POS
        for body, pos, quat in bag_poses:
            adr = int(m.jnt_qposadr[m.body_jntadr[body]])
            sd.qpos[adr : adr + 3] = pos
            sd.qpos[adr + 3 : adr + 7] = quat
        self.base = None
        if base is not None:
            self.set_base(*base)
        self.held = held
        self.held_shape = None
        if held is not None:
            # collision geoms only: a visual mesh of the bag would count with
            # its bounding sphere, far above the real bag top
            self.held_shape = _Shapes(m, self._col_geoms(held[0]))
        self.payload = payload if (payload is not None and payload[0] > 0) else None
        ign = set(int(b) for b in ignore)
        if held is not None:
            ign.add(int(held[0]))
        self.ign = np.array(sorted(ign), int)
        self.check_held = check_held
        self.bag_tol = self.bag_tol0 if bag_tol is None else float(bag_tol)
        self.held_ign = np.array(sorted(int(b) for b in held_ignore), int)
        self.tilt = None
        if tilt is not None:
            n = np.asarray(tilt[0], float)
            down = None if len(tilt) < 3 or tilt[2] is None else -math.sin(float(tilt[2]))
            self.tilt = (n / np.linalg.norm(n), math.cos(float(tilt[1])), down)
        self.torque = torque
        mujoco.mj_kinematics(m, sd)
        mujoco.mj_comPos(m, sd)
        mujoco.mj_comVel(m, sd)
        return self

    def _col_geoms(self, body):
        """Collision geoms of a body (the geoms with a nonzero contype or conaffinity)."""
        m = self.m
        return np.flatnonzero((self.gbody == body) & ((m.geom_contype != 0) | (m.geom_conaffinity != 0)))

    def set_base(self, x: float, y: float):
        """Put the base at (x, y) in m in the planning data."""
        rc = self.rc
        self.base = (float(x), float(y))
        self.sd.qpos[rc.base_qadr] = np.array([x, y, 0.0]) - rc.base_pose0

    def base_pose(self):
        """Base pose (x, y, yaw) in the planning data."""
        q = self.sd.qpos[self.rc.base_qadr]
        p0 = self.rc.base_pose0
        return np.array([p0[0] + q[0], p0[1] + q[1], p0[2] + q[2]])

    # ------------------------------------------------------------ kinematics
    def fk(self, q):
        """Forward kinematics at arm configuration q, with the held bag moved
        along with the plate. Returns the planning MjData."""
        m, sd = self.m, self.sd
        sd.qpos[self.qadr] = q
        mujoco.mj_kinematics(m, sd)
        if self.held is not None:
            bid, adr, rp, rR = self.held
            p = sd.site_xpos[self.tcp]
            R = sd.site_xmat[self.tcp].reshape(3, 3)
            sd.qpos[adr : adr + 3] = p + R @ rp
            sd.qpos[adr + 3 : adr + 7] = quat_from_mat(R @ rR)
            mujoco.mj_kinematics(m, sd)
        return sd

    def tcp_pose(self, q):
        """TCP position (m) and rotation matrix at arm configuration q."""
        sd = self.fk(q)
        return sd.site_xpos[self.tcp].copy(), sd.site_xmat[self.tcp].reshape(3, 3).copy()

    def static_torque(self, q, payload=None):
        """Static holding torque (N m) of the 6 arm joints at q, with the
        payload (mass, CoM in the TCP frame) as a point mass (call after fk(q))."""
        m, sd = self.m, self.sd
        mujoco.mj_comPos(m, sd)
        mujoco.mj_rne(m, sd, 0, self.tau)
        tau = self.tau[self.dadr].copy()
        pl = self.payload if payload is None else payload
        if pl is not None:
            mass, com = pl[0], pl[1]
            p = sd.site_xpos[self.tcp]
            R = sd.site_xmat[self.tcp].reshape(3, 3)
            mujoco.mj_jac(m, sd, self.jacp, None, p + R @ np.asarray(com, float), self.suction)
            tau += self.jacp[:, self.dadr].T @ np.array([0.0, 0.0, mass * GRAV])
        return tau

    def torque_bound(self, q, payload=None):
        """|holding torque| at q, for the worst CoM in the payload box (call
        after fk(q)). Without a box it is |static_torque|."""
        out = np.abs(self.static_torque(q, payload))
        pl = self.payload if payload is None else payload
        if pl is None or len(pl) < 3 or not pl[0]:
            return out
        m, sd = self.m, self.sd
        half = np.asarray(pl[2], float)
        R = sd.site_xmat[self.tcp].reshape(3, 3)
        mujoco.mj_jac(m, sd, None, self.jacr, sd.site_xpos[self.tcp], self.suction)
        jr = self.jacr[:, self.dadr]
        f = np.array([0.0, 0.0, pl[0] * GRAV])
        for i in range(3):
            if half[i] > 0:
                out += half[i] * np.abs(jr.T @ np.cross(R[:, i], f))
        return out

    def torque_ratio(self, q):
        """Largest ratio of the holding torque bound to the joint torque limit at q."""
        self.fk(q)
        return float(np.max(self.torque_bound(q) / self.limit))

    # ------------------------------------------------------------ validity
    def ok(self, q) -> bool:
        """Validity check of arm configuration q under the current setup (see
        the module docstring). On failure last_reason names the broken rule."""
        self.n_checks += 1
        q = np.asarray(q, float)
        if (q < self.lo).any() or (q > self.hi).any():
            self.last_reason = "joint limit"
            return False
        sd = self.fk(q)
        if self.tilt is not None:
            nz = sd.site_xmat[self.tcp].reshape(3, 3)[:, 2]
            if nz @ self.tilt[0] < self.tilt[1] or (self.tilt[2] is not None and nz[2] < self.tilt[2]):
                self.last_reason = "plate tilt"
                return False
        lim = self.H - self.margin
        if self.robot.tops(sd).max() > lim:
            self.last_reason = "ceiling"
            return False
        if self.held_shape is not None and self.held_shape.tops(sd).max() > lim:
            self.last_reason = "ceiling (bag)"
            return False
        a = self.arm
        bottoms = 2.0 * sd.geom_xpos[a.g, 2] - a.tops(sd)
        if bottoms.min() < self.floor_margin:
            self.last_reason = "floor"
            return False
        mujoco.mj_collision(self.m, sd)
        n = sd.ncon
        if n:
            G = sd.contact.geom[:n]
            dist = sd.contact.dist[:n]
            B = self.gbody[G]
            Rr = self.is_robot[G]
            rob = Rr[:, 0] | Rr[:, 1]
            if rob.any():
                P = B == self.suction
                padc = P[:, 0] | P[:, 1]
                other_b = np.where(P[:, 0], B[:, 1], B[:, 0])
                pad_ign = padc & np.isin(other_b, self.ign)
                hit = rob & ~pad_ign & (padc | (dist <= 0.0))
                if hit.any():
                    i = int(np.flatnonzero(hit)[0])
                    self.last_reason = "contact " + self._names(G[i])
                    return False
            if self.held is not None and self.check_held:
                hb = self.held[0]
                h0, h1 = B[:, 0] == hb, B[:, 1] == hb
                hc = h0 | h1
                if hc.any():
                    og = np.where(h0, G[:, 1], G[:, 0])
                    ob = self.gbody[og]
                    hit = (
                        hc
                        & (ob != self.suction)
                        & ~self.is_robot[og]
                        & (dist < -self.bag_tol)
                        & ~np.isin(ob, self.held_ign)
                    )
                    if hit.any():
                        i = int(np.flatnonzero(hit)[0])
                        self.last_reason = "bag contact " + self._names(G[i])
                        return False
        # the torque bound, the payload chart and the grip rule come last,
        # because they cost more than the geometry checks (the verdict is the
        # same in any order)
        if self.torque:
            if not self._payload_ok(q, sd):
                return False
        self.last_reason = ""
        return True

    def _payload_ok(self, q, sd) -> bool:
        """Torque and payload checks of a pose (after fk(q))."""
        tau = self.torque_bound(q)
        if (tau > self.torque_frac * self.limit).any():
            self.last_reason = "torque"
            return False
        pl = self.payload
        if pl is None:
            return True
        half = pl[2] if len(pl) > 2 else None
        Rt = sd.site_xmat[self.tcp].reshape(3, 3)
        p = sd.site_xpos[self.tcp]
        if not PL.envelope_ok(pl[0], pl[1], Rt, p, sd.xanchor[self.axis_jnt][:2], half):
            self.last_reason = "payload envelope"
            return False
        if PL.GRIP_RULE and self.held is not None:
            if not PL.grip_ok_box(pl[0], pl[1], Rt, self.grip_gain * self.grip_level, half):
                self.last_reason = "suction grip"
                return False
        return True

    def _names(self, pair):
        """Names of a geom pair, for the failure reason."""
        # a geom name lookup costs more than a whole validity check, so the names are cached
        cache = self.__dict__.setdefault("_name_cache", {})
        out = []
        for g in pair:
            g = int(g)
            nm = cache.get(g)
            if nm is None:
                nm = cache[g] = self.m.geom(g).name or f"geom{g}"
            out.append(nm)
        return " / ".join(out)

    def edge_ok(self, q0, q1, res: float = RES) -> bool:
        """True when every point of the straight joint segment from q0 to q1
        (q0 excluded) is valid, checked so that no point moves more than res (m)
        between two checks."""
        q0 = np.asarray(q0, float)
        dq = np.asarray(q1, float) - q0
        n = max(1, int(math.ceil(float(np.abs(dq) @ REACH_W) / res)))
        for k in _bisect_order(n):
            if not self.ok(q0 + dq * (k / n)):
                return False
        return True

    def drive_ok(self, q, x0: float, x1: float, y: float, step: float = 0.03) -> bool:
        """True when the arm at q stays valid while the base drives from x0 to
        x1 at y (m), checked every step (m). A base pose set before is restored after."""
        saved = self.base
        n = max(1, int(math.ceil(abs(x1 - x0) / step)))
        try:
            for x in np.linspace(x0, x1, n + 1):
                self.set_base(x, y)
                if not self.ok(q):
                    self.last_reason = f"drive at x {x:.2f}: {self.last_reason}"
                    return False
        finally:
            if saved is not None:
                self.set_base(*saved)
        return True

    # ------------------------------------------------------------ IK
    def _solve(self, pos, mat, q0, iters=120, tol_pos=2e-4, tol_rot=2e-3, damping=0.03):
        """Damped least-squares IK from q0. Returns (q, (position error in m,
        rotation error in rad))."""
        m, sd = self.m, self.sd
        q = np.clip(np.asarray(q0, float).copy(), self.lo, self.hi)
        err = (math.inf, math.inf)
        lam = damping**2 * np.eye(6)
        for _ in range(iters):
            sd.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, sd)
            mujoco.mj_comPos(m, sd)
            x = sd.site_xpos[self.tcp]
            R = sd.site_xmat[self.tcp].reshape(3, 3)
            ep = pos - x
            er = rot_error(mat, R)
            err = (float(np.linalg.norm(ep)), float(np.linalg.norm(er)))
            if err[0] < tol_pos and err[1] < tol_rot:
                break
            mujoco.mj_jacSite(m, sd, self.jacp, self.jacr, self.tcp)
            J = np.vstack([self.jacp[:, self.dadr], self.jacr[:, self.dadr]])
            dq = J.T @ np.linalg.solve(J @ J.T + lam, np.concatenate([ep, er]))
            nrm = np.linalg.norm(dq)
            if nrm > 0.25:
                dq *= 0.25 / nrm
            q = np.clip(q + dq, self.lo, self.hi)
        return q, err

    def project_tilt(self, q, iters: int = 8):
        """Turn the wrist joints of q so that the plate normal points along the
        tilt reference (roll about the normal stays free)."""
        if self.tilt is None:
            return q
        m, sd = self.m, self.sd
        q = np.asarray(q, float).copy()
        n_ref = self.tilt[0]
        wd = self.dadr[3:]
        for _ in range(iters):
            sd.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, sd)
            mujoco.mj_comPos(m, sd)
            z = sd.site_xmat[self.tcp].reshape(3, 3)[:, 2]
            e = np.cross(z, n_ref)
            if np.linalg.norm(e) < 1e-3 and z @ n_ref > 0:
                break
            if z @ n_ref < 0 and np.linalg.norm(e) < 1e-6:
                e = np.cross(z, np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0]))
            mujoco.mj_jacSite(m, sd, self.jacp, self.jacr, self.tcp)
            J = self.jacr[:, wd]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), e)
            nrm = np.linalg.norm(dq)
            if nrm > 0.5:
                dq *= 0.5 / nrm
            q[3:] = np.clip(q[3:] + dq, self.lo[3:], self.hi[3:])
        return q

    def ik(self, pos, mat, seeds, family=None, n_keep: int = 4):
        """Distinct valid IK solutions for TCP pose (pos, mat) from the seeds,
        lowest torque ratio first, at most n_keep. family(q), when given,
        keeps only the solutions of one arm branch."""
        pos = np.asarray(pos, float)
        mat = np.asarray(mat, float).reshape(3, 3)
        sols, seen = [], []
        self.ik_reasons = []
        for s in seeds:
            q, err = self._solve(pos, mat, s)
            if err[0] > 1e-3 or err[1] > 1e-2:
                continue
            if family is not None and not family(q):
                continue
            if any(np.max(np.abs(wrap(q - s2))) < 0.05 for s2 in seen):
                continue
            seen.append(q.copy())
            if not self.ok(q):
                self.ik_reasons.append(self.last_reason)
                continue
            sols.append((self.torque_ratio(q), q.copy()))
        sols.sort(key=lambda x: x[0])
        if not sols:
            self.last_reason = ", ".join(sorted(set(self.ik_reasons))) or "no IK solution"
        return [q for _, q in sols[:n_keep]]

    def line(self, q0, pos, mat, step: float = 0.01, max_dq: float = 0.25):
        """Straight TCP line (orientation slerp) from q0 to (pos, mat), IK every
        step (m). Every point must be valid and no joint may move more than
        max_dq (rad) between two points. Returns the joint path or None."""
        q0 = np.asarray(q0, float)
        p0, R0 = self.tcp_pose(q0)
        p1 = np.asarray(pos, float)
        R1 = np.asarray(mat, float).reshape(3, 3)
        rv = rot_error(R1, R0)
        ang = float(np.linalg.norm(rv))
        n = int(max(2, math.ceil(float(np.linalg.norm(p1 - p0)) / step), math.ceil(ang / 0.05)))
        path = [q0]
        q = q0
        quat = np.zeros(4)
        Rk = np.zeros(9)
        for k in range(1, n + 1):
            s = k / n
            mujoco.mju_axisAngle2Quat(quat, rv / (ang + 1e-12), ang * s)
            mujoco.mju_quat2Mat(Rk, quat)
            qn, err = self._solve(p0 + (p1 - p0) * s, Rk.reshape(3, 3) @ R0, q, iters=200)
            if err[0] > 1e-3 or err[1] > 1e-2:
                self.last_reason = "line IK"
                return None
            if np.max(np.abs(qn - q)) > max_dq:
                self.last_reason = "line joint jump"
                return None
            if not self.ok(qn):
                return None
            path.append(qn)
            q = qn
        return np.array(path)


def path_duration(world: ArmWorld, pts, speed: float, n: int = 80) -> float:
    """Shortest minimum-jerk duration (s) of the spline RobotController.move_path
    builds from pts, so that no corner of the carried bag (or the TCP when no
    bag is held) moves faster than speed (m/s). The joint speed limit of the
    controller still applies on top."""
    pts = np.asarray(pts, float)
    if len(pts) == 2:
        Q = pts[0] + (pts[1] - pts[0]) * np.linspace(0.0, 1.0, n)[:, None]
    else:
        Q = CubicSpline(np.linspace(0.0, 1.0, len(pts)), pts, axis=0)(np.linspace(0.0, 1.0, n))
    sd = world.sd
    corners = None
    if world.held is not None:
        bid = world.held[0]
        g = world._col_geoms(bid)
        ext = np.max(world.m.geom_size[g], axis=0) if len(g) else np.zeros(3)
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * ext
    prev = None
    vmax = 0.0
    for q in Q:
        world.fk(q)
        if corners is None:
            P = sd.site_xpos[world.tcp][None, :].copy()
        else:
            bid = world.held[0]
            P = sd.xpos[bid] + corners @ sd.xmat[bid].reshape(3, 3).T
        if prev is not None:
            vmax = max(vmax, float(np.max(np.linalg.norm(P - prev, axis=1))) * (n - 1))
        prev = P
    return 1.875 * vmax / speed


def dynamic_ratio(world: ArmWorld, pts, duration: float, n: int = 60) -> float:
    """Peak ratio of motor torque to the joint limit along the move that
    RobotController.move_path (or move_joints for two points) runs from pts in
    `duration` (s) with the minimum-jerk time law. The torque is the full inverse
    dynamics of the arm and gripper (mj_rne with velocities and
    accelerations), plus the joint armature and damping, plus the payload of
    world.setup as a point mass at its CoM (weight and inertial force). Call it
    with the world set up for the move (held bag, payload)."""
    pts = np.asarray(pts, float)
    m, sd = world.m, world.sd
    taus = np.linspace(0.0, 1.0, n)
    s, ds, dds = min_jerk(taus)
    sdot, sddot = ds / duration, dds / duration**2
    if len(pts) == 2:
        q = pts[0] + (pts[1] - pts[0]) * s[:, None]
        qs = np.broadcast_to(pts[1] - pts[0], q.shape)
        qss = np.zeros_like(q)
    else:
        sp = CubicSpline(np.linspace(0.0, 1.0, len(pts)), pts, axis=0)
        q, qs, qss = sp(s), sp(s, 1), sp(s, 2)
    qd = qs * sdot[:, None]
    qdd = qss * (sdot**2)[:, None] + qs * sddot[:, None]
    arm = world.dadr
    arm_armature = m.dof_armature[arm]
    arm_damping = m.dof_damping[arm]
    tau_full = np.zeros(m.nv)
    tau = np.zeros((n, 6))
    pts_com, jacs = [], []
    pl = world.payload
    for k in range(n):
        world.fk(q[k])
        sd.qvel[:] = 0.0
        sd.qacc[:] = 0.0
        sd.qvel[arm] = qd[k]
        sd.qacc[arm] = qdd[k]
        mujoco.mj_comPos(m, sd)
        mujoco.mj_comVel(m, sd)
        mujoco.mj_rne(m, sd, 1, tau_full)
        tau[k] = tau_full[arm] + arm_armature * qdd[k] + arm_damping * qd[k]
        if pl is not None:
            R = sd.site_xmat[world.tcp].reshape(3, 3)
            p = sd.site_xpos[world.tcp] + R @ np.asarray(pl[1], float)
            mujoco.mj_jac(m, sd, world.jacp, None, p, world.suction)
            pts_com.append(p.copy())
            jacs.append(world.jacp[:, arm].copy())
    sd.qvel[:] = 0.0
    sd.qacc[:] = 0.0
    if pl is not None:
        t = taus * duration
        acc = np.gradient(np.gradient(np.array(pts_com), t, axis=0), t, axis=0)
        for k in range(n):
            f = pl[0] * (acc[k] + np.array([0.0, 0.0, GRAV]))
            tau[k] += jacs[k].T @ f
    return float(np.max(np.abs(tau) / world.limit))


def stretch_for_dynamics(
    world: ArmWorld, pts, duration: float, frac: float = DYN_FRAC, grow: float = 1.2, max_iter: int = 10
) -> float:
    """Smallest tested duration (duration times grow^k) at which the
    inverse-dynamics torque stays under frac of every joint limit. If none
    of the max_iter tested durations does, it returns duration times
    grow^max_iter."""
    T = float(duration)
    for _ in range(max_iter):
        if dynamic_ratio(world, pts, T) <= frac:
            return T
        T *= grow
    return T


def carry_tilt(mat):
    """Plate normal limits while a bag hangs on a plate gripped at mat: the
    tilt argument of ArmWorld.setup (reference normal, cone angle in rad,
    largest downward tilt in rad or None). A top grip keeps TOP_TILT, a side
    grip SIDE_CONE and SIDE_DOWN."""
    n = np.asarray(mat, float)[:, 2]
    if abs(n[2]) > 0.7:
        return (n, TOP_TILT, None)
    return (n, SIDE_CONE, SIDE_DOWN)


_BISECT = {}


def _bisect_order(n):
    """Indices 1..n, n first, then midpoints first (early exit on a blocked edge)."""
    o = _BISECT.get(n)
    if o is not None:
        return o
    out = [n]
    queue = [(0, n)]
    while queue:
        a, b = queue.pop(0)
        if b - a < 2:
            continue
        c = (a + b) // 2
        out.append(c)
        queue.append((a, c))
        queue.append((c, b))
    _BISECT[n] = out
    return out


# ---------------------------------------------------------------------------
# RRT-Connect
# ---------------------------------------------------------------------------
@dataclass
class PlanResult:
    """Result of plan(): whether a path was found, its waypoints and how to
    run them, the failure reason, the validity checks, time (s) and tree
    nodes used, the weighted joint length (m) before and after smoothing,
    and which goal was reached with its 2 pi shift."""

    ok: bool
    path: np.ndarray | None = None  # waypoints for RobotController.move_path
    mode: str = ""  # "direct", "spline", "dense" or "segments" (the executor adds "line " for staged lines)
    reason: str = ""
    checks: int = 0
    time: float = 0.0
    nodes: int = 0
    raw_len: float = 0.0  # weighted length before shortcutting
    len: float = 0.0  # weighted length after smoothing
    goal_index: int = -1  # index into the goals passed to plan()
    goal_shift: np.ndarray | None = None  # 2 pi shifts applied to that goal
    info: dict = field(default_factory=dict)


class _Tree:
    """Search tree of RRT-Connect in joint space, with room for cap nodes."""

    def __init__(self, roots, cap=20000):
        roots = np.atleast_2d(np.asarray(roots, float))
        self.q = np.empty((cap, 6))
        self.parent = np.empty(cap, int)
        self.root = np.empty(cap, int)
        self.n = len(roots)
        self.q[: self.n] = roots
        self.parent[: self.n] = -1
        self.root[: self.n] = np.arange(self.n)

    def nearest(self, q):
        d = (np.abs(self.q[: self.n] - q) * REACH_W) ** 2
        return int(np.argmin(d.sum(axis=1)))

    def add(self, q, parent):
        if self.n >= len(self.q):
            raise MemoryError
        i = self.n
        self.q[i] = q
        self.parent[i] = parent
        self.root[i] = self.root[parent]
        self.n += 1
        return i

    def branch(self, i):
        out = []
        while i >= 0:
            out.append(self.q[i].copy())
            i = self.parent[i]
        return out  # from node i back to its root


def _weighted_l2(a, b):
    """Euclidean joint distance weighted by REACH_W (m)."""
    return float(np.sqrt((((b - a) * REACH_W) ** 2).sum()))


def unwrap_near(q, ref, lo, hi):
    """The 2 pi copy of each joint of q nearest to ref, inside the limits."""
    q = np.asarray(q, float).copy()
    for j in range(len(q)):
        c = ref[j] + wrap(q[j] - ref[j])
        if lo[j] <= c <= hi[j]:
            q[j] = c
    return q


def plan(
    world: ArmWorld,
    q_start,
    goals,
    seed: int = 0,
    max_checks: int = MAX_CHECKS,
    time_limit: float | None = TIME_LIMIT,
    step: float = 0.35,
    box_margin: float = 1.2,
    shortcut_iters: int = 80,
    smooth_iters: int = 12,
) -> PlanResult:
    """Path from q_start to any of the goal configurations under the current
    world.setup(). Deterministic for a given seed while the check budget, not
    the optional wall-clock cap, ends the search.

    max_checks: validity check budget. time_limit: optional wall-clock cap
    (s). step: RRT extension step (weighted joint distance, m). box_margin:
    margin (rad) of the sampling box around start and goals. shortcut_iters
    and smooth_iters: passes of path shortening and corner smoothing.
    Returns a PlanResult.
    """
    t0 = time.perf_counter()
    c0 = world.n_checks
    rng = np.random.default_rng(seed)
    q_start = np.asarray(q_start, float)
    res = PlanResult(ok=False)

    def done(r: PlanResult):
        r.checks = world.n_checks - c0
        r.time = time.perf_counter() - t0
        return r

    if not world.ok(q_start):
        res.reason = f"start invalid ({world.last_reason})"
        return done(res)
    gl, gi, gs = [], [], []
    for i, g0 in enumerate(goals):
        g0 = np.asarray(g0, float)
        g = unwrap_near(g0, q_start, world.lo, world.hi)
        if world.ok(g):
            gl.append(g)
            gi.append(i)
            gs.append(g - g0)
    if not gl:
        res.reason = f"no valid goal ({world.last_reason})"
        return done(res)
    order = sorted(range(len(gl)), key=lambda i: _weighted_l2(q_start, gl[i]))
    gl = [gl[i] for i in order]
    gi = [gi[i] for i in order]
    gs = [gs[i] for i in order]

    def set_goal(r: PlanResult, j: int):
        r.goal_index = gi[j]
        r.goal_shift = gs[j]

    def over_budget():
        if world.n_checks - c0 > max_checks:
            return True
        return time_limit is not None and time.perf_counter() - t0 > time_limit

    # straight joint move first
    for i, g in enumerate(gl):
        if world.edge_ok(q_start, g):
            res.ok, res.mode = True, "direct"
            set_goal(res, i)
            res.path = np.array([q_start, g])
            res.raw_len = res.len = wdist(q_start, g)
            return done(res)
        if over_budget():
            break

    allq = np.vstack([q_start[None, :], np.array(gl)])
    lo = np.maximum(world.lo, allq.min(axis=0) - box_margin)
    hi = np.minimum(world.hi, allq.max(axis=0) + box_margin)
    ta, tb = _Tree(q_start), _Tree(gl)
    a_is_start = True
    path = None
    trapped, advanced, reached = 0, 1, 2

    def extend(tree, q_t):
        i = tree.nearest(q_t)
        qn = tree.q[i]
        d = _weighted_l2(qn, q_t)
        if d <= step:
            q_new, status = q_t, reached
        else:
            q_new, status = qn + (q_t - qn) * (step / d), advanced
        if not world.edge_ok(qn, q_new):
            return trapped, -1
        return status, tree.add(q_new, i)

    try:
        while not over_budget():
            q_rand = rng.uniform(lo, hi)
            if world.tilt is not None:
                q_rand = world.project_tilt(q_rand)
            st, ia = extend(ta, q_rand)
            if st == trapped:
                ta, tb, a_is_start = tb, ta, not a_is_start
                continue
            q_new = ta.q[ia].copy()
            while True:
                st2, ib = extend(tb, q_new)
                if st2 != advanced or over_budget():
                    break
            if st2 == reached:
                pa, pb = ta.branch(ia), tb.branch(ib)
                if a_is_start:
                    path = pa[::-1] + pb[1:]
                    set_goal(res, int(tb.root[ib]))
                else:
                    path = pb[::-1] + pa[1:]
                    set_goal(res, int(ta.root[ia]))
                break
            ta, tb, a_is_start = tb, ta, not a_is_start
    except MemoryError:
        pass
    res.nodes = ta.n + tb.n
    if path is None:
        res.reason = "no path within budget"
        return done(res)
    path = [np.asarray(p, float) for p in path]
    res.raw_len = _poly_len(path)
    path = shortcut(world, path, rng, shortcut_iters, over_budget)
    pts = smooth(world, path, smooth_iters)
    mode, out = executable(world, path, pts)
    res.ok, res.mode, res.path = True, mode, out
    res.len = _poly_len(list(out))
    return done(res)


def _poly_len(path):
    """Weighted joint length of a polyline (m)."""
    return float(sum(wdist(a, b) for a, b in zip(path[:-1], path[1:])))


def shortcut(world: ArmWorld, path, rng, iters: int, over_budget=lambda: False):
    """Shorten a joint path: iters random partial shortcuts (while
    over_budget() is false), then a greedy pass over the vertices. Returns
    the new list of waypoints."""
    path = [np.asarray(p, float) for p in path]
    for _ in range(iters):
        if len(path) < 3 or over_budget():
            break
        seg = np.array([wdist(a, b) for a, b in zip(path[:-1], path[1:])])
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        u1, u2 = np.sort(rng.uniform(0.0, cum[-1], 2))
        i1 = int(np.searchsorted(cum, u1, side="right") - 1)
        i2 = int(np.searchsorted(cum, u2, side="right") - 1)
        i1, i2 = min(i1, len(seg) - 1), min(i2, len(seg) - 1)
        if i1 == i2:
            continue
        p1 = path[i1] + (path[i1 + 1] - path[i1]) * ((u1 - cum[i1]) / max(seg[i1], 1e-12))
        p2 = path[i2] + (path[i2 + 1] - path[i2]) * ((u2 - cum[i2]) / max(seg[i2], 1e-12))
        if world.edge_ok(p1, p2):
            path = path[: i1 + 1] + [p1, p2] + path[i2 + 1 :]
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not world.edge_ok(path[i], path[j]):
            j -= 1
        out.append(path[j])
        i = j
    # drop nearly repeated points
    clean = [out[0]]
    for p in out[1:]:
        if wdist(clean[-1], p) > 1e-4:
            clean.append(p)
    if len(clean) == 1:
        clean.append(out[-1])
    return clean


def densify(path, spacing: float):
    """Joint polyline with extra points, so that no edge is longer than
    spacing (weighted joint distance, m)."""
    out = [np.asarray(path[0], float)]
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(math.ceil(wdist(a, b) / spacing)))
        for k in range(1, n + 1):
            out.append(a + (b - a) * (k / n))
    return out


def smooth(world: ArmWorld, path, iters: int, spacing: float = 0.08):
    """Corner rounding of a densified path (see densify): move each inner
    point halfway to the mean of its neighbors when both new edges stay
    valid, for at most iters passes."""
    if len(path) <= 2:
        return [np.asarray(p, float) for p in path]
    pts = densify(path, spacing)
    for _ in range(iters):
        moved = False
        for i in range(1, len(pts) - 1):
            cand = pts[i] + 0.5 * (0.5 * (pts[i - 1] + pts[i + 1]) - pts[i])
            if wdist(cand, pts[i]) < 2e-3:
                continue
            if world.edge_ok(pts[i - 1], cand) and world.edge_ok(cand, pts[i + 1]):
                pts[i] = cand
                moved = True
        if not moved:
            break
    return pts


def spline_ok(world: ArmWorld, pts) -> bool:
    """True when the exact spline RobotController.move_path builds from pts is valid."""
    pts = np.asarray(pts, float)
    if len(pts) == 2:
        return world.edge_ok(pts[0], pts[1])
    sp = CubicSpline(np.linspace(0.0, 1.0, len(pts)), pts, axis=0)
    n = int(math.ceil(1.3 * _poly_len(list(pts)) / RES)) + 2
    Q = sp(np.linspace(0.0, 1.0, n))
    return all(world.ok(q) for q in Q[1:-1])


def executable(world: ArmWorld, poly, pts):
    """The waypoints to execute and how, as (mode, waypoints): the smoothed
    points if their spline is clear ("spline"), else a dense copy of the
    shortcut polyline ("dense"), else the polyline itself as separate
    straight joint moves ("segments", each edge already checked)."""
    if spline_ok(world, pts):
        return "spline", np.asarray(pts)
    dense = densify(poly, 0.02)
    if spline_ok(world, dense):
        return "dense", np.asarray(dense)
    return "segments", np.asarray(poly)
