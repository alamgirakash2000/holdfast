"""Exact checks of the placement search (holdfast.planners.core.search).

- OracleArmChecker: the arm check of heightmap.ArmChecker (IK at the exact
  grip pose with the base at its stand pose in the real hold, torque under
  90% of every limit, pose_ok, the arm clear of the bags in the heightmap and
  of the carried bag, at the final pose and at the carry pose). The slot part
  follows the rules of heightmap.ArmChecker exactly, as the executor does:
  the final pose holds no bag weight, the carry pose takes the worst center
  of mass in the bag box (which covers the true one), the payload envelope
  and the grip rule apply, and the end of the push is checked with the
  baggage gripper. With the L1 extras it also checks the lift from the
  feeder pad exactly, under the same loaded rules. The carry pose and the
  lift are the two poses where heavy side grips can exceed the wrist 1
  torque limit in the executor. With
  pick_cache on, the result of the lift check is kept per bag, grip and
  base stand offset, because the lift at the belt end does not depend on
  the slot.
- headroom_ok: the rule of the executor that the carried bag top stays 3 cm
  under the ceiling (a bag is carried 2.5 cm over its support).
- SettleChecker: a short physics settle of the new bag with its neighbors,
  to catch supports that do not hold (top-layer bags on the curved liner).
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from holdfast.planners import heightmap as P
from holdfast.robot import payload as PL
from holdfast.robot import reach as R
from holdfast.sim.scene import PAD_TOP

CARRY_LIFT = 0.025  # the executor carries a bag this far over its support
CEIL_MARGIN = 0.03  # carried bag top under the ceiling (the ceiling margin of the executor)
PICK_LIFT = 0.03  # lift of the executor over the pad


def headroom_ok(zb, h, carry_bottom, C):
    """The headroom rule of the executor, for numbers or arrays in meters.

    The carried bag top, max(carry_bottom, zb + 2.5 cm) + h, must stay at
    least 3 cm under the ceiling height C."""
    top = np.maximum(np.asarray(carry_bottom, float), np.asarray(zb, float) + CARRY_LIFT) + h
    return top <= C - CEIL_MARGIN + 1e-9


class OracleArmChecker(P.ArmChecker):
    """heightmap.ArmChecker with an optional true center of mass and an exact
    check of the lift from the feeder pad (the L1 extras)."""

    def __init__(self, hold_name, table, max_checks=12, extras=False):
        """table: the reach table of the hold. max_checks: exact checks per bag. extras: True for the L1 extras."""
        super().__init__(hold_name, table, max_checks=max_checks)
        self.extras = extras
        self.hw_pad = float(self.w.hold.half_width_at(PAD_TOP))
        self.n_pick_fail = 0
        # lift check results by pick key (None = off, every slot checks the lift again)
        self.pick_cache = None
        self.n_pick_cached = 0

    def _ik(self, pos, mat, seeds):
        rc = self.rc
        for qs in seeds:
            q, err = rc._ik_solve(pos, mat, qs, 80, 2e-4, 2e-3, 0.03)
            if err[0] > 1e-3 or err[1] > 1e-2:
                continue
            yield q

    def _torque_ok(self, q, mass, com):
        rc = self.rc
        ratio = np.max(np.abs(rc.static_torque(q, mass, com)) / rc.torque_limit)
        return ratio <= R.TORQUE_FRAC

    def pick_key(self, face, by, tcp_carry, mass, com, size, vacuum=None):
        """What the lift check at the belt end depends on: the grip face, the
        bag (size in its pose, mass, center of mass in the tool frame) and the
        base stand offset (base y, carry TCP x relative to the base, and the
        pick y relative to the base). The slot itself does not enter, so all
        slots with the same key share one lift check. The vacuum share of the
        bag material joins the key when it is given (the contact area follows
        from the face and the size)."""
        fname = "side" if face in ("side", 0) else "top"
        ey = size[1]
        y_pick = float(np.clip(tcp_carry[1], -(self.hw_pad - ey / 2 - 0.03), self.hw_pad - ey / 2 - 0.03))
        return (
            fname,
            tuple(round(float(v), 4) for v in size),
            round(float(mass), 4),
            tuple(round(float(v), 4) for v in com),
            round(float(by), 4),
            round(float(tcp_carry[0]), 4),
            round(y_pick - float(by), 4),
        ) + (() if vacuum is None else (round(float(vacuum), 4),))

    def _loaded_ok(self, q, mass, com, com_half, vacuum=None):
        """Rules for a pose that holds the bag, without the bag collision
        test: the torque bound over the CoM box, pose_ok, the payload envelope
        and the grip rule (as heightmap.ArmChecker._pose_clear)."""
        rc = self.rc
        ratio = np.max(rc.static_torque_bound(q, mass, com, com_half) / rc.torque_limit)
        if ratio > R.TORQUE_FRAC:
            return False
        if not rc.pose_ok(q, self.H, R.CEILING_MARGIN)[0]:
            return False
        sd = rc._scratch
        Rt = sd.site_xmat[rc.tcp_site].reshape(3, 3)
        pt = sd.site_xpos[rc.tcp_site]
        axis = sd.xanchor[rc.arm_joint_ids[0]]
        if not PL.envelope_ok(mass, com, Rt, pt, axis[:2], com_half):
            return False
        if PL.GRIP_RULE:
            vac = PL.PLAN_VACUUM if vacuum is None else float(vacuum)
            force = float(rc.model.actuator_gainprm[rc.suction_act, 0]) * vac
            if not PL.grip_ok_box(mass, com, Rt, force, com_half):
                return False
        return True

    def pick_ok(self, face, by, tcp_carry, mat, mass, com, q_seed, size, com_half=None, vacuum=None):
        """Exact IK and torque at the lift pose over the pad, for one of the
        pick offsets the executor may use. The base stands deep in the hold
        (no end wall nearby), the bag on the pad in the same pose relative to
        the base as at the carry pose, 3 cm over the pad top."""
        rc = self.rc
        fname = "side" if face in ("side", 0) else "top"
        tcp_rel = P.grip_geometry(face, size)[1]
        ey = size[1]
        y_pick = float(np.clip(tcp_carry[1], -(self.hw_pad - ey / 2 - 0.03), self.hw_pad - ey / 2 - 0.03))
        rc.data.qpos[rc.base_qadr] = np.array([R.WORLD_X, by, 0.0]) - rc.base_pose0
        offs = [(float(tcp_carry[0]) + d, y_pick - by) for d in P.PICK_DX]
        for dx, dy in offs:
            pos = np.array([R.WORLD_X + dx, by + dy, PAD_TOP + tcp_rel[2] + PICK_LIFT])
            seeds = [q_seed] + R.branch_seeds(self.table.seeds[fname], dx, dy)
            for q in self._ik(pos, mat, seeds):
                if not R.in_family(q, dx, dy):
                    continue
                if com_half is not None:
                    if not self._loaded_ok(q, mass, com, com_half, vacuum):
                        continue
                    return True
                if not self._torque_ok(q, mass, com):
                    continue
                if not rc.pose_ok(q, self.H, R.CEILING_MARGIN)[0]:
                    continue
                return True
        self.n_pick_fail += 1
        return False

    def clear_exact(self, sm, face, bx, by, size, bottom_center, mass, carry_bottom=None, vacuum=None):
        """heightmap.ArmChecker.clear step by step, and with the L1 extras the
        lift from the feeder pad under the same loaded rules. Without the
        extras it is exactly heightmap.ArmChecker.clear. vacuum is the vacuum
        share of the bag (heightmap.plan_vacuum), scaled by the plate area on
        the face as in heightmap.ArmChecker.clear."""
        if self.n_checks >= self.max_checks:
            return False
        if not self.extras:
            return P.ArmChecker.clear(self, sm, face, bx, by, size, bottom_center, mass, carry_bottom, vacuum=vacuum)
        rc = self.rc
        mat, tcp_rel, com = P.grip_geometry(face, size)
        vac = (PL.PLAN_VACUUM if vacuum is None else float(vacuum)) * PL.contact_frac(mat, tcp_rel, size)
        com_half = PL.com_half_tool(mat, size)
        tcp = np.asarray(bottom_center, float) + tcp_rel
        b0 = np.asarray(bottom_center, float)
        lift = (carry_bottom if carry_bottom is not None else b0[2] + 0.025) - b0[2]
        shift = np.array([-P.PUSH, 0.0, lift])
        tcp_c = tcp + shift - np.array([bx, 0.0, 0.0])  # carry TCP relative to the base x
        key = None
        if self.pick_cache is not None:
            key = self.pick_key(face, by, tcp_c, mass, com, size, vacuum)
            if self.pick_cache.get(key) is False:
                # this lift already failed for the same bag, grip and stand offset,
                # so the slot fails without using a check of the budget
                self.n_pick_cached += 1
                return False
        self.n_checks += 1
        lift_failed = False
        rc.data.qpos[rc.base_qadr] = np.array([bx, by, 0.0]) - rc.base_pose0
        fname = "side" if face in ("side", 0) else "top"
        dx, dy = tcp[0] - bx, tcp[1] - by
        seeds = []
        q0 = self.table.seed_at(fname, by, dx, dy, tcp[2])
        if q0 is not None:
            seeds.append(q0)
        seeds += R.branch_seeds(self.table.seeds[fname], dx, dy)
        ex, ey, ez = size
        box_lo = b0 + np.array([-ex / 2, -ey / 2, 0.0])
        box_hi = b0 + np.array([ex / 2, ey / 2, ez])
        seeds = [q for q in seeds if R.in_family(q, dx, dy)]
        push_end = None
        if PL.gripper_name() != "plate":
            from holdfast.sim.executor import OVERSHOOT

            push_end = np.array([OVERSHOOT, 0.0, 0.004])
        for qs in seeds:
            q, err = rc._ik_solve(tcp, mat, qs, 80, 2e-4, 2e-3, 0.03)
            if err[0] > 1e-3 or err[1] > 1e-2 or not R.in_family(q, dx, dy):
                continue
            rc.data.qpos[rc.base_qadr] = np.array([bx, by, 0.0]) - rc.base_pose0
            if not self._pose_clear(sm, q, 0.0, com, box_lo, box_hi):
                continue
            if push_end is not None:
                qe, erre = rc._ik_solve(tcp + push_end, mat, q, 80, 2e-4, 2e-3, 0.03)
                if erre[0] > 1e-3 or erre[1] > 1e-2 or not R.in_family(qe, dx, dy):
                    continue
                if not self._pose_clear(sm, qe, 0.0, com, box_lo, box_hi):
                    continue
            qc, errc = rc._ik_solve(tcp + shift, mat, q, 80, 2e-4, 2e-3, 0.03)
            if errc[0] > 1e-3 or errc[1] > 1e-2 or not R.in_family(qc, dx - P.PUSH, dy):
                continue
            if not self._pose_clear(sm, qc, mass, com, box_lo + shift, box_hi + shift, com_half, vac):
                continue
            if key is not None and self.pick_cache.get(key):
                return True
            ok = self.pick_ok(face, by, tcp_c, mat, mass, com, qc, size, com_half=com_half, vacuum=vac)
            rc.data.qpos[rc.base_qadr] = np.array([bx, by, 0.0]) - rc.base_pose0
            if not ok:
                lift_failed = True
                continue
            if key is not None:
                self.pick_cache[key] = True
            return True
        if key is not None and lift_failed:
            # every arm branch of this slot reached the lift and failed there
            self.pick_cache[key] = False
        self.n_fail += 1
        return False


# ---------------------------------------------------------------------- settle
class SettleChecker:
    """Short physics settle of a new bag with the bags around it.

    The scene holds the hold collision geometry and every placed bag whose x
    range comes within `pad` of the new bag, all as free bodies at their
    planned poses. After `seconds` the new bag must be within `max_disp` of
    its planned center and within `max_tilt` of its planned up axis. Only the
    new bag is judged: the neighbors were never settled at their planned
    poses, so they can move a little on their own (up to 15 cm in early
    tests, for tall bags and bags on the liner), and that is not the fault of
    the new bag.
    """

    def __init__(
        self, hold_name, bags_by_id, seconds=0.3, pad=0.35, max_disp=0.03, max_tilt=10.0, max_neighbor=math.inf
    ):
        """bags_by_id: BagSpec by bag id. seconds: settle time [s]. pad: x margin around the new bag
        for the neighbors [m]. max_disp [m] and max_tilt [deg]: limits for the new bag. max_neighbor:
        limit on the displacement of the neighbors [m], none by default."""
        from holdfast.hold.specs import HOLDS

        self.hold = HOLDS[hold_name]
        self.bags = bags_by_id
        self.seconds = seconds
        self.pad = pad
        self.max_disp = max_disp
        self.max_tilt = max_tilt
        self.max_neighbor = max_neighbor
        self.n_calls = 0
        self.n_fail = 0
        self.time = 0.0

    def ok(self, placed, rec):
        """Settle the new bag (record rec) with the placed bags near it and
        return True when it stays within the limits. placed: the records of
        the placed bags."""
        import time

        from holdfast.bags import add_bag, default_spec
        from holdfast.hold import add_hold

        t0 = time.perf_counter()
        self.n_calls += 1
        cx, sx = rec["center"][0], rec["size"][0]
        lo, hi = cx - sx / 2 - self.pad, cx + sx / 2 + self.pad
        near = [
            p for p in placed if p["center"][0] + p["size"][0] / 2 >= lo and p["center"][0] - p["size"][0] / 2 <= hi
        ]
        spec = default_spec("settle")
        add_hold(spec, self.hold, visual_detail=False, set_visual=False, n_lights=1)
        names = []
        quats = []
        for k, p in enumerate(near + [rec]):
            q = np.asarray(p["quat"], float) if "quat" in p else P.perm_quat(p["perm"])
            c = np.asarray(p["center"], float) + np.array([0.0, 0.0, 0.002])
            body = add_bag(spec, self.bags[p["id"]], f"S{k:03d}", pos=c, quat=q, visual=False)
            names.append(body.name)
            quats.append(q)
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        ids = np.array([model.body(n).id for n in names], dtype=int)
        p0 = data.xpos[ids].copy()
        z0 = data.xmat[ids].reshape(-1, 3, 3)[:, :, 2].copy()
        for _ in range(int(round(self.seconds / model.opt.timestep))):
            mujoco.mj_step(model, data)
        p1 = data.xpos[ids]
        z1 = data.xmat[ids].reshape(-1, 3, 3)[:, :, 2]
        disp = np.linalg.norm(p1 - p0, axis=1)
        tilt = np.degrees(np.arccos(np.clip(np.abs((z0 * z1).sum(axis=1)), -1.0, 1.0)))
        good = bool(
            np.all(np.isfinite(p1))
            and disp[-1] <= self.max_disp
            and tilt[-1] <= self.max_tilt
            and (disp[:-1].max() if len(near) else 0.0) <= self.max_neighbor
        )
        if not good:
            self.n_fail += 1
        self.time += time.perf_counter() - t0
        return good
