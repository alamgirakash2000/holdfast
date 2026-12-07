"""Placement heuristics on a 2.5D heightmap of the real curved hold section.

The section map covers 0 <= x <= section_length and the full width at the
ceiling. Columns outside the flat floor start at the height where the curved
side wall reaches them (from hold.half_width_at), so a bag can only use the
space above the wall. The walls flare outward, so a bag whose outer edge fits
at its bottom height fits at every higher level too.

Heuristics (function scores, lower score wins):
  HM        heightmap minimization (Wang and Hauser style)
  BLD       bottom first, then deep, then left
  DBL       deep first, then bottom, then left
  WALL      wall building in 0.6 m slices from the back wall
  EP        extreme points: corner slots first, then deepest-bottom-left
  EMS       best fit on empty maximal spaces: least height left over the bag
  FAR2NEAR  deepest feasible slot, then lowest, then from the side wall inward

Access models:
  top       open top, no access check
  side      bags enter from the door under the ceiling: slide in at the final
            height, or lift over the stack in front if it fits
  robot     side, plus the real robot: the base stands on free floor behind the
            load face (it may drive anywhere free, and stand up to 0.7 m
            further back), the arm must reach over the strip in front of
            the slot, and the reach table must accept the grip at the final pose
            and at the pre-push pose 7 cm closer to the door

The robot checks also apply the UR30 payload envelope and the foam plate grip
rule (holdfast.robot.payload), plan with the worst corner of the bag CoM box, and
check the final pose after the push without the bag weight. The grip rule
takes the vacuum the executor commands for the bag material
(payload.plan_vacuum, passed as `vacuum`).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import maximum_filter1d

from holdfast.hold.specs import HOLDS, HoldSpec
from holdfast.robot import payload as PL
from holdfast.robot.specs import BaseSpec

# Vacuum share the planner assumes for one bag (the grip rule): the vacuum
# the executor commands for its material. Callers pass plan_vacuum(bag) as
# `vacuum` to choose, robot_check and ArmChecker.clear.
plan_vacuum = PL.plan_vacuum

RES = 0.05
HEURISTICS = ["HM", "BLD", "DBL", "WALL", "FAR2NEAR"]
ACCESS = ["top", "side", "robot"]
PUSH = 0.07  # the executor places the bag this far short and pushes it home
LIFT_CLEAR = 0.05  # gap needed to carry a bag over a stack (m)
SETBACKS = (0, 2, 4, 6, 8, 10, 14)  # base stand positions behind the farthest one, in cells
BATCH = 48  # candidates checked against the robot per batch
from holdfast.sim.scene import PAD_TOP  # feeder pad top

PICK_DX = (0.0, 0.05, 0.10, 0.15)  # pick offsets the executor may use, along x
DECK_CLEAR = 0.33  # bags lower than this must stay clear of the deck front
# Top grip: the plate edge stays this far inside the far face of the bag (the
# face toward the end wall). The push ends OVERSHOOT (1 cm) past the final
# pose, so the baggage plate keeps 2 cm to the wall or to a taller bag in
# front. The smaller plate of the plate gripper keeps 1 cm.
TOP_EDGE_IN = {"plate": 0.01, "baggage": 0.03}


def window_max(x, w, axis):
    """Max over windows [i, i + w) along axis, for every start i."""
    n = x.shape[axis]
    out = maximum_filter1d(x, size=w, axis=axis, mode="nearest")
    sl = [slice(None)] * x.ndim
    sl[axis] = slice(w // 2, w // 2 + n - w + 1)
    return out[tuple(sl)]


def grip_geometry(face, size):
    """Plate orientation, TCP relative to the bag bottom center and the bag
    center of mass in the tool frame, for one grip of a bag of oriented size.

    Side grip: plate normal +x on the door-facing face, long plate side along
    the long side of the face, TCP at the face center but at most 0.25 m above
    the bag bottom, with the plate edge 15 mm over the support (a vertical
    grip offset does not change the gravity torque, and a low grip keeps the
    elbow off the ceiling).
    Top grip: plate down, turned and placed by top_grip.
    face is "side", "top" or the index 0 or 1, and size the oriented bag size
    (along x, y, z) in meters.
    """
    from holdfast.robot.control import tool_down_mat, tool_facing_mat

    ex, ey, ez = size
    hx, hy = PL.gripper_spec().plate_size  # plate of the active gripper (0.25 x 0.20 m for the plate gripper)
    if face in ("side", 0):
        up = [0.0, 1.0, 0.0] if ez >= ey else [0.0, 0.0, 1.0]
        mat = tool_facing_mat([1.0, 0.0, 0.0], up=up)
        half = hx / 2 if ez >= ey else hy / 2
        tcp = np.array([-ex / 2, 0.0, max(min(ez / 2, 0.25), half + 0.015)])
    else:
        along_x, tcp_x = top_grip(ex, ey)
        mat = tool_down_mat(0.0 if bool(along_x) else math.pi / 2)
        tcp = np.array([float(tcp_x), 0.0, ez])
    com_rel = np.array([-tcp[0], 0.0, ez / 2 - tcp[2]])
    return mat, tcp, mat.T @ com_rel


def top_grip(ex, ey):
    """Plate turn and TCP x of a top grip for the oriented bag size (ex, ey),
    for numbers or arrays. Returns (along_x, tcp_x): along_x is True when the
    long plate side lies along x (toward the end wall).

    The plate edge stays TOP_EDGE_IN inside the far face, so the TCP moves
    toward the door when the plate is longer than the bag. The plate gripper
    puts the long plate side along the long side of the face.
    The baggage gripper takes the turn (long side along x or along y) that
    puts more plate area on the face after this shift, and the long side of
    the face wins a tie. For a short bag this turns the short plate side
    toward the wall. The contact area rule (payload.contact_frac) then gives
    the smaller pull of a shifted plate."""
    hx, hy = PL.gripper_spec().plate_size
    name = PL.gripper_name()
    ex = np.asarray(ex, float)
    ey = np.asarray(ey, float)
    along = ex >= ey
    if name == "plate":
        half_x = np.where(along, hx / 2, hy / 2)
        return along, np.minimum(0.0, ex / 2 - half_x - TOP_EDGE_IN[name])
    inset = TOP_EDGE_IN[name]

    def place(lx, ly):
        tx = np.minimum(0.0, ex / 2 - lx / 2 - inset)
        ox = np.clip(np.minimum(ex / 2, tx + lx / 2) - np.maximum(-ex / 2, tx - lx / 2), 0.0, None)
        return tx, ox * np.minimum(ly, ey)

    tx_long, a_long = place(hx, hy)  # long side along x
    tx_short, a_short = place(hy, hx)  # long side along y
    a_def = np.where(along, a_long, a_short)
    a_alt = np.where(along, a_short, a_long)
    along = np.where(a_alt > a_def + 1e-9, ~along, along)
    return along, np.where(along, tx_long, tx_short)


class ArmChecker:
    """Exact arm check for a chosen slot: IK at the exact grip pose with the
    base at the real stand pose in the real hold (so the end wall, walls and
    ceiling count), the torque limit with the real bag, and the bounding box
    of every arm geom against the bags in the heightmap."""

    def __init__(self, hold_name, table, max_checks=12):
        """hold_name: hold name. table: the reach table of the hold (IK seeds). max_checks: exact checks per bag."""
        from holdfast.robot.reach import ReachWorld

        self.w = ReachWorld(hold_name)
        self.rc = self.w.rc
        self.table = table
        self.H = self.w.ceiling
        self.max_checks = max_checks
        m = self.rc.model
        self.g = np.array(self.rc.arm_geoms)
        self.gtype = m.geom_type[self.g]
        self.gsize = m.geom_size[self.g]
        grip_bodies = {self.rc.suction_body, int(m.body_parentid[self.rc.suction_body])}
        self.not_grip = np.array([m.geom_bodyid[g] not in grip_bodies for g in self.g])
        self.n_checks = 0
        self.n_fail = 0

    def _boxes(self, sd):
        import mujoco

        pos = sd.geom_xpos[self.g]
        R = sd.geom_xmat[self.g].reshape(-1, 3, 3)
        sz = self.gsize
        half = np.abs(R) @ sz[:, :, None]
        half = half[:, :, 0]
        ax = np.abs(R[:, :, 2])
        rad = sz[:, 0:1]
        cyl = self.gtype == mujoco.mjtGeom.mjGEOM_CYLINDER
        cap = self.gtype == mujoco.mjtGeom.mjGEOM_CAPSULE
        sph = self.gtype == mujoco.mjtGeom.mjGEOM_SPHERE
        half[cyl] = (ax * sz[:, 1:2] + rad * np.sqrt(np.clip(1 - ax * ax, 0, 1)))[cyl]
        half[cap] = (ax * sz[:, 1:2] + rad)[cap]
        half[sph] = np.repeat(rad, 3, axis=1)[sph]
        return pos - half, pos + half

    def _hits_bags(self, sm, sd, margin=0.005):
        lo, hi = self._boxes(sd)
        Hb = sm.bag_heights()
        r = sm.res
        i0 = np.clip(np.floor((lo[:, 0] + margin) / r).astype(int), 0, sm.nx)
        i1 = np.clip(np.ceil((hi[:, 0] - margin) / r).astype(int), 0, sm.nx)
        j0 = np.clip(np.floor((lo[:, 1] + margin - sm.y0) / r).astype(int), 0, sm.ny)
        j1 = np.clip(np.ceil((hi[:, 1] - margin - sm.y0) / r).astype(int), 0, sm.ny)
        for k in range(len(self.g)):
            if i1[k] <= i0[k] or j1[k] <= j0[k]:
                continue
            if Hb[i0[k] : i1[k], j0[k] : j1[k]].max() > lo[k, 2] + margin:
                return True
        return False

    def _hits_box(self, sd, lo_box, hi_box, margin=0.005):
        """True if an arm geom (not the gripper) overlaps the carried bag box."""
        lo, hi = self._boxes(sd)
        lo, hi = lo[self.not_grip], hi[self.not_grip]
        sep = (hi < lo_box[None, :] + margin) | (lo > hi_box[None, :] - margin)
        return bool((~sep.any(axis=1)).any())

    def _pose_clear(self, sm, q, mass, com, box_lo, box_hi, com_half=None, vacuum=None):
        """The torque check takes the worst CoM in the box, and a loaded pose
        must also pass the payload envelope and the grip rule at the planning
        vacuum, the vacuum share of the bag (payload.plan_vacuum, None for
        PL.PLAN_VACUUM)."""
        from holdfast.robot import reach as R

        rc = self.rc
        half = (0.0, 0.0, 0.0) if com_half is None else com_half
        ratio = np.max(rc.static_torque_bound(q, mass, com, half) / rc.torque_limit)
        if ratio > R.TORQUE_FRAC:
            return False
        if not rc.pose_ok(q, self.H, R.CEILING_MARGIN)[0]:
            return False
        sd = rc._scratch
        if mass:
            Rt = sd.site_xmat[rc.tcp_site].reshape(3, 3)
            p = sd.site_xpos[rc.tcp_site]
            axis = sd.xanchor[rc.arm_joint_ids[0]]
            if not PL.envelope_ok(mass, com, Rt, p, axis[:2], com_half):
                return False
            if PL.GRIP_RULE:
                vac = PL.PLAN_VACUUM if vacuum is None else float(vacuum)
                force = float(rc.model.actuator_gainprm[rc.suction_act, 0]) * vac
                if not PL.grip_ok_box(mass, com, Rt, force, com_half):
                    return False
        if self._hits_bags(sm, sd) or self._hits_box(sd, box_lo, box_hi):
            return False
        return True

    def clear(self, sm, face, bx, by, size, bottom_center, mass, carry_bottom=None, vacuum=None):
        """True if some arm branch holds the bag cleanly at its final pose and
        at its carry pose (PUSH closer to the door, at the carry height).
        The final pose holds no bag weight (it went to the support before the
        push) and the carry pose holds all of it, with the CoM anywhere in the
        CoM box. With the baggage gripper the end of the push (OVERSHOOT past
        the final pose) must be clear as well. vacuum is the vacuum share of
        the bag for the grip rule (payload.plan_vacuum, None for
        PL.PLAN_VACUUM). It is scaled by the plate area on the bag face
        (contact_frac), so the pull equals the executor command
        payload.grip_level."""
        from holdfast.robot import reach as R

        if self.n_checks >= self.max_checks:
            return False
        self.n_checks += 1
        rc = self.rc
        mat, tcp_rel, com = grip_geometry(face, size)
        com_half = PL.com_half_tool(mat, size)
        vacuum = (PL.PLAN_VACUUM if vacuum is None else float(vacuum)) * PL.contact_frac(mat, tcp_rel, size)
        tcp = np.asarray(bottom_center, float) + tcp_rel
        rc.data.qpos[rc.base_qadr] = np.array([bx, by, 0.0]) - rc.base_pose0
        fname = "side" if face in ("side", 0) else "top"
        dx, dy = tcp[0] - bx, tcp[1] - by
        seeds = []
        q0 = self.table.seed_at(fname, by, dx, dy, tcp[2])
        if q0 is not None:
            seeds.append(q0)
        seeds += R.branch_seeds(self.table.seeds[fname], dx, dy)
        ex, ey, ez = size
        b0 = np.asarray(bottom_center, float)
        box_lo = b0 + np.array([-ex / 2, -ey / 2, 0.0])
        box_hi = b0 + np.array([ex / 2, ey / 2, ez])
        lift = (carry_bottom if carry_bottom is not None else b0[2] + 0.025) - b0[2]
        shift = np.array([-PUSH, 0.0, lift])
        seeds = [q for q in seeds if R.in_family(q, dx, dy)]
        push_end = None
        if PL.gripper_name() != "plate":
            from holdfast.sim.executor import OVERSHOOT

            push_end = np.array([OVERSHOOT, 0.0, 0.004])
        for qs in seeds:
            q, err = rc._ik_solve(tcp, mat, qs, 80, 2e-4, 2e-3, 0.03)
            if err[0] > 1e-3 or err[1] > 1e-2 or not R.in_family(q, dx, dy):
                continue
            if not self._pose_clear(sm, q, 0.0, com, box_lo, box_hi):
                continue
            if push_end is not None:
                # The executor pushes 1 cm past the final pose, so with the
                # baggage gripper that pose is checked too. Near an end wall the
                # wrist can touch the wall there. The plate gripper skips this pose.
                qe, erre = rc._ik_solve(tcp + push_end, mat, q, 80, 2e-4, 2e-3, 0.03)
                if erre[0] > 1e-3 or erre[1] > 1e-2 or not R.in_family(qe, dx, dy):
                    continue
                if not self._pose_clear(sm, qe, 0.0, com, box_lo, box_hi):
                    continue
            qc, errc = rc._ik_solve(tcp + shift, mat, q, 80, 2e-4, 2e-3, 0.03)
            if errc[0] > 1e-3 or errc[1] > 1e-2 or not R.in_family(qc, dx - PUSH, dy):
                continue
            if not self._pose_clear(sm, qc, mass, com, box_lo + shift, box_hi + shift, com_half, vacuum):
                continue
            return True
        self.n_fail += 1
        return False


def orientations(dims):
    """Distinct axis-aligned orientations. Each item is (oriented dims, perm),
    where perm[k] is the bag axis (0 = l, 1 = w, 2 = h) along world axis k."""
    out = {}
    for perm in ((0, 1, 2), (1, 0, 2), (0, 2, 1), (2, 0, 1), (1, 2, 0), (2, 1, 0)):
        o = tuple(round(float(dims[p]), 6) for p in perm)
        out.setdefault(o, perm)
    return sorted(out.items())


def perm_quat(perm):
    """Quaternion of the bag body for an orientation perm (bag axis perm[k]
    along world axis k). Odd permutations get one axis flipped, which leaves
    the box shape unchanged."""
    R = np.zeros((3, 3))
    for k, p in enumerate(perm):
        R[k, p] = 1.0
    if np.linalg.det(R) < 0:
        R[2, :] *= -1.0
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    return q


class SectionMap:
    """Heightmap of one hold section with the real curved cross-section.

    H holds the top height [m] of every cell (nx rows along x from the door,
    ny columns along y), H0 the empty section, and placed the placement
    records in order.
    """

    def __init__(
        self,
        hold: HoldSpec | str,
        res: float = RES,
        min_support: float = 0.70,
        tol: float = 0.02,
        lift_clear: float = LIFT_CLEAR,
        reach=None,
        min_inner: float = 0.35,
    ):
        """Build the empty map of one hold.

        hold: HoldSpec or hold name. res: cell size [m]. min_support: least
        supported share of the footprint. tol: height tolerance of a support
        cell [m]. lift_clear: gap to carry a bag over a stack [m]. reach: the
        reach table of the hold (needed by robot_check). min_inner: least
        share of the footprint carried by bags or floor, not by bare wall."""
        if isinstance(hold, str):
            hold = HOLDS[hold]
        self.hold = hold
        self.res = res
        self.C = float(hold.height)
        self.L = float(hold.section_length)
        self.nx = int(math.floor(self.L / res + 1e-9))
        half = float(hold.half_width_at(self.C))
        self.ny = 2 * int(math.ceil(half / res - 1e-9))
        self.y0 = -self.ny / 2 * res
        lo = self.y0 + np.arange(self.ny) * res
        hi = lo + res
        outer = np.maximum(np.abs(lo), np.abs(hi))
        zz = np.linspace(0.0, self.C, 4001)
        hw = hold.half_width_at(zz)
        k = np.searchsorted(hw, outer - 1e-9)
        self.z_wall = np.where(k >= len(zz), self.C, zz[np.minimum(k, len(zz) - 1)])
        self.z_wall[outer <= hold.floor_width / 2 + 1e-9] = 0.0
        self.H0 = np.tile(self.z_wall, (self.nx, 1))
        self.H = self.H0.copy()
        self.min_support = min_support
        self.min_inner = min_inner
        self.tol = tol
        self.lift_clear = lift_clear
        self.reach = reach
        self.arm = None
        self.placed = []
        self._strip = None
        self._levels = None
        self._bagH = None
        # base bands: columns the base can stand on (the chassis box starts 2 cm up)
        b = BaseSpec()
        self.base_len, self.base_wid = b.length, b.width
        self.bw = int(math.ceil(b.width / res - 1e-9))
        floor_ok = outer <= float(hold.half_width_at(b.ground_gap)) + 1e-9
        self.bands = np.array([j for j in range(self.ny - self.bw + 1) if floor_ok[j : j + self.bw].all()], dtype=int)
        self.band_y = self.y0 + (self.bands + self.bw / 2.0) * res
        self.base_min_front = b.length - hold.bay_length + 0.02  # base rear stays off the bulkhead
        self.volume = float(hold.area) * self.L

    # ------------------------------------------------------------------ #
    def bag_heights(self):
        """Heights of bag cells only (0 where there is no bag)."""
        if self._bagH is None:
            self._bagH = np.where(self.H > self.H0 + 1e-6, self.H, 0.0)
        return self._bagH

    def col_y(self, j):
        """y of the center of column j [m]."""
        return self.y0 + (np.asarray(j) + 0.5) * self.res

    def _level_counts(self):
        """Integral images of [H >= v] for every distinct level v in H: G1 over
        all cells, G2 over cells that are not bare wall. Also the integral
        image of the bare wall cells (wall columns with nothing on them)."""
        if self._levels is not None:
            return self._levels
        levels = np.unique(self.H)
        bare = (self.H <= self.H0 + 1e-9) & (self.H0 > 0)
        G1 = np.zeros((len(levels), self.nx + 1, self.ny + 1), dtype=np.int32)
        G2 = np.zeros_like(G1)
        for i, v in enumerate(levels):
            above = self.H >= v
            G1[i, 1:, 1:] = np.cumsum(np.cumsum(above, axis=0), axis=1)
            G2[i, 1:, 1:] = np.cumsum(np.cumsum(above & ~bare, axis=0), axis=1)
        SB = np.zeros((self.nx + 1, self.ny + 1), dtype=np.int32)
        SB[1:, 1:] = np.cumsum(np.cumsum(bare, axis=0), axis=1)
        S = np.zeros((self.nx + 1, self.ny + 1))
        S[1:, 1:] = np.cumsum(np.cumsum(self.H, axis=0), axis=1)
        self._levels = (levels, G1, G2, SB, S)
        return self._levels

    @staticmethod
    def _box_sum(S, a, b):
        """Window sums from an integral image S (n+1, m+1) for windows a x b."""
        return S[a:, b:] - S[:-a, b:] - S[a:, :-b] + S[:-a, :-b]

    def candidates(self, dims, mode):
        """Feasible placements (before the robot check) in all orientations.

        dims: the bag dimensions [m]. mode: the access model ("top", "side"
        or "robot"). Returns one dict per orientation with feasible windows:
        o (oriented size), perm, a, b (window size in cells), h (height), and
        per window I, J (start cell), zb (bottom height), wsum, supp (support
        share) and front (highest cell in front of the window)."""
        out = []
        r = self.res
        H = self.H
        levels, G1, G2, SB, S = self._level_counts()
        for o, perm in orientations(dims):
            dx, dy, dz = o
            a = int(math.ceil(dx / r - 1e-9))
            b = int(math.ceil(dy / r - 1e-9))
            if a > self.nx or b > self.ny or dz > self.C:
                continue
            zb = window_max(window_max(H, a, 0), b, 1)
            ok = zb + dz <= self.C + 1e-9
            wsum = self._box_sum(S, a, b)
            # Support: share of cells within tol of the window top. A bag may
            # also lean its outer bottom edge on the curved wall: when a bare
            # wall cell in the window is within tol of the bottom, the bare
            # wall cells under the overhang count as support too, but at least
            # half the support (35 % of the footprint) must be bags or floor.
            li = np.searchsorted(levels, zb - self.tol - 1e-9)
            li = np.minimum(li, len(levels) - 1)
            nI, nJ = zb.shape
            I, J = np.meshgrid(np.arange(nI), np.arange(nJ), indexing="ij")
            n_cells = float(a * b)

            def wsum_lvl(G):
                return G[li, I + a, J + b] - G[li, I, J + b] - G[li, I + a, J] + G[li, I, J]

            g1, g2 = wsum_lvl(G1), wsum_lvl(G2)
            nbare = self._box_sum(SB, a, b)
            touch = g1 > g2
            supp = (g2 + np.where(touch, nbare, 0)) / n_cells
            ok &= (supp >= self.min_support) & (g2 >= self.min_inner * n_cells)
            front = None
            if mode in ("side", "robot"):
                ymax = window_max(H, b, 1)
                pref = np.zeros_like(ymax)
                pref[1:] = np.maximum.accumulate(ymax[:-1], axis=0)
                front = pref[:nI]
                lift_ok = front + dz + self.lift_clear <= self.C + 1e-9
                ok &= (front <= zb + self.tol) | lift_ok
            sel = np.flatnonzero(ok.ravel())
            if sel.size == 0:
                continue
            c = dict(
                o=o,
                perm=perm,
                a=a,
                b=b,
                h=dz,
                I=I.ravel()[sel],
                J=J.ravel()[sel],
                zb=zb.ravel()[sel],
                wsum=wsum.ravel()[sel],
                supp=supp.ravel()[sel],
            )
            c["front"] = front.ravel()[sel] if front is not None else np.zeros(sel.size)
            out.append(c)
        return out

    # ------------------------------------------------------------------ #
    def _strip_tables(self):
        """Prefix max of H along x (rows before x) and a sparse table over
        columns, for the max height of any column span in front of a slot."""
        if self._strip is not None:
            return self._strip
        P = np.empty((self.nx + 1, self.ny))
        P[0] = self.H0[0]
        P[1:] = np.maximum.accumulate(self.H, axis=0)
        ST = [P]
        k = 1
        while (1 << k) <= self.ny:
            prev = ST[-1]
            w = 1 << (k - 1)
            nxt = prev.copy()
            nxt[:, : self.ny - w] = np.maximum(prev[:, : self.ny - w], prev[:, w:])
            ST.append(nxt)
            k += 1
        occupied = self.H > self.H0 + 1e-6
        first = np.where(occupied.any(axis=0), occupied.argmax(axis=0), self.nx)
        run_band = np.array([first[j : j + self.bw].min() for j in self.bands], dtype=int)
        self._strip = (ST, run_band)
        return self._strip

    @staticmethod
    def _range_max(ST, row, lo, hi):
        n = np.maximum(hi - lo, 1)
        k = np.floor(np.log2(n)).astype(int)
        w = 1 << k
        out = np.empty(row.shape)
        for kk in np.unique(k):
            m = k == kk
            t = ST[kk]
            out[m] = np.maximum(t[row[m], lo[m]], t[row[m], hi[m] - w[m]])
        return out

    def robot_check(self, cand, idx, mass, vacuum=None):
        """Robot feasibility for candidates idx of one orientation.

        vacuum is the vacuum share of the bag for the grip rule
        (payload.plan_vacuum), None for PL.PLAN_VACUUM.
        Returns arrays ok, face (0 side, 1 top), base x, base y, carry bottom z.
        """
        reach = self.reach
        r = self.res
        dx, dy, dz = cand["o"]
        a, b = cand["a"], cand["b"]
        I = cand["I"][idx]
        J = cand["J"][idx]
        zb = cand["zb"][idx]
        front = cand["front"][idx]
        n = I.size
        ST, run_band = self._strip_tables()
        cx = (I + a) * r - dx / 2.0  # bag seated at the far edge of its window
        cy = self.y0 + (J + b / 2.0) * r
        face_x = cx - dx / 2.0
        slide = front <= zb + self.tol
        carry_bottom = np.where(slide, zb + 0.015, front + self.lift_clear)
        E0 = lambda v: np.asarray(v)[:, None, None]  # noqa: E731
        # shapes (n, nb, ns)
        xf = np.minimum(I[:, None], run_band[None, :])[:, :, None] - np.array(SETBACKS)[None, None, :]
        base_ok = xf * r >= self.base_min_front - 1e-9
        # a low bag is carried 7 cm short of its slot, so it must not reach
        # back over the deck: base front at least PUSH + 2 cm behind its face
        low = E0(zb) < DECK_CLEAR
        base_ok &= ~low | (xf * r <= E0(face_x) - PUSH - 0.02)
        bx = xf * r - self.base_len / 2.0
        by = np.broadcast_to(self.band_y[None, :, None], xf.shape)
        # strip in front of the slot: union of band and bag columns, rows < I
        lo = np.minimum(self.bands[None, :], J[:, None])
        hi = np.maximum(self.bands[None, :] + self.bw, (J + b)[:, None])
        rows = np.broadcast_to(I[:, None], lo.shape)
        strip = self._range_max(ST, rows.ravel(), lo.ravel(), hi.ravel()).reshape(lo.shape)
        strip = strip[:, :, None]
        E = lambda v: np.broadcast_to(np.asarray(v)[:, None, None], xf.shape)  # noqa: E731
        m = np.broadcast_to(mass, xf.shape)
        # TCP placement exactly as the executor grips (grip_geometry)
        side_dz = grip_geometry("side", (dx, dy, dz))[1][2]
        top_dx = grip_geometry("top", (dx, dy, dz))[1][0]
        # The final pose holds no bag weight, the side grip rule needs the
        # vertical plate size of this face, and the grip rule takes the vacuum
        # of the bag material (as the executor).
        kw_top = dict(vacuum=vacuum)
        kw = dict(plate_h=PL.plate_h_side((dx, dy, dz)), **kw_top)
        # Pick from the feeder pad (top at PAD_TOP), bag in the same pose
        # relative to the base, y moved in so it fits over the pad.
        hw_pad = float(self.hold.half_width_at(PAD_TOP))
        y_pick = np.clip(cy, -(hw_pad - dy / 2 - 0.03), hw_pad - dy / 2 - 0.03)

        def pick_ok(face_i, x_tcp, z_tcp):
            ok = np.zeros(xf.shape, dtype=bool)
            for d in PICK_DX:
                ok |= reach.ok(
                    face_i,
                    by,
                    E(x_tcp) - PUSH - bx + d,
                    E(y_pick) - by,
                    z_tcp,
                    m,
                    dx / 2.0 if face_i == 0 else dz / 2.0,
                    **(kw if face_i == 0 else kw_top),
                )
            return ok

        # side grip: slide in only, plate on the door-facing face
        side_ok = base_ok & E(slide) & (strip <= E(zb) + self.tol)
        if side_ok.any():
            zc = E(zb + side_dz)
            for p in (0.0, PUSH):
                mp = m if p else 0.0
                side_ok &= reach.ok(0, by, E(face_x) - p - bx, E(cy) - by, zc, mp, dx / 2.0, **kw)
            side_ok &= pick_ok(0, face_x, PAD_TOP + side_dz)
        top_ok = base_ok & (strip <= E(zb + dz) + 1e-9)
        if top_ok.any():
            for p in (0.0, PUSH):
                mp = m if p else 0.0
                top_ok &= reach.ok(1, by, E(cx + top_dx) - p - bx, E(cy) - by, E(zb + dz), mp, dz / 2.0, **kw_top)
            lift = ~slide
            if lift.any():
                top_ok &= ~E(lift) | reach.ok(
                    1, by, E(cx + top_dx) - PUSH - bx, E(cy) - by, E(carry_bottom + dz), m, dz / 2.0, **kw_top
                )
            top_ok &= pick_ok(1, cx + top_dx, PAD_TOP + dz)
        # Options per candidate, best first: top grip before side grip, then the
        # base band nearest in y to the bag, then the smallest setback.
        base_cost = np.abs(by - E(cy)) * 100.0 + np.broadcast_to(np.array(SETBACKS)[None, None, :], xf.shape) * 0.01
        cost = np.concatenate(
            [
                np.where(top_ok, base_cost, np.inf).reshape(n, -1),
                np.where(side_ok, base_cost + 1e4, np.inf).reshape(n, -1),
            ],
            axis=1,
        )
        bxs = np.concatenate([bx.reshape(n, -1)] * 2, axis=1)
        bys = np.concatenate([by.reshape(n, -1)] * 2, axis=1)
        half_n = bx.reshape(n, -1).shape[1]
        ok = np.isfinite(cost).any(axis=1)
        options = []
        for i in range(n):
            order = np.argsort(cost[i])
            opts, seen = [], set()
            for k in order:
                if not np.isfinite(cost[i, k]):
                    break
                f = 1 if k < half_n else 0
                key = (f, round(float(bys[i, k]), 3))
                if key in seen:
                    continue
                seen.add(key)
                opts.append((f, float(bxs[i, k]), float(bys[i, k])))
                if len(opts) >= 4:
                    break
            options.append(opts)
        return ok, options, carry_bottom

    # ------------------------------------------------------------------ #
    def seat_x(self, x_near, y_lo, y_hi, z_lo, z_hi, dx, window_far):
        """Push to seat: slide the bag deeper until it touches a placed bag or
        the end wall, but at most one cell past its own window. Returns the
        new far face x."""
        x_far = min(self.L, window_far + self.res)
        for p in self.placed:
            (px, py, pz), (sx, sy, sz) = p["center"], p["size"]
            if py + sy / 2 <= y_lo + 1e-3 or py - sy / 2 >= y_hi - 1e-3:
                continue
            if pz + sz / 2 <= z_lo + 1e-3 or pz - sz / 2 >= z_hi - 1e-3:
                continue
            pmin = px - sx / 2
            if pmin >= x_near + dx - 1e-6:
                x_far = min(x_far, pmin)
        return max(x_far, x_near + dx)

    def place(self, cand, k, bag, extra=None):
        """Place bag at entry k of candidate cand and return its placement record.

        The window cells take the bag top, and the bag is pushed to its seat
        (seat_x). The record holds id, kind, mass, size, perm, center, seat,
        cell, zb and front, plus the entries of extra (grip face, stand)."""
        a, b, h = cand["a"], cand["b"], cand["h"]
        i, j, zb = int(cand["I"][k]), int(cand["J"][k]), float(cand["zb"][k])
        self.H[i : i + a, j : j + b] = zb + h
        self._strip = None
        self._levels = None
        self._bagH = None
        dx, dy, dz = cand["o"]
        r = self.res
        cx0 = (i + a / 2.0) * r
        cy = self.y0 + (j + b / 2.0) * r
        x_far = self.seat_x(cx0 - dx / 2, cy - dy / 2, cy + dy / 2, zb, zb + dz, dx, (i + a) * r)
        rec = dict(
            id=int(bag.uid),
            kind=bag.kind,
            mass=float(bag.mass),
            size=(dx, dy, dz),
            perm=tuple(int(p) for p in cand["perm"]),
            center=(x_far - dx / 2, cy, zb + dz / 2.0),
            seat=float(x_far - dx / 2 - cx0),
            cell=(i, j, a, b),
            zb=zb,
            front=float(cand["front"][k]),
        )
        if extra:
            rec.update(extra)
        self.placed.append(rec)
        return rec

    def fill_rate(self):
        """Placed bag volume over the section volume."""
        v = sum(p["size"][0] * p["size"][1] * p["size"][2] for p in self.placed)
        return v / self.volume


# ---------------------------------------------------------------------- #
def _contacts(c, sm):
    """Faces of a slot (far, left, right) that touch the end wall, a side wall or
    a placed bag up to half the bag height (heightmap cells next to the window)."""
    H = sm.H
    I, J, a, b = c["I"], c["J"], c["a"], c["b"]
    half = c["zb"] + c["h"] / 2
    far_i = I + a
    jm = np.clip(J + b // 2, 0, sm.ny - 1)
    far = (far_i >= sm.nx) | (H[np.clip(far_i, 0, sm.nx - 1), jm] >= half - 1e-9)
    im = np.clip(I + a // 2, 0, sm.nx - 1)
    left = (J <= 0) | (H[im, np.clip(J - 1, 0, sm.ny - 1)] >= half - 1e-9)
    right = (J + b >= sm.ny) | (H[im, np.clip(J + b, 0, sm.ny - 1)] >= half - 1e-9)
    return far.astype(int) + left.astype(int) + right.astype(int)


def scores(name, c, sm: SectionMap):
    """Score of every window of candidate dict c under heuristic name, lower wins (see the module docstring)."""
    far = c["I"] + c["a"]
    depth_gap = sm.nx - far
    zcm = np.round(c["zb"] * 100)
    if name == "HM":
        dH = c["a"] * c["b"] * (c["zb"] + c["h"]) - c["wsum"]
        return dH + 1e-4 * depth_gap + 1e-6 * c["J"]
    if name == "BLD":
        return zcm * 1e6 + depth_gap * 1e3 + c["J"]
    if name == "DBL":
        return depth_gap * 1e6 + zcm * 1e3 + c["J"]
    if name == "WALL":
        sl = depth_gap // 12
        return sl * 1e9 + zcm * 1e6 + depth_gap * 1e3 + c["J"]
    if name == "EP":
        # Extreme Points (Crainic, Perboli and Tadei 2008), on the heightmap: a bag
        # goes to a corner point made by the end wall, the side walls and the
        # placed bags. Slots whose far, left and right faces touch a wall or a
        # bag (to half the bag height) come first, then deepest-bottom-left.
        return -_contacts(c, sm) * 1e9 + zcm * 1e6 + depth_gap * 1e3 + c["J"]
    if name == "EMS":
        # best fit on Empty Maximal Spaces (Lai and Chan 1997, and the EMS rule of
        # Goncalves and Resende 2013): the empty box over a slot runs from its
        # support to the ceiling, so the best fit leaves the least height over
        # the bag (then the deepest, lowest, leftmost slot)
        left = np.round((sm.C - c["zb"] - c["h"]) * 100)
        return left * 1e9 + depth_gap * 1e6 + zcm * 1e3 + c["J"]
    if name == "FAR2NEAR":
        hw = sm.hold.half_width_at(c["zb"])
        ylo = sm.y0 + c["J"] * sm.res
        yhi = ylo + c["b"] * sm.res
        gap = np.minimum(ylo + hw, hw - yhi)  # free width to the nearer side wall
        return depth_gap * 1e6 + zcm * 1e3 + np.round(np.maximum(gap, 0) * 100)
    raise ValueError(name)


def choose(name, cands, sm: SectionMap, mode, mass, vacuum=None):
    """Best candidate (orientation index, element index, robot info) or None.

    name: heuristic. cands: the output of SectionMap.candidates. mode: the
    access model. mass: bag mass [kg]. In robot mode the candidates go
    through robot_check in score order, a batch at a time, and then through
    the exact arm check (sm.arm) with its budget. vacuum is the vacuum share
    of the bag for the grip rule (payload.plan_vacuum(bag)), None for
    PL.PLAN_VACUUM."""
    if not cands:
        return None
    sc = [scores(name, c, sm) for c in cands]
    if mode != "robot":
        best = None
        for ci, s in enumerate(sc):
            k = int(np.argmin(s))
            if best is None or s[k] < best[0]:
                best = (s[k], ci, k)
        return best[1], best[2], None
    # robot: check candidates in score order, a batch at a time
    allc = np.concatenate([np.full(len(s), ci) for ci, s in enumerate(sc)])
    alle = np.concatenate([np.arange(len(s)) for s in sc])
    alls = np.concatenate(sc)
    order = np.argsort(alls, kind="stable")
    if sm.arm is not None:
        sm.arm.n_checks = 0
    for start in range(0, order.size, BATCH):
        chunk = order[start : start + BATCH]
        feas = []
        for ci in np.unique(allc[chunk]):
            sel = chunk[allc[chunk] == ci]
            idx = alle[sel]
            ok, options, carry = sm.robot_check(cands[ci], idx, mass, vacuum)
            for kk in np.flatnonzero(ok):
                feas.append((alls[sel[kk]], int(ci), int(idx[kk]), options[kk], float(carry[kk])))
        feas.sort(key=lambda f: f[0])
        for s, ci, k, options, carry in feas:
            c = cands[ci]
            dxo, dyo, dzo = c["o"]
            r = sm.res
            bottom = ((c["I"][k] + c["a"]) * r - dxo / 2, sm.y0 + (c["J"][k] + c["b"] / 2) * r, float(c["zb"][k]))
            for f, bx, by in options:
                if sm.arm is not None and not sm.arm.clear(
                    sm, f, bx, by, c["o"], bottom, mass, carry_bottom=max(carry, bottom[2] + 0.025), vacuum=vacuum
                ):
                    if sm.arm.n_checks >= sm.arm.max_checks:
                        return None
                    continue
                return ci, k, dict(face=("side", "top")[f], stand=(bx, by), carry_bottom=carry)
    return None


def stream_for(hold, seed: int, split: str = "train", factor: float = 1.4):
    """Bags from sample_bags until their volume reaches factor times the hold volume."""
    from holdfast.bags import sample_bags

    if isinstance(hold, str):
        hold = HOLDS[hold]
    target = factor * float(hold.area) * float(hold.section_length)
    rng = np.random.default_rng(seed)
    bags = sample_bags(rng, int(target / 0.03) + 50, split)
    out, v = [], 0.0
    for b in bags:
        out.append(b)
        v += b.volume
        if v >= target:
            break
    return out
