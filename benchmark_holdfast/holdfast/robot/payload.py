"""Payload envelope, gripper option and suction grip rule of the simulated UR30-class arm.

Every feasibility check of the benchmark (the reach table, the exact arm
checks of the planners, the motion planner and the executor) tests the joint
torques with the worst bag center of mass in a CoM box, the payload chart of
the UR30 user manual and a foam plate grip rule.

Payload chart. Universal Robots, UR30 User Manual (SW 5.26, 718-786-00),
section 9.1 Maximum Payload, figure on page 99: the rated payload against the
center of gravity (CoG) offset from the center of the tool flange, with a
"full performance" curve and an "expanded payload" curve. Both curves are
digitized (approximately) in data/ur30_payload_chart.csv, which is read when
this module is imported. Page 100 allows the expanded curve only when the
tool points vertically down, the CoG lies within the horizontal reach of the
arm, and the CoG offset in the horizontal plane stays within the expanded
curve. Long offsets along the vertical axis are then not a problem. The
payload is the gripper plus the bag. The digitized chart is an approximation
for simulation only, not a safety limit for a real robot.

Gripper option. set_gripper picks the gripper of the process: "baggage" (the
default, a large foam plate on a high-flow blower, made for luggage) or
"plate" (a small foam suction plate). The gripper sets the plate size of the
MuJoCo model, the gripper mass in the payload, the vacuum per bag material
and the full pull, and the pull of a grip scales with the plate area on the
bag face.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from holdfast.robot.specs import GRIPPERS, UR30, GripperSpec

# ---------------------------------------------------------------------------
# gripper option
# ---------------------------------------------------------------------------
GRIPPER_DEFAULT = "baggage"
_GRIPPER = [GRIPPER_DEFAULT]
# Functions to call when the gripper changes (caches that depend on it).
_ON_GRIPPER = []


def gripper_name() -> str:
    """The active gripper of this process, "baggage" (default) or "plate"."""
    return _GRIPPER[0]


def set_gripper(name: str) -> None:
    """Choose the gripper of this process ("baggage" or "plate").

    Set it before a reach table, an arm world or a scene is built: objects
    keep the gripper they were built with. Raises ValueError for an unknown name.
    """
    g = str(name).strip().lower()
    if g not in GRIPPERS:
        raise ValueError(f"{name!r} is not a gripper, use {' or '.join(GRIPPERS)}")
    if g != _GRIPPER[0]:
        _GRIPPER[0] = g
        for f in _ON_GRIPPER:
            f()


def gripper_spec(name: str | None = None) -> GripperSpec:
    """GripperSpec of a gripper type (the active one by default)."""
    return GRIPPERS[name or gripper_name()]


# ---------------------------------------------------------------------------
# payload chart (read from the CSV at import)
# ---------------------------------------------------------------------------
GRAV = 9.81
CHART_FILE = Path(__file__).resolve().parent / "data" / "ur30_payload_chart.csv"


def _read_chart(path: Path = CHART_FILE):
    """Read the payload chart: offsets [m], full curve [kg] and expanded curve [kg]."""
    with open(path, encoding="utf-8") as f:
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    rows = [(float(r["offset_m"]), float(r["full_kg"]), float(r["expanded_kg"])) for r in csv.DictReader(lines)]
    a = np.array(rows, float)
    if len(a) < 2 or a[0, 0] != 0.0 or np.any(np.diff(a[:, 0]) <= 0.0):
        raise ValueError(f"{path}: the offsets must start at 0 and increase")
    if np.any(a[:, 2] < a[:, 1]):
        raise ValueError(f"{path}: the expanded curve must not lie under the full curve")
    return a[:, 0].copy(), a[:, 1].copy(), a[:, 2].copy()


CHART_OFFSET, CHART_FULL, CHART_EXPANDED = _read_chart()
CHART_MAX_OFFSET = float(CHART_OFFSET[-1])  # 0.8 m, the chart ends there
RATED_TOTAL = UR30.payload  # 30 kg, gripper included
TOP_LIFT_TOTAL = UR30.payload_max  # 35 kg, hanging load only
ARM_REACH = UR30.reach  # 1.3 m, horizontal reach for the expanded curve
# The tool counts as pointing vertically down when its axis (the plate normal)
# is within this angle of straight down. 20 degrees is the same cone that the
# motion planner (holdfast.sim.motion) allows for a top grip.
HANGING_DEG = 20.0
HANGING_COS = math.cos(math.radians(HANGING_DEG))
_EPS = 1e-9


def chart_full(offset):
    """Full performance curve [kg] at a CoG offset [m] in any direction.

    Offsets beyond the end of the chart get 0 kg (not allowed).
    """
    d = np.asarray(offset, float)
    out = np.interp(d, CHART_OFFSET, CHART_FULL)
    return np.where(d > CHART_MAX_OFFSET + _EPS, 0.0, out)


def chart_expanded(offset_xy):
    """Expanded payload curve [kg] at a CoG offset [m] in the horizontal plane.

    Offsets beyond the end of the chart get 0 kg (not allowed).
    """
    d = np.asarray(offset_xy, float)
    out = np.interp(d, CHART_OFFSET, CHART_EXPANDED)
    return np.where(d > CHART_MAX_OFFSET + _EPS, 0.0, out)


def allowed_total(offset_3d, offset_xy, hanging, in_reach=True):
    """Allowed total payload [kg] (gripper plus bag).

    offset_3d: length of the CoG offset from the flange center [m].
    offset_xy: its length in the horizontal plane [m].
    hanging: the tool points vertically down (see HANGING_DEG).
    in_reach: the CoG lies within the horizontal reach of the arm.

    The full curve holds in every case. The expanded curve at the horizontal
    offset can only raise the limit, and only for a hanging load in reach.
    """
    d3 = np.asarray(offset_3d, float)
    dxy = np.asarray(offset_xy, float)
    hang = np.asarray(hanging, bool) & np.asarray(in_reach, bool)
    return np.where(hang, np.maximum(chart_full(d3), chart_expanded(dxy)), chart_full(d3))


def gripper_com_height(grip: GripperSpec | None = None) -> float:
    """Height [m] of the gripper CoG above the flange face, with the parts laid out as in holdfast.robot.build.

    grip is the active gripper by default.
    """
    grip = grip or gripper_spec()
    za = grip.adapter_length
    zb = za + grip.block_length
    zp = zb + grip.plate_thickness
    m_body = grip.mass_adapter + grip.mass_block + grip.mass_plate
    zc = (grip.mass_adapter * za / 2 + grip.mass_block * (za + zb) / 2 + grip.mass_plate * (zb + zp) / 2) / m_body
    return (m_body * zc + grip.mass_foam * (zp + grip.foam_thickness / 2)) / (m_body + grip.mass_foam)


def _corners(half):
    """The 8 corners of a box with half sizes half, centered at the origin."""
    h = np.asarray(half, float)
    return np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h


def combined_cog(mass, com_tcp):
    """Total mass [kg] and CoG [m] of the active gripper plus a bag, in the flange frame (z along the tool axis).

    mass is the bag mass [kg] and com_tcp the bag CoM in the TCP frame [m].
    """
    g = gripper_spec()
    p_bag = np.array([0.0, 0.0, g.length]) + np.asarray(com_tcp, float)
    mt = g.mass + float(mass)
    return mt, (g.mass * np.array([0.0, 0.0, gripper_com_height(g)]) + float(mass) * p_bag) / mt


def envelope_ok(mass, com_tcp, tool_mat, tcp_pos=None, arm_axis_xy=None, com_half=None) -> bool:
    """Payload envelope of the UR30 chart for an arm pose. True if the payload is allowed.

    mass: bag mass [kg] (the gripper is added here).
    com_tcp: bag CoM in the TCP frame [m]. com_half: half size of the CoM box
    in the TCP frame [m], or None for the point com_tcp. Every corner of the
    box must pass (the planner does not know where the CoM sits before the lift).
    tool_mat: TCP axes in world (columns), z is the tool axis.
    tcp_pos and arm_axis_xy: TCP position and the base joint axis in world [m],
    for the horizontal reach rule. Without them the CoG counts as in reach.
    """
    if not mass:
        return True
    R = np.asarray(tool_mat, float).reshape(3, 3)
    hanging = float(-R[2, 2]) >= HANGING_COS
    offs = _corners(com_half) if com_half is not None and np.any(np.asarray(com_half) > 0) else np.zeros((1, 3))
    g = gripper_spec()
    mt = g.mass + float(mass)
    for o in offs:
        _, cog = combined_cog(mass, np.asarray(com_tcp, float) + o)
        v = R @ cog
        d3 = float(np.linalg.norm(v))
        dxy = float(math.hypot(v[0], v[1]))
        in_reach = True
        if hanging and tcp_pos is not None and arm_axis_xy is not None:
            flange = np.asarray(tcp_pos, float) - R[:, 2] * g.length
            p = flange + v
            in_reach = math.hypot(p[0] - arm_axis_xy[0], p[1] - arm_axis_xy[1]) <= ARM_REACH + _EPS
        if mt > float(allowed_total(d3, dxy, hanging, in_reach)) + _EPS:
            return False
    return True


def envelope_ok_table(face: int, mass, lever, slack: float = 0.0, lat: float = 0.0, reach_xy=None):
    """Vectorized envelope rule for the two reach table grips.

    face 0 is the side grip (tool axis horizontal, the bag CoM out along it),
    face 1 the top grip (tool pointing straight down, the bag hangs under the
    flange). mass is the bag mass [kg] and lever the plate to bag center
    distance along the tool axis [m]. The CoM may sit `slack` [m] further out
    along the axis and `lat` [m] off across it in both directions (the table
    CoM box). reach_xy is the horizontal TCP distance from the base joint
    axis [m], for the reach rule of a hanging load. Returns a boolean array.
    """
    m = np.asarray(mass, float)
    lv = np.asarray(lever, float)
    shape = np.broadcast(m, lv, np.asarray(0.0 if reach_xy is None else reach_xy)).shape
    g = gripper_spec()
    mt = g.mass + m
    along = (g.mass * gripper_com_height(g) + m * (g.length + lv + slack)) / mt
    across = m * lat * math.sqrt(2.0) / mt
    d3 = np.hypot(along, across)
    if int(face) == 1:
        in_reach = True if reach_xy is None else (np.asarray(reach_xy, float) + across <= ARM_REACH + _EPS)
        allowed = allowed_total(d3, across, True, in_reach)
    else:
        # A side grip does not hang, so only the full curve at the 3D offset counts.
        allowed = allowed_total(d3, d3, False)
    return np.broadcast_to(mt <= allowed + _EPS, shape)


# ---------------------------------------------------------------------------
# foam plate grip rule
# ---------------------------------------------------------------------------
# A plate with a uniform pull F holds while F >= W_n + K (|M_a| / h_a + |M_b| / h_b),
# where W_n is the load along the plate normal that pulls the bag off the face,
# M_a and M_b are the load moments about the two plate axes and h_a, h_b the
# plate sizes across them. K = 2 is the rigid-pivot limit (what the MuJoCo
# adhesion does), K = 6 the first leak of one edge under a linear pressure
# field. Both values are estimated for a real foam plate.
GRIP_RULE = True
GRIP_K = 6.0
GRIP_MU = 0.5  # foam on bag shear friction for the rule (Schmalz design value)
# Cap on the vacuum share that the planners (reach table, direct_check and
# holdfast.planners.heightmap.ArmChecker) assume. The planners take the vacuum
# that the executor commands for the bag material (plan_vacuum), capped by
# PLAN_VACUUM, so a value below 1.0 gives a sensitivity sweep. With the
# default 1.0 the planner vacuum equals the executor vacuum.
PLAN_VACUUM = 1.0
# The planning grip checks take the worst corner of the CoM box, the same CoM
# model as every other planning check. False takes the box center.
GRIP_COM_BOX = True
# Vacuum command per bag material, as a share of the full pull of each
# gripper. Porous fabric leaks, so the small plate reaches a much lower
# vacuum there. These values are estimated, not measured. The high-flow
# blower of the baggage gripper keeps -0.25 to -0.3 bar on porous goods
# against its -0.4 bar on a sealed face, so it keeps a larger share.
SUCTION_LEVEL_PLATE = {"polycarbonate": 1.0, "cardboard": 0.6, "polyester": 0.4, "nylon": 0.4}
SUCTION_LEVEL_BAGGAGE = {"polycarbonate": 1.0, "cardboard": 0.75, "polyester": 0.7, "nylon": 0.7}
SUCTION_LEVELS = {"plate": SUCTION_LEVEL_PLATE, "baggage": SUCTION_LEVEL_BAGGAGE}


def vacuum_table(name: str | None = None) -> dict:
    """Vacuum share per bag material of a gripper (the active one by default)."""
    return SUCTION_LEVELS[name or gripper_name()]


def suction_level(bag) -> float:
    """Vacuum share of the active gripper for the material of a bag (1.0 for an unknown material).

    The executor and the planners take the per-material vacuum from here.
    """
    return float(vacuum_table().get(getattr(bag, "material", ""), 1.0))


def contact_frac(plate_mat, tcp_rel, size) -> float:
    """Share of the plate area that lies on the bag face (0 to 1): the overlap of the plate and the face.

    plate_mat and tcp_rel place the plate as
    holdfast.planners.heightmap.grip_geometry does (plate axes in world, TCP
    relative to the bag bottom center [m]). size is the oriented bag size [m].
    """
    hx, hy = gripper_spec().plate_size
    R = np.abs(np.asarray(plate_mat, float).reshape(3, 3))
    half = R[:, 0] * hx / 2 + R[:, 1] * hy / 2  # plate half extent along the world axes
    ex, ey, ez = (float(v) for v in size)
    lo = np.array([-ex / 2, -ey / 2, 0.0])
    hi = np.array([ex / 2, ey / 2, ez])
    c = np.asarray(tcp_rel, float)
    over = np.clip(np.minimum(hi, c + half) - np.maximum(lo, c - half), 0.0, None)
    over[int(np.argmax(R[:, 2]))] = 1.0  # no extent along the plate normal
    return float(min(1.0, over.prod() / (hx * hy)))


def grip_level(bag, plate_mat, tcp_rel, size) -> float:
    """Suction command of a grip: the vacuum share of the bag material times the share of the plate area on the face.

    The pull is the full pull of the gripper times this level.
    """
    return suction_level(bag) * contact_frac(plate_mat, tcp_rel, size)


def plan_vacuum_of(material=None) -> float:
    """Vacuum share the planners assume for a bag of this material.

    It is the executor command (vacuum_table of the active gripper, 1.0 for an
    unknown material), capped by PLAN_VACUUM. None (material not known) gives
    PLAN_VACUUM.
    """
    if material is None:
        return float(PLAN_VACUUM)
    return float(min(PLAN_VACUUM, vacuum_table().get(material, 1.0)))


def plan_vacuum(bag=None) -> float:
    """plan_vacuum_of for the material of one bag (PLAN_VACUUM without a bag).

    Every planner check of a real bag passes this as `vacuum`, so the planner
    grip rule uses the vacuum the executor will command for that bag.
    holdfast.planners.heightmap.ArmChecker also scales it by the contact area
    of its grip pose (contact_frac), as grip_level does.
    """
    return plan_vacuum_of(None if bag is None else getattr(bag, "material", ""))


def grip_need(mass, r_world, plate_mat, k=None):
    """Pull [N] the plate needs and the shear [N] it must carry, for a bag of `mass` [kg].

    The bag CoM sits at r_world [m] from the center of the foam face.
    plate_mat holds the plate x, y and normal axes as columns. k is the edge
    factor K (GRIP_K by default). Returns (needed pull, shear, normal load
    that pulls the bag off the face), all in N.
    """
    k = GRIP_K if k is None else k
    W = float(mass) * GRAV * np.array([0.0, 0.0, -1.0])
    Rp = np.asarray(plate_mat, float).reshape(3, 3)
    f = Rp.T @ W  # load in plate axes, z out of the face
    mom = Rp.T @ np.cross(np.asarray(r_world, float), W)
    hx, hy = gripper_spec().plate_size
    w_n = max(0.0, float(f[2]))  # pulling the bag off the face
    need = w_n + k * (abs(mom[1]) / hx + abs(mom[0]) / hy)
    return need, math.hypot(f[0], f[1]), w_n


def grip_ok(mass, r_world, plate_mat, force, k=None, mu=None) -> bool:
    """Foam plate rule for one CoM position (see grip_need). force is the pull [N].

    The grip holds if the pull covers the need and the friction (mu, GRIP_MU
    by default) on the remaining pull carries the shear.
    """
    mu = GRIP_MU if mu is None else mu
    need, shear, w_n = grip_need(mass, r_world, plate_mat, k)
    return force >= need and shear <= mu * max(force - w_n, 0.0)


def grip_ok_box(mass, com_tcp, plate_mat, force, com_half=None, k=None, mu=None) -> bool:
    """grip_ok for every corner of the CoM box (TCP frame, m).

    The box center alone is checked when GRIP_COM_BOX is False or there is no box.
    """
    Rp = np.asarray(plate_mat, float).reshape(3, 3)
    c = np.asarray(com_tcp, float)
    if not GRIP_COM_BOX or com_half is None or not np.any(np.asarray(com_half) > 0):
        return grip_ok(mass, Rp @ c, Rp, force, k, mu)
    return all(grip_ok(mass, Rp @ (c + o), Rp, force, k, mu) for o in _corners(com_half))


def plate_h_side(size) -> float:
    """Vertical plate size [m] of a side grip of a bag of oriented size (ex, ey, ez).

    holdfast.planners.heightmap.grip_geometry turns the long plate side
    upright for a face at least as tall as it is wide (0.25 m on the plate
    gripper, 0.40 m on the baggage gripper), else the short side (0.20 m or
    0.28 m).
    """
    hx, hy = gripper_spec().plate_size
    return hx if float(size[2]) >= float(size[1]) else hy


def grip_ok_table(face: int, mass, lever, force, plate_h=None, lat: float = 0.0, k=None, mu=None):
    """Vectorized grip rule for the two reach table grips (face 0 side, 1 top).

    mass is in kg, lever [m] is the plate to CoM distance along the plate
    normal and force [N] is the pull. Side grip: the weight is shear, the
    moment W * lever acts across the vertical plate size plate_h [m] (None
    takes the smaller plate size, which is the safe choice when the face is
    not known). Top grip: the full weight pulls on the face, and a CoM up to
    `lat` [m] off the normal in both plate directions adds W lat (K / h_x + K / h_y).
    Returns a boolean array.
    """
    k = GRIP_K if k is None else k
    mu = GRIP_MU if mu is None else mu
    m = np.asarray(mass, float)
    lv = np.asarray(lever, float)
    W = m * GRAV
    hx, hy = gripper_spec().plate_size
    F = np.asarray(force, float)
    if int(face) == 1:
        need = W * (1.0 + k * lat * (1.0 / hx + 1.0 / hy))
        return np.broadcast_to(F >= need, np.broadcast(m, lv, F).shape)
    h = min(hx, hy) if plate_h is None else np.asarray(plate_h, float)
    return (F >= k * W * lv / h) & (W <= mu * F)


# ---------------------------------------------------------------------------
# CoM box for planning
# ---------------------------------------------------------------------------
# holdfast.bags.spec moves the CoM up to 8 percent of each side from the box
# center, plus 2 cm for wheels. The planner cannot know where the CoM sits
# before the lift, so every planning check uses the box center and the worst
# corner of this box.
COM_REL = 0.08
COM_ABS = 0.02


def com_half_tool(mat, size):
    """Half size [m] of the CoM box in the tool frame.

    size is the oriented bag size in world axes [m], and mat holds the plate axes as columns.
    """
    half_world = COM_REL * np.asarray(size, float) + COM_ABS
    return np.abs(np.asarray(mat, float).T) @ half_world
