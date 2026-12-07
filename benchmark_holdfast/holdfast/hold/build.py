"""Build the cargo hold scene into a mujoco.MjSpec.

Collision geometry is a set of plain boxes (group 3, hidden in renders). Every
polygon edge of the cross-section becomes one box whose inner face lies on the
edge, so the floor, the side walls and the ceiling all come from the same rule.
Visual geometry (group 1, contype 0, conaffinity 0) is built on top: liner
panels with real gaps for seams, floor panels and rails, a door surround, light
fixtures, placards and an optional cargo net.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from holdfast.hold.specs import HoldSpec
from holdfast.hold.textures import ensure_textures

VISUAL_GROUP = 1
COLLISION_GROUP = 3

WALL_T = 0.05  # collision wall thickness (m)
PANEL_T = 0.010  # liner panel thickness (m)
SEAM = 0.006  # gap between liner panels (m)
FRAME_PITCH = 0.5334  # 21 in frame pitch of the A320 and 737 fuselages (m)
PANEL_PITCH = 2 * FRAME_PITCH  # liner panels span two frames, a modeling choice (m)
SKIN_GAP = 0.16  # gap from the liner to the fuselage skin at the door, estimated (m)

# Sliding, torsional and rolling friction of the floor (and door sill) and of the
# liner. Plain values for fabric and hard shells on aluminium and liner, not
# from a source. Bag geoms have a higher contact priority, so the bag friction
# decides every bag-to-hold contact.
FRICTION_FLOOR = (0.35, 0.005, 0.0001)
FRICTION_LINER = (0.30, 0.005, 0.0001)


# ---------------------------------------------------------------- small math
def _quat_about_x(angle):
    """Quaternion (w, x, y, z) of a rotation by angle (rad) about the x axis."""
    return [math.cos(angle / 2.0), math.sin(angle / 2.0), 0.0, 0.0]


def look_at(pos, target, up=(0.0, 0.0, 1.0)):
    """Camera orientation looking from pos to target with the given up vector.

    Returns (quat, xyaxes): the MuJoCo camera quaternion (w, x, y, z) and the
    camera x and y axes as six numbers.
    """
    pos = np.asarray(pos, float)
    f = np.asarray(target, float) - pos
    f /= np.linalg.norm(f)
    r = np.cross(f, np.asarray(up, float))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    mat = np.stack([r, u, -f], axis=1)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, mat.flatten())
    return quat, np.concatenate([r, u])


def _refine_chain(chain, zs, eps=1e-4):
    """Insert points at the given heights into a wall chain (sorted by z)."""
    pts = [tuple(p) for p in chain]
    for zc in zs:
        for i in range(len(pts) - 1):
            (y0, z0), (y1, z1) = pts[i], pts[i + 1]
            if z0 + eps < zc < z1 - eps:
                t = (zc - z0) / (z1 - z0)
                pts.insert(i + 1, (y0 + t * (y1 - y0), zc))
                break
    return pts


@dataclass
class _Edge:
    """One edge of the cross-section polygon, from p0 to p1 in (y, z)."""

    name: str
    p0: np.ndarray
    p1: np.ndarray
    kind: str  # floor, ceiling, wall
    side: int  # +1, -1 or 0
    level: int  # wall segment index from the floor up

    @property
    def length(self):
        """Edge length (m)."""
        return float(np.linalg.norm(self.p1 - self.p0))

    @property
    def dir(self):
        """Unit direction from p0 to p1."""
        return (self.p1 - self.p0) / self.length

    @property
    def n_out(self):
        """Unit normal pointing out of the hold (the polygon is counter-clockwise)."""
        e = self.dir
        return np.array([e[1], -e[0]])

    @property
    def angle(self):
        """Angle of the edge direction in the yz plane (rad)."""
        e = self.dir
        return math.atan2(e[1], e[0])

    @property
    def zmid(self):
        """Height of the edge midpoint (m)."""
        return 0.5 * (self.p0[1] + self.p1[1])


def _edges(hold: HoldSpec):
    """Edges of the counter-clockwise cross-section.

    The wall chain on the door side gets extra points at the sill and the
    door top, so whole edges lie inside the door band.
    """
    right = list(hold.right_wall)
    z0, z1 = hold.door_sill, hold.door_sill + hold.door_height
    door_chain = _refine_chain(right, [z0, z1])
    right_chain = door_chain if hold.door_side > 0 else right
    left_chain = door_chain if hold.door_side < 0 else right
    left_chain = [(-y, z) for (y, z) in left_chain]
    edges = []
    F = hold.floor_width
    edges.append(_Edge("floor", np.array([-F / 2, 0.0]), np.array([F / 2, 0.0]), "floor", 0, -1))
    for i in range(len(right_chain) - 1):
        edges.append(_Edge(f"wall_r{i}", np.array(right_chain[i]), np.array(right_chain[i + 1]), "wall", +1, i))
    yt = right_chain[-1][0]
    edges.append(_Edge("ceiling", np.array([yt, hold.height]), np.array([-yt, hold.height]), "ceiling", 0, -1))
    for i in reversed(range(len(left_chain) - 1)):
        edges.append(_Edge(f"wall_l{i}", np.array(left_chain[i + 1]), np.array(left_chain[i]), "wall", -1, i))
    return edges


def _in_door_band(edge: _Edge, hold: HoldSpec, eps=1e-4):
    """Whether a wall edge on the door side lies between the door sill and the door top."""
    if edge.kind != "wall" or edge.side != hold.door_side:
        return False
    z0, z1 = hold.door_sill, hold.door_sill + hold.door_height
    lo, hi = sorted((edge.p0[1], edge.p1[1]))
    return lo >= z0 - eps and hi <= z1 + eps


def _x_breaks(hold: HoldSpec):
    """Panel joints along x: the bay ends, the door edges, then even panels."""
    xd0 = hold.door_x - hold.door_width / 2
    xd1 = hold.door_x + hold.door_width / 2
    br = [hold.x_min, xd0, xd1]
    rest = hold.x_max - xd1
    n = max(1, int(round(rest / PANEL_PITCH)))
    br += [xd1 + rest * (k + 1) / n for k in range(n)]
    return br


# ------------------------------------------------------------ assets
class _Assets:
    """Adds the textures and materials of one hold to a spec, each once, with the hold prefix."""

    def __init__(self, spec: mujoco.MjSpec, prefix: str, textured: bool):
        """With textured=False no texture files are made and materials are plain colors."""
        self.spec = spec
        self.p = prefix
        self.textured = textured
        self.paths = ensure_textures() if textured else {}
        self.names = {}

    def tex(self, key):
        """Add the texture `key` once and return its name."""
        name = f"{self.p}_tex_{key}"
        if self.spec.texture(name) is None:
            self.spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(self.paths[key]))
        return name

    def mat(
        self,
        key,
        rgba,
        tex=None,
        texrepeat=(1, 1),
        texuniform=False,
        specular=0.1,
        shininess=0.1,
        emission=0.0,
        reflectance=0.0,
    ):
        """Add the material `key` once and return its name. The texture is used only when textured."""
        name = f"{self.p}_mat_{key}"
        if self.spec.material(name) is None:
            m = self.spec.add_material(name=name)
            m.rgba = list(rgba)
            m.specular = specular
            m.shininess = shininess
            m.emission = emission
            m.reflectance = reflectance
            if tex is not None and self.textured:
                tx = [""] * int(mujoco.mjtTextureRole.mjNTEXROLE)
                tx[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = self.tex(tex)
                m.textures = tx
                m.texrepeat = list(texrepeat)
                m.texuniform = texuniform
        return name


# ------------------------------------------------------------ main entry
def add_hold(
    spec: mujoco.MjSpec,
    hold: HoldSpec,
    *,
    nets: bool = False,
    visual_detail: bool = True,
    prefix: str = "hold",
    n_lights: int | None = None,
    set_visual: bool = True,
    structure: bool = False,
) -> dict:
    """Add one cargo hold to `spec` (static geoms in the world body).

    Returns metadata: dims, width_at(z), door pose, camera poses, and the
    names of the collision geoms, visual geoms, ceiling geoms and lights.
    nets adds a cargo net at the deep end wall. visual_detail=False uses plain
    colored panels without textures or small fixtures. prefix starts every
    name. n_lights sets the number of ceiling lights (default from the hold
    length). set_visual sets the offscreen size, shadows, headlight and
    skybox. structure=True adds the fuselage frames and skin around the
    liner. They are only seen in cut-away figures, so they are off by default.
    """
    P = prefix
    wb = spec.worldbody
    L, H = hold.section_length, hold.height
    x0, x1 = hold.x_min, hold.x_max
    xd0 = hold.door_x - hold.door_width / 2
    xd1 = hold.door_x + hold.door_width / 2
    z_s, z_t = hold.door_sill, hold.door_sill + hold.door_height
    side = hold.door_side
    half_top = hold.top_width / 2
    y_skin = float(hold.half_width_at(z_t)) + SKIN_GAP
    edges = _edges(hold)

    col_names, vis_names, ceil_names, light_names = [], [], [], []

    def add_col(name, pos, size, quat=(1, 0, 0, 0), friction=FRICTION_LINER):
        """Add a static collision box (group 3) and record its name."""
        g = wb.add_geom(
            name=f"{P}_col_{name}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=list(map(float, pos)),
            size=list(map(float, size)),
            quat=list(map(float, quat)),
        )
        g.contype = 1
        g.conaffinity = 1
        g.group = COLLISION_GROUP
        g.friction = list(friction)
        g.rgba = [0.6, 0.6, 0.65, 0.25]
        col_names.append(g.name)
        return g

    A = _Assets(spec, P, textured=visual_detail)

    def add_vis(
        name, pos, size, quat=(1, 0, 0, 0), material=None, rgba=None, gtype=mujoco.mjtGeom.mjGEOM_BOX, ceiling=False
    ):
        """Add a visual geom without contacts or mass (group 1). ceiling=True also records it as a ceiling geom."""
        g = wb.add_geom(
            name=f"{P}_vis_{name}",
            type=gtype,
            pos=list(map(float, pos)),
            size=list(map(float, size)),
            quat=list(map(float, quat)),
        )
        g.contype = 0
        g.conaffinity = 0
        g.group = VISUAL_GROUP
        g.density = 0.0
        if material is not None:
            g.material = material
        if rgba is not None:
            g.rgba = list(rgba)
        vis_names.append(g.name)
        if ceiling:
            ceil_names.append(g.name)
        return g

    # ---------------------------------------------------------- collision
    t = WALL_T
    hx = 0.5 * (x1 - x0) + t
    xc = 0.5 * (x0 + x1)
    for e in edges:
        mid = 0.5 * (e.p0 + e.p1) + e.n_out * (t / 2)
        q = _quat_about_x(e.angle)
        fr = FRICTION_FLOOR if e.kind == "floor" else FRICTION_LINER
        if _in_door_band(e, hold):
            # split around the door opening
            for tag, a, b in (("a", x0 - t, xd0), ("b", xd1, x1 + t)):
                add_col(
                    f"{e.name}_{tag}", (0.5 * (a + b), mid[0], mid[1]), (0.5 * (b - a), e.length / 2 + t, t / 2), q, fr
                )
        else:
            add_col(e.name, (xc, mid[0], mid[1]), (hx, e.length / 2 + t, t / 2), q, fr)
    end_size = (t / 2, half_top + t, H / 2 + t)
    add_col("end_wall", (x1 + t / 2, 0.0, H / 2), end_size)
    add_col("bulkhead", (x0 - t / 2, 0.0, H / 2), end_size)
    # door sill: a short floor through the door tunnel, top at the sill height
    y_in = float(hold.half_width_at(z_s)) - 0.02
    add_col(
        "door_sill",
        (hold.door_x, side * 0.5 * (y_in + y_skin), z_s - 0.02),
        (hold.door_width / 2, 0.5 * (y_skin - y_in), 0.02),
        friction=FRICTION_FLOOR,
    )

    # ---------------------------------------------------------- materials
    if visual_detail:
        m_liner = A.mat("liner", (1, 1, 1, 1), tex="liner", specular=0.08, shininess=0.15)
        m_liner_low = A.mat("liner_low", (1, 1, 1, 1), tex="liner_low", specular=0.1, shininess=0.15)
        m_ceiling = A.mat("ceiling", (1, 1, 1, 1), tex="ceiling", specular=0.05, shininess=0.1, emission=0.34)
        m_tile = A.mat(
            "liner_tile",
            (1, 1, 1, 1),
            tex="liner_tile",
            texrepeat=(1.5, 1.5),
            texuniform=True,
            specular=0.08,
            shininess=0.15,
        )
        m_floor = A.mat("floor", (0.86, 0.86, 0.86, 1), tex="floor", specular=0.55, shininess=0.45)
        m_hazard = A.mat("hazard", (1, 1, 1, 1), tex="hazard", specular=0.3, shininess=0.4)
        m_plac_load = A.mat("placard_load", (1, 1, 1, 1), tex="placard_load", specular=0.2, shininess=0.3)
        m_plac_net = A.mat("placard_net", (1, 1, 1, 1), tex="placard_net", specular=0.2, shininess=0.3)
        m_outside = A.mat("outside", (1, 1, 1, 1), tex="outside", specular=0.0, shininess=0.0, emission=1.0)
    else:
        m_liner = m_liner_low = m_tile = A.mat("liner_plain", (0.80, 0.77, 0.69, 1))
        m_ceiling = A.mat("ceiling_plain", (0.85, 0.83, 0.77, 1), emission=0.34)
        m_floor = A.mat("floor_plain", (0.62, 0.63, 0.64, 1), specular=0.4, shininess=0.5)
        m_hazard = A.mat("hazard_plain", (0.85, 0.68, 0.15, 1))
        m_plac_load = m_plac_net = None
        m_outside = A.mat("outside_plain", (0.80, 0.84, 0.90, 1), specular=0.0, shininess=0.0, emission=1.0)
    m_backing = A.mat("backing", (0.13, 0.12, 0.11, 1), specular=0.0, shininess=0.0)
    m_rail = A.mat("rail", (0.30, 0.31, 0.33, 1), specular=0.6, shininess=0.7)
    m_frame = A.mat("door_frame", (0.72, 0.73, 0.74, 1), specular=0.35, shininess=0.4)
    m_lens = A.mat("lens", (1.0, 0.93, 0.80, 1), specular=0.0, shininess=0.0, emission=1.0)
    m_housing = A.mat("housing", (0.55, 0.56, 0.57, 1), specular=0.4, shininess=0.5)
    m_net = A.mat("net", (0.20, 0.24, 0.16, 1), specular=0.05, shininess=0.05)
    m_net_edge = A.mat("net_edge", (0.75, 0.42, 0.10, 1), specular=0.05, shininess=0.05)

    breaks = _x_breaks(hold)
    intervals = list(zip(breaks[:-1], breaks[1:]))
    # Small color differences between liner panels, like panels replaced at
    # different times. Fixed seed per hold so renders repeat.
    tint_rng = np.random.default_rng(sum(map(ord, hold.name)))

    def tint():
        """Random rgba tint of one liner panel (mostly slightly darker and warmer, sometimes brighter and bluer)."""
        if tint_rng.random() < 0.06:
            b = tint_rng.uniform(1.0, 1.04)
            return (b * 0.985, b * 0.99, b, 1.0)
        b = float(np.clip(tint_rng.normal(0.985, 0.02), 0.93, 1.0))
        return (b, b * tint_rng.uniform(0.985, 1.0), b * tint_rng.uniform(0.96, 0.995), 1.0)

    # ---------------------------------------------------------- visual shell
    if visual_detail:
        for e in edges:
            q = _quat_about_x(e.angle)
            half_len = e.length / 2
            mid = 0.5 * (e.p0 + e.p1)
            if e.kind == "floor":
                continue
            # dark backing behind the panel gaps (cut at the door opening)
            bmid = mid + e.n_out * (PANEL_T + 0.006)
            spans = [(x0, xd0), (xd1, x1)] if _in_door_band(e, hold) else [(x0, x1)]
            for k, (a, b) in enumerate(spans):
                add_vis(
                    f"{e.name}_backing{k}",
                    (0.5 * (a + b), bmid[0], bmid[1]),
                    (0.5 * (b - a), half_len + 0.01, 0.004),
                    q,
                    m_backing,
                    ceiling=(e.kind == "ceiling"),
                )
            pmid = mid + e.n_out * (PANEL_T / 2)
            if e.kind == "ceiling":
                # three panels across the ceiling
                n_across = 3
                for i_a in range(n_across):
                    s0 = -half_len + 2 * half_len * i_a / n_across
                    s1 = -half_len + 2 * half_len * (i_a + 1) / n_across
                    c_s = 0.5 * (s0 + s1)
                    pc = pmid + e.dir * c_s
                    for k, (a, b) in enumerate(intervals):
                        add_vis(
                            f"ceiling_{i_a}_{k}",
                            (0.5 * (a + b), pc[0], pc[1]),
                            (0.5 * (b - a) - SEAM / 2, 0.5 * (s1 - s0) - SEAM / 2, PANEL_T / 2),
                            q,
                            m_ceiling,
                            rgba=tint(),
                            ceiling=True,
                        )
                continue
            mat = m_liner_low if e.level == 0 else m_liner
            door_band = _in_door_band(e, hold)
            for k, (a, b) in enumerate(intervals):
                if door_band and a >= xd0 - 1e-6 and b <= xd1 + 1e-6:
                    continue
                add_vis(
                    f"{e.name}_p{k}",
                    (0.5 * (a + b), pmid[0], pmid[1]),
                    (0.5 * (b - a) - SEAM / 2, half_len - SEAM / 2, PANEL_T / 2),
                    q,
                    mat,
                    rgba=tint(),
                )

        # floor: panels, seams, rails
        F = hold.floor_width
        add_vis("floor_backing", (xc, 0.0, -0.016), (hx - t, F / 2 + 0.02, 0.004), material=m_backing)
        n_fy = 2
        for j in range(n_fy):
            ya = -F / 2 + F * j / n_fy
            yb = -F / 2 + F * (j + 1) / n_fy
            for k, (a, b) in enumerate(intervals):
                add_vis(
                    f"floor_{j}_{k}",
                    (0.5 * (a + b), 0.5 * (ya + yb), -0.006),
                    (0.5 * (b - a) - 0.002, 0.5 * (yb - ya) - 0.002, 0.006),
                    material=m_floor,
                )
        for j, yr in enumerate((-F / 2 + 0.11, F / 2 - 0.11)):
            add_vis(f"rail_{j}", (xc, yr, -0.0045), (hx - t, 0.018, 0.006), material=m_rail)
            # tie-down fittings along the rails
            for k, xf in enumerate(np.arange(x0 + 0.5, x1 - 0.2, 1.0)):
                add_vis(f"fitting_{j}_{k}", (xf, yr, 0.0005), (0.022, 0.012, 0.0015), material=m_housing)
        # angle trim where the floor meets the walls
        for j, s in enumerate((-1, 1)):
            add_vis(f"floor_trim_{j}", (xc, s * (F / 2 + 0.006), 0.002), (hx - t, 0.012, 0.004), material=m_rail)
    else:
        for e in edges:
            q = _quat_about_x(e.angle)
            mid = 0.5 * (e.p0 + e.p1) + e.n_out * (PANEL_T / 2)
            mat = {"floor": m_floor, "ceiling": m_ceiling}.get(e.kind, m_liner)
            if _in_door_band(e, hold):
                for tag, a, b in (("a", x0, xd0), ("b", xd1, x1)):
                    add_vis(
                        f"{e.name}_{tag}",
                        (0.5 * (a + b), mid[0], mid[1]),
                        (0.5 * (b - a), e.length / 2, PANEL_T / 2),
                        q,
                        mat,
                    )
            else:
                add_vis(
                    e.name,
                    (xc, mid[0], mid[1]),
                    (0.5 * (x1 - x0), e.length / 2, PANEL_T / 2),
                    q,
                    mat,
                    ceiling=(e.kind == "ceiling"),
                )

    # ---------------------------------------------------------- end walls
    def end_wall(tag, x_face, sign):
        """Add an end wall of horizontal strips that follow the cross-section.

        The face is at x_face and the thickness goes toward -sign (sign = +1
        means the wall faces +x).
        """
        n_strip = max(6, int(round(H / 0.12)))
        hs = H / n_strip
        for i in range(n_strip):
            za, zb = i * hs, (i + 1) * hs
            hw = float(hold.half_width_at(zb))
            add_vis(
                f"{tag}_s{i}",
                (x_face - sign * PANEL_T / 2, 0.0, 0.5 * (za + zb)),
                (PANEL_T / 2, hw, hs / 2),
                material=m_tile,
            )
        add_vis(
            f"{tag}_backing",
            (x_face - sign * (PANEL_T + 0.01), 0.0, H / 2),
            (0.004, half_top, H / 2),
            material=m_backing,
        )
        # vertical stiffeners
        for j, yv in enumerate((-0.35 * hold.floor_width, 0.35 * hold.floor_width)):
            add_vis(
                f"{tag}_stiff{j}",
                (x_face + sign * 0.006, yv, H / 2),
                (0.006, 0.03, H / 2 - 0.004),
                material=m_liner_low,
            )
        # kick plate at the bottom
        add_vis(
            f"{tag}_kick",
            (x_face + sign * 0.004, 0.0, 0.11),
            (0.004, float(hold.half_width_at(0.0)) + 0.02, 0.11),
            material=m_liner_low,
        )

    end_wall("end", x1, -1)
    end_wall("bulk", x0, +1)

    # ---------------------------------------------------------- door surround
    # the opening runs from the liner out to the fuselage skin
    y_out = y_skin
    yi_top = float(hold.half_width_at(z_t))
    yi_bot = float(hold.half_width_at(z_s))
    # door sill: a floor plate out to the threshold, then a striped threshold
    # strip at the skin. Tops are flush with the sill height.
    y_thr = y_out - 0.10
    add_vis(
        "door_sill",
        (hold.door_x, side * 0.5 * (yi_bot - 0.03 + y_thr), z_s - 0.005),
        (hold.door_width / 2 + 0.03, 0.5 * (y_thr - yi_bot + 0.03), 0.005),
        material=m_floor,
    )
    add_vis(
        "door_threshold",
        (hold.door_x, side * 0.5 * (y_thr + y_out), z_s - 0.004),
        (hold.door_width / 2 + 0.03, 0.5 * (y_out - y_thr), 0.004),
        material=m_hazard,
    )
    # lintel above the opening
    if z_t < H - 1e-3:
        add_vis(
            "door_lintel",
            (hold.door_x, side * 0.5 * (yi_top + y_out), z_t + 0.015),
            (hold.door_width / 2 + 0.03, 0.5 * (y_out - yi_top), 0.015),
            material=m_frame,
        )
    # jambs: plates at the two door edges that fill the space between the
    # liner chain and the skin. Each piece is a convex trapezoid prism.
    zc = 0.5 * (z_s + z_t)
    band = [e for e in edges if _in_door_band(e, hold)]
    for j, xj in enumerate((xd0 - 0.015, xd1 + 0.015)):
        for e in band:
            (ya, za), (yb, zb) = sorted([tuple(abs(e.p0)), tuple(abs(e.p1))], key=lambda p: p[1])
            quad = [(ya, za), (yb, zb), (y_out, zb), (y_out, za)]
            verts = []
            for dx in (-0.015, 0.015):
                for yy, zz in quad:
                    verts += [dx, side * yy, zz]
            mname = f"{P}_mesh_jamb{j}_{e.name}"
            spec.add_mesh(name=mname, uservert=verts)
            g = add_vis(
                f"door_jamb{j}_{e.name}", (xj, 0.0, 0.0), (0, 0, 0), material=m_frame, gtype=mujoco.mjtGeom.mjGEOM_MESH
            )
            g.meshname = mname
    # trim strips on the liner around the opening (follow the wall chain)
    for e in edges:
        if _in_door_band(e, hold):
            q = _quat_about_x(e.angle)
            mid = 0.5 * (e.p0 + e.p1) + e.n_out * (PANEL_T / 2)
            for j, xj in enumerate((xd0 - 0.02, xd1 + 0.02)):
                add_vis(
                    f"door_trim_{e.name}_{j}",
                    (xj, mid[0] - e.n_out[0] * 0.004, mid[1] - e.n_out[1] * 0.004),
                    (0.02, e.length / 2, PANEL_T / 2 + 0.002),
                    q,
                    m_frame,
                )
    # outside: the closed-looking skin edge, a frame around the opening
    for j, xj in enumerate((xd0 - 0.06, xd1 + 0.06)):
        add_vis(
            f"door_skin{j}", (xj, side * (y_out + 0.01), zc), (0.06, 0.01, 0.5 * (z_t - z_s) + 0.06), material=m_frame
        )

    # daylight card just outside the door, seen through the opening
    add_vis(
        "door_outside",
        (hold.door_x, side * (y_out + 0.05), 0.5 * (z_s - 0.30 + z_t + 0.03)),
        (hold.door_width / 2 + 0.08, 0.004, 0.5 * (z_t + 0.03 - z_s + 0.30)),
        material=m_outside,
    )

    # ---------------------------------------------------------- structure
    if structure:
        m_skin = A.mat("skin", (0.62, 0.67, 0.60, 1), specular=0.25, shininess=0.3)
        m_frames = A.mat("frames", (0.56, 0.63, 0.52, 1), specular=0.3, shininess=0.35)
        m_insul = A.mat("insulation", (0.70, 0.70, 0.66, 1), specular=0.15, shininess=0.2)
        gap = SKIN_GAP
        frame_x = np.arange(x0 + FRAME_PITCH / 2, x1, FRAME_PITCH)
        shell = [e for e in edges if e.kind != "ceiling"]
        for e in shell:
            q = _quat_about_x(e.angle)
            mid = 0.5 * (e.p0 + e.p1)
            ext = 0.02 + gap * 0.5
            door_band = _in_door_band(e, hold)
            spans = [(x0, xd0 - 0.12), (xd1 + 0.12, x1)] if door_band else [(x0, x1)]
            smid = mid + e.n_out * (gap + 0.004)
            imid = mid + e.n_out * (PANEL_T + 0.02)
            for k, (a, b) in enumerate(spans):
                add_vis(
                    f"skin_{e.name}_{k}",
                    (0.5 * (a + b), smid[0], smid[1]),
                    (0.5 * (b - a), e.length / 2 + ext, 0.004),
                    q,
                    m_skin,
                )
                add_vis(
                    f"insul_{e.name}_{k}",
                    (0.5 * (a + b), imid[0], imid[1]),
                    (0.5 * (b - a), e.length / 2, 0.006),
                    q,
                    m_insul,
                )
            fmid = mid + e.n_out * (PANEL_T + 0.5 * gap)
            for k, xf in enumerate(frame_x):
                if door_band and xd0 - 0.12 < xf < xd1 + 0.12:
                    continue
                add_vis(
                    f"frame_{e.name}_{k}",
                    (xf, fmid[0], fmid[1]),
                    (0.012, e.length / 2 + 0.01, 0.5 * gap - 0.004),
                    q,
                    m_frames,
                )
        # short upright skin above the top wall segment, up to the cabin floor beams
        for sgn in (-1, 1):
            yy = sgn * (half_top + gap)
            add_vis(
                f"skin_top_{'r' if sgn > 0 else 'l'}",
                (xc, yy, H + 0.06),
                (0.5 * (x1 - x0), 0.004, 0.08),
                material=m_skin,
            )
        # floor beams above the ceiling, cut at the top, one per frame
        for k, xf in enumerate(frame_x):
            add_vis(
                f"floor_beam{k}",
                (xf, 0.0, H + PANEL_T + 0.06),
                (0.02, half_top + gap, 0.06),
                material=m_frames,
                ceiling=True,
            )

    # ---------------------------------------------------------- placards
    if visual_detail and m_plac_load is not None:
        add_vis(
            "placard_load",
            (x0 + 0.003, -side * 0.25 * hold.floor_width, 0.62 * H),
            (0.002, 0.16, 0.08),
            material=m_plac_load,
        )
        add_vis(
            "placard_net",
            (x1 - 0.003, side * 0.35 * hold.floor_width, 0.75 * H),
            (0.002, 0.12, 0.06),
            material=m_plac_net,
        )

    # ---------------------------------------------------------- lights
    if n_lights is None:
        n_lights = int(np.clip(round((x1 - x0) / 1.7), 3, 5))
    light_x = [x0 + (i + 0.5) * (x1 - x0) / n_lights for i in range(n_lights)]
    for i, xl in enumerate(light_x):
        add_vis(f"light_housing{i}", (xl, 0.0, H - 0.006), (0.32, 0.06, 0.006), material=m_housing, ceiling=True)
        add_vis(f"light_lens{i}", (xl, 0.0, H - 0.0125), (0.29, 0.035, 0.002), material=m_lens, ceiling=True)
        lt = wb.add_light(name=f"{P}_light{i}", pos=[xl, 0.0, H - 0.03], dir=[0.0, 0.0, -1.0])
        lt.type = mujoco.mjtLightType.mjLIGHT_SPOT
        lt.castshadow = True
        lt.diffuse = [0.98, 0.88, 0.72]
        lt.specular = [0.35, 0.32, 0.27]
        lt.ambient = [0.070, 0.065, 0.058]
        lt.attenuation = [0.60, 0.0, 0.40]
        lt.cutoff = 85.0
        lt.exponent = 1.2
        light_names.append(lt.name)
    # smoke detectors and fire suppression nozzles between the lights
    if visual_detail:
        m_white = A.mat("detector", (0.90, 0.90, 0.88, 1), specular=0.3, shininess=0.4)
        for i in range(len(light_x) - 1):
            xm = 0.5 * (light_x[i] + light_x[i + 1])
            add_vis(
                f"detector{i}",
                (xm, -side * 0.28 * hold.top_width, H - 0.012),
                (0.055, 0.012),
                material=m_white,
                gtype=mujoco.mjtGeom.mjGEOM_CYLINDER,
                ceiling=True,
            )
            add_vis(
                f"nozzle{i}",
                (xm + 0.3, 0.0, H - 0.012),
                (0.018, 0.012),
                material=m_housing,
                gtype=mujoco.mjtGeom.mjGEOM_CYLINDER,
                ceiling=True,
            )
    # daylight through the door, only visible where the door lets it in (needs shadows)
    lt = wb.add_light(
        name=f"{P}_door_daylight",
        pos=[hold.door_x + 0.2, side * (y_out + 1.6), z_t + 1.0],
        dir=list(
            np.array([-0.15, -side * 1.6, -(z_t + 1.0) + 0.2]) / np.linalg.norm([-0.15, -1.6, -(z_t + 1.0) + 0.2])
        ),
    )
    lt.type = mujoco.mjtLightType.mjLIGHT_SPOT
    lt.castshadow = True
    lt.diffuse = [0.24, 0.27, 0.31]
    lt.specular = [0.05, 0.05, 0.05]
    lt.ambient = [0.0, 0.0, 0.0]
    lt.attenuation = [1.0, 0.0, 0.0]
    lt.cutoff = 32.0
    lt.exponent = 2.0
    light_names.append(lt.name)

    # ---------------------------------------------------------- nets
    if nets:
        xn = x1 - 0.05
        pitch = 0.22
        sw = 0.018
        for j, zh in enumerate(np.arange(0.12, H - 0.05, pitch)):
            hw = float(hold.half_width_at(zh)) - 0.01
            add_vis(f"net_h{j}", (xn, 0.0, zh), (0.003, hw, sw), material=m_net)
        for j, yv in enumerate(np.arange(-half_top + 0.1, half_top - 0.05, pitch)):
            # lowest z where this y is inside the section
            zs = np.linspace(0, H, 200)
            inside = zs[hold.half_width_at(zs) >= abs(yv) + 0.01]
            if inside.size == 0:
                continue
            za = float(inside[0])
            add_vis(f"net_v{j}", (xn - 0.004, yv, 0.5 * (za + H)), (0.003, sw, 0.5 * (H - za)), material=m_net)
        add_vis("net_top", (xn - 0.006, 0.0, H - 0.03), (0.004, half_top - 0.02, 0.022), material=m_net_edge)
        add_vis("net_bottom", (xn - 0.006, 0.0, 0.03), (0.004, hold.floor_width / 2, 0.022), material=m_net_edge)

    # ---------------------------------------------------------- visual settings
    if set_visual:
        v = spec.visual
        v.global_.offwidth = max(v.global_.offwidth, 1920)
        v.global_.offheight = max(v.global_.offheight, 1080)
        v.quality.shadowsize = max(v.quality.shadowsize, 4096)
        v.quality.offsamples = max(v.quality.offsamples, 4)
        v.headlight.ambient = [0.10, 0.10, 0.10]
        v.headlight.diffuse = [0.12, 0.12, 0.12]
        v.headlight.specular = [0.0, 0.0, 0.0]
        v.map.znear = 0.002
        v.map.shadowclip = 2.0
        if spec.texture(f"{P}_sky") is None and visual_detail:
            spec.add_texture(
                name=f"{P}_sky",
                type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                rgb1=[0.42, 0.45, 0.50],
                rgb2=[0.10, 0.10, 0.11],
                width=512,
                height=3072,
            )

    # ---------------------------------------------------------- cameras
    cams = {}

    def add_cam(key, pos, target, fovy):
        """Add a fixed camera looking from pos to target with vertical field of view fovy (deg)."""
        quat, xyaxes = look_at(pos, target)
        c = wb.add_camera(name=f"{P}_cam_{key}", pos=list(map(float, pos)), quat=list(map(float, quat)))
        c.fovy = fovy
        cams[key] = {
            "name": c.name,
            "pos": tuple(map(float, pos)),
            "quat": tuple(map(float, quat)),
            "xyaxes": tuple(map(float, xyaxes)),
            "fovy": fovy,
            "target": tuple(map(float, target)),
        }

    zc_door = min(z_s + 0.6 * hold.door_height, 0.8 * H)
    y_cam = side * 0.6 * float(hold.half_width_at(zc_door))
    add_cam("door", (xd1 - 0.2, y_cam, zc_door), (x1, -side * 0.10 * hold.top_width, 0.28 * H), 75.0)
    span = x1 - x0
    add_cam(
        "overview", (x0 - 0.10 * span, -side * 0.50 * span, H + 0.62 * span), (x0 + 0.52 * span, side * 0.10, 0.0), 38.0
    )
    cams["overview"]["hide_ceiling"] = True
    add_cam("deep", (x1 - 0.25, -side * 0.15, 0.6 * H), (x0, side * 0.2, 0.35 * H), 75.0)

    # ---------------------------------------------------------- metadata
    def width_at(z):
        """Full width of the cross-section at height z (m)."""
        return hold.width_at(z)

    door_center = np.array([hold.door_x, side * float(hold.half_width_at(zc)), zc])
    door_quat, _ = look_at(door_center, door_center + np.array([0.0, -side, 0.0]))
    meta = {
        "name": hold.name,
        "prefix": P,
        "hold": hold,
        "dims": {
            "section_length": L,
            "bay_length": hold.bay_length,
            "x_min": x0,
            "x_max": x1,
            "height": H,
            "floor_width": hold.floor_width,
            "top_width": hold.top_width,
            "polygon": [tuple(p) for p in hold.polygon],
            "area": hold.area,
        },
        "width_at": width_at,
        "half_width_at": hold.half_width_at,
        "door": {
            "center": tuple(map(float, door_center)),
            "quat_inward": tuple(map(float, door_quat)),
            "inward_normal": (0.0, -float(side), 0.0),
            "side": side,
            "width": hold.door_width,
            "height": hold.door_height,
            "x_range": (xd0, xd1),
            "z_range": (z_s, z_t),
            "sill_inner": (hold.door_x, side * yi_bot, z_s),
            "sill_outer": (hold.door_x, side * y_out, z_s),
            "inside_pad": (hold.door_x, side * max(0.0, hold.floor_width / 2 - 0.35), 0.0),
        },
        "cameras": cams,
        "geoms": {"collision": col_names, "visual": vis_names, "ceiling": ceil_names},
        "lights": light_names,
    }
    return meta


def set_ceiling_visible(model: mujoco.MjModel, meta: dict, visible: bool) -> None:
    """Show or hide the ceiling visuals (for cut-away figures).

    MuJoCo skips geoms whose alpha is zero, so hiding sets the alpha to zero
    and showing restores the alpha stored in meta. The ceiling collision box
    is never drawn.
    """
    key = "_ceiling_alpha"
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in meta["geoms"]["ceiling"]]
    if key not in meta:
        meta[key] = {i: float(model.geom_rgba[i, 3]) for i in ids}
    for i in ids:
        model.geom_rgba[i, 3] = meta[key][i] if visible else 0.0
