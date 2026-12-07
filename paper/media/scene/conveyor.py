"""Belt loader, door belts and extendable conveyor of the rendered scenes.

The benchmark scenes have only the belt end (the feeder pad). The figures and
the video also show how the bags reach it: a belt loader at the cargo door,
the apron under it, the fuselage skin around the door with a row of cabin
windows, and an extendable conveyor in the hold (a door section, a 90 degree
curve and nested telescopic lane sections). Every part is visual only and
placed with mocap bodies, so the robot and the bags are exactly those of the
benchmark scene. A hidden carrier body is kept so that the model has the same
bodies as the scenes of the paper renders.

Dimensions are estimates unless a source is given in the comment.
"""
from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from PIL import Image, ImageDraw, ImageFilter

from holdfast.hold.build import COLLISION_GROUP, SKIN_GAP, VISUAL_GROUP
from holdfast.hold.specs import HoldSpec
from holdfast.hold.textures import _noise, _to_img

from . import TEXTURES

# ---------------------------------------------------------------- dimensions
# Door sill height above the ground. 737-800 aft cargo door: 1.65 m at maximum
# weight to 1.80 m empty (Boeing 737NG airport planning document, section
# 2.3.2, row F), so I use the middle. A320 and A220 are my estimates.
SILL_GROUND = {"b737_aft": 1.72, "a320_aft": 2.10, "a220_aft": 1.60}
SILL_GROUND_DEFAULT = 1.80

# belt loader (sizes of a common diesel belt loader, my estimates from
# product sheets: 24 in belt, about 7.3 m conveyor, about 2 m wide)
BL_LENGTH = 7.30          # conveyor length along the boom (m)
BL_BELT_HW = 0.305        # half width of the 24 in belt (m)
BL_GUARD_H = 0.16         # side guard height above the belt (m)
BL_REAR_H = 0.62          # belt height at the rear end above the ground (m)
BL_TIP_GAP = 0.15         # front drum to fuselage skin (m)
BL_CHASSIS_HW = 0.85      # chassis half width (m)
BL_WHEEL_R = 0.29         # tyre radius (m)

# extendable conveyor in the hold
BELT_HW = 0.22            # half width of the in-hold belt (m)
RAIL_W = 0.03             # side rail width (m)
RAIL_H = 0.035            # side rail height above the belt (m)
BED_D = 0.06              # depth of the bed under the belt (m)
SECTION_L = 1.20          # length of one telescopic lane section (m)
DOOR_L = 1.00             # length of one door section (m)
CURVE_R = 0.40            # radius of the 90 degree curve, belt center line (m)
CURVE_SEG = 6             # straight pieces that draw the curve
RAMP_L = 0.45             # ramp after the curve, from the door belt height up to the belt end height (m)
DOOR_CLEAR = 0.86         # bag height the door crossing must leave room for (m)

PARK = (-40.0, 0.0, -40.0)  # where unused conveyor parts wait (far below the apron)

# carrier: the moving belt surface
CARRIER_GROUP_BIT = 4     # contype of the carrier, added to the bag conaffinity
CARRIER_MASS = 400.0


def _mat(spec, name, rgba, specular=0.2, shininess=0.2, tex=None, texrepeat=(1, 1), texuniform=True):
    if spec.material(name) is None:
        m = spec.add_material(name=name)
        m.rgba = list(rgba)
        m.specular = specular
        m.shininess = shininess
        if tex is not None:
            tx = [""] * int(mujoco.mjtTextureRole.mjNTEXROLE)
            tx[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = tex
            m.textures = tx
            m.texrepeat = list(texrepeat)
            m.texuniform = texuniform
    return name



def _belt_texture(seed=21, size=256):
    """Black rubber belt with low transverse ribs, light wear and dust."""
    rng = np.random.default_rng(seed)
    base = 30.0 + 10.0 * _noise((size, size), rng, beta=2.5)
    yy = np.arange(size)[:, None] * np.ones((1, size))
    ph = (yy % (size // 4)) / (size // 4)
    rib = np.where(ph < 0.10, 14.0, 0.0) - np.where((ph >= 0.10) & (ph < 0.16), 9.0, 0.0)
    wear = 12.0 * _noise((size, size), rng, beta=1.4, aniso=(0.2, 1.0))
    v = base + rib + wear
    rgb = np.stack([v, v, v * 1.04], axis=-1)
    return _to_img(rgb).filter(ImageFilter.GaussianBlur(0.6))


def _apron_texture(seed=22, size=512):
    """Light concrete apron: mottled gray, one slab joint along two edges, a few dark marks."""
    rng = np.random.default_rng(seed)
    v = 150.0 + 26.0 * (_noise((size, size), rng, beta=2.2) - 0.5) + 10.0 * (rng.random((size, size)) - 0.5)
    rgb = np.stack([v, v * 0.995, v * 0.97], axis=-1)
    im = _to_img(rgb)
    dr = ImageDraw.Draw(im)
    for _ in range(7):
        x, y = rng.integers(0, size, 2)
        r = int(rng.integers(12, 40))
        dr.ellipse([x - r, y - r // 2, x + r, y + r // 2], fill=(118, 116, 112))
    dr.line([(0, 1), (size, 1)], fill=(70, 70, 68), width=3)
    dr.line([(1, 0), (1, size)], fill=(70, 70, 68), width=3)
    return im.filter(ImageFilter.GaussianBlur(0.8))


def conveyor_textures() -> dict[str, Path]:
    """Write the belt and apron textures once (fixed seeds, the same on every machine)."""
    TEXTURES.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, fn in (("belt", _belt_texture), ("apron", _apron_texture)):
        p = TEXTURES / f"conveyor_{name}.png"
        if not p.exists():
            fn().save(p)
        paths[name] = p
    return paths

def _textures(spec, prefix):
    """Procedural textures from the conveyor texture folder (written on first use)."""
    paths = conveyor_textures()
    names = {}
    for key, p in paths.items():
        n = f"{prefix}_tex_{key}"
        if spec.texture(n) is None:
            spec.add_texture(name=n, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(p))
        names[key] = n
    return names


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(-1))
    return q


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class _Parts:
    """Adds visual geoms to one body. Frame: a rotation R and an origin O, so
    local points p map to O + R p."""

    def __init__(self, body, prefix, names, R=np.eye(3), O=(0.0, 0.0, 0.0)):
        self.body = body
        self.p = prefix
        self.names = names
        self.R = np.asarray(R, float)
        self.O = np.asarray(O, float)

    def geom(self, name, gtype, pos, size, material, R_local=np.eye(3), rgba=None):
        g = self.body.add_geom(name=f"{self.p}_{name}", type=gtype,
                               pos=list(map(float, self.O + self.R @ np.asarray(pos, float))),
                               size=[float(s) for s in size],
                               quat=list(map(float, _quat(self.R @ np.asarray(R_local, float)))))
        g.contype = 0
        g.conaffinity = 0
        g.group = VISUAL_GROUP
        g.density = 0.0
        g.material = material
        if rgba is not None:
            g.rgba = list(rgba)
        self.names.append(g.name)
        return g

    def box(self, name, lo, hi, material, R_local=np.eye(3)):
        """Box from local corner lo to hi (in the R_local frame around its center)."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        return self.geom(name, mujoco.mjtGeom.mjGEOM_BOX, 0.5 * (lo + hi), 0.5 * (hi - lo), material, R_local)

    def cyl(self, name, a, b, r, material):
        """Cylinder from local point a to b."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        L = float(np.linalg.norm(d))
        z = d / L
        x = np.cross([0.0, 0.0, 1.0], z) if abs(z[2]) < 0.9 else np.cross([1.0, 0.0, 0.0], z)
        x /= np.linalg.norm(x)
        R = np.column_stack([x, np.cross(z, x), z])
        return self.geom(name, mujoco.mjtGeom.mjGEOM_CYLINDER, 0.5 * (a + b), (r, L / 2), material, R)


# ====================================================================== parts
def _belt_section(parts: _Parts, tag: str, length: float, mats: dict, top: float = 0.0,
                  hw: float = BELT_HW, legs: bool = True, z_floor: float | None = None):
    """One straight in-hold conveyor section along local +x from 0 to length,
    belt top at local z = top: rubber belt, bed, two side rails, the end
    roller and two pairs of feet down to z_floor."""
    w = hw + RAIL_W
    parts.box(f"{tag}_belt", (0.0, -hw, top - 0.008), (length, hw, top), mats["belt"])
    parts.box(f"{tag}_bed", (0.0, -w + 0.004, top - BED_D), (length, w - 0.004, top - 0.008), mats["frame"])
    for j, s in enumerate((-1, 1)):
        parts.box(f"{tag}_rail{j}", (0.0, s * hw if s > 0 else -w, top - BED_D + 0.01),
                  (length, w if s > 0 else -hw, top + RAIL_H), mats["rail"])
    parts.cyl(f"{tag}_roller", (length - 0.03, -hw, top - 0.03), (length - 0.03, hw, top - 0.03), 0.026,
              mats["roller"])
    if legs and z_floor is not None and top - BED_D - z_floor > 0.01:
        for i, xl in enumerate((0.15, length - 0.15)):
            parts.box(f"{tag}_foot{i}", (xl - 0.03, -0.6 * hw, z_floor), (xl + 0.03, 0.6 * hw, top - BED_D),
                      mats["frame_dark"])


def _belt_loader(spec, wb, prefix, names, mats, O, U, z_ground, z_tip):
    """Belt loader: chassis on four wheels, an inclined boom with a 24 in
    rubber belt and side guards, two lift struts, the front bumper and the
    driver station. O is the top of the front drum, U the horizontal
    direction from the loader into the aircraft."""
    Z = np.array([0.0, 0.0, 1.0])
    U = np.asarray(U, float)
    V = np.cross(Z, U)
    Rg = np.column_stack([U, V, Z])                      # ground frame
    rise = z_tip - (z_ground + BL_REAR_H)
    th = math.asin(max(-0.5, min(0.5, rise / BL_LENGTH)))
    a = U * math.cos(th) + Z * math.sin(th)
    n = -U * math.sin(th) + Z * math.cos(th)
    Rb = np.column_stack([a, V, n])                      # boom frame
    body = wb
    gp = _Parts(body, f"{prefix}_loader", names, Rg, (O[0], O[1], z_ground))   # local z = height above ground
    bp = _Parts(body, f"{prefix}_loader", names, Rb, O)                          # local z = 0 on the belt
    L = BL_LENGTH
    # boom: belt, bed, side beams, guards, drums
    bp.box("belt", (-L, -BL_BELT_HW, -0.010), (0.0, BL_BELT_HW, 0.0), mats["loader_belt"])
    bp.box("bed", (-L, -BL_BELT_HW - 0.02, -0.06), (0.0, BL_BELT_HW + 0.02, -0.010), mats["frame_dark"])
    for j, s in enumerate((-1, 1)):
        y0, y1 = sorted((s * (BL_BELT_HW + 0.02), s * (BL_BELT_HW + 0.10)))
        bp.box(f"beam{j}", (-L, y0, -0.28), (0.0, y1, 0.02), mats["grey"])
        g0, g1 = sorted((s * (BL_BELT_HW + 0.01), s * (BL_BELT_HW + 0.03)))
        bp.box(f"guard{j}", (-L + 0.2, g0, 0.0), (-0.05, g1, BL_GUARD_H), mats["guard"])
        bp.cyl(f"guard_top{j}", (-L + 0.2, s * (BL_BELT_HW + 0.02), BL_GUARD_H),
               (-0.05, s * (BL_BELT_HW + 0.02), BL_GUARD_H), 0.018, mats["yellow"])
        for i, uu in enumerate(np.linspace(-L + 0.6, -0.4, 6)):
            bp.box(f"guard_post{j}_{i}", (uu - 0.02, g0 - 0.01, -0.02), (uu + 0.02, g1 + 0.01, BL_GUARD_H),
                   mats["yellow"])
    for i, uu in enumerate((-0.06, -L + 0.06)):
        bp.cyl(f"drum{i}", (uu, -BL_BELT_HW, -0.06), (uu, BL_BELT_HW, -0.06), 0.055, mats["roller"])
    # rubber bumper and the yellow front frame that touches the fuselage
    bp.box("bumper_frame", (0.0, -0.42, -0.30), (0.10, 0.42, -0.10), mats["yellow"])
    bp.box("bumper", (0.10, -0.40, -0.28), (0.15, 0.40, -0.12), mats["rubber"])
    # front handrails for the ramp agent (folded down, so they do not touch the skin)
    for j, s in enumerate((-1, 1)):
        bp.cyl(f"handrail{j}", (-0.9, s * 0.40, 0.0), (-0.25, s * 0.40, 0.55), 0.02, mats["yellow"])
        bp.cyl(f"handrail_top{j}", (-0.25, s * 0.40, 0.55), (-1.4, s * 0.40, 0.55), 0.02, mats["yellow"])
    # chassis, engine cover, driver station on the ground frame
    u_front, u_rear = -1.15, -L + 0.75
    gp.box("chassis", (u_rear, -BL_CHASSIS_HW, 0.30), (u_front, BL_CHASSIS_HW, 0.52), mats["yellow"])
    gp.box("chassis_skirt", (u_rear + 0.05, -BL_CHASSIS_HW + 0.03, 0.22), (u_front - 0.05, BL_CHASSIS_HW - 0.03, 0.30),
           mats["frame_dark"])
    gp.box("engine", (u_rear + 0.10, -BL_CHASSIS_HW + 0.05, 0.52), (u_rear + 1.35, -0.38, 0.95), mats["yellow"])
    gp.box("grille", (u_rear + 0.095, -BL_CHASSIS_HW + 0.12, 0.60), (u_rear + 0.105, -0.45, 0.88), mats["frame_dark"])
    gp.box("seat", (u_rear + 1.55, 0.40, 0.52), (u_rear + 2.0, 0.80, 0.70), mats["seat"])
    gp.box("seat_back", (u_rear + 1.48, 0.40, 0.70), (u_rear + 1.56, 0.80, 1.15), mats["seat"])
    gp.cyl("steering_col", (u_rear + 2.35, 0.60, 0.52), (u_rear + 2.20, 0.60, 1.05), 0.03, mats["frame_dark"])
    gp.cyl("steering_wheel", (u_rear + 2.20, 0.60, 1.03), (u_rear + 2.17, 0.60, 1.07), 0.19, mats["rubber"])
    gp.box("dash", (u_rear + 2.30, 0.35, 0.52), (u_rear + 2.50, 0.84, 0.92), mats["yellow"])
    gp.box("beacon_post", (u_rear + 0.6, -0.08, 0.95), (u_rear + 0.64, -0.04, 1.30), mats["frame_dark"])
    gp.cyl("beacon", (u_rear + 0.62, -0.06, 1.30), (u_rear + 0.62, -0.06, 1.38), 0.05, mats["amber"])
    for i, uw in enumerate((u_rear + 0.55, u_front - 0.55)):
        for j, s in enumerate((-1, 1)):
            c0 = np.array([uw, s * (BL_CHASSIS_HW - 0.02), BL_WHEEL_R])
            c1 = np.array([uw, s * (BL_CHASSIS_HW + 0.20), BL_WHEEL_R])
            gp.cyl(f"tyre{i}{j}", c0, c1, BL_WHEEL_R, mats["tyre"])
            gp.cyl(f"hub{i}{j}", c1 - [0, s * 0.01, 0], c1 + [0, s * 0.005, 0], 0.15, mats["grey"])
    # lift struts from the chassis to the boom underside
    for i, ub in enumerate((-1.6, -L + 2.2)):
        top = np.asarray(O, float) + a * ub - n * 0.27
        p_top = Rg.T @ (top - np.array([O[0], O[1], z_ground]))
        for j, s in enumerate((-1, 1)):
            base = np.array([p_top[0] - 0.45, s * 0.30, 0.52])
            gp.cyl(f"strut{i}{j}", base, (p_top[0], s * 0.30, p_top[2]), 0.045, mats["grey"])
            gp.cyl(f"rod{i}{j}", 0.5 * (base + np.array([p_top[0], s * 0.30, p_top[2]])),
                   (p_top[0], s * 0.30, p_top[2]), 0.028, mats["chrome"])
    return dict(theta=th, a=a, n=n, U=U, V=V, length=L)


def _fuselage(spec, wb, prefix, names, mats, hold: HoldSpec, z_ground):
    """Door-side half of the fuselage skin with the door cut out, and a row of
    cabin windows. The skin is vertical at the door height (where the hold
    model puts the door surround) and curves in to the keel and up to the
    crown on a circle of the fuselage radius."""
    side = hold.door_side
    z_s, z_t = hold.door_sill, hold.door_sill + hold.door_height
    y_out = float(hold.half_width_at(z_t)) + SKIN_GAP
    radius = {"b737_aft": 1.88, "a320_aft": 1.975, "a220_aft": 1.85}.get(hold.name, 1.9)
    keel = 0.45
    zb = z_s - 0.05
    # chain (y >= 0, z) from the keel to the crown
    pts = []
    for t in np.linspace(0.0, 0.5 * math.pi, 9):
        pts.append((y_out * math.sin(t), zb - (zb + keel) * math.cos(t)))
    pts.append((y_out, z_s))
    pts.append((y_out, z_t))
    radius = max(radius, y_out + 0.05)
    zc = z_t + math.sqrt(radius * radius - y_out * y_out)
    a0 = math.atan2(z_t - zc, y_out)
    for t in np.linspace(a0, 0.5 * math.pi, 14)[1:]:
        pts.append((radius * math.cos(t), zc + radius * math.sin(t)))
    pts = np.array(pts)
    xd0 = hold.door_x - hold.door_width / 2 - 0.02
    xd1 = hold.door_x + hold.door_width / 2 + 0.02
    xs = [hold.x_min - 5.0, xd0, xd1, hold.x_max + 5.0]
    verts, faces = [], []
    for x in xs:
        for (y, z) in pts:
            verts.append((x, side * y, z))
    n = len(pts)
    for i in range(len(xs) - 1):
        for j in range(n - 1):
            if i == 1 and pts[j][1] >= z_s - 1e-6 and pts[j + 1][1] <= z_t + 1e-6:
                continue                                  # the door opening
            a, b = i * n + j, i * n + j + 1
            c, d = (i + 1) * n + j + 1, (i + 1) * n + j
            # outward normal (+y on the door side)
            if side > 0:
                faces += [(a, b, c), (a, c, d)]
            else:
                faces += [(a, d, c), (a, c, b)]
    mname = f"{prefix}_mesh_skin"
    m = spec.add_mesh(name=mname)
    m.uservert = [float(v) for p in verts for v in p]
    m.userface = [int(v) for f in faces for v in f]
    m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    g = wb.add_geom(name=f"{prefix}_skin", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mname)
    g.contype = 0
    g.conaffinity = 0
    g.group = VISUAL_GROUP
    g.density = 0.0
    g.material = mats["skin"]
    names.append(g.name)
    skin = [g.name]
    # cabin windows: dark panes on the skin, 20 in pitch
    zw = hold.height + 0.95
    if zw < zc + radius - 0.3:
        ang = math.asin(max(-1.0, min(1.0, (zw - zc) / radius)))
        yw = radius * math.cos(ang) + 0.004
        R = np.column_stack([[1.0, 0.0, 0.0], [0.0, math.sin(ang), -side * math.cos(ang)],
                             [0.0, side * math.cos(ang), math.sin(ang)]])
        for i, xw in enumerate(np.arange(hold.x_min - 4.0, hold.x_max + 4.0, 0.508)):
            g = wb.add_geom(name=f"{prefix}_window{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                            pos=[float(xw), float(side * yw), float(zw)], size=[0.115, 0.165, 0.0015],
                            quat=list(map(float, _quat(R))))
            g.contype = 0
            g.conaffinity = 0
            g.group = VISUAL_GROUP
            g.density = 0.0
            g.material = mats["window"]
            # a hair under full alpha: MuJoCo draws it in the transparent pass,
            # so the thin pane casts no ragged shadow onto the skin
            g.rgba = [0.10, 0.12, 0.15, 0.995]
            names.append(g.name)
            skin.append(g.name)
    # apron under the door side
    g = wb.add_geom(name=f"{prefix}_apron", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[float(hold.door_x), float(side * 10.0), float(z_ground - 0.05)], size=[60.0, 40.0, 0.05])
    g.contype = 0
    g.conaffinity = 0
    g.group = VISUAL_GROUP
    g.density = 0.0
    g.material = mats["apron"]
    names.append(g.name)
    return skin, [g.name]


# ====================================================================== entry
def add_conveyor(spec: mujoco.MjSpec, hold: HoldSpec, meta: dict, pad_top: float, prefix: str = "conv") -> dict:
    """Add the belt loader, the extendable conveyor and the
    carrier to spec. Call after add_hold. Returns the conveyor metadata."""
    wb = spec.worldbody
    tex = _textures(spec, prefix)
    P = prefix
    mats = {
        "belt": _mat(spec, f"{P}_mat_belt", (0.95, 0.95, 0.95, 1), 0.15, 0.25, tex["belt"], (3, 3)),
        "loader_belt": _mat(spec, f"{P}_mat_loader_belt", (0.95, 0.95, 0.95, 1), 0.15, 0.25, tex["belt"], (3, 3)),
        "frame": _mat(spec, f"{P}_mat_frame", (0.46, 0.48, 0.50, 1), 0.35, 0.35),
        "frame_dark": _mat(spec, f"{P}_mat_frame_dark", (0.20, 0.21, 0.22, 1), 0.25, 0.25),
        "rail": _mat(spec, f"{P}_mat_rail", (0.92, 0.70, 0.10, 1), 0.35, 0.40),
        "roller": _mat(spec, f"{P}_mat_roller", (0.62, 0.63, 0.65, 1), 0.6, 0.6),
        "yellow": _mat(spec, f"{P}_mat_yellow", (0.93, 0.68, 0.07, 1), 0.35, 0.45),
        "grey": _mat(spec, f"{P}_mat_grey", (0.50, 0.52, 0.54, 1), 0.40, 0.40),
        "guard": _mat(spec, f"{P}_mat_guard", (0.66, 0.68, 0.70, 1), 0.45, 0.45),
        "rubber": _mat(spec, f"{P}_mat_rubber", (0.06, 0.06, 0.06, 1), 0.10, 0.10),
        "tyre": _mat(spec, f"{P}_mat_tyre", (0.08, 0.08, 0.08, 1), 0.10, 0.15),
        "chrome": _mat(spec, f"{P}_mat_chrome", (0.80, 0.82, 0.85, 1), 0.9, 0.9),
        "seat": _mat(spec, f"{P}_mat_seat", (0.12, 0.12, 0.13, 1), 0.2, 0.2),
        "amber": _mat(spec, f"{P}_mat_amber", (1.0, 0.55, 0.05, 1), 0.5, 0.5),
        "skin": _mat(spec, f"{P}_mat_skin", (0.86, 0.87, 0.89, 1), 0.40, 0.50),
        "window": _mat(spec, f"{P}_mat_window", (0.10, 0.12, 0.15, 1), 0.8, 0.9),
        "apron": _mat(spec, f"{P}_mat_apron", (1, 1, 1, 1), 0.08, 0.1, tex["apron"], (0.25, 0.25)),
    }
    names, exterior, skin = [], [], []
    side = hold.door_side
    z_s, z_t = hold.door_sill, hold.door_sill + hold.door_height
    lights = []
    # a low door (737, A220): the belt crosses just above the sill, so a
    # standing bag of up to about DOOR_CLEAR still passes. A tall door
    # (A320): the belt stays at the belt end height.
    z_d = float(pad_top if z_t - pad_top >= DOOR_CLEAR else min(pad_top, z_s + 0.03))
    z_ground = z_s - SILL_GROUND.get(hold.name, SILL_GROUND_DEFAULT)
    y_out = float(hold.half_width_at(z_t)) + SKIN_GAP
    y_tip = y_out + BL_TIP_GAP
    O = np.array([hold.door_x, side * y_tip, z_d])
    U = np.array([0.0, -float(side), 0.0])
    loader = _belt_loader(spec, wb, P, names, mats, O, U, z_ground, z_d)
    loader.update(tip=tuple(map(float, O)))
    skin, ap = _fuselage(spec, wb, P, names, mats, hold, z_ground)
    exterior += skin + ap
    # the real outside is modeled now, so the daylight card goes away
    card = spec.geom(f"{meta['prefix']}_vis_door_outside")
    if card is not None:
        card.pos = [float(PARK[0]), 0.0, float(PARK[2])]
    # sun for the view from outside (off by default, the renderer turns it on)
    sun = wb.add_light(name=f"{P}_sun", pos=[float(hold.door_x + 6.0), float(side * 14.0), 12.0],
                       dir=list(map(float, np.array([-0.35, -side * 0.75, -0.9]) /
                                     np.linalg.norm([-0.35, -0.75, -0.9]))))
    sun.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    sun.diffuse = [0.95, 0.92, 0.86]
    sun.specular = [0.3, 0.3, 0.3]
    sun.ambient = [0.28, 0.29, 0.31]
    sun.castshadow = True
    sun.active = False
    lights.append(sun.name)

    # ------------------------------------------------------ mocap sections
    mocap = {}

    def add_mocap(name):
        b = wb.add_body(name=f"{P}_{name}", mocap=True, pos=list(PARK))
        mocap[name] = b.name
        return b

    # door sections: along local +x, laid along the door axis at run time
    for i in range(2):
        b = add_mocap(f"door{i}")
        _belt_section(_Parts(b, b.name, names), "s", DOOR_L, mats, top=-0.002 * i, hw=BELT_HW - 0.006 * i,
                      legs=False)
    # curve: frame origin at the curve start (belt top), heading local +x...
    # it turns left by 90 degrees (center at local +y, radius CURVE_R). Every
    # piece rises a little, from z_d to pad_top.
    for turn, tag in ((1, "curve_l"), (-1, "curve_r")):
        b = add_mocap(tag)
        cp = _Parts(b, b.name, names)
        dz = 0.0
        for j in range(CURVE_SEG):
            a0 = j * 0.5 * math.pi / CURVE_SEG
            a1 = (j + 1) * 0.5 * math.pi / CURVE_SEG
            am = 0.5 * (a0 + a1)
            # center line point and heading
            c = np.array([CURVE_R * math.sin(am), turn * CURVE_R * (1.0 - math.cos(am)), 0.0])
            Rl = _rz(turn * am)
            seg_len = 2.0 * CURVE_R * math.sin(0.25 * math.pi / CURVE_SEG) * 1.08 + 0.01
            top = dz * (j + 0.5) / CURVE_SEG
            sp = _Parts(b, b.name, names, Rl, c)
            sp.box(f"p{j}_belt", (-seg_len / 2, -BELT_HW - 0.02, top - 0.008), (seg_len / 2, BELT_HW + 0.02, top),
                   mats["belt"])
            sp.box(f"p{j}_bed", (-seg_len / 2, -BELT_HW - RAIL_W, top - BED_D), (seg_len / 2, BELT_HW + RAIL_W, top - 0.008),
                   mats["frame"])
            # outer rail only (the inner side is open for long bags)
            s_out = -turn
            y0, y1 = sorted((s_out * (BELT_HW + 0.02), s_out * (BELT_HW + 0.02 + RAIL_W)))
            sp.box(f"p{j}_rail", (-seg_len / 2, y0, top - BED_D + 0.01), (seg_len / 2, y1, top + RAIL_H), mats["rail"])
        del cp
    # ramps from the door belt height up to the belt end height: one after the
    # curve, one on the door axis before the curve, and a flat piece for the
    # place of the first one when the bag already climbed before the curve
    ang = math.atan2(pad_top - z_d, RAMP_L)
    Ry = np.array([[math.cos(ang), 0.0, -math.sin(ang)], [0.0, 1.0, 0.0], [math.sin(ang), 0.0, math.cos(ang)]])
    for tag in ("ramp", "door_ramp"):
        b = add_mocap(tag)
        _belt_section(_Parts(b, b.name, names, Ry), "s", RAMP_L / math.cos(ang), mats, top=0.0, legs=False)
        rp = _Parts(b, b.name, names)
        for i, xl in enumerate((0.12, RAMP_L - 0.12)):
            ztop = (pad_top - z_d) * xl / RAMP_L - BED_D
            rp.box(f"foot{i}", (xl - 0.03, -0.6 * BELT_HW, -z_d), (xl + 0.03, 0.6 * BELT_HW, ztop),
                   mats["frame_dark"])
    b = add_mocap("ramp_flat")
    _belt_section(_Parts(b, b.name, names), "s", RAMP_L, mats, top=0.0, legs=True, z_floor=-pad_top)
    # lane sections, nested: each one a little narrower and lower than the one behind it
    x_span = hold.x_max - hold.door_x
    n_lane = int(math.ceil((x_span + 1.0) / (0.92 * SECTION_L))) + 1
    for i in range(n_lane):
        b = add_mocap(f"lane{i}")
        _belt_section(_Parts(b, b.name, names), "s", SECTION_L, mats, top=-0.002 * i,
                      hw=BELT_HW - 0.004 * min(i, 4), legs=True, z_floor=-pad_top)

    # ------------------------------------------------------ carrier
    cb = wb.add_body(name=f"{P}_carrier", pos=list(PARK))
    joints = []
    for ax, nm in (((1, 0, 0), "x"), ((0, 1, 0), "y"), ((0, 0, 1), "z")):
        j = cb.add_joint(name=f"{P}_carrier_{nm}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=list(ax))
        j.armature = 1.0
        joints.append(j.name)
    for ax, nm in (((0, 0, 1), "yaw"), ((0, 1, 0), "pitch")):
        j = cb.add_joint(name=f"{P}_carrier_{nm}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=list(ax))
        j.armature = 1.0
        joints.append(j.name)
    g = cb.add_geom(name=f"{P}_carrier_plate", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.0, 0.0, -0.005],
                    size=[0.2, 0.15, 0.005])
    g.contype = CARRIER_GROUP_BIT
    g.conaffinity = 0
    g.group = COLLISION_GROUP
    g.friction = [0.9, 0.005, 0.0001]
    # a stiff contact that wins the parameter mix, so the bag does not sink
    # into the belt (the soft bag contacts are tuned for the floor and the pad)
    g.solref = [0.004, 1.0]
    g.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
    g.solmix = 1000.0
    g.priority = 3            # above the bags (1 and 2), so the belt contact uses these values
    g.mass = CARRIER_MASS
    g.rgba = [0.2, 0.8, 0.2, 0.4]
    cb.gravcomp = 1.0

    return dict(prefix=P, z_d=z_d, pad_top=pad_top,
                z_ground=z_ground, loader=loader, mocap=mocap, n_lane=n_lane,
                carrier=cb.name, carrier_joints=joints, carrier_geom=g.name,
                geoms=names, exterior=exterior, skin=skin, lights=lights)
