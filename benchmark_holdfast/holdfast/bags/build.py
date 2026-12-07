"""Add bags to a mujoco.MjSpec.

add_bag() makes one free body per bag with simple collision geometry and a
detailed visual mesh. Collision geoms use group 3 (hidden in renders) and the
visual geoms use group 1 with contype = conaffinity = 0, so the visual meshes
take no part in contacts. The body gets an explicit mass, center of mass and
solid-box inertia, so the meshes add no mass. Every name starts with "bag_".
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import mujoco
import numpy as np

from holdfast.bags import meshes, textures
from holdfast.bags.spec import CONDIM, CONTACT_MARGIN, IMPRATIO, BagSpec

PREFIX = "bag_"  # prefix of every name the module adds to a spec
COLLISION_GROUP = 3
VISUAL_GROUP = 1
# Contact priority: soft bags win over rigid bags, and bags win over the
# environment (priority 0), so a bag-to-hold contact always uses the friction
# and softness of the bag. Two bags of the same class mix their settings the
# MuJoCo way (larger friction, average softness).
PRIORITY_RIGID = 1
PRIORITY_SOFT = 2

_TEX_FILES = None


def _tex_files():
    """Texture files by key, built once per process (see `holdfast.bags.textures.all_textures`)."""
    global _TEX_FILES
    if _TEX_FILES is None:
        _TEX_FILES = textures.all_textures()
    return _TEX_FILES


# Colors of black trim and dark zippers (rgba).
BLACK = (0.045, 0.045, 0.05, 1.0)
DARK = (0.07, 0.07, 0.08, 1.0)


def _look(family: str, group: str, color):
    """Material look of one mesh group of a shape family.

    Returns a dict: "tex" names a texture of textures.all_textures() (or None),
    "rgba", "specular" and "shininess" set the material, "rep" is the number
    of texture tiles per meter of mesh, and "uv" marks groups that use their
    own 0 to 1 texture coordinates. color is the rgb color of the bag body.
    """
    rgba = tuple(color) + (1.0,)
    if family == "hard":
        return {
            "body": dict(tex="plastic", rgba=rgba, specular=0.55, shininess=0.75, rep=5.0),
            "trim": dict(tex="plastic", rgba=BLACK, specular=0.25, shininess=0.35, rep=12.0),
            "zip": dict(tex="fabric", rgba=DARK, specular=0.05, shininess=0.1, rep=25.0),
            "metal": dict(tex=None, rgba=(0.50, 0.51, 0.53, 1.0), specular=1.0, shininess=0.95, rep=1.0),
            "label": dict(tex="label", rgba=(1, 1, 1, 1), specular=0.15, shininess=0.3, rep=1.0, uv=True),
        }[group]
    if family in ("duffel", "golf", "child_seat"):
        tex = "ripstop" if family == "duffel" else "fabric"
        trim_rgba = BLACK if np.mean(color) > 0.12 else (0.22, 0.22, 0.24, 1.0)
        return {
            "body": dict(
                tex=tex,
                rgba=rgba,
                specular=0.22 if family == "duffel" else 0.08,
                shininess=0.35 if family == "duffel" else 0.15,
                rep=10.0,
            ),
            "trim": dict(tex="fabric", rgba=trim_rgba, specular=0.06, shininess=0.1, rep=22.0),
            "zip": dict(tex="fabric", rgba=DARK, specular=0.1, shininess=0.2, rep=30.0),
            "label": dict(tex="label", rgba=(1, 1, 1, 1), specular=0.4, shininess=0.6, rep=1.0),
        }[group]
    if family == "backpack":
        accent = tuple(np.clip(np.asarray(color) * 0.55 + 0.03, 0, 1)) + (1.0,)
        return {
            "body": dict(tex="fabric", rgba=rgba, specular=0.06, shininess=0.12, rep=14.0),
            "accent": dict(tex="fabric", rgba=accent, specular=0.06, shininess=0.12, rep=14.0),
            "trim": dict(tex="fabric", rgba=BLACK, specular=0.05, shininess=0.1, rep=22.0),
            "zip": dict(tex="fabric", rgba=DARK, specular=0.1, shininess=0.2, rep=30.0),
        }[group]
    if family == "carton":
        return {
            "body": dict(tex="cardboard", rgba=rgba, specular=0.05, shininess=0.08, rep=2.0),
            "tape": dict(tex="tape", rgba=(1, 1, 1, 1), specular=0.55, shininess=0.8, rep=6.0),
            "sticker": dict(tex="sticker", rgba=(1, 1, 1, 1), specular=0.1, shininess=0.2, rep=1.0, uv=True),
            "strap": dict(tex="fabric", rgba=(0.10, 0.30, 0.75, 1.0), specular=0.3, shininess=0.4, rep=20.0),
        }[group]
    raise KeyError(family)


def _names(items):
    """Set of the names of spec elements."""
    return {x.name for x in items}


def _ensure_texture(spec: mujoco.MjSpec, key: str) -> str:
    """Add the texture `key` to the spec once and return its name."""
    name = f"{PREFIX}tex_{key}"
    if name not in _names(spec.textures):
        spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(_tex_files()[key]))
    return name


def _ensure_material(spec: mujoco.MjSpec, family: str, group: str, color) -> str:
    """Add the material of a family, mesh group and color to the spec once and return its name."""
    look = _look(family, group, color)
    cid = "".join(f"{int(round(c * 255)):02x}" for c in look["rgba"][:3])
    name = f"{PREFIX}mat_{family}_{group}_{cid}"
    if name in _names(spec.materials):
        return name
    mat = spec.add_material(name=name)
    mat.rgba = list(look["rgba"])
    mat.specular = look["specular"]
    mat.shininess = look["shininess"]
    rep = look["rep"]
    mat.texrepeat = [rep, rep]
    mat.texuniform = False
    if look["tex"] is not None:
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = _ensure_texture(spec, look["tex"])
    return name


def _ensure_mesh(spec: mujoco.MjSpec, path: Path, scale) -> str:
    """Add an OBJ mesh with a per-axis scale to the spec once and return its name."""
    sc = "_".join(f"{s:.4f}" for s in scale)
    tag = hashlib.sha1(sc.encode()).hexdigest()[:8]
    name = f"{PREFIX}mesh_{path.stem}" if np.allclose(scale, 1.0) else f"{PREFIX}mesh_{path.stem}_{tag}"
    if name not in _names(spec.meshes):
        m = spec.add_mesh(name=name, file=str(path))
        m.scale = list(scale)
        m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    return name


def _contact(geom, bag: BagSpec):
    """Set the contact parameters of a collision geom from the bag spec (friction, solref, solimp, priority)."""
    geom.friction = [bag.friction, 0.005, 0.0001]
    geom.condim = CONDIM
    geom.solref = list(bag.solref)
    geom.solimp = list(bag.solimp)
    geom.margin = CONTACT_MARGIN
    geom.priority = PRIORITY_SOFT if bag.softness == "soft" else PRIORITY_RIGID
    geom.group = COLLISION_GROUP
    geom.rgba = [0.8, 0.3, 0.3, 0.0]


def add_collision(body, bag: BagSpec, name: str):
    """Add the collision geoms of a bag to body and return them.

    Most bags get one box with the full dims. A golf bag gets a capsule along
    the tube (bottom flush with the box bottom) plus a box over the hood end,
    so it cannot roll. The geoms carry no mass (the body mass is explicit).
    """
    l, w, h = bag.dims
    geoms = []
    if bag.kind == "golf":
        r = 0.5 * min(w, h) * 0.94
        x0, x1 = -l / 2 + r, l / 2 - 0.36
        g = body.add_geom(name=f"{name}_col_tube", type=mujoco.mjtGeom.mjGEOM_CAPSULE)
        g.fromto = [x0, 0.0, -h / 2 + r, x1, 0.0, -h / 2 + r]
        g.size = [r, 0, 0]
        geoms.append(g)
        g = body.add_geom(name=f"{name}_col_hood", type=mujoco.mjtGeom.mjGEOM_BOX)
        g.size = [0.18, w / 2, h / 2]
        g.pos = [l / 2 - 0.18, 0.0, 0.0]
        geoms.append(g)
    else:
        g = body.add_geom(name=f"{name}_col", type=mujoco.mjtGeom.mjGEOM_BOX)
        g.size = [l / 2, w / 2, h / 2]
        geoms.append(g)
    for g in geoms:
        _contact(g, bag)
        g.mass = 0.0
        g.density = 0.0
    return geoms


def add_visual(spec: mujoco.MjSpec, body, bag: BagSpec, name: str):
    """Add the visual mesh geoms of a bag to body and return them.

    The cached meshes are built for quantized dims, and a mesh scale stretches
    them to the exact dims of the bag. Visual geoms have no contacts and no mass.
    """
    family = meshes.shape_family(bag.kind)
    paths = meshes.ensure_meshes(bag.kind, bag.dims, bag.design)
    q = np.asarray(meshes.quantize_dims(bag.dims, bag.kind))
    scale = np.asarray(bag.dims) / q
    geoms = []
    for group, path in paths.items():
        mesh_name = _ensure_mesh(spec, path, scale)
        mat = _ensure_material(spec, family, group, bag.color)
        g = body.add_geom(name=f"{name}_vis_{group}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh_name, material=mat)
        g.contype = 0
        g.conaffinity = 0
        g.group = VISUAL_GROUP
        g.mass = 0.0
        g.density = 0.0
        geoms.append(g)
    return geoms


def add_bag(
    spec: mujoco.MjSpec, bag: BagSpec, name: str, pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0), visual: bool = True
):
    """Add one bag as a free body at pos (m) with orientation quat (w, x, y, z). Returns the MjsBody.

    The body is named "bag_<name>" and has a free joint "bag_<name>_free".
    The body frame is the center of the bounding box, x along l, y along w, z along h.
    With visual=False only the collision geoms are added.
    """
    full = f"{PREFIX}{name}"
    body = spec.worldbody.add_body(name=full, pos=list(map(float, pos)), quat=list(map(float, quat)))
    body.add_freejoint(name=f"{full}_free")
    body.explicitinertial = True
    body.mass = float(bag.mass)
    body.ipos = list(bag.com_offset)
    body.inertia = list(bag.inertia())
    body.iquat = [1.0, 0.0, 0.0, 0.0]
    add_collision(body, bag, full)
    if visual:
        add_visual(spec, body, bag, full)
    return body


def default_spec(name: str = "bags") -> mujoco.MjSpec:
    """Empty spec with the HoldFast physics options.

    Timestep of 0.002 s, implicitfast integrator, elliptic friction cones,
    gravity 9.81 m/s^2 and impratio 10.
    """
    spec = mujoco.MjSpec()
    spec.modelname = name
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.gravity = [0.0, 0.0, -9.81]
    # Friction impedance ratio. With the default of 1, soft duffel contacts let a
    # loaded bag wall creep sideways by several millimeters in 10 s. With 10 the
    # creep stays below about 1 mm and the step time does not grow.
    spec.option.impratio = IMPRATIO
    return spec
