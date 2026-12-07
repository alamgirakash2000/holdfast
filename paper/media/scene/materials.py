"""Physically based Blender materials for HoldFast (runs under bpy only).

Every MuJoCo material name goes through UPGRADES, a list of (pattern, look,
params). The first pattern that matches picks the look. A look is a function
that builds a Cycles node tree. Materials without a match get a plain
Principled BSDF made from the MuJoCo color, specular and shininess.

All procedural detail comes from Blender noise, voronoi and wave textures.
Static hold parts use world coordinates, so no two panels look the same.
Moving parts (bags, robot) use object coordinates plus a random offset per
object, so their texture sticks to them in videos.
"""
from __future__ import annotations

import re

import bpy

# ------------------------------------------------------------------ colors


def srgb_to_lin(c: float) -> float:
    c = max(0.0, float(c))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def lin3(rgb):
    return tuple(srgb_to_lin(x) for x in rgb[:3])


def lin4(rgba):
    return lin3(rgba) + (float(rgba[3]) if len(rgba) > 3 else 1.0,)


# Expensive shader features. Bevel and AO nodes trace extra rays at every
# shading point. On a slow CPU I turn them off and use cheaper masks.
QUALITY = {"bevel": True, "ao": False, "bevel_samples": 4}


# ------------------------------------------------------------------ node helper
class NB:
    """Small helper that builds node trees with sockets or constants."""

    def __init__(self, mat: bpy.types.Material):
        try:
            mat.use_nodes = True
        except Exception:
            pass
        self.mat = mat
        self.nt = mat.node_tree
        self.nt.nodes.clear()
        self.n = 0

    def node(self, kind, **props):
        nd = self.nt.nodes.new(kind)
        nd.location = (-200 * (self.n % 12), -180 * (self.n // 12))
        self.n += 1
        for k, v in props.items():
            setattr(nd, k, v)
        return nd

    @staticmethod
    def is_sock(v):
        return isinstance(v, bpy.types.NodeSocket)

    def set(self, inp, v):
        if v is None:
            return
        if self.is_sock(v):
            self.nt.links.new(v, inp)
        else:
            if isinstance(v, (tuple, list)) and len(inp.default_value) == 4 and len(v) == 3:
                v = tuple(v) + (1.0,)
            inp.default_value = v

    # math -----------------------------------------------------------
    def math(self, op, a, b=None, c=None, clamp=False):
        nd = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        self.set(nd.inputs[0], a)
        if b is not None:
            self.set(nd.inputs[1], b)
        if c is not None:
            self.set(nd.inputs[2], c)
        return nd.outputs[0]

    def add(self, a, b):
        return self.math("ADD", a, b)

    def mul(self, a, b):
        return self.math("MULTIPLY", a, b)

    def maprange(self, v, f0, f1, t0=0.0, t1=1.0, smooth=False):
        nd = self.node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP" if smooth else "LINEAR", clamp=True)
        for i, x in enumerate((v, f0, f1, t0, t1)):
            self.set(nd.inputs[i], x)
        return nd.outputs[0]

    def mixc(self, fac, a, b, blend="MIX"):
        nd = self.node("ShaderNodeMix", data_type="RGBA", blend_type=blend, clamp_result=True)
        self.set(nd.inputs[0], fac)
        self.set(nd.inputs[6], a)
        self.set(nd.inputs[7], b)
        return nd.outputs[2]

    def mixf(self, fac, a, b):
        nd = self.node("ShaderNodeMix", data_type="FLOAT")
        self.set(nd.inputs[0], fac)
        self.set(nd.inputs[2], a)
        self.set(nd.inputs[3], b)
        return nd.outputs[0]

    def hsv(self, col, sat=1.0, val=1.0, hue=0.5):
        nd = self.node("ShaderNodeHueSaturation")
        self.set(nd.inputs[0], hue)
        self.set(nd.inputs[1], sat)
        self.set(nd.inputs[2], val)
        self.set(nd.inputs[4], col)
        return nd.outputs[0]

    # coordinates ----------------------------------------------------
    def world_pos(self):
        return self.node("ShaderNodeNewGeometry").outputs["Position"]

    def obj_pos(self):
        """Object coordinates shifted by a random offset per object."""
        tc = self.node("ShaderNodeTexCoord").outputs["Object"]
        rnd = self.node("ShaderNodeObjectInfo").outputs["Random"]
        off = self.node("ShaderNodeCombineXYZ")
        self.set(off.inputs[0], self.mul(rnd, 37.0))
        self.set(off.inputs[1], self.mul(rnd, 71.0))
        self.set(off.inputs[2], self.mul(rnd, 13.0))
        return self.vadd(tc, off.outputs[0])

    def coords(self, space):
        return self.world_pos() if space == "world" else self.obj_pos()

    def uv(self, name="UVFace"):
        return self.node("ShaderNodeUVMap", uv_map=name).outputs[0]

    def vadd(self, a, b):
        nd = self.node("ShaderNodeVectorMath", operation="ADD")
        self.set(nd.inputs[0], a)
        self.set(nd.inputs[1], b)
        return nd.outputs[0]

    def mapping(self, vec, scale=(1, 1, 1), rot=(0, 0, 0), loc=(0, 0, 0)):
        nd = self.node("ShaderNodeMapping", vector_type="POINT")
        self.set(nd.inputs["Vector"], vec)
        nd.inputs["Location"].default_value = loc
        nd.inputs["Rotation"].default_value = rot
        nd.inputs["Scale"].default_value = scale
        return nd.outputs[0]

    def sep(self, vec):
        nd = self.node("ShaderNodeSeparateXYZ")
        self.set(nd.inputs[0], vec)
        return nd.outputs

    # textures -------------------------------------------------------
    def noise(self, vec, scale, detail=2.0, rough=0.5, distortion=0.0):
        nd = self.node("ShaderNodeTexNoise", noise_dimensions="3D")
        self.set(nd.inputs["Vector"], vec)
        nd.inputs["Scale"].default_value = scale
        nd.inputs["Detail"].default_value = detail
        nd.inputs["Roughness"].default_value = rough
        nd.inputs["Distortion"].default_value = distortion
        return nd.outputs["Factor"], nd.outputs["Color"]

    def voronoi(self, vec, scale, feature="F1", randomness=1.0, metric="EUCLIDEAN"):
        nd = self.node("ShaderNodeTexVoronoi", voronoi_dimensions="3D", feature=feature, distance=metric)
        self.set(nd.inputs["Vector"], vec)
        nd.inputs["Scale"].default_value = scale
        nd.inputs["Randomness"].default_value = randomness
        return nd.outputs["Distance"], nd.outputs["Color"]

    def wave(self, vec, scale, direction="X", profile="SIN", distortion=0.0, detail=0.0, kind="BANDS"):
        nd = self.node("ShaderNodeTexWave", wave_type=kind, bands_direction=direction, wave_profile=profile)
        self.set(nd.inputs["Vector"], vec)
        nd.inputs["Scale"].default_value = scale
        nd.inputs["Distortion"].default_value = distortion
        nd.inputs["Detail"].default_value = detail
        return nd.outputs["Fac"]

    def image(self, path, vec=None, non_color=False, interp="Cubic"):
        img = bpy.data.images.load(str(path), check_existing=True)
        if non_color:
            img.colorspace_settings.name = "Non-Color"
        nd = self.node("ShaderNodeTexImage", image=img, interpolation=interp)
        if vec is not None:
            self.set(nd.inputs["Vector"], vec)
        return nd.outputs["Color"], nd.outputs["Alpha"]

    def bump(self, height, strength=1.0, distance=1.0, normal=None):
        nd = self.node("ShaderNodeBump")
        self.set(nd.inputs["Height"], height)
        nd.inputs["Strength"].default_value = strength
        nd.inputs["Distance"].default_value = distance
        if normal is not None:
            self.set(nd.inputs["Normal"], normal)
        return nd.outputs["Normal"]

    def bevel(self, radius, samples=None):
        if not QUALITY["bevel"]:
            return None
        nd = self.node("ShaderNodeBevel", samples=samples or QUALITY["bevel_samples"])
        nd.inputs["Radius"].default_value = radius
        return nd.outputs["Normal"]

    def ao(self, distance, inside=False):
        if not QUALITY["ao"]:
            return None
        nd = self.node("ShaderNodeAmbientOcclusion", inside=inside, only_local=False, samples=8)
        nd.inputs["Distance"].default_value = distance
        return nd.outputs["AO"]

    def objcolor(self):
        return self.node("ShaderNodeObjectInfo").outputs["Color"]

    def blackbody(self, kelvin):
        nd = self.node("ShaderNodeBlackbody")
        nd.inputs[0].default_value = kelvin
        return nd.outputs[0]

    # output ---------------------------------------------------------
    def principled(self, **kw):
        nd = self.node("ShaderNodeBsdfPrincipled")
        names = {
            "base": "Base Color", "metallic": "Metallic", "rough": "Roughness", "ior": "IOR",
            "normal": "Normal", "spec": "Specular IOR Level", "spec_tint": "Specular Tint",
            "aniso": "Anisotropic", "aniso_rot": "Anisotropic Rotation", "tangent": "Tangent",
            "coat": "Coat Weight", "coat_rough": "Coat Roughness", "coat_normal": "Coat Normal",
            "sheen": "Sheen Weight", "sheen_rough": "Sheen Roughness", "sheen_tint": "Sheen Tint",
            "emit": "Emission Color", "emit_strength": "Emission Strength", "sss": "Subsurface Weight",
            "sss_radius": "Subsurface Radius", "transmission": "Transmission Weight", "alpha": "Alpha",
        }
        for k, v in kw.items():
            self.set(nd.inputs[names[k]], v)
        return nd.outputs[0]

    def output(self, shader, displacement=None):
        out = self.node("ShaderNodeOutputMaterial", target="ALL")
        self.set(out.inputs["Surface"], shader)
        return out


# ------------------------------------------------------------------ shared bits
def scratch_mask(nb: NB, vec, cell_len=0.2, spacing=0.02, width=0.0005, sets=3, coverage=0.25):
    """Short straight scratches. Each set is a field of thin parallel lines
    (a sharp wave band) turned to its own angle, and a noise mask keeps only
    short pieces of a few lines. Sizes are in meters of `vec`: cell_len is the
    length of a piece, spacing the distance between possible lines."""
    out = None
    # wave bands repeat every 2 pi / 20 units of the scaled vector
    wscale = 0.314 / spacing
    phase = 3.1416 * width / spacing
    thr = 1.0 - phase * phase / 4.0
    t = 0.66 - 0.2 * coverage
    for k in range(sets):
        ang = (0.0, 0.62, -0.95, 1.4)[k % 4]
        v = nb.mapping(vec, rot=(0.0, 0.0, ang), loc=(k * 7.3, k * 3.1, k * 1.7))
        line = nb.maprange(nb.wave(v, wscale, "X", profile="SIN"), thr, 1.0, 0.0, 1.0)
        # pieces along the line, and each line gets its own pieces
        mv = nb.mapping(v, scale=(1.0 / spacing, 1.0 / cell_len, 1.0 / cell_len))
        g, _ = nb.noise(mv, 1.0, detail=1.0)
        line = nb.mul(line, nb.maprange(g, t, t + 0.04))
        out = line if out is None else nb.math("MAXIMUM", out, line)
    return out


def grime_mask(nb: NB, vec, scale=2.0, lo=0.5, hi=0.75, detail=6.0):
    f, _ = nb.noise(vec, scale, detail=detail, rough=0.6, distortion=0.3)
    return nb.maprange(f, lo, hi, 0.0, 1.0, smooth=True)


def low_z_mask(nb: NB, z0=0.0, z1=0.5):
    z = nb.sep(nb.world_pos())[2]
    return nb.maprange(z, z1, z0, 0.0, 1.0, smooth=True)


def edge_distance(nb: NB):
    """Distance in meters from a box face point to the nearest face edge. The
    face UVs run 0..1 and the meter UVs run 0..size, so size = meter / face."""
    f = nb.sep(nb.uv("UVFace"))
    m = nb.sep(nb.uv("UVMeter"))
    out = None
    for i in (0, 1):
        u = nb.math("MAXIMUM", f[i], 1e-4)
        um = m[i]
        size = nb.math("DIVIDE", um, u)
        d = nb.math("MINIMUM", um, nb.math("SUBTRACT", size, um))
        out = d if out is None else nb.math("MINIMUM", out, d)
    return out


def tex_vec(nb: NB, ctx, mesh_meter=False):
    """UV vector for the MuJoCo texture of this material (texrepeat applied)."""
    rep = ctx.get("texrepeat", (1.0, 1.0))
    layer = "UVMeter" if (ctx.get("texuniform") or mesh_meter) else "UVFace"
    return nb.mapping(nb.uv(layer), scale=(rep[0], rep[1], 1.0))


def base_from_obj(nb: NB, ctx, tex=True, mesh_meter=False):
    col = nb.objcolor()
    if tex and ctx.get("texture"):
        tcol, _ = nb.image(ctx["texture"], tex_vec(nb, ctx, mesh_meter))
        col = nb.mixc(1.0, col, tcol, "MULTIPLY")
    return col


# ------------------------------------------------------------------ hold looks
def look_liner(nb: NB, ctx, ceiling=False, low=False, grime=0.35, tape=True):
    """Cargo liner: fiberglass or aramid sheet with a resin face. A little
    glossy, so the lamps show in it, with a fine weave, rubber marks and
    scuffs low down where bags rub, and dirt in the corners."""
    P = nb.world_pos()
    col = base_from_obj(nb, ctx)
    # soften the printed rivets and scuffs of the MuJoCo texture a little
    col = nb.mixc(0.3, col, nb.mixc(1.0, nb.objcolor(), (0.62, 0.59, 0.52), "MULTIPLY"))
    col = nb.hsv(col, sat=0.62, val=1.0)
    var, _ = nb.noise(P, 1.2, detail=3.0)
    col = nb.mixc(nb.maprange(var, 0.3, 0.7, 0.0, 0.14), col, (0.50, 0.47, 0.42), "MULTIPLY")
    low_m = low_z_mask(nb, 0.0, 0.5)
    g = grime_mask(nb, P, 2.2, 0.52, 0.78)
    if not ceiling:
        g = nb.mul(g, nb.add(low_m, 0.3))
    # horizontal rubber marks where bags were dragged along the wall
    s1, _ = nb.noise(nb.mapping(P, scale=(0.6, 14.0, 14.0)), 1.5, detail=5.0, distortion=0.2)
    marks = nb.maprange(s1, 0.60, 0.68)
    s2, _ = nb.noise(nb.mapping(P, scale=(1.5, 4.0, 4.0), loc=(3.0, 0, 0)), 2.0, detail=2.0)
    marks = nb.mul(marks, nb.maprange(s2, 0.45, 0.6))
    if not ceiling:
        marks = nb.mul(marks, nb.add(nb.mul(low_m, 1.0), 0.15))
    else:
        marks = nb.mul(marks, 0.1)
    dirt = nb.mul(g, grime)
    if low:
        dirt = nb.mul(dirt, 1.5)
    ao = nb.ao(0.08)
    if ao is not None:
        corner = nb.maprange(ao, 0.35, 0.95, 0.5, 0.0)
    else:
        # dirt collects where the wall meets the floor
        corner = nb.mul(low_z_mask(nb, 0.0, 0.12), 0.0 if ceiling else 0.45)
    dirt = nb.math("MAXIMUM", dirt, corner, clamp=True)
    col = nb.mixc(nb.math("MINIMUM", dirt, 0.8), col, (0.12, 0.105, 0.09))
    col = nb.mixc(nb.mul(marks, 0.75 * min(1.0, grime * 2.0)), col, (0.025, 0.024, 0.023))
    rough_n, _ = nb.noise(P, 6.0, detail=2.0)
    rough = nb.add(nb.maprange(rough_n, 0.3, 0.7, 0.30, 0.46), nb.mul(dirt, 0.3))
    coat = nb.maprange(dirt, 0.0, 0.6, 0.4, 0.08)
    tape_m = None
    if tape:
        # joints between liner panels are covered with a gray tape strip
        ed = edge_distance(nb)
        tw, _ = nb.noise(P, 3.0, detail=2.0)
        width = nb.maprange(tw, 0.3, 0.7, 0.024, 0.034)
        tape_m = nb.maprange(nb.math("SUBTRACT", ed, width), 0.0015, -0.0015)
        tcol = nb.mixc(nb.mul(nb.math("MAXIMUM", dirt, nb.mul(marks, 0.6)), 0.7), (0.40, 0.40, 0.39),
                       (0.08, 0.075, 0.07))
        col = nb.mixc(tape_m, col, tcol)
        rough = nb.mixf(tape_m, rough, nb.add(0.38, nb.mul(dirt, 0.3)))
        coat = nb.mixf(tape_m, coat, 0.05)
    # weave and resin ripple
    wv = nb.mul(nb.wave(P, 220.0, "X"), nb.wave(P, 220.0, "Y"))
    w2 = nb.wave(P, 220.0, "Z")
    fine, _ = nb.noise(P, 300.0, detail=1.0)
    dent, _ = nb.noise(P, 2.5, detail=2.0)
    h = nb.add(nb.add(nb.mul(nb.add(wv, w2), 0.00006), nb.mul(fine, 0.00008)), nb.mul(dent, 0.0015))
    if tape_m is not None:
        wr, _ = nb.noise(nb.mapping(P, scale=(40.0, 40.0, 40.0)), 1.0, detail=3.0)
        h = nb.add(h, nb.mul(tape_m, nb.add(0.00012, nb.mul(wr, 0.00015))))
    normal = nb.bump(h, 1.0, 1.0)
    return nb.principled(base=col, rough=rough, spec=0.5, coat=coat, coat_rough=0.12, normal=normal,
                         coat_normal=normal, sheen=0.08, sheen_rough=0.6)


def look_floor(nb: NB, ctx):
    """Worn brushed aluminium floor panels with scratches and dirt."""
    P = nb.world_pos()
    tcol = (0.5, 0.5, 0.5)
    if ctx.get("texture"):
        tcol, _ = nb.image(ctx["texture"], tex_vec(nb, ctx))
    alu = (0.55, 0.56, 0.57)
    col = nb.mixc(0.45, alu, nb.mixc(1.0, tcol, (1.9, 1.9, 1.9), "MULTIPLY"))
    sc = scratch_mask(nb, P, cell_len=0.25, spacing=0.03, width=0.0004, sets=3, coverage=0.3)
    g = grime_mask(nb, P, 1.6, 0.45, 0.8)
    ao = nb.ao(0.12)
    if ao is not None:
        corner = nb.maprange(ao, 0.25, 0.95, 0.85, 0.0)
    else:
        # dirt along the walls and the seat tracks, where brooms do not reach
        half = float(ctx.get("floor_half_width", 0.6))
        ay = nb.math("ABSOLUTE", nb.sep(P)[1])
        edge = nb.maprange(ay, half - 0.12, half, 0.0, 0.8, smooth=True)
        rail = nb.maprange(nb.math("ABSOLUTE", nb.math("SUBTRACT", ay, half - 0.11)), 0.06, 0.02, 0.0, 0.35,
                           smooth=True)
        corner = nb.mul(nb.math("MAXIMUM", edge, rail), grime_mask(nb, P, 5.0, 0.3, 0.7))
    dirt = nb.math("MAXIMUM", nb.mul(g, 0.55), corner, clamp=True)
    col = nb.mixc(dirt, col, (0.08, 0.075, 0.07))
    # scratches only lift the color a little, they mainly change the sheen
    col = nb.mixc(nb.mul(sc, 0.08), col, (0.62, 0.63, 0.64))
    # dark scuffs from rubber wheels, bag feet and boots
    sf, _ = nb.noise(nb.mapping(P, scale=(1.5, 3.0, 3.0)), 2.0, detail=4.0, distortion=0.3)
    scuff = nb.mul(nb.maprange(sf, 0.64, 0.74), 0.22)
    col = nb.mixc(scuff, col, (0.03, 0.028, 0.026))
    brushed, _ = nb.noise(nb.mapping(P, scale=(3.0, 400.0, 3.0)), 1.0, detail=2.0)
    rough = nb.add(nb.maprange(brushed, 0.3, 0.7, 0.22, 0.34), nb.mul(dirt, 0.45))
    rough = nb.add(rough, nb.add(nb.mul(sc, 0.12), nb.mul(scuff, 0.25)))
    metal = nb.maprange(dirt, 0.0, 1.0, 0.95, 0.35)
    tangent = nb.node("ShaderNodeTangent", direction_type="UV_MAP", uv_map="UVFace").outputs[0]
    dent, _ = nb.noise(P, 1.3, detail=3.0)
    h = nb.add(nb.mul(dent, 0.0015), nb.mul(sc, -0.00004))
    h = nb.add(h, nb.mul(brushed, 0.00002))
    normal = nb.bump(h, 1.0, 1.0)
    return nb.principled(base=col, metallic=metal, rough=rough, aniso=0.55, tangent=tangent, normal=normal)


def look_rail(nb: NB, ctx):
    """Seat track: anodized aluminium with a slot and round cut-outs every inch."""
    O = nb.node("ShaderNodeTexCoord").outputs["Object"]
    x, y, z = nb.sep(O)
    p = 0.0254
    fx = nb.math("SUBTRACT", nb.math("FRACT", nb.math("DIVIDE", x, p)), 0.5)
    d = nb.math("SQRT", nb.add(nb.math("POWER", nb.mul(fx, p), 2.0), nb.math("POWER", y, 2.0)))
    hole = nb.math("MAXIMUM", nb.maprange(d, 0.0085, 0.0072), nb.maprange(nb.math("ABSOLUTE", y), 0.0052, 0.0042))
    P = nb.world_pos()
    sc = scratch_mask(nb, P, cell_len=0.15, spacing=0.01, width=0.0004, sets=2)
    col = nb.mixc(hole, (0.16, 0.165, 0.17), (0.01, 0.01, 0.01))
    col = nb.mixc(nb.mul(sc, 0.6), col, (0.55, 0.56, 0.57))
    rough = nb.add(nb.mixf(hole, 0.32, 0.8), nb.mul(sc, 0.15))
    normal = nb.bump(nb.mul(hole, -0.003), 1.0, 1.0)
    return nb.principled(base=col, metallic=nb.mixf(hole, 0.9, 0.0), rough=rough, normal=normal)


def look_painted_metal(nb: NB, ctx, rough=0.42, wear=0.5, space="world", coat=0.1, bevel=0.003):
    P = nb.coords(space)
    col = base_from_obj(nb, ctx, tex=False)
    sc = scratch_mask(nb, P, cell_len=0.12, spacing=0.012, width=0.0004, sets=2, coverage=0.3)
    g = grime_mask(nb, P, 3.0, 0.55, 0.8)
    col = nb.mixc(nb.mul(g, 0.35 * wear), col, (0.12, 0.11, 0.10))
    col = nb.mixc(nb.mul(sc, 0.4 * wear), col, (0.62, 0.63, 0.64))
    met = nb.mul(sc, 0.8 * wear)
    rn, _ = nb.noise(P, 8.0, detail=2.0)
    r = nb.add(nb.maprange(rn, 0.3, 0.7, rough - 0.05, rough + 0.05), nb.mul(g, 0.15 * wear))
    peel, _ = nb.noise(P, 500.0, detail=1.0)
    normal = nb.bump(nb.add(nb.mul(peel, 0.00004), nb.mul(sc, -0.00008)), 1.0, 1.0,
                     normal=nb.bevel(bevel) if bevel else None)
    return nb.principled(base=col, metallic=met, rough=r, coat=coat, coat_rough=0.2, normal=normal)


def look_emissive_strip(nb: NB, ctx, kelvin=4000.0, strength=18.0):
    """Light strip diffuser: bright, warm white, a little uneven."""
    P = nb.world_pos()
    v, _ = nb.noise(nb.mapping(P, scale=(4.0, 40.0, 40.0)), 3.0, detail=1.0)
    s = nb.maprange(v, 0.3, 0.7, strength * 0.9, strength * 1.05)
    em = nb.node("ShaderNodeEmission")
    nb.set(em.inputs["Color"], nb.blackbody(kelvin))
    nb.set(em.inputs["Strength"], s)
    return em.outputs[0]


def look_textured_paint(nb: NB, ctx, rough=0.5, wear=0.6, space="world", coat=0.0):
    """A printed or painted surface that carries its look in the MuJoCo texture
    (stripes, placards, labels)."""
    P = nb.coords(space)
    col = base_from_obj(nb, ctx, mesh_meter=False)
    g = grime_mask(nb, P, 4.0, 0.5, 0.8)
    sc = scratch_mask(nb, P, cell_len=0.1, spacing=0.01, width=0.0004, sets=2)
    col = nb.mixc(nb.mul(g, 0.4 * wear), col, (0.10, 0.09, 0.08))
    col = nb.mixc(nb.mul(sc, 0.5 * wear), col, (0.55, 0.55, 0.55))
    r = nb.add(rough, nb.mul(g, 0.2 * wear))
    fine, _ = nb.noise(P, 400.0, detail=1.0)
    normal = nb.bump(nb.mul(fine, 0.00003), 1.0, 1.0)
    return nb.principled(base=col, rough=r, coat=coat, coat_rough=0.15, normal=normal)


def look_outside(nb: NB, ctx, strength=5.0):
    """The apron seen through the door: an emissive photo card, bright like
    daylight next to a dim hold."""
    col = base_from_obj(nb, ctx)
    em = nb.node("ShaderNodeEmission")
    nb.set(em.inputs["Color"], col)
    nb.set(em.inputs["Strength"], strength)
    return em.outputs[0]


def look_plain(nb: NB, ctx, base=None, rough=0.5, metallic=0.0, spec=0.5, coat=0.0, sheen=0.0):
    col = nb.objcolor() if base is None else base
    return nb.principled(base=col, rough=rough, metallic=metallic, spec=spec, coat=coat, sheen=sheen)


def look_fabric(nb: NB, ctx, space="object", weave_scale=420.0, rough=0.78, sheen=0.6, tex_height=True,
                wrinkles=0.0012, use_tex_color=False, base=None):
    """Woven polyester or nylon: weave bump, sheen, soft wrinkles."""
    P = nb.coords(space)
    col = nb.objcolor() if base is None else base
    if use_tex_color:
        col = base_from_obj(nb, ctx, mesh_meter=True)
    h = None
    if tex_height and ctx.get("texture"):
        t, _ = nb.image(ctx["texture"], tex_vec(nb, ctx), non_color=True)
        tl = nb.node("ShaderNodeRGBToBW")
        nb.set(tl.inputs[0], t)
        tv = tl.outputs[0]
        col = nb.mixc(nb.maprange(tv, 0.6, 1.0, 0.35, 0.0), col, (0.0, 0.0, 0.0), "MIX")
        h = nb.mul(tv, 0.0003)
    wx = nb.wave(P, weave_scale, "X", profile="SIN")
    wy = nb.wave(P, weave_scale, "Y", profile="SIN")
    wz = nb.wave(P, weave_scale, "Z", profile="SIN")
    weave = nb.add(nb.add(nb.mul(wx, wy), nb.mul(wy, wz)), nb.mul(wx, wz))
    wr, _ = nb.noise(P, 7.0, detail=3.0, distortion=0.5)
    hh = nb.add(nb.mul(weave, 0.00012), nb.mul(wr, wrinkles))
    h = hh if h is None else nb.add(h, hh)
    g = grime_mask(nb, P, 5.0, 0.6, 0.85)
    col = nb.mixc(nb.mul(g, 0.25), col, (0.05, 0.05, 0.05))
    normal = nb.bump(h, 1.0, 1.0)
    return nb.principled(base=col, rough=rough, sheen=sheen, sheen_rough=0.45, spec=0.35, normal=normal)


# ------------------------------------------------------------------ bag looks
def look_polycarbonate(nb: NB, ctx):
    """Hard shell case: glossy polycarbonate with a fine pebble grain and
    travel scuffs."""
    P = nb.obj_pos()
    col = nb.objcolor()
    pebble, _ = nb.voronoi(P, 380.0, feature="SMOOTH_F1")
    peel, _ = nb.noise(P, 900.0, detail=1.0)
    sc = scratch_mask(nb, P, cell_len=0.08, spacing=0.012, width=0.00022, sets=2, coverage=0.22)
    scuff = grime_mask(nb, P, 6.0, 0.62, 0.82)
    lum = nb.node("ShaderNodeRGBToBW")
    nb.set(lum.inputs[0], col)
    dark = nb.maprange(lum.outputs[0], 0.02, 0.25, 1.0, 0.0)
    # scuffs show lighter on dark shells and darker on light shells
    scuff_col = nb.mixc(dark, (0.06, 0.06, 0.06), (0.32, 0.32, 0.33))
    col = nb.mixc(nb.math("MAXIMUM", nb.mul(sc, 0.3), nb.mul(scuff, 0.3)), col, scuff_col)
    rough = nb.add(0.16, nb.add(nb.mul(sc, 0.3), nb.mul(scuff, 0.35)))
    h = nb.add(nb.mul(pebble, 0.00012), nb.mul(peel, 0.00003))
    h = nb.add(h, nb.mul(sc, -0.00006))
    normal = nb.bump(h, 1.0, 1.0)
    coat = nb.maprange(scuff, 0.0, 1.0, 0.7, 0.1)
    return nb.principled(base=col, rough=rough, spec=0.5, coat=coat, coat_rough=0.06, normal=normal)


def look_black_plastic(nb: NB, ctx, rough=0.45, space="object"):
    P = nb.coords(space)
    col = nb.objcolor()
    f, _ = nb.noise(P, 600.0, detail=1.0)
    sc = scratch_mask(nb, P, cell_len=0.06, spacing=0.01, width=0.0003, sets=2)
    col = nb.mixc(nb.mul(sc, 0.35), col, (0.12, 0.12, 0.12))
    normal = nb.bump(nb.mul(f, 0.00004), 1.0, 1.0)
    return nb.principled(base=col, rough=nb.add(rough, nb.mul(sc, 0.2)), spec=0.5, normal=normal)


def look_brushed_metal(nb: NB, ctx, base=(0.70, 0.71, 0.72), rough=0.25, radial=False, space="object"):
    P = nb.coords(space)
    br, _ = nb.noise(nb.mapping(P, scale=(2.0, 500.0, 2.0)), 1.0, detail=2.0)
    sc = scratch_mask(nb, P, cell_len=0.06, spacing=0.008, width=0.0002, sets=2)
    r = nb.add(nb.maprange(br, 0.3, 0.7, rough - 0.05, rough + 0.05), nb.mul(sc, 0.15))
    if radial:
        tangent = nb.node("ShaderNodeTangent", direction_type="RADIAL", axis="Z").outputs[0]
    else:
        tangent = nb.node("ShaderNodeTangent", direction_type="UV_MAP", uv_map="UVFace").outputs[0]
    normal = nb.bump(nb.mul(br, 0.00002), 1.0, 1.0, normal=nb.bevel(0.0015))
    return nb.principled(base=base, metallic=1.0, rough=r, aniso=0.6, tangent=tangent, normal=normal)


def look_paper(nb: NB, ctx, rough=0.45, coat=0.25):
    col = base_from_obj(nb, ctx)
    P = nb.obj_pos()
    f, _ = nb.noise(P, 300.0, detail=2.0)
    normal = nb.bump(nb.mul(f, 0.00005), 1.0, 1.0)
    return nb.principled(base=col, rough=rough, coat=coat, coat_rough=0.2, normal=normal)


def look_cardboard(nb: NB, ctx):
    """Corrugated board: fibers, a hint of flutes, dents and dirt."""
    P = nb.obj_pos()
    col = base_from_obj(nb, ctx, mesh_meter=True)
    fib, _ = nb.noise(nb.mapping(P, scale=(60.0, 900.0, 60.0)), 1.0, detail=3.0)
    flute = nb.wave(P, 120.0, "Z", profile="SIN")
    dent, _ = nb.noise(P, 4.0, detail=3.0)
    g = grime_mask(nb, P, 3.0, 0.55, 0.85)
    col = nb.mixc(nb.mul(g, 0.35), col, (0.12, 0.08, 0.05))
    col = nb.mixc(nb.maprange(fib, 0.4, 0.7, 0.0, 0.12), col, (0.9, 0.8, 0.65), "OVERLAY")
    h = nb.add(nb.add(nb.mul(fib, 0.00008), nb.mul(flute, 0.00006)), nb.mul(dent, 0.0015))
    normal = nb.bump(h, 1.0, 1.0)
    return nb.principled(base=col, rough=0.82, spec=0.3, sheen=0.2, sheen_rough=0.6, normal=normal)


def look_tape(nb: NB, ctx):
    col = base_from_obj(nb, ctx, mesh_meter=True)
    P = nb.obj_pos()
    w, _ = nb.noise(nb.mapping(P, scale=(3.0, 30.0, 3.0)), 6.0, detail=2.0)
    normal = nb.bump(nb.mul(w, 0.0002), 1.0, 1.0)
    return nb.principled(base=col, rough=0.18, coat=0.6, coat_rough=0.08, spec=0.5, normal=normal)


def look_foam(nb: NB, ctx):
    """Closed-cell suction foam: matte black with fine pores."""
    P = nb.obj_pos()
    cells, _ = nb.voronoi(P, 700.0)
    f, _ = nb.noise(P, 60.0, detail=2.0)
    h = nb.add(nb.mul(cells, 0.00025), nb.mul(f, 0.0002))
    normal = nb.bump(h, 1.0, 1.0)
    return nb.principled(base=(0.018, 0.018, 0.02), rough=0.92, spec=0.25, sheen=0.3, sheen_rough=0.8,
                         normal=normal)


def look_rubber(nb: NB, ctx, tread=False, ribs=False):
    P = nb.obj_pos()
    O = nb.node("ShaderNodeTexCoord").outputs["Object"]
    fine, _ = nb.noise(P, 250.0, detail=2.0)
    h = nb.mul(fine, 0.00006)
    if tread:
        t = nb.wave(O, 22.0, "X", profile="SAW")
        h = nb.add(h, nb.mul(nb.maprange(t, 0.7, 0.85), 0.004))
    if ribs:
        t = nb.wave(O, 60.0, "X", profile="SIN")
        h = nb.add(h, nb.mul(t, 0.0006))
    g = grime_mask(nb, P, 4.0, 0.5, 0.8)
    col = nb.mixc(nb.mul(g, 0.5), (0.025, 0.025, 0.027), (0.09, 0.085, 0.08))
    normal = nb.bump(h, 1.0, 1.0)
    return nb.principled(base=col, rough=nb.add(0.72, nb.mul(g, 0.15)), spec=0.35, sheen=0.15, normal=normal)


def look_diamond_plate(nb: NB, ctx):
    O = nb.node("ShaderNodeTexCoord").outputs["Object"]
    a = nb.wave(nb.mapping(O, rot=(0, 0, 0.785)), 28.0, "X", profile="TRI")
    b = nb.wave(nb.mapping(O, rot=(0, 0, -0.785)), 28.0, "X", profile="TRI")
    lozenge = nb.mul(nb.maprange(a, 0.75, 0.9), nb.maprange(b, 0.2, 0.6))
    P = nb.obj_pos()
    sc = scratch_mask(nb, P, cell_len=0.12, spacing=0.012, width=0.0004, sets=2)
    g = grime_mask(nb, P, 3.0, 0.5, 0.8)
    col = nb.mixc(nb.mul(g, 0.5), (0.20, 0.205, 0.21), (0.08, 0.08, 0.08))
    r = nb.add(0.42, nb.add(nb.mul(g, 0.3), nb.mul(sc, 0.15)))
    normal = nb.bump(nb.add(nb.mul(lozenge, 0.0015), nb.mul(sc, -0.00005)), 1.0, 1.0, normal=nb.bevel(0.002))
    return nb.principled(base=col, metallic=0.9, rough=r, normal=normal)


def look_powder_coat(nb: NB, ctx, rough=0.45, bevel=0.004):
    P = nb.obj_pos()
    col = nb.objcolor()
    peel, _ = nb.noise(P, 350.0, detail=1.0)
    sc = scratch_mask(nb, P, cell_len=0.1, spacing=0.012, width=0.0004, sets=3, coverage=0.35)
    g = grime_mask(nb, P, 3.0, 0.55, 0.85)
    col = nb.mixc(nb.mul(sc, 0.4), col, (0.30, 0.30, 0.31))
    col = nb.mixc(nb.mul(g, 0.3), col, (0.09, 0.08, 0.07))
    normal = nb.bump(nb.add(nb.mul(peel, 0.00006), nb.mul(sc, -0.00005)), 1.0, 1.0, normal=nb.bevel(bevel))
    return nb.principled(base=col, rough=nb.add(rough, nb.mul(g, 0.2)), spec=0.5, coat=0.1, coat_rough=0.3,
                         normal=normal)


def look_robot_paint(nb: NB, ctx):
    """Arm links: satin light gray paint on aluminium castings."""
    P = nb.obj_pos()
    col = nb.mixc(1.0, nb.objcolor(), (0.86, 0.86, 0.86), "MULTIPLY")
    peel, _ = nb.noise(P, 700.0, detail=1.0)
    g = grime_mask(nb, P, 4.0, 0.62, 0.85)
    col = nb.mixc(nb.mul(g, 0.12), col, (0.35, 0.34, 0.33))
    normal = nb.bump(nb.mul(peel, 0.00003), 1.0, 1.0, normal=nb.bevel(0.004))
    return nb.principled(base=col, rough=nb.add(0.3, nb.mul(g, 0.1)), spec=0.5, coat=0.3, coat_rough=0.18,
                         normal=normal)


def look_anodized(nb: NB, ctx, rough=0.32):
    P = nb.obj_pos()
    col = nb.objcolor()
    sc = scratch_mask(nb, P, cell_len=0.06, spacing=0.008, width=0.0003, sets=2)
    col = nb.mixc(nb.mul(sc, 0.5), col, (0.65, 0.66, 0.67))
    normal = nb.bump(nb.mul(sc, -0.00005), 1.0, 1.0, normal=nb.bevel(0.002))
    return nb.principled(base=col, metallic=1.0, rough=nb.add(rough, nb.mul(sc, 0.1)), normal=normal)


def look_glossy_plastic(nb: NB, ctx, rough=0.25, coat=0.6, emit=0.0, base=None):
    col = nb.objcolor() if base is None else base
    kw = {}
    if emit > 0:
        kw = dict(emit=col, emit_strength=emit)
    return nb.principled(base=col, rough=rough, coat=coat, coat_rough=0.05, spec=0.5, **kw)


def look_insulation(nb: NB, ctx):
    P = nb.world_pos()
    q = nb.wave(nb.mapping(P, rot=(0, 0, 0.785)), 4.0, "X", profile="SIN")
    q2 = nb.wave(nb.mapping(P, rot=(0, 0, -0.785)), 4.0, "X", profile="SIN")
    wr, _ = nb.noise(P, 5.0, detail=4.0)
    h = nb.add(nb.mul(nb.mul(q, q2), 0.004), nb.mul(wr, 0.003))
    normal = nb.bump(h, 1.0, 1.0)
    return nb.principled(base=nb.objcolor(), rough=0.55, metallic=0.3, sheen=0.4, normal=normal)


# ------------------------------------------------------------------ trailer looks
def look_oak_floor(nb: NB, ctx):
    """Laminated oak trailer floor: the MuJoCo board texture, worn varnish
    that is glossier between the wheel paths, gray dirt, scratches along the
    van and a small bump from the strip joints."""
    P = nb.world_pos()
    col = base_from_obj(nb, ctx)
    col = nb.hsv(col, sat=1.3, val=0.85)
    g = grime_mask(nb, P, 1.4, 0.45, 0.8)
    half = float(ctx.get("floor_half_width", 1.28))
    ay = nb.math("ABSOLUTE", nb.sep(P)[1])
    edge = nb.mul(nb.maprange(ay, half - 0.25, half, 0.0, 0.7, smooth=True), grime_mask(nb, P, 4.0, 0.3, 0.7))
    dirt = nb.math("MAXIMUM", nb.mul(g, 0.45), edge, clamp=True)
    col = nb.mixc(dirt, col, (0.10, 0.085, 0.07))
    sc = scratch_mask(nb, nb.mapping(P, scale=(0.2, 1.0, 1.0)), cell_len=0.2, spacing=0.02, width=0.0006, sets=2,
                      coverage=0.3)
    col = nb.mixc(nb.mul(sc, 0.25), col, (0.42, 0.36, 0.30))
    rn, _ = nb.noise(nb.mapping(P, scale=(0.5, 3.0, 3.0)), 1.5, detail=3.0)
    rough = nb.add(nb.maprange(rn, 0.3, 0.7, 0.55, 0.75), nb.mul(dirt, 0.2))
    h = nb.mul(sc, -0.00004)
    if ctx.get("texture"):
        t, _ = nb.image(ctx["texture"], tex_vec(nb, ctx), non_color=True)
        tl = nb.node("ShaderNodeRGBToBW")
        nb.set(tl.inputs[0], t)
        h = nb.add(h, nb.mul(nb.maprange(tl.outputs[0], 0.08, 0.25, -0.0006, 0.0), 1.0))
    normal = nb.bump(h, 1.0, 1.0)
    return nb.principled(base=col, rough=rough, spec=0.3, normal=normal)


def look_composite_wall(nb: NB, ctx):
    """White composite wall panel: painted steel skin with a satin coat, light
    orange peel, the MuJoCo rub marks and dirt low on the wall."""
    P = nb.world_pos()
    col = base_from_obj(nb, ctx)
    low = low_z_mask(nb, 0.2, 0.9)
    g = grime_mask(nb, P, 2.0, 0.55, 0.8)
    col = nb.mixc(nb.mul(nb.mul(g, low), 0.35), col, (0.30, 0.28, 0.25))
    peel, _ = nb.noise(P, 450.0, detail=1.0)
    dent, _ = nb.noise(P, 1.8, detail=2.0)
    h = nb.add(nb.mul(peel, 0.00003), nb.mul(dent, 0.0012))
    normal = nb.bump(h, 1.0, 1.0)
    rough = nb.add(0.32, nb.mul(g, 0.2))
    return nb.principled(base=col, rough=rough, spec=0.5, coat=0.25, coat_rough=0.25, normal=normal)


def look_galvanized(nb: NB, ctx, rough=0.38, wear=0.5):
    """Galvanized steel with the spangle of the MuJoCo texture, scratches that
    show brighter metal and dirt."""
    P = nb.world_pos()
    col = base_from_obj(nb, ctx)
    sc = scratch_mask(nb, P, cell_len=0.1, spacing=0.01, width=0.0004, sets=2, coverage=0.3)
    g = grime_mask(nb, P, 3.0, 0.55, 0.85)
    col = nb.mixc(nb.mul(g, 0.4 * wear), col, (0.10, 0.10, 0.10))
    col = nb.mixc(nb.mul(sc, 0.5 * wear), col, (0.80, 0.81, 0.82))
    r = nb.add(rough, nb.add(nb.mul(g, 0.25 * wear), nb.mul(sc, -0.1)))
    normal = nb.bump(nb.mul(sc, -0.00005), 1.0, 1.0, normal=nb.bevel(0.0015))
    return nb.principled(base=col, metallic=nb.maprange(g, 0.0, 1.0, 0.85, 0.4), rough=r, normal=normal)


def look_concrete(nb: NB, ctx):
    P = nb.world_pos()
    col = nb.objcolor()
    f, _ = nb.noise(P, 3.0, detail=6.0)
    fine, _ = nb.noise(P, 120.0, detail=2.0)
    col = nb.mixc(nb.maprange(f, 0.3, 0.7, 0.0, 0.25), col, (0.25, 0.25, 0.24))
    tyre, _ = nb.noise(nb.mapping(P, scale=(0.3, 6.0, 6.0)), 2.0, detail=3.0)
    col = nb.mixc(nb.mul(nb.maprange(tyre, 0.62, 0.72), 0.5), col, (0.05, 0.05, 0.05))
    normal = nb.bump(nb.mul(fine, 0.0004), 1.0, 1.0)
    return nb.principled(base=col, rough=nb.maprange(f, 0.3, 0.7, 0.62, 0.85), spec=0.35, normal=normal)


# ------------------------------------------------------------------ table
# (pattern on the MuJoCo material name, look function, extra params)
UPGRADES = [
    (r"^hold_mat_tr_floor", look_oak_floor, {}),
    (r"^hold_mat_tr_(wall|front)", look_composite_wall, {}),
    (r"^hold_mat_tr_(post|scuff|galv)", look_galvanized, dict(rough=0.36, wear=0.5)),
    (r"^hold_mat_tr_(threshold|steel)", look_galvanized, dict(rough=0.42, wear=0.9)),
    (r"^hold_mat_tr_leveler", look_textured_paint, dict(rough=0.5, wear=0.8)),
    (r"^hold_mat_tr_rail", look_brushed_metal, dict(base=(0.74, 0.75, 0.76), rough=0.3, space="world")),
    (r"^hold_mat_tr_frame", look_brushed_metal, dict(base=(0.66, 0.67, 0.68), rough=0.34, space="world")),
    (r"^hold_mat_tr_roof", look_textured_paint, dict(rough=0.45, wear=0.2)),
    (r"^hold_mat_tr_lens", look_emissive_strip, dict(kelvin=5000.0, strength=16.0)),
    (r"^hold_mat_tr_housing", look_painted_metal, dict(rough=0.4, wear=0.2, bevel=0.002)),
    (r"^hold_mat_tr_concrete", look_concrete, {}),
    (r"^hold_mat_tr_seal", look_fabric, dict(space="world", weave_scale=260.0, rough=0.7, sheen=0.25)),
    (r"^hold_mat_tr_dock_wall", look_plain, dict(rough=0.85)),
    (r"^hold_mat_tr_(hazard|placard)", look_textured_paint, dict(rough=0.5, wear=0.6)),
    (r"^hold_mat_tr_outside", look_outside, dict(strength=2.5)),
    (r"^hold_mat_ceiling", look_liner, dict(ceiling=True, grime=0.2)),
    (r"^hold_mat_liner_low", look_liner, dict(low=True, grime=0.6)),
    (r"^hold_mat_liner", look_liner, dict(grime=0.45)),
    (r"^hold_mat_floor", look_floor, {}),
    (r"^hold_mat_rail", look_rail, {}),
    (r"^hold_mat_door_frame", look_painted_metal, dict(rough=0.4, wear=0.8)),
    (r"^hold_mat_housing", look_painted_metal, dict(rough=0.38, wear=0.3, bevel=0.002)),
    (r"^hold_mat_lens", look_emissive_strip, dict(kelvin=4100.0, strength=14.0)),
    (r"^hold_mat_hazard", look_textured_paint, dict(rough=0.55, wear=0.9)),
    (r"^hold_mat_placard", look_textured_paint, dict(rough=0.35, wear=0.3, coat=0.2)),
    (r"^hold_mat_outside", look_outside, dict(strength=4.0)),
    (r"^hold_mat_backing", look_plain, dict(base=(0.28, 0.28, 0.27), rough=0.8)),
    (r"^hold_mat_detector", look_glossy_plastic, dict(rough=0.35, coat=0.2)),
    (r"^hold_mat_net_edge", look_fabric, dict(space="world", weave_scale=300.0)),
    (r"^hold_mat_net", look_fabric, dict(space="world", weave_scale=300.0)),
    (r"^hold_mat_skin", look_painted_metal, dict(rough=0.5, wear=0.2, bevel=0.0)),
    (r"^hold_mat_frames", look_painted_metal, dict(rough=0.45, wear=0.2, bevel=0.002)),
    (r"^hold_mat_insulation", look_insulation, {}),
    (r"^bag_mat_hard_body", look_polycarbonate, {}),
    (r"^bag_mat_hard_trim", look_black_plastic, dict(rough=0.45)),
    (r"^bag_mat_.*_zip", look_fabric, dict(weave_scale=600.0, rough=0.7, sheen=0.3, wrinkles=0.0)),
    (r"^bag_mat_.*_metal", look_brushed_metal, {}),
    (r"^bag_mat_.*_label", look_paper, dict(rough=0.35, coat=0.35)),
    (r"^bag_mat_carton_body", look_cardboard, {}),
    (r"^bag_mat_carton_tape", look_tape, {}),
    (r"^bag_mat_carton_sticker", look_paper, dict(rough=0.5, coat=0.1)),
    (r"^bag_mat_carton_strap", look_glossy_plastic, dict(rough=0.3, coat=0.2)),
    (r"^bag_mat_duffel_body", look_fabric, dict(weave_scale=500.0, rough=0.5, sheen=0.45)),
    (r"^bag_mat_.*_(body|accent)", look_fabric, dict(weave_scale=420.0, rough=0.78, sheen=0.6)),
    (r"^bag_mat_.*_trim", look_fabric, dict(weave_scale=700.0, rough=0.72, sheen=0.4, wrinkles=0.0003)),
    (r"^feeder_belt", look_rubber, dict(ribs=True)),
    (r".*/mat_link$", look_robot_paint, {}),
    (r".*/mat_cover$", look_black_plastic, dict(rough=0.5)),
    (r".*/mat_(flange|plate)$", look_brushed_metal, dict(base=(0.72, 0.73, 0.74), rough=0.22, radial=True)),
    (r".*/mat_chassis$", look_powder_coat, dict(rough=0.48, bevel=0.005)),
    (r".*/mat_deck$", look_diamond_plate, {}),
    (r".*/mat_track$", look_rubber, dict(tread=True)),
    (r".*/mat_wheel$", look_anodized, dict(rough=0.38)),
    (r".*/mat_accent$", look_glossy_plastic, dict(rough=0.3, coat=0.4, emit=0.6)),
    (r".*/mat_estop$", look_glossy_plastic, dict(rough=0.22, coat=0.7)),
    (r".*/mat_foam$", look_foam, {}),
    (r".*/mat_block$", look_anodized, dict(rough=0.3)),
    (r".*/mat_sensor$", look_glossy_plastic, dict(rough=0.12, coat=1.0)),
]


def find_upgrade(name: str):
    for pat, fn, params in UPGRADES:
        if re.search(pat, name or ""):
            return pat, fn, params
    return None


def fallback(nb: NB, ctx):
    """Plain Principled BSDF from the MuJoCo material values."""
    shin = float(ctx.get("shininess", 0.5))
    spec = float(ctx.get("specular", 0.5))
    rough = max(0.08, min(0.95, 0.9 - 0.75 * shin))
    col = base_from_obj(nb, ctx)
    kw = {}
    if ctx.get("emission", 0.0) > 0:
        kw = dict(emit=col, emit_strength=float(ctx["emission"]) * 2.0)
    return nb.principled(base=col, rough=rough, spec=min(1.0, spec), **kw)


def build_material(name: str, ctx: dict) -> bpy.types.Material:
    """Make the Blender material for a MuJoCo material name.

    ctx: the manifest material entry with "texture" turned into an absolute
    path (or None).
    """
    mat = bpy.data.materials.new(name)
    nb = NB(mat)
    up = find_upgrade(name)
    if up is None:
        shader = fallback(nb, ctx)
        mat["holdfast_look"] = "fallback"
    else:
        pat, fn, params = up
        shader = fn(nb, ctx, **params)
        mat["holdfast_look"] = fn.__name__
    nb.output(shader)
    return mat


def material_table():
    """Rows of (pattern, look, params) for NOTES.md."""
    return [(p, fn.__name__, params) for p, fn, params in UPGRADES]
