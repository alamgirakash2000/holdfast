"""Build a Blender Cycles scene from a HoldFast export (runs under bpy only).

The export folder comes from holdfast/render/export.py. This file makes one
Blender mesh per unique MuJoCo mesh, one object per exported geom (meshes are
shared, so instances cost little memory), one material per MuJoCo material
name through the upgrade table in materials.py, area lights for the ceiling
light strips, daylight at the open cargo door, cameras, and the render
settings.

Moving geoms (robot links, bags, the feeder pad) get their pose per frame
from frames.npz. For videos with motion blur I keyframe them.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from . import materials as M

# Lighting defaults. I picked these by eye over my improvement rounds (see
# NOTES.md). Watts are Blender light power, not electrical power.
LIGHT_DEFAULTS = dict(
    strip_watts=16.0,        # per ceiling light strip
    strip_kelvin=4100.0,     # warm white LED or fluorescent strip
    strip_spread_deg=115.0,
    door_watts=300.0,        # area light that fills the door opening from outside
    door_kelvin=6300.0,      # overcast daylight
    sun=True,                # low sun through the door
    sun_strength=3.0,
    sun_kelvin=5600.0,
    sun_elev_deg=24.0,
    sun_azim_deg=-25.0,      # degrees from the door normal toward +x
    world_strength=0.015,    # tiny fill so pure black never happens
    world_color=(0.55, 0.6, 0.68),
    outside_strength=4.0,    # emissive apron card seen through the door
)


@dataclass
class SceneHandle:
    root: Path
    manifest: dict
    frames: dict
    objects: dict = field(default_factory=dict)     # geom name -> object
    dyn: list = field(default_factory=list)          # dyn index -> object
    cameras: dict = field(default_factory=dict)      # camera name -> object
    lights: list = field(default_factory=list)
    tagged: dict = field(default_factory=dict)       # tag -> [objects]
    n_frames: int = 1


# ------------------------------------------------------------------ loading
def load_export(root):
    root = Path(root)
    man = json.loads((root / "manifest.json").read_text())
    meshes = np.load(root / man["files"]["meshes"])
    fz = np.load(root / man["files"]["frames"])
    frames = {k: fz[k] for k in fz.files}
    return man, meshes, frames


def reset_blend():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _mesh(name, v, f, n, uvf, uvm):
    me = bpy.data.meshes.new(name)
    me.from_pydata(v.tolist(), [], f.tolist())
    for lname, arr in (("UVFace", uvf), ("UVMeter", uvm)):
        uvl = me.uv_layers.new(name=lname)
        uvl.data.foreach_set("uv", arr.astype(np.float32).ravel())
    me.uv_layers.active_index = 0
    me.shade_smooth()
    me.normals_split_custom_set(n.astype(np.float32).reshape(-1, 3).tolist())
    me.update()
    return me


def _quat(q):
    return Quaternion((float(q[0]), float(q[1]), float(q[2]), float(q[3])))


def look_at_quat(pos, target, up=(0.0, 0.0, 1.0)):
    """Rotation of a camera at pos looking at target (camera looks along -Z, +Y up)."""
    f = (Vector(target) - Vector(pos)).normalized()
    r = f.cross(Vector(up))
    if r.length < 1e-6:
        r = f.cross(Vector((0.0, 1.0, 0.0)))
    r.normalize()
    u = r.cross(f)
    m = Matrix((r, u, -f)).transposed()
    return m.to_quaternion()


# ------------------------------------------------------------------ build
def build(export_dir, *, hide_tags=(), light_opts=None, world="interior", reset=True,
          texture_root=None) -> SceneHandle:
    """Build the Blender scene for an export folder. Returns a SceneHandle."""
    root = Path(export_dir)
    man, meshes, frames = load_export(root)
    if reset:
        reset_blend()
    scene = bpy.context.scene
    h = SceneHandle(root=root, manifest=man, frames=frames, n_frames=int(man["n_frames"]))
    opts = dict(LIGHT_DEFAULTS)
    opts.update(light_opts or {})

    col_static = bpy.data.collections.new("holdfast_static")
    col_dyn = bpy.data.collections.new("holdfast_dynamic")
    col_light = bpy.data.collections.new("holdfast_lights")
    for c in (col_static, col_dyn, col_light):
        scene.collection.children.link(c)

    # materials
    tex_root = Path(texture_root) if texture_root else root
    mats = {}
    half = 0.5 * float(man.get("info", {}).get("floor_width", 1.2))
    for name, entry in man["materials"].items():
        ctx = dict(entry)
        ctx["floor_half_width"] = half
        ctx["texture"] = str(tex_root / entry["texture"]) if entry.get("texture") else None
        mats[name] = M.build_material(name, ctx)
    nomat = M.build_material("holdfast_nomat", {"specular": 0.5, "shininess": 0.5})

    # meshes, made on first use
    blender_meshes = {}

    def get_mesh(mid):
        if mid not in blender_meshes:
            blender_meshes[mid] = _mesh(mid, meshes[f"{mid}_v"], meshes[f"{mid}_f"], meshes[f"{mid}_n"],
                                        meshes[f"{mid}_uvf"], meshes[f"{mid}_uvm"])
            blender_meshes[mid].materials.append(None)
        return blender_meshes[mid]

    hide = set(hide_tags)
    h.dyn = [None] * int(man["n_dynamic"])
    for g in man["geoms"]:
        me = get_mesh(g["mesh"])
        ob = bpy.data.objects.new(g["name"], me)
        ob.rotation_mode = "QUATERNION"
        ob.location = g["pos"]
        ob.rotation_quaternion = _quat(g["quat"])
        ob.color = M.lin4(g["rgba"])
        ob.material_slots[0].link = "OBJECT"
        ob.material_slots[0].material = mats.get(g["material"], nomat) if g["material"] else nomat
        ob["mj_geom"] = g["id"]
        ob["mj_body"] = g["body"]
        (col_dyn if g["dyn"] >= 0 else col_static).objects.link(ob)
        if g["dyn"] >= 0:
            h.dyn[g["dyn"]] = ob
        h.objects[g["name"]] = ob
        for t in g["tags"]:
            h.tagged.setdefault(t, []).append(ob)
            if t in hide:
                ob.hide_render = True
        # The apron card stands just outside the door. It shows the outside
        # but must not block the sun or the door light.
        if g["material"] and "outside" in g["material"]:
            ob.visible_shadow = False

    _add_lights(h, col_light, opts)
    _add_cameras(h)
    _setup_world(world, opts)
    scene.frame_start = 1
    scene.frame_end = max(1, h.n_frames)
    return h


def _strip_for_light(man, light_name):
    """Find the lens geom that belongs to a ceiling light (hold_light3 ->
    hold_vis_light_lens3)."""
    if "_light" not in light_name:
        return None
    prefix, idx = light_name.rsplit("_light", 1)
    want = f"{prefix}_vis_light_lens{idx}"
    for g in man["geoms"]:
        if g["name"] == want:
            return g
    return None


def _area_light(name, size_x, size_y, watts, kelvin, loc, rot, col, spread=None, visible=False):
    ld = bpy.data.lights.new(name, "AREA")
    ld.shape = "RECTANGLE"
    ld.size = size_x
    ld.size_y = size_y
    ld.energy = watts
    ld.use_temperature = True
    ld.temperature = kelvin
    if spread is not None:
        ld.spread = math.radians(spread)
    ob = bpy.data.objects.new(name, ld)
    ob.location = loc
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = rot
    ob.visible_camera = visible
    col.objects.link(ob)
    return ob


def _add_lights(h: SceneHandle, col, opts):
    man = h.manifest
    info = man.get("info", {})
    for L in man["lights"]:
        name = L["name"]
        if name.endswith("door_daylight"):
            continue
        g = _strip_for_light(man, name)
        if g is not None:
            loc = Vector(g["pos"]) - Vector((0.0, 0.0, 0.004))
            ob = _area_light(name, 2 * g["size"][0], 2 * g["size"][1], opts["strip_watts"], opts["strip_kelvin"],
                             loc, Quaternion(), col, spread=opts["strip_spread_deg"])
        else:
            # MuJoCo light intensities have no unit. This gives a lamp of a
            # few hundred watts for a full-white MuJoCo light.
            ld = bpy.data.lights.new(name, "POINT")
            ld.energy = 400.0 * float(np.mean(L["diffuse"]))
            ld.shadow_soft_size = 0.05
            ob = bpy.data.objects.new(name, ld)
            ob.location = L["pos"]
            col.objects.link(ob)
        h.lights.append(ob)

    if info.get("door_kind") == "rear":
        _add_dock_lights(h, col, opts, info)
        return
    # daylight at the door: an area light that fills the opening from outside,
    # and an optional low sun
    if "door_center" in info:
        side = float(info["door_side"])
        xc = 0.5 * sum(info["door_x_range"])
        z0, z1 = info["door_z_range"]
        poly = info["polygon"]
        ys = [abs(p[0]) for p in poly if z0 - 1e-6 <= p[1] <= z1 + 1e-6] or [abs(info["door_center"][1])]
        y_out = max(ys) + 0.16
        loc = Vector((xc, side * (y_out + 0.03), 0.5 * (z0 + z1)))
        rot = Vector((0.0, -side, 0.0)).to_track_quat("-Z", "Y")
        ob = _area_light("door_daylight", info["door_width"], z1 - z0, opts["door_watts"], opts["door_kelvin"],
                         loc, rot, col, spread=120.0)
        h.lights.append(ob)
        if opts["sun"]:
            sd = bpy.data.lights.new("sun", "SUN")
            sd.energy = opts["sun_strength"]
            sd.angle = math.radians(1.5)
            sd.use_temperature = True
            sd.temperature = opts["sun_kelvin"]
            so = bpy.data.objects.new("sun", sd)
            el = math.radians(opts["sun_elev_deg"])
            az = math.radians(opts["sun_azim_deg"])
            d = Vector((math.sin(az) * math.cos(el), -side * math.cos(az) * math.cos(el), -math.sin(el)))
            so.rotation_mode = "QUATERNION"
            so.rotation_quaternion = d.to_track_quat("-Z", "Y")
            col.objects.link(so)
            h.lights.append(so)


def _add_dock_lights(h: SceneHandle, col, opts, info):
    """Trailer at a dock: the warehouse light fills the rear door opening from
    behind (an area light facing +x), and the dock lamp shines into the van
    from where MuJoCo has its door light."""
    x_out = min(info["door_x_range"]) - 0.35
    z0, z1 = info["door_z_range"]
    loc = Vector((x_out, 0.0, 0.5 * (z0 + z1)))
    rot = Vector((1.0, 0.0, 0.0)).to_track_quat("-Z", "Y")
    ob = _area_light("door_daylight", info["door_width"], info["door_height"], opts.get("dock_watts", 220.0),
                     opts.get("dock_kelvin", 4600.0), loc, rot, col, spread=120.0)
    h.lights.append(ob)
    lamp = next((L for L in h.manifest["lights"] if L["name"].endswith("door_daylight")), None)
    if lamp is not None and opts.get("dock_lamp", True):
        ld = bpy.data.lights.new("dock_lamp", "SPOT")
        ld.energy = opts.get("dock_lamp_watts", 900.0)
        ld.spot_size = math.radians(55.0)
        ld.spot_blend = 0.7
        ld.shadow_soft_size = 0.08
        ld.use_temperature = True
        ld.temperature = opts.get("dock_lamp_kelvin", 4200.0)
        so = bpy.data.objects.new("dock_lamp", ld)
        so.location = lamp["pos"]
        so.rotation_mode = "QUATERNION"
        so.rotation_quaternion = Vector(lamp["dir"]).to_track_quat("-Z", "Y")
        col.objects.link(so)
        h.lights.append(so)


def _add_cameras(h: SceneHandle):
    scene = bpy.context.scene
    for c in h.manifest["cameras"]:
        cd = bpy.data.cameras.new(c["name"])
        cd.sensor_fit = "VERTICAL"
        cd.angle_y = math.radians(c["fovy"])
        cd.clip_start = 0.005
        cd.clip_end = 200.0
        ob = bpy.data.objects.new(c["name"], cd)
        ob.rotation_mode = "QUATERNION"
        ob.location = c["pos"]
        ob.rotation_quaternion = _quat(c["quat"])
        scene.collection.objects.link(ob)
        h.cameras[c["name"]] = ob


def add_custom_camera(h: SceneHandle, pos, target, fovy=50.0, name="custom", up=(0.0, 0.0, 1.0)):
    scene = bpy.context.scene
    cd = bpy.data.cameras.new(name)
    cd.sensor_fit = "VERTICAL"
    cd.angle_y = math.radians(fovy)
    cd.clip_start = 0.005
    cd.clip_end = 200.0
    ob = bpy.data.objects.new(name, cd)
    ob.rotation_mode = "QUATERNION"
    ob.location = pos
    ob.rotation_quaternion = look_at_quat(pos, target, up)
    scene.collection.objects.link(ob)
    h.cameras[name] = ob
    return ob


def set_dof(cam_ob, focus_point=None, distance=None, fstop=4.0):
    cd = cam_ob.data
    cd.dof.use_dof = True
    if focus_point is not None:
        fwd = cam_ob.rotation_quaternion @ Vector((0.0, 0.0, -1.0))
        distance = max(0.05, (Vector(focus_point) - cam_ob.location).dot(fwd))
    cd.dof.focus_distance = float(distance if distance is not None else 2.0)
    cd.dof.aperture_fstop = fstop
    cd.dof.aperture_blades = 6


def _setup_world(kind, opts):
    scene = bpy.context.scene
    w = bpy.data.worlds.new("holdfast_world")
    scene.world = w
    try:
        w.use_nodes = True
    except Exception:
        pass
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    if kind == "studio":
        # soft gradient backdrop for cut-away figures
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.35
        ramp.color_ramp.elements[0].color = (0.035, 0.037, 0.042, 1.0)
        ramp.color_ramp.elements[1].position = 0.75
        ramp.color_ramp.elements[1].color = (0.20, 0.21, 0.23, 1.0)
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs[1].default_value = -1.0
        mr.inputs[2].default_value = 1.0
        nt.links.new(tc.outputs["Generated"], sep.inputs[0])
        nt.links.new(sep.outputs[2], mr.inputs[0])
        nt.links.new(mr.outputs[0], ramp.inputs[0])
        nt.links.new(ramp.outputs[0], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 1.0
    else:
        bg.inputs["Color"].default_value = tuple(opts["world_color"]) + (1.0,)
        bg.inputs["Strength"].default_value = opts["world_strength"]
    nt.links.new(bg.outputs[0], out.inputs[0])


# ------------------------------------------------------------------ frames
def set_frame(h: SceneHandle, f: int):
    """Put every moving geom and camera at frame f (0-based) of frames.npz."""
    fr = h.frames
    pos, quat, vis = fr["pos"][f], fr["quat"][f], fr["visible"][f]
    for k, ob in enumerate(h.dyn):
        if ob is None:
            continue
        ob.location = pos[k].tolist()
        ob.rotation_quaternion = _quat(quat[k])
        ob.hide_render = not bool(vis[k])
    cams = h.manifest["cameras"]
    for c in cams:
        ob = h.cameras.get(c["name"])
        if ob is None:
            continue
        i = c["index"]
        ob.location = fr["cam_pos"][f][i].tolist()
        ob.rotation_quaternion = _quat(fr["cam_quat"][f][i])


def keyframe_all(h: SceneHandle, frame_offset: int = 1, cameras: bool = True):
    """Keyframe every moving geom for all frames (needed for motion blur)."""
    for f in range(h.n_frames):
        set_frame(h, f)
        bf = f + frame_offset
        for ob in h.dyn:
            if ob is None:
                continue
            ob.keyframe_insert("location", frame=bf)
            ob.keyframe_insert("rotation_quaternion", frame=bf)
            ob.keyframe_insert("hide_render", frame=bf)
        if cameras:
            for c in h.manifest["cameras"]:
                ob = h.cameras.get(c["name"])
                ob.keyframe_insert("location", frame=bf)
                ob.keyframe_insert("rotation_quaternion", frame=bf)
    bpy.context.scene.frame_start = frame_offset
    bpy.context.scene.frame_end = frame_offset + h.n_frames - 1


# ------------------------------------------------------------------ render setup
def enable_best_device(prefer=("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL")):
    """Use a GPU when Cycles finds one, else the CPU. Returns (kind, names)."""
    scene = bpy.context.scene
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except KeyError:
        scene.cycles.device = "CPU"
        return "CPU", []
    for kind in prefer:
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        try:
            prefs.get_devices()
        except Exception:
            continue
        devs = [d for d in prefs.devices if d.type == kind]
        if devs:
            for d in prefs.devices:
                d.use = d.type == kind
            scene.cycles.device = "GPU"
            if hasattr(scene.cycles, "denoising_use_gpu"):
                scene.cycles.denoising_use_gpu = True
            return kind, [d.name for d in devs]
    prefs.compute_device_type = "NONE"
    scene.cycles.device = "CPU"
    return "CPU", []


def setup_render(width=640, height=360, samples=64, threshold=0.03, min_samples=0, denoise=True,
                 device="auto", exposure=0.0, look="AgX - Medium High Contrast", view="AgX",
                 motion_blur=False, shutter=0.5, threads=0, seed=0, time_limit=0.0, fast=False,
                 white_balance=4700.0):
    scene = bpy.context.scene
    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x = int(width)
    r.resolution_y = int(height)
    r.resolution_percentage = 100
    r.film_transparent = False
    r.use_motion_blur = bool(motion_blur)
    r.motion_blur_shutter = shutter
    r.use_persistent_data = True
    if threads:
        r.threads_mode = "FIXED"
        r.threads = int(threads)
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.image_settings.color_depth = "8"
    c = scene.cycles
    if device == "cpu":
        c.device = "CPU"
        kind, names = "CPU", []
    else:
        kind, names = enable_best_device()
    c.samples = int(samples)
    c.use_adaptive_sampling = True
    c.adaptive_threshold = float(threshold)
    c.adaptive_min_samples = int(min_samples)
    c.time_limit = float(time_limit)
    c.use_denoising = bool(denoise)
    c.denoiser = "OPENIMAGEDENOISE"
    c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    c.denoising_prefilter = "ACCURATE"
    c.seed = int(seed)
    c.use_light_tree = True
    # An enclosed hold with light walls lives on bounced light.
    c.max_bounces = 8 if fast else 10
    c.diffuse_bounces = 3 if fast else 4
    c.glossy_bounces = 3 if fast else 4
    c.transmission_bounces = 4
    c.transparent_max_bounces = 8
    c.volume_bounces = 0
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 6.0
    c.blur_glossy = 1.0
    c.caustics_reflective = False
    c.caustics_refractive = False
    c.use_auto_tile = True
    c.tile_size = 1024
    vs = scene.view_settings
    vs.view_transform = view
    try:
        vs.look = look
    except TypeError:
        vs.look = "None"
    vs.exposure = float(exposure)
    vs.gamma = 1.0
    # A phone or camera in the hold would balance toward the warm strips, so
    # the strips look near white and the daylight at the door looks blue.
    if white_balance and hasattr(vs, "use_white_balance"):
        vs.use_white_balance = True
        vs.white_balance_temperature = float(white_balance)
        vs.white_balance_tint = 0.0
    scene.display_settings.display_device = "sRGB"
    return kind, names


def render_to(path, camera_ob=None):
    scene = bpy.context.scene
    if camera_ob is not None:
        scene.camera = camera_ob
    # Blender needs an absolute path here. On Windows it resolves a relative
    # path like docs\out.png against the drive root (C:\docs\out.png).
    scene.render.filepath = str(Path(path).resolve())
    bpy.ops.render.render(write_still=True)
    return Path(path)
