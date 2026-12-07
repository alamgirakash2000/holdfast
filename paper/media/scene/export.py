"""Export a HoldFast MuJoCo state (or a sequence of states) for Blender.

This file runs in the normal HoldFast Python (numpy, mujoco, pillow). It never
imports bpy. The output folder holds:

- manifest.json: every exported geom with its mesh id, material name, color,
  world pose in the first frame, whether it moves, and tags. It also holds the
  materials (MuJoCo values plus texture file), the cameras and the lights.
- meshes.npz: one entry per unique mesh. Mesh geoms come straight from
  model.mesh_vert and model.mesh_face, primitives are generated here. Every
  mesh has per-corner normals and two per-corner UV sets (face and meter).
- textures/*.png: the 2D textures of the model, written from model.tex_data,
  so the export does not depend on absolute paths of the machine.
- frames.npz: per-frame world poses and visibility of the moving geoms, and
  per-frame poses of all cameras.

A geom is exported when MuJoCo would draw it with the default group switches
(groups 0, 1 and 2) and its alpha is above zero. Collision-only geoms in group
3 are skipped. A geom is static when its body is welded to the world body.
Moving geoms that stay below `cull_z` in every frame (the parked bag pool far
under the hold) are dropped.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

EXPORT_VERSION = 1
DEFAULT_GROUPS = (0, 1, 2)
MJ_DEFAULT_RGBA = np.array([0.5, 0.5, 0.5, 1.0], dtype=np.float32)

GT = mujoco.mjtGeom
TYPE_NAMES = {int(GT.mjGEOM_PLANE): "plane", int(GT.mjGEOM_SPHERE): "sphere",
              int(GT.mjGEOM_CAPSULE): "capsule", int(GT.mjGEOM_ELLIPSOID): "ellipsoid",
              int(GT.mjGEOM_CYLINDER): "cylinder", int(GT.mjGEOM_BOX): "box",
              int(GT.mjGEOM_MESH): "mesh"}


# ------------------------------------------------------------ primitive meshes
def _box(size):
    """24 vertices (4 per face) so every face gets its own normals and UVs."""
    sx, sy, sz = (float(s) for s in size)
    h = np.array([sx, sy, sz])
    verts, faces, n_c, uvf_c, uvm_c = [], [], [], [], []
    # (normal axis, sign, u axis, v axis)
    spec = [(2, 1, 0, 1), (2, -1, 0, 1), (0, 1, 1, 2), (0, -1, 1, 2), (1, 1, 0, 2), (1, -1, 0, 2)]
    for ax, sg, ua, va in spec:
        base = len(verts)
        # Seen from outside, u must run to the right. With a left-handed
        # (u, v, normal) triple the texture would show mirrored, so flip u.
        e = np.eye(3)
        flip = sg * float(np.dot(np.cross(e[ua], e[va]), e[ax])) < 0
        quad = []
        for (a, b) in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            p = np.zeros(3)
            p[ax] = sg * h[ax]
            p[ua] = a * h[ua]
            p[va] = b * h[va]
            quad.append(p)
        verts += quad
        nrm = np.zeros(3)
        nrm[ax] = sg
        # keep the winding counter-clockwise seen from outside
        order = [(0, 1, 2), (0, 2, 3)]
        if np.dot(np.cross(quad[1] - quad[0], quad[2] - quad[0]), nrm) < 0:
            order = [(0, 2, 1), (0, 3, 2)]
        for tri in order:
            faces.append([base + i for i in tri])
            for i in tri:
                p = quad[i]
                n_c.append(nrm)
                pu = -p[ua] if flip else p[ua]
                uvf_c.append([(pu / h[ua] + 1) * 0.5 if h[ua] > 0 else 0.0,
                              (p[va] / h[va] + 1) * 0.5 if h[va] > 0 else 0.0])
                uvm_c.append([pu + h[ua], p[va] + h[va]])
    return (np.array(verts), np.array(faces), np.array(n_c), np.array(uvf_c), np.array(uvm_c))


def _revolve(profile, segs=48):
    """Surface of revolution about z. profile: list of (r, z, nr, nz, smooth_group).

    Consecutive profile points with the same smooth_group form one smooth band.
    Returns verts, faces, per-corner normals, face UVs and meter UVs.
    """
    verts, faces, n_c, uvf_c, uvm_c = [], [], [], [], []
    ang = np.linspace(0.0, 2 * math.pi, segs + 1)
    zs = [p[1] for p in profile]
    zmin, zmax = min(zs), max(zs)
    zr = max(zmax - zmin, 1e-9)
    rmax = max(p[0] for p in profile)
    for i in range(len(profile) - 1):
        r0, z0, nr0, nz0, g0 = profile[i]
        r1, z1, nr1, nz1, g1 = profile[i + 1]
        if g0 != g1:
            continue
        for j in range(segs):
            a0, a1 = ang[j], ang[j + 1]
            ring = []
            for (r, z, nr, nz, a) in ((r0, z0, nr0, nz0, a0), (r0, z0, nr0, nz0, a1),
                                      (r1, z1, nr1, nz1, a1), (r1, z1, nr1, nz1, a0)):
                ring.append((np.array([r * math.cos(a), r * math.sin(a), z]),
                             np.array([nr * math.cos(a), nr * math.sin(a), nz]), a, z))
            base = len(verts)
            verts += [p for p, _, _, _ in ring]
            tris = [(0, 1, 2), (0, 2, 3)]
            for tri in tris:
                pa, pb, pc = (ring[k][0] for k in tri)
                if np.linalg.norm(np.cross(pb - pa, pc - pa)) < 1e-14:
                    continue
                faces.append([base + k for k in tri])
                for k in tri:
                    p, nn, a, z = ring[k]
                    nl = np.linalg.norm(nn)
                    n_c.append(nn / nl if nl > 0 else np.array([0.0, 0.0, 1.0]))
                    uvf_c.append([a / (2 * math.pi), (z - zmin) / zr])
                    uvm_c.append([a * rmax, z - zmin])
    v = np.array(verts)
    f = np.array(faces)
    # outward winding check on the first face
    if len(f):
        tri = v[f[0]]
        nrm = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        if np.dot(nrm, np.array(n_c[0])) < 0:
            f = f[:, ::-1]
            n_c = np.array(n_c).reshape(-1, 3, 3)[:, ::-1].reshape(-1, 3)
            uvf_c = np.array(uvf_c).reshape(-1, 3, 2)[:, ::-1].reshape(-1, 2)
            uvm_c = np.array(uvm_c).reshape(-1, 3, 2)[:, ::-1].reshape(-1, 2)
    return v, f, np.array(n_c), np.array(uvf_c), np.array(uvm_c)


def _cylinder(size, segs=48):
    r, hh = float(size[0]), float(size[1])
    prof = [(0.0, -hh, 0, -1, "b"), (r, -hh, 0, -1, "b"),
            (r, -hh, 1, 0, "s"), (r, hh, 1, 0, "s"),
            (r, hh, 0, 1, "t"), (0.0, hh, 0, 1, "t")]
    return _revolve(prof, segs)


def _capsule(size, segs=48, rings=10):
    r, hh = float(size[0]), float(size[1])
    prof = []
    for k in range(rings + 1):
        th = -math.pi / 2 + (math.pi / 2) * k / rings
        prof.append((r * math.cos(th), -hh + r * math.sin(th), math.cos(th), math.sin(th), "c"))
    for k in range(rings + 1):
        th = (math.pi / 2) * k / rings
        prof.append((r * math.cos(th), hh + r * math.sin(th), math.cos(th), math.sin(th), "c"))
    return _revolve(prof, segs)


def _ellipsoid(size, segs=48, rings=24):
    a, b, c = (float(s) for s in size)
    prof = []
    for k in range(rings + 1):
        th = -math.pi / 2 + math.pi * k / rings
        prof.append((math.cos(th), math.sin(th), math.cos(th), math.sin(th), "e"))
    v, f, n, uvf, uvm = _revolve(prof, segs)
    sc = np.array([a, b, c])
    v = v * sc
    n = n / sc
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return v, f, n, uvf, uvm


def _plane(size):
    hx = float(size[0]) if size[0] > 0 else 50.0
    hy = float(size[1]) if size[1] > 0 else 50.0
    v = np.array([[-hx, -hy, 0], [hx, -hy, 0], [hx, hy, 0], [-hx, hy, 0]], float)
    f = np.array([[0, 1, 2], [0, 2, 3]])
    n = np.tile([0.0, 0.0, 1.0], (6, 1))
    c = v[f.reshape(-1)]
    uvf = np.stack([(c[:, 0] + hx) / (2 * hx), (c[:, 1] + hy) / (2 * hy)], 1)
    uvm = np.stack([c[:, 0] + hx, c[:, 1] + hy], 1)
    return v, f, n, uvf, uvm


def primitive_mesh(gtype: int, size):
    name = TYPE_NAMES.get(int(gtype))
    if name == "box":
        return _box(size)
    if name == "cylinder":
        return _cylinder(size)
    if name == "capsule":
        return _capsule(size)
    if name == "sphere":
        return _ellipsoid((size[0], size[0], size[0]))
    if name == "ellipsoid":
        return _ellipsoid(size)
    if name == "plane":
        return _plane(size)
    raise ValueError(f"unsupported geom type {gtype}")


def mujoco_mesh(model: mujoco.MjModel, mid: int):
    """Vertices, faces, per-corner normals and UVs of a compiled MuJoCo mesh.

    MuJoCo keeps texture coordinates with v pointing down the image (row 0 at
    the top). Blender puts v = 0 at the bottom, so I flip v here.
    """
    va, vn = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
    fa, fn = model.mesh_faceadr[mid], model.mesh_facenum[mid]
    v = model.mesh_vert[va:va + vn].astype(np.float64)
    f = model.mesh_face[fa:fa + fn].astype(np.int64)
    na = model.mesh_normaladr[mid]
    nrm = model.mesh_normal[na:na + model.mesh_normalnum[mid]]
    fnrm = model.mesh_facenormal[fa:fa + fn]
    n_c = nrm[fnrm.reshape(-1)].astype(np.float64)
    ta = model.mesh_texcoordadr[mid]
    if ta >= 0 and model.mesh_texcoordnum[mid] > 0:
        tc = model.mesh_texcoord[ta:ta + model.mesh_texcoordnum[mid]]
        ftc = model.mesh_facetexcoord[fa:fa + fn]
        uv = tc[ftc.reshape(-1)].astype(np.float64).copy()
        uv[:, 1] = 1.0 - uv[:, 1]
    else:
        # No texcoords: a box projection in meters, like the bag meshes use.
        c = v[f.reshape(-1)]
        ax = np.argmax(np.abs(n_c), axis=1)
        uv = np.where(ax[:, None] == 0, c[:, [1, 2]], np.where(ax[:, None] == 1, c[:, [0, 2]], c[:, [0, 1]]))
    return v, f, n_c, uv, uv.copy()


# ------------------------------------------------------------ small helpers
def mat2quat(mat9) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(mat9, dtype=np.float64).reshape(9))
    return q


def effective_rgba(model: mujoco.MjModel, g: int) -> np.ndarray:
    """The color MuJoCo draws: geom rgba when it differs from the default,
    otherwise the material color."""
    rgba = model.geom_rgba[g].astype(np.float32)
    mid = model.geom_matid[g]
    if mid >= 0 and np.allclose(rgba, MJ_DEFAULT_RGBA):
        return model.mat_rgba[mid].astype(np.float32)
    return rgba


def _name(model, objtype, i, fallback):
    n = mujoco.mj_id2name(model, objtype, i)
    return n if n else f"{fallback}{i}"


def _is_static(model: mujoco.MjModel, body: int) -> bool:
    return int(model.body_weldid[body]) == 0 and int(model.body_mocapid[body]) < 0


def _tex_path(model: mujoco.MjModel, t: int) -> str | None:
    adr = int(model.tex_pathadr[t])
    if adr < 0:
        return None
    raw = bytes(model.paths[adr:]).split(b"\0", 1)[0]
    return raw.decode(errors="ignore") or None


# ------------------------------------------------------------ exporter
class Exporter:
    """Collects one model, then any number of frames, then writes the folder.

    exp = Exporter(model, out_dir, tags={"ceiling": [...]})
    exp.add_frame(data)          # once per frame
    exp.write()
    """

    def __init__(self, model: mujoco.MjModel, out_dir, groups=DEFAULT_GROUPS, tags: dict | None = None,
                 cull_z: float = -2.0, info: dict | None = None, extra_geoms=()):
        self.model = model
        self.out = Path(out_dir)
        self.groups = set(int(g) for g in groups)
        self.cull_z = float(cull_z)
        self.info = dict(info or {})
        self.tags = {k: set(v) for k, v in (tags or {}).items()}
        m = model
        # Candidate geoms: drawn by MuJoCo with the given group switches.
        cand = []
        for g in range(m.ngeom):
            name = _name(m, mujoco.mjtObj.mjOBJ_GEOM, g, "geom")
            if int(m.geom_group[g]) not in self.groups and name not in extra_geoms:
                continue
            if int(m.geom_type[g]) not in TYPE_NAMES:
                continue
            cand.append(g)
        self.cand = np.array(cand, dtype=int)
        self.static = np.array([_is_static(m, m.geom_bodyid[g]) for g in self.cand], dtype=bool)
        self.frames_pos, self.frames_quat, self.frames_vis = [], [], []
        self.frames_cam_pos, self.frames_cam_quat, self.times = [], [], []
        self.first = None

    # -------------------------------------------------------------- frames
    def add_frame(self, data: mujoco.MjData):
        m = self.model
        g = self.cand
        pos = data.geom_xpos[g].astype(np.float64).copy()
        mats = data.geom_xmat[g]
        quat = np.array([mat2quat(r) for r in mats])
        alpha = np.array([effective_rgba(m, k)[3] for k in g])
        vis = (alpha > 0.0) & (pos[:, 2] > self.cull_z)
        if self.first is None:
            self.first = {"pos": pos, "quat": quat, "vis": vis,
                          "rgba": np.array([effective_rgba(m, k) for k in g])}
        self.frames_pos.append(pos)
        self.frames_quat.append(quat)
        self.frames_vis.append(vis)
        self.frames_cam_pos.append(data.cam_xpos.astype(np.float64).copy())
        self.frames_cam_quat.append(np.array([mat2quat(r) for r in data.cam_xmat]) if m.ncam else np.zeros((0, 4)))
        self.times.append(float(data.time))

    # -------------------------------------------------------------- write
    def write(self) -> Path:
        if self.first is None:
            raise RuntimeError("add_frame() was never called")
        m = self.model
        out = self.out
        (out / "textures").mkdir(parents=True, exist_ok=True)
        vis_all = np.array(self.frames_vis)              # F x G
        keep = self.static & self.first["vis"] | (~self.static & vis_all.any(axis=0))
        idx = np.flatnonzero(keep)
        geoms_out = []
        mesh_keys = {}
        mesh_store = {}
        dyn_cols = []
        used_mats = set()

        for j in idx:
            g = int(self.cand[j])
            gtype = int(m.geom_type[g])
            if gtype == int(GT.mjGEOM_MESH):
                key = ("mesh", int(m.geom_dataid[g]))
            else:
                key = (TYPE_NAMES[gtype], tuple(np.round(m.geom_size[g].astype(float), 6)))
            if key not in mesh_keys:
                mid = f"m{len(mesh_keys)}"
                mesh_keys[key] = mid
                if key[0] == "mesh":
                    v, f, n, uvf, uvm = mujoco_mesh(m, key[1])
                    src = _name(m, mujoco.mjtObj.mjOBJ_MESH, key[1], "mesh")
                else:
                    v, f, n, uvf, uvm = primitive_mesh(gtype, m.geom_size[g])
                    src = key[0]
                mesh_store[mid] = dict(v=v.astype(np.float32), f=f.astype(np.int32), n=n.astype(np.float32),
                                       uvf=uvf.astype(np.float32), uvm=uvm.astype(np.float32), src=src)
            mat = int(m.geom_matid[g])
            mat_name = _name(m, mujoco.mjtObj.mjOBJ_MATERIAL, mat, "material") if mat >= 0 else None
            if mat_name:
                used_mats.add(mat)
            gname = _name(m, mujoco.mjtObj.mjOBJ_GEOM, g, "geom")
            body = int(m.geom_bodyid[g])
            tags = sorted(t for t, names in self.tags.items() if gname in names)
            dyn = -1
            if not self.static[j]:
                dyn = len(dyn_cols)
                dyn_cols.append(j)
            geoms_out.append({
                "name": gname,
                "id": g,
                "body": _name(m, mujoco.mjtObj.mjOBJ_BODY, body, "body"),
                "type": TYPE_NAMES[gtype],
                "mesh": mesh_keys[key],
                "material": mat_name,
                "rgba": [float(x) for x in self.first["rgba"][j]],
                "group": int(m.geom_group[g]),
                "size": [float(x) for x in m.geom_size[g]],
                "pos": [float(x) for x in self.first["pos"][j]],
                "quat": [float(x) for x in self.first["quat"][j]],
                "static": bool(self.static[j]),
                "dyn": dyn,
                "tags": tags,
            })

        # textures used by the exported materials
        tex_files = {}
        role_rgb = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
        materials = {}
        for mat in sorted(used_mats):
            name = _name(m, mujoco.mjtObj.mjOBJ_MATERIAL, mat, "material")
            tid = int(m.mat_texid[mat, role_rgb])
            tex_rel = None
            if tid >= 0 and int(m.tex_type[tid]) == int(mujoco.mjtTexture.mjTEXTURE_2D):
                if tid not in tex_files:
                    tex_files[tid] = self._write_texture(tid)
                tex_rel = tex_files[tid]
            materials[name] = {
                "rgba": [float(x) for x in m.mat_rgba[mat]],
                "specular": float(m.mat_specular[mat]),
                "shininess": float(m.mat_shininess[mat]),
                "reflectance": float(m.mat_reflectance[mat]),
                "emission": float(m.mat_emission[mat]),
                "metallic": float(m.mat_metallic[mat]),
                "roughness": float(m.mat_roughness[mat]),
                "texture": tex_rel,
                "texture_source": _tex_path(m, tid) if tid >= 0 else None,
                "texrepeat": [float(x) for x in m.mat_texrepeat[mat]],
                "texuniform": bool(m.mat_texuniform[mat]),
            }

        cams = []
        for c in range(m.ncam):
            cams.append({
                "name": _name(m, mujoco.mjtObj.mjOBJ_CAMERA, c, "camera"),
                "index": c,
                "fovy": float(m.cam_fovy[c]),
                "body": _name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.cam_bodyid[c]), "body"),
                "pos": [float(x) for x in self.frames_cam_pos[0][c]],
                "quat": [float(x) for x in self.frames_cam_quat[0][c]],
            })
        lights = []
        ltype = {int(mujoco.mjtLightType.mjLIGHT_SPOT): "spot", int(mujoco.mjtLightType.mjLIGHT_DIRECTIONAL): "directional"}
        for i in range(m.nlight):
            lights.append({
                "name": _name(m, mujoco.mjtObj.mjOBJ_LIGHT, i, "light"),
                "type": ltype.get(int(m.light_type[i]), "point"),
                "pos": [float(x) for x in m.light_pos[i]],
                "dir": [float(x) for x in m.light_dir[i]],
                "diffuse": [float(x) for x in m.light_diffuse[i]],
                "ambient": [float(x) for x in m.light_ambient[i]],
                "cutoff": float(m.light_cutoff[i]),
                "castshadow": bool(m.light_castshadow[i]),
                "body": _name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.light_bodyid[i]), "body"),
            })

        np.savez_compressed(out / "meshes.npz", **{f"{k}_{a}": v[a] for k, v in mesh_store.items()
                                                    for a in ("v", "f", "n", "uvf", "uvm")})
        dc = np.array(dyn_cols, dtype=int)
        fp = np.array(self.frames_pos)
        fq = np.array(self.frames_quat)
        fv = np.array(self.frames_vis)
        np.savez_compressed(out / "frames.npz",
                            time=np.array(self.times),
                            pos=fp[:, dc].astype(np.float32) if len(dc) else np.zeros((len(fp), 0, 3), np.float32),
                            quat=fq[:, dc].astype(np.float32) if len(dc) else np.zeros((len(fp), 0, 4), np.float32),
                            visible=fv[:, dc] if len(dc) else np.zeros((len(fp), 0), bool),
                            cam_pos=np.array(self.frames_cam_pos, np.float32),
                            cam_quat=np.array(self.frames_cam_quat, np.float32))
        manifest = {
            "version": EXPORT_VERSION,
            "model": bytes(m.names).split(b"\0", 1)[0].decode(errors="ignore"),
            "info": self.info,
            "groups": sorted(self.groups),
            "n_frames": len(self.times),
            "n_dynamic": len(dyn_cols),
            "meshes": {k: {"source": v["src"], "nvert": int(len(v["v"])), "nface": int(len(v["f"]))}
                       for k, v in mesh_store.items()},
            "materials": materials,
            "geoms": geoms_out,
            "cameras": cams,
            "lights": lights,
            "files": {"meshes": "meshes.npz", "frames": "frames.npz"},
        }
        with open(out / "manifest.json", "w") as fh:
            json.dump(manifest, fh, indent=1)
        return out / "manifest.json"

    def _write_texture(self, tid: int) -> str:
        from PIL import Image
        m = self.model
        w, h, c = int(m.tex_width[tid]), int(m.tex_height[tid]), int(m.tex_nchannel[tid])
        adr = int(m.tex_adr[tid])
        px = np.asarray(m.tex_data[adr:adr + w * h * c], dtype=np.uint8).reshape(h, w, c)
        name = _name(m, mujoco.mjtObj.mjOBJ_TEXTURE, tid, "texture").replace("/", "_")
        rel = f"textures/{name}.png"
        mode = {1: "L", 3: "RGB", 4: "RGBA"}[c]
        Image.fromarray(px if c != 1 else px[:, :, 0], mode).save(self.out / rel)
        return rel


# ------------------------------------------------------------ convenience
def visible_geom_ids(model: mujoco.MjModel, data: mujoco.MjData, groups=DEFAULT_GROUPS, cull_z: float = -2.0):
    """Ids of the geoms a single-frame export keeps (used by the tests)."""
    gs = set(groups)
    out = []
    for g in range(model.ngeom):
        if int(model.geom_group[g]) not in gs or int(model.geom_type[g]) not in TYPE_NAMES:
            continue
        if effective_rgba(model, g)[3] <= 0.0:
            continue
        if not _is_static(model, model.geom_bodyid[g]) and data.geom_xpos[g][2] <= cull_z:
            continue
        out.append(g)
    return out


def scene_tags(scene) -> dict:
    """Tags for a holdfast.sim.Scene: the ceiling geoms (for cut-aways)."""
    return {"ceiling": list(scene.meta["geoms"]["ceiling"])}


def scene_info(scene) -> dict:
    d = scene.meta["dims"]
    door = scene.meta["door"]
    info = {"hold": scene.hold.name, "height": float(d["height"]), "x_min": float(d["x_min"]),
            "x_max": float(d["x_max"]), "floor_width": float(d["floor_width"]),
            "top_width": float(d["top_width"]), "polygon": [list(map(float, p)) for p in d["polygon"]],
            "door_center": list(map(float, door["center"])), "door_side": int(door["side"]),
            "door_x_range": list(map(float, door["x_range"])), "door_z_range": list(map(float, door["z_range"])),
            "door_width": float(door["width"]), "door_height": float(door["height"])}
    if getattr(scene.hold, "kind", "aircraft") == "trailer":
        # the trailer door is the rear door at x_min (blender_scene lights it from the dock)
        info["door_kind"] = "rear"
    return info


def export_state(model, data, out_dir, tags=None, info=None, **kw) -> Path:
    """Export one MuJoCo state. Returns the manifest path."""
    exp = Exporter(model, out_dir, tags=tags, info=info, **kw)
    exp.add_frame(data)
    return exp.write()


def export_scene(scene, out_dir, **kw) -> Path:
    """Export the current state of a holdfast.sim.Scene."""
    return export_state(scene.model, scene.data, out_dir, tags=scene_tags(scene), info=scene_info(scene), **kw)


def export_sequence(model, states, out_dir, data=None, tags=None, info=None, **kw) -> Path:
    """Export a sequence. `states` is an iterable of MjData objects, or of
    (qpos, qvel, mocap_pos, mocap_quat) tuples applied to `data` with mj_forward."""
    exp = Exporter(model, out_dir, tags=tags, info=info, **kw)
    for s in states:
        if isinstance(s, mujoco.MjData):
            exp.add_frame(s)
            continue
        qpos, qvel, mpos, mquat = s
        data.qpos[:] = qpos
        data.qvel[:] = qvel
        if model.nmocap:
            data.mocap_pos[:] = mpos
            data.mocap_quat[:] = mquat
        mujoco.mj_forward(model, data)
        exp.add_frame(data)
    return exp.write()
