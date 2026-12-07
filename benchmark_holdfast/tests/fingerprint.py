"""Fingerprint of the A320 and 737 holds and of heightmap planner results on them.

The stored reference (data/hold_fingerprint_reference.json) was made with the
code of the paper runs. Floats are rounded to 1e-6 before hashing, so
last-bit differences between machines do not count.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

REFERENCE = Path(__file__).resolve().parent / "data" / "hold_fingerprint_reference.json"
HOLD_NAMES = ("a320_aft", "b737_aft")
SEED = 100  # a development stream
N_BAGS = 60
MODEL_KEYS = (
    "geom_type",
    "geom_size",
    "geom_pos",
    "geom_quat",
    "geom_rgba",
    "geom_group",
    "geom_contype",
    "geom_conaffinity",
    "geom_friction",
    "geom_matid",
    "geom_dataid",
    "body_pos",
    "body_quat",
    "light_pos",
    "light_dir",
    "light_diffuse",
    "light_ambient",
    "light_attenuation",
    "light_cutoff",
    "cam_pos",
    "cam_quat",
    "cam_fovy",
    "mat_rgba",
    "mat_emission",
    "mat_specular",
    "mat_shininess",
    "mat_texrepeat",
    "tex_width",
    "tex_height",
    "mesh_vert",
)


def _h(arr) -> str:
    a = np.asarray(arr)
    if a.dtype.kind == "f":
        a = np.round(a.astype(np.float64), 6) + 0.0  # + 0.0 turns -0.0 into 0.0
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def model_fingerprint(model) -> dict:
    out = {k: _h(getattr(model, k)) for k in MODEL_KEYS}
    out["names"] = hashlib.sha1(bytes(model.names)).hexdigest()[:16]
    out["counts"] = [
        int(model.ngeom),
        int(model.nbody),
        int(model.nlight),
        int(model.ncam),
        int(model.nmat),
        int(model.ntex),
        int(model.nmesh),
    ]
    return out


def hold_fingerprint(name: str) -> dict:
    """Spec numbers, polygon and compiled model of one hold, with and without visual detail."""
    import mujoco

    from holdfast.hold import add_hold
    from holdfast.hold.specs import HOLDS

    h = HOLDS[name]
    fields = (
        "section_length",
        "bay_length",
        "height",
        "floor_width",
        "top_width",
        "wall_radius",
        "door_width",
        "door_height",
        "door_x",
        "door_sill",
        "door_side",
        "compartment_length",
    )
    out = {"spec": {k: round(float(getattr(h, k)), 9) for k in fields}, "polygon": _h(np.asarray(h.polygon, float))}
    for detail in (True, False):
        spec = mujoco.MjSpec()
        meta = add_hold(spec, h, visual_detail=detail)
        fp = model_fingerprint(spec.compile())
        fp["door"] = {k: _h(np.asarray(v, float)) for k, v in meta["door"].items()}
        fp["cams"] = _h(np.array([meta["cameras"][k]["pos"] for k in sorted(meta["cameras"])]))
        fp["n_col"] = len(meta["geoms"]["collision"])
        fp["n_ceiling"] = len(meta["geoms"]["ceiling"])
        out[f"detail_{int(detail)}"] = fp
    return out


def planner_fingerprint(name: str) -> dict:
    """Far-to-near and deepest-bottom-left heightmap loads of 60 bags with top and side access."""
    from reference_loops import pack_stream

    from holdfast.planners import heightmap as P

    bags = P.stream_for(name, SEED)
    out = {"n_stream": len(bags)}
    for mode in ("top", "side"):
        for heur in ("FAR2NEAR", "DBL"):
            sm, rej, _ = pack_stream(bags[:N_BAGS], name, mode, heur)
            rows = [[p["id"], *p["perm"], *p["center"], p["seat"]] for p in sm.placed]
            out[f"{mode}_{heur}"] = dict(
                n=len(sm.placed), rejected=rej, fill=round(sm.fill_rate(), 9), placed=_h(np.array(rows, float))
            )
    return out


def reference(section: str) -> dict:
    return json.loads(REFERENCE.read_text(encoding="utf-8"))[section]


def normalized(obj):
    """The object as it reads back from JSON (tuples become lists)."""
    return json.loads(json.dumps(obj, sort_keys=True))


def diff(a, b, path="") -> list:
    """Paths where two nested dicts differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += diff(a.get(k), b.get(k), f"{path}/{k}")
        return out
    return [] if a == b else [path]
