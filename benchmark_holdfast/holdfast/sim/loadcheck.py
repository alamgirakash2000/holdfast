"""Physics check of a planned load in MuJoCo with the real hold and real bags.

The scene holds the collision geometry of the hold (holdfast.hold, no visual
detail), every placed bag as a free body with its own collision shapes and
contact settings (holdfast.bags.add_bag), and a net at the door-side face of
the section (x = 0). The net is a static box that only bags touch. Changing
contype of a compiled model at run time did not change the contacts in the
MuJoCo version used here, so the scene is compiled twice, with and without
the net. The load settles without the net, and the settled state is copied
into both runs. The net is a world geom, so the state layout of the two
models is the same.

Load shift: a steady horizontal acceleration toward the door, done by tilting
gravity, for 1 s, then 0.5 s of recovery. A bag counts as moved if it ends more
than 5 cm from its settled pose. These profiles compare strategies only. They
are far below the 9 g forward emergency landing load of 14 CFR 25.561.
"""

from __future__ import annotations

import mujoco
import numpy as np

from holdfast.bags import add_bag, default_spec
from holdfast.hold import add_hold
from holdfast.hold.specs import HOLDS
from holdfast.planners.heightmap import perm_quat

G = 9.81  # gravity (m/s2)
NET_T = 0.03  # half thickness of the net box (m)


def build_load_scene(hold_name: str, placed, bags_by_id, net_on: bool = False):
    """Model with the hold, a net at x = 0 and the placed bags.

    placed: placement records (id, perm, center in m). bags_by_id: bag specs
    by id. The net is always in the model, but it has contacts only when
    net_on is True. Returns (model, data, bag body ids, net geom id).
    """
    hold = HOLDS[hold_name]
    spec = default_spec(f"load_{hold_name}")
    add_hold(spec, hold, visual_detail=False, set_visual=False, n_lights=1)
    H = float(hold.height)
    half = float(hold.half_width_at(H)) + 0.05
    net = spec.worldbody.add_geom(
        name="door_net", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-NET_T - 0.002, 0.0, H / 2], size=[NET_T, half, H / 2]
    )
    net.contype = 1 if net_on else 0
    net.conaffinity = 1 if net_on else 0
    net.friction = [0.5, 0.005, 0.0001]
    net.rgba = [0.9, 0.5, 0.1, 0.3]
    names = []
    for k, p in enumerate(placed):
        bag = bags_by_id[p["id"]]
        q = perm_quat(p["perm"])
        c = np.asarray(p["center"], float) + np.array([0.0, 0.0, 0.002])
        body = add_bag(spec, bag, f"L{k:03d}", pos=c, quat=q, visual=False)
        names.append(body.name)
    model = spec.compile()
    data = mujoco.MjData(model)
    ids = np.array([model.body(n).id for n in names], dtype=int)
    return model, data, ids, model.geom("door_net").id


def _run(model, data, seconds):
    """Step the simulation for the given time in s."""
    for _ in range(int(round(seconds / model.opt.timestep))):
        mujoco.mj_step(model, data)


def check_load(
    hold_name: str,
    placed,
    bags_by_id,
    levels=(0.2, 0.4),
    settle_s: float = 1.0,
    push_s: float = 1.0,
    recover_s: float = 0.5,
    move_thr: float = 0.05,
    tip_deg: float = 20.0,
):
    """Settle the load, then shift it toward the door with and without the net.

    levels: horizontal accelerations in g, one open run and one net run per
    level. settle_s, push_s and recover_s are durations in s. A bag counts as
    moved when it ends more than move_thr (m) from its settled pose and as
    tipped when its up axis turned by more than tip_deg (degrees).

    Returns {} for an empty load, otherwise a dict with n_bags, the settle
    measures (settle_mean, settle_max in m, settle_moved_frac: share that
    moved more than 3 cm) and, per run, keys such as "net_0.4_moved_frac":
    tipped_frac, moved_frac, mean_disp and max_disp (m), out_frac (share of
    bags past the door plane) and unstable (the simulation diverged).
    """
    if not placed:
        return {}
    model, data, ids, _ = build_load_scene(hold_name, placed, bags_by_id, net_on=False)
    model_n, data_n, ids_n, _ = build_load_scene(hold_name, placed, bags_by_id, net_on=True)
    mujoco.mj_forward(model, data)
    p_plan = data.xpos[ids].copy()
    _run(model, data, settle_s)
    p0 = data.xpos[ids].copy()
    z0 = data.xmat[ids].reshape(-1, 3, 3)[:, :, 2].copy()
    settle = np.linalg.norm(p0 - p_plan, axis=1)
    q0 = data.qpos.copy()
    out = dict(
        n_bags=len(ids),
        settle_mean=float(settle.mean()),
        settle_max=float(settle.max()),
        settle_moved_frac=float((settle > 0.03).mean()),
    )
    runs = [
        (f"{tag}_{g:.1f}", g, md)
        for g in levels
        for tag, md in (("open", (model, data, ids)), ("net", (model_n, data_n, ids_n)))
    ]
    for tag, accel_g, (m, d, bid) in runs:
        d.qpos[:] = q0
        d.qvel[:] = 0.0
        d.time = 0.0
        mujoco.mj_forward(m, d)
        # a hold that slows down while the door end is in front pushes the load toward -x
        m.opt.gravity[:] = (-accel_g * G, 0.0, -G)
        _run(m, d, push_s)
        m.opt.gravity[:] = (0.0, 0.0, -G)
        _run(m, d, recover_s)
        p1 = d.xpos[bid]
        disp = np.linalg.norm(p1 - p0, axis=1)
        z1 = d.xmat[bid].reshape(-1, 3, 3)[:, :, 2]
        tilt = np.degrees(np.arccos(np.clip(np.abs((z0 * z1).sum(axis=1)), -1.0, 1.0)))
        out[f"{tag}_tipped_frac"] = float((tilt > tip_deg).mean())
        out[f"{tag}_moved_frac"] = float((disp > move_thr).mean())
        out[f"{tag}_mean_disp"] = float(disp.mean())
        out[f"{tag}_max_disp"] = float(disp.max())
        out[f"{tag}_out_frac"] = float((p1[:, 0] < -0.02).mean())
        out[f"{tag}_unstable"] = bool(not np.all(np.isfinite(d.qpos)))
    return out
