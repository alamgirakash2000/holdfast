"""Physics settle and load-shift test of a final load.

The same scene and profile as holdfast.sim.loadcheck.check_load (hold
collision geometry, real bag bodies, net at x = 0, settle 1 s, then a steady
0.4 g toward the door for 1 s and 0.5 s of recovery, open and with the net),
plus the settled fill: the volume of the bags that stay within 5 cm and 20
degrees of their planned pose during the settle, over the hold volume.
"""

from __future__ import annotations

import mujoco
import numpy as np

from holdfast.hold.specs import HOLDS
from holdfast.planners.common import check_hold
from holdfast.sim import loadcheck as LC


def load_test(
    hold_name, placed, bags_by_id, levels=(0.4,), settle_s=1.0, push_s=1.0, recover_s=0.5, move_thr=0.05, tip_deg=20.0
):
    """Settle and load-shift test of the final load placed in hold hold_name.

    placed: placement records (id, perm or quat, center and size in m).
    Records with a quat (leaning bags) use the scene builder of
    holdfast.planners.core.placements. The other arguments are as in
    holdfast.sim.loadcheck.check_load. An empty load gives only settled_fill
    0.0. Otherwise the result is a dict with n_bags, the settle
    measures (settle_mean, settle_max in m, settle_moved_frac), settled_fill
    (share of the hold volume) and, per level, keys such as
    "net_0.4_moved_frac" (tipped_frac, moved_frac, mean_disp, max_disp).
    """
    hold_name = check_hold(hold_name)
    if not placed:
        return dict(settled_fill=0.0)
    hold = HOLDS[hold_name]
    vol = float(hold.area) * float(hold.section_length)
    build = LC.build_load_scene
    if any(p.get("quat") is not None for p in placed):
        # leaning bags carry their own orientation (holdfast.planners.core.placements)
        from holdfast.planners.core.placements import build_load_scene_any as build
    model, data, ids, _ = build(hold_name, placed, bags_by_id, net_on=False)
    model_n, data_n, ids_n, _ = build(hold_name, placed, bags_by_id, net_on=True)
    mujoco.mj_forward(model, data)
    p_plan = data.xpos[ids].copy()
    z_plan = data.xmat[ids].reshape(-1, 3, 3)[:, :, 2].copy()
    LC._run(model, data, settle_s)
    p0 = data.xpos[ids].copy()
    z0 = data.xmat[ids].reshape(-1, 3, 3)[:, :, 2].copy()
    settle = np.linalg.norm(p0 - p_plan, axis=1)
    tilt_s = np.degrees(np.arccos(np.clip(np.abs((z_plan * z0).sum(axis=1)), -1.0, 1.0)))
    stay = (settle <= move_thr) & (tilt_s <= tip_deg)
    vols = np.array([p["size"][0] * p["size"][1] * p["size"][2] for p in placed])
    out = dict(
        n_bags=len(ids),
        settle_mean=float(settle.mean()),
        settle_max=float(settle.max()),
        settle_moved_frac=float((~stay).mean()),
        settled_fill=float(vols[stay].sum() / vol),
    )
    q0 = data.qpos.copy()
    for g in levels:
        for tag, (m, d, bid) in (("open", (model, data, ids)), ("net", (model_n, data_n, ids_n))):
            d.qpos[:] = q0
            d.qvel[:] = 0.0
            d.time = 0.0
            mujoco.mj_forward(m, d)
            m.opt.gravity[:] = (-g * LC.G, 0.0, -LC.G)
            LC._run(m, d, push_s)
            m.opt.gravity[:] = (0.0, 0.0, -LC.G)
            LC._run(m, d, recover_s)
            p1 = d.xpos[bid]
            disp = np.linalg.norm(p1 - p0, axis=1)
            z1 = d.xmat[bid].reshape(-1, 3, 3)[:, :, 2]
            tilt = np.degrees(np.arccos(np.clip(np.abs((z0 * z1).sum(axis=1)), -1.0, 1.0)))
            key = f"{tag}_{g:.1f}"
            out[f"{key}_tipped_frac"] = float((tilt > tip_deg).mean())
            out[f"{key}_moved_frac"] = float((disp > move_thr).mean())
            out[f"{key}_mean_disp"] = float(disp.mean())
            out[f"{key}_max_disp"] = float(disp.max())
    return out
