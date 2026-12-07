"""GOPT: observation layout, network shapes, a checkpoint round trip and a short pack."""

from __future__ import annotations

import numpy as np
import torch

from holdfast.planners import heightmap as P
from holdfast.planners.learned.gopt import env as GE
from holdfast.planners.learned.gopt.model import GOPTPolicy
from holdfast.planners.learned.gopt.policy import load_model, pack_gopt


def test_obs_and_policy(tmp_path):
    e = GE.HoldGOPT("a320_aft")
    e.reset()
    bags = P.stream_for("a320_aft", 10001)
    lv = e.leaves(bags[0])
    assert 0 < len(lv) <= GE.K_PLACEMENT
    z = [e.leaf_box(lf)[2] for lf in lv]
    assert z == sorted(z)
    o = e.obs(bags[0], lv)
    assert o.shape == (GE.OBS_LEN,)
    valid, orient, items, places = GE.split_obs(o)
    assert valid[: len(lv)].all() and not valid[len(lv) :].any()
    assert ((orient[: len(lv)] >= 0) & (orient[: len(lv)] < 6)).all()
    pol = GOPTPolicy()
    logits, v = pol(torch.from_numpy(np.stack([o, o])))
    assert logits.shape == (2, GE.K_PLACEMENT) and v.shape == (2, 1)
    assert (logits[0, len(lv) :] < -1e7).all()
    ck = tmp_path / "m.pt"
    torch.save(dict(model=pol.state_dict(), config=pol.config, state=dict(updates=0, steps=0)), ck)
    m = load_model(ck)
    sm, rej, info = pack_gopt("a320_aft", P.stream_for("a320_aft", 100)[:8], m, K=2)
    assert len(sm.placed) + len(rej) <= 8 and len(sm.placed) >= 3
