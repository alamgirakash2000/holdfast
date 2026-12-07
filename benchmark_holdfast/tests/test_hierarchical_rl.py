"""Hierarchical RL planner: observations, the manager and worker networks, a short pack and a short training run."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from holdfast.planners import heightmap as P
from holdfast.planners.learned.hierarchical_rl import env as WE
from holdfast.planners.learned.hierarchical_rl.model import Manager, Worker
from holdfast.planners.learned.hierarchical_rl.policy import load_model, pack_hierarchical
from holdfast.training import hierarchical_rl as T


def test_obs_networks_pack(tmp_path):
    e = WE.HoldHierarchicalRL("a320_aft")
    e.reset()
    bags = P.stream_for("a320_aft", 10001)[:3]
    om = e.m_obs(bags, [True, False, True])
    assert om.shape == (WE.M_LEN,)
    lv = e.leaves(bags[0], None)
    ow = e.w_obs(bags[0], lv)
    assert ow.shape == (WE.W_LEN,)
    m, w = Manager(), Worker()
    qm = m(torch.from_numpy(np.stack([om, om])))
    assert qm.shape == (2, WE.NN) and qm[0, 1] < -1e8 and qm[0, 0] > -1e8
    qw = w(torch.from_numpy(ow[None]))
    assert qw.shape == (1, WE.NL) and (qw[0, len(lv) :] < -1e8).all()
    ck = tmp_path / "m.pt"
    torch.save(dict(m=m.state_dict(), w=w.state_dict(), state=dict()), ck)
    sm, rej, info = pack_hierarchical("a320_aft", P.stream_for("a320_aft", 100)[:8], load_model(ck), K=2)
    assert len(sm.placed) >= 3


@pytest.mark.slow
def test_short_training(tmp_path, monkeypatch):
    """A short run on one environment in this process: it takes steps, updates
    the networks and writes the checkpoint. The step limit ends it, so the
    run does not depend on the speed of the machine."""
    monkeypatch.setattr(T, "WARM", 4)
    st = T.train(tmp_path / "w", minutes=3.0, workers=0, device="cpu", log_every=1, max_steps=12)
    assert st["steps"] > 8 and st["updates"] > 0
    assert (tmp_path / "w" / "ckpt_latest.pt").exists()
