"""TSAW and PCT: placements inside the hold that pass the robot checks on replay, the PCT network, the buffer rules."""

from __future__ import annotations

import numpy as np
import torch

from holdfast.hold.specs import HOLDS
from holdfast.planners import heightmap as P
from holdfast.planners.common import BufferStream, bottom_center
from holdfast.planners.learned.pct.env import HoldPCT
from holdfast.planners.learned.pct.model import PCTPolicy
from holdfast.planners.learned.pct.policy import pack_pct
from holdfast.planners.tsaw.tsaw import TSAW, TSAWConfig
from holdfast.training.kfac import KFAC

HOLD = "a320_aft"


def _inside(hold, placed):
    h = HOLDS[hold]
    for p in placed:
        (cx, cy, cz), (sx, sy, sz) = p["center"], p["size"]
        zb = cz - sz / 2
        assert cx - sx / 2 >= -1e-6 and cx + sx / 2 <= h.section_length + 1e-6
        assert zb >= -1e-6 and cz + sz / 2 <= h.height + 1e-6
        assert max(abs(cy - sy / 2), abs(cy + sy / 2)) <= float(h.half_width_at(zb)) + 1e-6


def _replay(hold, table, bags, placed):
    """Replay the placements in order on a fresh map with the planner checks.

    Every placement must pass the robot access checks of
    holdfast.planners.heightmap: the strip rule, the base stand and the reach
    table (SectionMap.robot_check) with the chosen grip and stand among the
    options, and the exact ArmChecker."""
    byid = {b.uid: b for b in bags}
    sm = P.SectionMap(hold, reach=table)
    sm.arm = P.ArmChecker(hold, table, max_checks=10**6)
    for p in placed:
        bag = byid[p["id"]]
        i, j, a, b = p["cell"]
        hit = None
        for c in sm.candidates(bag.dims, "robot"):
            if tuple(c["o"]) != tuple(p["size"]):
                continue
            k = np.flatnonzero((c["I"] == i) & (c["J"] == j))
            if k.size:
                hit = (c, int(k[0]))
                break
        assert hit is not None, "the slot is not a candidate of the planner"
        c, k = hit
        ok, options, carry = sm.robot_check(c, np.array([k]), bag.mass)
        assert ok[0], "the slot fails SectionMap.robot_check"
        f = 0 if p["face"] == "side" else 1
        bx, by = p["stand"]
        assert any(o[0] == f and abs(o[1] - bx) < 1e-9 and abs(o[2] - by) < 1e-9 for o in options[0])
        bottom = bottom_center(c, k, sm.res, sm.y0)
        clear = sm.arm.clear(
            sm, f, bx, by, c["o"], bottom, bag.mass, carry_bottom=max(float(carry[0]), bottom[2] + 0.025)
        )
        assert clear, "ArmChecker refuses it"
        rec = sm.place(c, k, bag, dict(face=p["face"], stand=p["stand"]))
        assert np.allclose(rec["center"], p["center"])


def test_tsaw_valid_and_robot_checked(reach):
    table = reach(HOLD)
    bags = P.stream_for(HOLD, 100)[:12]
    t = TSAW(HOLD, TSAWConfig(K=1, n_iter=2, n_bf=2), table=table, rng_seed=100)
    sm, rej, info = t.pack(bags)
    assert len(sm.placed) >= 6
    assert len(sm.placed) + len(rej) == len(bags)
    assert info["nodes"] > 0
    _inside(HOLD, sm.placed)
    # robot position constraint: slide-in only, walls from the end wall toward the door,
    # and no wall adds more than delta to the loaded length
    for p in sm.placed:
        assert p["front"] <= p["zb"] + sm.tol + 1e-9
    starts = [w["start"] for w in info["walls_list"]]
    assert starts == sorted(starts, reverse=True)
    for p in sm.placed:
        near = p["center"][0] - p["size"][0] / 2
        assert near >= starts[p["wall"]] - t.cfg.delta - sm.res - 1e-9
    _replay(HOLD, table, bags, sm.placed)


def test_pct_valid_and_robot_checked(reach):
    table = reach(HOLD)
    bags = P.stream_for(HOLD, 101)[:10]
    torch.manual_seed(0)
    model = PCTPolicy().eval()
    sm, rej, info = pack_pct(HOLD, bags, model, table, K=1, seed=101)
    assert len(sm.placed) >= 3
    assert len(sm.placed) + len(rej) == len(bags)
    assert info["plan_orders"] > 0  # the Tree of Packing search ran over the buffer
    _inside(HOLD, sm.placed)
    _replay(HOLD, table, bags, sm.placed)
    # the EMS leaves include the corner point leaves
    env = HoldPCT(HOLD, table=table)
    env.reset()
    for p in sm.placed[:3]:
        bag = next(b for b in bags if b.uid == p["id"])
        cand = next(c for c in env.sm.candidates(bag.dims, "robot") if tuple(c["o"]) == tuple(p["size"]))
        env.sm.place(cand, 0, bag)
    for c in env.sm.candidates(bags[-1].dims, "robot"):
        env.scheme = "EMS"
        ems = env.corner_mask(c)
        env.scheme = "CP"
        assert not (env.corner_mask(c) & ~ems).any()


def test_pct_mask_and_kfac_step():
    torch.manual_seed(0)
    m = PCTPolicy(internal=6, leaves=5)
    obs = torch.zeros(4, 12, 9)
    obs[:, :3, :6] = torch.rand(4, 3, 6)
    obs[:, :3, 8] = 1.0
    obs[:, 6:9, :6] = torch.rand(4, 3, 6)
    obs[:, 6:9, 8] = 1.0  # leaves 0 to 2 feasible, 3 and 4 padded
    obs[:, 11, 3:6] = torch.rand(4, 3)
    obs[:, 11, 8] = 1.0
    with torch.no_grad():
        logp, ok, v = m(obs)
    p = logp.exp()
    assert torch.allclose(p.sum(1), torch.ones(4), atol=1e-5)
    assert float(p[:, 3:].max()) < 1e-6
    opt = KFAC(m)
    w0 = m.critic.weight.detach().clone()
    v, lp, ent = m.evaluate_actions(obs, torch.tensor([0, 1, 2, 0]))
    opt.acc_stats = True
    (-lp.mean() - (v - (v + torch.randn_like(v)).detach()).pow(2).mean()).backward(retain_graph=True)
    opt.acc_stats = False
    opt.zero_grad()
    (v.pow(2).mean() - lp.mean()).backward()
    opt.step()
    assert not torch.allclose(w0, m.critic.weight)


def test_buffer_protocol():
    class B:
        def __init__(self, uid):
            self.uid = uid

    bs = BufferStream([B(i) for i in range(6)], K=1)
    assert [b.uid for b in bs.refill()] == [0, 1]
    for _ in range(4):  # bag 0 waits while bag 1, 2, 3, 4 go
        bs.placed(1)
        bs.refill()
    assert bs.forced() == 0
    bs.reject([0])
    assert bs.rejected == [0]
