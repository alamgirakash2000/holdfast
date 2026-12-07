"""Offline order search: the beam plan over the loading order of a stream and its replay."""

from __future__ import annotations

from holdfast.planners import heightmap as P
from holdfast.planners import registry as REG
from holdfast.planners.offline import search as OFF


def _halo():
    return REG.spec("halo")[2]


def test_plan_and_replay(reach):
    hold = "a320_aft"
    table = reach(hold)
    bags = P.stream_for(hold, 100, split="train")[:6]
    recs, info = OFF.plan(hold, bags, table, _halo(), beam=2, window=2, branch=1)
    ids = [int(r["id"]) for r in recs]
    assert len(ids) == len(set(ids)) == info["n_placed"] >= 4
    assert set(ids) <= {int(b.uid) for b in bags}
    plan = OFF.to_json(recs)
    rp = REG.build("offline", dict(plan=plan, halo=_halo()), hold, table, 100)
    seen = []

    def on_place(_p, rec):
        seen.append(int(rec["id"]))
        return len(seen) != 2  # the second bag fails

    sm, rej, info2 = rp.pack(bags, on_place=on_place)
    assert seen == ids
    assert [int(r["id"]) for r in sm.placed] == [i for k, i in enumerate(ids) if k != 1]
    assert info2["failed"] == 1
