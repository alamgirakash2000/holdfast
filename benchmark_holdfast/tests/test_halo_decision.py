"""HALO decisions: the first three bags of A320 development stream 100, planned without the robot."""

from __future__ import annotations

import json

import pytest

from holdfast import runner

# The placements that the code of the paper runs gives for this load (the
# same values come out of this package bit for bit).
EXPECTED = [
    dict(
        id=2,
        center=[4.1316500000000005, -0.7961548481858072, 0.28459511699243645],
        size=[0.6967, 0.4736, 0.347],
        perm=[0, 1, 2],
        face="side",
        lean=True,
        quat=[0.9476859449237283, -0.3192042446365967, 0.0, 0.0],
        zb=0.0031848692016478376,
        carry_bottom=0.02818486920164784,
    ),
    dict(
        id=0,
        center=[3.8382500000000004, 0.5250000000000001, 0.17475],
        size=[1.2835, 0.3321, 0.3495],
        perm=[0, 2, 1],
        face="top",
        lean=False,
        quat=None,
        zb=0.0,
        carry_bottom=0.015,
    ),
    dict(
        id=1,
        center=[4.2956, 0.575, 0.64585],
        size=[0.3688, 0.4237, 0.5927],
        perm=[2, 1, 0],
        face="side",
        lean=False,
        quat=None,
        zb=0.3495,
        carry_bottom=0.3645,
    ),
]


def test_first_three_decisions(tmp_path, reach):
    """Order, bag ids, centers (to 1e-9 m), sizes, orientations, grip faces,
    lean poses and carry heights of the three placements."""
    reach("a320_aft")
    (job,) = runner.make_jobs(tmp_path, ["a320_aft"], [100], ["halo"], mode="plan", n_bags=3)
    res = runner.run_job(job)
    assert not res.startswith("error"), res
    d = json.loads(runner.job_file(job).read_text(encoding="utf-8"))
    assert d["rejected"] == [] and d["row"]["n_placed"] == 3 and d["row"]["dec_n"] == 3
    assert [p["id"] for p in d["placed"]] == [e["id"] for e in EXPECTED]
    for p, e in zip(d["placed"], EXPECTED):
        assert p["center"] == pytest.approx(e["center"], abs=1e-9), e["id"]
        assert p["size"] == e["size"] and p["perm"] == e["perm"], e["id"]
        assert p["face"] == e["face"] and p["lean"] == e["lean"], e["id"]
        if e["quat"] is None:
            assert p["quat"] is None, e["id"]
        else:
            assert p["quat"] == pytest.approx(e["quat"], abs=1e-9), e["id"]
        assert p["zb"] == pytest.approx(e["zb"], abs=1e-9) and p["carry_bottom"] == pytest.approx(
            e["carry_bottom"], abs=1e-9
        ), e["id"]
