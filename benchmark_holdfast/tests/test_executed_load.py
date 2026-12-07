"""Executed load: HALO places 12 bags of an A320 stream with the robot exactly as in the paper runs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from holdfast import runner

REFERENCE = Path(__file__).resolve().parent / "data" / "halo_exec_a320_s100.json"


@pytest.mark.slow
def test_halo_executed_load_matches_the_paper_code(tmp_path, reach):
    """HALO on development stream 100 of the A320 hold, 12 bags with the
    simulated robot: the planned and placed counts and every bag entry of
    the stored result (grip faces, lean flags, errors, cycle times, pose
    errors, tilts and torque ratios) are the same."""
    reach("a320_aft")
    ref = json.loads(REFERENCE.read_text(encoding="utf-8"))
    (job,) = runner.make_jobs(tmp_path, ["a320_aft"], [100], ["halo"], mode="exec", n_bags=12)
    res = runner.run_job(job)
    assert not res.startswith("error"), res
    d = json.loads(runner.job_file(job).read_text(encoding="utf-8"))
    assert d["row"]["n_bags"] == 12
    assert d["row"]["n_planned"] == ref["n_planned"] and d["row"]["n_placed"] == ref["n_placed"]
    assert len(d["bags"]) == len(ref["bags"])
    for r, b in zip(ref["bags"], d["bags"]):
        for k, v in r.items():
            assert b.get(k) == v, (r["k"], k, b.get(k), v)
