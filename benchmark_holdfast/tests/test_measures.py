"""Measures of executed loads: the hold-full point, per-load measures, stream means, the summary table and Holm."""

from __future__ import annotations

import json
import math
from collections import Counter

import numpy as np
import pytest
from scipy import stats

from holdfast.sim import measures as MS

HOLD = "a320_aft"


def _x(flags, times):
    bags = [
        dict(planned=p is not None, success=bool(p), time=t, error="" if p else "slot headroom")
        for p, t in zip(flags, times)
    ]
    return dict(row=dict(hold=HOLD, planner="halo", seed=100, dec_mean=0.5, dec_n=len(bags), arm_checks=30), bags=bags)


def test_hold_full_and_throughput():
    """Cycles, robot time and throughput count up to the hold-full point, as
    the analysis of the paper does: the failed cycles after it measure the
    stop rule, not the planner."""
    flags = [True, False, None, True] + [None] * 8 + [True]
    times = [30.0, 20.0, 0.0, 30.0] + [0.0] * 8 + [10.0]
    r = MS.load_measures(_x(flags, times))
    assert r["i"] == 4 and r["placed"] == 2 and r["planned"] == 3
    assert r["fails"]["headroom"] == 1
    assert r["n_cycles"] == 3 and r["robot_s"] == 80.0
    assert abs(r["throughput"] - 3600 * 2 / 80.0) < 1e-9
    assert r["cycles_per_placed"] == 1.5
    assert abs(r["checks_per_bag"] - 30 / 13) < 1e-9
    assert MS.hold_full([True] * 5) == 5


def _load(planner, seed, placed, failed=0, skipped=0, repeat=0, full=True):
    """Result of a synthetic executed load: failed headroom cycles alternate with
    the first placed bags, skipped bags (no slot) follow the first placed bag,
    and STOP bags without a slot end the load."""
    ok = dict(planned=True, success=True, time=30.0, volume=0.1, mass=10.0, error="")
    bad = dict(planned=True, success=False, time=20.0, volume=0.1, mass=10.0, error="slot headroom refused")
    none = dict(planned=False, success=False, time=0.0, volume=0.1, mass=10.0, error="no slot")
    bags = [ok, bad] * failed + [ok] * (placed - failed)
    bags = bags[:1] + [none] * skipped + bags[1:] + [none] * MS.STOP
    row = dict(mode="exec", full=full, hold=HOLD, planner=planner, seed=seed, repeat=repeat, dec_mean=0.5)
    row.update(dec_n=len(bags), arm_checks=2 * len(bags))
    return dict(row=row, bags=[dict(b, k=k) for k, b in enumerate(bags)])


LOADS = [
    _load("halo", 1, 20),
    _load("halo", 2, 22, failed=2, skipped=1),
    _load("halo", 3, 18, failed=1),
    _load("halo", 3, 20, failed=1, repeat=1),
    _load("far_to_near", 1, 16),
    _load("far_to_near", 2, 17, failed=1),
    _load("far_to_near", 3, 15),
    _load("tsaw", 1, 20),
    _load("tsaw", 2, 22),
    _load("tsaw", 3, 19),
]


@pytest.fixture
def rows(tmp_path):
    for n, x in enumerate(LOADS):
        (tmp_path / f"load_{n}.json").write_text(json.dumps(x), encoding="utf-8")
    # a load of a fixed number of bags is not a full load
    (tmp_path / "short.json").write_text(json.dumps(_load("halo", 9, 5, full=False)), encoding="utf-8")
    return MS.read_loads(tmp_path)


def test_load_measures_of_one_load():
    r = MS.load_measures(_load("halo", 2, 22, failed=2, skipped=1))
    assert (r["hold"], r["planner"], r["seed"], r["repeat"]) == (HOLD, "halo", 2, 0)
    assert r["i"] == 25 and r["placed"] == 22 and r["planned"] == 24 and r["p40"] == 22
    assert r["loaded"] == 22 / 25 and r["success_load"] == 22 / 24
    assert r["fails"] == Counter(headroom=2) and r["n_cycles"] == 24
    assert r["robot_s"] == 30.0 * 22 + 20.0 * 2
    assert r["throughput"] == pytest.approx(3600.0 * 22 / 700.0, abs=1e-12)
    assert r["cycles_per_placed"] == 24 / 22 and r["mass"] == 220.0
    vol = MS.section_volume(HOLD)
    assert r["vol_full"] == pytest.approx(2.2 / vol, abs=1e-12) and r["vol_end"] == pytest.approx(2.2 / vol, abs=1e-12)
    assert r["dec"] == 0.5 and r["checks_per_bag"] == 2.0


def test_stream_means_average_the_repeats(rows):
    assert len(rows) == len(LOADS)
    S = MS.stream_means(rows)
    assert len(S) == 9
    s = S[(HOLD, "halo", 3)]
    assert s["n_rep"] == 2 and s["placed"] == 19.0
    assert s["success"] == pytest.approx((18 / 19 + 20 / 21) / 2, abs=1e-12)
    assert s["placed_sum"] == 38 and s["planned_sum"] == 40 and s["i_sum"] == 40
    assert s["fails"] == Counter(headroom=2) and s["n_cycles"] == 40
    assert s["robot_s"] == (30.0 * 18 + 20.0) + (30.0 * 20 + 20.0)


def _ci(x):
    x = np.asarray(x, float)
    return x.mean(), stats.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / math.sqrt(x.size)


def test_summary_against_hand_values(rows):
    out = MS.summarize(rows)
    assert [(r["hold"], r["planner"]) for r in out] == [(HOLD, "halo"), (HOLD, "far_to_near"), (HOLD, "tsaw")]
    halo, f2n, tsaw = out
    assert halo["streams"] == 3 and halo["repeats"] == 1
    mean, half = _ci([20, 22, 19])
    assert halo["placed_mean"] == pytest.approx(mean, abs=1e-12) and halo["placed_ci"] == pytest.approx(half, rel=1e-9)
    assert halo["success_pooled"] == pytest.approx(80 / 84, abs=1e-12)
    assert halo["loaded_pooled"] == pytest.approx(80 / 85, abs=1e-12)
    assert halo["failed_headroom"] == 4 and halo["failed_other"] == 0
    assert math.isnan(halo["d_placed_mean"]) and math.isnan(halo["p_placed"]) and math.isnan(halo["p_placed_holm"])
    # paired differences against HALO on the same streams
    d = [16 - 20, 17 - 22, 15 - 19]
    mean, half = _ci(d)
    assert f2n["d_placed_mean"] == pytest.approx(mean, abs=1e-12)
    assert f2n["d_placed_ci"] == pytest.approx(half, rel=1e-9)
    t = np.mean(d) / (np.std(d, ddof=1) / math.sqrt(3))
    p = 2 * stats.t.sf(abs(t), 2)
    assert f2n["p_placed"] == pytest.approx(p, rel=1e-9)
    # equal capacity on every stream: the t-test is undefined and p is 1
    assert tsaw["d_placed_mean"] == 0.0 and tsaw["p_placed"] == 1.0
    # Holm over the two planners compared with HALO
    assert f2n["p_placed_holm"] == pytest.approx(min(1.0, 2 * p), rel=1e-9)
    assert tsaw["p_placed_holm"] == 1.0


def test_holm_step_down():
    adj = MS.holm([0.01, 0.04, math.nan, 0.03])
    assert adj[0] == pytest.approx(0.03) and adj[1] == pytest.approx(0.06) and adj[3] == pytest.approx(0.06)
    assert math.isnan(adj[2])
    assert MS.holm([0.5, 0.9]) == [1.0, 1.0]
    assert MS.holm([]) == []
