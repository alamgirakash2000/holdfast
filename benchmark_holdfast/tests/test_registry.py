"""Planner registry: the configs of the twelve planners of the paper, building each planner, and new planner kinds."""

from __future__ import annotations

import hashlib
import json

import pytest

from holdfast import paths, runner
from holdfast.planners import registry as REG
from holdfast.planners.base import CandidatePlanner
from holdfast.planners.halo.planner import Halo, HaloConfig

HOLD = "a320_aft"
KINDS = {
    "halo": "halo",
    "far_to_near": "halo",
    "deepest_bottom_left": "halo",
    "extreme_points": "halo",
    "ems_best_fit": "halo",
    "heightmap_min": "halo",
    "ramp_agent_rules": "halo",
    "tsaw": "tsaw",
    "pct": "pct",
    "gopt": "gopt",
    "hierarchical_rl": "hierarchical_rl",
    "offline_order_search": "offline",
}
HEURISTICS = {
    "far_to_near": "FAR2NEAR",
    "deepest_bottom_left": "DBL",
    "extreme_points": "EP",
    "ems_best_fit": "EMS",
    "heightmap_min": "HM",
    "ramp_agent_rules": "RAMP",
}
LEARNED = ("pct", "gopt", "hierarchical_rl")


class DeepestLowest(CandidatePlanner):
    """Deepest slot first, then the lowest, then the earliest visible bag."""

    def order(self, sm, buffer, candidates):
        pairs = [(bi, ci) for bi, cs in enumerate(candidates) for ci in range(len(cs))]
        return sorted(pairs, key=lambda p: (-candidates[p[0]][p[1]].box[3], candidates[p[0]][p[1]].box[2], p[0]))


def test_every_reference_planner_has_a_config():
    assert set(REG.REFERENCE_PLANNERS) == set(KINDS)
    assert sorted(p.stem for p in paths.PLANNER_CONFIGS.glob("*.toml")) == sorted(KINDS)
    for name, kind in KINDS.items():
        d = REG.load_config(name)
        assert d["name"] == name and d["kind"] == kind and d["label"]
        n, k, settings = REG.spec(name)
        assert (n, k) == (name, kind) and isinstance(settings, dict) and settings == d["settings"]


def test_heuristic_planners_are_halo_with_its_parts_off():
    _, _, halo = REG.spec("halo")
    cfg = HaloConfig(**halo)
    assert cfg.K == 2 and cfg.L1 and cfg.settle and cfg.lean == "floor" and cfg.lam_la == 0.1
    assert cfg.mass_grip and cfg.lam_hi == 2.0 and cfg.spread == 4 and cfg.pick_cache and cfg.budget_top == 96
    assert cfg.lean_check and cfg.lean_rule and cfg.heuristic == "FAR2NEAR"
    for name, heur in HEURISTICS.items():
        c = HaloConfig(**REG.spec(name)[2])
        assert c.heuristic == heur and c.name == name and not c.L1 and not c.settle and c.lean == "off"
        assert c.lam_la == 0 and not c.mass_grip and c.lam_hi == 0 and c.spread == 0
        # the check budget of HALO and the lift cache
        assert c.budget == halo["budget_l1"] == 48 and c.budget_top == halo["budget_top"] == 96 and c.pick_cache
    f2n = HaloConfig(**REG.spec("far_to_near")[2])
    assert f2n.K == 0 and not f2n.headroom


@pytest.mark.parametrize("name", list(KINDS))
def test_each_planner_builds_for_a320(name, reach, checkpoint):
    table = reach(HOLD)
    _, kind, settings = REG.spec(name)
    if name in LEARNED:
        ck = checkpoint(name)
        assert paths.asset_path(settings["model"]).resolve() == ck.resolve()
        assert hashlib.sha256(ck.read_bytes()).hexdigest() == settings["model_sha256"]
    if kind == "offline":
        settings = dict(settings, plan=[])  # the plan of a stream comes from the order search
    p = REG.build(kind, settings, HOLD, table, 100)
    assert callable(p.pack)
    if kind == "halo":
        assert isinstance(p, Halo) and p.mcfg == HaloConfig(**settings)
    if name == "pct":
        assert p.model.n_leaf > 0 and not p.model.training
    if name == "gopt":
        assert not p.model.training
    if name == "hierarchical_rl":
        assert all(not m.training for m in p.models)


def test_unknown_names_raise(tmp_path):
    with pytest.raises(KeyError):
        REG.load_config("no_such_planner")
    with pytest.raises(KeyError):
        REG.spec("no_such_planner")
    with pytest.raises(KeyError):
        REG.build("no_such_kind", {}, HOLD, None, 0)
    with pytest.raises(KeyError):
        runner.make_jobs(tmp_path, [HOLD], [100], ["no_such_planner"])


def test_registered_kind_builds(reach):
    table = reach(HOLD)
    REG.register("test_deepest_lowest", DeepestLowest)
    try:
        p = REG.build("test_deepest_lowest", dict(K=1), HOLD, table, 100)
    finally:
        REG._BUILDERS.pop("test_deepest_lowest", None)
    assert isinstance(p, DeepestLowest) and p.K == 1 and p.seed == 100
    with pytest.raises(KeyError):
        REG.build("test_deepest_lowest", dict(K=1), HOLD, table, 100)


def test_module_class_kind_runs_a_planned_load(tmp_path, reach):
    """A planner given as "module:Class" runs a planned load through the runner."""
    table = reach(HOLD)
    kind = f"{DeepestLowest.__module__}:DeepestLowest"
    p = REG.build(kind, dict(K=2), HOLD, table, 0)
    assert isinstance(p, DeepestLowest) and p.K == 2
    (job,) = runner.make_jobs(tmp_path, [HOLD], [100], [("deepest_lowest", kind, dict(K=2))], mode="plan", n_bags=3)
    res = runner.run_job(job)
    assert not res.startswith("error"), res
    d = json.loads(runner.job_file(job).read_text(encoding="utf-8"))
    assert d["kind"] == kind and d["row"]["planner"] == "deepest_lowest"
    assert d["row"]["n_placed"] + d["row"]["n_rejected"] == 3 and d["row"]["n_placed"] >= 1
