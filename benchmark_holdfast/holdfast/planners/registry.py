"""Registry of planners: HALO, the eleven reference planners of the paper, and new planners.

Every planner of the paper has one configuration file in
benchmark_holdfast/configs/planners/<name>.toml with its kind (the planner
class) and every setting the paper used. A planner kind is built by a builder
function builder(hold, settings, table, seed) that returns a planner object
(see holdfast.planners.base for the interface).

A new planner can be used in two ways:
- as a kind "package.module:ClassName": the class is imported in each worker
  process and built as ClassName(hold, settings, table, seed), or
- registered with register(kind, builder) in a module that the worker
  processes import as well.
"""

from __future__ import annotations

import importlib
import tomllib

from holdfast import paths

# public name of each planner of the paper and its frozen record name (its name in the stored paper results)
REFERENCE_PLANNERS = {
    "halo": "M1",
    "far_to_near": "F2N_EQ",
    "deepest_bottom_left": "DBL_EQ",
    "extreme_points": "EP_EQ",
    "ems_best_fit": "EMS_EQ",
    "heightmap_min": "HM_EQ",
    "ramp_agent_rules": "RAMP_EQ",
    "tsaw": "TSAW",
    "pct": "PCT",
    "gopt": "GOPT",
    "hierarchical_rl": "WANG",
    "offline_order_search": "OFFLINE",
}

_BUILDERS = {}


def register(kind: str, builder) -> None:
    """Register a planner kind: builder(hold, settings, table, seed) returns a planner object."""
    _BUILDERS[kind] = builder


def load_config(name: str) -> dict:
    """Read the configuration file of a planner of the paper.

    Returns a dict with name, label, kind and settings. Raises KeyError when
    no configuration file of that name exists."""
    p = paths.PLANNER_CONFIGS / f"{name}.toml"
    if not p.exists():
        known = ", ".join(sorted(x.stem for x in paths.PLANNER_CONFIGS.glob("*.toml")))
        raise KeyError(f"no planner config {p.name}, known planners: {known}")
    with open(p, "rb") as f:
        d = tomllib.load(f)
    d.setdefault("name", name)
    d.setdefault("settings", {})
    return d


def spec(name: str) -> tuple[str, str, dict]:
    """Return (name, kind, settings) of a planner of the paper, the form a job of holdfast.runner takes."""
    d = load_config(name)
    return d["name"], d["kind"], d["settings"]


def build(kind: str, settings: dict, hold: str, table, seed: int):
    """Build a planner object of one kind for one load.

    kind is a registered kind or "package.module:ClassName". settings is the
    [settings] table of the planner config, hold the hold name, table the
    reach table of the hold and seed the random seed of the load."""
    if kind not in _BUILDERS and ":" in kind:
        mod, cls = kind.split(":", 1)
        return getattr(importlib.import_module(mod), cls)(hold, settings, table, seed)
    if kind not in _BUILDERS:
        raise KeyError(f"unknown planner kind {kind!r}, known kinds: {', '.join(sorted(_BUILDERS))}")
    return _BUILDERS[kind](hold, settings, table, seed)


# ---------------------------------------------------------------------- builders of the planners of the paper
def _halo(hold, settings, table, seed):
    from holdfast.planners.halo.planner import Halo, HaloConfig

    return Halo(hold, HaloConfig(**settings), table=table)


def _tsaw(hold, settings, table, seed):
    from holdfast.planners.tsaw.runner import TSAWRunner

    return TSAWRunner(hold, settings, table, seed)


def _pct(hold, settings, table, seed):
    from holdfast.planners.learned.pct.runner import PCTRunner

    return PCTRunner(hold, settings, table, seed)


def _gopt(hold, settings, table, seed):
    from holdfast.planners.learned.gopt.policy import GOPTRunner

    return GOPTRunner(hold, settings, table, seed)


def _hierarchical_rl(hold, settings, table, seed):
    from holdfast.planners.learned.hierarchical_rl.policy import HierarchicalRLRunner

    return HierarchicalRLRunner(hold, settings, table, seed)


def _offline(hold, settings, table, seed):
    # settings hold the plan of the whole stream (holdfast.runner.offline_plan) and HALO's settings
    from holdfast.planners.offline.search import Replay

    return Replay(hold, settings, table)


register("halo", _halo)
register("tsaw", _tsaw)
register("pct", _pct)
register("gopt", _gopt)
register("hierarchical_rl", _hierarchical_rl)
register("offline", _offline)
