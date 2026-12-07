"""PCT in the benchmark runner: the same planned and executed loads as every
other planner.

PCT packs with its own loop (policy.pack_pct). The runner wraps the one call
that really places a bag, HoldPCT.try_leaf, as TSAWRunner wraps the commit of
TSAW: after every placement the access tracker is updated and, in an
executed load, the executor moves the bag. When the bag does not end in
place, the placement is taken out of the map again, so the slot is
forgotten. After that the executed load puts the settled poses of the bags
into the map (on_settled).

The settings hold K (extra visible bags) and model (the checkpoint path,
relative to benchmark_holdfast/ or absolute).
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path

_MODELS: dict = {}


def model_path(path) -> Path:
    """A checkpoint path of a planner config: absolute, or relative to benchmark_holdfast/."""
    from holdfast.paths import asset_path

    return asset_path(path)


def load_pct(path):
    """The PCT policy at path, loaded once per process on the CPU."""
    from holdfast.planners.learned.pct.policy import load_model

    p = model_path(path)
    key = str(p.resolve())
    if key not in _MODELS:
        _MODELS[key] = load_model(p)
    return _MODELS[key]


class PCTRunner:
    """PCT with the callbacks of the runner (pack(bags, tracker, on_place, on_settled))."""

    def __init__(self, hold, cfg, table, seed):
        """cfg: the planner settings (K and model, the checkpoint path). table: the reach table.
        seed: seed of the leaf shuffle. Raises ValueError when cfg has no checkpoint path."""
        from holdfast.planners.learned.pct.env import HoldPCT

        if not cfg.get("model"):
            raise ValueError("PCT needs a checkpoint path in its config (model)")
        self.hold, self.table, self.seed = hold, table, int(seed)
        self.K = int(cfg.get("K", 2))
        self.model = load_pct(cfg["model"])
        mc = getattr(self.model, "config", {}) or {}
        self.env = HoldPCT(hold, table=table, **{k: mc[k] for k in ("internal", "leaves") if k in mc})
        self.dec_times = []

    def pack(self, bags, tracker=None, on_place=None, settle_bags=None, on_settled=None):
        """Pack one stream with PCT and the callbacks of the runner. Returns (section map, rejected uids, info).

        settle_bags is accepted for the common interface and not used."""
        from holdfast.planners.learned.pct.policy import pack_pct

        with wrap_try_leaf(self, self.env, tracker, on_place, on_settled):
            return pack_pct(self.hold, bags, self.model, table=self.table, K=self.K, seed=self.seed, env=self.env)


@contextmanager
def wrap_try_leaf(runner, env, tracker, on_place, on_settled):
    """Wrap env.try_leaf, the one call that really places a bag: the decision
    time, the executor (on_place, the placement is taken out of the map again
    when the bag did not end in place), the settle update and the tracker."""
    orig = env.try_leaf
    last = [time.time()]

    def try_leaf(bag, lf):
        sm = env.sm
        H0, n0 = sm.H.copy(), len(sm.placed)
        rec = orig(bag, lf)
        if rec is not None and len(sm.placed) > n0:
            # decision time without the executor, as in Oracle.pack of the placement search
            runner.dec_times.append(time.time() - last[0])
            if on_place is not None and not on_place(runner, sm.placed[-1]):
                sm.H[:] = H0
                sm.placed.pop()
                sm._strip = sm._levels = sm._bagH = None
            if on_settled is not None:
                on_settled(sm)
            if tracker is not None:
                tracker.update(sm.H)
            last[0] = time.time()
        return rec

    env.try_leaf = try_leaf
    try:
        yield
    finally:
        env.try_leaf = orig
