"""TSAW in the benchmark runner (planner kind "tsaw")."""

from __future__ import annotations


class TSAWRunner:
    """TSAW with the callbacks of the runner: after every placement the
    tracker is updated and, in executed loads, the bag is moved by the robot
    and the slot is forgotten when the bag did not end in place."""

    def __init__(self, hold, cfg, table, seed):
        """cfg: the planner settings (K, extra visible bags, default 2). table: reach table. seed: random seed."""
        from holdfast.planners.tsaw.tsaw import TSAW, TSAWConfig

        self.p = TSAW(hold, TSAWConfig(K=int(cfg.get("K", 2))), table=table, rng_seed=seed)
        self.dec_times = []

    def pack(self, bags, tracker=None, on_place=None, on_settled=None):
        """Pack one stream with TSAW and the callbacks of the runner. Returns (section map, rejected uids, info)."""
        # TSAW clones its map in the search, so the wrapper is put on commit
        # (the one real placement of a decision) and not on the map
        sm = self.p.sm
        orig = self.p.commit

        def commit(nodes, buf):
            H0, n0 = sm.H.copy(), len(sm.placed)
            bi = orig(nodes, buf)
            if bi is not None and len(sm.placed) > n0:
                if on_place is not None and not on_place(self, sm.placed[-1]):
                    sm.H[:] = H0
                    sm.placed.pop()
                    sm._strip = sm._levels = sm._bagH = None
                if on_settled is not None:
                    on_settled(sm)
                if tracker is not None:
                    tracker.update(sm.H)
            return bi

        self.p.commit = commit
        return self.p.pack(bags)
