"""Robot capability option of the pick-floor experiment.

pick_floor_scale (default 1.0) scales the free floor the executor needs in
front of the robot base to pick a bag from the belt end (the "no free floor
to pick the bag" rule, holdfast.sim.executor.pick_base_x). The planners have
no such rule, so only the executor changes. holdfast.runner.RunOptions sets
the scale for each job.
"""

from __future__ import annotations

import math

_PICK_FLOOR = [1.0]


def pick_floor_scale() -> float:
    """Scale of the free pick floor the executor needs in front of the base (1.0 as built)."""
    return _PICK_FLOOR[0]


def set_pick_floor_scale(value: float) -> None:
    """Set the scale for the jobs that follow in this process.

    value must be positive and finite, otherwise ValueError is raised.
    """
    v = float(value)
    if not (v > 0.0 and math.isfinite(v)):
        raise ValueError(f"the pick floor scale must be positive and finite, got {value!r}")
    _PICK_FLOOR[0] = v
