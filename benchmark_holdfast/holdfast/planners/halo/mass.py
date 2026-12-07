"""Mass-aware placement of HALO: the grip limits of the payload chart.

The simulated UR30-class arm carries the 4.5 kg baggage gripper. The payload
chart sets two limits:
- a top grip hangs the bag under the flange, so the expanded curve allows
  35 kg in total and about 30.5 kg of bag,
- a side grip holds the bag out from the flange, so the full curve at the
  CoG offset allows only 11 to 18 kg of bag, less for deeper bags.

So heavy bags need top grips, and a top grip needs free space over the bag
top for the wrist. Those slots are low in the hold. Light bags can take side
grips, which work under the ceiling. The score term of HALO sends light bags
high and heavy bags low, so the low top grip space stays free for the heavy
bags.

The limits come from the reach table rules
(holdfast.robot.reach.payload_rules_table), so they follow the active gripper.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from holdfast.planners import heightmap as P
from holdfast.robot import payload as PL
from holdfast.robot import reach as R

_MASS_GRID = np.round(np.arange(0.0, 40.0 + 1e-9, 0.1), 3)


@lru_cache(maxsize=4096)
def side_limit(lever: float, plate_h: float) -> float:
    """Heaviest bag [kg] a side grip may hold at this lever (plate to bag
    center along the plate normal), by the payload chart and the grip rule of
    the reach table."""
    ok = R.payload_rules_table(0, 1.0, 0.0, _MASS_GRID, float(lever), plate_h=float(plate_h))
    return float(_MASS_GRID[ok].max()) if ok.any() else 0.0


# the cached limits depend on the gripper, so they are cleared when the gripper changes
PL._ON_GRIPPER.append(side_limit.cache_clear)


def bag_side_limit(bag):
    """Heaviest bag [kg] that a side grip may hold, over all orientations of this bag.

    A side grip holds the door-facing face, so the lever is half the depth of
    the bag along x, and the shortest side gives the best lever."""
    best = 0.0
    for o, _ in P.orientations(bag.dims):
        best = max(best, side_limit(round(o[0] / 2.0, 3), round(PL.plate_h_side(o), 3)))
    return best


def needs_top(bag, margin=0.0):
    """True when no side grip may hold this bag (within margin kg), so it must go in a top grip."""
    return bag.mass > bag_side_limit(bag) - margin
