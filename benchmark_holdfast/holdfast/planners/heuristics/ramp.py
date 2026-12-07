"""Ramp-agent rules, a heuristic reference planner (HaloConfig.heuristic = "RAMP").

No public airline or ground-handling document gives a slot rule for loose
bags in a bulk hold, so these rules are stated as common practice of ramp
agents, not taken from a source:

1. Among the visible bags, heavy and large rigid bags go first, then the
   other rigid bags, and soft bags (duffels, backpacks, golf bags, child
   seats) last (bag_priority).
2. Rigid bags build full-height walls from the end wall: the hold is cut
   into slices 12 cells (0.6 m) deep from the end wall, and a slice is filled
   bottom up before the next one (heightmap.scores "WALL").
3. Soft bags fill the gaps: the slot that leaves the least height over the
   bag (best fit, heightmap.scores "EMS").
"""

from __future__ import annotations

from holdfast.planners import heightmap as P

SOFT = ("duffel", "backpack", "golf", "child_seat")  # bag kinds the rules treat as soft
HEAVY_KG = 20.0  # a rigid bag of this mass or more goes first (kg)
LARGE_M3 = 0.09  # a rigid bag of this volume or more goes first (m^3)


def is_soft(bag) -> bool:
    """True for a bag kind the rules treat as soft (SOFT)."""
    return bag.kind in SOFT


def bag_priority(bag) -> float:
    """Score bonus (depth cells) that orders the visible bags: heavy or large
    rigid bags first, soft bags last. Large enough to dominate the slot score."""
    if is_soft(bag):
        return 0.0
    if bag.mass >= HEAVY_KG or bag.volume >= LARGE_M3:
        return 2.0e6
    return 1.0e6


def ramp_scores(c, sm, bag):
    """Slot scores of candidate dict c for bag on map sm, lower wins: best fit for a soft bag, wall building else."""
    return P.scores("EMS" if is_soft(bag) else "WALL", c, sm)
