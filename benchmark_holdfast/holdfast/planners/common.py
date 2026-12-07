"""Parts shared by the reference planners: the hold name check, the buffer
protocol of the visible bags, map cloning and candidate helpers."""

from __future__ import annotations

import copy
from collections import deque

from holdfast.planners import heightmap as P


def check_hold(hold) -> str:
    """Return the name of a registered hold, given a name or a HoldSpec. Raises KeyError for an unknown hold."""
    name = hold if isinstance(hold, str) else getattr(hold, "name", str(hold))
    if name not in P.HOLDS:
        raise KeyError(f"unknown hold {name!r}, known holds: {', '.join(P.HOLDS)}")
    return name


def clone_map(sm: P.SectionMap) -> P.SectionMap:
    """Return a cheap copy of a section map for look-ahead (heightmap and records copied, no arm checker)."""
    s = copy.copy(sm)
    s.H = sm.H.copy()
    s.placed = list(sm.placed)
    s.arm = None
    s._strip = None
    s._levels = None
    s._bagH = None
    return s


def filter_cand(c, keep):
    """Return a copy of one candidate dict with only the entries where the boolean mask keep is True."""
    out = dict(c)
    for key in ("I", "J", "zb", "wsum", "supp", "front"):
        out[key] = c[key][keep]
    return out


def bottom_center(c, k, res, y0):
    """Bag bottom center (x, y, z) in meters of entry k of candidate dict c.

    The bag is seated at the far edge of its window, as heightmap.choose
    passes it to the arm check. res is the cell size and y0 the y of the
    first column."""
    dx = c["o"][0]
    return ((c["I"][k] + c["a"]) * res - dx / 2.0, y0 + (c["J"][k] + c["b"] / 2.0) * res, float(c["zb"][k]))


def arm_clear(sm, c, k, options, carry, mass, vacuum=None):
    """The exact arm check of heightmap.choose for one candidate.

    Returns the first grip and stand option (face index, bx, by) that passes
    ArmChecker.clear, or None. Respects the checker budget. carry is the bag
    bottom height during the carry and mass the bag mass in kg. vacuum is the
    vacuum share of the bag for the grip rule (heightmap.plan_vacuum)."""
    if sm.arm is None:
        return options[0] if options else None
    bottom = bottom_center(c, k, sm.res, sm.y0)
    for f, bx, by in options:
        if sm.arm.n_checks >= sm.arm.max_checks:
            return None
        if sm.arm.clear(sm, f, bx, by, c["o"], bottom, mass, carry_bottom=max(carry, bottom[2] + 0.025), vacuum=vacuum):
            return (f, bx, by)
    return None


# ---------------------------------------------------------------------- buffer
class BufferStream:
    """The look-ahead buffer protocol that every planner of the benchmark uses.

    The robot sees K + 1 bags, a bag with no feasible slot is rejected at
    once, and a bag that has waited for 2 (K + 1) placements must go next if
    it can."""

    STOP_AFTER = None  # set by a full-hold run, see __init__
    last = None  # the last stream made (a full-hold run reads its counts)

    def __init__(self, bags, K: int):
        """Start a stream of bags (BagSpec list in arrival order) with K extra visible bags."""
        self.queue = deque(bags)
        self.K = int(K)
        self.buf, self.waits = [], []
        self.max_wait = 2 * (self.K + 1)
        self.rejected = []
        # full-hold runs of holdfast.runner: the hold counts as full after
        # STOP_AFTER bags in a row got no slot. None (the default) never stops.
        self.miss, self.n_in, self.stopped = 0, 0, False
        BufferStream.last = self

    def refill(self):
        """Fill the buffer up to K + 1 bags from the stream and return it."""
        while len(self.buf) < self.K + 1 and self.queue:
            self.buf.append(self.queue.popleft())
            self.waits.append(0)
            self.n_in += 1
        return self.buf

    def __bool__(self):
        if self.STOP_AFTER is not None and self.miss >= self.STOP_AFTER:
            self.stopped = True
            return False
        return bool(self.queue or self.buf)

    def forced(self):
        """Index of the oldest bag that must go next, or None."""
        for bi, w in enumerate(self.waits):
            if w >= self.max_wait:
                return bi
        return None

    def reject(self, bis):
        """Reject the buffer bags at indices bis and record their ids."""
        for bi in sorted(set(bis), reverse=True):
            self.rejected.append(int(self.buf[bi].uid))
            del self.buf[bi]
            del self.waits[bi]
            self.miss += 1

    def placed(self, bi):
        """Take the placed bag at buffer index bi out of the buffer, and count one more wait for every other bag."""
        del self.buf[bi]
        del self.waits[bi]
        self.miss = 0
        self.waits = [w + 1 for w in self.waits]
