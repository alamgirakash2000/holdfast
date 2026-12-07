"""Reach tables: the stored table agrees with a direct inverse kinematics check of the same pose."""

from __future__ import annotations

import numpy as np

from holdfast.hold.specs import HOLDS
from holdfast.robot import reach as R

HOLD = "b737_aft"


def _random_query(rng, table, hold):
    """A random pose inside the part of the table domain where a bag can be."""
    while True:
        face = R.FACES[int(rng.integers(2))]
        by = float(rng.uniform(table.by.min(), table.by.max()))
        dx = float(rng.uniform(table.dx[0], table.dx[-1]))
        dy = float(rng.uniform(table.y[0], table.y[-1]))
        z = float(rng.uniform(table.z[0], table.z[-1]))
        if not R._cell_inside(hold, face, by, dy, z):
            continue
        if np.sqrt(dx * dx + dy * dy + (z - R.SHOULDER_Z) ** 2) > R.MAX_TCP_DIST:
            continue
        mass = float(table.mass_bounds[int(rng.integers(len(table.mass_bounds)))])
        # the CoM margin is inside the table, so the lever is a class bound as it is
        lever = float(table.lever_bounds[int(rng.integers(len(table.lever_bounds)))])
        return face, by, dx, dy, z, mass, lever


def test_reach_table_agrees_with_direct_ik(reach):
    table = reach(HOLD)
    world = R.ReachWorld(HOLD)
    rng = np.random.default_rng(7)
    agree, n_true = 0, 0
    for _ in range(50):
        face, by, dx, dy, z, mass, lever = _random_query(rng, table, HOLDS[HOLD])
        t = bool(table.ok(face, by, dx, dy, z, mass, lever))
        d, _, _ = R.direct_check(world, table, face, by, dx, dy, z, mass, lever)
        agree += int(t == d)
        n_true += int(t or d)
    assert n_true >= 5, "the samples should include reachable poses"
    assert agree >= 48, f"table and direct IK agree on {agree} of 50 samples"
