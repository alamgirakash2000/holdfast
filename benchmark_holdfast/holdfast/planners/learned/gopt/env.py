"""GOPT observation on the HoldFast section (learned reference planner).

GOPT (Heng Xiong, Changrong Guo, Jian Peng, Kai Ding, Wenjie Chen, Xuchong
Qiu, Long Bai and Jianfeng Xu, "GOPT: Generalizable Online 3D Bin Packing via
Transformer-Based Deep Reinforcement Learning", IEEE Robotics and Automation
Letters 9(11), 2024) has a Placement Generator that lists up to
k_placement = 80 empty maximal spaces (EMS) as rows (x1, y1, z1, x2, y2, H),
sorted by z, y, x, with a mask per item rotation, and a Packing Transformer
that scores every (rotation, placement) pair. This module is written from the
paper. The settings follow the configuration published with the paper
(github.com/Xiong5Heng/GOPT), whose code is not included here.

This port keeps that form on the leaves of the PCT adapter
(holdfast.planners.learned.pct.env): the placements are the robot-feasible
slots at EMS corners (SectionMap candidates, EMS corner rule, robot_check),
so the robot access check is the mask, as for every HoldFast reference
planner. Differences, each forced by the hold:

- GOPT turns an item about z only (2 rotations). A bag here may lie in any of
  its 6 orientations, so there are 6 item tokens. A leaf is the slot of one
  orientation, so its mask is 1 for that orientation only.
- A placement row is the slot box (x1, y1, z1, x2, y2) of the leaf and H the
  ceiling height C, the role of the container height in GOPT.
- Lengths are scaled by NORM (0.5 per meter, as in the PCT adapter) instead
  of 1 / container size.

The observation is one flat float32 vector:
[valid (k), orientation of each leaf (k, -1 for none), items (6 x 3),
 placements (k x 6)].
"""

from __future__ import annotations

import itertools

import numpy as np

from holdfast.planners.learned.pct.env import NORM, HoldPCT

K_PLACEMENT = 80
PERMS = list(itertools.permutations(range(3)))
N_ROT = len(PERMS)
OBS_LEN = 2 * K_PLACEMENT + N_ROT * 3 + K_PLACEMENT * 6


def split_obs(obs, k=K_PLACEMENT):
    """(valid, orient, items, placements) of a batch of flat observations (numpy or torch)."""
    valid = obs[..., :k]
    orient = obs[..., k : 2 * k]
    o = 2 * k
    items = obs[..., o : o + N_ROT * 3].reshape(*obs.shape[:-1], N_ROT, 3)
    places = obs[..., o + N_ROT * 3 :].reshape(*obs.shape[:-1], k, 6)
    return valid, orient, items, places


class HoldGOPT(HoldPCT):
    """HoldPCT with GOPT's placement list and observation."""

    def __init__(self, hold, table=None, k=K_PLACEMENT, arm_budget=12):
        """table: the reach table (built when None). k: placements per observation. arm_budget: exact checks per bag."""
        super().__init__(hold, table=table, leaves=10**6, arm_budget=arm_budget)
        self.k = int(k)

    def leaves(self, bag, rng=None, sm=None):
        """Feasible leaves sorted by z, y, x (GOPT's EMS order), the first k."""
        sm = self.sm if sm is None else sm
        lv = super().leaves(bag, None, sm=sm)
        boxes = [self.leaf_box(lf, sm) for lf in lv]
        order = sorted(
            range(len(lv)), key=lambda i: (round(boxes[i][2], 4), round(boxes[i][1], 4), round(boxes[i][0], 4))
        )
        return [lv[i] for i in order[: self.k]]

    @staticmethod
    def items(bag):
        """The six orientations of bag as item tokens (6, 3): sizes along x, y, z in meters."""
        d = np.asarray(bag.dims, float)
        return np.array([[d[p[0]], d[p[1]], d[p[2]]] for p in PERMS])

    def obs(self, bag, leaves, valid=None, sm=None):
        """Flat GOPT observation (OBS_LEN,) of bag and its leaves (see the module docstring).

        valid: optional boolean mask, leaves where it is False are left out
        (masked after a failed exact check). sm: the map (the live map by
        default)."""
        sm = self.sm if sm is None else sm
        k = self.k
        out = np.zeros(OBS_LEN, np.float32)
        it = self.items(bag)
        out[2 * k : 2 * k + N_ROT * 3] = (it * NORM).ravel()
        orient = np.full(k, -1.0, np.float32)
        vmask = np.zeros(k, np.float32)
        P = np.zeros((k, 6), np.float32)
        for i, lf in enumerate(leaves[:k]):
            if valid is not None and not valid[i]:
                continue
            o = np.asarray(lf["cand"]["o"], float)
            hit = np.flatnonzero(np.abs(it - o).max(axis=1) < 1e-6)
            if hit.size == 0:
                continue
            orient[i] = hit[0]
            vmask[i] = 1.0
            x1, y1, z1, x2, y2, _ = self.leaf_box(lf, sm)
            P[i] = np.array([x1, y1, z1, x2, y2, sm.C]) * NORM
        out[:k] = vmask
        out[k : 2 * k] = orient
        out[2 * k + N_ROT * 3 :] = P.ravel()
        return out
