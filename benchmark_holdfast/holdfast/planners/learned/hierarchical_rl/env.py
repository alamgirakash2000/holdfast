"""Manager and worker observations of the hierarchical method of Wang et al.
("Robotic Bin Packing via Hierarchical Reinforcement Learning", IEEE T-ASE
vol. 23, 2026, pp. 8634-8646). No code was released, so the method is
reimplemented from the paper.

Paper (Section III): a PCT-style state. Internal nodes B_t (packed boxes,
b_i = (x, y, z, x + l, y + w, z + h), padded to |B| = 50), box nodes N_t
(the K = 10 boxes of the buffer, n_j = (l, w, h) with l <= w <= h) and leaf
nodes L_t (the EMS candidate poses of the chosen box, l_k = (x, y, z,
x + l^x, y + w^y, z + h^z), padded to |L| = 100). The manager picks a box
from N_t, the worker picks a leaf of that box. Reward 10 x box volume over
container volume, 0 for a box that cannot be packed.

On the hold (forced by the HoldFast protocol, the same for every learned reference planner):

- K + 1 = 3 visible bags (the buffer of the protocol), not 10.
- B_t also holds the fixed structure nodes of the curved section (side wall
  runs, end wall, ceiling) of the PCT adapter, and |B| = 140, since a 737
  load holds up to about 80 bags.
- The leaves are the robot-feasible slots at EMS corners of the PCT adapter
  (HoldPCT.leaves of holdfast.planners.learned.pct.env): SectionMap candidates in all 6
  orientations, the EMS corner rule, robot_check. At most 100.
- The exact arm check refuses a leaf: it is masked and the worker chooses
  again (12 checks per bag). A bag whose leaves all fail is rejected.
- Lengths are scaled by NORM (0.5 per meter).

Flat observations (float32):
  manager: B (NB x 6), B mask (NB), N (NN x 3), N mask (NN)
  worker:  B (NB x 6), B mask (NB), L (NL x 6), L mask (NL), n_t (3)
"""

from __future__ import annotations

import numpy as np

from holdfast.planners.learned.pct.env import NORM, HoldPCT

NB, NN, NL = 140, 3, 100
M_LEN = NB * 6 + NB + NN * 3 + NN
W_LEN = NB * 6 + NB + NL * 6 + NL + 3


def split_m(o):
    """Split flat manager observations (..., M_LEN) into (B, B mask, N, N mask)."""
    b = o[..., : NB * 6].reshape(*o.shape[:-1], NB, 6)
    bm = o[..., NB * 6 : NB * 7]
    n = o[..., NB * 7 : NB * 7 + NN * 3].reshape(*o.shape[:-1], NN, 3)
    nm = o[..., NB * 7 + NN * 3 :]
    return b, bm, n, nm


def split_w(o):
    """Split flat worker observations (..., W_LEN) into (B, B mask, L, L mask, n_t)."""
    b = o[..., : NB * 6].reshape(*o.shape[:-1], NB, 6)
    bm = o[..., NB * 6 : NB * 7]
    s = NB * 7
    lv = o[..., s : s + NL * 6].reshape(*o.shape[:-1], NL, 6)
    lm = o[..., s + NL * 6 : s + NL * 7]
    nt = o[..., s + NL * 7 :]
    return b, bm, lv, lm, nt


class HoldHierarchicalRL(HoldPCT):
    """HoldPCT with the manager and worker observations of the hierarchical method."""

    def __init__(self, hold, table=None, arm_budget=12):
        """table: the reach table (built when None). arm_budget: exact arm checks per bag."""
        super().__init__(hold, table=table, leaves=NL, arm_budget=arm_budget)

    def _B(self, sm=None):
        sm = self.sm if sm is None else sm
        B = np.zeros((NB, 6), np.float32)
        m = np.zeros(NB, np.float32)
        ns = len(self.struct)
        B[:ns] = self.struct[:, :6]
        m[:ns] = 1.0
        for i, p in enumerate(sm.placed[-(NB - ns) :]):
            (cx, cy, cz), (sx, sy, sz) = p["center"], p["size"]
            y = cy - sm.y0
            B[ns + i] = np.array([cx - sx / 2, y - sy / 2, cz - sz / 2, cx + sx / 2, y + sy / 2, cz + sz / 2]) * NORM
            m[ns + i] = 1.0
        return B, m

    def m_obs(self, bags, ok, sm=None):
        """Flat manager observation (M_LEN,). bags: the visible bags (at most NN), ok: which of them may be chosen."""
        B, bm = self._B(sm)
        N = np.zeros((NN, 3), np.float32)
        nm = np.zeros(NN, np.float32)
        for j, b in enumerate(bags[:NN]):
            N[j] = np.array(sorted(b.dims)) * NORM
            nm[j] = float(bool(ok[j]))
        return np.concatenate([B.ravel(), bm, N.ravel(), nm]).astype(np.float32)

    def w_obs(self, bag, leaves, valid=None, sm=None):
        """Flat worker observation (W_LEN,) of bag and its leaves.

        valid: optional boolean mask, leaves where it is False are left out
        (masked after a failed exact check). sm: the map (the live map by
        default)."""
        sm = self.sm if sm is None else sm
        B, bm = self._B(sm)
        L = np.zeros((NL, 6), np.float32)
        lm = np.zeros(NL, np.float32)
        for i, lf in enumerate(leaves[:NL]):
            if valid is not None and not valid[i]:
                continue
            L[i] = np.array(self.leaf_box(lf, sm)) * NORM
            lm[i] = 1.0
        nt = np.array(sorted(bag.dims), np.float32) * NORM
        return np.concatenate([B.ravel(), bm, L.ravel(), lm, nt]).astype(np.float32)
