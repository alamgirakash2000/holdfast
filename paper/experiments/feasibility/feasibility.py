"""Feasibility levels of candidate slots at saved states of executed loads.

    python paper/experiments/feasibility/feasibility.py RUNS [--out outputs/feasibility] [--procs N]
        [--holds a320_aft,b737_aft] [--seeds 100-109]
        [--planners halo,deepest_bottom_left] [--stages p25,p50,full]
        [--sample N] [--limit N] [--no-unchecked] [--smoke]
    python paper/experiments/feasibility/feasibility.py --summary [--out outputs/feasibility]

run.py and analyze.py of this folder call this module, see
python paper/reproduce.py feasibility --help.

At saved states of executed full loads, the analysis takes every candidate
slot of five probe bags and finds the first planner or executor rule that the
slot fails. The rules form three feasibility levels: geometry (L1), robot
capability (L2) and operation (L3). It also counts the candidates that the
real planner left unchecked because its budget of exact arm checks ran out.
There is no physics simulation.

Inputs. RUNS is a result folder of the runner (holdfast.runner) with
exec/<hold>_<planner>_s<seed>.json and replay/<hold>_<planner>_s<seed>.json of
executed full loads, saved with the run option replay=True, such as the
component analysis loads of the raw outputs (outputs/raw/components). A record
names its planner in row["planner"] and keeps the planner kind and settings.

States. For each load, P is the number of bags placed before the hold-full
point (measures.hold_full: the first of 8 arriving bags in a row that are not
placed). There are three states per load:
  p25, p50  the bag poses of the replay snapshot taken just before the next
            executed placement after round(0.25 P) and round(0.5 P)
            successful placements (only bags in the hold, x >= -0.3 m and
            z >= -1 m)
  full      the final poses of the bags in the hold with an id below the
            hold-full index
Each bag becomes the axis-aligned box of its body at that pose (bag dims of
the stream and the body quaternion), and the boxes are rasterized into the
5 cm heightmap of the section.

Probes. Five bags at the means of the test split of the bag library (mean
dims and mean mass of 20000 bags of bags.spec.make_bag(kind, "test"), seed
12345), named by the probe and the bag kind: light_hard (hard_small, the
small hard shell, 10.9 kg), medium_hard (hard_medium, 17.0 kg), heavy_hard
(hard_large, 20.8 kg), duffel (15.3 kg) and carton (16.9 kg), each with the
vacuum of its material (payload.plan_vacuum_of). Every orientation of
heightmap.orientations(dims) is used, as the candidate generator does.

Candidates. Every window (orientation, I, J) of SectionMap.candidates. The
geometric pool is SectionMap(hold, reach=table, min_support=0, min_inner=0)
.candidates(size, "top"), and the windows it drops count as "ceiling". The
exact checks have no budget.

Rules, in this order. Each candidate counts under the first rule it fails.
 L1 geometry
  1 ceiling          the bag top is over the ceiling of the curved section.
                     The wall columns are in the heightmap, so this also
                     means "inside the hold". A heightmap window puts the bag
                     on top of the highest cell, so bags cannot overlap and
                     there is no overlap rule.
  2 support          not a candidate of the default SectionMap (at least
                     70 % of the footprint within 2 cm of the bag bottom, at
                     least 35 % of it on bags or floor, curved wall rule).
 L2 robot capability
  3 door_lift        the door access and lowering rule of
                     candidates(.., "robot"): the bag slides in at its height
                     (the stack in front is no higher than its bottom + 2 cm),
                     or the stack in front + bag height + 5 cm lift clearance
                     fits under the ceiling.
  4 carry_headroom   executor.headroom_ok: carry bottom (slide: zb + 1.5 cm,
                     lift: stack in front + 5 cm, at least zb + 2.5 cm) + bag
                     height <= ceiling - 3 cm.
  Rules 5 to 10 run SectionMap.robot_check with a view of the reach table
  (RuleTable) that adds the table rules one at a time, over the base stands
  of the planner (6 bands x 7 setbacks behind the slot, at most 4 options
  kept). L2 takes the union of two stand sets: right in front of the slot
  (the floor in front counted free) and the planner's own stands (in front of
  the load face).
  5 base_pose        no stand: the base rear is on the bulkhead, or a low bag
                     (< 0.33 m) has its face less than PUSH + 2 cm ahead of
                     the base front.
  6 reach            the kinematic table (ReachTable.kin, inside the table
                     axes) at the final pose, the pose before the push, the
                     lift pose and the pick at the belt end. The strip in
                     front of the slot is not used here.
  7 arm_over_front   the strip rule of the planner: for a side grip the strip
                     in front is no higher than the bag bottom, for a top grip
                     no higher than the bag top.
  8 torque           ReachTable.ok_table at the mass class and lever class
                     (joint torque at most 90 % of the limit with the CoM box,
                     mass at most 32 kg).
  9 payload_envelope payload.envelope_ok_table (the UR30 payload chart), as
                     in reach.payload_rules_table.
 10 grip             the full ReachTable.ok, which adds the foam plate grip
                     rule at the vacuum of the bag (payload.grip_ok_table).
 11 exact_arm        heightmap.ArmChecker.clear (max_checks = 1e9) fails for
                     every option of both stand sets (IK at the final pose,
                     the end of the push and the carry pose, torque bound,
                     payload envelope, grip rule, arm clear of the bags).
 L3 operation
 12 stand_floor      no option of the planner's own stand set (base on free
                     floor in front of the load face, SectionMap.robot_check
                     unchanged) passes the table rules and the exact check.
 13 pick_floor       no such option also keeps the free floor that the
                     executor needs for the pick at the belt end
                     (pick_floor_ok: the pick options of the executor without
                     the reach table filter, executor.pick_base_x, and the
                     nearest bag face as the free floor limit).
 A candidate is feasible at L1 when it fails none of rules 1 and 2, at L2 when
 it fails none of rules 1 to 11, and at L3 when it fails none of rules 1 to 13.

Sampling. With --sample N, the exact part (rules 11 to 13) of each probe and
state checks a fixed seeded random sample of at most N of the candidates that
pass rules 1 to 10, and the counts of rules 11 to 13 and of feasible
candidates are scaled up to the pool. When the sample has no feasible
candidate, "at least one feasible" also looks through up to N more candidates
of the pool in the same seeded order. It stays a lower bound when the pool was
not used up (column any_exhaustive). The seed comes from the state name (with
the record name of a reference planner, see sample_key) and the probe name.
The paper results use no sampling.

Unchecked candidates. Separately, for the real planner at the same state: the
planner of the load is built with its settings, its map is set to the state
(the planned record of each bag from the replay, then settled.update_map with
every bag pose, as an executed load gives the planner the settled poses), and
its actions() run for the bag it placed next (the next bag of the snapshot, or
at the hold-full point the bag at the hold-full index), with its own budget
(48 exact checks, 96 for a bag that needs a top grip) and its own number of
first actions (2 with the look-ahead, else 1). A first pass with _try
replaced (no exact check, no budget, spread rule off) lists the candidates
that the planner would send to an exact check with no budget (eligible). The
real pass records the candidates that it really checked. When a pass stopped
because its budget ran out, the eligible candidates that were not checked are
"unchecked by the budget". Otherwise they were not needed, because the planner
had its action. Unchecked never means infeasible.

Outputs, in OUT (default outputs/feasibility):
  states/<hold>_<planner>_s<seed>_<stage>.json  one file per state, so a
                                                stopped run resumes
  probe_rows.csv         one row per state and probe: count per rule,
                         feasible count per level, at least one feasible
  level_table.csv, .md   shares per level, stage, hold and planner
  unchecked_rows.csv     the unchecked candidates per state
  unchecked_table.md     their means per stage, hold and planner
  timing.md              run times and exact check counts
The column "planner" holds the planner names of the result files.
--smoke runs a quick check of the setup (the first hold, planner and stream of
the lists, the stage "full" and the heavy hard-case probe). --summary only
writes the tables: from OUT/states, or, when OUT has no states folder, from
OUT/probe_rows.csv and OUT/unchecked_rows.csv.
The row files keep three decimals, so the tables of a sampled run made from
them can differ in the last digits from the tables made from the states.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import time
import zlib
from pathlib import Path

import numpy as np

HOLDS = ("a320_aft", "b737_aft")
PLANNERS = ("halo", "deepest_bottom_left")
SEEDS = "100-109"
STAGES = ("p25", "p50", "full")
STAGE_FRAC = {"p25": 0.25, "p50": 0.50}
LEVELS = ("L1", "L2", "L3")
PROBE_KINDS = (
    ("light_hard", "hard_small"),
    ("medium_hard", "hard_medium"),
    ("heavy_hard", "hard_large"),
    ("duffel", "duffel"),
    ("carton", "carton"),
)
PROBE_SEED, PROBE_N = 12345, 20000
L1_RULES = ("ceiling", "support")
L2_RULES = (
    "door_lift",
    "carry_headroom",
    "base_pose",
    "reach",
    "arm_over_front",
    "torque",
    "payload_envelope",
    "grip",
    "exact_arm",
)
L3_RULES = ("stand_floor", "pick_floor")
RULES = L1_RULES + L2_RULES + L3_RULES
LEVEL_RULES = {"L1": L1_RULES, "L2": L1_RULES + L2_RULES, "L3": RULES}
# rules 5 to 10: (name, RuleTable level, strip rule on)
TABLE_RULES = (
    ("base_pose", 0, False),
    ("reach", 1, False),
    ("arm_over_front", 1, True),
    ("torque", 2, True),
    ("payload_envelope", 3, True),
    ("grip", 4, True),
)
ID_QUAT = (1.0, 0.0, 0.0, 0.0)
GRIPPER = "baggage"
SMOKE_STAGE, SMOKE_PROBE = "full", "heavy_hard"
PROBE_COLS = (
    ["hold", "planner", "seed", "stage", "P", "n_done", "n_bags", "probe", "n_total"]
    + [f"n_{k}" for k in RULES]
    + [
        "feas_L1",
        "feas_L2",
        "feas_L3",
        "any_L1",
        "any_L2",
        "any_L3",
        "any_exhaustive",
        "n_pool_exact",
        "n_sampled",
        "sampled",
    ]
)
UNCHECKED_TYPES = dict(
    next_id=int,
    next_kind=str,
    next_mass=float,
    needs_top=bool,
    max_checks=int,
    n_first=int,
    n_cands=int,
    n_eligible=int,
    n_checked=int,
    n_exact_checks=int,
    budget_hit=bool,
    fallback=bool,
    n_actions=int,
    n_unchecked_budget=int,
    n_unchecked_not_needed=int,
    spread_skip=int,
    share_unchecked=float,
    share_unchecked_eligible=float,
    t_decision=float,
)
UNCHECKED_COLS = ["hold", "planner", "seed", "stage"] + list(UNCHECKED_TYPES)


# ------------------------------------------------------------------ helpers
def setup():
    """Settings of the analysis in this process: the baggage gripper and the
    full pick floor of the executor (the settings of the paper runs)."""
    from holdfast.robot import payload as PL
    from holdfast.sim import capability as CAP

    PL.set_gripper(GRIPPER)
    CAP.set_pick_floor_scale(1.0)


def box_of(center, size, quat=None, ref_quat=None):
    """Axis-aligned box (lo, hi) of a bag of this size at this pose."""
    from holdfast.robot.control import mat_from_quat

    c = np.asarray(center, float)
    s = np.asarray(size, float)
    if quat is None:
        half = s / 2
    else:
        Rm = mat_from_quat(np.asarray(quat, float)) @ mat_from_quat(np.asarray(ref_quat, float)).T
        half = np.abs(Rm) @ (s / 2)
    return c - half, c + half


def raster(sm, boxes):
    """Heightmap of the section with these boxes."""
    r = sm.res
    H = sm.H0.copy()
    for lo, hi in sorted(boxes, key=lambda b: b[0][2]):
        i0 = max(0, int(math.floor(lo[0] / r + 1e-6)))
        i1 = min(sm.nx, int(math.ceil(hi[0] / r - 1e-6)))
        j0 = max(0, int(math.floor((lo[1] - sm.y0) / r + 1e-6)))
        j1 = min(sm.ny, int(math.ceil((hi[1] - sm.y0) / r - 1e-6)))
        if i1 > i0 and j1 > j0:
            H[i0:i1, j0:j1] = np.maximum(H[i0:i1, j0:j1], hi[2])
    return H


def set_map(sm, H):
    """Give a SectionMap this heightmap and clear its cached tables."""
    sm.H = H.copy()
    sm._strip = sm._levels = sm._bagH = None


def pick_floor_ok(face, size, cx, bx, free_x, hold):
    """True when the base has free floor for the pick at the belt end: the
    pick options of the executor (executor._pick_options without the reach
    table filter) and the base x of the executor (executor.pick_base_x), with
    the base still on the floor of the bay."""
    from holdfast.planners import heightmap as P
    from holdfast.sim import executor as EX
    from holdfast.sim.scene import PAD_SIZE

    ex = size[0]
    tcp = P.grip_geometry(face, size)[1]
    rel_x = cx + tcp[0] - P.PUSH - bx
    front = EX.BASE.length / 2
    far = []
    for ddx in EX.PICK_DX_ORDER:
        rx = rel_x + ddx
        b = rx - tcp[0]
        if b - ex / 2 < front + 0.02:
            continue
        if face == "side":
            pad = b - ex / 2 + max(0.0, min(0.05, ex / 2 - 0.06)) + PAD_SIZE[0]
        else:
            pad = max(b, front + PAD_SIZE[0] + 0.01)
        if abs(pad - b) > PAD_SIZE[0] - 0.05:
            continue
        far.append(max(b + ex / 2, pad + PAD_SIZE[0]))
    if not far:
        return False
    far_rel = max(max(far), rel_x - tcp[0] + ex / 2) + max(EX.OUT_AND_BACK)
    xp = EX.pick_base_x(bx, free_x, far_rel)
    return xp >= -hold.bay_length + front + 0.03


def parse_seeds(text):
    """Seeds from a text such as "100-109" or "100,103-105"."""
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def rnd(x):
    """Round half up, as the stage sizes are defined."""
    return int(math.floor(x + 0.5))


# ------------------------------------------------------------------ probes
_PROBES = None


def probes():
    """(name, kind, dims, mass, material) of the five probe bags: the mean
    dims and the mean mass of PROBE_N test-split bags of each kind."""
    global _PROBES
    if _PROBES is None:
        from holdfast.bags.spec import KINDS, make_bag

        out = []
        for name, kind in PROBE_KINDS:
            rng = np.random.default_rng(PROBE_SEED)
            bs = [make_bag(rng, kind, "test") for _ in range(PROBE_N)]
            dims = tuple(float(round(v, 4)) for v in np.mean([b.dims for b in bs], axis=0))
            out.append((name, kind, dims, float(round(np.mean([b.mass for b in bs]), 3)), KINDS[kind].material))
        _PROBES = out
    return _PROBES


# ------------------------------------------------------------------ reach table with the rules one at a time
class RuleTable:
    """ReachTable.ok with the rules switched on one at a time.

    Level 0: every pose passes. 1: the kinematic table (kin) inside the table
    axes. 2: and the joint torque (ok_table at the mass class and the lever
    class, which also needs mass <= 32 kg and lever <= 0.7 m). 3: and the
    payload envelope. 4: the full ReachTable.ok (and the grip rule). Each
    level is the previous one and one more test, so the feasible sets nest."""

    def __init__(self, table, level):
        self.t = table
        self.level = level
        self.seeds = table.seeds

    def ok(self, face, by, dx, dy, z, mass, lever, plate_h=None, vacuum=None):
        from holdfast.robot import payload as PL
        from holdfast.robot import reach as R

        t = self.t
        f = np.asarray(R.FACES.index(face) if isinstance(face, str) else face)
        shape = np.broadcast(
            f, np.asarray(by), np.asarray(dx), np.asarray(dy), np.asarray(z), np.asarray(mass), np.asarray(lever)
        ).shape
        if self.level <= 0:
            return np.ones(shape, bool)
        ib = t.base_slice(by)
        ix, okx = t._idx(t.dx, dx)
        iy, oky = t._idx(t.y, dy)
        iz, okz = t._idx(t.z, z)
        val = t.kin[ib, f, ix, iy, iz] & okx & oky & okz
        if self.level >= 2:
            im, okm = t.mass_class(mass)
            il, okl = t.lever_class(lever)
            val = val & t.ok_table[ib, f, im, il, ix, iy, iz] & okm & okl
        if self.level >= 3:
            m = np.asarray(mass, float)
            lv = np.asarray(lever, float)
            reach_xy = np.hypot(np.asarray(dx, float), np.asarray(dy, float))
            side = PL.envelope_ok_table(0, m, lv, R.COM_SLACK, R.COM_LAT)
            top = PL.envelope_ok_table(1, m, lv, R.COM_SLACK, R.COM_LAT, reach_xy=reach_xy)
            val = val & np.where(f == 0, side, top)
        if self.level >= 4:
            val = val & t.ok(face, by, dx, dy, z, mass, lever, plate_h=plate_h, vacuum=vacuum)
        return np.broadcast_to(val, shape)


def robot_check_rules(sm, cand, idx, mass, vacuum, table, level, strip_on, free_floor):
    """SectionMap.robot_check with the reach table at a RuleTable level, the
    strip rule on or off, and the base stands of the planner (free_floor: in
    front of the load face) or right in front of the slot."""
    from holdfast.planners import heightmap as P

    ST, run_band = P.SectionMap._strip_tables(sm)
    if not strip_on:
        ST = [np.zeros_like(t) for t in ST]
    if not free_floor:
        run_band = np.full_like(run_band, sm.nx)
    sm._strip_tables = lambda: (ST, run_band)
    sm.reach = RuleTable(table, level)
    try:
        return P.SectionMap.robot_check(sm, cand, idx, mass, vacuum)
    finally:
        del sm._strip_tables
        sm.reach = table


# ------------------------------------------------------------------ cache per process
_CACHE = {}


def tools(hold_name):
    """Reach table and arm checker with no check budget of one hold, made once per process."""
    if hold_name not in _CACHE:
        from holdfast.planners import heightmap as P
        from holdfast.runner import reach_table

        setup()
        table = reach_table(hold_name)
        arm = P.ArmChecker(hold_name, table, max_checks=10**9)
        _CACHE[hold_name] = (table, arm)
    return _CACHE[hold_name]


# ------------------------------------------------------------------ classification
def classify_probe(sm0, sm1, table, arm, hold, free_x, probe, sample=None, rng_key="", timing=None):
    """Counts of the first failing rule over every candidate window of one
    probe in one state (sm0 and sm1 both carry the heightmap of the state)."""
    from holdfast.planners import heightmap as P
    from holdfast.robot import payload as PL
    from holdfast.sim import executor as EX
    from holdfast.sim import motion as MO

    name, kind, dims, mass, material = probe
    vac = PL.plan_vacuum_of(material)
    r = sm0.res
    counts = {k: 0.0 for k in RULES}
    n_total = 0
    # the windows of every orientation, and the ones the generator keeps
    for o, perm in P.orientations(dims):
        a = int(math.ceil(o[0] / r - 1e-9))
        b = int(math.ceil(o[1] / r - 1e-9))
        if a <= sm0.nx and b <= sm0.ny:
            n_total += (sm0.nx - a + 1) * (sm0.ny - b + 1)
    geo = sm0.candidates(dims, "top")
    n_inhold = sum(int(c["I"].size) for c in geo)
    counts["ceiling"] = float(n_total - n_inhold)
    sup_grid = {}
    for c in sm1.candidates(dims, "top"):
        g = np.zeros((sm0.nx - c["a"] + 1, sm0.ny - c["b"] + 1), bool)
        g[c["I"], c["J"]] = True
        sup_grid[tuple(c["perm"])] = g
    # candidates that pass rules 1 to 10: (orientation dict, k, carry, options on free floor, options in front)
    pool = []
    H = sm0.H
    for c in geo:
        dx, dy, dz = c["o"]
        a, b = c["a"], c["b"]
        I, J, zb = c["I"], c["J"], c["zb"]
        g = sup_grid.get(tuple(c["perm"]))
        sup = g[I, J] if g is not None else np.zeros(I.size, bool)
        counts["support"] += float((~sup).sum())
        alive = sup.copy()
        # the stack in front of the window, as candidates(.., "robot") finds it
        ymax = P.window_max(H, b, 1)
        pref = np.zeros_like(ymax)
        pref[1:] = np.maximum.accumulate(ymax[:-1], axis=0)
        front = pref[I, J]
        slide = front <= zb + sm0.tol
        door = slide | (front + dz + sm0.lift_clear <= sm0.C + 1e-9)
        counts["door_lift"] += float((alive & ~door).sum())
        alive &= door
        carry = np.where(slide, zb + 0.015, front + sm0.lift_clear)
        head = np.maximum(carry, zb + EX.CARRY_LIFT) + dz <= sm0.C - MO.CEILING_MARGIN + 1e-9
        counts["carry_headroom"] += float((alive & ~head).sum())
        alive &= head
        cc = dict(c, front=front)
        idx = np.flatnonzero(alive)
        res_on = res_off = None
        for rule, level, strip_on in TABLE_RULES:
            if idx.size == 0:
                break
            res_off = robot_check_rules(sm0, cc, idx, mass, vac, table, level, strip_on, False)
            res_on = robot_check_rules(sm0, cc, idx, mass, vac, table, level, strip_on, True)
            ok = res_off[0] | res_on[0]
            counts[rule] += float((~ok).sum())
            keep = np.flatnonzero(ok)
            idx = idx[keep]
            res_off = (res_off[0][keep], [res_off[1][t] for t in keep], res_off[2][keep])
            res_on = (res_on[0][keep], [res_on[1][t] for t in keep], res_on[2][keep])
        for t, k in enumerate(idx):
            pool.append(
                (
                    cc,
                    int(k),
                    float(res_off[2][t]),
                    res_on[1][t] if res_on[0][t] else [],
                    res_off[1][t] if res_off[0][t] else [],
                )
            )
    # exact part (rules 11 to 13)
    n_pool = len(pool)
    order = np.arange(n_pool)
    if sample and n_pool > sample:
        rng = np.random.default_rng(zlib.crc32(rng_key.encode()) + 7919 * zlib.crc32(name.encode()))
        order = rng.permutation(n_pool)
        chosen, extra = order[:sample], order[sample : sample + sample]
    else:
        chosen, extra = order, order[:0]
    t_arm, n_arm = 0.0, 0

    def exact(item):
        nonlocal t_arm, n_arm
        cc, k, carry, opts_on, opts_off = item
        dx, dy, dz = cc["o"]
        bottom = ((cc["I"][k] + cc["a"]) * r - dx / 2, sm0.y0 + (cc["J"][k] + cc["b"] / 2) * r, float(cc["zb"][k]))
        cx = bottom[0]
        cb = max(carry, bottom[2] + 0.025)  # as heightmap.choose
        seq, seen = [], set()
        on_pf = [o for o in opts_on if pick_floor_ok("top" if o[0] == 1 else "side", cc["o"], cx, o[1], free_x, hold)]
        for cat, opts in (("pf", on_pf), ("on", opts_on), ("off", opts_off)):
            for o in opts:
                key = (o[0], round(o[1], 4), round(o[2], 4))
                if key in seen:
                    continue
                seen.add(key)
                seq.append((cat, o))
        for cat, (f, bx, by) in seq:
            t0 = time.perf_counter()
            ok = arm.clear(sm0, f, bx, by, cc["o"], bottom, mass, carry_bottom=cb, vacuum=vac)
            t_arm += time.perf_counter() - t0
            n_arm += 1
            if ok:
                return {"pf": "feasible", "on": "pick_floor", "off": "stand_floor"}[cat]
        return "exact_arm"

    got = {"exact_arm": 0, "stand_floor": 0, "pick_floor": 0, "feasible": 0}
    for t in chosen:
        got[exact(pool[t])] += 1
    n_s = len(chosen)
    scale = n_pool / n_s if n_s else 0.0
    for k in ("exact_arm", "stand_floor", "pick_floor"):
        counts[k] = got[k] * scale
    feas3 = got["feasible"] * scale
    feas2 = (got["feasible"] + got["pick_floor"] + got["stand_floor"]) * scale
    any2 = got["feasible"] + got["pick_floor"] + got["stand_floor"] > 0
    any3 = got["feasible"] > 0
    n_extra = 0
    for t in extra:
        if any3:
            break
        n_extra += 1
        v = exact(pool[t])
        any2 |= v != "exact_arm"
        any3 |= v == "feasible"
    exhaustive = n_s + n_extra >= n_pool or any3
    feas1 = n_total - counts["ceiling"] - counts["support"]
    if timing is not None:
        timing["t_arm"] = timing.get("t_arm", 0.0) + t_arm
        timing["n_arm"] = timing.get("n_arm", 0) + n_arm
    return dict(
        probe=name,
        kind=kind,
        dims=list(dims),
        mass=mass,
        material=material,
        n_total=int(n_total),
        counts=counts,
        n_pool_exact=n_pool,
        n_sampled=n_s,
        n_extra=n_extra,
        sampled=bool(n_s < n_pool),
        feas=dict(L1=float(feas1), L2=float(feas2), L3=float(feas3)),
        any=dict(L1=bool(feas1 > 0), L2=bool(any2), L3=bool(any3)),
        any_exhaustive=bool(exhaustive),
        n_arm=n_arm,
        t_arm=t_arm,
    )


def classify_state(hold_name, boxes, probe_list=None, sample=None, rng_key=""):
    """Classify every probe in one state (boxes: list of (lo, hi))."""
    from holdfast.hold.specs import HOLDS as SPECS
    from holdfast.planners import heightmap as P

    hold = SPECS[hold_name]
    table, arm = tools(hold_name)
    sm0 = P.SectionMap(hold, reach=table, min_support=0.0, min_inner=0.0)
    sm1 = P.SectionMap(hold, reach=table)
    boxes = [(np.asarray(lo, float), np.asarray(hi, float)) for lo, hi in boxes]
    H = raster(sm0, boxes)
    set_map(sm0, H)
    set_map(sm1, H)
    free_x = min([float(lo[0]) for lo, hi in boxes] + [float(hold.section_length)])
    timing = {}
    out = []
    for pr in probe_list or probes():
        out.append(classify_probe(sm0, sm1, table, arm, hold, free_x, pr, sample, rng_key, timing))
    return out, dict(free_x=free_x, **timing)


# ------------------------------------------------------------------ states
def load_pair(runs, hold, planner, seed):
    """The exec and replay records of one load, or None when one is missing or
    the load does not qualify (bags already in the hold at the start, or a
    replay without final poses)."""
    ex = Path(runs) / "exec" / f"{hold}_{planner}_s{seed}.json"
    rp = Path(runs) / "replay" / f"{hold}_{planner}_s{seed}.json"
    if not ex.exists() or not rp.exists():
        return None
    e = json.loads(ex.read_text(encoding="utf-8"))
    r = json.loads(rp.read_text(encoding="utf-8"))
    name = e["row"].get("planner")
    if name != planner:
        raise ValueError(f"{ex.name} holds a load of planner {name!r}, not {planner!r}")
    if e["row"].get("n_pre", 0) or not r.get("bags") or "final_center" not in r["bags"][0]:
        return None
    return e, r


def planner_setup(e):
    """Kind and settings of the planner of a load, (None, None) when the
    record has none."""
    return e.get("kind"), e.get("config")


def in_hold(pos):
    return pos[0] >= -0.3 and pos[2] >= -1.0


def build_state(runs, hold, planner, seed, stage):
    """Bag poses {id: (center, quat)} of one state and its meta data, or None."""
    from holdfast.planners import heightmap as P
    from holdfast.sim.measures import hold_full

    pair = load_pair(runs, hold, planner, seed)
    if pair is None:
        return None
    e, r = pair
    flags = [bool(b.get("planned")) and bool(b.get("success")) for b in e["bags"]]
    i_full = hold_full(flags)
    P_full = sum(flags[:i_full])
    split = e["row"].get("split", "train")
    stream = P.stream_for(hold, seed, split=split)
    rbags, snaps = r["bags"], r.get("snapshots") or []
    if stage == "full":
        poses = {
            int(b["id"]): (b["final_center"], b["final_quat"])
            for b in rbags
            if b.get("in_hold") and int(b["id"]) < i_full and b.get("final_center") is not None
        }
        next_id = i_full if i_full < len(stream) else None
        n_target = P_full
        n_done = sum(bool(b["success"]) for b in rbags if int(b["id"]) < i_full)
        snap_i = None
    else:
        if len(snaps) != len(rbags):
            raise ValueError(f"{hold} {planner} s{seed}: {len(snaps)} snapshots for {len(rbags)} bags")
        n_target = rnd(STAGE_FRAC[stage] * P_full)
        succ, snap_i = 0, None
        for i, b in enumerate(rbags):
            if succ == n_target:
                snap_i = i
                break
            succ += bool(b["success"])
        if snap_i is None:
            return None
        s = snaps[snap_i]
        poses = {int(k): (v[:3], v[3:]) for k, v in s["bags"].items()}
        next_id = int(s["next_bag"])
        n_done = n_target
    poses = {k: v for k, v in poses.items() if in_hold(v[0])}
    plan = {int(b["id"]): b for b in rbags}
    kind, config = planner_setup(e)
    return dict(
        hold=hold,
        planner=planner,
        seed=seed,
        stage=stage,
        i_full=i_full,
        P=P_full,
        n_target=n_target,
        n_done=n_done,
        snap_index=snap_i,
        next_id=next_id,
        split=split,
        n_bags=len(poses),
        poses=poses,
        plan=plan,
        stream=stream,
        config=config,
        kind=kind,
    )


def state_boxes(st):
    """Boxes of the bags of one state."""
    return [box_of(c, st["stream"][k].dims, q, ID_QUAT) for k, (c, q) in sorted(st["poses"].items())]


# ------------------------------------------------------------------ unchecked
def set_planner_state(planner, st):
    """The planner map at the state: the planned record of every bag (from
    the replay), then every pose as settled.update_map gives it in an
    executed load (tol < 0, so every record takes its pose, and small turns
    keep the planned orientation as there), and the map built again
    (settled.rebuild)."""
    from holdfast.sim import settled as SE

    sm = planner.sm
    sm.placed = []
    poses = {}
    for k, (c, q) in st["poses"].items():
        bag = st["stream"][k]
        pb = st["plan"].get(k)
        if pb is not None:
            rec = dict(
                id=k,
                kind=bag.kind,
                mass=float(bag.mass),
                size=tuple(pb["size"]),
                center=tuple(pb["plan_center"]),
                quat=list(pb["plan_quat"]),
                face=pb.get("face"),
                lean=bool(pb.get("lean")),
            )
        else:
            rec = dict(id=k, kind=bag.kind, mass=float(bag.mass), size=tuple(bag.dims), center=tuple(c), quat=list(q))
        sm.placed.append(rec)
        poses[k] = (np.asarray(c, float), np.asarray(q, float), bag.dims)
    SE.update_map(sm, poses, tol=-1.0)
    SE.rebuild(sm)
    if hasattr(sm, "n_lean"):
        sm.n_lean = sum(bool(p.get("lean")) for p in sm.placed)


def unchecked(st):
    """Unchecked candidates of the real planner decision for the next bag, or
    None when the state has no next bag or the planner is not a placement
    search with exact checks."""
    from holdfast.planners import registry as REG
    from holdfast.planners.core import search as S
    from holdfast.planners.halo import mass as MS

    if st["next_id"] is None or st["config"] is None:
        return None
    table, _ = tools(st["hold"])
    planner = REG.build(st["kind"], st["config"], st["hold"], table, st["seed"])
    if not hasattr(planner, "actions") or not hasattr(planner, "mcfg"):
        return None
    set_planner_state(planner, st)
    bag = st["stream"][st["next_id"]]
    sm = planner.sm
    n_first = 2 if planner.cfg.lookahead else 1
    f0 = planner.rm.free(sm.H) if planner.needs_map else None
    cands = sm.candidates(bag.dims, "robot")
    n_axis = sum(int(c["I"].size) for c in cands)
    depth = [0]
    orig_actions, orig_try, orig_try_lean = planner.actions, planner._try, planner._try_lean
    mode = {"enum": True}
    E = {1: set(), 2: set()}
    C = {1: set(), 2: set()}
    hit = {1: False, 2: False}
    cur = [None]
    chk = planner.chk
    n_clear = [0]

    def actions(*a, **kw):
        depth[0] += 1
        try:
            return orig_actions(*a, **kw)
        finally:
            depth[0] -= 1

    heavy_cut = bool(planner.cfg.L1) and bag.mass >= S.HEAVY

    def try_(sm_, cands_, bag_, bi, ci, k, options, *a, **kw):
        if mode["enum"]:
            # eligible when an option is left after the heavy side grip cut of the search (_try)
            opts = [
                o
                for o in options
                if not (
                    heavy_cut
                    and o[0] == 0
                    and planner._ratio(sm_, cands_[ci], k, 0, o[1], o[2], bag_.mass) > S.SIDE_MARGIN
                )
            ]
            if opts:
                E[depth[0]].add((ci, k))
            return None
        cur[0] = (depth[0], ci, k)
        return orig_try(sm_, cands_, bag_, bi, ci, k, options, *a, **kw)

    def try_lean(sm_, cands_, bag_, bi, ci, options, *a, **kw):
        if mode["enum"]:
            lc = cands_[ci]["lean"]
            opts = [
                o
                for o in options
                if not (
                    heavy_cut
                    and float(
                        table.ratio_at(
                            0,
                            o[2],
                            lc.x_near - o[1],
                            float(lc.center[1]) - o[2],
                            float(lc.center[2]),
                            bag_.mass,
                            lc.size[0] / 2.0,
                        )
                    )
                    > S.SIDE_MARGIN
                )
            ]
            if opts:
                E[depth[0]].add((ci, 0))
            return None
        cur[0] = (depth[0], ci, 0)
        return orig_try_lean(sm_, cands_, bag_, bi, ci, options, *a, **kw)

    def wrap_clear(fn):
        def w(*a, **kw):
            d, ci, k = cur[0]
            C[d].add((ci, k))
            n_clear[0] += 1
            res = fn(*a, **kw)
            if chk.n_checks >= chk.max_checks:
                hit[d] = True
            return res

        return w

    planner.actions, planner._try, planner._try_lean = actions, try_, try_lean
    spread0 = getattr(planner.mcfg, "spread", 0)
    t0 = time.perf_counter()
    planner.mcfg.spread = 0
    fb0 = planner.stats.get("fallback", 0)
    planner.actions(sm, cands, bag, 0, n_first, exact=True, f0=f0)
    enum_fallback = planner.stats.get("fallback", 0) > fb0
    planner.mcfg.spread = spread0
    mode["enum"] = False
    orig_ce, orig_cl = chk.clear_exact, getattr(chk, "clear_lean", None)
    chk.clear_exact = wrap_clear(orig_ce)
    if orig_cl is not None:
        chk.clear_lean = wrap_clear(orig_cl)
    fb1 = planner.stats.get("fallback", 0)
    sp1 = planner.stats.get("spread_skip", 0)
    acts = planner.actions(sm, cands, bag, 0, n_first, exact=True, f0=f0)
    fallback = planner.stats.get("fallback", 0) > fb1
    t_dec = time.perf_counter() - t0
    elig = set(E[1]) | (set(E[2]) if fallback else set())
    checked = set(C[1]) | set(C[2])
    left = elig - checked
    budget_hit = hit[1] or hit[2]
    # every candidate of the generator: the axis windows and the lean poses of HALO
    n_cands = n_axis + (len(planner._lean_items(sm, bag)) if getattr(planner, "lean_on", False) else 0)
    return dict(
        next_id=int(st["next_id"]),
        next_kind=bag.kind,
        next_mass=float(bag.mass),
        needs_top=bool(MS.needs_top(bag)),
        max_checks=int(chk.max_checks),
        n_first=n_first,
        n_cands=int(n_cands),
        n_eligible=len(elig),
        n_checked=len(checked & elig),
        n_exact_checks=int(n_clear[0]),
        budget_hit=bool(budget_hit),
        fallback=bool(fallback),
        enum_fallback=bool(enum_fallback),
        n_actions=len(acts),
        n_unchecked_budget=len(left) if budget_hit else 0,
        n_unchecked_not_needed=0 if budget_hit else len(left),
        spread_skip=int(planner.stats.get("spread_skip", 0) - sp1),
        share_unchecked=(len(left) / n_cands if (budget_hit and n_cands) else 0.0),
        share_unchecked_eligible=(len(left) / len(elig) if (budget_hit and elig) else 0.0),
        t_decision=t_dec,
    )


# ------------------------------------------------------------------ jobs
def state_name(hold, planner, seed, stage):
    return f"{hold}_{planner}_s{seed}_{stage}"


def sample_key(hold, planner, seed, stage):
    """Key of the seeded sample of one state (--sample): the state name with
    the record name of a reference planner (registry.REFERENCE_PLANNERS), so
    that the samples are the same as those of the paper code."""
    from holdfast.planners import registry as REG

    return state_name(hold, REG.REFERENCE_PLANNERS.get(planner, planner), seed, stage)


def job(args):
    """Classify one state and write OUT/states/<name>.json. Returns a status line."""
    runs, hold, planner, seed, stage, out, sample, do_unchecked, probe_names = args
    name = state_name(hold, planner, seed, stage)
    p = Path(out) / "states" / f"{name}.json"
    if p.exists():
        return f"skip {name}"
    try:
        t0 = time.time()
        setup()
        st = build_state(runs, hold, planner, seed, stage)
        if st is None:
            return f"none {name}"
        boxes = state_boxes(st)
        plist = [pr for pr in probes() if probe_names is None or pr[0] in probe_names]
        t1 = time.time()
        res, info = classify_state(
            hold, boxes, probe_list=plist, sample=sample, rng_key=sample_key(hold, planner, seed, stage)
        )
        t2 = time.time()
        unc = unchecked(st) if do_unchecked else None
        t3 = time.time()
    except Exception as e:
        import traceback

        return f"error {name}: {e}\n{traceback.format_exc()}"
    meta = {k: v for k, v in st.items() if k not in ("poses", "plan", "stream", "config")}
    row = dict(
        meta,
        name=name,
        source=str(Path(runs).resolve()),
        sample=sample,
        probes=res,
        unchecked=unc,
        free_x=info["free_x"],
        t_feas=t2 - t1,
        t_unchecked=t3 - t2,
        wall=t3 - t0,
        n_arm=info.get("n_arm", 0),
        t_arm=info.get("t_arm", 0.0),
    )
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(row), encoding="utf-8")
    tmp.replace(p)
    return (
        f"done {name} in {row['wall']:.0f} s (feasibility {row['t_feas']:.0f} s, {row['n_arm']} exact checks "
        f"{row['t_arm']:.0f} s, unchecked {row['t_unchecked']:.0f} s)"
    )


# ------------------------------------------------------------------ summary
def tci(x):
    """Mean and 95 % t half width."""
    from scipy import stats

    x = np.asarray(x, float)
    if x.size < 2:
        return (float(x.mean()) if x.size else math.nan), math.nan
    return float(x.mean()), float(stats.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / math.sqrt(x.size))


def level_shares(probe_rows, level):
    """Pooled shares over the candidates of these probe rows: each rule of the
    level (first failing rule) and "feasible" at that level. They sum to 1."""
    tot = sum(p["n_total"] for p in probe_rows)
    out = {k: sum(p["counts"][k] for p in probe_rows) / tot if tot else math.nan for k in LEVEL_RULES[level]}
    out["feasible"] = sum(p["feas"][level] for p in probe_rows) / tot if tot else math.nan
    return out


def fmt(x, d=3):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def load_states(out):
    """The state rows of OUT/states, in the order of their file names."""
    rows = [json.loads(Path(p).read_text(encoding="utf-8")) for p in sorted(glob.glob(str(out / "states" / "*.json")))]
    for r in rows:
        r.setdefault("planner", r.get("method"))
    return rows


def rows_from_csv(out):
    """The state rows from OUT/probe_rows.csv and OUT/unchecked_rows.csv,
    in the order of the rows (the column "method" is read as "planner")."""
    rows, index = [], {}
    with open(out / "probe_rows.csv", newline="", encoding="utf-8") as f:
        for d in csv.DictReader(f):
            planner = d.get("planner", d.get("method"))
            key = (d["hold"], planner, int(d["seed"]), d["stage"])
            if key not in index:
                index[key] = dict(
                    hold=d["hold"],
                    planner=planner,
                    seed=int(d["seed"]),
                    stage=d["stage"],
                    P=int(d["P"]),
                    n_done=int(d["n_done"]),
                    n_bags=int(d["n_bags"]),
                    probes=[],
                    unchecked=None,
                )
                rows.append(index[key])
            index[key]["probes"].append(
                dict(
                    probe=d["probe"],
                    n_total=int(d["n_total"]),
                    counts={k: float(d[f"n_{k}"]) for k in RULES},
                    feas={lv: float(d[f"feas_{lv}"]) for lv in LEVELS},
                    any={lv: bool(int(d[f"any_{lv}"])) for lv in LEVELS},
                    any_exhaustive=bool(int(d["any_exhaustive"])),
                    n_pool_exact=int(d["n_pool_exact"]),
                    n_sampled=int(d["n_sampled"]),
                    sampled=bool(int(d["sampled"])),
                )
            )
    p = out / "unchecked_rows.csv"
    if p.exists():
        with open(p, newline="", encoding="utf-8") as f:
            for d in csv.DictReader(f):
                key = (d["hold"], d.get("planner", d.get("method")), int(d["seed"]), d["stage"])
                if key in index:
                    index[key]["unchecked"] = {
                        k: (d[k] == "True" if t is bool else t(d[k])) for k, t in UNCHECKED_TYPES.items()
                    }
    return rows


def write_rows(out, rows):
    """OUT/probe_rows.csv and OUT/unchecked_rows.csv from the state rows."""
    with open(out / "probe_rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(PROBE_COLS)
        for r in rows:
            for p in r["probes"]:
                w.writerow(
                    [
                        r["hold"],
                        r["planner"],
                        r["seed"],
                        r["stage"],
                        r["P"],
                        r["n_done"],
                        r["n_bags"],
                        p["probe"],
                        p["n_total"],
                    ]
                    + [round(p["counts"][k], 3) for k in RULES]
                    + [round(p["feas"][lv], 3) for lv in LEVELS]
                    + [int(p["any"][lv]) for lv in LEVELS]
                    + [int(p["any_exhaustive"]), p["n_pool_exact"], p["n_sampled"], int(p["sampled"])]
                )
    with open(out / "unchecked_rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(UNCHECKED_COLS)
        for r in rows:
            u = r.get("unchecked")
            if u:
                w.writerow([r["hold"], r["planner"], r["seed"], r["stage"]] + [u.get(k) for k in UNCHECKED_COLS[4:]])


def write_tables(out, rows):
    """OUT/level_table.csv, OUT/level_table.md and OUT/unchecked_table.md from
    the state rows. Returns the lines of the two tables."""
    sampled = any(p["sampled"] for r in rows for p in r["probes"])
    groups = sorted(
        {(r["stage"], r["hold"], r["planner"]) for r in rows}, key=lambda g: (STAGES.index(g[0]), g[1], g[2])
    )
    lines = [
        "# Feasibility levels of the candidate slots (saved states of executed loads, no physics)",
        "",
        f"States: {len(rows)}. Probes per state: {len(rows[0]['probes'])} "
        f"({', '.join(p['probe'] for p in rows[0]['probes'])}).",
        "any = share of probes (state x probe) with at least one feasible candidate. mean = mean feasible "
        "candidates per probe (± 95% t half width over loads). A rule column gives the share of all "
        "candidate windows whose first failing rule it is (pooled), and feasible gives the share that "
        "passes the level. Each row of shares sums to 1.",
        "",
    ]
    if sampled:
        n = max(p["n_sampled"] for r in rows for p in r["probes"] if p["sampled"])
        lines += [
            f"**Sampled:** the exact part (exact_arm, stand_floor, pick_floor) checked a seeded random "
            f"sample of at most {n} candidates per probe and state and scaled the counts to the pool. "
            f"The column any at L2 and L3 also searched up to {n} more candidates when the sample had "
            f"none, and it is a lower bound where the pool was not used up.",
            "",
        ]
    csv_rows = []
    for level in LEVELS:
        rules = LEVEL_RULES[level]
        lines += [
            f"## {level}",
            "",
            "| Stage | Hold | Planner | Loads | any | mean feasible | " + " | ".join(rules) + " | feasible |",
            "|---|---|---|---|---|---|" + "---|" * (len(rules) + 1),
        ]
        for st, h, m in groups:
            rr = [r for r in rows if (r["stage"], r["hold"], r["planner"]) == (st, h, m)]
            pr = [p for r in rr for p in r["probes"]]
            anyv = float(np.mean([p["any"][level] for p in pr]))
            per_load = [float(np.mean([p["feas"][level] for p in r["probes"]])) for r in rr]
            mu, hw = tci(per_load)
            sh = level_shares(pr, level)
            lines.append(
                f"| {st} | {h} | {m} | {len(rr)} | {anyv:.2f} | {mu:.1f}"
                + (f" ± {hw:.1f}" if not math.isnan(hw) else "")
                + " | "
                + " | ".join(fmt(sh[k]) for k in rules)
                + f" | {fmt(sh['feasible'])} |"
            )
            csv_rows.append(
                dict(
                    level=level,
                    stage=st,
                    hold=h,
                    planner=m,
                    loads=len(rr),
                    probes=len(pr),
                    share_any=anyv,
                    mean_feasible=mu,
                    mean_feasible_hw=hw,
                    sampled=int(sampled),
                    **{f"share_{k}": sh.get(k, "") for k in RULES},
                    share_feasible=sh["feasible"],
                )
            )
        lines.append("")
    with open(out / "level_table.csv", "w", newline="", encoding="utf-8") as f:
        cols = (
            [
                "level",
                "stage",
                "hold",
                "planner",
                "loads",
                "probes",
                "share_any",
                "mean_feasible",
                "mean_feasible_hw",
                "sampled",
            ]
            + [f"share_{k}" for k in RULES]
            + ["share_feasible"]
        )
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for c in csv_rows:
            w.writerow(c)
    (out / "level_table.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    ul = [
        "# Candidates the real planner left unchecked because of its exact-check budget",
        "",
        "Per state: the planner of the load at the state and its decision for the bag it placed next (at the "
        "hold-full point, the bag at the hold-full index), with a budget of 48 exact checks (96 for a bag "
        "that needs a top grip). share = unchecked by the budget / all candidates of the generator (lean "
        "poses included). of eligible = unchecked by the budget / candidates the planner would have checked "
        "with no budget. Unchecked never means infeasible. not needed = left unchecked after the planner "
        "found its action within the budget.",
        "",
        "| Stage | Hold | Planner | Loads | budget hit | share unchecked | of eligible | mean eligible | "
        "mean exact checks | mean not needed |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for st, h, m in groups:
        uu = [
            r["unchecked"] for r in rows if (r["stage"], r["hold"], r["planner"]) == (st, h, m) and r.get("unchecked")
        ]
        if not uu:
            continue
        ul.append(
            f"| {st} | {h} | {m} | {len(uu)} | {np.mean([u['budget_hit'] for u in uu]):.2f} | "
            f"{np.mean([u['share_unchecked'] for u in uu]):.3f} | "
            f"{np.mean([u['share_unchecked_eligible'] for u in uu]):.3f} | "
            f"{np.mean([u['n_eligible'] for u in uu]):.0f} | {np.mean([u['n_exact_checks'] for u in uu]):.1f} | "
            f"{np.mean([u['n_unchecked_not_needed'] for u in uu]):.0f} |"
        )
    (out / "unchecked_table.md").write_text("\n".join(ul), encoding="utf-8", newline="\n")
    return lines, ul


def write_timing(out, rows):
    """OUT/timing.md from the state rows. Returns its lines."""
    sampled = any(p["sampled"] for r in rows for p in r["probes"])
    n_arm = sum(r["n_arm"] for r in rows)
    t_arm = sum(r["t_arm"] for r in rows)
    tl = [
        "# Timing",
        "",
        f"States: {len(rows)}, wall per state mean {np.mean([r['wall'] for r in rows]):.0f} s "
        f"(max {max(r['wall'] for r in rows):.0f} s), feasibility {np.mean([r['t_feas'] for r in rows]):.0f} s, "
        f"unchecked {np.mean([r['t_unchecked'] for r in rows]):.0f} s.",
        f"Exact checks: {n_arm}, {1000 * t_arm / max(n_arm, 1):.1f} ms each, {n_arm / len(rows):.0f} per state.",
        f"Sampled: {sampled}.",
    ]
    (out / "timing.md").write_text("\n".join(tl), encoding="utf-8", newline="\n")
    return tl


def summarize(out):
    """Write the tables of OUT: from OUT/states when it exists (and the row
    files and timing with them), else from the row files of OUT."""
    out = Path(out)
    if (out / "states").is_dir():
        rows = load_states(out)
        if rows:
            write_rows(out, rows)
    elif (out / "probe_rows.csv").exists():
        rows = rows_from_csv(out)
    else:
        rows = []
    if not rows:
        print(f"no states in {out}")
        return
    lines, ul = write_tables(out, rows)
    tl = write_timing(out, rows) if (out / "states").is_dir() else []
    print("\n".join(lines + [""] + ul + [""] + tl))


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog="The module docstring explains the states, probes, rules and outputs.",
    )
    ap.add_argument("runs", nargs="?", help="result folder with exec/ and replay/ of executed full loads")
    ap.add_argument("--out", default="outputs/feasibility", help="output folder (default outputs/feasibility)")
    ap.add_argument("--procs", type=int, default=1, help="worker processes (default 1)")
    ap.add_argument("--holds", default=",".join(HOLDS), help="holds, comma separated (default %(default)s)")
    ap.add_argument("--seeds", default=SEEDS, help="stream seeds, such as 100-109 or 100,103 (default %(default)s)")
    ap.add_argument(
        "--planners",
        default=",".join(PLANNERS),
        help="planner names of the result files, comma separated (default %(default)s)",
    )
    ap.add_argument("--stages", default=",".join(STAGES), help="states per load (default %(default)s)")
    ap.add_argument(
        "--sample",
        type=int,
        default=None,
        help="exact part on a seeded random sample of at most N candidates per probe and state "
        "(default: every candidate)",
    )
    ap.add_argument("--limit", type=int, default=None, help="only the first N states (a quick check)")
    ap.add_argument("--no-unchecked", action="store_true", help="leave out the unchecked candidates of the planner")
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="quick check of the setup: the first hold, planner and stream, the stage full and the "
        "heavy hard-case probe (a few minutes on one core)",
    )
    ap.add_argument(
        "--summary",
        action="store_true",
        help="only write the tables: from OUT/states, or from the row files of OUT when it has no states folder",
    )
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.summary:
        summarize(out)
        return
    if not a.runs:
        ap.error("the folder of the executed loads is needed (or --summary)")
    from holdfast.hold.specs import HOLDS as SPECS

    holds, planners, seeds, stages = (
        a.holds.split(","),
        a.planners.split(","),
        parse_seeds(a.seeds),
        a.stages.split(","),
    )
    if any(h not in SPECS for h in holds):
        raise SystemExit(f"unknown hold in {a.holds}, known: {', '.join(SPECS)}")
    if any(s not in STAGES for s in stages):
        raise SystemExit(f"unknown stage in {a.stages}, known: {', '.join(STAGES)}")
    probe_names = None
    if a.smoke:
        holds, planners, seeds, stages = holds[:1], planners[:1], seeds[:1], [SMOKE_STAGE]
        probe_names = (SMOKE_PROBE,)
    out.mkdir(parents=True, exist_ok=True)
    runs = Path(a.runs)
    jobs = [
        (str(runs), h, m, s, st, str(out), a.sample, not a.no_unchecked, probe_names)
        for h in holds
        for m in planners
        for s in seeds
        for st in stages
        if (runs / "exec" / f"{h}_{m}_s{s}.json").exists() and (runs / "replay" / f"{h}_{m}_s{s}.json").exists()
    ]
    if a.limit:
        jobs = jobs[: a.limit]
    print(f"{len(jobs)} states, sample={a.sample}, procs={a.procs}", flush=True)
    probes()
    t0 = time.time()
    if a.procs <= 1:
        for j in jobs:
            print(f"{time.time() - t0:7.0f} s  {job(j)}", flush=True)
    else:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(a.procs, maxtasksperchild=6) as pool:
            for k, msg in enumerate(pool.imap_unordered(job, jobs), 1):
                print(f"{time.time() - t0:7.0f} s  [{k}/{len(jobs)}] {msg}", flush=True)
    summarize(out)


if __name__ == "__main__":
    main()
