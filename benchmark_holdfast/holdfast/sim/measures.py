"""Measures of executed full loads, as reported in the paper.

A result file of an executed full load (holdfast.runner, mode "exec", n_bags
"full") holds one entry per arriving bag and the load row. load_measures
gives the measures of one load:

- placed: the capacity, the bags placed before the hold-full point. The
  hold-full point is the first of STOP arriving bags in a row that are not
  placed.
- i and planned: the arriving and the planned bags before the hold-full point.
- loaded: the loaded share, placed / i.
- success_load: placed / planned of the load. Tables pool the success over
  the loads of a group (placed over planned, summed over the loads).
- p40: placed bags among the first 40 arriving bags.
- vol_full and vol_end: placed bag volume over the hold volume, at the
  hold-full point and at the end of the load.
- mass: loaded bag mass of the whole load in kg.
- fails: failed cycles before the hold-full point by reason (REASONS).
- throughput: placed bags per robot hour up to the hold-full point. The robot
  time is the simulated duration of every cycle, failed ones included.
- cycles_per_placed: robot cycles per placed bag up to the hold-full point.
- dec: mean decision time per bag in seconds.
- checks_per_bag: exact arm checks per decided bag (nan where a planner does
  not record them).

A group is one planner on one hold. The loads of a stream are first averaged
over their repeats (stream_means). summarize then gives the mean and the 95%
t half width over the streams (ci), the pooled success, the failed cycles by
reason, and the paired differences against a reference planner on the same
streams with two-sided paired t-test p values, Holm-adjusted over the
planners of the hold.
"""

from __future__ import annotations

import glob
import json
import math
import os
from collections import Counter, defaultdict

import numpy as np

STOP = 8
REASONS = ("headroom", "tolerance", "no pick floor", "no arm plan", "other")
MAIN = ("loaded", "placed", "p40", "success", "vol_full", "vol_end")
SUPPORT = ("dec", "mass", "checks_per_bag", "throughput", "cycles_per_placed")


def hold_full(flags) -> int:
    """Index of the hold-full point in the placed flags of the arriving bags
    (len(flags) when no STOP bags in a row are left unplaced)."""
    for i in range(len(flags) - STOP + 1):
        if not any(flags[i : i + STOP]):
            return i
    return len(flags)


def reason(b) -> str:
    """Reason of a failed cycle, from the error text of its bag entry."""
    e = str(b.get("error") or "")
    if not e or "out of tolerance" in e:
        return "tolerance"
    if "headroom" in e:
        return "headroom"
    if "no free floor" in e:
        return "no pick floor"
    for key in (
        "pick pose",
        "carry path",
        "path to the pre-grasp",
        "lift",
        "place side",
        "carry drive",
        "drive to the pick",
        "planning budget",
        "no reachable",
        "no plan",
        "no arm plan",
    ):
        if key in e:
            return "no arm plan"
    return "other"


def section_volume(hold: str) -> float:
    """Volume of the section of a hold that the robot fills, in m3."""
    from holdfast.hold.specs import HOLDS

    return float(HOLDS[hold].area) * float(HOLDS[hold].section_length)


def load_measures(x: dict) -> dict:
    """Measures of one executed full load (the parsed result file)."""
    r, bags = x["row"], x["bags"]
    fl = [bool(b.get("planned")) and bool(b.get("success")) for b in bags]
    i = hold_full(fl)
    pre = bags[:i]
    placed = sum(fl[:i])
    planned = sum(bool(b.get("planned")) for b in pre)
    cyc = [b for b in pre if b.get("planned")]
    t = sum(float(b.get("time") or 0.0) for b in cyc)
    dec_n = int(r.get("dec_n", 0) or 0)
    ac = int(r.get("arm_checks", -1))
    v_all = sum(float(b.get("volume") or 0) for b, f in zip(bags, fl) if f)
    v_full = sum(float(b.get("volume") or 0) for b, f in zip(pre, fl[:i]) if f)
    hold_volume = section_volume(r["hold"])
    return dict(
        hold=r["hold"],
        planner=r.get("planner", r.get("method")),
        seed=int(r["seed"]),
        repeat=int(r.get("repeat", 0) or 0),
        i=i,
        placed=placed,
        planned=planned,
        p40=sum(fl[:40]),
        loaded=placed / i if i else math.nan,
        success_load=placed / planned if planned else math.nan,
        vol_full=v_full / hold_volume,
        vol_end=v_all / hold_volume,
        mass=sum(float(b.get("mass") or 0) for b, f in zip(bags, fl) if f),
        fails=Counter(reason(b) for b in cyc if not b.get("success")),
        n_cycles=len(cyc),
        robot_s=t,
        throughput=3600.0 * placed / t if t > 0 else math.nan,
        cycles_per_placed=len(cyc) / placed if placed else math.nan,
        dec=float(r.get("dec_mean", math.nan)),
        checks_per_bag=ac / dec_n if ac >= 0 and dec_n else math.nan,
    )


def read_loads(folder) -> list[dict]:
    """Measures of every executed full load in folder (a folder of result files,
    for example <out>/exec). Loads of a fixed number of bags are skipped."""
    out = []
    for p in sorted(glob.glob(os.path.join(str(folder), "*.json"))):
        with open(p, encoding="utf-8") as f:
            x = json.load(f)
        if is_full_load(x):
            out.append(load_measures(x))
    return out


def is_full_load(x: dict) -> bool:
    """True for the result of an executed full load. The offline order search
    executes its plan of the whole stream, so its loads count as full loads."""
    return "row" in x and x["row"].get("mode") == "exec" and (bool(x["row"].get("full")) or x.get("kind") == "offline")


def ci(x):
    """Mean and 95% t half width of the values x (the half width is nan for fewer than 2 values)."""
    from scipy import stats

    x = np.asarray(x, float)
    if x.size < 2:
        return float(x.mean()) if x.size else math.nan, math.nan
    return float(x.mean()), float(stats.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / math.sqrt(x.size))


def stream_means(rows, keys=("hold", "planner", "seed")) -> dict:
    """Per stream (the keys), the mean over its repeats of every measure, and
    the sums that pooled measures need."""
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    out = {}
    for k, v in g.items():
        m = {f: float(np.nanmean([x[f] for x in v])) for f in MAIN + SUPPORT if f != "success"}
        m["success"] = float(np.nanmean([x["success_load"] for x in v]))
        m.update(
            n_rep=len(v),
            placed_sum=sum(x["placed"] for x in v),
            planned_sum=sum(x["planned"] for x in v),
            i_sum=sum(x["i"] for x in v),
            fails=sum((x["fails"] for x in v), Counter()),
            robot_s=sum(x["robot_s"] for x in v),
            n_cycles=sum(x["n_cycles"] for x in v),
        )
        out[k] = m
    return out


def holm(p):
    """Holm step-down adjustment of a list of p values (nan stays nan)."""
    p = np.asarray(p, float)
    ok = np.flatnonzero(~np.isnan(p))
    adj = np.full(p.shape, math.nan)
    run = 0.0
    for rank, j in enumerate(ok[np.argsort(p[ok], kind="stable")]):
        run = max(run, min(1.0, (ok.size - rank) * p[j]))
        adj[j] = run
    return adj.tolist()


def summarize(rows, ref="halo", planners=None) -> list[dict]:
    """One dict per (hold, planner): every measure as mean and 95% t half width
    over the stream means (<measure>_mean, <measure>_ci), the pooled success
    and loaded share, the failed cycles by reason summed over the loads, and
    for every main measure the paired difference to ref on the same streams
    (d_<measure>_mean, d_<measure>_ci). p_placed is the two-sided paired
    t-test of the capacity against ref and p_placed_holm its Holm adjustment
    over the planners of the hold."""
    from scipy import stats

    S = stream_means(rows)
    holds = sorted({k[0] for k in S})
    planners = planners or sorted({k[1] for k in S}, key=lambda m: (m != ref, m))
    out = []
    for h in holds:
        block = []
        for m in planners:
            ks = sorted(k[2] for k in S if k[0] == h and k[1] == m)
            if not ks:
                continue
            v = [S[(h, m, s)] for s in ks]
            row = dict(hold=h, planner=m, streams=len(ks), repeats=v[0]["n_rep"])
            for f in MAIN + SUPPORT:
                row[f"{f}_mean"], row[f"{f}_ci"] = ci([x[f] for x in v])
            fails = sum((x["fails"] for x in v), Counter())
            row["success_pooled"] = sum(x["placed_sum"] for x in v) / max(sum(x["planned_sum"] for x in v), 1)
            row["loaded_pooled"] = sum(x["placed_sum"] for x in v) / max(sum(x["i_sum"] for x in v), 1)
            for rs in REASONS:
                row[f"failed_{rs.replace(' ', '_')}"] = fails[rs]
            pk = [s for s in ks if (h, ref, s) in S]
            for f in MAIN:
                if m == ref or len(pk) < 2:
                    row[f"d_{f}_mean"], row[f"d_{f}_ci"] = math.nan, math.nan
                else:
                    row[f"d_{f}_mean"], row[f"d_{f}_ci"] = ci([S[(h, m, s)][f] - S[(h, ref, s)][f] for s in pk])
            if m == ref or len(pk) < 2:
                row["p_placed"] = math.nan
            else:
                a = [S[(h, m, s)]["placed"] for s in pk]
                b = [S[(h, ref, s)]["placed"] for s in pk]
                d = np.subtract(a, b)
                if np.all(d == d[0]):  # constant differences: the t-test is undefined
                    row["p_placed"] = 1.0 if d[0] == 0 else 0.0
                else:
                    row["p_placed"] = float(stats.ttest_rel(a, b).pvalue)
            block.append(row)
        for row, q in zip(block, holm([r["p_placed"] for r in block])):
            row["p_placed_holm"] = q
        out += block
    return out


# ---------------------------------------------------------------------- mass split by height
def height_band(rec, C):
    """Height third of a placed record: "low", "middle" or "high", from the
    height of its center against the ceiling height C (m)."""
    z = float(rec["center"][2])
    if z < C / 3.0:
        return "low"
    if z < 2.0 * C / 3.0:
        return "middle"
    return "high"


def mass_split(placed, C):
    """Loaded bag mass by the height of the bag center (thirds of the
    ceiling height C in m). placed: placement records with center (m) and
    mass (kg). Returns per third the bag count n, mass_share, mean_mass (kg)
    and n_over_20 (bags over 20 kg)."""
    out = {}
    tot = sum(p["mass"] for p in placed) or 1.0
    for hb in ("low", "middle", "high"):
        ps = [p for p in placed if height_band(p, C) == hb]
        m = sum(p["mass"] for p in ps)
        out[hb] = dict(
            n=len(ps),
            mass_share=m / tot,
            mean_mass=(m / len(ps)) if ps else 0.0,
            n_over_20=sum(p["mass"] > 20.0 for p in ps),
        )
    return out


# ---------------------------------------------------------------------- loaded share of a load
FULL_FRAC = 0.95  # the hold counts as full when the planned fill reaches this share of its final fill


def load_shares(bags, placed, frac=FULL_FRAC):
    """Loaded share of the arriving bags of one full stream.

    bags: the arriving bags in arrival order (with uid). placed: the
    placement records (id, size in m). A stream holds 1.4 times the hold
    volume of bags, so most of its bags arrive after the hold is full. The
    window holds the bags that arrive before the hold is full: walking the
    stream in arrival order, it ends when the volume of the bags placed so
    far reaches frac of the final planned volume. loaded_full is the share of
    the window bags that got a slot, n_window the window size. loaded_last is
    the same share over every bag up to the last placed one, and
    rejected_full lists the window bags that got no slot."""
    vol = {int(p["id"]): float(np.prod(p["size"])) for p in placed}
    total = sum(vol.values())
    v, win, last = 0.0, [], -1
    for n, b in enumerate(bags):
        if int(b.uid) in vol:
            last = n
    for n, b in enumerate(bags):
        if v >= frac * total - 1e-12:
            break
        win.append(b)
        v += vol.get(int(b.uid), 0.0)
    upto = bags[: last + 1]
    return dict(
        loaded_full=sum(int(b.uid) in vol for b in win) / max(1, len(win)),
        n_window=len(win),
        loaded_last=sum(int(b.uid) in vol for b in upto) / max(1, len(upto)),
        rejected_full=[int(b.uid) for b in win if int(b.uid) not in vol],
    )
