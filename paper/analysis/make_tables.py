"""Tables of the paper, built from the result files of the experiments.

The script reads the CSV files in paper/results/ (or, with --results, a reproduced
results folder with the same layout) and writes the tables into --out
(default outputs/tables). No simulation is run.

Table 3, the final comparison (table3.csv, table3.tex and table3.md)
    One row per planner, in the order of the paper, and one column per
    test-set hold: A320 and 737 (test set "report"), A220 and A321neo. A cell
    holds the capacity, the bags placed before the hold-full point, as the
    mean and the 95% t half width over the streams of the hold. Each stream is
    first averaged over its 2 repeats. A star marks a planner whose capacity
    differs from the capacity of HALO with a Holm-adjusted p value below 0.05
    (two-sided paired t-test on the stream means, Holm adjustment over the 11
    comparisons with HALO within the hold). The best mean capacity of each
    hold is in bold. table3.csv holds every number unrounded, the p values
    included.
    Source: final_comparison/streams.csv (column placed).

Online Resource 2 tables (one .csv and one .tex each, in --out/online_resource_2)
    T2_1a_capacity, T2_1b_volume_time, T2_1c_failures
        final_comparison/summary.csv, streams.csv and offline_plans.csv
    T2_2a_removal_shares, T2_2b_level_shares, T2_2c_probe_shares, T2_2d_unchecked
        feasibility/level_table.csv, probe_rows.csv and unchecked_rows.csv
    T2_3a_pick_floor, T2_3b_pick_floor_effort
        pick_floor/summary.csv and loads.csv
    T2_4a_components, T2_4b_components_effort
        components/summary.csv and loads.csv
    T2_4c_decision_times
        decision_times/decision_times.csv
    T2_5_physics
        physics_sensitivity/summary.csv, loads.csv and disturbance.csv
    T2_6a_determinism, T2_6b_repeats, T2_6c_noise_components
        repeatability/determinism.csv, repeats.csv and noise_components.csv
    The tables T2.7 (development experiments) are not part of this
    repository. The tables have the columns, the row order, the rounding and
    the LaTeX format of the published Online Resource 2. The code columns
    (method_code, variant_code, setting_code) hold the public planner and
    variant names. T2.4a and T2.4b leave out the two variants without the
    learned feasibility model: the weight of this model in HALO is 0, so these
    variants give the same loads as HALO and the experiments of this
    repository do not run them. A footnote line of the LaTeX body says so.

Numbers. The p values of the paired t-tests are computed again from the
per-stream capacities (streams.csv or loads.csv), because summary.csv keeps 5
decimals only. The pooled placement success of T2.3a, T2.4a and T2.5 is
computed from loads.csv (placed over planned bags, summed over the loads), as
in the published tables. Every other number is read from the result files,
which keep 5 decimals (6 for the decision times). Rounding in
the LaTeX bodies is half away from zero on the shortest decimal form of the
value (39.975 gives 39.98), with the same decimals within a column. A body is
a booktabs tabular in {\\small ...}, with r@{\\,$\\pm$\\,}l column pairs for
mean and half width, and starts with a comment line that names the table.
It needs \\usepackage{booktabs} and goes inside a table environment.

Check. --check compares every cell of the rebuilt Online Resource 2 CSV
files with the published CSV files in --reference (default
paper/results/online_resource_2, the published tables with the public names).
Text cells must be equal. For a number cell:
- where the rebuilt number is computed from exact inputs (counts, p values,
  pooled success, the feasibility shares, the repeat means and SDs) and the
  published cell holds a full float, the two floats must be equal
- otherwise both numbers are rounded half away from zero to the decimals of
  the published cell, at most to the decimals that the result file keeps (5,
  or 6 for the decision times), and must be equal
- where the published cell has more decimals than the result file keeps, a
  difference of one unit in the last kept decimal also counts as equal. Some
  published values were computed from per-stream values with 6 decimals, so
  rounding them again can move the 5th decimal by one. These cells are
  counted in the column "last decimal" of the summary.
Rows of the reference that are left out by design (the variants without the
learned feasibility model) are listed and not counted as differences. A
missing row, an extra row, a different row order or different columns count
as differences. Table 3 is checked against T2.1a: the capacity, its half
width and the Holm-adjusted p value. The script exits with 1 when a cell
differs.

    python paper/reproduce.py tables
    python paper/reproduce.py tables --check
    python paper/reproduce.py tables --results outputs/final_comparison/results
    python paper/analysis/make_tables.py --results outputs/reproduced --out outputs/tables_reproduced

Run it from any folder: the default paths are relative to the repository root.
For a reproduced results folder, python paper/reproduce.py compare (the script
paper/analysis/compare_with_paper.py) compares the capacities with the paper
within their confidence intervals.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import textwrap
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
from scipy import stats

PAPER = Path(__file__).resolve().parents[1]  # the folder paper/
REPO = PAPER.parent  # the repository root
RESULTS = PAPER / "results"
OUT = REPO / "outputs" / "tables"
REFERENCE = RESULTS / "online_resource_2"

# ---------------------------------------------------------------------- names
PLANNERS = [
    "halo",
    "far_to_near",
    "deepest_bottom_left",
    "extreme_points",
    "ems_best_fit",
    "heightmap_min",
    "ramp_agent_rules",
    "tsaw",
    "pct",
    "gopt",
    "hierarchical_rl",
    "offline_order_search",
]
LABEL = {
    "halo": "HALO",
    "far_to_near": "far-to-near",
    "deepest_bottom_left": "deepest-bottom-left fill",
    "extreme_points": "extreme points",
    "ems_best_fit": "EMS best fit",
    "heightmap_min": "heightmap minimization",
    "ramp_agent_rules": "ramp-agent rules",
    "tsaw": "TSAW",
    "pct": "PCT",
    "gopt": "GOPT",
    "hierarchical_rl": "hierarchical RL",
    "offline_order_search": "offline order search",
}
REF = "halo"
# (test set, hold) of the final comparison, in the column order of Table 3
FINAL = [("report", "a320_aft"), ("report", "b737_aft"), ("a220", "a220_aft"), ("a321", "a321_aft")]
HOLD_NAME = {"a320_aft": "A320", "b737_aft": "737", "a220_aft": "A220", "a321_aft": "A321neo"}
TABLE3_HOLD = {"a320_aft": "A320", "b737_aft": "737", "a220_aft": "A220", "a321_aft": "A321neo"}
STREAM_TEXT = {"report": "report streams", "a220": "seeds", "a321": "seeds"}
DEV_HOLDS = ["a320_aft", "b737_aft"]
# failure reasons: (column suffix in the result files, LaTeX header), in the order of the tables
REASONS = [
    ("no_pick_floor", ("No pick", "floor")),
    ("headroom", ("Headroom",)),
    ("no_arm_plan", ("No arm", "plan")),
    ("tolerance", ("Out of", "tolerance")),
    ("other", ("Other",)),
]

# component variants (paper/experiments/components/config.toml), with the wording of the published tables
VARIANTS = [
    "halo",
    "halo_no_mass",
    "halo_no_lean",
    "halo_no_lookahead",
    "halo_no_lookahead_term",
    "halo_w3_d3",
    "halo_w5_d2",
    "halo_w5_d3",
    "halo_plate",
    "deepest_bottom_left",
]
VARIANT_NAME = {
    "halo": "HALO (3 waiting bags, depth 2)",
    "halo_no_mass": "HALO without mass-aware placement",
    "halo_no_lean": "HALO without the lean pose",
    "halo_no_lookahead": "HALO without look-ahead (1 waiting bag, no beam search)",
    "halo_no_lookahead_term": "HALO without the look-ahead term",
    "halo_w3_d3": "HALO, 3 waiting bags, depth 3",
    "halo_w5_d2": "HALO, 5 waiting bags, depth 2",
    "halo_w5_d3": "HALO, 5 waiting bags, depth 3",
    "halo_plate": "HALO, small plate gripper",
    "deepest_bottom_left": "deepest-bottom-left fill (reference)",
}
VARIANT_SHORT = {
    "halo": "HALO (3 waiting bags, depth 2)",
    "halo_no_mass": "HALO without mass-aware placement",
    "halo_no_lean": "HALO without lean pose",
    "halo_no_lookahead": "HALO, 1 waiting bag, no beam search",
    "halo_no_lookahead_term": "HALO without look-ahead term",
    "halo_w3_d3": "HALO, 3 waiting bags, depth 3",
    "halo_w5_d2": "HALO, 5 waiting bags, depth 2",
    "halo_w5_d3": "HALO, 5 waiting bags, depth 3",
    "halo_plate": "HALO, small plate gripper",
    "deepest_bottom_left": "deepest-bottom-left fill",
}
VARIANT_GROUP = {
    "halo": "HALO as frozen",
    "halo_no_mass": "component removed",
    "halo_no_lean": "component removed",
    "halo_no_lookahead": "component removed",
    "halo_no_lookahead_term": "component removed",
    "halo_w3_d3": "waiting bags and depth",
    "halo_w5_d2": "waiting bags and depth",
    "halo_w5_d3": "waiting bags and depth",
    "halo_plate": "gripper",
    "deepest_bottom_left": "reference method",
}
# rows of the published T2.4a and T2.4b that this repository does not rebuild
LEFT_OUT = {"halo_no_feasibility_model", "halo_plate_no_feasibility_model"}
LEFT_OUT_NOTE = (
    "Not shown: HALO without the learned feasibility model, with the baggage gripper and with the "
    "small plate gripper. The weight of this model in HALO is 0, so these variants give the same "
    "loads as HALO and are not run here."
)

# physics settings (paper/experiments/physics_sensitivity/run.py) and their labels
WORLDS = [
    ("as_built", "As built"),
    ("friction_0.5", "Friction ×0.5"),
    ("friction_0.8", "Friction ×0.8"),
    ("friction_1.2", "Friction ×1.2"),
    ("fabric_vacuum_0.6", "Fabric vacuum 0.6"),
    ("fabric_vacuum_0.8", "Fabric vacuum 0.8"),
]

# feasibility analysis (paper/experiments/feasibility/run.py and analyze.py)
RULES = [
    "ceiling",
    "support",
    "door_lift",
    "carry_headroom",
    "base_pose",
    "reach",
    "arm_over_front",
    "torque",
    "payload_envelope",
    "grip",
    "exact_arm",
    "stand_floor",
    "pick_floor",
]
RULE_NAME = {
    "ceiling": "Ceiling",
    "support": "Support",
    "door_lift": "Door lift",
    "carry_headroom": "Carry headroom",
    "base_pose": "Base pose",
    "reach": "Reach",
    "arm_over_front": "Arm over the front",
    "torque": "Joint torque",
    "payload_envelope": "Payload envelope",
    "grip": "Grip",
    "exact_arm": "Exact arm check",
    "stand_floor": "Stand floor",
    "pick_floor": "Pick floor",
    "feasible": "Passes every rule",
}
RULE_LEVEL = {**{k: 1 for k in RULES[:2]}, **{k: 2 for k in RULES[2:11]}, **{k: 3 for k in RULES[11:]}, "feasible": ""}
STAGES = ["p25", "p50", "full"]
STAGE_TEXT = {"p25": "after 25% of the placed bags", "p50": "after 50% of the placed bags", "full": "stopping point"}
STAGE_SHORT = {"p25": "25% of the bags placed", "p50": "50% of the bags placed", "full": "Stopping point"}
PROBES = [
    ("light_hard", "Hard shell small, 10.9 kg"),
    ("medium_hard", "Hard shell medium, 17.0 kg"),
    ("heavy_hard", "Hard shell large, 20.8 kg"),
    ("duffel", "Duffel, 15.3 kg"),
    ("carton", "Carton, 16.9 kg"),
]
FEAS_PLANNERS = [("halo", "HALO"), ("deepest_bottom_left", "DBL")]


# ---------------------------------------------------------------------- numbers
def isnan(x) -> bool:
    if x is None or x == "":
        return True
    try:
        return math.isnan(float(x))
    except (TypeError, ValueError):
        return False


def num(v) -> float:
    """A CSV cell as a float (nan for an empty cell)."""
    return math.nan if v is None or v in ("", "nan") else float(v)


def rnd(x, nd: int) -> str:
    """x rounded half away from zero on its shortest decimal form ('' for a missing value)."""
    if isnan(x):
        return ""
    d = Decimal(repr(round(float(x), 9)))
    s = f"{d.quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP):f}"
    if s.startswith("-") and Decimal(s) == 0:
        s = s[1:]
    return s


def pfmt(p, nd: int = 3) -> str:
    """A p value with nd decimals, '<0.001' below the last decimal."""
    if isnan(p):
        return ""
    lim = 10 ** (-nd)
    if float(p) < lim / 2:
        return f"<{lim:.{nd}f}"
    return rnd(p, nd)


def signed(x, nd: int) -> str:
    s = rnd(x, nd)
    return s if (s == "" or s.startswith("-") or float(s) == 0) else "+" + s


def pm(m, h, nd: int):
    """A mean and half width cell, '' when the mean is missing."""
    return (rnd(m, nd), rnd(h, nd)) if not isnan(m) else ""


def pm_signed(m, h, nd: int):
    return (signed(m, nd), rnd(h, nd)) if not isnan(m) else ""


def t_ci(xs):
    """Mean and 95% t half width of the values that are not missing."""
    x = np.asarray([v for v in xs if not isnan(v)], float)
    if x.size < 2:
        return (float(x.mean()) if x.size else math.nan), math.nan
    return float(x.mean()), float(stats.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / math.sqrt(x.size))


def paired_p(a, b) -> float:
    """Two-sided paired t-test p value of a against b (1.0 or 0.0 when every difference is the same)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if d.size < 2:
        return math.nan
    if np.all(d == d[0]):
        return 1.0 if d[0] == 0 else 0.0
    return float(stats.ttest_rel(a, b).pvalue)


def holm(pvals):
    """Holm step-down adjusted p values, in the order of the input, capped at 1."""
    idx = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, run = [0.0] * len(pvals), 0.0
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (len(pvals) - r) * pvals[i]))
        adj[i] = run
    return adj


# ---------------------------------------------------------------------- reading
def read_csv(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def stream_placed(rows, group: str):
    """Capacity per stream, the mean over its repeats: {(hold, group value): {seed: placed}}."""
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        acc[(r["hold"], r[group])][int(r["seed"])].append(num(r["placed"]))
    return {k: {s: float(np.mean(v)) for s, v in d.items()} for k, d in acc.items()}


def pooled_success(rows, group: str):
    """Placement success pooled over the loads, sum of placed over sum of planned: {(hold, group value): share}."""
    pl, pn = defaultdict(int), defaultdict(int)
    for r in rows:
        pl[(r["hold"], r[group])] += int(r["placed"])
        pn[(r["hold"], r[group])] += int(r["planned"])
    return {k: (pl[k] / pn[k] if pn[k] else math.nan) for k in pl}


def p_against(placed: dict, hold: str, name: str, ref: str) -> float:
    """Paired t-test p value of the capacity of name against ref on their common streams."""
    a, b = placed.get((hold, name), {}), placed.get((hold, ref), {})
    seeds = sorted(set(a) & set(b))
    return paired_p([a[s] for s in seeds], [b[s] for s in seeds])


# ---------------------------------------------------------------------- tables
class Col:
    """One column of a LaTeX body: kind 'text' (left), 'num' (right) or 'pm'
    (two columns, mean $\\pm$ half width), with one or two header lines."""

    def __init__(self, head, kind="num", align=None):
        self.head = head if isinstance(head, tuple) else (head,)
        self.kind = kind
        self.align = align or ("l" if kind == "text" else "r")

    @property
    def width(self):
        return 2 if self.kind == "pm" else 1


class Table:
    """A table with its CSV rows, its LaTeX body and what the check needs.

    key: the columns that identify a row. exact: the columns computed from
    exact inputs. nd_src: the decimals that the result files keep for the
    other number columns."""

    def __init__(
        self, stem, title, header, rows, cols, tex_rows, key, exact=(), nd_src=5, supers=None, tabcolsep="4pt", note=""
    ):
        self.stem, self.title, self.header, self.rows = stem, title, header, rows
        self.cols, self.tex_rows, self.key, self.exact = cols, tex_rows, key, set(exact)
        self.nd_src, self.supers, self.tabcolsep, self.note = nd_src, supers, tabcolsep, note


def tex_num(s: str) -> str:
    """A formatted number for LaTeX: the minus sign as $-$, '<' and '+' in math."""
    if s == "":
        return ""
    for c, t in (("<", "$<$"), ("-", "$-$"), ("+", "$+$")):
        if s.startswith(c):
            return t + s[1:]
    return s


def tex_text(s) -> str:
    rep = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "#": r"\#",
        "_": r"\_",
        "$": r"\$",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "×": r"$\times$",
        "±": r"$\pm$",
        "−": "$-$",
        "≥": r"$\geq$",
        "≤": r"$\leq$",
        "³": r"\textsuperscript{3}",
        ">": "$>$",
        "<": "$<$",
    }
    return "".join(rep.get(c, c) for c in str(s))


def latex_body(cols, rows, comment="", supers=None, tabcolsep="4pt", note="") -> str:
    """A booktabs tabular body in {\\small ...}.

    rows: lists of cells (strings already rounded, a 'pm' cell is a (mean,
    half width) tuple or ''), ('group', text) for a block title or ('mid',).
    supers: (label, first column, number of columns) of a spanning header row.
    note: a footnote line printed below the tabular."""
    spec = "".join(r"r@{\,$\pm$\,}l" if c.kind == "pm" else c.align for c in cols)
    ncol = sum(c.width for c in cols)
    start, k = [], 1
    for c in cols:
        start.append(k)
        k += c.width
    L = ["% " + line for line in comment.strip().splitlines()]
    L += ["{\\small", f"\\setlength{{\\tabcolsep}}{{{tabcolsep}}}", f"\\begin{{tabular}}{{{spec}}}", r"\toprule"]
    if supers:
        cells, cm, j = [], [], 0
        sup = {s[1]: s for s in supers}
        while j < len(cols):
            if j in sup:
                lab, a, n = sup[j]
                w = sum(c.width for c in cols[a : a + n])
                cells.append(f"\\multicolumn{{{w}}}{{c}}{{{tex_text(lab)}}}")
                cm.append(f"\\cmidrule(lr){{{start[a]}-{start[a] + w - 1}}}")
                j += n
            else:
                cells.append("&" * (cols[j].width - 1))
                j += 1
        L.append(" & ".join(cells) + r" \\")
        L.append(" ".join(cm))
    nh = max(len(c.head) for c in cols)
    for i in range(nh):
        cells = []
        for c in cols:
            h = c.head[i - (nh - len(c.head))] if i >= nh - len(c.head) else ""
            al = "l" if c.kind == "text" else "c"
            if c.width == 2 or (h and c.kind != "text"):
                cells.append(f"\\multicolumn{{{c.width}}}{{{al}}}{{{tex_text(h)}}}")
            else:
                cells.append(tex_text(h))
        L.append(" & ".join(cells) + r" \\")
    L.append(r"\midrule")
    first = True
    for r in rows:
        if isinstance(r, tuple) and r and r[0] == "group":
            if not first:
                L.append(r"\midrule")
            L.append(f"\\multicolumn{{{ncol}}}{{l}}{{\\textit{{{tex_text(r[1])}}}}} \\\\")
            first = False
            continue
        if isinstance(r, tuple) and r and r[0] == "mid":
            L.append(r"\midrule")
            continue
        first = False
        cells = []
        for c, v in zip(cols, r):
            if c.kind == "pm":
                if v in ("", None) or (isinstance(v, tuple) and v[0] == ""):
                    cells.append(r"\multicolumn{2}{c}{}")
                elif isinstance(v, tuple) and v[1] == "":
                    cells.append(f"\\multicolumn{{2}}{{c}}{{{tex_num(v[0])}}}")
                else:
                    cells.append(f"{tex_num(v[0])} & {tex_num(v[1])}")
            elif c.kind == "text":
                cells.append(tex_text(v))
            else:
                cells.append(tex_num(str(v)))
        L.append(" & ".join(cells) + r" \\")
    L += [r"\bottomrule"]
    if note:
        L += [r"\end{tabular}", r"\par\smallskip", f"{{\\footnotesize {tex_text(note)}\\par}}}}", ""]
    else:
        L += [r"\end{tabular}}", ""]
    return "\n".join(L)


def cell(v) -> str:
    """A CSV cell: floats in their shortest form, nan as an empty cell."""
    if isinstance(v, float):
        return "" if math.isnan(v) else repr(v)
    return str(v)


def write_csv(path: Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([cell(v) for v in r])


def write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def save(table: Table, out: Path):
    write_csv(out / f"{table.stem}.csv", table.header, table.rows)
    write_text(
        out / f"{table.stem}.tex",
        latex_body(
            table.cols,
            table.tex_rows,
            comment=table.title,
            supers=table.supers,
            tabcolsep=table.tabcolsep,
            note=table.note,
        ),
    )


# ====================================================================== Table 3
def table3(res: Path):
    """Capacity of every planner in the four test-set holds (final_comparison/streams.csv)."""
    rows = read_csv(res / "final_comparison" / "streams.csv")
    placed = defaultdict(dict)  # (test set, hold, planner) -> {seed: placed}
    for r in rows:
        placed[(r["test_set"], r["hold"], r["planner"])][int(r["seed"])] = num(r["placed"])
    cols = {}  # hold -> planner -> values
    for ts, h in FINAL:
        ref = placed.get((ts, h, REF), {})
        v = {}
        for m in PLANNERS:
            st = placed.get((ts, h, m))
            if not st:
                continue
            seeds = sorted(st)
            mean, hw = t_ci([st[s] for s in seeds])
            pk = [s for s in seeds if s in ref]
            p = math.nan if m == REF else paired_p([st[s] for s in pk], [ref[s] for s in pk])
            v[m] = dict(streams=len(seeds), mean=mean, hw=hw, p=p)
        others = [m for m in v if m != REF]
        for m, q in zip(others, holm([v[m]["p"] for m in others])):
            v[m]["p_holm"] = q
        if REF in v:
            v[REF]["p_holm"] = math.nan
        best = max((x["mean"] for x in v.values()), default=math.nan)
        for x in v.values():
            x["star"] = (not isnan(x["p_holm"])) and x["p_holm"] < 0.05
            x["best"] = x["mean"] == best
        cols[h] = v
    return cols


def write_table3(cols: dict, out: Path):
    holds = [h for _, h in FINAL if h in cols]
    header = ["planner", "method"]
    for h in holds:
        header += [
            f"{h}_{c}"
            for c in ("streams", "capacity_mean", "capacity_hw95", "p_paired_t", "p_holm", "significant", "best")
        ]
    rows, tex, md = [], [], []
    for m in PLANNERS:
        if not any(m in cols[h] for h in holds):
            continue
        r, t, d = [m, LABEL[m]], [LABEL[m]], [LABEL[m]]
        for h in holds:
            x = cols[h].get(m)
            if x is None:
                r += ["", "", "", "", "", "", ""]
                t.append("")
                d.append("")
                continue
            r += [x["streams"], x["mean"], x["hw"], x["p"], x["p_holm"], int(x["star"]), int(x["best"])]
            mean, hw = rnd(x["mean"], 2), rnd(x["hw"], 2)
            star = "$^{*}$" if x["star"] else ""
            if x["best"]:
                t.append((f"\\textbf{{{mean}}}", f"\\textbf{{{hw}}}{star}"))
                d.append(f"**{mean} ± {hw}**" + ("*" if x["star"] else ""))
            else:
                t.append((mean, hw + star))
                d.append(f"{mean} ± {hw}" + ("*" if x["star"] else ""))
        rows.append(r)
        tex.append(t)
        md.append(d)
    n = {h: max(x["streams"] for x in cols[h].values()) for h in holds}
    definition = (
        "Capacity = bags placed before the hold-full point (the first of 8 arriving bags in a row that "
        "are not placed), mean and 95% t half width over the streams of the hold, each stream the mean "
        "of its 2 repeats. A star marks a Holm-adjusted p value below 0.05 of the two-sided paired "
        "t-test against HALO on the stream means (Holm adjustment over the 11 comparisons with HALO "
        "within the hold). Bold marks the best mean capacity of the hold. "
        "Source: final_comparison/streams.csv."
    )
    write_csv(out / "table3.csv", header, rows)
    cl = [Col(("Planner",), "text")] + [Col((TABLE3_HOLD[h], f"{n[h]} streams"), "pm") for h in holds]
    comment = "Table 3. Final comparison: capacity per test-set hold\n" + "\n".join(textwrap.wrap(definition, 100))
    write_text(
        out / "table3.tex",
        latex_body(
            cl,
            tex,
            comment=comment,
            tabcolsep="4pt",
            supers=[("Capacity, bags placed before the hold-full point", 1, len(holds))],
        ),
    )
    lines = [
        "# Table 3. Final comparison: capacity per test-set hold",
        "",
        definition,
        "",
        "| Planner | " + " | ".join(f"{TABLE3_HOLD[h]} ({n[h]} streams)" for h in holds) + " |",
        "|---|" + "---:|" * len(holds),
    ]
    lines += ["| " + " | ".join(d) + " |" for d in md]
    write_text(out / "table3.md", "\n".join(lines) + "\n")
    return rows, header


# ====================================================================== T2.1
def t2_1(res: Path):
    F = res / "final_comparison"
    summ = read_csv(F / "summary.csv")
    streams = read_csv(F / "streams.csv")
    plans = read_csv(F / "offline_plans.csv") if (F / "offline_plans.csv").exists() else []
    A, B, Cc, TA, TB, TC = [], [], [], [], [], []
    for ts, h in FINAL:
        sm = {r["planner"]: r for r in summ if (r["test_set"], r["hold"]) == (ts, h)}
        if REF not in sm:
            continue
        st = stream_placed([r for r in streams if r["test_set"] == ts], "planner")
        others = [m for m in PLANNERS[1:] if m in sm]
        pv = {m: p_against(st, h, m, REF) for m in others}
        adj = dict(zip(others, holm([pv[m] for m in others])))
        pl = [r for r in plans if (r["test_set"], r["hold"]) == (ts, h)]
        plan_time = (sum(num(r["t_plan"]) for r in pl) / sum(num(r["n_planned"]) for r in pl)) if pl else math.nan
        seeds = sorted(s for (hh, _), d in st.items() if hh == h for s in d)
        label = HOLD_NAME[h]
        group = (
            f"{label}, {STREAM_TEXT.get(ts, 'streams')} {seeds[0]} to {seeds[-1]}, {int(sm[REF]['repeats'])} repeats"
        )
        for T in (TA, TB, TC):
            T.append(("group", group))
        for m in PLANNERS:
            if m not in sm:
                continue
            r = sm[m]

            def g(f, r=r):
                return num(r[f])

            isref = m == REF
            name = LABEL[m]
            A.append(
                [
                    label,
                    h,
                    name,
                    m,
                    int(r["streams"]),
                    int(r["repeats"]),
                    g("placed_mean"),
                    g("placed_ci"),
                    "" if isref else g("d_placed_mean"),
                    "" if isref else g("d_placed_ci"),
                    "" if isref else pv[m],
                    "" if isref else adj[m],
                    g("p40_mean"),
                    g("p40_ci"),
                    g("loaded_mean"),
                    g("loaded_ci"),
                    g("success_pooled"),
                ]
            )
            TA.append(
                [
                    name,
                    pm(g("placed_mean"), g("placed_ci"), 2),
                    "" if isref else pm_signed(g("d_placed_mean"), g("d_placed_ci"), 2),
                    "" if isref else pfmt(pv[m]),
                    "" if isref else pfmt(adj[m]),
                    rnd(g("p40_mean"), 1),
                    rnd(g("loaded_mean"), 3),
                    rnd(g("success_pooled"), 3),
                ]
            )
            dec, dec_h = g("dec_mean"), g("dec_ci")
            if m == "offline_order_search":  # replays a plan of the whole stream: no decision time per bag
                dec = dec_h = math.nan
            B.append(
                [
                    label,
                    h,
                    name,
                    m,
                    int(r["streams"]),
                    int(r["repeats"]),
                    g("vol_full_mean"),
                    g("vol_full_ci"),
                    g("vol_end_mean"),
                    g("vol_end_ci"),
                    dec,
                    dec_h,
                    g("checks_per_bag_mean"),
                    g("checks_per_bag_ci"),
                    g("throughput_mean"),
                    g("throughput_ci"),
                    g("cycles_per_placed_mean"),
                    g("cycles_per_placed_ci"),
                    plan_time if m == "offline_order_search" else "",
                ]
            )
            TB.append(
                [
                    name,
                    rnd(g("vol_full_mean"), 3),
                    rnd(g("vol_end_mean"), 3),
                    rnd(dec, 2),
                    rnd(g("checks_per_bag_mean"), 1),
                    pm(g("throughput_mean"), g("throughput_ci"), 1),
                ]
            )
            loads = int(r["streams"]) * int(r["repeats"])
            fl = [int(r["failed_" + k]) / loads for k, _ in REASONS]
            Cc.append([label, h, name, m, loads] + [int(r["failed_" + k]) for k, _ in REASONS] + fl + [sum(fl)])
            TC.append([name] + [rnd(x, 2) for x in fl] + [rnd(sum(fl), 2)])
    key = ["test_set", "hold", "method_code"]
    ha = [
        "test_set",
        "hold",
        "method",
        "method_code",
        "streams",
        "repeats",
        "capacity_mean",
        "capacity_hw95",
        "diff_to_halo_mean",
        "diff_to_halo_hw95",
        "p_paired_t",
        "p_holm",
        "first40_mean",
        "first40_hw95",
        "loaded_share_mean",
        "loaded_share_hw95",
        "success_pooled",
    ]
    ca = [
        Col(("Method",), "text"),
        Col(("Capacity",), "pm"),
        Col(("Difference", "to HALO"), "pm"),
        Col(("p",)),
        Col(("Holm p",)),
        Col(("First 40",)),
        Col(("Loaded", "share")),
        Col(("Success",)),
    ]
    hb = [
        "test_set",
        "hold",
        "method",
        "method_code",
        "streams",
        "repeats",
        "volume_use_stop_mean",
        "volume_use_stop_hw95",
        "volume_use_end_mean",
        "volume_use_end_hw95",
        "decision_s_per_bag_mean",
        "decision_s_per_bag_hw95",
        "exact_checks_per_bag_mean",
        "exact_checks_per_bag_hw95",
        "throughput_bags_per_robot_h_mean",
        "throughput_bags_per_robot_h_hw95",
        "cycles_per_placed_mean",
        "cycles_per_placed_hw95",
        "offline_plan_s_per_placed_bag",
    ]
    cb = [
        Col(("Method",), "text"),
        Col(("Volume use", "at stop")),
        Col(("Volume use", "at end")),
        Col(("Decision", "s per bag")),
        Col(("Exact checks", "per bag")),
        Col(("Throughput", "bags per robot h"), "pm"),
    ]
    hc = (
        ["test_set", "hold", "method", "method_code", "loads"]
        + [f"failed_{k}_sum" for k, _ in REASONS]
        + [f"failed_{k}_per_load" for k, _ in REASONS]
        + ["failed_total_per_load"]
    )
    cc = [Col(("Method",), "text")] + [Col(h) for _, h in REASONS] + [Col(("Total",))]
    return [
        Table(
            "T2_1a_capacity",
            "T2.1a Final comparison: capacity, paired difference to HALO, first 40 arrivals, "
            "loaded share and pooled success",
            ha,
            A,
            ca,
            TA,
            key,
            exact=("p_paired_t", "p_holm"),
        ),
        Table(
            "T2_1b_volume_time",
            "T2.1b Final comparison: volume use, decision time, exact checks and throughput",
            hb,
            B,
            cb,
            TB,
            key,
            tabcolsep="5pt",
        ),
        Table(
            "T2_1c_failures",
            "T2.1c Final comparison: failed attempts per load by reason, up to the stopping point",
            hc,
            Cc,
            cc,
            TC,
            key,
            exact=[f"failed_{k}_per_load" for k, _ in REASONS] + ["failed_total_per_load"],
            supers=[("Failed attempts per load", 1, 6)],
            tabcolsep="5pt",
        ),
    ]


# ====================================================================== T2.2
def t2_2(res: Path):
    F = res / "feasibility"
    lt = read_csv(F / "level_table.csv")
    idx = {(r["level"], r["stage"], r["hold"], r["planner"]): r for r in lt}
    tables = []
    # T2.2a: share of the candidate windows removed by each rule (level 3: every rule)
    head = ["hold", "rule", "rule_level"] + [f"{lab}_{st}" for _, lab in FEAS_PLANNERS for st in STAGES]
    rows, tex = [], []
    for h in DEV_HOLDS:
        tex.append(("group", HOLD_NAME[h]))
        for k in RULES + ["feasible"]:
            vals = [num(idx[("L3", st, h, m)][f"share_{k}"]) for m, _ in FEAS_PLANNERS for st in STAGES]
            rows.append([HOLD_NAME[h], RULE_NAME[k], RULE_LEVEL[k]] + vals)
            tex.append([RULE_NAME[k], str(RULE_LEVEL[k])] + [rnd(v, 3) for v in vals])
    cols = [Col(("Rule",), "text"), Col(("Level",), "num", "c")] + [
        Col(h) for _ in range(2) for h in (("25%", "placed"), ("50%", "placed"), ("Stopping", "point"))
    ]
    tables.append(
        Table(
            "T2_2a_removal_shares",
            "T2.2a Feasibility analysis: share of candidate windows removed by each rule",
            head,
            rows,
            cols,
            tex,
            ["hold", "rule"],
            exact=head[3:],
            supers=[("HALO", 2, 3), ("deepest-bottom-left fill", 5, 3)],
        )
    )
    # T2.2b: probes with a feasible window at levels 1, 2 and 3
    head = ["hold", "method", "stage", "loads", "probes"]
    for lev in ("L1", "L2", "L3"):
        head += [f"{lev}_share_probes_with_window", f"{lev}_mean_windows", f"{lev}_mean_windows_hw95"]
    rows, tex = [], []
    for h in DEV_HOLDS:
        for m, _ in FEAS_PLANNERS:
            tex.append(("group", f"{HOLD_NAME[h]}, {LABEL[m]}"))
            for st in STAGES:
                r1 = idx[("L1", st, h, m)]
                vals, tv = [], []
                for lev in ("L1", "L2", "L3"):
                    r = idx[(lev, st, h, m)]
                    vals += [num(r["share_any"]), num(r["mean_feasible"]), num(r["mean_feasible_hw"])]
                    tv += [rnd(num(r["share_any"]), 2), pm(num(r["mean_feasible"]), num(r["mean_feasible_hw"]), 0)]
                rows.append([HOLD_NAME[h], LABEL[m], STAGE_TEXT[st], int(r1["loads"]), int(r1["probes"])] + vals)
                tex.append([STAGE_SHORT[st]] + tv)
    cols = [Col(("State",), "text")]
    for _ in range(3):
        cols += [Col(("Share",)), Col(("Windows",), "pm")]
    tables.append(
        Table(
            "T2_2b_level_shares",
            "T2.2b Feasibility analysis: probes with a feasible window at levels 1, 2 and 3",
            head,
            rows,
            cols,
            tex,
            ["hold", "method", "stage"],
            exact=head[5:],
            supers=[("Level 1", 1, 2), ("Level 2", 3, 2), ("Level 3", 5, 2)],
            tabcolsep="3pt",
        )
    )
    # T2.2c: share of the stopping states with a feasible window, per probe bag
    pr = [r for r in read_csv(F / "probe_rows.csv") if r["stage"] == "full"]
    head = ["probe", "probe_code", "states"] + [
        f"{lab}_{lev}" for _, lab in FEAS_PLANNERS for lev in ("L1", "L2", "L3")
    ]
    rows, tex = [], []
    for code, lab in PROBES:
        vals, n = [], 0
        for m, _ in FEAS_PLANNERS:
            rr = [r for r in pr if r["planner"] == m and r["probe"] == code]
            n = len(rr)
            vals += [sum(int(r[f"any_{lev}"]) for r in rr) / len(rr) for lev in ("L1", "L2", "L3")]
        rows.append([lab, code, n] + vals)
        tex.append([lab] + [rnd(v, 2) for v in vals])
    cols = [Col(("Probe bag",), "text")] + [Col((f"Level {lv}",)) for _ in range(2) for lv in ("1", "2", "3")]
    tables.append(
        Table(
            "T2_2c_probe_shares",
            "T2.2c Feasibility analysis: share of stopping states with a feasible window, per probe bag",
            head,
            rows,
            cols,
            tex,
            ["probe_code"],
            exact=head[3:],
            supers=[("HALO", 1, 3), ("deepest-bottom-left fill", 4, 3)],
        )
    )
    # T2.2d: candidate windows left unchecked by the budget of exact checks
    ur = read_csv(F / "unchecked_rows.csv")
    head = [
        "hold",
        "method",
        "stage",
        "loads",
        "share_budget_hit",
        "share_unchecked_of_all",
        "share_unchecked_of_eligible",
        "mean_eligible",
        "mean_exact_checks",
        "mean_not_needed",
    ]
    rows, tex = [], []
    for h in DEV_HOLDS:
        for m, _ in FEAS_PLANNERS:
            tex.append(("group", f"{HOLD_NAME[h]}, {LABEL[m]}"))
            for st in STAGES:
                uu = sorted(
                    (r for r in ur if (r["hold"], r["planner"], r["stage"]) == (h, m, st)), key=lambda r: int(r["seed"])
                )
                v = [
                    float(np.mean([r["budget_hit"] == "True" for r in uu])),
                    float(np.mean([num(r["share_unchecked"]) for r in uu])),
                    float(np.mean([num(r["share_unchecked_eligible"]) for r in uu])),
                    float(np.mean([num(r["n_eligible"]) for r in uu])),
                    float(np.mean([num(r["n_exact_checks"]) for r in uu])),
                    float(np.mean([num(r["n_unchecked_not_needed"]) for r in uu])),
                ]
                rows.append([HOLD_NAME[h], LABEL[m], STAGE_TEXT[st], len(uu)] + v)
                tex.append(
                    [
                        STAGE_SHORT[st],
                        rnd(v[0], 2),
                        rnd(v[1], 3),
                        rnd(v[2], 3),
                        rnd(v[3], 0),
                        rnd(v[4], 1),
                        rnd(v[5], 0),
                    ]
                )
    cols = [
        Col(("State",), "text"),
        Col(("Budget", "hit")),
        Col(("Unchecked,", "of all")),
        Col(("Unchecked,", "of eligible")),
        Col(("Eligible",)),
        Col(("Exact", "checks")),
        Col(("Not", "needed")),
    ]
    tables.append(
        Table(
            "T2_2d_unchecked",
            "T2.2d Feasibility analysis: candidate windows left unchecked by the exact-check budget",
            head,
            rows,
            cols,
            tex,
            ["hold", "method", "stage"],
            exact=head[4:],
        )
    )
    return tables


# ====================================================================== shared by T2.3 to T2.5
def summary_stats(r: dict):
    """Means, half widths, loads and failures per load of one summary.csv row."""
    s = {"streams": int(r["streams"]), "loads": int(r["streams"]) * int(r["repeats"])}
    for f in (
        "loaded",
        "placed",
        "p40",
        "vol_full",
        "vol_end",
        "dec",
        "mass",
        "checks_per_bag",
        "throughput",
        "cycles_per_placed",
    ):
        s[f] = (num(r[f"{f}_mean"]), num(r[f"{f}_ci"]))
    s["success"] = num(r["success_pooled"])
    for k, _ in REASONS:
        s["fail_" + k] = int(r["failed_" + k]) / s["loads"]
    s["fail_total"] = sum(s["fail_" + k] for k, _ in REASONS)
    s["d_placed"] = (num(r["d_placed_mean"]), num(r["d_placed_ci"]))
    s["d_loaded"] = (num(r["d_loaded_mean"]), num(r["d_loaded_ci"]))
    return s


FAIL_COLS = [f"failed_{k}_per_load" for k, _ in REASONS]


# ====================================================================== T2.3
def t2_3(res: Path):
    F = res / "pick_floor"
    summ = read_csv(F / "summary.csv")
    loads = read_csv(F / "loads.csv")
    st = stream_placed(loads, "pick_floor_scale")
    succ = pooled_success(loads, "pick_floor_scale")
    A, B, TA, TB = [], [], [], []
    for h in DEV_HOLDS:
        TA.append(("group", HOLD_NAME[h]))
        TB.append(("group", HOLD_NAME[h]))
        rr = sorted((r for r in summ if r["hold"] == h), key=lambda r: float(r["pick_floor_scale"]))
        ref = next(r["pick_floor_scale"] for r in rr if float(r["pick_floor_scale"]) == 1.0)
        for r in rr:
            f = float(r["pick_floor_scale"])
            s = summary_stats(r)
            s["success"] = succ[(h, r["pick_floor_scale"])]
            isref = f == 1.0
            p = math.nan if isref else p_against(st, h, r["pick_floor_scale"], ref)
            lab = f"{f:.1f}" + (" (as frozen)" if isref else "")
            A.append(
                [
                    HOLD_NAME[h],
                    f,
                    s["streams"],
                    *s["placed"],
                    "" if isref else s["d_placed"][0],
                    "" if isref else s["d_placed"][1],
                    "" if isref else p,
                    *s["p40"],
                    *s["loaded"],
                    s["success"],
                    *s["vol_full"],
                    *s["vol_end"],
                ]
            )
            TA.append(
                [
                    lab,
                    pm(*s["placed"], 1),
                    "" if isref else pm_signed(*s["d_placed"], 2),
                    rnd(s["p40"][0], 1),
                    rnd(s["loaded"][0], 3),
                    rnd(s["success"], 3),
                    rnd(s["vol_full"][0], 3),
                    rnd(s["vol_end"][0], 3),
                ]
            )
            fl = [s["fail_" + k] for k, _ in REASONS]
            B.append(
                [
                    HOLD_NAME[h],
                    f,
                    s["loads"],
                    *s["dec"],
                    *s["checks_per_bag"],
                    *s["throughput"],
                    *s["cycles_per_placed"],
                ]
                + fl
                + [s["fail_total"]]
            )
            TB.append(
                [lab, rnd(s["dec"][0], 2), rnd(s["checks_per_bag"][0], 1), rnd(s["throughput"][0], 1)]
                + [rnd(x, 1) for x in fl]
            )
    ha = [
        "hold",
        "pick_floor_scale",
        "streams",
        "capacity_mean",
        "capacity_hw95",
        "diff_to_1.0_mean",
        "diff_to_1.0_hw95",
        "p_paired_t",
        "first40_mean",
        "first40_hw95",
        "loaded_share_mean",
        "loaded_share_hw95",
        "success_pooled",
        "volume_use_stop_mean",
        "volume_use_stop_hw95",
        "volume_use_end_mean",
        "volume_use_end_hw95",
    ]
    ca = [
        Col(("Pick floor", "scale"), "text"),
        Col(("Capacity",), "pm"),
        Col(("Difference", "to 1.0"), "pm"),
        Col(("First 40",)),
        Col(("Loaded", "share")),
        Col(("Success",)),
        Col(("Volume use", "at stop")),
        Col(("Volume use", "at end")),
    ]
    hb = (
        [
            "hold",
            "pick_floor_scale",
            "loads",
            "decision_s_per_bag_mean",
            "decision_s_per_bag_hw95",
            "exact_checks_per_bag_mean",
            "exact_checks_per_bag_hw95",
            "throughput_mean",
            "throughput_hw95",
            "cycles_per_placed_mean",
            "cycles_per_placed_hw95",
        ]
        + FAIL_COLS
        + ["failed_total_per_load"]
    )
    cb = [
        Col(("Pick floor", "scale"), "text"),
        Col(("Decision", "s per bag")),
        Col(("Exact checks", "per bag")),
        Col(("Throughput", "per robot h")),
    ] + [Col(h) for _, h in REASONS]
    key = ["hold", "pick_floor_scale"]
    return [
        Table(
            "T2_3a_pick_floor",
            "T2.3a Pick-floor sensitivity: capacity, loaded share, success and volume use",
            ha,
            A,
            ca,
            TA,
            key,
            exact=("p_paired_t", "success_pooled"),
        ),
        Table(
            "T2_3b_pick_floor_effort",
            "T2.3b Pick-floor sensitivity: decision time, exact checks, throughput and failed attempts",
            hb,
            B,
            cb,
            TB,
            key,
            exact=FAIL_COLS + ["failed_total_per_load"],
            supers=[("Failed attempts per load", 4, 5)],
            tabcolsep="3.5pt",
        ),
    ]


# ====================================================================== T2.4
def t2_4(res: Path):
    F = res / "components"
    summ = {(r["hold"], r["planner"]): r for r in read_csv(F / "summary.csv")}
    loads = read_csv(F / "loads.csv")
    st = stream_placed(loads, "planner")
    succ = pooled_success(loads, "planner")
    A, B, TA, TB = [], [], [], []
    for h in DEV_HOLDS:
        TA.append(("group", HOLD_NAME[h]))
        TB.append(("group", HOLD_NAME[h]))
        for v in VARIANTS:
            if (h, v) not in summ:
                continue
            s = summary_stats(summ[(h, v)])
            s["success"] = succ[(h, v)]
            isref = v == REF
            p = math.nan if isref else p_against(st, h, v, REF)
            A.append(
                [
                    HOLD_NAME[h],
                    VARIANT_NAME[v],
                    v,
                    VARIANT_GROUP[v],
                    s["streams"],
                    *s["placed"],
                    "" if isref else s["d_placed"][0],
                    "" if isref else s["d_placed"][1],
                    "" if isref else p,
                    *s["p40"],
                    *s["loaded"],
                    "" if isref else s["d_loaded"][0],
                    "" if isref else s["d_loaded"][1],
                    s["success"],
                    *s["vol_full"],
                    *s["vol_end"],
                ]
            )
            TA.append(
                [
                    VARIANT_SHORT[v],
                    pm(*s["placed"], 1),
                    "" if isref else pm_signed(*s["d_placed"], 2),
                    rnd(s["loaded"][0], 3),
                    rnd(s["success"], 3),
                    rnd(s["vol_full"][0], 3),
                ]
            )
            fl = [s["fail_" + k] for k, _ in REASONS]
            B.append(
                [
                    HOLD_NAME[h],
                    VARIANT_NAME[v],
                    v,
                    s["loads"],
                    *s["dec"],
                    *s["checks_per_bag"],
                    *s["throughput"],
                    *s["cycles_per_placed"],
                    s["mass"][0],
                ]
                + fl
                + [s["fail_total"]]
            )
            TB.append(
                [
                    VARIANT_SHORT[v],
                    rnd(s["dec"][0], 2),
                    rnd(s["checks_per_bag"][0], 1),
                    rnd(s["throughput"][0], 1),
                    rnd(s["fail_total"], 1),
                ]
            )
    ha = [
        "hold",
        "variant",
        "variant_code",
        "group",
        "streams",
        "capacity_mean",
        "capacity_hw95",
        "diff_to_halo_mean",
        "diff_to_halo_hw95",
        "p_paired_t",
        "first40_mean",
        "first40_hw95",
        "loaded_share_mean",
        "loaded_share_hw95",
        "diff_loaded_share_mean",
        "diff_loaded_share_hw95",
        "success_pooled",
        "volume_use_stop_mean",
        "volume_use_stop_hw95",
        "volume_use_end_mean",
        "volume_use_end_hw95",
    ]
    ca = [
        Col(("Variant",), "text"),
        Col(("Capacity",), "pm"),
        Col(("Difference", "to HALO"), "pm"),
        Col(("Loaded", "share")),
        Col(("Success",)),
        Col(("Volume use", "at stop")),
    ]
    hb = (
        [
            "hold",
            "variant",
            "variant_code",
            "loads",
            "decision_s_per_bag_mean",
            "decision_s_per_bag_hw95",
            "exact_checks_per_bag_mean",
            "exact_checks_per_bag_hw95",
            "throughput_mean",
            "throughput_hw95",
            "cycles_per_placed_mean",
            "cycles_per_placed_hw95",
            "loaded_mass_kg_mean",
        ]
        + FAIL_COLS
        + ["failed_total_per_load"]
    )
    cb = [
        Col(("Variant",), "text"),
        Col(("Decision", "s per bag")),
        Col(("Exact checks", "per bag")),
        Col(("Throughput", "per robot h")),
        Col(("Failed attempts", "per load")),
    ]
    key = ["hold", "variant_code"]
    tables = [
        Table(
            "T2_4a_components",
            "T2.4a Component analysis, waiting bags and depth, and gripper: capacity, loaded "
            "share, success and volume use",
            ha,
            A,
            ca,
            TA,
            key,
            exact=("p_paired_t", "success_pooled"),
            note=LEFT_OUT_NOTE,
        ),
        Table(
            "T2_4b_components_effort",
            "T2.4b Component analysis: decision time, exact checks, throughput and "
            "failed attempts in the executed loads",
            hb,
            B,
            cb,
            TB,
            key,
            exact=FAIL_COLS + ["failed_total_per_load"],
            note=LEFT_OUT_NOTE,
        ),
    ]
    # T2.4c: decision times of the look-ahead settings
    D = res / "decision_times" / "decision_times.csv"
    if D.exists():
        dn = {
            "halo_no_lookahead_term": "HALO without look-ahead term",
            "halo": "HALO (3 waiting bags, depth 2)",
            "halo_w3_d3": "HALO, 3 waiting bags, depth 3",
            "halo_w5_d2": "HALO, 5 waiting bags, depth 2",
            "halo_w5_d3": "HALO, 5 waiting bags, depth 3",
        }
        rows, tex, cur = [], [], None
        for r in read_csv(D):
            if r["hold"] != cur:
                cur = r["hold"]
                tex.append(("group", HOLD_NAME[cur]))
            v = [
                num(r[k])
                for k in (
                    "decision_s_mean",
                    "decision_s_p90",
                    "decision_s_max",
                    "exact_checks_per_decision",
                    "placed_planned_to_stop",
                )
            ]
            rows.append([HOLD_NAME[r["hold"]], VARIANT_NAME[r["setting"]], r["setting"], int(r["loads"])] + v)
            tex.append(
                [dn[r["setting"]], r["loads"], rnd(v[0], 2), rnd(v[1], 2), rnd(v[2], 1), rnd(v[3], 1), rnd(v[4], 1)]
            )
        hc = [
            "hold",
            "setting",
            "setting_code",
            "loads",
            "decision_s_mean",
            "decision_s_p90",
            "decision_s_max",
            "exact_checks_per_decision",
            "placed_kinematic_to_stop",
        ]
        cc = [
            Col(("Setting",), "text"),
            Col(("Loads",)),
            Col(("Mean",)),
            Col(("90th", "percentile")),
            Col(("Maximum",)),
            Col(("Exact checks", "per decision")),
            Col(("Placed,", "kinematic")),
        ]
        tables.append(
            Table(
                "T2_4c_decision_times",
                "T2.4c Decision time of the waiting-bag and depth settings, clean single-process pass",
                hc,
                rows,
                cc,
                tex,
                ["hold", "setting_code"],
                nd_src=6,
                supers=[("Decision time, s per bag", 2, 3)],
            )
        )
    return tables


# ====================================================================== T2.5
def t2_5(res: Path):
    F = res / "physics_sensitivity"
    summ = {(r["hold"], r["planner"], r["setting"]): r for r in read_csv(F / "summary.csv")}
    dist = {(r["hold"], r["planner"], r["setting"]): r for r in read_csv(F / "disturbance.csv")}
    loads = read_csv(F / "loads.csv")
    rows, tex = [], []
    for h in DEV_HOLDS:
        for m in ("halo", "deepest_bottom_left"):
            mine = [r for r in loads if r["planner"] == m]
            st = stream_placed(mine, "setting")
            succ = pooled_success(mine, "setting")
            tex.append(("group", f"{HOLD_NAME[h]}, {LABEL[m]}"))
            for w, wt in WORLDS:
                if (h, m, w) not in summ:
                    continue
                s = summary_stats(summ[(h, m, w)])
                s["success"] = succ[(h, w)]
                dr = dist[(h, m, w)]
                pl, dp, mv = int(dr["placements"]), int(dr["disturbing_placements"]), int(dr["moves_gt_2cm"])
                early = int(dr["loads_stopped_early"])
                isref = w == "as_built"
                p = math.nan if isref else p_against(st, h, w, "as_built")
                rows.append(
                    [
                        HOLD_NAME[h],
                        LABEL[m],
                        m,
                        wt,
                        s["loads"],
                        *s["placed"],
                        "" if isref else s["d_placed"][0],
                        "" if isref else s["d_placed"][1],
                        "" if isref else p,
                        *s["loaded"],
                        s["success"],
                        *s["vol_full"],
                        *s["vol_end"],
                        pl,
                        dp,
                        dp / pl,
                        mv,
                        mv / pl,
                        num(dr["max_move_m"]),
                        early,
                    ]
                    + [s["fail_" + k] for k, _ in REASONS]
                )
                tex.append(
                    [
                        wt,
                        pm(*s["placed"], 1),
                        "" if isref else pm_signed(*s["d_placed"], 2),
                        rnd(s["success"], 3),
                        rnd(s["vol_full"][0], 3),
                        rnd(s["vol_end"][0], 3),
                        rnd(dp / pl, 2),
                        str(early),
                    ]
                )
    head = [
        "hold",
        "method",
        "method_code",
        "world",
        "loads",
        "capacity_mean",
        "capacity_hw95",
        "diff_to_as_built_mean",
        "diff_to_as_built_hw95",
        "p_paired_t",
        "loaded_share_mean",
        "loaded_share_hw95",
        "success_pooled",
        "volume_use_stop_mean",
        "volume_use_stop_hw95",
        "volume_use_end_mean",
        "volume_use_end_hw95",
        "placements_before_stop",
        "placements_moving_earlier_bag_gt_2cm",
        "share_placements_moving_earlier_bag_gt_2cm",
        "moves_gt_2cm",
        "moves_gt_2cm_per_placement",
        "largest_move_m",
        "loads_stopped_at_the_start",
    ] + FAIL_COLS
    cols = [
        Col(("World",), "text"),
        Col(("Capacity",), "pm"),
        Col(("Difference", "to as built"), "pm"),
        Col(("Success",)),
        Col(("Volume use", "at stop")),
        Col(("Volume use", "at end")),
        Col(("Earlier bag", "moved >2 cm")),
        Col(("Early", "stops")),
    ]
    exact = [
        "p_paired_t",
        "success_pooled",
        "share_placements_moving_earlier_bag_gt_2cm",
        "moves_gt_2cm_per_placement",
    ] + FAIL_COLS
    return [
        Table(
            "T2_5_physics",
            "T2.5 Physics sensitivity of HALO and deepest-bottom-left fill",
            head,
            rows,
            cols,
            tex,
            ["hold", "method_code", "world"],
            exact=exact,
            tabcolsep="3pt",
        )
    ]


# ====================================================================== T2.6
def t2_6(res: Path):
    F = res / "repeatability"
    tables = []
    if (F / "determinism.csv").exists():
        D, TD = [], []
        for r in read_csv(F / "determinism.csv"):
            D.append(
                [
                    HOLD_NAME[r["hold"]],
                    LABEL[r["planner"]],
                    int(r["stream"]),
                    int(r["placed_run_a"]),
                    int(r["placed_run_b"]),
                    int(r["arriving_bags"]),
                    r["bag_rows_identical"],
                    r["load_row_identical"],
                ]
            )
            TD.append(
                [
                    HOLD_NAME[r["hold"]],
                    r["placed_run_a"],
                    r["placed_run_b"],
                    r["arriving_bags"],
                    r["bag_rows_identical"],
                    r["load_row_identical"],
                ]
            )
        tables.append(
            Table(
                "T2_6a_determinism",
                "T2.6a Determinism: HALO on tuning stream 100, run twice with identical inputs",
                [
                    "hold",
                    "method",
                    "stream",
                    "placed_run_a",
                    "placed_run_b",
                    "arriving_bags",
                    "bag_rows_identical",
                    "load_row_identical",
                ],
                D,
                [
                    Col(("Hold",), "text"),
                    Col(("Capacity,", "run a")),
                    Col(("Capacity,", "run b")),
                    Col(("Arriving", "bags")),
                    Col(("Bag rows", "identical"), "text", "c"),
                    Col(("Load row", "identical"), "text", "c"),
                ],
                TD,
                ["hold"],
            )
        )
    rep = read_csv(F / "repeats.csv")
    reps = sorted(int(k.split("_")[1]) for k in rep[0] if k.startswith("repeat_"))
    R, TR = [], []
    for h in DEV_HOLDS:
        for m in ("halo", "deepest_bottom_left"):
            rr = sorted((r for r in rep if (r["hold"], r["planner"]) == (h, m)), key=lambda r: int(r["stream"]))
            if not rr:
                continue
            TR.append(("group", f"{HOLD_NAME[h]}, {LABEL[m]}"))
            for r in rr:
                v = [int(r[f"repeat_{k}"]) for k in reps]
                R.append(
                    [HOLD_NAME[h], LABEL[m], m, int(r["stream"])] + v + [float(np.mean(v)), float(np.std(v, ddof=1))]
                )
                TR.append([r["stream"]] + [str(x) for x in v] + [rnd(np.mean(v), 1), rnd(np.std(v, ddof=1), 2)])
    tables.append(
        Table(
            "T2_6b_repeats",
            f"T2.6b Perturbed repeats: capacity of each stream in {len(reps)} repeats",
            ["hold", "method", "method_code", "stream"] + [f"repeat_{k}" for k in reps] + ["mean", "sd"],
            R,
            [Col(("Stream",), "text")] + [Col((f"{k}",)) for k in reps] + [Col(("Mean",)), Col(("SD",))],
            TR,
            ["hold", "method_code", "stream"],
            exact=("mean", "sd"),
            supers=[("Repeat", 1, len(reps))],
        )
    )
    comp = {(r["planner"], r["hold"]): r for r in read_csv(F / "noise_components.csv")}
    Cr, TC = [], []
    for m in ("halo", "deepest_bottom_left"):
        TC.append(("group", LABEL[m]))
        for h in DEV_HOLDS + ["both"]:
            c = comp.get((m, h))
            if c is None:
                continue
            hl = HOLD_NAME.get(h, "Both holds")
            v = [
                num(c[k])
                for k in (
                    "within_stream_sd",
                    "between_stream_sd_of_means",
                    "between_stream_sd_component",
                    "noise_share_of_variance",
                )
            ]
            Cr.append([LABEL[m], m, hl, int(c["streams"]), num(c["repeats"])] + v)
            TC.append([hl, c["streams"]] + [rnd(x, 2) for x in v])
    tables.append(
        Table(
            "T2_6c_noise_components",
            "T2.6c Noise components of the capacity (bags placed before the stopping point)",
            [
                "method",
                "method_code",
                "hold",
                "streams",
                "repeats",
                "within_stream_sd",
                "between_stream_sd_of_means",
                "between_stream_sd_component",
                "noise_share_of_variance",
            ],
            Cr,
            [
                Col(("Hold",), "text"),
                Col(("Streams",)),
                Col(("Within-stream", "SD")),
                Col(("Between-stream", "SD of means")),
                Col(("Between-stream", "SD, component")),
                Col(("Noise share", "of variance")),
            ],
            TC,
            ["method_code", "hold"],
        )
    )
    return tables


BUILDERS = [
    ("final_comparison", t2_1),
    ("feasibility", t2_2),
    ("pick_floor", t2_3),
    ("components", t2_4),
    ("physics_sensitivity", t2_5),
    ("repeatability", t2_6),
]
STEMS = [
    "T2_1a_capacity",
    "T2_1b_volume_time",
    "T2_1c_failures",
    "T2_2a_removal_shares",
    "T2_2b_level_shares",
    "T2_2c_probe_shares",
    "T2_2d_unchecked",
    "T2_3a_pick_floor",
    "T2_3b_pick_floor_effort",
    "T2_4a_components",
    "T2_4b_components_effort",
    "T2_4c_decision_times",
    "T2_5_physics",
    "T2_6a_determinism",
    "T2_6b_repeats",
    "T2_6c_noise_components",
]


# ====================================================================== check
def decimals(s: str):
    """Decimals of a number as written in a CSV cell, None for the exponent form."""
    s = s.strip()
    if "e" in s.lower():
        return None
    return len(s.split(".")[1]) if "." in s else 0


def is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def round_to(x: float, nd: int) -> str:
    """x rounded half away from zero to nd decimals, from its exact shortest form."""
    s = f"{Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP):f}"
    return s[1:] if s.startswith("-") and Decimal(s) == 0 else s


def same(reb: str, pub: str, exact: bool, nd_src: int) -> str:
    """Compare a rebuilt cell with a published cell (see the module docstring).

    Returns 'equal', 'last' (equal within one unit of the last decimal that
    the result file keeps, where the published cell has more decimals than
    the result file) or 'different'."""
    if reb == pub:
        return "equal"
    if reb == "" or pub == "" or not (is_number(reb) and is_number(pub)):
        return "different"
    a, b = float(reb), float(pub)
    if a == b:
        return "equal"
    d = decimals(pub)
    if exact:
        if d is None or d > 10:
            return "different"
        return "equal" if round_to(a, d) == round_to(b, d) else "different"
    if d is not None and d <= nd_src:
        return "equal" if round_to(a, d) == round_to(b, d) else "different"
    if round_to(a, nd_src) == round_to(b, nd_src):
        return "equal"
    return "last" if abs(a - b) <= 10**-nd_src * (1 + 1e-9) else "different"


def show(key) -> str:
    """A row key for the console (ASCII only)."""
    return str(key).replace("×", "x")


def check_table(table: Table, path: Path, ref_path: Path):
    """(cells compared, cells different, cells equal in the last kept decimal only, lines of detail)
    of one rebuilt CSV against the reference."""
    if not ref_path.exists():
        return 0, 1, 0, [f"  no reference file {ref_path}"]
    reb, pub = read_csv(path), read_csv(ref_path)
    detail, diff, cells, last = [], 0, 0, 0
    with open(path, newline="", encoding="utf-8") as f:
        h_reb = next(csv.reader(f))
    with open(ref_path, newline="", encoding="utf-8") as f:
        h_pub = next(csv.reader(f))
    if h_reb != h_pub:
        diff += 1
        detail.append(f"  columns differ: {h_reb} against {h_pub}")
    key = lambda r: tuple(r.get(k, "") for k in table.key)  # noqa: E731
    pidx = {key(r): r for r in pub}
    order_pub = [key(r) for r in pub]
    left_out = [k for k in order_pub if k not in {key(r) for r in reb} and any(x in LEFT_OUT for x in k)]
    for r in reb:
        p = pidx.get(key(r))
        if p is None:
            diff += 1
            detail.append(f"  row {show(key(r))} is not in the reference")
            continue
        for c in h_reb:
            if c not in p:
                continue
            cells += 1
            v = same(r[c], p[c], c in table.exact, table.nd_src)
            if v == "last":
                last += 1
            elif v == "different":
                diff += 1
                if len(detail) < 12:
                    detail.append(f"  {show(key(r))} {c}: rebuilt {r[c]!r}, published {p[c]!r}")
    missing = [k for k in order_pub if k not in {key(r) for r in reb} and k not in left_out]
    for k in missing:
        diff += 1
        detail.append(f"  row {show(k)} of the reference is not rebuilt")
    common = [k for k in order_pub if k in {key(r) for r in reb}]
    if [key(r) for r in reb if key(r) in pidx] != common:
        diff += 1
        detail.append("  the row order differs from the reference")
    if left_out:
        detail.append(
            f"  {len(left_out)} rows of the reference left out by design (the variants without the "
            f"learned feasibility model)"
        )
    return cells, diff, last, detail


def check_table3(rows, header, ref_path: Path):
    """Table 3 against T2.1a: capacity, half width and Holm-adjusted p value."""
    if not ref_path.exists():
        return 0, 1, 0, [f"  no reference file {ref_path}"]
    pub = {(r["hold"], r["method_code"]): r for r in read_csv(ref_path)}
    cells, diff, detail = 0, 0, []
    for r in rows:
        d = dict(zip(header, [cell(v) for v in r]))
        for _, h in FINAL:
            p = pub.get((h, d["planner"]))
            if p is None or f"{h}_capacity_mean" not in d:
                continue
            for c, exact in (("capacity_mean", False), ("capacity_hw95", False), ("p_holm", True)):
                cells += 1
                a, b = d[f"{h}_{c}"], p[c]
                # Table 3 keeps full floats: compare at the decimals of the published cell
                if same(a, b, exact, 15) != "equal":
                    diff += 1
                    detail.append(f"  {h} {d['planner']} {c}: table 3 {a!r}, published {b!r}")
    return cells, diff, 0, detail


# ====================================================================== main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Build Table 3 and the Online Resource 2 tables from the result files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--results", default=str(RESULTS), help="results folder (paper/results/ or a reproduced one)")
    ap.add_argument("--out", default=str(OUT), help="output folder of the tables")
    ap.add_argument(
        "--check",
        action="store_true",
        help="compare the rebuilt Online Resource 2 tables and Table 3 with the published tables",
    )
    ap.add_argument(
        "--reference", default=str(REFERENCE), help="folder of the published Online Resource 2 CSV files for --check"
    )
    a = ap.parse_args(argv)
    res, out, ref = Path(a.results), Path(a.out), Path(a.reference)
    if not res.is_dir():
        print(f"no results folder {res}")
        return 1
    or2 = out / "online_resource_2"
    built = {}
    t3 = None
    if (res / "final_comparison" / "streams.csv").exists():
        t3 = write_table3(table3(res), out)
        print(f"Table 3: {len(t3[0])} planners, {out / 'table3.csv'}, table3.tex, table3.md")
    else:
        print("Table 3: no final_comparison/streams.csv, not built")
    for folder, fn in BUILDERS:
        if not (res / folder).is_dir():
            print(f"{folder}: no result files, its tables are not built")
            continue
        try:
            tables = fn(res)
        except (FileNotFoundError, KeyError, IndexError, StopIteration) as e:
            print(f"{folder}: the tables could not be built ({type(e).__name__}: {e})")
            continue
        for t in tables:
            save(t, or2)
            built[t.stem] = t
            print(f"{t.stem}: {len(t.rows)} rows")
    print(f"tables written to {out}")
    if not a.check:
        return 0
    print(f"\ncheck against {ref}")
    print(f"{'table':26s} {'cells compared':>15s} {'cells different':>16s} {'last decimal':>13s}")
    total_c = total_d = total_l = 0
    for stem in STEMS:
        if stem not in built:
            print(f"{stem:26s} {'not built':>15s}")
            total_d += 1
            continue
        c, d, n_last, detail = check_table(built[stem], or2 / f"{stem}.csv", ref / f"{stem}.csv")
        total_c, total_d, total_l = total_c + c, total_d + d, total_l + n_last
        print(f"{stem:26s} {c:15d} {d:16d} {n_last:13d}")
        for line in detail:
            print(line)
    if t3 is not None:
        c, d, n_last, detail = check_table3(t3[0], t3[1], ref / "T2_1a_capacity.csv")
        total_c, total_d, total_l = total_c + c, total_d + d, total_l + n_last
        print(f"{'Table 3 (against T2.1a)':26s} {c:15d} {d:16d} {n_last:13d}")
        for line in detail:
            print(line)
    else:
        print("Table 3 not built")
        total_d += 1
    print(f"{'total':26s} {total_c:15d} {total_d:16d} {total_l:13d}")
    if total_l:
        print(
            f"last decimal: {total_l} cells where the published value has more decimals than the result file "
            f"and the two differ by one unit of the last decimal that the result file keeps"
        )
    print(
        "check passed: no rebuilt cell differs from the published tables"
        if total_d == 0
        else "check failed: some cells differ from the published tables"
    )
    return 0 if total_d == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
