"""Figures of the paper and of its Online Resources, drawn from the result files.

    python paper/reproduce.py figures
    python paper/reproduce.py figures --results outputs/final_comparison/results --out outputs/figures_new
    python paper/analysis/make_figures.py --only fig5_final_comparison,F2_1_failures

Every figure is written to --out as a vector PDF (TrueType fonts, pdf.fonttype
42), a PNG preview at 300 dpi and a JSON file with the plotted values and the
source files. --results is a folder with the layout of paper/results/ (one
subfolder per experiment, the CSV files of the analyze.py scripts in
paper/experiments/). A figure whose result files are missing is skipped
with a message.

Figures:
  fig2_holds             Fig. 2: cross-sections of the A320 (also A321neo),
                         737-800 and A220-300 aft holds, from the installed
                         holdfast package.
  fig2_payload_limits    Fig. 2 (a) to (c): the payload chart of the arm, the
                         heaviest bag of a side and a top grip against the half
                         depth of the bag at the grip, and the masses of 4000
                         bags of the training split by grip. Computed with the
                         installed holdfast package, no result files needed.
                         The JSON is fig2_payload_limits_numbers.json.
  fig4_telemetry         Fig. 4: peak joint torque over its limit and the
                         clearance of the arm and the held bag to the ceiling
                         during one executed HALO cycle (cycle_telemetry). The
                         JSON is fig4_telemetry_numbers.json.
  fig5_final_comparison  Fig. 5: capacity of the 12 planners in the four holds.
  fig7b_feasibility      Fig. 7b: feasible candidate slots at levels 1 to 3 for
                         HALO and deepest-bottom-left fill at three stages of a
                         load.
  fig7c_pick_floor       Fig. 7c: capacity of HALO against the pick-floor scale.
  fig7d_failures         Fig. 7d: failed cycles per load by reason, A320 and
                         737-800.
  fig8_components        Fig. 8: paired difference to HALO in capacity of each
                         variant of the component analysis.
  F1_1_training_curves   Online Resource 1, F1.1: training curves and snapshot
                         selection of PCT, GOPT and hierarchical RL.
  F2_1_failures          Online Resource 2, F2.1: failed cycles per load by
                         reason, 12 planners, four holds.
  F2_2_paired_capacity   Online Resource 2, F2.2: capacity per stream of HALO,
                         TSAW and deepest-bottom-left fill, same streams linked.

Capacity is the number of bags placed before the hold-full point (the first of
8 arriving bags in a row that are not placed). Means and 95% intervals are over
the streams (t distribution), see holdfast.sim.measures.

Only numpy, matplotlib, the standard library and the installed holdfast
package are used. The text font is Liberation Sans when it is installed on the
system, else the default font of matplotlib.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import textwrap
import tomllib
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]  # the folder paper/
REPO = PAPER.parent  # the repository root
RESULTS = PAPER / "results"
OUT = REPO / "outputs" / "figures"
COMPONENTS_CONFIG = PAPER / "experiments" / "components" / "config.toml"

# public planner names and labels, in the order of the paper
PLANNERS = [
    ("halo", "HALO"),
    ("far_to_near", "far-to-near"),
    ("deepest_bottom_left", "deepest-bottom-left fill"),
    ("extreme_points", "extreme points"),
    ("ems_best_fit", "EMS best fit"),
    ("heightmap_min", "heightmap minimization"),
    ("ramp_agent_rules", "ramp-agent rules"),
    ("tsaw", "TSAW"),
    ("pct", "PCT"),
    ("gopt", "GOPT"),
    ("hierarchical_rl", "hierarchical RL"),
    ("offline_order_search", "offline order search"),
]
PLANNER_LABEL = dict(PLANNERS)
HOLDS = [("a320_aft", "A320"), ("b737_aft", "737-800"), ("a220_aft", "A220-300"), ("a321_aft", "A321neo")]
HOLD_LABEL = dict(HOLDS)
HOLD_MARKER = {"a320_aft": "o", "b737_aft": "^", "a220_aft": "s", "a321_aft": "D"}

# Okabe-Ito colors
HALO = "#0072B2"
VERMILION = "#D55E00"
GREEN = "#009E73"
ORANGE = "#E69F00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
GRAY = "#999999"
DARK = "#555555"
INK = "#222222"
GRID = "#E6E6E6"

# failure reasons: (column suffix of failed_<reason>, label, color, hatched), in the order of the bars
REASONS = [
    ("no_pick_floor", "No pick floor", PURPLE, False),
    ("headroom", "Headroom", ORANGE, False),
    ("no_arm_plan", "No arm plan", ORANGE, True),
    ("tolerance", "Out of tolerance", SKY, False),
    ("other", "Other", GRAY, False),
]

STAGES = [("p25", "25% of capacity\nplaced"), ("p50", "50% of capacity\nplaced"), ("full", "Stopping\npoint")]
LEVELS = [("L1", "1"), ("L2", "2"), ("L3", "3")]
LEARNED = [("pct", "PCT", PURPLE), ("gopt", "GOPT", SKY), ("hierarchical_rl", "Hierarchical RL", GREEN)]

STYLE = {}


class MissingData(Exception):
    """A result file that a figure needs is not there."""


# ---------------------------------------------------------------------- helpers
def mm(v: float) -> float:
    return v / 25.4


def setup_style() -> str:
    """Matplotlib settings of all figures. Returns the name of the text font."""
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = "Liberation Sans" if "Liberation Sans" in names else plt.rcParams["font.sans-serif"][0]
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [family] + list(plt.rcParams["font.sans-serif"]),
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.minor.width": 0.4,
            "ytick.minor.width": 0.4,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.minor.size": 1.5,
            "ytick.minor.size": 1.5,
            "axes.edgecolor": "#333333",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "hatch.linewidth": 0.7,
            "axes.unicode_minus": True,
        }
    )
    STYLE["font"] = family
    return family


def rel(p) -> str:
    """A path for the JSON files: relative to the repository when inside it."""
    p = Path(p)
    try:
        return p.resolve().relative_to(REPO.resolve()).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        raise MissingData(path)
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x) -> float:
    """A CSV cell as a float, nan for an empty cell."""
    if x is None or str(x).strip() == "":
        return math.nan
    return float(x)


def jnum(x, nd: int = 6):
    """A float for the JSON files: rounded, None for nan."""
    x = float(x)
    return None if math.isnan(x) else round(x, nd)


def rnd(x, nd: int) -> str:
    """x rounded half away from zero to nd decimals, as text."""
    d = Decimal(repr(round(float(x), 9))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    s = f"{d:f}"
    if s.startswith("-") and Decimal(s) == 0:
        s = s[1:]
    return s


def grid(ax, axis="both"):
    ax.grid(True, axis=axis, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name: str, out: Path, meta: dict, json_name: str | None = None, pad: float | None = None) -> dict:
    """Write the PDF, the PNG preview and the JSON file of a figure.

    With pad (inches), the page is cut to the drawn content plus pad on each side.
    """
    out.mkdir(parents=True, exist_ok=True)
    w, h = fig.get_size_inches()
    kw = {} if pad is None else dict(bbox_inches="tight", pad_inches=pad)
    pdf, png = out / f"{name}.pdf", out / f"{name}.png"
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None}, **kw)
    fig.savefig(png, dpi=300, **kw)
    if pad is not None:  # the page size of the PDF, in points
        box = re.search(rb"/MediaBox \[ *0 0 ([\d.]+) ([\d.]+) *\]", pdf.read_bytes())
        w, h = float(box[1]) / 72, float(box[2]) / 72
    plt.close(fig)
    meta = dict(
        figure=name,
        size_mm=[round(w * 25.4, 1), round(h * 25.4, 1)],
        font=f"{STYLE.get('font')}, TrueType in the PDF (pdf.fonttype 42)",
        **meta,
        files=[pdf.name, png.name],
    )
    js = out / (json_name or f"{name}.json")
    js.write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return dict(size_mm=meta["size_mm"], files=[pdf, png, js])


def final_summary(res: Path):
    """Rows of final_comparison/summary.csv by (hold, planner), and the path."""
    path = res / "final_comparison" / "summary.csv"
    by = {}
    for r in read_csv(path):
        key = (r["hold"], r["planner"])
        if key in by:
            print(
                f"  note: {r['hold']} {r['planner']} appears in more than one test set, "
                f"the test set {by[key]['test_set']} is used"
            )
            continue
        by[key] = r
    return by, path


def planners_in(by: dict, holds) -> list[str]:
    """Planners of the paper order that have a row in every given hold."""
    return [p for p, _ in PLANNERS if all((h, p) in by for h in holds)]


def holds_in(keys, order=None) -> list[str]:
    hs = {k[0] for k in keys}
    return [h for h, _ in HOLDS if h in hs and (order is None or h in order)]


# ---------------------------------------------------------------------- Fig. 2
def fig2_holds(res: Path, out: Path) -> dict:
    """Cross-sections of the aft holds, from the installed holdfast package."""
    import importlib.util

    if importlib.util.find_spec("holdfast") is None:
        raise MissingData("the installed holdfast package (pip install -e benchmark_holdfast)")
    from holdfast.hold.specs import HOLDS as SPECS

    # (hold, label, line style, color); the A321neo aft hold has the cross-section of the A320 one
    lines = [
        ("a320_aft", "A320, A321neo", "-", HALO),
        ("b737_aft", "737-800", "--", ORANGE),
        ("a220_aft", "A220-300", ":", GREEN),
    ]
    # the settings of this figure that differ from setup_style
    rc = {
        "font.size": 7,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.edgecolor": "black",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
    }
    values = {}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(mm(66), mm(35.2)))
        for h, lab, ls, colr in lines:
            spec = SPECS[h]
            p = np.asarray(spec.polygon, float)
            p = np.vstack([p, p[:1]])
            ax.plot(p[:, 0], p[:, 1], ls, color=colr, lw=1.4, label=f"{lab}\n{spec.height:.2f} m high")
            values[h] = dict(label=lab, height_m=spec.height, polygon_yz_m=p[:-1].tolist())
        ax.set_aspect("equal")
        ax.set_xlabel("Lateral position (m)")
        ax.set_ylabel("Height (m)")
        ax.set_xlim(-1.7, 1.7)
        ax.set_ylim(-0.05, 1.32)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_xticks([-1.5, -1, -0.5, 0, 0.5, 1, 1.5])
        ax.legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            frameon=False,
            ncol=1,
            handlelength=2.2,
            borderaxespad=0.1,
            labelspacing=0.6,
        )
        meta = dict(
            what="Fig. 2: cross-sections of the aft holds (y lateral, z height above the floor), closed "
            "polygons of holdfast.hold.specs. The A321neo aft hold has the A320 cross-section.",
            colors={lab: colr for _, lab, _, colr in lines},
            sources=["installed holdfast package, holdfast.hold.specs.HOLDS"],
            values=values,
        )
        return save(fig, "fig2_holds", out, meta, pad=0.02)


def fig2_payload_limits(res: Path, out: Path) -> dict:
    """Fig. 2 (a) to (c), computed from the installed holdfast package."""
    import importlib.util

    if importlib.util.find_spec("holdfast") is None:
        raise MissingData("the installed holdfast package (pip install -e benchmark_holdfast)")
    from holdfast.bags.spec import sample_bags
    from holdfast.planners.halo import mass as MS
    from holdfast.robot import payload as PL
    from holdfast.robot import reach as R

    # (a) the payload chart of the arm
    off = np.asarray(PL.CHART_OFFSET, float)
    full = np.asarray(PL.CHART_FULL, float)
    exp = np.asarray(PL.CHART_EXPANDED, float)
    # (b) the heaviest bag of a side grip against the lever (half depth at the grip), plate height 0.28 m,
    # and of a top grip (lever 0.15 m), on the 0.1 kg mass grid of the planner
    half = np.round(np.arange(0.05, 0.4701, 0.005), 3)
    side = np.array([MS.side_limit(float(d), 0.28) for d in half])
    side40 = np.array([MS.side_limit(float(d), 0.40) for d in half])
    mass_grid = np.round(np.arange(0.0, 40.0 + 1e-9, 0.1), 3)
    ok_top = R.payload_rules_table(1, 1.0, 0.0, mass_grid, 0.15)
    top = float(mass_grid[ok_top].max()) if ok_top.any() else 0.0
    legal = 32.0
    # (c) 4000 bags of the training split, split by grip
    bags = sample_bags(np.random.default_rng(0), 4000, "train")
    m = np.array([b.mass for b in bags])
    top_only = np.array([MS.needs_top(b) for b in bags])
    share_side = float(1 - top_only.mean())
    bins = np.arange(0.0, 34.0 + 1e-9, 2.0)

    fig, ax = plt.subplots(1, 3, figsize=(mm(160), mm(48)))
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.235, top=0.90, wspace=0.45)
    a = ax[0]
    a.plot(off, exp, color=ORANGE, ls=(0, (4, 2)), lw=1.4)
    a.plot(off, full, color=ORANGE, ls="-", lw=1.4)
    a.set_xlim(0, 0.8)
    a.set_ylim(0, 40)
    a.set_xlabel("CoG offset from flange (m)")
    a.set_ylabel("Allowed payload (kg)")
    a.text(0.215, 34.0, "expanded curve,\ntool pointing down", fontsize=7, va="top")
    a.text(0.40, 19.5, "full curve", fontsize=7)
    b = ax[1]
    b.axhline(legal, color="0.45", ls=":", lw=1.0)
    b.plot(half, np.full_like(half, top), color=HALO, lw=1.4)
    b.plot(half, side, color=ORANGE, lw=1.4)
    b.set_xlim(0.05, 0.47)
    b.set_ylim(0, 40)
    b.set_xlabel("Bag half depth at the grip (m)")
    b.set_ylabel("Heaviest bag (kg)")
    b.text(0.465, legal + 1.0, f"legal bag limit {legal:.0f} kg", fontsize=7, ha="right", color="0.3")
    b.text(0.465, top - 3.8, f"top grip {top:.1f} kg", fontsize=7, ha="right", color=HALO)
    b.text(0.20, 18.0, "side grip", fontsize=7, color="#8a5a00")
    c = ax[2]
    c.hist(
        [m[~top_only], m[top_only]], bins=bins, stacked=True, color=[GREEN, ORANGE], edgecolor="white", linewidth=0.5
    )
    for patch in c.patches[len(c.patches) // 2 :]:
        patch.set_hatch("////")
        patch.set_edgecolor("white")
    c.set_xlim(0, 34)
    c.set_xlabel("Bag mass (kg)")
    c.set_ylabel("Bags (of 4000)")
    hmax = max(p.get_y() + p.get_height() for p in c.patches)
    c.set_ylim(0, 1.32 * hmax)  # room for the two labels over the bars
    ytop = c.get_ylim()[1]
    c.text(0.6, ytop * 0.97, f"side grip\npossible, {100 * share_side:.0f}%", fontsize=7, va="top", color="#00664a")
    c.text(
        33.4,
        ytop * 0.97,
        f"top grip\nonly, {100 * (1 - share_side):.0f}%",
        fontsize=7,
        va="top",
        ha="right",
        color="#8a5a00",
    )
    for axx, lab in zip(ax, "abc"):
        axx.text(
            -0.30, 1.03, f"({lab})", transform=axx.transAxes, fontsize=8, fontweight="bold", ha="left", va="bottom"
        )
    nums = dict(
        source=dict(
            a="holdfast.robot.payload CHART_OFFSET, CHART_FULL, CHART_EXPANDED "
            "(holdfast/robot/data/ur30_payload_chart.csv)",
            b="holdfast.planners.halo.mass.side_limit(lever, plate_h=0.28), top grip: the largest mass of "
            "the 0.1 kg grid that passes holdfast.robot.reach.payload_rules_table(1, 1.0, 0.0, mass, 0.15)",
            c="holdfast.bags.spec.sample_bags(numpy.random.default_rng(0), 4000, 'train'), "
            "holdfast.planners.halo.mass.needs_top",
        ),
        a=dict(offset_m=off.tolist(), full_kg=full.tolist(), expanded_kg=exp.tolist()),
        b=dict(
            half_depth_m=half.tolist(),
            side_kg=side.tolist(),
            top_kg=top,
            legal_kg=legal,
            side_at_0_06=float(MS.side_limit(0.06, 0.28)),
            side_at_0_46=float(MS.side_limit(0.46, 0.28)),
            side_same_with_plate_h_0_40=bool(np.allclose(side, side40)),
        ),
        c=dict(
            n=4000,
            seed=0,
            split="train",
            share_side_possible=round(share_side, 4),
            share_top_only=round(1 - share_side, 4),
            mass_min=float(m.min()),
            mass_max=float(m.max()),
            bins_kg=bins.tolist(),
            counts_side=np.histogram(m[~top_only], bins)[0].tolist(),
            counts_top=np.histogram(m[top_only], bins)[0].tolist(),
        ),
        checks=dict(
            top_30_5=abs(top - 30.5) < 1e-9,
            side_about_20_to_10=[float(side[0]), float(side[-1])],
            split_53_47=[round(100 * share_side), round(100 * (1 - share_side))],
        ),
        printed_size_mm=[160, 48],
        text_pt=8,
        tick_pt=7,
    )
    meta = dict(
        what="Fig. 2 (a) the payload chart of the arm (full and expanded curve), (b) the heaviest bag of a "
        "side grip and of a top grip against the half depth of the bag at the grip, with the legal bag "
        "limit, (c) the masses of 4000 bags of the training split, split into bags that a side grip "
        "may hold and bags that need a top grip.",
        colors={
            "payload chart and side grip": ORANGE,
            "top grip": HALO,
            "legal limit": "gray 0.45",
            "side grip possible": GREEN,
            "top grip only": ORANGE + " with white hatch",
        },
        sources=["installed holdfast package, see source"],
        **nums,
    )
    return save(fig, "fig2_payload_limits", out, meta, json_name="fig2_payload_limits_numbers.json")


# ---------------------------------------------------------------------- Fig. 4
# cycle time (s) of the moments shown in the rendered panels (a) to (d) of Fig. 4
FIG4_MOMENTS = {"a": 16.678, "b": 25.324, "c": 34.324, "d": 48.2}


def interval(t: np.ndarray, mask: np.ndarray) -> list[float]:
    """First and last time of the one contiguous run where mask is true."""
    idx = np.flatnonzero(mask)
    if not len(idx) or not (np.diff(idx) == 1).all():
        raise ValueError("expected one contiguous interval")
    return [float(t[idx[0]]), float(t[idx[-1]])]


def fig4_telemetry(res: Path, out: Path) -> dict:
    """Peak joint torque and ceiling clearance during one executed HALO cycle."""
    base = res / "cycle_telemetry"
    path, spath = base / "telemetry_cycle.csv", base / "telemetry_summary.json"
    rows = read_csv(path)
    if not spath.exists():
        raise MissingData(spath)
    js = json.loads(spath.read_text(encoding="utf-8"))
    col = {k: np.array([num(r[k]) for r in rows]) for k in rows[0] if k != "arm_closest_geom"}
    t = col["t"]
    held, carried = col["held"] == 1, col["full_weight_carried"] == 1
    c0, c1 = interval(t, carried)
    h0, h1 = interval(t, held)

    def first_min(x, mask):
        return int(np.argmin(np.where(mask & ~np.isnan(x), x, np.inf)))

    tq = col["torque_ratio_max"]
    i_tq = int(np.argmax(tq))
    i_arm = first_min(col["arm_ceiling_clearance"], np.ones(len(t), bool))
    i_bag = first_min(col["bag_ceiling_clearance"], held)
    i_pm = first_min(col["pull_margin"], carried)
    i_slip = int(np.nanargmax(col["slip_m"]))
    nums = {
        "load": js["load"],
        "bag": js["bag"],
        "bag_kind": js["kind"],
        "bag_mass_kg": js["mass_kg"],
        "samples": len(t),
        "sample_step_s": float(np.median(np.diff(t))),
        "peak_torque_ratio": float(tq[i_tq]),
        "peak_torque_time_s": float(t[i_tq]),
        "peak_torque_joint": int(col["torque_ratio_joint"][i_tq]),
        "samples_over_limit": int(np.nansum(col["over_limit"])),
        "min_arm_ceiling_clearance_m": float(col["arm_ceiling_clearance"][i_arm]),
        "min_arm_ceiling_clearance_time_s": float(t[i_arm]),
        "min_bag_ceiling_clearance_while_held_m": float(col["bag_ceiling_clearance"][i_bag]),
        "min_bag_ceiling_clearance_while_held_time_s": float(t[i_bag]),
        "max_slip_m": float(col["slip_m"][i_slip]),
        "max_slip_time_s": float(t[i_slip]),
        "min_pull_margin_while_carried": float(col["pull_margin"][i_pm]),
        "min_pull_margin_while_carried_time_s": float(t[i_pm]),
        "carry_interval_s": [c0, c1],
        "held_interval_s": [h0, h1],
    }
    checks = {
        "peak_torque_equals_summary": abs(nums["peak_torque_ratio"] - js["torque_ratio_max"]) <= 1e-9,
        "peak_torque_0_755": abs(nums["peak_torque_ratio"] - 0.755) <= 0.0005,
        "min_arm_clearance_equals_summary": abs(nums["min_arm_ceiling_clearance_m"] - js["min_arm_ceiling_clearance_m"])
        <= 1e-9,
        "min_arm_clearance_66_mm": abs(nums["min_arm_ceiling_clearance_m"] * 1000 - 66) <= 0.5,
        "min_bag_clearance_held_equals_summary": abs(
            nums["min_bag_ceiling_clearance_while_held_m"] - js["min_bag_ceiling_clearance_m"]
        )
        <= 1e-9,
        "max_slip_equals_summary": abs(nums["max_slip_m"] - js["max_slip_m"]) <= 1e-9,
        "min_pull_margin_carried_equals_summary": abs(
            nums["min_pull_margin_while_carried"] - js["min_pull_margin_carried"]
        )
        <= 1e-9,
    }

    # the settings of this figure that differ from setup_style
    rc = {
        "axes.edgecolor": "black",
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "axes.labelpad": 2.0,
        "lines.linewidth": 1.0,
    }
    with plt.rc_context(rc):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(mm(160), mm(36)), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.06)
        for ax in (a1, a2):
            ax.axvspan(c0, c1, color="0.9", lw=0, zorder=0)
            for k, tf in FIG4_MOMENTS.items():
                ax.axvline(tf, color="0.35", lw=0.6, ls=(0, (1, 1.5)), zorder=1)
                ax.text(
                    tf,
                    1.0,
                    k,
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    fontweight="bold",
                    clip_on=False,
                )
            ax.set_xlim(0, t[-1])
            ax.set_xlabel("Time (s)")
            ax.xaxis.set_major_locator(plt.MultipleLocator(10))

        a1.plot(t, tq, color=HALO, lw=1.0, zorder=3)
        a1.axhline(1.0, color="0.25", lw=0.7, ls=(0, (4, 2)), zorder=2)
        a1.text(t[-1] * 0.99, 1.0 - 0.03, "limit", ha="right", va="top", fontsize=7)
        a1.text((c0 + c1) / 2, 1.0 - 0.03, "bag carried", ha="center", va="top", fontsize=7)
        pk_t, pk = nums["peak_torque_time_s"], nums["peak_torque_ratio"]
        a1.plot(pk_t, pk, "o", ms=3.4, mfc="white", mec=HALO, mew=0.8, zorder=4)
        a1.annotate(
            f"{pk:.2f}", (pk_t, pk), xytext=(-4, 3), textcoords="offset points", ha="right", va="bottom", fontsize=7
        )
        a1.set_ylim(0, 1.1)
        a1.yaxis.set_major_locator(plt.MultipleLocator(0.25))
        a1.set_ylabel("Peak joint torque / limit")

        arm_mm = col["arm_ceiling_clearance"] * 1000
        bag_mm = np.where(held, col["bag_ceiling_clearance"] * 1000, np.nan)  # only while held
        a2.plot(t, arm_mm, color=HALO, lw=1.0, ls="-", zorder=3)
        a2.plot(t, bag_mm, color=ORANGE, lw=1.0, ls=(0, (4, 1.6)), zorder=3)
        am_t, am = nums["min_arm_ceiling_clearance_time_s"], nums["min_arm_ceiling_clearance_m"] * 1000
        a2.plot(am_t, am, "o", ms=3.4, mfc="white", mec=HALO, mew=0.8, zorder=4)
        a2.annotate(
            f"{am:.0f} mm", (am_t, am), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=7
        )
        a2.set_ylim(0, 800)
        a2.yaxis.set_major_locator(plt.MultipleLocator(200))
        a2.set_ylabel("Clearance to ceiling (mm)")
        a2.text(40.5, 115, "arm", ha="left", va="bottom", fontsize=7)
        a2.text(35.2, 440, "held bag", ha="left", va="center", fontsize=7)
        meta = dict(
            what="Fig. 4: telemetry of one executed HALO cycle (A320 aft, stream 100, bag 16). Left: the largest "
            "ratio of joint torque to its limit over the joints. Right: clearance of the arm and of the held "
            "bag to the ceiling. Gray band: the bag is carried with its full weight. Dotted lines: the moments "
            "of the rendered panels (a) to (d).",
            colors={"torque, arm": HALO, "held bag": ORANGE, "carried": "gray 0.9", "limit": "gray 0.25"},
            moments_s=FIG4_MOMENTS,
            sources=[rel(path), rel(spath)],
            **nums,
            checks=checks,
        )
        return save(fig, "fig4_telemetry", out, meta, json_name="fig4_telemetry_numbers.json", pad=0.02)


# ---------------------------------------------------------------------- Fig. 5
def fig5_final_comparison(res: Path, out: Path) -> dict:
    """Capacity of the 12 planners, one panel per hold."""
    by, path = final_summary(res)
    holds = holds_in(by)
    if not holds:
        raise MissingData(path)
    planners = [p for p, _ in PLANNERS if any((h, p) in by for h in holds)]
    y = np.arange(len(planners))[::-1]
    fig, axs = plt.subplots(1, len(holds), figsize=(mm(170), mm(78)), sharey=True, squeeze=False)
    axs = axs[0]
    fig.subplots_adjust(left=0.205, right=0.99, bottom=0.135, top=0.80, wspace=0.12)
    values = {}
    for ax, h in zip(axs, holds):
        values[h] = {}
        n = sorted({int(by[(h, p)]["streams"]) for p in planners if (h, p) in by})
        for yy, p in zip(y, planners):
            r = by.get((h, p))
            if r is None:
                continue
            mu, hw = num(r["placed_mean"]), num(r["placed_ci"])
            col = HALO if p == "halo" else DARK
            ax.errorbar(
                [mu],
                [yy],
                xerr=[[hw], [hw]],
                fmt="o",
                ms=3.6 if p == "halo" else 3.0,
                color=col,
                mfc=col,
                mec="white",
                mew=0.4,
                elinewidth=0.9,
                capsize=0,
                zorder=3,
            )
            values[h][p] = dict(
                mean=jnum(mu),
                hw95=jnum(hw),
                test_set=r["test_set"],
                streams=int(r["streams"]),
                repeats=int(r["repeats"]),
            )
        if (h, "halo") in by:
            ax.axvline(num(by[(h, "halo")]["placed_mean"]), color=HALO, lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.set_title(
            f"{HOLD_LABEL[h]}\n{'/'.join(str(v) for v in n)} streams", loc="left", fontsize=8, pad=3, linespacing=1.1
        )
        ax.margins(x=0.08)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10], integer=True))
        grid(ax, "x")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels([PLANNER_LABEL[p] for p in planners])
    axs[0].set_ylim(-0.6, len(planners) - 0.4)
    x0, x1 = axs[0].get_position().x0, axs[-1].get_position().x1
    fig.text((x0 + x1) / 2, 0.015, "Capacity (bags placed before the hold-full point)", ha="center", va="bottom")
    hs = [
        Line2D(
            [],
            [],
            color=DARK,
            marker="o",
            ms=3.0,
            mec="white",
            mew=0.4,
            lw=0.9,
            label="Mean and 95% confidence interval over streams",
        ),
        Line2D([], [], color=HALO, marker="o", ms=3.6, mec="white", mew=0.4, lw=0.9, label="HALO"),
        Line2D([], [], color=HALO, lw=0.7, ls=(0, (3, 2)), label="HALO mean"),
    ]
    fig.legend(handles=hs, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=1.8)
    meta = dict(
        what="Capacity of the 12 planners of the final comparison in each hold: mean over the streams "
        "(each stream the mean of its repeats) with the 95% t confidence interval. The dashed line "
        "marks the HALO mean.",
        columns="placed_mean, placed_ci",
        sources=[rel(path)],
        values=values,
    )
    return save(fig, "fig5_final_comparison", out, meta)


# ---------------------------------------------------------------------- Fig. 7b
def fig7b_feasibility(res: Path, out: Path) -> dict:
    """Feasible slots at levels 1 to 3, HALO and deepest-bottom-left fill, three stages, per hold."""
    path = res / "feasibility" / "level_table.csv"
    rows = read_csv(path)
    by = {(r["hold"], r["planner"], r["stage"], r["level"]): r for r in rows}
    holds = holds_in(by)
    if not holds:
        raise MissingData(path)
    pls = [("halo", "HALO", HALO), ("deepest_bottom_left", "deepest-bottom-left fill", GRAY)]
    gap, bw = 3.7, 0.36
    xs = {(s, lv): g * gap + j for g, (s, _) in enumerate(STAGES) for j, (lv, _) in enumerate(LEVELS)}
    fig, axs = plt.subplots(2, len(holds), figsize=(mm(170), mm(100)), sharex=True, squeeze=False)
    fig.subplots_adjust(left=0.095, right=0.99, bottom=0.19, top=0.90, wspace=0.16, hspace=0.16)
    floor = 3.0
    vmax = max(
        [
            num(r["mean_feasible"])
            + (num(r["mean_feasible_hw"]) if not math.isnan(num(r["mean_feasible_hw"])) else 0.0)
            for r in rows
        ]
        + [10.0]
    )
    values = {}
    for col, h in enumerate(holds):
        top_ax, bot_ax = axs[0][col], axs[1][col]
        values[h] = {}
        for k, (p, lab, colr) in enumerate(pls):
            values[h][p] = {}
            dx = (k - 0.5) * (bw + 0.02)
            for (s, lv), x in xs.items():
                r = by.get((h, p, s, lv))
                if r is None:
                    continue
                mu, hw, share = num(r["mean_feasible"]), num(r["mean_feasible_hw"]), num(r["share_any"])
                lo = max(mu - hw, floor) if not math.isnan(hw) else mu
                hi = mu + hw if not math.isnan(hw) else mu
                top_ax.bar(x + dx, mu - floor, bottom=floor, width=bw, color=colr, edgecolor="none", zorder=2)
                if not math.isnan(hw):
                    top_ax.plot([x + dx, x + dx], [lo, hi], color=INK, lw=0.6, zorder=3, solid_capstyle="butt")
                bot_ax.bar(x + dx, 100 * share, width=bw, color=colr, edgecolor="none", zorder=2)
                values[h][p][f"{s}_{lv}"] = dict(
                    mean_feasible=jnum(mu, 3),
                    hw95=jnum(hw, 3),
                    share_any=jnum(share, 4),
                    loads=int(r["loads"]),
                    probes=int(r["probes"]),
                    hw95_lower_end_clipped_at_axis=bool(not math.isnan(hw) and mu - hw < floor),
                )
        top_ax.set_yscale("log")
        decade = 10 ** math.floor(math.log10(vmax))
        top_ax.set_ylim(floor, 2.5 * decade if vmax < 2.5 * decade else 10 * decade)
        top_ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        top_ax.yaxis.set_minor_formatter(NullFormatter())
        bot_ax.set_ylim(0, 105)
        bot_ax.set_yticks([0, 25, 50, 75, 100])
        for ax in (top_ax, bot_ax):
            grid(ax, "y")
            ax.tick_params(axis="x", length=0)
        top_ax.set_title(HOLD_LABEL[h], loc="left", fontsize=8, pad=3)
        bot_ax.set_xticks([xs[k] for k in xs])
        bot_ax.set_xticklabels([dict(LEVELS)[lv] for (_, lv) in xs])
        for g, (s, slab) in enumerate(STAGES):
            bot_ax.text(
                g * gap + 1, -0.14, slab, transform=bot_ax.get_xaxis_transform(), ha="center", va="top", fontsize=7
            )
        if col == 0:
            top_ax.set_ylabel("Feasible slots per probe")
            bot_ax.set_ylabel("Probes with a\nfeasible slot (%)")
    axs[1][0].set_xlim(-0.7, 2 * gap + 2.7)
    fig.text(
        0.5,
        0.012,
        "Feasibility level: 1 geometry, 2 robot capability, 3 operation. Bars grouped by the stage of the load.",
        ha="center",
        va="bottom",
        fontsize=7,
    )
    hs = [Patch(facecolor=c, edgecolor="none", label=lab) for _, lab, c in pls]
    hs.append(Line2D([], [], color=INK, lw=0.6, label="95% confidence interval over loads"))
    fig.legend(handles=hs, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=1.8)
    meta = dict(
        what="Candidate slots of five probe bags at saved states of executed loads (no physics). Top: mean "
        "number of feasible slots per probe at each feasibility level (log scale, 95% t interval over "
        "the loads, lower ends below the axis are cut at the axis). Bottom: share of probes (state x "
        "probe) with at least one feasible slot. Stages: after 25% and 50% of the capacity of the load "
        "was placed, and at the stopping point (hold-full point). Levels: 1 geometry, 2 robot "
        "capability, 3 operation.",
        columns="mean_feasible, mean_feasible_hw, share_any",
        log_axis_floor=floor,
        sources=[rel(path)],
        values=values,
    )
    return save(fig, "fig7b_feasibility", out, meta)


# ---------------------------------------------------------------------- Fig. 7c
def fig7c_pick_floor(res: Path, out: Path) -> dict:
    """Capacity of HALO against the pick-floor scale, one panel per hold."""
    path = res / "pick_floor" / "summary.csv"
    rows = read_csv(path)
    holds = holds_in([(r["hold"],) for r in rows])
    if not holds:
        raise MissingData(path)
    fig, axs = plt.subplots(1, len(holds), figsize=(mm(85), mm(55)), sharey=True, squeeze=False)
    axs = axs[0]
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.20, top=0.80, wspace=0.12)
    values = {}
    for ax, h in zip(axs, holds):
        rr = sorted((r for r in rows if r["hold"] == h), key=lambda r: num(r["pick_floor_scale"]))
        sc = np.array([num(r["pick_floor_scale"]) for r in rr])
        mu = np.array([num(r["placed_mean"]) for r in rr])
        hw = np.array([num(r["placed_ci"]) for r in rr])
        ax.axvline(1.0, color="#BBBBBB", lw=0.6, ls=(0, (2, 2)), zorder=1)
        ax.errorbar(
            sc,
            mu,
            yerr=hw,
            fmt="-o",
            color=HALO,
            ms=3.5,
            mec="white",
            mew=0.4,
            lw=1.0,
            elinewidth=0.9,
            capsize=0,
            zorder=3,
        )
        n = sorted({int(r["streams"]) for r in rr})
        ax.set_title(f"{HOLD_LABEL[h]}, {'/'.join(str(v) for v in n)} streams", loc="left", fontsize=8, pad=3)
        ax.set_xticks(sc)
        ax.set_xticklabels([f"{s:.1f}" for s in sc])
        ax.set_xlim(sc.min() - 0.12, sc.max() + 0.12)
        grid(ax, "y")
        values[h] = {
            f"{s:.1f}": dict(mean=jnum(a), hw95=jnum(b), streams=int(r["streams"]), repeats=int(r["repeats"]))
            for s, a, b, r in zip(sc, mu, hw, rr)
        }
    axs[0].set_ylabel("Capacity (bags)")
    x0, x1 = axs[0].get_position().x0, axs[-1].get_position().x1
    fig.text((x0 + x1) / 2, 0.02, "Pick-floor scale (1.0 as built, dashed line)", ha="center", va="bottom")
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=HALO,
                marker="o",
                ms=3.5,
                mec="white",
                mew=0.4,
                lw=1.0,
                label="HALO: mean and 95% confidence interval",
            )
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        handlelength=2.0,
    )
    meta = dict(
        what="Capacity of HALO when the free floor that the executor needs in front of the robot base at "
        "the pick is scaled by 0.6 to 1.2 (1.0 as built). Mean over the streams with the 95% t "
        "confidence interval.",
        columns="pick_floor_scale, placed_mean, placed_ci",
        sources=[rel(path)],
        values=values,
    )
    return save(fig, "fig7c_pick_floor", out, meta)


# ---------------------------------------------------------------------- failures (Fig. 7d and F2.1)
def failure_bars(ax, by: dict, h: str, planners: list[str]) -> dict:
    """Stacked horizontal bars of the failed cycles per load by reason. Returns the plotted values."""
    y = np.arange(len(planners))[::-1]
    left = np.zeros(len(planners))
    vals = {}
    loads = np.array([int(by[(h, p)]["streams"]) * int(by[(h, p)]["repeats"]) for p in planners], float)
    for key, _, colr, hatched in REASONS:
        v = np.array([num(by[(h, p)][f"failed_{key}"]) for p in planners]) / loads
        kw = dict(color=colr, edgecolor="white", linewidth=0.5, height=0.72, zorder=2)
        if hatched:
            kw.update(hatch="//////", hatchcolor="white")
        ax.barh(y, v, left=left, **kw)
        left = left + v
        vals[key] = {p: jnum(x) for p, x in zip(planners, v)}
    vals["total"] = {p: jnum(x) for p, x in zip(planners, left)}
    vals["loads"] = {p: int(x) for p, x in zip(planners, loads)}
    ax.set_yticks(y)
    ax.set_yticklabels([PLANNER_LABEL[p] for p in planners])
    ax.set_ylim(-0.6, len(planners) - 0.4)
    grid(ax, "x")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    return vals


def reason_handles():
    hs = []
    for key, lab, colr, hatched in REASONS:
        kw = dict(facecolor=colr, edgecolor="white", linewidth=0.5, label=lab)
        if hatched:
            kw.update(hatch="//////", hatchcolor="white")
        hs.append(Patch(**kw))
    return hs


def failures_figure(res, out, name, holds_wanted, size, adjust, ncols, xlabel, what) -> dict:
    by, path = final_summary(res)
    holds = holds_in(by, holds_wanted)
    if not holds:
        raise MissingData(path)
    planners = planners_in(by, holds)
    nrows = math.ceil(len(holds) / ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(mm(size[0]), mm(size[1])), sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(**adjust)
    values, xmax = {}, 0.0
    for ax, h in zip(axs.flat, holds):
        values[h] = failure_bars(ax, by, h, planners)
        xmax = max(xmax, max(values[h]["total"].values()))
        r = by[(h, "halo")] if (h, "halo") in by else by[(h, planners[0])]
        ax.set_title(
            f"{HOLD_LABEL[h]}, {int(r['streams'])} streams × {int(r['repeats'])} repeats", loc="left", fontsize=8, pad=3
        )
    for i, ax in enumerate(axs.flat):
        if i >= len(holds):
            ax.set_visible(False)
        elif i + ncols >= len(holds):
            ax.xaxis.set_tick_params(labelbottom=True)  # no visible panel below this one
        ax.set_xlim(0, math.ceil(xmax + 0.5))
    x0, x1 = axs[-1][0].get_position().x0, axs[-1][-1].get_position().x1
    fig.text((x0 + x1) / 2, 0.012, xlabel, ha="center", va="bottom", fontsize=8)
    fig.legend(
        handles=reason_handles(),
        loc="upper center",
        ncol=5,
        bbox_to_anchor=(0.5, 0.995),
        handlelength=2.2,
        handleheight=1.1,
        columnspacing=1.6,
    )
    meta = dict(
        what=what,
        columns="failed_<reason>, streams, repeats",
        colors={lab: colr + (" with white hatch" if hat else "") for _, lab, colr, hat in REASONS},
        sources=[rel(path)],
        values=values,
    )
    return save(fig, name, out, meta)


def fig7d_failures(res: Path, out: Path) -> dict:
    return failures_figure(
        res,
        out,
        "fig7d_failures",
        ["a320_aft", "b737_aft"],
        (170, 70),
        dict(left=0.205, right=0.985, top=0.83, bottom=0.15, wspace=0.11),
        2,
        "Failed cycles per load, up to the stopping point",
        "Failed cycles (planned bags that were not placed) before the stopping point, by reason, summed over all "
        "loads of the hold (streams x repeats) and divided by the number of loads. Final comparison, A320 and "
        "737-800.",
    )


def F2_1_failures(res: Path, out: Path) -> dict:
    return failures_figure(
        res,
        out,
        "F2_1_failures",
        None,
        (160, 118),
        dict(left=0.215, right=0.985, top=0.885, bottom=0.085, wspace=0.07, hspace=0.16),
        2,
        "Failed attempts per load, up to the stopping point",
        "Online Resource 2, F2.1. Failed placement attempts (planned bags that were not placed) before the "
        "stopping point, by reason, summed over all loads of the hold (streams x repeats) and divided by the "
        "number of loads. All 12 planners of the final comparison, four holds.",
    )


# ---------------------------------------------------------------------- Fig. 8
def fig8_components(res: Path, out: Path) -> dict:
    """Paired difference to HALO in capacity of each variant of the component analysis."""
    path = res / "components" / "summary.csv"
    rows = read_csv(path)
    by = {(r["hold"], r["planner"]): r for r in rows}
    holds = holds_in(by)
    if not holds:
        raise MissingData(path)
    labels, bases = {}, {}
    if COMPONENTS_CONFIG.exists():
        with open(COMPONENTS_CONFIG, "rb") as f:
            cfg = tomllib.load(f)["variants"]
        labels = {k: v.get("label", k) for k, v in cfg.items()}
        bases = {k: v.get("base", "halo") for k, v in cfg.items()}
        order = list(cfg)
    else:
        order = []
    found = []
    for r in rows:
        if r["planner"] not in found:
            found.append(r["planner"])
    variants = [v for v in order if v in found and v != "halo"] + [v for v in found if v not in order and v != "halo"]
    variants.sort(key=lambda v: bases.get(v, "halo") != "halo")  # HALO variants first
    y = np.arange(len(variants))[::-1].astype(float)
    fig, axs = plt.subplots(1, len(holds), figsize=(mm(170), mm(82)), sharey=True, squeeze=False)
    axs = axs[0]
    fig.subplots_adjust(left=0.33, right=0.985, bottom=0.13, top=0.83, wspace=0.10)
    values = {}
    for ax, h in zip(axs, holds):
        values[h] = {}
        ax.axvline(0.0, color="#333333", lw=0.7, zorder=1)
        for yy, v in zip(y, variants):
            r = by.get((h, v))
            if r is None:
                continue
            d, hw = num(r["d_placed_mean"]), num(r["d_placed_ci"])
            colr = HALO if bases.get(v, "halo") == "halo" else "#777777"
            ax.errorbar(
                [d],
                [yy],
                xerr=[[0 if math.isnan(hw) else hw], [0 if math.isnan(hw) else hw]],
                fmt="o",
                ms=3.4,
                color=colr,
                mfc=colr,
                mec="white",
                mew=0.4,
                elinewidth=0.9,
                capsize=0,
                zorder=3,
            )
            values[h][v] = dict(
                diff_mean=jnum(d),
                diff_hw95=jnum(hw),
                capacity_mean=jnum(num(r["placed_mean"])),
                capacity_hw95=jnum(num(r["placed_ci"])),
                streams=int(r["streams"]),
                repeats=int(r["repeats"]),
            )
        n_halo = [i for i, v in enumerate(variants) if bases.get(v, "halo") == "halo"]
        if n_halo and len(n_halo) < len(variants):
            ax.axhline(y[n_halo[-1]] - 0.5, color="#BBBBBB", lw=0.5, zorder=1)
        ref = by.get((h, "halo"))
        cap = f"\nHALO capacity {rnd(num(ref['placed_mean']), 1)} bags" if ref else ""
        n = sorted({int(by[(h, v)]["streams"]) for v in variants if (h, v) in by})
        ax.set_title(
            f"{HOLD_LABEL[h]}, {'/'.join(str(x) for x in n)} streams{cap}",
            loc="left",
            fontsize=8,
            pad=3,
            linespacing=1.1,
        )
        lim = max(
            [
                abs(num(by[(h, v)]["d_placed_mean"])) + num(by[(h, v)]["d_placed_ci"])
                for v in variants
                if (h, v) in by and not math.isnan(num(by[(h, v)]["d_placed_ci"]))
            ]
            + [1.0]
        )
        ax.set_xlim(-1.08 * lim, 1.08 * lim)
        grid(ax, "x")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    lim = max(abs(a) for ax in axs for a in ax.get_xlim())
    for ax in axs:
        ax.set_xlim(-lim, lim)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels([textwrap.fill(labels.get(v, v), 40) for v in variants], linespacing=1.0)
    axs[0].set_ylim(-0.6, len(variants) - 0.4)
    x0, x1 = axs[0].get_position().x0, axs[-1].get_position().x1
    fig.text(
        (x0 + x1) / 2,
        0.015,
        "Difference to HALO in capacity (bags, paired on the same streams)",
        ha="center",
        va="bottom",
    )
    hs = [
        Line2D(
            [],
            [],
            color=HALO,
            marker="o",
            ms=3.4,
            mec="white",
            mew=0.4,
            lw=0.9,
            label="HALO variant, mean and 95% confidence interval",
        ),
        Line2D([], [], color="#777777", marker="o", ms=3.4, mec="white", mew=0.4, lw=0.9, label="Another planner"),
        Line2D([], [], color="#333333", lw=0.7, label="HALO (zero difference)"),
    ]
    fig.legend(handles=hs, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=2.0, columnspacing=1.8)
    meta = dict(
        what="Component analysis: for each variant, the paired difference to HALO in capacity on the same "
        "streams (variant minus HALO), mean and 95% t confidence interval over the streams. Labels "
        "from paper/experiments/components/config.toml.",
        columns="d_placed_mean, d_placed_ci (placed_mean, placed_ci in the JSON only)",
        labels={v: labels.get(v, v) for v in variants},
        sources=[rel(path), rel(COMPONENTS_CONFIG)],
        values=values,
    )
    return save(fig, "fig8_components", out, meta)


# ---------------------------------------------------------------------- F1.1
def F1_1_training_curves(res: Path, out: Path) -> dict:
    """Training curves of PCT, GOPT and hierarchical RL with the scored snapshots."""
    base = res / "policy_training"
    fig, axes = plt.subplots(1, 3, figsize=(mm(160), mm(58)), sharey=True)
    values, sources, seeds = {}, [], set()
    for ax, (p, label, colr) in zip(axes, LEARNED):
        log, sel_path = base / p / "train_log.csv", base / p / "selection.json"
        rows = read_csv(log)
        if not sel_path.exists():
            raise MissingData(sel_path)
        sel = json.loads(sel_path.read_text(encoding="utf-8"))
        seeds.update(int(s) for s in sel.get("seeds", []))
        sources += [rel(log), rel(sel_path)]
        steps, fill, skipped = [], [], 0
        for r in rows:
            if str(r.get("ep_fill_mean", "")).strip() == "":
                skipped += 1  # no finished episode in this row (the first row after a resume)
                continue
            steps.append(int(float(r["steps"])))
            fill.append(float(r["ep_fill_mean"]))
        ratios = {int(float(r["steps"])) / int(float(r["updates"])) for r in rows if int(float(r["updates"])) > 0}
        per_update = int(ratios.pop()) if len(ratios) == 1 else None
        snaps = []
        for ck, sc in sel["all"].items():
            tag = ck.split("_")[1].split(".")[0]
            if tag[0] == "s":
                step = int(tag[1:])
            elif per_update:
                step = int(tag[1:]) * per_update
            else:
                continue
            snaps.append(dict(snapshot=ck, step=step, score=float(sc), selected=ck == sel["best"]))
        ax.plot([s / 1000 for s in steps], fill, color=colr, lw=0.8, solid_joinstyle="round", zorder=2)
        for sn in snaps:
            ax.plot(sn["step"] / 1000, sn["score"], marker="o", ms=7.0, mew=0, mfc="white", zorder=3)
            ax.plot(
                sn["step"] / 1000,
                sn["score"],
                marker="o",
                ms=4.5,
                mew=1.0,
                zorder=4,
                mfc=colr if sn["selected"] else "white",
                mec=INK if sn["selected"] else colr,
            )
        for sn in snaps:
            if sn["selected"]:
                ax.annotate(
                    "selected",
                    xy=(sn["step"] / 1000, sn["score"]),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color=INK,
                    zorder=5,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.9),
                )
        ax.set_title(label, loc="left", fontweight="bold", pad=4)
        xmax = max([steps[-1] if steps else 1] + [sn["step"] for sn in snaps])
        ax.set_xlim(0, xmax / 1000 * 1.03)
        grid(ax)
        ax.set_xlabel("Environment steps (thousands)")
        values[p] = dict(
            rows_used=len(steps),
            rows_without_fill=skipped,
            steps_per_update=per_update,
            last_step=steps[-1] if steps else None,
            fill_first=fill[0] if fill else None,
            fill_last=fill[-1] if fill else None,
            fill_max=max(fill) if fill else None,
            snapshots=snaps,
            selection_K=sel.get("K", 0),
            curve=dict(steps=steps, fill=fill),
        )
    axes[0].set_ylabel("Fill (volume share)")
    axes[0].set_ylim(0, 0.36)
    s = sorted(seeds)
    stxt = (
        f"streams {s[0]} to {s[-1]}"
        if s and s == list(range(s[0], s[-1] + 1))
        else "streams " + ", ".join(str(v) for v in s)
    )
    hs = [
        Line2D([], [], color=DARK, lw=1.0, label="Training: mean fill of the last 20 episodes"),
        Line2D([], [], color=DARK, marker="o", ms=4.5, mfc="white", lw=0, label=f"Snapshot: mean planned fill, {stxt}"),
        Line2D([], [], color=INK, marker="o", ms=4.5, mfc=DARK, lw=0, label="Selected snapshot"),
    ]
    fig.legend(handles=hs, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handletextpad=0.4, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.90), w_pad=1.0)
    meta = dict(
        what="Online Resource 1, F1.1. Line: ep_fill_mean of train_log.csv, the mean fill (placed bag "
        "volume over section volume) of the last 20 finished training episodes in the planned "
        "(kinematic) training environment of both holds. Markers: the snapshot scores of "
        "selection.json, the mean planned fill on the development streams of both holds (open: "
        "candidate, filled: selected). x: environment steps, for snapshots named by update the update "
        "times the steps per update of the log.",
        colors={lab: c for _, lab, c in LEARNED},
        sources=sources,
        values=values,
    )
    return save(fig, "F1_1_training_curves", out, meta)


# ---------------------------------------------------------------------- F2.2
def F2_2_paired_capacity(res: Path, out: Path) -> dict:
    """Capacity per stream of TSAW, HALO and deepest-bottom-left fill, the same stream linked."""
    by, spath = final_summary(res)
    path = res / "final_comparison" / "streams.csv"
    st = {}
    for r in read_csv(path):
        st.setdefault((r["hold"], r["planner"]), {})[int(r["seed"])] = float(r["placed"])
    cols = [
        ("tsaw", "TSAW", VERMILION),
        ("halo", "HALO", HALO),
        ("deepest_bottom_left", "deepest-bottom-\nleft fill", GRAY),
    ]
    holds = [h for h in holds_in(by) if all((h, p) in st and (h, p) in by for p, _, _ in cols)]
    if not holds:
        raise MissingData(path)
    W, H = 160, 124
    nrows = math.ceil(len(holds) / 2)
    fig, axs = plt.subplots(nrows, 2, figsize=(mm(W), mm(H * nrows / 2)), squeeze=False)
    fig.subplots_adjust(
        left=0.075,
        right=0.99,
        top=0.885 if nrows == 2 else 0.80,
        bottom=0.075 if nrows == 2 else 0.15,
        wspace=0.13,
        hspace=0.42,
    )
    xs = [0.0, 1.0, 2.0]
    values = {}
    for k, (ax, h) in enumerate(zip(axs.flat, holds)):
        seeds = sorted(set.intersection(*[set(st[(h, p)]) for p, _, _ in cols]))
        n = len(seeds)
        # a fixed spread of the streams inside a column, the same offset in every column
        off = {s: ((i * 7) % n / max(n - 1, 1) - 0.5) * 0.26 for i, s in enumerate(seeds)}
        mk = HOLD_MARKER[h]
        for s in seeds:
            for a, b in ((0, 1), (1, 2)):
                ax.plot(
                    [xs[a] + off[s], xs[b] + off[s]],
                    [st[(h, cols[a][0])][s], st[(h, cols[b][0])][s]],
                    color="#B8B8B8",
                    linewidth=0.5,
                    zorder=2,
                )
        for x, (p, _, colr) in zip(xs, cols):
            mean, hw = num(by[(h, p)]["placed_mean"]), num(by[(h, p)]["placed_ci"])
            ax.add_patch(Rectangle((x - 0.2, mean - hw), 0.4, 2 * hw, facecolor="#E4E4E4", edgecolor="none", zorder=1))
            ax.plot([x - 0.2, x + 0.2], [mean, mean], color=INK, linewidth=1.3, zorder=4, solid_capstyle="butt")
            ax.scatter(
                [x + off[s] for s in seeds],
                [st[(h, p)][s] for s in seeds],
                s=13,
                marker=mk,
                facecolor=colr,
                edgecolor="white",
                linewidth=0.4,
                zorder=3,
            )
        ys = [st[(h, p)][s] for p, _, _ in cols for s in seeds]
        lo, hi = min(ys), max(ys)
        span = max(hi - lo, 1.0)
        ax.set_ylim(lo - 0.06 * span, hi + 0.36 * span)
        for (a, b), p in (((0, 1), "tsaw"), ((1, 2), "deepest_bottom_left")):
            d, hwd = num(by[(h, p)]["d_placed_mean"]), num(by[(h, p)]["d_placed_ci"])
            txt = rnd(d, 2).replace("-", "−") + " ± " + rnd(hwd, 2)
            ax.text(
                (xs[a] + xs[b]) / 2,
                hi + 0.33 * span,
                "Difference\nto HALO\n" + txt,
                ha="center",
                va="top",
                fontsize=6.5,
                color="#333333",
                linespacing=1.15,
            )
        ax.set_xticks(xs)
        ax.set_xticklabels([c[1] for c in cols])
        ax.set_xlim(-0.45, 2.45)
        ax.tick_params(axis="x", length=0)
        grid(ax, "y")
        ax.set_title(f"{HOLD_LABEL[h]}, {n} streams", loc="left", fontsize=8, pad=3)
        if k % 2 == 0:
            ax.set_ylabel("Capacity (bags)")
        values[h] = dict(
            streams=n,
            per_stream={p: {str(s): st[(h, p)][s] for s in seeds} for p, _, _ in cols},
            mean_hw95={
                p: [jnum(num(by[(h, p)]["placed_mean"])), jnum(num(by[(h, p)]["placed_ci"]))] for p, _, _ in cols
            },
            diff_to_halo={
                p: [jnum(num(by[(h, p)]["d_placed_mean"])), jnum(num(by[(h, p)]["d_placed_ci"]))]
                for p in ("tsaw", "deepest_bottom_left")
            },
        )
    for ax in list(axs.flat)[len(holds) :]:
        ax.set_visible(False)
    hs = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=HOLD_MARKER[h],
            markersize=4.5,
            markerfacecolor="#777777",
            markeredgecolor="white",
            markeredgewidth=0.4,
            label=HOLD_LABEL[h],
        )
        for h in holds
    ]
    hs += [
        Line2D([], [], color=INK, linewidth=1.3, label="Mean"),
        Patch(facecolor="#E4E4E4", edgecolor="none", label="95% confidence interval"),
        Line2D([], [], color="#B8B8B8", linewidth=0.5, label="Same stream"),
    ]
    fig.legend(
        handles=hs,
        loc="upper center",
        ncol=len(hs),
        bbox_to_anchor=(0.5, 0.998),
        handlelength=1.6,
        columnspacing=1.0,
        handletextpad=0.5,
    )
    meta = dict(
        what="Online Resource 2, F2.2. One panel per hold. Each marker is one stream (mean of its repeats) "
        "of the capacity, bags placed before the stopping point. Gray lines link the same stream "
        "across the three planners, HALO in the middle. Black line: mean over the streams, gray band: "
        "95% t confidence interval. Text: paired difference of the planner minus HALO with its 95% t "
        "half width. Marker shape per hold.",
        colors={"HALO": HALO, "TSAW": VERMILION, "deepest-bottom-left fill": GRAY},
        columns="streams.csv: placed, summary.csv: placed_mean, placed_ci, d_placed_mean, d_placed_ci",
        sources=[rel(path), rel(spath)],
        values=values,
    )
    return save(fig, "F2_2_paired_capacity", out, meta)


# ---------------------------------------------------------------------- main
FIGURES = {
    "fig2_holds": fig2_holds,
    "fig2_payload_limits": fig2_payload_limits,
    "fig4_telemetry": fig4_telemetry,
    "fig5_final_comparison": fig5_final_comparison,
    "fig7b_feasibility": fig7b_feasibility,
    "fig7c_pick_floor": fig7c_pick_floor,
    "fig7d_failures": fig7d_failures,
    "fig8_components": fig8_components,
    "F1_1_training_curves": F1_1_training_curves,
    "F2_1_failures": F2_1_failures,
    "F2_2_paired_capacity": F2_2_paired_capacity,
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Draw the figures of the paper and of its Online Resources from the result files.",
        epilog="Figures: " + ", ".join(FIGURES) + ". See the docstring of this file for what each one shows.",
    )
    ap.add_argument(
        "--results",
        default=str(RESULTS),
        help="folder with the result files, in the layout of paper/results/ (one folder per experiment), "
        "default: paper/results/",
    )
    ap.add_argument(
        "--out", default=str(OUT), help="output folder of the figures, default: outputs/figures of the repository"
    )
    ap.add_argument("--only", default=None, help="comma-separated figure names to draw, default: all")
    a = ap.parse_args(argv)
    names = list(FIGURES)
    if a.only:
        names = [n.strip() for n in a.only.split(",") if n.strip()]
        unknown = [n for n in names if n not in FIGURES]
        if unknown:
            ap.error(f"unknown figure names {unknown}, choose from {', '.join(FIGURES)}")
    res, out = Path(a.results), Path(a.out)
    font = setup_style()
    print(f"results {res}\nfigures into {out}\ntext font {font}")
    skipped = []
    for n in names:
        try:
            info = FIGURES[n](res, out)
        except MissingData as e:
            print(f"{n}: skipped, missing {e.args[0]}")
            skipped.append(n)
            continue
        w, h = info["size_mm"]
        print(f"{n}: {w:.0f} x {h:.0f} mm, " + ", ".join(p.name for p in info["files"]))
    if skipped:
        print(f"{len(skipped)} figure(s) skipped: {', '.join(skipped)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
