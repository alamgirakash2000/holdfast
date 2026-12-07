"""Compare a reproduced results folder with the results of the paper.

The reproduced folder has the layout of paper/results/ (one subfolder per
experiment) and is made by the analyze.py scripts of the experiments
(paper/experiments/<name>/analyze.py with --results). python paper/reproduce.py
compare --results DIR also takes the results folder of one experiment, such as
outputs/final_comparison/results. The script reads the CSV files of both
folders and prints, per experiment:

final_comparison, components, pick_floor, physics_sensitivity (summary.csv)
    For every row (test set, hold, planner, variant, scale or world setting)
    the reproduced capacity mean (bags placed before the hold-full point), the
    paper mean with its 95% t half width, the difference (reproduced minus
    paper) and whether the reproduced mean lies within the paper interval
    (paper mean plus or minus the paper half width) and within the combined
    interval of both runs (paper mean plus or minus the square root of the sum
    of the two squared half widths, the 95% interval of the difference of two
    independent means).
repeatability (determinism.csv and noise_components.csv)
    The determinism check of both runs and the noise components side by side.
decision_times (decision_times.csv)
    The decision time per bag, the exact checks per decision and the bags
    placed side by side. Decision times depend on the CPU, so the ratio
    reproduced over paper is printed as well.

Each experiment ends with a short verdict. With 95% intervals, about 1 row
in 20 can fall outside an interval by chance, so a few rows outside the
combined interval do not mean that the reproduction failed.

Note on repeatability. Runs are deterministic on one machine: the same inputs
give the same loads, bag by bag (paper/results/repeatability/determinism.csv). But
a change of the start pose of the arriving bags below 1 mm can move a single
load of HALO by up to 11 bags (stream 100 in paper/results/repeatability, the
perturbed repeats against the unperturbed run), and a load of
deepest-bottom-left fill by more when it stops early. Another machine or
other library versions give such small changes. So a run on another machine
gives the same means within the reported intervals, not identical single
loads.

    python paper/reproduce.py compare --results outputs/final_comparison/results
    python paper/analysis/compare_with_paper.py --results outputs/reproduced
    python paper/analysis/compare_with_paper.py --results outputs/reproduced --experiments final_comparison pick_floor

The script exits with 0 when at least one experiment was compared, and with
1 when the folders hold nothing to compare. Rows outside an interval do not
change the exit code.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]  # the folder paper/
RESULTS = PAPER / "results"

# experiments with a summary.csv: the columns that identify a row
SUMMARY_KEYS = {
    "final_comparison": ("test_set", "hold", "planner"),
    "components": ("hold", "planner"),
    "pick_floor": ("hold", "pick_floor_scale"),
    "physics_sensitivity": ("hold", "planner", "setting"),
}
EXPERIMENTS = list(SUMMARY_KEYS) + ["repeatability", "decision_times"]


def read_csv(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(v) -> float:
    return math.nan if v is None or v in ("", "nan") else float(v)


def fmt(x, nd=2, sign=False) -> str:
    if math.isnan(x):
        return "-"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def rows_text(n: int) -> str:
    return f"{n} row" if n == 1 else f"{n} rows"


def yes_no(ok) -> str:
    return "-" if ok is None else ("yes" if ok else "no")


def print_table(header, rows):
    """Print rows of strings with columns as wide as their longest cell."""
    w = [max(len(str(c)) for c in col) for col in zip(header, *rows)]
    print("  " + "  ".join(f"{h:<{w[i]}}" if i == 0 else f"{h:>{w[i]}}" for i, h in enumerate(header)))
    for r in rows:
        print("  " + "  ".join(f"{c:<{w[i]}}" if i == 0 else f"{c:>{w[i]}}" for i, c in enumerate(r)))


def files(name: str, fname: str, repro: Path, paper: Path):
    """(reproduced file, paper file) of an experiment, or None with a message when one is missing."""
    a, b = repro / name / fname, paper / name / fname
    if not a.exists():
        print(f"  no {name}/{fname} in the reproduced results, skipped")
        return None
    if not b.exists():
        print(f"  no {name}/{fname} in the paper results, skipped")
        return None
    return a, b


# ---------------------------------------------------------------------- summary.csv
def compare_summary(name: str, repro: Path, paper: Path) -> bool:
    f = files(name, "summary.csv", repro, paper)
    if f is None:
        return False
    keys = SUMMARY_KEYS[name]
    rr = {tuple(r[k] for k in keys): r for r in read_csv(f[0])}
    pp = read_csv(f[1])
    rows, n, in_paper, in_comb = [], 0, 0, 0
    missing = []
    for p in pp:
        k = tuple(p[c] for c in keys)
        r = rr.get(k)
        if r is None:
            missing.append(k)
            continue
        rm, rh = num(r["placed_mean"]), num(r["placed_ci"])
        pm_, ph = num(p["placed_mean"]), num(p["placed_ci"])
        d = rm - pm_
        ok_p = None if math.isnan(ph) or math.isnan(d) else abs(d) <= ph + 1e-9
        hw_c = math.sqrt(ph**2 + (0.0 if math.isnan(rh) else rh**2))
        ok_c = None if math.isnan(hw_c) or math.isnan(d) else abs(d) <= hw_c + 1e-9
        n += 1
        in_paper += bool(ok_p)
        in_comb += bool(ok_c)
        rows.append(
            [
                " ".join(k),
                f"{fmt(rm)} +/- {fmt(rh)}",
                f"{fmt(pm_)} +/- {fmt(ph)}",
                fmt(d, sign=True),
                yes_no(ok_p),
                f"+/- {fmt(hw_c)}",
                yes_no(ok_c),
            ]
        )
    extra = [k for k in rr if k not in {tuple(p[c] for c in keys) for p in pp}]
    print_table(
        [" ".join(keys), "reproduced", "paper", "difference", "in paper CI", "combined CI", "in combined CI"], rows
    )
    for k in missing:
        print(f"  {' '.join(k)}: not in the reproduced results")
    for k in extra:
        print(f"  {' '.join(k)}: not in the paper results")
    if n == 0:
        print("  verdict: no common rows to compare")
        return False
    out = n - in_comb
    verdict = (
        f"  verdict: {rows_text(n)} compared, {in_paper} within the paper interval, {in_comb} within the "
        f"combined interval"
    )
    if missing:
        verdict += f", {rows_text(len(missing))} of the paper missing"
    if out == 0:
        verdict += ". The reproduced capacities agree with the paper."
    else:
        verdict += (
            f". {rows_text(out)} outside the combined interval (about 1 in 20 is expected by chance), "
            f"see the rows marked no."
        )
    print(verdict)
    return True


# ---------------------------------------------------------------------- repeatability
def compare_repeatability(repro: Path, paper: Path) -> bool:
    done = False
    f = files("repeatability", "determinism.csv", repro, paper)
    if f is not None:
        rr = {(r["hold"], r["planner"], r["stream"]): r for r in read_csv(f[0])}
        rows, all_same = [], True
        for p in read_csv(f[1]):
            k = (p["hold"], p["planner"], p["stream"])
            r = rr.get(k)
            if r is None:
                print(f"  determinism {' '.join(k)}: not in the reproduced results")
                continue
            same = r["bag_rows_identical"] == "yes" and r["load_row_identical"] == "yes"
            all_same &= same
            rows.append(
                [
                    " ".join(k),
                    f"{r['placed_run_a']} / {r['placed_run_b']}",
                    f"{p['placed_run_a']} / {p['placed_run_b']}",
                    f"{r['bag_rows_identical']} / {r['load_row_identical']}",
                    f"{p['bag_rows_identical']} / {p['load_row_identical']}",
                ]
            )
        if rows:
            print("  determinism: two runs with identical inputs")
            print_table(
                [
                    "hold planner stream",
                    "capacity a / b, reproduced",
                    "capacity a / b, paper",
                    "identical bags / load, reproduced",
                    "identical bags / load, paper",
                ],
                rows,
            )
            print(
                "  verdict: the two reproduced runs are "
                + ("identical, as in the paper." if all_same else "NOT identical, see the rows above.")
            )
            done = True
    f = files("repeatability", "noise_components.csv", repro, paper)
    if f is not None:
        rr = {(r["planner"], r["hold"]): r for r in read_csv(f[0])}
        cols = [
            ("within_stream_sd", "within-stream SD"),
            ("between_stream_sd_of_means", "between-stream SD"),
            ("between_stream_sd_component", "between-stream component"),
            ("noise_share_of_variance", "noise share"),
        ]
        rows = []
        for p in read_csv(f[1]):
            k = (p["planner"], p["hold"])
            r = rr.get(k)
            if r is None:
                print(f"  noise components {' '.join(k)}: not in the reproduced results")
                continue
            rows.append([" ".join(k)] + [f"{fmt(num(r[c]))} / {fmt(num(p[c]))}" for c, _ in cols])
        if rows:
            print("  noise components of the capacity (reproduced / paper)")
            print_table(["planner hold"] + [lab for _, lab in cols], rows)
            print(
                "  verdict: printed side by side. These SDs come from a few repeats of a few streams per hold. "
                "They carry no interval and can differ between two runs by a large part of their value."
            )
            done = True
    return done


# ---------------------------------------------------------------------- decision times
def compare_decision_times(repro: Path, paper: Path) -> bool:
    f = files("decision_times", "decision_times.csv", repro, paper)
    if f is None:
        return False
    rr = {(r["hold"], r["setting"]): r for r in read_csv(f[0])}
    rows, ratios, same_n, n = [], [], 0, 0
    for p in read_csv(f[1]):
        k = (p["hold"], p["setting"])
        r = rr.get(k)
        if r is None:
            print(f"  {' '.join(k)}: not in the reproduced results")
            continue
        n += 1
        rt, pt = num(r["decision_s_mean"]), num(p["decision_s_mean"])
        ratio = rt / pt if pt > 0 else math.nan
        ratios.append(ratio)
        same = (
            abs(num(r["exact_checks_per_decision"]) - num(p["exact_checks_per_decision"])) < 1e-6
            and abs(num(r["placed_planned_to_stop"]) - num(p["placed_planned_to_stop"])) < 1e-6
        )
        same_n += same
        rows.append(
            [
                " ".join(k),
                f"{fmt(rt)} / {fmt(pt)}",
                fmt(ratio),
                f"{fmt(num(r['decision_s_p90']))} / {fmt(num(p['decision_s_p90']))}",
                f"{fmt(num(r['exact_checks_per_decision']), 1)} / {fmt(num(p['exact_checks_per_decision']), 1)}",
                f"{fmt(num(r['placed_planned_to_stop']), 1)} / {fmt(num(p['placed_planned_to_stop']), 1)}",
            ]
        )
    if not rows:
        print("  verdict: no common rows to compare")
        return False
    print("  reproduced / paper")
    print_table(
        [
            "hold setting",
            "decision s per bag",
            "ratio",
            "90th percentile s",
            "exact checks per decision",
            "placed, planned load",
        ],
        rows,
    )
    ok = [x for x in ratios if not math.isnan(x)]
    med = sorted(ok)[len(ok) // 2] if ok else math.nan
    print(
        f"  verdict: exact checks and placed bags equal in {same_n} of {n} rows. Decision times are "
        f"{fmt(med)} times those of the paper (median ratio), which reflects the speed of the CPU. Compare the "
        f"ratios between the settings, not the absolute times."
    )
    return True


# ---------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Compare a reproduced results folder with the results of the paper.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--results", required=True, help="reproduced results folder (the layout of paper/results/)")
    ap.add_argument("--paper", default=str(RESULTS), help="results folder of the paper")
    ap.add_argument(
        "--experiments",
        nargs="+",
        default=EXPERIMENTS,
        metavar="NAME",
        help=f"experiments to compare, from: {', '.join(EXPERIMENTS)} (also comma-separated)",
    )
    a = ap.parse_args(argv)
    repro, paper = Path(a.results), Path(a.paper)
    chosen = [e for x in a.experiments for e in x.split(",") if e]
    unknown = [e for e in chosen if e not in EXPERIMENTS]
    if unknown:
        ap.error(f"unknown experiments {unknown}, choose from {EXPERIMENTS}")
    for p, what in ((repro, "reproduced results"), (paper, "paper results")):
        if not p.is_dir():
            print(f"no folder of the {what}: {p}")
            return 1
    print(f"reproduced: {repro.resolve()}")
    print(f"paper:      {paper.resolve()}")
    done = 0
    for e in [x for x in EXPERIMENTS if x in chosen]:
        print(f"\n== {e}")
        if e in SUMMARY_KEYS:
            done += compare_summary(e, repro, paper)
        elif e == "repeatability":
            done += compare_repeatability(repro, paper)
        else:
            done += compare_decision_times(repro, paper)
    print(f"\n{done} of {len(chosen)} experiments compared")
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
