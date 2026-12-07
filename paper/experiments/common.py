"""Helpers shared by the paper experiments.

The experiments use the benchmark only through the installed holdfast
package: holdfast.runner runs the loads, holdfast.planners.registry gives the
planner settings, holdfast.test_sets the test sets and holdfast.sim.measures
the load measures. This module adds the command-line options that every
experiment shares, the planner variants of the paper and the CSV writers.

Every experiment has a run.py that runs the loads and an analyze.py that
writes the tables. Both are called by python paper/reproduce.py <experiment>,
and each one can also run on its own, for example
python paper/experiments/components/run.py --help. Facts shared by the
experiments:

- Holds: a320_aft is the A320 aft hold and b737_aft the 737-800 aft hold.
- An executed full load runs up to the hold-full point, the first of 8
  arriving bags in a row that get no slot. The planner sees the bag on the
  belt end and the next two bags (three visible bags), and the robot executes
  every placement as a physical cycle in the simulation. Loads run without
  start-pose perturbation unless a repeat is given. Repeat r moves the start
  pose of every arriving bag on the belt end by x, y ~ N(0, 0.5 mm) and
  yaw ~ N(0, 0.05 deg), seeded by the repeat, the stream and the bag.
- run.py writes one result file per load, <hold>_<planner>_s<seed>.json in an
  exec/ folder (every arriving bag and the load row), the progress log
  run.log, and errors.log when a load failed with an error.
- --hours H starts no new load after H hours, and the running loads finish.
- A smoke run stops its loads after a few bags, so they are not full loads,
  and most analyze.py scripts write no table from them. Its result files have
  the same names as those of the full run, so a smoke run with --out needs its
  own folder, or a later full run into that folder would skip its loads.
- analyze.py gives the same tables from the downloaded raw outputs as from a
  new run. Written from the raw outputs, the CSV files are identical to the
  shipped files in paper/results/<experiment>/, and paper/results/README.md
  describes every column.
"""

from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import math
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]  # the folder paper/
REPO = PAPER.parent  # the repository root
OUTPUTS = REPO / "outputs"  # default output folder of the experiments (git-ignored)
RESULTS = PAPER / "results"  # the shipped results of the paper

DEV_HOLDS = ["a320_aft", "b737_aft"]
DEV_STREAMS = list(range(100, 110))  # development streams of the component analyses
SHORT_STREAMS = list(range(100, 105))  # development streams of the physics and noise studies


def check_install():
    """Stop with a clear message when the benchmark package is not installed."""
    if importlib.util.find_spec("holdfast") is None:
        sys.exit(
            "The holdfast package is not installed. Install the benchmark first: "
            "pip install -e benchmark_holdfast (see the README of the repository)."
        )


def default_out(name: str, smoke: bool = False) -> Path:
    """Default output folder of an experiment: outputs/<name>, or outputs/smoke/<name> for a smoke run."""
    return OUTPUTS / "smoke" / name if smoke else OUTPUTS / name


class Parser(argparse.ArgumentParser):
    """ArgumentParser that fills a missing --out with default_out(out_name, --smoke)."""

    def __init__(self, *args, out_name: str = "", **kw):
        super().__init__(*args, **kw)
        self.out_name = out_name

    def parse_known_args(self, args=None, namespace=None):
        a, rest = super().parse_known_args(args, namespace)
        if getattr(a, "out", "") is None and self.out_name:
            a.out = str(default_out(self.out_name, getattr(a, "smoke", False)))
        return a, rest


def parser(description: str, out_name: str) -> argparse.ArgumentParser:
    """Argument parser with the options every run command shares."""
    ap = Parser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter, out_name=out_name)
    ap.add_argument("--procs", type=int, default=1, help="worker processes")
    ap.add_argument(
        "--out", default=None, help=f"output folder (default outputs/{out_name}, with --smoke outputs/smoke/{out_name})"
    )
    ap.add_argument(
        "--hours", type=float, default=None, help="start no new load after this many hours (the running loads finish)"
    )
    ap.add_argument("--smoke", action="store_true", help="a short version of a few minutes that checks the setup")
    return ap


def halo_variant(name: str, overrides: dict, base: str = "halo"):
    """(name, kind, settings) of a planner whose settings differ from a
    reference planner (HALO by default) in the given values."""
    from holdfast.planners import registry as REG

    _, kind, settings = REG.spec(base)
    settings = copy.deepcopy(settings)
    unknown = set(overrides) - set(settings)
    if unknown:
        raise KeyError(f"unknown settings {sorted(unknown)} for {base}")
    settings.update(overrides)
    settings["name"] = name
    return name, kind, settings


COMPONENTS_CONFIG = PAPER / "experiments" / "components" / "config.toml"


def load_variants(path=COMPONENTS_CONFIG) -> dict:
    """The planner variants of the component analysis (components/config.toml)."""
    import tomllib

    with open(path, "rb") as f:
        return tomllib.load(f)


def variant_spec(name: str, v: dict):
    """(name, kind, settings) and the run options of one variant of the component analysis."""
    spec = halo_variant(name, v.get("settings", {}), base=v.get("base", "halo"))
    return spec, dict(gripper=v.get("gripper", "baggage"), replay=bool(v.get("replay", False)))


def run(jobs, procs: int, out, hours=None) -> bool:
    """Run jobs of holdfast.runner with a log in out/run.log. Returns True when every load is done."""
    from holdfast import runner as RUN

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} loads into {out} on {procs} processes", flush=True)
    ok = RUN.run_jobs(jobs, procs, out / "run.log", hours=hours)
    print("all loads done" if ok else f"some loads are missing or failed, see {out / 'run.log'}", flush=True)
    return ok


def clean(v, nd=5):
    """A CSV cell: floats rounded to nd decimals, nan as an empty cell."""
    if isinstance(v, float):
        return "" if math.isnan(v) else round(v, nd)
    return v


def write_csv(path, rows, fields=None, nd=5):
    """Write dict rows to a CSV file (floats rounded, nan empty)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    fields = fields or (list(rows[0]) if rows else [])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for r in rows:
            w.writerow([clean(r.get(k, ""), nd) for k in fields])
    print(f"wrote {path} ({len(rows)} rows)")


def load_rows(rows, extra=None):
    """Load measures as flat dicts for loads.csv (failed cycles by reason as columns)."""
    from holdfast.sim import measures as MS

    out = []
    for r in rows:
        d = dict(extra or {})
        d.update({k: v for k, v in r.items() if k != "fails"})
        for rs in MS.REASONS:
            d[f"failed_{rs.replace(' ', '_')}"] = r["fails"][rs]
        out.append(d)
    return out


LOAD_FIELDS = [
    "hold",
    "planner",
    "seed",
    "repeat",
    "i",
    "placed",
    "planned",
    "p40",
    "loaded",
    "success_load",
    "vol_full",
    "vol_end",
    "mass",
    "n_cycles",
    "robot_s",
    "throughput",
    "cycles_per_placed",
    "dec",
    "checks_per_bag",
    "failed_headroom",
    "failed_tolerance",
    "failed_no_pick_floor",
    "failed_no_arm_plan",
    "failed_other",
]


def stream_rows(rows, keys=("hold", "planner", "seed")):
    """Per-stream means over the repeats, as flat dicts for streams.csv."""
    from holdfast.sim import measures as MS

    S = MS.stream_means(rows, keys)
    out = []
    for k in sorted(S):
        v = S[k]
        d = dict(zip(keys, k))
        d["n_rep"] = v["n_rep"]
        d.update({f: v[f] for f in MS.MAIN + MS.SUPPORT})
        for rs in MS.REASONS:
            d[f"failed_{rs.replace(' ', '_')}"] = v["fails"][rs]
        out.append(d)
    return out


STREAM_FIELDS = [
    "hold",
    "planner",
    "seed",
    "n_rep",
    "loaded",
    "placed",
    "p40",
    "success",
    "vol_full",
    "vol_end",
    "dec",
    "mass",
    "checks_per_bag",
    "throughput",
    "cycles_per_placed",
    "failed_headroom",
    "failed_tolerance",
    "failed_no_pick_floor",
    "failed_no_arm_plan",
    "failed_other",
]


def summary_fields():
    """Columns of summary.csv, in the order of holdfast.sim.measures.summarize."""
    from holdfast.sim import measures as MS

    f = ["hold", "planner", "streams", "repeats"]
    for m in MS.MAIN + MS.SUPPORT:
        f += [f"{m}_mean", f"{m}_ci"]
    f += ["success_pooled", "loaded_pooled"] + [f"failed_{r.replace(' ', '_')}" for r in MS.REASONS]
    for m in MS.MAIN:
        f += [f"d_{m}_mean", f"d_{m}_ci"]
    return f + ["p_placed", "p_placed_holm"]
