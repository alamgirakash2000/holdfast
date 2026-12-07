"""Run planners on a test set of the HoldFast benchmark and summarize the loads.

Examples:

    python scripts/run_benchmark.py --smoke
    python scripts/run_benchmark.py --planners halo,far_to_near --test-set development --procs 8
    python scripts/run_benchmark.py --planners halo --test-set report --repeats 1,2 --procs 24
    python scripts/run_benchmark.py --config my_planner.toml --planner-module my_package.my_planner

By default every load is an executed full load: the bags of one stream
arrive one by one, the planner chooses, and the simulated robot moves every
placed bag, until the hold is full. --mode plan runs the planner without the
robot, and --n-bags stops a load after that many bags. Each load writes one
JSON file under <out>/repeat_<r>/<mode>/, so a stopped run resumes where it
stopped when the same command runs again. --smoke runs HALO (or the --config
planners) on the smoke test set with 3 bags, first planned and then
executed, into outputs/smoke unless --out is given.

The summary (<out>/summary.csv and the printed table) gives per planner and
hold the measures of the paper for the executed full loads: the capacity
(bags placed before the hold is full), the loaded share, the pooled
placement success and the volume use, as means and 95% t half widths over
the streams, and the paired difference of the capacity to HALO on the same
streams with its Holm-adjusted p value (see docs/protocol.md). Loads that
did not run to the hold-full point are listed separately.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import sys
import time
import tomllib
from pathlib import Path

from holdfast import paths
from holdfast import runner as RUN
from holdfast import test_sets as TS
from holdfast.planners import registry as REG
from holdfast.sim import measures as MS


def parse_args(argv=None):
    """Parse the command line (see the module docstring and --help)."""
    ap = argparse.ArgumentParser(
        description="Run planners on a test set of the HoldFast benchmark.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--planners",
        default=None,
        help="comma-separated registered planner names, or all (default: halo, or none when --config is given): "
        + ", ".join(REG.REFERENCE_PLANNERS),
    )
    ap.add_argument(
        "--config",
        action="append",
        default=[],
        help="a planner config file (TOML with name, kind and [settings]), may be given more than once",
    )
    ap.add_argument(
        "--planner-module",
        action="append",
        default=[],
        help="a module to import in every process before the run (for example one that calls "
        "holdfast.planners.registry.register)",
    )
    ap.add_argument(
        "--test-set",
        default="development",
        help="test set of configs/test_sets.toml: " + ", ".join(TS.load_test_sets()),
    )
    ap.add_argument("--holds", default=None, help="comma-separated holds instead of those of the test set")
    ap.add_argument("--seeds", default=None, help="comma-separated stream seeds instead of those of the test set")
    ap.add_argument(
        "--repeats",
        default=None,
        help="comma-separated repeats instead of those of the test set (0 = no start-pose perturbation)",
    )
    ap.add_argument(
        "--mode",
        default="exec",
        choices=["exec", "plan"],
        help="exec: the robot moves every bag. plan: planning only (kinematic loads)",
    )
    ap.add_argument("--n-bags", default="full", help='"full" (until the hold is full) or a number of bags')
    ap.add_argument("--gripper", default="baggage", choices=["baggage", "plate"])
    ap.add_argument("--replay", action="store_true", help="also save the replay of every load (for renders)")
    ap.add_argument("--procs", type=int, default=1, help="worker processes")
    ap.add_argument("--hours", type=float, default=None, help="start no new load after this many hours")
    ap.add_argument("--out", default=str(paths.OUTPUTS / "benchmark"), help="result folder")
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="a quick check: the planners (HALO by default) on the smoke test set, 3 bags, planned and executed",
    )
    return ap.parse_args(argv)


def planner_specs(a):
    """Planner specs (name, kind, settings) from --planners and the --config files.

    Without --planners, HALO runs, or only the config planners when --config is given.
    """
    specs = []
    if a.planners is None:
        names = [] if a.config else ["halo"]
    else:
        names = a.planners.split(",")
    if names == ["all"]:
        names = list(REG.REFERENCE_PLANNERS)
    for n in names:
        if n.strip():
            specs.append(REG.spec(n.strip()))
    for c in a.config:
        with open(c, "rb") as f:
            d = tomllib.load(f)
        specs.append((d["name"], d["kind"], d.get("settings", {})))
    return specs


class _Worker:
    """Imports the planner modules in a worker process, then runs the job."""

    def __init__(self, modules):
        """Store the names of the modules to import in the worker."""
        self.modules = list(modules)

    def __call__(self, job):
        for m in self.modules:
            importlib.import_module(m)
        return RUN.run_job(job)


SUMMARY_FIELDS = (
    "hold",
    "planner",
    "streams",
    "repeats",
    "placed_mean",
    "placed_ci",
    "loaded_mean",
    "loaded_ci",
    "success_pooled",
    "vol_full_mean",
    "vol_full_ci",
    "d_placed_mean",
    "d_placed_ci",
    "p_placed_holm",
)


def summarize(out: Path, mode: str, ref: str = "halo"):
    """Print and return the summary of the loads of one mode in out (every repeat folder).

    Executed full loads get the measures of the paper
    (holdfast.sim.measures.summarize), written to out/summary.csv with ref as
    the reference planner of the paired differences. Other loads (planned or
    short) are listed with their placed bags and fill.
    """
    full, short = [], []
    for p in sorted(out.glob(f"repeat_*/{mode}/*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if "row" not in d:
            continue
        if MS.is_full_load(d):
            full.append(MS.load_measures(d))
        else:
            r = d["row"]
            short.append(
                dict(
                    hold=r["hold"],
                    planner=r["planner"],
                    seed=r["seed"],
                    repeat=r.get("repeat", 0),
                    placed=int(r["n_placed"]),
                    planned=int(r.get("n_planned", r["n_placed"])),
                    fill=float(r.get("exec_fill", r.get("fill", math.nan))),
                )
            )
    table = MS.summarize(full, ref=ref) if full else []
    if table:
        with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(SUMMARY_FIELDS)
            for t in table:
                w.writerow(
                    [
                        (
                            ""
                            if isinstance(t[k], float) and math.isnan(t[k])
                            else round(t[k], 5)
                            if isinstance(t[k], float)
                            else t[k]
                        )
                        for k in SUMMARY_FIELDS
                    ]
                )
        print(f"\n{mode}, executed full loads (mean and 95% t half width over the streams, differences to {ref}):")
        print(
            f"{'planner':24s} {'hold':10s} {'streams':>7s} {'capacity':>13s} {'loaded':>7s} {'success':>8s} "
            f"{'volume':>7s} {'difference':>14s}"
        )
        for t in table:
            diff = "" if math.isnan(t["d_placed_mean"]) else f"{t['d_placed_mean']:+6.1f} +/- {t['d_placed_ci']:4.1f}"
            hw = "" if math.isnan(t["placed_ci"]) else f" +/- {t['placed_ci']:4.1f}"
            print(
                f"{t['planner']:24s} {t['hold']:10s} {t['streams']:7d} {t['placed_mean']:6.1f}{hw:7s} "
                f"{100 * t['loaded_mean']:6.1f}% {100 * t['success_pooled']:7.1f}% {100 * t['vol_full_mean']:6.1f}% "
                f"{diff:>14s}"
            )
    if short:
        print(f"\n{mode}, loads that did not run to the hold-full point:")
        print(f"{'planner':24s} {'hold':10s} {'seed':>5s} {'repeat':>6s} {'placed':>7s} {'planned':>7s} {'fill':>6s}")
        for t in short:
            print(
                f"{t['planner']:24s} {t['hold']:10s} {t['seed']:5d} {t['repeat']:6d} {t['placed']:7d} "
                f"{t['planned']:7d} {100 * t['fill']:5.1f}%"
            )
    return table


def main(argv=None):
    """Run the loads, print the summaries and return the exit code (0 when every load is done)."""
    a = parse_args(argv)
    for m in a.planner_module:
        importlib.import_module(m)
    out = Path(a.out)
    if a.smoke:
        a.test_set, a.n_bags = "smoke", "3"
        out = Path(a.out) if a.out != str(paths.OUTPUTS / "benchmark") else paths.OUTPUTS / "smoke"
    ts = TS.get(a.test_set)
    holds = a.holds.split(",") if a.holds else list(ts.holds)
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else list(ts.seeds)
    repeats = [int(r) for r in a.repeats.split(",")] if a.repeats else list(ts.repeats)
    specs = planner_specs(a)
    n_bags = "full" if a.n_bags == "full" else int(a.n_bags)
    modes = ["plan", "exec"] if a.smoke else [a.mode]
    t0 = time.time()
    ok = True
    for mode in modes:
        jobs = []
        for r in repeats:
            opts = dict(repeat=r, gripper=a.gripper, replay=a.replay)
            jobs += RUN.make_jobs(
                out / f"repeat_{r}", holds, seeds, specs, mode=mode, split=ts.split, n_bags=n_bags, options=opts
            )
        print(
            f"{mode}: {len(jobs)} loads ({len(specs)} planners, {len(holds)} holds, {len(seeds)} streams, "
            f"repeats {repeats}) into {out}",
            flush=True,
        )
        ok &= RUN.run_jobs(jobs, a.procs, out / "run.log", hours=a.hours, worker=_Worker(a.planner_module))
        summarize(out, mode)
    errors = out / "errors.log"
    for r in repeats:
        e = out / f"repeat_{r}" / "errors.log"
        if e.exists():
            print(f"errors: see {e}")
            ok = False
    print(
        f"finished in {time.time() - t0:.0f} s, {'all loads done' if ok else 'some loads are missing'}"
        + ("" if not errors.exists() else f", see {errors}")
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
