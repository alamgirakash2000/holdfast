"""One entry point for every experiment, table and figure of the paper.

    python paper/reproduce.py --list
    python paper/reproduce.py <experiment> [--procs N] [--out DIR] [--smoke] [options of the experiment]
    python paper/reproduce.py <experiment> --analyze-only [--runs DIR] [--out DIR]
    python paper/reproduce.py <experiment> --help
    python paper/reproduce.py tables [--check] [--results DIR] [--out DIR]
    python paper/reproduce.py figures [--results DIR] [--out DIR]
    python paper/reproduce.py compare --results DIR [--experiments NAME ...]
    python paper/reproduce.py download-raw [--archive FILE]

An experiment first runs paper/experiments/<experiment>/run.py into --out
(default outputs/<experiment>, with --smoke outputs/smoke/<experiment>) and
then paper/experiments/<experiment>/analyze.py on that folder, which writes
the tables into <out>/results. Every option that this script does not know
goes to run.py unchanged, so `<experiment> --help` lists the options of both.
A stopped run continues where it stopped when the same command runs again.

--analyze-only skips run.py and runs only the analysis, on the loads in --runs
(default the --out folder), for example on the downloaded raw outputs:

    python paper/reproduce.py final_comparison --analyze-only --runs outputs/raw/final_comparison

tables, figures, compare and download-raw call the scripts in paper/analysis/.
--results of tables, figures and compare is a folder with one subfolder per
experiment (the layout of paper/results/) or the results folder of one
experiment, such as outputs/final_comparison/results.

Every script runs as its own process with the Python of this process. Paths
are taken from the location of this file, so the commands work from any
folder, and the default output folders are under outputs/ at the repository
root.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PAPER = Path(__file__).resolve().parent
REPO = PAPER.parent
OUTPUTS = REPO / "outputs"
EXPERIMENTS_DIR = PAPER / "experiments"
ANALYSIS = PAPER / "analysis"
RESULTS = PAPER / "results"

# name: (paper result, what runs, run time of the paper runs)
EXPERIMENTS = {
    "final_comparison": (
        "Table 3, Fig. 5, Fig. 7d, Online Resource 2 (T2.1, F2.1, F2.2)",
        "the 12 planners on the test sets report, a220 and a321, 2 perturbed repeats",
        "35 h on 24 processes",
    ),
    "components": (
        "Fig. 8, Online Resource 2 (T2.4a, T2.4b)",
        "HALO with one component removed or changed, the plate gripper, deepest-bottom-left fill",
        "9 h together with pick_floor, 16 processes",
    ),
    "pick_floor": (
        "Fig. 7c, Online Resource 2 (T2.3)",
        "HALO with the pick floor of the robot scaled by 0.6, 0.8, 1.0 and 1.2",
        "see components",
    ),
    "feasibility": (
        "Fig. 7b, Online Resource 2 (T2.2)",
        "feasible slots of five probe bags at three stages of the components loads",
        "1 h, 8 processes",
    ),
    "physics_sensitivity": (
        "Online Resource 2 (T2.5)",
        "HALO and deepest-bottom-left fill under changed friction and vacuum share",
        "13 h, 14 processes",
    ),
    "repeatability": (
        "Online Resource 2 (T2.6)",
        "a determinism pair and five perturbed repeats",
        "3 h, 16 processes",
    ),
    "decision_times": (
        "Online Resource 2 (T2.4c)",
        "planning time of HALO for five look-ahead settings, one process",
        "3 h, one process",
    ),
    "cycle_telemetry": (
        "the cycle of Fig. 4",
        "one executed HALO cycle logged every 0.05 s (replays a components load)",
        "a few minutes",
    ),
    "policy_training": (
        "Online Resource 1 (F1.1), the released weights",
        "training and checkpoint selection of PCT, GOPT and hierarchical RL",
        "8 h per planner",
    ),
}
NO_PROCS = {"cycle_telemetry"}  # run.py of these experiments runs in one process and has no --procs

TARGETS = {
    "tables": ("Table 3 and the Online Resource 2 tables", "analysis/make_tables.py"),
    "figures": ("Figs. 2, 4, 5, 7b, 7c, 7d and 8, and the Online Resource figures", "analysis/make_figures.py"),
    "compare": ("a new run against the paper, within the reported intervals", "analysis/compare_with_paper.py"),
    "download-raw": ("the raw outputs of the paper runs into outputs/raw/", "analysis/download_raw_results.py"),
}


def call(script: Path, args) -> int:
    """Run one script of the paper folder as its own process and return its exit code."""
    cmd = [sys.executable, str(script), *map(str, args)]
    print("$ " + " ".join(["python", str(script.relative_to(REPO).as_posix()), *map(str, args)]), flush=True)
    return subprocess.call(cmd)


def print_list() -> int:
    """Print the experiments and targets with their paper results."""
    print("Experiments (python paper/reproduce.py <experiment> [--procs N] [--out DIR] [--smoke]):\n")
    w = max(map(len, EXPERIMENTS))
    for name, (result, what, time) in EXPERIMENTS.items():
        print(f"  {name:{w}s}  {result}")
        print(f"  {'':{w}s}  {what}, paper runs: {time}")
    print("\nTargets (python paper/reproduce.py <target> ...):\n")
    for name, (what, script) in TARGETS.items():
        print(f"  {name:{w}s}  {what} ({script})")
    return 0


# ---------------------------------------------------------------- experiments
def experiment(name: str, argv) -> int:
    """Run one experiment and its analysis, or only the analysis."""
    folder = EXPERIMENTS_DIR / name
    result, what, time = EXPERIMENTS[name]
    ap = argparse.ArgumentParser(
        prog=f"reproduce.py {name}",
        add_help=False,
        description=f"{name}: {result}. Runs {what}. Run time of the paper runs: {time}.",
    )
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--runs", default=None)
    a, rest = ap.parse_known_args(argv)
    if a.help:
        print(f"usage: python paper/reproduce.py {name} [--procs N] [--out DIR] [--smoke] [options of run.py]")
        print(f"       python paper/reproduce.py {name} --analyze-only [--runs DIR] [--out DIR]\n")
        print(ap.description + "\n")
        print("options of reproduce.py:")
        print(
            "  --procs N        worker processes"
            + (" (not used: this experiment runs in one process)" if name in NO_PROCS else "")
        )
        print(f"  --out DIR        output folder (default outputs/{name}, with --smoke outputs/smoke/{name})")
        print("  --smoke          a short version of a few minutes that checks the setup")
        print("  --analyze-only   only run the analysis, on the loads in --runs")
        print("  --runs DIR       loads to analyze with --analyze-only (default: the --out folder)")
        print("  The tables go to <out>/results.\n")
        print(f"options of experiments/{name}/run.py (passed on unchanged):\n", flush=True)
        call(folder / "run.py", ["--help"])
        print(f"\noptions of experiments/{name}/analyze.py (reproduce.py sets them):\n", flush=True)
        call(folder / "analyze.py", ["--help"])
        return 0
    out = Path(a.out) if a.out else (OUTPUTS / "smoke" / name if a.smoke else OUTPUTS / name)
    if a.analyze_only:
        if rest:
            ap.error(f"--analyze-only takes no options of run.py: {' '.join(rest)}")
        runs = Path(a.runs) if a.runs else out
    else:
        if a.runs:
            ap.error("--runs needs --analyze-only")
        args = list(rest) + ["--out", out]
        if a.smoke:
            args.append("--smoke")
        if a.procs is not None and name not in NO_PROCS:
            args += ["--procs", a.procs]
        rc = call(folder / "run.py", args)
        if rc:
            print(f"{name}: run.py ended with exit code {rc}, the analysis is not run", flush=True)
            return rc
        runs = out
    return call(folder / "analyze.py", [runs, "--results", out / "results"])


# -------------------------------------------------------------------- targets
def results_root(path: Path, tmp: Path) -> tuple[Path, list[str]]:
    """A results folder with one subfolder per experiment, and the experiments in it.

    path is such a folder, or the results folder of one experiment (as written
    by an experiment into <out>/results). The latter is copied into tmp.
    """
    found = [e for e in EXPERIMENTS if (path / e).is_dir()]
    if found:
        return path, found
    name = path.parent.name if path.name == "results" else path.name
    if name not in EXPERIMENTS or not any(path.glob("*.csv")):
        sys.exit(
            f"{path} is neither a results folder with one subfolder per experiment nor the results folder "
            f"of one experiment (such as outputs/final_comparison/results)"
        )
    shutil.copytree(path, tmp / name)
    return tmp, [name]


def target(name: str, argv) -> int:
    """tables, figures, compare or download-raw: call the script in paper/analysis/."""
    what, script = TARGETS[name]
    script = PAPER / script
    if name == "download-raw":
        return call(script, argv)
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--results", default=None)
    a, rest = ap.parse_known_args(argv)
    if any(x in ("-h", "--help") for x in rest):
        return call(script, ["--help"])
    if a.results is None:
        if name == "compare":
            print("compare needs --results DIR, the results of a new run (such as outputs/final_comparison/results)")
            return 2
        return call(script, rest)
    with tempfile.TemporaryDirectory() as tmp:
        root, found = results_root(Path(a.results), Path(tmp))
        args = ["--results", root, *rest]
        if name == "compare" and "--experiments" not in rest:
            compared = [e for e in found if e not in ("feasibility", "cycle_telemetry", "policy_training")]
            args += ["--experiments", *compared] if compared else []
        return call(script, args)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    names = list(EXPERIMENTS) + list(TARGETS)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        print("\nexperiments: " + ", ".join(EXPERIMENTS))
        print("targets:     " + ", ".join(TARGETS))
        return 0
    if argv[0] == "--list":
        return print_list()
    if argv[0] not in names:
        print(f"unknown experiment or target {argv[0]!r}, choose from: {', '.join(names)} (or --list)")
        return 2
    if argv[0] in EXPERIMENTS:
        return experiment(argv[0], argv[1:])
    return target(argv[0], argv[1:])


if __name__ == "__main__":
    sys.exit(main())
