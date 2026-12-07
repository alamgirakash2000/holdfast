"""Physics sensitivity of the paper (Online Resource 2 T2.5): measures of the loads of run.py.

Reads the folders of the six settings of run.py and ignores any other folder.
The setting as_built is the reference of the paired differences. Writes to
--results (rows of the paper run):

- loads.csv (120): the measures of every executed full load, with its world
  setting
- summary.csv (24): per hold, planner and setting, every measure as mean and
  95% t half width over the 5 streams, the pooled success, the failed cycles
  by reason, and the paired difference to the same planner as built with its
  p value (Holm adjustment over the 5 other settings)
- disturbance.csv (24): per hold, planner and setting, the placements before
  the hold-full point, the placements after which an earlier placed bag moved
  by more than 2 cm when the hold settled, the number of such moves and the
  largest move, and the loads that stopped within the first 10 arriving bags

paper/analysis/make_tables.py builds T2.5 from the three files. Two loads of
deepest-bottom-left fill in the raw outputs (A320, stream 100, settings
friction_0.8 and fabric_vacuum_0.8) reach the hold-full point before any bag
is planned, so this script prints a warning about an empty mean while it
writes the files.

    python paper/reproduce.py physics_sensitivity --analyze-only --runs outputs/raw/physics_sensitivity
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
from run import SETTINGS  # noqa: E402

THRESHOLD = 0.02  # m, a move of an earlier placed bag that counts as a disturbance
EARLY = 10  # a load stops early when its hold-full point is at most this arriving bag


def disturbance(x: dict, i: int):
    """(placements before the hold-full point, disturbing placements, moves over the threshold, largest move)."""
    idx = {int(b["k"]) for b in x["bags"][:i] if "k" in b and b.get("planned")}
    mv = [(int(a), int(b), float(d)) for a, b, d in x.get("settle_moves", []) if int(a) in idx and int(a) != int(b)]
    big = [m for m in mv if m[2] > THRESHOLD]
    return len(idx), len({m[0] for m in big}), len(big), max([m[2] for m in mv] or [0.0])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Measures of the physics sensitivity loads.", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    ap.add_argument(
        "runs",
        nargs="?",
        default=str(common.OUTPUTS / "physics_sensitivity"),
        help="output folder of run.py, or the downloaded raw outputs",
    )
    ap.add_argument("--results", default=None, help="folder for the CSV files (default <runs>/results)")
    a = ap.parse_args(argv)
    common.check_install()
    from holdfast.sim import measures as MS

    runs = Path(a.runs)
    res = Path(a.results) if a.results else runs / "results"
    rows, dist = [], {}
    for s in SETTINGS:
        for p in sorted((runs / s / "exec").glob("*.json")):
            x = json.loads(p.read_text(encoding="utf-8"))
            if not MS.is_full_load(x):
                continue
            r = MS.load_measures(x)
            r["setting"] = s
            rows.append(r)
            dist.setdefault((r["hold"], r["planner"], s), []).append((*disturbance(x, r["i"]), r["i"]))
    if not rows:
        print("no executed full loads found (a smoke run has loads of a few bags only)")
        return 0
    common.write_csv(res / "loads.csv", common.load_rows(rows), ["setting"] + common.LOAD_FIELDS)
    summary = []
    for planner in sorted({r["planner"] for r in rows}, key=lambda m: (m != "halo", m)):
        rr = []
        for r in rows:
            if r["planner"] == planner:
                rr.append(dict(r, planner=r["setting"]))  # one group per setting
        order = [s for s in SETTINGS if any(r["planner"] == s for r in rr)]
        for d in MS.summarize(rr, ref="as_built", planners=order):
            d["setting"] = d.pop("planner")
            d["planner"] = planner
            summary.append(d)
    fields = common.summary_fields()
    fields.insert(fields.index("planner") + 1, "setting")
    common.write_csv(res / "summary.csv", summary, fields)
    drows = []
    for (h, p, s), v in sorted(
        dist.items(), key=lambda kv: (kv[0][0], kv[0][1] != "halo", kv[0][1], SETTINGS.index(kv[0][2]))
    ):
        n = sum(x[0] for x in v)
        drows.append(
            dict(
                hold=h,
                planner=p,
                setting=s,
                loads=len(v),
                placements=n,
                disturbing_placements=sum(x[1] for x in v),
                moves_gt_2cm=sum(x[2] for x in v),
                max_move_m=max(x[3] for x in v),
                loads_stopped_early=sum(x[4] <= EARLY for x in v),
            )
        )
    common.write_csv(res / "disturbance.csv", drows)
    for d in summary:
        print(f"{d['hold']:10s} {d['planner']:22s} {d['setting']:18s} capacity {d['placed_mean']:5.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
