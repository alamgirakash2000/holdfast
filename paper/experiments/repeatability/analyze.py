"""Repeatability study of the paper (Online Resource 2 T2.6a to T2.6c): tables of the loads of run.py.

Writes to --results (rows of the paper run):

- determinism.csv (2): the two runs of HALO on stream 100 with identical
  inputs, compared bag by bag and field by field (wall-clock fields excluded).
  The script prints "determinism: identical on 2 loads" when both runs of the
  pair agree in every compared field.
- repeats.csv (20): the capacity (bags placed before the hold-full point) of
  each hold, planner and stream in each perturbed repeat, with the mean and
  the SD over the repeats
- noise_components.csv (6): per planner and hold, and for both holds
  together, the within-stream SD pooled over the streams, the between-stream
  SD of the stream means within a hold, the one-way ANOVA component of the
  between-stream SD (after the noise part sw^2 / n is taken out) and the noise
  share of the variance, sw^2 / (sw^2 + sb^2)

paper/analysis/make_tables.py builds T2.6a from determinism.csv, T2.6b from
repeats.csv and T2.6c from noise_components.csv. python paper/reproduce.py
compare prints the determinism check and the noise components of a new run
next to those of the paper.

    python paper/reproduce.py repeatability --analyze-only --runs outputs/raw/repeatability
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

WALL = ("wall", "t_pack", "t_phys", "dec_n", "dec_mean", "dec_p90", "dec_max", "time_per_bag")


def determinism(runs: Path):
    from holdfast.sim import measures as MS

    out = []
    for pa in sorted((runs / "determinism_a" / "exec").glob("*.json")):
        pb = runs / "determinism_b" / "exec" / pa.name
        if not pb.exists():
            continue
        xa = json.loads(pa.read_text(encoding="utf-8"))
        xb = json.loads(pb.read_text(encoding="utf-8"))

        def strip(b):
            return {k: v for k, v in b.items() if k != "exec_wall"}

        def row(x):
            return {k: v for k, v in x["row"].items() if k not in WALL and not k.startswith("t_")}

        full = MS.is_full_load(xa) and MS.is_full_load(xb)
        out.append(
            dict(
                hold=xa["row"]["hold"],
                planner=xa["row"]["planner"],
                stream=xa["row"]["seed"],
                placed_run_a=MS.load_measures(xa)["placed"] if full else xa["row"]["n_placed"],
                placed_run_b=MS.load_measures(xb)["placed"] if full else xb["row"]["n_placed"],
                arriving_bags=len(xa["bags"]),
                bag_rows_identical="yes" if [strip(b) for b in xa["bags"]] == [strip(b) for b in xb["bags"]] else "no",
                load_row_identical="yes" if row(xa) == row(xb) else "no",
            )
        )
    return out


def components(rows, holds):
    """Noise components of the capacity of a group of loads (several repeats per stream)."""
    by = {}
    for x in rows:
        by.setdefault((x["hold"], x["seed"]), []).append(x["placed"])
    groups = [np.array(v, float) for v in by.values() if len(v) > 1]
    if not groups:
        return None
    sw2 = float(np.mean([g.var(ddof=1) for g in groups]))  # pooled within-stream variance
    n = float(np.mean([len(g) for g in groups]))
    hv = []
    for h in holds:
        mh = [np.mean(v) for (hh, _), v in by.items() if hh == h and len(v) > 1]
        if len(mh) > 1:
            hv.append(np.var(mh, ddof=1))
    vb = float(np.mean(hv)) if hv else math.nan
    sb2 = max(0.0, vb - sw2 / n)  # one-way ANOVA component
    return dict(
        streams=len(groups),
        repeats=n,
        within_stream_sd=math.sqrt(sw2),
        between_stream_sd_of_means=math.sqrt(vb),
        between_stream_sd_component=math.sqrt(sb2),
        noise_share_of_variance=sw2 / (sw2 + sb2) if sw2 + sb2 > 0 else math.nan,
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Tables of the repeatability study.", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    ap.add_argument(
        "runs",
        nargs="?",
        default=str(common.OUTPUTS / "repeatability"),
        help="output folder of run.py, or the downloaded raw outputs",
    )
    ap.add_argument("--results", default=None, help="folder for the CSV files (default <runs>/results)")
    a = ap.parse_args(argv)
    common.check_install()
    from holdfast.sim import measures as MS

    runs = Path(a.runs)
    res = Path(a.results) if a.results else runs / "results"
    det = determinism(runs)
    if det:
        common.write_csv(res / "determinism.csv", det)
        ok = all(d["bag_rows_identical"] == "yes" and d["load_row_identical"] == "yes" for d in det)
        print(f"determinism: {'identical' if ok else 'DIFFERENT'} on {len(det)} loads")
    rows = []
    for r in range(1, 100):
        folder = runs / f"repeat_{r}" / "exec"
        if folder.exists():
            for x in MS.read_loads(folder):
                x["repeat"] = r
                rows.append(x)
    if not rows:
        print("no perturbed full loads found")
        return 0
    reps = sorted({x["repeat"] for x in rows})
    table = []
    for h, p, s in sorted({(x["hold"], x["planner"], x["seed"]) for x in rows}):
        v = {x["repeat"]: x["placed"] for x in rows if (x["hold"], x["planner"], x["seed"]) == (h, p, s)}
        vals = [v[r] for r in reps if r in v]
        d = dict(hold=h, planner=p, stream=s, **{f"repeat_{r}": v.get(r, "") for r in reps})
        d.update(mean=float(np.mean(vals)), sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else math.nan)
        table.append(d)
    common.write_csv(res / "repeats.csv", table)
    holds = sorted({x["hold"] for x in rows})
    comp = []
    for p in sorted({x["planner"] for x in rows}, key=lambda m: (m != "halo", m)):
        for h in holds + ["both"]:
            c = components([x for x in rows if x["planner"] == p and (h == "both" or x["hold"] == h)], holds)
            if c:
                comp.append(dict(planner=p, hold=h, **c))
    common.write_csv(res / "noise_components.csv", comp)
    for c in comp:
        print(
            f"{c['planner']:22s} {c['hold']:10s} within-stream SD {c['within_stream_sd']:.2f}, "
            f"noise share {c['noise_share_of_variance']:.2f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
