"""Training of the three learned reference planners with the settings of the paper (Online Resource 1 F1.1).

PCT, GOPT and the hierarchical RL method each train for 480 minutes on
training streams (seeds 10000 and up) of the A320 and 737-800 aft holds, in
the planned (kinematic) environment of the benchmark, one planner after the
other into <out>/<planner>/. A snapshot of the weights is saved every 60
minutes. After the training, the last four snapshots of each run are scored on
development streams 100 to 104 of both holds by the mean planned fill (placed
bag volume over the volume of the hold section, in planned loads), and the
best one is copied to best.pt. Training needs the training extra of the
benchmark: pip install -e "benchmark_holdfast[train]".

Paper settings:
- PCT: ACKTR, 5 rollout steps, 8 worker processes with 8 environments each,
  a GPU when one is available, checkpoint chosen with one visible bag (K = 0)
- GOPT: PPO, 13 rollout steps, 8 worker processes with 6 environments each,
  CPU, checkpoint chosen with three visible bags (K = 2)
- hierarchical RL: two Dueling DQNs (manager and worker), at most 1,000,000
  environment steps, 16 environments, a GPU when one is available,
  checkpoint chosen with K = 2
In the paper run, PCT and hierarchical RL trained on a GeForce RTX 4060 mobile
GPU and GOPT on 8 CPU worker processes of a 24-core workstation. --procs and
--hours are accepted, as in every experiment, but not used: the number of
workers is the paper setting of each planner.

    python paper/reproduce.py policy_training
    python paper/reproduce.py policy_training gopt --minutes 60

A run saves ckpt_latest.pt every 10 minutes, and the same command resumes
from <out>/<planner>/ckpt_latest.pt. The training stops after a fixed time,
so the number of updates depends on the speed of the machine, and a new
training gives new weights and curves, not the shipped ones. --smoke trains
each planner for 1.5 minutes with 2 workers (1 environment per worker for PCT
and GOPT), saves a snapshot every 0.5 minutes and scores the last snapshot on
stream 100 of the A320 hold, about two minutes per planner and no real
training. A full run into the folder of a smoke run would resume from its
checkpoint.

Results in <out>/<planner>/:

- train_log.csv: the training curve, one row every few updates
- ckpt_*.pt: the snapshots (ckpt_u<update>.pt for PCT and GOPT,
  ckpt_s<environment steps>.pt for hierarchical RL), and ckpt_latest.pt for
  the resume
- select.csv: the score of each scored snapshot on each development stream
- best.json and best.pt: the selected snapshot, its score and the scores of
  all scored snapshots, and a copy of its weights

The trained weights of the paper are the benchmark assets
benchmark_holdfast/assets/checkpoints/pct.pt, gopt.pt and hierarchical_rl.pt,
downloaded by benchmark_holdfast/scripts/download_assets.py. The raw outputs
hold no training runs. To evaluate a newly trained checkpoint in the
benchmark, copy the planner config, change its name and point its model
setting to the new best.pt, see benchmark_holdfast/docs/planner_api.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

PAPER = {
    "pct": dict(workers=8, envs_per_worker=8, device="auto", select_K=0),
    "gopt": dict(workers=8, envs_per_worker=6, num_steps=13, device="cpu", select_K=2),
    "hierarchical_rl": dict(workers=16, device="auto", select_K=2),
}


def train(planner: str, out: Path, minutes: float, smoke: bool):
    s = dict(PAPER[planner])
    extra = dict(save_min=0.5, snapshot_min=0.5) if smoke else {}
    workers = 2 if smoke else s["workers"]
    if planner == "pct":
        from holdfast.training.pct import train as fit

        fit(
            out,
            minutes=minutes,
            workers=workers,
            device=s["device"],
            envs_per_worker=1 if smoke else s["envs_per_worker"],
            **extra,
        )
    elif planner == "gopt":
        from holdfast.training.gopt import train as fit

        fit(
            out,
            minutes=minutes,
            workers=workers,
            envs_per_worker=1 if smoke else s["envs_per_worker"],
            num_steps=s["num_steps"],
            device=s["device"],
            **extra,
        )
    else:
        from holdfast.training.hierarchical_rl import train as fit

        fit(
            out,
            minutes=minutes,
            workers=workers,
            device="cuda" if s["device"] == "auto" and _cuda() else "cpu",
            **extra,
        )


def _cuda() -> bool:
    import torch

    return torch.cuda.is_available()


def select(planner: str, out: Path, smoke: bool):
    if planner == "pct":
        from holdfast.planners.learned.pct.policy import select_checkpoint
    elif planner == "gopt":
        from holdfast.planners.learned.gopt.policy import select_checkpoint
    else:
        from holdfast.planners.learned.hierarchical_rl.policy import select_checkpoint
    kw = dict(holds=("a320_aft",), seeds=(100,), last=1) if smoke else {}
    return select_checkpoint(out, K=PAPER[planner]["select_K"], **kw)


def main(argv=None) -> int:
    ap = common.parser("Train the learned reference planners with the paper settings.", "policy_training")
    ap.add_argument("planners", nargs="*", help="planners to train: " + ", ".join(PAPER) + " (default all three)")
    ap.add_argument("--minutes", type=float, default=480.0, help="training time per planner")
    ap.add_argument(
        "--select-only",
        action="store_true",
        help="skip the training and only select the checkpoint from the snapshots in the output folder",
    )
    a = ap.parse_args(argv)
    common.check_install()
    minutes = 1.5 if a.smoke else a.minutes
    bad = [p for p in a.planners if p not in PAPER]
    if bad:
        ap.error(f"unknown planners {bad}, choose from {', '.join(PAPER)}")
    for p in a.planners or list(PAPER):
        out = Path(a.out) / p
        if not a.select_only:
            print(f"training {p} for {minutes} minutes into {out}", flush=True)
            train(p, out, minutes, a.smoke)
        best, scores = select(p, out, a.smoke)
        print(json.dumps(dict(planner=p, best=best, scores=scores), indent=1, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
