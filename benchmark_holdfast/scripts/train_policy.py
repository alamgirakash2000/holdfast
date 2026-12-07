"""Train one of the learned reference planners with the settings of the paper, then select its checkpoint.

    python scripts/train_policy.py pct
    python scripts/train_policy.py gopt --out outputs/train/gopt
    python scripts/train_policy.py hierarchical_rl --select-only

The planner is pct (PCT, Zhao et al.), gopt (GOPT, Xiong et al.) or
hierarchical_rl (hierarchical RL, Wang et al.). Training runs on the A320
and 737-800 aft holds, on training streams with seeds 10000 and up, for 480
minutes by default (as in the paper, --minutes changes it). A run is
resumable: the same command continues from <out>/ckpt_latest.pt. After the
training, the last four snapshots (--last) are scored on the development
streams 100 to 104 of both holds (mean planned fill) and the best one is
copied to <out>/best.pt. --select-only skips the training and --no-select
skips the selection. To use the checkpoint, point the model setting of the
planner config to that file (see docs/planner_api.md).

Paper settings: PCT with ACKTR, 8 worker processes with 8 environments each
and 5 rollout steps (a GPU is used when one is available), checkpoint chosen
with one visible bag. GOPT with PPO, 8 workers with 6 environments each and
13 rollout steps on the CPU. The hierarchical RL method with 16 environments
(a GPU is used when one is available). GOPT and the hierarchical method
choose their checkpoint with three visible bags. --workers and --device
override the paper setting.
"""

from __future__ import annotations

import argparse
import json
import sys

from holdfast import paths

# Paper settings per planner: worker processes, environments per worker, rollout steps, device, and the
# number K of extra visible bags in the checkpoint selection.
PAPER = {
    "pct": dict(workers=8, envs_per_worker=8, device="auto", select_K=0),
    "gopt": dict(workers=8, envs_per_worker=6, num_steps=13, device="cpu", select_K=2),
    "hierarchical_rl": dict(workers=16, device="auto", select_K=2),
}


def main(argv=None) -> int:
    """Train and select as the command line asks.

    Returns 0 when a best checkpoint was selected or no selection was asked, else 1.
    """
    ap = argparse.ArgumentParser(
        description="Train a learned reference planner and select its checkpoint.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("planner", choices=sorted(PAPER))
    ap.add_argument("--out", default=None, help="training folder (default outputs/train/<planner>)")
    ap.add_argument("--minutes", type=float, default=480.0, help="total training time, also over resumes")
    ap.add_argument("--workers", type=int, default=None, help="worker processes (default: the paper setting)")
    ap.add_argument(
        "--device", default=None, choices=["auto", "cuda", "cpu"], help="training device (default: the paper setting)"
    )
    ap.add_argument("--select-only", action="store_true", help="skip the training, only select the checkpoint")
    ap.add_argument("--no-select", action="store_true", help="train only")
    ap.add_argument("--last", type=int, default=4, help="snapshots scored in the selection")
    a = ap.parse_args(argv)
    s = dict(PAPER[a.planner])
    out = a.out or str(paths.OUTPUTS / "train" / a.planner)
    workers = a.workers if a.workers is not None else s["workers"]
    device = a.device or s["device"]
    if a.device is None and device == "auto" and a.planner == "hierarchical_rl":
        device = "cuda"
    if not a.select_only:
        if a.planner == "pct":
            from holdfast.training.pct import train

            train(out, minutes=a.minutes, workers=workers, device=device, envs_per_worker=s["envs_per_worker"])
        elif a.planner == "gopt":
            from holdfast.training.gopt import train

            train(
                out,
                minutes=a.minutes,
                workers=workers,
                envs_per_worker=s["envs_per_worker"],
                num_steps=s["num_steps"],
                device=device,
            )
        else:
            from holdfast.training.hierarchical_rl import train

            train(out, minutes=a.minutes, workers=workers, device=device)
    if a.no_select:
        return 0
    if a.planner == "pct":
        from holdfast.planners.learned.pct.policy import select_checkpoint
    elif a.planner == "gopt":
        from holdfast.planners.learned.gopt.policy import select_checkpoint
    else:
        from holdfast.planners.learned.hierarchical_rl.policy import select_checkpoint
    best, scores = select_checkpoint(out, K=s["select_K"], last=a.last)
    print(json.dumps(dict(best=best, scores=scores), indent=1))
    return 0 if best else 1


if __name__ == "__main__":
    sys.exit(main())
