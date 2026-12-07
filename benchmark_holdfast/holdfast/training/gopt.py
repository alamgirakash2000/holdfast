"""GOPT (Xiong et al.) training on the A320 and 737 aft holds with PPO.

PPO follows the official GOPT code (github.com/Xiong5Heng/GOPT, tianshou
on-policy trainer with MaskedPPOPolicy, settings of its cfg/config.yaml):
clip 0.3, GAE lambda 0.96, discount 1, value loss weight 0.5, entropy weight
0.001, Adam lr 7e-5 (eps 1e-5), minibatches of 128, one pass per collect, no
advantage normalization, no gradient clipping. GOPT collects 128 envs x 5
steps = 640 transitions per update. Here W workers x E envs x T steps give
about the same count (default 12 x 4 x 13 = 624).

Reward: the stepwise reward of GOPT is the volume of the placed box over the
container volume. GOPT boxes are 1/10 to 1/2 of the container side, while a
bag here is about 1/500 of the section volume, so that reward is about 10
times smaller than in the GOPT setting. With the GOPT learning rate and no
advantage normalization, PPO barely learns at that scale. The reward here is
10 x the volume share (the unit of the PCT adapter), which puts the per-bag
reward back in the GOPT range, and 0 for a rejected bag.

The episodes, streams (training seeds 10000 and up, both holds), the exact
arm check retry and the end of a training episode after 15 rejects are those
of the PCT trainer (`holdfast.training.pct`, StreamEnv and VecEnv with kind
"gopt"). Training can be resumed: it saves ckpt_latest.pt every save_min
minutes and a snapshot every snapshot_min minutes, and a new call with the
same folder continues from the latest checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

# PPO settings of the GOPT config: clip, GAE lambda, discount, value loss weight,
# entropy weight, Adam learning rate and eps, minibatch size.
CLIP, LAM, GAMMA, VF, ENT, LR, EPS, BATCH = 0.3, 0.96, 1.0, 0.5, 0.001, 7e-5, 1e-5, 128


def train(
    out,
    minutes=480.0,
    workers=12,
    envs_per_worker=4,
    num_steps=13,
    device="cpu",
    save_min=10.0,
    snapshot_min=60.0,
    seed=5,
    piece_minutes=None,
    log_every=5,
):
    """Train the GOPT policy with PPO into the folder out, resuming from out/ckpt_latest.pt if it exists.

    minutes: total training budget (wall-clock minutes, summed over resumed
    calls). piece_minutes: stop this call after that many minutes (None: run
    to the budget). workers x envs_per_worker environments run num_steps
    steps per update. A row of train_log.csv is written every log_every
    updates. When the budget is used up, a final snapshot and a DONE file are
    written. Returns the training state dict.
    """
    import torch

    from holdfast.planners.learned.gopt.model import GOPTPolicy
    from holdfast.training.pct import VecEnv, pick_device, step_policy

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev, dev_text = pick_device(device, torch)
    torch.set_num_threads(4)
    with open(out / "device.txt", "a", encoding="utf-8") as f:
        f.write(
            f"{time.strftime('%Y-%m-%d %H:%M:%S')} torch {torch.__version__}, device {dev_text}, workers "
            f"{workers} x {envs_per_worker} envs, {num_steps} steps\n"
        )
    policy = GOPTPolicy().to(dev)
    opt = torch.optim.Adam(policy.parameters(), lr=LR, eps=EPS)
    state = dict(updates=0, steps=0, episodes=0, minutes=0.0, ep_eps={}, snap_next=snapshot_min)
    latest = out / "ckpt_latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location=dev, weights_only=False)
        policy.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state.update(ck["state"])
        print(f"resumed: {state['updates']} updates, {state['minutes']:.1f} min", flush=True)
    vec = VecEnv(workers, envs_per_worker, kind="gopt")
    for w, n_ep in state.get("ep_eps", {}).items():
        if int(w) < vec.n:
            vec.call(int(w), "set_ep", n_ep)
    obs = vec.reset()
    n = vec.n
    t_start, t_used0, last_save = time.time(), state["minutes"], time.time()
    ep_hist = []
    log_path = out / "train_log.csv"
    fields = [
        "updates",
        "steps",
        "episodes",
        "minutes",
        "steps_per_s",
        "ep_fill_mean",
        "ep_placed_mean",
        "ep_reward_mean",
        "value_loss",
        "clip_loss",
        "entropy",
    ]

    def used():
        """Training minutes used so far, including earlier calls."""
        return t_used0 + (time.time() - t_start) / 60.0

    def save(path):
        """Save model, optimizer and training state (with the episode counters of the workers) atomically."""
        state["minutes"] = used()
        st = dict(state)
        st["ep_eps"] = {str(w): vec.call(w, "state") for w in range(n)}
        tmp = Path(str(path) + ".tmp")
        torch.save(dict(model=policy.state_dict(), config=policy.config, opt=opt.state_dict(), state=st), tmp)
        os.replace(tmp, path)

    try:
        while used() < minutes:
            if piece_minutes is not None and (time.time() - t_start) / 60.0 >= piece_minutes:
                break
            O, A, R, D = [], [], [], []
            for _ in range(num_steps):
                cur, act, rew, done, nxt, infos = step_policy(policy, vec, obs, dev, torch)
                O.append(cur)
                A.append(act)
                R.append(rew)  # 10 x volume share (see the module docstring)
                D.append(done.astype(np.float32))
                for info in infos:
                    if info:
                        ep_hist.append(info)
                        state["episodes"] += 1
                obs = nxt
            T = num_steps
            Ot = torch.from_numpy(np.stack(O)).to(dev).view(T * n, -1)
            At = torch.from_numpy(np.stack(A)).to(dev).view(-1)
            Rt = torch.from_numpy(np.stack(R)).to(dev)
            Dt = torch.from_numpy(np.stack(D)).to(dev)
            with torch.no_grad():
                v_old = policy(Ot)[1].view(T, n)
                logp_old = policy.evaluate_actions(Ot, At)[1]
                _, v_next = policy(torch.from_numpy(obs).to(dev))
                v_next = v_next.view(n)
                adv = torch.zeros(T, n, device=dev)
                g = torch.zeros(n, device=dev)
                for t in reversed(range(T)):
                    vn = v_next if t == T - 1 else v_old[t + 1]
                    delta = Rt[t] + GAMMA * vn * (1 - Dt[t]) - v_old[t]
                    g = delta + GAMMA * LAM * (1 - Dt[t]) * g
                    adv[t] = g
                ret = (adv + v_old).view(-1)
                adv = adv.view(-1)
            perm = torch.randperm(T * n, device=dev)
            for s in range(0, T * n, BATCH):
                b = perm[s : s + BATCH]
                v, logp, ent = policy.evaluate_actions(Ot[b], At[b])
                ratio = torch.exp(logp - logp_old[b])
                clip_loss = -torch.min(ratio * adv[b], ratio.clamp(1 - CLIP, 1 + CLIP) * adv[b]).mean()
                vf_loss = (ret[b] - v.view(-1)).pow(2).mean()
                loss = clip_loss + VF * vf_loss - ENT * ent.mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            state["updates"] += 1
            state["steps"] += T * n
            if state["updates"] % log_every == 0:
                last = ep_hist[-20:]
                row = dict(
                    updates=state["updates"],
                    steps=state["steps"],
                    episodes=state["episodes"],
                    minutes=round(used(), 2),
                    steps_per_s=round(state["steps"] / max(1e-9, used() * 60), 2),
                    ep_fill_mean=round(float(np.mean([e["fill"] for e in last])), 4) if last else "",
                    ep_placed_mean=round(float(np.mean([e["placed"] for e in last])), 1) if last else "",
                    ep_reward_mean=round(float(np.mean([e["reward"] for e in last])), 3) if last else "",
                    value_loss=round(float(vf_loss.detach()), 5),
                    clip_loss=round(float(clip_loss.detach()), 5),
                    entropy=round(float(ent.mean().detach()), 4),
                )
                new = not log_path.exists()
                with open(log_path, "a", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=fields)
                    if new:
                        w.writeheader()
                    w.writerow(row)
                print(json.dumps(row), flush=True)
            if (time.time() - last_save) / 60.0 >= save_min:
                save(latest)
                last_save = time.time()
            if used() >= state["snap_next"]:
                save(latest)
                shutil.copy(latest, out / f"ckpt_u{state['updates']:07d}.pt")
                state["snap_next"] += snapshot_min
    finally:
        save(latest)
        if ep_hist:
            with open(out / "episodes.jsonl", "a", encoding="utf-8") as f:
                for e in ep_hist:
                    f.write(json.dumps(e) + "\n")
        vec.close()
    if used() >= minutes:
        shutil.copy(latest, out / f"ckpt_u{state['updates']:07d}.pt")
        (out / "DONE").write_text(json.dumps(dict(updates=state["updates"], steps=state["steps"])), encoding="utf-8")
    return state


def main(argv=None):
    """Command-line entry point: parse the arguments, train, and print the final training state."""
    ap = argparse.ArgumentParser(description="Train GOPT on the A320 and 737 aft holds.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=480.0)
    ap.add_argument("--piece-minutes", type=float, default=None)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--envs-per-worker", type=int, default=4)
    ap.add_argument("--num-steps", type=int, default=13)
    ap.add_argument("--device", default="cpu", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--snapshot-min", type=float, default=60.0)
    a = ap.parse_args(argv)
    st = train(
        a.out,
        a.minutes,
        a.workers,
        a.envs_per_worker,
        a.num_steps,
        a.device,
        snapshot_min=a.snapshot_min,
        piece_minutes=a.piece_minutes,
    )
    print(json.dumps({k: v for k, v in st.items() if k != "ep_eps"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
