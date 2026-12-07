"""Training of the hierarchical RL method of Wang et al. 2026 (two Dueling DQNs).

Settings of the paper (Section IV-A): 16 parallel environments, at most 1e6
interaction steps, an update of the online networks every 4 environment
steps with batches of 64, n-step returns (n = 3) with discount 0.99, noisy
linear layers in the dueling heads, a replay buffer of 1e5 transitions,
500 environment steps before learning starts, gradient clipping at norm 10
(the paper gives no value), target networks synchronized every 1,000 steps,
Adam lr 6.25e-5 (eps 1.5e-4), MSE loss (Eq. 18). The manager and the worker
share the stepwise reward (10 x the bag volume over the section volume, as
for PCT).

The environment (HierarchicalStreamEnv) is one hold and one training stream
(seeds 10000 and up, both holds, as for PCT and GOPT) with three visible
bags. A visible bag without any leaf is rejected at once. The manager
chooses among the others and the worker chooses a leaf. A leaf refused by
the exact arm check is masked and the worker chooses again (12 checks per
bag). A bag whose leaves all fail is rejected with reward 0. A training
episode ends after 15 rejected bags in a row or at the end of the stream.
The paper ends it at the first box that cannot be packed, which in a stream
protocol would end most episodes at the first bag without a slot.

Training can be resumed: the checkpoint holds the networks, optimizers and
counters, and the replay buffer is filled again after a restart.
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

TRAIN_SEED0 = 10000  # first training stream seed
HOLDS = ("a320_aft", "b737_aft")  # training holds
# n-step, discount, batch size, replay capacity, warm-up steps, Adam lr and eps,
# target sync interval (steps), gradient clip norm, environment steps per update
N_STEP, GAMMA, BATCH, CAP, WARM, LR, EPS, SYNC, CLIP, PER = 3, 0.99, 64, 100_000, 500, 6.25e-5, 1.5e-4, 1000, 10.0, 4


class HierarchicalStreamEnv:
    """Training environment of the hierarchical method: one hold, one stream, three visible bags.

    Commands alternate between a manager step ("m", index of a visible bag)
    and worker steps ("w", leaf index) through `act`.
    """

    def __init__(self, hold, rank, n_workers, table=None, max_reject_run=15):
        """Environment of global rank `rank` out of n_workers environments.

        table: reach table of the hold. max_reject_run: rejected bags in a
        row that end a training episode.
        """
        from holdfast.planners import heightmap as P
        from holdfast.planners.common import check_hold
        from holdfast.planners.learned.hierarchical_rl.env import HoldHierarchicalRL

        self.P = P
        self.hold = check_hold(hold)
        self.env = HoldHierarchicalRL(self.hold, table=table)
        self.rank, self.n_workers = int(rank), max(1, int(n_workers))
        self.max_reject_run = max_reject_run
        self.n_ep = 0

    def new_episode(self):
        """Start the next training stream and return the first manager observation."""
        seed = TRAIN_SEED0 + self.rank + self.n_workers * self.n_ep
        self.n_ep += 1
        self.seed = seed
        self.bags = self.P.stream_for(self.hold, seed)
        self.i, self.buf, self.rej_run, self.ep_reward = 0, [], 0, 0.0
        self.env.reset()
        o = self._decide()
        return o if o is not None else self.new_episode()

    def _decide(self):
        """Refill the three visible bags and reject the ones without leaves.

        Returns the manager observation, or None at the end of the episode.
        """
        while self.rej_run < self.max_reject_run:
            while len(self.buf) < 3 and self.i < len(self.bags):
                self.buf.append(self.bags[self.i])
                self.i += 1
            if not self.buf:
                return None
            self.lv = [self.env.leaves(b, None) for b in self.buf]
            keep = [k for k in range(len(self.buf)) if self.lv[k]]
            n_rej = len(self.buf) - len(keep)
            if keep:
                self.buf = [self.buf[k] for k in keep]
                self.lv = [self.lv[k] for k in keep]
                self.rej_run = self.rej_run + n_rej if n_rej else self.rej_run
                return self.env.m_obs(self.buf, [True] * len(self.buf))
            self.rej_run += n_rej
            self.buf = []
        return None

    def act(self, arg):
        """Apply a manager or worker action, arg = (kind, action).

        kind "m": choose visible bag `action`, returns ("w", worker observation).
        kind "w": try leaf `action` of the chosen bag. Returns ("retry",
        worker observation) when the arm check refuses it and leaves and
        budget are left, else ("step", reward, done, next manager observation,
        info) with the episode summary in info when done is True.
        """
        kind, a = arg
        if kind == "m":
            self.j = min(int(a), len(self.buf) - 1)
            self.valid = np.ones(len(self.lv[self.j]), bool)
            self.env.arm.n_checks = 0
            return ("w", self.env.w_obs(self.buf[self.j], self.lv[self.j], self.valid))
        bag, lv = self.buf[self.j], self.lv[self.j]
        leaf = int(a)
        rec = self.env.try_leaf(bag, lv[leaf]) if 0 <= leaf < len(lv) and self.valid[leaf] else None
        if rec is None:
            if 0 <= leaf < len(lv):
                self.valid[leaf] = False
            if self.valid.any() and self.env.budget_left():
                return ("retry", self.env.w_obs(bag, lv, self.valid))
            r = 0.0
            self.rej_run += 1
        else:
            r = 10.0 * bag.volume / self.env.sm.volume
            self.rej_run = 0
        self.buf.pop(self.j)
        self.ep_reward += r
        nxt = self._decide()
        done = nxt is None
        info = {}
        if done:
            sm = self.env.sm
            info = dict(
                fill=sm.fill_rate(),
                placed=len(sm.placed),
                seen=self.i,
                stream=len(self.bags),
                reward=self.ep_reward,
                hold=self.hold,
                seed=self.seed,
            )
            nxt = self.new_episode()
        return ("step", r, done, nxt, info)


class Replay:
    """Ring replay buffer of n-step transitions for the manager and the worker (states stored as float16)."""

    def __init__(self, cap, m_len, w_len):
        """Buffer of cap transitions with manager states of length m_len and worker states of length w_len."""
        f = np.float16
        self.cap, self.n, self.p = cap, 0, 0
        self.sm, self.nsm = np.zeros((cap, m_len), f), np.zeros((cap, m_len), f)
        self.sw, self.nsw = np.zeros((cap, w_len), f), np.zeros((cap, w_len), f)
        self.am, self.aw = np.zeros(cap, np.int64), np.zeros(cap, np.int64)
        self.r, self.g = np.zeros(cap, np.float32), np.zeros(cap, np.float32)

    def add(self, sm, am, sw, aw, R, nsm, nsw, g):
        """Store one transition, overwriting the oldest one when the buffer is full.

        sm, am, sw, aw: states and actions of the manager and the worker. R:
        n-step return. nsm, nsw: next states (None at the episode end). g:
        discount of the bootstrap term (0 at the episode end).
        """
        p = self.p
        self.sm[p], self.am[p], self.sw[p], self.aw[p], self.r[p], self.g[p] = sm, am, sw, aw, R, g
        if nsm is not None:
            self.nsm[p], self.nsw[p] = nsm, nsw
        self.p = (p + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, k, rng):
        """k transitions drawn uniformly with replacement, as a tuple of arrays in the order of `add`."""
        i = rng.integers(0, self.n, k)
        return (self.sm[i], self.am[i], self.sw[i], self.aw[i], self.r[i], self.nsm[i], self.nsw[i], self.g[i])


def _q_act(net, obs, torch, dev):
    """Greedy action of a Q network for a batch of observations (exploration comes from the noisy layers)."""
    with torch.no_grad():
        return net(torch.from_numpy(obs).float().to(dev)).argmax(-1).cpu().numpy()


def train(
    out,
    minutes=480.0,
    workers=16,
    device="cpu",
    seed=7,
    save_min=10.0,
    snapshot_min=60.0,
    piece_minutes=None,
    max_steps=1_000_000,
    log_every=200,
):
    """Train the manager and worker networks into the folder out, resuming from out/ckpt_latest.pt if it exists.

    minutes: total training budget (wall-clock minutes, summed over resumed
    calls). piece_minutes: stop this call after that many minutes (None: run
    to the budget). workers: number of environment processes (one
    environment each). max_steps: limit of environment steps. When the
    budget or the step limit is reached, a final snapshot and a DONE file are
    written. Returns the training state dict.
    """
    import torch

    from holdfast.planners.learned.hierarchical_rl.env import M_LEN, W_LEN
    from holdfast.planners.learned.hierarchical_rl.model import Manager, Worker
    from holdfast.training.pct import VecEnv, pick_device

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev, dev_text = pick_device(device, torch)
    torch.set_num_threads(4)
    with open(out / "device.txt", "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} torch {torch.__version__}, device {dev_text}, {workers} envs\n")
    nets = dict(m=Manager().to(dev), w=Worker().to(dev))
    tgt = dict(m=Manager().to(dev), w=Worker().to(dev))
    opts = {k: torch.optim.Adam(nets[k].parameters(), lr=LR, eps=EPS) for k in nets}
    state = dict(updates=0, steps=0, episodes=0, minutes=0.0, ep_eps={}, snap_next=snapshot_min, last_sync=0)
    latest = out / "ckpt_latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location=dev, weights_only=False)
        for k in nets:
            nets[k].load_state_dict(ck[k])
            opts[k].load_state_dict(ck["opt_" + k])
        state.update(ck["state"])
        print(f"resumed: {state['steps']} steps, {state['minutes']:.1f} min", flush=True)
    for k in nets:
        tgt[k].load_state_dict(nets[k].state_dict())
        tgt[k].eval()
    vec = VecEnv(workers, 1, kind="hierarchical_rl")
    for w, n_ep in state.get("ep_eps", {}).items():
        if int(w) < vec.n:
            vec.call(int(w), "set_ep", n_ep)
    n = vec.n
    om = vec.reset()
    rep = Replay(CAP, M_LEN, W_LEN)
    traj = [[] for _ in range(n)]
    t_start, t_used0, last_save = time.time(), state["minutes"], time.time()
    steps_here = 0
    ep_hist, losses = [], []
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
        "loss_m",
        "loss_w",
    ]

    def used():
        """Training minutes used so far, including earlier calls."""
        return t_used0 + (time.time() - t_start) / 60.0

    def save(path):
        """Save networks, optimizers and training state (with the episode counters of the environments) atomically."""
        state["minutes"] = used()
        st = dict(state)
        st["ep_eps"] = {str(w): vec.call(w, "state") for w in range(n)}
        d = dict(state=st, config={})
        for k in nets:
            d[k] = nets[k].state_dict()
            d["opt_" + k] = opts[k].state_dict()
        tmp = Path(str(path) + ".tmp")
        torch.save(d, tmp)
        os.replace(tmp, path)

    def emit(e, final):
        """Move the finished n-step transitions of environment e into the replay buffer (all of them when final)."""
        tr = traj[e]
        while tr and (final or len(tr) > N_STEP):
            k = len(tr) if final else N_STEP
            k = min(k, N_STEP)
            R = sum((GAMMA**i) * tr[i]["r"] for i in range(k))
            if final and len(tr) <= N_STEP:
                rep.add(tr[0]["sm"], tr[0]["am"], tr[0]["sw"], tr[0]["aw"], R, None, None, 0.0)
            else:
                nx = tr[N_STEP]
                rep.add(tr[0]["sm"], tr[0]["am"], tr[0]["sw"], tr[0]["aw"], R, nx["sm"], nx["sw"], GAMMA**N_STEP)
            tr.pop(0)

    def update():
        """One gradient step of the manager and the worker on a replay batch (MSE to the n-step target)."""
        sm, am, sw, aw, R, nsm, nsw, g = rep.sample(BATCH, rng)
        T = lambda x: torch.from_numpy(np.asarray(x, np.float32)).to(dev)  # noqa: E731
        R, g = T(R), T(g)
        out_l = {}
        for k, s, a, ns in (("m", sm, am, nsm), ("w", sw, aw, nsw)):
            net = nets[k]
            net.reset_noise()
            q = net(T(s)).gather(1, torch.from_numpy(a).to(dev)[:, None]).squeeze(1)
            with torch.no_grad():
                tgt[k].reset_noise()
                qn = tgt[k](T(ns)).max(-1).values
                qn = torch.where(qn < -1e8, torch.zeros_like(qn), qn)
                y = R + g * qn
            loss = (q - y).pow(2).mean()
            opts[k].zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
            opts[k].step()
            out_l[k] = float(loss.detach())
        return out_l

    try:
        while used() < minutes and state["steps"] < max_steps:
            if piece_minutes is not None and (time.time() - t_start) / 60.0 >= piece_minutes:
                break
            nets["m"].reset_noise()
            nets["w"].reset_noise()
            am = _q_act(nets["m"], om, torch, dev)
            for e in range(n):
                vec.send(e, "act", ("m", int(am[e])))
            ow = np.stack([vec.recv(e)[1] for e in range(n)])
            res = [None] * n
            aw = np.zeros(n, np.int64)
            cur = ow.copy()
            pend = list(range(n))
            while pend:
                a = _q_act(nets["w"], cur[pend], torch, dev)
                for e, ai in zip(pend, a):
                    vec.send(e, "act", ("w", int(ai)))
                new = []
                for e, ai in zip(pend, a):
                    r = vec.recv(e)
                    if r[0] == "retry":
                        cur[e] = r[1]
                        new.append(e)
                    else:
                        aw[e] = ai
                        res[e] = r
                pend = new
            nom = np.stack([r[3] for r in res])
            for e in range(n):
                _, rew, done, _, info = res[e]
                traj[e].append(dict(sm=om[e], am=int(am[e]), sw=cur[e], aw=int(aw[e]), r=float(rew)))
                emit(e, final=bool(done))
                if info:
                    ep_hist.append(info)
                    state["episodes"] += 1
            om = nom
            state["steps"] += n
            steps_here += n
            if rep.n >= WARM:
                for _ in range(max(1, n // PER)):
                    losses.append(update())
                    state["updates"] += 1
            if state["steps"] - state["last_sync"] >= SYNC:
                for k in nets:
                    tgt[k].load_state_dict(nets[k].state_dict())
                state["last_sync"] = state["steps"]
            if state["updates"] and state["updates"] % log_every < max(1, n // PER) and losses:
                last = ep_hist[-20:]
                row = dict(
                    updates=state["updates"],
                    steps=state["steps"],
                    episodes=state["episodes"],
                    minutes=round(used(), 2),
                    steps_per_s=round(steps_here / max(1e-9, time.time() - t_start), 2),
                    ep_fill_mean=round(float(np.mean([x["fill"] for x in last])), 4) if last else "",
                    ep_placed_mean=round(float(np.mean([x["placed"] for x in last])), 1) if last else "",
                    ep_reward_mean=round(float(np.mean([x["reward"] for x in last])), 3) if last else "",
                    loss_m=round(float(np.mean([x["m"] for x in losses[-50:]])), 5),
                    loss_w=round(float(np.mean([x["w"] for x in losses[-50:]])), 5),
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
                shutil.copy(latest, out / f"ckpt_s{state['steps']:08d}.pt")
                state["snap_next"] += snapshot_min
    finally:
        save(latest)
        if ep_hist:
            with open(out / "episodes.jsonl", "a", encoding="utf-8") as f:
                for x in ep_hist:
                    f.write(json.dumps(x) + "\n")
        vec.close()
    if used() >= minutes or state["steps"] >= max_steps:
        shutil.copy(latest, out / f"ckpt_s{state['steps']:08d}.pt")
        (out / "DONE").write_text(json.dumps(dict(updates=state["updates"], steps=state["steps"])), encoding="utf-8")
    return state


def main(argv=None):
    """Command-line entry point: parse the arguments, train, and print the final training state."""
    ap = argparse.ArgumentParser(description="Train the hierarchical DQN of Wang et al. 2026 on the holds.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=480.0)
    ap.add_argument("--piece-minutes", type=float, default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--device", default="cpu", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--snapshot-min", type=float, default=60.0)
    a = ap.parse_args(argv)
    st = train(a.out, a.minutes, a.workers, a.device, snapshot_min=a.snapshot_min, piece_minutes=a.piece_minutes)
    print(json.dumps({k: v for k, v in st.items() if k != "ep_eps"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
