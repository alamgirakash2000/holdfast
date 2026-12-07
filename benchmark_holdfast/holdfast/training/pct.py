# The actor-critic update follows Online-3D-BPP-PCT (https://github.com/alexfrom0815/Online-3D-BPP-PCT),
# Copyright (c) 2026 Hang Zhao, MIT License, and the sampled Fisher loss of ACKTR follows
# pytorch-a2c-ppo-acktr-gail (https://github.com/ikostrikov/pytorch-a2c-ppo-acktr-gail),
# Copyright (c) 2017 Ilya Kostrikov, MIT License. See THIRD_PARTY_NOTICES.md.
"""PCT (Zhao et al.) training on the A320 and 737 aft holds with the robot access mask.

The loop follows train_tools.py of the PCT code
(github.com/alexfrom0815/Online-3D-BPP-PCT): n-step returns (5 steps),
discount 1.0, actor loss plus critic loss with weight 1 and no entropy term,
gradient clipping at 0.5, and ACKTR (K-FAC, see `holdfast.training.kfac`) by
default, or A2C with Adam.
The reward of a placement is 10 times the bag volume over the section volume,
as in PCT. The differences from PCT all come from the online stream protocol
of HoldFast:

- An episode is one bag stream (`holdfast.planners.heightmap.stream_for`). A
  bag with no feasible leaf is rejected and the stream goes on, as for every
  HoldFast reference planner. It is not a decision and gives no transition.
  In training an episode also ends after 15 rejected bags in a row, which
  saves time once the hold is full. The evaluation always runs the whole
  stream.
- When the exact arm check refuses the chosen leaf, that leaf is masked and
  the policy samples again from the same state. The stored state is the last
  one, so the log-probability in the update is the one the action came from.

Training streams use seeds 10000 and up (environment g takes 10000 + g, then
steps of the number of environments), which never meet the report seeds 0 to
19, the tuning seeds 100 to 199 or the test seeds of the A220 and A321neo
holds. Only the A320 and 737 holds are used.

The extended PCT paper (Zhao et al., arXiv 2504.04421) uses 64 parallel
environments and 5 rollout steps per update (Appendix D.6), ACKTR, discount
1 and equal actor and critic loss weights (Appendix A). 16 worker processes
with 4 environments each give the same 64.

The run can be resumed: it saves ckpt_latest.pt every save_min minutes and a
snapshot every snapshot_min minutes, and a new call with the same output
folder continues from ckpt_latest.pt.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

TRAIN_SEED0 = 10000  # first training stream seed
HOLDS = ("a320_aft", "b737_aft")  # training holds, environment g uses HOLDS[g % 2]


# ---------------------------------------------------------------------- env
class StreamEnv:
    """Training environment: one hold, one bag stream at a time, PCT graph observations.

    Each decision chooses a leaf (candidate placement) for the current bag.
    Bags without a feasible leaf are rejected without a decision.
    """

    def __init__(self, hold, rank, n_workers, max_reject_run=15, leaves=None, internal=None, table=None, env_cls=None):
        """Environment of global rank `rank` out of n_workers environments.

        max_reject_run: rejected bags in a row that end a training episode.
        leaves, internal: PCT leaf and internal node counts (defaults of
        `holdfast.planners.learned.pct.env`). table: reach table of the hold.
        env_cls: another observation class on the same leaves (for GOPT), or
        None for the PCT observation.
        """
        from holdfast.planners import heightmap as P
        from holdfast.planners.common import check_hold
        from holdfast.planners.learned.pct.env import INTERNAL, LEAVES, HoldPCT

        self.P = P
        self.hold = check_hold(hold)
        if env_cls is not None:
            # another observation on the same leaves (GOPT, holdfast.planners.learned.gopt)
            self.pct = env_cls(self.hold, table=table)
        else:
            self.pct = HoldPCT(self.hold, table=table, internal=internal or INTERNAL, leaves=leaves or LEAVES)
        self.rank, self.n_workers = int(rank), max(1, int(n_workers))
        self.max_reject_run = max_reject_run
        self.n_ep = 0
        self.rng = np.random.default_rng(TRAIN_SEED0 + self.rank)

    def new_episode(self):
        """Start the next training stream of this environment and return the first observation."""
        seed = TRAIN_SEED0 + self.rank + self.n_workers * self.n_ep
        self.n_ep += 1
        self.seed = seed
        self.bags = self.P.stream_for(self.hold, seed)
        self.i = 0
        self.rej_run = 0
        self.n_rej = 0
        self.ep_reward = 0.0
        self.pct.reset()
        obs = self._advance()
        if obs is None:  # nothing fits at all (should not happen): try the next stream
            return self.new_episode()
        return obs

    def _advance(self):
        """Move to the next bag that has leaves and return its observation, or None at the episode end."""
        while self.i < len(self.bags) and self.rej_run < self.max_reject_run:
            bag = self.bags[self.i]
            self.pct.arm.n_checks = 0
            lv = self.pct.leaves(bag, self.rng)
            if lv:
                self.cur = (bag, lv, np.ones(len(lv), bool))
                return self.pct.obs(bag, lv)
            self.i += 1
            self.rej_run += 1
            self.n_rej += 1
        return None

    def act(self, leaf):
        """Try leaf index `leaf` for the current bag.

        Returns ("retry", obs) when the arm check refuses the leaf and other
        leaves and check budget are left (the refused leaf is masked in obs).
        Otherwise returns ("step", reward, done, next_obs, info), where info
        holds the episode summary when done is True and the next episode has
        already started.
        """
        bag, lv, valid = self.cur
        rec = None
        if 0 <= leaf < len(lv) and valid[leaf]:
            rec = self.pct.try_leaf(bag, lv[leaf])
        if rec is None:
            if 0 <= leaf < len(lv):
                valid[leaf] = False
            if valid.any() and self.pct.budget_left():
                return ("retry", self.pct.obs(bag, lv, valid))
            self.i += 1
            self.rej_run += 1
            self.n_rej += 1
            reward = 0.0
        else:
            self.i += 1
            self.rej_run = 0
            reward = 10.0 * bag.volume / self.pct.sm.volume
        self.ep_reward += reward
        nxt = self._advance()
        info = {}
        done = nxt is None
        if done:
            sm = self.pct.sm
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
        return ("step", reward, done, nxt, info)


def _env_cls(kind):
    """Observation class of a training kind: None for "pct", HoldGOPT for "gopt"."""
    if kind == "pct":
        return None
    if kind == "gopt":
        from holdfast.planners.learned.gopt.env import HoldGOPT

        return HoldGOPT
    raise ValueError(kind)


def _make_envs(ranks, n_total, kind="pct"):
    """Environments for the given global ranks (kind "pct", "gopt" or "hierarchical_rl"), one reach table per hold."""
    from holdfast.robot.reach import ReachTable

    tables = {}
    envs = []
    for g in ranks:
        hold = HOLDS[g % len(HOLDS)]
        if hold not in tables:
            tables[hold] = ReachTable(hold)
        if kind == "hierarchical_rl":
            # hierarchical DQN of Wang et al. 2026 (holdfast.planners.learned.hierarchical_rl)
            from holdfast.training.hierarchical_rl import HierarchicalStreamEnv

            envs.append(HierarchicalStreamEnv(hold, g, n_total, table=tables[hold]))
            continue
        envs.append(StreamEnv(hold, g, n_total, table=tables[hold], env_cls=_env_cls(kind)))
    return envs


def _serve(envs, cmd, arg):
    """Run one command ("reset", "act", "state" or "set_ep") on a local environment and return its answer."""
    if cmd == "reset":
        return envs[arg].new_episode()
    if cmd == "act":
        e, leaf = arg
        return envs[e].act(leaf)
    if cmd == "state":
        return envs[arg].n_ep
    if cmd == "set_ep":
        e, n = arg
        envs[e].n_ep = int(n)
        return True
    raise ValueError(cmd)


def worker(remote, ranks, n_total, kind="pct"):
    """Worker process loop: build the environments of `ranks` and answer commands from the pipe until "close"."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    envs = _make_envs(ranks, n_total, kind)
    while True:
        cmd, arg = remote.recv()
        if cmd == "close":
            remote.close()
            break
        remote.send(_serve(envs, cmd, arg))


class VecEnv:
    """Vector of training environments.

    n_workers processes with envs_per_worker environments each, or
    envs_per_worker environments in this process when n_workers is 0.
    Environment g trains on HOLDS[g % 2].
    """

    def __init__(self, n_workers, envs_per_worker=1, kind="pct"):
        """Start the environments of a training kind ("pct", "gopt" or "hierarchical_rl")."""
        epw = max(1, int(envs_per_worker))
        self.local = n_workers == 0
        self.epw = epw
        self.n = epw if self.local else n_workers * epw
        if self.local:
            self.envs = _make_envs(range(self.n), self.n, kind)
            self._pending = {}
            return
        ctx = mp.get_context("spawn")
        self.remotes, self.procs = [], []
        for w in range(n_workers):
            a, b = ctx.Pipe()
            ranks = list(range(w * epw, (w + 1) * epw))
            p = ctx.Process(target=worker, args=(b, ranks, self.n, kind), daemon=True)
            p.start()
            b.close()
            self.remotes.append(a)
            self.procs.append(p)

    def _where(self, g):
        """(worker index, local index) of environment g."""
        return g // self.epw, g % self.epw

    def _arg(self, cmd, e, arg):
        """Command argument for local environment e."""
        if cmd in ("reset", "state"):
            return e
        return (e, arg)

    def send(self, g, cmd, arg=None):
        """Send a command to environment g without waiting for the answer."""
        w, e = self._where(g)
        if self.local:
            self._pending[g] = _serve(self.envs, cmd, self._arg(cmd, g, arg))
        else:
            self.remotes[w].send((cmd, self._arg(cmd, e, arg)))

    def recv(self, g):
        """Answer of the last command sent to environment g."""
        if self.local:
            return self._pending.pop(g)
        return self.remotes[self._where(g)[0]].recv()

    def call(self, g, cmd, arg=None):
        """Send a command to environment g and return its answer."""
        self.send(g, cmd, arg)
        return self.recv(g)

    def reset(self):
        """Start an episode in every environment and return the stacked first observations."""
        for g in range(self.n):
            self.send(g, "reset")
        return np.stack([self.recv(g) for g in range(self.n)])

    def close(self):
        """Stop the worker processes (nothing to do for local environments)."""
        if self.local:
            return
        for r in self.remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=10)


def step_policy(policy, vec, obs, device, torch):
    """Take one decision in every environment, sampling again while the arm check refuses the leaf.

    Returns (observations the actions came from, actions, rewards, done
    flags, next observations, episode infos), one entry per environment.
    """
    n = vec.n
    cur = obs.copy()
    pending = list(range(n))
    act = np.zeros(n, np.int64)
    res = [None] * n
    while pending:
        with torch.no_grad():
            a, _, _ = policy.act(torch.from_numpy(cur[pending]).to(device))
        a = a.cpu().numpy()
        for w, ai in zip(pending, a):
            vec.send(w, "act", int(ai))
        new = []
        for w, ai in zip(pending, a):
            r = vec.recv(w)
            if r[0] == "retry":
                cur[w] = r[1]
                new.append(w)
            else:
                act[w] = ai
                res[w] = r
        pending = new
    rew = np.array([r[1] for r in res], np.float32)
    done = np.array([r[2] for r in res], bool)
    nxt = np.stack([r[3] for r in res])
    infos = [r[4] for r in res]
    return cur, act, rew, done, nxt, infos


# ---------------------------------------------------------------------- train
def pick_device(want, torch):
    """Torch device for "auto", "cuda" or "cpu", and a text that says which device was chosen and why."""
    if want == "cpu":
        return torch.device("cpu"), "cpu (asked)"
    if torch.cuda.is_available():
        return torch.device("cuda", 0), f"cuda ({torch.cuda.get_device_name(0)})"
    if want == "cuda":
        print("CUDA was asked for but is not available, using the CPU", flush=True)
    return torch.device("cpu"), "cpu (no CUDA)"


def train(
    out,
    minutes=60.0,
    workers=0,
    device="auto",
    algo="acktr",
    num_steps=5,
    lr_a2c=1e-6,
    save_min=10.0,
    snapshot_min=60.0,
    log_every=10,
    seed=4,
    piece_minutes=None,
    envs_per_worker=1,
):
    """Train the PCT policy into the folder out, resuming from out/ckpt_latest.pt if it exists.

    minutes: total training budget (wall-clock minutes, summed over resumed
    calls). piece_minutes: stop this call after that many minutes (None: run
    to the budget). workers: environment processes (0 runs the environments
    in this process). algo: "acktr" (K-FAC) or "a2c" (Adam with lr_a2c).
    num_steps: rollout steps per update. A row of train_log.csv is written
    every log_every updates. When the budget is used up, a final snapshot and
    a DONE file are written. Returns the training state dict.
    """
    import torch

    from holdfast.planners.learned.pct.model import PCTPolicy
    from holdfast.training.kfac import KFAC

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev, dev_text = pick_device(device, torch)
    torch.set_num_threads(1 if workers > 0 else max(1, torch.get_num_threads()))
    with open(out / "device.txt", "a", encoding="utf-8") as f:
        f.write(
            f"{time.strftime('%Y-%m-%d %H:%M:%S')} torch {torch.__version__}, device {dev_text}, "
            f"workers {workers}, envs per worker {envs_per_worker}, algo {algo}\n"
        )
    policy = PCTPolicy().to(dev)
    opt = KFAC(policy) if algo == "acktr" else torch.optim.Adam(policy.parameters(), lr=lr_a2c)
    from holdfast.robot.payload import gripper_name

    state = dict(updates=0, steps=0, episodes=0, minutes=0.0, ep_eps={}, snap_next=snapshot_min, gripper=gripper_name())
    latest = out / "ckpt_latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location=dev, weights_only=False)
        policy.load_state_dict(ck["model"])
        if algo == "acktr" and ck.get("algo") == "acktr":
            opt.load_stats_state(ck["opt"], dev)
        elif algo != "acktr" and ck.get("algo") != "acktr":
            opt.load_state_dict(ck["opt"])
        state.update(ck["state"])
        print(
            f"resumed from {latest}: {state['updates']} updates, {state['steps']} steps, {state['minutes']:.1f} min",
            flush=True,
        )
    vec = VecEnv(workers, envs_per_worker)
    for w, n_ep in state.get("ep_eps", {}).items():
        if int(w) < vec.n:
            vec.call(int(w), "set_ep", n_ep)
    obs = vec.reset()
    n = vec.n
    log_path = out / "train_log.csv"
    ep_hist = []
    t_start = time.time()
    t_used0 = state["minutes"]
    last_save = time.time()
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
        "action_loss",
        "entropy",
        "skipped",
    ]

    def save(path):
        """Save model, optimizer and training state (with the episode counters of the environments) atomically."""
        state["minutes"] = t_used0 + (time.time() - t_start) / 60.0
        st = dict(state)
        st["ep_eps"] = {str(w): vec.call(w, "state") for w in range(n)}
        ck = dict(
            model=policy.state_dict(),
            config=policy.config,
            algo=algo,
            state=st,
            opt=opt.stats_state() if algo == "acktr" else opt.state_dict(),
        )
        tmp = Path(str(path) + ".tmp")
        torch.save(ck, tmp)
        os.replace(tmp, path)

    try:
        while t_used0 + (time.time() - t_start) / 60.0 < minutes:
            if piece_minutes is not None and (time.time() - t_start) / 60.0 >= piece_minutes:
                break
            O, A, R, M = [], [], [], []
            for _ in range(num_steps):
                cur, act, rew, done, nxt, infos = step_policy(policy, vec, obs, dev, torch)
                O.append(cur)
                A.append(act)
                R.append(rew)
                M.append(1.0 - done.astype(np.float32))
                for info in infos:
                    if info:
                        ep_hist.append(info)
                        state["episodes"] += 1
                obs = nxt
            Ot = torch.from_numpy(np.stack(O)).to(dev)  # (T, n, N, 9)
            At = torch.from_numpy(np.stack(A)).to(dev)
            Rt = torch.from_numpy(np.stack(R)).to(dev)[..., None]
            Mt = torch.from_numpy(np.stack(M)).to(dev)[..., None]
            with torch.no_grad():
                _, _, nv = policy(torch.from_numpy(obs).to(dev))
            ret = torch.zeros(num_steps + 1, n, 1, device=dev)
            ret[-1] = nv
            for t in reversed(range(num_steps)):
                ret[t] = ret[t + 1] * Mt[t] + Rt[t]  # discount 1.0, as in PCT
            T = num_steps
            v, logp, ent = policy.evaluate_actions(Ot.view(T * n, *Ot.shape[2:]), At.view(-1))
            v = v.view(T, n, 1)
            logp = logp.view(T, n, 1)
            adv = ret[:-1] - v
            vloss = adv.pow(2).mean()
            aloss = -(adv.detach() * logp).mean()
            if algo == "acktr" and opt.steps % opt.Ts == 0:
                # Fisher pass of ACKTR: sampled policy and value targets give the K-FAC statistics
                policy.zero_grad()
                pg_f = -logp.mean()
                noise = torch.randn_like(v)
                vf_f = -(v - (v + noise).detach()).pow(2).mean()
                opt.acc_stats = True
                (pg_f + vf_f).backward(retain_graph=True)
                opt.acc_stats = False
            opt.zero_grad()
            (aloss + vloss).backward()
            gnorm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            if torch.isfinite(gnorm) and torch.isfinite(vloss) and torch.isfinite(aloss):
                opt.step()
            else:
                # safety guard, not part of PCT: a non-finite update is never applied
                state["skipped"] = state.get("skipped", 0) + 1
                opt.zero_grad()
                print(f"skipped a non-finite update at update {state['updates']}", flush=True)
            state["updates"] += 1
            state["steps"] += T * n
            if state["updates"] % log_every == 0:
                last = ep_hist[-20:]
                mins = t_used0 + (time.time() - t_start) / 60.0
                row = dict(
                    updates=state["updates"],
                    steps=state["steps"],
                    episodes=state["episodes"],
                    minutes=round(mins, 2),
                    steps_per_s=round(state["steps"] / max(1e-9, mins * 60.0), 2),
                    ep_fill_mean=round(float(np.mean([e["fill"] for e in last])), 4) if last else "",
                    ep_placed_mean=round(float(np.mean([e["placed"] for e in last])), 1) if last else "",
                    ep_reward_mean=round(float(np.mean([e["reward"] for e in last])), 3) if last else "",
                    value_loss=round(float(vloss.detach()), 5),
                    action_loss=round(float(aloss.detach()), 5),
                    entropy=round(float(ent.detach()), 4),
                    skipped=state.get("skipped", 0),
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
            mins = t_used0 + (time.time() - t_start) / 60.0
            if mins >= state["snap_next"]:
                save(latest)
                shutil.copy(latest, out / f"ckpt_u{state['updates']:07d}.pt")
                state["snap_next"] = state["snap_next"] + snapshot_min
    finally:
        save(latest)
        if ep_hist:
            with open(out / "episodes.jsonl", "a", encoding="utf-8") as f:
                for e in ep_hist:
                    f.write(json.dumps(e) + "\n")
        vec.close()
    if t_used0 + (time.time() - t_start) / 60.0 >= minutes:
        shutil.copy(latest, out / f"ckpt_u{state['updates']:07d}.pt")
        (out / "DONE").write_text(json.dumps(dict(updates=state["updates"], steps=state["steps"])), encoding="utf-8")
    return state


def main(argv=None):
    """Command-line entry point: parse the arguments, train, and print the final training state."""
    ap = argparse.ArgumentParser(description="Train PCT on the A320 and 737 aft holds.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=60.0, help="total training time, also over resumes")
    ap.add_argument("--piece-minutes", type=float, default=None, help="stop this call after this time")
    ap.add_argument("--workers", type=int, default=0, help="env processes, 0 runs the envs in this process")
    ap.add_argument(
        "--envs-per-worker", type=int, default=1, help="environments per process (PCT uses 64 parallel environments)"
    )
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--algo", default="acktr", choices=["acktr", "a2c"])
    ap.add_argument("--num-steps", type=int, default=5)
    ap.add_argument("--save-min", type=float, default=10.0)
    ap.add_argument("--snapshot-min", type=float, default=60.0)
    ap.add_argument("--log-every", type=int, default=10)
    a = ap.parse_args(argv)
    st = train(
        a.out,
        a.minutes,
        a.workers,
        a.device,
        a.algo,
        a.num_steps,
        save_min=a.save_min,
        snapshot_min=a.snapshot_min,
        log_every=a.log_every,
        piece_minutes=a.piece_minutes,
        envs_per_worker=a.envs_per_worker,
    )
    print(json.dumps({k: v for k, v in st.items() if k != "ep_eps"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
