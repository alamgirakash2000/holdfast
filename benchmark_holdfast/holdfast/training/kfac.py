# Adapted from Online-3D-BPP-PCT (https://github.com/alexfrom0815/Online-3D-BPP-PCT),
# Copyright (c) 2026 Hang Zhao, MIT License, and from pytorch-a2c-ppo-acktr-gail
# (https://github.com/ikostrikov/pytorch-a2c-ppo-acktr-gail), Copyright (c) 2017
# Ilya Kostrikov, MIT License. See THIRD_PARTY_NOTICES.md.
"""K-FAC optimizer for ACKTR, the training method of PCT (Zhao et al.).

This follows kfac.py of github.com/alexfrom0815/Online-3D-BPP-PCT (MIT),
which itself follows the ACKTR code of Kostrikov (pytorch-a2c-ppo-acktr). The
defaults are the same: lr 0.25, momentum 0.9, statistics decay 0.99, KL clip
0.001, damping 0.01, statistics every step (Ts = 1) and a new eigen
decomposition every 10 steps (Tf = 10). The code differs in two points, the
method does not:

- The bias of a linear layer is handled by adding a column of ones to its
  input (the usual K-FAC form), instead of splitting it into its own module.
- Output gradients are caught with tensor hooks, so no deprecated module
  backward hook is needed.

Only nn.Linear layers are preconditioned.
"""

from __future__ import annotations

import math

import torch
from torch import nn, optim


class KFAC(optim.Optimizer):
    """K-FAC natural-gradient step with a KL trust region, followed by SGD with momentum.

    The forward hooks collect the input covariance A of every linear layer.
    The output-gradient covariance G is collected during a backward pass while
    `acc_stats` is True (the Fisher pass of ACKTR). `step` preconditions each
    layer gradient with the eigen decompositions of A and G, scales all
    updates so that the KL change stays below kl_clip, and applies SGD.
    """

    def __init__(self, model, lr=0.25, momentum=0.9, stat_decay=0.99, kl_clip=0.001, damping=1e-2, Ts=1, Tf=10):
        """Attach the hooks to every nn.Linear layer of model.

        lr: learning rate, momentum: SGD momentum (the SGD step uses
        lr * (1 - momentum)), stat_decay: running-average decay of the
        covariances, kl_clip: KL trust region, damping: Tikhonov damping,
        Ts: steps between statistics updates, Tf: steps between eigen
        decompositions.
        """
        super().__init__(model.parameters(), dict())
        self.model = model
        self.lr, self.momentum, self.decay = lr, momentum, stat_decay
        self.kl_clip, self.damping, self.Ts, self.Tf = kl_clip, damping, Ts, Tf
        self.steps = 0
        self.acc_stats = False
        self.layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
        self.m_aa, self.m_gg, self.Q_a, self.Q_g, self.d_a, self.d_g = {}, {}, {}, {}, {}, {}
        for m in self.layers:
            m.register_forward_hook(self._hook)
        self.sgd = optim.SGD(model.parameters(), lr=lr * (1 - momentum), momentum=momentum)

    @staticmethod
    def _aug(m, a):
        """Layer input as a 2D matrix, with a column of ones added when the layer has a bias."""
        a = a.reshape(-1, a.shape[-1])
        if m.bias is not None:
            a = torch.cat([a, a.new_ones(a.shape[0], 1)], dim=1)
        return a

    def _update(self, store, m, cov):
        """Running average of a covariance: store[m] = decay * store[m] + (1 - decay) * cov."""
        if m not in store:
            store[m] = cov.clone()
        else:
            store[m].mul_(self.decay).add_(cov, alpha=1 - self.decay)

    def _hook(self, m, inp, out):
        """Forward hook: update the input covariance and register a hook for the output-gradient covariance."""
        if not torch.is_grad_enabled():
            return
        if self.steps % self.Ts == 0:
            a = self._aug(m, inp[0].detach())
            self._update(self.m_aa, m, a.t() @ (a / a.shape[0]))
        if out.requires_grad:

            def save_g(g, m=m):
                """Tensor hook: update the output-gradient covariance during a Fisher pass."""
                if self.acc_stats:
                    g = g.detach().reshape(-1, g.shape[-1])
                    gb = g * g.shape[0]
                    self._update(self.m_gg, m, gb.t() @ (gb / g.shape[0]))

            out.register_hook(save_g)

    def _grad_mat(self, m):
        """Weight gradient of a layer with the bias gradient as an extra last column."""
        g = m.weight.grad
        if m.bias is not None:
            g = torch.cat([g, m.bias.grad[:, None]], dim=1)
        return g

    @torch.no_grad()
    def step(self):
        """Replace each layer gradient with its K-FAC natural gradient, clip by KL, then take the SGD step."""
        updates = {}
        for m in self.layers:
            if m.weight.grad is None or m not in self.m_gg or m not in self.m_aa:
                continue
            if self.steps % self.Tf == 0 or m not in self.Q_a:
                self.d_a[m], self.Q_a[m] = torch.linalg.eigh(self.m_aa[m])
                self.d_g[m], self.Q_g[m] = torch.linalg.eigh(self.m_gg[m])
                self.d_a[m].mul_((self.d_a[m] > 1e-6).float())
                self.d_g[m].mul_((self.d_g[m] > 1e-6).float())
            G = self._grad_mat(m)
            v1 = self.Q_g[m].t() @ G @ self.Q_a[m]
            v2 = v1 / (self.d_g[m][:, None] * self.d_a[m][None, :] + self.damping)
            v = self.Q_g[m] @ v2 @ self.Q_a[m].t()
            updates[m] = v
        vg = 0.0
        for m, v in updates.items():
            vg += float((v * self._grad_mat(m)).sum()) * self.lr * self.lr
        nu = min(1.0, math.sqrt(self.kl_clip / vg)) if vg > 0 else 1.0
        for m, v in updates.items():
            if m.bias is not None:
                m.weight.grad.copy_(v[:, :-1] * nu)
                m.bias.grad.copy_(v[:, -1] * nu)
            else:
                m.weight.grad.copy_(v * nu)
        self.sgd.step()
        self.steps += 1

    def zero_grad(self, set_to_none=False):
        """Clear the gradients of the model parameters."""
        self.sgd.zero_grad(set_to_none=set_to_none)

    def stats_state(self):
        """Checkpoint state: step count, covariance statistics by layer index (on the CPU) and SGD state."""
        idx = {m: i for i, m in enumerate(self.layers)}
        return dict(
            steps=self.steps,
            m_aa={idx[m]: t.cpu() for m, t in self.m_aa.items()},
            m_gg={idx[m]: t.cpu() for m, t in self.m_gg.items()},
            sgd=self.sgd.state_dict(),
        )

    def load_stats_state(self, st, device):
        """Restore a state of stats_state on device. The eigen decompositions are recomputed at the next step."""
        self.steps = int(st["steps"])
        self.m_aa = {self.layers[int(i)]: t.to(device) for i, t in st["m_aa"].items()}
        self.m_gg = {self.layers[int(i)]: t.to(device) for i, t in st["m_gg"].items()}
        self.sgd.load_state_dict(st["sgd"])
        self.Q_a, self.Q_g, self.d_a, self.d_g = {}, {}, {}, {}
