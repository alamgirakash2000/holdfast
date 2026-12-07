"""Manager and worker networks of Wang et al. 2026 (Section III-C to III-E).

Each network: MLP embedding blocks per node type to d_model = 128, an
attention module of three Transformer encoder layers (multi-head
self-attention and a feed-forward sub-layer, residual connections and layer
normalization, padding nodes masked in the attention logits), the global
feature as the mean of all valid node features, each candidate feature
concatenated with it and passed through an MLP block (the enhanced feature
f*), then a Dueling DQN head with noisy linear layers (Eqs. 15-17):
V(s) = MLP_V(mean f*), A(s, a) = MLP_A(f*_a), Q = V + A - mean_a A.
The paper does not give the number of heads or the feed-forward width. This
port uses 4 heads and 256 (twice d_model, as GOPT).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from holdfast.planners.learned.hierarchical_rl.env import split_m, split_w

D = 128


class NoisyLinear(nn.Module):
    """Factorized Gaussian noisy linear layer (Fortunato et al. 2018), sigma0 0.5."""

    def __init__(self, i, o, sigma0=0.5):
        """i, o: input and output size. sigma0: initial noise scale."""
        super().__init__()
        self.i, self.o = i, o
        self.w_mu = nn.Parameter(torch.empty(o, i))
        self.w_sig = nn.Parameter(torch.empty(o, i))
        self.b_mu = nn.Parameter(torch.empty(o))
        self.b_sig = nn.Parameter(torch.empty(o))
        self.register_buffer("e_i", torch.zeros(i))
        self.register_buffer("e_o", torch.zeros(o))
        r = 1 / math.sqrt(i)
        nn.init.uniform_(self.w_mu, -r, r)
        nn.init.uniform_(self.b_mu, -r, r)
        nn.init.constant_(self.w_sig, sigma0 * r)
        nn.init.constant_(self.b_sig, sigma0 * r)
        self.reset_noise()

    @staticmethod
    def _f(x):
        return x.sign() * x.abs().sqrt()

    def reset_noise(self):
        """Draw new factorized noise for the input and output sides."""
        self.e_i.copy_(self._f(torch.randn(self.i, device=self.e_i.device)))
        self.e_o.copy_(self._f(torch.randn(self.o, device=self.e_o.device)))

    def forward(self, x):
        """Linear layer with noisy weights in training mode and the mean weights in evaluation mode."""
        if self.training:
            w = self.w_mu + self.w_sig * torch.outer(self.e_o, self.e_i)
            b = self.b_mu + self.b_sig * self.e_o
            return F.linear(x, w, b)
        return F.linear(x, self.w_mu, self.b_mu)


def mlp(i, o=D):
    """Two-layer MLP with a ReLU and a hidden width of D."""
    return nn.Sequential(nn.Linear(i, D), nn.ReLU(), nn.Linear(D, o))


class Branch(nn.Module):
    """Shared body of the manager and the worker: tokens -> attention -> f* -> dueling Q."""

    def __init__(self, inputs):
        """inputs: the feature size of each node type, in token order."""
        super().__init__()
        self.emb = nn.ModuleList([mlp(i) for i in inputs])
        layer = nn.TransformerEncoderLayer(D, 4, 2 * D, dropout=0.0, batch_first=True)
        self.att = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
        self.enh = mlp(2 * D)
        self.v = nn.Sequential(NoisyLinear(D, D), nn.ReLU(), NoisyLinear(D, 1))
        self.a = nn.Sequential(NoisyLinear(D, D), nn.ReLU(), NoisyLinear(D, 1))

    def q(self, tokens, masks, cand):
        """Q values (B, n) of the candidates, with masked candidates at -1e9.

        tokens and masks are lists with one entry per node type, and cand is
        the index of the node type whose nodes are the candidates."""
        x = torch.cat([e(t) for e, t in zip(self.emb, tokens)], dim=1)
        m = torch.cat(masks, dim=1) > 0.5
        # an all-masked row would give NaN: keep at least the first token
        safe = m.clone()
        safe[:, 0] = True
        f = self.att(x, src_key_padding_mask=~safe)
        g = (f * safe[..., None]).sum(1) / safe.sum(1, keepdim=True)
        s = sum(t.shape[1] for t in tokens[:cand])
        fc = f[:, s : s + tokens[cand].shape[1]]
        cm = masks[cand] > 0.5
        fs = self.enh(torch.cat([fc, g[:, None].expand_as(fc)], dim=-1))
        cmf = cm.float()[..., None]
        n = cmf.sum(1).clamp(min=1.0)
        v = self.v((fs * cmf).sum(1) / n)
        a = self.a(fs).squeeze(-1)
        a_mean = (a * cm.float()).sum(1, keepdim=True) / n
        qv = v + a - a_mean
        return qv.masked_fill(~cm, -1e9)

    def reset_noise(self):
        """Draw new noise in every noisy layer."""
        for mod in self.modules():
            if isinstance(mod, NoisyLinear):
                mod.reset_noise()


class Manager(Branch):
    """The manager: Q values over the visible bags (box nodes N_t)."""

    def __init__(self):
        """Node types: packed boxes (6 numbers) and visible bags (3 numbers)."""
        super().__init__([6, 3])

    def forward(self, o):
        """Q values (B, NN) of the visible bags from flat manager observations o (B, M_LEN)."""
        b, bm, n, nm = split_m(o)
        return self.q([b, n], [bm, nm], 1)


class Worker(Branch):
    """The worker: Q values over the leaves (candidate poses) of the chosen bag."""

    def __init__(self):
        """Node types: packed boxes (6 numbers), leaves (6 numbers) and the chosen bag (3 numbers)."""
        super().__init__([6, 6, 3])

    def forward(self, o):
        """Q values (B, NL) of the leaves from flat worker observations o (B, W_LEN)."""
        b, bm, lv, lm, nt = split_w(o)
        return self.q([b, lv, nt[:, None]], [bm, lm, torch.ones_like(nt[:, :1])], 1)
