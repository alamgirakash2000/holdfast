# Adapted from Online-3D-BPP-PCT (https://github.com/alexfrom0815/Online-3D-BPP-PCT),
# Copyright (c) 2026 Hang Zhao, MIT License. Its attention model follows
# attention-learn-to-route (https://github.com/wouterkool/attention-learn-to-route),
# Copyright (c) 2018 Wouter Kool, MIT License. See THIRD_PARTY_NOTICES.md.
"""The PCT policy network, a port of attention_model.py, graph_encoder.py and
model.py of github.com/alexfrom0815/Online-3D-BPP-PCT (MIT license,
copyright Hang Zhao). It is rewritten to read the graph layout of
holdfast.planners.learned.pct.env, with the same structure and defaults:

- three node-wise MLPs (internal, leaf, current item) to a 64-d embedding,
- one graph attention layer (one head, skip connections, a 128-unit feed
  forward block), where padded nodes get no attention (-30 in training and
  minus infinity in evaluation, as in the original),
- a global context, the mean of the valid node embeddings, projected,
- a pointer over the leaf nodes: the context attends to the leaf keys, with
  tanh clipping at 10, and a softmax over the feasible leaves only,
- a linear critic on the projected context.

The original masks infeasible leaves softly (it multiplies the softmax by the
mask and renormalizes). A softmax over the feasible leaves only gives the
same distribution, and this module uses that form because it avoids the
1e-20 terms.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from holdfast.planners.learned.pct.env import INTERNAL, INTERNAL_LEN, LEAVES


def _orth(module, gain):
    nn.init.orthogonal_(module.weight.data, gain=gain)
    if module.bias is not None:
        nn.init.constant_(module.bias.data, 0.0)
    return module


def _mlp(n_in, embed):
    g = nn.init.calculate_gain("leaky_relu")
    return nn.Sequential(_orth(nn.Linear(n_in, 32), g), nn.LeakyReLU(), _orth(nn.Linear(32, embed), g))


class Attention(nn.Module):
    """Multi-head self-attention over the graph nodes, with padded nodes masked out."""

    def __init__(self, embed, heads=1):
        """embed: embedding size. heads: number of attention heads."""
        super().__init__()
        self.h = heads
        self.d = embed // heads
        self.Wq = nn.Linear(embed, embed, bias=False)
        self.Wk = nn.Linear(embed, embed, bias=False)
        self.Wv = nn.Linear(embed, embed, bias=False)
        self.Wo = nn.Linear(embed, embed)
        for p in self.parameters():
            s = 1.0 / math.sqrt(p.size(-1))
            p.data.uniform_(-s, s)

    def forward(self, x, pad, evaluate):
        """x (B, N, E) node embeddings, pad (B, N) True for padded nodes. Returns (B, N, E).

        Padded nodes get -30 in the attention logits in training and minus
        infinity in evaluation."""
        B, N, E = x.shape
        q = self.Wq(x).view(B, N, self.h, self.d).transpose(1, 2)
        k = self.Wk(x).view(B, N, self.h, self.d).transpose(1, 2)
        v = self.Wv(x).view(B, N, self.h, self.d).transpose(1, 2)
        comp = q @ k.transpose(-1, -2) / math.sqrt(self.d)  # (B, h, N, N)
        m = pad[:, None, None, :].expand_as(comp)
        comp = comp.masked_fill(m, -math.inf if evaluate else -30.0)
        att = torch.softmax(comp, dim=-1).masked_fill(m, 0.0)
        out = (att @ v).transpose(1, 2).reshape(B, N, E)
        return self.Wo(out)


class Layer(nn.Module):
    """One graph attention layer: self-attention and a feed-forward block, each with a skip connection."""

    def __init__(self, embed, heads=1, ff=128):
        """embed: embedding size. heads: attention heads. ff: width of the feed-forward block."""
        super().__init__()
        self.att = Attention(embed, heads)
        self.ff = nn.Sequential(nn.Linear(embed, ff), nn.ReLU(), nn.Linear(ff, embed))

    def forward(self, x, pad, evaluate):
        """Apply the layer to node embeddings x (B, N, E), with pad (B, N) True for padded nodes."""
        x = x + self.att(x, pad, evaluate)
        return x + self.ff(x)


class PCTPolicy(nn.Module):
    """Actor and critic of PCT on the graph of env.HoldPCT (see the module docstring)."""

    def __init__(
        self,
        internal=INTERNAL,
        leaves=LEAVES,
        internal_len=INTERNAL_LEN,
        embed=64,
        layers=1,
        heads=1,
        ff=128,
        tanh_clip=10.0,
    ):
        """internal, leaves: node rows of the graph. internal_len: numbers read per internal node.
        embed: embedding size. layers, heads, ff: attention layers, heads and feed-forward width.
        tanh_clip: clipping of the leaf logits. The settings are kept in self.config for checkpoints."""
        super().__init__()
        self.n_int, self.n_leaf, self.int_len = internal, leaves, internal_len
        self.config = dict(
            internal=internal,
            leaves=leaves,
            internal_len=internal_len,
            embed=embed,
            layers=layers,
            heads=heads,
            ff=ff,
            tanh_clip=tanh_clip,
        )
        self.embed = embed
        self.clip = tanh_clip
        self.int_embed = _mlp(internal_len, embed)
        self.leaf_embed = _mlp(8, embed)
        self.next_embed = _mlp(6, embed)
        self.layers = nn.ModuleList([Layer(embed, heads, ff) for _ in range(layers)])
        self.project_node = nn.Linear(embed, 3 * embed, bias=False)
        self.project_ctx = nn.Linear(embed, embed, bias=False)
        self.critic = _orth(nn.Linear(embed, 1), math.sqrt(2))

    def forward(self, obs, evaluate=False):
        """obs (B, N, 9). Returns log-probabilities over the leaves (B, L),
        the leaf validity (B, L) and the value (B, 1)."""
        a, b = self.n_int, self.n_int + self.n_leaf
        valid = obs[:, :, 8] > 0.5
        pad = ~valid
        e_int = self.int_embed(obs[:, :a, : self.int_len])
        e_leaf = self.leaf_embed(obs[:, a:b, :8])
        e_next = self.next_embed(obs[:, b:, :6])
        x = torch.cat([e_int, e_leaf, e_next], dim=1)
        for layer in self.layers:
            x = layer(x, pad, evaluate)
        x = x * valid[..., None].float()
        ctx = x.sum(1) / valid.sum(1, keepdim=True).clamp(min=1).float()
        ctx = self.project_ctx(ctx)
        gk, _, _ = self.project_node(x).chunk(3, dim=-1)
        logits = (gk[:, a:b] @ ctx[:, :, None]).squeeze(-1) / math.sqrt(self.embed)
        logits = torch.tanh(logits) * self.clip
        leaf_ok = valid[:, a:b]
        logits = logits.masked_fill(~leaf_ok, -1e9)
        logp = torch.log_softmax(logits, dim=-1)
        return logp, leaf_ok, self.critic(ctx)

    def act(self, obs, deterministic=False):
        """Choose a leaf per graph: the most likely one when deterministic, else a sample.

        Returns (leaf indices (B,), their log-probabilities (B, 1), values (B, 1))."""
        logp, ok, v = self.forward(obs, evaluate=deterministic)
        if deterministic:
            a = logp.argmax(dim=-1)
        else:
            a = torch.distributions.Categorical(logits=logp).sample()
        return a, logp.gather(1, a[:, None]), v

    def evaluate_actions(self, obs, actions):
        """For training: values (B, 1), log-probabilities (B, 1) of the given leaf actions, and the mean entropy."""
        logp, ok, v = self.forward(obs)
        dist = torch.distributions.Categorical(logits=logp)
        return v, logp.gather(1, actions.view(-1, 1)), dist.entropy().mean()
