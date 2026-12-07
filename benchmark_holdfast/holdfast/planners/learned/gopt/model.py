# The attention and transformer blocks are adapted from Machine-Learning-Collection
# (https://github.com/aladdinpersson/Machine-Learning-Collection), Copyright (c) 2020
# Aladdin Persson, MIT License. The initialization helper follows pytorch-a2c-ppo-acktr-gail,
# Copyright (c) 2017 Ilya Kostrikov, MIT License. See THIRD_PARTY_NOTICES.md.
"""Network of the GOPT reference planner (Packing Transformer).

The network follows the paper: Heng Xiong, Changrong Guo, Jian Peng, Kai Ding,
Wenjie Chen, Xuchong Qiu, Long Bai and Jianfeng Xu, "GOPT: Generalizable
Online 3D Bin Packing via Transformer-Based Deep Reinforcement Learning",
IEEE Robotics and Automation Letters 9(11), 2024. The items (the bag in its
orientations) and the placements (candidate leaves) are embedded by two small
encoders. A stack of encoder blocks then applies self-attention to the items,
self-attention to the placements, and attention of each set over the other.
The actor scores every item-placement pair by a dot product of the two
embeddings, and the critic maps the summed item and placement embeddings to
one value. The sizes are those of the GOPT paper settings: embedding 128, one
head, three blocks, forward expansion 2, no dropout.

Changes for the cargo hold (see holdfast.planners.learned.gopt.env): six item
tokens (the six orientations of the bag), and the logit of a placement is the
score of the orientation that the placement uses. Placements that are not
valid get a logit of -1e8.

The attention and transformer blocks are adapted from Machine-Learning-Collection
(https://github.com/aladdinpersson/Machine-Learning-Collection), Copyright (c)
2020 Aladdin Persson, MIT License. The weight initialization helper follows
pytorch-a2c-ppo-acktr-gail (https://github.com/ikostrikov/pytorch-a2c-ppo-acktr-gail),
Copyright (c) 2017 Ilya Kostrikov, MIT License. See THIRD_PARTY_NOTICES.md.
The rest is written from the GOPT paper and contains no code from the GOPT
repository.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from holdfast.planners.learned.gopt.env import K_PLACEMENT, N_ROT, split_obs


class Attention(nn.Module):
    """Scaled dot-product attention with one bias-free projection per head
    dimension and an output layer (Persson's transformer block)."""

    def __init__(self, embed_size, heads):
        super().__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads
        assert self.head_dim * heads == embed_size, "the embedding size must be a multiple of the heads"
        self.values = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.keys = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.queries = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.fc_out = nn.Linear(heads * self.head_dim, embed_size)

    def forward(self, query, keys, values):
        """Attention of the query tokens (N, q, E) over the key and value tokens (N, k, E)."""
        n = query.shape[0]
        v_len, k_len, q_len = values.shape[1], keys.shape[1], query.shape[1]
        v = self.values(values.reshape(n, v_len, self.heads, self.head_dim))
        k = self.keys(keys.reshape(n, k_len, self.heads, self.head_dim))
        q = self.queries(query.reshape(n, q_len, self.heads, self.head_dim))
        energy = torch.einsum("nqhd,nkhd->nhqk", [q, k])
        weights = torch.softmax(energy / (self.embed_size ** (1 / 2)), dim=3)
        out = torch.einsum("nhql,nlhd->nqhd", [weights, v]).reshape(n, q_len, self.heads * self.head_dim)
        return self.fc_out(out)


class TransformerBlock(nn.Module):
    """Attention, then a feed-forward layer, each with a residual connection and
    layer normalization (Persson's transformer block)."""

    def __init__(self, embed_size, heads, dropout, forward_expansion):
        super().__init__()
        self.attention = Attention(embed_size, heads)
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_size, forward_expansion * embed_size),
            nn.ReLU(),
            nn.Linear(forward_expansion * embed_size, embed_size),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value):
        """Output tokens of the same shape as the query tokens."""
        attention = self.attention(query, key, value)
        x = self.dropout(self.norm1(attention + query))
        forward = self.feed_forward(x)
        return self.dropout(self.norm2(forward + x))


class EncoderBlock(nn.Module):
    """One block of the GOPT encoder: self-attention of the items and of the
    placements, then the placements attend to the items and the items attend
    to the placements. The attribute names match the trained weights."""

    def __init__(self, embed_size, heads, forward_expansion, dropout):
        super().__init__()

        def block():
            return TransformerBlock(embed_size, heads, dropout, forward_expansion)

        self.item_embedding = block()
        self.ems_embedding = block()
        self.ems_on_item = block()
        self.item_on_ems = block()

    def forward(self, items, places):
        """(new item tokens, new placement tokens)."""
        items_self = self.item_embedding(items, items, items)
        places_self = self.ems_embedding(places, places, places)
        places_new = self.ems_on_item(places_self, items_self, items_self)
        items_new = self.item_on_ems(items_self, places_self, places_self)
        return items_new, places_new


def init(module, weight_init, bias_init, gain=1):
    """Initialize the weight and bias of a layer in place and return it."""
    weight_init(module.weight.data, gain=gain)
    bias_init(module.bias.data)
    return module


def init_(m):
    """Orthogonal weights with the leaky ReLU gain and zero bias."""
    return init(m, nn.init.orthogonal_, lambda x: nn.init.constant_(x, 0), nn.init.calculate_gain("leaky_relu"))


def _dense(n_in, n_out):
    """A linear layer with init_ and a leaky ReLU."""
    return nn.Sequential(init_(nn.Linear(n_in, n_out)), nn.LeakyReLU())


class GOPTPolicy(nn.Module):
    """Actor and critic of the GOPT planner, sharing the encoder."""

    def __init__(self, k=K_PLACEMENT, embed=128, heads=1, layers=3, forward_expansion=2, dropout=0.0):
        super().__init__()
        self.config = dict(
            k=k, embed=embed, heads=heads, layers=layers, forward_expansion=forward_expansion, dropout=dropout
        )
        self.k = k
        self.item_encoder = nn.Sequential(init_(nn.Linear(3, 32)), nn.LeakyReLU(), init_(nn.Linear(32, embed)))
        self.placement_encoder = nn.Sequential(init_(nn.Linear(6, 32)), nn.LeakyReLU(), init_(nn.Linear(32, embed)))
        self.backbone = nn.ModuleList([EncoderBlock(embed, heads, forward_expansion, dropout) for _ in range(layers)])
        self.a1 = _dense(embed, embed)
        self.a2 = _dense(embed, embed)
        self.c1 = _dense(embed, embed)
        self.c2 = _dense(embed, embed)
        self.c3 = nn.Sequential(
            init_(nn.Linear(2 * embed, embed)),
            nn.LeakyReLU(),
            init_(nn.Linear(embed, embed)),
            nn.LeakyReLU(),
            init_(nn.Linear(embed, 1)),
        )

    def forward(self, obs):
        """(logits over the k placements with the invalid ones at -1e8, value) of a batch of observations."""
        valid, orient, items, places = split_obs(obs, self.k)
        it = self.item_encoder(items)
        pl = self.placement_encoder(places)
        for layer in self.backbone:
            it, pl = layer(it, pl)
        scores = torch.bmm(self.a1(it), self.a2(pl).permute(0, 2, 1))  # (B, 6, k)
        idx = orient.clamp(min=0).long().unsqueeze(1)  # (B, 1, k)
        logits = scores.gather(1, idx).squeeze(1)
        vm = valid > 0.5
        logits = logits.masked_fill(~vm, -1e8)
        ci = self.c1(it).sum(dim=-2)
        ce = (self.c2(pl) * vm[..., None].float()).sum(dim=-2)
        v = self.c3(torch.cat((ci, ce), dim=-1))
        return logits, v

    def act(self, obs, greedy=False):
        """(action, its log probability, value): the best placement if greedy, else a sample."""
        logits, v = self(obs)
        d = torch.distributions.Categorical(logits=logits)
        a = logits.argmax(-1) if greedy else d.sample()
        return a, d.log_prob(a), v

    def evaluate_actions(self, obs, a):
        """(value, log probability of the actions, entropy) for the PPO update."""
        logits, v = self(obs)
        d = torch.distributions.Categorical(logits=logits)
        return v, d.log_prob(a), d.entropy()


assert N_ROT == 6
