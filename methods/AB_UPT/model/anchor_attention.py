"""Anchor attention (AB-UPT, Alkin et al. 2025, arXiv:2502.09692), written new from the paper.

The UCAE stage-2 processor `ab_upt` (methods/UCAE/model/processors/ab_upt.py) holds `rope_table`, `rope_turn`,
`AnchorBlock` and `CrossBlock` of this file unchanged (and the geometry encoder and positional functions of this
method), so the two implement the same AB-UPT body; tests on both sides compare the source text:

  anchors:  x <- x + Attn(LN x, LN x)          then  x <- x + MLP(LN x)
  queries:  u <- u + Attn(LN u, LN x_anchor)   then  u <- u + MLP(LN u)     (x_anchor = the anchors BEFORE their update)

Queries never influence the anchors or each other, so the output of a query node does not depend on which other
nodes are asked with it: training on a subset of the nodes is exact, not an approximation.

RoPE layout (one place to check against another implementation): `rope_table` gives one angle per (axis, frequency)
in the order [x f_0 .. f_{m-1}, y f_0 .. f_{m-1}, z f_0 .. f_{m-1}]; `rope_turn` rotates the channel pairs
(0, 1), (2, 3), ... of every head by those angles in that order and leaves the last head_dim - 6 m channels as
they are. The frequencies are chosen by the caller (model/positional.py::rope_frequencies). LayerNorms use
eps = 1e-6. Layout, RoPE and eps match the reference implementation (README, "Verification").
"""
import torch
import torch.nn.functional as F
from torch import nn

QUERY_CHUNK = 16384


def rope_table(pos, freqs):
    """pos (N, 3), freqs (m,) -> cos, sin (N, 3 m): one angle per axis and frequency."""
    angle = (pos[:, :, None] * freqs).flatten(1)
    return angle.cos(), angle.sin()


def rope_turn(x, table):
    """x (N, heads, head_dim), table = rope_table of the same nodes: the first 2 * 3m numbers of every head are
    turned in pairs, the rest stay."""
    cos, sin = (t[:, None, :] for t in table)
    p = cos.shape[-1]
    a, b = x[..., 0:2 * p:2], x[..., 1:2 * p:2]
    turned = torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2)
    return torch.cat([turned, x[..., 2 * p:]], -1)


class AnchorBlock(nn.Module):
    def __init__(self, width, heads, mlp_ratio):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width, eps=1e-6), nn.LayerNorm(width, eps=1e-6)
        self.q, self.kv, self.o = nn.Linear(width, width), nn.Linear(width, 2 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, mlp_ratio * width), nn.GELU(), nn.Linear(mlp_ratio * width, width))

    def keys(self, src, table):
        """LN'd anchors (M, width) -> (keys turned by RoPE, values), each (1, heads, M, head_dim)."""
        k, v = self.kv(src).unflatten(-1, (2, self.heads, -1)).unbind(1)
        return rope_turn(k, table).transpose(0, 1)[None], v.transpose(0, 1)[None]

    def read(self, x, table, keys):
        """Nodes x (K, width, LN'd) read from the anchors: -> (K, width)."""
        q = rope_turn(self.q(x).unflatten(-1, (self.heads, -1)), table).transpose(0, 1)[None]
        out = F.scaled_dot_product_attention(q, *keys)
        return self.o(out[0].transpose(0, 1).flatten(1))

    def anchors(self, x, table):
        """One block on the anchors. -> (updated anchors, the keys the queries of this block read)."""
        src = self.norm1(x)
        keys = self.keys(src, table)
        x = x + self.read(src, table, keys)
        return x + self.mlp(self.norm2(x)), keys

    def queries(self, u, table, keys):
        u = u + self.read(self.norm1(u), table, keys)
        return u + self.mlp(self.norm2(u))


class CrossBlock(nn.Module):
    """Pre-norm cross-attention block: tokens read keys/values computed from ANOTHER token set.

      u <- u + Attn(LN_q u, LN_kv src)    then    u <- u + MLP(LN u)

    Used for the geometry block (src = the geometry tokens) and for the cross-branch blocks (src = the anchors of
    the other branch, taken before that block updates them). The source has its own LayerNorm (`norm_kv`), as in a
    Perceiver-style cross-attention block; a cross-branch block that normalizes every token with one LayerNorm is the
    special case norm_q == norm_kv (same weights). RoPE turns the queries by their own positions and the keys by the
    source positions, so here too an attention weight depends on the relative position of the two points.
    """

    def __init__(self, width, heads, mlp_ratio):
        super().__init__()
        self.heads = heads
        self.norm_q, self.norm_kv, self.norm2 = (nn.LayerNorm(width, eps=1e-6) for _ in range(3))
        self.q, self.kv, self.o = nn.Linear(width, width), nn.Linear(width, 2 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, mlp_ratio * width), nn.GELU(), nn.Linear(mlp_ratio * width, width))

    def keys(self, src, table):
        """Source tokens (S, width, not LN'd) -> (keys turned by RoPE, values), each (1, heads, S, head_dim)."""
        k, v = self.kv(self.norm_kv(src)).unflatten(-1, (2, self.heads, -1)).unbind(1)
        return rope_turn(k, table).transpose(0, 1)[None], v.transpose(0, 1)[None]

    def forward(self, u, table, keys):
        q = rope_turn(self.q(self.norm_q(u)).unflatten(-1, (self.heads, -1)), table).transpose(0, 1)[None]
        u = u + self.o(F.scaled_dot_product_attention(q, *keys)[0].transpose(0, 1).flatten(1))
        return u + self.mlp(self.norm2(u))
