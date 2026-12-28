"""Geometry encoder of AB-UPT (supernode pooling + Transformer), written from the paper.

Input: the coordinates of the geometry points only (here the nodes of the surface branch, or every node in one-branch
mode). Steps (paper Sec. 3, App. A.2):

  1. pick S supernodes among the geometry points (uniformly at random while training; a fixed draw, seeded by the
     point count, at inference, so a rerun gives the same result);
  2. GNO-style pooling: every supernode s gathers geometry points p (below), message
     m_p = MLP(sincos[s - p, |s - p|]) (the supernode position relative to the point, and the distance), mean over p;
  3. the absolute supernode position is embedded (sincos) and concatenated AFTER the pooling, then projected to d;
  4. `geometry_blocks` pre-norm self-attention blocks over the supernode tokens (the paper uses one), with RoPE.

Neighbourhood of a supernode, at most k = `geometry_neighbors` points:
  radius 0                    the k nearest points;
  radius r, 'nearest'         the k nearest points closer than r;
  radius r, 'index'           the first k points closer than r in point order: a radius search capped at k that
                              scans the points in order (what torch_cluster's radius does on CUDA, so the reference
                              implementation's DrivAerML weights see the neighbourhoods they were trained with).
The supernode is always one of its own neighbours (distance 0) except under 'index' when k earlier points are within r.
Distances are exact fp32 differences (no |x|^2 + |y|^2 - 2xy shortcut, which loses the small distances at coordinates
of order 10^3), compared squared against r^2, in chunks; no torch_cluster.
"""
import torch
from torch import nn

from model.anchor_attention import AnchorBlock, rope_table
from model.checkpointing import run_checkpointed
from model.positional import sincos_embed

CDIST_ENTRIES = 1 << 25          # point-pair coordinates held at once in the neighbour search (~128 MB fp32)
NEIGHBOR_SELECTIONS = ('nearest', 'index')


def nearest_within(centres, points, k, radius, selection='nearest'):
    """Neighbours of every centre among `points`. -> (index (S, k), valid (S, k) bool); invalid columns are padding
    (fewer than k points within the radius). k is clipped to the number of points."""
    if selection not in NEIGHBOR_SELECTIONS:
        raise ValueError(f"neighbour selection must be one of {NEIGHBOR_SELECTIONS}, got {selection!r}")
    n = points.shape[0]
    k = min(k, n)
    r2 = float(radius) ** 2
    by_index = selection == 'index' and radius > 0
    order = torch.arange(n, device=points.device)
    chunk = max(1, CDIST_ENTRIES // max(3 * n, 1))
    index, valid = [], []
    with torch.no_grad():
        for part in centres.split(chunk):
            d2 = (part[:, None, :] - points[None, :, :]).pow(2).sum(-1)                # (chunk, n) exact fp32
            within = d2 < r2 if radius > 0 else torch.ones_like(d2, dtype=torch.bool)
            if by_index:                     # the k lowest point indices among those within the radius
                key = torch.where(within, order, n)
                i = key.topk(k, dim=1, largest=False).indices
            else:
                i = d2.topk(k, dim=1, largest=False).indices
            index.append(i)
            valid.append(within.gather(1, i))
    return torch.cat(index), torch.cat(valid)


class GeometryEncoder(nn.Module):
    def __init__(self, width, heads, mlp_ratio, supernodes, radius=0.0, neighbors=32, blocks=1, selection='nearest'):
        super().__init__()
        if selection not in NEIGHBOR_SELECTIONS:
            raise ValueError(f"geometry_neighbor_selection must be one of {NEIGHBOR_SELECTIONS}, got {selection!r}")
        self.width, self.supernodes, self.radius, self.neighbors = width, supernodes, float(radius), neighbors
        self.selection = selection
        self.message = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.project = nn.Linear(2 * width, width)
        self.blocks = nn.ModuleList(AnchorBlock(width, heads, mlp_ratio) for _ in range(blocks))

    def select(self, n, device):
        """Indices of the supernodes among n geometry points."""
        s = min(self.supernodes, n)
        if s >= n:
            return torch.arange(n, device=device)
        if self.training:
            return torch.randperm(n, device=device)[:s]
        return torch.randperm(n, generator=torch.Generator().manual_seed(n + 1))[:s].to(device)

    def pool(self, coords, sup):
        """Supernode pooling: -> (tokens (S, d) before the Transformer blocks, supernode coordinates (S, 3))."""
        centres = coords[sup]
        index, valid = nearest_within(centres, coords, self.neighbors, self.radius, self.selection)
        rel = centres[:, None] - coords[index]                                       # (S, k, 3) supernode - point
        feats = torch.cat([rel, rel.norm(dim=-1, keepdim=True)], -1)                 # (S, k, 4)
        msg = self.message(sincos_embed(feats.flatten(0, 1), self.width)).unflatten(0, index.shape)
        w = valid.to(msg.dtype)[..., None]
        pooled = (msg * w).sum(1) / w.sum(1).clamp_min(1)
        tokens = self.project(torch.cat([pooled, sincos_embed(centres, self.width).to(pooled.dtype)], -1))
        return tokens, centres

    def forward(self, coords, freqs, supernode_index=None, checkpointing=False):
        """coords (Ng, 3) model coordinates of the geometry points -> (tokens (S, d), RoPE table of the supernodes).
        `supernode_index` (optional) fixes the supernodes instead of drawing them."""
        sup = supernode_index if supernode_index is not None else self.select(coords.shape[0], coords.device)
        tokens, centres = self.pool(coords, sup)
        table = rope_table(centres, freqs)
        for block in self.blocks:
            tokens, _ = run_checkpointed(block.anchors, tokens, table, enabled=checkpointing)
        return tokens, table
