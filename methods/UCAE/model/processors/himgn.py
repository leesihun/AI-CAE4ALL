"""Hierarchical MeshGraphNets core (HI-MGN = methods/MeshGraphNets with use_multiscale; ported, nothing imported).

Level 0 is the mesh, levels 1 .. L are coarse graphs that `prepare` builds for every sample (seeds and clusters from a
per-analysis disk cache when training with one)
(model/processors/himgn_hierarchy.py: seeds by farthest point sampling, clusters by hops, edge inputs divided by the
mean edge length of their level). Every level has directed edges with a latent e; the node latent x of level 0 is
the input h. MLP = Linear - SiLU - Linear - SiLU - Linear - LayerNorm, all `width` wide.

  edge encoder   e = MLP(edge_attr_l)                                  one per level, 4 numbers per edge
  GnBlock        de_sr = MLP([x_s, x_r, e_sr])                         s sender, r receiver
                 x_r <- x_r + MLP([x_r, sum of de_sr over the edges into r]);   e_sr <- e_sr + de_sr
  pool           x_c of level l+1 = mean of x over the nodes of cluster c of level l
  unpool         m_cj = MLP([x_c, skip_j, unpool_attr_cj])             over the unpool links c -> j
                 up_j = MLP([skip_j, sum of m_cj over c]);   x_j = Linear([skip_j, up_j])

V-cycle with himgn_mp_per_level = p_0 .. p_{L-1}, c, q_{L-1} .. q_0 (GnBlocks; 4 6 8 6 4 for L = 2):

  for l = 0 .. L-1:   p_l GnBlocks on level l;  skip_l = x, and e of level l is kept;  pool to level l+1
  c GnBlocks on level L
  for l = L-1 .. 0:   unpool to level l with skip_l;  q_l GnBlocks on level l, starting from the kept e
  output = x of level 0

This is the original's default path (mean pool, learned unpool, one partition per level, weights initialized as
there). Not ported: its node encoder and decoder head (the wrapper has the linear layers), world edges, attention
pool / unpool, broadcast unpool, several partitions per level, the other coarsenings. Changed: edge inputs are 4
numbers scaled per analysis (the original: 8 with the deformed mesh, z-scored with dataset statistics).
`processor_checkpointing`: every GnBlock, edge encoder and unpool step is recomputed in the backward pass instead of
keeping its activations (training only; same result, less memory, more time).

Several analyses per call (forward_batch, training with batch_size > 1): `join` makes one graph of their meshes, level
by level, with the node numbers shifted; nothing connects two analyses, so message passing, pooling and unpooling
give every analysis what it gets alone. Analyses with different numbers of coarse levels go one at a time.
"""
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from model.processors.batching import one_at_a_time
from model.processors.himgn_hierarchy import LevelCache, build

MP_PER_LEVEL, CLUSTERS = (4, 6, 8, 6, 4), (0.1, 100)
EDGE_DIM = 4


def checked(mp_per_level, clusters):
    """Both settings as lists (the config parser gives a single value as a scalar), or a ValueError."""
    mp = list(mp_per_level) if isinstance(mp_per_level, (list, tuple)) else [mp_per_level]
    cl = list(clusters) if isinstance(clusters, (list, tuple)) else [clusters]
    if len(mp) < 3 or len(mp) % 2 == 0 or any(not isinstance(m, int) or isinstance(m, bool) or m < 1 for m in mp):
        raise ValueError(f"himgn_mp_per_level must be 2 L + 1 integers >= 1 for L coarse levels (4 6 8 6 4 for "
                         f"L = 2), got {mp_per_level!r}")
    if len(cl) != len(mp) // 2 or any(isinstance(c, bool) or not isinstance(c, (int, float)) or c <= 0
                                      or (c >= 1 and c != int(c)) for c in cl):
        raise ValueError(f"himgn_clusters must be {len(mp) // 2} numbers, one per coarse level (below 1: share of "
                         f"the nodes, else a count), got {clusters!r}")
    return mp, cl


def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class AmpLayerNorm(nn.LayerNorm):
    """LayerNorm that keeps a bf16 / fp16 input in its type under autocast (autocast alone turns every MLP output
    into fp32 and keeps that for the backward pass). Outside autocast it is nn.LayerNorm; same state dict."""

    def forward(self, x):
        if x.dtype in (torch.bfloat16, torch.float16) and torch.is_autocast_enabled(x.device.type):
            with torch.autocast(x.device.type, enabled=False):
                return F.layer_norm(x, self.normalized_shape, self.weight.to(x.dtype), self.bias.to(x.dtype), self.eps)
        return super().forward(x)


def mlp(n_in, width):
    return nn.Sequential(nn.Linear(n_in, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                         nn.Linear(width, width), AmpLayerNorm(width))


def split_linear(linear, parts):
    """linear(cat of the parts) without building the cat. parts: (tensor, index or None); every part goes through
    its own columns of the weight and is gathered by its index AFTER that, so node parts are projected on N rows
    and no (E, sum of sizes) copy is kept for the backward pass."""
    out, col = None, 0
    for x, index in parts:
        y = F.linear(x, linear.weight[:, col:col + x.shape[-1]], linear.bias if out is None else None)
        y = y if index is None else y[index]
        out = y if out is None else out + y
        col += x.shape[-1]
    return out


def mlp_split(net, parts):
    h = split_linear(net[0], parts)
    for i in range(1, len(net)):
        h = net[i](h)
    return h


def scatter_sum(src, index, n):
    """Sum of the rows of src into n rows. Half precision is summed in fp32 and given back in its own type (bf16
    atomic adds round at every edge); 32-bit input: the plain index_add."""
    if src.dtype in (torch.bfloat16, torch.float16):
        return src.new_zeros(n, src.shape[1], dtype=torch.float32).index_add_(0, index, src.float()).to(src.dtype)
    return src.new_zeros(n, src.shape[1]).index_add_(0, index, src)


def pool(x, cluster, n):
    """Mean of x over every cluster -> (n, width). Half precision is summed in fp32: a bf16 sum into few rows is
    slow on a GPU and inexact."""
    half = x.dtype in (torch.bfloat16, torch.float16)
    sums = scatter_sum(x.float() if half else x, cluster, n)
    return (sums / torch.bincount(cluster, minlength=n).clamp(min=1).to(sums.dtype)[:, None]).to(x.dtype)


class GnBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.edge_mlp, self.node_mlp = mlp(3 * width, width), mlp(2 * width, width)

    def forward(self, x, e, ei):
        de = mlp_split(self.edge_mlp, [(x, ei[0]), (x, ei[1]), (e, None)])
        dx = mlp_split(self.node_mlp, [(x, None), (scatter_sum(de, ei[1], x.shape[0]), None)])
        return x + dx, e + de


class Unpool(nn.Module):
    """Coarse nodes -> the nodes of the level below over the unpool links, merged with the skip state."""

    def __init__(self, width):
        super().__init__()
        self.edge_mlp, self.node_mlp = mlp(2 * width + 3, width), mlp(2 * width, width)
        self.merge = nn.Linear(2 * width, width)

    def forward(self, coarse, skip, index, attr):
        m = mlp_split(self.edge_mlp, [(coarse, index[0]), (skip, index[1]), (attr, None)])
        up = mlp_split(self.node_mlp, [(skip, None), (scatter_sum(m, index[1], skip.shape[0]), None)])
        return split_linear(self.merge, [(skip, None), (up, None)])


class HIMGNCore(nn.Module):
    needs_mesh = True

    def __init__(self, width, mp_per_level=MP_PER_LEVEL, clusters=CLUSTERS, checkpointing=False):
        super().__init__()
        mp, _ = checked(mp_per_level, clusters)
        L = self.levels = len(mp) // 2
        self.checkpointing = checkpointing
        blocks = lambda count: nn.ModuleList(GnBlock(width) for _ in range(count))
        self.edge_encoders = nn.ModuleList(mlp(EDGE_DIM, width) for _ in range(L + 1))      # one per level 0 .. L
        self.pre = nn.ModuleList(blocks(mp[l]) for l in range(L))
        self.coarsest = blocks(mp[L])
        self.unpool = nn.ModuleList(Unpool(width) for _ in range(L))                        # [l]: level l+1 -> l
        self.post = nn.ModuleList(blocks(mp[2 * L - l]) for l in range(L))
        self.apply(init_weights)

    @classmethod
    def settings_from_config(cls, config):
        mp, clusters = checked(config.get('himgn_mp_per_level', MP_PER_LEVEL), config.get('himgn_clusters', CLUSTERS))
        return dict(mp_per_level=mp, clusters=clusters, checkpointing=bool(config['processor_checkpointing']))

    @staticmethod
    def prepare(pos, edges, settings, cache=None, key=None, level_pos=None):
        """-> the levels as a flat dict of CPU tensors; keys and sizes in himgn_hierarchy.build.
        cache (himgn_hierarchy.LevelCache, from level_cache) and key (file stem, analysis id, node count): the seeds
        and clusters come from the cache, found on a miss from level_pos (array or function without arguments;
        None = pos), the positions of the analysis in its original frame. Coarse edges and edge inputs always from
        pos."""
        _, clusters = checked(settings.get('mp_per_level', MP_PER_LEVEL), settings.get('clusters', CLUSTERS))
        found = None
        if cache is not None and key is not None:
            found = cache.get(key, edges, pos if level_pos is None else level_pos)
        return {k: torch.from_numpy(v) for k, v in build(pos, edges, clusters, found).items()}

    @staticmethod
    def join(meshes, sizes):
        """The meshes of several analyses (prepare's dicts; sizes = their node counts) as the mesh of one graph, or
        {'_parts': meshes} when their numbers of levels differ (forward_batch then runs them one at a time)."""
        keys = set(meshes[0])
        if any(set(m) != keys for m in meshes):
            return {'_parts': meshes}
        levels = sum(k.startswith('cluster_') for k in keys)
        offset = [0] * (levels + 1)                              # node offset of the current analysis per level
        parts = {k: [] for k in keys}
        for m, n in zip(meshes, sizes):
            for l in range(levels + 1):
                parts[f'edge_index_{l}'].append(m[f'edge_index_{l}'] + offset[l])
                parts[f'edge_attr_{l}'].append(m[f'edge_attr_{l}'])
            for l in range(1, levels + 1):
                parts[f'cluster_{l}'].append(m[f'cluster_{l}'] + offset[l])
                parts[f'seed_{l}'].append(m[f'seed_{l}'] + offset[l - 1])
                shift = torch.tensor([[offset[l]], [offset[l - 1]]], dtype=m[f'unpool_index_{l}'].dtype)
                parts[f'unpool_index_{l}'].append(m[f'unpool_index_{l}'] + shift)
                parts[f'unpool_attr_{l}'].append(m[f'unpool_attr_{l}'])
            counts = [int(n)] + [m[f'seed_{l}'].shape[0] for l in range(1, levels + 1)]
            offset = [o + c for o, c in zip(offset, counts)]
        return {k: torch.cat(v, 1 if k.startswith(('edge_index_', 'unpool_index_')) else 0) for k, v in parts.items()}

    def forward_batch(self, h, pos, mesh, sizes):
        if '_parts' in mesh:
            return one_at_a_time(self.forward, h, pos, sizes, mesh['_parts'])
        return self.forward(h, pos, mesh)

    @staticmethod
    def level_cache(folder, settings):
        """The disk cache of the levels for these settings (prepare's `cache`)."""
        _, clusters = checked(settings.get('mp_per_level', MP_PER_LEVEL), settings.get('clusters', CLUSTERS))
        return LevelCache(folder, clusters)

    def run(self, fn, *args):
        if self.checkpointing and self.training:
            return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)   # nothing in fn is random
        return fn(*args)

    def run_blocks(self, blocks, x, e, ei):
        for block in blocks:
            x, e = self.run(block, x, e, ei)
        return x, e

    def forward(self, h, pos, mesh):
        """h (N, width), mesh = the dict of prepare on the device of h -> (N, width). pos is not read: the
        distances are in the edge inputs of the mesh."""
        levels = 0                                                      # a small mesh can give fewer levels than L
        while levels < self.levels and f'cluster_{levels + 1}' in mesh:
            levels += 1
        x, skips = h, []
        e = self.run(self.edge_encoders[0], mesh['edge_attr_0'])
        for l in range(levels):
            ei = mesh[f'edge_index_{l}']
            x, e = self.run_blocks(self.pre[l], x, e, ei)
            skips.append((x, e, ei))
            x = pool(x, mesh[f'cluster_{l + 1}'], mesh[f'seed_{l + 1}'].shape[0])
            e = self.run(self.edge_encoders[l + 1], mesh[f'edge_attr_{l + 1}'])
        x, _ = self.run_blocks(self.coarsest, x, e, mesh[f'edge_index_{levels}'])
        for l in reversed(range(levels)):
            skip, e, ei = skips[l]
            x = self.run(self.unpool[l], x, skip, mesh[f'unpool_index_{l + 1}'], mesh[f'unpool_attr_{l + 1}'])
            x, _ = self.run_blocks(self.post[l], x, e, ei)
        return x
