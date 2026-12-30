"""AB-UPT core: the body of AB-UPT (Alkin et al. 2025, arXiv:2502.09692) between the frozen encoder and decoder.

What AB-UPT is made of, and what stands here (the same code as the standalone method methods/AB_UPT, which was
checked against the reference implementation with its trained weights: same output to fp32 roundoff):

  point encoder      MLP(sincos(position)) -> width        NOT here: the frozen UCAE encoder gives the tokens (the
                                                           wrapper's linear layers on token A and token B)
  geometry encoder   supernode pooling + Transformer       here (`GeometryEncoder`), on with `supernodes` > 0
  block 1            cross-attention to the geometry       here (`geometry_block`)
                     tokens
  physics blocks     anchor self-attention                 here (`blocks`, `layers` of them)
  decoder            Linear -> outputs                     NOT here: the wrapper's linear layer, then the frozen UCAE
                                                           decoder; no LayerNorm before it (`output_norm` False), as
                                                           in the reference
  surface / volume   two point sets, cross-branch blocks,  NOT here: an analysis is ONE node set without a surface
  branches           branch-specific blocks                label, so there is one branch

Anchor attention (every block): the ANCHOR nodes attend to each other; every other node (query) reads from the
anchors only:

  anchors:  x <- x + Attn(LN x, LN x)          then  x <- x + MLP(LN x)
  queries:  u <- u + Attn(LN u, LN x_anchor)   then  u <- u + MLP(LN u)     (x_anchor = the anchors BEFORE their update)

Queries never influence the anchors or each other, so the output of a query node does not depend on which other
nodes are asked with it.

Coordinates: c = pos * 1000 (pos = centred coordinates / RMS radius of the analysis; the reference scales its
coordinates to [0, 1000]). Rotary embeddings (RoPE) with the Transformer frequencies 10000^(-k/m) turn the queries
and keys of every attention, so an attention weight depends on the relative position of the two nodes; the sincos
encoding of the geometry encoder uses the same base. LayerNorms have eps 1e-6; linear layers start truncated normal
(std 0.02) with zero bias.

Geometry encoder: the geometry points are the anchors (a random node sample of the analysis, the same number while
training and at inference). `supernodes` of them are supernodes; each pools its `neighbors` nearest points, message
MLP(sincos[s - p, |s - p|]), mean; the supernode position is embedded after the pooling; one Transformer block.
Every node, anchor or query, then reads the geometry tokens once (block 1) before the physics blocks.

Anchors: `nodes` while training, drawn at random in EVERY forward pass whatever the order of the nodes given;
`infer_nodes` at inference (0 = every node is an anchor), a draw fixed by the number of nodes, so a rerun gives the
same result. The reference trains on anchors only and evaluates with the same number of anchors: max_nodes =
anchor_nodes = anchor_infer_nodes in the config.

`rope_table`, `rope_turn`, `AnchorBlock`, `CrossBlock`, `transformer_frequencies`, `rope_frequencies`,
`sincos_embed`, `nearest_within`, `GeometryEncoder` and `run_checkpointed` are the code of methods/AB_UPT/model
unchanged (tests on both sides compare the source text).
"""
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from model.processors.batching import one_at_a_time, pad, pad_index, sizes_list, unpad

QUERY_CHUNK = 16384
COORDINATE_SCALE = 1000.0        # model coordinates = pos * this (the reference: coordinates in [0, 1000])
TRANSFORMER_BASE = 10000.0
CDIST_ENTRIES = 1 << 25          # point-pair coordinates held at once in the neighbour search (~128 MB fp32)
NEIGHBOR_SELECTIONS = ('nearest', 'index')


# ------------------------------------------------------------------------------------------------ positions
def transformer_frequencies(count, device=None):
    """w_k = 1 / 10000^(2k / (2 count)), k = 0 .. count - 1 (fp32), written as in the Transformer formula (reciprocal of
    the power) so the rounded values are the ones of the reference implementation: at coordinates of order 10^3 an
    ulp in w_0 moves the angle by ~1e-4. Computed on the CPU (CUDA's pow may round differently), then moved."""
    two_k = torch.arange(0, 2 * count, 2, dtype=torch.float32)
    return (1.0 / TRANSFORMER_BASE ** (two_k / (2 * count))).to(device)


def rope_frequencies(head_dim):
    """RoPE frequencies for 3D positions: m = head_dim // 6 pairs per axis (so 6 m <= head_dim channels turn)."""
    m = head_dim // 6
    if m < 1:
        raise ValueError(f"heads of size {head_dim} are too small for 3D rotary embeddings (need >= 6)")
    return transformer_frequencies(m)


def sincos_embed(values, dim):
    """values (N, A) -> (N, dim): the Transformer sinusoidal encoding of each of the A scalars.

    Layout (the layout of the reference AB-UPT implementation, so its weights map one to one): per value a block of
    half = dim // (2 A) sines followed by the half cosines of the same frequencies,
        [value 0: sin w_0 .. sin w_{half-1}, cos w_0 .. cos w_{half-1} | value 1: ... | ...],
    zero-padded at the end to `dim` when 2 A half < dim. Always computed in fp32.
    """
    n_values = values.shape[1]
    half = dim // (2 * n_values)
    if half < 1:
        raise ValueError(f"cannot embed {n_values} values in {dim} channels")
    with torch.autocast(device_type=values.device.type, enabled=False):
        angle = values.float()[:, :, None] * transformer_frequencies(half, values.device)   # (N, A, half)
        emb = torch.cat([angle.sin(), angle.cos()], -1).flatten(1)                         # (N, 2 A half)
    pad = dim - emb.shape[1]
    return F.pad(emb, (0, pad)) if pad else emb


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


# --------------------------------------------------------------------------------------------------- blocks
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


# ------------------------------------------------------------------------------------------ geometry encoder
def run_checkpointed(fn, *args, enabled: bool = True):
    """Run fn(*args), optionally under non-reentrant gradient checkpointing."""
    if enabled:
        return checkpoint(fn, *args, use_reentrant=False)
    return fn(*args)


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


# ----------------------------------------------------------------------------------------------------- core
class ABUPTCore(nn.Module):
    needs_mesh = False
    output_norm = False             # the wrapper puts no LayerNorm before its output layer (the reference decoder)

    def __init__(self, width, layers=11, heads=3, mlp_ratio=4, nodes=16384, infer_nodes=16384, supernodes=4096,
                 neighbors=32):
        super().__init__()
        if width % heads:
            raise ValueError(f"processor_width {width} is not divisible by processor_heads {heads}")
        self.nodes, self.infer_nodes = nodes, infer_nodes
        if supernodes > 0:
            self.geometry = GeometryEncoder(width, heads, mlp_ratio, supernodes, neighbors=neighbors)
            self.geometry_block = CrossBlock(width, heads, mlp_ratio)
        else:
            self.geometry, self.geometry_block = None, None
        self.blocks = nn.ModuleList(AnchorBlock(width, heads, mlp_ratio) for _ in range(layers))
        self.register_buffer('freqs', rope_frequencies(width // heads), persistent=False)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    @classmethod
    def settings_from_config(cls, config):
        return dict(layers=config['processor_layers'], heads=config['processor_heads'],
                    mlp_ratio=config['processor_mlp_ratio'], nodes=config['anchor_nodes'],
                    infer_nodes=config['anchor_infer_nodes'], supernodes=config['geometry_supernodes'],
                    neighbors=config['geometry_neighbors'])

    @staticmethod
    def prepare(pos, edges, settings):
        return None

    def split(self, n, device):
        """(anchor indices, query indices or None) among n nodes."""
        m = self.nodes if self.training else self.infer_nodes
        if m <= 0 or m >= n:
            return torch.arange(n, device=device), None
        if self.training:                                               # a new draw in every forward pass
            order = torch.randperm(n, device=device)
        else:
            order = torch.randperm(n, generator=torch.Generator().manual_seed(n)).to(device)
        return order[:m], order[m:]

    def forward(self, h, pos, mesh=None):
        ia, iq = self.split(h.shape[0], h.device)
        coords = pos.float() * COORDINATE_SCALE                         # positions and RoPE stay 32-bit
        table_a = rope_table(coords[ia], self.freqs)
        geo_keys = None
        if self.geometry is not None:                                   # the geometry points are the anchors
            tokens, geo_table = self.geometry(coords[ia], self.freqs)
            geo_keys = self.geometry_block.keys(tokens, geo_table)
        x, keys = h[ia], []
        if geo_keys is not None:
            x = self.geometry_block(x, table_a, geo_keys)
        for block in self.blocks:
            x, k = block.anchors(x, table_a)
            if iq is not None:                                          # only queries read them later
                keys.append(k)
        if iq is None:
            return x
        out = h.new_empty(h.shape)
        out[ia] = x
        for part in iq.split(QUERY_CHUNK if not self.training else len(iq)):
            u, table_q = h[part], rope_table(coords[part], self.freqs)
            if geo_keys is not None:
                u = self.geometry_block(u, table_q, geo_keys)
            for block, k in zip(self.blocks, keys):
                u = block.queries(u, table_q, k)
            out[part] = u
        return out

    def forward_batch(self, h, pos, mesh, sizes):
        """Several analyses in training, each with every node an anchor (its node count <= `nodes`, as with
        max_nodes = anchor_nodes): padded to (B, N_max), the padding masked out of every attention as a key. The
        supernodes are drawn per analysis in the order of a loop over them, so the random draws are those of
        forward called on each in turn. Otherwise (queries, or inference): one analysis at a time."""
        n = sizes_list(sizes)
        if not self.training or 0 < self.nodes < max(n):
            return one_at_a_time(self.forward, h, pos, n)
        B = len(n)
        flat, n_max, mask = pad_index(n, h.device)
        coords = pos.float() * COORDINATE_SCALE                         # positions and RoPE stay 32-bit
        table = padded_rope_table(pad(coords, flat, B, n_max), self.freqs)
        x = pad(h, flat, B, n_max)
        if self.geometry is not None:
            tokens, centres, start = [], [], 0
            for k in n:                                                 # the geometry points are the anchors
                c = coords[start:start + k]
                t, centre = self.geometry.pool(c, self.geometry.select(k, c.device))
                tokens.append(t)
                centres.append(centre)
                start += k
            s_flat, s_max, s_mask = pad_index([len(t) for t in tokens], h.device)
            tokens = pad(torch.cat(tokens), s_flat, B, s_max)
            geo_table = padded_rope_table(pad(torch.cat(centres), s_flat, B, s_max), self.freqs)
            for block in self.geometry.blocks:
                tokens = padded_anchors(block, tokens, geo_table, s_mask)
            x = padded_cross(self.geometry_block, x, table, tokens, geo_table, s_mask)
        for block in self.blocks:
            x = padded_anchors(block, x, table, mask)
        return unpad(x, flat)


# ------------------------------------------------------------------------ several analyses per call (padded)
# The blocks above on (B, L, width) with a key mask (B, L) for the padding (None: no padding); the same weights and
# the same arithmetic per analysis (core forward_batch).
def padded_rope_table(coords, freqs):
    """coords (B, L, 3) -> rope_table per node, each (B, L, 3 m)."""
    B, L = coords.shape[:2]
    return tuple(t.unflatten(0, (B, L)) for t in rope_table(coords.flatten(0, 1), freqs))


def _turn(x, table):
    """x (B, L, heads, head_dim) turned by rope_turn, node by node."""
    B, L = x.shape[:2]
    return rope_turn(x.flatten(0, 1), tuple(t.flatten(0, 1) for t in table)).unflatten(0, (B, L))


def _attend(q, k, v, key_mask):
    """q (B, Lq, heads, head_dim), k, v (B, Lk, heads, head_dim), key_mask (B, Lk) bool or None -> (B, Lq, width)."""
    mask = None if key_mask is None else key_mask[:, None, None, :]
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask)
    return out.transpose(1, 2).flatten(2)


def padded_anchors(block, x, table, key_mask):
    """AnchorBlock.anchors on (B, L, width) (the anchors' updated tokens; no queries read the keys here)."""
    src = block.norm1(x)
    k, v = block.kv(src).unflatten(-1, (2, block.heads, -1)).unbind(2)
    q = _turn(block.q(src).unflatten(-1, (block.heads, -1)), table)
    x = x + block.o(_attend(q, _turn(k, table), v, key_mask))
    return x + block.mlp(block.norm2(x))


def padded_cross(block, u, table, src, src_table, src_mask):
    """CrossBlock.forward with CrossBlock.keys(src, src_table), on (B, L, width) and (B, S, width)."""
    k, v = block.kv(block.norm_kv(src)).unflatten(-1, (2, block.heads, -1)).unbind(2)
    q = _turn(block.q(block.norm_q(u)).unflatten(-1, (block.heads, -1)), table)
    u = u + block.o(_attend(q, _turn(k, src_table), v, src_mask))
    return u + block.mlp(block.norm2(u))
