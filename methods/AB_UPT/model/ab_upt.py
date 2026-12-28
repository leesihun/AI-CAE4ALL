"""AB-UPT (Anchored-Branched Universal Physics Transformer; Alkin et al. 2025, arXiv:2502.09692) for the mesh HDF5
contract. An independent implementation written from the paper; no upstream code was used.

    forward(graph, add_noise=None, all_nodes=False) -> (prediction, target or None)

The public contract of model/Transolver.py in methods/Transolver: inputs are the normalized node features
graph.x [sum_N, input_var + cond_var + positional_features + node types], graph.pos_normalized [sum_N, 3] and
graph.ptr; the prediction is the normalized target (static) or normalized next-step delta (temporal) per node.

Layout (paper Sec. 3; module names in brackets, so weights can be mapped one to one):

  coordinates       c = pos_normalized * coordinate_scale                       (paper: scaled to [0, 1000])
  branches          one node set; `surface_node_types` (values of the node-type row) makes those nodes the
                    SURFACE branch and every other node the VOLUME branch; unset = one branch
  geometry          [geometry] supernode pooling + Transformer over the surface-branch nodes (all nodes in one-branch
                    mode), on with `geometry_supernodes` > 0
  encoders          [encoders.b] per branch: MLP(cat[x, sincos(c)]) -> d
  block 1           [geometry_block] cross-attention to the geometry tokens (+ MLP), shared by the branches
  physics blocks    [blocks.i] `num_layers` blocks: (self, cross-branch) x `cross_branch_blocks`, then self-only blocks;
                    the last `branch_specific_blocks` have their own weights per branch ([blocks.i.b]), the others
                    are shared by the branches
  decoders          [decoders.b] per branch: (LayerNorm if `decoder_norm`, default off) + Linear -> output_var

Anchor attention in every block: each branch draws `anchor_nodes` anchors (training: at random per sample and
forward; inference: `anchor_infer_nodes`, 0 = every node, a fixed draw seeded by the node count). Self blocks:
anchors attend to the anchors of their branch. Cross-branch blocks: anchors attend to the anchors of the OTHER branch
(taken before this block updates them). Every other node is a query: it reads the same keys/values as the anchors of
its branch in every block and never influences anchors or other queries, so a query's prediction does not depend on
which other nodes are evaluated with it. Training evaluates the anchors plus `query_nodes` further random nodes per
branch (the loss sees exactly those); inference evaluates every node, queries in chunks of `infer_chunk_size`.
`all_nodes=True` (AR-RT rollouts) evaluates every node while training.
"""
import torch
import torch.nn as nn

from model.anchor_attention import QUERY_CHUNK, AnchorBlock, CrossBlock, rope_table
from model.checkpointing import run_checkpointed
from model.geometry import GeometryEncoder
from model.positional import rope_frequencies, sincos_embed


def per_branch(value, branches, name):
    """A count given once (both branches) or as [surface, volume]. -> list of `branches` ints."""
    values = value if isinstance(value, (list, tuple)) else [value]
    values = [int(v) for v in values]
    if len(values) == 1:
        return values * branches
    if len(values) != branches:
        raise ValueError(f"{name} has {len(values)} values; give one, or one per branch ({branches})")
    return values


def surface_types(config):
    """The node-type values of the surface branch, or None (one branch)."""
    value = config.get('surface_node_types')
    if value is None or value == [] or value == '':
        return None
    return [int(v) for v in (value if isinstance(value, list) else [value])]


def block_kinds(num_layers, cross_branch_blocks):
    """['self', 'cross', 'self', 'cross', ..., 'self', ...]: the physics blocks after the geometry block."""
    return ['self', 'cross'] * cross_branch_blocks + ['self'] * (num_layers - 2 * cross_branch_blocks)


class ABUPT(nn.Module):
    def __init__(self, config: dict, device: str = None):
        super().__init__()
        self.config = config
        self.output_var = int(config['output_var'])
        self.latent_dim = d = int(config['latent_dim'])
        self.num_layers = int(config['num_layers'])
        self.num_heads = heads = int(config['num_heads'])
        self.mlp_ratio = ratio = int(config.get('mlp_ratio', 4))
        if d % heads:
            raise ValueError(f"latent_dim ({d}) must be divisible by num_heads ({heads})")
        self.coordinate_scale = float(config.get('coordinate_scale', 1000.0))
        self.use_checkpointing = bool(config.get('use_checkpointing', False))

        self.surface_types = surface_types(config)
        self.branches = nb = 2 if self.surface_types is not None else 1
        self.anchor_nodes = per_branch(config.get('anchor_nodes', 4096), nb, 'anchor_nodes')
        self.query_nodes = per_branch(config.get('query_nodes', 0), nb, 'query_nodes')
        self.anchor_infer_nodes = per_branch(config.get('anchor_infer_nodes', 0), nb, 'anchor_infer_nodes')
        self.query_chunk = int(config.get('infer_chunk_size', 0) or 0) or QUERY_CHUNK

        cross = int(config.get('cross_branch_blocks', 0) or 0)
        specific = int(config.get('branch_specific_blocks', 0) or 0)
        if nb == 1 and (cross or specific):
            raise ValueError("cross_branch_blocks / branch_specific_blocks need two branches (surface_node_types)")
        if 2 * cross > self.num_layers or specific > self.num_layers - 2 * cross:
            raise ValueError(
                f"num_layers {self.num_layers} has no room for {cross} cross-branch blocks (2 blocks each) and "
                f"{specific} branch-specific self-attention blocks after them")
        self.kinds = block_kinds(self.num_layers, cross)
        self.unshared = [nb == 2 and i >= self.num_layers - specific for i in range(self.num_layers)]

        # graph.x layout: [state | conditions | positional | node-type one-hot]
        input_var = int(config['input_var'])
        cond_var = int(config.get('cond_var', 0) or 0)
        positional_features = int(config.get('positional_features', 0))
        num_node_types = int(config.get('num_node_types', 0)) if config.get('use_node_types', False) else 0
        self.node_input_size = input_var + cond_var + positional_features + num_node_types

        self.encoders = nn.ModuleList(
            nn.Sequential(nn.Linear(self.node_input_size + d, d), nn.GELU(), nn.Linear(d, d)) for _ in range(nb))

        self.geometry_supernodes = int(config.get('geometry_supernodes', 0) or 0)
        if self.geometry_supernodes > 0:
            self.geometry = GeometryEncoder(
                d, heads, ratio, self.geometry_supernodes,
                radius=float(config.get('geometry_radius', 0.0) or 0.0),
                neighbors=int(config.get('geometry_neighbors', 32)),
                blocks=int(config.get('geometry_blocks', 1)),
                selection=str(config.get('geometry_neighbor_selection', 'nearest')).lower())
            self.geometry_block = CrossBlock(d, heads, ratio)
        else:
            self.geometry, self.geometry_block = None, None

        def make(kind):
            return AnchorBlock(d, heads, ratio) if kind == 'self' else CrossBlock(d, heads, ratio)
        self.blocks = nn.ModuleList(
            nn.ModuleList(make(kind) for _ in range(nb)) if unshared else make(kind)
            for kind, unshared in zip(self.kinds, self.unshared))

        self.decoder_norm = bool(config.get('decoder_norm', False))
        self.decoders = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(d, eps=1e-6) if self.decoder_norm else nn.Identity(),
                          nn.Linear(d, self.output_var))
            for _ in range(nb))
        self.register_buffer('freqs', rope_frequencies(d // heads), persistent=False)

        self.apply(self._init_module)
        # Temporal (delta) targets start near "no change"; static targets do not (as Transolver).
        num_timesteps = config.get('num_timesteps', None)
        self.small_output_init = bool(config.get('small_output_init', (num_timesteps is None) or num_timesteps > 1))
        if self.small_output_init:
            with torch.no_grad():
                for decoder in self.decoders:
                    decoder[-1].weight.mul_(0.01)

        if device is not None:
            self.to(device)

        print('AB-UPT model created successfully')
        print(f'  Total parameters: {sum(p.numel() for p in self.parameters()):,}')
        print(f'  latent_dim: {d}, num_heads: {heads}, mlp_ratio: {ratio}, blocks: '
              f'{"geometry + " if self.geometry is not None else ""}{"/".join(self.kinds) or "none"}')
        print(f'  branches: {nb}' + (f' (surface = node types {self.surface_types}, rest = volume; '
                                     f'{specific} branch-specific blocks)' if nb == 2 else ''))
        print(f'  anchors: train {self.anchor_nodes} + queries {self.query_nodes}, '
              f'inference {self.anchor_infer_nodes} (0 = every node), query chunk {self.query_chunk}')
        if self.geometry is not None:
            within = (f' within radius {self.geometry.radius} ({self.geometry.selection})'
                      if self.geometry.radius > 0 else '')
            print(f'  geometry: {self.geometry_supernodes} supernodes, {self.geometry.neighbors} neighbours{within}, '
                  f'{len(self.geometry.blocks)} block(s)')
        print(f'  node_input_size: {self.node_input_size} (+{d} sincos coordinate channels), '
              f'coordinate_scale: {self.coordinate_scale}')

    @staticmethod
    def _init_module(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def set_checkpointing(self, enabled: bool):
        self.use_checkpointing = enabled

    def _block(self, i, branch):
        block = self.blocks[i]
        return block[branch] if self.unshared[i] else block

    # ------------------------------------------------------------------ inputs

    def _apply_noise(self, x, y):
        """Noise on the leading output_var channels with the matching delta-target correction (as Transolver)."""
        noise_std = self.config.get('std_noise', 0.0)
        if not noise_std or float(noise_std) <= 0:
            return x, y
        noise = torch.randn(x.shape[0], self.output_var, device=x.device, dtype=x.dtype) * float(noise_std)
        x = torch.cat([x[:, :self.output_var] + noise, x[:, self.output_var:]], dim=1)
        ratio = self.config.get('noise_std_ratio', None)
        if ratio is not None and y is not None:
            y = y - self.config.get('noise_gamma', 1) * noise * torch.tensor(ratio, device=x.device, dtype=x.dtype)
        return x, y

    def _branch_members(self, part, n, device):
        if self.branches == 1:
            return [torch.arange(n, device=device)]
        if part is None:
            raise RuntimeError("two branches (surface_node_types) need graph.part_ids: set use_node_types True")
        types = torch.as_tensor(self.surface_types, device=part.device, dtype=part.dtype)
        surface = torch.isin(part, types)
        members = [surface.nonzero().flatten().to(device), (~surface).nonzero().flatten().to(device)]
        for name, idx in zip(('surface', 'volume'), members):
            if idx.numel() == 0:
                raise ValueError(f"a sample has no {name}-branch nodes (surface_node_types {self.surface_types})")
        return members

    def _split(self, members, branch, subset, all_nodes):
        """(anchor indices, query indices or None) among one branch's node indices."""
        n = members.numel()
        m = self.anchor_nodes[branch] if self.training else self.anchor_infer_nodes[branch]
        if m <= 0 or m >= n:
            return members, None
        if self.training:
            order = members[torch.randperm(n, device=members.device)]
            if all_nodes or not subset:
                return order[:m], order[m:]
            q = self.query_nodes[branch]
            return order[:m], (order[m:m + q] if q > 0 else None)
        order = members[torch.randperm(n, generator=torch.Generator().manual_seed(n)).to(members.device)]
        return order[:m], order[m:]

    # ------------------------------------------------------------------ forward

    def forward(self, graph, add_noise=None, all_nodes=False):
        """-> (prediction, target or None). Training without `all_nodes`: both restricted to the sampled anchors +
        queries (aligned). Otherwise every node, in mesh order."""
        if add_noise is None:
            add_noise = self.training
        x = graph.x
        y = getattr(graph, 'y', None)
        if add_noise:
            x, y = self._apply_noise(x, y)
        ptr = getattr(graph, 'ptr', None)
        if ptr is None:
            ptr = torch.tensor([0, x.shape[0]], device=x.device)
        part = getattr(graph, 'part_ids', None)
        supernodes = getattr(graph, 'supernode_index', None)       # optional fixed supernodes (one graph only)
        subset = self.training and not all_nodes

        preds, targets = [], []
        for g in range(ptr.shape[0] - 1):
            s, e = int(ptr[g]), int(ptr[g + 1])
            pred, order = self._forward_one(
                x[s:e], graph.pos_normalized[s:e], None if part is None else part[s:e], subset, all_nodes,
                supernodes)
            preds.append(pred)
            if y is not None:
                targets.append(y[s:e] if order is None else y[s:e][order])
        pred = preds[0] if len(preds) == 1 else torch.cat(preds)
        target = None if y is None else (targets[0] if len(targets) == 1 else torch.cat(targets))
        return pred, target

    def _forward_one(self, x, pos, part, subset, all_nodes, supernodes=None):
        """One graph. -> (prediction, order): order None = mesh order, else the node index of every row."""
        n, device = x.shape[0], x.device
        ck = self.use_checkpointing and self.training
        coords = pos.float() * self.coordinate_scale                 # positions and RoPE stay fp32 (paper)

        def table_of(index):
            return rope_table(coords[index], self.freqs)

        members = self._branch_members(part, n, device)
        splits = [self._split(idx, b, subset, all_nodes) for b, idx in enumerate(members)]

        geo_keys = None
        if self.geometry is not None:
            points = members[0]                                      # surface branch, or every node
            tokens, geo_table = self.geometry(coords[points], self.freqs, supernodes, checkpointing=ck)
            geo_keys = self.geometry_block.keys(tokens, geo_table)

        def embed(b, index):
            h = self.encoders[b](torch.cat([x[index], sincos_embed(coords[index], self.latent_dim).to(x.dtype)], -1))
            if geo_keys is not None:
                h = run_checkpointed(self.geometry_block, h, table_of(index), geo_keys, enabled=ck)
            return h

        anchors = [embed(b, ia) for b, (ia, _) in enumerate(splits)]
        tables = [table_of(ia) for ia, _ in splits]
        need_keys = any(iq is not None for _, iq in splits)
        keys = []                                                    # keys[i][b]: what branch b reads in block i
        for i, kind in enumerate(self.kinds):
            if kind == 'self':
                out = [run_checkpointed(self._block(i, b).anchors, anchors[b], tables[b], enabled=ck)
                       for b in range(self.branches)]
                anchors, block_keys = [o[0] for o in out], [o[1] for o in out]
            else:                                                    # read the other branch, before this block
                block_keys = [self._block(i, b).keys(anchors[1 - b], tables[1 - b]) for b in range(2)]
                anchors = [run_checkpointed(self._block(i, b), anchors[b], tables[b], block_keys[b], enabled=ck)
                           for b in range(2)]
            if need_keys:
                keys.append(block_keys)

        parts, orders = [], []
        for b, (ia, iq) in enumerate(splits):
            parts.append(self.decoders[b](anchors[b]))
            orders.append(ia)
            if iq is None:
                continue
            for chunk in iq.split(len(iq) if self.training else self.query_chunk):
                u, t = embed(b, chunk), table_of(chunk)
                for i, kind in enumerate(self.kinds):
                    block = self._block(i, b)
                    if kind == 'self':
                        u = run_checkpointed(block.queries, u, t, keys[i][b], enabled=ck)
                    else:
                        u = run_checkpointed(block, u, t, keys[i][b], enabled=ck)
                parts.append(self.decoders[b](u))
                orders.append(chunk)

        pred = parts[0] if len(parts) == 1 else torch.cat(parts)
        order = orders[0] if len(orders) == 1 else torch.cat(orders)
        if subset:
            return pred, order
        if len(parts) == 1 and order.numel() == n and bool((order == torch.arange(n, device=device)).all()):
            return pred, None
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(n, device=device)
        return pred[inverse], None
