"""Shared mesh HDF5 -> dgn4cfd graphs (the ex3 shell-buckling adapter).

LDGN generates one field per *system* (one domain) and is trained on many
draws of it. Here a system is one geometry -- every sample that shares the
`split_group_attr` metadata value (`shape_idx` on ex3) -- and its draws are
that geometry's FEA solutions. What the model is given, per node:

    pos     rows 0:3 at t=0, shifted by the train-set centre and divided by
            the train-set max |coordinate| (one isotropic factor)
    glob    the `cond_var` input-only rows (ex3: thickness, delta), each
            min/max-scaled to [-1, 1] over the train split (0 if constant)
    loc     node-type one-hot from the LAST nodal_data row (`use_node_types`);
            a constant 1 when there are neither node types nor condition rows
            (upstream's encoders need at least one condition feature)
    edge_attr  pos[dst] - pos[src] on the bidirectional mesh edges, divided
            by 2r (upstream ScaleEdgeAttr); r defaults to half the mean train
            edge length, so |edge_attr| is O(1)

and what it generates:

    target  rows 3:3+output_var at the final timestep, each channel scaled
            over the train split as `target_scaling` says: `minmax` (the
            default, upstream ScaleAttr) maps it to [-1, 1]; `standard` (a
            deviation, see README) subtracts the mean and divides by the
            standard deviation. The decoder ends in a linear layer, so z-scores
            outside [-1, 1] are reachable.

Nothing else in the file is read. In particular the top-level `latent` group
and every metadata attribute except the grouping one (ex3 stores the hidden
imperfection parameters there) never reach the model: the one-to-many spread
has to come from the diffusion sampler, as it would for an unknown input.

The static part of a geometry (positions, edges, node types and the Guillard
scale hierarchy) is identical across its draws, so it is built once per run
and cloned into every item; only the field rows are read per item.

Scale hierarchy: upstream's Wing recipe coarsens with
`MeshCoarsening(n, rel_pos_scaling=[0.015, 0.03, 0.06, 0.12, 0.2, 0.4],
scalar_rel_pos=True)` after `ScaleEdgeAttr(0.015)`. Its first entry is the
edge scale r, so here the list is r * (1, 2, 4, 8, 40/3, 80/3), continued by
doubling past six levels. Both stages build the full hierarchy the LDGN needs
(VGAE levels + LDGN levels - 1); the VGAE reads only its first levels.
`rel_pos_ratios` replaces the Wing ratios (upstream Ellipse: 1, 3, 7.5, 15);
the list is stored in the train statistics, so the LDGN stage and the sampler
coarsen exactly as the VGAE was trained.
"""
import os
import time

import h5py
import numpy as np
import torch
from torch_geometric.utils import coalesce, to_undirected

from dgn4cfd.graph import Graph
from dgn4cfd.transforms import MeshCoarsening

from .grouped_split import grouped_split_ids, split_ratios


DEFAULT_GROUP_ATTR = 'shape_idx'


# ---------------------------------------------------------------------------
# Ids, groups, split
# ---------------------------------------------------------------------------

def list_sample_ids(h5_path):
    with h5py.File(h5_path, 'r') as f:
        return sorted(int(k) for k in f['data'].keys())


def group_ids(h5_path, sample_ids, attribute):
    """{group key: [sample ids in id order]}, keys in sorted order."""
    groups = {}
    with h5py.File(h5_path, 'r') as f:
        for sid in sample_ids:
            meta = f[f'data/{sid}'].get('metadata')
            if meta is None or attribute not in meta.attrs:
                raise ValueError(f'Sample {sid} lacks metadata attribute {attribute!r}')
            groups.setdefault(str(meta.attrs[attribute]), []).append(sid)
    return {k: groups[k] for k in sorted(groups)}


def split_ids(config):
    """(train, val, test) sample ids, exactly as MeshGraphNets_Variational splits.

    Same id list (sorted ints), same ratios (`train_ratio`, default 1.0), same seed key
    (`split_seed`, default 42) and the same grouped_split.py -- so with
    `split_group_attr shape_idx` every route trains on the same geometries.
    """
    h5_path = config['dataset_dir']
    ids = list_sample_ids(h5_path)
    seed = int(config.get('split_seed', 42))
    attr = config.get('split_group_attr')
    train_r, val_r, test_r = split_ratios(config)
    if attr:
        return grouped_split_ids(h5_path, ids, attr, train_r, val_r, seed)
    rng = np.random.default_rng(seed)
    shuffled = list(ids)
    rng.shuffle(shuffled)
    n_train, n_val = int(len(ids) * train_r), int(len(ids) * val_r)
    return shuffled[:n_train], shuffled[n_train:n_train + n_val], shuffled[n_train + n_val:]


def group_attr(config):
    """The attribute that defines a system (one geometry).

    `system_attr` wins when set: a split key can join several geometries into one
    split group (ex3 with transition-band shapes: `split_group_attr split_group`,
    `system_attr shape_idx`), and a system must stay one mesh.
    """
    return config.get('system_attr') or config.get('split_group_attr') or DEFAULT_GROUP_ATTR


# ---------------------------------------------------------------------------
# Row layout
# ---------------------------------------------------------------------------

def row_layout(config, num_rows):
    """Row indices of the target, the condition and the node-type rows."""
    out = int(config['output_var'])
    cond = int(config.get('cond_var', 0) or 0)
    target_rows = list(range(3, 3 + out))
    cond_rows = list(range(3 + out, 3 + out + cond))
    need = 3 + out + cond
    if num_rows < need:
        raise ValueError(f'nodal_data has {num_rows} rows but output_var {out} + cond_var {cond} '
                         f'need at least {need} (3 coordinate rows first)')
    type_row = None
    if bool(config.get('use_node_types', True)):
        if num_rows <= need:
            raise ValueError('use_node_types True needs a node-type row after the condition rows; '
                             f'nodal_data has only {num_rows} rows')
        type_row = num_rows - 1      # node type is the LAST row (DATASET_FORMAT.md)
    return target_rows, cond_rows, type_row


def _nodal(f, sid):
    return f[f'data/{sid}/nodal_data']


def _bidirectional_edges(mesh_edge, num_nodes):
    ei = torch.as_tensor(np.asarray(mesh_edge), dtype=torch.long)
    if ei.dim() != 2:
        raise ValueError(f'mesh_edge must be 2-D, got {tuple(ei.shape)}')
    if ei.shape[0] != 2 and ei.shape[1] == 2:
        ei = ei.t()
    ei = to_undirected(ei, num_nodes=num_nodes)
    ei = ei[:, ei[0] != ei[1]]
    # Guillard coarsening reads the senders of each node as contiguous runs of
    # the receiver-sorted edge list.
    return coalesce(ei, num_nodes=num_nodes, sort_by_row=False)


def _knn_edges(xy, k, num_nodes):
    """Upstream ConnectKNN(k): `knn_graph(pos, k)`, directed, every node
    receiving exactly k edges from its k nearest other nodes (source j ->
    target i), receiver-sorted as _bidirectional_edges returns them."""
    from scipy.spatial import cKDTree
    _, idx = cKDTree(xy).query(xy, k=k + 1)
    idx = np.asarray(idx).reshape(num_nodes, k + 1)
    not_self = idx != np.arange(num_nodes)[:, None]
    order = np.argsort(~not_self, axis=1, kind='stable')   # other nodes first, distance order kept
    nbr = np.take_along_axis(idx, order, axis=1)[:, :k]
    ei = torch.as_tensor(np.stack([nbr.reshape(-1), np.repeat(np.arange(num_nodes), k)]),
                         dtype=torch.long)
    return coalesce(ei, num_nodes=num_nodes, sort_by_row=False)


def _floats(value, name, n=None):
    """A config list (or bare scalar) as floats, `n` of them when given."""
    values = [float(v) for v in (value if isinstance(value, (list, tuple)) else [value])]
    if n is not None and len(values) != n:
        raise ValueError(f'{name} needs {n} value(s), got {len(values)}: {value!r}')
    return values


def _range_override(config, prefix, lo, hi):
    """`<prefix>_range_min` / `<prefix>_range_max`: fixed per-channel min/max
    (upstream ScaleNs / ScaleAttr ranges) in place of the train-split ones."""
    lo, hi = np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64)
    vmin, vmax = config.get(f'{prefix}_range_min'), config.get(f'{prefix}_range_max')
    if (vmin is None) != (vmax is None):
        raise ValueError(f'{prefix}_range_min and {prefix}_range_max go together')
    if vmin is not None:
        lo = np.asarray(_floats(vmin, f'{prefix}_range_min', len(lo)))
        hi = np.asarray(_floats(vmax, f'{prefix}_range_max', len(hi)))
        if np.any(hi <= lo):
            raise ValueError(f'{prefix}_range_max must exceed {prefix}_range_min channel by channel')
    return lo, hi


# ---------------------------------------------------------------------------
# Normalization (train split only)
# ---------------------------------------------------------------------------

def compute_normalization(config, train_groups, log=print):
    """Train-split statistics; stored in every checkpoint and reused verbatim."""
    scaling = target_scaling(config)
    h5_path = config['dataset_dir']
    t0 = time.time()
    with h5py.File(h5_path, 'r') as f:
        first = next(iter(train_groups.values()))[0]
        num_rows = _nodal(f, first).shape[0]
        target_rows, cond_rows, type_row = row_layout(config, num_rows)
        field_rows = target_rows + cond_rows

        # Geometry: one draw per system (identical across its draws).
        lo = np.full(3, np.inf)
        hi = np.full(3, -np.inf)
        types = set()
        for sids in train_groups.values():
            nodal = _nodal(f, sids[0])
            pos = nodal[0:3, 0, :]
            lo = np.minimum(lo, pos.min(axis=1))
            hi = np.maximum(hi, pos.max(axis=1))
            if type_row is not None:
                types.update(int(round(v)) for v in np.unique(nodal[type_row, 0, :]))
        center = 0.5 * (lo + hi)
        scale = float(np.max(np.abs(np.stack([lo - center, hi - center]))))
        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0
        # Fixed position scaling (upstream ScaleAttr('pos', ...), or raw
        # coordinates with centre 0 / scale 1) in place of the train-set one.
        if config.get('pos_center') is not None:
            center = np.asarray(_floats(config['pos_center'], 'pos_center', 3))
        if config.get('pos_scale') is not None:
            scale = float(config['pos_scale'])
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(f'pos_scale must be positive, got {scale}')

        # Mean edge length in normalized units (for the 2r edge scaling).
        lengths = []
        for sids in train_groups.values():
            nodal = _nodal(f, sids[0])
            pos = (nodal[0:3, 0, :].T - center) / scale
            ei = np.asarray(f[f'data/{sids[0]}/mesh_edge'])
            if ei.shape[0] != 2 and ei.shape[1] == 2:
                ei = ei.T
            lengths.append(np.linalg.norm(pos[ei[1]] - pos[ei[0]], axis=1).mean())
        mean_edge = float(np.mean(lengths))

        # Field rows: every train draw (a min/max must see the extremes).
        f_lo = np.full(len(field_rows), np.inf)
        f_hi = np.full(len(field_rows), -np.inf)
        t_sum = np.zeros(len(target_rows))
        t_sq = np.zeros(len(target_rows))
        t_count = 0
        n_read = 0
        for sids in train_groups.values():
            for sid in sids:
                nodal = _nodal(f, sid)
                block = nodal[target_rows[0]:target_rows[-1] + 1, -1, :]
                t = block.astype(np.float64)
                t_sum += t.sum(axis=1)
                t_sq += np.square(t).sum(axis=1)
                t_count += t.shape[1]
                if cond_rows:
                    # Conditions at t=0, as MGN-V reads them (input-only rows).
                    block = np.concatenate([block, nodal[cond_rows[0]:cond_rows[-1] + 1, 0, :]], axis=0)
                f_lo = np.minimum(f_lo, block.min(axis=1))
                f_hi = np.maximum(f_hi, block.max(axis=1))
                n_read += 1

    out = len(target_rows)
    f_lo[:out], f_hi[:out] = _range_override(config, 'target', f_lo[:out], f_hi[:out])
    f_lo[out:], f_hi[out:] = _range_override(config, 'cond', f_lo[out:], f_hi[out:])
    t_mean = t_sum / t_count
    t_std = np.sqrt(np.maximum(t_sq / t_count - np.square(t_mean), 0.0))
    r = config.get('edge_attr_r', 'auto')
    edge_r = 0.5 * mean_edge if str(r).lower() == 'auto' else float(r)
    stats = {
        'pos_center': [float(v) for v in center],
        'pos_scale': scale,
        'target_min': [float(v) for v in f_lo[:out]],
        'target_max': [float(v) for v in f_hi[:out]],
        'target_scaling': scaling,
        'target_mean': [float(v) for v in t_mean],
        'target_std': [float(v) for v in t_std],
        'cond_min': [float(v) for v in f_lo[out:]],
        'cond_max': [float(v) for v in f_hi[out:]],
        'node_types': sorted(types),
        'edge_r': float(edge_r),
        'mean_edge_length': mean_edge,
        'output_var': out,
        'cond_var': len(cond_rows),
        'use_node_types': type_row is not None,
        'num_rows': int(num_rows),
        **graph_options(config),
        'rel_pos_ratios': config_rel_pos_ratios(config),
    }
    log(f'Normalization from {len(train_groups)} train systems / {n_read} draws '
        f'({time.time() - t0:.1f}s): pos centre {np.round(center, 4).tolist()} scale {scale:.4g}; '
        f'mean edge {mean_edge:.4g} -> r {edge_r:.4g}; target min {np.round(f_lo[:out], 6).tolist()} '
        f'max {np.round(f_hi[:out], 6).tolist()} mean {np.round(t_mean, 6).tolist()} '
        f'std {np.round(t_std, 6).tolist()} (target_scaling {scaling}); node types {stats["node_types"]}')
    return stats


def graph_options(config):
    """Graph-building options, stored in the statistics so every later build
    (the LDGN stage, inference) makes the graph the VGAE was trained on.

    pos_dim    2 drops the z coordinate (upstream dim 2: EllipseFlow); 3 default
    knn_edges  k > 0: directed kNN(k) on the coordinates (upstream ConnectKNN)
               instead of the file's mesh_edge; 0 default
    dirichlet_node_types / dirichlet_channels
               upstream AddDirichletMask: the target channels (default all)
               of nodes whose node-type value is listed are the known boundary
               values -- the VGAE decoder copies them from the target in
               training and from `dirichlet_values` in sampling
    edge_cond_free_stream
               upstream EdgeCondFreeStream(normals): per edge the x components
               of its unit tangent, of the sender's normal (the `cond_var`
               rows, which must be the unit normals) and of their cross product
    """
    pos_dim = int(config.get('pos_dim', 3))
    if pos_dim not in (2, 3):
        raise ValueError(f'pos_dim must be 2 or 3, got {pos_dim}')
    knn = int(config.get('knn_edges', 0) or 0)
    if knn < 0:
        raise ValueError(f'knn_edges must be >= 0, got {knn}')
    types = config.get('dirichlet_node_types')
    types = [] if types is None else [int(v) for v in _floats(types, 'dirichlet_node_types')]
    chans = config.get('dirichlet_channels')
    chans = [] if chans is None else [int(v) for v in _floats(chans, 'dirichlet_channels')]
    out = int(config['output_var'])
    if chans and not types:
        raise ValueError('dirichlet_channels needs dirichlet_node_types')
    if any(not 0 <= c < out for c in chans):
        raise ValueError(f'dirichlet_channels must be in [0, output_var={out}); got {chans}')
    if types and not bool(config.get('use_node_types', True)):
        raise ValueError('dirichlet_node_types needs the node-type row (use_node_types True)')
    free = bool(config.get('edge_cond_free_stream', False))
    if free and pos_dim != 3:
        raise ValueError('edge_cond_free_stream needs pos_dim 3 (a cross product)')
    if free and int(config.get('cond_var', 0) or 0) != 3:
        raise ValueError('edge_cond_free_stream reads the unit normals from cond_var 3 rows')
    return {'pos_dim': pos_dim, 'knn_edges': knn, 'dirichlet_node_types': types,
            'dirichlet_channels': chans or (list(range(out)) if types else []),
            'edge_cond_free_stream': free}


def edge_features(stats):
    """Edge input width: the coordinate difference, plus the 3 free-stream terms."""
    return int(stats.get('pos_dim', 3)) + (3 if stats.get('edge_cond_free_stream') else 0)


def cond_features(stats):
    n = int(stats['cond_var']) + (len(stats['node_types']) if stats['use_node_types'] else 0)
    return n if n > 0 else 1     # the constant `loc` of build_static


REL_POS_RATIOS = (1.0, 2.0, 4.0, 8.0, 40.0 / 3.0, 80.0 / 3.0)   # Wing: 0.015 * these


def config_rel_pos_ratios(config):
    """`rel_pos_ratios` from the config (a scalar parses bare), else the Wing ratios."""
    value = config.get('rel_pos_ratios')
    if value is None:
        return [float(r) for r in REL_POS_RATIOS]
    values = value if isinstance(value, (list, tuple)) else [value]
    ratios = [float(r) for r in values]
    if not ratios or any(not np.isfinite(r) or r <= 0 for r in ratios):
        raise ValueError(f'rel_pos_ratios must be positive numbers; got {value!r}')
    return ratios


def rel_pos_scaling(stats, num_scales):
    # Checkpoints written before `rel_pos_ratios` existed used the Wing ratios.
    ratios = list(stats.get('rel_pos_ratios') or REL_POS_RATIOS)
    while len(ratios) < num_scales:
        ratios.append(ratios[-1] * 2.0)
    return [float(stats['edge_r']) * r for r in ratios[:num_scales]]


def _minmax(values, vmin, vmax):
    """Upstream ScaleAttr per channel; a constant channel maps to 0."""
    vmin = np.asarray(vmin, dtype=np.float64)
    vmax = np.asarray(vmax, dtype=np.float64)
    span = vmax - vmin
    safe = np.where(span > 0, span, 1.0)
    out = 2.0 * (values - vmin) / safe - 1.0
    return np.where(span > 0, out, 0.0)


TARGET_SCALINGS = ('minmax', 'standard')   # minmax (upstream ScaleAttr) is the default


def target_scaling(config):
    """`target_scaling` from the config: `minmax` (default) or `standard`."""
    value = str(config.get('target_scaling', 'minmax')).lower()
    if value not in TARGET_SCALINGS:
        raise ValueError(f"target_scaling must be one of {', '.join(TARGET_SCALINGS)}; got {value!r}")
    return value


def _target_mean_std(stats):
    """Per-channel train mean and std; a constant channel divides by 1 (maps to 0)."""
    mean = np.asarray(stats['target_mean'], dtype=np.float64)
    std = np.asarray(stats['target_std'], dtype=np.float64)
    return mean, np.where(std > 0, std, 1.0)


def normalize_target(values, stats):
    """[N, out] physical -> model units ([-1, 1] for minmax, z-scores for standard)."""
    # Checkpoints written before `target_scaling` existed are min/max.
    if stats.get('target_scaling', 'minmax') == 'standard':
        mean, std = _target_mean_std(stats)
        return (np.asarray(values, dtype=np.float64) - mean) / std
    return _minmax(values, stats['target_min'], stats['target_max'])


def denormalize_target(values, stats):
    """[..., out] model units -> physical (the inverse of normalize_target)."""
    if stats.get('target_scaling', 'minmax') == 'standard':
        mean, std = _target_mean_std(stats)
        return np.asarray(values, dtype=np.float64) * std + mean
    vmin = np.asarray(stats['target_min'], dtype=np.float64)
    vmax = np.asarray(stats['target_max'], dtype=np.float64)
    return (np.asarray(values, dtype=np.float64) + 1.0) * 0.5 * (vmax - vmin) + vmin


# ---------------------------------------------------------------------------
# Static per-system graph
# ---------------------------------------------------------------------------



def build_static(f, sid, stats, num_scales, config):
    """The draw-independent part of one system's graph, as a dict of CPU tensors.

    Runs upstream MeshCoarsening(num_scales) once (Guillard levels
    `pos_k`, `edge_index_k`, `edge_attr_k`, `e_{k-1}{k}`, `idx{k-1}_to_idx{k}`,
    `batch_k`, `coarse_mask_k`). Integer tensors are kept as int32 to halve
    the cache; `make_graph` restores int64. The level-1 `batch` the transform
    adds is not kept: the collater writes its own.
    """
    nodal = _nodal(f, sid)
    num_rows = nodal.shape[0]
    _, _, type_row = row_layout(config, num_rows)
    raw = nodal[0:3, 0, :].T.astype(np.float64)
    num_nodes = raw.shape[0]
    # Checkpoints written before these options existed: 3-D, mesh edges.
    pos_dim = int(stats.get('pos_dim', 3))
    pos = torch.as_tensor(((raw - np.asarray(stats['pos_center'])) / stats['pos_scale'])[:, :pos_dim],
                          dtype=torch.float32)
    knn = int(stats.get('knn_edges', 0) or 0)
    if knn > 0:
        edge_index = _knn_edges(raw[:, :pos_dim], knn, num_nodes)
    else:
        edge_index = _bidirectional_edges(f[f'data/{sid}/mesh_edge'][()], num_nodes)
    deg = torch.bincount(edge_index[1], minlength=num_nodes)
    if int((deg == 0).sum()) > 0:
        raise ValueError(f'sample {sid}: {int((deg == 0).sum())} node(s) have no mesh edge; '
                         'Guillard coarsening needs a connected mesh')
    edge_attr = (pos[edge_index[1]] - pos[edge_index[0]]) / (2.0 * stats['edge_r'])
    g = Graph(pos=pos, edge_index=edge_index, edge_attr=edge_attr)
    if type_row is not None:
        types = np.rint(nodal[type_row, 0, :]).astype(np.int64)
        lut = {t: i for i, t in enumerate(stats['node_types'])}
        unknown = sorted(set(np.unique(types).tolist()) - set(lut))
        if unknown:
            raise ValueError(f'sample {sid}: node type(s) {unknown} not seen in the train split '
                             f'({stats["node_types"]})')
        idx = torch.as_tensor([lut[t] for t in types.tolist()], dtype=torch.long)
        g.loc = torch.nn.functional.one_hot(idx, num_classes=len(lut)).float()
    elif int(stats['cond_var']) == 0:
        g.loc = torch.ones(num_nodes, 1)
    dir_types = list(stats.get('dirichlet_node_types') or [])
    if dir_types:
        if type_row is None:
            raise ValueError('dirichlet_node_types needs the node-type row')
        on = torch.as_tensor(np.isin(types, dir_types))
        mask = torch.zeros(num_nodes, int(stats['output_var']), dtype=torch.bool)
        mask[:, list(stats['dirichlet_channels'])] = on[:, None]
        g.dirichlet_mask = mask
    if stats.get('edge_cond_free_stream'):
        _, cond_rows, _ = row_layout(config, num_rows)
        normals = torch.as_tensor(nodal[cond_rows[0]:cond_rows[0] + 3, 0, :].T, dtype=torch.float32)
        tangent = edge_attr / edge_attr.norm(dim=-1, keepdim=True)
        normal = normals[edge_index[0]]
        third = torch.cross(tangent, normal, dim=-1)
        g.edge_cond = torch.cat([tangent[:, [0]], normal[:, [0]], third[:, [0]]], dim=1)
    if num_scales < 2:
        raise ValueError(f'num_scales must be at least 2 (got {num_scales})')
    g = MeshCoarsening(num_scales, rel_pos_scaling=rel_pos_scaling(stats, num_scales),
                       scalar_rel_pos=True)(g)
    static = {}
    for key in g.keys():
        value = g[key]
        if key == 'batch' or not isinstance(value, torch.Tensor):
            continue
        if value.dtype == torch.long:
            value = value.to(torch.int32)
        static[key] = value.contiguous()
    static['_num_nodes'] = num_nodes
    return static


def build_statics(config, groups, stats, num_scales, log=print, what='systems'):
    """{group key: static dict} for every system in `groups`."""
    statics = {}
    t0 = time.time()
    with h5py.File(config.get('_static_source') or config['dataset_dir'], 'r') as f:
        for i, (key, sids) in enumerate(groups.items()):
            statics[key] = build_static(f, sids[0], stats, num_scales, config)
            if (i + 1) % 10 == 0 or i + 1 == len(groups):
                log(f'  static graphs: {i + 1}/{len(groups)} {what} '
                    f'({time.time() - t0:.1f}s, scales={num_scales})')
    return statics


def build_statics_from(h5_path, config, groups, stats, num_scales, log=print, what='systems'):
    cfg = dict(config, _static_source=h5_path)
    return build_statics(cfg, groups, stats, num_scales, log=log, what=what)


def make_graph(static, target=None, glob=None):
    """A fresh Graph for one draw: static tensors cloned (the Collater edits
    edge_index_k / idx in place), int32 back to int64."""
    g = Graph()
    for key, value in static.items():
        if key.startswith('_'):
            continue
        value = value.clone()
        if value.dtype == torch.int32:
            value = value.long()
        g[key] = value
    if target is not None:
        g.target = target
    if glob is not None:
        g.glob = glob
    return g


def read_fields(f, sid, stats, config):
    """(target [N, out], glob [N, cond] or None), normalized.

    The target is the final timestep; the input-only condition rows are read
    at t=0, as MeshGraphNets_Variational reads them (identical on static data).
    """
    nodal = _nodal(f, sid)
    target_rows, cond_rows, _ = row_layout(config, nodal.shape[0])
    block = nodal[target_rows[0]:target_rows[-1] + 1, -1, :].T.astype(np.float64)
    target = torch.as_tensor(normalize_target(block, stats), dtype=torch.float32)
    glob = None
    if cond_rows:
        cond = nodal[cond_rows[0]:cond_rows[-1] + 1, 0, :].T.astype(np.float64)
        glob = torch.as_tensor(_minmax(cond, stats['cond_min'], stats['cond_max']),
                               dtype=torch.float32)
    return target, glob


def read_conditions_raw(f, sid, config):
    """Physical condition rows [cond, N] at t=0 (to check a system's draws share them)."""
    nodal = _nodal(f, sid)
    _, cond_rows, _ = row_layout(config, nodal.shape[0])
    if not cond_rows:
        return None
    return nodal[cond_rows[0]:cond_rows[-1] + 1, 0, :]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SystemDrawDataset(torch.utils.data.Dataset):
    """One item = one draw of one system.

    mode 'random': upstream semantics -- the epoch visits every system
    `draws_per_epoch` times and each visit picks one of its draws at random
    (torch RNG, so DataLoader workers get distinct seeded streams).
    mode 'fixed':  the first `draws_per_system` draws of every system, in
    order (validation, visualization).
    """

    def __init__(self, h5_path, groups, statics, stats, config, mode='random',
                 draws_per_epoch=1, draws_per_system=1):
        self.h5_path = h5_path
        self.keys = list(groups)
        self.groups = {k: list(v) for k, v in groups.items()}
        self.statics = statics
        self.stats = stats
        self.config = {k: config[k] for k in ('output_var', 'cond_var', 'use_node_types') if k in config}
        self.mode = mode
        self.draws_per_epoch = max(1, int(draws_per_epoch))
        if mode == 'fixed':
            self.items = [(k, s) for k in self.keys for s in self.groups[k][:max(1, int(draws_per_system))]]
        elif mode != 'random':
            raise ValueError(f'mode must be random or fixed, got {mode!r}')
        self._h5 = None
        self._pid = None

    def __len__(self):
        if self.mode == 'fixed':
            return len(self.items)
        return len(self.keys) * self.draws_per_epoch

    def _file(self):
        if self._h5 is None or self._pid != os.getpid():
            self._h5 = h5py.File(self.h5_path, 'r')
            self._pid = os.getpid()
        return self._h5

    def item_ids(self, index):
        if self.mode == 'fixed':
            return self.items[index]
        key = self.keys[index % len(self.keys)]
        sids = self.groups[key]
        return key, sids[int(torch.randint(len(sids), (1,)).item())]

    def __getitem__(self, index):
        key, sid = self.item_ids(index)
        target, glob = read_fields(self._file(), sid, self.stats, self.config)
        g = make_graph(self.statics[key], target=target, glob=glob)
        g.sample_id = torch.tensor([int(sid)])
        return g

    def __getstate__(self):
        state = dict(self.__dict__)
        state['_h5'] = None
        state['_pid'] = None
        return state
