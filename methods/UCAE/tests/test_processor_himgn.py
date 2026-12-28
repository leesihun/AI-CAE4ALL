"""HI-MGN core of the stage-2 processor (model/processors/himgn.py, himgn_hierarchy.py): small synthetic meshes, CPU,
no data files. Levels built by prepare, the forward pass, gradients, relabelled nodes, checkpointing, the wrapper."""
from collections import deque

import numpy as np
import pytest
import torch

from model.processors import Processor
from model.processors.himgn import HIMGNCore
from model.processors.himgn_hierarchy import build

torch.set_num_threads(2)

SMALL = dict(mp_per_level=[1, 2, 2, 1, 1], clusters=[0.2, 4])


def grid_mesh(nx, ny, nz, seed=0):
    """A jittered grid of corner nodes linked along x, y, z and one diagonal, with a mid-side node on every link (as
    second-order elements: most nodes have 2 edges). -> pos (N, 3) float32 centred with RMS radius 1, edges (2, E)."""
    rng = np.random.default_rng(seed)
    idx = np.arange(nx * ny * nz).reshape(nx, ny, nz)
    grid = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing='ij'), -1).reshape(-1, 3)
    corners = grid + rng.uniform(-0.2, 0.2, grid.shape)
    links = np.concatenate([np.stack([idx[:-1].ravel(), idx[1:].ravel()]),
                            np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()]),
                            np.stack([idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel()]),
                            np.stack([idx[:, :-1, :-1].ravel(), idx[:, 1:, 1:].ravel()])], 1)
    mid = len(corners) + np.arange(links.shape[1])
    pos = np.concatenate([corners, corners[links].mean(0)])
    pos = pos - pos.mean(0)
    edges = np.concatenate([np.stack([links[0], mid]), np.stack([mid, links[1]])], 1)
    return (pos / np.sqrt((pos ** 2).sum(1).mean())).astype(np.float32), edges


def parts_mesh():
    """Three grids far apart plus 4 nodes without any edge: with 2 seeds some connected parts get none."""
    pos, edges, n = [], [], 0
    for q in range(3):
        p, e = grid_mesh(2, 2, 3, seed=q)
        pos.append(p + 10.0 * q)
        edges.append(e + n)
        n += len(p)
    pos.append(np.random.default_rng(9).normal(size=(4, 3)).astype(np.float32) + 5.0)
    return np.concatenate(pos), np.concatenate(edges, 1)


def n_levels(mesh):
    return sum(key.startswith('cluster_') for key in mesh)


def level_sizes(mesh, n):
    return [n] + [len(mesh[f'seed_{l}']) for l in range(1, n_levels(mesh) + 1)]


def pairs(index):
    return set(zip(*np.asarray(index).tolist()))


def to64(mesh):
    return {k: v.double() if v.is_floating_point() else v for k, v in mesh.items()}


def rel(a, b):
    return float((a - b).norm() / b.norm())


def reference_clusters(pos, ei, k):
    """The original's algorithm written the slow, plain way (methods/MeshGraphNets model/coarsening.py): farthest
    point sampling from node 0, one seed more for every connected part without one, then ONE queue over all seeds,
    the neighbours of a node visited in ascending order. -> (cluster, seeds)"""
    n, p = len(pos), pos.astype(np.float64)
    nbrs = [sorted(set(ei[1][ei[0] == i].tolist())) for i in range(n)]
    seeds, near = [0], np.full(n, np.inf)
    for _ in range(k - 1):
        near = np.minimum(near, ((p - p[seeds[-1]]) ** 2).sum(1))
        near[seeds] = -1.0
        seeds.append(int(near.argmax()))
    part = np.full(n, -1)
    for i in range(n):                                                  # connected parts, numbered by their lowest node
        if part[i] < 0:
            part[i], stack = i, [i]
            while stack:
                for j in nbrs[stack.pop()]:
                    if part[j] < 0:
                        part[j] = i
                        stack.append(j)
    seeds += [i for i in np.unique(part).tolist() if i not in set(part[seeds].tolist())]
    cluster, dist, queue = np.full(n, -1), np.full(n, n + 1), deque(seeds)
    cluster[seeds], dist[seeds] = np.arange(len(seeds)), 0
    while queue:
        i = queue.popleft()
        for j in nbrs[i]:
            if dist[i] + 1 < dist[j]:
                dist[j], cluster[j] = dist[i] + 1, cluster[i]
                queue.append(j)
    return cluster, np.array(seeds)


# ------------------------------------------------------------------------------------------------- prepare
@pytest.mark.parametrize('shape, clusters', [((2, 2, 4), [0.1, 100]), ((3, 4, 5), [0.2, 4]),
                                             ((4, 5, 6), [40, 0.02, 3])])
def test_prepare_is_deterministic_and_consistent(shape, clusters):
    pos, edges = grid_mesh(*shape)
    settings = dict(mp_per_level=[1] * (2 * len(clusters) + 1), clusters=clusters)
    mesh = HIMGNCore.prepare(pos, edges, settings)
    again = HIMGNCore.prepare(pos.copy(), edges.copy(), settings)
    assert mesh.keys() == again.keys() and all(torch.equal(mesh[k], again[k]) for k in mesh)
    assert all(v.dtype == (torch.float32 if 'attr' in k else torch.int64) for k, v in mesh.items())

    sizes = level_sizes(mesh, len(pos))
    assert n_levels(mesh) == len(clusters)
    assert all(a > b >= 2 for a, b in zip(sizes, sizes[1:]))            # every level smaller than the one above
    assert pairs(mesh['edge_index_0']) == pairs(edges) | pairs(edges[::-1])
    level_pos = torch.from_numpy(pos)
    for l in range(len(sizes)):
        if l:                                                           # a coarse node sits on its seed
            below, level_pos = level_pos, level_pos[mesh[f'seed_{l}']]
        ei, attr = mesh[f'edge_index_{l}'], mesh[f'edge_attr_{l}']
        assert ei.shape[0] == 2 and attr.shape == (ei.shape[1], 4)
        assert 0 <= int(ei.min()) and int(ei.max()) < sizes[l] and bool((ei[0] != ei[1]).all())
        assert pairs(ei) == pairs(ei.flip(0)) and len(pairs(ei)) == ei.shape[1]     # both directions, each once
        length = (level_pos[ei[1]] - level_pos[ei[0]]).norm(dim=1)
        want = torch.cat([level_pos[ei[1]] - level_pos[ei[0]], length[:, None]], 1) / length.mean()
        assert torch.allclose(attr, want, atol=1e-5) and abs(float(attr[:, 3].mean()) - 1) < 1e-5
        if l == 0:
            continue
        cluster, up, up_attr = mesh[f'cluster_{l}'], mesh[f'unpool_index_{l}'], mesh[f'unpool_attr_{l}']
        assert cluster.shape == (sizes[l - 1],) and torch.equal(cluster[mesh[f'seed_{l}']], torch.arange(sizes[l]))
        fine = mesh[f'edge_index_{l - 1}']                              # coarse edges = cluster pairs joined by an edge
        assert pairs(ei) == {(a, b) for a, b in pairs(cluster[fine]) if a != b}
        own, coarse = {(int(c), j) for j, c in enumerate(cluster)}, pairs(ei)
        assert pairs(up) == own | {(t, j) for c, j in own for s, t in coarse if s == c}     # own cluster + next ones
        assert len(pairs(up)) == up.shape[1]
        vec = below[up[1]] - level_pos[up[0]]
        assert torch.allclose(up_attr, vec / vec.norm(dim=1).mean(), atol=1e-5)


def test_edge_inputs_do_not_depend_on_the_size_of_the_part():
    pos, edges = grid_mesh(3, 4, 5)
    a, b = (HIMGNCore.prepare(scale * pos, edges, SMALL) for scale in (1.0, 1000.0))
    for key in a:
        assert torch.allclose(a[key], b[key], rtol=1e-4, atol=1e-5) if 'attr' in key else torch.equal(a[key], b[key])


@pytest.mark.parametrize('clusters, sizes', [([0.1, 100], [5, 4]), ([0.5, 0.2], [25, 10]), ([1000, 1000], [49, 48]),
                                              ([7, 0.001], [7, 2]), ([1, 1], [2])])
def test_number_of_coarse_nodes(clusters, sizes):
    """Share of the N = 50 nodes below 1, else a count; at least 2, at most one less than the level above; no level
    below a level of 2 nodes."""
    pos, edges = grid_mesh(2, 2, 4)
    assert len(pos) == 50
    assert level_sizes(build(pos, edges, clusters), 50)[1:] == sizes


@pytest.mark.parametrize('mesh_of', [lambda: grid_mesh(3, 4, 4), lambda: grid_mesh(2, 2, 4, seed=5), parts_mesh])
@pytest.mark.parametrize('k', [2, 7, 20])
def test_clusters_match_the_sequential_reference(mesh_of, k):
    pos, edges = mesh_of()
    mesh = build(pos, edges, [k])
    cluster, seeds = reference_clusters(pos, mesh['edge_index_0'], k)
    assert np.array_equal(mesh['seed_1'], seeds) and np.array_equal(mesh['cluster_1'], cluster)


def test_parts_without_a_seed_and_single_nodes():
    pos, edges = parts_mesh()
    mesh = HIMGNCore.prepare(pos, edges, dict(mp_per_level=[1, 1, 1, 1, 1], clusters=[2, 2]))
    assert len(mesh['seed_1']) > 2                                       # 3 parts + 4 single nodes, only 2 seeds asked
    core = HIMGNCore(16, mp_per_level=[1, 1, 1, 1, 1], clusters=[2, 2])
    out = core(torch.randn(len(pos), 16), torch.from_numpy(pos), mesh)
    assert out.shape == (len(pos), 16) and bool(torch.isfinite(out).all())


# ------------------------------------------------------------------------------------------------- forward
def test_forward_shape_and_gradients_reach_every_parameter():
    torch.manual_seed(0)
    pos, edges = grid_mesh(3, 4, 5)
    core = HIMGNCore(32, **SMALL).train()
    mesh = HIMGNCore.prepare(pos, edges, SMALL)
    assert n_levels(mesh) == core.levels == 2
    h = torch.randn(len(pos), 32, requires_grad=True)
    out = core(h, torch.from_numpy(pos), mesh)
    assert out.shape == (len(pos), 32) and bool(torch.isfinite(out).all())
    out.square().mean().backward()
    for name, p in core.named_parameters():
        assert p.grad is not None and float(p.grad.abs().sum()) > 0, name
    assert bool((h.grad.abs().sum(1) > 0).all())                        # every node counts


def test_fewer_levels_than_configured():
    """A level of 2 nodes ends the hierarchy; the V-cycle then runs on the levels that exist."""
    pos, edges = grid_mesh(2, 2, 4)
    settings = dict(mp_per_level=[1, 1, 1, 1, 1], clusters=[1, 1])
    mesh = HIMGNCore.prepare(pos, edges, settings)
    assert n_levels(mesh) == 1
    out = HIMGNCore(16, **settings)(torch.randn(len(pos), 16), torch.from_numpy(pos), mesh)
    assert out.shape == (len(pos), 16) and bool(torch.isfinite(out).all())


def relabel(pos, edges, perm, rng):
    """New node j = old node perm[j]; the edges renumbered, shuffled and some turned round."""
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm))
    new = inv[edges][:, rng.permutation(edges.shape[1])]
    turn = rng.random(new.shape[1]) < 0.5
    new[:, turn] = new[::-1][:, turn]
    return pos[perm], new, inv


def test_relabelled_nodes():
    """Farthest point sampling starts at node 0. With node 0 kept (and no two nodes exactly equally far, as on this
    jittered mesh), another numbering of nodes and edges gives the same levels, and the output is the permuted output
    up to rounding, because the sums run in another order: measured 5e-16 in float64 and 2e-7 in float32, asserted
    1e-12 and 1e-5. With another node 0 the seeds, hence the levels, are other ones: the processor is then another
    (equally valid) function of the mesh (7 % away with untrained weights here), so nothing is asserted on closeness."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    pos, edges = grid_mesh(3, 4, 5)
    n = len(pos)
    core = HIMGNCore(32, **SMALL).eval()
    h = torch.randn(n, 32)
    mesh = HIMGNCore.prepare(pos, edges, SMALL)
    perm = np.concatenate([[0], 1 + rng.permutation(n - 1)])
    pos_p, edges_p, inv = relabel(pos, edges, perm, rng)
    mesh_p = HIMGNCore.prepare(pos_p, edges_p, SMALL)

    assert torch.equal(mesh_p['cluster_1'], mesh['cluster_1'][perm])    # same clusters with the same numbers
    assert torch.equal(mesh_p['seed_1'], torch.from_numpy(inv)[mesh['seed_1']])
    for key in ('edge_index_1', 'edge_index_2', 'edge_attr_1', 'edge_attr_2', 'cluster_2', 'seed_2', 'unpool_index_2',
                'unpool_attr_2'):
        assert torch.equal(mesh_p[key], mesh[key]), key                 # the coarse levels do not see the numbering
    with torch.no_grad():
        out = core(h, torch.from_numpy(pos), mesh)
        out_p = core(h[perm], torch.from_numpy(pos_p), mesh_p)
        assert rel(out_p, out[perm]) < 1e-5
        core.double()
        out = core(h.double(), torch.from_numpy(pos).double(), to64(mesh))
        out_p = core(h.double()[perm], torch.from_numpy(pos_p).double(), to64(mesh_p))
        assert rel(out_p, out[perm]) < 1e-12

        perm = rng.permutation(n)                                       # node 0 is another node now
        assert perm[0] != 0
        pos_p, edges_p, _ = relabel(pos, edges, perm, rng)
        out_p = core(h.double()[perm], torch.from_numpy(pos_p).double(), to64(HIMGNCore.prepare(pos_p, edges_p, SMALL)))
        assert out_p.shape == out.shape and bool(torch.isfinite(out_p).all())


def test_checkpointing_gives_the_same_output_and_gradients():
    torch.manual_seed(0)
    pos, edges = grid_mesh(3, 4, 5)
    mesh = HIMGNCore.prepare(pos, edges, SMALL)
    h = torch.randn(len(pos), 32)
    results = []
    for checkpointing in (False, True):
        torch.manual_seed(1)
        core = HIMGNCore(32, checkpointing=checkpointing, **SMALL).train()
        x = h.clone().requires_grad_()
        out = core(x, torch.from_numpy(pos), mesh)
        out.square().mean().backward()
        results.append((out.detach(), x.grad, [p.grad for p in core.parameters()]))
    (out_a, gx_a, g_a), (out_b, gx_b, g_b) = results
    assert rel(out_b, out_a) < 1e-6 and rel(gx_b, gx_a) < 1e-5
    assert all(float((a - b).norm()) <= 1e-5 * float(a.norm()) for a, b in zip(g_a, g_b))
    core.eval()                                                         # checkpointing is for training only
    with torch.no_grad():
        assert rel(core(h, torch.from_numpy(pos), mesh), out_a) < 1e-6


# ------------------------------------------------------------------------------------------------- wrapper
def test_through_the_processor_wrapper():
    torch.manual_seed(0)
    pos, edges = grid_mesh(3, 4, 5)
    n = len(pos)
    processor = Processor('himgn', d=16, width=32, core_settings=SMALL).train()
    assert processor.needs_mesh
    mesh = processor.prepare(pos, edges)
    a, b = torch.randn(n, 16), torch.randn(n, 16)
    out = processor(a, b, torch.from_numpy(pos), mesh)
    assert out.shape == (n, 16)
    out.square().mean().backward()
    for name, p in processor.named_parameters():
        assert p.grad is not None and float(p.grad.abs().sum()) > 0, name

    rebuilt = Processor(**processor.settings)                           # what inference does from a checkpoint
    rebuilt.load_state_dict(processor.state_dict())
    with torch.no_grad():
        assert torch.equal(rebuilt.eval()(a, b, torch.from_numpy(pos), rebuilt.prepare(pos, edges)),
                           processor.eval()(a, b, torch.from_numpy(pos), mesh))


def test_from_config():
    pos, edges = grid_mesh(2, 2, 4)
    common = dict(processor='himgn', processor_width=32)
    config = dict(common, processor_checkpointing=True, himgn_mp_per_level=[1, 2, 1], himgn_clusters=0.2)
    p = Processor.from_config(config, d=16)                             # a single value is a scalar from the parser
    assert p.core_settings == dict(mp_per_level=[1, 2, 1], clusters=[0.2], checkpointing=True)
    assert p.core.levels == 1 and p.core.checkpointing and len(p.core.pre[0]) == 1 and len(p.core.coarsest) == 2
    mesh = p.prepare(pos, edges)
    assert level_sizes(mesh, len(pos)) == [50, 10]
    assert p(torch.randn(50, 16), torch.randn(50, 16), torch.from_numpy(pos), mesh).shape == (50, 16)

    p = Processor.from_config(dict(common, processor_checkpointing=False), d=16)     # defaults: 4 6 8 6 4 and 0.1 100
    assert p.core_settings == dict(mp_per_level=[4, 6, 8, 6, 4], clusters=[0.1, 100], checkpointing=False)
    assert [len(b) for b in p.core.pre] == [4, 6] and [len(b) for b in p.core.post] == [4, 6]
    assert len(p.core.coarsest) == 8
    assert level_sizes(p.prepare(pos, edges), len(pos)) == [50, 5, 4]


@pytest.mark.parametrize('settings', [dict(mp_per_level=[4, 6, 8, 6]), dict(mp_per_level=4),
                                      dict(mp_per_level=[1, 0, 1]),
                                      dict(mp_per_level=[1, 1, 1], clusters=[0.1, 100]), dict(clusters=[0.1, 2.5]),
                                      dict(clusters=[0.1, -3]), dict(clusters=0.1)])
def test_wrong_settings_are_refused(settings):
    with pytest.raises(ValueError, match='himgn_'):
        HIMGNCore(16, **settings)
    config = dict({f'himgn_{k}': v for k, v in settings.items()}, processor_checkpointing=False)
    with pytest.raises(ValueError, match='himgn_'):
        HIMGNCore.settings_from_config(config)
