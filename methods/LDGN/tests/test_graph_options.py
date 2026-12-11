"""train_ratio and the upstream-recipe graph options (general_modules/
mesh_dataset.py::graph_options, the *_range_* / pos_* overrides)."""
import h5py
import numpy as np
import pytest
import torch

from general_modules import mesh_dataset as md
from general_modules.load_config import load_config


def _setup(case, **overrides):
    config = load_config(case.write_config(**overrides))
    train_ids, val_ids, test_ids = md.split_ids(config)
    attr = md.group_attr(config)
    train = md.group_ids(config['dataset_dir'], train_ids, attr)
    stats = md.compute_normalization(config, train, log=lambda *_: None)
    return config, train, stats, (train_ids, val_ids, test_ids)


@pytest.mark.parametrize('group', ['shape_idx', None])
def test_default_split_trains_on_everything(case, group):
    config, _, _, (tr, va, te) = _setup(case, split_group_attr=group)
    assert va == [] and te == []
    assert sorted(tr) == md.list_sample_ids(config['dataset_dir'])


def test_train_ratio_08_keeps_val_and_test(case):
    _, _, _, (tr, va, te) = _setup(case, train_ratio='0.8')
    assert tr and va and te and not (set(tr) & set(va)) and not (set(va) & set(te))


def test_fixed_ranges_and_positions(case):
    config, train, stats, _ = _setup(
        case, target_range_min='-2, -2, -3', target_range_max='2, 2, 3',
        cond_range_min='0, 0', cond_range_max='10, 10', pos_center='1, 2, 0', pos_scale=4)
    assert stats['target_min'] == [-2.0, -2.0, -3.0] and stats['target_max'] == [2.0, 2.0, 3.0]
    assert stats['cond_min'] == [0.0, 0.0] and stats['cond_max'] == [10.0, 10.0]
    assert stats['pos_center'] == [1.0, 2.0, 0.0] and stats['pos_scale'] == 4.0
    key, sids = next(iter(train.items()))
    with h5py.File(config['dataset_dir'], 'r') as f:
        raw = f[f'data/{sids[0]}/nodal_data'][0:3, 0, :].T
        static = md.build_static(f, sids[0], stats, 2, config)
    assert torch.allclose(static['pos'], torch.as_tensor((raw - [1, 2, 0]) / 4, dtype=torch.float32))
    with pytest.raises(ValueError, match='go together'):
        md._range_override({'target_range_min': 0}, 'target', [0.0], [1.0])


def test_knn_edges_directed_and_pos_dim_2(case):
    config, train, stats, _ = _setup(case, knn_edges=4, pos_dim=2)
    assert stats['knn_edges'] == 4 and stats['pos_dim'] == 2
    key, sids = next(iter(train.items()))
    with h5py.File(config['dataset_dir'], 'r') as f:
        static = md.build_static(f, sids[0], stats, 2, config)
        raw = f[f'data/{sids[0]}/nodal_data'][0:2, 0, :].T
    n = static['_num_nodes']
    ei = static['edge_index'].long()
    assert static['pos'].shape == (n, 2) and static['edge_attr'].shape[1] == 2
    # upstream knn_graph: every node receives exactly k edges, from its k nearest others
    assert torch.equal(torch.bincount(ei[1], minlength=n), torch.full((n,), 4))
    assert not bool((ei[0] == ei[1]).any())
    i = 0
    senders = ei[0][ei[1] == i].numpy()
    d = np.linalg.norm(raw - raw[i], axis=1)
    d[i] = np.inf
    assert np.max(d[senders]) <= np.sort(d)[3] + 1e-12


def test_dirichlet_mask_from_node_types(case):
    config, train, stats, _ = _setup(case, dirichlet_node_types=1, dirichlet_channels='0, 1')
    key, sids = next(iter(train.items()))
    with h5py.File(config['dataset_dir'], 'r') as f:
        static = md.build_static(f, sids[0], stats, 2, config)
        types = np.rint(f[f'data/{sids[0]}/nodal_data'][-1, 0, :]).astype(int)
    mask = static['dirichlet_mask']
    assert mask.dtype == torch.bool and mask.shape == (static['_num_nodes'], 3)
    assert torch.equal(mask[:, 0], torch.as_tensor(types == 1)) and torch.equal(mask[:, 0], mask[:, 1])
    assert not bool(mask[:, 2].any())


def test_edge_cond_free_stream(tmp_path):
    """Upstream EdgeCondFreeStream: (t_x, n_x, (t x n)_x) per edge, n the sender's normal."""
    path = tmp_path / 'wing.h5'
    xs, ys = np.meshgrid(np.arange(4.0), np.arange(3.0))
    pos = np.stack([xs.ravel(), ys.ravel(), 0.1 * xs.ravel() ** 2])
    n = pos.shape[1]
    normals = np.tile([[0.0], [0.6], [0.8]], (1, n))
    edges = [(a, a + 1) for a in range(n) if (a + 1) % 4] + [(a, a + 4) for a in range(n - 4)]
    with h5py.File(path, 'w') as f:
        for sid in range(3):
            g = f.create_group(f'data/{sid}')
            nodal = np.concatenate([pos, np.full((1, n), float(sid)), normals])[:, None, :]
            g.create_dataset('nodal_data', data=nodal.astype(np.float32))
            g.create_dataset('mesh_edge', data=np.asarray(edges).T)
            g.create_group('metadata').attrs['shape_idx'] = str(sid)
    config = {'dataset_dir': str(path), 'output_var': 1, 'cond_var': 3, 'use_node_types': False,
              'edge_cond_free_stream': True, 'edge_attr_r': 0.5}
    groups = {str(s): [s] for s in range(3)}
    stats = md.compute_normalization(config, groups, log=lambda *_: None)
    assert md.edge_features(stats) == 6
    with h5py.File(path, 'r') as f:
        static = md.build_static(f, 0, stats, 2, config)
    ei, ea, ec = static['edge_index'].long(), static['edge_attr'], static['edge_cond']
    assert ec.shape == (ei.shape[1], 3)
    t = ea / ea.norm(dim=-1, keepdim=True)
    nv = torch.tensor([0.0, 0.6, 0.8]).expand_as(t)
    assert torch.allclose(ec[:, 0], t[:, 0]) and torch.allclose(ec[:, 1], nv[:, 0])
    assert torch.allclose(ec[:, 2], torch.cross(t, nv, dim=-1)[:, 0], atol=1e-6)


def test_dirichlet_train_and_sample_one_scene_per_group(case, run_main):
    """Trained with the mask, sampled under infer_one_scene_per_group: one
    ensemble per geometry written under its first scene, the masked channels
    of the boundary nodes equal to that scene's values (upstream sample(...,
    dirichlet_values))."""
    keys = dict(dirichlet_node_types=1, dirichlet_channels='0, 1', test_interval=0)
    assert run_main(case.write_config('train', **keys)) == 0
    assert run_main(case.write_config('inference', name='infer.txt', save_rollouts='True',
                                      infer_one_scene_per_group='True')) == 0
    with h5py.File(case.infer, 'r') as f:
        groups = {}
        for k in sorted(f['data'].keys(), key=int):
            groups.setdefault(str(f[f'data/{k}/metadata'].attrs['shape_idx']), []).append(int(k))
        files = sorted((case.out / 'infer').glob('rollout_sample*_vaesample*_steps1.h5'))
        firsts = sorted({int(p.name.split('_')[1][len('sample'):]) for p in files})
        truth = {s: (f[f'data/{s}/nodal_data'][3:6, -1, :], np.rint(f[f'data/{s}/nodal_data'][-1, 0, :]))
                 for s in firsts}
    # One ensemble per system (geometry x condition: the fixture has two of
    # each), never one per scene; every geometry's first scene among them.
    assert len(files) == len(firsts) * 5
    assert len(firsts) < sum(len(v) for v in groups.values())
    assert all(sids[0] in firsts for sids in groups.values())
    for s in firsts:
        target, types = truth[s]
        on = types == 1
        assert on.any()
        with h5py.File(case.out / 'infer' / f'rollout_sample{s}_vaesample0_steps1.h5', 'r') as f:
            pred = f[f'data/{s}/nodal_data'][3:6, 1, :]
        np.testing.assert_allclose(pred[0:2, on], target[0:2, on], rtol=1e-4, atol=1e-4)
        assert not np.allclose(pred[2, on], target[2, on])
