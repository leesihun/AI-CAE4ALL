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


def test_train_full_split_then_one_scene_per_group(case, run_main):
    """The default (train_ratio 1.0: no validation split) trains and keeps the
    last checkpoint; infer_one_scene_per_group writes one ensemble per geometry
    under its first scene."""
    assert run_main(case.write_config('train', test_interval=0)) == 0
    assert (case.out / 'model.pth').exists()
    assert run_main(case.write_config('inference', name='infer.txt', save_rollouts='True',
                                      infer_one_scene_per_group='True')) == 0
    with h5py.File(case.infer, 'r') as f:
        groups = {}
        for k in sorted(f['data'].keys(), key=int):
            groups.setdefault(str(f[f'data/{k}/metadata'].attrs['shape_idx']), []).append(int(k))
    files = sorted((case.out / 'infer').glob('rollout_sample*_vaesample*_steps1.h5'))
    written = sorted({int(p.name.split('_')[1][6:]) for p in files})
    # One ensemble per system (geometry x condition: the fixture has two of
    # each), never one per scene; every geometry's first scene among them.
    assert len(written) < sum(len(v) for v in groups.values())
    assert all(s[0] in written for s in groups.values())
