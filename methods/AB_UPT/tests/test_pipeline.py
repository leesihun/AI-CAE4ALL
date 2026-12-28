"""Data contract and end-to-end runs on synthetic mesh HDF5 files (CPU): train -> checkpoint -> inference for a
static case, a temporal autoregressive case with cond_var rows, AR-RT, two branches; resume; node-type row."""
import os

import h5py
import numpy as np
import pytest
import torch

import training_profiles.single_training as single_training
from general_modules.grouped_split import grouped_split_ids, split_ratios
from general_modules.mesh_dataset import MeshGraphDataset
from helpers import base_config, write_mesh_h5
from inference_profiles.rollout import run_inference


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)


def dataset_config(path, **overrides):
    cfg = dict(input_var=2, output_var=2, cond_var=0, positional_features=0, use_node_types=False,
               use_parallel_stats=False, time_integration='ar_ot')
    cfg.update(overrides)
    return cfg


def train(config, tmp_path):
    cfg_file = tmp_path / 'config.txt'
    cfg_file.write_text('model ab_upt\n', encoding='utf-8')
    single_training.single_worker(dict(config), str(cfg_file))
    return torch.load(config['modelpath'], map_location='cpu', weights_only=False)


def infer(config, tmp_path, **overrides):
    cfg = dict(config, mode='inference', **overrides)
    cfg_file = tmp_path / 'config_infer.txt'
    cfg_file.write_text('model ab_upt\n', encoding='utf-8')
    run_inference(cfg, str(cfg_file))
    out = cfg['inference_output_dir']
    return sorted(os.path.join(out, f) for f in os.listdir(out))


# ---------------------------------------------------------------- data contract


@pytest.mark.parametrize('timesteps', [1, 4])
def test_conditions_follow_the_state_and_are_never_zeroed(tmp_path, timesteps):
    path = write_mesh_h5(tmp_path / 'c.h5', state=2, cond=3, timesteps=timesteps)
    train_ds, _, _ = MeshGraphDataset(path, dataset_config(path, cond_var=3)).split(1.0, 0.0, 0.0, seed=0)
    g = train_ds[0]
    assert g.x.shape[1] == 5 and g.y.shape[1] == 2
    cond = g.x[:, 2:].numpy()
    assert np.allclose(cond, cond[0]) and not np.allclose(cond, 0.0)
    if timesteps == 1:
        assert np.allclose(g.x[:, :2].numpy(), 0.0)          # static: the unknown state is zero, conditions are not
    assert np.all(train_ds.node_std[2:] > 1e-3)


@pytest.mark.parametrize('has_type', [True, False])
def test_node_type_row_is_the_last_row(tmp_path, has_type):
    path = write_mesh_h5(tmp_path / 't.h5', state=2, cond=1, node_types=has_type)
    cfg = dataset_config(path, cond_var=1, use_node_types=True)
    if not has_type:
        with pytest.raises(ValueError, match='partNo'):
            MeshGraphDataset(path, cfg)
        return
    train_ds, _, _ = MeshGraphDataset(path, cfg).split(1.0, 0.0, 0.0, seed=0)
    g = train_ds[0]
    assert train_ds.num_node_types == 2 and g.x.shape[1] == 2 + 1 + 2      # state | cond | one-hot
    assert torch.equal(g.part_ids, (torch.arange(g.num_nodes) % 5 == 0).long())


def test_train_ratio_default_and_old_split(tmp_path):
    path = write_mesh_h5(tmp_path / 's.h5', num_samples=13)
    assert split_ratios({}) == (1.0, 0.0, 0.0) and split_ratios({'train_ratio': 0.8}) == (0.8, 0.1, 0.1)
    ids = lambda parts: [sorted(map(int, p.sample_ids)) for p in parts]
    full = ids(MeshGraphDataset(path, dataset_config(path)).split(*split_ratios({}), seed=42))
    assert full[0] == list(range(1, 14)) and full[1] == full[2] == []
    old = ids(MeshGraphDataset(path, dataset_config(path)).split(0.8, 0.1, 0.1, seed=42))
    assert [len(p) for p in old] == [10, 1, 2]
    grouped = write_mesh_h5(tmp_path / 'g.h5', num_samples=12, groups=lambda sid: (sid - 1) // 3)
    parts = grouped_split_ids(grouped, [str(i) for i in range(1, 13)], 'geom', 0.5, 0.25, 0)
    groups = [{(int(s) - 1) // 3 for s in p} for p in parts]
    assert all(groups) and not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])


def test_bbox_normalization_spans_the_training_box(tmp_path):
    path = write_mesh_h5(tmp_path / 'b.h5')
    train_ds, _, _ = MeshGraphDataset(path, dataset_config(path, coordinate_normalization='bbox')).split(
        1.0, 0.0, 0.0, seed=0)
    pos = np.concatenate([train_ds[i].pos_normalized.numpy() for i in range(len(train_ds))])
    assert pos.min() >= -1e-6 and pos.max() <= 1 + 1e-6 and np.isclose((pos.max(0) - pos.min(0)).max(), 1.0)


# ---------------------------------------------------------------- end to end


def test_static_train_then_inference(tmp_path):
    """T = 1 with cond_var rows, node types, geometry encoder, anchors + queries, validation split, EMA,
    the periodic picture; the checkpoint restores the model; inference writes every node."""
    path = write_mesh_h5(tmp_path / 'static.h5', num_samples=10, state=2, cond=2, node_types=True)
    out = tmp_path / 'out'
    cfg = base_config(path, out, cond_var=2, use_node_types=True, train_ratio=0.8, use_ema=True, ema_decay=0.9,
                      test_interval=1, display_testset=True, display_trainset=False, write_test_predictions=True)
    ckpt = train(cfg, tmp_path)
    assert ckpt['model_config']['model'] == 'ab_upt' and ckpt['epoch'] == 2
    assert 'anchor_infer_nodes' not in ckpt['model_config']            # an inference choice, not the checkpoint's
    log = (out / 'train.log').read_text()
    assert len([ln for ln in log.splitlines() if ln.startswith('Elapsed:')]) == 3
    assert np.isfinite(ckpt['valid_loss'])
    files = infer(cfg, tmp_path, infer_dataset=write_mesh_h5(tmp_path / 'held.h5', num_samples=2, state=2,
                                                             cond=2, node_types=True, seed=5),
                  anchor_infer_nodes=0)
    assert len(files) == 2
    with h5py.File(files[0], 'r') as f:
        nodal = f['data/1/nodal_data'][:]
        assert f.attrs['output_var'] == 2
    assert nodal.shape == (3 + 2 + 1, 1, 41) and np.isfinite(nodal).all()
    assert np.array_equal(nodal[-1, 0], (np.arange(41) % 5 == 0).astype(np.float32))   # node types copied through


def test_temporal_autoregressive_with_conditions(tmp_path):
    """T > 1: one-step training on (state, cond) pairs, then a rollout that advances the state and carries the
    conditions unchanged."""
    path = write_mesh_h5(tmp_path / 'temporal.h5', num_samples=4, state=2, cond=1, timesteps=5)
    out = tmp_path / 'out'
    cfg = base_config(path, out, cond_var=1, std_noise=0.01, training_epochs=2, use_checkpointing=True)
    ckpt = train(cfg, tmp_path)
    assert ckpt['model_config']['num_timesteps'] == 5
    files = infer(cfg, tmp_path, infer_timesteps=3)
    with h5py.File(files[0], 'r') as f:
        nodal = f['data/1/nodal_data'][:]
    assert nodal.shape[:2] == (3 + 2 + 1, 4) and np.isfinite(nodal).all()
    with h5py.File(path, 'r') as f:
        truth = f['data/1/nodal_data'][:]
    assert np.allclose(nodal[3:5, 0], truth[3:5, 0])                  # step 0 is the given state
    assert not np.allclose(nodal[3:5, 3], nodal[3:5, 0])              # the rollout moved it


def test_ar_rt_training_rolls_out_every_node(tmp_path):
    path = write_mesh_h5(tmp_path / 'rt.h5', num_samples=3, state=2, cond=1, timesteps=4)
    out = tmp_path / 'out'
    cfg = base_config(path, out, cond_var=1, time_integration='ar_rt', query_nodes=0, training_epochs=1,
                      batch_size=1)
    ckpt = train(cfg, tmp_path)
    assert np.isfinite(ckpt['train_loss'])


def test_two_branches_train_and_infer(tmp_path):
    path = write_mesh_h5(tmp_path / 'br.h5', num_samples=5, state=2, cond=1, node_types=True)
    out = tmp_path / 'out'
    cfg = base_config(path, out, cond_var=1, use_node_types=True, surface_node_types=1, num_layers=4,
                      cross_branch_blocks=1, branch_specific_blocks=1, anchor_nodes=[0, 16],
                      anchor_infer_nodes=[0, 12], optimizer='lion', learningr='1e-4', min_learningr='1e-6')
    ckpt = train(cfg, tmp_path)
    assert ckpt['model_config']['surface_node_types'] == 1
    assert 'blocks.3.1.q.weight' in ckpt['model_state_dict']           # a branch-specific block
    files = infer(cfg, tmp_path)
    with h5py.File(files[0], 'r') as f:
        assert np.isfinite(f['data/1/nodal_data'][:]).all()


def test_resume_continues_bit_identically(tmp_path, monkeypatch):
    """A run cut off after epoch 0 and restarted ends with the same weights as an uninterrupted run."""
    path = write_mesh_h5(tmp_path / 'r.h5', num_samples=6, state=2, cond=1)
    common = dict(cond_var=1, training_epochs=3, test_interval=1, resume_training=True, resume_interval_minutes=0,
                  use_ema=True, ema_decay=0.9)

    full = train(base_config(path, tmp_path / 'a', **common), tmp_path)

    cut = base_config(path, tmp_path / 'b', **common)
    original = single_training.run_periodic_test

    def stop_at_epoch_1(model, loader, device, config, epoch, train_dataset):
        if epoch == 1:
            raise KeyboardInterrupt
        return original(model, loader, device, config, epoch, train_dataset)

    monkeypatch.setattr(single_training, 'run_periodic_test', stop_at_epoch_1)
    cfg_file = tmp_path / 'config.txt'
    cfg_file.write_text('model ab_upt\n', encoding='utf-8')
    single_training.single_worker(dict(cut), str(cfg_file))
    assert os.path.exists(cut['modelpath'] + '.resume')                  # cut off: the state is kept
    assert torch.load(cut['modelpath'], weights_only=False)['epoch'] == 0    # latest checkpoint only
    monkeypatch.setattr(single_training, 'run_periodic_test', original)
    resumed = train(cut, tmp_path)

    assert not os.path.exists(cut['modelpath'] + '.resume')
    assert '==== Resume' in (tmp_path / 'b' / 'train.log').read_text()
    for key, value in full['model_state_dict'].items():
        assert torch.equal(value, resumed['model_state_dict'][key]), key
