"""`train_ratio` r: split (r, (1-r)/2, (1-r)/2), default 1.0.

r = 1.0 trains on every sample and leaves val/test empty (the trainer then
skips validation and keeps the latest checkpoint); r = 0.8 must reproduce the
former hard-coded 0.8/0.1/0.1 split exactly.
"""
import h5py
import numpy as np
import pytest
import torch

from general_modules.grouped_split import grouped_split_ids, split_ratios
from general_modules.mesh_dataset import MeshGraphDataset

NUM_SAMPLES = 13
STATE_ROWS = 4
NUM_NODES = 16


def _write_fixture(path, num_samples=NUM_SAMPLES, groups=None):
    rng = np.random.default_rng(0)
    side = int(np.sqrt(NUM_NODES))
    xx, yy = np.meshgrid(np.arange(side), np.arange(side))
    pos = np.stack([xx.ravel(), yy.ravel(), np.zeros(NUM_NODES)], 0).astype(np.float32)
    edges = []
    for i in range(side):
        for j in range(side):
            n = i * side + j
            if j + 1 < side:
                edges.append((n, n + 1))
            if i + 1 < side:
                edges.append((n, n + side))
            if i + 1 < side and j + 1 < side:
                edges.append((n, n + side + 1))
    mesh_edge = np.array(edges, dtype=np.int32).T
    with h5py.File(path, 'w') as f:
        f.attrs['num_samples'] = num_samples
        f.attrs['num_features'] = 3 + STATE_ROWS
        f.attrs['num_timesteps'] = 1
        for sid in range(1, num_samples + 1):
            nodal = np.zeros((3 + STATE_ROWS, 1, NUM_NODES), np.float32)
            nodal[0:3, 0] = pos
            nodal[3:, 0] = rng.normal(size=(STATE_ROWS, NUM_NODES))
            g = f.create_group(f'data/{sid}')
            g.create_dataset('nodal_data', data=nodal)
            g.create_dataset('mesh_edge', data=mesh_edge)
            if groups is not None:
                g.create_group('metadata').attrs['geom'] = str(groups(sid))
    return str(path)


def _config(path, **overrides):
    cfg = {
        'dataset_dir': path, 'input_var': STATE_ROWS, 'output_var': STATE_ROWS,
        'cond_var': 0, 'positional_features': 0, 'use_node_types': False,
        'use_parallel_stats': False, 'time_integration': 'ar_ot',
        'latent_dim': 16, 'num_layers': 2, 'num_heads': 2, 'slice_num': 4,
        'std_noise': 0.0,
    }
    cfg.update(overrides)
    return cfg


def _ids(split):
    return [list(map(int, part.sample_ids)) for part in split]


def test_split_ratios_default_and_old_literals():
    assert split_ratios({}) == (1.0, 0.0, 0.0)
    # 0.8 must give the literal floats the trainer used to pass, not
    # (1 - 0.8) / 2 = 0.09999999999999998, which floors n * val one short.
    assert split_ratios({'train_ratio': 0.8}) == (0.8, 0.1, 0.1)
    assert split_ratios({'train_ratio': '0.8'}) == (0.8, 0.1, 0.1)
    assert split_ratios({'train_ratio': 1}) == (1.0, 0.0, 0.0)
    for bad in (0, -0.1, 1.5):
        with pytest.raises(ValueError, match='train_ratio'):
            split_ratios({'train_ratio': bad})


def test_train_ratio_one_puts_every_sample_in_train(tmp_path):
    path = _write_fixture(tmp_path / 'd.h5')
    ds = MeshGraphDataset(path, _config(path))
    train, val, test = _ids(ds.split(*split_ratios({}), seed=42))
    assert sorted(train) == list(range(1, NUM_SAMPLES + 1))
    assert val == [] and test == []


@pytest.mark.parametrize('seed', [0, 42])
def test_train_ratio_08_reproduces_old_split(tmp_path, seed):
    path = _write_fixture(tmp_path / 'd.h5')
    old = _ids(MeshGraphDataset(path, _config(path)).split(0.8, 0.1, 0.1, seed=seed))
    cfg = _config(path, train_ratio=0.8)
    new = _ids(MeshGraphDataset(path, cfg).split(*split_ratios(cfg), seed=seed))
    assert new == old
    assert [len(p) for p in new] == [10, 1, 2]   # int(13*.8), int(13*.1), rest


def test_grouped_split_at_one_and_at_08(tmp_path):
    path = _write_fixture(tmp_path / 'g.h5', num_samples=40, groups=lambda sid: (sid - 1) // 4)
    ids = [str(i) for i in range(1, 41)]
    train, val, test = grouped_split_ids(path, ids, 'geom', *split_ratios({})[:2], 42)
    assert sorted(train, key=int) == ids and val == [] and test == []
    assert (grouped_split_ids(path, ids, 'geom', *split_ratios({'train_ratio': 0.8})[:2], 42)
            == grouped_split_ids(path, ids, 'geom', .8, .1, 42))
    # Fewer than three groups is fine when nothing is held out ...
    two = _write_fixture(tmp_path / 'two.h5', num_samples=6, groups=lambda sid: sid % 2)
    six = [str(i) for i in range(1, 7)]
    assert grouped_split_ids(two, six, 'geom', 1.0, 0.0, 0)[0] == six
    # ... and still an error when val/test groups are required.
    with pytest.raises(ValueError, match='three distinct groups'):
        grouped_split_ids(two, six, 'geom', .8, .1, 0)


@pytest.mark.parametrize('train_ratio', [1.0, 0.8])
def test_single_worker_smoke(tmp_path, monkeypatch, train_ratio):
    """CPU training end to end: r=1.0 has no val/test split, skips validation,
    keeps the latest checkpoint and draws the picture from training samples."""
    from training_profiles.single_training import single_worker

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    path = _write_fixture(tmp_path / 'd.h5')
    cfg_file = tmp_path / 'config.txt'
    cfg_file.write_text('model meshgraphnets\n')
    log_file = tmp_path / 'out' / 'train.log'
    model_file = tmp_path / 'out' / 'model.pth'
    config = _config(
        path, train_ratio=train_ratio, model='transolver', mode='train', gpu_ids=0,
        split_seed=42, modelpath=str(model_file), log_file_dir=str(log_file),
        feature_loss_weights=[1, 1, 1, 1], training_epochs=3, batch_size=2,
        learningr=1e-3, weight_decay=0.0, warmup_epochs=1, num_workers=0,
        grad_accum_steps=1, use_amp=False, use_checkpointing=False, use_ema=False,
        val_interval=2, test_interval=2, test_batch_idx=[0], plot_feature_idx=0,
        display_trainset=False, display_testset=False, max_grad_norm=1.0,
        write_test_predictions=True,
    )
    single_worker(config, str(cfg_file))

    assert model_file.is_file()
    ckpt = torch.load(model_file, map_location='cpu', weights_only=False)
    assert ckpt['epoch'] == 2
    log = log_file.read_text()
    epoch_lines = [ln for ln in log.splitlines() if ln.startswith('Elapsed:')]
    assert len(epoch_lines) == 3
    if train_ratio == 1.0:
        assert all('Valid skipped' in ln for ln in epoch_lines)
        assert np.isnan(ckpt['valid_loss'])
        # the picture fell back to training samples
        assert (tmp_path / 'out' / 'dumps' / 'train').is_dir()
    else:
        assert 'Valid skipped' not in epoch_lines[0]
        assert np.isfinite(ckpt['valid_loss'])


def test_config_validation_rejects_out_of_range_train_ratio():
    from general_modules.config_validation import validate_config

    validate_config({'model': 'transolver', 'mode': 'train', 'train_ratio': 0.8})
    with pytest.raises(ValueError, match='train_ratio'):
        validate_config({'model': 'transolver', 'mode': 'train', 'train_ratio': 0})
