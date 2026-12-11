"""`train_ratio` r: split (r, (1-r)/2, (1-r)/2), default 1.0.

r = 1.0 trains on every sample and leaves val/test empty (the trainer then
skips validation and keeps the latest checkpoint); r = 0.8 must reproduce the
former hard-coded 0.8/0.1/0.1 split exactly.
"""
import h5py
import numpy as np
import pytest
import torch

from general_modules.config_validation import validate_common_config
from general_modules.grouped_split import grouped_split_ids, split_ratios
from general_modules.mesh_dataset import MeshGraphDataset
from tests.conftest import base_config_2d


def _ids(split):
    return [list(map(int, part.sample_ids)) for part in split]


def _cfg(path, **overrides):
    return base_config_2d(path, model='deeponet', deeponet_sensor_resolution=[8, 8], **overrides)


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


def test_train_ratio_is_a_known_validated_key(tiny_static_2d_h5):
    validate_common_config(_cfg(tiny_static_2d_h5, train_ratio=0.8))
    validate_common_config(_cfg(tiny_static_2d_h5, train_ratio=1))
    with pytest.raises(ValueError, match='train_ratio'):
        validate_common_config(_cfg(tiny_static_2d_h5, train_ratio=1.5))


def test_train_ratio_one_puts_every_sample_in_train(tiny_static_2d_h5):
    ds = MeshGraphDataset(tiny_static_2d_h5, _cfg(tiny_static_2d_h5))
    all_ids = sorted(map(int, ds.sample_ids))
    train, val, test = _ids(ds.split(*split_ratios({}), seed=42))
    assert sorted(train) == all_ids
    assert val == [] and test == []


@pytest.mark.parametrize('seed', [1, 42])
def test_train_ratio_08_reproduces_old_split(tiny_static_2d_h5, seed):
    path = tiny_static_2d_h5
    old = _ids(MeshGraphDataset(path, _cfg(path)).split(0.8, 0.1, 0.1, seed=seed))
    cfg = _cfg(path, train_ratio=0.8)
    new = _ids(MeshGraphDataset(path, cfg).split(*split_ratios(cfg), seed=seed))
    assert new == old
    assert [len(p) for p in new] == [8, 1, 1]


def test_grouped_split_at_one_and_at_08(tmp_path):
    def write(path, n, group):
        with h5py.File(path, 'w') as f:
            for sid in range(1, n + 1):
                f.create_group(f'data/{sid}/metadata').attrs['geom'] = str(group(sid))
        return path

    ids = [str(i) for i in range(1, 41)]
    path = write(tmp_path / 'g.h5', 40, lambda sid: (sid - 1) // 4)
    train, val, test = grouped_split_ids(path, ids, 'geom', *split_ratios({})[:2], 42)
    assert sorted(train, key=int) == ids and val == [] and test == []
    assert (grouped_split_ids(path, ids, 'geom', *split_ratios({'train_ratio': 0.8})[:2], 42)
            == grouped_split_ids(path, ids, 'geom', .8, .1, 42))
    # Fewer than three groups is fine when nothing is held out ...
    six = [str(i) for i in range(1, 7)]
    two = write(tmp_path / 'two.h5', 6, lambda sid: sid % 2)
    assert grouped_split_ids(two, six, 'geom', 1.0, 0.0, 0)[0] == six
    # ... and still an error when val/test groups are required.
    with pytest.raises(ValueError, match='three distinct groups'):
        grouped_split_ids(two, six, 'geom', .8, .1, 0)


@pytest.mark.parametrize('train_ratio', [1.0, 0.8])
def test_single_worker_smoke(tiny_static_2d_h5, tmp_path, monkeypatch, capsys, train_ratio):
    """CPU training end to end: r=1.0 has no val/test split, skips validation,
    keeps the latest checkpoint and draws the picture from training samples."""
    from training_profiles.single_training import single_worker

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    cfg_file = tmp_path / 'config.txt'
    cfg_file.write_text('model deeponet\n')
    log_file = tmp_path / 'out' / 'train.log'
    model_file = tmp_path / 'out' / 'model.pth'
    config = _cfg(tiny_static_2d_h5, train_ratio=train_ratio, modelpath=str(model_file),
                  log_file_dir=str(log_file), training_epochs=3,
                  val_interval=2, test_interval=2)
    single_worker(config, str(cfg_file))
    out = capsys.readouterr().out

    assert model_file.is_file()
    ckpt = torch.load(model_file, map_location='cpu', weights_only=False)
    assert ckpt['epoch'] == 2
    epoch_lines = [ln for ln in log_file.read_text().splitlines() if ln.startswith('Elapsed:')]
    assert len(epoch_lines) == 3
    if train_ratio == 1.0:
        assert all('Valid skipped' in ln for ln in epoch_lines)
        assert np.isnan(ckpt['valid_loss'])
        assert 'checkpoint = latest epoch' in out
        assert 'visualizing training samples' in out
    else:
        assert 'Valid skipped' not in epoch_lines[0]
        assert np.isfinite(ckpt['valid_loss'])
        assert 'Test loss' in out
