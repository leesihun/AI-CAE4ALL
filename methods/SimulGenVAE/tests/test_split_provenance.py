import numpy as np
import pytest
from general_modules import fom_dataset as F


def _legacy_split_indices(num_samples, split_seed):
    """The hard-coded 80/10/10 split used before train_ratio existed (verbatim)."""
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(num_samples)
    n_train = min(max(int(0.8 * num_samples), 1), num_samples - 2)
    n_val = min(max(int(0.1 * num_samples), 1), num_samples - n_train - 1)
    return perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]


def test_holdout_extremes_do_not_fit_scaler(monkeypatch):
    data = np.arange(10, dtype=np.float32).reshape(10, 1, 1)
    train_idx, val_idx, test_idx = F._split_indices(10, 42, 0.8)
    data[val_idx] = 1000
    data[test_idx] = -1000
    monkeypatch.setattr(F, 'load_fom_from_hdf5', lambda _: (data, list(range(10))))
    cfg = {'train_ratio': 0.8}
    train, val, test = F.build_dataset_splits(cfg, 42)
    np.testing.assert_array_equal(train.normalization['field_max'], data[train_idx].max(axis=(0, 1)))
    assert set(train.indices).isdisjoint(val.indices)
    assert set(train.indices).isdisjoint(test.indices)
    assert set(val.indices).isdisjoint(test.indices)
    assert val.data[val.indices].max() > 0.7
    lc_train, lc_val, lc_test = F.build_dataset_splits(
        cfg, 42, normalization=train.normalization, split_manifest=train.split_manifest)
    assert lc_train.indices == train.indices and lc_val.indices == val.indices
    assert lc_test.indices == test.indices
    np.testing.assert_array_equal(lc_train.data, train.data)
    with pytest.raises(ValueError, match='split_seed'):
        F.build_dataset_splits(cfg, 7, split_manifest=train.split_manifest)
    with pytest.raises(ValueError, match='train_ratio'):
        F.build_dataset_splits({'train_ratio': 1.0}, 42, split_manifest=train.split_manifest)


@pytest.mark.parametrize('n', [3, 4, 6, 10, 11])
def test_small_splits_are_disjoint_and_complete(n):
    parts = F._split_indices(n, 42, 0.8)
    assert all(len(p) > 0 for p in parts)
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(n))


@pytest.mark.parametrize('n', [0, 1, 2])
def test_insufficient_samples_fail_clearly(n):
    with pytest.raises(ValueError, match='three samples'):
        F._split_indices(n, 42, 0.8)


@pytest.mark.parametrize('seed', [0, 7, 42])
def test_train_ratio_0_8_reproduces_legacy_split(seed):
    for n in range(3, 400):
        new = F._split_indices(n, seed, 0.8)
        old = _legacy_split_indices(n, seed)
        for a, b in zip(new, old):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('n', [1, 2, 3, 10, 57])
def test_train_ratio_1_puts_every_sample_in_train(n):
    train_idx, val_idx, test_idx = F._split_indices(n, 42, 1.0)
    assert len(val_idx) == 0 and len(test_idx) == 0
    np.testing.assert_array_equal(np.sort(train_idx), np.arange(n))


@pytest.mark.parametrize('ratio', [0.0, -0.1, 1.5])
def test_train_ratio_out_of_range_fails(ratio):
    with pytest.raises(ValueError, match='train_ratio'):
        F._split_indices(10, 42, ratio)
    with pytest.raises(ValueError, match='train_ratio'):
        F.resolve_train_ratio({'train_ratio': ratio})


def test_default_train_ratio_is_1_and_manifest_round_trips(monkeypatch):
    data = np.arange(10, dtype=np.float32).reshape(10, 1, 1)
    monkeypatch.setattr(F, 'load_fom_from_hdf5', lambda _: (data, list(range(10))))
    train, val, test = F.build_dataset_splits({}, 42)
    assert sorted(train.indices) == list(range(10))
    assert len(val) == 0 and len(test) == 0
    assert train.split_manifest['train_ratio'] == 1.0
    # The LC stage re-reads the frozen VAE manifest, empty val/test included.
    lc_train, lc_val, lc_test = F.build_dataset_splits(
        {}, 42, normalization=train.normalization, split_manifest=train.split_manifest)
    assert lc_train.indices == train.indices and len(lc_val) == 0 and len(lc_test) == 0


def test_legacy_manifest_is_read_as_train_ratio_0_8(tmp_path):
    import torch

    from training_profiles.train_pipeline import checkpoint_status

    legacy = {'sample_ids': list(range(10)), 'seed': 42, 'train': list(range(8)),
              'val': [8], 'test': [9]}
    path = str(tmp_path / 'vae.pth')
    torch.save({'stage': 'vae', 'epoch': 4, 'config': {'training_epochs': 5},
                'split_manifest': legacy}, path)
    ok, reason = checkpoint_status(path, 'vae', {'training_epochs': 5})
    assert not ok and 'train_ratio' in reason
    ok, _ = checkpoint_status(path, 'vae', {'training_epochs': 5, 'train_ratio': 0.8})
    assert ok
