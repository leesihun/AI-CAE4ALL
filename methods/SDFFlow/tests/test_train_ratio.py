"""`train_ratio`: the (r, (1-r)/2, (1-r)/2) split, its 1.0 default, and the
no-validation paths it opens (evaluate's empty-split error, pipeline reuse,
and a tiny CPU VAE -> FM pipeline run with no val split).

Run from `methods/SDFFlow`:  python -m pytest -q tests/test_train_ratio.py
"""

import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip('torch')
h5py = pytest.importorskip('h5py')

os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from general_modules import sdf_dataset as S                          # noqa: E402
from general_modules.sdf_sampling import COND_NAMES, synthetic_sample  # noqa: E402

NUM_SHAPES = 12


# ---- the splits before train_ratio existed, verbatim --------------------------

def _legacy_plain(num_shapes, split_seed):
    perm = np.random.default_rng(split_seed).permutation(num_shapes)
    n_train = max(int(round(0.8 * num_shapes)), 1)
    n_val = max(int(round(0.1 * num_shapes)), 1)
    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train + n_val]
    test_idx = perm[n_train + n_val:]
    if len(test_idx) == 0:
        test_idx = val_idx
    return train_idx, val_idx, test_idx


def _legacy_by_parent(parent_keys, split_seed):
    num_shapes = len(parent_keys)
    groups = {}
    for idx, key in enumerate(parent_keys):
        groups.setdefault(key, []).append(idx)
    if len(groups) < 3:
        groups = {f'__shape_{idx:05d}': [idx] for idx in range(num_shapes)}
    parents = list(groups.keys())
    order = np.random.default_rng(split_seed).permutation(len(parents))
    n_train = max(int(round(0.8 * num_shapes)), 1)
    n_val = max(int(round(0.1 * num_shapes)), 1)
    buckets = {'train': [], 'val': [], 'test': []}
    counts = {'train': 0, 'val': 0, 'test': 0}
    parents_left = len(parents)
    for pos in order:
        members = groups[parents[pos]]
        parents_left -= 1
        if counts['train'] < n_train and parents_left >= 2:
            dest = 'train'
        elif counts['val'] < n_val and parents_left >= 1:
            dest = 'val'
        else:
            dest = 'test'
        buckets[dest].extend(members)
        counts[dest] += len(members)
    if not buckets['val']:
        buckets['val'] = list(buckets['test'])
    if not buckets['test']:
        buckets['test'] = list(buckets['val'])
    return tuple(np.asarray(buckets[k], dtype=np.int64) for k in ('train', 'val', 'test'))


def _parent_keys(rng, num_shapes):
    num_parents = int(rng.integers(1, max(2, num_shapes)))
    return [f'p{int(k)}' for k in rng.integers(0, num_parents, size=num_shapes)]


@pytest.mark.parametrize('seed', [0, 7, 42])
def test_train_ratio_0_8_reproduces_legacy_plain_split(seed):
    for n in range(1, 400):
        for new, old in zip(S._split_indices_plain(n, seed, 0.8), _legacy_plain(n, seed)):
            np.testing.assert_array_equal(new, old)


@pytest.mark.parametrize('seed', [0, 7, 42])
def test_train_ratio_0_8_reproduces_legacy_parent_split(seed, capsys):
    rng = np.random.default_rng(seed)
    for n in list(range(3, 60)) + [263, 1000]:
        keys = _parent_keys(rng, n)
        new = S._split_indices_by_parent(keys, seed, 0.8)[:3]
        for a, b in zip(new, _legacy_by_parent(keys, seed)):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('n', [1, 2, 3, 12, 263])
def test_train_ratio_1_puts_every_shape_in_train(n):
    train_idx, val_idx, test_idx = S._split_indices_plain(n, 42, 1.0)
    assert len(val_idx) == 0 and len(test_idx) == 0
    np.testing.assert_array_equal(np.sort(train_idx), np.arange(n))
    keys = _parent_keys(np.random.default_rng(n), n)
    train_idx, val_idx, test_idx, per_split, num_parents = S._split_indices_by_parent(keys, 42, 1.0)
    assert len(val_idx) == 0 and len(test_idx) == 0
    np.testing.assert_array_equal(np.sort(train_idx), np.arange(n))
    assert per_split == (num_parents, 0, 0)


@pytest.mark.parametrize('ratio', [0.0, -0.2, 1.01])
def test_train_ratio_out_of_range_fails(ratio):
    with pytest.raises(ValueError, match='train_ratio'):
        S.resolve_train_ratio({'train_ratio': ratio})


# ---- dataset / evaluate / pipeline -----------------------------------------------

@pytest.fixture(scope='module')
def h5_path(tmp_path_factory):
    path = str(tmp_path_factory.mktemp('train_ratio') / 'synthetic.h5')
    rng = np.random.default_rng(0)
    with h5py.File(path, 'w') as h5:
        shapes = h5.create_group('shapes')
        for i in range(NUM_SHAPES):
            sample, cond = synthetic_sample(rng, 512, 512, 256, mc_resolution=32)
            grp = shapes.create_group(f'{i:05d}')
            for key, arr in sample.items():
                grp.create_dataset(key, data=arr)
            grp.create_dataset('cond', data=cond)
            grp.attrs['source'] = f'synthetic_{i}'
        h5.attrs['num_shapes'] = NUM_SHAPES
        h5.attrs['cond_names'] = COND_NAMES
    return path


def _sizes(splits):
    sizes = tuple(len(ds) for ds in splits)
    for ds in splits:
        ds.close()
    return sizes


def test_build_dataset_splits_default_and_write_back(h5_path):
    config = {'dataset_dir': h5_path, 'num_encoder_points': 128, 'num_query_points': 128}
    assert _sizes(S.build_dataset_splits(config, 42)) == (NUM_SHAPES, 0, 0)
    assert config['train_ratio'] == 1.0     # recorded for the checkpoint
    config = {'dataset_dir': h5_path, 'num_encoder_points': 128, 'num_query_points': 128,
              'train_ratio': 0.8}
    splits = S.build_dataset_splits(config, 42)
    legacy = _legacy_plain(NUM_SHAPES, 42)
    for ds, idx in zip(splits, legacy):
        assert ds.indices == idx.tolist()
    _sizes(splits)


def test_evaluate_names_train_ratio_on_an_empty_split(h5_path):
    from inference_profiles.evaluate import _split_for_eval

    ckpt_config = {'num_encoder_points': 128, 'num_query_points': 128, 'train_ratio': 1.0}
    with pytest.raises(ValueError, match='train_ratio 1.0'):
        _split_for_eval({}, ckpt_config, h5_path, 'val')
    datasets, ds_config, _ = _split_for_eval({}, ckpt_config, h5_path, 'train')
    assert len(datasets['train']) == NUM_SHAPES and ds_config['train_ratio'] == 1.0
    # A checkpoint config without the key predates it: the 80/10/10 split.
    legacy_config = {'num_encoder_points': 128, 'num_query_points': 128}
    datasets, ds_config, _ = _split_for_eval({}, legacy_config, h5_path, 'test')
    assert ds_config['train_ratio'] == 0.8
    assert datasets['test'].indices == _legacy_plain(NUM_SHAPES, 42)[2].tolist()


def test_pipeline_reuse_compares_effective_train_ratio(tmp_path):
    from training_profiles.train_pipeline import checkpoint_status

    path = str(tmp_path / 'vae.pth')
    torch.save({'stage': 'vae', 'epoch': 4, 'config': {'training_epochs': 5}}, path)
    ok, reason = checkpoint_status(path, 'vae', {'training_epochs': 5})
    assert not ok and 'train_ratio' in reason            # legacy 0.8 vs default 1.0
    assert checkpoint_status(path, 'vae', {'training_epochs': 5, 'train_ratio': 0.8})[0]
    torch.save({'stage': 'vae', 'epoch': 4,
                'config': {'training_epochs': 5, 'train_ratio': 1.0}}, path)
    assert checkpoint_status(path, 'vae', {'training_epochs': 5})[0]


def test_pipeline_trains_without_a_val_split(h5_path, tmp_path, capsys, monkeypatch):
    from training_profiles import train_fm, train_vae
    from training_profiles.train_pipeline import train_pipeline

    for module in (train_vae, train_fm):   # CPU even on a CUDA machine
        monkeypatch.setattr(module, 'resolve_device', lambda _config: torch.device('cpu'))

    out = tmp_path / 'out'
    config = {
        'model': 'sdfflow', 'mode': 'train', 'gpu_ids': 0, 'parallel_mode': 'single',
        'seed': 0, 'split_seed': 42, 'dataset_dir': h5_path,
        'num_encoder_points': 128, 'num_query_points': 128,
        'latent_tokens': 1, 'latent_dim': 8, 'decoder_type': 'mlp', 'decoder_hidden': 32,
        'decoder_layers': 2, 'encoder_dim': 32, 'encoder_heads': 2, 'encoder_blocks': 1,
        'fourier_bands': 2, 'kl_weight': 0.0001,
        'use_conditions': True, 'condition_names': ['volume', 'area'],
        'fm_hidden': 32, 'fm_blocks': 1, 'fm_cond_hidden': 16, 'encode_batch_size': 4,
        'ode_steps': 2,
        'vae_training_epochs': 3, 'vae_batch_size': 4, 'vae_warmup_epochs': 1,
        'vae_val_interval': 1, 'vae_test_interval': 100, 'vae_mc_resolution_test': 16,
        'fm_training_epochs': 3, 'fm_batch_size': 4, 'fm_warmup_epochs': 1,
        'fm_val_interval': 1, 'fm_test_interval': 100, 'fm_mc_resolution_test': 16,
        'num_test_shapes': 1, 'display_testset': False, 'skip_completed_stages': False,
        'output_dir': str(out / 'samples'), 'vae_modelpath': str(out / 'vae.pth'),
        'fm_modelpath': str(out / 'fm.pth'), 'vae_best_modelpath': str(out / 'vae_best.pth'),
        'fm_best_modelpath': str(out / 'fm_best.pth'),
    }
    train_pipeline(config, 'smoke.txt')
    printed = capsys.readouterr().out
    assert 'No validation split (train_ratio 1.0)' in printed
    assert '[best] TrainFM' in printed
    for name in ('vae.pth', 'fm.pth', 'fm_best.pth'):
        assert (out / name).is_file(), name
    vae = torch.load(out / 'vae.pth', map_location='cpu', weights_only=False)
    fm = torch.load(out / 'fm.pth', map_location='cpu', weights_only=False)
    assert vae['epoch'] == 2 and fm['epoch'] == 2
    assert vae['config']['train_ratio'] == 1.0 and fm['config']['train_ratio'] == 1.0
