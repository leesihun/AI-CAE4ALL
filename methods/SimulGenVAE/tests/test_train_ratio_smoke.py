"""Tiny VAE -> LC pipeline smoke at train_ratio 1.0 (no validation split) and 0.8."""

import numpy as np
import pytest
import torch


@pytest.mark.parametrize('train_ratio', [1.0, 0.8])
def test_pipeline_trains_and_checkpoints(tmp_path, write_mesh_h5, capsys, train_ratio):
    from training_profiles.train_pipeline import train_pipeline

    path = write_mesh_h5(num_samples=6, T=16, N=8)
    csv = tmp_path / 'conditions.csv'
    np.savetxt(csv, np.random.default_rng(0).standard_normal((6, 3)), delimiter=',')
    out = tmp_path / 'out'
    config = {
        'model': 'simulgenvae', 'mode': 'train', 'gpu_ids': -1, 'parallel_mode': 'single',
        'split_seed': 42, 'dataset_dir': path, 'num_var': 1, 'field_start_row': 3,
        'latent_dim': 2, 'latent_dim_end': 4, 'num_filter_enc': [8, 8, 8],
        'network_size': 'small', 'loss_type': 1, 'lc_data_type': 'csv',
        'param_dir': str(csv), 'lc_filter': [8, 8], 'lc_dropout': 0.0,
        'vae_training_epochs': 3, 'vae_batch_size': 2, 'vae_warmup_epochs': 1,
        'lc_training_epochs': 3, 'lc_batch_size': 2, 'lc_warmup_epochs': 1,
        'val_interval': 1, 'test_interval': 2, 'display_testset': True,
        'vae_modelpath': str(out / 'vae.pth'), 'lc_modelpath': str(out / 'lc.pth'),
        'train_ratio': train_ratio,
    }
    train_pipeline(config, 'smoke.txt')

    printed = capsys.readouterr().out
    assert ('No validation split (train_ratio 1.0)' in printed) == (train_ratio == 1.0)
    vae = torch.load(out / 'vae.pth', map_location='cpu', weights_only=False)
    lc = torch.load(out / 'lc.pth', map_location='cpu', weights_only=False)
    assert vae['epoch'] == 2 and lc['epoch'] == 2
    manifest = vae['split_manifest']
    assert manifest['train_ratio'] == train_ratio
    if train_ratio == 1.0:
        assert sorted(manifest['train']) == list(range(6))
        assert manifest['val'] == [] and manifest['test'] == []
    else:
        assert (len(manifest['train']), len(manifest['val']), len(manifest['test'])) == (4, 1, 1)
