"""Synthetic mesh HDF5 files in the suite's contract (docs/reference/DATASET_FORMAT.md) and small configs."""
import h5py
import numpy as np


def write_mesh_h5(path, num_samples=6, num_nodes=40, state=2, cond=0, timesteps=1, node_types=False,
                  seed=0, groups=None):
    """nodal_data [3 + state + cond (+1 node type), T, N]: coordinates, state (smooth in space, growing in time),
    per-sample constant conditions, and a trailing node-type row (0 = volume, 1 = surface: every 5th node).
    Node counts differ between samples (num_nodes + sid), so batches mix mesh sizes."""
    rng = np.random.default_rng(seed)
    rows = 3 + state + cond + int(node_types)
    with h5py.File(path, 'w') as f:
        f.attrs['num_samples'] = num_samples
        f.attrs['num_features'] = rows
        f.attrs['num_timesteps'] = timesteps
        for sid in range(1, num_samples + 1):
            n = num_nodes + sid
            pos = rng.uniform(-1.0, 1.0, size=(n, 3)).astype(np.float32)
            pos[:, 2] *= 0.2
            c = rng.normal(5.0, 2.0, size=cond).astype(np.float32)
            nodal = np.zeros((rows, timesteps, n), np.float32)
            nodal[0:3] = pos.T[:, None, :]
            amp = 1.0 + (c[0] if cond else sid) * 0.1
            for ch in range(state):
                base = amp * np.sin((ch + 1) * pos[:, 0]) * np.cos(pos[:, 1] + 0.3 * ch)
                for t in range(timesteps):
                    nodal[3 + ch, t] = base * (1.0 + 0.25 * t)
            for ch in range(cond):
                nodal[3 + state + ch] = c[ch]
            if node_types:
                nodal[-1] = (np.arange(n) % 5 == 0).astype(np.float32)
            src = np.arange(n - 1)
            mesh_edge = np.concatenate([np.stack([src, src + 1]), np.stack([src[:-1], src[:-1] + 2])], 1)
            g = f.create_group(f'data/{sid}')
            g.create_dataset('nodal_data', data=nodal)
            g.create_dataset('mesh_edge', data=mesh_edge.astype(np.int64))
            if groups is not None:
                g.create_group('metadata').attrs['geom'] = str(groups(sid))
    return str(path)


def base_config(dataset, out_dir, **overrides):
    """A complete training config dict for a fixture file (CPU, a few epochs)."""
    cfg = {
        'model': 'ab_upt', 'mode': 'train', 'gpu_ids': -1, 'split_seed': 42,
        'dataset_dir': str(dataset), 'infer_dataset': str(dataset),
        'modelpath': f'{out_dir}/model.pth', 'log_file_dir': f'{out_dir}/train.log',
        'inference_output_dir': f'{out_dir}/infer',
        'input_var': 2, 'output_var': 2, 'cond_var': 0, 'positional_features': 0, 'use_node_types': False,
        'time_integration': 'ar_ot', 'training_epochs': 3, 'batch_size': 2, 'learningr': 1e-3,
        'weight_decay': 0.0, 'warmup_epochs': 1, 'num_workers': 0, 'grad_accum_steps': 1,
        'use_amp': False, 'use_checkpointing': False, 'use_ema': False, 'use_parallel_stats': False,
        'val_interval': 1, 'test_interval': 10, 'test_batch_idx': [0], 'plot_feature_idx': 0,
        'display_trainset': False, 'display_testset': False, 'write_test_predictions': False,
        'max_grad_norm': 1.0, 'std_noise': 0.0,
        'latent_dim': 24, 'num_layers': 2, 'num_heads': 2, 'mlp_ratio': 2,
        'anchor_nodes': 16, 'query_nodes': 8, 'anchor_infer_nodes': 16, 'infer_chunk_size': 7,
        'geometry_supernodes': 8, 'geometry_neighbors': 4,
    }
    cfg.update(overrides)
    return cfg
