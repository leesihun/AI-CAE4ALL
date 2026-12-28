"""Leakage-safe grouped partitioning for repeated loads on one geometry."""
import h5py
import numpy as np


def split_ratios(config):
    """(train, val, test) fractions from the config's `train_ratio` (default 1.0).

    The rest is shared equally by val and test, so `train_ratio 0.8` is the
    80/10/10 split every run used before 2026-12-11 (the same ids for the same
    split_seed). At 1.0 the whole training file trains and val/test are empty:
    the held-out data is the separate `infer_dataset`.
    """
    r = float(config.get('train_ratio', 1.0))
    if not 0.0 < r <= 1.0:
        raise ValueError(f'train_ratio must be in (0, 1], got {r}')
    rest = round((1.0 - r) / 2.0, 12)   # 0.8 -> 0.1 exactly, as the old literals
    return r, rest, rest


def grouped_split_ids(h5_file, sample_ids, attribute, train_ratio, val_ratio, seed):
    groups = {}
    with h5py.File(h5_file, 'r') as f:
        for sid in sample_ids:
            meta = f[f'data/{sid}'].get('metadata')
            if meta is None or attribute not in meta.attrs:
                raise ValueError(f'Sample {sid} lacks metadata attribute {attribute!r} for grouped split')
            key = str(meta.attrs[attribute])
            groups.setdefault(key, []).append(sid)
    if train_ratio >= 1.0:
        return list(sample_ids), [], []
    keys = sorted(groups)
    if len(keys) < 3:
        raise ValueError('Grouped train/val/test split requires at least three distinct groups')
    np.random.default_rng(seed).shuffle(keys)
    n_train = min(max(int(len(keys) * train_ratio), 1), len(keys) - 2)
    n_val = min(max(int(len(keys) * val_ratio), 1), len(keys) - n_train - 1)
    partitions = (keys[:n_train], keys[n_train:n_train+n_val], keys[n_train+n_val:])
    return tuple([sid for key in part for sid in groups[key]] for part in partitions)
