"""train_ratio: the (r, (1-r)/2, (1-r)/2) split, its default and a no-val training run."""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import MLP_main  # noqa: E402
from mlp.config import Params, params_from_config, validate  # noqa: E402
from mlp.data import split_indices  # noqa: E402


def _legacy_split_indices(num_samples, seed):
    """The hard-coded 80/10/10 split used before train_ratio existed (verbatim)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(num_samples)
    if num_samples < 10:
        return order, order[:0], order[:0]
    n_val = max(1, int(round(0.1 * num_samples)))
    n_test = max(1, int(round(0.1 * num_samples)))
    n_train = num_samples - n_val - n_test
    return order[:n_train], order[n_train:n_train + n_val], order[n_train + n_val:]


@pytest.mark.parametrize("seed", [0, 7, 42])
def test_train_ratio_0_8_reproduces_legacy_split(seed):
    for n in range(1, 400):
        for new, old in zip(split_indices(n, seed, 0.8), _legacy_split_indices(n, seed)):
            np.testing.assert_array_equal(new, old)


@pytest.mark.parametrize("n", [1, 9, 10, 57, 200])
def test_train_ratio_1_puts_every_sample_in_train(n):
    train_idx, val_idx, test_idx = split_indices(n, 42, 1.0)
    assert len(val_idx) == 0 and len(test_idx) == 0
    np.testing.assert_array_equal(np.sort(train_idx), np.arange(n))
    # 1.0 is also the function default.
    np.testing.assert_array_equal(split_indices(n, 42)[0], train_idx)


@pytest.mark.parametrize("ratio", [0.01, 0.3, 0.5, 0.9, 0.99])
def test_split_below_1_is_complete_and_keeps_every_part(ratio):
    for n in (10, 11, 37, 200):
        parts = split_indices(n, 3, ratio)
        assert all(len(p) > 0 for p in parts)
        np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(n))


def test_config_default_and_range():
    assert params_from_config({}).train_ratio == 1.0
    assert params_from_config({"train_ratio": "0.8"}).train_ratio == 0.8
    for bad in (0.0, -0.5, 1.5):
        with pytest.raises(SystemExit, match="train_ratio"):
            validate(Params(input_var=2, output_var=1, train_ratio=bad))
        with pytest.raises(ValueError, match="train_ratio"):
            split_indices(20, 0, bad)


@pytest.mark.parametrize("train_ratio", [1.0, 0.8])
def test_training_smoke(tmp_path, capsys, train_ratio):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 3)).astype(np.float32)
    y = (x @ rng.normal(size=(3, 2))).astype(np.float32)
    data = tmp_path / "train.h5"
    with h5py.File(data, "w") as handle:
        handle.create_dataset("X", data=x)
        handle.create_dataset("Y", data=y)
    ckpt = tmp_path / "mlp.pth"
    config = tmp_path / "config.txt"
    config.write_text("\n".join([
        "model mlp", "mode train", "gpu_ids -1", f"modelpath {ckpt.as_posix()}",
        f"dataset_dir {data.as_posix()}", "input_var 3", "output_var 2",
        "hidden_layers 16", "training_epochs 6", "batch_size 16", "val_interval 2",
        "test_interval 3", f"train_ratio {train_ratio}",
    ]) + "\n", encoding="utf-8")
    assert MLP_main.main(["--config", str(config)]) == 0
    printed = capsys.readouterr().out
    assert ckpt.is_file()
    assert torch.load(ckpt, map_location="cpu", weights_only=True)["selected_model"] == "mlp"
    if train_ratio == 1.0:
        assert "train=60 val=0 test=0" in printed
        assert "No validation split (train_ratio 1.0)" in printed
        assert "| val " not in printed
    else:
        assert "train=48 val=6 test=6" in printed
        assert "No validation split" not in printed
