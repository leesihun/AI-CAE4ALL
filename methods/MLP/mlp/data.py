"""Tabular dataset IO and feature normalization for the MLP surrogate.

The canonical dataset is a tabular HDF5 with two float datasets:
    X  [num_samples, N_in]   input parameters
    Y  [num_samples, M_out]  output quantities of interest
Optional string datasets ``input_names`` / ``output_names`` label the columns.
There are no meshes, edges, or timesteps here (see dataset/DATASET_FORMAT.md).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def load_xy(path: str, *, require_y: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
    """Read X (and optionally Y) from a tabular HDF5 as float32 arrays."""
    import h5py

    with h5py.File(path, "r") as handle:
        if "X" not in handle:
            raise SystemExit(f"{path}: missing root dataset 'X' (tabular X/Y contract).")
        x = np.asarray(handle["X"][...], dtype=np.float32)
        if x.ndim != 2:
            raise SystemExit(f"{path}: X must be rank 2 [S,N]; got shape {x.shape}.")
        y = None
        if "Y" in handle:
            y = np.asarray(handle["Y"][...], dtype=np.float32)
            if y.ndim != 2 or y.shape[0] != x.shape[0]:
                raise SystemExit(f"{path}: Y must be rank 2 [S,M] sharing X's sample axis; got {y.shape}.")
        elif require_y:
            raise SystemExit(f"{path}: missing root dataset 'Y' (required for training).")
    return x, y


def load_output_names(path: str) -> list[str] | None:
    """Read the optional ``output_names`` string dataset, for plot labels."""
    import h5py

    with h5py.File(path, "r") as handle:
        if "output_names" not in handle:
            return None
        raw = handle["output_names"][...]
    names = []
    for item in np.asarray(raw).ravel().tolist():
        names.append(item.decode("utf-8", "replace") if isinstance(item, bytes) else str(item))
    return names or None


@dataclass
class Normalizer:
    """Per-column standardization. mode: standard | minmax | none."""

    mode: str
    a: np.ndarray  # standard: mean;   minmax: min;   none: zeros
    b: np.ndarray  # standard: std;    minmax: range; none: ones

    @classmethod
    def fit(cls, array: np.ndarray, mode: str) -> "Normalizer":
        mode = mode.lower()
        cols = array.shape[1]
        if mode == "standard":
            a = array.mean(axis=0)
            b = array.std(axis=0)
        elif mode == "minmax":
            a = array.min(axis=0)
            b = array.max(axis=0) - a
        elif mode == "none":
            a = np.zeros(cols, dtype=np.float64)
            b = np.ones(cols, dtype=np.float64)
        else:
            raise SystemExit(f"Unknown normalization mode {mode!r}.")
        b = np.where(np.abs(b) < 1e-8, 1.0, b)  # guard constant columns
        return cls(mode=mode, a=a.astype(np.float64), b=b.astype(np.float64))

    def transform(self, array: np.ndarray) -> np.ndarray:
        return ((array - self.a) / self.b).astype(np.float32)

    def inverse(self, array: np.ndarray) -> np.ndarray:
        return (array * self.b + self.a).astype(np.float32)

    def to_dict(self) -> dict:
        # Plain lists keep the checkpoint loadable with torch weights_only=True.
        return {"mode": self.mode, "a": self.a.tolist(), "b": self.b.tolist()}

    @classmethod
    def from_dict(cls, data: dict) -> "Normalizer":
        return cls(mode=data["mode"], a=np.asarray(data["a"], dtype=np.float64), b=np.asarray(data["b"], dtype=np.float64))


def split_indices(num_samples: int, seed: int,
                  train_ratio: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic (r, (1-r)/2, (1-r)/2) train/val/test split, r = ``train_ratio``.

    ``train_ratio`` 1.0 (the default) puts every sample in train; val and test
    are empty. Below 1.0, val and test get ``round((1-r)/2 * S)`` samples each
    (at least one, never leaving train empty), and fewer than 10 samples still
    fall back to all-train. ``train_ratio`` 0.8 reproduces the former
    hard-coded 80/10/10 split index for index.
    """
    train_ratio = float(train_ratio)
    if not 0.0 < train_ratio <= 1.0:
        raise ValueError(f"train_ratio must be in (0, 1]; got {train_ratio}.")
    rng = np.random.default_rng(seed)
    order = rng.permutation(num_samples)
    if train_ratio >= 1.0 or num_samples < 10:
        return order, order[:0], order[:0]
    # Rounded so (1 - 0.8) / 2 is 0.1 exactly, as the legacy split used it.
    held_frac = round((1.0 - train_ratio) / 2.0, 12)
    n_val = max(1, int(round(held_frac * num_samples)))
    n_test = max(1, int(round(held_frac * num_samples)))
    n_val = min(n_val, (num_samples - 1) // 2)
    n_test = min(n_test, num_samples - 1 - n_val)
    n_train = num_samples - n_val - n_test
    return order[:n_train], order[n_train:n_train + n_val], order[n_train + n_val:]
