"""Preprocessing (design note 3): standardize every channel, and give its mean and scale as inputs too.

  non-coordinate channel k:  mu_k = mean over I_k, sigma_k = population std over I_k,
                             s_k = max(sigma_k, 1e-6 |mu_k|, 1e-12)
  coordinate channels:       mu per axis, ONE shared scale s = max(sqrt(sigma_x^2 + sigma_y^2 + sigma_z^2), 1e-12)
  v_ik = asinh((y_ik - mu_k) / s_k)  (0 where B = 0)
  mean input vbar_k = asinh(mu_k / s_k),   scale input ell_k = log10 s_k
  inverse:  y_ik = 10^ell_k (sinh v_ik + sinh vbar_k)

Statistics are computed in float64 over the nodes with B = 1 of the FULL table (before any node subsampling).
"""
from dataclasses import dataclass

import numpy as np
import torch

from general_modules.names import COORDINATE_INDEX


@dataclass
class Normalized:
    """A preprocessed table: names (K,), v (N, K), B (N, K) bool, vbar (K,), ell (K,); mu, s, y kept for evaluation."""
    names: np.ndarray
    v: np.ndarray
    B: np.ndarray
    vbar: np.ndarray
    ell: np.ndarray
    mu: np.ndarray
    s: np.ndarray
    y: np.ndarray

    @property
    def K(self):
        return len(self.names)

    @property
    def N(self):
        return self.v.shape[0]

    def select(self, nodes):
        """Only the nodes `nodes` (statistics unchanged); channels left without any value are dropped."""
        B = self.B[nodes]
        keep = B.any(0)
        return Normalized(self.names[keep], self.v[nodes][:, keep], B[:, keep], self.vbar[keep], self.ell[keep],
                          self.mu[keep], self.s[keep], self.y[nodes][:, keep])

    def channels(self, keep):
        """Only the channels where keep (K,) bool is True; every value and statistic of the others unchanged."""
        return Normalized(self.names[keep], self.v[:, keep], self.B[:, keep], self.vbar[keep], self.ell[keep],
                          self.mu[keep], self.s[keep], self.y[:, keep])


def statistics(y, B, names):
    """mu (K,), s (K,) in float64. y (N, K), B (N, K) bool, names (K,) closed-name indices."""
    y, B = np.asarray(y, np.float64), np.asarray(B, bool)
    K = y.shape[1]
    mu, s = np.zeros(K), np.zeros(K)
    coord = np.isin(names, COORDINATE_INDEX)
    var_coord = 0.0
    for k in range(K):
        vals = y[B[:, k], k]
        if len(vals) == 0:
            raise ValueError(f"channel {k} has no value")
        mu[k] = vals.mean()
        sigma2 = ((vals - mu[k]) ** 2).mean()
        if coord[k]:
            var_coord += sigma2
        else:
            s[k] = max(np.sqrt(sigma2), 1e-6 * abs(mu[k]), 1e-12)
    s[coord] = max(np.sqrt(var_coord), 1e-12)
    return mu, s


def normalize(table, nodes=None, stats=None):
    """Table (names, y, B) -> Normalized, all float64. nodes: keep only these nodes; the statistics still come from all
    nodes, so the result equals normalize(table).select(nodes), without transforming the nodes that are dropped.
    stats: (mu, s) aligned with table.names, computed earlier from the full table."""
    names, y, B = table.names, np.asarray(table.y, np.float64), np.asarray(table.B, bool)
    mu, s = statistics(y, B, names) if stats is None else (np.asarray(stats[0]), np.asarray(stats[1]))
    if nodes is not None:
        y, B = y[nodes], B[nodes]
        keep = B.any(0)
        names, y, B, mu, s = names[keep], y[:, keep], B[:, keep], mu[keep], s[keep]
    v = np.where(B, np.arcsinh((y - mu) / s), 0.0)
    return Normalized(names, v, B, np.arcsinh(mu / s), np.log10(s), mu, s, np.where(B, y, 0.0))


def denormalize(v, vbar, ell):
    """y = 10^ell (sinh v + sinh vbar); numpy arrays or torch tensors, vbar and ell broadcast over the nodes."""
    if isinstance(v, torch.Tensor):
        return torch.pow(10.0, ell) * (torch.sinh(v) + torch.sinh(vbar))
    return 10.0 ** np.asarray(ell) * (np.sinh(v) + np.sinh(vbar))
