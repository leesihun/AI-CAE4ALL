"""Design vector -> SDFFlow latent -> SDF grid -> marching-cubes surface mesh.

The design vector parameterizes the flow-matching *noise* (t=0 state of the ODE)
through a low-dimensional chart, plus optional shape-descriptor conditions. Every
point of the design space maps to a noise the FM prior could have drawn, and so
to an on-manifold DeepJEB-like bracket, which is what makes a black-box
optimizer usable here. `NoiseChart` below holds the two charts and why the
first one was replaced.
"""

import os
import sys

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from general_modules.mesh_extraction import (  # noqa: E402
    decode_sdf_grid, decode_sdf_grid_banded, sdf_grid_to_mesh,
)
from model.sdf_vae import SDFVAE  # noqa: E402
from model.velocity_net import VelocityNet  # noqa: E402
from training_profiles.setup import load_checkpoint  # noqa: E402


def _model_state(ckpt):
    """Prefer EMA weights; strip the AveragedModel 'module.' prefix."""
    state = ckpt.get('ema_state') or ckpt['model_state']
    if ckpt.get('ema_state') is not None:
        state = {k.replace('module.', '', 1): v for k, v in state.items() if k != 'n_averaged'}
    return state


NOISE_PARAMS = ('gnomonic_v2', 'subspace_v1', 'full_v1')
NOISE_PARAM_DEFAULT = 'gnomonic_v2'
# 'full_v1': no chart. Design i of pool `pool_seed` is the fresh i.i.d. draw
# N(0, I_D) from np.random.default_rng([pool_seed, i]); the design vector's
# latent part is the single coordinate i. A screen only (CMA-ES on an index is
# meaningless), and the pool is the generator's own sample distribution.
NOISE_FULL = 'full_v1'
# Highest design index a full-noise pool may use (int32 range, exact in float64).
FULL_INDEX_MAX = 2 ** 31 - 1


def full_noise(latent_flat_dim, pool_seed, index):
    """Fresh N(0, I_D) start noise of design `index` in pool `pool_seed` (float32 numpy)."""
    rng = np.random.default_rng([int(pool_seed), int(index)])
    return rng.standard_normal(int(latent_flat_dim)).astype(np.float32)


class NoiseChart:
    """K design coordinates -> one D-dimensional FM start noise.

    ``subspace_v1`` (the original) replaced the in-subspace component of a base
    draw ``z0`` with the design vector: ``z = z0_perp + x @ Q`` for an
    orthonormal ``Q`` [K, D], with ``x`` clipped to a ball of radius
    ``shell_scale * sqrt(K)``. That only reads as a search over the Gaussian
    shell when K is a sizeable fraction of D. At D = 512 x 32 = 16384 (the
    DeepJEB latent) ``|z0_perp| ~= sqrt(D) = 128`` while the design part is
    capped at ``1.25 * sqrt(12) = 4.33``: the search moved about 3% of the norm
    (0.1% of the variance), so almost every design decoded to nearly the same
    shape and the conditions did the real work.

    ``gnomonic_v2`` spans the design directions with the base draw itself:
    ``z(x) = (eps_0 + sum_k x_k eps_k) / sqrt(1 + |x|^2)`` with every ``eps``
    i.i.d. N(0, I_D). The coefficient vector ``(1, x) / sqrt(1 + |x|^2)`` has
    unit norm, so ``z(x)`` is exactly N(0, I_D) for every ``x`` -- nothing is
    clipped, the norm stays ~sqrt(D) at any D, and ``|x|`` measures how far the
    design has turned away from ``eps_0`` (``|x| = 1`` is 45 degrees; the map is
    the gnomonic chart of the hemisphere around it). ``x = 0`` is the same noise
    ``eps_0`` that v1 started from.

    ``eps_0`` is the draw v1 called ``z0`` (``torch.Generator('cpu')`` seeded
    with ``base_seed``); the ``eps_k`` come from ``subspace_seed``. The kind is
    recorded in ``summary['design_space']['noise_param']``; a summary without it
    was written by v1.

    ``full_v1`` is no chart at all: the one design coordinate is an index ``i``
    and the noise is ``full_noise(D, pool_seed, i)``, a fresh draw over the
    whole latent. Every design of a pool is then an independent sample of the
    generator, where both charts above share ``eps_0`` and a K-dimensional
    span (two pools of the same chart overlap in that span).
    """

    def __init__(self, latent_flat_dim, subspace_dim, subspace_seed=0, base_seed=0,
                 shell_scale=1.25, kind=NOISE_PARAM_DEFAULT, device='cpu', pool_seed=0):
        if kind not in NOISE_PARAMS:
            raise ValueError(f'noise_param must be one of {NOISE_PARAMS}, got {kind!r}')
        self.kind = kind
        self.latent_flat_dim = int(latent_flat_dim)
        self.subspace_dim = 1 if kind == NOISE_FULL else int(subspace_dim)
        self.shell_scale = float(shell_scale)
        self.device = torch.device(device)
        self.pool_seed = int(pool_seed)
        if kind == NOISE_FULL:
            return

        rng = np.random.default_rng(subspace_seed)
        g = torch.Generator(device='cpu').manual_seed(int(base_seed))
        z0 = torch.randn(self.latent_flat_dim, generator=g).to(self.device)
        if kind == 'subspace_v1':
            basis, _ = np.linalg.qr(rng.standard_normal((self.latent_flat_dim,
                                                         self.subspace_dim)))
            self.basis = torch.tensor(basis.T.copy(), dtype=torch.float32, device=self.device)
            # Base noise draw; the search replaces only its in-subspace component.
            self.z0_perp = z0 - (z0 @ self.basis.T) @ self.basis
        else:
            self.eps0 = z0
            self.directions = torch.tensor(
                rng.standard_normal((self.subspace_dim, self.latent_flat_dim)),
                dtype=torch.float32, device=self.device)

    def __call__(self, x_latent):
        """[K] design coordinates -> [1, D] ODE start state."""
        if self.kind == NOISE_FULL:
            index = float(np.asarray(x_latent, dtype=np.float64).ravel()[0])
            if index != round(index) or not 0 <= index <= FULL_INDEX_MAX:
                raise ValueError(f'full_v1 design index must be an integer in '
                                 f'[0, {FULL_INDEX_MAX}], got {index!r}')
            eps = full_noise(self.latent_flat_dim, self.pool_seed, int(index))
            return torch.from_numpy(eps).to(self.device).unsqueeze(0)
        v = torch.tensor(np.asarray(x_latent, dtype=np.float32), device=self.device)
        if self.kind == 'subspace_v1':
            radius = float(np.sqrt(self.subspace_dim)) * self.shell_scale
            norm = torch.linalg.norm(v)
            if norm > radius:
                v = v * (radius / norm)
            return (self.z0_perp + v @ self.basis).unsqueeze(0)
        z = (self.eps0 + v @ self.directions) / torch.sqrt(1.0 + v @ v)
        return z.unsqueeze(0)


class SDFFlowGenerator:
    """Wraps a trained VAE + FM pair as a differentiable-free shape parameterization."""

    def __init__(self, vae_path, fm_path, device='cuda', subspace_dim=12,
                 subspace_seed=0, base_seed=0, ode_steps=50, mc_resolution=128,
                 cond_dims=('volume', 'area'), shell_scale=1.25, latent_range=None,
                 cond_range=1.5, noise_param=NOISE_PARAM_DEFAULT, pool_seed=0,
                 decode_stride=0, decode_band=1.5):
        self.device = torch.device(device if torch.cuda.is_available() or device == 'cpu'
                                   else 'cpu')
        self.fm_ckpt = load_checkpoint(fm_path, self.device)
        vae_path = vae_path or self.fm_ckpt['vae_modelpath']
        vae_ckpt = load_checkpoint(vae_path, self.device)
        self.vae = SDFVAE(vae_ckpt['config']).to(self.device)
        self.vae.load_state_dict(_model_state(vae_ckpt))
        self.vae.eval()

        self.latent_flat_dim = int(self.fm_ckpt['latent_flat_dim'])
        self.cond_dim = int(self.fm_ckpt['cond_dim'])
        self.cond_names = list(self.fm_ckpt['cond_names'])
        self.fm = VelocityNet(self.fm_ckpt['config'], self.latent_flat_dim,
                              cond_dim=self.cond_dim).to(self.device)
        self.fm.load_state_dict(_model_state(self.fm_ckpt))
        self.fm.eval()

        self.ode_steps = int(ode_steps)
        self.mc_resolution = int(mc_resolution)
        self.shell_scale = float(shell_scale)
        # Banded decoding (`decode_sdf_grid_banded`): 0/1 = dense grid.
        self.decode_stride = int(decode_stride or 0)
        self.decode_band = float(decode_band)
        self.noise = NoiseChart(self.latent_flat_dim, subspace_dim,
                                subspace_seed=subspace_seed, base_seed=base_seed,
                                shell_scale=self.shell_scale, kind=noise_param,
                                device=self.device, pool_seed=pool_seed)
        self.noise_param = self.noise.kind
        self.pool_seed = self.noise.pool_seed
        # full_v1 has one latent coordinate (the design index).
        self.subspace_dim = self.noise.subspace_dim

        # Condition axes actually searched over (normalized units, i.e. train-split sigmas).
        self.cond_dims = [c for c in cond_dims if c in self.cond_names]
        self.cond_index = [self.cond_names.index(c) for c in self.cond_dims]
        self.n_design = self.subspace_dim + len(self.cond_dims)
        # Per-coordinate bound, shell_scale by default. Under subspace_v1 that
        # puts the box *corner* on the clipping shell (corner norm
        # latent_range * sqrt(d) = shell radius shell_scale * sqrt(d)); under
        # gnomonic_v2 nothing is clipped and the box is the whole search space --
        # the default corner, |x| = 4.33 at d = 12, turns 77 degrees from eps_0.
        self.latent_range = (float(latent_range) if latent_range is not None
                             else self.shell_scale)
        self.cond_range = float(cond_range)

    # ------------------------------------------------------------------ #

    def bounds(self):
        """Box bounds for the search.

        Pure function of construction-time state: `bounds()` is called from
        several places (baseline sampling, the CMA-ES setup) and must return the
        same box every time, so the range is fixed in `__init__` rather than
        defaulted here.

        Under subspace_v1, with `latent_range == shell_scale` the box corner
        sits exactly on the clipping shell, and a wider box is mostly
        *degenerate*: `NoiseChart` rescales anything outside the shell back onto
        it, keeping direction and discarding magnitude, so every point on a ray
        beyond the radius decodes to the identical shape. gnomonic_v2 clips
        nothing, so every point of a wider box is a distinct noise.
        Under full_v1 the latent coordinate is the design index, bounded by
        [0, FULL_INDEX_MAX]; the box is for record only (no search runs).
        """
        if self.noise_param == NOISE_FULL:
            lo, hi = [0.0], [float(FULL_INDEX_MAX)]
        else:
            lo = [-self.latent_range] * self.subspace_dim
            hi = [self.latent_range] * self.subspace_dim
        lo = lo + [-self.cond_range] * len(self.cond_dims)
        hi = hi + [self.cond_range] * len(self.cond_dims)
        return np.asarray(lo), np.asarray(hi)

    def population(self, size, seed=0, spread=1.0):
        """The `size` design vectors of a screening / calibration population.

        Charts: uniform in `bounds()` scaled by `spread`, drawn exactly as the
        baseline samplers always drew them (same rng calls, so old pools replay).
        full_v1: design i is index i of pool `pool_seed` (`spread` ignored); the
        condition coordinates, if any, are drawn uniformly from `seed`.
        """
        rng = np.random.default_rng(seed)
        lo, hi = self.bounds()
        if self.noise_param != NOISE_FULL:
            return [rng.uniform(lo, hi) * spread for _ in range(int(size))]
        designs = []
        for i in range(int(size)):
            cond = rng.uniform(lo[1:], hi[1:]) if len(lo) > 1 else np.zeros(0)
            designs.append(np.concatenate([[float(i)], cond]))
        return designs

    def _noise(self, x_latent):
        """Compose the full latent_flat_dim ODE start state (see `NoiseChart`)."""
        return self.noise(x_latent)

    def _conditions(self, x_cond):
        if self.cond_dim == 0:
            return None
        # Unsearched condition channels stay at the train-split mean (normalized 0).
        cond = torch.zeros(1, self.cond_dim, device=self.device)
        for slot, value in zip(self.cond_index, np.asarray(x_cond, dtype=np.float32)):
            cond[0, slot] = float(value)
        return cond

    @torch.no_grad()
    def _integrate(self, z, cond):
        dt = 1.0 / self.ode_steps
        for i in range(self.ode_steps):
            t = torch.full((z.shape[0],), i * dt, device=self.device)
            z = z + self.fm(z, t, cond=cond) * dt
        return z

    @torch.no_grad()
    def generate(self, x, mc_resolution=None):
        """Design vector -> (trimesh.Trimesh | None, info dict)."""
        x = np.asarray(x, dtype=np.float64).ravel()
        if x.size != self.n_design:
            raise ValueError(f'design vector must have {self.n_design} entries, got {x.size}')
        x_latent, x_cond = x[:self.subspace_dim], x[self.subspace_dim:]

        z_n = self._integrate(self._noise(x_latent), self._conditions(x_cond))
        z = z_n * self.fm_ckpt['latent_std'].to(self.device) + \
            self.fm_ckpt['latent_mean'].to(self.device)
        resolution = mc_resolution or self.mc_resolution
        if self.decode_stride > 1:
            volume, decode = decode_sdf_grid_banded(
                self.vae, z, resolution=resolution, device=self.device,
                stride=self.decode_stride, band_factor=self.decode_band, return_stats=True)
        else:
            volume = decode_sdf_grid(self.vae, z, resolution=resolution, device=self.device)
            decode = None
        mesh = sdf_grid_to_mesh(volume, keep_largest=True)
        info = {
            'latent_norm': float(torch.linalg.norm(z_n).item()),
            'requested_conditions': dict(zip(self.cond_dims, x_cond.tolist())),
            # Banded: far-field values are interpolated, so these two are approximate.
            'sdf_min': float(volume.min()),
            'sdf_max': float(volume.max()),
        }
        if decode is not None:
            info['decode_fraction'] = float(decode['fraction'])
        if mesh is not None:
            info.update(watertight=bool(mesh.is_watertight),
                        faces=int(len(mesh.faces)),
                        surface_volume=float(abs(mesh.volume)) if mesh.is_watertight else None)
        return mesh, info
