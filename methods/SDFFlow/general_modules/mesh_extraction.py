"""Latent -> SDF grid -> Marching Cubes -> trimesh mesh / STL export."""

import numpy as np
import torch
import trimesh
from skimage import measure


@torch.no_grad()
def decode_sdf_grid(vae, z_flat, resolution=128, bound=1.0, chunk=65536, device='cpu'):
    """Evaluate the decoder on a dense grid. z_flat: (1, D). Returns (R, R, R) numpy."""
    xs = torch.linspace(-bound, bound, resolution, device=device)
    grid = torch.stack(torch.meshgrid(xs, xs, xs, indexing='ij'), dim=-1).reshape(-1, 3)
    values = torch.empty(grid.shape[0], device=device)
    for i in range(0, grid.shape[0], chunk):
        pts = grid[i:i + chunk].unsqueeze(0)
        values[i:i + chunk] = vae.decode_flat(z_flat, pts).squeeze(0).float()
    return values.reshape(resolution, resolution, resolution).cpu().numpy()


def _coarse_indices(resolution, stride):
    """Dense indices 0, s, 2s, ... plus the last index R-1 (the last block may be short)."""
    idx = list(range(0, resolution, stride))
    if idx[-1] != resolution - 1:
        idx.append(resolution - 1)
    return np.asarray(idx, dtype=np.int64)


def _axis_blocks(coarse):
    """Per dense index: the block below and the block above it along one axis
    (equal except on a coarse plane), and the linear weight inside the lower one."""
    resolution = int(coarse[-1]) + 1
    dense = np.arange(resolution)
    lo = np.clip(np.searchsorted(coarse, dense, side='right') - 1, 0, len(coarse) - 2)
    t = (dense - coarse[lo]) / (coarse[lo + 1] - coarse[lo])
    hi = np.where((dense == coarse[lo]) & (lo > 0), lo - 1, lo)  # a coarse plane borders two blocks
    return lo, hi, t


def _interp_axis(values, lo, t, axis):
    """Linear interpolation of `values` along `axis` from the coarse to the dense index set."""
    a = np.take(values, lo, axis=axis)
    b = np.take(values, lo + 1, axis=axis)
    shape = [1] * values.ndim
    shape[axis] = -1
    w = t.reshape(shape).astype(values.dtype)
    return a * (1.0 - w) + b * w


@torch.no_grad()
def decode_sdf_grid_banded(vae, z_flat, resolution=128, bound=1.0, chunk=65536, device='cpu',
                           stride=5, band_factor=1.5, dilate=1, return_stats=False):
    """`decode_sdf_grid` with the decoder evaluated only near the zero level set.

    1. The SDF is evaluated on the coarse subgrid of every `stride`-th dense
       point (plus the last index, so any R works; R-1 divisible by `stride`
       gives equal blocks, e.g. R=256, stride 5).
    2. A block (a coarse cell) is *active* when its corner values change sign
       or the smallest |SDF| at a corner is below `band_factor` times the block
       diagonal; active blocks are dilated by `dilate` blocks.
    3. Every dense point of an active block is evaluated exactly (the same
       coordinates as the dense grid); every other point gets the trilinear
       interpolation of the coarse values, which has the sign of the corners.

    For a 1-Lipschitz SDF (an exact distance field) no inactive block can hold
    a zero crossing at band_factor >= 1, so every dense cell Marching Cubes
    triangulates has exact corner values and the surface is the dense one.
    `band_factor` > 1 and the dilation are the margin for a learned SDF whose
    gradient norm exceeds 1. Far from the surface the values are interpolated,
    so `volume.min()` / `max()` are approximate; the sign is not.

    `stride <= 1` falls back to the dense evaluation. With `return_stats` the
    result is `(volume, {'evaluated', 'dense', 'fraction', 'active_blocks', ...})`.
    """
    if stride is None or int(stride) <= 1 or resolution <= 2 * int(stride):
        volume = decode_sdf_grid(vae, z_flat, resolution=resolution, bound=bound,
                                 chunk=chunk, device=device)
        stats = {'evaluated': resolution ** 3, 'dense': resolution ** 3, 'fraction': 1.0,
                 'stride': 1}
        return (volume, stats) if return_stats else volume
    stride = int(stride)
    xs = torch.linspace(-bound, bound, resolution, device=device)

    def evaluate(ii, jj, kk):
        pts_all = torch.stack((xs[ii], xs[jj], xs[kk]), dim=-1)
        out = torch.empty(pts_all.shape[0], device=device)
        for s in range(0, pts_all.shape[0], chunk):
            out[s:s + chunk] = vae.decode_flat(z_flat, pts_all[s:s + chunk].unsqueeze(0)).squeeze(0).float()
        return out.cpu().numpy()

    coarse = _coarse_indices(resolution, stride)
    m = len(coarse)
    c_t = torch.as_tensor(coarse, device=device)
    ci, cj, ck = torch.meshgrid(c_t, c_t, c_t, indexing='ij')
    coarse_vals = evaluate(ci.reshape(-1), cj.reshape(-1), ck.reshape(-1)).reshape(m, m, m)

    # Active blocks: sign change among the 8 corners, or a corner inside the band.
    corners = np.stack([coarse_vals[a:m - 1 + a, b:m - 1 + b, c:m - 1 + c]
                        for a in (0, 1) for b in (0, 1) for c in (0, 1)])
    h = 2.0 * bound / (resolution - 1)
    widths = np.diff(coarse) * h
    diag = np.sqrt(widths[:, None, None] ** 2 + widths[None, :, None] ** 2
                   + widths[None, None, :] ** 2)
    active = ((corners.min(axis=0) <= 0) & (corners.max(axis=0) >= 0)) | \
             (np.abs(corners).min(axis=0) < float(band_factor) * diag)
    for _ in range(int(dilate)):
        grown = active.copy()
        for axis in range(3):
            for shift in (1, -1):
                rolled = np.roll(active, shift, axis=axis)
                edge = [slice(None)] * 3
                edge[axis] = 0 if shift == 1 else -1
                rolled[tuple(edge)] = False
                grown |= rolled
        active = grown

    # Dense points in any active block (a point on a coarse plane borders two blocks per axis).
    lo, hi, t = _axis_blocks(coarse)
    mask = np.zeros((resolution,) * 3, dtype=bool)
    for bx in (lo, hi):
        for by in (lo, hi):
            for bz in (lo, hi):
                mask |= active[np.ix_(bx, by, bz)]

    volume = _interp_axis(coarse_vals, lo, t, 0)
    volume = _interp_axis(volume, lo, t, 1)
    volume = _interp_axis(volume, lo, t, 2).astype(np.float32)
    ii, jj, kk = np.nonzero(mask)
    if ii.size:
        volume[ii, jj, kk] = evaluate(torch.as_tensor(ii, device=device),
                                      torch.as_tensor(jj, device=device),
                                      torch.as_tensor(kk, device=device))
    if not return_stats:
        return volume
    evaluated = int(ii.size) + m ** 3
    return volume, {'evaluated': evaluated, 'dense': resolution ** 3,
                    'fraction': evaluated / resolution ** 3, 'stride': stride,
                    'active_blocks': int(active.sum()), 'blocks': int(active.size),
                    'band_factor': float(band_factor), 'dilate': int(dilate)}


# A Marching Cubes body smaller than this share of the surface's faces is a
# floater (a stray SDF sign flip) and is dropped; anything larger is real
# geometry and is kept. Keeping only the single largest body instead cut real
# parts off multi-part shapes: on a multi-part held-out set (Thingi10K, since
# removed from the suite) it raised the reconstruction Chamfer p90 from 0.011
# to 0.063.
MIN_BODY_FRACTION = 0.005


def sdf_grid_to_mesh(volume, bound=1.0, keep_largest=False, min_body_fraction=MIN_BODY_FRACTION):
    """Marching Cubes at the zero level set. Returns trimesh.Trimesh or None.

    Bodies with fewer than ``min_body_fraction`` of the faces are dropped as
    floaters (0 keeps every body). ``keep_largest=True`` keeps only the single
    largest body instead; the design loop needs that, because gmsh meshes one
    solid.

    The connected-component count of the raw Marching Cubes surface is stored
    on the returned mesh as ``mesh.metadata['body_count_raw']`` (also when it is
    1), and the count that survived as ``mesh.metadata['body_count_kept']``, so
    callers can report how many stray bodies the decoded SDF produced.
    """
    if volume.min() > 0 or volume.max() < 0:
        return None  # no zero crossing
    resolution = volume.shape[0]
    spacing = 2.0 * bound / (resolution - 1)
    verts, faces, _, _ = measure.marching_cubes(volume, level=0.0, spacing=(spacing,) * 3)
    verts = verts - bound
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    body_count_raw = int(mesh.body_count)
    if body_count_raw > 1:
        parts = mesh.split(only_watertight=False)
        if keep_largest:
            mesh = max(parts, key=lambda m: len(m.faces))
        else:
            floor = float(min_body_fraction) * sum(len(m.faces) for m in parts)
            largest = max(parts, key=lambda m: len(m.faces))
            kept = [m for m in parts if m is largest or len(m.faces) >= floor]
            mesh = kept[0] if len(kept) == 1 else trimesh.util.concatenate(kept)
    # split()/concatenate() build new Trimesh objects, so set the metadata on
    # the kept mesh after selection rather than on the pre-split mesh.
    mesh.metadata['body_count_raw'] = body_count_raw
    mesh.metadata['body_count_kept'] = int(mesh.body_count) if body_count_raw > 1 else 1
    return mesh


def body_count_raw(mesh):
    """``mesh.metadata['body_count_raw']`` as int, or None when not recorded."""
    if mesh is None:
        return None
    value = getattr(mesh, 'metadata', {}).get('body_count_raw')
    return int(value) if value is not None else None


def mesh_report(mesh):
    if mesh is None:
        return {'valid': False}
    return {
        'valid': True,
        'watertight': bool(mesh.is_watertight),
        'vertices': int(len(mesh.vertices)),
        'faces': int(len(mesh.faces)),
        'volume': float(abs(mesh.volume)) if mesh.is_watertight else None,
        'area': float(mesh.area),
        'extents': [float(e) for e in mesh.extents],
        'body_count_raw': body_count_raw(mesh),
        'body_count_kept': mesh.metadata.get('body_count_kept'),
    }
