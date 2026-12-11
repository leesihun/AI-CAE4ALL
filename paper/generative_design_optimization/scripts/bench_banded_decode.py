"""Dense vs banded SDF decoding on a trained SDFFlow pair (gdo.tex Section 2.2).

For designs 0..N-1 of one full_v1 pool (the noise the screening pools use),
integrates the flow once, then decodes the same latent twice at the search
resolution -- densely (`decode_sdf_grid`) and banded (`decode_sdf_grid_banded`)
-- and reports per shape: decoding seconds (GPU-synchronized), the evaluated
point fraction, sign agreement over the whole grid, and the distance between
the two marching-cubes surfaces (largest body kept, as in the search).

Run from methods/SDFFlow (so `design_loop` imports):
    python ../../paper/generative_design_optimization/scripts/bench_banded_decode.py \
        --vae <run>/sdfflow_vae.pth --fm <run>/sdfflow_fm.pth --n 20 --out bench.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from design_loop.generator import NOISE_FULL, SDFFlowGenerator          # noqa: E402
from general_modules.mesh_extraction import (                          # noqa: E402
    decode_sdf_grid, decode_sdf_grid_banded, sdf_grid_to_mesh)


def timed(fn):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def surface_distance(a, b):
    """Symmetric max / mean vertex-to-vertex distance between two meshes (grid units of [-1,1])."""
    from scipy.spatial import cKDTree
    da, _ = cKDTree(b.vertices).query(a.vertices)
    db, _ = cKDTree(a.vertices).query(b.vertices)
    return float(max(da.max(), db.max())), float(0.5 * (da.mean() + db.mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--vae', required=True)
    p.add_argument('--fm', required=True)
    p.add_argument('--n', type=int, default=20)
    p.add_argument('--pool-seed', type=int, default=0)
    p.add_argument('--res', type=int, default=256)
    p.add_argument('--stride', type=int, default=5)
    p.add_argument('--band', type=float, default=1.5)
    p.add_argument('--ode-steps', type=int, default=50)
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', default='bench_banded_decode.json')
    a = p.parse_args()

    gen = SDFFlowGenerator(a.vae, a.fm, device=a.device, noise_param=NOISE_FULL,
                           pool_seed=a.pool_seed, cond_dims=(), ode_steps=a.ode_steps,
                           mc_resolution=a.res)
    dev = gen.device
    mean = gen.fm_ckpt['latent_mean'].to(dev)
    std = gen.fm_ckpt['latent_std'].to(dev)
    cond = gen._conditions(np.zeros(0))

    rows = []
    for i in range(-1, a.n):                         # i = -1: warm-up, not recorded
        idx = max(i, 0)
        with torch.no_grad():
            z, t_ode = timed(lambda: gen._integrate(gen._noise(np.array([float(idx)])), cond))
            z = z * std + mean
            dense, t_dense = timed(lambda: decode_sdf_grid(gen.vae, z, resolution=a.res, device=dev))
            (band, st), t_band = timed(lambda: decode_sdf_grid_banded(
                gen.vae, z, resolution=a.res, device=dev, stride=a.stride,
                band_factor=a.band, return_stats=True))
        (m_d, t_mc) = timed(lambda: sdf_grid_to_mesh(dense, keep_largest=True))
        m_b = sdf_grid_to_mesh(band, keep_largest=True)
        if i < 0:
            continue
        row = {'index': idx, 't_ode': t_ode, 't_dense': t_dense, 't_banded': t_band,
               't_mc': t_mc, 'fraction': st['fraction'],
               'sign_mismatch': int(((dense <= 0) != (band <= 0)).sum())}
        if m_d is None or m_b is None:
            row.update(mesh_dense=m_d is not None, mesh_banded=m_b is not None)
        else:
            hmax, hmean = surface_distance(m_d, m_b)
            row.update(faces_dense=int(len(m_d.faces)), faces_banded=int(len(m_b.faces)),
                       same_faces=bool(len(m_d.faces) == len(m_b.faces)),
                       dist_max=hmax, dist_mean=hmean,
                       watertight_dense=bool(m_d.is_watertight),
                       watertight_banded=bool(m_b.is_watertight))
        rows.append(row)
        print(json.dumps(row), flush=True)

    def stat(key):
        v = np.array([r[key] for r in rows if key in r], dtype=float)
        return {'median': float(np.median(v)), 'p90': float(np.percentile(v, 90)),
                'max': float(v.max())} if v.size else None

    summary = {'n': len(rows), 'res': a.res, 'stride': a.stride, 'band': a.band,
               'device': str(dev), 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               'vae': a.vae, 'fm': a.fm,
               't_dense': stat('t_dense'), 't_banded': stat('t_banded'), 't_ode': stat('t_ode'),
               't_mc': stat('t_mc'), 'fraction': stat('fraction'),
               'speedup_median': float(np.median([r['t_dense'] / r['t_banded'] for r in rows])),
               'sign_mismatch_total': int(sum(r['sign_mismatch'] for r in rows)),
               'same_faces': int(sum(r.get('same_faces', False) for r in rows)),
               'dist_max': stat('dist_max')}
    with open(a.out, 'w', encoding='utf-8') as fh:
        json.dump({'summary': summary, 'rows': rows}, fh, indent=1)
    print('SUMMARY', json.dumps(summary))


if __name__ == '__main__':
    main()
