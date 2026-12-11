"""SDFFlow optimize run whose HI-MGN prediction is the mean over the search mesh and 3 re-discretizations.

  python -B paper/generative_design_optimization/scripts/remesh_avg_search.py CONFIG.txt [--h 0.8,1.29,1.6]

CONFIG is an ordinary `mode optimize` / `opt_analysis surrogate` SDFFlow config (paths relative to
methods/SDFFlow, as the launcher runs it). Nothing in the repo is changed: this process imports SDFFlow,
patches two functions, and runs SDFFlow_main in-process.

  1. design_loop.generator.sdf_grid_to_mesh keeps the decoded SDF grid on the mesh it returns.
  2. HIMGNSurrogate.analyze_batch also predicts, in the same native call, 3 more meshes of the same
     shape: the decoded grid trilinearly resampled at MC cell h mm (default 0.8 / 1.29 / 1.6 mm, the
     cells of cand_remesh.py) with a random sub-cell offset, marching cubes, largest body kept.
     Every predicted scalar (max |u_z|, max |u|, peak / max von Mises) becomes the mean over the
     meshes that predicted; mass stays the search mesh's. Per candidate the history keeps the
     search-mesh value (`uz_search`) and every member (`uz_members`) under cases['ver'].
A remesh that fails (no zero crossing, refused by the interface gates) is left out of the mean; a
candidate whose search mesh fails fails as before.
"""
import argparse
import hashlib
import os
import runpy
import sys
from pathlib import Path

import numpy as np

SDF = Path(__file__).resolve().parents[3] / 'methods' / 'SDFFlow'
MEAN_KEYS = ('peak_von_mises', 'max_von_mises', 'max_displacement', 'max_vertical_displacement')


def remesh_volume(volume, h, seed, bound=1.0):
    """Decoded SDF grid on linspace(-bound, bound, R)^3 -> MC mesh at cell h (normalized units)."""
    import trimesh
    from scipy.ndimage import map_coordinates
    from skimage import measure

    R = volume.shape[0]
    s = 2.0 * bound / (R - 1)
    inside = np.argwhere(volume <= 0)
    if not len(inside):
        return None
    lo_i = np.maximum(inside.min(0) - 3, 0)
    hi_i = np.minimum(inside.max(0) + 3, R - 1)
    rng = np.random.default_rng(seed)
    lo = -bound + lo_i * s - 2 * h + rng.uniform(0, h, 3)
    hi = -bound + hi_i * s + 2 * h
    axes = [lo[i] + h * np.arange(int(np.floor((hi[i] - lo[i]) / h)) + 1) for i in range(3)]
    idx = [np.clip((a + bound) / s, 0, R - 1) for a in axes]
    G = np.meshgrid(*idx, indexing='ij')
    sub = map_coordinates(volume, [g.ravel() for g in G], order=1, mode='nearest').reshape(G[0].shape)
    if sub.min() > 0 or sub.max() < 0:
        return None
    verts, faces, _, _ = measure.marching_cubes(sub, level=0.0, spacing=(h,) * 3)
    mesh = trimesh.Trimesh(vertices=verts + lo, faces=faces, process=True)
    if mesh.body_count > 1:
        mesh = max(mesh.split(only_watertight=False), key=lambda m: len(m.faces))
    return mesh


def install(h_mm):
    sys.path.insert(0, str(SDF))
    import design_loop.generator as gen
    import design_loop.surrogate as sur
    from design_loop.deepjeb_bridge import DEEPJEB_MAX_SIDE, SDF_TARGET_EXTENT
    from design_loop.problem import vertical_displacement

    mm_per_unit = DEEPJEB_MAX_SIDE / SDF_TARGET_EXTENT
    h_units = [h / mm_per_unit for h in h_mm]
    orig_mc, orig_batch = gen.sdf_grid_to_mesh, sur.HIMGNSurrogate.analyze_batch

    def sdf_grid_to_mesh(volume, *a, **k):
        mesh = orig_mc(volume, *a, **k)
        if mesh is not None:
            mesh.metadata['_sdf_volume'] = volume
        return mesh

    def analyze_batch(self, meshes, names=None):
        names = names or [f'cand{i:03d}' for i in range(len(meshes))]
        flat, owner, tags = [], [], []
        for i, (m, name) in enumerate(zip(meshes, names)):
            vol = m.metadata.pop('_sdf_volume', None)
            flat.append(m); owner.append(i); tags.append('search')
            if vol is None:
                continue
            for h, hu in zip(h_mm, h_units):
                seed = int(hashlib.md5(f'{self.calls}|{i}|{h}|{len(m.faces)}'.encode()).hexdigest()[:8], 16)
                try:
                    r = remesh_volume(vol, hu, seed)
                except Exception as exc:  # noqa: BLE001
                    print(f'  remesh {name} h{h}: {type(exc).__name__}: {exc}', flush=True)
                    r = None
                if r is not None:
                    flat.append(r); owner.append(i); tags.append(f'h{h:.2f}')
        res = orig_batch(self, flat, [f'{names[o]}_{t}' for o, t in zip(owner, tags)])
        errs = self.last_errors
        out, new_errs = [None] * len(meshes), {}
        for j, (o, t) in enumerate(zip(owner, tags)):
            if t == 'search':
                out[o] = res[j]
                if j in errs:
                    new_errs[o] = errs[j]
        for o, base in enumerate(out):
            if base is None:
                continue
            members = [res[j] for j, oo in enumerate(owner) if oo == o and res[j] is not None]
            for case, c in base['cases'].items():
                ms = [r['cases'][case] for r in members if case in r['cases']]
                c['uz_search'] = c.get('max_vertical_displacement')
                c['uz_members'] = [m.get('max_vertical_displacement') for m in ms]
                c['n_meshes'] = len(ms)
                for k in MEAN_KEYS:
                    vals = [m[k] for m in ms if m.get(k) is not None]
                    if vals:
                        c[k] = float(np.mean(vals))
            cases = base['cases']
            base.update(peak_von_mises=max(c['peak_von_mises'] for c in cases.values()),
                        max_von_mises=max(c['max_von_mises'] for c in cases.values()),
                        max_displacement=max(c['max_displacement'] for c in cases.values()),
                        vertical_displacement=vertical_displacement(cases))
        self.last_errors = new_errs
        return out

    gen.sdf_grid_to_mesh = sdf_grid_to_mesh
    sur.HIMGNSurrogate.analyze_batch = analyze_batch
    print(f'remesh-averaged surrogate: search mesh + MC cells {h_mm} mm '
          f'({[round(h, 5) for h in h_units]} normalized)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('--h', default='0.8,1.29,1.6', help='remesh MC cells in mm')
    a = ap.parse_args()
    cfg = os.path.abspath(a.config)
    os.chdir(SDF)
    install([float(v) for v in a.h.split(',')])
    sys.argv = ['SDFFlow_main.py', '--config', cfg]
    runpy.run_path(str(SDF / 'SDFFlow_main.py'), run_name='__main__')


if __name__ == '__main__':
    main()
