"""Multi-density MC remesh of existing ex13 FEA results (no new FEA).

Per item: tet4 boundary surface (mm) + nodal fields -> SDF grid at cell h (random sub-cell offset)
-> marching cubes, keep largest body (as design_loop.generator does) -> fields mapped from the FEA
surface by closest-triangle barycentric interpolation -> node types from the serving rule
(design_loop.interfaces.node_types on the full surface) -> decimate to 5000 nodes (same clustering
as the ex13 labels and as serving).

  python mc_aug.py OUT_DIR ITEMS.txt H[,H...] [--workers N] [--reps 0[,1,...]]
Each output: OUT_DIR/<item>__h<h>.npz (rep 0) or <item>__h<h>_r<k>.npz (rep k>=1: same cell size,
another grid offset, seed md5(item|h|k)) with vertices, faces, fields(4,N), node_type, stats.
"""
import argparse, hashlib, os, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

SDF_ROOT = Path(r'C:/Users/Lee/Desktop/Huni/AI-CAE4ALL/methods/SDFFlow')
PROD = Path(r'D:/CAE_datasets_raw/deepjeb_ver_fea/prod')


def boundary_faces(T):
    tri = T[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3).astype(np.int64)
    s = np.sort(tri, axis=1)
    n = int(T.max()) + 1
    key = (s[:, 0] * n + s[:, 1]) * n + s[:, 2]
    _, first, count = np.unique(key, return_index=True, return_counts=True)
    return tri[first[count == 1]]


def surface(item):
    d = np.load(PROD / f'{item}.npz')
    X, T, u, vm = d['X'].astype(np.float64), d['T'], d['u'].astype(np.float64), d['vm']
    n = len(X)
    cnt = np.bincount(T.ravel(), minlength=n)
    vm_nodal = np.bincount(T.ravel(), weights=np.repeat(vm.astype(np.float64), 4), minlength=n) / np.maximum(cnt, 1)
    faces = boundary_faces(T)
    used, local = np.unique(faces, return_inverse=True)
    fields = np.vstack([u[used].T, vm_nodal[used][None]])          # (4, Ns)
    return X[used], local.reshape(faces.shape), fields, float(np.abs(u[:, 2]).max())


def remesh(surf, h, seed):
    sys.path.insert(0, str(SDF_ROOT))
    import open3d as o3d
    import trimesh
    from skimage import measure
    from design_loop import deepjeb_bridge as br

    V, F, fields, uz_vol = surf
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    rng = np.random.default_rng(seed)
    lo = V.min(0) - 3 * h - rng.uniform(0, h, 3)
    shape = np.ceil((V.max(0) + 3 * h - lo) / h).astype(int) + 1
    axes = [lo[i] + h * np.arange(shape[i]) for i in range(3)]
    P = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3).astype(np.float32)
    sdf = scene.compute_signed_distance(o3d.core.Tensor(P)).numpy().reshape(shape)
    verts, faces, _, _ = measure.marching_cubes(sdf, level=0.0, spacing=(h,) * 3)
    verts = verts + lo
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    nbody = int(mesh.body_count)
    if nbody > 1:
        mesh = max(mesh.split(only_watertight=False), key=lambda m: len(m.faces))
    mv = np.asarray(mesh.vertices, dtype=np.float64)
    # fields: closest point on the FEA surface, barycentric weights
    cp = scene.compute_closest_points(o3d.core.Tensor(mv.astype(np.float32)))
    pid = cp['primitive_ids'].numpy().astype(np.int64)
    uv = cp['primitive_uvs'].numpy().astype(np.float64)
    w = np.stack([1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], 1)
    tri = F[pid]
    mf = np.einsum('kni,ni->kn', fields[:, tri], w)                  # (4, Nmc)
    dist = np.linalg.norm(cp['points'].numpy() - mv, axis=1)
    nt_full = br.node_types(mv, br.SERVE_TOL)
    small = br.decimate({'vertices': mv, 'faces': np.asarray(mesh.faces, dtype=np.int64),
                         'constrained': nt_full, 'fields': {'ver': mf}}, 5000)
    fs = small['fields']['ver']
    return {'vertices': small['vertices'].astype(np.float32), 'faces': small['faces'].astype(np.int32),
            'fields': fs.astype(np.float32), 'node_type': small['constrained'].astype(np.int8),
            'h': np.float64(h), 'mc_faces': np.int64(len(mesh.faces)), 'bodies': np.int64(nbody),
            'map_dist_p99': np.float64(np.percentile(dist, 99)), 'map_dist_max': np.float64(dist.max()),
            'uz_full_vol': np.float64(uz_vol), 'uz_small': np.float64(np.abs(fs[2]).max()),
            'vm_surf_max': np.float64(fields[3].max()), 'vm_small_max': np.float64(fs[3].max()),
            'n_bolt': np.int64((small['constrained'] == 1).sum()),
            'n_lug': np.int64((small['constrained'] == 2).sum())}


def job(item, hs, out_dir, reps=(0,)):
    done = []
    surf = None
    for h, r in [(h, r) for h in hs for r in reps]:
        tag = f'__h{h:.2f}' + (f'_r{r}' if r else '')
        out = Path(out_dir) / f'{item}{tag}.npz'
        if out.exists():
            done.append((item, h, 'cached', 0.0)); continue
        t0 = time.time()
        key = f'{item}|{h}' + (f'|{r}' if r else '')
        seed = int(hashlib.md5(key.encode()).hexdigest()[:8], 16)
        try:
            if surf is None:
                surf = surface(item)
            rec = remesh(surf, h, seed)
        except Exception as e:  # noqa: BLE001 -- refusals (InterfaceError etc.) are recorded, not fatal
            (Path(out_dir) / f'{item}{tag}.err').write_text(traceback.format_exc())
            done.append((item, h, f'ERR {type(e).__name__}: {e}', time.time() - t0)); continue
        tmp = out.with_suffix('.tmp.npz')
        np.savez(tmp, **rec)
        os.replace(tmp, out)
        done.append((item, h, f"ok n={len(rec['vertices'])} bolt={int(rec['n_bolt'])} lug={int(rec['n_lug'])} "
                              f"uz {float(rec['uz_small']):.4f}/{float(rec['uz_full_vol']):.4f} "
                              f"d99 {float(rec['map_dist_p99']):.3f}", time.time() - t0))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out_dir'); ap.add_argument('items'); ap.add_argument('hs')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--reps', default='0', help='grid-offset repeats per cell size; 0 = the original file/seed')
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    items = [l.strip() for l in Path(a.items).read_text().splitlines() if l.strip()]
    hs = [float(x) for x in a.hs.split(',')]
    reps = [int(x) for x in a.reps.split(',')]
    t0 = time.time(); n = 0
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(job, it, hs, a.out_dir, reps) for it in items]
        for f in as_completed(futs):
            for item, h, msg, dt in f.result():
                n += 1
                print(f'[{n}/{len(items) * len(hs) * len(reps)} {time.time() - t0:.0f}s] {item} h{h:.2f} {dt:.1f}s {msg}', flush=True)


if __name__ == '__main__':
    main()
