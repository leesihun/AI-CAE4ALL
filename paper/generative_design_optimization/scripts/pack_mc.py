"""AL samples on the optimizer's own graphs: SDFFlow marching-cubes graph (surr264.h5) + FEA fields
mapped by nearest FEA-surface node. node_type stays as the optimizer tagged it.

  python pack_mc.py test  OUT.h5  SURR.h5 IDS.csv DIR:tag ...
  python pack_mc.py train OUT.h5  SURR.h5 IDS.csv BASE.h5 REP DIR:tag ...
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import h5py, numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).parent))
from pack_fea import boundary_faces, Acc, finish, NF  # noqa: E402

CACHE = Path(__file__).parent / 'cache_mc'


def surface_fields(npz_path, key):
    out = CACHE / f'{key}.npz'
    if out.exists():
        z = np.load(out); return key, z['xs'], z['fs']
    d = np.load(npz_path)
    X, T, u, vm = d['X'].astype(np.float64), d['T'], d['u'].astype(np.float64), d['vm']
    n = len(X)
    cnt = np.bincount(T.ravel(), minlength=n)
    vmn = np.bincount(T.ravel(), weights=np.repeat(vm.astype(np.float64), 4), minlength=n) / np.maximum(cnt, 1)
    used = np.unique(boundary_faces(T))
    xs, fs = X[used], np.vstack([u[used].T, vmn[used][None]])
    CACHE.mkdir(exist_ok=True)
    np.savez(CACHE / f'{key}.tmp.npz', xs=xs, fs=fs); os.replace(CACHE / f'{key}.tmp.npz', out)
    return key, xs, fs


def main():
    mode, out, surr, idsf = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
    rest = sys.argv[5:]
    base = rep = None
    if mode == 'train':
        base, rep, rest = rest[0], int(rest[1]), rest[2:]
    sid_of = {}
    for line in open(idsf).read().split()[1:]:
        i, s = line.split(','); sid_of[i] = int(s)
    jobs = []
    for spec in rest:
        d, _, tag = spec.partition(':'); d = Path(d)
        for js in sorted(d.glob('*.json')):
            r = json.loads(js.read_text())
            if r.get('status') == 'ok' and (d / f'{js.stem}.npz').exists() and js.stem in sid_of:
                jobs.append((d / f'{js.stem}.npz', f'{tag}_{js.stem}', js.stem, r))
    with ProcessPoolExecutor(8) as pool:
        surf = {k: (xs, fs) for k, xs, fs in pool.map(surface_fields, [j[0] for j in jobs], [j[1] for j in jobs])}
    t0 = time.time(); acc = Acc(); tmp = str(out) + '.tmp'; stats = []
    with h5py.File(surr) as S, h5py.File(tmp, 'w') as f:
        grp = f.create_group('data'); sid = 0
        if base:
            with h5py.File(base) as B:
                for k in sorted(B['data'].keys(), key=int):
                    sid += 1; B.copy(B['data'][k], grp, name=str(sid)); acc.add(B['data'][k]['nodal_data'][()])
        nbase = sid
        for npz, key, did, p in jobs:
            g = S['data'][str(sid_of[did])]
            nodal = g['nodal_data'][()].astype(np.float32)
            xs, fs = surf[key]
            dist, idx = cKDTree(xs).query(nodal[0:3, 0].T.astype(np.float64))
            nodal[3:7, 0] = fs[:, idx]
            stats.append((key, float(np.median(dist)), float(dist.max()), float(np.abs(nodal[5, 0]).max()), p['abs_max_z']))
            for _ in range(rep or 1):
                sid += 1; acc.add(nodal)
                sg = grp.create_group(str(sid))
                sg.create_dataset('nodal_data', data=nodal, compression='gzip', compression_opts=4)
                sg.create_dataset('mesh_edge', data=g['mesh_edge'][()], compression='gzip', compression_opts=4)
                md = sg.create_group('metadata')
                for a, v in (('filename_id', key), ('bracket', key), ('parent', key), ('load_case', 'ver'),
                             ('num_nodes', nodal.shape[2]), ('num_timesteps', 1), ('abs_max_uz_mm', float(p['abs_max_z'])),
                             ('map_dist_median_mm', stats[-1][1]), ('map_dist_max_mm', stats[-1][2])):
                    md.attrs[a] = v
                for a, fn in (('min', np.min), ('max', np.max), ('mean', np.mean), ('std', np.std)):
                    md.create_dataset(f'feature_{a}', data=fn(nodal, axis=(1, 2)))
        finish(f, sid, acc, mode, f'pack_mc.py: {Path(base).name if base else ""} + {len(jobs)} MC graphs x{rep or 1}')
    os.replace(tmp, out)
    print(f'wrote {out}: base {nbase} + {len(jobs)} designs x{rep or 1} = {sid} in {time.time() - t0:.0f}s')
    dm = np.array([s[1] for s in stats]); dx = np.array([s[2] for s in stats])
    print(f'map dist median-of-median {np.median(dm):.3f} mm, worst max {dx.max():.3f} mm')
    for s in sorted(stats, key=lambda s: -s[2])[:5]:
        print(f'  {s[0]}: med {s[1]:.3f} max {s[2]:.3f} uz_mapped {s[3]:.4f} uz_fea {s[4]:.4f}')


if __name__ == '__main__':
    main()
