"""Pack OpenRadioss npz results (run3/run2 out/) into ex13-layout HDF5 for HI-MGN fine-tuning.

Same surface extraction / decimation / row layout as build_ex13.py (target 5000 nodes, 8 rows
x,y,z,u_x,u_y,u_z,von_mises,node_type). parent = '<tag>_<id>' so each design is its own split group.

  python pack_fea.py test  OUT.h5  DIR[:tag] ...                 -> designs only, splits.test = all
  python pack_fea.py train OUT.h5  BASE.h5 REP DIR[:tag] ...     -> BASE samples + designs x REP
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_deepjeb_mgn import decimate, edges_from_faces  # noqa: E402

FEATURE_NAMES = ['x_coord', 'y_coord', 'z_coord', 'u_x', 'u_y', 'u_z', 'von_mises', 'node_type']
NF = len(FEATURE_NAMES)
CACHE = Path(__file__).parent / 'cache'


def boundary_faces(T):
    tri = T[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3).astype(np.int64)
    s = np.sort(tri, axis=1)
    n = int(T.max()) + 1
    key = (s[:, 0] * n + s[:, 1]) * n + s[:, 2]
    _, first, count = np.unique(key, return_index=True, return_counts=True)
    return tri[first[count == 1]]


def record(npz_path, key):
    out = CACHE / f'{key}.npz'
    if out.exists():
        z = np.load(out)
        return key, {k: z[k] for k in z.files}
    d = np.load(npz_path)
    X, T, u, vm, nt = d['X'].astype(np.float64), d['T'], d['u'].astype(np.float64), d['vm'], d['node_type']
    n = len(X)
    cnt = np.bincount(T.ravel(), minlength=n)
    vm_nodal = np.bincount(T.ravel(), weights=np.repeat(vm.astype(np.float64), 4), minlength=n) / np.maximum(cnt, 1)
    faces = boundary_faces(T)
    used, local = np.unique(faces, return_inverse=True)
    fields = np.vstack([u[used].T, vm_nodal[used][None]])
    small = decimate({'vertices': X[used], 'faces': local.reshape(faces.shape),
                      'fields': {'ver': fields}, 'constrained': nt[used]}, 5000)
    fs = small['fields']['ver']
    rec = {'vertices': small['vertices'].astype(np.float32), 'faces': small['faces'].astype(np.int32),
           'fields': fs.astype(np.float32), 'node_type': small['constrained'].astype(np.int8),
           'n_vol_nodes': np.float64(n), 'n_tets': np.float64(len(T)),
           'uz_full_vol': np.float64(np.abs(u[:, 2]).max()), 'uz_small': np.float64(np.abs(fs[2]).max()),
           'vm_nodal_surf_max': np.float64(fields[3].max()), 'vm_small_max': np.float64(fs[3].max())}
    tmp = CACHE / f'{key}.tmp.npz'
    np.savez(tmp, **rec)
    os.replace(tmp, out)
    return key, rec


def collect(specs):
    jobs = []
    for spec in specs:
        d, _, tag = spec.partition(':')
        d = Path(d)
        for js in sorted(d.glob('*.json')):
            r = json.loads(js.read_text())
            if r.get('status') != 'ok' or not (d / f'{js.stem}.npz').exists():
                continue
            jobs.append((d / f'{js.stem}.npz', f'{tag or d.parent.name}_{js.stem}', r))
    CACHE.mkdir(exist_ok=True)
    recs = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for key, rec in pool.map(record, [j[0] for j in jobs], [j[1] for j in jobs]):
            recs[key] = rec
    return [(key, recs[key], prod) for _, key, prod in jobs]


class Acc:
    def __init__(self):
        self.n = 0; self.s = np.zeros(NF); self.ss = np.zeros(NF)
        self.lo = np.full(NF, np.inf); self.hi = np.full(NF, -np.inf)

    def add(self, nodal):
        flat = nodal[:, 0].astype(np.float64)
        self.n += flat.shape[1]; self.s += flat.sum(1); self.ss += (flat ** 2).sum(1)
        self.lo = np.minimum(self.lo, flat.min(1)); self.hi = np.maximum(self.hi, flat.max(1))


def write_design(grp, sid, key, r, p, acc):
    nn = r['vertices'].shape[0]
    nodal = np.zeros((NF, 1, nn), dtype=np.float32)
    nodal[0:3, 0] = r['vertices'].T
    nodal[3:7, 0] = r['fields']
    nodal[7, 0] = r['node_type']
    edges = edges_from_faces(r['faces'].astype(np.int64))
    acc.add(nodal)
    sg = grp.create_group(str(sid))
    sg.create_dataset('nodal_data', data=nodal, compression='gzip', compression_opts=4)
    sg.create_dataset('mesh_edge', data=edges, compression='gzip', compression_opts=4)
    md = sg.create_group('metadata')
    for k, v in (('source_filename', f'{key}.npz'), ('filename_id', key), ('bracket', key), ('parent', key),
                 ('load_case', 'ver'), ('num_nodes', nn), ('num_edges', edges.shape[1]), ('num_timesteps', 1),
                 ('peak_retention', float(r['vm_small_max'] / r['vm_nodal_surf_max'])),
                 ('uz_retention', float(r['uz_small'] / r['uz_full_vol'])),
                 ('abs_max_uz_mm', float(p['abs_max_z'])), ('abs_max_u_mm', float(p['abs_max_mag'])),
                 ('vm_elem_max_mpa', float(p['vm_max'])), ('vm_elem_p995_mpa', float(p['vm_p995'])),
                 ('volume_mm3', float(p['volume'])), ('n_vol_nodes', int(r['n_vol_nodes'])),
                 ('n_tets', int(r['n_tets']))):
        md.attrs[k] = v
    md.create_dataset('constrained_mask', data=(r['node_type'] == 1).astype(np.uint8), compression='gzip')
    for k, fn in (('min', np.min), ('max', np.max), ('mean', np.mean), ('std', np.std)):
        md.create_dataset(f'feature_{k}', data=fn(nodal, axis=(1, 2)))


def finish(f, n, acc, role, src):
    mean = acc.s / acc.n
    std = np.sqrt(np.maximum(acc.ss / acc.n - mean ** 2, 0.0))
    f.attrs.update(num_samples=n, num_features=NF, num_timesteps=1, builder_input_var=4, builder_output_var=4,
                   builder_cond_var=0, builder_source=src, units='mm, MPa',
                   node_type_legend='0 free, 1 bolt bore wall (clamped), 2 lug ear bore wall (RBE3)')
    top = f.create_group('metadata')
    top.create_dataset('feature_names', data=np.array(FEATURE_NAMES, dtype='S12'))
    norm = top.create_group('normalization_params')
    for k, v in (('min', acc.lo), ('max', acc.hi), ('mean', mean), ('std', std)):
        norm.create_dataset(k, data=v.astype(np.float32))
    splits = top.create_group('splits')
    for name in ('train', 'val', 'test'):
        splits.create_dataset(name, data=np.arange(1, n + 1, dtype=np.int64) if name == role
                              else np.zeros(0, dtype=np.int64))


def main():
    mode, out = sys.argv[1], Path(sys.argv[2])
    t0 = time.time()
    tmp = str(out) + '.tmp'
    acc = Acc()
    if mode == 'test':
        designs = collect(sys.argv[3:])
        with h5py.File(tmp, 'w') as f:
            grp = f.create_group('data')
            for sid, (key, r, p) in enumerate(designs, 1):
                write_design(grp, sid, key, r, p, acc)
            finish(f, len(designs), acc, 'test', 'SDFFlow-generated designs, OpenRadioss verified (pack_fea.py)')
        n = len(designs)
    else:
        base, rep = sys.argv[3], int(sys.argv[4])
        designs = collect(sys.argv[5:])
        with h5py.File(base, 'r') as src, h5py.File(tmp, 'w') as f:
            grp = f.create_group('data')
            ids = sorted(src['data'].keys(), key=int)
            for sid, k in enumerate(ids, 1):
                src.copy(src['data'][k], grp, name=str(sid))
                acc.add(src['data'][k]['nodal_data'][()])
            sid = len(ids)
            for key, r, p in designs:
                for j in range(rep):
                    sid += 1
                    write_design(grp, sid, key, r, p, acc)   # same parent -> copies share a split group
            finish(f, sid, acc, 'train', f'{Path(base).name} + {len(designs)} SDFFlow designs x{rep} (pack_fea.py)')
        n = sid
        print(f'base {len(ids)} + designs {len(designs)} x{rep}')
    os.replace(tmp, out)
    print(f'wrote {out}: {n} samples in {time.time() - t0:.0f}s')
    for key, r, p in designs[:3]:
        print(f'  {key}: nodes {r["vertices"].shape[0]} uz_full {float(r["uz_full_vol"]):.4f} '
              f'uz_small {float(r["uz_small"]):.4f} json {p["abs_max_z"]:.4f}')


if __name__ == '__main__':
    main()
