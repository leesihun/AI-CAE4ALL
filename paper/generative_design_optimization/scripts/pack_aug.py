"""Pack mc_aug.py records into ex13-layout HDF5.

  python pack_aug.py train ORIG.h5 AUG_DIR OUT.h5 H[,H...]
      all ORIG samples (ids 1..N unchanged) + MC records for the parents the trainer puts in TRAIN
      (grouped_split_ids, attr parent, seed 42, 0.8/0.1/0.1) -> val/test stay original meshes only,
      and the parent set is unchanged so the split equals the original run's.
  python pack_aug.py eval ORIG.h5 AUG_DIR OUT.h5 H
      every ORIG sample replaced by its MC record at cell H (same id order; missing -> skipped, listed)
A token H may carry a grid-offset repeat, e.g. 0.8,0.8r1,0.8r2 (mc_aug.py --reps; r0 = plain H).
"""
import sys, time
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, r'C:/Users/Lee/Desktop/Huni/AI-CAE4ALL/methods/SDFFlow')
from design_loop.build_deepjeb_mgn import edges_from_faces  # noqa: E402

NF = 8


def train_parents(f, seed=42, train_ratio=0.8):
    groups = {}
    for sid in f['data'].keys():
        groups.setdefault(str(f['data'][sid]['metadata'].attrs['parent']), []).append(sid)
    keys = sorted(groups)
    np.random.default_rng(seed).shuffle(keys)
    n_train = min(max(int(len(keys) * train_ratio), 1), len(keys) - 2)
    return set(keys[:n_train]), len(keys)


def parse_tok(t):
    h, _, r = t.partition('r')
    return float(h), int(r or 0)


def aug_name(fid, h, r):
    return f"{fid}__h{h:.2f}" + (f"_r{r}" if r else "") + ".npz"


def write_rec(grp, sid, z, src_md, h, r=0):
    nn = z['vertices'].shape[0]
    nodal = np.zeros((NF, 1, nn), dtype=np.float32)
    nodal[0:3, 0] = z['vertices'].T
    nodal[3:7, 0] = z['fields']
    nodal[7, 0] = z['node_type']
    edges = edges_from_faces(z['faces'].astype(np.int64))
    sg = grp.create_group(str(sid))
    sg.create_dataset('nodal_data', data=nodal, compression='gzip', compression_opts=4)
    sg.create_dataset('mesh_edge', data=edges, compression='gzip', compression_opts=4)
    md = sg.create_group('metadata')
    for k, v in src_md.attrs.items():
        md.attrs[k] = v
    md.attrs.update(num_nodes=nn, num_edges=edges.shape[1], mesh_variant=f'mc_h{h:.2f}' + (f'_r{r}' if r else ''),
                    mc_cell_mm=h, mc_rep=r,
                    mc_faces=int(z['mc_faces']), uz_retention=float(z['uz_small'] / z['uz_full_vol']),
                    peak_retention=float(z['vm_small_max'] / z['vm_surf_max']))
    md.create_dataset('constrained_mask', data=(z['node_type'] == 1).astype(np.uint8), compression='gzip')
    for k, fn in (('min', np.min), ('max', np.max), ('mean', np.mean), ('std', np.std)):
        md.create_dataset(f'feature_{k}', data=fn(nodal, axis=(1, 2)))
    return nodal


def copy_top(src, dst, n, note):
    for k, v in src.attrs.items():
        dst.attrs[k] = v
    dst.attrs['num_samples'] = n
    dst.attrs['builder_source'] = str(src.attrs['builder_source']) + note
    src.copy(src['metadata'], dst, name='metadata')
    del dst['metadata/splits']
    sp = dst['metadata'].create_group('splits')
    sp.create_dataset('train', data=np.arange(1, n + 1, dtype=np.int64))
    for name in ('val', 'test'):
        sp.create_dataset(name, data=np.zeros(0, dtype=np.int64))


def main():
    mode, orig, aug, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4]
    toks = [parse_tok(x) for x in sys.argv[5].split(',')]
    t0 = time.time()
    tmp = out + '.tmp'
    missing = []
    with h5py.File(orig, 'r') as src, h5py.File(tmp, 'w') as f:
        grp = f.create_group('data')
        ids = sorted(src['data'].keys(), key=int)
        if mode == 'train':
            keep, ngroups = train_parents(src)
            for k in ids:
                src.copy(src['data'][k], grp, name=k)
            sid = len(ids)
            for h, r in toks:
                for k in ids:
                    md = src['data'][k]['metadata']
                    if str(md.attrs['parent']) not in keep:
                        continue
                    p = aug / aug_name(md.attrs['filename_id'], h, r)
                    if not p.exists():
                        missing.append(p.name); continue
                    sid += 1
                    write_rec(grp, sid, np.load(p), md, h, r)
            copy_top(src, f, sid, f' + MC remesh {sys.argv[5]} mm of the {len(keep)}/{ngroups} train-split parents (pack_aug.py)')
            print(f'orig {len(ids)} + aug {sid - len(ids)} = {sid}; train parents {len(keep)}/{ngroups}')
        else:
            sid = 0
            h, r = toks[0]
            for k in ids:
                md = src['data'][k]['metadata']
                p = aug / aug_name(md.attrs['filename_id'], h, r)
                if not p.exists():
                    missing.append(p.name); continue
                sid += 1
                write_rec(grp, sid, np.load(p), md, h, r)
            copy_top(src, f, sid, f' -> MC remesh h={h} mm (pack_aug.py eval)')
            print(f'eval h{h}: {sid}/{len(ids)}')
    Path(tmp).replace(out)
    print(f'missing {len(missing)}: {missing[:10]}')
    print(f'wrote {out} in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
