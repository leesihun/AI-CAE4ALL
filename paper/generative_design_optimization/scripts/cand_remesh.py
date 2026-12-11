"""MC remesh of the FEA-verified search candidates at several cell sizes, for remesh-averaged inference.

  python -B scripts/cand_remesh.py OUT_DIR H[,H...] [--workers N] [--rep R]     (run from paper/generative_design_optimization)

Candidates = data/seeds_errors.csv (every FEA-verified top-k design, 5 opt_seeds x 2 surrogates).
Each STL (mm, DeepJEB frame, as sent to FEA) -> mc_aug.remesh (SDF grid at cell h with a random sub-cell
offset, marching cubes, largest body, serving node types, decimate to 5000 nodes) with zero fields: only
the surrogate's prediction is needed. Then one inference HDF5 per h (ex10 layout, template metadata from
dataset/deterministic/ex10_deepjeb_ver_infer.h5) is written to OUT_DIR/cand_h<h>.h5 with ids in
OUT_DIR/cand_ids_h<h>.csv (sid -> run key). --rep R > 0 draws another grid offset at the same h
(files suffixed _r<R>): repeated remeshes for the how-many-remeshes check.
"""
import argparse, hashlib, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
GG = REPO / 'output/geometry_generation'
sys.path.insert(0, str(Path(__file__).parent))


def stl_path(m, s, i):
    if s == 0:
        return GG / ('search_025_verify_stl' if m == 'base' else 'search_026_aug0_topk') / f'{i}.stl'
    return GG / f'search_027_{m}_s{s}_topk' / f'{i}.stl'


def tag(h, rep):
    return f'h{h:.2f}' + (f'_r{rep}' if rep else '')


def job(key, stl, hs, out_dir, rep=0):
    import trimesh
    from mc_aug import remesh
    tm = trimesh.load(stl, process=False)
    V, F = np.asarray(tm.vertices, np.float64), np.asarray(tm.faces, np.int64)
    surf = (V, F, np.zeros((4, len(V))), 1.0)
    res = []
    for h in hs:
        out = Path(out_dir) / f'{key}__{tag(h, rep)}.npz'
        if out.exists():
            res.append((key, h, 'cached')); continue
        seed = int(hashlib.md5((f'{key}|{h}' + (f'|{rep}' if rep else '')).encode()).hexdigest()[:8], 16)
        try:
            rec = remesh(surf, h, seed)
        except Exception as e:  # noqa: BLE001 -- interface refusals are recorded
            res.append((key, h, f'ERR {type(e).__name__}: {e}')); continue
        np.savez(out.with_suffix('.tmp.npz'), **rec); os.replace(out.with_suffix('.tmp.npz'), out)
        res.append((key, h, f"ok n={len(rec['vertices'])} bolt={int(rec['n_bolt'])} lug={int(rec['n_lug'])}"))
    return res


def pack(out_dir, keys, h, rep=0):
    import h5py
    from pack_aug import write_rec, copy_top
    tpl = REPO / 'dataset/deterministic/ex10_deepjeb_ver_infer.h5'
    out = Path(out_dir) / f'cand_{tag(h, rep)}.h5'
    rows = []
    with h5py.File(tpl, 'r') as src, h5py.File(str(out) + '.tmp', 'w') as f:
        md = src['data'][sorted(src['data'].keys(), key=int)[0]]['metadata']
        grp = f.create_group('data')
        sid = 0
        for key in keys:
            p = Path(out_dir) / f'{key}__{tag(h, rep)}.npz'
            if not p.exists():
                continue
            sid += 1
            z = dict(np.load(p))
            z['uz_small'], z['uz_full_vol'] = np.float64(1), np.float64(1)        # zero fields: retention attrs unused
            z['vm_small_max'], z['vm_surf_max'] = np.float64(1), np.float64(1)
            write_rec(grp, sid, z, md, h)
            grp[str(sid)]['metadata'].attrs.update(filename_id=key, parent=key, bracket=key)
            rows.append((sid, key))
        copy_top(src, f, sid, f' -> search candidates MC remesh h={h} (cand_remesh.py)')
        del f['metadata/splits']
        sp = f['metadata'].create_group('splits')
        sp.create_dataset('train', data=np.zeros(0, np.int64)); sp.create_dataset('val', data=np.zeros(0, np.int64))
        sp.create_dataset('test', data=np.arange(1, sid + 1, dtype=np.int64))
    Path(str(out) + '.tmp').replace(out)
    print(f'wrote {out.name}: {sid} samples')
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out_dir'); ap.add_argument('hs'); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=None); ap.add_argument('--rep', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    hs = [float(x) for x in a.hs.split(',')]
    E = pd.read_csv(ROOT / 'data/seeds_errors.csv')
    E['key'] = E.surrogate + '_s' + E.opt_seed.astype(str) + '_' + E.id
    if a.limit:
        E = E.head(a.limit)
    t0 = time.time(); n = 0
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(job, r.key, str(stl_path(r.surrogate, r.opt_seed, r.id)), hs, a.out_dir, a.rep)
                for r in E.itertuples()]
        for fu in as_completed(futs):
            for key, h, msg in fu.result():
                n += 1
                print(f'[{n}/{len(E) * len(hs)} {time.time() - t0:.0f}s] {key} h{h:.2f} {msg}', flush=True)
    keys = list(E.key) if a.limit is None else list(E.key)[:a.limit]
    for h in hs:
        rows = pack(a.out_dir, keys, h, a.rep)
        pd.DataFrame(rows, columns=['sid', 'key']).to_csv(Path(a.out_dir) / f'cand_ids_{tag(h, a.rep)}.csv', index=False)


if __name__ == '__main__':
    main()
