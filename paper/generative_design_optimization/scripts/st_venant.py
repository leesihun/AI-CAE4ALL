"""Stress constraint outside the support zones (St. Venant): is it resolved, and is it active?

  python st_venant.py RAW_DIR OUT.csv H5 [H5 ...] [--workers 8]

For every design in the given packed h5 files (filename_id -> RAW_DIR/<id>.npz, full tet4 FEA):
  - D: bolt bore diameter, fitted per bore on the clamped surface nodes (node_type 1), mean over bores;
  - full FEA surface nodal von Mises (tet average, as pack_fea.py), max over the surface nodes farther than r
    from every boundary-condition node (bolt bore walls, type 1, and lug bore walls, type 2);
  - the same max on the packed ~5000-node mesh (mapped truth), so small/full = retention outside r.
r in {0 (BC nodes only excluded), D/2, D, 1.5 D, 2 mm, 3 mm, 5 mm}.
"""
import argparse, csv, os
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

RS = ['0', '0.5D', '1D', '1.5D', '2mm', '3mm', '5mm']


def below_normal():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def boundary_nodes(T):
    tri = T[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3).astype(np.int64)
    s = np.sort(tri, axis=1)
    n = int(T.max()) + 1
    key = (s[:, 0] * n + s[:, 1]) * n + s[:, 2]
    _, first, count = np.unique(key, return_index=True, return_counts=True)
    return np.unique(tri[first[count == 1]])


def bore_diameter(P):
    """Mean diameter of the cylinders in P (clamped bore-wall nodes): split into connected bores, take the
    principal direction that makes the radial distance most uniform as the axis."""
    tree = cKDTree(P)
    d1, _ = tree.query(P, k=2)
    pairs = tree.query_pairs(3 * np.median(d1[:, 1]), output_type='ndarray')
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(P), len(P)))
    nc, lab = connected_components(g, directed=False)
    D = []
    for c in range(nc):
        Q = P[lab == c]
        if len(Q) < 30:
            continue
        Q = Q - Q.mean(0)
        _, _, V = np.linalg.svd(Q, full_matrices=False)
        best = None
        for a in V:
            rad = np.linalg.norm(Q - np.outer(Q @ a, a), axis=1)
            cv = rad.std() / rad.mean()
            if best is None or cv < best[0]:
                best = (cv, 2 * rad.mean())
        D.append(best[1])
    return float(np.mean(D)), len(D)


def one(args):
    raw, fid, small_xyz, small_vm, small_nt, uz_fea = args
    d = np.load(Path(raw) / f'{fid}.npz')
    X, T, vm, nt = d['X'].astype(np.float64), d['T'], d['vm'].astype(np.float64), d['node_type']
    n = len(X)
    cnt = np.bincount(T.ravel(), minlength=n)
    vmn = np.bincount(T.ravel(), weights=np.repeat(vm, 4), minlength=n) / np.maximum(cnt, 1)
    b = boundary_nodes(T)
    Xb, vb, tb = X[b], vmn[b], nt[b]
    D, nbore = bore_diameter(Xb[tb == 1])
    dist = cKDTree(Xb[tb > 0]).query(Xb)[0]
    dist_s = cKDTree(small_xyz[small_nt > 0]).query(small_xyz)[0]
    rval = {'0': 0.0, '0.5D': 0.5 * D, '1D': D, '1.5D': 1.5 * D, '2mm': 2.0, '3mm': 3.0, '5mm': 5.0}
    row = {'id': fid, 'D_mm': D, 'n_bores': nbore, 'uz_fea': uz_fea, 'vm_surf_max': vb.max(),
           'vm_bc_max': vb[tb > 0].max()}
    for k in RS:
        r = rval[k]
        m_full = vb[(tb == 0) & (dist > r)] if k == '0' else vb[dist > r]
        m_small = small_vm[(small_nt == 0) & (dist_s > r)] if k == '0' else small_vm[dist_s > r]
        row[f'full_{k}'] = m_full.max() if len(m_full) else np.nan
        row[f'small_{k}'] = m_small.max() if len(m_small) else np.nan
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('raw'); ap.add_argument('out'); ap.add_argument('h5', nargs='+')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    below_normal()
    jobs = []
    for h in a.h5:
        with h5py.File(h, 'r') as f:
            for sid in f['data']:
                g = f['data'][sid]
                md = g['metadata'].attrs
                nd = g['nodal_data'][:, 0]
                jobs.append((a.raw, str(md['filename_id']), nd[0:3].T.astype(np.float64), nd[6].astype(np.float64),
                             nd[-1], float(md['abs_max_uz_mm'])))
    print(len(jobs), 'designs', flush=True)
    rows = []
    with Pool(a.workers, initializer=below_normal) as p:
        for i, r in enumerate(p.imap_unordered(one, jobs, chunksize=2)):
            rows.append(r)
            if (i + 1) % 100 == 0:
                print(i + 1, flush=True)
    with open(a.out, 'w', newline='') as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
