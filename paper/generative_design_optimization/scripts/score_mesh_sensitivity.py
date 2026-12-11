"""Per-shape scores of one HI-MGN model on the held-out shapes under several input meshes.

  python scripts/score_mesh_sensitivity.py TAG OUT.csv VARIANT=INFER_H5:ROLLOUT_DIR [...]

For each variant and shape: predicted max|u_z| (row 5 of the rollout's last step) against the
full-volume FEA max|u_z| (metadata abs_max_uz_mm, identical across variants), plus the relative
L2 error of u_z over that mesh's own nodes (truth = the mesh's mapped FEA field).
Rows are joined across variants by filename_id.
"""
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


def score(infer_h5, rollout_dir, variant):
    rows = []
    with h5py.File(infer_h5, 'r') as f:
        for sid in f['data'].keys():
            p = Path(rollout_dir) / f'rollout_sample{sid}_steps1.h5'
            if not p.exists():
                continue
            g = f['data'][sid]
            md = g['metadata'].attrs
            truth = g['nodal_data'][3:7, 0]
            with h5py.File(p, 'r') as r:
                pred = r['data'][sid]['nodal_data'][3:7, -1]
            uz_t, uz_p = truth[2], pred[2]
            rows.append(dict(variant=variant, id=str(md['filename_id']), parent=str(md['parent']),
                             uz_fea=float(md['abs_max_uz_mm']), uz_mesh=float(np.abs(uz_t).max()),
                             uz_pred=float(np.abs(uz_p).max()),
                             l2_uz=float(np.linalg.norm(uz_p - uz_t) / np.linalg.norm(uz_t)),
                             l2_vm=float(np.linalg.norm(pred[3] - truth[3]) / np.linalg.norm(truth[3]))))
    return rows


def main():
    tag, out = sys.argv[1], sys.argv[2]
    rows = []
    for spec in sys.argv[3:]:
        variant, rest = spec.split('=', 1)
        h5, rd = rest.split(':', 1) if rest.count(':') == 1 else rest.rsplit(':', 1)
        rows += score(h5, rd, variant)
    df = pd.DataFrame(rows)
    df.insert(0, 'model', tag)
    df['err_pct'] = (df.uz_pred - df.uz_fea) / df.uz_fea * 100
    df.to_csv(out, index=False)
    for v, d in df.groupby('variant', sort=False):
        print(f'{tag} {v:7s} n={len(d)} |err| mean {d.err_pct.abs().mean():5.2f}% median '
              f'{d.err_pct.abs().median():5.2f}% p90 {d.err_pct.abs().quantile(.9):5.2f}% '
              f'bias {d.err_pct.mean():+5.2f}%  L2 u_z {d.l2_uz.mean():.3f}  L2 vm {d.l2_vm.mean():.3f}')
    w = df.pivot(index='id', columns='variant', values='uz_pred').dropna()
    spread = (w.max(1) - w.min(1)) / w.mean(1) * 100
    print(f'{tag} cross-mesh spread of predicted max|u_z| over {len(w)} shapes: mean {spread.mean():.2f}% '
          f'median {spread.median():.2f}% p90 {spread.quantile(.9):.2f}% max {spread.max():.2f}%')
    avg = w.mean(1)
    fea = df.drop_duplicates('id').set_index('id').uz_fea.loc[w.index]
    e = (avg - fea) / fea * 100
    print(f'{tag} remesh-average |err| mean {e.abs().mean():.2f}% median {e.abs().median():.2f}%')


if __name__ == '__main__':
    main()
