"""pandas-free per-shape scorer (runs on aarl's mgn310 env, numpy + h5py only).

  python score_rows.py TAG OUT.csv VARIANT=INFER_H5:ROLLOUT_DIR [...]

Writes the same rows as score_mesh_sensitivity.py (model, variant, id, parent, uz_fea, uz_mesh, uz_pred,
l2_uz, l2_vm, err_pct); summarize locally with summarize_mesh_sens.py.
"""
import csv
import sys
from pathlib import Path

import h5py
import numpy as np

tag, out = sys.argv[1], sys.argv[2]
cols = ['model', 'variant', 'id', 'parent', 'uz_fea', 'uz_mesh', 'uz_pred', 'l2_uz', 'l2_vm', 'err_pct']
with open(out, 'w', newline='') as fo:
    w = csv.writer(fo)
    w.writerow(cols)
    for spec in sys.argv[3:]:
        variant, rest = spec.split('=', 1)
        h5, rd = rest.rsplit(':', 1)
        with h5py.File(h5, 'r') as f:
            for sid in f['data'].keys():
                p = Path(rd) / f'rollout_sample{sid}_steps1.h5'
                if not p.exists():
                    continue
                g = f['data'][sid]
                md = g['metadata'].attrs
                truth = g['nodal_data'][3:7, 0]
                with h5py.File(p, 'r') as r:
                    pred = r['data'][sid]['nodal_data'][3:7, -1]
                uz_fea = float(md['abs_max_uz_mm'])
                uz_pred = float(np.abs(pred[2]).max())
                w.writerow([tag, variant, str(md['filename_id']), str(md['parent']), uz_fea,
                            float(np.abs(truth[2]).max()), uz_pred,
                            float(np.linalg.norm(pred[2] - truth[2]) / np.linalg.norm(truth[2])),
                            float(np.linalg.norm(pred[3] - truth[3]) / np.linalg.norm(truth[3])),
                            (uz_pred - uz_fea) / uz_fea * 100])
