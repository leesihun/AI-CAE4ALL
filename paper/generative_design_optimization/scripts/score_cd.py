"""Per-vehicle C_D of a case-2 surrogate rollout against the labels (numpy + h5py only).

    python -B score_cd.py TAG OUT.csv INFER_H5 ROLLOUT_DIR

The integral is the one the dataset was built with (dnpp_car.cd_graph): over the stored outward
triangles, F_x = -sum_f A_f n_f,x mean_f(Cp) - sum_f |A_f| mean_f(Cf_x), divided by the vehicle's
own frontal area (C_D as labelled) and by the reference vehicle's 2.346 m^2 (C_D at fixed area,
the design objective). Rows 3:7 of nodal_data are Cp, Cf_x, Cf_y, Cf_z (already divided by q).

Columns: model, id, family, cd_label, cd_node (truth fields on this mesh), cd_pred,
cd_pred_fixed, cd_node_fixed, err_label_pct, err_node_pct, l2_cp, l2_cfx.
"""
import csv
import sys
from pathlib import Path

import h5py
import numpy as np

A_REF = 2.346


def fx_coeff(V, F, cp, cfx):
    nA = 0.5 * np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return float(-(cp[F].mean(1) * nA[:, 0]).sum() - (cfx[F].mean(1) * np.linalg.norm(nA, axis=1)).sum())


def main(tag, out, h5, rd):
    cols = ['model', 'id', 'family', 'cd_label', 'cd_node', 'cd_pred', 'cd_pred_fixed', 'cd_node_fixed',
            'err_label_pct', 'err_node_pct', 'l2_cp', 'l2_cfx']
    n = 0
    with open(out, 'w', newline='') as fo, h5py.File(h5, 'r') as f:
        w = csv.writer(fo)
        w.writerow(cols)
        for sid in f['data'].keys():
            p = Path(rd) / f'rollout_sample{sid}_steps1.h5'
            if not p.exists():
                continue
            g = f['data'][sid]
            md = g['metadata'].attrs
            nd = g['nodal_data']
            V = nd[0:3, 0].T.astype(np.float64)
            F = g['mesh_face'][()].T.astype(np.int64)
            truth = nd[3:7, 0].astype(np.float64)
            with h5py.File(p, 'r') as r:
                pred = r['data'][sid]['nodal_data'][3:7, -1].astype(np.float64)
            af = float(md['frontal_area'])
            ft, fp = fx_coeff(V, F, truth[0], truth[1]), fx_coeff(V, F, pred[0], pred[1])
            lab = float(md['cd_label'])
            w.writerow([tag, str(md['filename_id']), str(md['family']), lab, ft / af, fp / af,
                        fp / A_REF, ft / A_REF, (fp / af / lab - 1) * 100, (fp / ft - 1) * 100,
                        float(np.linalg.norm(pred[0] - truth[0]) / np.linalg.norm(truth[0])),
                        float(np.linalg.norm(pred[1] - truth[1]) / np.linalg.norm(truth[1]))])
            n += 1
    print(f'{tag}: {n} vehicles -> {out}')


if __name__ == '__main__':
    main(*sys.argv[1:5])
