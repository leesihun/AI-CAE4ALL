"""Table heldout (gdo case 1): per-shape scores of Orig / Remesh-size / Remesh-grid on the 423 held-out shapes.

  python heldout_table.py EVAL_DIR DATASET_DIR OUT_DIR

EVAL_DIR/<T0|T2|T3>/<variant>/infer/rollout_sample<sid>_steps1.h5 (run_eval.sh); variants orig, mc0.8, mc1.29,
mc1.6 (fixed files) and r1..r16 (fresh 0.8 mm grid offsets, DATASET_DIR/ex10_heldout_fresh08/).
Per shape and variant: predicted max|u_z| and max sigma_vM over the mesh nodes, against the FEA references
  u_z:   abs_max_uz_mm (full-volume FEA, same for every variant)
  sigma: max of the FEA nodal von Mises over the FEA boundary surface = max(mapped truth) / peak_retention
Writes OUT_DIR/heldout_rows.csv (long format), heldout_table.txt (both quantities), heldout_hist.png.
"""
import csv, sys
from pathlib import Path

import h5py
import numpy as np

TAGS = {'T0': 'Orig', 'T2': 'Remesh-size', 'T3': 'Remesh-grid'}
FIXED = {'orig': 'ex10_deepjeb_ver_infer.h5', 'mc0.8': 'ex10_deepjeb_ver_infer_mc0.8.h5',
         'mc1.29': 'ex10_deepjeb_ver_infer_mc1.29.h5', 'mc1.6': 'ex10_deepjeb_ver_infer_mc1.6.h5'}
NREP = 16
RS = (1, 2, 4, 8, 16)


def ds_path(ddir, v):
    return ddir / FIXED[v] if v in FIXED else ddir / 'ex10_heldout_fresh08' / f'ex10_deepjeb_ver_infer_mc0.8{v}.h5'


def score(ddir, edir, tag, v):
    rows = {}
    rd = edir / tag / v / 'infer'
    if not ds_path(ddir, v).exists() or not rd.exists():
        return rows
    with h5py.File(ds_path(ddir, v), 'r') as f:
        for sid in f['data'].keys():
            p = rd / f'rollout_sample{sid}_steps1.h5'
            if not p.exists():
                continue
            g = f['data'][sid]
            md = g['metadata'].attrs
            truth = g['nodal_data'][3:7, 0]
            with h5py.File(p, 'r') as r:
                pred = r['data'][sid]['nodal_data'][3:7, -1]
            rows[str(md['filename_id'])] = dict(
                uz_fea=float(md['abs_max_uz_mm']), uz_pred=float(np.abs(pred[2]).max()),
                vm_fea=float(truth[3].max() / md['peak_retention']), vm_pred=float(pred[3].max()),
                vmm_fea=float(truth[3].max()), vmm_pred=float(pred[3].max()))
    return rows


def err(pred, ref):
    e = (pred - ref) / ref * 100
    return np.abs(e).mean(), e.mean()


def main():
    edir, ddir, odir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    variants = list(FIXED) + [f'r{k}' for k in range(1, NREP + 1)]
    S = {(t, v): score(ddir, edir, t, v) for t in TAGS for v in variants}
    S = {k: s for k, s in S.items() if s}
    fresh = all((t, f'r{k}') in S for t in TAGS for k in range(1, NREP + 1))
    ids = sorted(set.intersection(*[set(s) for s in S.values()]))
    with open(odir / 'heldout_rows.csv', 'w', newline='') as fo:
        w = csv.writer(fo)
        w.writerow(['model', 'variant', 'id', 'uz_fea', 'uz_pred', 'vm_fea', 'vm_pred'])
        for (t, v), s in S.items():
            for i in ids:
                if i in s:
                    r = s[i]
                    w.writerow([TAGS[t], v, i, r['uz_fea'], r['uz_pred'], r['vm_fea'], r['vm_pred']])
    out = [f'{len(ids)} shapes present in every variant']
    hist = {}
    # uz, vm: against the FEA (same reference for every mesh); vmm: against the max of the truth mapped onto
    # that mesh, i.e. model error alone, without the peak the mesh itself loses.
    for q in ('uz', 'vm', 'vmm'):
        out.append(f'\n== {q}: MAE % (bias %) ==')
        out.append('variant'.ljust(22) + ''.join(TAGS[t].rjust(18) for t in TAGS))
        tab = {}
        for t in TAGS:
            for v in FIXED:
                ref_v = np.array([S[(t, v)][i][f'{q}_fea'] for i in ids])
                tab[(t, v)] = err(np.array([S[(t, v)][i][f'{q}_pred'] for i in ids]), ref_v)
            ref = np.array([S[(t, 'mc0.8')][i][f'{q}_fea'] for i in ids])
            e08 = (np.array([S[(t, 'mc0.8')][i][f'{q}_pred'] for i in ids]) - ref) / ref * 100
            spread = np.full(len(ids), np.nan)
            if fresh and q != 'vmm':
                P = np.array([[S[(t, f'r{k}')][i][f'{q}_pred'] for i in ids] for k in range(1, NREP + 1)])  # (16, n)
                for R in RS:
                    tab[(t, f'mean of R={R}')] = err(P[:R].mean(0), ref)
                spread = P.std(0) / ref * 100
                tab[(t, 'spread (median, %)')] = (np.median(spread), np.nan)
            hist[(q, t)] = (e08, spread)
        rows = list(FIXED) + ([f'mean of R={R}' for R in RS] + ['spread (median, %)'] if fresh and q != 'vmm' else [])
        for v in rows:
            cells = ''.join((f'{tab[(t, v)][0]:.2f}' + ('' if np.isnan(tab[(t, v)][1]) else f' ({tab[(t, v)][1]:+.2f})')).rjust(18)
                            for t in TAGS)
            out.append(v.ljust(22) + cells)
    txt = '\n'.join(out)
    (odir / 'heldout_table.txt').write_text(txt + '\n')
    print(txt)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    cols = {'T0': '#4C72B0', 'T2': '#DD8452', 'T3': '#55A868'}
    for row, q in enumerate(('uz', 'vm')):
        lab = r'$u_z$' if q == 'uz' else r'$\sigma_{vM,max}$'
        e_all = np.concatenate([hist[(q, t)][0] for t in TAGS])
        bins = np.linspace(np.percentile(e_all, 0.5), np.percentile(e_all, 99.5), 41)
        for t in TAGS:
            e = hist[(q, t)][0]
            ax[row, 0].hist(e, bins=bins, histtype='step', lw=1.6, color=cols[t], label=f'{TAGS[t]} (median {np.median(e):+.1f}%)')
        ax[row, 0].axvline(0, color='k', lw=0.8)
        ax[row, 0].set_xlabel(f'signed error of {lab} vs FEA, MC 0.8 mm mesh (%)')
        if fresh:
            s_all = np.concatenate([hist[(q, t)][1] for t in TAGS])
            sbins = np.linspace(0, np.percentile(s_all, 99.5), 41)
            for t in TAGS:
                s = hist[(q, t)][1]
                ax[row, 1].hist(s, bins=sbins, histtype='step', lw=1.6, color=cols[t], label=f'{TAGS[t]} (median {np.median(s):.2f}%)')
            ax[row, 1].set_xlabel(f'spread of {lab} over 16 fresh 0.8 mm offsets (std, % of FEA)')
        else:  # before the fresh offsets exist: model error alone (vs truth on that mesh) for the same quantity
            qq = 'uz' if q == 'uz' else 'vmm'
            for t in TAGS:
                ref = np.array([S[(t, 'mc0.8')][i][f'{qq}_fea'] for i in ids])
                e = (np.array([S[(t, 'mc0.8')][i][f'{qq}_pred'] for i in ids]) - ref) / ref * 100
                ax[row, 1].hist(e, bins=41, histtype='step', lw=1.6, color=cols[t], label=f'{TAGS[t]} (median {np.median(e):+.1f}%)')
            ax[row, 1].axvline(0, color='k', lw=0.8)
            ax[row, 1].set_xlabel(f'signed error of {lab} vs truth on the MC 0.8 mm mesh (%)')
        for a in ax[row]:
            a.set_ylabel('held-out geometries'); a.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(odir / 'heldout_hist.png', dpi=150)

    if fresh:  # paper figure fig:heldout: u_z only
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
        e_all = np.concatenate([hist[('uz', t)][0] for t in TAGS])
        bins = np.linspace(np.percentile(e_all, 0.5), np.percentile(e_all, 99.5), 41)
        s_all = np.concatenate([hist[('uz', t)][1] for t in TAGS])
        sbins = np.linspace(0, np.percentile(s_all, 99.5), 41)
        for t in TAGS:
            e, s = hist[('uz', t)]
            ax[0].hist(e, bins=bins, histtype='step', lw=1.6, color=cols[t], label=TAGS[t])
            ax[1].hist(s, bins=sbins, histtype='step', lw=1.6, color=cols[t], label=TAGS[t])
        ax[0].axvline(0, color='k', lw=0.8)
        ax[0].set_xlabel(r'Signed error of $u_z$, MC 0.8 mm (%)')
        ax[1].set_xlabel(r'Spread of $u_z$ over 16 offsets (%)')
        ax[0].set_ylabel('Geometries')
        ax[1].legend(fontsize=9, frameon=False)
        fig.tight_layout()
        fig.savefig(odir / 'heldout_uz.pdf')


if __name__ == '__main__':
    main()
