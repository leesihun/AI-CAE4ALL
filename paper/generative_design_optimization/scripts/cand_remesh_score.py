"""Remesh-averaged HI-MGN prediction on the FEA-verified search candidates.

  python -B scripts/cand_remesh_score.py EVAL_DIR IDS_DIR      (run from paper/generative_design_optimization)

EVAL_DIR/<model>/h<h>/infer/rollout_sample<sid>_steps1.h5 (cand_infer.sh, pulled from aarl),
IDS_DIR/cand_ids_h<h>.csv (cand_remesh.py). Per candidate: the search-time prediction (search MC256 mesh,
data/seeds_errors_front.csv) and the predictions on three remeshes, from the surrogate that picked it.
Compares |err| vs FEA of: search mesh only, mean of 3 remeshes, mean of all 4. Writes
data/cand_remesh.csv and figures/cand_remesh.png.
"""
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EV, IDS = Path(sys.argv[1]), Path(sys.argv[2])
HS = ('0.80', '1.29', '1.60')

E = pd.read_csv(ROOT / 'data/seeds_errors_front.csv')
E['key'] = E.surrogate + '_s' + E.opt_seed.astype(str) + '_' + E.id
pred = {}
for model in ('base', 'aug0'):
    for h in HS:
        ids = pd.read_csv(IDS / f'cand_ids_h{h}.csv')
        for sid, key in zip(ids.sid, ids.key):
            p = EV / model / f'h{h}' / 'infer' / f'rollout_sample{sid}_steps1.h5'
            if p.exists():
                with h5py.File(p, 'r') as r:
                    pred[(model, h, key)] = float(np.abs(r['data'][str(sid)]['nodal_data'][5, -1]).max())
for h in HS:
    E[f'uz_h{h}'] = [pred.get((m, h, k), np.nan) for m, k in zip(E.surrogate, E.key)]
    E[f'uz_other_h{h}'] = [pred.get(('aug0' if m == 'base' else 'base', h, k), np.nan) for m, k in zip(E.surrogate, E.key)]
R = [f'uz_h{h}' for h in HS]
E['uz_avg3'] = E[R].mean(1)
E['uz_avg4'] = E[R + ['uz_pred']].mean(1)
for c in ['uz_pred'] + R + ['uz_avg3', 'uz_avg4']:
    E['err_' + c] = (E[c] - E.uz_fea) / E.uz_fea * 100
E.to_csv(ROOT / 'data/cand_remesh.csv', index=False)

E['bin'] = pd.cut(E.ratio, [0, 0.95, 1.05, 9], right=False, labels=['<0.95', '0.95-1.05', '>=1.05'])
for m, d in E.groupby('surrogate', sort=False):
    print(f'== {m} (n={len(d)}, with remesh {d.uz_avg3.notna().sum()})')
    for c in ['uz_pred'] + R + ['uz_avg3', 'uz_avg4']:
        e = d['err_' + c].dropna()
        by = d.groupby('bin', observed=True)['err_' + c].agg(lambda x: f'{x.mean():+.1f} ({x.abs().mean():.1f})')
        print(f'  {c:10s} bias {e.mean():+5.1f}  |err| {e.abs().mean():4.1f}   ' + '  '.join(f'{b}: {v}' for b, v in by.items()))
    s = (d[R + ['uz_pred']].max(1) - d[R + ['uz_pred']].min(1)) / d[R + ['uz_pred']].mean(1) * 100
    print(f'  spread over 4 meshes: mean {s.mean():.1f}%  corr(spread, |err search|) {np.corrcoef(s, d.err_uz_pred.abs())[0, 1]:.2f}')

# ---- retrospective top-k: same lightest-first list, feasibility judged by the 4-mesh mean instead of the search mesh
import json
GG = ROOT.parents[1] / 'output/geometry_generation'
LIM, BASE = 0.25, 1.525043


def ranking(m, s):
    if m == 'base' and s == 0:
        v = pd.read_csv(ROOT / 'data/verification_table.csv')
        return v[v.status == 'ok'].sort_values('mass_pred')[['id', 'mass_pred', 'uz_pred']]
    d = GG / ('search_026_aug0_topk' if s == 0 else f'search_027_{m}_s{s}_topk')
    return pd.read_csv(d / 'ranking.csv').sort_values('mass_pred')[['id', 'mass_pred', 'uz_pred']]


rows = []
for (m, s), d in E.groupby(['surrogate', 'opt_seed']):
    fea, avg = dict(zip(d.id, d.uz_fea)), dict(zip(d.id, d.uz_avg4))
    rank = ranking(m, s)
    for margin in (0.0, 0.05):
        for rule in ('search mesh', 'mean of 4 meshes'):
            k, best = 0, None
            for r in rank.itertuples():
                if r.uz_pred > LIM * 1.06:          # outside the exported list
                    continue
                if r.id not in fea:                 # not verified: the replay cannot go further
                    best = 'unverified'; break
                u = r.uz_pred if rule == 'search mesh' else avg[r.id]
                if u > LIM * (1 + margin):
                    continue
                k += 1
                if fea[r.id] <= LIM:
                    best = r.id; mass = r.mass_pred; break
            rows.append(dict(surrogate=m, opt_seed=s, margin=margin, rule=rule, k=k, best=best,
                             saving_pct=round((1 - mass / BASE) * 100, 1) if best not in (None, 'unverified') else np.nan))
T = pd.DataFrame(rows)
T.to_csv(ROOT / 'data/cand_remesh_topk.csv', index=False)
print(T.pivot_table(index=['surrogate', 'opt_seed', 'margin'], columns='rule', values=['k', 'saving_pct'], aggfunc='first').to_string())
print(T.groupby(['surrogate', 'margin', 'rule'])[['k', 'saving_pct']].agg(['mean', 'count']).round(1))

# ---- figure: |err| of search-mesh prediction vs remesh average, per surrogate (histograms)
plt.rcParams.update({'font.size': 16, 'axes.labelsize': 18, 'xtick.labelsize': 15, 'ytick.labelsize': 15,
                     'legend.fontsize': 14, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(10, 6))
bins = np.arange(-40, 16.1, 2)
d = E[E.surrogate == 'aug0']          # base: no gain from averaging (table in PROGRESS.md)
e = d.err_uz_pred.dropna()
ax.hist(e.clip(-39.9, 15.9), bins=bins, color='#9bb7e6', label=f'search mesh only (|err| {e.abs().mean():.1f}%)')
e = d.err_uz_avg4.dropna()
ax.hist(e.clip(-39.9, 15.9), bins=bins, histtype='step', lw=3, color='#1d3f8f',
        label=f'mean over search mesh + 3 remeshes (|err| {e.abs().mean():.1f}%)')
ax.axvline(0, color='k', lw=1); ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
ax.set_xlabel('HI-MGN error on max|$u_z$| vs FEA [%]'); ax.set_ylabel('designs')
ax.legend(frameon=False, loc='upper left')
fig.tight_layout(); fig.savefig(ROOT / 'figures/cand_remesh.png', dpi=200); plt.close(fig); print('saved cand_remesh.png')
