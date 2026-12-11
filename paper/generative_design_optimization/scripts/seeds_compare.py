"""CMA-ES seeds (opt_seed 0..N) x two surrogates (base, aug0): top-k FEA outcome and prediction error.

  python -B scripts/seeds_compare.py            (run from paper/generative_design_optimization)

opt_seed 0: base = search_025 (26 verified designs, data/verification_table.csv),
            aug0 = search_026_aug0_topk.  opt_seed >= 1: search_027_<surrogate>_s<seed>_topk (auto-detected).
kmax = 24 (seeds 3/4 were extended to 24 FEA-verified candidates).
All pulled local from aarl. Top-k rule as in topk_search026.py. Writes data/seeds_topk.csv,
data/seeds_errors.csv and two figures.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GG = ROOT.parents[1] / 'output/geometry_generation'
FIG = ROOT / 'figures'
LIM, BASE = 0.25, 1.525043
plt.rcParams.update({'font.size': 16, 'axes.labelsize': 18, 'xtick.labelsize': 15, 'ytick.labelsize': 15,
                     'legend.fontsize': 14, 'axes.spines.top': False, 'axes.spines.right': False,
                     'lines.linewidth': 2.2})
COL = {'base': '#e8871e', 'aug0': '#2a6fdb'}
LAB = {'base': 'base surrogate', 'aug0': 'mesh-augmented surrogate'}


def load_topk(d):
    rank = pd.read_csv(d / 'ranking.csv').sort_values('mass_pred')
    man = pd.read_csv(d / 'manifest.csv')
    fea = {}
    for p in (d / 'fea').glob('*.json'):
        r = json.load(open(p))
        if r.get('status') == 'ok' and r.get('abs_max_z') is not None:
            fea[p.stem.split('_', 1)[1]] = float(r['abs_max_z'])
    man['uz_fea'] = man.id.map(fea)
    return rank, man.dropna(subset=['uz_fea'])[['id', 'mass_pred', 'uz_pred', 'uz_fea']], fea


runs = {}
v25 = pd.read_csv(ROOT / 'data/verification_table.csv')
v25 = v25[v25.status == 'ok']
runs[('base', 0)] = (v25.sort_values('mass_pred'), v25[['id', 'mass_pred', 'uz_pred', 'uz_fea']],
                     dict(zip(v25.id, v25.uz_fea)))
runs[('aug0', 0)] = load_topk(GG / 'search_026_aug0_topk')
SEEDS = [0]
for s in range(1, 10):
    if all((GG / f'search_027_{m}_s{s}_topk/fea').is_dir() for m in ('base', 'aug0')):
        SEEDS.append(s)
        for m in ('base', 'aug0'):
            runs[(m, s)] = load_topk(GG / f'search_027_{m}_s{s}_topk')


def topk(cands, fea, margin, kmax=24):
    c = cands[cands.uz_pred <= LIM * (1 + margin)]
    for k, (_, r) in enumerate(c.head(kmax).iterrows(), 1):
        if r.id not in fea:
            return dict(k=k, best=None, mass=np.nan, note='unverified')
        if fea[r.id] <= LIM:
            return dict(k=k, best=r.id, mass=r.mass_pred, note='')
    return dict(k=min(kmax, len(c)), best=None, mass=np.nan, note='no pass')


rows, errs = [], []
for (m, s), (cands, ver, fea) in runs.items():
    for margin in (0.0, 0.05):
        rows.append(dict(surrogate=m, opt_seed=s, margin=margin, **topk(cands, fea, margin)))
    e = ver.assign(surrogate=m, opt_seed=s, err_pct=(ver.uz_pred - ver.uz_fea) / ver.uz_fea * 100)
    errs.append(e)
T = pd.DataFrame(rows)
T['saving_pct'] = ((1 - T.mass / BASE) * 100).round(1)
E = pd.concat(errs)
T.to_csv(ROOT / 'data/seeds_topk.csv', index=False)
E.to_csv(ROOT / 'data/seeds_errors.csv', index=False)
print(T.to_string(index=False))
print(E.groupby(['surrogate', 'opt_seed']).err_pct.agg(['count', 'mean', lambda x: x.abs().mean()]).round(1))
for m in ('base', 'aug0'):
    x = T[(T.surrogate == m) & (T.margin == 0.05)].saving_pct
    print(m, '+5% margin saving per seed', list(x), 'mean %.1f sd %.1f' % (x.mean(), x.std()))

# ---- figure 1: FEA-confirmed saving per seed (+5% margin)
fig, ax = plt.subplots(figsize=(9, 6))
for m, dx in (('base', -0.08), ('aug0', 0.08)):
    d = T[(T.surrogate == m) & (T.margin == 0.05)].sort_values('opt_seed')
    ax.scatter(d.opt_seed + dx, d.saving_pct, s=160, color=COL[m], zorder=3,
               label=f'{LAB[m]} (mean {d.saving_pct.mean():.1f}%)')
    ax.axhline(d.saving_pct.mean(), color=COL[m], lw=1.5, ls='--')
ax.set_xticks(SEEDS); ax.set_xticklabels([f'seed {s}' for s in SEEDS])
ax.set_xlim(-0.5, max(SEEDS) + 0.5); ax.set_ylim(min(14, T.saving_pct.min() - 1), max(27, T.saving_pct.max() + 1))
ax.set_ylabel('FEA-confirmed mass saving vs b000 [%]')
ax.legend(frameon=False, loc='upper left')
save_name = 'seeds_saving.png'
fig.tight_layout(); fig.savefig(FIG / save_name, dpi=200); plt.close(fig); print('saved', save_name)

# ---- figure 2: prediction error of the FEA-verified top candidates, pooled over seeds
fig, ax = plt.subplots(figsize=(9, 6))
bins = np.arange(-40, 16.1, 2)
for m in ('base', 'aug0'):
    e = E[E.surrogate == m].err_pct
    ax.hist(e.clip(-39.9, 15.9), bins=bins, color=COL[m], alpha=0.55 if m == 'base' else 0.65,
            label=f'{LAB[m]}\n(n={len(e)}, |err| {e.abs().mean():.1f}%)')
ax.axvline(0, color='k', lw=1); ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
ax.set_xlabel('HI-MGN error on max|$u_z$| vs FEA [%]'); ax.set_ylabel('designs')
ax.legend(frameon=False, loc='upper left')
fig.tight_layout(); fig.savefig(FIG / 'seeds_error_hist.png', dpi=200); plt.close(fig); print('saved seeds_error_hist.png')
