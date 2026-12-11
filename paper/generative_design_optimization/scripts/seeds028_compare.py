"""2x2: {base, aug0} x {search-mesh objective (search_027), remesh-average objective (search_028)}.

  python -B scripts/seeds028_compare.py     (from paper/generative_design_optimization)

027: opt_seed 0 = search_025 (base) / search_026 (aug0); seeds 1..4 = search_027_<m>_s<s>_topk.
028: search_028_<m>_s<s>_topk for seeds 0..4 (FEA pulled from aarl fea_028/<run>/out).
Top-k rule: candidates with uz_pred <= 0.25*(1+margin), ranked by predicted mass, FEA in order,
first FEA-pass defines k and mass. Margins +5% and +6%. If no verified candidate passes, the seed is
reported as "no pass / unverified" (the mass saving is then NaN and excluded from the mean; n is given).
Writes data/seeds028_topk.csv, data/seeds028_errors.csv, figures/seeds028_*.png.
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
                     'legend.fontsize': 13, 'axes.spines.top': False, 'axes.spines.right': False,
                     'lines.linewidth': 2.2})
COL = {'base': '#e8871e', 'aug0': '#2a6fdb'}
OBJ = {'027': 'search mesh', '028': 'remesh average'}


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
runs[('027', 'base', 0)] = (v25.sort_values('mass_pred'), v25[['id', 'mass_pred', 'uz_pred', 'uz_fea']],
                            dict(zip(v25.id, v25.uz_fea)))
runs[('027', 'aug0', 0)] = load_topk(GG / 'search_026_aug0_topk')
for s in range(1, 5):
    for m in ('base', 'aug0'):
        runs[('027', m, s)] = load_topk(GG / f'search_027_{m}_s{s}_topk')
for s in range(5):
    for m in ('base', 'aug0'):
        runs[('028', m, s)] = load_topk(GG / f'search_028_{m}_s{s}_topk')


def topk(cands, fea, margin, kmax=24):
    c = cands[cands.uz_pred <= LIM * (1 + margin)]
    for k, (_, r) in enumerate(c.head(kmax).iterrows(), 1):
        if r.id not in fea:
            return dict(k=k, best=None, mass=np.nan, note='unverified')
        if fea[r.id] <= LIM:
            return dict(k=k, best=r.id, mass=r.mass_pred, note='')
    return dict(k=min(kmax, len(c)), best=None, mass=np.nan, note='no pass')


rows, errs = [], []
for (o, m, s), (cands, ver, fea) in runs.items():
    for margin in (0.05, 0.06):
        rows.append(dict(objective=o, surrogate=m, opt_seed=s, margin=margin, n_fea=len(fea),
                         **topk(cands, fea, margin)))
    errs.append(ver.assign(objective=o, surrogate=m, opt_seed=s,
                           err_pct=(ver.uz_pred - ver.uz_fea) / ver.uz_fea * 100))
T = pd.DataFrame(rows)
T['saving_pct'] = ((1 - T.mass / BASE) * 100).round(1)
E = pd.concat(errs)
T.to_csv(ROOT / 'data/seeds028_topk.csv', index=False)
E.to_csv(ROOT / 'data/seeds028_errors.csv', index=False)

pd.set_option('display.width', 200)
print(T[T.margin == 0.05].to_string(index=False))
print()
summ = []
for margin in (0.05, 0.06):
    for o in ('027', '028'):
        for m in ('base', 'aug0'):
            x = T[(T.objective == o) & (T.surrogate == m) & (T.margin == margin)]
            e = E[(E.objective == o) & (E.surrogate == m)]
            ok = x.dropna(subset=['saving_pct'])
            summ.append(dict(margin=margin, objective=o, surrogate=m, seeds=len(x), n_pass=len(ok),
                             k_mean=x.k.mean(), k_median=x.k.median(),
                             saving_mean=ok.saving_pct.mean(), saving_sd=ok.saving_pct.std(),
                             n_cand=len(e), abs_err=e.err_pct.abs().mean(), bias=e.err_pct.mean(),
                             err_med=e.err_pct.median()))
S = pd.DataFrame(summ)
S.to_csv(ROOT / 'data/seeds028_summary.csv', index=False)
print(S.round(2).to_string(index=False))

# ---- figures: per-seed saving (+5%) and error histograms (per-run, per-surrogate)
fig, axs = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
for ax, o in zip(axs, ('027', '028')):
    for m, dx in (('base', -0.08), ('aug0', 0.08)):
        d = T[(T.objective == o) & (T.surrogate == m) & (T.margin == 0.05)].sort_values('opt_seed')
        ax.scatter(d.opt_seed + dx, d.saving_pct, s=150, color=COL[m], zorder=3,
                   label=f'{m} (mean {d.saving_pct.mean():.1f}%, n={d.saving_pct.notna().sum()})')
        ax.axhline(d.saving_pct.mean(), color=COL[m], lw=1.4, ls='--')
        for _, r in d[d.saving_pct.isna()].iterrows():
            ax.scatter(r.opt_seed + dx, 14.3, marker='x', s=120, color=COL[m])
    ax.set_title(f'objective: {OBJ[o]}')
    ax.set_xticks(range(5)); ax.set_xticklabels([f'seed {s}' for s in range(5)])
    ax.legend(frameon=False, loc='upper left')
axs[0].set_ylabel('FEA-confirmed mass saving [%]  (x = no pass)')
fig.tight_layout(); fig.savefig(FIG / 'seeds028_saving.png', dpi=200); plt.close(fig)

fig, axs = plt.subplots(2, 2, figsize=(16, 10), sharex=True)
bins = np.arange(-40, 16.1, 2)
for i, o in enumerate(('027', '028')):
    for j, m in enumerate(('base', 'aug0')):
        e = E[(E.objective == o) & (E.surrogate == m)].err_pct
        ax = axs[i, j]
        ax.hist(e.clip(-39.9, 15.9), bins=bins, color=COL[m], alpha=0.75)
        ax.axvline(0, color='k', lw=1)
        ax.set_title(f'{m} / {OBJ[o]}: n={len(e)}, |err| {e.abs().mean():.1f}%, bias {e.mean():+.1f}%', fontsize=15)
for ax in axs[1]:
    ax.set_xlabel('HI-MGN error on max|$u_z$| vs FEA [%]')
for ax in axs[:, 0]:
    ax.set_ylabel('designs')
fig.tight_layout(); fig.savefig(FIG / 'seeds028_error_hist.png', dpi=200); plt.close(fig)
print('saved figures')
