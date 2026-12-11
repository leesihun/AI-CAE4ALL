"""Analyses A and F on the 182 FEA-verified candidates (no new FEA, no new inference).

  python -B scripts/budget_and_decomp.py        (run from paper/generative_design_optimization)

A  error decomposition. Per candidate i, e_search = error on the search mesh, f_ij = error on fresh re-mesh j
   (9 re-meshes: 3 cell sizes x 3 grid offsets, data/cand_remesh_count.csv, the surrogate that picked i).
   shared c_i = mean_j f_ij (what every MC mesh of this geometry gets wrong);
   fresh-mesh noise = within-candidate std of f_ij;
   search-mesh deviation d_i = e_search - c_i (what only the mesh the optimizer searched on gets wrong).
F  fixed FEA budget. Same lightest-first lists as cand_remesh_score.py. With B analyses, verify the first B
   candidates the rule accepts and keep the lightest FEA-feasible one. Rules: search mesh, mean of 4 meshes,
   search mesh with rho < 1.0 deferred to the end.
Writes data/decomp_A.csv, data/budget_F.csv, figures/decomp_A.png, figures/budget_F.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GG = ROOT.parents[1] / 'output/geometry_generation'
LIM, BASE, MU = 0.25, 1.525043, 0.05

# ------------------------------------------------------------------ A
C = pd.read_csv(ROOT / 'data/cand_remesh_count.csv')
F9 = [c for c in C.columns if c.startswith('uz_h')]
assert len(F9) == 9, F9
fe = C[F9].sub(C.uz_fea, axis=0).div(C.uz_fea, axis=0) * 100
C['e_search'] = (C.uz_pred - C.uz_fea) / C.uz_fea * 100
C['shared'] = fe.mean(1)
C['fresh_sd'] = fe.std(1, ddof=1)
C['search_dev'] = C.e_search - C.shared
rows = []
for m, d in C.dropna(subset=['shared']).groupby('surrogate', sort=False):
    rows.append(dict(surrogate=m, n=len(d),
                     search_bias=d.e_search.mean(), search_abs=d.e_search.abs().mean(),
                     shared_bias=d.shared.mean(), shared_sd=d.shared.std(), shared_abs=d.shared.abs().mean(),
                     fresh_noise_sd=np.sqrt((d.fresh_sd ** 2).mean()),
                     search_dev_mean=d.search_dev.mean(), search_dev_sd=d.search_dev.std(),
                     avg9_abs=d.shared.abs().mean()))
A = pd.DataFrame(rows).round(2)
A.to_csv(ROOT / 'data/decomp_A.csv', index=False)
print('== A: error decomposition [% of FEA u_z]')
print(A.to_string(index=False))

plt.rcParams.update({'font.size': 16, 'axes.labelsize': 18, 'xtick.labelsize': 15, 'ytick.labelsize': 15,
                     'legend.fontsize': 13, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
bins = np.arange(-40, 20.1, 2)
for ax, (m, d) in zip(axs, C.dropna(subset=['shared']).groupby('surrogate', sort=False)):
    ax.hist(d.shared.clip(-39.9, 19.9), bins=bins, color='#9bb7e6',
            label=f'shared by all fresh meshes (mean {d.shared.mean():+.1f}%)')
    ax.hist(d.search_dev.clip(-39.9, 19.9), bins=bins, histtype='step', lw=3, color='#c0392b',
            label=f'search mesh only (mean {d.search_dev.mean():+.1f}%)')
    ax.axvline(0, color='k', lw=1); ax.set_title(m)
    ax.set_xlabel('error component [% of FEA $u_z$]'); ax.legend(frameon=False, loc='upper left')
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
axs[0].set_ylabel('designs')
fig.tight_layout(); fig.savefig(ROOT / 'figures/decomp_A.png', dpi=200); plt.close(fig)

# ------------------------------------------------------------------ F
E = pd.read_csv(ROOT / 'data/cand_remesh.csv')


def ranking(m, s):
    if m == 'base' and s == 0:
        v = pd.read_csv(ROOT / 'data/verification_table.csv')
        return v[v.status == 'ok'].sort_values('mass_pred')[['id', 'mass_pred', 'uz_pred']]
    d = GG / ('search_026_aug0_topk' if s == 0 else f'search_027_{m}_s{s}_topk')
    return pd.read_csv(d / 'ranking.csv').sort_values('mass_pred')[['id', 'mass_pred', 'uz_pred']]


def order(m, s, d, rule):
    """Candidate ids in verification order, or a trailing 'unverified' if the replay runs out of FEA labels."""
    fea, avg, rho = dict(zip(d.id, d.uz_fea)), dict(zip(d.id, d.uz_avg4)), dict(zip(d.id, d.ratio))
    first, last = [], []
    for r in ranking(m, s).itertuples():
        if r.uz_pred > LIM * 1.06:
            continue
        if r.id not in fea:
            (first if rule != 'defer rho<1.0' else last).append('unverified')
            break
        u = avg[r.id] if rule == 'mean of 4 meshes' else r.uz_pred
        if u > LIM * (1 + MU):
            continue
        (last if rule == 'defer rho<1.0' and rho[r.id] < 1.0 else first).append((r.id, r.mass_pred, fea[r.id]))
    return first + last


rows = []
for (m, s), d in E.groupby(['surrogate', 'opt_seed']):
    for rule in ('search mesh', 'mean of 4 meshes', 'defer rho<1.0'):
        seq = order(m, s, d, rule)
        for B in (1, 2, 3, 5, 10):
            best, censored = None, False
            for item in seq[:B]:
                if item == 'unverified':
                    censored = True; break
                if item[2] <= LIM and (best is None or item[1] < best):
                    best = item[1]
            rows.append(dict(surrogate=m, opt_seed=s, rule=rule, B=B, censored=censored and best is None,
                             found=best is not None,
                             saving_pct=round((1 - best / BASE) * 100, 1) if best is not None else np.nan))
Fd = pd.DataFrame(rows)
Fd.to_csv(ROOT / 'data/budget_F.csv', index=False)
S = Fd.groupby(['surrogate', 'rule', 'B']).agg(found=('found', 'sum'), runs=('found', 'size'),
                                                censored=('censored', 'sum'),
                                                saving_mean=('saving_pct', 'mean')).round(1)
print('\n== F: lightest FEA-feasible design within B analyses (5 seeds per surrogate, mu=0.05)')
print('   saving_mean averages only the seeds that found one; censored = replay ran out of FEA labels')
print(S.to_string())

# per-seed saving where 'not found' counts as 0 % saving (the baseline design is kept)
Fd['saving0'] = Fd.saving_pct.fillna(0.0)
P = Fd.groupby(['surrogate', 'rule', 'B']).saving0.mean().unstack('B').round(1)
print('\n== F: mean saving, a seed with no feasible design counts as 0 %')
print(P.to_string())

fig, axs = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
for ax, m in zip(axs, ('base', 'aug0')):
    for rule, c in zip(('search mesh', 'mean of 4 meshes', 'defer rho<1.0'), ('#9bb7e6', '#1d3f8f', '#e67e22')):
        y = P.loc[(m, rule)]
        ax.plot(y.index, y.values, 'o-', lw=2.5, color=c, label=rule)
    ax.set_title(m); ax.set_xlabel('FEA budget $B$'); ax.set_xticks([1, 2, 3, 5, 10])
    ax.legend(frameon=False, loc='lower right')
axs[0].set_ylabel('FEA-confirmed mass saving [%]\n(mean of 5 seeds, none found = 0)')
fig.tight_layout(); fig.savefig(ROOT / 'figures/budget_F.png', dpi=200); plt.close(fig)
print('saved figures/decomp_A.png, figures/budget_F.png')
