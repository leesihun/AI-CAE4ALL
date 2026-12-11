"""How many remeshes does remesh-averaged inference need?

  python -B scripts/cand_remesh_count.py EVAL_DIR IDS_DIR      (run from paper/generative_design_optimization)

Per FEA-verified search candidate: the search-mesh prediction (data/seeds_errors_front.csv) plus up to 9
remesh predictions (MC cell 0.8 / 1.29 / 1.6 mm x 3 grid offsets; cand_remesh.py --rep 0/1/2, inference by
cand_infer.sh / cand_infer_rep.sh), all from the surrogate that picked the candidate. For n = 0..9 remeshes
(random subsets, 200 draws), |err| vs FEA of the mean of [search mesh + n remeshes] and of [n remeshes only].
Also the top-k replay (lightest first, +5% margin) with feasibility judged by the mean of search mesh + 9.
Writes data/cand_remesh_count.csv and figures/cand_remesh_count.png.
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
TAGS = [f'h{h}' + (f'_r{r}' if r else '') for r in (0, 1, 2) for h in ('0.80', '1.29', '1.60')]

E = pd.read_csv(ROOT / 'data/seeds_errors_front.csv')
E['key'] = E.surrogate + '_s' + E.opt_seed.astype(str) + '_' + E.id
pred = {}
for model in ('base', 'aug0'):
    for t in TAGS:
        ids = pd.read_csv(IDS / f'cand_ids_{t}.csv')
        for sid, key in zip(ids.sid, ids.key):
            p = EV / model / t / 'infer' / f'rollout_sample{sid}_steps1.h5'
            if p.exists():
                with h5py.File(p, 'r') as r:
                    pred[(model, t, key)] = float(np.abs(r['data'][str(sid)]['nodal_data'][5, -1]).max())
for t in TAGS:
    E['uz_' + t] = [pred.get((m, t, k), np.nan) for m, k in zip(E.surrogate, E.key)]
R = ['uz_' + t for t in TAGS]
E = E[E[R].notna().all(1)].reset_index(drop=True)
print(f'{len(E)} candidates with all {len(TAGS)} remeshes')
E['uz_avg10'] = E[R + ['uz_pred']].mean(1)
E.to_csv(ROOT / 'data/cand_remesh_count.csv', index=False)

rng = np.random.default_rng(0)
rows = []
for m, d in E.groupby('surrogate', sort=False):
    P, S, F = d[R].to_numpy(), d.uz_pred.to_numpy(), d.uz_fea.to_numpy()
    for n in range(0, len(R) + 1):
        for with_search in (True, False):
            if n == 0 and not with_search:
                continue
            errs, bias = [], []
            for _ in range(200 if 0 < n < len(R) else 1):
                idx = rng.choice(len(R), n, replace=False)
                parts = [P[:, idx]] + ([S[:, None]] if with_search else [])
                u = np.concatenate(parts, 1).mean(1)
                e = (u - F) / F * 100
                errs.append(np.abs(e).mean()); bias.append(e.mean())
            rows.append(dict(surrogate=m, n_remesh=n, with_search=with_search,
                             abs_err=np.mean(errs), bias=np.mean(bias)))
C = pd.DataFrame(rows)
print(C.pivot_table(index='n_remesh', columns=['surrogate', 'with_search'], values='abs_err').round(2).to_string())
print(C.pivot_table(index='n_remesh', columns=['surrogate', 'with_search'], values='bias').round(2).to_string())

# ---- top-k replay with the 10-mesh mean (same list and stopping rule as cand_remesh_score.py)
GG = ROOT.parents[1] / 'output/geometry_generation'
LIM, BASE = 0.25, 1.525043


def ranking(m, s):
    if m == 'base' and s == 0:
        v = pd.read_csv(ROOT / 'data/verification_table.csv')
        return v[v.status == 'ok'].sort_values('mass_pred')[['id', 'mass_pred', 'uz_pred']]
    d = GG / ('search_026_aug0_topk' if s == 0 else f'search_027_{m}_s{s}_topk')
    return pd.read_csv(d / 'ranking.csv').sort_values('mass_pred')[['id', 'mass_pred', 'uz_pred']]


tk = []
for (m, s), d in E.groupby(['surrogate', 'opt_seed']):
    fea = dict(zip(d.id, d.uz_fea))
    cols = {'search mesh': dict(zip(d.id, d.uz_pred)),
            'mean of 4': dict(zip(d.id, d[R[:3] + ['uz_pred']].mean(1))),
            'mean of 10': dict(zip(d.id, d.uz_avg10))}
    for rule, val in cols.items():
        k, best, mass = 0, None, np.nan
        for r in ranking(m, s).itertuples():
            if r.uz_pred > LIM * 1.06:
                continue
            if r.id not in fea:
                best = 'unverified'; break
            if val[r.id] > LIM * 1.05:
                continue
            k += 1
            if fea[r.id] <= LIM:
                best, mass = r.id, r.mass_pred; break
        tk.append(dict(surrogate=m, opt_seed=s, rule=rule, k=k, best=best,
                       saving_pct=(1 - mass / BASE) * 100 if best not in (None, 'unverified') else np.nan))
T = pd.DataFrame(tk)
print(T.pivot_table(index=['surrogate', 'opt_seed'], columns='rule', values=['k', 'saving_pct'], aggfunc='first').round(1).to_string())
print(T.groupby(['surrogate', 'rule'])[['k', 'saving_pct']].mean().round(1))

# ---- figure: |err| vs number of remeshes averaged with the search mesh
plt.rcParams.update({'font.size': 16, 'axes.labelsize': 18, 'xtick.labelsize': 15, 'ytick.labelsize': 15,
                     'legend.fontsize': 14, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(10, 6))
for m, col, lab in (('base', '#8c8c8c', 'original surrogate'), ('aug0', '#1d3f8f', 'augmented surrogate')):
    c = C[(C.surrogate == m) & C.with_search].sort_values('n_remesh')
    ax.plot(c.n_remesh, c.abs_err, 'o-', color=col, lw=3, ms=8, label=lab)
ax.set_xlabel('remeshes averaged with the search-mesh prediction'); ax.set_ylabel('mean |error| on max|$u_z$| [%]')
ax.set_xticks(range(0, len(R) + 1)); ax.set_ylim(0, None)
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(ROOT / 'figures/cand_remesh_count.png', dpi=200); plt.close(fig)
print('saved cand_remesh_count.png')
