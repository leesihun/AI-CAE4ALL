"""Retrospective: verification order that sends 'beats the training front' candidates to FEA last.

  python -B scripts/front_ordering.py      (run from paper/generative_design_optimization; after seeds_compare.py)

The search is unchanged. Only the ORDER in which top-k candidates go to FEA changes:
  plain   : predicted-feasible (uz_pred <= 0.25*(1+margin)) lightest first (the rule used so far)
  ordered : same list, but candidates with uz_pred / training_front(mass_pred) < THR go after all others
Training front = min FEA max|u_z| among the 2121 training shapes with mass <= m (data/train_ver_volume.csv),
so the ordering uses only data the surrogate was trained on. A run counts only while every candidate
the rule sends to FEA has an FEA result (we verified the first 12-24 of each run's +6% list).
Writes data/front_ordering.csv.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GG = ROOT.parents[1] / 'output/geometry_generation'
LIM, BASE, RHO = 0.25, 1.525043, 1.525043 / 341170.791295

t = pd.read_csv(ROOT / 'data/train_ver_volume.csv')
t['mass'] = t.volume * RHO
t = t.sort_values('mass')
fm, fu = t.mass.values, np.minimum.accumulate(t.abs_max_z.values)
front = lambda m: fu[np.searchsorted(fm, m, side='right') - 1]


def load(d):
    rank = pd.read_csv(d / 'ranking.csv').sort_values('mass_pred')
    fea = {}
    for p in (d / 'fea').glob('*.json'):
        r = json.load(open(p))
        if r.get('status') == 'ok' and r.get('abs_max_z') is not None:
            fea[p.stem.split('_', 1)[1]] = float(r['abs_max_z'])
    return rank, fea


runs = {}
v25 = pd.read_csv(ROOT / 'data/verification_table.csv')
v25 = v25[v25.status == 'ok']
runs[('base', 0)] = (v25.sort_values('mass_pred')[['id', 'mass_pred', 'uz_pred']], dict(zip(v25.id, v25.uz_fea)))
runs[('aug0', 0)] = load(GG / 'search_026_aug0_topk')
for s in range(1, 10):
    for m in ('base', 'aug0'):
        d = GG / f'search_027_{m}_s{s}_topk'
        if (d / 'fea').is_dir():
            runs[(m, s)] = load(d)


def first_pass(c, fea):
    for k, (_, r) in enumerate(c.iterrows(), 1):
        if r.id not in fea:
            return k, None, np.nan
        if fea[r.id] <= LIM:
            return k, r.id, r.mass_pred
    return len(c), None, np.nan


rows = []
for (m, s), (rank, fea) in sorted(runs.items()):
    for margin in (0.0, 0.05):
        c = rank[rank.uz_pred <= LIM * (1 + margin)].copy()
        c['ratio'] = c.uz_pred / c.mass_pred.map(front)
        for rule, thr in (('plain', None), ('ordered', 0.95), ('ordered', 1.0)):
            cc = c if thr is None else pd.concat([c[c.ratio >= thr], c[c.ratio < thr]])
            k, best, mass = first_pass(cc, fea)
            rows.append(dict(surrogate=m, opt_seed=s, margin=margin, rule=rule if thr is None else f'{rule}{thr}',
                             k=k, best=best, saving_pct=round((1 - mass / BASE) * 100, 1)))
R = pd.DataFrame(rows)
R.to_csv(ROOT / 'data/front_ordering.csv', index=False)
P = R.pivot_table(index=['surrogate', 'opt_seed', 'margin'], columns='rule', values=['k', 'saving_pct'], aggfunc='first')
print(P.to_string())
print(R.groupby(['margin', 'rule'])[['k', 'saving_pct']].agg(['mean', 'count']).round(1))

# ---- figure: FEA runs until the first pass, per search run (+5% margin)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 16, 'axes.labelsize': 18, 'xtick.labelsize': 14, 'ytick.labelsize': 15,
                     'legend.fontsize': 14, 'axes.spines.top': False, 'axes.spines.right': False})
D = R[R.margin == 0.05].copy()
D['run'] = D.surrogate.map({'base': 'base', 'aug0': 'aug'}) + ' s' + D.opt_seed.astype(str)
order = sorted(D.run.unique(), key=lambda r: (r.split()[0] != 'base', r))
x = {r: i for i, r in enumerate(order)}
fig, ax = plt.subplots(figsize=(11, 6))
STY = {'plain': ('#888888', 'o', 'lightest first (used so far)'),
       'ordered0.95': ('#e8871e', 's', 'ratio < 0.95 sent last'),
       'ordered1.0': ('#2a6fdb', 'D', 'ratio < 1.0 sent last')}
for rule, dx in (('plain', -0.2), ('ordered0.95', 0.0), ('ordered1.0', 0.2)):
    d = D[D.rule == rule]
    c, mk, lab = STY[rule]
    ax.scatter(d.run.map(x) + dx, d.k, s=130, color=c, marker=mk, zorder=3, label=f'{lab}: mean {d.k.mean():.1f}')
ax.set_xticks(range(len(order))); ax.set_xticklabels(order)
ax.set_ylabel('FEA runs until the first pass'); ax.set_ylim(0, D.k.max() + 4)
ax.legend(frameon=False, loc='upper left')
fig.tight_layout(); fig.savefig(ROOT / 'figures/front_ordering.png', dpi=200); plt.close(fig); print('saved front_ordering.png')
