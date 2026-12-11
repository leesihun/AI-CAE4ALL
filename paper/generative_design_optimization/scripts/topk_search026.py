"""search_026_aug0 (aug0 surrogate) vs search_025 (base surrogate): top-k FEA verification.

  python -B scripts/topk_search026.py            (run from paper/generative_design_optimization)

Reads (all pulled local from aarl):
  output/geometry_generation/search_026_aug0/history.json
  output/geometry_generation/search_026_aug0_topk/{ranking.csv,manifest.csv}
  output/geometry_generation/search_026_aug0_topk/fea/<rank>_<id>.json   (verif3 out, key abs_max_z)
Writes data/search026_topk.csv, data/topk_protocol_026.csv and three figures.

Top-k rule: candidates with predicted max|u_z| <= 0.25 * (1 + margin), lightest first; verify the
first k by FEA, keep the lightest that passes. A k is reported only while every one of its first k
candidates has an FEA result (the export verified the first 12 of the +5% list).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
GG = REPO / 'output/geometry_generation'
FIG = ROOT / 'figures'
LIM, BASE = 0.25, 1.525043
plt.rcParams.update({'font.size': 16, 'axes.labelsize': 18, 'xtick.labelsize': 15, 'ytick.labelsize': 15,
                     'legend.fontsize': 14, 'axes.spines.top': False, 'axes.spines.right': False,
                     'lines.linewidth': 2.2})
BLUE, ORANGE, RED, GREY = '#2a6fdb', '#e8871e', '#c8102e', '0.6'


def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / name, dpi=200); plt.close(fig); print('saved', FIG / name)


# ---- FEA results of the exported top-k
T = GG / 'search_026_aug0_topk'
man = pd.read_csv(T / 'manifest.csv')
man['rank_file'] = np.arange(1, len(man) + 1)
fea = {}
for p in sorted((T / 'fea').glob('*.json')):
    r = json.load(open(p))
    if r.get('status') == 'ok' and r.get('abs_max_z') is not None:
        fea[p.stem.split('_', 1)[1]] = float(r['abs_max_z'])
man['uz_fea'] = man.id.map(fea)
man['err_pct'] = (man.uz_pred - man.uz_fea) / man.uz_fea * 100
man['pass_pred'] = man.uz_pred <= LIM
man['pass_fea'] = man.uz_fea <= LIM
man.to_csv(ROOT / 'data/search026_topk.csv', index=False)
print(man[['rank_file', 'id', 'mass_pred', 'uz_pred', 'uz_fea', 'err_pct', 'pass_pred', 'pass_fea']].to_string())

# ---- top-k rule per margin (search_026, aug0) next to search_025 (base, 26 verified designs)
rank = pd.read_csv(T / 'ranking.csv').sort_values('mass_pred')
rows = []


def protocol(cands, uz_fea, tag, margin, kmax=12):
    c = cands[cands.uz_pred <= LIM * (1 + margin)].reset_index(drop=True)
    for k in range(1, kmax + 1):
        if k > len(c) or c.id.iloc[:k].map(uz_fea).isna().any():
            break
        first = c.iloc[:k].copy(); first['uz_fea'] = first.id.map(uz_fea)
        ok = first[first.uz_fea <= LIM]
        b = ok.iloc[0] if len(ok) else None
        rows.append(dict(search=tag, margin=margin, k=k, tried=','.join(first.id),
                         best=None if b is None else b.id,
                         mass=None if b is None else round(b.mass_pred, 3),
                         saving_pct=None if b is None else round((1 - b.mass_pred / BASE) * 100, 1)))


for m in (0.0, 0.02, 0.05):
    protocol(rank, fea, 'search_026 (aug0)', m)
v25 = pd.read_csv(ROOT / 'data/verification_table.csv')
v25 = v25[v25.status == 'ok']
fea25 = dict(zip(v25.id, v25.uz_fea))
for m in (0.0, 0.027, 0.057):
    protocol(v25.sort_values('mass_pred'), fea25, 'search_025 (base)', m)
P = pd.DataFrame(rows)
P.to_csv(ROOT / 'data/topk_protocol_026.csv', index=False)
print(P.to_string(index=False))

# ---- figure 1: best FEA-confirmed mass vs number of FEA runs
fig, ax = plt.subplots(figsize=(9, 6))
styles = {('search_025 (base)', 0.0): (ORANGE, ':', 'base surrogate, no margin'),
          ('search_025 (base)', 0.057): (ORANGE, '-', 'base surrogate, +5.7% margin'),
          ('search_026 (aug0)', 0.0): (BLUE, ':', 'mesh-augmented, no margin'),
          ('search_026 (aug0)', 0.05): (BLUE, '-', 'mesh-augmented, +5% margin')}
for (tag, m), (c, ls, lab) in styles.items():
    d = P[(P.search == tag) & (P.margin == m)]
    if len(d):
        ax.step(d.k, d.mass.astype(float), where='post', color=c, ls=ls, label=lab, marker='o', ms=6)
ax.axhline(BASE, color='k', lw=1, ls='--')
ax.text(1, BASE + 0.005, 'baseline b000', va='bottom', fontsize=14)
ax.set_ylim(1.18, 1.55); ax.set_xticks(range(1, 13))
ax.set_xlabel('FEA runs (k)'); ax.set_ylabel('lightest FEA-feasible mass [kg]')
ax.legend(frameon=False, loc='center right', bbox_to_anchor=(1.0, 0.62))
save(fig, 'topk_curve_025_vs_026.png')

# ---- figure 2: search_026 top-k, predicted vs FEA max|u_z|, lightest first
fig, ax = plt.subplots(figsize=(9, 6.5))
d = man.dropna(subset=['uz_fea'])
for _, r in d.iterrows():
    ax.annotate('', xy=(r.mass_pred, r.uz_fea), xytext=(r.mass_pred, r.uz_pred),
                arrowprops=dict(arrowstyle='->', color='0.55', lw=1))
ax.scatter(d.mass_pred, d.uz_pred, s=70, facecolor='none', edgecolor=BLUE, lw=1.6, label='HI-MGN (aug0)')
ax.scatter(d.mass_pred, d.uz_fea, s=55, color=ORANGE, label='FEA')
ax.axhline(LIM, color=RED, lw=1.2, ls='--')
ax.set_xlabel('mass [kg]'); ax.set_ylabel('max|$u_z$| [mm]')
ax.legend(frameon=False, loc='upper right')
save(fig, 'search026_topk_front.png')

# ---- figure 3: search convergence, best predicted-feasible mass vs evaluation
fig, ax = plt.subplots(figsize=(9, 6))
for tag, c in (('search_025', ORANGE), ('search_026_aug0', BLUE)):
    h = json.load(open(GG / tag / 'history.json'))
    ev = h['baseline'] + h['search']
    m = np.array([(e.get('fea') or {}).get('mass', np.inf) if (e.get('penalty') or {}).get('feasible') else np.inf
                  for e in ev])
    ax.step(np.arange(1, len(m) + 1), np.minimum.accumulate(m), where='post', color=c,
            label='base surrogate' if tag == 'search_025' else 'mesh-augmented surrogate')
ax.axvline(24.5, color='k', lw=1, ls=':')
ax.set_xlabel('evaluation'); ax.set_ylabel('best predicted-feasible mass [kg]')
ax.legend(frameon=False, loc='upper right')
save(fig, 'search_convergence_025_vs_026.png')
