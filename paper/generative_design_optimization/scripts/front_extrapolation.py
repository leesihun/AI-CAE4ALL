"""Why the surrogate fails on some seeds: prediction error vs how far the prediction beats the training front.

  python -B scripts/front_extrapolation.py      (run from paper/generative_design_optimization; after seeds_compare.py)

Training front: for a design of mass m, the smallest FEA max|u_z| among the 2121 training shapes
(DeepJEB vertical, data/train_ver_volume.csv, pulled from aarl /data/Lee/deepjeb_ver_fea/prod/*.json)
with mass <= m. Mass = volume * rho, rho from b000 (1.525043 kg / 341170.79 mm^3).
ratio = uz_pred / front(m_pred): < 1 means the surrogate claims a design stiffer than any training shape
of equal or lower mass. Reads data/seeds_errors.csv, writes figures/front_extrapolation.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RHO = 1.525043 / 341170.791295
plt.rcParams.update({'font.size': 16, 'axes.labelsize': 18, 'xtick.labelsize': 15, 'ytick.labelsize': 15,
                     'legend.fontsize': 14, 'axes.spines.top': False, 'axes.spines.right': False})
COL = {'base': '#e8871e', 'aug0': '#2a6fdb'}
LAB = {'base': 'base surrogate', 'aug0': 'mesh-augmented surrogate'}

t = pd.read_csv(ROOT / 'data/train_ver_volume.csv')
t['mass'] = t.volume * RHO
t = t.sort_values('mass')
fm, fu = t.mass.values, np.minimum.accumulate(t.abs_max_z.values)


def front(m):
    i = np.searchsorted(fm, m, side='right') - 1
    return fu[i] if i >= 0 else np.nan


E = pd.read_csv(ROOT / 'data/seeds_errors.csv')
E['ratio'] = E.uz_pred / E.mass_pred.map(front)
E.to_csv(ROOT / 'data/seeds_errors_front.csv', index=False)
for m in ('base', 'aug0'):
    d = E[E.surrogate == m]
    print(m, 'n', len(d), 'corr(ratio, err) %.2f' % np.corrcoef(d.ratio, d.err_pct)[0, 1])
    for lo, hi in ((0, 0.95), (0.95, 1.05), (1.05, 9)):
        s = d[(d.ratio >= lo) & (d.ratio < hi)]
        print(f'   ratio [{lo},{hi}) n={len(s)} bias {s.err_pct.mean():+.1f}% |err| {s.err_pct.abs().mean():.1f}%')

fig, ax = plt.subplots(figsize=(9, 6.5))
for m in ('base', 'aug0'):
    d = E[E.surrogate == m]
    ax.scatter(d.ratio, d.err_pct, s=60, color=COL[m], alpha=0.75, label=LAB[m])
ax.axhline(0, color='k', lw=1); ax.axvline(1, color='0.4', lw=1, ls='--')
ax.text(0.99, ax.get_ylim()[1] - 1, '← claims to beat\n    training front', ha='right', va='top', fontsize=14)
ax.set_xlabel('predicted max|$u_z$| / best training shape of equal or lower mass')
ax.set_ylabel('HI-MGN error vs FEA [%]')
ax.legend(frameon=False, loc='lower right')
fig.tight_layout(); fig.savefig(ROOT / 'figures/front_extrapolation.png', dpi=200); plt.close(fig)
print('saved front_extrapolation.png')
