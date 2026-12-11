"""DrivAer MC-resolution study: C_D vs the marching-cubes grid of the GT-SDF shell, two cars, four mesh offsets.

  python -B scripts/drivaer_mc_resolution.py      (run from paper/generative_design_optimization)

Reads data/drivaer_mc_study_raw.tsv (copy of aarl /data/Lee/drivaer_cfd/work/pilot/results.tsv).
Writes data/drivaer_mc_study.csv and figures/drivaer_mc_resolution.png.
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OFFS = {'': '(0,0)', 'y': '(0,1.3)', 'c': '(1.1,1.9)', 'd': '(1.7,0)'}
MCS = (384, 512, 768, 1024, 2048)
CELL_MM = {384: 13, 512: 10, 768: 6.4, 1024: 5, 2048: 2.5}

rows = []
for line in open(ROOT / 'data/drivaer_mc_study_raw.tsv'):
    f = line.rstrip('\n').split('\t')
    if len(f) < 6:
        continue
    cd = re.search(r'Cd forceCoeffs ([\d.]+)', f[-1])
    nodes = re.search(r'-> ([\d,]+) nodes', f[-1])
    m = re.fullmatch(r'(f4)?mc?(\d+)([ycd]?)', f[1])   # mc512, m1024y, f4m2048, ...
    if not cd or not m:
        continue
    rows.append(dict(car=f'run {f[0]}', fine=4 if m.group(1) else 3, mc=int(m.group(2)),
                     offset=OFFS[m.group(3)], cd=float(cd.group(1)),
                     nodes=int(nodes.group(1).replace(',', '')), solve_s=int(f[4])))
# run 3 MC384 offsets came from the first pilot under other tags (mcs2, mcs3) or another log; values as in PROGRESS.md
for off, v in {'(0,1.3)': 0.3168, '(1.1,1.9)': 0.3298, '(1.7,0)': 0.3283}.items():
    rows.append(dict(car='run 3', fine=3, mc=384, offset=off, cd=v, nodes=np.nan, solve_s=np.nan))
D = pd.DataFrame(rows).drop_duplicates(['car', 'fine', 'mc', 'offset'])
D.to_csv(ROOT / 'data/drivaer_mc_study.csv', index=False)

S = (D[D.fine == 3].groupby(['car', 'mc']).cd
     .agg(['mean', 'std', 'count']).reset_index())
S['spread_pct'] = S['std'] / S['mean'] * 100
for car, g in S.groupby('car'):
    ref = g[g.mc == 2048]['mean'].iloc[0]
    S.loc[g.index, 'vs2048_pct'] = (g['mean'] / ref - 1) * 100
print(S.round(4).to_string(index=False))
F4 = D[D.fine == 4].sort_values('mc')
F3 = D[(D.fine == 3) & (D.car == 'run 3') & (D.offset == '(0,0)')].set_index('mc').cd
print('\nfine 4 vs fine 3, run 3, offset (0,0):')
for r in F4.itertuples():
    print(f'  MC{r.mc}: fine4 {r.cd:.4f}  fine3 {F3[r.mc]:.4f}  {(r.cd / F3[r.mc] - 1) * 100:+.1f}%')

plt.rcParams.update({'font.size': 16, 'axes.labelsize': 18, 'xtick.labelsize': 14, 'ytick.labelsize': 15,
                     'legend.fontsize': 13, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(1, 2, figsize=(14, 5.5))
for ax, car in zip(axs, ('run 1', 'run 3')):
    d = D[(D.car == car) & (D.fine == 3)]
    x = np.log2(d.mc)
    jit = d.offset.map({o: (i - 1.5) * 0.04 for i, o in enumerate(OFFS.values())})
    ax.scatter(x + jit, d.cd, s=45, color='#9bb7e6', zorder=2, label='fine 3, one mesh offset')
    s = S[S.car == car]
    ax.plot(np.log2(s.mc), s['mean'], 'o-', lw=2.5, ms=8, color='#1d3f8f', zorder=3,
            label='fine 3, mean of 4 offsets')
    if car == 'run 3':
        ax.plot(np.log2(F4.mc), F4.cd, 's--', lw=2, ms=8, color='#c0392b', zorder=3,
                label='fine 4, offset (0,0)')
    ax.set_xticks(np.log2(MCS))
    ax.set_xticklabels([f'{m}\n{CELL_MM[m]} mm' for m in MCS])
    ax.set_xlabel('MC grid of the shell (cell size)')
    ax.set_title(car)
axs[0].set_ylabel('$C_D$ (RANS)')
axs[1].legend(frameon=False, loc='upper right')
fig.tight_layout()
fig.savefig(ROOT / 'figures/drivaer_mc_resolution.png', dpi=200)
print('saved figures/drivaer_mc_resolution.png')
