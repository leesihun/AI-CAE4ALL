"""One large single-panel figure per result (run from paper/generative_design_optimization).

  python scripts/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'figures'
LIM = 0.25
plt.rcParams.update({'font.size': 16, 'axes.labelsize': 18, 'xtick.labelsize': 15, 'ytick.labelsize': 15,
                     'legend.fontsize': 15, 'axes.spines.top': False, 'axes.spines.right': False,
                     'lines.linewidth': 2.2})
BLUE, ORANGE, RED, GREY = '#2a6fdb', '#e8871e', '#c8102e', '0.6'


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200)
    plt.close(fig)
    print('saved', FIG / name)


def front(m, u):
    keep, best = [], np.inf
    for i in np.argsort(m):
        if u[i] < best:
            best = u[i]; keep.append(i)
    return np.array(keep)


ev = pd.read_csv(ROOT / 'data/all_evals.csv')
ev['n'] = np.where(ev.src == 'baseline', ev.i + 1, ev.i + 25)
ev = ev.sort_values('n')
ver = pd.read_csv(ROOT / 'data/verification_table.csv')
ver = ver[ver.status == 'ok']

# 1. search convergence: best feasible mass so far
fig, ax = plt.subplots(figsize=(9, 6))
feas = ev[ev.feas]
best = np.minimum.accumulate(np.where(ev.feas, ev.mass, np.inf))
ax.scatter(ev.n[~ev.feas], ev.mass[~ev.feas], s=22, color=GREY, label='infeasible')
ax.scatter(feas.n, feas.mass, s=26, color=BLUE, label='feasible')
ax.step(ev.n, best, where='post', color=RED, label='best feasible')
ax.axvline(24.5, color='k', lw=1, ls=':')
ax.set_xlabel('evaluation'); ax.set_ylabel('mass [kg]')
ax.legend(frameon=False)
save(fig, 'search_convergence.png')

# 2. parity: HI-MGN vs FEA max|u_z|
fig, ax = plt.subplots(figsize=(7.5, 7))
lo, hi = 0.19, max(ver.uz_fea.max(), ver.uz_pred.max()) * 1.03
ax.plot([lo, hi], [lo, hi], 'k-', lw=1)
ax.fill_between([lo, hi], [lo * 0.95, hi * 0.95], [lo * 1.05, hi * 1.05], color='0.9')
ax.axhline(LIM, color=RED, lw=1.2, ls='--'); ax.axvline(LIM, color=RED, lw=1.2, ls='--')
ax.scatter(ver.uz_fea, ver.uz_pred, s=70, color=BLUE, edgecolor='k', lw=0.6)
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
ax.set_xlabel('FEA max|$u_z$| [mm]'); ax.set_ylabel('HI-MGN max|$u_z$| [mm]')
save(fig, 'verify_parity.png')

# 3. surrogate front vs FEA front (mass vs u_z), >= 1 kg region
fig, ax = plt.subplots(figsize=(9, 6.5))
v = ver.sort_values('mass_pred')
for _, r in v.iterrows():
    ax.annotate('', xy=(r.mass_pred, r.uz_fea), xytext=(r.mass_pred, r.uz_pred),
                arrowprops=dict(arrowstyle='->', color='0.55', lw=1))
ax.scatter(v.mass_pred, v.uz_pred, s=70, facecolor='none', edgecolor=BLUE, lw=1.6, label='HI-MGN')
ax.scatter(v.mass_pred, v.uz_fea, s=55, color=ORANGE, label='FEA')
for col, c in (('uz_pred', BLUE), ('uz_fea', ORANGE)):
    k = front(v.mass_pred.values, v[col].values)
    ax.step(v.mass_pred.values[k], v[col].values[k], where='post', color=c)
ax.axhline(LIM, color=RED, lw=1.2, ls='--')
for name, dy in (('s221', -0.006), ('s219', -0.006), ('b000', -0.006)):
    r = v[v.id == name].iloc[0]
    ax.annotate(name, (r.mass_pred, r.uz_fea), xytext=(0, -22), textcoords='offset points',
                ha='center', fontsize=14)
ax.set_xlim(1.05, 1.6); ax.set_ylim(0.19, 0.29)
ax.set_xlabel('mass [kg]'); ax.set_ylabel('max|$u_z$| [mm]')
ax.legend(frameon=False, loc='upper right')
save(fig, 'verify_front.png')

# 4. per-design error histogram
fig, ax = plt.subplots(figsize=(9, 6))
bins = np.arange(-30, 20, 2)
heavy = ver.mass_pred >= 1.0
ax.hist([ver.err_pct[heavy], ver.err_pct[~heavy]], bins=bins, stacked=True,
        color=[BLUE, GREY], edgecolor='k', lw=0.5, label=['≥ 1 kg', '< 1 kg'])
ax.axvline(0, color='k', lw=1.2)
ax.set_xlabel('(HI-MGN − FEA) / FEA [%]'); ax.set_ylabel('designs')
ax.legend(frameon=False, loc='upper left')
save(fig, 'verify_error_hist.png')

# 5. mesh sensitivity: same 26 designs, MC mesh vs FEA-surface mesh input
fm = pd.read_csv(ROOT / 'data/base_feamesh_test26.csv').merge(ver[['id', 'uz_pred']], on='id')
fm['err_mc'] = (fm.uz_pred - fm.uz_fea) / fm.uz_fea * 100
fm['err_fm'] = (fm.uz_pred_feamesh - fm.uz_fea) / fm.uz_fea * 100
fig, ax = plt.subplots(figsize=(9, 6))
ax.hist([fm.err_mc, fm.err_fm], bins=bins, color=[BLUE, ORANGE], edgecolor='k', lw=0.5,
        label=['MC mesh (search)', 'FEA surface mesh'])
ax.axvline(0, color='k', lw=1.2)
ax.set_xlabel('(HI-MGN − FEA) / FEA [%]'); ax.set_ylabel('designs')
ax.legend(frameon=False, loc='upper left')
save(fig, 'mesh_sensitivity_hist.png')

# 6. held-out shapes (424): label mesh vs MC meshes (the mesh type the search feeds)
ms = pd.read_csv(ROOT / 'data/mesh_sens_base.csv')
fig, ax = plt.subplots(figsize=(9, 6))
b = np.arange(-30, 42, 2)
orig = ms[ms.variant == 'orig'].err_pct
mc = ms[ms.variant != 'orig'].err_pct
ax.hist(orig, bins=b, density=True, histtype='stepfilled', alpha=0.45, color=BLUE, edgecolor=BLUE,
        label=f'label mesh  (bias {orig.mean():+.1f}%)')
ax.hist(mc, bins=b, density=True, histtype='step', lw=2.4, color=ORANGE,
        label=f'MC meshes  (bias {mc.mean():+.1f}%)')
ax.axvline(0, color='k', lw=1.2)
ax.set_xlabel('(HI-MGN − FEA) / FEA  max|$u_z$| [%]'); ax.set_ylabel('density')
ax.legend(frameon=False, loc='upper left')
save(fig, 'heldout_mesh_shift_hist.png')

# 7. same shape, different meshes: spread of predicted max|u_z|
w = ms.pivot(index='id', columns='variant', values='uz_pred')
spread = (w.max(1) - w.min(1)) / w.mean(1) * 100
fig, ax = plt.subplots(figsize=(9, 6))
ax.hist(spread, bins=np.arange(0, 36, 1.5), color=BLUE, edgecolor='k', lw=0.5)
ax.axvline(spread.median(), color=RED, lw=1.6, ls='--')
ax.set_xlabel('(max − min) / mean of 4 mesh predictions [%]'); ax.set_ylabel('shapes')
save(fig, 'heldout_cross_mesh_spread_hist.png')

# 8. mesh augmentation: held-out error on MC meshes, base vs aug0 (same 424 shapes x 3 MC meshes)
mb = pd.read_csv(ROOT / 'data/mesh_sens_base_aarl.csv')
ma = pd.read_csv(ROOT / 'data/mesh_sens_aug0_aarl.csv')
fig, ax = plt.subplots(figsize=(9, 6))
for d, c, lab, kw in ((mb, ORANGE, 'base', dict(histtype='step', lw=2.4)),
                      (ma, BLUE, 'mesh-augmented', dict(histtype='stepfilled', alpha=0.45, edgecolor=BLUE))):
    e = d[d.variant != 'orig'].err_pct
    ax.hist(e, bins=b, density=True, color=c, label=f'{lab}  (bias {e.mean():+.1f}%, |err| {e.abs().mean():.1f}%)', **kw)
ax.axvline(0, color='k', lw=1.2)
ax.set_xlabel('(HI-MGN − FEA) / FEA  max|$u_z$| on MC meshes [%]'); ax.set_ylabel('density')
ax.legend(frameon=False, loc='upper right', fontsize=13)
save(fig, 'aug_heldout_mc_err_hist.png')

# 9. mesh augmentation: cross-mesh spread per shape, base vs aug0
fig, ax = plt.subplots(figsize=(9, 6))
for d, c, lab, kw in ((mb, ORANGE, 'base', dict(histtype='step', lw=2.4)),
                      (ma, BLUE, 'mesh-augmented', dict(histtype='stepfilled', alpha=0.45, edgecolor=BLUE))):
    w = d.pivot(index='id', columns='variant', values='uz_pred')
    s = (w.max(1) - w.min(1)) / w.mean(1) * 100
    ax.hist(s, bins=np.arange(0, 36, 1.5), color=c, label=f'{lab}  (median {s.median():.1f}%)', **kw)
ax.set_xlabel('(max − min) / mean of 4 mesh predictions [%]'); ax.set_ylabel('shapes')
ax.legend(frameon=False, loc='upper right')
save(fig, 'aug_cross_mesh_spread_hist.png')

# 10. mesh augmentation: 26 FEA-verified search designs, MC mesh input, base vs aug0
t = pd.read_csv(ROOT / 'data/test26_base_ft0_aug0.csv')
fig, ax = plt.subplots(figsize=(7.5, 7))
lo, hi = 0.19, 0.29
ax.plot([lo, hi], [lo, hi], 'k-', lw=1)
ax.axhline(LIM, color=RED, lw=1.2, ls='--'); ax.axvline(LIM, color=RED, lw=1.2, ls='--')
ax.scatter(t.uz_fea, t.base_test26_mc, s=60, facecolor='none', edgecolor=ORANGE, lw=1.6, label='base')
ax.scatter(t.uz_fea, t.aug0_test26_mc, s=60, color=BLUE, edgecolor='k', lw=0.5, label='mesh-augmented')
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
ax.set_xlabel('FEA max|$u_z$| [mm]'); ax.set_ylabel('HI-MGN max|$u_z$| [mm]')
ax.legend(frameon=False, loc='upper left')
save(fig, 'aug_verify_parity.png')
