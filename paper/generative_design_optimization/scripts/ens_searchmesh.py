"""(a)-(d): 1 model vs 4 models (aug0 + 3 seeds) x search mesh vs 4-mesh average.

  python -B scripts/ens_searchmesh.py ENS_DIR SEARCH_CSV SEARCH_IDS REMESH_IDS_DIR   (from paper/generative_design_optimization)

  (a) aug0, search mesh            (b) aug0, mean of search + 3 remeshes (MC 0.8 / 1.29 / 1.6 mm)
  (c) 4 models, search mesh        (d) 4 models, mean of the 4 meshes
Targets: (1) the 182 FEA-verified search candidates, on the mesh the search itself used (saved surrogate inputs,
cand_searchmesh.py) + the three remeshes (ens_cand_uz.csv); no new FEA.  (2) the 424 held-out shapes, label mesh
('orig', no search mesh exists for them) + the three MC meshes.  Metrics: |err| and bias vs FEA of max|u_z|;
replayed FEA-to-first-pass at +5% on the verified lists (same lightest-first order, feasibility judged by the estimate).
Writes data/ens_searchmesh*.csv and figures/ens_searchmesh*.png.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ENS, SEARCH, SIDS, RIDS = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
GG = ROOT.parents[1] / 'output/geometry_generation'
MODELS = ['aug0', 'aug_s1', 'aug_s2', 'aug_s3']
MC = ['h0.80', 'h1.29', 'h1.60']
LIM, BASE = 0.25, 1.525043
LAB = {'a': '(a) 1 model, search mesh', 'b': '(b) 1 model, 4-mesh mean',
       'c': '(c) 4 models, search mesh', 'd': '(d) 4 models, 4-mesh mean'}
plt.rcParams.update({'font.size': 15, 'axes.labelsize': 16, 'axes.spines.top': False, 'axes.spines.right': False})

# ---------------- candidates
E = pd.read_csv(ROOT / 'data/seeds_errors_front.csv')
E['key'] = E.surrogate + '_s' + E.opt_seed.astype(str) + '_' + E.id
S = pd.read_csv(SEARCH)                                    # model, sid, uz (search mesh)
sk = dict(zip(pd.read_csv(SIDS).sid, pd.read_csv(SIDS).key))
S['key'] = S.sid.map(sk)
U = pd.read_csv(ENS / 'ens_cand_uz.csv')
rk = {}
for t in MC:
    m = pd.read_csv(RIDS / f'cand_ids_{t}.csv')
    rk[t] = dict(zip(m.sid, m.key))
U = U[U.tag.isin(MC)].copy()
U['key'] = [rk[t].get(int(s)) for t, s in zip(U.tag, U.sid)]
Ps = S.pivot_table(index='key', columns='model', values='uz')
Pr = {t: U[U.tag == t].pivot_table(index='key', columns='model', values='uz') for t in MC}
keys = E.key.tolist()
P = np.full((len(MODELS), 4, len(E)), np.nan)              # model, mesh(search, 3 MC), candidate
for i, m in enumerate(MODELS):
    P[i, 0] = Ps[m].reindex(keys).to_numpy()
    for j, t in enumerate(MC):
        P[i, j + 1] = Pr[t][m].reindex(keys).to_numpy()
F = E.uz_fea.to_numpy()
print('validation: re-run aug0 on search mesh vs stored search-time uz_pred, rows where aug0 picked:')
msk = (E.surrogate == 'aug0').to_numpy()
r = (P[0, 0][msk] - E.uz_pred[msk].to_numpy()) / E.uz_pred[msk].to_numpy() * 100
print(f'  n={msk.sum()} mean diff {np.nanmean(r):+.2f}%  max |diff| {np.nanmax(np.abs(r)):.2f}%  (nan {np.isnan(r).sum()})')
msk_b = (E.surrogate == 'base').to_numpy()

EST = {'a': P[0, 0], 'b': P[0].mean(0), 'c': P[:, 0].mean(0), 'd': P.mean((0, 1))}
rows = []
subs = {'all 182': np.ones(len(E), bool), 'aug0-picked 84': msk, 'base-picked 98': msk_b}
for name, sel in subs.items():
    for k, est in EST.items():
        e = ((est - F) / F * 100)[sel]
        rows.append(dict(target=f'candidates, {name}', estimator=LAB[k], n=int(np.isfinite(e).sum()),
                         abs_err=np.nanmean(np.abs(e)), bias=np.nanmean(e), err_median=np.nanmedian(e)))

# ---------------- held-out 424
HV = ['orig', 'mc0.8', 'mc1.29', 'mc1.6']
H = {m: pd.read_csv(ENS / f'heldout_{m}.csv') for m in MODELS}
ids = H['aug0'][H['aug0'].variant == 'orig'].id.to_numpy()
Fh = H['aug0'][H['aug0'].variant == 'orig'].set_index('id').loc[ids].uz_fea.to_numpy()
Ph = np.stack([np.stack([H[m][H[m].variant == v].set_index('id').loc[ids].uz_pred.to_numpy() for v in HV]) for m in MODELS])
ESTH = {'a': Ph[0, 0], 'b': Ph[0].mean(0), 'c': Ph[:, 0].mean(0), 'd': Ph.mean((0, 1))}
for k, est in ESTH.items():
    e = (est - Fh) / Fh * 100
    rows.append(dict(target='held-out 424 (label mesh + 3 MC)', estimator=LAB[k], n=len(e),
                     abs_err=np.abs(e).mean(), bias=e.mean(), err_median=np.median(e)))
R = pd.DataFrame(rows)
R.to_csv(ROOT / 'data/ens_searchmesh.csv', index=False)
pd.set_option('display.width', 200)
print(R.round(2).to_string(index=False))

# ---------------- replayed FEA-to-first-pass at +5%
E['uz_a'], E['uz_b'], E['uz_c'], E['uz_d'] = EST['a'], EST['b'], EST['c'], EST['d']


def ranking(m, s):
    if m == 'base' and s == 0:
        v = pd.read_csv(ROOT / 'data/verification_table.csv')
        return v[v.status == 'ok'].sort_values('mass_pred')[['id', 'mass_pred', 'uz_pred']]
    d = GG / ('search_026_aug0_topk' if s == 0 else f'search_027_{m}_s{s}_topk')
    return pd.read_csv(d / 'ranking.csv').sort_values('mass_pred')[['id', 'mass_pred', 'uz_pred']]


kr = []
for (m, s), d in E.groupby(['surrogate', 'opt_seed']):
    fea = dict(zip(d.id, d.uz_fea))
    est = {k: dict(zip(d.id, d['uz_' + k])) for k in 'abcd'}
    rank = ranking(m, s)
    for k in 'abcd':
        n, best, mass = 0, None, np.nan
        for r in rank.itertuples():
            if r.uz_pred > LIM * 1.06:
                continue
            if r.id not in fea:
                best = 'unverified'; break
            u = est[k].get(r.id, np.nan)
            if not np.isfinite(u) or u > LIM * 1.05:
                continue
            n += 1
            if fea[r.id] <= LIM:
                best, mass = r.id, r.mass_pred; break
        kr.append(dict(surrogate=m, opt_seed=s, estimator=LAB[k], k=n, best=best,
                       saving_pct=round((1 - mass / BASE) * 100, 1) if best not in (None, 'unverified') else np.nan))
K = pd.DataFrame(kr)
K.to_csv(ROOT / 'data/ens_searchmesh_topk.csv', index=False)
print(K.groupby(['surrogate', 'estimator']).agg(k=('k', 'mean'), saving=('saving_pct', 'mean'),
                                                 n=('saving_pct', 'count'), unverified=('best', lambda x: (x == 'unverified').sum())).round(1))

# ---------------- histograms
for tag, sel in (('aug0picked', msk), ('all', np.ones(len(E), bool))):
    fig, axs = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
    bins = np.arange(-30, 16.1, 2)
    for ax, k in zip(axs.ravel(), 'abcd'):
        e = ((EST[k] - F) / F * 100)[sel]
        e = e[np.isfinite(e)]
        ax.hist(np.clip(e, -29.9, 15.9), bins=bins, color='#2a6fdb', alpha=0.8)
        ax.axvline(0, color='k', lw=1)
        ax.set_title(f'{LAB[k]}\n|err| {np.abs(e).mean():.2f}%, bias {e.mean():+.2f}%', fontsize=14)
    for ax in axs[1]:
        ax.set_xlabel('error on max|$u_z$| vs FEA [%]')
    for ax in axs[:, 0]:
        ax.set_ylabel('designs')
    fig.tight_layout(); fig.savefig(ROOT / f'figures/ens_searchmesh_{tag}.png', dpi=200); plt.close(fig)
fig, axs = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
bins = np.arange(-20, 20.1, 1)
for ax, k in zip(axs.ravel(), 'abcd'):
    e = (ESTH[k] - Fh) / Fh * 100
    ax.hist(np.clip(e, -19.9, 19.9), bins=bins, color='#e8871e', alpha=0.85)
    ax.axvline(0, color='k', lw=1)
    ax.set_title(f'held-out 424: {LAB[k]}\n|err| {np.abs(e).mean():.2f}%, bias {e.mean():+.2f}%', fontsize=14)
for ax in axs[1]:
    ax.set_xlabel('error on max|$u_z$| vs FEA [%]')
fig.tight_layout(); fig.savefig(ROOT / 'figures/ens_searchmesh_heldout.png', dpi=200); plt.close(fig)
print('saved figures')
