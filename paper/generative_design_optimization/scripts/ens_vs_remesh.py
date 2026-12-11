"""Deep ensemble vs remesh averaging at equal inference cost (augmented HI-MGN).

  python -B scripts/ens_vs_remesh.py ENS_DIR IDS_DIR      (run from paper/generative_design_optimization)

ENS_DIR holds heldout_<model>.csv (aarl output/eval/<model>/heldout.csv) and ens_cand_uz.csv (ens_extract.py: model, tag, sid, uz
for the 182 FEA-verified candidates on 9 remeshes). Models: aug0 (the surrogate used in the search) and aug_s1..s3 (same warm
start, same data, only the torch seed differs). For every (models m, meshes k) the prediction is the mean over m models x k meshes;
|err| vs FEA is averaged over random choices of which models and meshes (200 draws). Equal cost = equal m*k.
Held-out: 424 unseen shapes, MC 0.8 / 1.29 / 1.6 mm (k <= 3). Candidates: remeshes only (the search-mesh prediction exists for
aug0 alone), k <= 9; reported for all 182 and for the 84 the augmented surrogate picked.
Writes data/ens_vs_remesh.csv, figures/ens_vs_remesh.png.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ENS, IDS = Path(sys.argv[1]), Path(sys.argv[2])
MODELS = ['aug0', 'aug_s1', 'aug_s2', 'aug_s3']
rng = np.random.default_rng(0)

# ---- held-out: P[model, mesh, sample]
H = {m: pd.read_csv(ENS / f'heldout_{m}.csv') for m in MODELS}
MC = ['mc0.8', 'mc1.29', 'mc1.6']
ids = H['aug0'][H['aug0'].variant == 'mc1.29'].id.to_numpy()
Fh = H['aug0'][H['aug0'].variant == 'mc1.29'].set_index('id').loc[ids].uz_fea.to_numpy()
Ph = np.stack([np.stack([H[m][H[m].variant == v].set_index('id').loc[ids].uz_pred.to_numpy() for v in MC]) for m in MODELS])

# ---- candidates: P[model, mesh, cand]
E = pd.read_csv(ROOT / 'data/seeds_errors_front.csv')
E['key'] = E.surrogate + '_s' + E.opt_seed.astype(str) + '_' + E.id
U = pd.read_csv(ENS / 'ens_cand_uz.csv')
TAGS = [f'h{h}' + (f'_r{r}' if r else '') for r in (0, 1, 2) for h in ('0.80', '1.29', '1.60')]
key = {}
for t in TAGS:
    m = pd.read_csv(IDS / f'cand_ids_{t}.csv')
    key.update({(t, int(s)): k for s, k in zip(m.sid, m.key)})
U['key'] = [key.get((t, int(s))) for t, s in zip(U.tag, U.sid)]
piv = U[U.model.isin(MODELS)].pivot_table(index='key', columns=['model', 'tag'], values='uz')
E = E[E.key.isin(piv.index)].reset_index(drop=True)
Pc = np.stack([np.stack([piv[(m, t)].loc[E.key].to_numpy() for t in TAGS]) for m in MODELS])
Fc = E.uz_fea.to_numpy()


def grid(P, F, sel, kmax, draws=200):
    out, per = [], {}
    nm, nk = P.shape[0], P.shape[1]
    for m in range(1, nm + 1):
        for k in range(1, kmax + 1):
            ae, bi, acc = [], [], np.zeros(sel.sum())
            nd = draws if (m < nm or k < nk) else 1
            for _ in range(nd):
                im = rng.choice(nm, m, replace=False)
                ik = rng.choice(nk, k, replace=False)
                u = P[np.ix_(im, ik)][:, :, sel].mean((0, 1))
                e = (u - F[sel]) / F[sel] * 100
                ae.append(np.abs(e).mean()); bi.append(e.mean()); acc += np.abs(e)
            out.append(dict(models=m, meshes=k, cost=m * k, abs_err=np.mean(ae), bias=np.mean(bi)))
            per[(m, k)] = acc / nd
    return pd.DataFrame(out), per


rows, PER = [], {}
for name, P, F, sel, kmax in [('heldout424', Ph, Fh, np.ones(len(Fh), bool), 3),
                              ('cand_all', Pc, Fc, np.ones(len(Fc), bool), 9),
                              ('cand_aug_picked', Pc, Fc, (E.surrogate == 'aug0').to_numpy(), 9),
                              ('cand_base_picked', Pc, Fc, (E.surrogate == 'base').to_numpy(), 9)]:
    d, per = grid(P, F, sel, kmax)
    d.insert(0, 'set', name)
    rows.append(d)
    PER[name] = per
    print(f'\n{name} (n={sel.sum()}): |err| %, rows = models, cols = meshes')
    print(d.pivot(index='models', columns='meshes', values='abs_err').round(2).to_string())
    print('bias %')
    print(d.pivot(index='models', columns='meshes', values='bias').round(2).to_string())
D = pd.concat(rows)
D.to_csv(ROOT / 'data/ens_vs_remesh.csv', index=False)

# ---- figure: per-sample |err| histograms at cost 1 / 3 (ensemble vs remesh) / 12, held-out and candidates
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
cfg = [((1, 1), '1 model × 1 mesh', '#888888'), ((3, 1), '3 models × 1 mesh (ensemble)', '#d1495b'),
       ((1, 3), '1 model × 3 meshes (remesh avg)', '#2e86ab'), ((4, 3), '4 models × 3 meshes', '#3b3b3b')]
for a, name, title in zip(ax, ['heldout424', 'cand_aug_picked', 'cand_base_picked'],
                          ['held-out 424 shapes (MC meshes)', 'search candidates picked by aug model (84)',
                           'search candidates picked by base model (98)']):
    per = PER[name]
    hi = np.percentile(per[(1, 1)], 98)
    bins = np.linspace(0, hi, 26)
    for (mk, lab, c) in cfg:
        v = per[mk]
        a.hist(np.clip(v, 0, hi), bins=bins, histtype='step', lw=1.8, color=c,
               label=f'{lab}: mean {v.mean():.2f}%')
    a.set_title(title, fontsize=10)
    a.set_xlabel('|prediction error| of max |u_z| vs FEA (%)')
    a.set_ylim(0, a.get_ylim()[1] * 1.55)
    a.legend(fontsize=7.5, frameon=False, loc='upper right')
ax[0].set_ylabel('count')
fig.tight_layout()
fig.savefig(ROOT / 'figures/ens_vs_remesh.png', dpi=150)
print('wrote data/ens_vs_remesh.csv, figures/ens_vs_remesh.png')
