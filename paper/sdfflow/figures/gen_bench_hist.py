"""fig_bench_nntrain.png: per-shape histogram of each generated shape's Chamfer distance to its nearest
TRAIN shape (850 = two runs), one panel per model, over the same distance for real unseen shapes
(val+test, 342) in gray. Dashed line = near-copy threshold (5% quantile of the held-out-parent shapes'
own nearest-train distance). Reference = the held-out-parent (extrapolation) set's threshold.
  python gen_bench_hist.py [data.json] [out.png]   (defaults: ../geogen_bench_results/data.json -> fig_bench_nntrain.png)"""
import json, pathlib, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
HERE = pathlib.Path(__file__).resolve().parent
SRC = sys.argv[1] if len(sys.argv) > 1 else HERE.parent / 'geogen_bench_results/data.json'
OUT = sys.argv[2] if len(sys.argv) > 2 else HERE / 'fig_bench_nntrain.png'
d = json.load(open(SRC, encoding='utf-8'))['refs']['ref']
MODELS = [('sdfflow', 'SDFFlow', '#257de0'), ('pvd', 'PVD', '#008a17'),
          ('lasdiff', 'LAS-Diffusion', '#f2a600'), ('pointflow', 'PointFlow', '#6a4ce2'),
          ('deepsdf', 'DeepSDF', '#f47230'), ('vecset', '3DShape2VecSet', '#ee7fac'),
          ('lion', 'LION', '#ec4647')]
MODELS = [m for m in MODELS if m[0] in d and len(d[m[0]].get('nn_train', []))]
real = np.asarray(d['oracle_valtest']['nn_train'])
thr = d['sdfflow']['thr'] * 1e3
allv = np.concatenate([real] + [np.asarray(d[k]['nn_train']) for k, _, _ in MODELS])
XMAX = float(np.quantile(allv, 0.98)); bins = np.linspace(0, XMAX, 40)  # values above XMAX are piled into the last bin
nc = 4 if len(MODELS) > 6 else 3
nr = int(np.ceil(len(MODELS) / nc))
fig, axes = plt.subplots(nr, nc, figsize=(3.3 * nc, 2.4 * nr), sharex=True, sharey=True)
axes = np.atleast_1d(axes).ravel()
for ax, (k, lab, c) in zip(axes, MODELS):
    v = np.asarray(d[k]['nn_train'])
    ax.hist(np.minimum(real, XMAX), bins=bins, density=True, histtype='step', color='#8a8a8a', lw=1.5, label='real shapes (val + test)')
    ax.hist(np.minimum(v, XMAX), bins=bins, density=True, color=c, alpha=0.85, label=lab, edgecolor='white', linewidth=0.4)
    ax.axvline(thr, color='#333333', ls='--', lw=1)

    nc_share = float((v < thr).mean() * 100)
    ax.set_title(f'{lab}  (near-copy {nc_share:.1f}%)', fontsize=10)
    ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
for ax in axes[len(MODELS):]:
    ax.axis('off')
for ax in axes[(nr - 1) * nc:]:
    ax.set_xlabel('Chamfer to nearest training shape ($10^{-3}$)')
for r in range(nr):
    axes[r * nc].set_ylabel('density')
h, l = axes[0].get_legend_handles_labels()
fig.legend([h[0]], [l[0]], loc='upper center', ncol=1, frameon=False, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(OUT, dpi=200, facecolor='white')
print('wrote', OUT, [m[0] for m in MODELS], 'thr', thr)
