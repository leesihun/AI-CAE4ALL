"""Compose fig_bench_samples.png for paper/sdfflow: one row per model, first 6 random samples
(unpicked: files 000..005), real test shapes on top. Rows whose images are missing are skipped.
  python gen_bench_samples.py [img dir] [out.png]   (defaults: ../geogen_bench_results/img -> fig_bench_samples.png)"""
import os, pathlib, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
IMG = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parent / 'geogen_bench_results/img')
OUT = sys.argv[2] if len(sys.argv) > 2 else str(HERE / 'fig_bench_samples.png')
plt.rcParams['font.family'] = 'DejaVu Sans'
ROWS = [('gt', 'real shapes\n(test split)'),
        ('sdfflow', 'SDFFlow'), ('lasdiff', 'LAS-Diffusion'), ('deepsdf', 'DeepSDF'),
        ('vecset', '3DShape2VecSet'),
        ('pvd_mesh', 'PVD\n(Poisson)'), ('pointflow_mesh', 'PointFlow\n(Poisson)'),
        ('lion_mesh', 'LION\n(Poisson)')]
N = 6


def files(key):
    if key == 'gt':
        return [os.path.join(IMG, 'gt', f'{i}.png') for i in range(N)]
    return [os.path.join(IMG, 'random', key, f'{i:03d}.png') for i in range(N)]


rows = [(k, lab) for k, lab in ROWS if all(os.path.exists(f) for f in files(k))]
print('rows:', [k for k, _ in rows])
# one crop box for every tile (union of the non-white areas) so all shapes keep the same scale
import numpy as np
box = None
for k, _ in rows:
    for f in files(k):
        a = np.asarray(Image.open(f).convert('L')) < 245
        ys, xs = np.nonzero(a)
        b = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
        box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3]))
W0, H0 = Image.open(files(rows[0][0])[0]).size
box = (max(box[0] - 6, 0), max(box[1] - 6, 0), min(box[2] + 6, W0), min(box[3] + 6, H0))  # never crop past the image (PIL pads black)
w, h = box[2] - box[0], box[3] - box[1]
fig, axes = plt.subplots(len(rows), N, figsize=(N * 1.9 + 1.3, len(rows) * 1.9 * h / w),
                         gridspec_kw=dict(wspace=0.02, hspace=0.04))
for r, (k, lab) in enumerate(rows):
    for c, f in enumerate(files(k)):
        ax = axes[r, c]
        ax.imshow(Image.open(f).convert('RGB').crop(box))
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    axes[r, 0].set_ylabel(lab, rotation=0, ha='right', va='center', fontsize=10, labelpad=8)
fig.savefig(OUT, dpi=200, bbox_inches='tight', facecolor='white')
print('wrote', OUT)
