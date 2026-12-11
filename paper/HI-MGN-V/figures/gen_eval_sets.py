"""Fig. eval: training geometries and the inference set in the four design variables.

Run from the repo root:  python paper/HI-MGN-V/figures/gen_eval_sets.py [out.png]
Reads only the sample attributes of the two ex3 HDF5 files.
"""
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[3]
TRAIN = ROOT / 'dataset/probabilistic/ex3_shell_buckling.h5'
INFER = ROOT / 'dataset/probabilistic/ex3_shell_buckling_infer.h5'
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name('eval_sets_aug.png')

GRAY, BLUE, PURPLE, ORANGE, INK = '#a09d94', '#2a6fdb', '#7a3fbf', '#e8642c', '#555555'
BOX = {'R': (100, 200), 't': (1, 2), 'L': (150, 300), 'delta': (1, 3)}   # Latin-hypercube range


def shapes(path):
    out = {}
    with h5py.File(path, 'r') as f:
        d = f['data']
        for k in d:
            a = d[k].attrs
            i = int(a['shape_idx'])
            if i not in out:
                out[i] = {v: float(a[v]) for v in BOX} | {'tier': str(a['tier'])}
    return out


tr, inf = shapes(TRAIN), shapes(INFER)
lhs = [s for s in tr.values() if s['tier'] == 'train']
band = [s for s in tr.values() if s['tier'] == 'band']
inside = [s for i, s in inf.items() if i >= 200]
outside = {i: s for i, s in inf.items() if i < 200}
assert (len(lhs), len(band), len(inside), len(outside)) == (150, 60, 8, 8), (len(lhs), len(band), len(inside), len(outside))

plt.rcParams.update({'font.size': 11, 'axes.edgecolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                     'axes.labelcolor': '#333333'})
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), dpi=300)
panels = (('R', 't', r'radius $R$ (mm)', r'thickness $t$ (mm)'),
          ('L', 'delta', r'length $L$ (mm)', r'end shortening $\Delta$ (mm)'))
for ax, (x, y, xl, yl) in zip(axes, panels):
    cx, cy = sum(BOX[x]) / 2, sum(BOX[y]) / 2
    # an out-of-range geometry is drawn in the panel that holds the variable it moves
    moved = {i: s for i, s in outside.items() if abs(s[x] - cx) > 1e-6 or abs(s[y] - cy) > 1e-6}
    assert len(moved) == 4, len(moved)
    h = [ax.scatter([s[x] for s in lhs], [s[y] for s in lhs], s=22, c=GRAY, edgecolors='white', linewidths=0.5,
                    zorder=2, label='LHS geometries (150)'),
         ax.scatter([s[x] for s in band], [s[y] for s in band], s=24, c=BLUE, marker='^', edgecolors='white',
                    linewidths=0.5, zorder=3, label='transition-band geometries, training only (60)'),
         ax.scatter([s[x] for s in inside], [s[y] for s in inside], s=46, c=PURPLE, marker='D', edgecolors='white',
                    linewidths=0.5, zorder=4, label='inference set, in range (200-207)'),
         ax.scatter([s[x] for s in moved.values()], [s[y] for s in moved.values()], s=50, c=ORANGE,
                    edgecolors='white', linewidths=0.5, zorder=4, label='inference set, out of range (150-157)')]
    ax.add_patch(Rectangle((BOX[x][0], BOX[y][0]), BOX[x][1] - BOX[x][0], BOX[y][1] - BOX[y][0], fill=False,
                           ls='--', lw=1.1, ec=INK, zorder=1))
    for i, s in moved.items():
        off = (-8, -17) if i == 150 else (7, 6)                 # g150: below, clear of the neighbouring points
        ax.annotate(f'g{i}', (s[x], s[y]), xytext=off, textcoords='offset points', fontweight='bold',
                    color='#222222', zorder=5)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.spines[['top', 'right']].set_visible(False)
fig.legend(handles=h, loc='upper center', ncol=2, frameon=False, columnspacing=3.0)
fig.tight_layout(rect=(0, 0, 1, 0.88))
fig.savefig(OUT)
print('wrote', OUT)
