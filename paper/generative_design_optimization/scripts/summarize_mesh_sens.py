"""Summarize one or more per-shape CSVs (from score_rows.py / score_mesh_sensitivity.py) per model.

  python scripts/summarize_mesh_sens.py data/mesh_sens_base.csv data/mesh_sens_ft0.csv ...
"""
import sys
from pathlib import Path

import pandas as pd

df = pd.concat([pd.read_csv(p).assign(model=Path(p).stem.replace("mesh_sens_", "")) for p in sys.argv[1:]])
for tag, m in df.groupby('model', sort=False):
    for v, d in m.groupby('variant', sort=False):
        print(f'{tag:5s} {v:7s} n={len(d)} |err| mean {d.err_pct.abs().mean():5.2f}% median '
              f'{d.err_pct.abs().median():5.2f}% p90 {d.err_pct.abs().quantile(.9):5.2f}% '
              f'bias {d.err_pct.mean():+5.2f}%  L2 u_z {d.l2_uz.mean():.3f}  L2 vm {d.l2_vm.mean():.3f}')
    w = m.pivot(index='id', columns='variant', values='uz_pred').dropna()
    s = (w.max(1) - w.min(1)) / w.mean(1) * 100
    print(f'{tag:5s} cross-mesh spread over {len(w)} shapes: mean {s.mean():.2f}% median {s.median():.2f}% '
          f'p90 {s.quantile(.9):.2f}% max {s.max():.2f}%')
    fea = m.drop_duplicates('id').set_index('id').uz_fea.loc[w.index]
    e = (w.mean(1) - fea) / fea * 100
    print(f'{tag:5s} remesh-average |err| mean {e.abs().mean():.2f}% median {e.abs().median():.2f}%')
