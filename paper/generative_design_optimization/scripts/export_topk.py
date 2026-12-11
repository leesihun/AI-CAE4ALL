"""Export FEA-verification STLs (mm, DeepJEB frame) for the top-k candidates of a search.

  python -B scripts/export_topk.py SEARCH_DIR OUT_DIR K [MARGIN] [CONFIG]

GDO_DEVICE=cpu runs the generator on CPU (default cuda). Rerunning with a larger K into the same OUT_DIR
reuses the STLs already listed in its manifest.csv and generates only the new ones.

Candidates: every evaluation (baseline + search) with predicted max|u_z| <= 0.25 mm * (1 + MARGIN),
ranked by predicted mass; the first K are regenerated with the same SDFFlow generator the search used
and written as <id>.stl (b### baseline, s### search). Also writes manifest.csv and ranking.csv (all
candidates, so k can be extended later without re-ranking).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
LIM = 0.25

search, out, K = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), int(sys.argv[3])
margin = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
out.mkdir(parents=True, exist_ok=True)
h = json.load(open(search / 'history.json'))
s = json.load(open(search / 'summary.json'))

rows = []
for src in ('baseline', 'search'):
    for i, e in enumerate(h[src]):
        f = e.get('fea') or {}
        if 'mass' not in f:
            continue
        rows.append(dict(id=f'{src[0]}{i:03d}', src=src, i=i, mass_pred=f['mass'],
                         uz_pred=f['vertical_displacement'] * 1e3, vm_pred=f['peak_von_mises'] / 1e6,
                         feas=e['penalty']['feasible'], score=e['score']))
r = pd.DataFrame(rows)
cand = r[r.uz_pred <= LIM * (1 + margin)].sort_values('mass_pred').reset_index(drop=True)
cand['rank'] = np.arange(1, len(cand) + 1)
cand.to_csv(out / 'ranking.csv', index=False)
print(cand.head(K).to_string())

sys.path.insert(0, str(REPO / 'methods/SDFFlow')); os.chdir(REPO / 'methods/SDFFlow')
from design_loop.generator import SDFFlowGenerator  # noqa: E402
from design_loop.deepjeb_bridge import registered_millimetres  # noqa: E402
import trimesh  # noqa: E402

cfg = {}
for line in open(sys.argv[5] if len(sys.argv) > 5 else REPO / 'junk/gdo_search/search_026_aug0.txt', encoding='utf-8'):
    t = line.split('%')[0].split()
    if len(t) >= 2:
        cfg[t[0]] = ' '.join(t[1:])
ds = s['design_space']
prev = {}  # extending K: reuse STLs (and their manifest rows) already exported into OUT_DIR
if (out / 'manifest.csv').exists():
    prev = {r['id']: r for r in pd.read_csv(out / 'manifest.csv').to_dict('records')}
gen = SDFFlowGenerator(cfg['vae_modelpath'], cfg['fm_modelpath'], device=os.environ.get('GDO_DEVICE', 'cuda'),
                       subspace_dim=ds['subspace_dim'], subspace_seed=ds['subspace_seed'], base_seed=ds['base_seed'],
                       ode_steps=ds['ode_steps'], mc_resolution=256, cond_dims=tuple(ds['condition_dims']),
                       shell_scale=ds['shell_scale'], latent_range=ds['latent_range'], noise_param=ds['noise_param'])
man = []
for _, c in cand.head(K).iterrows():
    if c.id in prev and (out / f'{c.id}.stl').exists():
        man.append(prev[c.id]); print('reuse', c.id, flush=True)
        continue
    x = np.array(h[c.src][c.i]['x'])
    mesh, _ = gen.generate(x, mc_resolution=256)
    reg, frame = registered_millimetres(mesh)
    tm = trimesh.Trimesh(reg, mesh.faces, process=False)
    tm.export(out / f'{c.id}.stl')
    man.append(dict(c, vol_mm3=float(tm.volume) if tm.is_volume else None, watertight=bool(tm.is_watertight),
                    scale=frame['scale']))
    print(man[-1], flush=True)
pd.DataFrame(man).to_csv(out / 'manifest.csv', index=False)
