"""Inference HDF5 of the 182 FEA-verified candidates ON THE MESH THE SEARCH USED (no remesh).

  python -B scripts/cand_searchmesh.py OUT_DIR      (run from paper/generative_design_optimization)

Each search saved the surrogate inputs of every evaluation (surrogate_batches/batchNNNN.h5, the exact
mesh HDF5 the native inference read). history.json gives, per evaluation / baseline design, the
batch and sample (from the rollout file name). Candidate key = <surrogate>_s<opt_seed>_<id>
(id sNNN = search evaluation NNN, bNNN = baseline design NNN), as in data/seeds_errors_front.csv.
The samples are copied unchanged into one file (renumbered 1..N) with ids in cand_ids_search.csv, so any
checkpoint can be run on the search-time mesh of the candidates it did not pick.
"""
import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GG = ROOT.parents[1] / 'output/geometry_generation'
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)


def run_dir(m, s):
    if s == 0:
        return GG / ('search_025' if m == 'base' else 'search_026_aug0')
    return GG / f'search_027_{m}_s{s}'


E = pd.read_csv(ROOT / 'data/seeds_errors_front.csv')
E['key'] = E.surrogate + '_s' + E.opt_seed.astype(str) + '_' + E.id
hist = {}
rows, missing = [], []
tpl = None
with h5py.File(OUT / 'cand_search.h5.tmp', 'w') as out:
    grp = out.create_group('data')
    sid = 0
    for r in E.itertuples():
        d = run_dir(r.surrogate, r.opt_seed)
        if d not in hist:
            hist[d] = json.load(open(d / 'history.json'))
        h = hist[d]
        n = int(r.id[1:])
        rec = (h['evaluations'] if r.id[0] == 's' else h['baseline'])[n]
        assert rec.get('index', n) == n, (r.key, rec.get('index'))
        m = re.search(r'batch(\d+)_rollout[\\/]rollout_sample(\d+)_', rec['rollouts']['ver'])
        bfile = d / 'surrogate_batches' / f'batch{m.group(1)}.h5'
        if not bfile.exists():
            missing.append((r.key, str(bfile))); continue
        with h5py.File(bfile, 'r') as src:
            if tpl is None:
                src.copy('metadata', out)
                tpl = True
            sid += 1
            src.copy(f'data/{m.group(2)}', grp, name=str(sid))
        rows.append((sid, r.key))
    del out['metadata/splits']
    sp = out['metadata'].create_group('splits')
    sp.create_dataset('train', data=np.zeros(0, "int64"))
    sp.create_dataset('val', data=np.zeros(0, "int64"))
    sp.create_dataset('test', data=np.arange(1, sid + 1, dtype='int64'))
(OUT / 'cand_search.h5.tmp').replace(OUT / 'cand_search.h5')
pd.DataFrame(rows, columns=['sid', 'key']).to_csv(OUT / 'cand_ids_search.csv', index=False)
print(f'wrote {sid} samples; missing {len(missing)}')
for k, p in missing[:10]:
    print('missing', k, p)
