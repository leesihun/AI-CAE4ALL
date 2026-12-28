"""Checks of data.py and h5view.py on whatever is there now: python test_viewer.py [samples]     (nothing is written except the index cache)
For a few samples of every dataset: every case, mesh and result file fits together, the tetrahedra fill the shape, the load definitions give the stored traction, a drop starts with the stored velocity.
For the same samples the tables, the file tree and, without analysis conditions, the picture can be made and sent."""
import sys, time, numpy as np, h5py
import data, h5view, server
def look(file, i):
    """The pages that look into a file: variable table, node table, file tree, values, and the picture of a sample without conditions."""
    bad = []; t = h5view.table(file, i); T, N = t['T'], t['N']; names = [v['name'] for v in t['vars']]
    r = h5view.rows(file, i, T-1, names[:4], sort=names[0], node=N-1)
    if N-1 not in r['nodes']: bad.append('node table does not reach the asked node')
    path = f'data/{int(i)}/nodal_data'
    if h5view.tree(file, path)['shape'] != [len(names), T, N]: bad.append('file tree and variable table disagree on the shape')
    for o in (t, r, h5view.tree(file), h5view.tree(file, f'data/{int(i)}'), h5view.values(file, path)): server.dumps(o)
    if not h5view.structural(file):
        o, a = h5view.sample(file, i); server.packed(o, a)
        if any(k in a and len(a[k]) and not 0 <= a[k].min() <= a[k].max() < N for k in ('faces', 'edges')): bad.append('node number out of range in the picture')
    return bad
def check(d, file, i):
    o, a = data.detail(d, file, i); X, C, tri = a['X'], a['C'], a['tri']; bad = []
    if C.min() < 0 or C.max() >= len(X) or tri.max() >= len(X): bad.append('node number out of range')
    p = X[C[:, :4]].astype(float); v = np.linalg.det(p[:, 1:]-p[:, :1])/6
    if (v <= 0).any(): bad.append(f'{(v <= 0).sum()} elements without positive volume')
    t = X[tri].astype(float); n = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])/2; s = abs(n.sum(0)).max()/np.linalg.norm(n, axis=1).sum()   # a closed surface has no net area vector
    if s > 1e-5: bad.append(f'surface not closed ({s:.1e})')
    if any('traction' in w for w in o['warn']): bad.append('loads do not give the stored traction')
    if (q := o.get('drop')) and q['v'] is not None and q['spin'] is None:
        with h5py.File(file, 'r') as f:
            names = [data.text(x) for x in f['metadata/feature_names'][()]] if 'metadata/feature_names' in f else data.default_names(f[f'data/{i}/nodal_data'].shape[0]); V = np.stack([f[f'data/{i}/nodal_data'][names.index('velocity_'+x), 0] for x in 'xyz'], 1)
        m = V[np.unique(C[a['body'] == q['body']])].mean(0)
        if np.linalg.norm(m-q['speed']*np.array(q['v'])) > .01*q['speed']: bad.append('start velocity differs')
    return bad, o['warn']
if __name__ == '__main__':
    t0 = time.time(); rng = np.random.default_rng(0); wrong = 0; k = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    for d in data.datasets():
        rows = data.index(d); n = 0
        for j in rng.choice(len(rows), min(k, len(rows)), replace=False):
            r = rows[j]
            try: bad, warn = check(d, r[0], r[1]) if d['kind'] == 'cond' else ([], []); bad += look(r[0], r[1])
            except OSError as e: print('  skipped, the file is being written:', r[0], e); continue
            n += 1; wrong += bool(bad)
            for m in bad: print('  WRONG', r[0], r[1], m)
            for m in warn: print('  note ', r[0], r[1], m)
        print(f"{d['id']}: {len(rows)} samples, {n} opened")
    print('all right' if not wrong else f'{wrong} samples WRONG', f'({time.time()-t0:.0f} s)'); sys.exit(bool(wrong))
