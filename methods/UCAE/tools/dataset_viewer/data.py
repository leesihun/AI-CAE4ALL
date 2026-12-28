"""Lists the datasets and reads the structural ones with the files they were made from, for the dataset viewer.

What was applied comes from the rows of the .h5 file (found by their names, so every analysis type works).
The mesh file (.npz) adds the elements, the loaded faces and the contact faces; the case file (.json) adds the intended time history and the target level.
When those two are gone, the elements are rebuilt from mesh_edge and the loads are shown as one total.

Nothing is ever written next to the data. A dataset file is opened read-only and closed at once: an open handle would stop the build from replacing the file."""
import os, sys, re, json, glob, zlib, threading, collections, functools, numpy as np, h5py, names_more, h5view
EXE = getattr(sys, 'frozen', False); HERE = os.path.dirname(os.path.abspath(sys.executable if EXE else __file__))
def _suite_root(d):
    """The AI-CAE4ALL folder above d (the one holding AI_CAE4ALL_main.py), or '' when d is outside it."""
    while not os.path.isfile(os.path.join(d, 'AI_CAE4ALL_main.py')):
        if os.path.dirname(d) == d: return ''
        d = os.path.dirname(d)
    return d.replace('\\', '/')
REPO = _suite_root(HERE)          # source: methods/UCAE/tools/dataset_viewer; exe: output/ucae/tools
DATA = os.environ.get('DV_DATA', 'F:/CAE_datasets/foundation_model/structural'); BUILD = os.environ.get('DV_BUILD', 'F:/CAE_datasets/foundation_model/_typical_build')
CODE = os.environ.get('DV_CODE', REPO+'/output/ucae/archive/experiments/ucae_v1/research_20261224_structural_data/build'); CACHE = os.environ.get('DV_CACHE') or (REPO+'/output/ucae/dataset_viewer' if REPO else os.environ['LOCALAPPDATA'].replace('\\', '/')+'/dataset_viewer')
ROOT = os.environ.get('DV_ROOT') or os.path.dirname(DATA)                      # the other dataset files of the project
for p in (CODE, CODE+'/gallery'): sys.path.insert(0, p) if EXE and os.path.isdir(p) else sys.path.append(p)          # the .exe holds a copy of materials.py and names_ko.py; the files of the project, when there, are newer
sys.dont_write_bytecode = True
try: from materials import CARDS
except Exception: CARDS = {}
try: import names_ko
except Exception: names_ko = None

XYZ = 'xyz'; S6 = ['xx', 'yy', 'zz', 'xy', 'yz', 'zx']; v3 = lambda n: [f'{n}_{a}' for a in XYZ]
MATERIAL = ['youngs_modulus', 'poisson_ratio', 'thermal_expansion', 'density', 'rayleigh_alpha', 'rayleigh_beta', 'yield_strength', 'hardening_modulus', 'hyperelastic_c10', 'hyperelastic_d1', 'friction_coefficient']
def default_names(n):
    """Row names of the per-shape files, which do not store them (43 rows static, 49 rows time)."""
    mid = v3('velocity')+v3('acceleration') if n == 49 else []
    r = list(XYZ)+v3('displacement')+mid+[f'stress_{c}' for c in S6]+[f'strain_{c}' for c in S6]+['equivalent_plastic_strain', 'von_mises_stress']+v3('prescribed_displacement')+v3('traction')+v3('body_acceleration')+['temperature_change', 'time_step']+MATERIAL+['part_id']
    return r if len(r) == n else None
TITLE = dict(static='정적', static_contact='정적 접촉', static_thermal='정적 열응력', static_plastic='정적 소성', transient='동적', transient_contact='동적 접촉', transient_plastic='동적 소성')
MORE_TITLE = dict(deformed_abc='정적 (Deformed-ABC)')          # file names that are not an analysis group of the build
def title(g): return TITLE.get(g) or MORE_TITLE.get(g, g)
def ko(f, *a):
    try: return f(*a)
    except Exception: return ''
def kind_ko(fam, kind): return names_more.KIND.get(kind) or (ko(names_ko.ko, fam, kind) if names_ko else '')
@functools.lru_cache(None)
def cond_ko(s): return names_more.cond(s or '', cond_base)
def cond_base(s):
    if not names_ko: return ''
    if s in names_ko.COND: return names_ko.COND[s]
    for p, k in names_ko.CADPAT:
        if re.fullmatch(p, s): return k
    return ''
def mat_ko(s): return names_ko.MAT.get(s, '') if names_ko else ''
def split_cards(s):
    """Card names of a sample. The time runs join them with ', ', which also occurs inside some names."""
    if ';' in s or not s: return [q.strip() for q in s.split(';') if q.strip()]
    out = []; left = s
    while left:
        hit = max((c for c in CARDS if left == c or left.startswith(c+', ')), key=len, default=None)
        if hit is None: hit = left.split(', ')[0] if CARDS else left
        out.append(hit); left = left[len(hit)+2:]
    return out

_json = {}
def jload(p):
    """JSON file, read again only when it has changed."""
    t = os.stat(p).st_mtime_ns; q = _json.get(p)
    if q is None or q[0] != t: _json[p] = q = (t, json.load(open(p, encoding='utf8')))
    return q[1]

# ------------------------------------------------------------------ datasets
def runs():
    """Folders of the build that have a job list: path -> {shape: job}."""
    out = {}
    if not os.path.isdir(BUILD): return out
    for a in os.scandir(BUILD):
        if not a.is_dir(): continue
        for b in os.scandir(a.path):
            q = b.path+'/queue.json'
            if b.is_dir() and os.path.exists(q):
                try: out[b.path.replace('\\', '/')] = {j['name']: j for j in jload(q)}
                except Exception: pass
    return out
def pairs(folder):
    """name -> its files (name.h5, name_infer.h5) of a folder."""
    out = {}
    for f in sorted(glob.glob(folder+'/*.h5')): out.setdefault(re.sub(r'_infer$', '', os.path.basename(f)[:-3]), []).append(f.replace('\\', '/'))
    return {n: sorted(f, key=lambda p: p.endswith('_infer.h5')) for n, f in out.items()}
def conditions(f):
    """True when the file has the rows of the analysis conditions. A file that cannot be read now is taken to have them."""
    try: return h5view.structural(f)
    except (OSError, KeyError, ValueError, StopIteration): return True
def datasets():
    """Everything that can be opened now: structural files, the other dataset files, then runs whose group has no finished file yet."""
    out = []; R = runs(); done = set(); S = pairs(DATA)
    def add(i, n, t, f, kind): out.append(dict(id=i, group=n, title=t, state='완료', kind=kind, files=f, note=' + '.join(os.path.basename(q) for q in f)))
    for n in sorted(S, key=lambda n: (list(TITLE).index(n) if n in TITLE else 99, n)): done.add(n); add(n, n, title(n), S[n], 'cond' if conditions(S[n][0]) else 'plain')
    if os.path.abspath(ROOT) != os.path.abspath(DATA):
        for n, f in pairs(ROOT).items(): add('root:'+n, n, n, f, 'plain')
    for r, jobs in sorted(R.items()):
        for g in sorted({g for j in jobs.values() for g in j['groups']}):
            o = f'{r}/out/{g}'
            if g in done or not os.path.isdir(o): continue
            k = sum(e.name.endswith('.h5') for e in os.scandir(o)); total = sum(g in j['groups'] for j in jobs.values()); tag = '/'.join(r.split('/')[-2:])
            if k: out.append(dict(id=f'{tag}:{g}', group=g, title=title(g), state=f'계산 중 {k}/{total}' if k < total else f'계산 끝 {k}', kind='cond', files=[], run=r, note=f'작업 폴더 {tag}, 형상 {k}/{total}개'))
    return out
def check_file(d, file):
    """Only files of the dataset may be opened."""
    if file not in d['files'] and not (d.get('run') and file.startswith(f'{d["run"]}/out/{d["group"]}/') and '..' not in file): raise KeyError('이 데이터셋에 없는 파일입니다.')

COLS = ['file', 'i', 'split', 'shape', 'family', 'kind', 'kind_ko', 'load', 'support', 'materials', 'moved', 'contact', 'history', 'nodes', 'cells', 'strength', 'max_disp', 'frames', 'dt', 'dt_f1', 'f1', 'zeta', 'case_ko', 'support_ko', 'extra']
def text(v): return v.decode() if isinstance(v, bytes) else v.item() if isinstance(v, np.generic) else v
def record(a, split, file, i):
    g = lambda k, d=None: text(a.get(k, d)); f = lambda k: None if g(k) is None else float(g(k)); fam, kind = g('family', ''), g('kind', '')
    return [file, int(i), split, g('filename_id') or g('source_filename', ''), fam, kind, kind_ko(fam, kind), g('load', ''), g('support', ''), split_cards(g('materials', '')), g('moved', 'no'), int(str(g('contact', False)) == 'True'), g('history', ''), int(g('num_nodes', 0)), int(g('num_cells', 0)), f('strength_ratio'), f('max_disp'), int(g('num_timesteps', 1)), f('dt'), f('dt_f1'), f('first_frequency'), f('damping_ratio'), '', '']
SKIP = {'num_nodes', 'num_edges', 'num_timesteps', 'times', 'filename_id'}
def number(v):
    if isinstance(v, str):
        try: v = float(v)
        except ValueError: return v[:60]
    return None if isinstance(v, float) and not np.isfinite(v) else v
def plain_record(a, split, file, i):
    """Record of a sample without analysis conditions: its name, size and whatever its metadata says (kept in `extra`)."""
    g = lambda k, d=None: text(a.get(k, d))
    extra = {}
    for k in sorted(a.keys(), key=lambda k: (k.startswith('geom_'), k)):          # each attribute is a read of its own: stop early
        if len(extra) == 32: break
        if k not in SKIP:
            v = a[k]
            if np.ndim(v) == 0: extra[k] = number(text(v))
    return [file, int(i), split, str(g('filename_id', i)), '', '', '', '', '', [], 'no', 0, '', int(float(g('num_nodes', 0))), None, None, None, int(float(g('num_timesteps', 1))), None, None, None, None, extra]
def read_h5(p, packed, step=400, plain=False, prog=None):
    """Records of one file; the file is opened again every `step` samples so that no handle is held for long."""
    with h5py.File(p, 'r') as f:
        ids = sorted(f['data'], key=int); sp = {}
        if packed and 'metadata/splits' in f:
            for k, d in f['metadata/splits'].items(): sp.update({int(j): k for j in np.asarray(d[()]).reshape(-1)})
    base = 'infer' if p.endswith('_infer.h5') else 'train' if packed else '-'; out = []
    for a in range(0, len(ids), step):
        with h5py.File(p, 'r') as f:
            for i in ids[a:a+step]:
                q = f[f'data/{i}']; args = (q['metadata'].attrs if 'metadata' in q else {}, sp.get(int(i), base), p, i)
                out.append(plain_record(*args) if plain else record(*args)+[None])
        if prog is not None: prog['done'] += len(ids[a:a+step])
    return out
_index = {}; _locks = collections.defaultdict(threading.Lock); VERSION = 6
def index(d, prog=None):
    """Records of a dataset. Kept on disk by file, size and time, so only new or changed files are read."""
    fs = d['files'] or sorted((e.path.replace('\\', '/') for e in os.scandir(f'{d["run"]}/out/{d["group"]}') if e.name.endswith('.h5')))
    with _locks[d['id']]:
        c = _index.get(d['id'])
        if c is None:
            c = {}; q = cache_path(d['id'])
            if os.path.exists(q):
                try:
                    j = json.load(open(q, encoding='utf8')); c = j['files'] if j['version'] == VERSION else {}
                except Exception: c = {}
        new = {}; old = []; changed = len(c) != len(fs); plain = d['kind'] == 'plain'
        for p in fs:
            try:
                s = os.stat(p); k = [s.st_size, s.st_mtime_ns]
                if p in c and c[p][0] == k: new[p] = c[p]
                else:
                    old.append((p, k))
                    if prog is not None:
                        with h5py.File(p, 'r') as f: prog['total'] += len(f['data'])
            except (OSError, KeyError): continue                    # replaced or removed at this moment: next time
        for p, k in old:
            try: new[p] = [k, read_h5(p, bool(d['files']), plain=plain, prog=prog)]; changed = True
            except (OSError, KeyError): continue
        _index[d['id']] = new
        if changed:
            os.makedirs(CACHE, exist_ok=True); q = cache_path(d['id']); json.dump(dict(version=VERSION, files=new), open(q+'.tmp', 'w', encoding='utf8'), ensure_ascii=False); os.replace(q+'.tmp', q)
    b, kd, kk, ld, su = (COLS.index(k) for k in ('family', 'kind', 'kind_ko', 'load', 'support')); out = []
    for p in fs:                                                    # Korean names are not kept on disk: the name tables may still grow
        for r in new[p][1] if p in new else []: x = r[22]; r = list(r[:22]); r[kk] = kind_ko(r[b], r[kd]); out.append(r+[cond_ko(r[ld]), cond_ko(r[su]), x])
    return out
def cache_path(i): return f'{CACHE}/index_{re.sub("[^A-Za-z0-9_]+", "_", i)}_{zlib.crc32((DATA+BUILD+ROOT).encode()):08x}.json'
def dataset(i): return next((d for d in datasets() if d['id'] == i), None)

# ------------------------------------------------------------------ geometry
FACES = np.array([[0, 2, 1, 6, 5, 4], [0, 1, 3, 4, 8, 7], [1, 2, 3, 5, 9, 8], [2, 0, 3, 6, 7, 9]])          # faces of a 10-node tetrahedron seen from outside
ED = np.array([[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]])                                              # corner pairs of the middle nodes 4 .. 9
def skin(C):
    """Faces that belong to one element only: node numbers (t, 6), element of each."""
    F = C[:, FACES].transpose(1, 0, 2).reshape(-1, 6); _, ix, ct = np.unique(np.sort(F[:, :3], 1), axis=0, return_index=True, return_counts=True); ix = np.sort(ix[ct == 1]); return F[ix], ix % len(C)
def rebuild(X, edge):
    """10-node tetrahedra from the half edges (corner, middle): every four corners that are all joined, without the ones that only look like an element."""
    a, b = np.sort(edge, 0); deg = np.bincount(np.r_[a, b], minlength=len(X)); u = np.r_[a, b]; w = np.r_[b, a]; o = np.lexsort((w, u)); u, w = u[o], w[o]; start = np.searchsorted(u, np.arange(len(X)+1))
    # a middle node lies half way between its two neighbours; corners have more than two
    m = np.nonzero(deg == 2)[0]; p = np.stack([w[start[m]], w[start[m]+1]], 1); ok = (deg[p] != 2).all(1); m, p = m[ok], np.sort(p[ok], 1); N = len(X)
    k = p[:, 0].astype(np.int64)*N+p[:, 1]; o = k.argsort(); k, m, p = k[o], m[o], p[o]
    def find(i, j): q = np.minimum(i, j).astype(np.int64)*N+np.maximum(i, j); z = np.minimum(np.searchsorted(k, q), len(k)-1); return np.where(k[z] == q, m[z], -1)
    nx = [np.zeros(0, int)]*N; cut = np.searchsorted(p[:, 0], np.arange(N+1)); [nx.__setitem__(i, p[cut[i]:cut[i+1], 1]) for i in np.unique(p[:, 0])]; T = []
    for i, j in p:                                                    # corners i < j < c < d
        c = np.intersect1d(nx[i], nx[j], assume_unique=True)
        if len(c) > 1: x, y = np.triu_indices(len(c), 1); T.append(np.c_[np.full(len(x), i), np.full(len(x), j), c[x], c[y]])
    if not T: return np.zeros((0, 10), int)
    T = np.concatenate(T); T = T[find(T[:, 2], T[:, 3]) >= 0]; P = X[T]; V = np.linalg.det(P[:, 1:]-P[:, :1])/6; T[V < 0] = T[V < 0][:, [0, 2, 1, 3]]; V = np.abs(V); size = np.linalg.norm(P[:, ED[:, 0]]-P[:, ED[:, 1]], axis=2).mean(1); T, V = T[V > 1e-5*size**3], V[V > 1e-5*size**3]
    bad = np.zeros(len(T), bool); F = np.concatenate([np.delete(T, q, 1) for q in range(4)]); top_ = np.concatenate([T[:, q] for q in range(4)]); own = np.tile(np.arange(len(T)), 4); F.sort(1); o = np.lexsort(F.T[::-1]); F, top_, own = F[o], top_[o], own[o]
    for s in range(1, 6):                                             # pairs of candidates with a common face
        same = np.nonzero((F[s:] == F[:-s]).all(1))[0]; i, j = same, same+s; d, e = top_[i], top_[j]; f = F[i]; A = np.stack([X[f[:, 1]]-X[f[:, 0]], X[f[:, 2]]-X[f[:, 0]], X[d]-X[f[:, 0]]], 2); q = np.linalg.solve(A, (X[e]-X[f[:, 0]])[..., None])[..., 0]; lam = np.c_[1-q.sum(1), q]; joined = find(d, e) >= 0; t = 1e-9
        inside = joined & (lam > t).all(1); bad[own[i[inside]]] = True                                    # the other top lies inside this one
        q = np.linalg.solve(np.stack([A[:, :, 0], A[:, :, 1], X[e]-X[f[:, 0]]], 2), (X[d]-X[f[:, 0]])[..., None])[..., 0]; bad[own[j[joined & (np.c_[1-q.sum(1), q] > t).all(1)]]] = True
        z = lam[:, 3]; h = 1/(1-np.minimum(z, -1e-300)); hit = lam[:, :3]*h[:, None]; pierce = joined & (z < 0) & (np.c_[hit[:, 0]+(1-h)*0, hit[:, 1], hit[:, 2]] > t).all(1); bad[own[i[pierce]]] = bad[own[j[pierce]]] = True          # the edge between the tops goes through the face
    T = T[~bad]; return np.c_[T, np.stack([find(T[:, x], T[:, y]) for x, y in ED], 1)]
def groups(C, N):
    """Smallest node number of the connected group each node belongs to."""
    p = np.arange(N)
    while True:
        m = np.repeat(p[C].min(1), C.shape[1]); q = p.copy(); np.minimum.at(q, C.reshape(-1), m); np.minimum.at(q, p[C].reshape(-1), m)
        while (q[q] != q).any(): q = q[q]
        if (q == p).all(): return p
        p = q
def quality(X, C):
    """Signed inverse condition number of each element (1 = regular tetrahedron), the measure minSICN of gmsh, and the mean edge length."""
    P = X[C[:, :4]]; J = (P[:, 1:]-P[:, :1]).transpose(0, 2, 1); W = np.array([[1, .5, .5], [0, 3**.5/2, 3**.5/6], [0, 0, (2/3)**.5]]); S = J@np.linalg.inv(W); d = np.linalg.det(S); h = np.linalg.norm(P[:, ED[:, 0]]-P[:, ED[:, 1]], axis=2).mean(1)
    with np.errstate(all='ignore'): q = 3/(np.linalg.norm(S, axis=(1, 2))*np.linalg.norm(np.linalg.inv(S+(np.abs(d) < 1e-300)[:, None, None]*np.eye(3)), axis=(1, 2)))
    return q*np.sign(d), h, np.abs(d)*np.linalg.det(W)/6

# ------------------------------------------------------------------ one sample
def find_case(shape, group, ratio, prefer=None):
    """Mesh file, case file and report of a sample. The sample is recognised by its group and its strength ratio, which is stored with all digits."""
    best = None
    for r, jobs in sorted(runs().items(), key=lambda q: q[0] != prefer):
        j = jobs.get(shape)
        if not j or group not in j['groups']: continue
        p = f'{r}/out/done/{shape}.json'
        if not os.path.exists(p) or not os.path.exists(j['case']): continue
        done = jload(p); case = jload(j['case']); key = next((k for k in ('transient', 'static') if k in case), None)
        if not key: continue
        L = [(n, c) for n, c in enumerate(case[key]) if c['group'] in j['groups']]; hit = next((k for k, d in enumerate(done['cases']) if d['group'] == group and 'failed' not in d and d.get('strength_ratio') == ratio), None)
        if hit is None or len(L) != len(done['cases']): continue
        n, c = L[hit]; tag = [q for q in done['runs'] if re.fullmatch(rf'[cpd]{n}\d' if group.startswith('static') or c.get('drop') else rf't{n}\d' if group.endswith('contact') else f't{n}', q['tag'])]
        return dict(run=r, job=j, done=done, report=done['cases'][hit], case=case, item=c, number=n, solver=tag)
    return best
class Rows:
    """Rows of a sample by name."""
    def __init__(s, g, names): s.g = g; s.d = g['nodal_data']; s.n = {k: i for i, k in enumerate(names)}; s.T, s.N = s.d.shape[1:]; s.a = {k: text(v) for k, v in g['metadata'].attrs.items()}
    def at(s, k, t=0): return s.d[s.n[k], t] if k in s.n else np.full(s.N, np.nan, np.float32)
    def vec(s, k, t=0): return np.stack([s.at(f'{k}_{a}', t) for a in XYZ], 1)
    def series(s, k, full=False):
        """Vector row over time -> frame of the largest value, its vectors (N, 3), its share at every frame, and with full=True all values."""
        first = s.vec(k, -1); on = np.isfinite(first).any(1); T = s.T
        if not on.any(): return None
        if k.startswith('prescribed') and s.a.get('moved', 'no') == 'no' and all(not np.nan_to_num(s.vec(k, t)).any() for t in {T//3, 2*T//3}): return dict(on=on, peak=0, v=first, f=np.zeros(T), all=None)          # nothing moves
        if T == 1 or T == 2: return dict(on=on, peak=T-1, v=first, f=np.array([1.] if T == 1 else [0., 1.]), all=first[None] if T == 1 else np.stack([s.vec(k, 0), first]))
        i = [s.n[f'{k}_{a}'] for a in XYZ]
        if full: A = np.nan_to_num(np.stack([s.d[j][:, on] for j in i], 2)); m = np.linalg.norm(A, axis=2).max(1); p = int(m.argmax()); v = np.full((s.N, 3), np.nan); v[on] = A[p]; v[~np.isfinite(first)] = np.nan
        else:                                                       # a few frames show where it is largest, then one component is read at every frame
            pr = list(range(0, T, 5)); Q = [s.vec(k, t) for t in pr]; m = [np.nanmax(np.abs(q)) for q in Q]; p = pr[int(np.argmax(m))]; v = Q[int(np.argmax(m))]; c = int(np.nanargmax(np.nanmax(np.abs(v), 0))); A = s.d[i[c]][:, on][..., None] if max(m) > 0 else np.zeros((T, on.sum(), 1)); v_ = v[on][:, [c]]
            f = (np.nan_to_num(A)*np.nan_to_num(v_)).sum((1, 2))/max((np.nan_to_num(v_).astype(float)**2).sum(), 1e-300); j = int(np.abs(f).argmax())
            if j != p and f[j]: p = j; v = s.vec(k, j); f = f/f[j]      # the largest frame lay between the probed ones
            return dict(on=on, peak=p, v=v, f=f, all=None)
        w = A[p].astype(float); return dict(on=on, peak=p, v=v, f=(A*w).sum((1, 2))/max((w*w).sum(), 1e-300), all=A)
def unit_field(X, tri, tv):
    """Nodal tractions of a load of strength 1, as h5out/run_ccx write them: area-weighted mean over the loaded triangles; also area, force and moment about the centre of the area."""
    p = X[tri[:, :3]]; ar = np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1)/2; W = np.zeros(len(X)); t = np.zeros((len(X), 3)); np.add.at(W, tri, ar[:, None]); np.add.at(t, tri, tv*ar[:, None, None]); t /= np.maximum(W, 1e-300)[:, None]
    mid = tv[:, 3:].mean(1); F = (mid*ar[:, None]).sum(0); c = (p.mean(1)*ar[:, None]).sum(0)/ar.sum(); xm = X[tri[:, 3:]]; M = (np.cross(xm-c, tv[:, 3:]).mean(1)*ar[:, None]).sum(0); return t, float(ar.sum()), F, M, c
def arrows(X, tri, tv, n=70):
    """At most n well spread triangles with their mean traction."""
    c = X[tri[:, :3]].mean(1); v = tv[:, 3:].mean(1)
    if len(c) > n:
        i = [int(np.linalg.norm(c-c.mean(0), axis=1).argmax())]; d = np.linalg.norm(c-c[i[0]], axis=1)
        for _ in range(n-1): j = int(d.argmax()); i.append(j); d = np.minimum(d, np.linalg.norm(c-c[j], axis=1))
        c, v = c[i], v[i]
    return c.astype(np.float32), v.astype(np.float32)
def moved_nodes(X, on, V, n=50):
    i = np.nonzero(on)[0]; c, v = X[i], V[i]
    if len(i) > n:
        k = [0]; d = np.linalg.norm(c-c[0], axis=1)
        for _ in range(n-1): j = int(d.argmax()); k.append(j); d = np.minimum(d, np.linalg.norm(c-c[j], axis=1))
        c, v = c[k], v[k]
    return c.astype(np.float32), np.nan_to_num(v).astype(np.float32)
HELD = {1: 'x', 2: 'y', 4: 'z', 3: 'x·y', 5: 'x·z', 6: 'y·z', 7: 'x·y·z'}
def finite(v): v = v[np.isfinite(v)]; return v
def val(v): v = finite(np.asarray(v)); return None if not v.size else float(v.min()) if v.min() == v.max() else [float(v.min()), float(v.max()), float(np.median(v))]
def detail(d, file, i):
    """Everything the page shows of one sample: (dictionary, arrays)."""
    check_file(d, file)
    out = {}; arr = {}
    with h5py.File(file, 'r') as f:
        names = [text(q) for q in f['metadata/feature_names'][()]] if 'metadata/feature_names' in f else default_names(f[f'data/{i}/nodal_data'].shape[0])
        if names is None: raise ValueError('행 이름이 없는 파일입니다.')
        root = {k: text(v) for k, v in f.attrs.items() if k in ('unit_system', 'physics_info')}; r = Rows(f[f'data/{i}'], names); A = r.a
        X = np.stack([r.at(k) for k in XYZ], 1).astype(np.float64); N = r.N; info = json.loads(root['physics_info']) if root.get('physics_info') else {}
        group = d['group'] if d['group'] in TITLE else info.get('analysis') or d['group']          # deformed_abc.h5 holds static analyses
        c = find_case(A.get('filename_id', ''), group, A.get('strength_ratio'), d.get('run'))
        edge = f[f'data/{i}/mesh_edge'][()] if c is None or c['item'].get('drop') else None
        W = r.series('prescribed_displacement'); tr = r.series('traction', True); ba = r.series('body_acceleration')
        dT = r.at('temperature_change', -1); mu = r.at('friction_coefficient'); part = np.nan_to_num(r.at('part_id'), nan=1).astype(int); mats = {k: r.at(k) for k in MATERIAL}; dt = val(r.at('time_step'))
    # ---- elements
    z = None; meta = {}; how = 'mesh 파일(.npz)의 요소'; warn = []
    if c and os.path.exists(c['job']['mesh']):
        q = np.load(c['job']['mesh']); z = {k: q[k] for k in q.files}; meta = json.loads(str(z['meta'])); s = c['job']['case'][:-5]+'.npz'
        if os.path.exists(s): s = np.load(s); z.update({k: s[k] for k in s.files})
        meta['load'] = meta['load']+c['case'].get('new_loads', [])
    if z is not None and len(z['X']) == N and np.abs(z['X']-X).max() <= 1e-5*np.ptp(X, 0).max(): C, body = z['C'], z['body']; tri, te = z['tri'], z['te']
    else:
        if edge is None:
            with h5py.File(file, 'r') as f: edge = f[f'data/{i}/mesh_edge'][()]
        n0 = len(z['X']) if z is not None else 0
        if c and c['item'].get('drop') and 0 < n0 < N:                # the build turned the shape and put a floor plate under it: that mesh was not kept
            keep = (edge >= n0).all(0); C = np.concatenate([z['C'], rebuild(X[n0:], edge[:, keep]-n0)+n0]); body = np.r_[np.zeros(len(z['C']), int), np.ones(len(C)-len(z['C']), int)]; how = 'mesh 파일의 요소 + 바닥판은 mesh_edge로 복원'
        else: C = rebuild(X, edge); body = None; how = 'mesh_edge로 복원한 요소'
        z = None; tri, te = skin(C)
        if len(C) != A.get('num_cells', len(C)): warn.append(f'복원한 요소 {len(C):,}개와 기록된 요소 수 {A["num_cells"]:,}개가 다릅니다.')
    C = C.astype(np.int64); pm = part[C]; w = np.array([np.bincount(q).argmax() for q in pm]) if part.max() > part.min() else np.full(len(C), part[0])
    if z is not None: w = z['part'].astype(int)+1
    if body is None:                                                 # bodies = groups of elements without a common node
        g = groups(C, N); body = np.unique(g[C[:, 0]], return_inverse=True)[1]
    ql, h, vol = quality(X, C); D = float(np.linalg.norm(np.ptp(X, 0))); names_b = ['떨어지는 형상', '바닥판'] if '바닥판' in how else meta.get('bodies') or []
    arr.update(X=X.astype(np.float32), C=C.astype(np.int32), tri=np.asarray(tri, np.int32), te=np.asarray(te, np.int32), part=w.astype(np.int32), body=np.asarray(body, np.int32), h=h.astype(np.float32), q=ql.astype(np.float32))
    out['mesh'] = dict(nodes=N, corners=int(len(np.unique(C[:, :4]))), cells=len(C), faces=len(tri), edges=int(A.get('num_edges', 0)), size=np.ptp(X, 0).tolist(), D=D, h=[float(q) for q in (h.min(), np.median(h), h.max())], q=[float(q) for q in (ql.min(), np.median(ql))], volume=float(vol.sum()), how=how, bodies=int(np.max(body))+1,
                       **{k: meta[k] for k in ('variant', 'seed', 't', 'node_target', 'min_quality', 'volume_error', 'straightened', 'mesh_scale', 'size_factor', 'inside_corner_edges', 'cad_unit') if meta.get(k) is not None and c})
    # ---- parts and materials
    cards = split_cards(A.get('materials', '')); P = []
    for p in np.unique(w):
        on = part == p; e = w == p; on = on if on.any() else np.isin(np.arange(N), C[e]); b = np.unique(np.asarray(body)[e]); nm = cards[p-1] if 0 < p <= len(cards) else cards[0] if len(cards) == 1 else ''
        P.append(dict(id=int(p), card=nm, card_ko=mat_ko(nm), body=[names_b[j] if j < len(names_b) else '' for j in b], cells=int(e.sum()), volume=float(vol[e].sum()), strength=CARDS.get(nm, {}).get('strength'), **{k: (lambda q: q if not isinstance(q, list) else q[2])(val(v[on])) for k, v in mats.items() if k != 'friction_coefficient'})); P[-1]['mass'] = None if P[-1]['density'] is None else P[-1]['density']*P[-1]['volume']
    out['parts'] = P
    # ---- held and moved nodes
    hold = np.zeros(N, np.uint8); mv = np.zeros((N, 3), np.float32); out['held'] = None
    if W:
        fin = np.isfinite(W['v']); hold = (fin*[1, 2, 4]).sum(1).astype(np.uint8); mv = np.nan_to_num(W['v']).astype(np.float32); s = np.linalg.norm(mv, axis=1); m = float(s.max()); on = s > 1e-3*m if m > 0 else np.zeros(N, bool)
        t3 = tri[:, :3]; p = X[t3]; ar = np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1)/2; hf = (hold[tri] > 0).all(1)
        out['held'] = dict(name=A.get('support', ''), ko=cond_ko(A.get('support', '')), nodes=int((hold > 0).sum()), area=float(ar[hf].sum()), masks=[[HELD[int(k)], int(n)] for k, n in zip(*np.unique(hold[hold > 0], return_counts=True))])
        if m > 0:
            arr['mvp'], arr['mvv'] = moved_nodes(X, on, mv); u = mv[on]; same = np.abs(u-u.mean(0)).max() < 1e-3*m
            mo = next((a['moved'] for a in (c['item'].get('acts') or []) if 'moved' in a), c['item'].get('moved')) if c else None
            out['moved'] = dict(what=A.get('moved', ''), amount=m, rel=m/D, dir=(u.mean(0)/m).tolist() if same else None, nodes=int(on.sum()), f=np.round(W['f'], 6).tolist(), detail=mo)
    arr['hold'] = hold; arr['mv'] = mv
    # ---- loads
    L = []; tp = np.zeros((N, 3), np.float32); item = c['item'] if c else {}; acts = {a['load']: a for a in item.get('acts') or [] if 'load' in a}; use = [(l, a['weight'], a['hist']) for l, a in acts.items()]+[(l, k, dict(kind='steady')) for l, k in item.get('steady') or []] if c and 'acts' in item else [(l, k, None) for l, k in (item.get('whole') or item.get('loads') or [])]
    if tr: tp = np.nan_to_num(tr['v']).astype(np.float32)
    on = tr['on'] if tr else np.zeros(N, bool); fields = []; peak = float(np.abs(tp).max())
    if z is not None and tr:
        for l, k, hh in use:
            if f'lt{l}' in z: fields.append((l, k, hh, *unit_field(X, z[f'lt{l}'], z[f'lv{l}'])))
    if fields:
        A_ = np.stack([q[3][on].reshape(-1) for q in fields], 1); sc = np.linalg.norm(A_, axis=0); Y = np.nan_to_num(tr['all'] if r.T > 2 else tr['all'][:, on]).reshape(r.T, -1).astype(float).T; G = np.linalg.lstsq(A_/sc, Y, rcond=1e-6)[0]/sc[:, None]; res = float(np.abs(A_@G-Y).max()/max(np.abs(Y).max(), 1e-300))
        if res > 1e-3 and peak > 0: warn.append(f'저장된 traction과 하중 정의의 차이가 {res:.1%}입니다. 하중을 합계로 표시합니다.'); fields = []
        else: out['load_residual'] = res
    for (l, k, hh, t, area, F, M, ctr), g in zip(fields, G if fields else []):
        d_ = meta['load'][l]; g = np.asarray(g); m = float(g[np.abs(g).argmax()]); j = len(L); lt, lv = z[f'lt{l}'], z[f'lv{l}']; arr[f'lt{j}'] = lt.astype(np.int32); arr[f'ap{j}'], arr[f'av{j}'] = arrows(X, lt, lv*m); arr[f'tn{j}'] = (t*m).astype(np.float32)          # nodal traction of this load at its peak
        L.append(dict(name=d_.get('name', d_['type']), ko=cond_ko(d_.get('name', '')), type=d_['type'], dir=d_.get('v'), area=area, weight=k, hist=hh, f=(g/m if m else g*0).round(6).tolist(), amount=m, force=(F*m).tolist(), moment=(M*m).tolist(), center=ctr.tolist(), traction=float(np.linalg.norm(lv, axis=2).max()*abs(m)), new=d_.get('radius') is not None))
    if tr and peak > 0 and not fields:
        if r.T <= 2 or np.abs(np.nan_to_num(tr['all'])-tr['f'][:, None, None]*tp[on]).max() < 1e-3*peak: arr['tn0'] = tp          # one pattern at every frame
        ft = tri[(on[tri]).all(1)]; tv = tp[ft].astype(float); t, area, F, M, ctr = unit_field(X, ft, tv) if len(ft) else (0, 0., np.zeros(3), np.zeros(3), X.mean(0)); arr['lt0'] = ft.astype(np.int32); arr['ap0'], arr['av0'] = arrows(X, ft, tv) if len(ft) else (np.zeros((0, 3), np.float32),)*2
        L.append(dict(name=A.get('load', ''), ko=cond_ko(A.get('load', '')), type='sum', dir=None, area=area, weight=None, hist=None, f=np.round(tr['f'], 6).tolist(), amount=1., force=F.tolist(), moment=M.tolist(), center=ctr.tolist(), traction=float(np.linalg.norm(tp, axis=1).max())))
    if ba and np.nanmax(np.abs(ba['v'])) > 0:
        a = np.nan_to_num(ba['v']).astype(float); s = np.linalg.norm(a, axis=1); f = np.round(ba['f'], 6).tolist(); arr['ba'] = a.astype(np.float32); i_ = np.linspace(0, N-1, min(N, 60)).astype(int); q = dict(name='', ko='', area=None, weight=None, hist=None, f=f, traction=None, volume_load=True)
        if np.abs(a-a.mean(0)).max() < 1e-4*s.max(): q.update(type='g', name='gravity' if abs(s.max()-9.81) < 1e-3 else 'uniform acceleration', ko='중력' if abs(s.max()-9.81) < 1e-3 else '균일 가속도', dir=(a.mean(0)/s.max()).tolist(), amount=float(s.max()))
        else:
            B, _, rank, _ = np.linalg.lstsq(np.c_[X-X.mean(0), np.ones(N)], a, rcond=None); w2, V = np.linalg.eigh((B[:3]+B[:3].T)/2); o2 = float((w2[1]+w2[2])/2); err = float(np.abs(np.c_[X-X.mean(0), np.ones(N)]@B-a).max()/s.max())          # a = omega^2 (distance vector from the axis)
            u = next(((meta['load'][l], k, hh) for l, k, hh in use if meta['load'][l]['type'] == 'rot'), None) if c else None
            if err < 1e-3 and abs(w2[0]) < 1e-3*o2: q.update(type='rot', dir=V[:, 0].tolist(), amount=o2**.5, name='rotation', ko='회전')
            else: q.update(type='body', amount=float(s.max()), dir=None, name='body acceleration', ko='체적력')
            if u: q.update(name=u[0].get('name', 'rotation'), ko=cond_ko(u[0].get('name', '')) or '회전', weight=u[1], hist=u[2], dir=u[0]['v'], point=u[0].get('p'))
        arr[f'ap{len(L)}'], arr[f'av{len(L)}'] = X[i_].astype(np.float32), a[i_].astype(np.float32); L.append(q)
    out['loads'] = L; arr['tr'] = tp
    if np.abs(np.nan_to_num(dT)).max() > 0: out['thermal'] = dict(range=[float(np.nanmin(dT)), float(np.nanmax(dT))], text=c['case'].get('use', {}).get('thermal') if c else None); arr['dT'] = np.nan_to_num(dT).astype(np.float32)
    # ---- contact
    con = np.isfinite(mu)
    if con.any():
        K = []; ct = np.full(len(tri), -1, np.int32); side = np.zeros(len(tri), np.int32)
        if z is not None and meta.get('contact'):
            for j, q in enumerate(meta['contact']):
                a, b = z[f'cs{j}'], z[f'cm{j}']; ct[a] = ct[b] = j; side[b] = 1; e = [P[int(w[te[k[0]]])-1]['youngs_modulus'] for k in (a, b)]; e = [x for x in e if x]; hh = float(np.linalg.norm(X[tri[a][:, 0]]-X[tri[a][:, 1]], axis=1).mean()); nm = lambda k: names_b[k] if k < len(names_b) else f'body {k+1}'
                K.append(dict(slave=nm(q['slave']), master=nm(q['master']), area=q['area'], faces=[len(a), len(b)], stiffness=10*min(e)/hh if e else None))
        else: q = con[tri].all(1); ct[q] = 0; K.append(dict(slave='', master='', area=None, faces=[int(q.sum())], stiffness=None)); side[:] = np.asarray(body)[te] % 2
        out['contact'] = dict(mu=val(mu), pairs=K); arr['ct'] = ct; arr['cs'] = side
    # ---- time stepping
    g = lambda k: A.get(k); n = r.T
    if dt is not None and n > 1:
        q = dict(frames=n, dt=dt, total=dt*(n-1), substeps=g('substeps'), f1=g('first_frequency'), fd=g('driven_frequency'), dt_f1=g('dt_f1'), zeta=g('damping_ratio'), alpha=val(mats['rayleigh_alpha']), beta=val(mats['rayleigh_beta']), phi=item.get('phi'), history=g('history'))
        out['time'] = q
    if item.get('drop') or 'impact_speed' in A: out['drop'] = falling(item.get('drop') or {}, c['case'].get('floor') if c else None, names_b, g('falling_body'), g('impact_speed'), X, C, np.asarray(body))
    if out.get('moved') and item.get('acts'): out['moved']['hist'] = item['acts'][0].get('hist')
    # ---- solver and files
    out['solver'] = dict(settings=settings(group, item, out), info={k: v for k, v in info.items() if not k.endswith('_rows')}, runs=[{k: q[k] for k in ('increments', 'iterations', 'seconds', 'tag', 'ok')} for q in (c['solver'] if c else [])], report=c['report'] if c else None)
    out['item'] = {k: v for k, v in item.items() if k in ('stress', 'disp', 'physical', 'alone', 'plastic', 'zeta', 'phi', 'thermal')}
    out['files'] = [[t, p] for t, p in (('데이터셋', file), ('mesh', c and c['job']['mesh']), ('조건', c and c['job']['case']), ('계산 기록', c and f'{c["run"]}/out/done/{A.get("filename_id")}.json')) if p]
    if c is None: warn.append('이 표본의 조건 파일(.json)을 찾지 못했습니다. 저장된 행에서 읽은 값만 표시합니다.')
    out.update(attrs={k: v for k, v in A.items()}, shape=A.get('filename_id'), family=A.get('family'), kind=A.get('kind'), kind_ko=kind_ko(A.get('family'), A.get('kind')), view='cond', frames=int(r.T), vars=h5view.variables(file), load=A.get('load'), load_ko=cond_ko(A.get('load', '')), group=d['group'], title=title(d['group']), warn=warn, i=int(i), file=file)
    return out, arr
def falling(q, floor, names, b, speed, X, C, body):
    """Start of a drop. With a floor plate the build stores the shape turned, floor['down'] -> -z (floored() in run_tr.py), so the directions of the case file are turned too."""
    b = int(b if b is not None else q.get('body') or 0); on = np.unique(C[body == b]) if (body == b).any() else np.arange(len(X)); x = X[on]; v, turn = q.get('v'), q.get('turn'); T = np.eye(3); down = None
    if q and q.get('body') is None and floor:
        down = np.array(floor['down'], float); down /= np.linalg.norm(down); a = np.cross(down, np.eye(3)[np.abs(down).argmin()]); a /= np.linalg.norm(a); T = np.array([a, np.cross(a, down), -down]); T[1] *= np.sign(np.linalg.det(T))
    v = None if v is None else T@np.array(v, float); v = None if v is None else v/np.linalg.norm(v); w = None if turn is None or speed is None else T@np.array(turn, float)*speed/np.linalg.norm(np.ptp(x, 0))
    return dict(speed=speed, body=b, body_name=names[b] if b < len(names) else '', v=None if v is None else v.tolist(), spin=None if w is None or not np.abs(w).max() > 0 else w.tolist(), down=None if down is None else down.tolist(), floor=floor.get('card') if floor else None, mu=floor.get('mu') if floor else None,
                center=((x.max(0)+x.min(0))/2).tolist(), size=np.ptp(x, 0).tolist())
def settings(g, item, o):
    """Solver settings that the build code fixes for each analysis (ccx.py deck(), run_ccx.py, run_tr.py), as [name, value]."""
    E = [['해석기', 'CalculiX 2.24 (PARDISO)'], ['요소', 'C3D10, 10절점 사면체 2차 요소']]; con = 'contact' in o
    if g.startswith('static'):
        if g.endswith('plastic'): E += [['해석 단계', '*STATIC, 비선형(소성)'], ['increment', '전체를 1로 보고 처음·최대 1/14, 최소 1/14,000'], ['경화 모델', '등방 bilinear hardening'], ['기하 비선형', '사용 안 함']]
        elif con: E += [['해석 단계', '*STATIC, 비선형(접촉)'], ['increment', '전체를 1로 보고 처음 0.25, 최소 1e-4, 최대 0.5'], ['저장 frame', '0 = 무부하, 1 = 최종 하중']]
        else: E += [['해석 단계', '*STATIC, 선형'], ['계산 방법', '하중마다 단위 해석을 한 번 풀고, 배율을 곱해 합침'], ['저장 frame', '0 = 무부하, 1 = 하중 적용']]
    elif g.startswith('transient'):
        if item.get('drop') or 'drop' in o: E += [['해석 단계', '*DYNAMIC, 증분 자동 조절, NLGEOM(기하 비선형)'], ['HHT alpha', '-0.3']]
        elif con: E += [['해석 단계', '*DYNAMIC, 증분 자동 조절'], ['HHT alpha', '-0.3']]
        else: E += [['해석 단계', '*DYNAMIC, DIRECT, 고정 증분, 선형'], ['HHT alpha', '-0.05']]
    if con: E += [['접촉', 'surface-to-surface, 압력-겹침 선형 (K = 10 E/h)'], ['마찰', 'Coulomb, stick slope = 0.1 K']]
    return E
