"""Reads any dataset file of this project: the file tree, values of a dataset, per-variable tables, fields over nodes and frames,
and the picture of a sample that has no analysis conditions (mesh, grid or point cloud).

Read-only, and every handle is closed at once. Nothing is ever written next to the data."""
import os, re, json, threading, collections, numpy as np, h5py

def text(v): return v.decode('utf8', 'replace') if isinstance(v, bytes) else v.item() if isinstance(v, np.generic) else v
def plain_value(v, limit=2000):
    """A value of an attribute as something JSON can hold."""
    if isinstance(v, np.ndarray):
        if v.size > limit: return f'배열 {v.shape} {v.dtype}: {", ".join(str(text(q)) for q in v.ravel()[:20])}, …'
        return [plain_value(q) for q in v]
    v = text(v); return v if isinstance(v, (str, int, float, bool, list, type(None))) else str(v)
def attrs(o): return {k: plain_value(v) for k, v in o.attrs.items()}

# ------------------------------------------------------------------ names of the variables
AX = {'x': 'x', 'y': 'y', 'z': 'z'}; S6 = dict(xx='xx', yy='yy', zz='zz', xy='xy', yz='yz', zx='zx')
KO = dict(x='좌표 x', y='좌표 y', z='좌표 z', x_coord='좌표 x', y_coord='좌표 y', z_coord='좌표 z', equivalent_plastic_strain='상당 소성 변형률', von_mises_stress='von Mises 응력', temperature_change='온도 변화', time_step='시간 간격 Δt', youngs_modulus='Young 계수 E', poisson_ratio='Poisson 비 ν', thermal_expansion='열팽창 계수', density='밀도', rayleigh_alpha='Rayleigh α', rayleigh_beta='Rayleigh β', yield_strength='항복 응력', hardening_modulus='경화 계수', hyperelastic_c10='neo-Hooke c10', hyperelastic_d1='neo-Hooke d1', friction_coefficient='마찰 계수', part_id='파트 번호')
for k, t in dict(displacement='변위', prescribed_displacement='지정 변위', traction='표면 하중 traction', body_acceleration='체적 가속도', velocity='속도', acceleration='가속도').items():
    for a in AX: KO[f'{k}_{a}'] = f'{t} {a}'
for k, t in dict(stress='응력 σ', strain='변형률 ε').items():
    for a in S6: KO[f'{k}_{a}'] = f'{t}{a}'

# the files of a work folder carry no names or units: they hold the project's structural layouts, which are in SI
RESULT = ('displacement', 'velocity', 'acceleration', 'stress', 'strain', 'equivalent_plastic', 'von_mises')
SI = dict(x='m', y='m', z='m', von_mises_stress='Pa', temperature_change='K', time_step='s', youngs_modulus='Pa', thermal_expansion='1/K', density='kg/m^3', rayleigh_alpha='1/s', rayleigh_beta='s', yield_strength='Pa', hardening_modulus='Pa', hyperelastic_c10='Pa', hyperelastic_d1='1/Pa')
for k, u in dict(displacement='m', prescribed_displacement='m', traction='Pa', body_acceleration='m/s^2', velocity='m/s', acceleration='m/s^2').items():
    for a in AX: SI[f'{k}_{a}'] = u
for a in S6: SI[f'stress_{a}'] = 'Pa'

_meta = {}
def meta(file):
    """What holds for the whole file: names, units and roles of the variables, root attributes, normalisation values."""
    s = os.stat(file); key = (s.st_size, s.st_mtime_ns); q = _meta.get(file)
    if q and q[0] == key: return q[1]
    with h5py.File(file, 'r') as f:
        root = attrs(f); names = [text(v) for v in f['metadata/feature_names'][()]] if 'metadata/feature_names' in f else None
        norm = {k: np.asarray(f[f'metadata/normalization_params/{k}'][()], float).ravel().tolist() for k in f['metadata/normalization_params']} if 'metadata/normalization_params' in f else {}
        F = f[f'data/{next(iter(f["data"]))}/nodal_data'].shape[0]
    own = names is None
    if own:
        import data
        names = data.default_names(F) or [f'row {k}' for k in range(F)]
    try: info = json.loads(root.get('physics_info') or '{}')
    except ValueError: info = {}
    units = [str(u) for u in np.ravel(root.get('units', []))]
    if len(units) != F: units = [SI.get(n, '') if own else (re.search(r'\(([^()]*)\)$', n) or ['', ''])[1] for n in names]
    units = ['' if u in ('1', '-', 'None') else u for u in units]
    role = ['좌표']*min(3, F)+['결과']*(F-3)
    if 'output_rows' in info:
        a, b = info['output_rows']; role[3:] = ['결과' if a <= k < b else '파트' if k == info.get('part_row') else '조건' for k in range(3, F)]
    elif 'output_var' in root: o = int(float(root['output_var'])); role[3:] = ['결과' if k < 3+o else '조건' for k in range(3, F)]
    elif own: role[3:] = ['결과' if n.startswith(RESULT) else '파트' if n == 'part_id' else '조건' for n in names[3:]]
    m = dict(names=names, units=units, roles=role, ko=[KO.get(re.sub(r'\([^()]*\)$', '', n), '') for n in names], root=root, info=info, norm=norm)
    _meta[file] = (key, m); return m
def structural(file):
    """True when the rows hold the analysis conditions that the condition view draws."""
    n = meta(file)['names']; return 'part_id' in n and 'traction_x' in n and 'prescribed_displacement_x' in n
def variables(file): m = meta(file); return [dict(name=n, ko=k, unit=u, role=r) for n, k, u, r in zip(m['names'], m['ko'], m['units'], m['roles'])]

# ------------------------------------------------------------------ nodal_data of one sample
LIMIT = 700e6; _kept = collections.OrderedDict(); _lock = threading.Lock()
def nodal(file, i, rows=None):
    """nodal_data [variables, frames, nodes] of a sample, or the given rows of it. Small samples are kept in memory."""
    key = (file, int(i), os.stat(file).st_mtime_ns)
    with _lock:
        a = _kept.get(key)
        if a is not None: _kept.move_to_end(key)
    if a is None:
        with h5py.File(file, 'r') as f:
            d = f[f'data/{int(i)}/nodal_data']
            if d.size*d.dtype.itemsize > LIMIT: return np.stack([d[k] for k in (range(d.shape[0]) if rows is None else rows)])
            a = d[()]
        with _lock:
            _kept[key] = a
            while len(_kept) > 1 and sum(v.nbytes for v in _kept.values()) > LIMIT: _kept.popitem(False)
    return a if rows is None else a[list(rows)]
def index_of(m, names):
    n = {k: j for j, k in enumerate(m['names'])}; bad = [k for k in names if k not in n]
    if bad: raise KeyError(f'없는 변수입니다: {", ".join(bad)}')
    return [n[k] for k in names]
def field(file, i, names): return np.ascontiguousarray(nodal(file, i, index_of(meta(file), names)), np.float32)
def stats_of(a):
    v = a[np.isfinite(a)]; n = int(a.size-v.size)
    if not v.size: return dict(min=None, max=None, mean=None, std=None, nan=n, zero=0)
    return dict(min=float(v.min()), max=float(v.max()), mean=float(v.mean(dtype=np.float64)), std=float(v.std(dtype=np.float64)), nan=n, zero=int((v == 0).sum()))
def table(file, i, t=None):
    """One line of statistics for every variable, over one frame or all of them."""
    m = meta(file); a = nodal(file, i); F, T, N = a.shape; t = None if t is None else max(0, min(T-1, int(t)))
    norm = m['norm']; get = lambda k, j: norm[k][j] if k in norm and j < len(norm[k]) else None
    return dict(T=T, N=N, t=t, vars=[dict(v, **stats_of(a[j] if t is None else a[j, t]), norm_mean=get('mean', j), norm_std=get('std', j)) for j, v in enumerate(variables(file))])
def rows(file, i, t, names, sort='', desc=False, offset=0, limit=100, node=None):
    """A page of the node table of one frame, sorted by a variable (values that are not there come last)."""
    a = nodal(file, i, index_of(meta(file), names)); K, T, N = a.shape; t = max(0, min(T-1, int(t))); v = a[:, t]; order = np.arange(N)
    if sort in names:
        q = v[names.index(sort)]; good = np.isfinite(q); order = np.nonzero(good)[0][np.argsort(q[good], kind='stable')]; order = np.r_[order[::-1] if desc else order, np.nonzero(~good)[0]]
    elif desc: order = order[::-1]
    if node is not None:
        k = max(0, min(N-1, int(node))); offset = int(np.nonzero(order == k)[0][0])//limit*limit
    offset = max(0, min((N-1)//limit*limit, int(offset))); at = order[offset:offset+limit]
    return dict(total=N, offset=offset, t=t, cols=names, nodes=at.tolist(), data=v[:, at].T.astype(float).tolist())

# ------------------------------------------------------------------ the file itself
_keys = {}
def keys(file, group, path):
    s = os.stat(file); k = (file, path, s.st_mtime_ns)
    if k not in _keys:
        if len(_keys) > 40: _keys.clear()
        n = list(group.keys()); _keys[k] = sorted(n, key=int) if all(q.isdigit() for q in n) else sorted(n)
    return _keys[k]
def describe(o):
    if isinstance(o, h5py.Group): return dict(type='group', n=len(o))
    return dict(type='dataset', shape=list(o.shape or ()), dtype=str(o.dtype), compression=o.compression, level=o.compression_opts if isinstance(o.compression_opts, int) else None, chunks=list(o.chunks) if o.chunks else None, bytes=int(o.size*o.dtype.itemsize), stored=int(o.id.get_storage_size()))
def child(group, name):
    link = group.get(name, getlink=True)
    if not isinstance(link, h5py.HardLink): return dict(name=name, type='link', target=f'{getattr(link, "filename", "")} {getattr(link, "path", "")}'.strip())
    return dict(name=name, **describe(group[name]))
def obj(f, path):
    """The object at a path, following hard links only: a file must not lead to another one."""
    o = f
    for q in [p for p in path.split('/') if p]:
        if not isinstance(o, h5py.Group) or q not in o or not isinstance(o.get(q, getlink=True), h5py.HardLink): raise KeyError(f'파일에 {path} 가 없습니다.')
        o = o[q]
    return o
def tree(file, path='', offset=0, limit=50, find=''):
    """One object of the file with its attributes, and for a group a page of its members."""
    with h5py.File(file, 'r') as f:
        o = obj(f, path); out = dict(path=path, attrs=attrs(o), size=os.path.getsize(file), **describe(o))
        if isinstance(o, h5py.Group):
            n = keys(file, o, path)
            if find and find in o: offset = n.index(find)//limit*limit
            offset = max(0, int(offset)); out.update(offset=offset, children=[child(o, q) for q in n[offset:offset+limit]])
    return out
def cell(v):
    if isinstance(v, (bytes, str)): return text(v)
    if isinstance(v, np.void): return str(v)
    if isinstance(v, np.generic): v = v.item()
    return None if isinstance(v, float) and not np.isfinite(v) else v
def values(file, path, lead=(), r=0, c=0, nr=100, nc=24):
    """A window of a dataset as a table. All axes but the last two are picked by `lead`; a long last axis goes down the rows."""
    with h5py.File(file, 'r') as f:
        d = obj(f, path)
        if not isinstance(d, h5py.Dataset): raise KeyError('데이터셋이 아닙니다.')
        shape = d.shape or (); out = dict(path=path, shape=list(shape), dtype=str(d.dtype), lead=[], turned=False)
        if not shape: return dict(out, rows=[0], cols=[0], data=[[cell(d[()])]], total=[1, 1])
        if len(shape) == 1:
            r = max(0, min(int(r), max(0, shape[0]-1))); a = d[r:r+nr]; out.update(rows=list(range(r, r+len(a))), cols=[0], data=[[cell(v)] for v in a], total=[shape[0], 1])
        else:
            lead = [max(0, min(shape[k]-1, int(lead[k]) if k < len(lead) else 0)) for k in range(len(shape)-2)]; A, B = shape[-2:]; turned = B > nc and B > A
            n_r, n_c = (B, A) if turned else (A, B); r = max(0, min(int(r), max(0, n_r-1))); c = max(0, min(int(c), max(0, n_c-1)))
            a = d[tuple(lead)+((slice(c, c+nc), slice(r, r+nr)) if turned else (slice(r, r+nr), slice(c, c+nc)))]; a = a.T if turned else a
            out.update(lead=lead, turned=turned, rows=list(range(r, r+a.shape[0])), cols=list(range(c, c+a.shape[1])), data=[[cell(v) for v in q] for q in a], total=[n_r, n_c])
    names = meta(file)['names']; last = path.rsplit('/', 1)[-1]                    # labels that the file gives elsewhere
    if last == 'nodal_data' and len(shape) == 3: out.update(axes=['변수', 'frame', '절점'], lead_names=names)
    elif last == 'mesh_edge': out.update(axes=['양 끝', 'edge'], col_names=['절점 a', '절점 b'])
    elif len(shape) == 1 and shape[0] == len(names) and (last == 'feature_names' or 'normalization_params' in path or last.startswith('feature_')): out['row_names'] = names
    return out

# ------------------------------------------------------------------ picture of a sample without analysis conditions
def pairs_in(start, stop):
    """All pairs (p, q), p < q, of the positions of every run start[k]:stop[k]; also the run of each pair."""
    size = stop-start; P = []; Q = []; R = []
    for n in np.unique(size[size > 1]):
        k = np.nonzero(size == n)[0]; a, b = np.triu_indices(int(n), 1); P.append((start[k][:, None]+a).ravel()); Q.append((start[k][:, None]+b).ravel()); R.append(np.repeat(k, len(a)))
    if not P: return (np.zeros(0, np.int64),)*3
    return np.concatenate(P), np.concatenate(Q), np.concatenate(R)
def faces_of(edge, N):
    """Triangles and quadrilaterals of a surface mesh of which only the edges are stored: every closed loop of three edges,
    and every loop of four without a diagonal. Quadrilaterals are returned as two triangles."""
    a, b = edge; u = np.r_[a, b].astype(np.int64); w = np.r_[b, a].astype(np.int64); o = np.lexsort((w, u)); u, w = u[o], w[o]; start = np.searchsorted(u, np.arange(N+1)); key = u*N+w
    if np.diff(start).max(initial=0) > 40: return None                          # not a surface mesh
    def joined(i, j): q = i*N+j; z = np.minimum(np.searchsorted(key, q), len(key)-1); return key[z] == q
    up = u < w; hu, hw = u[up], w[up]; hs = np.searchsorted(hu, np.arange(N+1))          # neighbours with a higher number
    p, q, v = pairs_in(hs[:-1], hs[1:]); b_, c_ = hw[p], hw[q]; tri = joined(b_, c_); T = np.c_[v[tri], b_[tri], c_[tri]]
    # loops of four: two paths a - b - c with c not joined to a, grouped by (a, c); a is the smallest node
    n = start[hw+1]-start[hw]; rep = np.repeat(np.arange(len(hw)), n); pos = np.arange(n.sum())-np.repeat(np.cumsum(n)-n, n)+np.repeat(start[hw], n); A, B, C = hu[rep], hw[rep], w[pos]
    good = (C > A) & ~joined(A, C); A, B, C = A[good], B[good], C[good]; k = A*N+C; o = np.argsort(k, kind='stable'); A, B, C, k = A[o], B[o], C[o], k[o]
    cut = np.r_[0, np.nonzero(np.diff(k))[0]+1, len(k)]
    p, q, _ = pairs_in(cut[:-1], cut[1:]); keep = ~joined(B[p], B[q]); p, q = p[keep], q[keep]
    Q = np.c_[A[p], B[p], C[p], B[q]]
    return np.r_[T, Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]].astype(np.int32)
def grid_faces(shape, N):
    n0, n1 = shape; k = np.arange(N, dtype=np.int64).reshape(n0, n1); a, b, c, d = k[:-1, :-1].ravel(), k[1:, :-1].ravel(), k[1:, 1:].ravel(), k[:-1, 1:].ravel()
    return np.r_[np.c_[a, b, c], np.c_[a, c, d]].astype(np.int32)
def bc_groups(g, path=''):
    """Groups of a sample that list nodes and their values, as boundary_conditions/x/dirichlet/{indices, values}."""
    for k, o in g.items():
        if not isinstance(o, h5py.Group): continue
        if 'indices' in o: yield path+k, np.asarray(o['indices'][()]).ravel().astype(np.int32), np.asarray(o['values'][()], np.float32).ravel() if 'values' in o else np.zeros(0, np.float32)
        else: yield from bc_groups(o, path+k+'/')
def sample(file, i):
    """(dictionary, arrays) of a sample that has no analysis conditions in its rows."""
    m = meta(file); root = m['root']
    with h5py.File(file, 'r') as f:
        g = f[f'data/{int(i)}']; A = attrs(g['metadata']) if 'metadata' in g else {}
        F, T, N = g['nodal_data'].shape; X = np.stack([g['nodal_data'][k, 0] for k in range(3)], 1).astype(np.float32)
        edge = np.asarray(g['mesh_edge'][()], np.int64) if 'mesh_edge' in g else np.zeros((2, 0), np.int64)
        bc = list(bc_groups(g['boundary_conditions'])) if 'boundary_conditions' in g else []
    X = np.nan_to_num(X); arr = dict(X=X); kind = str(root.get('data_type', '')); note = str(root.get('edges', '')); shape = [int(q) for q in re.findall(r'\d+', str(root.get('grid_shape', '')))]
    E = edge.shape[1]; e = np.sort(edge, 0); e = e[:, e[0] != e[1]]
    if e.shape[1]: e = np.unique(e[0]*N+e[1]); e = np.stack([e//N, e % N])
    D = float(np.linalg.norm(np.ptp(X, 0))) or 1.
    # size of a node for drawing: mean length of its edges
    h = np.zeros(N); n = np.zeros(N)
    if e.shape[1]:
        L = np.linalg.norm(X[e[0]]-X[e[1]], axis=1)
        for k in (0, 1): h += np.bincount(e[k], L, N); n += np.bincount(e[k], minlength=N)
    h = h/np.maximum(n, 1); med = float(np.median(h[n > 0])) if (n > 0).any() else D/max(N, 1)**(1/3); h = np.where(n > 0, np.minimum(h, 3*med), med); arr['h'] = h.astype(np.float32)
    draw = 'points'; how = '점 (연결이 실제 mesh가 아님)' if 'nearest' in note else '점'
    if kind.startswith('grid') and shape and int(np.prod(shape)) == N and len(shape) in (2, 3):
        draw = f'grid{len(shape)}'; how = f'격자 {" × ".join(map(str, shape))}'
        if len(shape) == 2: arr['faces'] = grid_faces(shape, N)
    elif 'nearest' not in note and e.shape[1] and N <= 1.5e6:
        faces = faces_of(e, N)
        if faces is not None and len(faces) and len(faces) < 4*N:
            used = np.zeros(N, bool); used[faces.ravel()] = True
            if used.mean() > .8: draw = 'mesh'; arr['faces'] = faces; how = f'mesh_edge에서 복원한 면 {len(faces):,}개 (삼각형 기준)'
    if e.shape[1] <= 1.6e6: arr['edges'] = e.T.astype(np.int32).copy(order='C')
    out_bc = []
    for j, (name, idx, val) in enumerate(bc):
        idx = idx[(idx >= 0) & (idx < N)]; arr[f'bc{j}'] = idx; out_bc.append(dict(name=name, nodes=len(idx), **{k: v for k, v in stats_of(val).items() if k in ('min', 'max', 'mean')}))
    a = nodal(file, i); info = m['info']
    res = [dict(v, **stats_of(a[k])) for k, v in enumerate(variables(file))]
    const = info.get('constants') if isinstance(info.get('constants'), dict) else {}
    return dict(mesh=dict(nodes=N, edges=E, frames=T, size=np.ptp(X, 0).tolist(), D=D, h=med, how=how, data_type=kind, edges_note=note, grid_shape=shape or None), draw=draw, attrs=A, vars=variables(file), results=res, bc=out_bc,
                constants=[dict(name=k, **(v if isinstance(v, dict) else dict(value=v))) for k, v in const.items()], physics={k: v for k, v in info.items() if k != 'constants' and not k.endswith('_rows')}, source=str(root.get('source', ''))), arr
