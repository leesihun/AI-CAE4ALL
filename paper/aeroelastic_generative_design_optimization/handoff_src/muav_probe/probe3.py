"""Right wing: material split, control-surface structure, CONM2 placement. Local only."""
import sys, re
from collections import Counter, defaultdict
import numpy as np

F = sys.argv[1]
W = 'Bulk/M201-A2_WNGR_v0.NAS'


def num(s):
    s = s.strip()
    if not s:
        return 0.0
    s = s.replace('D', 'E')
    m = re.match(r'^([+-]?[\d.]+)([+-]\d+)$', s)
    if m:
        s = m.group(1) + 'E' + m.group(2)
    try:
        return float(s)
    except ValueError:
        return float('nan')


def ival(s):
    try:
        return int(s)
    except ValueError:
        return -1


def cards(path):
    cur, out = None, None
    lines = open(path, encoding='latin-1').read().splitlines()
    i = 0
    while i < len(lines):
        L = lines[i]
        if 'begin INCLUDE' in L:
            cur = L.split("'")[1]
        if L.startswith('$') or not L.strip():
            i += 1; continue
        head = L[:8]
        if ',' in L:
            f = [p.strip() for p in L.split(',')]
            name, fl, large = f[0], f[1:], False
        elif head.strip().endswith('*'):
            name = head.strip().rstrip('*'); large = True
            fl = [L[8 + 16 * k:24 + 16 * k].strip() for k in range(4)]
        else:
            name = head.strip(); large = False
            fl = [L[8 * k:8 * k + 8].strip() for k in range(1, 9)]
        # continuations
        while i + 1 < len(lines):
            N = lines[i + 1]
            if not N.strip() or N.startswith('$'):
                break
            h = N[:8].strip()
            if h.startswith('+') or h.startswith('*') or (h == '' and N.strip()):
                if large:
                    fl += [N[8 + 16 * k:24 + 16 * k].strip() for k in range(4)]
                elif ',' in N:
                    fl += [p.strip() for p in N.split(',')][1:]
                else:
                    fl += [N[8 * k:8 * k + 8].strip() for k in range(1, 9)]
                i += 1
            else:
                break
        if name and not name.startswith('+'):
            yield name, fl, cur
        i += 1


grid, elems, conm2, props, mats, rbe, celas, mpc = {}, [], [], {}, {}, [], [], []
for name, f, cur in cards(F):
    try:
        if name == 'GRID':
            grid[ival(f[0])] = (num(f[2]), num(f[3]), num(f[4]), cur)
        elif name in ('CQUAD4', 'CTRIA3'):
            n = 4 if name == 'CQUAD4' else 3
            elems.append((name, ival(f[0]), ival(f[1]), [ival(x) for x in f[2:2 + n]], cur))
        elif name in ('CROD', 'CBAR', 'CBEAM'):
            elems.append((name, ival(f[0]), ival(f[1]), [ival(f[2]), ival(f[3])], cur))
        elif name in ('CHEXA', 'CPENTA'):
            elems.append((name, ival(f[0]), ival(f[1]), [ival(x) for x in f[2:8] if ival(x) > 0], cur))
        elif name in ('CELAS1', 'CELAS2', 'CBUSH', 'CGAP'):
            celas.append((name, f[:8], cur))
        elif name == 'CONM2':
            conm2.append((ival(f[0]), ival(f[1]), num(f[3]), cur))
        elif name in ('RBE2', 'RBE3', 'RBAR', 'RBE1'):
            rbe.append((name, f, cur))
        elif name in ('MPC',):
            mpc.append((name, f, cur))
        elif name == 'PSHELL':
            props[ival(f[0])] = ('PSHELL', [ival(f[1])], num(f[2]), cur)
        elif name == 'PCOMP':
            rest = f[8:]
            mids, t, last = [], 0.0, None
            for k in range(0, len(rest) - 1, 4):
                if rest[k] or rest[k + 1]:
                    m = ival(rest[k]) if rest[k] else last
                    last = m; mids.append(m); t += num(rest[k + 1])
            props[ival(f[0])] = ('PCOMP', mids, t, cur)
        elif name in ('PROD', 'PBAR', 'PBARL', 'PBEAM', 'PBEAML', 'PSOLID'):
            props[ival(f[0])] = (name, [ival(f[1])], 0.0, cur)
        elif name in ('MAT1', 'MAT8', 'MAT2', 'MAT9'):
            E = num(f[1])
            mats[ival(f[0])] = (name, E)
    except (ValueError, IndexError):
        pass

we = [e for e in elems if e[4] == W]
wn = {n for e in we for n in e[3] if n in grid}
print('wing elems', len(we), 'nodes', len(wn))


def matkind(pid):
    p = props.get(pid)
    if not p:
        return ('?', '?')
    ks = sorted({mats.get(m, ('?',))[0] for m in p[1]})
    return (p[0], '+'.join(ks))


def area(ns):
    X = np.array([grid[n][:3] for n in ns])
    if len(ns) == 4:
        return np.linalg.norm(np.cross(X[2] - X[0], X[3] - X[1])) / 2
    return np.linalg.norm(np.cross(X[1] - X[0], X[2] - X[0])) / 2


print('\n== MAT cards: kind, E range ==')
byk = defaultdict(list)
for mid, (k, E) in mats.items():
    byk[k].append(E)
for k, v in byk.items():
    print(k, len(v), 'E min %.4g max %.4g' % (min(v), max(v)))

# shell area by property kind and material kind; also by chord zone
print('\n== wing shells: area (m2) by (prop, mat) ==')
A = Counter(); n = Counter()
for t, eid, pid, ns, cur in we:
    if t in ('CQUAD4', 'CTRIA3') and all(x in grid for x in ns):
        k = matkind(pid); A[k] += area(ns) / 1e6; n[k] += 1
for k in A:
    print(k, n[k], '%.2f' % A[k])
print('\n== wing 1D/solid elems by (type, prop, mat) ==')
print(Counter((e[0],) + matkind(e[2]) for e in we if e[0] not in ('CQUAD4', 'CTRIA3')))

# chordwise station: normalize x by local LE/TE at each y band
xs = np.array([grid[g][0] for g in wn]); ys = np.array([grid[g][1] for g in wn])
bands = np.arange(ys.min(), ys.max() + 500, 500)
le = {}; te = {}
for b in bands:
    m = (ys >= b) & (ys < b + 500)
    if m.any():
        le[b] = xs[m].min(); te[b] = xs[m].max()


def xi(g):
    x, y = grid[g][0], grid[g][1]
    b = bands[np.searchsorted(bands, y, side='right') - 1]
    if b not in le:
        return np.nan
    return (x - le[b]) / max(te[b] - le[b], 1.0)


print('\n== shells aft of 75% local chord (control-surface zone): area by (prop, mat), by pid count ==')
Aa = Counter(); pa = Counter()
for t, eid, pid, ns, cur in we:
    if t in ('CQUAD4', 'CTRIA3') and all(x in grid for x in ns):
        c = np.nanmean([xi(g) for g in ns])
        if c > 0.75:
            k = matkind(pid); Aa[k] += area(ns) / 1e6; pa[pid] += 1
print(Aa)
print('distinct pids aft', len(pa))

print('\n== springs/bushes/gaps anywhere; in wing file ==')
print(Counter((c[0], c[2]) for c in celas))
for c in celas:
    if c[2] == W:
        print('  ', c[0], c[1])

print('\n== rigid elements by file ==')
print(Counter((r[0], r[2]) for r in rbe))
# wing rbe: describe
for r in rbe:
    if r[2] == W:
        f = r[1]
        if r[0] == 'RBE2':
            dep = [ival(x) for x in f[3:] if ival(x) > 0]
            print('  RBE2 eid', f[0], 'indep', f[1], grid.get(ival(f[1]), '')[:3] if ival(f[1]) in grid else '', 'dof', f[2], 'ndep', len(dep))
        else:
            print('  ', r[0], f[:10])
print('MPC cards:', Counter(m[2] for m in mpc))

print('\n== CONM2: by file; on wing nodes; carrier ==')
wc = [c for c in conm2 if c[1] in wn]
print('CONM2 by file', Counter(c[3] for c in conm2).most_common())
print('CONM2 on right-wing structural nodes:', len(wc), 'mass %.1f' % sum(c[2] for c in wc), 'files', Counter(c[3] for c in wc))
# grids not in wing elements but within wing bbox (separate mass points)
wx = np.array([grid[g][:3] for g in wn])
lo, hi = wx.min(0), wx.max(0)
sep = [c for c in conm2 if c[1] not in wn and c[1] in grid and all(lo[k] - 50 <= grid[c[1]][k] <= hi[k] + 50 for k in range(3)) and grid[c[1]][1] > 600]
print('CONM2 on separate grids inside right-wing box:', len(sep), 'mass %.1f' % sum(c[2] for c in sep))
m = np.array([c[2] for c in wc])
if len(m):
    print('per-node mass: min %.4f median %.4f max %.3f; top 10:' % (m.min(), np.median(m), m.max()))
    for c in sorted(wc, key=lambda c: -c[2])[:10]:
        g = grid[c[1]]
        print('   %.2f kg at x %.0f y %.0f z %.0f  xi %.2f' % (c[2], g[0], g[1], g[2], xi(c[1])))
    # chordwise histogram of mass
    cx = np.array([xi(c[1]) for c in wc]); cy = np.array([grid[c[1]][1] for c in wc])
    h, e = np.histogram(cx, bins=[0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.01], weights=m)
    print('chordwise mass (xi bins):', [(round(e[j], 1), round(h[j], 1)) for j in range(len(h))])
    h, e = np.histogram(cy, bins=12, weights=m)
    print('spanwise mass (y mm):', [(int(e[j]), round(h[j], 1)) for j in range(len(h))])
    # fraction of wing structural nodes that carry mass
    print('fraction of wing nodes with CONM2: %.2f' % (len({c[1] for c in wc}) / len(wn)))
