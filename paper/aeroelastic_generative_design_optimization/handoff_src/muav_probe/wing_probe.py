import sys, re
from collections import defaultdict, Counter
import numpy as np

F = sys.argv[1]

def fld(line, i):
    if ',' in line:
        p = line.split(',')
        return p[i].strip() if i < len(p) else ''
    return line[8 * i:8 * i + 8].strip()


def ival(s):
    try:
        return int(s)
    except ValueError:
        return -1

def num(s):
    s = s.strip()
    if not s:
        return 0.0
    s = s.replace('D', 'E')
    m = re.match(r'^([+-]?[\d.]+)([+-]\d+)$', s)
    if m:
        s = m.group(1) + 'E' + m.group(2)
    return float(s)

grid = {}
elems = []          # (type, eid, pid, nodes, file)
conm2 = []          # (eid, gid, mass, file)
props = {}          # pid -> (card, file, raw line)
cur = None
lines = open(F, encoding='latin-1').read().splitlines()
i = 0
while i < len(lines):
    L = lines[i]
    if 'begin INCLUDE' in L:
        cur = L.split("'")[1]
    if L.startswith('$') or not L.strip():
        i += 1; continue
    card = L[:8].strip().rstrip('*')
    if card == 'GRID' and L[:8].strip().endswith('*'):
        N = lines[i + 1]
        grid[ival(L[8:24].strip())] = (num(L[40:56]), num(L[56:72]), num(N[8:24]))
    elif card == 'GRID':
        grid[ival(fld(L, 1))] = (num(fld(L, 3)), num(fld(L, 4)), num(fld(L, 5)))
    elif card in ('CQUAD4', 'CTRIA3'):
        n = 4 if card == 'CQUAD4' else 3
        elems.append((card, ival(fld(L, 1)), ival(fld(L, 2)), [ival(fld(L, 3 + k)) for k in range(n)], cur))
    elif card in ('CROD', 'CBAR', 'CBEAM'):
        elems.append((card, ival(fld(L, 1)), ival(fld(L, 2)), [ival(fld(L, 3)), ival(fld(L, 4))], cur))
    elif card in ('CHEXA', 'CPENTA'):
        elems.append((card, ival(fld(L, 1)), ival(fld(L, 2)), [ival(fld(L, 3))], cur))
    elif card == 'CONM2':
        conm2.append((ival(fld(L, 1)), ival(fld(L, 2)), num(fld(L, 4)), cur))
    elif card in ('PSHELL', 'PCOMP', 'PROD', 'PBAR', 'PBARL', 'PBEAML', 'PSOLID'):
        props[ival(fld(L, 1))] = (card, cur)
    i += 1

print('grids', len(grid), 'elems', len(elems), 'conm2', len(conm2))
W = 'Bulk/M201-A2_WNGR_v0.NAS'
we = [e for e in elems if e[4] == W]
wn = sorted({n for e in we for n in e[3] if n in grid})
X = np.array([grid[n] for n in wn])
print('right wing nodes', len(wn), 'x', X[:, 0].min(), X[:, 0].max(), 'y', X[:, 1].min(), X[:, 1].max(), 'z', X[:, 2].min(), X[:, 2].max())

# classify shells by normal
cls = Counter(); cls_pid = defaultdict(set); cls_area = Counter()
rib_y = []
spar_x = defaultdict(list)
for t, eid, pid, ns, f in we:
    if t not in ('CQUAD4', 'CTRIA3'):
        continue
    if any(n not in grid for n in ns):
        continue
    P = np.array([grid[n] for n in ns])
    nrm = np.cross(P[1] - P[0], P[2] - P[0])
    if t == 'CQUAD4':
        nrm = np.cross(P[2] - P[0], P[3] - P[1])
    a = np.linalg.norm(nrm) / 2
    nrm = nrm / (np.linalg.norm(nrm) + 1e-30)
    k = int(np.argmax(np.abs(nrm)))
    lab = ['web_x(spar)', 'web_y(rib)', 'skin_z'][k]
    cls[lab] += 1; cls_pid[lab].add(pid); cls_area[lab] += a
    c = P.mean(0)
    if k == 1:
        rib_y.append(round(c[1] / 10) * 10)
    if k == 0:
        spar_x[round(c[1] / 500) * 500].append(c[0])
for k in cls:
    print(k, cls[k], 'elems, area %.2f m2' % (cls_area[k] / 1e6), 'pids', len(cls_pid[k]), Counter(props.get(p, ('?',))[0] for p in cls_pid[k]))
ry = Counter(rib_y)
planes = sorted(y for y, c in ry.items() if c >= 4)
print('rib planes (y mm, >=4 elems):', len(planes), planes)
print('spar web x clusters by y-station:')
for y in sorted(spar_x):
    xs = np.array(spar_x[y])
    h, edges = np.histogram(xs, bins=np.arange(xs.min() - 50, xs.max() + 100, 50))
    peaks = [int(edges[j] + 25) for j in range(len(h)) if h[j] >= 3]
    print('  y~%5d' % y, 'n', len(xs), 'x peaks', peaks)

others = Counter((e[0], props.get(e[2], ('?',))[0]) for e in we if e[0] not in ('CQUAD4', 'CTRIA3'))
print('non-shell wing elems:', others)

# CONM2 mass by region
wset = set(wn)
tot = sum(m for _, g, m, _ in conm2)
onw = sum(m for _, g, m, _ in conm2 if g in wset)
print('CONM2 total %.1f (model units), on right-wing nodes %.1f' % (tot, onw))
byf = Counter()
for _, g, m, f in conm2:
    byf[f] += m
print('CONM2 by file', byf)
# where on the wing: spanwise histogram of CONM2 mass on wing nodes
ys = np.array([grid[g][1] for _, g, m, _ in conm2 if g in wset])
ms = np.array([m for _, g, m, _ in conm2 if g in wset])
if len(ys):
    h, e = np.histogram(ys, bins=10, weights=ms)
    print('wing CONM2 spanwise (y bin start, mass):', [(int(e[j]), round(h[j], 3)) for j in range(10)])
    print('n wing CONM2', len(ys))
