"""Dummy materials, PSHELL-metal zones, control-surface connectivity (right wing). Local only."""
import sys
from collections import Counter, defaultdict, deque
import numpy as np
sys.argv, F = sys.argv[:1], sys.argv[1]
exec(open(__file__.replace('probe4.py', 'probe3_load.py'), encoding='utf8').read())

# full MAT1/MAT8 E fields
print('== materials with E < 10 (MPa) ==')
low = {m for m, (k, E) in mats.items() if E < 10}
print(sorted((m, mats[m]) for m in low))
lowp = {pid for pid, p in props.items() if any(m in low for m in p[1])}
print('props using them:', len(lowp), Counter(props[p][0] for p in lowp))
print('wing elems using them:', Counter((e[0], props[e[2]][0]) for e in we if e[2] in lowp))
# where
pts = [np.mean([grid[n][:3] for n in e[3] if n in grid], 0) for e in we if e[2] in lowp and any(n in grid for n in e[3])]
if pts:
    P = np.array(pts)
    print('  bbox x %.0f-%.0f y %.0f-%.0f z %.0f-%.0f' % (P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max(), P[:, 2].min(), P[:, 2].max()))
    print('  xi mean %.2f' % np.nanmean([xi_xy(p[0], p[1]) for p in P]))

print('\n== PSHELL(MAT1) shells: where (xi, normal class) ==')
c = Counter(); A = Counter()
for t, eid, pid, ns, cur in we:
    if t in ('CQUAD4', 'CTRIA3') and props.get(pid, ('',))[0] == 'PSHELL' and all(x in grid for x in ns):
        X = np.array([grid[n][:3] for n in ns]); nr = np.cross(X[2] - X[0], X[-1] - X[1]); k = int(np.argmax(abs(nr)))
        z = round(xi_xy(*X.mean(0)[:2]), 1)
        c[(['spar web', 'rib', 'skin'][k], z)] += 1
print(sorted(c.items()))
print('CROD (MAT1) xi histogram:', Counter(round(xi_xy(*np.mean([grid[n][:3] for n in e[3]], 0)[:2]), 1) for e in we if e[0] == 'CROD' and all(n in grid for n in e[3])))

# connectivity: build element graph without rigid elements; find components
adj = defaultdict(set)
for t, eid, pid, ns, cur in we:
    ns = [n for n in ns if n in grid]
    for a in ns:
        for b in ns:
            if a != b:
                adj[a].add(b)
seen, comps = set(), []
for s in adj:
    if s in seen:
        continue
    q = deque([s]); seen.add(s); comp = [s]
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in seen:
                seen.add(v); q.append(v); comp.append(v)
    comps.append(comp)
comps.sort(key=len, reverse=True)
print('\n== wing element-connected components (rigid elements excluded):', len(comps))
for comp in comps[:12]:
    X = np.array([grid[n][:3] for n in comp])
    print('  n %5d  x %.0f-%.0f  y %.0f-%.0f  xi %.2f-%.2f' % (len(comp), X[:, 0].min(), X[:, 0].max(), X[:, 1].min(), X[:, 1].max(),
          np.nanmin([xi_xy(*p[:2]) for p in X]), np.nanmax([xi_xy(*p[:2]) for p in X])))
# which component each wing RBE2 touches
cid = {n: i for i, comp in enumerate(comps) for n in comp}
print('\n== wing RBE2: independent comp -> dependent comps, dof ==')
for r in rbe:
    if r[2] != W or r[0] != 'RBE2':
        continue
    f = r[1]
    ind = ival(f[1]); dep = [ival(x) for x in f[3:] if ival(x) > 0]
    print('  eid %s dof %s ind comp %s deps comps %s' % (f[0], f[2], cid.get(ind, 'free'), sorted({cid.get(d, 'free') for d in dep})))

# mass on each component
cm = Counter()
for e_, g, m, cur in conm2:
    if g in cid:
        cm[cid[g]] += m
print('\nCONM2 mass per component:', [(i, round(cm[i], 1)) for i in range(min(12, len(comps)))])
