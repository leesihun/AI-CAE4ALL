"""What do the 123456 RBE2 dependents touch? (right wing, local only)"""
import sys
from collections import Counter, defaultdict
import numpy as np
sys.argv, F = sys.argv[:1], sys.argv[1]
exec(open(__file__.replace('probe5.py', 'probe3_load.py'), encoding='utf8').read())
touch = defaultdict(set)
for t, eid, pid, ns, cur in we:
    for n in ns:
        touch[n].add((t, props.get(pid, ('?',))[0], '+'.join(sorted({mats.get(m, ('?', 0))[0] + ('dummy' if mats.get(m, ('', 99))[1] < 10 else '') for m in props.get(pid, ('', []))[1]}))))
for r in rbe:
    if r[2] != W or r[0] != 'RBE2':
        continue
    f = r[1]
    ind = ival(f[1]); dep = [ival(x) for x in f[3:] if ival(x) > 0]
    if f[0] in ('690201', '690401', '690405', '690406', '690204', '690402', '690411', '690412'):
        print('RBE2', f[0], 'dof', f[2])
        print('   ind', ind, np.round(grid[ind][:3]), sorted(touch.get(ind, [])))
        for d in dep:
            print('   dep', d, np.round(grid[d][:3]), sorted(touch.get(d, [])))
# hinge pin points: are hinge-line nodes collinear per panel? check 3 pins of panel 3 (690201-203)
