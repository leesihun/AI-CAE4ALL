import sys, re
from collections import Counter, defaultdict
import numpy as np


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


def fields(line):
    if ',' in line:
        return [p.strip() for p in line.split(',')]
    return [line[8 * i:8 * i + 8].strip() for i in range(10)]


def cards(path):
    """Yield (name, fields list across small-field continuations, include file)."""
    cur = None
    out = None
    for L in open(path, encoding='latin-1'):
        L = L.rstrip('\n')
        if 'begin INCLUDE' in L:
            cur = L.split("'")[1]
        if L.startswith('$') or not L.strip():
            continue
        head = L[:8].strip()
        if head and not head.startswith('+') and not head.startswith('*'):
            if out:
                yield out
            f = fields(L)
            out = [f[0].rstrip('*'), f[1:9], cur, L[:8].strip().endswith('*')]
        elif out is not None:
            f = fields(L)
            out[1] += f[1:9]
    if out:
        yield out


def load(path):
    grid, conm2, mats, pcomp, pshell, shells = {}, [], {}, {}, {}, []
    for name, f, cur, large in cards(path):
        if large:
            continue
        try:
            if name == 'GRID':
                grid[int(f[0])] = (num(f[2]), num(f[3]), num(f[4]))
            elif name == 'CONM2':
                conm2.append((int(f[1]), num(f[3]), cur))
            elif name == 'MAT1':
                mats[int(f[0])] = ('MAT1', num(f[4]))
            elif name == 'MAT8':
                mats[int(f[0])] = ('MAT8', num(f[7]))
            elif name == 'MAT9':
                mats[int(f[0])] = ('MAT9', float('nan'))
            elif name == 'PSHELL':
                pshell[int(f[0])] = (int(f[1]) if f[1] else 0, num(f[2]), num(f[6]) if len(f) > 6 else 0.0)
            elif name == 'PCOMP':
                nsm = num(f[2])
                plies = []
                rest = f[8:]
                for k in range(0, len(rest) - 1, 4):
                    if rest[k] or rest[k + 1]:
                        plies.append((rest[k], num(rest[k + 1])))
                # MID blank => repeat previous
                last = None; pl = []
                for mid, t in plies:
                    mid = int(mid) if mid else last
                    last = mid
                    pl.append((mid, t))
                pcomp[int(f[0])] = (nsm, pl)
            elif name in ('CQUAD4', 'CTRIA3'):
                n = 4 if name == 'CQUAD4' else 3
                shells.append((int(f[1]), [int(x) for x in f[2:2 + n]], cur))
        except (ValueError, IndexError):
            pass
    return grid, conm2, mats, pcomp, pshell, shells


P = sys.argv[1]
grid, conm2, mats, pcomp, pshell, shells = load(P + '_mtow.dat')
print('MAT RHO values (model units t/mm^3 with WTMASS?):', Counter((v[0], v[1]) for v in mats.values()).most_common(12))

W = 'Bulk/M201-A2_WNGR_v0.NAS'


def area(ns):
    X = np.array([grid[n] for n in ns])
    if len(ns) == 4:
        return np.linalg.norm(np.cross(X[2] - X[0], X[3] - X[1])) / 2
    return np.linalg.norm(np.cross(X[1] - X[0], X[2] - X[0])) / 2


# structural volume & mass estimate for right wing
vol = 0.0; mass_model = 0.0; ttot = []
for pid, ns, cur in shells:
    if cur != W or any(n not in grid for n in ns):
        continue
    a = area(ns)  # mm^2
    if pid in pcomp:
        nsm, pl = pcomp[pid]
        t = sum(tp for _, tp in pl)
        rho = sum(tp * mats.get(m, ('', 0.0))[1] for m, tp in pl)
        mass_model += a * (rho + nsm)
    elif pid in pshell:
        mid, t, nsm = pshell[pid]
        mass_model += a * (t * mats.get(mid, ('', 0.0))[1] + nsm)
    else:
        t = 0.0
    vol += a * t; ttot.append(t)
print('right wing shell volume %.4f m^3, mean thickness %.2f mm' % (vol / 1e9, np.mean(ttot)))
print('right wing shell mass from MAT RHO (model units) %.6g' % mass_model)
print('  if CFRP 1600 kg/m^3: %.1f kg ; if Al 2800: %.1f kg' % (vol / 1e9 * 1600, vol / 1e9 * 2800))

wn = {n for pid, ns, cur in shells if cur == W for n in ns}
for tag in ('mtow', 'mfdw', 'lldw'):
    g, c, *_ = load(P + '_' + tag + '.dat')
    tot = sum(m for _, m, _ in c)
    onw = sum(m for gid, m, _ in c if gid in wn)
    print(tag, 'total CONM2 %.1f, right-wing nodes %.1f' % (tot, onw))
