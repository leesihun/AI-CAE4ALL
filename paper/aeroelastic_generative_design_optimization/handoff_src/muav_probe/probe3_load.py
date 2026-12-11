import re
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
    cur = None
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


grid, elems, conm2, props, mats, rbe = {}, [], [], {}, {}, []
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
        elif name == 'CONM2':
            conm2.append((ival(f[0]), ival(f[1]), num(f[3]), cur))
        elif name in ('RBE2', 'RBE3'):
            rbe.append((name, f, cur))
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
        elif name in ('MAT1', 'MAT8', 'MAT9'):
            mats[ival(f[0])] = (name, num(f[1]))
    except (ValueError, IndexError):
        pass

we = [e for e in elems if e[4] == W]
wn = {n for e in we for n in e[3] if n in grid}
import numpy as _np
_xs = _np.array([grid[g][0] for g in wn]); _ys = _np.array([grid[g][1] for g in wn])
_b = _np.arange(_ys.min(), _ys.max() + 500, 500)
_le, _te = {}, {}
for b in _b:
    m = (_ys >= b) & (_ys < b + 500)
    if m.any():
        _le[b] = _xs[m].min(); _te[b] = _xs[m].max()


def xi_xy(x, y, *a):
    b = _b[max(_np.searchsorted(_b, y, side='right') - 1, 0)]
    if b not in _le:
        return _np.nan
    return (x - _le[b]) / max(_te[b] - _le[b], 1.0)
