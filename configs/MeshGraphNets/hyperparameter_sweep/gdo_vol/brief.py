#!/usr/bin/env python3
"""The lines to type back for the gdo sweep (standard library only; any time, while jobs run or after).

    python configs/MeshGraphNets/hyperparameter_sweep/gdo_vol/brief.py            the block to type back
    python configs/MeshGraphNets/hyperparameter_sweep/gdo_vol/brief.py --full     also every seed on its own (not to type)
    python configs/MeshGraphNets/hyperparameter_sweep/gdo_vol/brief.py --jobs     state of every job (not to type)

    ==== TYPE THIS BACK ====
    GDOV B 9h D18/18 F0 r0 q0
    orig 8.0~.2/+5.8 8.2 7.7~.2/+5.8 o7.7 s4.1 | 10.1 9.5~.3/+7.9 s5.9 | e 7.9 7.6
    ...
    ==== END ====

First line of a lane: B bracket, W wheel; hours since the first start; finished / all jobs; F failed, r running,
    q not started, 'eta' = hours until the last running training ends (scoring comes on top);
    STOPPED = the runner is gone with jobs left: run the same command again.
    A line '!<job> <stage> <text>' names the first failure (stage T = training, else the scoring set).

One line per setting; every number is the mean over the seeds, '~' the standard deviation over the seeds,
'/' the mean signed error (+ = predicted too large), ':n' = only n of 3 seeds in. All in %.

Bracket (largest vertical displacement against the solid FEA, 423 geometries that no training saw):
    re-meshes of 5000 nodes     search mesh | one re-mesh | mean of 16 re-meshes | o = mean of 16 on the 363
                                geometries that were not used to choose the method | s = median spread over 16
    | re-meshes of 3500-7000    one re-mesh | mean of 16 | s
    | e                         the 3 seeds averaged: search mesh, mean of 16 re-meshes
Wheel (against our FEA, 182 held-out wheels), four blocks dR (radial deflection), cC (cornering compliance),
sR, sC (volume-weighted von Mises p99.9 per load case), each:
    base mesh (mean~sd/bias) | mean of 16 re-meshes of the same size | mean of 16 re-meshes of 0.87-1.15x size
Vehicle (dropped; drag coefficient against the label, 805 test vehicles):
    dataset mesh | f = the same against the drag of the true fields on that mesh | r rank correlation |
    p, t = relative L2 error of pressure and streamwise friction
    | re-meshes of 50,000       one | mean of 4 | s
    | 35,000-70,000             one | mean of 4 | s
    | e                         the 3 seeds averaged: dataset mesh, mean of 4 re-meshes
"""
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOBS = Path(os.environ.get('GDO_JOBS', HERE / 'jobs.json')).resolve()
OUT = Path(os.environ.get('GDO_OUT', HERE.parents[3] / 'output' / 'b300_gdo_vol')).resolve()
CFG = json.loads(JOBS.read_text(encoding='utf-8'))
PILOT = set((HERE / 'pilot_ids.txt').read_text().split())


def mean(v):
    return sum(v) / len(v)


def median(v):
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def sd(v):
    m = mean(v)
    return (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5


def ranks(v):
    order = sorted(range(len(v)), key=v.__getitem__)
    r = [0] * len(v)
    for k, i in enumerate(order):
        r[i] = k
    return r


def corr(a, b):
    ma, mb = mean(a), mean(b)
    c = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    return c / (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5


def load(job, name):
    """{(geometry, mesh number): row} of one finished scoring set, else None."""
    d = OUT / 'rows' / job / name
    if not (d / 'done').exists():
        return None
    out = {}
    for f in sorted(d.glob('part_*.csv')):
        with open(f, newline='') as fo:
            for r in csv.DictReader(fo):
                out[r['id'], int(r['mesh'])] = {k: float(v) for k, v in r.items() if k not in ('id', 'mesh')}
    return out


def table(rows, base=None):
    """geometry -> (reference, prediction on mesh 0 or None, [predictions on the re-meshes])"""
    g = {}
    for (i, k), r in sorted(rows.items()):
        e = g.setdefault(i, [r['ref'], None, []])
        if k == 0:
            e[1] = r['pred']
        else:
            e[2].append(r['pred'])
    for (i, k), r in (base or {}).items():
        if i in g and g[i][1] is None:
            g[i][1] = r['pred']
    return g


def err(pairs):
    e = [(p / r - 1) * 100 for r, p in pairs]
    return mean([abs(x) for x in e]), mean(e)


def measures(g):
    """MAE and bias on the first mesh, on one re-mesh, on the mean of all; spread."""
    m = {}
    if all(v[1] is not None for v in g.values()):
        m['first'], m['first_b'] = err([(v[0], v[1]) for v in g.values()])
    if all(len(v[2]) > 1 for v in g.values()):
        n = min(len(v[2]) for v in g.values())
        one = [err([(v[0], v[2][k]) for v in g.values()]) for k in range(n)]
        m['one'], m['one_b'] = mean([x[0] for x in one]), mean([x[1] for x in one])
        m['avg'], m['avg_b'] = err([(v[0], mean(v[2])) for v in g.values()])
        rest = [(v[0], mean(v[2])) for i, v in g.items() if i not in PILOT]
        m['rest'] = err(rest)[0]
        m['s'] = median([sd(v[2]) / v[0] * 100 for v in g.values()])
    return m


def ensemble(tables):
    return {i: [v[0], mean([t[i][1] for t in tables]) if v[1] is not None else None,
                [mean(p) for p in zip(*(t[i][2] for t in tables))]] for i, v in tables[0].items()}


def num(x, n=1):
    return f'{x:.{n}f}'


def cell(ms, key, bias=True, n=1):
    v = [m[key] for m in ms if key in m]
    if not v:
        return '-'
    s = num(mean(v), n)
    if len(v) > 1:
        s += '~' + num(sd(v), max(n, 2) if sd(v) < 0.1 else n).lstrip('0')
    if bias:
        s += f"/{mean([m[key + '_b'] for m in ms if key in m]):+.{n}f}"
    return s


def plain(ms, key, n=1):
    v = [m[key] for m in ms if key in m]
    return num(mean(v), n) if v else '-'


WQ = ('dR', 'cC', 'sR', 'sC')


def wheel_view(rows, q):
    return None if rows is None else {k: {'ref': r['f_' + q], 'pred': r['p_' + q]} for k, r in rows.items()}


def wheel_line(name, seeds, seed_only):
    out, count = [name + (f'_s{seeds[0]}' if seed_only else '')], 0
    raw = {s: {f: load(f'{name}_s{s}', f) for f in ('base', 'cl', 'mx')} for s in seeds}
    count = sum(raw[s]['base'] is not None for s in seeds)
    if not count and not any(v for d in raw.values() for v in d.values()):
        return None
    for q in WQ:
        B = [measures(table(wheel_view(raw[s]['base'], q))) for s in seeds if raw[s]['base'] is not None]
        A = {f: [measures(table(wheel_view(raw[s][f], q))) for s in seeds if raw[s][f] is not None] for f in ('cl', 'mx')}
        out += ['|', q, cell(B, 'first', n=2) if B else '-', plain(A['cl'], 'avg', 2), plain(A['mx'], 'avg', 2)]
    if not seed_only and count < len(CFG_SEEDS['wheel']):
        out.append(f':{count}')
    return ' '.join(out)


def setting_line(lane, name, seeds, seed_only=False):
    """One line, or None when no seed has a scoring set yet."""
    if lane == 'wheel':
        return wheel_line(name, seeds, seed_only)
    forms = ('cl', 'mx') if lane == 'bracket' else ('fx', 'fxmx')
    T, M, base = {f: [] for f in forms}, {f: [] for f in forms}, []
    count = 0
    for s in seeds:
        job = f'{name}_s{s}'
        b = load(job, 'base')
        base.append(b)
        count += b is not None
        for f in forms:
            r = load(job, f)
            if r is not None:
                T[f].append(table(r, None if lane == 'bracket' else b))
                M[f].append(measures(T[f][-1]))
    B = [measures(table(b)) for b in base if b is not None]
    if not B and not any(M.values()):
        return None
    out = [f'{name}' + (f'_s{seeds[0]}' if seed_only else '')]
    a, c = M[forms[0]], M[forms[1]]
    if lane == 'bracket':
        if a:
            out += [cell(a, 'first', n=2), plain(a, 'one', 2), cell(a, 'avg', n=2), 'o' + plain(a, 'rest', 2), 's' + plain(a, 's')]
        if c:
            out += ['|', plain(c, 'one', 2), cell(c, 'avg', n=2), 's' + plain(c, 's')]
        if len(T[forms[0]]) > 1:
            e = measures(ensemble(T[forms[0]]))
            out += ['| e', num(e['first'], 2), num(e['avg'], 2)]
    else:
        if B:
            out.append(cell(B, 'first', n=2))
            for b, m in zip([b for b in base if b is not None], B):
                v = list(b.values())
                m['f'], m['f_b'] = err([(r['fields'], r['pred']) for r in v])
                m['r'] = corr(ranks([r['ref'] for r in v]), ranks([r['pred'] for r in v]))
                m['p'], m['t'] = mean([r['l2_cp'] for r in v]) * 100, mean([r['l2_cfx'] for r in v]) * 100
            out += ['f' + cell(B, 'f', n=2), 'r' + num(mean([m['r'] for m in B]), 2).lstrip('0'),
                    'p' + plain(B, 'p'), 't' + plain(B, 't')]
        for q in (a, c):
            if q:
                out += ['|', plain(q, 'one', 2), cell(q, 'avg', n=2), 's' + plain(q, 's', 2)]
        ok = [x for x in base if x is not None]
        if len(ok) > 1:
            e = measures(ensemble([table(x) for x in ok]))
            out += ['| e', num(e['first'], 2)]
            if len(T[forms[0]]) == len(ok):
                out.append(num(measures(ensemble(T[forms[0]]))['avg'], 2))
    if not seed_only and count < len(CFG_SEEDS[lane]):
        out.append(f':{count}')
    return ' '.join(out)


def progress(job, epochs):
    """(finished epochs, seconds per epoch) from the training log."""
    try:
        lines = (OUT / job / 'train.log').read_text(errors='replace').splitlines()
    except OSError:
        return 0, None
    e = [(float(m.group(1)), int(m.group(2))) for m in (re.search(r'Elapsed: ([\d.]+)s\s+Epoch (\d+)', x) for x in lines) if m]
    if not e:
        return 0, None
    e = e[-4:]
    dt = (e[-1][0] - e[0][0]) / (e[-1][1] - e[0][1]) if len(e) > 1 and e[-1][1] > e[0][1] else e[-1][0] / (e[-1][1] + 1)
    return e[-1][1] + 1, dt


def status(job):
    p = OUT / 'status' / f'{job}.json'
    return json.loads(p.read_text()) if p.exists() else {}


CFG_SEEDS = {k: sorted({j['seed'] for j in L['jobs']}) for k, L in CFG['lanes'].items()}


def main():
    full, show = '--full' in sys.argv, '--jobs' in sys.argv
    now, block, extra = time.time(), [], []
    for lane, L in CFG['lanes'].items():
        t0 = OUT / 'status' / f'{lane}.t0'
        if not t0.exists():
            continue
        st = {j['job']: status(j['job']) for j in L['jobs']}
        n = {k: sum(s.get('state') == k for s in st.values()) for k in ('done', 'fail', 'train', 'score')}
        alive = (OUT / f'run_{lane}.pid').exists() and (os.name == 'nt' or Path(
            '/proc/' + (OUT / f'run_{lane}.pid').read_text().strip()).exists())
        run, eta = n['train'] + n['score'], 0
        left = len(st) - n['done'] - n['fail']   # with the runner gone, jobs that nobody works on
        for j in L['jobs']:
            s = st[j['job']]
            done, dt = progress(j['job'], j['epochs'])
            if s.get('state') == 'train' and dt:
                eta = max(eta, (j['epochs'] - done) * dt / 3600)
            if show:
                extra.append(f"  {j['job']:<14} {s.get('state', '-'):<6} card {s.get('gpu', '-')}  epoch {done}/{j['epochs']}"
                             + (f'  {dt / 60:.1f} min each' if dt else '') + (f"  {s['stage']}: {s['err']}" if s.get('err') else ''))
        block.append(f"GDOV {lane[0].upper()} {(now - int(t0.read_text())) / 3600:.0f}h D{n['done']}/{len(st)} F{n['fail']} "
                     f"{'r' if alive or not left else 'STOPPED r'}{run} q{left - run}" + (f' eta {eta:.0f}h' if eta else ''))
        bad = [(k, s) for k, s in st.items() if s.get('state') == 'fail']
        if bad:
            block.append(f"!{bad[0][0]} {bad[0][1].get('stage')} {bad[0][1].get('err', '')[:70]}")
        for name in dict.fromkeys(j['setting'] for j in L['jobs']):
            seeds = [j['seed'] for j in L['jobs'] if j['setting'] == name]
            line = setting_line(lane, name, seeds)
            if line:
                block.append(line)
            if full:
                extra += ['  ' + x for x in (setting_line(lane, name, [s], True) for s in seeds) if x]
    if extra:
        print('\n'.join(extra))
    print('==== TYPE THIS BACK ====')
    print('\n'.join(block) if block else 'GDO nothing started')
    print('==== END ====')


if __name__ == '__main__':
    main()
