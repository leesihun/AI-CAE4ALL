#!/usr/bin/env python3
"""Scores the finished models of the b300_dabc2 round on OTHER inference sets (standard library only):
trained on Deformed-ABC v2, tested on data no b300_dabc2 training saw, from other sources.

    python3 configs/UCAE/b300_dabc2/cross_eval.py --gpus 0,2     score every finished job, then the block
    python3 configs/UCAE/b300_dabc2/cross_eval.py --brief         only the block

Sets (SETS; each file goes into dataset/foundation_model/structural/ like the round's own data, not in git):
    static_infer.h5      1,119,386,998 bytes   720 analyses, 3 machine-part kinds (bell crank, ladder, cylinder
                                              with a side branch), real metals
    deepjeb_v2_infer.h5     61,104,252 bytes   257 DeepJEB brackets, Ti-6Al-4V, 35.6 kN on the lug bore
Only the <name>_infer.h5 file is read (UCAE's inference / predict modes open no training file), straight from the
h5 (use_data_cache False: no cache is written for these small files).

For every job that run.py has finished (trained AND scored) and every set present: the job's own scoring config
(s1: mode inference, s2: mode predict) with datasets <set>, written to output/ucae/b300_dabc2/_cross/configs/,
results in the job's folder as infer_<set>/ or predict_<set>/. A result newer than the checkpoint is kept, so the
same command again only scores what is new. One scoring per card at a time; the cards in --gpus should be free
(the round may still be running on the others).

Block to type back (relative L2 %, decoded mean and scale, median/P95 over the set's analyses):
    UCAE dabc2 cross <date> | done D/N F<failures>
    X S1 A|B: st d64 <A>|<B> d128 <A>|<B> | dj d64 ... d128 ...
    X S2 A: st d64 ab <A> tr .. hm .. fl <floor median> d128 ... | dj ...
st = static_infer, dj = deepjeb_v2_infer; S1/S2/fl as in brief.py. A cell not scored shows '-' (job not finished
or file missing), 'F' (scoring failed: _cross/logs/<job>_<set>.log).
"""
import argparse
import json
import statistics
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import (ARMS, DATA, JOBS, OUT, config_values, checkpoint, first_error, interpreter,  # noqa: E402
                 launch, method_path, scored)

SETS = {'static': 1119386998, 'deepjeb_v2': 61104252}
SHORT_SET = {'static': 'st', 'deepjeb_v2': 'dj'}
SHORT = {'ab_upt': 'ab', 'transolver': 'tr', 'himgn': 'hm'}
CROSS = OUT / '_cross'


def present(name):
    p = DATA / f'{name}_infer.h5'
    return p.exists() and p.stat().st_size == SETS[name]


def cross_config(job, name):
    """The job's scoring config for set `name`: path of the written file."""
    src = job['score']
    keys = {'datasets': name, 'use_data_cache': 'False',
            'inference_output_dir': config_values(src)['inference_output_dir'] + f'_{name}'}
    left, out = dict(keys), [f"% b300_dabc2 cross_eval: {job['job']} on {name}_infer.h5 "
                             f"(written by configs/UCAE/b300_dabc2/cross_eval.py from {src.parent.name}/{src.name})"]
    for line in src.read_text(encoding='utf-8').splitlines():
        body = line.split('#')[0]
        key = body.split()[0] if body.strip() and not body.lstrip().startswith('%') else None
        if key in left:
            line = f'{key:<22} {left.pop(key)}'
        out.append(line.rstrip())
    out += [f'{k:<22} {v}' for k, v in left.items()]
    path = CROSS / 'configs' / f"{job['job']}_{name}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(out) + '\n', encoding='utf-8')
    return path


def result(job, name):
    return method_path(config_values(job['score'])['inference_output_dir'] + f'_{name}') / 'results.json'


def done(job, name):
    r = result(job, name)
    return r.exists() and r.stat().st_mtime >= checkpoint(job).stat().st_mtime


def failed_mark(job, name):
    return CROSS / 'status' / f"{job['job']}_{name}.fail"


def run_all(gpus):
    py = interpreter()
    work = [(j, n) for j in JOBS if scored(j) for n in SETS if present(n) and not done(j, n)]
    missing = [n for n in SETS if not present(n)]
    if missing:
        print('not found (or another size) in', DATA, ':', ', '.join(f'{n}_infer.h5' for n in missing))
    print(f'{len(work)} scorings on cards {gpus}')
    (CROSS / 'logs').mkdir(parents=True, exist_ok=True)
    (CROSS / 'status').mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def card(gpu):
        while True:
            with lock:
                if not work:
                    return
                job, name = work.pop(0)
            cfg, log = cross_config(job, name), CROSS / 'logs' / f"{job['job']}_{name}.log"
            t0 = time.time()
            rc = launch(py, cfg, log, gpu)
            ok = rc == 0 and done(job, name) and result(job, name).stat().st_mtime >= t0 - 2
            mark = failed_mark(job, name)
            if ok:
                mark.unlink() if mark.exists() else None
            else:
                mark.write_text(first_error(log))
            print(time.strftime('[%m-%d %H:%M:%S]'), job['job'], name, 'done' if ok else
                  f'FAILED (rc {rc}): {first_error(log)}', f'{time.time() - t0:.0f} s', flush=True)

    ts = [threading.Thread(target=card, args=(g,)) for g in gpus]
    [t.start() for t in ts]
    [t.join() for t in ts]


def pct(xs):
    xs = sorted(xs)
    if not xs:
        return 'nan'
    p95 = xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))]
    return f'{num(100 * statistics.median(xs))}/{num(100 * p95)}'


def num(x):
    return '>999' if not x < 1000 else f'{x:.2f}'


def tables(job, name):
    if not done(job, name):
        return None
    try:
        r = json.loads(result(job, name).read_text())['results'][name]
    except (OSError, ValueError, KeyError):
        return None
    return {t: r[t]['relative']['(table)'] for t in r}


def state(job, name):
    return 'F' if failed_mark(job, name).exists() else '-'


def block():
    by = {j['job']: j for j in JOBS}
    cells = [(j, n) for j in JOBS for n in SETS]
    n_done = sum(scored(j) and done(j, n) for j, n in cells)
    n_fail = sum(failed_mark(j, n).exists() for j, n in cells)
    s1, s2 = [], []
    for name in SETS:
        row = []
        for d in (64, 128):
            j = by[f's1_d{d}']
            t = tables(j, name) if scored(j) else None
            row.append(f'd{d} ' + (f"{pct(t['A'])}|{pct(t['B'])}" if t else state(j, name)))
        s1.append(f'{SHORT_SET[name]} ' + ' '.join(row))
        row = []
        for d in (64, 128):
            parts, floor = [], None
            for p in ARMS:
                j = by[f's2_d{d}_{p}']
                t = tables(j, name) if scored(j) else None
                parts.append(f'{SHORT[p]} ' + (pct(t['A']) if t else state(j, name)))
                if t and floor is None and 'A_floor' in t:
                    floor = num(100 * statistics.median(t['A_floor']))
            row.append(f'd{d} ' + ' '.join(parts) + f" fl {floor or '-'}")
        s2.append(f'{SHORT_SET[name]} ' + ' '.join(row))
    head = f"UCAE dabc2 cross {time.strftime('%m-%d %H:%M')} | done {n_done}/{len(cells)} F{n_fail}"
    return '\n'.join(['==== TYPE THIS BACK ====', head, 'X S1 A|B: ' + ' | '.join(s1),
                      'X S2 A: ' + ' | '.join(s2), '========================'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gpus', help='free cards to score on, e.g. 0,2 (card 1 is faulty)')
    ap.add_argument('--brief', action='store_true', help='only print the block')
    a = ap.parse_args()
    if not a.brief:
        if not a.gpus:
            sys.exit('give --gpus: the free cards to score on (card 1 is faulty)')
        run_all([int(g) for g in a.gpus.split(',')])
    print(block())


if __name__ == '__main__':
    main()
