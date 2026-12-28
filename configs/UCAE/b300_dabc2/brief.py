#!/usr/bin/env python3
"""The block to type back from B300 (standard library only). Works at any time; run.log ends with it too.

    python configs/UCAE/b300_dabc2/brief.py          the block
    python configs/UCAE/b300_dabc2/brief.py --jobs   every job: state, card, epoch, min/epoch, last error

Block (numbers = relative L2 in %, decoded mean and scale, over the 4,534 analyses of deformed_abc_v2_infer.h5;
an analysis's value = mean over the channels of the table; median / P95 over the analyses):

    UCAE dabc2 <date> | done D/8 run R F<failures> | cache <state> | left ~<h>h
    S1 A|B: d64 <A med/P95>|<B med/P95> d128 ...           stage 1: table A (physics) and table B (conditions)
    S2 A: d64 ab <med/P95> tr .. hm .. fl <floor med> | d128 ...
        stage 2: table A at the loaded time predicted from the unloaded one; ab = ab_upt, tr = transolver,
        hm = himgn; fl = the same table only encoded + decoded (the frozen encoder-decoder's floor)
    fit: d64 s1 <cell> ab <cell> tr <cell> hm <cell> | d128 ...
        did each training go well (methods/UCAE/general_modules/training_check.py, from the epoch logs): a cell is
        <first>><last> of the training loss term v (stage 1: of table A), g<valid / train_fixed at the end>, and
        !<n> when n checks failed (loss not finite, v hardly fell, jumps, validation rose after its best epoch).
        `python -m general_modules.training_check <run folder>` in methods/UCAE prints the whole report and draws
        loss_curve.png; every training also leaves both in its folder (training_check.txt).

A cell that is not finished shows its state: q (queued), w (waits for its s1), e<k>/<E> (training epoch),
s (scoring), F:T / F:S / F:W (training / scoring failed, s1 missing). 'left' = the longest remaining training of
the running ones; "+s2" when stage 2 has not started yet (its time is unknown until it runs).
"""
import json
import re
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import ARMS, JOBS, RUN, config_values, method_path, results_file, scored, trained  # noqa: E402

DATASET = 'deformed_abc_v2'


def _training_check():
    """general_modules/training_check.py of the method, loaded by its path (standard library only, no torch)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('ucae_training_check',
                                                  method_path('general_modules/training_check.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fit_cell(job):
    """The training-check cell of a job ('-' before its first epoch)."""
    try:
        return _training_check().cell(method_path(config_values(job['train'])['log_file_dir']))
    except Exception as e:                                           # the block must always print
        return f'?({type(e).__name__})'
SHORT = {'ab_upt': 'ab', 'transolver': 'tr', 'himgn': 'hm'}


def status(name):
    p = RUN / 'status' / f'{name}.json'
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def epoch_info(job):
    """(last epoch done, total epochs, seconds per epoch) from the training's epoch log, or None."""
    c = config_values(job['train'])
    log = method_path(c['log_file_dir'])
    try:
        lines = re.findall(r'Elapsed: ([\d.]+)s Epoch (\d+)', log.read_text(errors='replace'))
    except OSError:
        return None
    if not lines:
        return None
    sec, ep = float(lines[-1][0]), int(lines[-1][1])
    return ep, int(c['training_epochs']), sec / (ep + 1)


def pct(xs):
    xs = sorted(xs)
    if not xs:
        return 'nan'
    p95 = xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))]
    return f'{num(100 * statistics.median(xs))}/{num(100 * p95)}'


def num(x):
    return '>999' if not x < 1000 else f'{x:.2f}'


def tables(job):
    try:
        r = json.loads(results_file(job).read_text())['results'][DATASET]
    except (OSError, ValueError, KeyError):
        return None
    return {t: r[t]['relative']['(table)'] for t in r}


def state_cell(job):
    s = status(job['job'])
    st = s.get('state', 'q')
    if st == 'fail':
        return f"F:{s.get('stage', '?')}"
    if st == 'train':
        e = epoch_info(job)
        return f'e{e[0] + 1}/{e[1]}' if e else 'e0'
    if st == 'score':
        return 's'
    if job['after'] and not trained({j['job']: j for j in JOBS}[job['after']]):
        return 'w'
    return 'q'


def block():
    st = {j['job']: status(j['job']) for j in JOBS}
    done = sum(scored(j) for j in JOBS)
    run = sum(s.get('state') in ('train', 'score') for s in st.values())
    fails = sum(s.get('state') == 'fail' for s in st.values())
    cache = status('_cache').get('state', '-')
    left, s2_started = 0.0, any(st[j['job']].get('state') not in (None, 'queued')
                                 for j in JOBS if j['after'])
    for j in JOBS:
        if st[j['job']].get('state') == 'train':
            e = epoch_info(j)
            if e:
                left = max(left, (e[1] - e[0] - 1) * e[2] / 3600)
    head = (f"UCAE dabc2 {time.strftime('%m-%d %H:%M')} | done {done}/{len(JOBS)} run {run} F{fails} | "
            f"cache {cache} | left ~{left:.0f}h" + ('' if s2_started else '+s2'))
    s1 = []
    for d in (64, 128):
        j = next(x for x in JOBS if x['job'] == f's1_d{d}')
        t = tables(j) if scored(j) else None
        s1.append(f'd{d} ' + (f"{pct(t['A'])}|{pct(t['B'])}" if t else state_cell(j)))
    s2 = []
    for d in (64, 128):
        cells, floor = [], None
        for p in ARMS:
            j = next(x for x in JOBS if x['job'] == f's2_d{d}_{p}')
            t = tables(j) if scored(j) else None
            cells.append(f'{SHORT[p]} ' + (pct(t['A']) if t else state_cell(j)))
            if t and floor is None:
                floor = num(100 * statistics.median(t['A_floor']))
        s2.append(f'd{d} ' + ' '.join(cells) + f" fl {floor or '-'}")
    fit = []
    for d in (64, 128):
        names = [('s1', f's1_d{d}')] + [(SHORT[p], f's2_d{d}_{p}') for p in ARMS]
        fit.append(f'd{d} ' + ' '.join(f"{short} {fit_cell(next(x for x in JOBS if x['job'] == job))}"
                                       for short, job in names))
    return '\n'.join(['==== TYPE THIS BACK ====', head, 'S1 A|B: ' + ' '.join(s1), 'S2 A: ' + ' | '.join(s2),
                      'fit: ' + ' | '.join(fit), '========================'])


def jobs_table():
    print(f"{'job':22s} {'state':8s} card  epoch     min/ep  error")
    for j in JOBS:
        s, e = status(j['job']), epoch_info(j)
        ep = f'{e[0] + 1}/{e[1]}' if e else '-'
        mpe = f'{e[2] / 60:.1f}' if e else '-'
        print(f"{j['job']:22s} {('done' if scored(j) else s.get('state', 'queued')):8s} {str(s.get('gpu', '-')):4s}"
              f"  {ep:9s} {mpe:6s}  {s.get('err', '')[:90]}")
    c = status('_cache')
    print(f"{'data cache':22s} {c.get('state', '-'):8s}               {c.get('err', '')[:90]}")


if __name__ == '__main__':
    if '--jobs' in sys.argv:
        jobs_table()
    print(block())
