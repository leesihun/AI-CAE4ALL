#!/usr/bin/env python3
"""The block to type back from B300 (standard library only). Works at any time; run.log ends with it too.

    python3 configs/UCAE/b300_hp/brief.py          the block of this node (A or B, from the last run command)
    python3 configs/UCAE/b300_hp/brief.py --jobs   every job: state, card, epoch, min/epoch, last error

One number per job and test set: relative L2 of table A (displacement, stress, strain) in %, with the decoded mean
and scale, an analysis's value = mean over the table's channels, MEDIAN over the set's analyses. Stage 1 (A):
reconstruction; stage 2 (B, C): table A at the loaded time predicted from the unloaded one. Four numbers per job in
the order dabc st hw sh (deformed_abc_v2_infer, static_infer, openhw_v2_infer, shell_v2_infer on the 42 shared
channels), two significant digits, a leading 0 left out (.58 = 0.58 %).

    UCAE hp <node> <date> | done D/N run R F<failures> | cache <state> | left ~<h>h
    A: base 1.2 .58 .91 3.1 | s1 ... | ...                  node A, one cell per stage-1 arm
    C enc <arm>: ab ... | tr ... | hm ...                    node A, stage 2 on the best encoder of A
    A base 1.2 .58 .91 3.1                                   node B: its own A/base (the encoder of B)
    ab: base ... | b4 ... | ...                              node B, one line per processor (tr, hm likewise)

A cell that is not finished shows its state: q (queued), e<k>/<E> (training epoch), s<set> (scoring), F:T / F:S<set> /
F:W (training / scoring failed, C without a scored A); '-' for a set not scored yet. '!n' after an arm name: n of the
training checks failed (methods/UCAE/general_modules/training_check.py: loss not finite, hardly fell, jumps,
validation rose after its best epoch); `python -m general_modules.training_check <run folder>` in methods/UCAE prints
the report. 'left' = the longest remaining training of the running ones, '+q' when jobs still wait.
"""
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import (ALL, RUN, SETS, c_choice, config_values, jobs_of, key, median_pct, method_path,  # noqa: E402
                 results_file, run_dir, scored, scored_set, status, table_a, trained)
import make_sweep as ms  # noqa: E402

REV = {v: k for k, v in ms.CORES.items()}


def _training_check():
    import importlib.util
    spec = importlib.util.spec_from_file_location('ucae_training_check',
                                                  method_path('general_modules/training_check.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def flag(job):
    """'!n' when n training checks failed, else ''."""
    try:
        cell = _training_check().cell(run_dir(job) / 'train.log')
    except Exception:                                                # the block must always print
        return ''
    m = re.search(r'!(\d+)', cell or '')
    return f'!{m.group(1)}' if m else ''


def epoch_info(job):
    """(last epoch done, total epochs, seconds per epoch) from the training's epoch log, or None."""
    try:
        text = (run_dir(job) / 'train.log').read_text(errors='replace')
        total = int(config_values(job['dir'] / 'config_train.txt')['training_epochs'])
    except (OSError, KeyError, ValueError):
        return None
    lines = re.findall(r'Elapsed: ([\d.]+)s Epoch (\d+)', text)
    if not lines:
        return None
    sec, ep = float(lines[-1][0]), int(lines[-1][1])
    return ep, total, sec / (ep + 1)


def num(x):
    if not x == x:
        return 'nan'
    if x >= 999.5:
        return '>999'
    if x >= 9.95:
        return f'{x:.0f}'
    if x >= 0.995:
        return f'{x:.1f}'
    return f'{x:.2g}'.lstrip('0') or '0'


def state_cell(job):
    s = status(key(job))
    st = s.get('state', 'q')
    if st == 'fail':
        return f"F:{s.get('stage', '?')}"
    if st == 'train':
        e = epoch_info(job)
        return f'e{e[0] + 1}/{e[1]}' if e else 'e0'
    return 'q'


def cell(job):
    if not trained(job):
        return state_cell(job)
    st = status(key(job))
    out = []
    for s in SETS:
        if scored_set(job, s):
            out.append(num(median_pct(table_a(job, s) or [])))
        elif st.get('state') == 'fail' and st.get('stage') == f'S{s}':
            out.append(f'F:S{s}')
        elif st.get('state') == 'score' and st.get('set') == s:
            out.append(f's{s}')
        else:
            out.append('-')
    return ' '.join(out)


def arm_of(job):
    return job['job'].split('/', 1)[1]


def block(node):
    jobs = jobs_of(node)
    st = {j['job']: status(key(j)) for j in jobs}
    done = sum(scored(j) for j in jobs)
    run = sum(s.get('state') in ('train', 'score') for s in st.values())
    fails = sum(s.get('state') == 'fail' for s in st.values())
    queued = sum(s.get('state') in (None, 'queued') for s in st.values()) - done
    left = 0.0
    for j in jobs:
        if st[j['job']].get('state') == 'train':
            e = epoch_info(j)
            if e:
                left = max(left, (e[1] - e[0] - 1) * e[2] / 3600)
    head = (f"UCAE hp {node} {time.strftime('%m-%d %H:%M')} | done {done}/{len(jobs)} run {run} F{fails} | "
            f"cache {status('_cache').get('state', '-')} | left ~{left:.0f}h" + ('+q' if queued > 0 else ''))
    lines = ['==== TYPE THIS BACK ====', head]
    if node == 'A':
        a = [j for j in jobs if j['job'].startswith('A/')]
        a.sort(key=lambda j: list(ms.A_ARMS).index(arm_of(j)))
        lines.append('A: ' + ' | '.join(f'{arm_of(j)}{flag(j)} {cell(j)}' for j in a))
        c = [j for j in jobs if j['job'].startswith('C/')]
        lines.append(f"C enc {c_choice() or '?'}: " + ' | '.join(f'{arm_of(j)}{flag(j)} {cell(j)}' for j in c))
    else:
        base = next(j for j in jobs if j['job'] == 'A/base')
        lines.append(f'A base{flag(base)} {cell(base)}')
        for core in ms.CORES:
            mine = [j for j in jobs if j['job'].startswith('B/') and arm_of(j).startswith(core + '_')]
            mine.sort(key=lambda j: list(ms.b_arms(core)).index(arm_of(j)[len(core) + 1:]))
            lines.append(f'{core}: ' + ' | '.join(f'{arm_of(j)[len(core) + 1:]}{flag(j)} {cell(j)}' for j in mine))
    lines.append('========================')
    return '\n'.join(lines)


def jobs_table(node):
    print(f"{'job':16s} {'state':8s} card  epoch     min/ep  error")
    for j in jobs_of(node):
        s, e = status(key(j)), epoch_info(j)
        ep = f'{e[0] + 1}/{e[1]}' if e else '-'
        mpe = f'{e[2] / 60:.1f}' if e else '-'
        print(f"{j['job']:16s} {('done' if scored(j) else s.get('state', 'queued')):8s} {str(s.get('gpu', '-')):4s}"
              f"  {ep:9s} {mpe:6s}  {s.get('err', '')[:90]}")
    c = status('_cache')
    print(f"{'data cache':16s} {c.get('state', '-'):8s}               {c.get('err', '')[:90]}")


def this_node():
    for a in sys.argv[1:]:
        if a in ('A', 'B'):
            return a
    try:
        return (RUN / 'node').read_text().strip()
    except OSError:
        sys.exit('no run command was given on this node yet (or say: brief.py A | brief.py B)')


if __name__ == '__main__':
    n = this_node()
    if '--jobs' in sys.argv:
        jobs_table(n)
    print(block(n))
