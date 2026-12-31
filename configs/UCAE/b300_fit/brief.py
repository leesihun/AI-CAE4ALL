#!/usr/bin/env python3
"""The block to type back from B300 (standard library only). Works at any time; run.log ends with it too.

    python3 configs/UCAE/b300_fit/brief.py          the block of this node (from the last run command)
    python3 configs/UCAE/b300_fit/brief.py --jobs   every job on the screen: state, card, epoch, min/epoch, how the
                                                    training-set and new-data errors moved, last error (not typed)

Per job, in the block: `<name> g<gap> <one number per test set> <h>h <G>G`.
  test-set numbers  relative L2 of table A (displacement, stress, strain) reconstructed, in %, with the decoded mean
                    and scale; an analysis's value = mean over the table's channels, MEDIAN over the set's analyses.
                    Order (the head line repeats it): dabc st hw own cad thi djb sh ben = the <name>_infer.h5 of
                    deformed_abc_v2, static, openhw_v2, own158_v2, cadfs_v2, thingi10k_v2, deepjeb_3d, shell_v2 (shared
                    channels), bendfm_v2. Two significant digits, a leading 0 left out (.58 = 0.58 %).
  g                 error on new analyses / error on training analyses at the last validation (the relative L2
                    behind the physical-value loss of table A; stage 1: 512 fixed analyses of deformed_abc_v2_infer.h5
                    against 512 fixed ones of the training file, stage 2: 16 against 16). Near 1: the model does on new shapes what it does on the
                    training ones (more passes or a larger model can help, more data cannot); well above 1: it fits
                    the training set better than new shapes (more data helps).

    UCAE fit <node> <date> | done D/N run R F<failures> | mps <on|off> | left ~<h>h | <order of the sets>
    node 136: the lines ep and size, then  d256 s2: ab_w128b1 ... | ...
    node 137: the lines bat and all, then  all s2: ab_w128b1 ... | ...
    node 135: base: ..., the line `ref: ...`, then one line per processor  ab: w128b1 ... | tr: b1 ... | hm: b1 ...

  <h>h <G>G         hours of the training (setup + every epoch's training and validation) and its peak GPU memory
                    (GiB reserved by the process: what the card must have free for it), from the run's cost.log.
A cell that is not finished shows its state: q (queued), e<k>/<E> <m>m <G>G (training epoch, minutes per epoch,
peak GPU memory so far), s<set> (scoring), F:T / F:S<set>
(training / scoring failed); 'w' for a needed set whose test file is not copied yet (scored once it is there);
'-' for a set not scored (yet, or its optional file is not on the node). '!n' after a name: n of
the training checks failed (methods/UCAE/general_modules/training_check.py: loss not finite, hardly fell, jumps,
validation rose after its best epoch); `python -m general_modules.training_check <run folder>` in methods/UCAE prints
the report. 'left' = the longest remaining training of the running ones, '+q' when jobs still wait.
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import (RUN, SETS, config_values, jobs_of, key, median_pct, method_path, mps_state,  # noqa: E402
                 missing_tests, run_dir, scored, scored_set, set_ready, status, table_a, trained, wanted_sets)
import make_sweep as ms  # noqa: E402

_CHECK = []


def training_check():
    if not _CHECK:
        import importlib.util
        spec = importlib.util.spec_from_file_location('ucae_training_check',
                                                      method_path('general_modules/training_check.py'))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _CHECK.append(module)
    return _CHECK[0]


def log_of(job):
    """The parsed logs of a job (training_check.read), or None."""
    try:
        return training_check().read(run_dir(job))
    except Exception:                                                # the block must always print
        return None


def flag(r):
    """'!n' when n training checks failed, else ''."""
    try:
        n = sum(ok is False for ok, _ in training_check().checks(r)) if r and r['epochs'] else 0
    except Exception:
        n = 0
    return f'!{n}' if n else ''


def fit_curve(r):
    """[(epoch, training-set error %, new-data error %)] per validation: the relative L2 behind the physical-value loss
    of table A (stage 1: A_phys; stage 2: phys, the predicted table A) of the fixed analyses of the training file
    (train_fixed) and of its inference file (valid)."""
    if not r:
        return []
    tc, stem = training_check(), ms.TRAIN
    valid, fixed = r['parts'].get(f'valid {stem}', {}), r['parts'].get(f'train_fixed {stem}', {})
    term = 'A_phys' if 'A_phys' in valid else 'phys'
    new, old = valid.get(term, {}), fixed.get(term, {})
    return [(k, 100 * tc.relative_l2(old[k]), 100 * tc.relative_l2(new[k])) for k in sorted(new)
            if new[k] is not None and old.get(k) is not None]


def gap(r):
    c = fit_curve(r)
    return f'g{c[-1][2] / c[-1][1]:.2g}' if c and c[-1][1] > 0 else 'g?'


def epoch_info(job):
    """(last epoch done, total epochs, seconds per epoch) from the training's epoch log, or None."""
    import re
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


def train_cost(job):
    """From the training's cost.log (methods/UCAE training_profiles/setup.CostLog): (hours so far, setup + training +
    validation, minutes per epoch of training without the first epoch (compile warm-up) when there is a later one,
    peak GiB reserved over the run), or None."""
    import re
    try:
        text = (run_dir(job) / 'cost.log').read_text(errors='replace')
    except OSError:
        return None
    setup = sum(float(x) for x in re.findall(r'^setup ([\d.]+)s', text, re.M))
    ep = [(float(t), float(v)) for t, v in re.findall(r'^Epoch \d+ train ([\d.]+)s valid ([\d.]+)s', text, re.M)]
    peak = [float(x) for x in re.findall(r'peak_reserved ([\d.]+)GiB', text)]
    if not ep and not peak:
        return None
    later = [t for t, _ in ep[1:]] or [t for t, _ in ep]
    return ((setup + sum(t + v for t, v in ep)) / 3600, sum(later) / len(later) / 60 if later else 0.0,
            max(peak) if peak else 0.0)


def score_cost(job):
    """(hours, peak GiB reserved) over the sets scored so far (results.json `cost`), or None."""
    import json
    from run import results_file
    sec, peak = 0.0, 0.0
    for s in SETS:
        try:
            c = json.loads(results_file(job, s).read_text()).get('cost')
        except (OSError, ValueError):
            continue
        if c:
            sec, peak = sec + c['seconds'], max(peak, c['peak_reserved_gib'])
    return (sec / 3600, peak) if sec else None


def gib(x):
    return f'{x:.0f}G' if x >= 9.5 else f'{x:.1f}G'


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
        e, c = epoch_info(job), train_cost(job)
        out = f'e{e[0] + 1}/{e[1]}' if e else 'e0'
        return out + (f' {c[1]:.0f}m {gib(c[2])}' if c and e else '')
    return 'q'


def cell(job):
    if not trained(job):
        return state_cell(job)
    st = status(key(job))
    out = [gap(log_of(job))]
    for s in SETS:
        if scored_set(job, s):
            out.append(num(median_pct(table_a(job, s) or [])))
        elif st.get('state') == 'fail' and st.get('stage') == f'S{s}':
            out.append(f'F:S{s}')
        elif st.get('state') == 'score' and st.get('set') == s:
            out.append(f's{s}')
        elif ms.SETS[s][2] and not set_ready(s):
            out.append('w')
        else:
            out.append('-')
    c = train_cost(job)
    if c:
        out.append(f'{c[0]:.1f}h {gib(c[2])}')
    return ' '.join(out)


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
    cache = status('_cache').get('state', '-')
    head = (f"UCAE fit {node} {time.strftime('%m-%d %H:%M')} | done {done}/{len(jobs)} run {run} F{fails} | "
            f"mps {mps_state()}" + ('' if cache == 'done' else f' | cache {cache}')
            + f" | left ~{left:.0f}h" + ('+q' if queued > 0 else '') + ' | g ' + ' '.join(SETS))
    lines = ['==== TYPE THIS BACK ====', head]
    if missing_tests():
        lines.append('WARNING missing test files: ' + ' '.join(missing_tests()))
    by_name = {j['job']: j for j in jobs}

    def one(j, name=None):
        return f"{name or j['job']}{flag(log_of(j))} {cell(j)}"
    if node == '135':                                                 # the encoder of B first
        lines.append('base: ' + one(by_name['base']))
    for group in ms.A_GROUPS:
        mine = [by_name[n] for n, v in ms.A_JOBS.items() if v[0] == group and n in by_name
                and not (node == '135' and n == 'base')]
        if mine:
            lines.append(f'{group}: ' + ' | '.join(one(j) for j in mine))
    for core in ms.CORES:
        mine = [by_name[ms.b_name(core, a)] for a in ms.b_arms(core) if ms.b_name(core, a) in by_name]
        if mine:
            lines.append(f'{core}: ' + ' | '.join(one(j, j['job'][len(core) + 1:]) for j in mine))
    enc, arms = ms.STAGE2[node]
    mine = [by_name[ms.s2_name(enc, c, a)] for c, a in arms if enc != 'base' and ms.s2_name(enc, c, a) in by_name]
    if mine:                                                          # nodes 136 / 137: stage 2 on `d256` / `all`
        lines.append(f'{enc} s2: ' + ' | '.join(one(j, j['job'][len(enc) + 1:]) for j in mine))
    lines.append('========================')
    return '\n'.join(lines)


def jobs_table(node):
    """On the screen only: speed, and how the two errors moved (at half of the validations so far -> at the last)."""
    print('train% / new% = error on training analyses / on new analyses of Deformed-ABC (relative L2 of table A, '
          'from the validation log);\n"half" = at the middle validation so far, "last" = at the latest one\n')
    print('min/ep = training minutes per epoch (first epoch, with the compile warm-up, left out), train h / GiB = '
          'hours of the training so far and its peak GPU memory (reserved), score h / GiB = the same for scoring\n')
    print(f"{'job':10s} {'state':7s} card {'epoch':9s} {'min/ep':>6s} {'train h':>7s} {'GiB':>5s} {'score h':>7s} "
          f"{'GiB':>5s}  {'train% half>last':>17s}  {'new% half>last':>15s}  error")
    for j in jobs_of(node):
        s, e, c = status(key(j)), epoch_info(j), fit_curve(log_of(j))
        ep = f'{e[0] + 1}/{e[1]}' if e else '-'
        tc, sc = train_cost(j), score_cost(j)
        mpe = f'{tc[1]:.1f}' if tc else f'{e[2] / 60:.1f}' if e else '-'
        th, tg = (f'{tc[0]:.1f}', f'{tc[2]:.1f}') if tc else ('-', '-')
        sh, sg = (f'{sc[0]:.2f}', f'{sc[1]:.1f}') if sc else ('-', '-')
        half, last = (c[(len(c) - 1) // 2], c[-1]) if c else (None, None)
        old = f'{num(half[1])}>{num(last[1])}' if c else '-'
        new = f'{num(half[2])}>{num(last[2])}' if c else '-'
        print(f"{j['job']:10s} {('done' if scored(j) else s.get('state', 'queued')):7s} {str(s.get('gpu', '-')):4s} "
              f"{ep:9s} {mpe:>6s} {th:>7s} {tg:>5s} {sh:>7s} {sg:>5s}  {old:>17s}  {new:>15s}  {s.get('err', '')[:80]}")
    c = status('_cache')
    print(f"{'data cache':10s} {c.get('state', '-'):7s} {c.get('err', '')[:90]}")
    missing = [s for s in SETS if s not in wanted_sets()]
    if missing:
        print(f"test sets without a file on this node (left out): {', '.join(missing)}")
    waiting = [s for s in SETS if ms.SETS[s][2] and not set_ready(s)]
    if waiting:
        print(f"test files not copied yet (validation and scoring on them wait): {', '.join(waiting)}")
    print()


def this_node():
    for a in sys.argv[1:]:
        if a in ms.NODES:
            return a
    try:
        return (RUN / 'node').read_text().strip()
    except OSError:
        sys.exit('no run command was given on this node yet (or say: brief.py 135 | 136 | 137)')


if __name__ == '__main__':
    n = this_node()
    if '--jobs' in sys.argv:
        jobs_table(n)
    print(block(n))
