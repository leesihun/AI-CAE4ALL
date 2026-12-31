#!/usr/bin/env python3
"""The block to type back from B300 (standard library only). Works at any time; run.log ends with it too.

    python3 configs/UCAE/b300_fit/brief.py          the block of this node (from the last run command)
    python3 configs/UCAE/b300_fit/brief.py --jobs   every job on the screen: state, card, epoch, min/epoch, how the
                                                    training-set and new-data errors moved, last error (not typed)

Default: first a table for people (units, progress, one row per job with column titles, what each job is), then
the block to type back, numbers only. --jobs: the speed table instead of the people's table.

The block: a head line, `cols: job gap dabc st hw own cad thi djb sh ben floor h G`, then one line per job in start
order with exactly those columns:
  test-set columns  relative L2 of table A (displacement, stress, strain) in %, with the decoded mean and scale; an
                    analysis's value = mean over the table's channels, MEDIAN over the set's analyses (the
                    <name>_infer.h5 of deformed_abc_v2, static, openhw_v2, own158_v2, cadfs_v2, thingi10k_v2,
                    deepjeb_3d, shell_v2 (shared channels), bendfm_v2). Two significant digits, a leading 0 left out
                    (.58 = 0.58 %). Stage 1: reconstruction; stage 2: the loaded field predicted from the unloaded one.
  gap               error on new analyses / error on training analyses at the last validation (relative L2 behind
                    the physical-value loss of table A, fixed analyses of deformed_abc_v2). Near 1: more passes or a
                    larger model can help, more data cannot; well above 1: more data helps.
  floor             stage 2 only: the same Deformed-ABC test with the frozen encoder-decoder alone (best reachable).
  h G               hours of the training (setup + epochs + validations) and peak GPU memory (GiB reserved), cost.log.
A job not trained yet shows its state instead: q (queued), wd (waits for its training files), e<k>/<E> <m>m <G>G (training epoch, minutes per epoch,
peak GPU GiB), F:T (training failed). In a set column: s<set> scoring, F:S<set> scoring failed, w its test file is
not copied yet, - not scored. `nofile` line: needed test files not copied yet. '!n' after a name: n of the training
checks failed (methods/UCAE/general_modules/training_check.py: loss not finite, hardly fell, jumps, validation rose
after its best epoch); `python -m general_modules.training_check <run folder>` in methods/UCAE prints the report.
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import (RUN, SETS, config_values, jobs_of, key, median_pct, method_path, mps_state,  # noqa: E402
                 missing_later_train, missing_tests, missing_train, run_dir, scored, scored_set, set_ready, status, table_a, trained, wanted_sets)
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


def pct(x):
    """A percentage for people: two significant digits, the leading 0 kept (0.52, 1.2, 98)."""
    if not x == x:
        return 'nan'
    return f'{x:.0f}' if x >= 9.95 else f'{x:.1f}' if x >= 0.995 else f'{x:.2g}'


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
    if missing_train(job):
        return 'wd'
    return 'q'


SET_LABEL = {'dabc': 'DeformABC', 'st': 'static', 'hw': 'openHW', 'own': 'own158', 'cad': 'CADFS', 'thi': 'Thingi10k',
             'djb': 'DeepJEB3D', 'sh': 'shell', 'ben': 'BenDFM'}


def table_values(job, s, table):
    """Per-analysis relative L2 of `table` (A = the model's result, A_floor = stage 2's encoder-decoder alone) on set
    s, or None."""
    import json
    from run import results_file
    try:
        r = json.loads(results_file(job, s).read_text())['results'][ms.SETS[s][0]]
        return r[table]['relative']['(table)']
    except (OSError, ValueError, KeyError, TypeError):
        return None


def median_of(job, s, table='A'):
    v = table_values(job, s, table) if scored_set(job, s) else None
    return median_pct(v) if v else None


def what(job, node):
    """One line: what the job is (make_sweep's own words)."""
    name = job['job']
    if name in ms.A_JOBS:
        return ms.A_JOBS[name][2]
    enc, arms = ms.STAGE2[node]
    for c, a in arms:
        if ms.s2_name(enc, c, a) == name:
            return f'{ms.CORES[c]}, {ms.b_arms(c)[a][1]}, on the encoder of {enc}'
    return ''


def state_words(job):
    s = status(key(job))
    st = s.get('state', 'queued')
    if scored(job):
        return 'done'
    if st == 'fail':
        return {'T': 'FAILED training', 'W': 'FAILED no encoder', 'R': 'FAILED runner'}.get(
            s.get('stage', ''), f"FAILED scoring {s.get('stage', '')[1:]}")
    if st == 'train':
        e = epoch_info(job)
        return f'training {e[0] + 1}/{e[1]}' if e else 'training (start)'
    if st == 'score':
        return f"scoring {s.get('set', '')}"
    if st == 'testwait':
        return 'waiting: test files'
    if trained(job):
        return 'waiting: scoring'
    if missing_train(job):
        return 'waiting: training files'
    if job['after'] and not trained(dict(job, job=job['after'], kind='s1')):
        return f"waiting: {job['after']}"
    return 'waiting'


def ratio_to(job, ref):
    """Geometric mean over the sets both have of (job's error / ref's error), or None."""
    import math
    xs = []
    for s in SETS:
        a, b = median_of(job, s), median_of(ref, s)
        if a and b:
            xs.append(math.log(a / b))
    return math.exp(sum(xs) / len(xs)) if xs else None


def width(text):
    """Terminal columns of text (Korean letters take two)."""
    import unicodedata
    return sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in text)


def pad(text, n, right=False):
    gap = ' ' * max(0, n - width(text))
    return gap + text if right else text + gap


def table(head, rows, right_from=2):
    """Columns sized to their widest cell; columns from right_from on are right-aligned (numbers)."""
    cols = [max(width(str(r[i])) for r in [head] + rows) for i in range(len(head))]
    line = lambda r: '  '.join(pad(str(c), cols[i], i >= right_from and i < len(head) - 1) for i, c in enumerate(r))
    return [line(head), '-' * width(line(head))] + [line(r) for r in rows]


def hours_left(job):
    e = epoch_info(job)
    return (e[1] - e[0] - 1) * e[2] / 3600 if e else None


def check_words(text):
    """A failed training check (general_modules/training_check.py) in plain words."""
    import re
    m = re.search(r'ended at ([\d.e+-]+) of its first epoch', text)
    if 'hardly fell' in text and m:
        x = float(m.group(1))
        return (f'the training loss fell only to {x:.2g}x its first epoch' if x < 1 else
                f'the training loss did not fall ({x:.2g}x its first epoch)') + ' (limit 0.5x): the model hardly learns'
    if 'NaN or infinite' in text:
        return 'some loss values are NaN or infinite: the training may have broken'
    if 'jumps of a training term' in text:
        return 'the training loss jumped well above the epoch before (' + text.split(': ', 1)[-1] + ')'
    m = re.search(r'rose x([\d.]+) after its best epoch', text)
    if m:
        return f'the validation loss rose {m.group(1)}x after its best epoch: overfitting? (the last checkpoint is kept)'
    return text


def ref_for(job, by_name):
    """The job a stage-1 job is compared with: `all` for the jobs that train on the seven files of `all`, `base` for
    the jobs that train on Deformed-ABC v2 alone; None when that job is not on this node (node 137 has no `base`:
    compare its batch jobs with base of node 135 or 136 by hand)."""
    from run import train_files_of
    many = len(train_files_of(job)) > 1
    ref = by_name.get('all' if many else 'base')
    return ref if ref is not None and ref['job'] != job['job'] else (job if job['job'] in ('base', 'all') else None)


def notes(node, jobs, ref):
    """What needs a look, in plain words: failures, a processor that does not learn, clear wins and losses."""
    out = []
    for j in jobs:
        s, name = status(key(j)), j['job']
        if s.get('state') == 'fail':
            out.append(f"! {name}: {state_words(j)} - {s.get('err', '')[:110]}\n"
                       f"    -> running the same run command again retries it (a training resumes). Logs: output/ucae/b300_fit/_runner/logs/{name}.*")
        r = log_of(j)
        c = fit_curve(r)
        if j['kind'] == 's2' and c and c[-1][2] >= 90:
            out.append(f"! {name}: stage-2 error on new data is {pct(c[-1][2])} % at the validation of epoch {c[-1][0] + 1}: "
                       "the processor is hardly learning (100 % = as bad as predicting all zeros).\n"
                       "    -> decide whether to keep it. No new starts on this node: run.py --stop (running jobs finish)")
        try:
            bad = [t for ok, t in training_check().checks(r) if ok is False] if r and r['epochs'] and trained(j) else []
        except Exception:
            bad = []
        for t in bad:
            out.append(f'- {name}: {check_words(t)}')
        rj = ref_for(j, {k['job']: k for k in jobs}) if j['kind'] == 's1' else None
        if rj is not None and rj is not j and scored(j):
            x, ref = ratio_to(j, rj), rj
            if x and x >= 2:
                out.append(f"- {name}: {x:.1f}x worse than {ref['job']} ({what(j, node)})")
            elif x and x <= 0.5:
                out.append(f"* {name}: {1 / x:.1f}x better than {ref['job']} ({what(j, node)}), more than the seed spread (up to 2x)")
        if j['kind'] == 's1' and scored(j) and c and c[-1][1] > 0 and c[-1][2] / c[-1][1] >= 1.5:
            out.append(f'- {name}: error on new data is {c[-1][2] / c[-1][1]:.1f}x the error on training data: more '
                       'data may help')
    t = missing_later_train(node)
    if t:
        held = [j['job'] for j in jobs if not trained(j) and missing_train(j)]
        out.append('! training files not copied yet: ' + ', '.join(t) + f'\n    -> {len(held)} jobs wait for them ('
                   + ', '.join(held) + '); rsync them into the data folder, the runner starts those jobs by itself')
    m = missing_tests()
    if m:
        out.append('! test files not copied yet: ' + ', '.join(m) + '\n    -> rsync them into the data folder '
                   '(trainings started before that run to their end without validation on those datasets)')
    if status('_cache').get('state') == 'fail':
        out.append(f"! data cache failed: {status('_cache').get('err', '')[:110]}")
    if mps_state() == 'off':
        out.append('- MPS is off: the jobs of one card take turns (slower)')
    return out


def sparkline(values, n=24):
    """▁▂▃▄▅▆▇█ of values on a log scale (min = ▁, max = █), at most n of them evenly picked."""
    import math
    v = [x for x in values if x and x > 0]
    if len(v) < 2:
        return ''
    if len(v) > n:
        v = [v[round(i * (len(v) - 1) / (n - 1))] for i in range(n)]
    hi = math.log(max(v))
    lo = min(math.log(min(v)), hi - math.log(2))     # at least a factor 2 from bottom to top: 99 -> 98 stays flat
    utf = (getattr(sys.stdout, 'encoding', '') or '').lower().replace('-', '').startswith('utf8')
    bars = '▁▂▃▄▅▆▇█' if utf else '_.-=+*#@'          # plain characters where the terminal is not UTF-8
    return ''.join(bars[0 if hi == lo else round((math.log(x) - lo) / (hi - lo) * 7)] for x in v)


def loss_trend(r):
    """(now / first, change per epoch over the last epochs in %, words) of the training value loss, or None."""
    train = (r or {}).get('parts', {}).get('train', {})
    term = 'A_v' if 'A_v' in train else 'v' if 'v' in train else None
    pts = [(k, v) for k, v in sorted(train.get(term, {}).items()) if v is not None and v > 0] if term else []
    if len(pts) < 2:
        return None
    last = pts[-min(len(pts), 6):]
    import math
    per = 100 * (math.exp((math.log(last[-1][1]) - math.log(last[0][1])) / max(1, last[-1][0] - last[0][0])) - 1)
    word = 'still falling' if per < -1 else 'about flat' if per <= 1 else 'RISING'
    return pts[-1][1] / pts[0][1], per, word


def progress_lines(job, state):
    """Two or three lines of plain words: where the training is, how its loss and errors went."""
    r, e, tc = log_of(job), epoch_info(job), train_cost(job)
    s = status(key(job))
    name = job['job'] + (flag(r) if trained(job) else '')
    head = f'{name}  {state}'
    if e and not trained(job):
        h = hours_left(job)
        head += (f' ({100 * (e[0] + 1) / e[1]:.0f} %) | {tc[1] if tc and tc[1] else e[2] / 60:.0f} min/epoch'
                 + (f' | ~{h:.1f} h left, ends ~{time.strftime("%m-%d %H:00", time.localtime(time.time() + 3600 * h))}'
                    if h is not None else ''))
    elif e:
        head += f' | {e[1]} epochs'
    if tc:
        head += f' | {tc[0]:.1f} h so far | GPU {tc[2]:.0f} GB'
    if s.get('gpu') is not None and not trained(job):
        head += f" | card {s.get('gpu')}"
    lines = [head]
    lt = loss_trend(r)
    lr = [v[3] for _, v in sorted((r or {}).get('epochs', {}).items()) if v[3] is not None] if r else []
    if lt:
        lines.append('    training loss: ' + (f'down to {100 * lt[0]:.2g} % of its first epoch' if lt[0] < 1 else
                                                  f'UP to {lt[0]:.2g}x its first epoch')
                     + f', lately {lt[1]:+.1f} % per epoch ({lt[2]})'
                     + (f' | learning rate now {lr[-1]:.1e}' if lr else ''))
    c = fit_curve(r)
    if c:
        best = min(c, key=lambda x: x[2])
        text = (f'    error on new data: first {pct(c[0][2])} % -> now {pct(c[-1][2])} % (epoch {c[-1][0] + 1})'
                f' | lowest {pct(best[2])} % (epoch {best[0] + 1}) | on training data now {pct(c[-1][1])} %')
        if best[0] != c[-1][0] and c[-1][2] > 1.1 * best[2]:
            text += ' | rose after its lowest: overfitting?'
        lines.append(text)
        sp = sparkline([x[2] for x in c])
        if sp:
            lines.append(f'    trend: {sp}  ({len(c)} validations)')
    elif not trained(job) and e is None:
        lines.append('    before its first epoch (building the model / compiling)')
    return lines


def readable(node):
    """For people, above the block: progress, what needs a look, the running trainings, the results."""
    jobs = jobs_of(node)
    by_name = {j['job']: j for j in jobs}
    sets = [s for s in SETS if s in wanted_sets()]
    ref = by_name.get('base') or by_name.get('all')
    words = {j['job']: state_words(j) for j in jobs}
    running = [j for j in jobs if words[j['job']].startswith(('training', 'scoring'))]
    left = max([h for h in (hours_left(j) for j in running) if h is not None] or [0])
    bar = '=' * 100
    out = [bar, f"UCAE b300_fit | node {node} | {time.strftime('%Y-%m-%d %H:%M')}", bar,
           f"Progress: {sum(v == 'done' for v in words.values())} of {len(jobs)} done | {len(running)} running | "
           f"{sum(v.startswith('FAILED') for v in words.values())} failed | "
           f"{sum(v.startswith('waiting') for v in words.values())} waiting | longest running training ~{left:.0f} h left",
           '',
           'How to read',
           '  error %        how well the model matches the solver. Per analysis, over all its nodes:',
           '                 |model - solver| / |solver| (displacement, stress, strain); then the median over the analyses.',
           '                 0 = exact, 100 = as bad as predicting all zeros. Lower is better. The same recipe with another',
           '                 seed differed by up to 2x (b300_hp): a smaller difference may be chance.',
           '  training loss  what the training minimizes. Its size means nothing by itself; look at how far it fell',
           '                 from the first epoch and whether it still falls.',
           '  validation     after each epoch, the error on the same fixed analyses: "training data" = analyses it trains',
           '                 on, "new data" = analyses it never sees (Deformed-ABC). The error on new data is what counts.',
           '                 Both close: longer training or a larger model helps. New data much worse: more data helps.',
           '  trend          the error on new data at each validation, first on the left; lower bar = better (log scale).',
           '',
           '[Needs a look]']
    n = notes(node, jobs, ref)
    out += ['  ' + x for x in n] if n else ['  nothing']
    active = [j for j in jobs if trained(j) or j in running]
    if active:
        out += ['', '[Trainings]  (running first, then finished)']
        for j in sorted(active, key=lambda j: trained(j)):
            out += ['  ' + x for x in progress_lines(j, words[j['job']])]
    waiting = [j['job'] for j in jobs if not trained(j) and words[j['job']].startswith('waiting')]
    if waiting:
        out += ['', f'[Not started] {len(waiting)}, in start order (stage 2 after its encoder): ' + ', '.join(waiting)]
    for kind, title, extra in (('s1', '[Stage 1 results: encoder-decoder, error of the field encoded and decoded again]',
                                'vs ref'),
                               ('s2', '[Stage 2 results: error of the loaded field predicted from the unloaded one]',
                                'enc-only')):
        rows = []
        for j in (j for j in jobs if j['kind'] == kind):
            vals = [median_of(j, s) for s in sets]
            if kind == 's2':
                fl = median_of(j, 'dabc', 'A_floor') if 'dabc' in sets else None
                ex = pct(fl) if fl is not None else '-'
            else:
                rj = ref_for(j, by_name)
                r = ratio_to(j, rj) if rj is not None else None
                ex = f"{r:.2f}x {'' if rj is j else rj['job']}".strip() if r is not None else '-'
            c = train_cost(j)
            rows.append([j['job'] + (flag(log_of(j)) if trained(j) else ''), words[j['job']]] + [pct(v) if v is not None else '-' for v in vals]
                        + [ex, f'{c[0]:.1f}h' if c else '-', f'{c[2]:.0f}GB' if c else '-', what(j, node)])
        if rows:
            out += ['', title]
            out += ['  ' + x for x in table(['job', 'state'] + [SET_LABEL[s] for s in sets]
                                            + [extra, 'hours', 'GPU', 'what it changes'], rows)]
    out += ['', "'enc-only' = the same test with stage 2's encoder-decoder alone: the best the processor can reach.",
            "'vs ref' = error / error of the reference on the same data (base: Deformed-ABC only, all: seven files),",
            "  geometric mean over the sets both have (0.80x = 20 % better). Node 137 has no base: compare its batch",
            "  jobs with base of node 135 or 136.",
            "'!n' = n automatic checks of a finished training failed (see [Needs a look]). Speed and errors in detail: "
            "python3 configs/UCAE/b300_fit/brief.py --jobs",
            'No new starts on this node: python3 configs/UCAE/b300_fit/run.py --stop | end everything: '
            'bash configs/UCAE/b300_fit/kill_all.sh',
            bar]
    return '\n'.join(out)


def block(node):
    """The block to type back: numbers only, one line per job in a fixed column order (the `cols` line)."""
    jobs = jobs_of(node)
    st = {j['job']: status(key(j)) for j in jobs}
    done = sum(scored(j) for j in jobs)
    run = sum(s.get('state') in ('train', 'score') for s in st.values())
    fails = sum(s.get('state') == 'fail' for s in st.values())
    left = 0.0
    for j in jobs:
        if st[j['job']].get('state') == 'train':
            e = epoch_info(j)
            if e:
                left = max(left, (e[1] - e[0] - 1) * e[2] / 3600)
    lines = ['==== TYPE THIS BACK ====',
             f"fit {node} {time.strftime('%m-%d %H:%M')} d{done}/{len(jobs)} r{run} f{fails} left{left:.0f}h "
             f"mps {mps_state()} cache {status('_cache').get('state', '-')}",
             'cols: job gap ' + ' '.join(SETS) + ' floor h G']
    if missing_tests() or missing_later_train(node):
        lines.append('nofile ' + ' '.join(missing_later_train(node) + missing_tests()))
    for j in jobs:
        r = log_of(j)
        name = j['job'] + flag(r)
        if not trained(j):
            lines.append(f'{name} {state_cell(j)}')
            continue
        cells = [gap(r)[1:]]
        stt = st[j['job']]
        for s in SETS:
            v = median_of(j, s)
            if v is not None:
                cells.append(num(v))
            elif stt.get('state') == 'fail' and stt.get('stage') == f'S{s}':
                cells.append(f'F:S{s}')
            elif stt.get('state') == 'score' and stt.get('set') == s:
                cells.append(f's{s}')
            elif ms.SETS[s][2] and not set_ready(s):
                cells.append('w')
            else:
                cells.append('-')
        fl = median_of(j, 'dabc', 'A_floor') if j['kind'] == 's2' else None
        cells.append(num(fl) if fl is not None else '-')
        c = train_cost(j)
        cells += [f'{c[0]:.1f}', f'{c[2]:.0f}'] if c else ['-', '-']
        lines.append(f'{name} ' + ' '.join(cells))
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
    else:
        print(readable(n))
        print()
    print(block(n))
