"""Did a training go well? Reads the epoch log (train.log) and loss_parts.log of a stage-1 or stage-2 run.

    python -m general_modules.training_check ../../output/ucae/stage2/ab_upt  [more run folders or train.log files]

Prints, per run, how every loss term moved over the epochs and what looks wrong, and writes loss_curve.png beside
the log (needs matplotlib; without it only the text). Both trainers call it too: the picture after every validation,
the text once at the end of the training (and into training_check.txt).

What is read:
  train.log        `Elapsed: <s>s Epoch <k> TrainOpt <loss> Valid <loss> | Valid skipped LR: <lr>` per epoch, the
                   config at its top (training_epochs, physical_start_epoch) and the resume lines;
  loss_parts.log   `Epoch <k> <kind> <term> <value> ...`, kind = train (mean over the epoch's training samples, in
                   training mode), valid <dataset> and train_fixed <dataset> (fixed analyses of the inference file
                   and of the training file, all nodes, never augmented).
After a resume an epoch can be written twice: the last line counts.

Terms: v = squared error of the normalized values, vbar and ell = of the mean and the scale of a channel, phys = the
mean over the channels of log(1 + e^2), e = relative L2 of the physical values with the decoded mean and scale
(stage 1 writes them per table: A_v, B_phys, ...). The report also gives phys as that relative L2, sqrt(exp(phys) - 1).
TrainOpt is not compared between epochs: the physical-value loss joins it at physical_start_epoch.

The checks (a run that fails one is marked [!!]; the limits are rules of thumb, not proofs):
  finite       no loss is NaN or infinite;
  fell         every training `v` term ends below FELL of its first epoch;
  jumps        a training `v` or `phys` term rose above JUMP x the epoch before (after the first JUMP_FROM epochs);
  valid        the last validation loss is within VALID_RISE of the best one;
  gap          valid / train_fixed at the end, reported only: far above 1 = the training set is fit much better
               than new analyses;
  end          change of the training `v` terms over the last tenth of the epochs, reported only.
Standard library only (the B300 type-back script loads this file by path); matplotlib is imported in `plot`.
"""
import math
import os
import re
import sys

FELL, JUMP, JUMP_FROM, VALID_RISE = 0.5, 1.5, 3, 1.10
EPOCH_LINE = re.compile(r'Elapsed: ([\d.]+)s Epoch (\d+) TrainOpt (\S+) Valid (\S+) LR: (\S+)')


def _num(text):
    try:
        return float(text)
    except ValueError:
        return None


def log_paths(run):
    """(train.log, folder) of a run folder or of a log file."""
    run = str(run)
    if os.path.isdir(run):
        return os.path.join(run, 'train.log'), run
    return run, os.path.dirname(run)


def read(run):
    """-> dict(epochs {k: (elapsed s, TrainOpt, Valid or None, lr)}, parts {kind: {term: {k: value}}}, total epochs,
    physical_start_epoch, resumes, name) or None when there is no epoch log."""
    log, folder = log_paths(run)
    try:
        with open(log, errors='replace') as f:
            text = f.read()
    except OSError:
        return None
    epochs = {}
    for m in EPOCH_LINE.finditer(text):
        epochs[int(m.group(2))] = (float(m.group(1)), _num(m.group(3)), _num(m.group(4)), _num(m.group(5)))
    keys = dict(re.findall(r'^(training_epochs|physical_start_epoch|physical_weight)\s+(\S+)', text, re.M))
    parts = {}
    try:
        with open(os.path.join(folder, 'loss_parts.log'), errors='replace') as f:
            lines = f.read().splitlines()
    except OSError:
        lines = []
    for line in lines:
        t = line.split()
        if len(t) < 5 or t[0] != 'Epoch' or not t[1].isdigit():
            continue
        i = next((i for i in range(3, len(t) - 1) if _num(t[i + 1]) is not None and _num(t[i]) is None), None)
        if i is None:
            continue
        kind = parts.setdefault(' '.join(t[2:i]), {})
        for term, value in zip(t[i::2], t[i + 1::2]):
            kind.setdefault(term, {})[int(t[1])] = _num(value)
    physical = float(keys.get('physical_weight', 0) or 0) > 0
    name = os.path.basename(os.path.normpath(folder)) or folder
    if os.path.basename(log) != 'train.log':                         # several logs in one folder: name the file
        name += '/' + os.path.basename(log)
    return dict(epochs=epochs, parts=parts, total=int(keys['training_epochs']) if 'training_epochs' in keys else None,
                physical_start=int(keys.get('physical_start_epoch', 0)) if physical else None,
                resumes=text.count('==== Resume'), name=name, folder=folder)


def relative_l2(phys):
    """The relative L2 that gives this phys value, log(1 + e^2) -> e."""
    return math.sqrt(max(math.exp(min(phys, 700.0)) - 1.0, 0.0))


def _fmt(x):
    return '   -    ' if x is None else f'{x:8.2e}'


def _is_v(term):
    return term == 'v' or term.endswith('_v')


def _is_phys(term):
    return term == 'phys' or term.endswith('_phys')


def _series(values):
    """[(epoch, value)] sorted, without missing values."""
    return [(k, v) for k, v in sorted(values.items()) if v is not None]


def _at(series, share):
    return series[min(len(series) - 1, int(round(share * (len(series) - 1))))]


def checks(run):
    """-> [(ok: True / False / None for 'reported only', text)] of a `read` result."""
    out = []
    every = [v for kind in run['parts'].values() for term in kind.values() for v in term.values()]
    every += [x for e in run['epochs'].values() for x in e[1:3] if x is not None]
    bad = [v for v in every if v is None or not math.isfinite(v)]
    out.append((not bad, 'every loss is a finite number' if not bad else f'{len(bad)} loss values are NaN or infinite'))
    train = run['parts'].get('train', {})
    for term in [t for t in train if _is_v(t)]:
        s = _series(train[term])
        if len(s) < 2 or not s[0][1]:
            continue
        ratio = s[-1][1] / s[0][1]
        out.append((ratio < FELL, f'train {term} ended at {ratio:.3g} of its first epoch ({s[0][1]:.3g} -> '
                                  f'{s[-1][1]:.3g})' + ('' if ratio < FELL else f': hardly fell (limit {FELL})')))
        tenth = max(1, len(s) // 10)
        if len(s) >= 2 * tenth + 1:
            late = sum(v for _, v in s[-tenth:]) / tenth
            before = sum(v for _, v in s[-2 * tenth:-tenth]) / tenth
            out.append((None, f'train {term}, last tenth of the epochs against the tenth before: '
                              f'{100 * (late / before - 1):+.1f} %'))
    jumps = []
    for term in [t for t in train if _is_v(t) or _is_phys(t)]:
        s = _series(train[term])
        jumps += [f'{term} at epoch {k} (x{v / p:.1f})' for (_, p), (k, v) in zip(s, s[1:])
                  if k >= JUMP_FROM and p > 0 and v > JUMP * p]
    out.append((not jumps, f'no training term rose above {JUMP} x the epoch before' if not jumps else
                f'{len(jumps)} jumps of a training term: ' + ', '.join(jumps[:6]) + (' ...' if len(jumps) > 6 else '')))
    for kind in sorted(k for k in run['parts'] if k.startswith('valid ')):
        s = _series(run['parts'][kind].get('loss', {}))
        if len(s) < 2:
            continue
        best = min(s, key=lambda x: x[1])
        rise = s[-1][1] / best[1] if best[1] > 0 else 1.0
        out.append((rise <= VALID_RISE, f'{kind}: last loss {s[-1][1]:.3g}, best {best[1]:.3g} at epoch {best[0]}'
                    + ('' if rise <= VALID_RISE else f': rose x{rise:.2f} after its best epoch')))
        fit = _series(run['parts'].get('train_fixed ' + kind[6:], {}).get('loss', {}))
        if fit and fit[-1][1] > 0:
            out.append((None, f'{kind} / train_fixed at the end: {s[-1][1] / fit[-1][1]:.2f}'))
    return out


def report(run):
    """Text report of a run folder or log file -> (lines, number of failed checks) or (lines, None) without a log."""
    r = read(run) if not isinstance(run, dict) else run
    if r is None or not r['epochs']:
        return [f'{run}: no epoch log'], None
    done, last = len(r['epochs']), max(r['epochs'])
    per_epoch = r['epochs'][last][0] / (last + 1)
    lines = [f"run {r['name']}: {done} epochs written" + (f" of {r['total']}" if r['total'] else '')
             + f', {per_epoch / 60:.1f} min per epoch' + (f", resumed {r['resumes']}x" if r['resumes'] else '')]
    if r['physical_start'] is not None:
        lines.append(f"  (the physical-value loss joins the training loss at epoch {r['physical_start']}: TrainOpt "
                     'steps up there, the terms below do not)')
    for kind in ['train'] + sorted(k for k in r['parts'] if k != 'train'):
        terms = r['parts'].get(kind)
        if not terms:
            continue
        s0 = _series(next(iter(terms.values())))
        marks = sorted({_at(s0, q)[0] for q in (0, 0.25, 0.5, 0.75, 1)})
        lines.append(f"  {kind:<22s}" + ''.join(f'{"ep " + str(k):>10s}' for k in marks) + '   last/first')
        for term, values in terms.items():
            s = dict(_series(values))
            row = [s.get(k) for k in marks]
            ratio = f'{row[-1] / row[0]:10.3g}' if row[0] and row[-1] is not None else ''
            lines.append(f'    {term:<20s}' + ''.join(f'{_fmt(x):>10s}' for x in row) + ratio)
            if _is_phys(term):
                rel = [None if x is None else 100 * relative_l2(x) for x in row]
                lines.append(f"    {'  = relative L2, %':<20s}" + ''.join(
                    f'{"-" if x is None else format(x, ".3g"):>10s}' for x in rel))
    failed = 0
    lines.append('  checks')
    for ok, text in checks(r):
        failed += ok is False
        lines.append(f"    [{'ok' if ok else '..' if ok is None else '!!'}] {text}")
    lines.append(f"  verdict: {'OK' if not failed else f'CHECK ({failed} flagged)'}"
                 + ('' if r['total'] is None or done >= r['total'] else ' - training not finished'))
    return lines, failed


def cell(run):
    """Short form for a typed report: `<first>><last> g<valid / train_fixed>[!n]` of the training `v` term (stage 1:
    of table A), n = failed checks. '-' without an epoch log."""
    r = read(run)
    if r is None or not r['epochs']:
        return '-'
    train = r['parts'].get('train', {})
    term = 'v' if 'v' in train else 'A_v' if 'A_v' in train else None
    s = _series(train[term]) if term else []
    text = f'{s[0][1]:.2g}>{s[-1][1]:.2g}' if s else '?'
    gaps = []
    for kind in (k for k in r['parts'] if k.startswith('valid ')):
        v = _series(r['parts'][kind].get('loss', {}))
        f = _series(r['parts'].get('train_fixed ' + kind[6:], {}).get('loss', {}))
        if v and f and f[-1][1] > 0:
            gaps.append(v[-1][1] / f[-1][1])
    if gaps:
        text += f' g{sum(gaps) / len(gaps):.2g}'
    failed = sum(ok is False for ok, _ in checks(r))
    return text + (f'!{failed}' if failed else '')


def plot(run, path=None):
    """loss_curve.png beside the log: the training terms and the validation loss per epoch (left), the relative L2
    behind `phys` (right). Returns the path, or None when matplotlib is missing or there is nothing to draw."""
    r = read(run) if not isinstance(run, dict) else run
    if r is None or not r['parts'].get('train'):
        return None
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as e:                                           # no plotting backend: the run goes on
        print(f'loss_curve.png not written ({type(e).__name__}: {e})')
        return None
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))
    for term, values in r['parts']['train'].items():
        s = _series(values)
        if _is_phys(term):
            right.plot([k for k, _ in s], [100 * relative_l2(v) for _, v in s], label=f'train {term}')
        elif not term.endswith('kl'):
            left.plot([k for k, _ in s], [v for _, v in s], label=f'train {term}')
    for kind, terms in sorted(r['parts'].items()):
        if kind == 'train':
            continue
        style = dict(marker='o', ms=3, ls='--' if kind.startswith('valid') else ':')
        s = _series(terms.get('loss', {}))
        if s:
            left.plot([k for k, _ in s], [v for _, v in s], label=f'{kind} loss', **style)
        for term in [t for t in terms if _is_phys(t)]:
            s = _series(terms[term])
            right.plot([k for k, _ in s], [100 * relative_l2(v) for _, v in s], label=f'{kind} {term}', **style)
    for ax, title in ((left, 'loss terms'), (right, 'relative L2 of the physical values, % (from phys)')):
        if r['physical_start']:
            ax.axvline(r['physical_start'], color='0.7', lw=0.8)
        ax.set_yscale('log')
        ax.set_xlabel('epoch')
        ax.set_title(title, fontsize=10)
        ax.grid(True, which='both', lw=0.3, alpha=0.5)
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle(r['name'], fontsize=10)
    fig.tight_layout()
    path = path or os.path.join(r['folder'], 'loss_curve.png')
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def after_validation(log):
    """Called by the trainers after a validation with their epoch log file: the picture, never an error."""
    try:
        plot(log)
    except Exception as e:
        print(f'loss_curve.png not written ({type(e).__name__}: {e})')


def at_end(log):
    """Called by the trainers after the last epoch: picture, report on the console and in training_check.txt."""
    try:
        after_validation(log)
        lines, _ = report(log)
        print('\n' + '\n'.join(lines))
        with open(os.path.join(log_paths(log)[1], 'training_check.txt'), 'w') as f:
            f.write('\n'.join(lines) + '\n')
    except Exception as e:
        print(f'training check not written ({type(e).__name__}: {e})')


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    worst = 0
    for run in argv:
        lines, failed = report(run)
        print('\n'.join(lines))
        if failed is not None:
            path = plot(run)
            if path:
                print(f'  picture: {path}')
        worst = max(worst, 1 if failed else 0)
        print()
    return worst


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
