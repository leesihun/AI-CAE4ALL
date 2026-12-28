#!/usr/bin/env python3
"""Queue runner of the b300_dabc2 round (standard library only; Python 3.8+ on Linux).

    bash configs/UCAE/b300_dabc2/run.sh            checks, then everything in the background

Options:
    --check          only the checks, start nothing
    --gpus 0,2,3     cards to use (default: all but BROKEN_GPUS below, card 1: it is faulty since 2026-12-28)
    --slots N        jobs per card (default 1)
    --jobs a,b       only these jobs (s1_d64, s1_d128, s2_d64_ab_upt, ...); a stage-2 job still waits for its s1
    --stop           start nothing new; the running jobs finish
    --kill           end this runner and everything it started
    --foreground     stay in the terminal

Order of work:
  1. checks in the terminal: data files and sizes, free disk, cards, UCAE's validator on all 16 configs, the
     launcher's --check of the two stage-1 trainings; then the runner leaves the terminal;
  2. the data cache (one process per split, both at once; ~1-3 h the first time, then seconds): it must exist
     before the trainings start, because two trainings that find it missing would write the same file;
  3. eight jobs, one per card: s1_d128 and s1_d64 (stage 1), then, as soon as an s1 checkpoint is final, its three
     stage-2 jobs (ARMS: ab_upt, transolver, himgn), so stage 2 is 3 x 2 = 6 jobs on the 7 cards in use. A job = training, then its scoring on deformed_abc_v2_infer.h5 on the same card (stage 1:
     mode inference, stage 2: mode predict).

Running the same command again is always right: finished jobs are skipped, a cut-off training goes on from its last
resume state (at most ~15 min lost), failed jobs are tried again. Everything goes to output/ucae/b300_dabc2/
(runner state in _runner/). Interpreter: UCAE_PYTHON, else ai_cae4all.local.toml (ucae), else the one running this.
"""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
METHOD = REPO / 'methods' / 'UCAE'
# The three DABC2_* overrides exist for the smoke test (a small copy of the round); leave them unset on B300.
CONF = Path(os.environ.get('DABC2_CONFIGS', HERE)).resolve()
OUT = Path(os.environ.get('DABC2_OUT', REPO / 'output' / 'ucae' / 'b300_dabc2')).resolve()
RUN = OUT / '_runner'
DATA = Path(os.environ.get('DABC2_DATA', REPO / 'dataset' / 'foundation_model' / 'structural')).resolve()
FILES = {'deformed_abc_v2.h5': 86506918975, 'deformed_abc_v2_infer.h5': 9043254628}
if 'DABC2_DATA' in os.environ:
    FILES = dict.fromkeys(FILES)
DISK_GB = 500          # data cache: at most ~400 GB (train) + 42 GB (infer); the cache writer wants need < 0.9 free
LOCK = threading.Lock()


ARMS = ('ab_upt', 'transolver', 'himgn')                     # stage-2 jobs per stage-1 model (make_sweep.py)
# Cards that are never used unless --gpus names them. Card 1 is faulty (user, 2026-12-28). The numbers are the
# node's own (PCI bus order) and hold only while the node lists all NODE_CARDS cards: if the faulty card is gone
# from the list, the others have moved up and every listed card is used.
BROKEN_GPUS = (1,)
NODE_CARDS = 8


def jobs_of_round():
    """[{job, after, train, score}] in start order: a free card takes the first job whose s1 is trained."""
    out = []
    for d in (128, 64):
        s1 = f's1_d{d}'
        out.append(dict(job=s1, after=None, train=CONF / s1 / 'config_train_ucae.txt',
                        score=CONF / s1 / 'config_infer_ucae.txt'))
    for d in (128, 64):
        for p in ARMS:
            j = f's2_d{d}_{p}'
            out.append(dict(job=j, after=f's1_d{d}', train=CONF / j / 'config_train_processor.txt',
                            score=CONF / j / 'config_predict.txt'))
    return out


JOBS = jobs_of_round()


def say(*a):
    print(time.strftime('[%m-%d %H:%M:%S]'), *a, flush=True)


def die(msg):
    print(f'\nSTOPPED: {msg}', flush=True)
    sys.exit(2)


def config_values(path):
    d = {}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        line = line.split('#')[0].strip()
        if line and not line.startswith('%'):
            k, _, v = line.partition(' ')
            d[k] = v.strip()
    return d


def method_path(rel):
    return Path(os.path.normpath(METHOD / rel))


def checkpoint(job):
    return method_path(config_values(job['train'])['modelpath'])


def results_file(job):
    return method_path(config_values(job['score'])['inference_output_dir']) / 'results.json'


def interpreter():
    if os.environ.get('UCAE_PYTHON'):
        return os.environ['UCAE_PYTHON']
    sys.path.insert(0, str(REPO))
    try:
        from ai_cae4all.settings import LocalSettings
        return str(LocalSettings.load(REPO).resolve_python('ucae', 'ucae'))
    except Exception:   # noqa: BLE001 - no local settings: this interpreter
        return sys.executable


def environment(gpu=None):
    e = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', CUDA_DEVICE_ORDER='PCI_BUS_ID',
             PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', HDF5_USE_FILE_LOCKING='FALSE',
             OMP_NUM_THREADS='4', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    if gpu is not None:
        e['CUDA_VISIBLE_DEVICES'] = str(gpu)
    return e


def tools(py, *args, log=None, gpu=None, **kw):
    cmd = [py, '-B', str(HERE / 'tools.py'), *map(str, args)]
    if log is None:
        return subprocess.run(cmd, cwd=str(METHOD), env=environment(gpu), stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, universal_newlines=True, **kw)
    with open(log, 'w') as f:
        return subprocess.run(cmd, cwd=str(METHOD), env=environment(), stdin=subprocess.DEVNULL, stdout=f,
                              stderr=subprocess.STDOUT, **kw)


def launch(py, cfg, log, gpu):
    with open(log, 'a') as f:
        f.write(f'\n==== {time.strftime("%m-%d %H:%M:%S")} card {gpu} {cfg}\n')
        f.flush()
        return subprocess.run([sys.executable, '-B', 'AI_CAE4ALL_main.py', '--python', py, '--config', str(cfg)],
                              cwd=str(REPO), env=environment(gpu), stdin=subprocess.DEVNULL, stdout=f,
                              stderr=subprocess.STDOUT).returncode


def first_error(log):
    try:
        lines = Path(log).read_text(errors='replace').splitlines()
    except OSError:
        return 'no log'
    hits = [x.strip() for x in lines if re.search(r'(Error|ERROR|Killed|out of memory|FAILED)', x)]
    return (hits or [x.strip() for x in lines if x.strip()] or ['empty log'])[-1][:160]


# ---- state ------------------------------------------------------------------------------------------
def set_status(name, **kw):
    p = RUN / 'status' / f'{name}.json'
    with LOCK:
        d = json.loads(p.read_text()) if p.exists() else {}
        d.update(kw, t=int(time.time()))
        tmp = p.with_suffix('.tmp')
        tmp.write_text(json.dumps(d))
        os.replace(tmp, p)


def trained(job):
    ckpt = checkpoint(job)
    return ckpt.exists() and not Path(f'{ckpt}.resume').exists() and (RUN / 'status' / f"{job['job']}.trained").exists()


def scored(job):
    r = results_file(job)
    return trained(job) and r.exists() and r.stat().st_mtime >= checkpoint(job).stat().st_mtime


def runner_pid():
    if os.name == 'nt':
        return None
    try:
        pid = int((RUN / 'run.pid').read_text())
        os.kill(pid, 0)
        with open(f'/proc/{pid}/cmdline', 'rb') as f:
            return pid if b'b300_dabc2' in f.read() else None
    except (OSError, ValueError):
        return None


# ---- work -------------------------------------------------------------------------------------------
def step(py, job, gpu, kind):
    """kind 'train' or 'score'; two attempts (a cut-off training resumes). -> True on success."""
    name = job['job']
    cfg = job['train'] if kind == 'train' else job['score']
    log = RUN / 'logs' / f'{name}.{kind}.log'
    for attempt in (1, 2):
        t0 = time.time()
        set_status(name, state=kind, gpu=gpu, err='')
        rc = launch(py, cfg, log, gpu)
        if kind == 'train':
            ckpt = checkpoint(job)
            ok = rc == 0 and ckpt.exists() and not Path(f'{ckpt}.resume').exists()
            if ok:
                (RUN / 'status' / f'{name}.trained').write_text(str(int(time.time() - t0)))
        else:
            ok = rc == 0 and results_file(job).exists() and results_file(job).stat().st_mtime >= t0 - 2
        if ok:
            return True
        err = first_error(log)
        say(f'{name} {kind} failed on card {gpu} (rc {rc}, attempt {attempt}): {err}')
        set_status(name, state='fail', stage='T' if kind == 'train' else 'S', err=err)
        if attempt == 1 and not (RUN / 'stop').exists():
            time.sleep(60)
        else:
            break
    return False


def prepare_cache(py):
    """Both splits at once (different files, no shared output); the moments lock is UCAE's own."""
    cfg = JOBS[0]['train']
    set_status('_cache', state='building', err='')
    say('data cache: building (seconds if it exists already)')
    rc, logs = {}, {s: RUN / 'logs' / f'cache_{s}.log' for s in ('infer', 'train')}

    def build(split):
        rc[split] = tools(py, 'prep', cfg, split, log=logs[split]).returncode
    ts = [threading.Thread(target=build, args=(s,)) for s in logs]
    [t.start() for t in ts]
    [t.join() for t in ts]
    bad = [f'{s}: {first_error(logs[s])}' for s in logs if rc.get(s) != 0]
    if bad:
        set_status('_cache', state='fail', err=bad[0])
        say('data cache failed: ' + ' | '.join(bad))
        return False
    set_status('_cache', state='done', err='')
    say('data cache: ready')
    return True


def run_queue(py, jobs, gpus, slots):
    stop = RUN / 'stop'
    names, by_name = {j['job'] for j in jobs}, {j['job']: j for j in JOBS}
    pending, failed, running = list(jobs), set(), set()

    def take():
        """-> a job to run now, 'wait' (stage-2 jobs wait for their s1), or None (nothing left)."""
        with LOCK:
            for j in pending:
                if j['after'] is None or trained(by_name[j['after']]):
                    pending.remove(j)
                    running.add(j['job'])
                    return j
            return 'wait' if pending else None

    def slot(gpu, first):
        time.sleep(first)
        while not stop.exists():
            j = take()
            if j is None:
                return
            if j == 'wait':
                with LOCK:   # a stage-2 job whose s1 failed, or is not in this run and not trained, never starts
                    dead = [x for x in pending if x['after'] in failed
                            or (x['after'] not in names and not trained(by_name[x['after']]))]
                    for x in dead:
                        pending.remove(x)
                        set_status(x['job'], state='fail', stage='W', err=f"{x['after']} not trained")
                time.sleep(60)
                continue
            name = j['job']
            say(f'{name} starts on card {gpu}')
            try:
                ok = trained(j) or step(py, j, gpu, 'train')
                if not ok:
                    with LOCK:
                        failed.add(name)
                elif scored(j) or step(py, j, gpu, 'score'):
                    set_status(name, state='done', err='')
                    say(f'{name} done')
            except Exception as e:   # noqa: BLE001 - one job must not end the card's queue
                with LOCK:
                    failed.add(name)
                say(f'{name} failed: {type(e).__name__}: {e}')
                set_status(name, state='fail', stage='R', err=f'{type(e).__name__}: {e}')
            finally:
                with LOCK:
                    running.discard(name)

    for j in jobs:
        if not (RUN / 'status' / f"{j['job']}.json").exists() or not scored(j):
            set_status(j['job'], state='queued', err='')
    ts = [threading.Thread(target=slot, args=(g, 2.0 * (k * len(gpus) + i)))
          for k in range(slots) for i, g in enumerate(gpus)]
    [t.start() for t in ts]
    [t.join() for t in ts]


# ---- checks -----------------------------------------------------------------------------------------
def cache_bytes():
    d = method_path(config_values(JOBS[0]['train'])['cache_dir'])
    return sum(f.stat().st_size for f in d.glob('*') if f.is_file()) if d.exists() else 0


def checks(py, jobs):
    print(f'1. interpreter {py}')
    if not (METHOD / 'training_profiles' / 'processor_training.py').exists():
        die('methods/UCAE has no stage 2 (training_profiles/processor_training.py): git pull first')
    print('2. data files')
    bad = []
    for name, size in FILES.items():
        p = DATA / name
        if not p.exists():
            print(f'  MISSING  {p}')
            bad.append(name)
        elif size is not None and p.stat().st_size != size:
            print(f'  WRONG SIZE  {name}: {p.stat().st_size} bytes, should be {size}')
            bad.append(name)
        else:
            print(f'  ok  {p.stat().st_size / 1e9:6.1f} GB  {name}')
    if bad:
        die(f'copy these files to {DATA}/: ' + ', '.join(bad))
    OUT.mkdir(parents=True, exist_ok=True)
    for d in ('status', 'logs'):
        (RUN / d).mkdir(parents=True, exist_ok=True)
    have = cache_bytes() / 1e9
    free = shutil.disk_usage(OUT).free / 1e9
    want = max(0.0, DISK_GB - have)
    print(f'3. free disk {free:.0f} GB under {OUT} (data cache there now {have:.0f} GB, up to {DISK_GB} GB in all)')
    if free < want and not ARGS.force:
        die('too little free disk (link output/ucae/b300_dabc2/cache to a larger disk, or --force)')
    print('4. cards (the first CUDA start on a node can take minutes)')
    r = tools(py, 'count', timeout=900)                  # the driver's list; no card is started
    n = next((int(x) for x in r.stdout.strip().splitlines() if x.strip().isdigit()), 0)
    if r.returncode or n == 0:
        die(f'no usable GPU: {r.stdout[-600:]}')
    gpus = pick_cards(n)
    try:                                                 # only the cards in use are made visible and started
        r = tools(py, 'probe', *gpus, gpu=','.join(map(str, gpus)), timeout=900)
    except subprocess.TimeoutExpired:
        die('CUDA did not answer within 15 min')
    lines = r.stdout.strip().splitlines()
    seen = next((int(x) for x in lines if x.strip().isdigit()), 0)
    print('  ' + '\n  '.join(x for x in lines if x.startswith('card ')))
    if r.returncode or seen != len(gpus):
        die(f'{seen} of the cards {gpus} answer: {r.stdout[-600:]}')
    print('5. UCAE config validator on every config of the round')
    cfgs = [c for j in JOBS for c in (j['train'], j['score'])]
    r = tools(py, 'validate', *cfgs)
    print('\n'.join('  ' + x.strip() for x in r.stdout.splitlines() if x.strip().startswith(('ok', 'FAILED'))))
    if r.returncode:
        die('a config fails the UCAE validator (above)')
    print('6. launcher --check of the stage-1 trainings (stage 2 and scoring need checkpoints that do not exist yet;'
          ' the launcher checks them again when it starts them)')
    for j in JOBS[:2]:
        r = subprocess.run([sys.executable, '-B', 'AI_CAE4ALL_main.py', '--python', py, '--config', str(j['train']),
                            '--check'], cwd=str(REPO), env=environment(gpus[0]), stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, universal_newlines=True)
        (RUN / 'logs' / f"{j['job']}.check.log").write_text(r.stdout)
        print(f"  {'ok' if r.returncode == 0 else 'FAILED'}  {j['job']}")
        if r.returncode:
            print(r.stdout[-2500:])
            die(f"{j['job']} fails the launcher check (above)")
    return gpus


def pick_cards(n):
    """The cards to use on a node that lists n cards: --gpus as given, else all but BROKEN_GPUS."""
    if ARGS.gpus:
        gpus = [int(g) for g in ARGS.gpus.split(',')]
        if any(g >= n for g in gpus):
            die(f'--gpus {ARGS.gpus}: this node has cards 0-{n - 1}')
        return gpus
    if n != NODE_CARDS:
        print(f'  the node lists {n} cards, not {NODE_CARDS}: the numbers may have moved, so no card is left out; '
              'pick cards with --gpus if one of them is faulty')
        return list(range(n))
    left_out = [g for g in BROKEN_GPUS if g < n]
    if left_out:
        print(f'  not used: card {", ".join(map(str, left_out))} (BROKEN_GPUS in run.py; --gpus picks cards by hand)')
    return [g for g in range(n) if g not in BROKEN_GPUS]


def kill():
    pid = runner_pid()
    if pid is None:
        print('no b300_dabc2 runner is running')
        return
    kids = {}
    for line in subprocess.check_output(['ps', '-eo', 'pid=,ppid='], universal_newlines=True).splitlines():
        a, b = map(int, line.split())
        kids.setdefault(b, []).append(a)
    tree, todo = [], [pid]
    while todo:
        p = todo.pop()
        tree.append(p)
        todo += kids.get(p, [])

    def send(sig):
        for p in tree:
            try:
                os.kill(p, sig)
            except OSError:
                pass

    def alive():
        out = []
        for p in tree:
            try:
                with open(f'/proc/{p}/stat') as f:
                    out += [p] if f.read().rsplit(')', 1)[1].split()[0] != 'Z' else []
            except OSError:
                pass
        return out
    send(signal.SIGSTOP)
    send(signal.SIGTERM)
    send(signal.SIGCONT)
    for _ in range(30):
        if not alive():
            break
        time.sleep(1)
    send(signal.SIGKILL) if alive() else None
    n = 0   # a killed moments writer leaves its lock, and the next start would wait 12 h for it
    cache = method_path(config_values(JOBS[0]['train'])['cache_dir'])
    for f in cache.glob('*') if cache.exists() else []:
        if f.name.endswith('.lock'):
            f.unlink()
            n += 1
    print(f'{len(tree)} processes ended, {n} cache lock(s) removed; the same run command goes on from the last '
          'resume states (a half-written cache file is written again from the start)')


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gpus')
    ap.add_argument('--slots', type=int, default=1)
    ap.add_argument('--jobs')
    for f in ('check', 'stop', 'kill', 'foreground', 'force'):
        ap.add_argument(f'--{f}', action='store_true')
    ap.add_argument('--queue', help=argparse.SUPPRESS)   # internal: the detached second start
    ARGS = ap.parse_args()
    known = {j['job'] for j in JOBS}
    if ARGS.jobs and set(ARGS.jobs.split(',')) - known:
        die(f"unknown job(s) {sorted(set(ARGS.jobs.split(',')) - known)}; known: {', '.join(sorted(known))}")
    jobs = [j for j in JOBS if not ARGS.jobs or j['job'] in ARGS.jobs.split(',')]
    if ARGS.kill:
        return kill()
    if ARGS.stop:
        (RUN / 'stop').touch()
        print('no new job starts; the running ones finish. The run command removes this mark.')
        return None
    if not ARGS.queue:
        if runner_pid() and not ARGS.check:
            die(f'the runner is already running (process {runner_pid()}); see brief.py')
        py = interpreter()
        gpus = checks(py, jobs)
        if ARGS.check:
            print('\nall checks passed; nothing was started')
            return None
        if (RUN / 'stop').exists():
            (RUN / 'stop').unlink()
        if not ARGS.foreground:
            cmd = [sys.executable, '-B', str(HERE / 'run.py'), '--slots', str(ARGS.slots),
                   '--gpus', ','.join(map(str, gpus)), '--queue', py] + (['--jobs', ARGS.jobs] if ARGS.jobs else [])
            with open(RUN / 'run.log', 'a') as f:
                p = subprocess.Popen(cmd, cwd=str(REPO), stdin=subprocess.DEVNULL, stdout=f, stderr=f,
                                     start_new_session=True)
            (RUN / 'run.pid').write_text(str(p.pid))
            print(f'\nrunning in the background: {len(jobs)} jobs, {ARGS.slots} per card on cards {gpus}. '
                  f'You can log out.\n  log       tail -f {RUN}/run.log'
                  '\n  numbers   python configs/UCAE/b300_dabc2/brief.py')
            return None
    else:
        py, gpus = ARGS.queue, [int(g) for g in ARGS.gpus.split(',')]
    (RUN / 'run.pid').write_text(str(os.getpid()))
    t0 = RUN / 'status' / 't0'
    if not t0.exists():
        t0.write_text(str(int(time.time())))
    say(f'{len(jobs)} jobs, {ARGS.slots} per card on cards {gpus}, interpreter {py}')
    if prepare_cache(py):
        run_queue(py, jobs, gpus, ARGS.slots)
        say('queue empty')
    (RUN / 'run.pid').unlink()
    subprocess.run([sys.executable, '-B', str(HERE / 'brief.py')], cwd=str(REPO))
    return None


if __name__ == '__main__':
    main()
