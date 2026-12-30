#!/usr/bin/env python3
"""Queue runner of the gdo sweep (standard library only; Python 3.8+ on Linux).

    bash configs/MeshGraphNets/hyperparameter_sweep/gdo_vol/run_bracket.sh          18 jobs, 3 per card
    bash configs/MeshGraphNets/hyperparameter_sweep/gdo_vol/run_vehicle.sh           9 jobs, 1 per card

Options (after either command):
    --check          only the checks, start nothing
    --gpus 0,1,2     cards to use (default: every card on which CUDA starts; cards in use by others are shared)
    --slots N        jobs per card
    --jobs a,b       only these jobs (names as in jobs.json, e.g. seed_s42)
    --stop           start nothing new; the running jobs finish
    --kill           end this lane's runner and everything it started (other sweeps are not touched)
    --foreground     stay in the terminal

Order of work: checks in the terminal (files and sizes, disk, cards, launcher --check of every setting), then
the runner leaves the terminal and works through the queue. A job = training, then every scoring set part by
part: inference, one CSV line per sample, the predicted fields of that part deleted.
The two lanes are independent: same node or different nodes, any order.

Running the same command again is always right: finished jobs are skipped, a cut-off training goes on from its
last resume state (at most ~30 min lost), failed jobs are tried again, and scoring files that were copied to
the node later (the vehicle re-mesh files) are scored then.

Everything is written to output/b300_gdo_vol/. Interpreter: MGN_PYTHON, else ai_cae4all.local.toml (meshgraphnets,
then meshgraphnets-v), else the one that runs this script.
"""
import argparse
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
METHOD = REPO / 'methods' / 'MeshGraphNets'
JOBS = Path(os.environ.get('GDO_JOBS', HERE / 'jobs.json')).resolve()      # both overrides: smoke test
OUT = Path(os.environ.get('GDO_OUT', REPO / 'output' / 'b300_gdo_vol')).resolve()
DATA = REPO / 'dataset' / 'deterministic'
PARTS_AT_ONCE = int(os.environ.get('GDO_PARTS', 4))   # inference processes per job
CFG = json.loads(JOBS.read_text(encoding='utf-8'))
LOCK = threading.Lock()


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


def train_config(job):
    return JOBS.parent / f'config_train_{job}.txt'


def job_paths(job):
    c = config_values(train_config(job))
    ckpt = Path(os.path.normpath(METHOD / c['modelpath']))
    return ckpt, Path(os.path.normpath(METHOD / c['log_file_dir']))


def data_file(name):
    return Path(os.path.normpath(METHOD / name)) if name.startswith('../') else DATA / name


def interpreter():
    if os.environ.get('MGN_PYTHON'):
        return os.environ['MGN_PYTHON']
    sys.path.insert(0, str(REPO))
    from ai_cae4all.settings import LocalSettings
    s = LocalSettings.load(REPO)
    own = s.model_pythons
    model = 'meshgraphnets' if 'meshgraphnets' in own or 'meshgraphnets-v' not in own else 'meshgraphnets-v'
    return str(s.resolve_python(model, model))


def environment(gpu=None):
    e = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', CUDA_DEVICE_ORDER='PCI_BUS_ID',
             PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', HDF5_USE_FILE_LOCKING='FALSE',
             OMP_NUM_THREADS='4', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    if gpu is not None:
        e['CUDA_VISIBLE_DEVICES'] = str(gpu)
    return e


def tools(py, *args, gpu=None, **kw):
    return subprocess.run([py, '-B', str(HERE / 'tools.py'), *map(str, args)], env=environment(gpu),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, **kw)


def launch(py, cfg, log, gpu):
    with open(log, 'w') as f:
        return subprocess.run([sys.executable, '-B', 'AI_CAE4ALL_main.py', '--python', py, '--config', str(cfg)],
                              cwd=str(REPO), env=environment(gpu), stdin=subprocess.DEVNULL, stdout=f,
                              stderr=subprocess.STDOUT).returncode


def first_error(log):
    try:
        lines = Path(log).read_text(errors='replace').splitlines()
    except OSError:
        return 'no log'
    hits = [x.strip() for x in lines if re.search(r'(Error|ERROR|Killed|out of memory)', x)]
    return (hits or [x.strip() for x in lines if x.strip()] or ['empty log'])[-1][:160]


# ---- state ------------------------------------------------------------------------------------------
def status_file(job):
    return OUT / 'status' / f'{job}.json'


def set_status(job, **kw):
    p = status_file(job)
    with LOCK:
        d = json.loads(p.read_text()) if p.exists() else {}
        d.update(kw, t=int(time.time()))
        tmp = p.with_suffix('.tmp')
        tmp.write_text(json.dumps(d))
        os.replace(tmp, p)


def trained(job):
    ckpt, _ = job_paths(job)
    return ckpt.exists() and not Path(f'{ckpt}.resume').exists() and (OUT / 'status' / f'{job}.trained').exists()


def wanted_sets(lane):
    return [s for s in CFG['lanes'][lane]['sets'] if data_file(s['file']).exists()]


def rows_dir(job, s):
    return OUT / 'rows' / job / s['name']


def scored(job, s):
    p, ckpt = rows_dir(job, s) / 'done', job_paths(job)[0]
    return p.exists() and p.stat().st_mtime >= ckpt.stat().st_mtime


def runner_pid(lane):
    """Process id of this lane's live runner, else None."""
    if os.name == 'nt':   # signal 0 is Ctrl-C there; the sweep runs on Linux
        return None
    try:
        pid = int((OUT / f'run_{lane}.pid').read_text())
        os.kill(pid, 0)
        with open(f'/proc/{pid}/cmdline', 'rb') as f:
            return pid if b'run.py' in f.read() else None
    except (OSError, ValueError):
        return None


# ---- work -------------------------------------------------------------------------------------------
def train(py, job, gpu):
    ckpt, _ = job_paths(job)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    for attempt in (1, 2):
        t0 = time.time()
        set_status(job, state='train', gpu=gpu, err='')
        log = OUT / 'logs' / f'{job}.train.log'
        rc = launch(py, train_config(job), log, gpu)
        if rc == 0 and ckpt.exists() and ckpt.stat().st_mtime >= t0 - 2:
            (OUT / 'status' / f'{job}.trained').write_text(str(int(time.time() - t0)))
            return True
        err = first_error(log)
        shutil.copy(str(log), str(OUT / 'logs' / f'{job}.train.failed{attempt}.log'))
        say(f'{job} training failed on card {gpu} (rc {rc}, attempt {attempt}): {err}')
        set_status(job, state='fail', stage='T', err=err)
        if attempt == 1 and not (OUT / f'stop_{LANE}').exists():
            time.sleep(30)
        else:
            break
    return False


def inference_config(job, part, out, dst):
    ckpt, _ = job_paths(job)
    new = {'mode': 'inference', 'modelpath': ckpt.as_posix(), 'infer_dataset': part.as_posix(),
           'log_file_dir': (out / 'infer.log').as_posix(), 'inference_output_dir': (out / 'fields').as_posix()}
    lines = []
    for line in train_config(job).read_text(encoding='utf-8').splitlines():
        k = line.split(' ')[0]
        if k.startswith('resume_'):
            continue
        lines.append(f'{k:<32} {new[k]}' if k in new else line)
    dst.write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n') if sys.version_info >= (3, 10) \
        else dst.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def score_part(py, lane, job, gpu, s, part, errors):
    rows = rows_dir(job, s)
    csvf = rows / f'{part.stem}.csv'
    ckpt = job_paths(job)[0]
    if csvf.exists() and csvf.stat().st_mtime >= ckpt.stat().st_mtime:
        return
    work = OUT / 'work' / job / s['name'] / part.stem
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    cfg, log = work / 'config.txt', OUT / 'logs' / f"{job}.{s['name']}.{part.stem}.log"
    inference_config(job, part, work, cfg)
    rc = launch(py, cfg, log, gpu)
    if rc != 0:
        errors.append(f"{s['name']}/{part.stem} inference: {first_error(log)}")
        return
    r = tools(py, 'rows', lane, part, work / 'fields', csvf)
    if r.returncode != 0:
        errors.append(f"{s['name']}/{part.stem} scoring: {(r.stdout.strip().splitlines() or ['?'])[-1][:160]}")
        return
    shutil.rmtree(work, ignore_errors=True)


def score(py, lane, job, gpu):
    for s in wanted_sets(lane):
        if scored(job, s):
            continue
        set_status(job, state='score', stage=s['name'], gpu=gpu, err='')
        rows_dir(job, s).mkdir(parents=True, exist_ok=True)
        folder = OUT / 'parts' / s['name'] if lane == 'bracket' else OUT / 'parts' / f"v_{s['name']}"
        names = json.loads((folder / 'parts.json').read_text())['parts']
        todo, errors = queue.Queue(), []
        for n in names:
            todo.put(folder / n)

        def worker():
            while not errors:
                try:
                    part = todo.get_nowait()
                except queue.Empty:
                    return
                try:
                    score_part(py, lane, job, gpu, s, part, errors)
                except Exception as e:   # noqa: BLE001 - reported as this job's failure
                    errors.append(f'{type(e).__name__}: {e}')
        ts = [threading.Thread(target=worker) for _ in range(min(PARTS_AT_ONCE, len(names)))]
        [t.start() for t in ts]
        [t.join() for t in ts]
        if errors:
            say(f"{job} scoring {s['name']} failed: {errors[0]}")
            set_status(job, state='fail', stage=s['name'], err=errors[0])
            return False
        (rows_dir(job, s) / 'done').write_text(str(len(names)))
    return True


def prepare(py, lane, say=say):
    """The one-re-mesh training file and the parts of the scoring files (small, made once)."""
    j1 = CFG.get('j1')
    if j1 and any(j['data'] == j1['dst'] for j in CFG['lanes'][lane]['jobs']) and not data_file(j1['dst']).exists():
        say('building the training file with one re-mesh per sample')
        r = tools(py, 'subset', data_file(j1['src']), data_file(j1['dst']), j1['attr'], j1['value'])
        if r.returncode:
            die(f'subset file: {r.stdout[-600:]}')
        print('  ' + r.stdout.strip())
    for s in wanted_sets(lane):
        folder = OUT / 'parts' / (s['name'] if lane == 'bracket' else f"v_{s['name']}")
        r = tools(py, 'parts', data_file(s['file']), folder, s['part'], int(s['keep0']))
        if r.returncode:
            die(f"parts of {s['file']}: {r.stdout[-600:]}")
        if r.stdout.strip():
            print('  ' + r.stdout.strip())


def run_queue(py, lane, jobs, gpus, slots):
    stop = OUT / f'stop_{lane}'
    waiting, left = queue.Queue(), {}
    for j in jobs:
        waiting.put(j)
        left[j['data']] = left.get(j['data'], 0) + (not trained(j['job']))

    def slot(gpu, first):
        time.sleep(first)
        while not stop.exists():
            try:
                j = waiting.get_nowait()
            except queue.Empty:
                return
            job, was = j['job'], trained(j['job'])
            say(f'{job} starts on card {gpu}' + (' (already trained: scoring)' if was else ''))
            try:
                ok = was or train(py, job, gpu)
                if ok and not was:
                    with LOCK:
                        left[j['data']] -= 1
                        last = left[j['data']] == 0
                    if last:   # nobody trains on this file any more in this run
                        shutil.rmtree(OUT / 'mscache' / data_file(j['data']).stem, ignore_errors=True)
                if ok and score(py, lane, job, gpu):
                    set_status(job, state='done', err='')
                    say(f'{job} done')
            except Exception as e:   # noqa: BLE001 - one job must not end the card's queue
                say(f'{job} failed: {type(e).__name__}: {e}')
                set_status(job, state='fail', stage='R', err=f'{type(e).__name__}: {e}')

    # Card by card first, so the seeds of one setting (neighbours in the list) start on different cards.
    ts = [threading.Thread(target=slot, args=(g, 2.0 * (k * len(gpus) + i)))
          for k in range(slots) for i, g in enumerate(gpus)]
    [t.start() for t in ts]
    [t.join() for t in ts]


# ---- checks -----------------------------------------------------------------------------------------
def checks(py, lane, jobs):
    print(f'1. interpreter {py}')
    if 'def seed_training' not in (METHOD / 'training_profiles' / 'setup.py').read_text(encoding='utf-8'):
        die('methods/MeshGraphNets is older than this sweep (no training_seed): git pull first')
    print('2. data files')
    missing, need = [], sorted({j['data'] for j in jobs if not j['data'].startswith('../')})
    if any(j['data'].startswith('../') for j in jobs):
        need.append(CFG['j1']['src'])
    first = CFG['lanes'][lane]['sets'][0]['file']
    for name in sorted(set(need + [first])) + [s['file'] for s in CFG['lanes'][lane]['sets'][1:]]:
        p, want, must = data_file(name), CFG['files'].get(name), name in need or name == first
        if not p.exists():
            print(f"  {'MISSING' if must else 'not here yet (scored when you run this again)'}  {name}")
            missing += [name] * must
        elif want and p.stat().st_size != want:
            print(f'  WRONG SIZE  {name}: {p.stat().st_size} bytes, should be {want}')
            missing.append(name)
        else:
            print(f'  ok  {p.stat().st_size / 1e9:7.2f} GB  {name}')
    if missing:
        die('copy these files to dataset/deterministic/: ' + ', '.join(missing))
    OUT.mkdir(parents=True, exist_ok=True)
    free, want = shutil.disk_usage(OUT).free / 1e9, CFG['lanes'][lane]['disk_gb']
    print(f'3. free disk {free:.0f} GB (up to {want} GB are used while running)')
    if free < want and not ARGS.force:
        die(f'too little free disk under {OUT} (--force to go on anyway)')
    print('4. cards (the first CUDA start on a node can take minutes)')
    try:
        r = tools(py, 'count', timeout=900)
    except subprocess.TimeoutExpired:
        die('CUDA did not answer within 15 min on this node')
    n = next((int(x) for x in r.stdout.split() if x.isdigit()), 0) if r.returncode == 0 else 0
    if n == 0:
        die(f'no GPU visible: {r.stdout[-600:]}')
    asked = [int(g) for g in ARGS.gpus.split(',')] if ARGS.gpus else list(range(n))
    if any(g >= n for g in asked):
        die(f'--gpus {ARGS.gpus}: this node has cards 0-{n - 1}')
    # Each card in its own process. Cards that other programs use are shared: a card is left out only when no
    # CUDA context can be made on it at all (memory full, exclusive compute mode).
    seen = {}

    def look(g):
        try:
            out = tools(py, 'probe', gpu=g, timeout=900).stdout.strip().splitlines()
            seen[g] = next((x for x in reversed(out) if x.startswith(('ok ', 'unusable '))),
                           'unusable: ' + (out[-1][:200] if out else 'no answer'))
        except subprocess.TimeoutExpired:
            seen[g] = 'unusable: no answer within 15 min'
    ts = [threading.Thread(target=look, args=(g,)) for g in asked]
    [t.start() for t in ts]
    [t.join() for t in ts]
    gpus = [g for g in asked if seen[g].startswith('ok ')]
    for g in asked:
        print(f'  card {g}: ' + (seen[g][3:] if g in gpus else f'LEFT OUT, {seen[g]}'))
    if not gpus:
        die('no card can start CUDA (reasons above)')
    for d in ('status', 'logs'):
        (OUT / d).mkdir(exist_ok=True)
    print('5. scoring parts and derived files')
    prepare(py, lane, print)
    one = {}
    for j in jobs:
        one.setdefault(j['setting'], j['job'])
    print(f'6. launcher --check of {len(one)} settings')
    todo, bad = queue.Queue(), []
    for job in one.values():
        todo.put(job)

    def worker():
        while True:
            try:
                job = todo.get_nowait()
            except queue.Empty:
                return
            r = subprocess.run([sys.executable, '-B', 'AI_CAE4ALL_main.py', '--python', py, '--config',
                                str(train_config(job)), '--check'], cwd=str(REPO), env=environment(gpus[0]),
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
            (OUT / 'logs' / f'{job}.check.log').write_text(r.stdout)
            print(f"  {'ok' if r.returncode == 0 else 'FAILED'}  {job}", flush=True)
            if r.returncode:
                bad.append((job, r.stdout))
    ts = [threading.Thread(target=worker) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    if bad:
        print(bad[0][1][-2500:])
        die(f'{len(bad)} setting(s) fail the launcher check (the first is shown above)')
    return gpus


def kill(lane):
    pid = runner_pid(lane)
    if pid is None:
        print(f'no {lane} runner is running')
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
    send(signal.SIGSTOP)   # nobody starts anything new meanwhile
    send(signal.SIGTERM)
    send(signal.SIGCONT)
    for _ in range(20):
        if not alive():
            break
        time.sleep(1)
    send(signal.SIGKILL) if alive() else None
    n = 0   # a killed cache builder leaves its lock, and every later job would wait for it
    stems = {data_file(j['data']).stem for j in CFG['lanes'][lane]['jobs']}
    for d in stems:
        for f in (OUT / 'mscache' / d).glob('*'):
            if f.name.endswith('.lock') or '.tmp.' in f.name:
                f.unlink()
                n += 1
    print(f'{len(tree)} processes of the {lane} runner ended, {n} cache leftovers removed; '
          'the same run command goes on from the last resume states')


def main():
    global ARGS, LANE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('lane', choices=list(CFG['lanes']))
    ap.add_argument('--gpus')
    ap.add_argument('--slots', type=int)
    ap.add_argument('--jobs')
    for f in ('check', 'stop', 'kill', 'foreground', 'force'):
        ap.add_argument(f'--{f}', action='store_true')
    ap.add_argument('--queue', help=argparse.SUPPRESS)   # internal: the detached second start
    ARGS = ap.parse_args()
    LANE = lane = ARGS.lane
    L = CFG['lanes'][lane]
    jobs = [j for j in L['jobs'] if not ARGS.jobs or j['job'] in ARGS.jobs.split(',')]
    if not jobs:
        die('no such job')
    slots, stop, pidf = ARGS.slots or L['slots'], OUT / f'stop_{lane}', OUT / f'run_{lane}.pid'
    if ARGS.kill:
        return kill(lane)
    if ARGS.stop:
        stop.touch()
        print('no new job starts; the running ones finish. The run command removes this mark.')
        return None
    if not ARGS.queue:
        if runner_pid(lane) and not ARGS.check:
            die(f'the {lane} runner is already running (process {runner_pid(lane)}); see brief.py')
        py = interpreter()
        gpus = checks(py, lane, jobs)
        if ARGS.check:
            print('\nall checks passed; nothing was started')
            return None
        if stop.exists():
            stop.unlink()
        if not ARGS.foreground:
            cmd = [sys.executable, '-B', str(HERE / 'run.py'), lane, '--slots', str(slots),
                   '--gpus', ','.join(map(str, gpus)), '--queue', py] + (['--jobs', ARGS.jobs] if ARGS.jobs else [])
            with open(OUT / f'run_{lane}.log', 'a') as f:
                p = subprocess.Popen(cmd, cwd=str(REPO), stdin=subprocess.DEVNULL, stdout=f, stderr=f,
                                     start_new_session=True)
            pidf.write_text(str(p.pid))
            print(f'\nrunning in the background: {len(jobs)} jobs, {slots} per card on cards {gpus}. You can log out.'
                  f'\n  log       tail -f {OUT}/run_{lane}.log'
                  '\n  numbers   python configs/MeshGraphNets/hyperparameter_sweep/gdo_vol/brief.py')
            return None
    else:
        py, gpus = ARGS.queue, [int(g) for g in ARGS.gpus.split(',')]
    pidf.write_text(str(os.getpid()))
    say(f'{lane}: {len(jobs)} jobs, {slots} per card on cards {gpus}, interpreter {py}')
    t0 = OUT / 'status' / f'{lane}.t0'
    if not t0.exists():
        t0.write_text(str(int(time.time())))
    run_queue(py, lane, jobs, gpus, slots)
    say(f'{lane}: queue empty')
    pidf.unlink()
    subprocess.run([sys.executable, '-B', str(HERE / 'brief.py')], cwd=str(REPO))
    return None


if __name__ == '__main__':
    main()
