#!/usr/bin/env python3
"""Queue runner of the b300_hp round (standard library only; Python 3.8+ on Linux). README.md says what runs where.

    bash configs/UCAE/b300_hp/run_135.sh   node 135 (role in NODES of run_135.sh / run_136.sh, README.md)
    bash configs/UCAE/b300_hp/run_136.sh   node 136
    bash configs/UCAE/b300_hp/kill_all.sh  ends everything of this round on this node

Roles: A = stage-1 arms (A, 23 jobs), then C (3 jobs) on the best of A; B = the node of b300_dabc2 (after that
round): A/base again (the encoder of B), then the stage-2 arms (B, 29). run.py A | B does the same by role.

Options:
    --check          only the checks, start nothing
    --gpus 0,2,3     cards to use (default: every card but BROKEN_GPUS, none since card 1 was repaired)
    --slots N        jobs per card at most (default 3); a job starts on a card only while it has --gate GiB free
    --gate G         free GiB a card needs before one more job starts on it (default 60), and at most one start per
                     card every 3 minutes (a job takes its memory in its first minutes)
    --jobs a,b       only these jobs (A/base, B/hm_e20, ...; C/ab waits for A)
    --cache-workers  processes that write the data cache (default: half the CPU cores, at most 32)
    --stop           start nothing new; the running jobs finish
    --kill           end this runner and everything it started
    --foreground     stay in the terminal

A job = training, then its scoring on the four test sets (make_sweep.SETS; stage 1: mode inference, stage 2: mode
predict) on the same card. Running the same command again is always right: finished trainings and scorings are
skipped, a cut-off training goes on from its last resume state (at most ~15 min lost), failed ones are tried again.
Everything goes to output/ucae/b300_hp/ (runner state in _runner/). Interpreter: UCAE_PYTHON, else
ai_cae4all.local.toml (ucae), else the one running this.
"""
import argparse
import json
import math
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
sys.path.insert(0, str(HERE))
import make_sweep as ms  # noqa: E402


def method_path(rel):
    return Path(os.path.normpath(METHOD / rel))


CONF = ms.HERE
OUT = method_path(ms.OUT)
RUN = OUT / '_runner'
DATA = method_path(ms.DATA)
ENCODER_B = method_path(ms.ENCODER_B)
DABC2_CACHE = method_path(ms.DABC2_CACHE)
DABC2_RUNNER = DABC2_CACHE.parent / '_runner' / 'run.pid'
FILES = {'deformed_abc_v2.h5': 86506918975, 'deformed_abc_v2_infer.h5': 9043254628,
         'inferset/static_infer.h5': 1119386998, 'inferset/openhw_v2_infer.h5': 175546575,
         'inferset/shell_v2_infer.h5': 1004937170}
if ms.SMOKE:
    FILES = dict.fromkeys(FILES)
DISK_GB = 1 if ms.SMOKE else 480   # data cache of deformed_abc_v2: ~316 GB train + ~33 GB infer, the writer wants room to spare
RAMP_S = 5 if ms.SMOKE else 180   # at most one start per card in this time
BROKEN_GPUS = ()       # cards never used unless --gpus names them, node numbering (PCI order); card 1 was faulty
                       # 2026-12-28 and works again since 2026-12-29 (user)
NODE_CARDS = 8
LOCK = threading.RLock()   # re-entrant: take() holds it while ready() may write a status
SETS = tuple(ms.SETS)

# longest first, so the long ones do not end the round alone
A_ORDER = ['B1', 'e200', 'L16', 'n2k', 'L12', 'B32', 's1', 's2', 'base', 'lr4', 'B8', 'wd5', 'L8M4', 'L4M8',
           'h8', 'h32', 'ell1', 'ell100', 'kl10', 'kl4', 'c.3', 'c3', 'e50']
B_ORDER = ['e20', 'w2', 'base', 'lr.5', 'lr2', 'b4', 'b8', 'w.5', 'sl32', 'sl128', 'e5']
assert sorted(A_ORDER) == sorted(ms.A_ARMS)


def jobs_of(node):
    """[{job, node, kind, dir}] in start order; C jobs (node A) wait for A."""
    if node == 'A':
        out = [dict(job=f'A/{a}', node='A', kind='s1', dir=CONF / 'A' / a, after=None) for a in A_ORDER]
        out += [dict(job=f'C/{c}', node='A', kind='s2', dir=RUN / 'C' / c, after='A') for c in ms.CORES]
        return out
    out = [dict(job='A/base', node='B', kind='s1', dir=CONF / 'A' / 'base', after=None)]   # the encoder of B
    for arm in B_ORDER:
        for core in ms.CORES:
            if arm in ms.b_arms(core):
                out.append(dict(job=f'B/{core}_{arm}', node='B', kind='s2', dir=CONF / 'B' / f'{core}_{arm}',
                                after='A/base'))
    return out


ALL = {j['job']: j for node in 'AB' for j in jobs_of(node)}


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


def train_cfg(job):
    return job['dir'] / 'config_train.txt'


def score_cfg(job, s):
    return job['dir'] / f'score_{s}.txt'


def run_dir(job):
    """Output folder of a job (absolute), from make_sweep's paths (its configs may not be written yet: C)."""
    return method_path(f"{ms.OUT}/{job['job']}")


def checkpoint(job):
    return run_dir(job) / 'model.pth'


def results_file(job, s):
    return run_dir(job) / f"{'infer' if job['kind'] == 's1' else 'predict'}_{s}" / 'results.json'


def key(job):
    return job['job'].replace('/', '_')


def interpreter():
    if os.environ.get('UCAE_PYTHON'):
        return os.environ['UCAE_PYTHON']
    sys.path.insert(0, str(REPO))
    try:
        from ai_cae4all.settings import LocalSettings
        return str(LocalSettings.load(REPO).resolve_python('ucae', 'ucae'))
    except Exception:   # noqa: BLE001 - no local settings: this interpreter
        return sys.executable


def environment(gpu=None, cache_workers=0):
    e = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', CUDA_DEVICE_ORDER='PCI_BUS_ID',
             PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', HDF5_USE_FILE_LOCKING='FALSE',
             OMP_NUM_THREADS='4', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    if gpu is not None:
        e['CUDA_VISIBLE_DEVICES'] = str(gpu)
    if MPS:                                     # --mps: the jobs of a card run at the same time through one server
        e.update(mps_env())
        if gpu is not None:                     # cards by UUID: the server may number them differently
            e['CUDA_VISIBLE_DEVICES'] = ','.join(MPS.get(int(g), g) for g in str(gpu).split(','))
    if cache_workers:
        e['UCAE_CACHE_WORKERS'] = str(cache_workers)
    return e


# ---- MPS (--mps) ------------------------------------------------------------------------------------
# Without MPS the processes on one card take turns (one at a time), so three small jobs do not fill a large card:
# the card shows ~100 % "in use" while two thirds of it idle. With NVIDIA MPS they run at the same time.
# Limits: all jobs must be the same Linux user (they are); a fatal GPU error in one job can end the other jobs of
# the node (they are tried again and resume); processes started before the daemon stay outside MPS.
MPS = {}                                        # {card number: UUID}; empty = MPS not used


def mps_dir():
    return Path(f'/tmp/ucae_hp_mps_{os.getuid()}')          # short: a socket path is limited to ~100 characters


def mps_env():
    d = mps_dir()
    return {'CUDA_MPS_PIPE_DIRECTORY': str(d / 'pipe'), 'CUDA_MPS_LOG_DIRECTORY': str(d / 'log')}


def mps_control(command):
    """Sends one command to the MPS control daemon -> its answer, or None when no daemon answers."""
    if not (mps_dir() / 'pipe' / 'control').exists():
        return None
    try:
        r = subprocess.run(['nvidia-cuda-mps-control'], input=command + '\n', env=dict(os.environ, **mps_env()),
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=60)
        return r.stdout if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def card_uuids():
    r = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], stdout=subprocess.PIPE,
                       universal_newlines=True, timeout=120)
    return {int(a): b.strip() for a, b in (x.split(',') for x in r.stdout.strip().splitlines())}


def start_mps(py, gpus):
    """Starts the MPS control daemon of this user (once) and proves that a process on the first card really runs
    through it; dies otherwise, so that a round never runs "with MPS" without it."""
    if os.name == 'nt':
        die('--mps works on Linux only')
    for sub in ('pipe', 'log'):
        (mps_dir() / sub).mkdir(parents=True, exist_ok=True)
    if mps_control('get_server_list') is None:
        e = dict(os.environ, **mps_env(), CUDA_DEVICE_ORDER='PCI_BUS_ID')
        e.pop('CUDA_VISIBLE_DEVICES', None)                  # every card
        try:
            r = subprocess.run(['nvidia-cuda-mps-control', '-d'], env=e, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, universal_newlines=True, timeout=120)
        except OSError as err:
            die(f'--mps: nvidia-cuda-mps-control cannot be started ({err})')
        if r.returncode or mps_control('get_server_list') is None:
            die(f'--mps: the MPS control daemon did not start: {r.stdout[-400:]} (logs: {mps_dir()}/log)')
        print(f'  MPS control daemon started (pipes and logs in {mps_dir()})')
    else:
        print(f'  MPS control daemon already runs ({mps_dir()})')
    MPS.update(card_uuids())
    # proof: a process holds a CUDA context on the first card for a moment; nvidia-smi must then list the MPS server
    probe = subprocess.Popen([py, '-c', 'import time, torch; torch.zeros(1, device="cuda"); time.sleep(20)'],
                             env=environment(gpus[0]), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    seen = False
    for _ in range(40):
        time.sleep(3)
        r = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader', '-i',
                            str(gpus[0])], stdout=subprocess.PIPE, universal_newlines=True, timeout=120)
        if 'mps-server' in r.stdout or (mps_control('get_server_list') or '').strip():
            seen = True
            break
        if probe.poll() is not None:
            break
    err = ''
    if probe.poll() is None:
        probe.kill()
    else:
        err = (probe.stderr.read() or b'').decode(errors='replace')[-400:]
    if not seen:
        MPS.clear()
        die(f'--mps: a test process on card {gpus[0]} did not go through the MPS server {err}; '
            f'nothing was started (logs: {mps_dir()}/log). Run without --mps, or send me these lines')
    print(f'  MPS is serving card {gpus[0]}; the jobs of a card now run at the same time')


def stop_mps():
    """Ends the MPS daemon of this round, if one runs (its clients must be gone)."""
    if os.name != 'nt' and mps_control('quit') is not None:
        print('MPS control daemon ended')


def tools(py, *args, log=None, gpu=None, cache_workers=0, **kw):
    cmd = [py, '-B', str(HERE / 'tools.py'), *map(str, args)]
    if log is None:
        return subprocess.run(cmd, cwd=str(METHOD), env=environment(gpu), stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, universal_newlines=True, **kw)
    with open(log, 'w') as f:
        return subprocess.run(cmd, cwd=str(METHOD), env=environment(None, cache_workers), stdin=subprocess.DEVNULL,
                              stdout=f, stderr=subprocess.STDOUT, **kw)


def launch(py, cfg, log, gpu):
    log.parent.mkdir(parents=True, exist_ok=True)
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


def free_gib(gpu):
    """Free memory of a card (nvidia-smi, node numbering), or None when it cannot be read (the gate then passes)."""
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits', '-i', str(gpu)],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True, timeout=60)
        return float(r.stdout.strip().splitlines()[0]) / 1024
    except Exception:   # noqa: BLE001
        return None


# ---- state ------------------------------------------------------------------------------------------
def set_status(name, **kw):
    p = RUN / 'status' / f'{name}.json'
    with LOCK:
        d = json.loads(p.read_text()) if p.exists() else {}
        d.update(kw, t=int(time.time()))
        tmp = p.with_suffix('.tmp')
        tmp.write_text(json.dumps(d))
        os.replace(tmp, p)


def status(name):
    try:
        return json.loads((RUN / 'status' / f'{name}.json').read_text())
    except (OSError, ValueError):
        return {}


def trained(job):
    ckpt = checkpoint(job)
    return ckpt.exists() and not Path(f'{ckpt}.resume').exists() and (RUN / 'status' / f'{key(job)}.trained').exists()


def scored_set(job, s):
    r = results_file(job, s)
    return trained(job) and r.exists() and r.stat().st_mtime >= checkpoint(job).stat().st_mtime


def scored(job):
    return all(scored_set(job, s) for s in SETS)


def table_a(job, s):
    """Per-analysis relative L2 of table A (decoded mean and scale; mean over the table's channels) on set s."""
    try:
        r = json.loads(results_file(job, s).read_text())['results'][ms.SETS[s][0]]
        return r['A']['relative']['(table)']
    except (OSError, ValueError, KeyError):
        return None


def median_pct(xs):
    xs = sorted(x for x in xs if x == x)
    if not xs:
        return float('nan')
    n = len(xs)
    return 100 * (xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2]))


def runner_pid(pidfile=None, tag=b'b300_hp'):
    if os.name == 'nt':
        return None
    try:
        pid = int(Path(pidfile or RUN / 'run.pid').read_text())
        os.kill(pid, 0)
        with open(f'/proc/{pid}/cmdline', 'rb') as f:
            return pid if tag in f.read() else None
    except (OSError, ValueError):
        return None


# ---- C: the best encoder of A -----------------------------------------------------------------------
def best_a():
    """(arm, score) of the scored A job with the lowest geometric mean of its four medians, or None."""
    best = None
    for arm in ms.A_ARMS:
        job = ALL[f'A/{arm}']
        if not scored(job):
            continue
        meds = [median_pct(table_a(job, s) or []) for s in SETS]
        if any(not (m > 0) for m in meds):
            continue
        g = math.exp(sum(math.log(m) for m in meds) / len(meds))
        if best is None or g < best[1]:
            best = (arm, g)
    return best


def c_choice():
    try:
        return json.loads((RUN / 'C_encoder.json').read_text())['arm']
    except (OSError, ValueError, KeyError):
        return None


def choose_c():
    """Writes the C configs on the best A encoder (once: a choice made stays). -> arm or None (no A scored)."""
    arm = c_choice()
    if arm:
        return arm
    b = best_a()
    if b is None:
        return None
    ms.c_configs(b[0], RUN / 'C')
    (RUN / 'C_encoder.json').write_text(json.dumps({'arm': b[0], 'geomean_pct': b[1], 't': int(time.time())}))
    say(f'C: best encoder of A = A/{b[0]} (geometric mean of the four medians {b[1]:.3g} %); C configs written')
    return b[0]


# ---- work -------------------------------------------------------------------------------------------
def step(py, job, gpu, kind, s=None):
    """kind 'train' or 'score' (set s); two attempts (a cut-off training resumes). -> True on success."""
    name = key(job)
    cfg = train_cfg(job) if kind == 'train' else score_cfg(job, s)
    log = RUN / 'logs' / f"{name}.{'train' if kind == 'train' else 'score_' + s}.log"
    for attempt in (1, 2):
        t0 = time.time()
        set_status(name, state=kind, set=s or '', gpu=gpu, err='')
        rc = launch(py, cfg, log, gpu)
        if kind == 'train':
            ckpt = checkpoint(job)
            ok = rc == 0 and ckpt.exists() and not Path(f'{ckpt}.resume').exists()
            if ok:
                (RUN / 'status' / f'{name}.trained').write_text(str(int(time.time() - t0)))
        else:
            r = results_file(job, s)
            ok = rc == 0 and r.exists() and r.stat().st_mtime >= t0 - 2
        if ok:
            return True
        err = first_error(log)
        say(f"{job['job']} {kind} {s or ''} failed on card {gpu} (rc {rc}, attempt {attempt}): {err}")
        set_status(name, state='fail', stage='T' if kind == 'train' else f'S{s}', err=err)
        if attempt == 1 and not (RUN / 'stop').exists():
            time.sleep(120)                    # e.g. out of memory beside other jobs: try once more
        else:
            break
    return False


def prepare_cache(py, node, workers):
    """Both splits of deformed_abc_v2 at once. Node B uses the data cache of b300_dabc2 (a link, nothing written)."""
    cache = OUT / 'cache'
    if node == 'B' and not cache.exists() and DABC2_CACHE.is_dir():
        cache.symlink_to(DABC2_CACHE, target_is_directory=True)
        say(f'data cache: {cache} -> {DABC2_CACHE} (the cache of b300_dabc2)')
    cfg = train_cfg(jobs_of(node)[0])
    set_status('_cache', state='building', err='')
    say(f'data cache: building with {workers} processes per split (seconds if it exists already)')
    rc, logs = {}, {s: RUN / 'logs' / f'cache_{s}.log' for s in ('infer', 'train')}

    def build(split):
        rc[split] = tools(py, 'prep', cfg, split, log=logs[split], cache_workers=workers).returncode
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


def run_queue(py, jobs, gpus, slots, gate):
    stop = RUN / 'stop'
    pending, running, failed = list(jobs), set(), set()
    names = {j['job'] for j in jobs}
    last_start = {g: 0.0 for g in gpus}

    def a_busy():
        return any(j['job'].startswith('A/') for j in pending) or any(n.startswith('A/') for n in running)

    def ready(j):
        if j['after'] == 'A/base':             # node B: the stage-2 jobs wait for their encoder
            enc = ALL['A/base']
            if trained(enc):
                return True
            if 'A/base' in failed or ('A/base' not in names and not any(n == 'A/base' for n in running)):
                pending.remove(j)
                failed.add(j['job'])
                set_status(key(j), state='fail', stage='W', err='A/base not trained')
            return False
        if j['after'] is None:
            return True
        if c_choice():
            return True
        if a_busy():
            return False
        if choose_c() is None:                 # no A job scored: C cannot start
            pending.remove(j)
            failed.add(j['job'])
            set_status(key(j), state='fail', stage='W', err='no A job scored')
        return False

    def take(gpu):
        """-> a job, 'wait', or None (nothing left)."""
        with LOCK:
            if not pending:
                return None
            if time.time() - last_start[gpu] < RAMP_S:
                return 'wait'
            free = free_gib(gpu)
            if free is not None and free < gate:
                return 'wait'
            for j in list(pending):
                if ready(j):
                    pending.remove(j)
                    running.add(j['job'])
                    last_start[gpu] = time.time()
                    return j
            return 'wait' if pending else None

    def work(j, gpu):
        say(f"{j['job']} starts on card {gpu}")
        if not (trained(j) or step(py, j, gpu, 'train')):
            return False
        ok = True
        for s in SETS:
            ok = (scored_set(j, s) or step(py, j, gpu, 'score', s)) and ok
        return ok

    def slot(gpu, first):
        time.sleep(first)
        while not stop.exists():
            j = take(gpu)
            if j is None:
                return
            if j == 'wait':
                time.sleep(30)
                continue
            try:
                ok = work(j, gpu)
                if ok:
                    set_status(key(j), state='done', err='')
                    say(f"{j['job']} done")
            except Exception as e:   # noqa: BLE001 - one job must not end the card's queue
                ok = False
                say(f"{j['job']} failed: {type(e).__name__}: {e}")
                set_status(key(j), state='fail', stage='R', err=f'{type(e).__name__}: {e}')
            with LOCK:
                running.discard(j['job'])
                if not ok:
                    failed.add(j['job'])

    for j in jobs:
        if not scored(j):
            set_status(key(j), state='queued', err='')
    ts = [threading.Thread(target=slot, args=(g, 5.0 * i + 1.0 * k)) for k in range(slots) for i, g in enumerate(gpus)]
    [t.start() for t in ts]
    [t.join() for t in ts]


# ---- checks -----------------------------------------------------------------------------------------
def delete_cache(node):
    """After the last job of the node: the data cache goes (user 12-30: delete the cache when training is done).
    Node B's cache is a link to the cache of b300_dabc2: the link goes, that cache stays (it is another round's)."""
    cache = OUT / 'cache'
    if cache.is_symlink():
        target = cache.resolve()
        cache.unlink()
        say(f'data cache: link removed; the cache of b300_dabc2 stays at {target} (delete it there when that round '
            'needs it no more)')
        return
    if cache.is_dir():
        size = cache_bytes()
        shutil.rmtree(cache, ignore_errors=True)
        say(f'data cache: deleted ({size / 1e9:.0f} GB freed)' + (' - some files could not be deleted'
                                                                  if cache.exists() else ''))


def cache_bytes():
    d = OUT / 'cache'
    return sum(f.stat().st_size for f in d.glob('*') if f.is_file()) if d.exists() else 0


def checks(py, node, jobs):
    print(f'node {node}, interpreter {py}')
    print('1. code')
    if not (METHOD / 'general_modules' / 'epoch_order.py').exists():
        die('methods/UCAE is older than this round (no general_modules/epoch_order.py): git pull first')
    if node == 'B':
        pid = runner_pid(DABC2_RUNNER, b'b300_dabc2')
        if pid:
            die(f'the b300_dabc2 round still runs here (process {pid}): start B after it, and git pull only then')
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
    reuse = node == 'B' and ((OUT / 'cache').exists() or DABC2_CACHE.is_dir())
    have = cache_bytes() / 1e9
    free = shutil.disk_usage(OUT).free / 1e9
    want = 50.0 if reuse else max(0.0, DISK_GB - have)
    print(f'3. free disk {free:.0f} GB under {OUT} (' + (f'data cache of b300_dabc2 reused: {DABC2_CACHE}' if reuse
          else f'data cache there now {have:.0f} GB, up to {DISK_GB} GB in all') + ')')
    if free < want and not ARGS.force:
        die('too little free disk (link output/ucae/b300_hp/cache to a larger disk first, or --force)')
    print('4. cards (the first CUDA start on a node can take minutes)')
    r = tools(py, 'count', timeout=900)
    n = next((int(x) for x in r.stdout.strip().splitlines() if x.strip().isdigit()), 0)
    if r.returncode or n == 0:
        die(f'no usable GPU: {r.stdout[-600:]}')
    gpus = pick_cards(n)
    try:
        r = tools(py, 'probe', *gpus, gpu=','.join(map(str, gpus)), timeout=900)
    except subprocess.TimeoutExpired:
        die('CUDA did not answer within 15 min')
    lines = r.stdout.strip().splitlines()
    seen = next((int(x) for x in lines if x.strip().isdigit()), 0)
    print('  ' + '\n  '.join(x for x in lines if x.startswith('card ')))
    if r.returncode or seen != len(gpus):
        die(f'{seen} of the cards {gpus} answer: {r.stdout[-600:]}')
    print("5. UCAE config validator on every config of this node's jobs (C: written after A, checked then)")
    cfgs = [c for j in jobs if not j['job'].startswith('C/') for c in [train_cfg(j)] + [score_cfg(j, s) for s in SETS]]
    r = tools(py, 'validate', *cfgs)
    fails = [x.strip() for x in r.stdout.splitlines() if x.strip().startswith('FAILED')]
    print(f"  {sum(x.strip().startswith('ok') for x in r.stdout.splitlines())} ok" + ''.join(f'\n  {x}' for x in fails))
    if r.returncode:
        die('a config fails the UCAE validator (above)')
    first = next(j for j in jobs if not j['job'].startswith('C/'))
    print(f"6. launcher --check of {first['job']} (the others are checked by the launcher when it starts them)")
    r = subprocess.run([sys.executable, '-B', 'AI_CAE4ALL_main.py', '--python', py, '--config', str(train_cfg(first)),
                        '--check'], cwd=str(REPO), env=environment(gpus[0]), stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, universal_newlines=True)
    (RUN / 'logs' / f'{key(first)}.check.log').write_text(r.stdout)
    print(f"  {'ok' if r.returncode == 0 else 'FAILED'}  {first['job']}")
    if r.returncode:
        print(r.stdout[-2500:])
        die(f"{first['job']} fails the launcher check (above)")
    return gpus


def pick_cards(n):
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
    """Ends everything of this round on this node: the runner's process tree and any process of the round left over
    from an earlier runner (a python whose command line names b300_hp and one of the round's programs); then removes
    the data-cache locks such a kill leaves."""
    if os.name == 'nt':
        die('--kill works on Linux only')
    kids, me = {}, {os.getpid(), os.getppid()}
    for line in subprocess.check_output(['ps', '-eo', 'pid=,ppid='], universal_newlines=True).splitlines():
        a, b = map(int, line.split())
        kids.setdefault(b, []).append(a)
    roots = [runner_pid()] if runner_pid() else []
    programs = (b'UCAE_main.py', b'AI_CAE4ALL_main.py', b'b300_hp/run.py', b'b300_hp/tools.py')
    for d in Path('/proc').iterdir():
        if not d.name.isdigit() or int(d.name) in me:
            continue
        try:
            cmd = (d / 'cmdline').read_bytes()
        except OSError:
            continue
        if b'python' in cmd and b'b300_hp' in cmd and any(p in cmd for p in programs):
            roots.append(int(d.name))
    if not roots:
        print('nothing of b300_hp is running on this node')
        stop_mps()
        return
    tree, todo = [], list(dict.fromkeys(roots))
    while todo:
        p = todo.pop()
        if p in tree or p in me:
            continue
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
    cache = OUT / 'cache'
    for f in cache.glob('*') if cache.exists() and not cache.is_symlink() else []:
        if f.name.endswith('.lock'):
            f.unlink()
            n += 1
    stop_mps()
    print(f'{len(tree)} processes ended, {n} cache lock(s) removed; the same run command goes on from the last '
          'resume states (a half-written cache file is written again from the start)')


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('node', nargs='?', choices=('A', 'B'))
    ap.add_argument('--gpus')
    ap.add_argument('--slots', type=int, default=3)
    ap.add_argument('--gate', type=float, default=60.0)
    ap.add_argument('--jobs')
    ap.add_argument('--cache-workers', type=int, default=max(1, min(32, (os.cpu_count() or 2) // 2)))
    ap.add_argument('--keep-cache', action='store_true', help='keep the data cache when every job is done')
    ap.add_argument('--mps', action='store_true', help='NVIDIA MPS: the jobs of one card run at the same time '
                    '(without it they take turns). Start it on a node without running jobs of this round')
    for f in ('check', 'stop', 'kill', 'foreground', 'force'):
        ap.add_argument(f'--{f}', action='store_true')
    ap.add_argument('--queue', help=argparse.SUPPRESS)   # internal: the detached second start
    ARGS = ap.parse_args()
    if ARGS.kill:
        return kill()
    node = ARGS.node
    if node is None:
        die('give the role of this node: run.py A | run.py B (or run_135.sh / run_136.sh)')
    known = {j['job'] for j in jobs_of(node)}
    if ARGS.jobs and set(ARGS.jobs.split(',')) - known:
        die(f"not jobs of node {node}: {sorted(set(ARGS.jobs.split(',')) - known)}; known: {', '.join(sorted(known))}")
    jobs = [j for j in jobs_of(node) if not ARGS.jobs or j['job'] in ARGS.jobs.split(',')]
    if ARGS.stop:
        (RUN / 'stop').touch()
        print('no new job starts; the running ones finish. The run command removes this mark.')
        return None
    if not ARGS.queue:
        if runner_pid() and not ARGS.check:
            die(f'the runner is already running (process {runner_pid()}); see brief.py')
        py = interpreter()
        gpus = checks(py, node, jobs)
        if ARGS.mps:
            print('7. MPS')
            start_mps(py, gpus)
        if ARGS.check:
            print('\nall checks passed; nothing was started')
            return None
        if (RUN / 'stop').exists():
            (RUN / 'stop').unlink()
        (RUN / 'node').write_text(node)
        if not ARGS.foreground:
            cmd = [sys.executable, '-B', str(HERE / 'run.py'), node, '--slots', str(ARGS.slots), '--gate',
                   str(ARGS.gate), '--cache-workers', str(ARGS.cache_workers), '--gpus', ','.join(map(str, gpus)),
                   '--queue', py] + (['--jobs', ARGS.jobs] if ARGS.jobs else []) + (['--keep-cache'] if ARGS.keep_cache else []) + (['--mps'] if ARGS.mps else [])
            with open(RUN / 'run.log', 'a') as f:
                p = subprocess.Popen(cmd, cwd=str(REPO), stdin=subprocess.DEVNULL, stdout=f, stderr=f,
                                     start_new_session=True)
            (RUN / 'run.pid').write_text(str(p.pid))
            print(f'\nrunning in the background: node {node}, {len(jobs)} jobs, up to {ARGS.slots} per card on cards '
                  f'{gpus}. You can log out.\n  log       tail -f {RUN}/run.log'
                  '\n  numbers   python3 configs/UCAE/b300_hp/brief.py')
            return None
    else:
        py, gpus = ARGS.queue, [int(g) for g in ARGS.gpus.split(',')]
        if ARGS.mps:                          # the daemon was started and proven by the first start
            MPS.update(card_uuids())
    (RUN / 'run.pid').write_text(str(os.getpid()))
    (RUN / 'node').write_text(node)
    t0 = RUN / 'status' / 't0'
    if not t0.exists():
        t0.write_text(str(int(time.time())))
    say(f'node {node}: {len(jobs)} jobs, up to {ARGS.slots} per card on cards {gpus} (gate {ARGS.gate:.0f} GiB free), '
        f'interpreter {py}')
    if prepare_cache(py, node, ARGS.cache_workers):
        run_queue(py, jobs, gpus, ARGS.slots, ARGS.gate)
        say('queue empty')
        if ARGS.keep_cache:
            say('data cache kept (--keep-cache)')
        elif all(scored(j) for j in jobs_of(node)):            # every job of the node, not only --jobs
            delete_cache(node)
        else:
            say('data cache kept: not every job of the node is done (a re-run would need it)')
    (RUN / 'run.pid').unlink()
    if ARGS.mps:
        stop_mps()
    subprocess.run([sys.executable, '-B', str(HERE / 'brief.py')], cwd=str(REPO))
    return None


if __name__ == '__main__':
    main()
