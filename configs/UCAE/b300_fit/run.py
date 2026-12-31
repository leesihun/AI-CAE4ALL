#!/usr/bin/env python3
"""Queue runner of the b300_fit round (standard library only; Python 3.8+ on Linux). README.md says what runs where.

    bash configs/UCAE/b300_fit/run_135.sh   node 135
    bash configs/UCAE/b300_fit/run_136.sh   node 136
    bash configs/UCAE/b300_fit/run_137.sh   node 137
    bash configs/UCAE/b300_fit/kill_all.sh  ends everything of this round on this node

Jobs per node: make_sweep.jobs_of (135: base, ref, stage 2 on base; 136: ep, size, stage 2 on d256; 137: all,
all_d256, bat, stage 2 on all), shortest first. The nodes share no storage, so each writes its own data cache first.
run.py 135 | 136 | 137 does the same as the three scripts.

Options:
    --check          only the checks, start nothing
    --gpus 0,2,3     cards to use (default: NODE_GPUS of the node - 135 all 8, 136 and 137 cards 0-3 - minus
                     BROKEN_GPUS)
    --slots N        jobs per card at most (default 2); a job starts on a card only while it has --gate GiB free
    --gate G         free GiB a card needs before one more job starts on it (default 60), and at most one start per
                     card every 3 minutes (a job takes its memory in its first minutes)
    --jobs a,b       only these jobs (base, e400, tr_b8, ...; a stage-2 job waits for its encoder)
    --mps            with NVIDIA MPS (the jobs of one card run at the same time). OFF by default (user 12-31: a job
                     hung for an hour at its first CUDA call under MPS on B300); without it the jobs of one card take
                     turns. --no-mps is still accepted (it is the default)
    --cache-workers  processes that write the data cache per split (default: 3/8 of the CPU cores, at most 48)
    --keep-cache     keep the data cache when every job is done (default: deleted then)
    --stop           start nothing new; the running jobs finish
    --kill           end this runner and everything it started
    --foreground     stay in the terminal

A job = training, then its scoring on the test sets (make_sweep.SETS; stage 1: mode inference, stage 2: mode
predict) on the same card. Running the
same command again is always right: finished trainings and scorings are skipped, a cut-off training goes on from its
last resume state (at most ~15 min lost), failed ones are tried again. Everything goes to output/ucae/b300_fit/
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
sys.path.insert(0, str(HERE))
import make_sweep as ms  # noqa: E402


def method_path(rel):
    return Path(os.path.normpath(METHOD / rel))


CONF = ms.HERE
OUT = method_path(ms.OUT)
RUN = OUT / '_runner'
DATA = method_path(ms.DATA)
# data files of the round (the training files of a node and the test file of every set of make_sweep.SETS) with their
# size in bytes; a file without a size here is only checked for being there. Sizes: the files as finished on the local
# PC 2026-12-30 (F:\CAE_datasets\foundation_model\structural\static; Deformed-ABC v2 merged 14:42 / 14:47).
SIZES = {'deformed_abc_v2.h5': 148656633311, 'deformed_abc_v2_infer.h5': 15630777153,
         'static.h5': 10723032964, 'static_infer.h5': 1312794925,
         'openhw_v2.h5': 2801015091, 'openhw_v2_infer.h5': 204304563,
         'own158_v2.h5': 33619871996, 'own158_v2_infer.h5': 3661845443,
         'cadfs_v2.h5': 42129299664, 'cadfs_v2_infer.h5': 4741275601,
         'thingi10k_v2.h5': 22308739148, 'thingi10k_v2_infer.h5': 2475887999,
         'deepjeb_3d.h5': 86117537486, 'deepjeb_3d_infer.h5': 22229730758,   # DeepJEB 3D: finished 12-30 21:13
         'bendfm_v2_infer.h5': 12469328703}    # BenDFM: finished 12-31 07:54; test set only (user: not trained on)
OPTIONAL_FILES = {f'{stem}_infer.h5': None for stem, _, needed in ms.SETS.values() if not needed}
if not ms.SMOKE:
    OPTIONAL_FILES = {k: SIZES.get(k) for k in OPTIONAL_FILES}
DISK_GB = 1 if ms.SMOKE else 300  # compressed data caches (~40 % of the plain files), with room
RAMP_S = 5 if ms.SMOKE else 180   # at most one start per card in this time
BROKEN_GPUS = ()       # cards never used unless --gpus names them, node numbering (PCI order)
# the cards this round may use per node (user 12-31: on 136 and 137 only cards 0-3; cards 4-7 are not ours)
NODE_GPUS = {'135': tuple(range(8)), '136': (0, 1, 2, 3), '137': (0, 1, 2, 3)}
NODE_CARDS = 8
LOCK = threading.RLock()   # re-entrant: take() holds it while a status may be written
SETS = tuple(ms.SETS)
TAG = b'b300_fit'
OLD_TAG = b'b300_hp'        # the round this one replaces: kill_all.sh ends its leftovers too
# data caches of earlier rounds on these nodes: named by the disk check when room is short (never deleted here)
OLD_CACHES = ('../../output/ucae/b300_hp/cache', '../../output/ucae/b300_dabc2/cache')


def train_stems(node):
    return ms.TRAIN_ALL if node == ms.ALL_NODE else (ms.TRAIN,)


def files_of(node):
    """{file: size or None} a node needs before anything starts: Deformed-ABC v2 (every node). The other training
    files of node 137 (group `all`) may come later (user 12-31): see later_train_files. The _infer files may come
    later too (user 12-31: start with the training files): see test_files."""
    return {f'{ms.TRAIN}.h5': None if ms.SMOKE else SIZES.get(f'{ms.TRAIN}.h5')}


def later_train_files(node):
    """{file: size or None}: training files the node's jobs need that may arrive after the start (node 137: the six
    files of `all` besides Deformed-ABC v2). Until one is there (whole), the jobs that train on it wait; the others
    run."""
    return {f'{t}.h5': None if ms.SMOKE else SIZES.get(f'{t}.h5') for t in train_stems(node) if t != ms.TRAIN}


def train_files_of(job):
    """The training files of a job: <name>.h5 of every name in its config's `datasets`."""
    try:
        names = config_values(train_cfg(job)).get('datasets', '')
    except OSError:
        return []
    return [f'{n.strip()}.h5' for n in names.split(',') if n.strip()]


def missing_train(job):
    """The training files of a job that are not there (whole) yet: the job waits for them."""
    return [n for n in train_files_of(job) if not file_ready(n)]


def test_files():
    """{file: size or None}: the test file of every needed set. Missing at the start = training goes ahead without
    validation on that dataset and the job's scoring waits until the file is there (copied whole, see file_ready)."""
    return {f'{stem}_infer.h5': None if ms.SMOKE else SIZES.get(f'{stem}_infer.h5')
            for stem, _, needed in ms.SETS.values() if needed}


def file_ready(name):
    """A data file is there and whole: its size is the one in SIZES, or (no size known) it has not changed for 10 min.
    A file still being copied under its own name is not ready (rsync writes to a hidden name and renames at the end)."""
    p = DATA / name
    try:
        st = p.stat()
    except OSError:
        return False
    size = None if ms.SMOKE else SIZES.get(name)
    return st.st_size == size if size is not None else time.time() - st.st_mtime > 600


def val_sig(node):
    """The training files of the node and their validation files (<training file>_infer.h5) that are ready: the data
    cache covers the ready training files, and its kept-analyses lists depend on the validation files, so the cache is
    built again (for what is new) when one arrives."""
    return tuple(n for t in train_stems(node) for n in (f'{t}.h5', f'{t}_infer.h5') if file_ready(n))


CACHE_SIG = {}      # {'sig': val_sig at the last data-cache build}


def missing_tests():
    """The needed test files that are not there (whole) yet."""
    return [n for n in test_files() if not file_ready(n)]


def missing_later_train(node):
    """The training files of the node that may come later and are not there (whole) yet."""
    return [n for n in later_train_files(node) if not file_ready(n)]


def missing_warning(node=None):
    """'' or WARNING lines naming the missing test files and training files (run.py, brief.py)."""
    m = missing_tests()
    t = missing_later_train(node) if node else []
    return ((f'\nWARNING: {len(m)} test file(s) missing ({", ".join(m)}): no validation on those datasets, no scoring '
             'on them until copied') if m else '') + \
        ((f'\nWARNING: {len(t)} training file(s) missing ({", ".join(t)}): the jobs that train on them wait until '
          'they are copied; the others run') if t else '')


def jobs_of(node):
    """[{job, node, kind, dir, after}] in start order (make_sweep.jobs_of): kind s1 / s2; a stage-2 job waits for
    the stage-1 job `after` (its frozen encoder: `base` on node 135, `d256` on node 136, `all` on node 137)."""
    return [dict(job=j, node=node, kind=kind, dir=CONF / 'jobs' / j, after=after)
            for j, kind, after in ms.jobs_of(node)]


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
    """Output folder of a job (absolute)."""
    return method_path(f"{ms.OUT}/{job['job']}")


def checkpoint(job):
    return run_dir(job) / 'model.pth'


def results_file(job, s):
    return run_dir(job) / f"{'infer' if job['kind'] == 's1' else 'predict'}_{s}" / 'results.json'


def key(job):
    return job['job']


def set_file(s):
    """The test file of set s on this node."""
    return DATA / f'{ms.SETS[s][0]}_infer.h5'


def set_ready(s):
    return file_ready(set_file(s).name)


def wanted_sets():
    """The sets to score on this node: the needed ones (scored once their file is there), and the others when their
    file is there."""
    return [s for s in SETS if ms.SETS[s][2] or set_ready(s)]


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
    if MPS:                                     # the jobs of a card run at the same time through one server
        e.update(mps_env())
        if gpu is not None:                     # cards by UUID: the server may number them differently
            e['CUDA_VISIBLE_DEVICES'] = ','.join(MPS.get(int(g), g) for g in str(gpu).split(','))
    if cache_workers:
        e['UCAE_CACHE_WORKERS'] = str(cache_workers)
    return e


# ---- MPS ----------------------------------------------------------------------------------------------
# Without MPS the processes on one card take turns (one at a time), so three small jobs do not fill a large card:
# the card shows ~100 % "in use" while two thirds of it idle. With NVIDIA MPS they run at the same time; no computed
# value changes. Limits: all jobs must be the same Linux user (they are); a fatal GPU error in one job can end the
# other jobs of the node (they are tried again and resume; the daemon is started again when it is gone); processes
# started before the daemon stay outside MPS.
MPS = {}                                        # {card number: UUID}; empty = MPS not used
CARDS = []                                      # the cards of this round on the node (the MPS daemon sees only them)


def mps_dir():
    return Path(f'/tmp/ucae_fit_mps_{os.getuid()}')         # short: a socket path is limited to ~100 characters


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


def stop_old_mps():
    """Ends the MPS daemon of round b300_hp, if one was started there (`run.py --mps`)."""
    d = Path(f'/tmp/ucae_hp_mps_{os.getuid()}')
    if os.name == 'nt' or not (d / 'pipe' / 'control').exists():
        return
    try:
        subprocess.run(['nvidia-cuda-mps-control'], input='quit\n', universal_newlines=True, timeout=60,
                       env=dict(os.environ, CUDA_MPS_PIPE_DIRECTORY=str(d / 'pipe'),
                                CUDA_MPS_LOG_DIRECTORY=str(d / 'log')),
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print('MPS control daemon of b300_hp ended')
    except (OSError, subprocess.TimeoutExpired):
        pass


def card_uuids():
    r = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], stdout=subprocess.PIPE,
                       universal_newlines=True, timeout=120)
    return {int(a): b.strip() for a, b in (x.split(',') for x in r.stdout.strip().splitlines())}


def mps_daemon():
    """Starts the MPS control daemon of this user unless it answers already -> '' or why it did not start."""
    for sub in ('pipe', 'log'):
        (mps_dir() / sub).mkdir(parents=True, exist_ok=True)
    if mps_control('get_server_list') is not None:
        return ''
    e = dict(os.environ, **mps_env(), CUDA_DEVICE_ORDER='PCI_BUS_ID')
    e.pop('CUDA_VISIBLE_DEVICES', None)                  # every card, unless the round's cards are known:
    if CARDS:                                            # then only those (136/137: cards 4-7 are not ours)
        uuids = card_uuids()
        e['CUDA_VISIBLE_DEVICES'] = ','.join(uuids.get(g, str(g)) for g in CARDS)
    try:
        r = subprocess.run(['nvidia-cuda-mps-control', '-d'], env=e, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, universal_newlines=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as err:
        return f'nvidia-cuda-mps-control cannot be started ({err})'
    if r.returncode or mps_control('get_server_list') is None:
        return f'the MPS control daemon did not start: {r.stdout[-300:].strip()}'
    return ''


def start_mps(py, gpus):
    """Starts the MPS daemon and proves that a process on the first card really runs through it. -> True when the
    jobs will run through MPS; False (with the reason printed, the daemon ended) when the round runs without."""
    if os.name == 'nt':
        print('  MPS: Linux only; the round runs without it')
        return False
    CARDS[:] = gpus
    why = mps_daemon()
    if why:
        print(f'  MPS OFF: {why}. The round runs without MPS (jobs of one card take turns)')
        return False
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
        err = (probe.stderr.read() or b'').decode(errors='replace').strip()[-300:]
    if not seen:
        MPS.clear()
        stop_mps()
        print(f'  MPS OFF: a test process on card {gpus[0]} did not go through the MPS server {err} '
              f'(logs: {mps_dir()}/log). The round runs without MPS (jobs of one card take turns)')
        return False
    print(f'  MPS ON: card {gpus[0]} is served; the jobs of a card run at the same time')
    return True


def stop_mps():
    """Ends the MPS daemon of this round, if one runs; then any MPS server / control process of THIS user still there
    (a hung client keeps `quit` from ending them; user 12-31: MPS stays off). Exact process names, own user only."""
    if os.name == 'nt':
        return
    if mps_control('quit') is not None:
        print('MPS control daemon ended')
    left = []
    for name in ('nvidia-cuda-mps-server', 'nvidia-cuda-mps-control'):
        r = subprocess.run(['pgrep', '-u', str(os.getuid()), '-x', name], stdout=subprocess.PIPE,
                           universal_newlines=True)
        left += [int(x) for x in r.stdout.split()]
    if not left:
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in left:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        time.sleep(5)
        left = [pid for pid in left if Path(f'/proc/{pid}').exists()]
        if not left:
            break
    print('MPS processes of this user ended' + (f' except {left}' if left else ''))


def mps_state():
    try:
        return (RUN / 'mps').read_text().strip()
    except OSError:
        return '-'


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
    return all(scored_set(job, s) for s in wanted_sets())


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


def runner_pid():
    if os.name == 'nt':
        return None
    try:
        pid = int((RUN / 'run.pid').read_text())
        os.kill(pid, 0)
        with open(f'/proc/{pid}/cmdline', 'rb') as f:
            return pid if TAG in f.read() else None
    except (OSError, ValueError):
        return None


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
            if MPS:                            # a GPU fault in one job can take the MPS daemon with it
                with LOCK:
                    if mps_control('get_server_list') is None:
                        why = mps_daemon()
                        say('MPS daemon was gone: ' + (f'not started again ({why})' if why else 'started again'))
        else:
            break
    return False


def prepare_cache(py, node, workers):
    """Both splits of the node's training files at once (the compressed cache, make_sweep: cache_compress): node 137
    from the config of `all` (seven files, Deformed-ABC v2 among them), nodes 135 and 136 from `base`. A validation
    file that is not there yet is skipped; when it arrives, run_queue calls this again before the next start (the
    kept-analyses lists of the training files are checked against it; the training cache itself stays)."""
    CACHE_SIG['sig'] = val_sig(node)
    full = node == ms.ALL_NODE and not missing_later_train(node)     # 137 with every file of `all` there
    cfg = train_cfg(dict(dir=CONF / 'jobs' / ('all' if full else 'base')))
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
    say(f'data cache: ready ({cache_bytes() / 1e9:.0f} GB)')
    return True


def run_queue(py, jobs, gpus, slots, gate, workers):
    stop = RUN / 'stop'
    node = jobs[0]['node']
    pending, running, failed = list(jobs), set(), set()
    refresh = {'busy': False}
    names = {j['job'] for j in jobs}
    by_name = {j['job']: j for j in jobs_of(jobs[0]['node'])}
    last_start = {g: 0.0 for g in gpus}

    def give_up(j, why):
        pending.remove(j)
        failed.add(j['job'])
        set_status(key(j), state='fail', stage='W', err=why)

    def ready(j):
        if not trained(j) and missing_train(j):    # its training files are not copied yet (node 137: group all)
            return False
        if trained(j):                         # done, or back in the queue for its scoring once a missing test file is there
            return scored(j) or any(set_ready(s) and not scored_set(j, s) for s in wanted_sets())
        if j['after'] is None:
            return True
        enc = j['after']                       # a stage-2 job waits for its encoder
        if trained(by_name[enc]):
            return True
        if enc in failed or (enc not in names and enc not in running):
            give_up(j, f'{enc} not trained')
        return False

    def take(gpu):
        """-> a job, 'wait', or None (nothing left)."""
        with LOCK:
            if not pending:
                return None
            if refresh['busy']:
                return 'wait'
            if val_sig(node) != CACHE_SIG.get('sig'):
                refresh['busy'] = True         # a validation file arrived: the data cache first, then new starts
                new = True
            else:
                new = False
        if new:
            say('a data file arrived: data cache built / checked again before the next start (running jobs go on)')
            try:
                prepare_cache(py, node, workers)
            finally:
                refresh['busy'] = False
            return 'wait'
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
        """-> True (trained and scored), False (failed) or 'later' (trained; a test file is not there yet)."""
        say(f"{j['job']} starts on card {gpu}" + (' (scoring)' if trained(j) else ''))
        if not (trained(j) or step(py, j, gpu, 'train')):
            return False
        ok, later = True, False
        for s in wanted_sets():
            if not set_ready(s):
                later = later or not scored_set(j, s)
                continue
            ok = (scored_set(j, s) or step(py, j, gpu, 'score', s)) and ok
        return 'later' if ok and later else ok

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
                if ok == 'later':
                    missing = [s for s in wanted_sets() if not set_ready(s)]
                    set_status(key(j), state='testwait', err='test files not there: ' + ' '.join(missing))
                    say(f"{j['job']} trained; scoring on {', '.join(missing)} waits for their files")
                    with LOCK:
                        running.discard(j['job'])
                        pending.append(j)      # taken again once a missing file is there (ready)
                    continue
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
    # The jobs are in start order (shortest first, the node's stage-2 encoder before all). First round of slots: one
    # job per card, cards in order; every further round starts after the cards' ramp time and walks the cards
    # backwards. A free slot takes the first job that is ready (a stage-2 job once its encoder is trained).
    ts = [threading.Thread(target=slot, args=(g, 5.0 * i + k * (RAMP_S + 20.0)))
          for k in range(slots) for i, g in enumerate(gpus if k == 0 else gpus[::-1])]
    [t.start() for t in ts]
    [t.join() for t in ts]


# ---- checks -----------------------------------------------------------------------------------------
def delete_cache():
    """After the last job of the node: the data cache goes (user 12-30: delete the cache when training is done)."""
    cache = OUT / 'cache'
    if cache.is_symlink():
        target = cache.resolve()
        size = cache_bytes()
        shutil.rmtree(target, ignore_errors=True)
        target.mkdir(parents=True, exist_ok=True)       # the link stays valid for the next run
        say(f'data cache: deleted ({size / 1e9:.0f} GB freed at {target})')
    elif cache.is_dir():
        size = cache_bytes()
        shutil.rmtree(cache, ignore_errors=True)
        say(f'data cache: deleted ({size / 1e9:.0f} GB freed)' + (' - some files could not be deleted'
                                                                  if cache.exists() else ''))


def cache_bytes():
    d = OUT / 'cache'
    return sum(f.stat().st_size for f in d.glob('*') if f.is_file()) if d.exists() else 0


def folder_gb(path):
    try:
        return sum(f.stat().st_size for f in Path(path).glob('*') if f.is_file()) / 1e9
    except OSError:
        return 0.0


def checks(py, node, jobs):
    print(f'node {node}, interpreter {py}')
    print('1. code')
    setup = METHOD / 'training_profiles' / 'setup.py'
    if not setup.exists() or 'class CostLog' not in setup.read_text(errors='replace'):
        die('methods/UCAE is older than this round (no CostLog in training_profiles/setup.py): git pull first')
    other = subprocess.run(['pgrep', '-f', 'b300_hp/run.py|b300_dabc2/run.py'], stdout=subprocess.PIPE,
                           universal_newlines=True).stdout.split() if os.name != 'nt' else []
    if other:
        die(f'an earlier round still runs on this node (process {", ".join(other)}): end it first '
            '(bash configs/UCAE/b300_fit/kill_all.sh ends it too)')
    print(f'2. data files ({ms.TRAIN}.h5 needed now; the other training files and the _infer files may come later)')
    bad = []
    for name, size in files_of(node).items():
        p = DATA / name
        if not p.exists():
            print(f'  MISSING  {p}')
            bad.append(name)
        elif size is not None and p.stat().st_size != size:
            print(f'  WRONG SIZE  {name}: {p.stat().st_size} bytes, should be {size}')
            bad.append(name)
        elif size is None and name == f'{ms.TRAIN}.h5' and p.stat().st_size < 120e9:
            # until SIZES holds the frozen file: the earlier rounds' file of this name (86.5 GB, no node_area) is out
            print(f'  OLD FILE?  {name}: {p.stat().st_size / 1e9:.1f} GB, the merged file with node_area is ~138 GB')
            bad.append(name)
        else:
            print(f'  ok  {p.stat().st_size / 1e9:6.1f} GB  {name}')
    for name, size in later_train_files(node).items():
        p = DATA / name
        if not p.exists():
            print(f'  WARNING  not here: {name} (training file of group all: those jobs wait for it, the others run)')
        elif size is not None and p.stat().st_size != size:
            print(f'  WRONG SIZE  {name}: {p.stat().st_size} bytes, should be {size} (still being copied? use rsync)')
            bad.append(name)
        else:
            print(f'  ok  {p.stat().st_size / 1e9:6.1f} GB  {name}')
    later = []
    for name, size in test_files().items():
        p = DATA / name
        if not p.exists():
            later.append(name)
        elif size is not None and p.stat().st_size != size:
            print(f'  WRONG SIZE  {name}: {p.stat().st_size} bytes, should be {size} (still being copied? use rsync)')
            bad.append(name)
        else:
            print(f'  ok  {p.stat().st_size / 1e9:6.1f} GB  {name}')
    for name in later:
        print(f'  WARNING  not here: {name}')
    if later:
        print(f'  WARNING: {len(later)} test file(s) missing. Training starts without them: no validation on those '
              'datasets in the runs that start before they are there, and no scoring until they are copied (each job '
              'is scored then, without a restart). Copy with rsync (it renames at the end); nothing else to do')
    for name, size in OPTIONAL_FILES.items():
        p = DATA / name
        if not p.exists():
            print(f'  not here  {name}: its test set is left out (copy it later and run the same command again)')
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
    print(f'3. free disk {free:.0f} GB under {OUT} (data cache there now {have:.0f} GB, up to ~{DISK_GB} GB in all)')
    if free < max(0.0, DISK_GB - have) and not ARGS.force:
        for old in OLD_CACHES:
            p = method_path(old)
            if p.exists():
                print(f'  the data cache of an earlier round is still here: {folder_gb(p):.0f} GB in {p} '
                      f'(not needed by this round; rm -rf it when that round is over)')
        die('too little free disk (free some, link output/ucae/b300_fit/cache to a larger disk, or --force)')
    if os.name != 'nt' and Path('/tmp/nvidia-mps/control').exists() and not os.environ.get('CUDA_MPS_PIPE_DIRECTORY'):
        print('  WARNING: a system MPS daemon answers at /tmp/nvidia-mps (not started by this round): CUDA programs of '
              'this user may run through it. Ask the node admin, or end it if it is yours')
    print('4. cards (the first CUDA start on a node can take minutes)')
    r = tools(py, 'count', timeout=900)
    n = next((int(x) for x in r.stdout.strip().splitlines() if x.strip().isdigit()), 0)
    if r.returncode or n == 0:
        die(f'no usable GPU: {r.stdout[-600:]}')
    gpus = pick_cards(n, node)
    try:
        r = tools(py, 'probe', *gpus, gpu=','.join(map(str, gpus)), timeout=900)
    except subprocess.TimeoutExpired:
        die('CUDA did not answer within 15 min')
    lines = r.stdout.strip().splitlines()
    seen = next((int(x) for x in lines if x.strip().isdigit()), 0)
    print('  ' + '\n  '.join(x for x in lines if x.startswith('card ')))
    if r.returncode or seen != len(gpus):
        die(f'{seen} of the cards {gpus} answer: {r.stdout[-600:]}')
    print("5. UCAE config validator on every config of this node's jobs")
    cfgs = [c for j in jobs for c in [train_cfg(j)] + [score_cfg(j, s) for s in SETS]]
    r = tools(py, 'validate', *cfgs)
    fails = [x.strip() for x in r.stdout.splitlines() if x.strip().startswith('FAILED')]
    print(f"  {sum(x.strip().startswith('ok') for x in r.stdout.splitlines())} ok" + ''.join(f'\n  {x}' for x in fails))
    if r.returncode:
        die('a config fails the UCAE validator (above)')
    first = jobs[0]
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


def pick_cards(n, node):
    if ARGS.gpus:
        gpus = [int(g) for g in ARGS.gpus.split(',')]
        if any(g >= n for g in gpus):
            die(f'--gpus {ARGS.gpus}: this node has cards 0-{n - 1}')
        return gpus
    allowed = NODE_GPUS.get(node, tuple(range(n)))
    if n != NODE_CARDS:
        print(f'  the node lists {n} cards, not {NODE_CARDS}: the numbers may have moved; check the cards and pick '
              'them with --gpus if needed')
    gpus = [g for g in allowed if g < n and g not in BROKEN_GPUS]
    if len(gpus) < len(allowed):
        print(f'  not used of {list(allowed)}: {[g for g in allowed if g not in gpus]} (BROKEN_GPUS in run.py or '
              f'not on the node; --gpus picks cards by hand)')
    if not gpus:
        die(f'none of the cards {list(allowed)} of node {node} is usable: pick cards with --gpus')
    print(f'  node {node} uses cards {gpus} (NODE_GPUS in run.py)')
    return gpus


def kill():
    """Ends everything of this round on this node: the runner's process tree and any process of the round left over
    from an earlier runner (a python whose command line names b300_fit and one of the round's programs), and the same
    of round b300_hp, which this one replaces (its folder is gone from git); then removes the data-cache locks such a
    kill leaves and ends the MPS daemons."""
    if os.name == 'nt':
        die('--kill works on Linux only')
    kids, me = {}, {os.getpid(), os.getppid()}
    for line in subprocess.check_output(['ps', '-eo', 'pid=,ppid='], universal_newlines=True).splitlines():
        a, b = map(int, line.split())
        kids.setdefault(b, []).append(a)
    roots = [runner_pid()] if runner_pid() else []
    programs = (b'UCAE_main.py', b'AI_CAE4ALL_main.py', b'b300_fit/run.py', b'b300_fit/tools.py', b'b300_hp/run.py',
                b'b300_hp/tools.py')
    for d in Path('/proc').iterdir():
        if not d.name.isdigit() or int(d.name) in me:
            continue
        try:
            cmd = (d / 'cmdline').read_bytes()
        except OSError:
            continue
        if b'python' in cmd and (TAG in cmd or OLD_TAG in cmd) and any(p in cmd for p in programs):
            roots.append(int(d.name))
    if not roots:
        print('nothing of b300_fit or b300_hp is running on this node')
        stop_mps()
        stop_old_mps()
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
    for f in cache.glob('*') if cache.exists() else []:
        if f.name.endswith('.lock'):
            f.unlink()
            n += 1
    stop_mps()
    stop_old_mps()
    print(f'{len(tree)} processes ended, {n} cache lock(s) removed; the same run command goes on from the last '
          'resume states (a half-written cache file is written again from the start)')


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('node', nargs='?', choices=ms.NODES)
    ap.add_argument('--gpus')
    ap.add_argument('--slots', type=int, default=2)
    ap.add_argument('--gate', type=float, default=60.0)
    ap.add_argument('--jobs')
    ap.add_argument('--cache-workers', type=int, default=max(1, min(48, (os.cpu_count() or 2) * 3 // 8)))
    ap.add_argument('--keep-cache', action='store_true', help='keep the data cache when every job is done')
    ap.add_argument('--mps', action='store_true', help='with NVIDIA MPS (off by default)')
    ap.add_argument('--no-mps', action='store_true', help='without NVIDIA MPS (the default)')
    for f in ('check', 'stop', 'kill', 'foreground', 'force'):
        ap.add_argument(f'--{f}', action='store_true')
    ap.add_argument('--queue', help=argparse.SUPPRESS)   # internal: the detached second start
    ap.add_argument('--mps-on', action='store_true', help=argparse.SUPPRESS)   # internal: MPS was started and proven
    ARGS = ap.parse_args()
    if ARGS.kill:
        return kill()
    node = ARGS.node
    if node is None:
        try:
            node = (RUN / 'node').read_text().strip()
        except OSError:
            die('give the node: run.py 135 | 136 | 137 (or run_135.sh / run_136.sh / run_137.sh)')
    every = jobs_of(node)
    known = {j['job'] for j in every}
    if ARGS.jobs and set(ARGS.jobs.split(',')) - known:
        die(f"not jobs of node {node}: {sorted(set(ARGS.jobs.split(',')) - known)}; known: {', '.join(sorted(known))}")
    jobs = [j for j in every if not ARGS.jobs or j['job'] in ARGS.jobs.split(',')]
    if ARGS.stop:
        (RUN / 'stop').touch()
        print('no new job starts; the running ones finish. The run command removes this mark.')
        return None
    if not ARGS.queue:
        if runner_pid() and not ARGS.check:
            die(f'the runner is already running (process {runner_pid()}); see brief.py')
        py = interpreter()
        gpus = checks(py, node, jobs)
        print('7. MPS')
        if ARGS.no_mps or not ARGS.mps:
            mps_on = False
            print('  not used (the default; --mps turns it on): jobs of one card take turns')
            if not runner_pid():
                stop_mps()                     # a daemon left by an earlier start with MPS
        elif runner_pid():                     # --check beside a running round: its daemon is not touched
            mps_on = mps_state() == 'on'
            print(f'  the running round has MPS {mps_state()}')
        else:
            mps_on = start_mps(py, gpus)
        if ARGS.check:
            if mps_on and not runner_pid():
                stop_mps()
            print('\nall checks passed; nothing was started' + ('' if mps_on or not ARGS.mps else
                                                                 ' (MPS is off: the round would run without it)')
                  + missing_warning(node))
            return None
        if (RUN / 'stop').exists():
            (RUN / 'stop').unlink()
        (RUN / 'node').write_text(node)
        (RUN / 'mps').write_text('on' if mps_on else 'off')
        if not ARGS.foreground:
            cmd = [sys.executable, '-B', str(HERE / 'run.py'), node, '--slots', str(ARGS.slots), '--gate',
                   str(ARGS.gate), '--cache-workers', str(ARGS.cache_workers), '--gpus', ','.join(map(str, gpus)),
                   '--queue', py] + (['--jobs', ARGS.jobs] if ARGS.jobs else []) \
                + (['--keep-cache'] if ARGS.keep_cache else []) \
                + (['--mps-on'] if mps_on else [])
            with open(RUN / 'run.log', 'a') as f:
                p = subprocess.Popen(cmd, cwd=str(REPO), stdin=subprocess.DEVNULL, stdout=f, stderr=f,
                                     start_new_session=True)
            (RUN / 'run.pid').write_text(str(p.pid))
            print(missing_warning(node).strip())
            print(f'\nrunning in the background: node {node}, {len(jobs)} jobs, up to {ARGS.slots} per card on cards '
                  f"{gpus}, MPS {'on' if mps_on else 'off'}. You can log out.\n  log       tail -f {RUN}/run.log"
                  '\n  numbers   python3 configs/UCAE/b300_fit/brief.py'
                  '\n  speed     python3 configs/UCAE/b300_fit/brief.py --jobs')
            return None
    else:
        py, gpus, mps_on = ARGS.queue, [int(g) for g in ARGS.gpus.split(',')], ARGS.mps_on
        CARDS[:] = gpus
        if mps_on:                            # the daemon was started and proven by the first start
            MPS.update(card_uuids())
    (RUN / 'run.pid').write_text(str(os.getpid()))
    t0 = RUN / 'status' / 't0'
    if not t0.exists():
        t0.write_text(str(int(time.time())))
    say(f'node {node}: {len(jobs)} jobs, up to {ARGS.slots} per card on cards {gpus} (gate {ARGS.gate:.0f} GiB free), '
        f"MPS {'on' if MPS else 'off'}, interpreter {py}")
    if missing_tests() or missing_later_train(node):
        say(missing_warning(node).strip())
    if prepare_cache(py, node, ARGS.cache_workers):
        run_queue(py, jobs, gpus, ARGS.slots, ARGS.gate, ARGS.cache_workers)
        say('queue empty')
        if ARGS.keep_cache:
            say('data cache kept (--keep-cache)')
        elif all(scored(j) for j in every):                    # every job of the node, not only --jobs
            delete_cache()
        else:
            say('data cache kept: not every job of the node is done (a re-run would need it)')
    (RUN / 'run.pid').unlink()
    if MPS:
        stop_mps()
    subprocess.run([sys.executable, '-B', str(HERE / 'brief.py')], cwd=str(REPO))
    return None


if __name__ == '__main__':
    main()
