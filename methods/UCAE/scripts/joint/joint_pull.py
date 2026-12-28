"""Copies finished files from the server to the PC over many connections (one connection gets only 0.08 MB/s on the full line, 24 get 1.5).

  python -X utf8 joint_pull.py <remote dir> <local dir> --match REGEX [--workers 24]

Files that are here already are skipped. A file is written as <local dir>/../pull_part/<process id>/<name> and moved to its place only when its size is
the server's size, so a cut connection leaves nothing half-finished. Prints how many were copied; exit 1 if one is still missing.
"""
import argparse, os, re, subprocess, time
from concurrent.futures import ThreadPoolExecutor

SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=30", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=10", "root@100.91.92.59"]
q = argparse.ArgumentParser(); q.add_argument("remote"); q.add_argument("local"); q.add_argument("--match", required=True); q.add_argument("--workers", type=int, default=24)
a = q.parse_args(); part = os.path.join(os.path.dirname(os.path.abspath(a.local)), "pull_part", str(os.getpid())); os.makedirs(part, exist_ok=True)   # own folder: two runs may overlap
r = subprocess.run(SSH + [f"cd {a.remote} && stat -c '%s %n' *.h5"], capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
there = {n: int(s) for s, n in (x.split() for x in r.stdout.splitlines() if x.strip()) if re.fullmatch(a.match, n)}
have = lambda n: os.path.exists(os.path.join(a.local, n)) and os.path.getsize(os.path.join(a.local, n)) > 0
want = sorted(n for n in there if there[n] > 0 and not have(n)); t0 = time.time()


def one(n):
    p = os.path.join(part, n)
    if have(n): return there[n]                       # another run brought it meanwhile
    for _ in range(3):
        try:
            with open(p, "wb") as f: subprocess.run(SSH + [f"cat {a.remote}/{n}"], stdout=f, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, timeout=1500)
        except subprocess.TimeoutExpired: continue
        if os.path.getsize(p) == there[n]: os.replace(p, os.path.join(a.local, n)); return there[n]
        time.sleep(5)
    print("not copied:", n, flush=True); return 0


with ThreadPoolExecutor(a.workers) as ex: got = list(ex.map(one, want))
if want: print(f"copied {sum(g > 0 for g in got)} of {len(want)}, {sum(got) / 1e6 / (time.time() - t0):.2f} MB/s {time.strftime('%T')}", flush=True)
if not os.listdir(part): os.rmdir(part)
raise SystemExit(r.returncode != 0 or any(g == 0 for g in got))
