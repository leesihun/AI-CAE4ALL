"""Keep the CPU use of this PC at or below a limit by pausing and resuming OUR OWN data jobs (never other programs).

  python -X utf8 cpu_guard.py [--limit 60] [--log file]

Controlled: python processes whose command line holds one of the script names in OURS. Every 2 s the total CPU use is
read; when the mean of the last 10 s is above the limit, controlled processes are paused, as many as needed to bring
the total down; when there is room for one more, one is resumed. All are resumed when the guard ends.
Not paused, but held to a few processors at idle priority: downloads (they wait for the network, and a pause breaks the
connection) and the short tests of our own agents (python started below the folder --tests).
With --own the limit counts our own programs only (user, 2026-12-23: the CPU may be shared with the others).
"""
import argparse
import atexit
import collections
import time

import psutil

OURS = ("joint_convert.py", "joint_prepare.py", "joint_order.py", "joint_norm.py", "joint_fetch", "joint_missing")


NET = {"fetch", "whole", "index", "surf", "vol"}  # commands that mostly wait for the network
FEW = {"net": 3, "test": 6}                    # logical processors for all downloads / all tests together


def kind(p, tests):
    a = p.cmdline()
    if any(s in x for x in a for s in OURS):
        return "net" if NET & set(a) or any("joint_fetch_cars" in x for x in a) else "job"
    if tests and (any(tests in x.replace("\\", "/") for x in a) or tests in p.cwd().replace("\\", "/")):
        return "test"


SEEN = {}                                      # pid -> Process if it is ours, else None: the command line is read once


def ours(tests=None, n=32):
    now = set(psutil.pids())
    for q in [q for q in SEEN if q not in now]:
        del SEEN[q]
    for q in now - set(SEEN):
        SEEN[q] = None
        try:
            p = psutil.Process(q)
            k = kind(p, tests) if p.name().lower().startswith("python") else None
            if k == "job":
                SEEN[q] = p
            elif k:                                                # downloads and tests: the last processors, idle priority
                p.resume()
                p.nice(psutil.IDLE_PRIORITY_CLASS)
                p.cpu_affinity(list(range(n - FEW["net"], n)) if k == "net" else list(range(n - FEW["net"] - FEW["test"], n - FEW["net"])))
        except psutil.Error:
            pass
    return {q: p for q, p in SEEN.items() if p is not None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=float, default=60.0)
    ap.add_argument("--log", default=None)
    ap.add_argument("--own", action="store_true", help="limit our own use, not the total")
    ap.add_argument("--tests", default=None, help="folder of our own agents' tests")
    a = ap.parse_args()
    n = psutil.cpu_count()
    paused, used, known = {}, {}, {}
    hist = collections.deque(maxlen=5)

    def say(m):
        m = time.strftime("%H:%M:%S ") + m
        print(m, flush=True)
        if a.log:
            with open(a.log, "a", encoding="utf-8") as f:
                f.write(m + "\n")

    def resume(pid):
        p = paused.pop(pid)
        try:
            for _ in range(8):                                     # Windows counts every pause; one resume undoes only one of them
                p.resume()
                if p.status() != psutil.STATUS_STOPPED:
                    break
        except psutil.Error:
            pass

    atexit.register(lambda: [resume(q) for q in list(paused)])
    psutil.Process().nice(psutil.HIGH_PRIORITY_CLASS)              # must react while the PC is busy; uses almost no CPU itself
    t0 = time.time()
    say(f"limit {a.limit:.0f} %, our jobs now: {len(ours(a.tests, n))} (list read in {time.time() - t0:.1f} s)")
    for p in ours(a.tests, n).values():                                     # left paused by a guard that was killed
        p.resume()
    psutil.cpu_percent()
    last = 0.0
    while True:
        time.sleep(2)
        total = psutil.cpu_percent()
        cur = ours(a.tests, n)
        for q in list(paused):
            if q not in cur:
                paused.pop(q)
        for q, p in cur.items():
            try:
                if q not in known:
                    p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
                    p.cpu_percent()
                    known[q] = p
                elif q not in paused:
                    used[q] = known[q].cpu_percent() / n                       # share of the whole PC, in percent
            except psutil.Error:
                pass
        # own use: the jobs that run + all processors that downloads and tests may use
        hist.append(sum(used.get(q, 0) for q in cur if q not in paused) + 100 * sum(FEW.values()) / n if a.own else total)
        if len(hist) < hist.maxlen:
            continue
        tot = sum(hist) / len(hist)
        run = [q for q in cur if q not in paused]
        for q in run:                                              # paused by another (killed) guard, perhaps more than once
            try:
                if cur[q].status() == psutil.STATUS_STOPPED:
                    paused[q] = cur[q]
            except psutil.Error:
                pass
        run = [q for q in cur if q not in paused]
        if tot > a.limit and run:
            over = tot - a.limit
            for q in sorted(run, key=lambda q: -used.get(q, 0)):
                try:
                    cur[q].suspend()
                    paused[q] = cur[q]
                except psutil.Error:
                    continue
                over -= max(used.get(q, 0), 1.0)
                if over <= 0:
                    break
            say(f"{'own' if a.own else 'total'} {tot:.0f} % > {a.limit:.0f} %: {len(run)} of our jobs running -> {len(cur) - len(paused)}")
            hist.clear()
        elif paused:
            q = min(paused, key=lambda q: used.get(q, 0))
            if tot + max(used.get(q, 0), 100 / n) + 2 < a.limit:
                resume(q)
                say(f"{'own' if a.own else 'total'} {tot:.0f} %: resumed one job, {len(cur) - len(paused)} of {len(cur)} running")
                hist.clear()
        if time.time() - last > 300:
            last = time.time()
            say(f"{'own' if a.own else 'total'} {tot:.0f} %, our jobs: {len(cur) - len(paused)} running, {len(paused)} paused")


main()
