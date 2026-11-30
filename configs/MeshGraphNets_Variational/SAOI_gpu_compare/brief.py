#!/usr/bin/env python3
"""A results block short enough to retype by hand, for SAOI_gpu_compare.

    python configs/MeshGraphNets_Variational/SAOI_gpu_compare/brief.py
    python .../brief.py --long       # every number, not for typing

Standard library only; run it with any Python 3.8+, while the jobs run or after.
It prints a legend (read it, do not type it), then the block to type back, one
line per arm. Numbers are x100 and rounded unless marked.

    ==== TYPE THIS BACK ====
    SGC 135 5.1h D4/4 F0                 node, run hours, arms done/4, failures
    run top_g3:45%:3.1                   training: arm, % of the epochs done, s/epoch of the last one
    inf bot_g1                           inference running
    wait top_g1                          not started yet
    F:train.bot_g3 CUDA out of memory    a failure: stage.arm and the first error line
    bot_g1 12.3/4.1 3.4h b934 c37 m21/98/5 s30/101/7 l25/90/4
    ==== END ====

Per arm: seconds per epoch in the joint phase / in the prior-only tail (median),
train hours, `b` the epoch of the checkpoint inference loaded (the last "Model
saved"), `c` the validation CRPS at that epoch (x100), then one `tag w1/sd/dmean`
triplet per evaluation set: m = S26FE-MAIN, s = S26FE-SEC, l = SM-L345U-MAIN.
w1 = normalized Wasserstein-1 of the peak-to-valley spread (target 0), sd = the
generated/real spread-width ratio (target 100), dmean = normalized mean offset
(target 0). Each eval set is ONE part, so these are pooled spread scores.
"""
import argparse
import json
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(REPO, "output", "meshgraphnets-v", "saoi_gpu_compare")
ARMS = ["bot_g1", "top_g1", "bot_g3", "top_g3"]
TAGS = [("m", "s26fe_main"), ("s", "s26fe_sec"), ("l", "sm_l345u_main")]
TOTAL_EPOCHS = 1000
FREEZE = 700

ELAPSED = re.compile(r"^Elapsed: ([\d.]+)s Epoch (\d+)\b(.*)$")
CRPS = re.compile(r"CRPS\s+([\d.eE+-]+)")
SAVED = re.compile(r"Model saved at epoch (\d+)")


def read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read().splitlines()
    except OSError:
        return []


def first_error(lines):
    """The most informative last line of a dead run's output."""
    for ln in reversed(lines):
        s = ln.strip()
        if s and re.search(r"Error|error|Exception|Killed|out of memory|Traceback", s):
            return s[:80]
    for ln in reversed(lines):
        if ln.strip():
            return ln.strip()[:80]
    return "no output"


def train_state(arm):
    log = read(os.path.join(OUT, f"{arm}.log"))
    rows = []                               # (elapsed s, epoch, tail of line)
    for ln in log:
        m = ELAPSED.match(ln)
        if m:
            rows.append((float(m.group(1)), int(m.group(2)), m.group(3)))
    stdout = read(os.path.join(OUT, f"{arm}.stdout"))
    saved = [int(m.group(1)) for ln in stdout for m in [SAVED.search(ln)] if m]
    st = {"rows": rows, "saved": saved, "stdout": stdout}
    if rows:
        st["epochs"] = rows[-1][1] + 1
        gaps = [(b[0] - a[0], b[1]) for a, b in zip(rows, rows[1:]) if b[1] == a[1] + 1]
        joint = [g for g, e in gaps if e < FREEZE]
        tail = [g for g, e in gaps if e >= FREEZE]
        st["s_joint"] = statistics.median(joint) if joint else None
        st["s_tail"] = statistics.median(tail) if tail else None
        st["s_last"] = gaps[-1][0] if gaps else None
        st["hours"] = rows[-1][0] / 3600.0
        if saved:
            crps = None
            for _, e, tail_text in rows:
                if e == saved[-1]:
                    m = CRPS.search(tail_text)
                    crps = float(m.group(1)) if m else None
            st["best"] = saved[-1]
            st["crps"] = crps
    return st


def infer_state(arm):
    res = {}
    for short, tag in TAGS:
        path = os.path.join(OUT, "infer", arm, tag, "spread_metrics.json")
        try:
            with open(path, encoding="utf-8") as fh:
                res[tag] = json.load(fh)
        except (OSError, ValueError):
            res[tag] = None
    return res


def num(x, nd=0):
    if x is None:
        return "-"
    return f"{x:.{nd}f}" if nd else f"{round(x):d}"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--long", action="store_true", help="every number, not for typing")
    args = ap.parse_args()

    lines, failed, run, inf, wait = [], [], [], [], []
    done = 0
    hours = 0.0
    for arm in ARMS:
        st = train_state(arm)
        ck = os.path.exists(os.path.join(OUT, f"{arm}.pth"))
        ir = infer_state(arm)
        n_inf = sum(1 for v in ir.values() if v is not None)
        hours = max(hours, st.get("hours", 0.0))
        trained = st.get("epochs", 0) >= TOTAL_EPOCHS and ck
        infer_logs = {tag: read(os.path.join(OUT, f"{arm}.infer_{tag}.log")) for _, tag in TAGS}

        if not st["rows"] and not st["stdout"]:
            wait.append(arm)
        elif not trained:
            dead = any(re.search(r"Traceback|Error", ln) for ln in st["stdout"][-40:]) \
                and not any("Elapsed" in ln for ln in st["stdout"][-1:])
            if dead:
                failed.append(f"F:train.{arm} {first_error(st['stdout'])}")
            else:
                run.append(f"{arm}:{round(100 * st.get('epochs', 0) / TOTAL_EPOCHS)}%:"
                           f"{num(st.get('s_last'), 1)}")
        elif n_inf < len(TAGS):
            for _, tag in TAGS:
                if ir[tag] is None and infer_logs[tag] and any(
                        re.search(r"Traceback|Error|FAILED", ln) for ln in infer_logs[tag][-40:]):
                    failed.append(f"F:infer.{arm}.{tag} {first_error(infer_logs[tag])}")
            if not any(f.startswith("F:infer." + arm) for f in failed):
                inf.append(arm)
        if trained and n_inf == len(TAGS):
            done += 1

        parts = [arm,
                 f"{num(st.get('s_joint'), 1)}/{num(st.get('s_tail'), 1)}",
                 f"{num(st.get('hours'), 1)}h",
                 f"b{num(st.get('best'))}",
                 f"c{num(None if st.get('crps') is None else st['crps'] * 100)}"]
        for short, tag in TAGS:
            m = ir[tag]
            if m is None:
                parts.append(f"{short}-")
            else:
                parts.append(f"{short}{num(100 * m.get('w1_norm', float('nan')))}/"
                             f"{num(100 * m.get('sd_ratio', float('nan')))}/"
                             f"{num(100 * m.get('dmean_norm', float('nan')))}")
        lines.append(" ".join(parts))
        if args.long:
            lines.append(f"    epochs {st.get('epochs', 0)}  saves {st['saved'][-5:]}  "
                         f"metrics {json.dumps(ir)}")

    print("legend: arm  s/epoch joint/tail  train hours  b=best epoch  c=val CRPS x100  "
          "m/s/l = w1/sd/dmean x100 per eval set (target 0/100/0)")
    print("==== TYPE THIS BACK ====")
    print(f"SGC 135 {hours:.1f}h D{done}/{len(ARMS)} F{len(failed)}")
    if run:
        print("run " + " ".join(run))
    if inf:
        print("inf " + " ".join(inf))
    if wait:
        print("wait " + " ".join(wait))
    for f in failed:
        print(f)
    for ln in lines:
        print(ln)
    print("==== END ====")
    if not os.path.isdir(OUT):
        print(f"(no {OUT} yet)", file=sys.stderr)


if __name__ == "__main__":
    main()
