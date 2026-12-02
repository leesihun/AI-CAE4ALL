#!/usr/bin/env python3
"""The two lines to type back for B300 round 16 (the aarl recipe: hybrid at 60/120/240/360
epochs, hybrid/global/local at 120; three seeds each).

    python configs/MeshGraphNets_Variational/hyperparameter_sweep/r16/brief.py

Standard library only, any Python 3.8+, while the jobs run or after.

    ==== TYPE THIS BACK ====
    R16 31h D9/18 F0 r9 q0
    e60 61/45/12 e120 59/40/9 e240 55/38/20 e360 57/39/7 g 70/50/15 l 80/60/30
    ==== END ====

Line 1:
    run hours; done / jobs; failures (the first one as F:<job#>:<stage>);
    r = training or inferring; q = not started;
    s = was running when the run died (run run_135.sh again: it resumes);
    p = done, but plots.py wrote no spread_w2.json.
Line 2, per setting, x100:
    W2 on held-out 150-157 (mean over seeds) / the same on 200-207 / max - min of the
    per-seed 150-157 values.
    ':n' = only n seeds done; '-' = none.
    g, l = global, local at 120 epochs; e120 is also Table 2's hybrid.
"""
import math
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
ROUND = os.path.basename(HERE)   # r16
NODE = "135"
HO_OLD = range(150, 158)
HO_NEW = range(200, 208)
# (typed name, setting) in the order of line 2
SETTINGS = [("e60", "hybrid_e60"), ("e120", "hybrid_e120"), ("e240", "hybrid_e240"),
            ("e360", "hybrid_e360"), ("g", "global_e120"), ("l", "local_e120")]
JID_RE = re.compile(r"^(.+)_s(\d+)$")


def cfg(path):
    """Flat `key value` config -> {lowercased key: first token}, comments stripped."""
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.split("%", 1)[0].split("#", 1)[0].strip()
            parts = line.split(None, 1)
            if len(parts) == 2:
                out.setdefault(parts[0].lower(), parts[1].split(",")[0].split()[0])
    return out


def method_path(value):
    """A config path is relative to methods/<Name>/, so '../../x' is REPO/x."""
    value = value.replace("\\", "/")
    return os.path.join(REPO, value[6:] if value.startswith("../../") else value)


def read_text(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read().strip()
    except OSError:
        return None


def load_json(path):
    import json
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def pid_alive(pid_file):
    pid = read_text(pid_file)
    if not pid:
        return False
    if os.name != "posix":
        return True
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


def w2_over(full, shapes):
    """RMS of spread_w2.json's per-geometry w2 over `shapes` (../plots.py::summarize's rule)."""
    vals = []
    for key, row in ((full or {}).get("groups") or {}).items():
        try:
            idx = int(float(key))
        except (TypeError, ValueError):
            continue
        if idx in shapes and isinstance(row, dict) and row.get("w2") is not None:
            vals.append(row["w2"])
    return math.sqrt(sum(v * v for v in vals) / len(vals)) if vals else None


def x100(v):
    if v is None:
        return "-"
    if v != v or v in (float("inf"), float("-inf")):
        return "nan"
    return str(int(round(v * 100)))


def main():
    table = os.path.join(HERE, "jobs.txt")
    if not os.path.isfile(table):
        raise SystemExit(f"no jobs.txt ({table}); generate it with make_sweep.py")
    out_root = os.path.join(REPO, "output", f"b300_{ROUND}")
    status_dir = os.path.join(out_root, "run_logs", NODE, "status")
    tag = ROUND.upper()
    rows = []
    with open(table, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 5 and parts[0] == NODE:
                rows.append(parts[:5])

    abort = read_text(os.path.join(status_dir, "_abort"))
    if abort:
        print("==== TYPE THIS BACK ====")
        print(f"{tag} ABORT {abort.splitlines()[0][:70]}")
        print("==== END ====")
        return 0

    alive = os.path.isdir(out_root) and any(
        pid_alive(os.path.join(out_root, f)) for f in os.listdir(out_root)
        if f.startswith(f"run_{NODE}") and f.endswith(".pid"))
    done = running = queued = stopped = noplot = 0
    fails = []
    scores = {}   # setting -> [(seed, w2 150-157, w2 200-207)]
    for num, (_node, jid, _method, _train, infer) in enumerate(rows, 1):
        ci = cfg(infer if os.path.isabs(infer) else os.path.join(REPO, infer))
        infer_dir = method_path(ci["inference_output_dir"])
        state = read_text(os.path.join(status_dir, f"{jid}.state"))
        if not state:
            state = "done" if os.path.isfile(os.path.join(infer_dir, "spread_metrics.json")) else "queued"
        inferfail = read_text(os.path.join(status_dir, f"{jid}.inferfail"))
        if state.startswith("fail") or (inferfail and state != "done"):
            stage = state.split()[1] if state.startswith("fail") and len(state.split()) > 1 else "infer"
            fails.append(f"{num}:{stage}")
            continue
        if state in ("train", "infer"):
            if alive:
                running += 1
            else:
                stopped += 1
            continue
        if state != "done":
            queued += 1
            continue
        done += 1
        full = load_json(os.path.join(infer_dir, "spread_w2.json"))
        m = JID_RE.match(jid)
        if not full or not m:
            noplot += 1
            continue
        scores.setdefault(m.group(1), []).append(
            (int(m.group(2)), w2_over(full, HO_OLD), w2_over(full, HO_NEW)))

    s, e = read_text(os.path.join(status_dir, "_start")), read_text(os.path.join(status_dir, "_end"))
    if alive:
        e = None
    try:
        hours = f"{((float(e) if e else time.time()) - float(s)) / 3600:.0f}" if s else "-"
    except ValueError:
        hours = "-"
    line1 = f"{tag} {hours}h D{done}/{len(rows)} F{len(fails)}"
    if fails:
        line1 += f" F:{fails[0]}"
    line1 += f" r{running} q{queued}"
    if stopped:
        line1 += f" s{stopped}"
    if noplot:
        line1 += f" p{noplot}"

    parts = []
    for typed, setting in SETTINGS:
        got = [r for r in scores.get(setting, []) if r[1] is not None]
        if not got:
            parts.append(f"{typed} -")
            continue
        m_old = [r[1] for r in got]
        m_new = [r[2] for r in got if r[2] is not None]
        mean_old = sum(m_old) / len(m_old)
        mean_new = sum(m_new) / len(m_new) if m_new else None
        spread = max(m_old) - min(m_old) if len(m_old) > 1 else None
        entry = f"{typed} {x100(mean_old)}/{x100(mean_new)}/{x100(spread)}"
        if len(got) < 3:
            entry += f":{len(got)}"
        parts.append(entry)

    print("==== TYPE THIS BACK ====")
    print(line1)
    print(" ".join(parts))
    print("==== END ====")
    return 0


if __name__ == "__main__":
    sys.exit(main())
