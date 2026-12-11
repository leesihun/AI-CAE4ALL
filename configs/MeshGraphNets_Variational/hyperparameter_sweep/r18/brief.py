#!/usr/bin/env python3
"""The lines to type back for B300 round 18: the paper's two tables (EllipseFlow, Shell
buckling; Wing dropped 2026-12-10), every model cell a 3-seed mean ~ std.

    python configs/MeshGraphNets_Variational/hyperparameter_sweep/r18/brief.py

Standard library only, any Python 3.8+, while the jobs run or after.

    ==== TYPE THIS BACK ====
    R18 31h D40/60 F0 r8 q12
    E fl -/81/75|-/84/80 hyb 95/88/70|110/97/90~3/2/4|5/4/3 det 210/230/150|250/260/190 sar ... ldgn ...
    S fl -/140/30|-/138/28 hyb ... det ... sar ... ldgn ... h120 ...
    ==== END ====

Line 1: run hours; done / jobs; failures (the first one as F:<job#>:<stage>); r = training,
    inferring or waiting for a checkpoint; q = not started; s = was running when the run died
    (run run_135.sh again: it resumes); p = done, but the score file is missing.
Lines 2-3, one per table (E = EllipseFlow, S = Shell), x100. Each model entry is
    R/W2 joint/W2 QoI of the first group | the same of the second group, then '~' and the
    standard deviation over seeds (n - 1) of the same six values, then ':n' when only n < 3
    seeds are in. Groups:
        E  interpolation (InDist, 50 sims) | extrapolation (LowRe+HighRe+Thin+Thick, 200 pooled)
        S  shape_idx 150-157 (inside the training range) | 200-207 (outside)
    fl = the reference alone (its own A/B halves), so R is '-'; model-independent, from the
    first scored job.
    Both tables are scored by the same scripts. R and W2 joint: ../field_scores.py
    (field_scores.json: realism ratio, mean over geometries; field W2, RMS over geometries;
    fl = its w2_floor). W2 QoI: ../plots.py (spread_w2.json noise block: k draws per
    geometry against the other n - k reference values, RMS over geometries; model_groups,
    fl = floor_groups at the same k and halves). Shell is scored at k = 64 for every model
    (SAR / LDGN draw 64 per geometry; run_node.sh plots.py --k 64; a Shell value at another
    k shows as '-'), EllipseFlow at k = min n // 2. Every value is the median
    over the 200 random A/B splits of plots.SPLIT_SEED, in units of each geometry's own
    reference scatter. A deterministic model's one field per geometry is repeated (it is
    every draw such a model makes).
    E: one eflow_* / eflowx_* job writes both files; a geometry = one simulation (sim_idx),
    its reference = that simulation's states in ellipseflow(_extrap)_infer.h5; QoI = C_D,
    the pressure drag coefficient of the ellipse (../qoi_cd.py, which rewrites
    spread_values.npz before plots.py scores it).
    S: R / W2 joint from the fields_* jobs, W2 QoI = u_max from the spread jobs. hyb = this
    round's hybrid_e440 (440 epochs = SAR's training time on the aarl 3090; trained here),
    h120 = r16's hybrid_e120 (120 epochs), det / sar / ldgn = r17's runs.
"""
import importlib.util
import math
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("r17_brief", os.path.join(HERE, "..", "r17", "brief.py"))
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

REPO = B.REPO
ROUND = os.path.basename(HERE)   # r18
NODE = "135"
MODELS = [("hyb", "hybrid"), ("det", "himgn_det"), ("sar", "sar"), ("ldgn", "ldgn")]
EXTRA = {"S": [("h120", "hybrid_e120")]}   # the 120-epoch Shell hybrid of r16, beside hyb = 440 epochs
SHELL = {"hybrid_e440": "hybrid", "hybrid_e120": "hybrid_e120", "himgn_det": "himgn_det", "sar": "sar",
         "ldgn": "ldgn"}
JID_RE = re.compile(r"^(.+)_s(\d+)$")
EVERY = range(0, 1 << 30)   # every simulation of an Ellipse file (sim_idx, extrap 100j + i)


def ellipse_vals(fs, w2):
    """field_scores.json + spread_w2.json of one eflow job, over every simulation ->
    ([R, W2 joint, W2 QoI], [None, W2 joint floor, QoI floor])."""
    rat, wj, wj_fl = B.field_over(fs, EVERY)
    return ([rat, wj, B.floor_over(w2, EVERY, "model_groups")],
            [None, wj_fl, B.floor_over(w2, EVERY)])


SHELL_QOI_K = 64   # run_node.sh SHELL_QOI_K


def shell_qoi(js):
    """spread_w2.json of a Shell row -> ([model 150-157, 200-207], [floor ...]) at k = 64, else Nones."""
    if ((js or {}).get("noise") or {}).get("k_cap") != SHELL_QOI_K:
        return [None, None], [None, None]
    return ([B.floor_over(js, h, "model_groups") for h in (B.HO_OLD, B.HO_NEW)],
            [B.floor_over(js, h) for h in (B.HO_OLD, B.HO_NEW)])


def classify(jid):
    """jid -> (table, slot offset, model, seed, kind) or None."""
    m = JID_RE.match(jid)
    if not m:
        return None
    name, seed = m.group(1), int(m.group(2))
    for pre, table, off in (("eflowx_", "E", 3), ("eflow_", "E", 0)):
        if name.startswith(pre):
            return table, off, name[len(pre):], seed, "eflow"
    if name.startswith("fields_") and name[7:] in SHELL:
        return "S", 0, SHELL[name[7:]], seed, "fields"
    if name in SHELL:
        return "S", 0, SHELL[name], seed, "spread"
    return None


def fmt_entry(typed, per_seed):
    """per_seed: {seed: [6 values]} -> 'typed a/b/c|d/e/f~...:n'."""
    if not per_seed:
        return f"{typed} -"
    rows = list(per_seed.values())
    cols = [[r[i] for r in rows if r[i] is not None and not B.bad(r[i])] for i in range(6)]
    mean = [B.mean(c) for c in cols]
    std = [math.sqrt(sum((x - mu) ** 2 for x in c) / (len(c) - 1)) if len(c) > 1 else None
           for c, mu in zip(cols, mean)]

    def six(v):
        return "/".join(B.x100(x) for x in v[:3]) + "|" + "/".join(B.x100(x) for x in v[3:])
    out = f"{typed} {six(mean)}"
    if any(s is not None for s in std):
        out += "~" + six(std)
    n = max(len(c) for c in cols)
    return out + (f":{n}" if n < 3 else "")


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

    abort = B.read_text(os.path.join(status_dir, "_abort"))
    if abort:
        print("==== TYPE THIS BACK ====")
        print(f"{tag} ABORT {abort.splitlines()[0][:70]}")
        print("==== END ====")
        return 0

    alive = os.path.isdir(out_root) and any(
        B.pid_alive(os.path.join(out_root, f)) for f in os.listdir(out_root)
        if f.startswith(f"run_{NODE}") and f.endswith(".pid"))
    done = running = queued = stopped = noscore = 0
    fails = []
    cells = {}    # (table, model) -> {seed: [6 values]}
    floor = {}    # table -> [6 values]

    def put(tab, model, seed, slots):   # slots: {index: value}
        row = cells.setdefault((tab, model), {}).setdefault(seed, [None] * 6)
        for i, v in slots.items():
            row[i] = v

    for num, (_node, jid, _method, _train, infer) in enumerate(rows, 1):
        c = classify(jid)
        ipath = infer if os.path.isabs(infer) else os.path.join(REPO, infer)
        infer_dir = B.method_path(B.cfg(ipath).get("inference_output_dir", "-"))
        kind = c[4] if c else None
        score = "field_scores.json" if kind in ("eflow", "fields") else "spread_w2.json"
        spath = os.path.join(infer_dir, score)
        have = os.path.isfile(spath)
        state = B.read_text(os.path.join(status_dir, f"{jid}.state"))
        if not state:
            state = "done" if have else "queued"
        inferfail = B.read_text(os.path.join(status_dir, f"{jid}.inferfail"))
        if state.startswith("fail") or (inferfail and state != "done"):
            stage = state.split()[1] if state.startswith("fail") and len(state.split()) > 1 else "infer"
            fails.append(f"{num}:{stage}")
            continue
        if state in ("train", "infer", "wait"):
            if alive:
                running += 1
            else:
                stopped += 1
            continue
        if state != "done":
            queued += 1
            continue
        done += 1
        js = B.load_json(spath)
        if not c or not js:
            noscore += 1
            continue
        tab, off, model, seed, kind = c
        if kind == "eflow":   # QoI '-' until qoi_cd.py (C_D) and then plots.py have run
            w2p, cdp = (os.path.join(infer_dir, f) for f in ("spread_w2.json", "qoi_cd.json"))
            fresh = os.path.isfile(w2p) and os.path.isfile(cdp) and os.path.getmtime(w2p) >= os.path.getmtime(cdp)
            w2 = B.load_json(w2p) if fresh else None   # else still the native max|p| score
            v, f = ellipse_vals(js, w2)
            put(tab, model, seed, {off + k: v[k] for k in range(3)})
            fl = floor.setdefault(tab, [None] * 6)
            for k in range(3):
                if fl[off + k] is None:
                    fl[off + k] = f[k]
        elif kind == "fields":
            vals, fe = B.field_vals(js)   # [ratio in, ratio out, W2 in, W2 out], [floor in, out]
            put("S", model, seed, {0: vals[0], 1: vals[2], 3: vals[1], 4: vals[3]})
            fl = floor.setdefault("S", [None] * 6)
            if fl[1] is None and fe[0] is not None:
                fl[1], fl[4] = fe
        else:
            v, f = shell_qoi(js)
            put("S", model, seed, {2: v[0], 5: v[1]})
            fl = floor.setdefault("S", [None] * 6)
            if fl[2] is None and f[0] is not None:
                fl[2], fl[5] = f

    s, e = B.read_text(os.path.join(status_dir, "_start")), B.read_text(os.path.join(status_dir, "_end"))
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
    if noscore:
        line1 += f" p{noscore}"

    print("==== TYPE THIS BACK ====")
    print(line1)
    for tab in ("E", "S"):
        fl = floor.get(tab)
        parts = [tab, "fl " + ("/".join(B.x100(x) for x in fl[:3]) + "|" + "/".join(B.x100(x) for x in fl[3:])
                               if fl else "-")]
        parts += [fmt_entry(typed, cells.get((tab, model), {})) for typed, model in MODELS + EXTRA.get(tab, [])]
        print(" ".join(parts))
    print("==== END ====")
    return 0


if __name__ == "__main__":
    sys.exit(main())
