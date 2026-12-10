#!/usr/bin/env python3
"""The lines to type back for B300 round 18: the paper's three tables (EllipseFlow, Wing,
Shell buckling), every model cell a 3-seed mean ~ std.

    python configs/MeshGraphNets_Variational/hyperparameter_sweep/r18/brief.py

Standard library only, any Python 3.8+, while the jobs run or after.

    ==== TYPE THIS BACK ====
    R18 31h D40/60 F0 r8 q12
    E fl -/81/75|-/84/80 hyb 95/88/70|110/97/90~3/2/4|5/4/3 det 210/230/150|250/260/190 sar ... ldgn ...
    W fl -/40/38|-/0/0 hyb ... det ... sar ... ldgn ...
    S fl -/140/30|-/138/28 hyb ... det ... sar ... ldgn ...
    ==== END ====

Line 1: run hours; done / jobs; failures (the first one as F:<job#>:<stage>); r = training,
    inferring or waiting for a checkpoint; q = not started; s = was running when the run died
    (run run_135.sh again: it resumes); p = done, but the score file is missing.
Lines 2-4, one per table (E = EllipseFlow, W = Wing, S = Shell), x100. Each model entry is
    R/W2 joint/W2 QoI of the first group | the same of the second group, then '~' and the
    standard deviation over seeds (n - 1) of the same six values, then ':n' when only n < 3
    seeds are in. Groups:
        E  interpolation (InDist, 50 sims) | extrapolation (LowRe+HighRe+Thin+Thick, 200 pooled)
        W  unsteady wings (0,1,2,3,5,7,9,11) | nearly steady wings (the other 8)
        S  shape_idx 150-157 (inside the training range) | 200-207 (outside)
    fl = the reference alone (its own A/B halves), so R is '-'; model-independent, from the
    first scored job.
    E / W: ./lino_scores.json, the pooled aggregate (summary.<group>.pooled.<metric>.p50:
    RMS over the group's simulations, normalized by the group's RMS scatter, median over
    splits), so the zero-scatter cases (the steady wings, EllipseFlow sim 10) count without
    blowing up. R = summed generated-to-reference distance / summed reference-to-reference
    distance. QoI: EllipseFlow C_D, Wing C_L.
    S: R and W2 joint from the fields_* jobs (../field_scores.py: realism ratio, field W2;
    r16 / r17 runs), W2 QoI = u_max W2 from the spread jobs (spread_w2.json; hybrid_e120 of
    r16, himgn_det / sar / ldgn of r17). fl = field W2 floor / QoI W2 floor.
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
SHELL = {"hybrid_e120": "hybrid", "himgn_det": "himgn_det", "sar": "sar", "ldgn": "ldgn"}
JID_RE = re.compile(r"^(.+)_s(\d+)$")
LINO_GROUPS = {"W": ("unsteady", "steady"), "E": ("all",), "X": ("all",)}


def lino_vals(js, group):
    """lino_scores.json -> ([R, W2 joint, W2 QoI], [None, W2 floor, QoI floor]) of one group."""
    pooled = (((js or {}).get("summary") or {}).get(group) or {}).get("pooled") or {}
    v = [B.get(pooled, k, "p50") for k in ("R", "w2_joint", "w2_qoi")]
    f = [None] + [B.get(pooled, k, "p50") for k in ("w2_floor", "w2_qoi_floor")]
    return v, f


def classify(jid):
    """jid -> (table, slot offset, model, seed, kind) or None."""
    m = JID_RE.match(jid)
    if not m:
        return None
    name, seed = m.group(1), int(m.group(2))
    for pre, table, off in (("wing_", "W", 0), ("eflowx_", "E", 3), ("eflow_", "E", 0)):
        if name.startswith(pre):
            return table, off, name[len(pre):], seed, "lino"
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
        score = {"lino": "lino_scores.json", "fields": "field_scores.json"}.get(kind, "spread_w2.json")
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
        if kind == "lino":
            groups = LINO_GROUPS["X" if jid.startswith("eflowx_") else tab]
            for g_i, g in enumerate(groups):
                v, f = lino_vals(js, g)
                base = off + 3 * g_i
                put(tab, model, seed, {base + k: v[k] for k in range(3)})
                fl = floor.setdefault(tab, [None] * 6)
                for k in range(3):
                    if fl[base + k] is None:
                        fl[base + k] = f[k]
        elif kind == "fields":
            vals, fe = B.field_vals(js)   # [ratio in, ratio out, W2 in, W2 out], [floor in, out]
            put("S", model, seed, {0: vals[0], 1: vals[2], 3: vals[1], 4: vals[3]})
            fl = floor.setdefault("S", [None] * 6)
            if fl[1] is None and fe[0] is not None:
                fl[1], fl[4] = fe
        else:
            put("S", model, seed, {2: B.w2_over(js, B.HO_OLD), 5: B.w2_over(js, B.HO_NEW)})
            fl = floor.setdefault("S", [None] * 6)
            if fl[2] is None and B.floor_over(js, B.HO_OLD) is not None:
                fl[2], fl[5] = B.floor_over(js, B.HO_OLD), B.floor_over(js, B.HO_NEW)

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
    for tab in ("E", "W", "S"):
        fl = floor.get(tab)
        parts = [tab, "fl " + ("/".join(B.x100(x) for x in fl[:3]) + "|" + "/".join(B.x100(x) for x in fl[3:])
                               if fl else "-")]
        parts += [fmt_entry(typed, cells.get((tab, model), {})) for typed, model in MODELS]
        print(" ".join(parts))
    print("==== END ====")
    return 0


if __name__ == "__main__":
    sys.exit(main())
