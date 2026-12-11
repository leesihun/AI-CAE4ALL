#!/usr/bin/env python3
"""The lines to type back for B300 round 19: the paper's three tables (Shell buckling,
EllipseFlow, Wing), every model cell a 3-seed mean ~ std. The round runs on two nodes, so
there are two blocks: each node prints (and types back) its own.

    python configs/MeshGraphNets_Variational/hyperparameter_sweep/r19/brief.py 135   (on 135)
    python configs/MeshGraphNets_Variational/hyperparameter_sweep/r19/brief.py 136   (on 136)

Without the node it takes the one whose run_logs/<node> exists here. Standard library only,
any Python 3.8+, while the jobs run or after.

    ==== TYPE THIS BACK ====                ==== TYPE THIS BACK ====
    R19 135 31h D20/81 F0 r8 q20            R19 136 31h D12/36 F0 r12 q0
    S fl 30/97/96|28/97/97 hyb ...          SA fl ... e240 ... e360 ...
    SA fl ... loc ... glo ... kl ... e60 .. E fl ... hyb ... det ... sar ... ldgn ...
    XE fl ... e240 ... b8 ... vx2 ... vh    W fl ... hyb ... det ... sar ... ldgn ...
    XW fl ... e240 ... b8 ... vx2 ... vh    ==== END ====
    ==== END ====

    (S line in full: S fl 30/97/96|28/97/97 hyb 45/96/80|60/90/70~3/2/4|5/4/3 det ... sar ... ldgn ...)

Node 135 prints S, SA, XE, XW; node 136 prints SA (e240, e360 only), E, W (a table line, and an
entry of it, only when the node has its jobs).
Line 1: round, node, run hours; done / jobs of this node; failures (the first one as
    F:<job#>:<stage>, # counted within this node); r = training, inferring or waiting for a
    checkpoint; q = not started; s = was running when the run died (run run_<node>.sh again:
    it resumes); p = done, but the score file is missing.
Lines S / E / W, one per table, x100. Each model entry is W2 QoI / precision / coverage of the
    first group | the same of the second group, then '~' and the standard deviation over seeds
    (n - 1) of the same values, then ':n' when some value has only n < 3 seeds in. 'nan': a
    geometry or seed scored nan/inf (never dropped from the mean). Groups:
        S  shape_idx 150-157 (one factor outside the training box) | 200-207 (inside)
        E  interpolation (InDist, sims 0-49) | extrapolation (LowRe 100-149 + HighRe 200-249
           + Thin 300-349 + Thick 400-449, pooled)
        W  the 16 held-out wings (one group)
    fl = the reference alone (its own A/B halves): what a sampler of the reference
    distribution scores (W2 floor, precision / coverage of the held-out half); model-independent,
    from the first scored job.
    W2 QoI: ../plots.py (spread_w2.json noise block: k draws per geometry against the other n - k
    reference values, RMS over geometries); lower is better, fl is its floor. QoI: S u_max at
    k = 64 for every model (a Shell value at another k shows as '-'), E C_D (../qoi_cd.py),
    W max |p|. Precision / coverage: ../field_scores.py (Kynkaanniemi et al. 2019 / Naeem et al.
    2020, k = 3 nearest-neighbour balls around each geometry's reference half, in the whole field
    space with every output channel divided by its FE scatter s_c; mean over geometries);
    higher is better, ~fl is ideal. Precision low = unrealistic draws; coverage low = modes
    missed (a mean-field collapse or a deterministic model: high precision, low coverage).
    Every value is the median over the 200 random A/B splits of plots.SPLIT_SEED. A
    deterministic model's one field per geometry is repeated. field_scores.json also keeps the
    realism ratio R and the joint-field W2 (not printed).
    S: precision / coverage from fields_shell_* jobs, W2 QoI from shell_* jobs. E / W: one job each.
Line SA: the Shell ablations, scored as S (compare with S hyb): loc / glo = latent_type local /
    global, kl = latent_reg kl, e60 / e240 / e360 = the hybrid at 60 / 240 / 360 epochs (S hyb is
    120), np = the trained hybrid sampled from N(0, I) instead of its prior (noprior_ +
    fields_noprior_shell_hybrid_*), post = the hybrid's posterior encoder, one field per FE result
    (post_shell_hybrid_*, field_scores.py --paired; precision / coverage only, no W2 QoI).
Lines XE / XW: the low-priority HI-MGN-V recipe sweep (hs_*), scored as E / W; each entry is
    the hybrid recipe with one axis changed (make_sweep.py HS_VARIANTS); compare with E / W hyb.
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
ROUND = os.path.basename(HERE)   # r19
NODES = ("135", "136")   # make_sweep.py NODES
MODELS = [("hyb", "hybrid"), ("det", "himgn_det"), ("sar", "sar"), ("ldgn", "ldgn")]
TABLES = ("S", "SA", "E", "W", "XE", "XW")
VARIANTS = ("e240", "b8", "vx2", "vh")   # make_sweep.py HS_VARIANTS
TABLE_MODELS = {"XE": [(v, v) for v in VARIANTS], "XW": [(v, v) for v in VARIANTS],
                "SA": [("loc", "local"), ("glo", "global"), ("kl", "kl"), ("e60", "hybrid_e60"),
                       ("e240", "hybrid_e240"), ("e360", "hybrid_e360"), ("np", "noprior"),
                       ("post", "post")]}
SA_TRAINED = ("local", "global", "kl", "hybrid_e60", "hybrid_e240", "hybrid_e360")   # make_sweep.py SHELL_VARIANTS
GROUPS = {"S": (B.HO_OLD, B.HO_NEW),
          "E": (range(0, 50), range(100, 450)),   # InDist | LowRe, HighRe, Thin, Thick
          "W": (range(0, 1 << 30),)}
GROUPS["XE"], GROUPS["XW"], GROUPS["SA"] = GROUPS["E"], GROUPS["W"], GROUPS["S"]
JID_RE = re.compile(r"^(.+)_s(\d+)$")
SHELL_QOI_K = 64   # run_node.sh SHELL_QOI_K


NAN = float("nan")


def agg(vals, how="mean"):
    """Mean or RMS of the non-None values; nan when any is nan/inf (a broken geometry or seed
    shows as 'nan' in the typed line instead of silently dropping out of the average)."""
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    if any(B.bad(v) for v in vals):
        return NAN
    if how == "rms":
        return math.sqrt(sum(v * v for v in vals) / len(vals))
    return sum(vals) / len(vals)


def pc_over(fs, shapes):
    """field_scores.json -> (precision, coverage, their floors) over `shapes`: means of the medians."""
    out = {k: [] for k in ("precision", "coverage", "precision_floor", "coverage_floor")}
    for key, row in ((fs or {}).get("groups") or {}).items():
        if not B.in_shapes(key, shapes):
            continue
        for k, vals in out.items():
            vals.append(B.get(row, k, "p50"))
    return [agg(v) for v in out.values()]


def floor_over(full, shapes, part="floor_groups"):
    """r17 brief.floor_over (RMS over `shapes` of spread_w2.json noise.<part> medians), but nan-propagating."""
    fg = ((full or {}).get("noise") or {}).get(part) or {}
    return agg([B.get(row, "p50") for key, row in fg.items() if B.in_shapes(key, shapes)], "rms")


def width(tab):
    return 3 * len(GROUPS[tab])


def classify(jid):
    """jid -> (table, model, seed, kind) or None. kind: fields (R, W2 joint), spread (QoI), both."""
    m = JID_RE.match(jid)
    if not m:
        return None
    name, seed = m.group(1), int(m.group(2))
    for pre, tab in (("hs_eflow_", "XE"), ("hs_wing_", "XW")):
        if name.startswith(pre) and name[len(pre):] in VARIANTS:
            return tab, name[len(pre):], seed, "both"
    for full, model, kind in (("fields_noprior_shell_hybrid", "noprior", "fields"),
                              ("noprior_shell_hybrid", "noprior", "spread"),
                              ("post_shell_hybrid", "post", "fields")):
        if name == full:
            return "SA", model, seed, kind
    for pre, kind in (("fields_shell_", "fields"), ("shell_", "spread")):
        if name.startswith(pre) and name[len(pre):] in SA_TRAINED:
            return "SA", name[len(pre):], seed, kind
    for pre, tab, kind in (("fields_shell_", "S", "fields"), ("shell_", "S", "spread"),
                           ("eflow_", "E", "both"), ("wing_", "W", "both")):
        if name.startswith(pre) and name[len(pre):] in dict((b, a) for a, b in MODELS):
            return tab, name[len(pre):], seed, kind
    return None


def fmt_entry(typed, per_seed, n):
    """per_seed: {seed: [n values]} -> 'typed a/b/c|d/e/f~...:k'."""
    if not per_seed:
        return f"{typed} -"
    rows = list(per_seed.values())
    cols = [[r[i] for r in rows if r[i] is not None] for i in range(n)]
    mean = [agg(c) for c in cols]   # nan if any seed is nan
    std = [math.sqrt(sum((x - mu) ** 2 for x in c) / (len(c) - 1)) if len(c) > 1 else None
           for c, mu in zip(cols, mean)]   # nan propagates through mu

    def grp(v):
        return "|".join("/".join(B.x100(x) for x in v[i:i + 3]) for i in range(0, n, 3))
    out = f"{typed} {grp(mean)}"
    if any(s is not None for s in std):
        out += "~" + grp(std)
    k = min((len(c) for c in cols if c), default=0)   # the least-complete value sets ':k'
    return out + (f":{k}" if k < 3 else "")


def pick_node(out_root):
    if len(sys.argv) > 1:
        if sys.argv[1] not in NODES:
            raise SystemExit(f"usage: brief.py [{' | '.join(NODES)}]   (got {sys.argv[1]!r})")
        return sys.argv[1]
    here = [n for n in NODES if os.path.isdir(os.path.join(out_root, "run_logs", n))]
    if len(here) == 1:
        return here[0]
    raise SystemExit(f"name the node: brief.py {' | '.join(NODES)}"
                     + ("   (both have run logs here)" if here else "   (no run logs here yet)"))


def main():
    table = os.path.join(HERE, "jobs.txt")
    if not os.path.isfile(table):
        raise SystemExit(f"no jobs.txt ({table}); generate it with make_sweep.py")
    out_root = os.path.join(REPO, "output", f"b300_{ROUND}")
    NODE = pick_node(out_root)
    status_dir = os.path.join(out_root, "run_logs", NODE, "status")
    tag = f"{ROUND.upper()} {NODE}"
    rows = []
    with open(table, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 5 and parts[0] == NODE:
                rows.append(parts[:5])
    tables = [t for t in TABLES if any((classify(r[1]) or ("",))[0] == t for r in rows)]
    # (table, model) pairs this node has rows for: a line lists only its node's entries
    # (136 runs only the e240 / e360 rows of SA).
    mine = {(c[0], c[1]) for c in map(classify, (r[1] for r in rows)) if c}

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
    cells = {}    # (table, model) -> {seed: [values]}
    floor = {}    # table -> [values]

    def put(tab, model, seed, slots):   # slots: {index: value}
        row = cells.setdefault((tab, model), {}).setdefault(seed, [None] * width(tab))
        for i, v in slots.items():
            row[i] = v

    def put_floor(tab, slots):
        fl = floor.setdefault(tab, [None] * width(tab))
        for i, v in slots.items():
            if fl[i] is None:
                fl[i] = v

    for num, (_node, jid, _method, _train, infer) in enumerate(rows, 1):
        c = classify(jid)
        ipath = infer if os.path.isabs(infer) else os.path.join(REPO, infer)
        infer_dir = B.method_path(B.cfg(ipath).get("inference_output_dir", "-"))
        kind = c[3] if c else None
        score = "spread_w2.json" if kind == "spread" else "field_scores.json"
        spath = os.path.join(infer_dir, score)
        have = os.path.isfile(spath)
        state = B.read_text(os.path.join(status_dir, f"{jid}.state"))
        if not state:
            state = "done" if have else "queued"
        inferfail = B.read_text(os.path.join(status_dir, f"{jid}.inferfail"))
        if state.startswith("fail") or inferfail:   # run_node.sh writes done even after an inference failure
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
        tab, model, seed, kind = c
        groups = GROUPS[tab]
        if kind in ("fields", "both"):
            for g, shapes in enumerate(groups):
                prec, cov, prec_fl, cov_fl = pc_over(js, shapes)
                put(tab, model, seed, {3 * g + 1: prec, 3 * g + 2: cov})
                put_floor(tab, {3 * g + 1: prec_fl, 3 * g + 2: cov_fl})
        if kind in ("spread", "both"):
            w2p = os.path.join(infer_dir, "spread_w2.json")
            w2 = B.load_json(w2p)
            if tab in ("S", "SA") and ((w2 or {}).get("noise") or {}).get("k_cap") != SHELL_QOI_K:
                w2 = None
            if tab in ("E", "XE"):   # QoI '-' until qoi_cd.py (C_D) and then plots.py have run
                cdp = os.path.join(infer_dir, "qoi_cd.json")
                if not (os.path.isfile(w2p) and os.path.isfile(cdp)
                        and os.path.getmtime(w2p) >= os.path.getmtime(cdp)):
                    w2 = None   # still the native max|p| score
            if w2 is not None:
                for g, shapes in enumerate(groups):
                    put(tab, model, seed, {3 * g: floor_over(w2, shapes, "model_groups")})
                    put_floor(tab, {3 * g: floor_over(w2, shapes)})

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
    for tab in tables:
        n = width(tab)
        fl = floor.get(tab)
        fl_txt = "|".join("/".join(B.x100(x) for x in fl[i:i + 3]) for i in range(0, n, 3)) if fl else "-"
        parts = [tab, "fl " + fl_txt]
        parts += [fmt_entry(typed, cells.get((tab, model), {}), n)
                  for typed, model in TABLE_MODELS.get(tab, MODELS) if (tab, model) in mine]
        print(" ".join(parts))
    print("==== END ====")
    return 0


if __name__ == "__main__":
    sys.exit(main())
