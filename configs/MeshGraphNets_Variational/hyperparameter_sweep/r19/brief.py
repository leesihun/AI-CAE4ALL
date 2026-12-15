#!/usr/bin/env python3
"""The lines to type back for B300 round 19: the paper's three tables (Shell buckling,
EllipseFlow, Wing) in the three paper metrics, every model cell a 3-seed mean ~ std. The round
runs on two nodes, so there are two blocks: each node prints (and types back) its own.

    python configs/MeshGraphNets_Variational/hyperparameter_sweep/r19/brief.py 135   (on 135)
    python configs/MeshGraphNets_Variational/hyperparameter_sweep/r19/brief.py 136   (on 136)
    ... brief.py 135 --no-score      print only, start no scoring

Without the node it takes the one whose run_logs/<node> exists here. The brief itself is
standard library only (any Python 3.8+), while the jobs run or after.

Scoring: every call starts metric_pca/score_pca.py --node <node> in the background (unless one is
still running, or --no-score), on the CPU (the method Python is MGNV_PYTHON or
ai_cae4all.local.toml), log output/metric_pca/r19/score_<node>.log. It is incremental: jobs whose
rollout files did not change come from its cache, so only newly finished jobs cost time (the
first pass over a node takes long: EllipseFlow rollouts are 50k files per job). The brief prints
what is scored so far; call it again later for the rest.

    ==== TYPE THIS BACK ====
    R19 136 80h D30/36 F0 r4 q2 p3
    PCA95 E 3m | W 102m | scoring run 12m
    E fl 3.3/3.3/12|4/4.1/15 hyb 3.9/4.4/30|4.7/6.6/56~0.1/0.02/3|... det ...
    W fl ... hyb ... det ... sar ... ldgn ...
    ==== END ====

Line 1: round, node, run hours; done / jobs of this node; failures (the first one as
    F:<job#>:<stage>, # counted within this node); r = training, inferring or waiting for a
    checkpoint; q = not started; s = was running when the run died (run run_<node>.sh again:
    it resumes); p = done with rollouts, not scored yet.
Line PCA95: per dataset the median number of modes that hold 95 % of the FE seed variance
    (geometries whose FE results vary); then the scoring state: run <age>, scored <age> ago, or
    'nopy' when it could not start.
Lines S / E / W, one per table. Each model entry is FD / res / W2 QoI of the first group | the same
    of the second group, then '~' and the standard deviation over seeds (n - 1) of the same values,
    then ':n' when some value has only n < 3 seeds in. 'nan': a geometry or seed scored nan/inf.
    The three metrics (metric_pca/score_pca.py; per geometry the median over 20 random halvings
    of its FE results into a reference half A and a held-out half B; here the median over the
    group's geometries). The modes are the PCA of A, per geometry, up to 95 % of A's
    seed-to-seed variance:
        FD      Frechet distance to A in mode coordinates (mean and spread of the distribution)
        res     the part of the fields outside the modes (patterns the FE results lack)
        W2 QoI  1-D W2 of the QoI to A, x100 of ONE dataset ruler (RMS over geometries of the FE
                QoI sd); QoI: S max |u|, E C_D, W max |p|
    FD and res are in % of one dataset ruler, the mean seed-to-seed variance of its geometries.
    FD and W2: lower is better, fl = perfect. res: near fl is best (a model without spread has
    res ~ 0 and a large FD). fl = the FE results' own held-out half B (the floor).
    Groups:
        S  shape_idx 150-157 (one factor outside the training box) | 200-207 (inside)
        E  interpolation (InDist, sims 0-49) | extrapolation (LowRe 100-149 + HighRe 200-249
           + Thin 300-349 + Thick 400-449, pooled)
        W  the 16 held-out wings (one group)
    S scores the fields_shell_* jobs (the ones that keep rollouts); the shell_* jobs only count in
    line 1. A deterministic model's one field per geometry is repeated.
Line SA: the Shell ablations, scored as S (compare with S hyb): loc / glo = latent_type local /
    global, kl = latent_reg kl, e60 / e240 / e360 = the hybrid at 60 / 240 / 360 epochs (S hyb is
    120), np = the trained hybrid sampled from N(0, I) instead of its prior
    (fields_noprior_shell_hybrid_*), post = the hybrid's posterior encoder, one field per FE
    result (post_shell_hybrid_*).
Lines XE / XW: the low-priority HI-MGN-V recipe sweep (hs_*), scored as E / W; each entry is
    the hybrid recipe with one axis changed (make_sweep.py HS_VARIANTS); compare with E / W hyb.
"""
import importlib.util
import json
import math
import os
import re
import subprocess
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
TABLE_DS = {"S": "shell", "SA": "shell", "E": "eflow", "XE": "eflow", "W": "wing", "XW": "wing"}
DS_LETTER = {"shell": "S", "eflow": "E", "wing": "W"}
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
METRICS = ("FD95", "res95", "W2")   # score_pca.py: modes hold 95 % of the FE seed variance
SCORER = os.path.join(HERE, "metric_pca", "score_pca.py")
SCORE_ROOT = os.path.join(REPO, "output", "metric_pca", ROUND)

NAN = float("nan")


def agg(vals):
    """Mean of the non-None values; nan when any is nan/inf (a broken geometry or seed shows as
    'nan' in the typed line instead of silently dropping out of the average)."""
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    if any(B.bad(v) for v in vals):
        return NAN
    return sum(vals) / len(vals)


def median(vals):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    if any(B.bad(v) for v in vals):
        return NAN
    n = len(vals)
    return vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def num(v):
    """two significant digits, no exponent."""
    if v is None:
        return "-"
    if B.bad(v):
        return "nan"
    if abs(v) >= 10:
        return str(int(round(v)))
    return f"{v:.2g}"


def classify(jid):
    """jid -> (table, model, seed, kind) or None. kind: fields (rollouts kept), spread (no rollouts), both."""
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


def group_values(per_geo, shapes):
    """{geometry: {metric: value}} -> [FD, res, W2] medians over the geometries in `shapes`."""
    keys = [k for k in (per_geo or {}) if B.in_shapes(k, shapes)]
    if not keys:
        return [None] * len(METRICS)
    return [median([per_geo[k].get(m) for k in keys]) for m in METRICS]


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
        return "|".join("/".join(num(x) for x in v[i:i + 3]) for i in range(0, n, 3))
    out = f"{typed} {grp(mean)}"
    if any(s is not None for s in std):
        out += "~" + grp(std)
    k = min((len(c) for c in cols if c), default=0)   # the least-complete value sets ':k'
    return out + (f":{k}" if k < 3 else "")


# ------------------------------------------------------------------ scoring (metric_pca/score_pca.py)
def age(sec):
    sec = max(0, sec)
    return f"{sec / 3600:.0f}h" if sec >= 5400 else f"{sec / 60:.0f}m"


def method_python():
    py = os.environ.get("MGNV_PYTHON")
    if py:
        return py
    try:
        r = subprocess.run([sys.executable, "-c",
                            "from pathlib import Path\nfrom ai_cae4all.settings import LocalSettings\n"
                            "print(LocalSettings.load(Path('.')).resolve_python('meshgraphnets-v', 'meshgraphnets_variational'))"],
                           cwd=REPO, capture_output=True, text=True, timeout=60)
        return r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        return None


def scoring(node, start):
    """State of the node's background scoring; starts a pass when none runs and `start`."""
    os.makedirs(SCORE_ROOT, exist_ok=True)
    pid_f = os.path.join(SCORE_ROOT, f"score_{node}.pid")
    log = os.path.join(SCORE_ROOT, f"score_{node}.log")
    if B.pid_alive(pid_f):
        return f"scoring run {age(time.time() - os.path.getmtime(pid_f))}"
    last = f"scored {age(time.time() - os.path.getmtime(log))} ago" if os.path.isfile(log) else "not scored"
    if not start:
        return last
    py = method_python()
    if not py:
        return last + ", nopy (set MGNV_PYTHON)"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8", MKL_NUM_THREADS="8")
    with open(log, "w") as fh:
        p = subprocess.Popen([py, "-B", SCORER, "--node", node],
                             cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True)
    with open(pid_f, "w") as fh:
        fh.write(str(p.pid))
    return "scoring started"


def pick_node(out_root, args):
    if args:
        if args[0] not in NODES:
            raise SystemExit(f"usage: brief.py [{' | '.join(NODES)}] [--no-score]   (got {args[0]!r})")
        return args[0]
    here = [n for n in NODES if os.path.isdir(os.path.join(out_root, "run_logs", n))]
    if len(here) == 1:
        return here[0]
    raise SystemExit(f"name the node: brief.py {' | '.join(NODES)}"
                     + ("   (both have run logs here)" if here else "   (no run logs here yet)"))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    no_score = "--no-score" in sys.argv[1:]
    table = os.path.join(HERE, "jobs.txt")
    if not os.path.isfile(table):
        raise SystemExit(f"no jobs.txt ({table}); generate it with make_sweep.py")
    out_root = os.path.join(REPO, "output", f"b300_{ROUND}")
    NODE = pick_node(out_root, args)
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
    # (136 runs only the e240 / e360 rows of SA). 'spread'-only models are not scored.
    mine = {(c[0], c[1]) for c in map(classify, (r[1] for r in rows)) if c and c[3] != "spread"}

    abort = B.read_text(os.path.join(status_dir, "_abort"))
    if abort:
        print("==== TYPE THIS BACK ====")
        print(f"{tag} ABORT {abort.splitlines()[0][:70]}")
        print("==== END ====")
        return 0

    # PCA scores so far, per dataset of this node's tables
    dsets = sorted({TABLE_DS[t] for t in tables}, key=list(DS_LETTER).index)
    scores = {}
    for ds in dsets:
        p = os.path.join(SCORE_ROOT, f"{ds}_scores.json")
        scores[ds] = B.load_json(p) if os.path.isfile(p) else None

    alive = os.path.isdir(out_root) and any(
        B.pid_alive(os.path.join(out_root, f)) for f in os.listdir(out_root)
        if f.startswith(f"run_{NODE}") and f.endswith(".pid"))
    done = running = queued = stopped = noscore = 0
    fails = []
    cells = {}    # (table, model) -> {seed: [values]}

    for num_, (_node, jid, _method, _train, infer) in enumerate(rows, 1):
        c = classify(jid)
        ipath = infer if os.path.isabs(infer) else os.path.join(REPO, infer)
        infer_dir = B.method_path(B.cfg(ipath).get("inference_output_dir", "-"))
        state = B.read_text(os.path.join(status_dir, f"{jid}.state"))
        if not state:
            state = "done" if os.path.isdir(infer_dir) and any(
                f.startswith("rollout_sample") for f in os.listdir(infer_dir)) else "queued"
        inferfail = B.read_text(os.path.join(status_dir, f"{jid}.inferfail"))
        if state.startswith("fail") or inferfail:   # run_node.sh writes done even after an inference failure
            stage = state.split()[1] if state.startswith("fail") and len(state.split()) > 1 else "infer"
            fails.append(f"{num_}:{stage}")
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
        if not c or c[3] == "spread":
            continue
        tab, model, seed, _kind = c
        per_geo = ((scores.get(TABLE_DS[tab]) or {}).get("res") or {}).get(jid)
        if per_geo is None:
            noscore += 1
            continue
        cells.setdefault((tab, model), {})[seed] = [v for shapes in GROUPS[tab] for v in group_values(per_geo, shapes)]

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

    parts = []
    for ds in dsets:
        js = scores[ds] or {}
        var = js.get("seed_var") or {}
        n = [js["n_modes"][g]["95"] for g, v in var.items() if v > 0.05 * js["S2"]] if var else []
        parts.append(f"{DS_LETTER[ds]} " + (f"{median(n):.0f}m" if n else "-"))
    state = scoring(NODE, start=not no_score and done > 0)

    print("==== TYPE THIS BACK ====")
    print(line1)
    print("PCA95 " + " | ".join(parts + [state]))
    for tab in tables:
        n = 3 * len(GROUPS[tab])
        fe = ((scores.get(TABLE_DS[tab]) or {}).get("res") or {}).get("FE floor")
        fl = [v for shapes in GROUPS[tab] for v in group_values(fe, shapes)] if fe else None
        fl_txt = "|".join("/".join(num(x) for x in fl[i:i + 3]) for i in range(0, n, 3)) if fl else "-"
        print(" ".join([tab, "fl " + fl_txt]
                       + [fmt_entry(typed, cells.get((tab, model), {}), n)
                          for typed, model in TABLE_MODELS.get(tab, MODELS) if (tab, model) in mine]))
    print("==== END ====")
    return 0


if __name__ == "__main__":
    sys.exit(main())
