#!/usr/bin/env python3
"""The lines to type back for B300 round 17 (hybrid_e120 without its prior, deterministic
HI-MGN and its 3-seed ensemble, SDFFlow fullres DeepJEB at 256 and 1024 tokens; lane b: SAR /
LDGN and the field-level scores of r16's e120 settings, noprior, det, SAR and LDGN; lane c: the
posterior encoder of r16's hybrid_e120).

    python configs/MeshGraphNets_Variational/hyperparameter_sweep/r17/brief.py

Standard library only, any Python 3.8+, while the jobs run or after.

    ==== TYPE THIS BACK ====
    R17 31h D30/39 F0 r6 q3
    np 70/45/6/4|75/50 det 120/80/9/7|125/85 sar 90/70/8/6|95/72 ldgn 150/120/20/15|155/125 ens 95/60|98/62 fq 30/28 post 35/33
    t256 55/57/48/3.1e-3/99/97/1/8.2e-3/4 t1024 52/54/50/2.8e-3/99/98/1/6.0e-3:2
    f fe 140/138 hyb 104/110/150/160~5/6/9/8 glo 98/105/160/170 loc 106/112/155/165 np 120/130/170/180 det 60/70/190/200 ens 80/85/170/180 sar - ldgn - post 101/103/142/141
    ==== END ====

Line 1 (both lanes):
    run hours; done / jobs; failures (the first one as F:<job#>:<stage>);
    r = training or inferring; q = not started;
    s = was running when the run died (run run_135.sh again: it resumes);
    p = done, but the score file is missing (spread_w2.json from plots.py; for SDFFlow
        gen_metrics.json or eval_test.json).
Line 2, QoI W2 (one scalar per field, ../plots.py), x100:
    np, det, sar, ldgn = W2 on 150-157 (mean over seeds) / on 200-207 / max - min of the
    per-seed 150-157 values / the same for 200-207. ens = the pooled 3-seed det ensemble
    (ensemble.py), 150-157 / 200-207.
    '|a/b' = the same model at the floor's sample size (plots.py's noise block, `model`): per
    split, k = 128 draws picked at random against the other n - k FE results, 150-157 / 200-207;
    RMS over the subset of each geometry's median over splits, mean over seeds. It sits beside fq
    on equal terms (fq is k FE results against the same n - k). sar / ldgn take it from their
    fields_* jobs (256 draws per geometry, one per scene; their spread inference has 64), mean
    over the fields seeds done. det: the model takes the geometry, not the imperfection draw, so
    a geometry's 256 answers are one field; its k = 128 draws repeat it, and det is scored as a
    mean-field model. ens: k = 128 picked at random per split (rng.choice(m, k, replace=False))
    from the pooled m = 3 x 1024 draws (three distinct answers per geometry).
    fq = FE results alone (plots.py's noise floor: k FE
    results against the other n - k, k = 128 on ex3), 150-157 / 200-207, read from np's (else
    det's) spread_w2.json; it is the RMS over the subset of each geometry's median over splits,
    so it can differ slightly from the floor of the 16-geometry summary (the median over splits
    of the RMS). '-' until plots.py (since 2026-12-04, noise block version 3; '|a/b' version 4)
    has rescored a job.
    post = the posterior encoder of r16's hybrid_e120 (lane c, misc/posterior_vs_prior_groups.py):
    the A half of the FE results encoded and decoded once (z ~ q(z | y, g)), against the B half,
    150-157 / 200-207, its per_group_w2_median's posterior_sample, RMS over the subset, mean over
    seeds. An upper bound on what any prior over that latent can reach.
Line 3, SDFFlow, mean over seeds:
    1-NNA against the 424 held-out shapes (x100, 50 is ideal) / 1-NNA against the 342
    val+test shapes (x100) / COV against the held-out shapes (x100) / MMD against them
    (Chamfer) / valid samples (%) / watertight among them (%) / near-copies of a training
    shape (%) / VAE reconstruction Chamfer on the test split / max - min of the per-seed
    held-out 1-NNA (x100).
Line 4, field level (../field_scores.py, one draw per inference-set scene), x100, mean over seeds:
    realism ratio on 150-157 / on 200-207 (100 = an FE result's distance to its nearest other
    FE result) / field W2 on 150-157 / on 200-207. Distances in units of each geometry's FE
    scatter. Built from field_scores.json's per-geometry medians over splits: the ratio is their
    mean over the subset, the W2 their RMS (field_scores.summarize's rule applied to medians,
    so it can differ slightly from that file's own summary, the median of per-split values).
    fe = FE results alone (the field W2 floor; model-independent, from the first scored job),
    150-157 / 200-207. hyb, glo, loc = r16's hybrid / global / local e120 checkpoints; np =
    hybrid_e120 with z ~ N(0, I); det; ens = det's three seeds pooled per geometry (ensemble.py:
    k = 128 picked at random per split from 3 x 256 = 768 fields, rng.choice(m, k, replace=False));
    sar, ldgn (256 draws per geometry, one per scene); post = hybrid_e120's posterior encoder
    (field_scores.py --paired: one field per FE result, encoded from it; the realism takes the
    fields of the half B against A, the W2 pairs the fields of A's first k with B's first k, so a
    perfect encode/decode scores 100 / fe). hyb alone adds '~' and the max - min over seeds of the
    same four values.
':n' = only n seeds done; '-' = none.
"""
import math
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
ROUND = os.path.basename(HERE)   # r17
NODE = "135"
HO_OLD = range(150, 158)
HO_NEW = range(200, 208)
MGNV = [("np", "noprior"), ("det", "himgn_det"), ("sar", "sar"), ("ldgn", "ldgn")]
FIELDS = [("hyb", "hybrid_e120"), ("glo", "global_e120"), ("loc", "local_e120"), ("np", "noprior"),
          ("det", "himgn_det"), ("sar", "sar"), ("ldgn", "ldgn"), ("post", "post")]
FIELD_SPREAD = ("hyb",)   # settings whose line-4 entry also carries the seed spread
SDF = [("t256", "sdf_t256"), ("t1024", "sdf_t1024")]
ENS = os.path.join(REPO, "output", f"b300_{ROUND}", "himgn_det_ens", "spread_w2.json")
ENS_FIELDS = os.path.join(os.path.dirname(ENS), "field_scores.json")
POST = "post_hybrid_e120"   # lane c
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


def in_shapes(key, shapes):
    try:
        return int(float(key)) in shapes
    except (TypeError, ValueError):
        return False


def floor_over(full, shapes, part="floor_groups"):
    """RMS over `shapes` of spread_w2.json's noise.<part> medians (None: an older noise block).

    part: floor_groups (FE results alone) or model_groups (the model at k = 128, '|a/b')."""
    fg = ((full or {}).get("noise") or {}).get(part) or {}
    vals = [get(row, "p50") for key, row in fg.items() if in_shapes(key, shapes)]
    vals = [v for v in vals if v is not None and not bad(v)]
    return math.sqrt(sum(v * v for v in vals) / len(vals)) if vals else None


def post_over(js, shapes):
    """posterior_vs_prior_groups JSON -> RMS over `shapes` of per_group_w2_median[*].posterior_sample."""
    vals = [get(row, "posterior_sample") for key, row in ((js or {}).get("per_group_w2_median") or {}).items()
            if in_shapes(key, shapes)]
    vals = [v for v in vals if v is not None and not bad(v)]
    return math.sqrt(sum(v * v for v in vals) / len(vals)) if vals else None


def kpair(full):
    """'|a/b' of one spread_w2.json: (150-157, 200-207) at k = 128, or None."""
    pair = (floor_over(full, HO_OLD, "model_groups"), floor_over(full, HO_NEW, "model_groups"))
    return pair if any(v is not None for v in pair) else None


def kfmt(pairs):
    """'|a/b' from per-seed (150-157, 200-207) pairs (seed mean), '|-/-' without any."""
    return "|" + "/".join(x100(mean(p[i] for p in pairs)) for i in range(2))


def field_over(fs, shapes):
    """field_scores.json -> (ratio, field W2, FE-alone W2) over `shapes`: mean / RMS / RMS of the medians."""
    rat, w2, fl = [], [], []
    for key, row in ((fs or {}).get("groups") or {}).items():
        if not in_shapes(key, shapes):
            continue
        for out, k in ((rat, "ratio"), (w2, "w2_model"), (fl, "w2_floor")):
            v = get(row, k, "p50")
            if v is not None and not bad(v):
                out.append(v)

    def rms(v):
        return math.sqrt(sum(x * x for x in v) / len(v)) if v else None
    return (sum(rat) / len(rat) if rat else None), rms(w2), rms(fl)


def field_vals(fs):
    """[ratio 150-157, ratio 200-207, W2 150-157, W2 200-207], [floor 150-157, floor 200-207]."""
    old, new = field_over(fs, HO_OLD), field_over(fs, HO_NEW)
    return [old[0], new[0], old[1], new[1]], [old[2], new[2]]


def bad(v):
    return v != v or v in (float("inf"), float("-inf"))


def x100(v):
    if v is None:
        return "-"
    return "nan" if bad(v) else str(int(round(v * 100)))


def sci(v):
    """Two significant digits, e.g. 3.1e-3 (Chamfer distances)."""
    if v is None:
        return "-"
    if bad(v):
        return "nan"
    if v == 0:
        return "0"
    exp = int(math.floor(math.log10(abs(v))))
    mant = v / 10 ** exp
    if round(mant, 1) >= 10:
        mant, exp = mant / 10, exp + 1
    return f"{mant:.1f}e{exp}"


def mean(vals):
    vals = [v for v in vals if v is not None and not bad(v)]
    return sum(vals) / len(vals) if vals else None


def get(d, *keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d if isinstance(d, (int, float)) and not isinstance(d, bool) else None


def sdf_scores(gm, ev):
    """gen_metrics.json + eval_test.json -> the values of line 3 (None where missing)."""
    return {
        "nna": get(gm, "ref", "nna"), "nna_vt": get(gm, "valtest", "nna"),
        "cov": get(gm, "ref", "cov"), "mmd": get(gm, "ref", "mmd"),
        "valid": get(gm, "valid_rate"), "wt": get(gm, "watertight"),
        "near": get(gm, "ref", "near_copy_share"),
        "recon": get(ev, "aggregate", "enc", "chamfer_mean", "mean"),
    }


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

    abort = read_text(os.path.join(status_dir, "_abort")) or read_text(os.path.join(status_dir, "_abort_b"))
    if abort:
        print("==== TYPE THIS BACK ====")
        print(f"{tag} ABORT {abort.splitlines()[0][:70]}")
        print("==== END ====")
        return 0

    alive = os.path.isdir(out_root) and any(
        pid_alive(os.path.join(out_root, f)) for f in os.listdir(out_root)
        if f.startswith(f"run_{NODE}") and f.endswith(".pid"))
    done = running = queued = stopped = noscore = 0
    fails = []
    mgnv = {}   # setting -> [(seed, w2 150-157, w2 200-207)]
    sdf = {}    # setting -> [(seed, scores)]
    fld = {}    # setting -> [(seed, [4 values of line 4])]
    fe_floor = None   # [150-157, 200-207], the first scored fields job's
    q_floor = {}      # MGN-V setting -> spread_w2.json (for fq)
    kq = {}           # setting -> [(150-157, 200-207) at k = 128] ('|a/b'; sar / ldgn: their fields jobs)
    post_q = []       # [(150-157, 200-207)] of the posterior encoder, one per seed
    for num, (_node, jid, method, _train, infer) in enumerate(rows, 1):
        ipath = infer if os.path.isabs(infer) else os.path.join(REPO, infer)
        ci = cfg(ipath)
        if method == "sdfflow":
            epath = ipath.replace("config_infer_", "config_evaluate_")
            ce = cfg(epath) if os.path.isfile(epath) else {}
            gm_path = os.path.join(method_path(ci.get("output_dir", "-")), "gen_metrics.json")
            ev_path = os.path.join(method_path(ce.get("output_dir", "-")), "eval_test.json")
            have = os.path.isfile(gm_path) and os.path.isfile(ev_path)
        else:
            infer_dir = method_path(ci.get("inference_output_dir", "-"))
            score = "field_scores.json" if jid.startswith(("fields_", "post_")) else "spread_metrics.json"
            have = os.path.isfile(os.path.join(infer_dir, score))
        state = read_text(os.path.join(status_dir, f"{jid}.state"))
        if not state:
            state = "done" if have else "queued"
        inferfail = read_text(os.path.join(status_dir, f"{jid}.inferfail"))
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
        if inferfail:   # finished, but one SDFFlow step failed: name it like a failure
            fails.append(f"{num}:{inferfail.split()[0]}")
        m = JID_RE.match(jid)
        if not m:
            noscore += 1
            continue
        if method == "sdfflow":
            gm, ev = load_json(gm_path), load_json(ev_path)
            if not gm or not ev:
                noscore += 1
            if gm or ev:
                sdf.setdefault(m.group(1), []).append((int(m.group(2)), sdf_scores(gm, ev)))
            continue
        if jid.startswith(("fields_", "post_")):
            setting = m.group(1)[len("fields_"):] if jid.startswith("fields_") else "post"
            if setting in ("sar", "ldgn"):   # make_histogram on: the QoI at k = 128 as well
                kp = kpair(load_json(os.path.join(infer_dir, "spread_w2.json")))
                if kp:
                    kq.setdefault(setting, []).append(kp)
            if setting == "post":
                pj = load_json(os.path.join(infer_dir, f"posterior_vs_prior_groups_{jid}.json"))
                if pj:
                    post_q.append((post_over(pj, HO_OLD), post_over(pj, HO_NEW)))
            fs = load_json(os.path.join(infer_dir, "field_scores.json"))
            vals, floor = field_vals(fs)
            if not fs or all(v is None for v in vals):
                noscore += 1
                continue
            fld.setdefault(setting, []).append((int(m.group(2)), vals))
            if fe_floor is None and any(v is not None for v in floor):
                fe_floor = floor
            continue
        full = load_json(os.path.join(infer_dir, "spread_w2.json"))
        if not full:
            noscore += 1
            continue
        mgnv.setdefault(m.group(1), []).append(
            (int(m.group(2)), w2_over(full, HO_OLD), w2_over(full, HO_NEW)))
        if m.group(1) not in ("sar", "ldgn"):   # theirs come from the fields jobs (256 draws)
            kp = kpair(full)
            if kp:
                kq.setdefault(m.group(1), []).append(kp)
        if m.group(1) in ("noprior", "himgn_det") and floor_over(full, HO_OLD) is not None:
            q_floor.setdefault(m.group(1), full)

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
    if noscore:
        line1 += f" p{noscore}"

    line2 = []
    for typed, setting in MGNV:
        got = [r for r in mgnv.get(setting, []) if r[1] is not None]
        if not got:
            line2.append(f"{typed} -")
            continue
        old = [r[1] for r in got]
        new = [r[2] for r in got if r[2] is not None]
        spread = max(old) - min(old) if len(old) > 1 else None
        spread_new = max(new) - min(new) if len(new) > 1 else None
        entry = f"{typed} {x100(mean(old))}/{x100(mean(new))}/{x100(spread)}/{x100(spread_new)}"
        entry += kfmt(kq.get(setting, []))
        if len(got) < 3:
            entry += f":{len(got)}"
        line2.append(entry)
    ens = load_json(ENS)
    line2.append(f"ens {x100(w2_over(ens, HO_OLD))}/{x100(w2_over(ens, HO_NEW))}"
                 + kfmt([kpair(ens) or (None, None)]) if ens else "ens -")
    qf = q_floor.get("noprior") or q_floor.get("himgn_det")
    line2.append(f"fq {x100(floor_over(qf, HO_OLD))}/{x100(floor_over(qf, HO_NEW))}" if qf else "fq -")
    if post_q:
        entry = "post " + "/".join(x100(mean(p[i] for p in post_q)) for i in range(2))
        line2.append(entry + (f":{len(post_q)}" if len(post_q) < 3 else ""))
    else:
        line2.append("post -")

    line3 = []
    for typed, setting in SDF:
        got = [sc for _seed, sc in sdf.get(setting, [])]
        if not got:
            line3.append(f"{typed} -")
            continue
        avg = {k: mean(sc[k] for sc in got) for k in got[0]}
        nnas = [sc["nna"] for sc in got if sc["nna"] is not None and not bad(sc["nna"])]
        rng = max(nnas) - min(nnas) if len(nnas) > 1 else None
        entry = (f"{typed} {x100(avg['nna'])}/{x100(avg['nna_vt'])}/{x100(avg['cov'])}/"
                 f"{sci(avg['mmd'])}/{x100(avg['valid'])}/{x100(avg['wt'])}/{x100(avg['near'])}/"
                 f"{sci(avg['recon'])}/{x100(rng)}")
        if len(got) < 3:
            entry += f":{len(got)}"
        line3.append(entry)

    ens_fs = load_json(ENS_FIELDS)
    ens_vals, ens_floor = field_vals(ens_fs) if ens_fs else (None, None)
    if fe_floor is None and ens_floor and any(v is not None for v in ens_floor):
        fe_floor = ens_floor
    line4 = ["f", "fe " + ("/".join(x100(v) for v in fe_floor) if fe_floor else "-")]
    for typed, setting in FIELDS:
        got = [v for _seed, v in fld.get(setting, [])]
        if not got:
            line4.append(f"{typed} -")
        else:
            entry = f"{typed} " + "/".join(x100(mean(v[i] for v in got)) for i in range(4))
            if typed in FIELD_SPREAD and len(got) > 1:
                cols = [[v[i] for v in got if v[i] is not None and not bad(v[i])] for i in range(4)]
                entry += "~" + "/".join(x100(max(c) - min(c)) if len(c) > 1 else "-" for c in cols)
            if len(got) < 3:
                entry += f":{len(got)}"
            line4.append(entry)
        if setting == "himgn_det":   # the pooled det ensemble right after det
            line4.append("ens " + ("/".join(x100(v) for v in ens_vals)
                                   if ens_vals and any(v is not None for v in ens_vals) else "-"))

    print("==== TYPE THIS BACK ====")
    print(line1)
    print(" ".join(line2))
    print(" ".join(line3))
    print(" ".join(line4))
    print("==== END ====")
    return 0


if __name__ == "__main__":
    sys.exit(main())
