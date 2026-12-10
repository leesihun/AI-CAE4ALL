#!/usr/bin/env python3
"""Score one r18 run on the upstream LDGN/SAR Wing or EllipseFlow test set (the HI-MGN-V paper's three
scores: sample realism R, field W2 joint, QoI W2), from its packed fields.

    python lino_scores.py {wing|ellipseflow|ellipseflow_extrap} PACKED_DIR --raw-dir DIR --out JSON
                          [--workers 8] [--splits 200] [--selftest]

PACKED_DIR holds sample<id>.npy = float32 [draws, nodes, output_var] in physical units (pack_rollouts.py), id =
sim_idx * 1000 (the t = 0 graph of each test simulation). DIR (dataset/probabilistic/lino_raw) holds the raw
upstream test files, read directly so the reference is every state the published protocol uses:
  wing                pOnWingInDist.h5: states 0..2499 of each of the 16 wings (`data` cols 6:2506); 3,000 draws.
  ellipseflow         uvpAroundEllipseInDist.h5 + TimeEllipseInDist.npy: the first T[i] states of the 50
                      simulations (whole shedding periods); 200 draws. Interpolation set.
  ellipseflow_extrap  uvpAroundEllipse{LowRe,HighRe,Thin,Thick}.h5 + TimeEllipse*.npy, 50 each, sim_idx =
                      100 j + i (j = set); 200 draws. Extrapolation set.
Benchmark scaling of the fields (the notebooks' ScaleAttr / ScaleNs): Wing p' = 2 (p + 1850) / 2250 - 1,
EllipseFlow u' = u / 1.8, v' = v / 1.8, p' = p / 3. Node order = the converters' (the first n finite rows).

Scores (= junk/validation_scoring/eval_lino.py::ours, plus the QoI), per case over --splits splits. The states
are consecutive in time, so each split cuts the case into 10 contiguous intervals and 5 random ones form A:
  d(x, y)^2 = mean over nodes of the squared difference of the scaled fields;
  R      = med_gen min_{k in A} d(gen, ref_k) / med_{j in B} min_{k in A} d(ref_j, ref_k);
  W2 joint = assignment distance between k generated fields and k states of B (k = min |A|, |B|);
  floor  = the same between k states of A and k states of B (the reference alone);
  QoI W2 = exact 1-D W2 between the QoI of the same k generated fields and of the k states of B, and its floor.
QoI (physical pressure, a fixed linear functional of the nodal p):
  wing   F_z = - sum over faces of (mean vertex p) x (z of the face area vector), faces = `mesh` polygons
         (-1 padded) fan-triangulated, each oriented along the mean of its vertices' normals (cols 3:6); the
         lift up to the constant 1 / (q S), which the W2 / sd normalization removes.
  ellipse F_x = - sum around the wall polygon (boundary code 4, ordered by angle about its centroid,
         counter-clockwise) of the edge-mean p times dy: the pressure drag, up to 1 / (q D).
Every value is stored in ABSOLUTE units (scaled-field distances, QoI in its physical unit) with each case's
reference scatter (rms distance of its states from their mean) and QoI sd, so brief.py can normalize per case
(eval_lino.py) or pooled over a group (zero-scatter cases, the steady Wing ones, then do not blow up).
Output: JSON {dataset, cases: [{sim, set, n_pred, n_ref, n_nodes, scatter, qoi_sd, qoi_ref_mean, qoi_gen_mean,
qoi_gen_sd, splits: {d_gen, d_ref, w2, w2_floor, qoi_w2, qoi_floor}}]} (per-split lists), and the per-case and
pooled summary per group. A model with fewer fields than k (the deterministic HI-MGN: one) has them repeated.
Needs numpy, scipy, h5py.
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np

INTERVALS = 10
EXTRAP_SETS = ("LowRe", "HighRe", "Thin", "Thick")
WING_UNSTEADY = (0, 1, 2, 3, 5, 7, 9, 11)   # the user, 12-10: Wing split into unsteady / steady wings


def wing_scale(x):
    return 2 * (x + 1850) / 2250 - 1


def eflow_scale(x):
    return x / np.array([1.8, 1.8, 3.0])


def cases_of(dataset, raw_dir):
    """[(sim_idx, set label, raw h5, time npy or None, row in the raw file)]."""
    if dataset == "wing":
        raw = os.path.join(raw_dir, "pOnWingInDist.h5")
        with h5py.File(raw, "r") as f:
            n = f["data"].shape[0]
        return [(i, "unsteady" if i in WING_UNSTEADY else "steady", raw, None, i) for i in range(n)]
    if dataset == "ellipseflow":
        sets = [("InDist", 0)]
    else:
        sets = [(s, 100 * j) for j, s in enumerate(EXTRAP_SETS)]
    out = []
    for name, off in sets:
        raw = os.path.join(raw_dir, f"uvpAroundEllipse{name}.h5")
        tfile = os.path.join(raw_dir, f"TimeEllipse{name}.npy")
        with h5py.File(raw, "r") as f:
            n = f["data"].shape[0]
        out += [(off + i, name, raw, tfile, i) for i in range(n)]
    return out


def load_case(dataset, raw, tfile, row):
    """(ref [T, N, F] physical, QoI weights [N] acting on p, p channel)."""
    with h5py.File(raw, "r") as f:
        d = np.asarray(f["data"][row], dtype=np.float64)
        mesh = np.asarray(f["mesh"][row]) if dataset == "wing" else None
    n = int(np.isfinite(d[:, 0]).sum())
    d = d[:n]
    if dataset == "wing":
        ref = d[:, 6:6 + 2500].T[:, :, None]
        return ref, wing_weights(d[:, 0:3], d[:, 3:6], mesh), 0
    T = int(np.load(tfile)[row])
    ref = np.stack([d[:, 4 + 6 * t:4 + 6 * t + 3] for t in range(T)])
    return ref, ellipse_weights(d[:, 0:2], d[:, 3].round().astype(int)), 2


def wing_weights(pos, nrm, mesh):
    """w [N] with F_z = p @ w: each face's z area, oriented by its vertices' mean normal, spread equally."""
    w = np.zeros(len(pos))
    for face in mesh:
        v = face[face >= 0]
        if len(v) < 3:
            continue
        p0 = pos[v[0]]
        area = np.zeros(3)
        for a, b in zip(v[1:-1], v[2:]):
            area += 0.5 * np.cross(pos[a] - p0, pos[b] - p0)
        if area @ nrm[v].mean(0) < 0:
            area = -area
        w[v] -= area[2] / len(v)
    return w


def ellipse_weights(xy, bound):
    """w [N] with F_x = p @ w around the wall polygon (counter-clockwise, edge-mean pressure)."""
    idx = np.flatnonzero(bound == 4)
    assert len(idx) >= 3, len(idx)
    c = xy[idx].mean(0)
    order = idx[np.argsort(np.arctan2(xy[idx, 1] - c[1], xy[idx, 0] - c[0]))]
    w = np.zeros(len(xy))
    for a, b in zip(order, np.roll(order, -1)):
        dy = xy[b, 1] - xy[a, 1]
        w[a] -= 0.5 * dy
        w[b] -= 0.5 * dy
    return w


def sq_dists(a, b):
    d = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2.0 * (a @ b.T)
    return np.maximum(d, 0.0)


def interval_splits(T, n_splits, seed):
    rng = np.random.default_rng(seed)
    blocks = np.array_split(np.arange(T), INTERVALS)
    out = []
    for _ in range(n_splits):
        pick = rng.permutation(INTERVALS)
        out.append((np.concatenate([blocks[j] for j in sorted(pick[:INTERVALS // 2])]),
                    np.concatenate([blocks[j] for j in sorted(pick[INTERVALS // 2:])])))
    return out


def w2_1d_equal(a, b):
    return math.sqrt(float(np.mean((np.sort(a) - np.sort(b)) ** 2)))


def score_case(job):
    from scipy.optimize import linear_sum_assignment
    dataset, sim, label, raw, tfile, row, pred_path, n_splits, selftest = job
    t0 = time.time()
    ref, w, pch = load_case(dataset, raw, tfile, row)
    T, N, F = ref.shape
    pred = ref.copy() if selftest else np.load(pred_path).astype(np.float64)
    assert pred.shape[1:] == ref.shape[1:], (sim, pred.shape, ref.shape)
    scale = wing_scale if dataset == "wing" else eflow_scale
    q_ref, q_gen = ref[:, :, pch] @ w, pred[:, :, pch] @ w
    tf, pf = scale(ref).reshape(T, -1), scale(pred).reshape(len(pred), -1)
    scatter2 = float(((tf - tf.mean(0)) ** 2).sum() / (T * N))
    dff = sq_dists(tf, tf) / N
    dgf = sq_dists(pf, tf) / N                                          # [S, T]
    S = len(pred)
    rng = np.random.default_rng(sim + 1)
    sp = {k: [] for k in ("d_gen", "d_ref", "w2", "w2_floor", "qoi_w2", "qoi_floor")}
    for a, b in interval_splits(T, n_splits, sim):
        sp["d_ref"].append(float(np.median(np.sqrt(dff[np.ix_(b, a)].min(axis=1)))))
        sp["d_gen"].append(float(np.median(np.sqrt(dgf[:, a].min(axis=1)))))
        k = min(len(a), len(b))
        ak, bk = rng.permutation(a)[:k], rng.permutation(b)[:k]
        cost = dff[np.ix_(ak, bk)]
        r, c = linear_sum_assignment(cost)
        sp["w2_floor"].append(math.sqrt(float(cost[r, c].mean())))
        sub = rng.choice(S, k, replace=S < k)
        cost = dgf[np.ix_(sub, bk)]
        r, c = linear_sum_assignment(cost)
        sp["w2"].append(math.sqrt(float(cost[r, c].mean())))
        sp["qoi_w2"].append(w2_1d_equal(q_gen[sub], q_ref[bk]))
        sp["qoi_floor"].append(w2_1d_equal(q_ref[ak], q_ref[bk]))
    return dict(sim=int(sim), set=label, n_pred=int(S), n_ref=int(T), n_nodes=int(N), scatter=math.sqrt(scatter2),
                qoi_sd=float(q_ref.std(ddof=1)), qoi_ref_mean=float(q_ref.mean()), qoi_gen_mean=float(q_gen.mean()),
                qoi_gen_sd=float(q_gen.std(ddof=1)) if S > 1 else 0.0, sec=round(time.time() - t0, 1), splits=sp)


def summarize(cases):
    """Per-case normalized (eval_lino / field_scores: mean R, rms W2 over cases per split, median over splits)
    and pooled (sums of absolute values over cases per split: R = sum d_gen / sum d_ref, W2 = rms W2 /
    rms scatter, QoI W2 = rms QoI W2 / rms QoI sd), with the 5-95% range over splits."""
    if not cases:
        return None

    def arr(key):
        return np.array([c["splits"][key] for c in cases], dtype=np.float64)    # [cases, splits]

    sc = np.array([c["scatter"] for c in cases])[:, None]
    qs = np.array([c["qoi_sd"] for c in cases])[:, None]
    d_gen, d_ref, w2, w2f, qw, qf = (arr(k) for k in ("d_gen", "d_ref", "w2", "w2_floor", "qoi_w2", "qoi_floor"))
    tiny = 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        per_case = {
            "R": (d_gen / np.maximum(d_ref, tiny)).mean(0),
            "w2_joint": np.sqrt(((w2 / np.maximum(sc, tiny)) ** 2).mean(0)),
            "w2_floor": np.sqrt(((w2f / np.maximum(sc, tiny)) ** 2).mean(0)),
            "w2_qoi": np.sqrt(((qw / np.maximum(qs, tiny)) ** 2).mean(0)),
            "w2_qoi_floor": np.sqrt(((qf / np.maximum(qs, tiny)) ** 2).mean(0)),
        }
        pooled = {
            "R": d_gen.sum(0) / np.maximum(d_ref.sum(0), tiny),
            "w2_joint": np.sqrt((w2 ** 2).mean(0)) / math.sqrt(float((sc ** 2).mean())),
            "w2_floor": np.sqrt((w2f ** 2).mean(0)) / math.sqrt(float((sc ** 2).mean())),
            "w2_qoi": np.sqrt((qw ** 2).mean(0)) / max(math.sqrt(float((qs ** 2).mean())), tiny),
            "w2_qoi_floor": np.sqrt((qf ** 2).mean(0)) / max(math.sqrt(float((qs ** 2).mean())), tiny),
        }

    def stat(v):
        v = v[np.isfinite(v)]
        if not len(v):
            return None
        return {"p50": float(np.median(v)), "p5": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95))}

    return {"n_cases": len(cases), "per_case": {k: stat(v) for k, v in per_case.items()},
            "pooled": {k: stat(v) for k, v in pooled.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=("wing", "ellipseflow", "ellipseflow_extrap"))
    ap.add_argument("packed_dir", nargs="?")
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--selftest", action="store_true", help="the reference states as the prediction")
    args = ap.parse_args()
    if not args.selftest and not args.packed_dir:
        raise SystemExit("give PACKED_DIR (or --selftest)")
    cases = cases_of(args.dataset, args.raw_dir)
    jobs = []
    for sim, label, raw, tfile, row in cases:
        path = None if args.selftest else os.path.join(args.packed_dir, f"sample{sim * 1000}.npy")
        if path and not os.path.exists(path):
            raise SystemExit(f"missing {path} (expected {len(cases)} packed simulations)")
        jobs.append((args.dataset, sim, label, raw, tfile, row, path, args.splits, args.selftest))
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(jobs)))) as ex:
        for r in ex.map(score_case, jobs):
            rows.append(r)
            print(f"  {args.dataset} sim {r['sim']:3d} {r['set']:8s} S {r['n_pred']} T {r['n_ref']} N {r['n_nodes']} "
                  f"({r['sec']:.0f}s): R {np.median(np.array(r['splits']['d_gen']) / np.maximum(r['splits']['d_ref'], 1e-12)):.3f} "
                  f"W2 {np.median(r['splits']['w2']) / max(r['scatter'], 1e-12):.3f} "
                  f"QoI W2 {np.median(r['splits']['qoi_w2']) / max(r['qoi_sd'], 1e-12):.3f}", flush=True)
    groups = {"all": rows}
    for label in sorted({r["set"] for r in rows}):
        if len({r["set"] for r in rows}) > 1:
            groups[label] = [r for r in rows if r["set"] == label]
    summary = {g: summarize(rs) for g, rs in groups.items()}
    out = {"dataset": args.dataset, "packed_dir": args.packed_dir, "splits": args.splits,
           "selftest": bool(args.selftest), "summary": summary, "cases": rows}
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f)
    os.replace(tmp, args.out)
    for g, s in summary.items():
        if s:
            print(f"{g:9s} n {s['n_cases']:3d}  per-case: " + "  ".join(
                f"{k} {v['p50']:.3f}" for k, v in s["per_case"].items() if v) + "  | pooled: " + "  ".join(
                f"{k} {v['p50']:.3f}" for k, v in s["pooled"].items() if v))
    print(args.out)


if __name__ == "__main__":
    main()
