#!/usr/bin/env python3
"""Round 17: the three deterministic HI-MGN seeds pooled into one ensemble, scored like a job.

    python configs/MeshGraphNets_Variational/hyperparameter_sweep/r17/ensemble.py

Runs in the MGN-V environment (numpy, h5py; scipy and matplotlib for the field part).
run_node.sh calls it after every himgn_det and fields_himgn_det job and once in the summary;
each part does nothing until all three seeds are in.

QoI: per geometry of the inference set, the draws of himgn_det_s42/43/44 (spread_values.npz)
are concatenated and scored against the FE results with ../plots.py's rule (W2 over the
geometry's own FE sd, root mean square over geometries). A deterministic model gives one
answer per input; the pooled set is the spread three independently trained copies produce,
the usual deep-ensemble baseline for a probabilistic model. Writes
output/b300_r17/himgn_det_ens/spread_w2.json (the same "groups" layout as a job's
spread_w2.json, so brief.py reads both the same way), with plots.py's noise block: per split,
k = 128 draws picked at random (rng.choice(m, k, replace=False)) from the pooled m = 3 x 1024 of
a geometry (4 draws per scene x 256 scenes per seed) against the same n - k FE results as every
job (`model`, `model_groups`). Rewritten on every call (seconds).

For the caption. det: the model takes the geometry, not the imperfection draw, so all 256 FE
results of a geometry get the same answer; one seed's k = 128 draws repeat one field, and det is
scored as a mean-field model. ens: three distinct answers per geometry (one per seed); its k = 128
draws are picked at random per split from the pooled set (QoI: 3 x 1024 draws; fields: 3 x 256 =
768, one per scene and seed, field_scores.py's own rng.choice(m, k, replace=False)).

Fields: the whole fields of fields_himgn_det_s42/43/44 (their rollout files, which run_node.sh
keeps for these three jobs) are pooled per geometry and scored by ../field_scores.py exactly
like one job: output/b300_r17/himgn_det_ens/field_scores.json. The three rollout sets are
deleted once that file is written.
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plots  # noqa: E402

SEEDS = (42, 43, 44)
SETTING = "himgn_det"
HO = {"150-157": range(150, 158), "200-207": range(200, 208)}
DEST = plots.REPO_ROOT / "output" / f"b300_{HERE.name}" / f"{SETTING}_ens"
LOCK_STALE_S = 6 * 3600


def qoi(jobs, spread):
    want = [f"{SETTING}_s{s}" for s in SEEDS]
    if any(w not in jobs for w in want):
        print(f"jobs.txt lacks one of {want}")
        return 1
    arrays = {}
    for jid in want:
        a = plots.spread_arrays(jobs[jid], spread)
        if a is None:
            print(f"{jid}: no spread_values.npz yet; the ensemble waits for all three seeds")
            return 0
        arrays[jid] = a

    import numpy as np
    ref = arrays[want[0]]
    for jid in want[1:]:
        a = arrays[jid]
        if a["gt"].shape != ref["gt"].shape or not np.array_equal(a["gt_group"], ref["gt_group"]):
            print(f"{jid} scored a different FE set than {want[0]}; not pooling")
            return 1
    gen = np.concatenate([arrays[j]["gen"] for j in want])
    gen_group = np.concatenate([arrays[j]["gen_group"] for j in want])
    pooled_sd = float(ref["gt"].std()) or 1.0

    rows, skipped = {}, []
    for value in ref["order"]:
        g, p = ref["gt"][ref["gt_group"] == value], gen[gen_group == value]
        if not p.size:
            continue
        row = plots.geometry_row(g, p, pooled_sd)
        if row is None:
            skipped.append(value)
            continue
        rows[value] = row
    if not rows:
        print("no geometry could be scored")
        return 1

    def subset(shapes):
        sel = {k: r for k, r in rows.items() if int(float(k)) in shapes}
        return plots.summarize(sel) if sel else None

    pooled = dict(ref, gen=gen, gen_group=gen_group)
    out = {"attr": ref["attr"], "norm": "each geometry's own FE sd", "pooled": want,
           "summary": plots.summarize(rows), "by_subset": {k: subset(v) for k, v in HO.items()},
           "groups": rows, "skipped_zero_sd": skipped,
           "noise": plots.split_noise(pooled, np.ones(gen.shape, bool), plots.SPLITS,
                                      plots.split_perms(pooled, plots.SPLITS))}
    dest = DEST / "spread_w2.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    parts = "  ".join(f"{k} {v['w2'] * 100:.0f}" for k, v in out["by_subset"].items() if v)
    print(f"ensemble of {len(want)} seeds, W2 x100: {parts}  -> {dest}")
    return 0


def fields(jobs, spread):
    import field_scores
    want = [f"fields_{SETTING}_s{s}" for s in SEEDS]
    if any(w not in jobs for w in want):
        print(f"jobs.txt lacks one of {want}; no pooled field scores")
        return 0
    dirs, scores = [], []
    for jid in want:
        out_dir = plots.cfg_values(jobs[jid]["infer"]).get("inference_output_dir")
        if not out_dir:
            print(f"{jid}: no inference_output_dir")
            return 1
        d = plots.method_path(jobs[jid]["method"], out_dir)
        dirs.append(d)
        scores.append(d / "field_scores.json")
    dest = DEST / "field_scores.json"
    if dest.is_file() and all(s.is_file() and s.stat().st_mtime <= dest.stat().st_mtime for s in scores):
        print(f"fields: already pooled -> {dest}")
        return 0
    for jid, d, s in zip(want, dirs, scores):
        if not s.is_file() or not field_scores.rollout_files(d):
            print(f"fields: {jid} has no field_scores.json or no rollout files yet; the pool waits for all three")
            return 0

    DEST.mkdir(parents=True, exist_ok=True)
    lock = DEST / ".fields_lock"
    try:
        if lock.is_dir() and time.time() - lock.stat().st_mtime > LOCK_STALE_S:
            lock.rmdir()   # left by a killed run
        lock.mkdir()
    except OSError:
        print(f"fields: another process is pooling ({lock})")
        return 0
    try:
        job = dict(jobs[want[0]], job=f"{SETTING}_ens")
        res, _png = field_scores.job_scores(job, spread, dirs, plots.SPLITS, DEST)
        s = res["summary"]
        print(f"fields: pooled {len(want)} seeds ({res['n_files']} files): ratio {s['ratio']['p50']:.2f}  "
              f"field W2 {s['w2_model']['p50']:.2f} vs FE alone {s['w2_floor']['p50']:.2f}  -> {dest}")
    finally:
        shutil.rmtree(lock, ignore_errors=True)
    for d in dirs:   # scored: the rollout files (GBs each) go, as for every other fields job
        for f in field_scores.rollout_files(d):
            try:
                os.remove(f)
            except OSError:
                pass
    return 0


def main():
    jobs = {j["job"]: j for j in plots.read_jobs(HERE)}
    spread = plots.load_spread_module()
    rc = qoi(jobs, spread)
    try:
        rc = fields(jobs, spread) or rc
    except Exception as exc:   # rollouts stay; the next call retries
        print(f"fields: pooling failed: {exc}")
        rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
