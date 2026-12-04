#!/usr/bin/env python3
"""Round 17: the three deterministic HI-MGN seeds pooled into one ensemble, scored like a job.

    python configs/MeshGraphNets_Variational/hyperparameter_sweep/r17/ensemble.py

Runs in the MGN-V environment (numpy, h5py). run_node.sh calls it after every himgn_det job
and once in the summary; it does nothing until himgn_det_s42/43/44 all have spread_values.npz.

Per geometry of the inference set, the draws of the three seeds are concatenated and scored
against the FE results with ../plots.py's rule (W2 over the geometry's own FE sd, root mean
square over geometries). A deterministic model gives one answer per input; the pooled set is
the spread three independently trained copies produce, the usual deep-ensemble baseline for a
probabilistic model. Writes output/b300_r17/himgn_det_ens/spread_w2.json (the same "groups"
layout as a job's spread_w2.json, so brief.py reads both the same way).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plots  # noqa: E402

SEEDS = (42, 43, 44)
SETTING = "himgn_det"
HO = {"150-157": range(150, 158), "200-207": range(200, 208)}


def main():
    jobs = {j["job"]: j for j in plots.read_jobs(HERE)}
    want = [f"{SETTING}_s{s}" for s in SEEDS]
    if any(w not in jobs for w in want):
        raise SystemExit(f"jobs.txt lacks one of {want}")
    spread = plots.load_spread_module()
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
            raise SystemExit(f"{jid} scored a different FE set than {want[0]}; not pooling")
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
        raise SystemExit("no geometry could be scored")

    def subset(shapes):
        sel = {k: r for k, r in rows.items() if int(float(k)) in shapes}
        return plots.summarize(sel) if sel else None

    out = {"attr": ref["attr"], "norm": "each geometry's own FE sd", "pooled": want,
           "summary": plots.summarize(rows), "by_subset": {k: subset(v) for k, v in HO.items()},
           "groups": rows, "skipped_zero_sd": skipped}
    dest = plots.REPO_ROOT / "output" / f"b300_{HERE.name}" / f"{SETTING}_ens" / "spread_w2.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    parts = "  ".join(f"{k} {v['w2'] * 100:.0f}" for k, v in out["by_subset"].items() if v)
    print(f"ensemble of {len(want)} seeds, W2 x100: {parts}  -> {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
