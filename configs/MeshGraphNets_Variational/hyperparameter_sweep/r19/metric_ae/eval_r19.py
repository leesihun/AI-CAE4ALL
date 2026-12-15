"""Score every r19 rollout with the r19 metrics of score_sets.py (R, FD (+ mean term, spread), W2 QoI).

    CUDA_VISIBLE_DEVICES=<free card> python configs/MeshGraphNets_Variational/hyperparameter_sweep/r19/metric_ae/eval_r19.py \
        [--node 135] [--datasets shell eflow wing] [--jobs job ...] \
        [--ae shell=output/metric_ae/r20/s6/shell_ae.pt wing=output/metric_ae/r20aarl/w4/wing_ae.pt] [--tag NAME]

--ae DATASET=PATH overrides the evaluation AE of a dataset (default: rulers.txt beside this file).
Scores go to output/metric_ae/r19/<tag>/<dataset>_scores.{json,png}; the tag defaults to the AE's run directory
(r20aarl_w4, r20_s6, ...; 'frozen1214' for the default AEs), so rulers never overwrite each other.

Run it again whenever more r19 jobs finish: a job whose rollout files and AE are unchanged is read from
<dataset>_cache.json, only new or changed jobs are scored (the FE side is recomputed, a few minutes).
Jobs without rollouts yet are listed and skipped.

Every dataset first gets an AE check on its inference FE results (recon mse vs the seed-to-seed variance;
adequate at <= 10 %). The summary at the end gives it, then per model and seed the median over geometries of
R / FD / SP / W2 QoI (SP = latent spread ratio, 1 = FE).
"""
import argparse, json, re, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
import score_sets as SS   # noqa: E402
import plots, field_scores   # noqa: E402

LETTER = {"eflow": "E", "shell": "S", "wing": "W"}


def rulers():
    """rulers.txt -> {dataset: absolute AE path}."""
    out = {}
    for line in open(HERE / "rulers.txt", encoding="utf-8"):
        parts = line.split("%")[0].split()
        if len(parts) >= 2:
            out[parts[0]] = str(ROOT / parts[1])
    return out


def model_of(job):
    m = re.sub(r"_s\d+$", "", job)
    for pre in ("fields_noprior_shell_", "fields_shell_", "eflow_", "wing_"):
        if m.startswith(pre):
            return ("noprior_" if "noprior" in pre else "") + m[len(pre):]
    return m


def ae_tag(path):
    p = Path(path).resolve()
    if p.parent == (ROOT / "output/metric_ae").resolve():
        return "frozen1214"
    return f"{p.parent.parent.name}_{p.parent.name}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", help="only this node's jobs (jobs.txt column 1)")
    ap.add_argument("--jobs", nargs="*")
    ap.add_argument("--datasets", nargs="*", default=["shell", "eflow", "wing"])
    ap.add_argument("--ae", nargs="*", default=[], help="DATASET=PATH of the evaluation AE (default: rulers.txt)")
    ap.add_argument("--tag", help="output subdirectory (default: from the AE paths)")
    ap.add_argument("--cap", type=int, default=512)
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--node-budget", type=int, default=200000)
    ap.add_argument("--rescore", action="store_true", help="ignore the cache")
    ap.add_argument("--mem-gib", type=float, default=0, help="cap this process's GPU memory (shared card)")
    args = ap.parse_args()
    if args.mem_gib:
        import torch
        tot = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.mem_gib / tot))
    aes = {ds: str(ROOT / f"output/metric_ae/{ds}_ae.pt") for ds in SS.SPECS}
    aes.update(rulers())
    for kv in args.ae:
        ds, p = kv.split("=", 1)
        if ds not in SS.SPECS:
            sys.exit(f"--ae {kv}: unknown dataset {ds}")
        aes[ds] = str(p if Path(p).is_absolute() else ROOT / p)
    jobs = [j for j in plots.read_jobs(HERE.parent)
            if (not args.node or j["node"] == args.node) and (not args.jobs or j["job"] in args.jobs)]
    summary = []
    for ds in args.datasets:
        spec = SS.SPECS[ds]
        if not Path(aes[ds]).is_file():
            print(f"{ds}: no AE at {aes[ds]}, skipped"); summary.append(f"{LETTER[ds]} noAE"); continue
        out = ROOT / "output/metric_ae/r19" / (args.tag or ae_tag(aes[ds]))
        sets = {}
        for j in jobs:
            cfg = plots.cfg_values(j["infer"])
            ev = cfg.get("eval_dataset") or cfg.get("infer_dataset") or ""
            if Path(ev).name != spec["infer"] or str(cfg.get("save_rollouts", "")).lower() != "true":
                continue
            out_dir = plots.method_path(j["method"], cfg["inference_output_dir"])
            if field_scores.rollout_files(out_dir):
                sets[j["job"]] = str(out_dir)
            else:
                print(f"  {j['job']}: no rollouts yet in {out_dir}")
        if not sets:
            summary.append(f"{LETTER[ds]} no rollouts"); continue
        cache_p = out / f"{ds}_cache.json"
        cache = {} if args.rescore or not cache_p.is_file() else json.load(open(cache_p))
        print(f"== {ds}: {len(sets)} jobs, AE {aes[ds]}, out {out}", flush=True)
        def save_cache():
            json.dump(cache, open(str(cache_p) + ".tmp", "w"))
            Path(str(cache_p) + ".tmp").replace(cache_p)
        res, chk = SS.run(ds, rollouts=sets, ae=aes[ds], cap=args.cap, splits=args.splits, node_budget=args.node_budget,
                          out=out, log=lambda *x: print(*x, flush=True), cache=cache, on_set=save_cache)
        save_cache()
        summary.append(f"{LETTER[ds]} AE {ae_tag(aes[ds])} ep{chk['epoch']}: mse {chk['mse']:.3g} = {100 * chk['ratio']:.1f} % of seed var "
                       f"{chk['var']:.3g} ({'OK' if chk['ok'] else 'NOT ADEQUATE'}), mean-z mse {chk['mse_mean_z']:.3g}, "
                       f"spread {chk['spread']:.2f}")
        order = sorted(res["FE floor"])
        for gname, gs in SS.geometry_groups(ds, order).items():
            tag = LETTER[ds] + (gname[0] if ds == "eflow" else "")   # Ei / Ee for eflow interp / extrap
            md = lambda per, m: np.median([per[s][m] for s in gs if s in per])
            fmt = lambda per: f"{md(per, 'R'):.2f}/{md(per, 'FD'):.2f}/{md(per, 'SP'):.2f}/{md(per, 'W2'):.0f}"
            summary.append(f"{tag} floor {fmt(res['FE floor'])} n{len(gs)}")
            models = {}
            for job in sorted(sets):
                if any(s in res.get(job, {}) for s in gs):
                    models.setdefault(model_of(job), []).append(job)
            for m, lst in sorted(models.items()):
                summary.append(f"{tag} {m} " + " ".join(fmt(res[j]) for j in lst))
    print("\n================ SUMMARY ================")
    print("r19 AE scores R/FD/SP/W2 per seed (s42 s43 s44), median over geometries; Ei/Ee = eflow interp/extrap")
    print("\n".join(summary))
    print("=========================================")


if __name__ == "__main__":
    main()
