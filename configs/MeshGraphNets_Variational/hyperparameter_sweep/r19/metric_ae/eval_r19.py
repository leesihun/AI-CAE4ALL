"""Score every r19 rollout with the three metrics (R, FD, W2 QoI) of score_sets.py, on a B300 node.

    CUDA_VISIBLE_DEVICES=<free card> python configs/MeshGraphNets_Variational/hyperparameter_sweep/r19/metric_ae/eval_r19.py \
        [--node 135] [--datasets shell eflow wing] [--jobs job ...]

Needs output/metric_ae/{shell,eflow,wing}_ae.pt (the frozen evaluation AEs, copied from aarl) and the
rollout_sample*.h5 of every r19 job with save_rollouts true (fields_*shell*, eflow_*, wing_*). Jobs without
rollouts yet are listed and skipped. Writes output/metric_ae/r19/<dataset>_scores.{json,png} and ends with
a block to TYPE BACK: per model and seed, median over geometries of R / FD / W2 QoI.
"""
import argparse, re, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
import score_sets as SS   # noqa: E402
import plots, field_scores   # noqa: E402

LETTER = {"eflow": "E", "shell": "S", "wing": "W"}


def model_of(job):
    m = re.sub(r"_s\d+$", "", job)
    for pre in ("fields_noprior_shell_", "fields_shell_", "eflow_", "wing_"):
        if m.startswith(pre):
            return ("noprior_" if "noprior" in pre else "") + m[len(pre):]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", help="only this node's jobs (jobs.txt column 1)")
    ap.add_argument("--jobs", nargs="*")
    ap.add_argument("--datasets", nargs="*", default=["shell", "eflow", "wing"])
    ap.add_argument("--cap", type=int, default=512)
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--node-budget", type=int, default=200000)
    args = ap.parse_args()
    jobs = [j for j in plots.read_jobs(HERE.parent)
            if (not args.node or j["node"] == args.node) and (not args.jobs or j["job"] in args.jobs)]
    typed = []
    for ds in args.datasets:
        spec = SS.SPECS[ds]
        if not (ROOT / f"output/metric_ae/{ds}_ae.pt").is_file():
            print(f"{ds}: no output/metric_ae/{ds}_ae.pt, skipped"); typed.append(f"{LETTER[ds]} noAE"); continue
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
            typed.append(f"{LETTER[ds]} no rollouts"); continue
        print(f"== {ds}: {len(sets)} jobs", flush=True)
        res = SS.run(ds, rollouts=sets, cap=args.cap, splits=args.splits, node_budget=args.node_budget,
                     out=ROOT / "output/metric_ae/r19" / f"{ds}_scores", log=lambda *x: print(*x, flush=True))
        order = sorted(res["FE floor"])
        for gname, gs in SS.geometry_groups(ds, order).items():
            tag = LETTER[ds] + (gname[0] if ds == "eflow" else "")   # Ei / Ee for eflow interp / extrap
            md = lambda per, m: np.median([per[s][m] for s in gs if s in per])
            fl = res["FE floor"]
            typed.append(f"{tag} floor {md(fl, 'R'):.2f}/{md(fl, 'FD'):.2f}/{md(fl, 'W2'):.0f} n{len(gs)}")
            models = {}
            for job in sorted(sets):
                if any(s in res.get(job, {}) for s in gs):
                    models.setdefault(model_of(job), []).append(job)
            for m, lst in sorted(models.items()):
                typed.append(f"{tag} {m} " + " ".join(
                    f"{md(res[j], 'R'):.2f}/{md(res[j], 'FD'):.2f}/{md(res[j], 'W2'):.0f}" for j in lst))
    print("\n================ TYPE THIS BACK ================")
    print("r19 AE  R/FD/W2 per seed (s42 s43 s44), median over geometries; Ei/Ee = eflow interp/extrap")
    print("\n".join(typed))
    print("================================================")


if __name__ == "__main__":
    main()
