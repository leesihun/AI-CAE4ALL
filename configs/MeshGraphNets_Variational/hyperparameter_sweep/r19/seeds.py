#!/usr/bin/env python3
"""One model's scores seed by seed, with how each seed's training ended: is one seed broken?

    python configs/MeshGraphNets_Variational/hyperparameter_sweep/r19/seeds.py              (eflow sar)
    python configs/MeshGraphNets_Variational/hyperparameter_sweep/r19/seeds.py wing ldgn

Reads only output/metric_pca/r19/<dataset>_scores.json and the epoch logs of output/b300_r19/<job>/; starts
nothing, writes nothing, standard library only. One line per seed, to type back:

    s42 4.1/4.5/80|5.3/5.6/96 vae 812e 2.1e-04(2.0e-04) 9h sar 344e 1.2e-02(1.1e-02) 30h

FD / res / W2 QoI as in brief.py (first | second group), then per training stage: epochs, last training loss
(lowest loss of the run), hours, and R<n> when it was resumed n times. A last loss far above the lowest one, or
far fewer epochs than the other seeds, marks a training that went wrong: these methods keep the last weights.
"""
import glob
import importlib.util
import os
import re
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("r19_brief", os.path.join(HERE, "brief.py"))
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

FAILED = 2      # a seed failed when its FD (first group) exceeds twice the median seed's; fixed 2026-12-16, before r20 ran
EPOCH = re.compile(r"Elapsed:\s*([\d.]+)s\s+Epoch\s+(\d+)\s+Train\s+(\S+)")


def stages(run_dir):
    """The epoch logs train_<stage>.log of a run -> one text per stage, in training order."""
    out = []
    for p in sorted(glob.glob(os.path.join(run_dir, "train*.log")), key=lambda p: ("vae" not in os.path.basename(p), p)):
        with open(p, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        rows = [(float(t), int(e), float(v)) for t, e, v in EPOCH.findall(text)]
        if not rows:      # MGN-V writes its losses differently: epochs and hours only
            rows = re.findall(r"Elapsed:\s*([\d.]+)s\s+Epoch\s+(\d+)", text)
            if rows:
                out.append(f"{int(rows[-1][1]) + 1}e {float(rows[-1][0]) / 3600:.0f}h")
            continue
        name = os.path.basename(p)[len("train"):-len(".log")].strip("_") or "train"
        t, e, last = rows[-1]
        low = min((v for _, _, v in rows if v == v), default=float("nan"))
        resumed = len(re.findall(r"^==== Resume", text, re.M))
        out.append(f"{name} {e + 1}e {last:.1e}({low:.1e}) {t / 3600:.0f}h" + (f" R{resumed}" if resumed else "")
                   + ("" if "finished" in text else " UNFINISHED"))
    return out


def report(ds, model, rnd=None, seeds=(42, 43, 44), run_rnd=None, prefix=""):
    """Prints one line per seed and, when three or more are scored, mean ~ sd over all and without a failed one. rnd: the round that scored them (r20),
    run_rnd: the one whose output/ holds the runs, prefix: of the job names (hs_)."""
    tab = {"shell": "S", "eflow": "E", "wing": "W"}.get(ds)
    if tab is None:
        raise SystemExit("usage: seeds.py [shell | eflow | wing] [model]")
    rnd = rnd or R.ROUND
    p = os.path.join(os.path.dirname(R.SCORE_ROOT), rnd, f"{ds}_scores.json")
    res = ((R.B.load_json(p) if os.path.isfile(p) else None) or {}).get("res") or {}
    fmt = lambda v: "|".join("/".join(R.num(x) for x in v[i:i + 3]) for i in range(0, len(v), 3))
    print(f"{rnd} {prefix}{ds} {model}" + ("" if res else "   (no scores yet)"))
    rows = []
    for seed in seeds:
        run = f"{prefix}{ds}_{model}_s{seed}"
        geo = res.get(("fields_" if ds == "shell" else "") + run)
        vals = [v for g in R.GROUPS[tab] for v in R.group_values(geo, g)] if geo else None
        if vals:
            rows.append((seed, vals))
        print(" ".join([f"s{seed}", fmt(vals) if vals else "-"]
                       + stages(os.path.join(R.REPO, "output", f"b300_{run_rnd or rnd}", run))))
    if len(rows) < 3:
        return
    mid = R.median([v[0] for _, v in rows])
    failed = [s for s, v in rows if R.B.bad(v[0]) or v[0] > FAILED * mid]
    for label, use in (("all", rows), ("without " + ",".join(f"s{s}" for s in failed), [r for r in rows if r[0] not in failed])):
        if label == "all" or failed:
            cols = list(zip(*(v for _, v in use)))
            print(f"{label} ({len(use)} seeds): {fmt([st.mean(c) for c in cols])}"
                  + (f"~{fmt([st.stdev(c) for c in cols])}" if len(use) > 1 else ""))


def main():
    ds, model = (sys.argv[1:] + ["eflow", "sar"][len(sys.argv) - 1:])[:2]
    print("==== TYPE THIS BACK ====")
    report(ds, model)
    print("==== END ====")


if __name__ == "__main__":
    main()
