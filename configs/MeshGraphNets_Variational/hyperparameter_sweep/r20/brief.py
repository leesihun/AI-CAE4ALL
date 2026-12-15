#!/usr/bin/env python3
"""r20 (SAR on EllipseFlow, 5 seeds; three r19 Wing jobs): what each seed is doing and its scores so far, the lines to type back.

    python configs/MeshGraphNets_Variational/hyperparameter_sweep/r20/brief.py

r19's three SAR seeds come first. One line per seed: FD/res/W2 QoI interpolation | extrapolation, then per stage the
epochs, last loss (lowest loss), hours; UNFINISHED = that stage still trains. Reads only; standard library only.
"""
import importlib.util
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("r19_seeds", os.path.join(HERE, "..", "r19", "seeds.py"))
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

if __name__ == "__main__":
    st = os.path.join(S.R.REPO, "output", "b300_r20", "status")
    seeds = sorted(int(m.group(1)) for m in (re.match(r"config_train_eflow_sar_s(\d+)\.txt$", f) for f in os.listdir(HERE)) if m)
    jobs = [f"eflow_sar_s{s}" for s in seeds] + [f"hs_wing_vh_s{s}" for s in (42, 43, 44)]
    states = [(j, S.R.B.read_text(os.path.join(st, f"{j}.state")) or "not started") for j in jobs]
    alive = S.R.B.pid_alive(os.path.join(S.R.REPO, "output", "b300_r20", "run.pid"))
    if not alive:      # a state file outlives a stopped run
        states = [(s, v if v.startswith(("done", "FAILED", "not")) else "stopped") for s, v in states]
    print("r20 " + ("runs" if alive else "does not run") + ": " + ", ".join(f"{j} {v}" for j, v in states))
    print("==== TYPE THIS BACK ====")
    S.report("eflow", "sar")
    S.report("eflow", "sar", "r20", seeds)
    S.report("wing", "vh", "r20", run_rnd="r19", prefix="hs_")
    print("==== END ====")
