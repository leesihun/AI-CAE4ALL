"""Placeholder static sizing proxy: stress ratio and buckling factor vs thickness scale (elliptic load, no relief)."""
import os, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
import numpy as np
from wingbox_param import Layout, build_wingbox, baseline_thickness
from ccx_run import run_ccx
from ccx_static import elliptic_lift_loads, write_static_inp, read_von_mises, read_buckling_factors
from evaluate import MTOW, N_LIMIT, SIGMA_ALLOW
lay = Layout(n_span=48, n_chord=16, n_rib=20); wb = build_wingbox(lay); t0 = baseline_thickness(lay)
run = HERE / "runs" / "screen"; F = 0.5 * N_LIMIT * MTOW * 9.81; loads = elliptic_lift_loads(wb, F)
for s in [float(a) for a in sys.argv[1:]]:
    t = {g: v * s for g, v in t0.items()}
    a = run / f"st{int(s*100):03d}.inp"; write_static_inp(wb, t, a, loads, kind="static"); run_ccx(a)
    vm = max(read_von_mises(a.with_suffix(".dat")).values())
    b = run / f"bk{int(s*100):03d}.inp"; write_static_inp(wb, t, b, loads, n_buckle=3, kind="buckle"); run_ccx(b)
    bf = read_buckling_factors(b.with_suffix(".dat"))
    print(f"s={s:.2f} mass={wb.mass(t):6.0f}  vm_max/allow={vm/SIGMA_ALLOW:.2f}  buckle={np.round(bf,2)}", flush=True)
