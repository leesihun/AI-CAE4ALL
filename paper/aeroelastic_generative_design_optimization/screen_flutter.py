"""Go/no-go screening: scale all thicknesses by s, ccx modal (fuel full / empty) -> FLAAP flutter margin.
Reports structural mass vs margin; the question is whether flutter/divergence becomes active at a mass
>= the statically sized mass (placeholder static sizing: stress ratio 1 of ccx_static, see evaluate.py)."""
import os, sys
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, r"C:\Users\Lee\Desktop\Huni\FLAAP")
import numpy as np
from wingbox_param import Layout, build_wingbox, baseline_thickness, write_inp
from ccx_run import run_ccx, read_frequencies
from evaluate import mass_case
from flaap.margin import FlutterMarginAnalyzer
from flaap.io.calculix import read_calculix_modal

NS, NC = 48, 16
SCALES = [float(a) for a in sys.argv[1:]] or [1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12]
ENV = [(0, 0.40, 160), (6000, 0.60, 160), (10000, 0.70, 140)]
run = HERE / "runs" / "screen"; run.mkdir(parents=True, exist_ok=True)
lay = Layout(n_span=NS, n_chord=NC, n_rib=20)
wb = build_wingbox(lay)
t0 = baseline_thickness(lay)
an = None
for s in SCALES:
    t = {g: v * s for g, v in t0.items()}
    for fuel in (1.0, 0.0):
        tag = f"s{int(s*100):03d}_{'full' if fuel else 'empty'}"
        inp = run / f"{tag}.inp"
        pm, nsm = mass_case(wb, fuel)
        write_inp(wb, t, inp, nmodes=6, point_masses=pm, nsm=nsm)
        run_ccx(inp)
        if an is None:
            cfg = {"structure": "calculix", "structure_file": str(inp.with_suffix(".frd")), "bulk_file": str(inp),
                   "nmodes": 6, "mach": 0.5, "kmax": 1.5, "nk": 16}
            an = FlutterMarginAnalyzer.from_config(cfg, base=str(run))
        modal = read_calculix_modal(str(inp.with_suffix(".frd")), deck=str(inp), nmodes=6)
        r = an.evaluate(ENV, modal=modal, vmax_factor=8.0, npts=40)
        f = read_frequencies(inp.with_suffix(".dat"))
        print(f"s={s:.2f} {('full ' if fuel else 'empty')} mass={wb.mass(t):7.0f} kg  f1-3={np.round(f[:3],2)}  "
              f"Vf={r['V_flutter_eas']} f_fl={r['f_flutter_hz']} VD={r['V_divergence_eas']:.3g} "
              f"margin={r['flutter_margin']:.2f} bound={r['flutter_margin_is_bound']} t={r['timing']['total']:.1f}s", flush=True)
