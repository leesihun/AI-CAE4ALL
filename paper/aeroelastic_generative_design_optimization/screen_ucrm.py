"""uCRM-9 (Coarse) flutter/divergence screening vs panel-thickness scale, FLAAP FE + FLAAP B (DLM).

All PSHELL thicknesses are multiplied by s (membrane ~ s, bending ~ s^3 because the MID2 factor 12I/T^3 is kept,
transverse shear ~ s, mass ~ s). External masses (fuel / engine / LE-TE) are unchanged.
Margin = V_flutter_EAS / (1.15 * EAS_env) - 1, DLM only (not Mach matched). Envelope is a PLACEHOLDER assumption.

usage: python screen_ucrm.py 1.0 0.8 0.6 0.5 ...   (fuel cases: full and 20 %)
"""
import os, sys, time, copy, json
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, r"C:\Users\Lee\Desktop\Huni\FLAAP")
try:
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception:
    pass
import numpy as np
import flaap.io.nastran_fe as nf
from flaap.margin import FlutterMarginAnalyzer

FEM = HERE / "ucrm_raw" / "x" / "uCRM9" / "Mesh" / "Coarse" / "FEM"
RUN = HERE / "runs" / "ucrm"
RUN.mkdir(parents=True, exist_ok=True)
NM = 10
ENV = [(11277.6, 0.85, 133.95)]          # cruise corner (as flaap-ab); extend with more corners if wanted


def write_run_deck(fuel):
    src = (FEM / "run_uCRM-9_modal_coarse.bdf").read_text()
    for ln in src.splitlines():
        if ln.startswith("INCLUDE") and "fuel_mass" in ln:
            src = src.replace(ln, f"INCLUDE 'uCRM-9_fuel_mass_{fuel}_coarse.bdf'")
    src = src.replace("INCLUDE '", f"INCLUDE '{FEM.as_posix()}/")
    p = RUN / f"run_{fuel}.bdf"
    p.write_text(src)
    return p


def modal_of(deck, s, path):
    d = copy.deepcopy(deck)
    for p in d.pshell.values():
        p["t"] *= s
    orig = nf.build_nastran_fe
    nf.build_nastran_fe = lambda p_, **kw: orig(d, **kw)
    try:
        mm, fe = nf.fe_modal_model(str(path), nmodes=NM)
    finally:
        nf.build_nastran_fe = orig
    return mm, fe


def main(scales):
    out = {}
    decks = {}
    ans = {}
    for fuel in ("full", "20_percent"):
        p = write_run_deck(fuel)
        decks[fuel] = (nf.read_fe_deck(str(p)), p)
    cfg = {
        "structure": "nastran", "structure_file": str(decks["full"][1]), "units": "si", "nmodes": NM,
        "surface1": "plate, 23.07, 0.0, 4.4, 13.46, 31.12, 10.87, 4.4, 7.26, 8, 12",
        "surface2": "plate, 31.12, 10.87, 4.4, 7.26, 45.10, 29.38, 4.4, 2.73, 8, 20",
        "symmetry": "symmetric", "spline_scope": "surface", "spline_nodes": 250,
        "mach": 0.85, "kmax": 1.5, "nk": 16,
    }
    an = FlutterMarginAnalyzer.from_config(cfg, base=str(RUN))
    for s in scales:
        for fuel in ("full", "20_percent"):
            t0 = time.perf_counter()
            deck, path = decks[fuel]
            mm, fe = modal_of(deck, s, path)
            ms = fe.mass_summary()
            r = an.evaluate(ENV, modal=mm, vmax_factor=8.0, npts=40)
            row = dict(s=s, fuel=fuel, shell_mass=ms["shell"], total_mass=ms["mass"], f=[float(x) for x in mm.freq_hz[:4]],
                       Vf=r.get("V_flutter_eas"), ff=r.get("f_flutter_hz"), VD=r.get("V_divergence_eas"),
                       margin=r.get("flutter_margin"), div_margin=r.get("divergence_margin"),
                       mode=r["per_point"][0].get("flutter_mode"),
                       wall=time.perf_counter() - t0)
            out[f"{s}_{fuel}"] = row
            print(json.dumps(row, default=float), flush=True)
            (RUN / "screen_ucrm.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main([float(x) for x in sys.argv[1:]] or [1.0])
