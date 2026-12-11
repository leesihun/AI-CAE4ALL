"""Empty structure (no fuel/engine): ccx (S4 -> C3D8I) vs FLAAP MITC4 shell FE over mesh refinement."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, r"C:\Users\Lee\Desktop\Huni\FLAAP")
import numpy as np
from wingbox_param import Layout, build_wingbox, baseline_thickness, write_inp
from ccx_run import run_ccx, read_frequencies
from flaap.structures.fem import FEMesh
from flaap.structures.geometry_modal import geometry_modal

run = HERE / "runs" / "conv2"
run.mkdir(parents=True, exist_ok=True)
for ns, nc in ((24, 8), (48, 16), (96, 32)):
    lay = Layout(n_span=ns, n_chord=nc, n_rib=20)
    wb = build_wingbox(lay)
    t = baseline_thickness(lay)
    inp = run / f"e{ns}x{nc}.inp"
    write_inp(wb, t, inp, nmodes=6)
    run_ccx(inp)
    fc = read_frequencies(inp.with_suffix(".dat"))
    m = FEMesh(wb.nodes, name="wb")
    for g, q in wb.groups.items():
        m.add("quad4", q, "aluminium_7075", t[g], name=g)
    ff = geometry_modal(None, 6, mesh=m, clamp=wb.root).modal.freq_hz[:6]
    print(f"{ns}x{nc}  ccx   {np.round(fc, 3)}\n{ns}x{nc}  FLAAP {np.round(ff, 3)}")
