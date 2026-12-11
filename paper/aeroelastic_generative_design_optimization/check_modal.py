"""Modal sanity check: CalculiX vs FLAAP's own shell FE on the same parametric wing box."""
import sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import numpy as np
from wingbox_param import Layout, build_wingbox, baseline_thickness, write_inp
from ccx_run import run_ccx, read_frequencies

lay = Layout()
wb = build_wingbox(lay)
run = HERE / "runs" / "check"
run.mkdir(parents=True, exist_ok=True)
for sc in (1.0, 0.5):
    t0 = baseline_thickness(lay)
    t = {g: v * (sc if g.startswith(("skin", "spar")) else 1.0) for g, v in t0.items()}
    inp = run / f"wb_s{int(sc*100)}.inp"
    write_inp(wb, t, inp, nmodes=6)
    wall, tail = run_ccx(inp)
    f = read_frequencies(inp.with_suffix(".dat"))
    print(f"scale {sc}: mass {wb.mass(t):8.1f} kg  ccx f[Hz]={np.round(f,3)}  wall {wall:.1f}s")

if "--flaap" in sys.argv:        # FLAAP's own FE for comparison (no bytecode written)
    sys.path.insert(0, r"C:\Users\Lee\Desktop\Huni\FLAAP")
    from flaap.structures.fem import FEMesh
    from flaap.structures.geometry_modal import geometry_modal
    for sc in (1.0, 0.5):
        t0 = baseline_thickness(lay)
        t = {g: v * (sc if g.startswith(("skin", "spar")) else 1.0) for g, v in t0.items()}
        m = FEMesh(wb.nodes, name="wb")
        for g, q in wb.groups.items():
            m.add("quad4", q, "aluminium_7075", t[g], name=g)
        r = geometry_modal(None, 6, mesh=m, clamp=wb.root)
        print(f"scale {sc}: FLAAP mass {r.info['mass']:8.1f}  f[Hz]={np.round(r.modal.freq_hz[:6],3)}")
