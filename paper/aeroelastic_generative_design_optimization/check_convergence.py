"""Mesh-convergence of the ccx modal result (S4 shells expand to C3D8I in ccx 2.17; coarse meshes
can over-stiffen torsion). Baseline thickness, fuel full, engine on."""
import sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import numpy as np
from wingbox_param import Layout, build_wingbox, baseline_thickness, write_inp
from ccx_run import run_ccx, read_frequencies
from evaluate import mass_case

run = HERE / "runs" / "conv"
run.mkdir(parents=True, exist_ok=True)
for ns, nc, nr in ((24, 8, 20), (48, 16, 20), (96, 32, 20)):
    lay = Layout(n_span=ns, n_chord=nc, n_rib=nr)
    wb = build_wingbox(lay)
    t = baseline_thickness(lay)
    pm, nsm = mass_case(wb, 1.0)
    inp = run / f"c{ns}x{nc}.inp"
    write_inp(wb, t, inp, nmodes=6, point_masses=pm, nsm=nsm)
    wall, _ = run_ccx(inp)
    print(f"{ns}x{nc} ribs {nr}: nodes {len(wb.nodes)} mass {wb.mass(t):.0f}  "
          f"f={np.round(read_frequencies(inp.with_suffix('.dat')), 3)}  {wall:.1f}s")
