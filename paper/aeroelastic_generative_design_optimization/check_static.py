"""Static + buckling smoke test with a PLACEHOLDER elliptic 2.5 g load (half wing, MTOW ~297 t assumed)."""
import sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import numpy as np
from wingbox_param import Layout, build_wingbox, baseline_thickness, element_ranges
from ccx_static import elliptic_lift_loads, write_static_inp, read_von_mises, read_buckling_factors
from ccx_run import run_ccx

lay = Layout()
wb = build_wingbox(lay)
t = baseline_thickness(lay)
run = HERE / "runs" / "static"
run.mkdir(parents=True, exist_ok=True)
F = 0.5 * 2.5 * 297000 * 9.81
inp = run / "wb_static.inp"
write_static_inp(wb, t, inp, elliptic_lift_loads(wb, F), n_buckle=3)
wall, tail = run_ccx(inp)
print(f"ccx wall {wall:.1f}s; mass {wb.mass(t):.0f} kg")
dat = inp.with_suffix(".dat")
try:
    vm = read_von_mises(dat)
    rng = element_ranges(wb)
    worst = {g: max(vm.get(e, 0.0) for e in range(a, b + 1)) for g, (a, b) in rng.items()}
    top = sorted(worst.items(), key=lambda kv: -kv[1])[:6]
    print("max vM [MPa] per group (top 6):", [(g, round(v / 1e6, 1)) for g, v in top])
    print("overall max vM [MPa]:", round(max(vm.values()) / 1e6, 1), " elements:", len(vm))
except Exception as ex:
    print("stress parse failed:", ex)
try:
    print("buckling factors:", read_buckling_factors(dat))
except Exception as ex:
    print("buckling parse failed:", ex)
inp_b = run / "wb_buckle.inp"
write_static_inp(wb, t, inp_b, elliptic_lift_loads(wb, F), n_buckle=3, kind="buckle")
wall_b, tail_b = run_ccx(inp_b)
try:
    print(f"buckle run {wall_b:.1f}s factors (separate run):", read_buckling_factors(inp_b.with_suffix(".dat")))
except Exception as ex:
    print("buckling parse failed:", ex, tail_b[-300:])
