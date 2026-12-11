"""One design -> mass, modal, stress, buckling (CalculiX) [+ flutter margin via FLAAP when available].

Fuel / engine numbers are PLACEHOLDERS (uCRM-9-like order of magnitude), not the published mass cases.
Static loads are the elliptic PLACEHOLDER of ccx_static.py until FLAAP exports trim loads.
"""
from __future__ import annotations
import sys, time
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from wingbox_param import Layout, WingBox, build_wingbox, baseline_thickness, element_ranges, write_inp
from ccx_run import run_ccx, read_frequencies
from ccx_static import elliptic_lift_loads, write_static_inp, read_von_mises, read_buckling_factors

MTOW = 297_000.0            # kg, uCRM-9-like (placeholder)
N_LIMIT = 2.5
SIGMA_ALLOW = 450e6         # Pa, Al7075-T6 yield-order allowable (placeholder; no safety factor applied)
FUEL_HALF_WING = 20_000.0   # kg per half wing at full tanks (placeholder)
ENGINE_MASS = 6_000.0       # kg per engine (placeholder)
ENGINE_ETA = 0.34


def mass_case(wb: WingBox, fuel_frac: float):
    """(point_masses, nsm) for a fuel level.

    Fuel is SMEARED into the density of the lower-skin groups whose span-zone centre is inboard of
    eta 0.85 (nsm [kg/m^2] -> effective density in ``write_inp``): mesh independent and free of the
    artificial local panel modes that point masses on skin nodes create. The engine is a point mass
    spread over the lower-skin nodes of the rib nearest ENGINE_ETA."""
    lay = wb.lay
    P = lay.plan
    NS, NC = lay.n_span, lay.n_chord
    n1 = (NS + 1) * (NC + 1)
    y = wb.nodes[:n1, 1].reshape(NS + 1, NC + 1)[:, 0]
    eta = (y - P["y_root"]) / (P["y_tip"] - P["y_root"])
    lo = [g for g in wb.groups if g.startswith("skin_lo")]
    tank = [g for g in lo if (wb.nodes[wb.groups[g]][:, :, 1].mean() - P["y_root"]) / (P["y_tip"] - P["y_root"]) < 0.85]
    area = sum(wb.element_areas(g).sum() for g in tank)
    nsm = {g: fuel_frac * FUEL_HALF_WING / area for g in tank} if fuel_frac > 0 else None
    jr = int(np.argmin(abs(eta - ENGINE_ETA)))
    nodes = [n1 + jr * (NC + 1) + i for i in range(NC + 1)]
    pm = [(n, ENGINE_MASS / len(nodes)) for n in nodes]
    return pm, nsm


def evaluate(lay: Layout, t: dict, run_dir: Path, tag: str = "d", fuel_cases=(1.0, 0.0), flutter=None):
    """Returns dict(mass, f_empty/f_full [Hz], vm_max, buckle, wall, flutter...)."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    wb = build_wingbox(lay)
    out = dict(mass_structure=wb.mass(t))
    t0 = time.perf_counter()
    for name, fr in (("full", fuel_cases[0]), ("empty", fuel_cases[1])):
        pm, nsm = mass_case(wb, fr)
        inp = run_dir / f"{tag}_modal_{name}.inp"
        write_inp(wb, t, inp, nmodes=6, point_masses=pm, nsm=nsm)
        run_ccx(inp)
        out[f"f_{name}"] = read_frequencies(inp.with_suffix(".dat"))
    F = 0.5 * N_LIMIT * MTOW * 9.81
    loads = elliptic_lift_loads(wb, F)
    pm, nsm = mass_case(wb, 0.5)
    inp = run_dir / f"{tag}_static.inp"
    write_static_inp(wb, t, inp, loads, kind="static")
    run_ccx(inp)
    vm = read_von_mises(inp.with_suffix(".dat"))
    out["vm_max"] = max(vm.values())
    out["stress_ratio"] = out["vm_max"] / SIGMA_ALLOW
    inp = run_dir / f"{tag}_buckle.inp"
    write_static_inp(wb, t, inp, loads, n_buckle=3, kind="buckle")
    run_ccx(inp)
    out["buckle"] = read_buckling_factors(inp.with_suffix(".dat"))
    out["wall_ccx"] = time.perf_counter() - t0
    if flutter is not None:                       # callable(frd_path, ...) provided by FLAAP (item B)
        out["flutter"] = flutter(run_dir / f"{tag}_modal_full.frd")
    return out


if __name__ == "__main__":
    lay = Layout()
    t = baseline_thickness(lay)
    r = evaluate(lay, t, Path(__file__).parent / "runs" / "eval0")
    for k, v in r.items():
        print(k, np.round(v, 3) if isinstance(v, np.ndarray) else v)
