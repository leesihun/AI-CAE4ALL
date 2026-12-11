"""CalculiX static + linear-buckling deck and result parsers for the wing box.

Load: nodal forces ``loads`` = {node_row: (fx, fy, fz)}.  Until FLAAP exports real trim loads
(flaap-ab item D) ``elliptic_lift_loads`` supplies a PLACEHOLDER elliptic spanwise distribution.
Outputs: per-group max von Mises (``.dat`` element stress at integration points) and buckling factors.
"""
from __future__ import annotations
import re
from pathlib import Path
import numpy as np
from wingbox_param import WingBox, AL7075


def elliptic_lift_loads(wb: WingBox, total_force_n: float, chord_frac: float = 0.25):
    """PLACEHOLDER: elliptic spanwise lift (+z) spread over the lower-skin nodes of the box.

    Returns {node_row: (0, 0, fz)} summing to ``total_force_n``. Inertia relief is ignored.
    """
    NS, NC = wb.lay.n_span, wb.lay.n_chord
    n1 = (NS + 1) * (NC + 1)
    y = wb.nodes[:n1, 1].reshape(NS + 1, NC + 1)[:, 0]
    P = wb.lay.plan
    eta = (y - P["y_root"]) / (P["y_tip"] - P["y_root"])
    w = np.sqrt(np.clip(1 - eta ** 2, 0, None))
    w = w / w.sum()
    loads = {}
    for j in range(NS + 1):
        for i in range(NC + 1):
            loads[n1 + j * (NC + 1) + i] = (0.0, 0.0, total_force_n * w[j] / (NC + 1))
    return loads


def write_static_inp(wb: WingBox, t: dict, path, loads: dict, n_buckle: int = 3, mat=AL7075,
                     point_masses=None, nsm=None, kind: str = "static"):
    """Deck for one analysis (``kind``): ``"static"`` (``*STATIC``, stress print) or ``"buckle"``
    (``*BUCKLE`` with the load applied in the buckling step itself, so the factor multiplies that
    load; a separate run because a preload in a preceding ``*STATIC`` step is added to it)."""
    from wingbox_param import write_inp
    path = Path(path)
    write_inp(wb, t, path, nmodes=1, mat=mat, point_masses=point_masses, nsm=nsm)
    txt = path.read_text()
    txt = txt[:txt.index("*STEP")]                           # keep model, replace the step block
    cl = ["*CLOAD"] + [f"{int(n) + 1}, {d + 1}, {f[d]:.9g}" for n, f in loads.items() for d in range(3) if f[d] != 0.0]
    if kind == "static":
        L = ["*STEP", "*STATIC"] + cl + ["*EL PRINT, ELSET=EALL", "S", "*NODE FILE, OUTPUT=2D", "U", "*END STEP"]
    elif kind == "buckle":
        L = ["*STEP", "*BUCKLE", f"{n_buckle}"] + cl + ["*NODE FILE, OUTPUT=2D", "U", "*END STEP"]
    else:
        raise ValueError(kind)
    path.write_text(txt + "\n".join(L) + "\n")


def read_von_mises(dat: Path):
    """Max von Mises per element from the ``*EL PRINT, S`` table of the static step (first table)."""
    txt = Path(dat).read_text()
    k = txt.find("stresses")
    if k < 0:
        raise RuntimeError("no stress table in " + str(dat))
    vm = {}
    num = r"[-+]?\d+\.\d+[Ee][-+]\d+"
    for ln in txt[k:].splitlines()[1:]:
        m = re.match(rf"\s*(\d+)\s+(\d+)\s+({num})\s+({num})\s+({num})\s+({num})\s+({num})\s+({num})", ln)
        if m:
            e = int(m.group(1))
            sxx, syy, szz, sxy, sxz, syz = (float(m.group(g)) for g in range(3, 9))
            v = np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3 * (sxy ** 2 + sxz ** 2 + syz ** 2))
            vm[e] = max(vm.get(e, 0.0), float(v))
        elif vm and ln.strip() and not ln.strip().startswith(("element", "elem")):
            break
    return vm


def read_buckling_factors(dat: Path):
    txt = Path(dat).read_text()
    k = txt.find("B U C K L I N G")
    if k < 0:
        raise RuntimeError("no buckling table in " + str(dat))
    f = []
    for ln in txt[k:].splitlines()[1:]:
        m = re.match(r"\s*(\d+)\s+([-+\d.Ee]+)\s*$", ln)
        if m:
            f.append(float(m.group(2)))
        elif f and ln.strip():
            break
    return np.array(f)
