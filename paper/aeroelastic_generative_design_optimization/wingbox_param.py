"""Parametric wing box (OML fixed, internal structure variable) -> CalculiX deck.

Design variables (consumed by ``build_wingbox``):
  continuous: thickness per group -- skin_up / skin_lo (NZS span zones x NZC chord zones),
              spar_f / spar_r (NZS span zones), rib_n (one value per rib)  -> dict ``t``
  discrete  : n_rib (rib count), spar_f / spar_r chord fractions
Planform numbers are APPROXIMATE uCRM-9-like values, NOT the Brooks et al. (2018) mesh;
replace PLAN (or read the public BDF) once the real geometry is available.
Axes: x downstream, y span, z up; SI units (m, kg, s, Pa) -- CalculiX is unit-less, so SI throughout.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

PLAN = dict(
    y_root=3.0, y_kink=10.9, y_tip=29.38,
    c_root=11.0, c_kink=8.4, c_tip=2.7,
    xle_root=20.0, sweep_le_deg=37.0,
    tc_root=0.14, tc_tip=0.10,
    dihedral_deg=5.0,
)
AL7075 = dict(E=71.7e9, nu=0.33, rho=2810.0)


def oml(y, P=PLAN):
    """LE x, chord, z-centre and OML thickness at span station(s) y."""
    y = np.asarray(y, float)
    c = np.interp(y, [P["y_root"], P["y_kink"], P["y_tip"]], [P["c_root"], P["c_kink"], P["c_tip"]])
    xle = P["xle_root"] + (y - P["y_root"]) * np.tan(np.radians(P["sweep_le_deg"]))
    zc = (y - P["y_root"]) * np.tan(np.radians(P["dihedral_deg"]))
    tc = np.interp(y, [P["y_root"], P["y_tip"]], [P["tc_root"], P["tc_tip"]])
    return xle, c, zc, tc * c


@dataclass
class Layout:
    n_span: int = 24
    n_chord: int = 8
    n_rib: int = 20
    spar_f: float = 0.15
    spar_r: float = 0.65
    nzs: int = 6
    nzc: int = 2
    plan: dict = field(default_factory=lambda: dict(PLAN))

    def group_names(self):
        g = []
        for s in ("skin_up", "skin_lo"):
            g += [f"{s}_{k}_{m}" for k in range(self.nzs) for m in range(self.nzc)]
        g += [f"spar_f_{k}" for k in range(self.nzs)] + [f"spar_r_{k}" for k in range(self.nzs)]
        g += [f"rib_{n}" for n in range(self.n_rib)]
        return g


@dataclass
class WingBox:
    nodes: np.ndarray            # (N,3)
    groups: dict                 # name -> (ne,4) int array, 0-based node rows
    root: np.ndarray             # 0-based node rows clamped
    lay: Layout

    def element_areas(self, name):
        q = self.groups[name]
        X = self.nodes
        return 0.5 * np.linalg.norm(np.cross(X[q[:, 2]] - X[q[:, 0]], X[q[:, 3]] - X[q[:, 1]]), axis=1)

    def mass(self, t, rho=AL7075["rho"]):
        return float(sum(rho * t[g] * self.element_areas(g).sum() for g in self.groups))


def build_wingbox(lay: Layout) -> WingBox:
    P, NS, NC = lay.plan, lay.n_span, lay.n_chord
    y = np.linspace(P["y_root"], P["y_tip"], NS + 1)
    xle, c, zc, h = oml(y, P)
    xf, xr = xle[:, None] + c[:, None] * lay.spar_f, xle[:, None] + c[:, None] * lay.spar_r
    X = xf + (xr - xf) * np.linspace(0.0, 1.0, NC + 1)[None, :]
    frac = (X - xle[:, None]) / c[:, None]
    hz = 0.9 * h[:, None] * (1.0 - 1.6 * (frac - 0.40) ** 2)       # airfoil-like thickness distribution
    Y = np.repeat(y[:, None], NC + 1, axis=1)
    Zu, Zl = zc[:, None] + 0.5 * hz, zc[:, None] - 0.5 * hz
    up = np.arange((NS + 1) * (NC + 1)).reshape(NS + 1, NC + 1)
    lo = up + (NS + 1) * (NC + 1)
    nodes = np.vstack([np.c_[X.ravel(), Y.ravel(), Zu.ravel()], np.c_[X.ravel(), Y.ravel(), Zl.ravel()]])

    zs = lambda j: np.minimum(j * lay.nzs // NS, lay.nzs - 1)
    zc_ = lambda i: np.minimum(i * lay.nzc // NC, lay.nzc - 1)
    groups = {}
    j, i = np.meshgrid(np.arange(NS), np.arange(NC), indexing="ij")
    j, i = j.ravel(), i.ravel()
    for side, nid in (("skin_up", up), ("skin_lo", lo)):
        q = np.stack([nid[j, i], nid[j + 1, i], nid[j + 1, i + 1], nid[j, i + 1]], -1)
        for k in range(lay.nzs):
            for m in range(lay.nzc):
                sel = (zs(j) == k) & (zc_(i) == m)
                if sel.any():
                    groups[f"{side}_{k}_{m}"] = q[sel]
    jj = np.arange(NS)
    for nm, ic in (("spar_f", 0), ("spar_r", NC)):
        q = np.stack([up[jj, ic], up[jj + 1, ic], lo[jj + 1, ic], lo[jj, ic]], -1)
        for k in range(lay.nzs):
            sel = zs(jj) == k
            if sel.any():
                groups[f"{nm}_{k}"] = q[sel]
    ii = np.arange(NC)
    for n, jr in enumerate(np.unique(np.round(np.linspace(0, NS, lay.n_rib)).astype(int))):
        groups[f"rib_{n}"] = np.stack([up[jr, ii], up[jr, ii + 1], lo[jr, ii + 1], lo[jr, ii]], -1)
    return WingBox(nodes, groups, np.concatenate([up[0], lo[0]]), lay)


def element_ranges(wb: WingBox):
    """group -> (first, last) 1-based shell element id in the deck written by ``write_inp``."""
    out, e = {}, 1
    for g, q in wb.groups.items():
        out[g] = (e, e + len(q) - 1)
        e += len(q)
    return out


def baseline_thickness(lay: Layout, skin=0.012, spar=0.010, rib=0.004, taper=0.5):
    t = {}
    for g in lay.group_names():
        k = int(g.split("_")[2]) if g.startswith(("skin", "spar")) else 0
        base = skin if g.startswith("skin") else spar if g.startswith("spar") else rib
        t[g] = base if g.startswith("rib") else base * (1 - (1 - taper) * k / max(lay.nzs - 1, 1))
    return t


def write_inp(wb: WingBox, t: dict, path, nmodes=6, mat=AL7075, point_masses=None, nsm=None):
    """CalculiX deck: S4 shells per group, root clamped, ``*FREQUENCY`` step.

    point_masses: list of (node_row, mass_kg) -> ``*MASS`` elements (type MASS).
    nsm: dict group -> non-structural mass per area [kg/m^2] (``*NONSTRUCTURAL MASS``).
    """
    L = ["*NODE, NSET=NALL"]
    L += [f"{k + 1}, {x:.9g}, {y:.9g}, {z:.9g}" for k, (x, y, z) in enumerate(wb.nodes)]
    eid = 1
    for g, q in wb.groups.items():
        L.append(f"*ELEMENT, TYPE=S4, ELSET={g}")
        for row in q:
            L.append(f"{eid}, " + ", ".join(str(int(n) + 1) for n in row))
            eid += 1
    names = list(wb.groups)
    L.append("*ELSET, ELSET=EALL")
    L += [", ".join(names[k:k + 6]) for k in range(0, len(names), 6)]
    if point_masses:
        for n, (node, m) in enumerate(point_masses):
            L.append(f"*ELEMENT, TYPE=MASS, ELSET=PM{n}")
            L.append(f"{eid}, {int(node) + 1}")
            L += [f"*MASS, ELSET=PM{n}", f"{m:.9g}"]
            eid += 1
    L += [f"*MATERIAL, NAME=AL", f"*ELASTIC", f"{mat['E']:.9g}, {mat['nu']:.9g}", f"*DENSITY", f"{mat['rho']:.9g}"]
    nsm = nsm or {}
    for g in wb.groups:
        if g in nsm:       # smeared non-structural mass: effective density rho + m_area / t (mesh independent)
            L += [f"*MATERIAL, NAME=AL_{g}", "*ELASTIC", f"{mat['E']:.9g}, {mat['nu']:.9g}", "*DENSITY",
                  f"{mat['rho'] + nsm[g] / t[g]:.9g}",
                  f"*SHELL SECTION, ELSET={g}, MATERIAL=AL_{g}", f"{t[g]:.9g}"]
        else:
            L += [f"*SHELL SECTION, ELSET={g}, MATERIAL=AL", f"{t[g]:.9g}"]
    L.append("*NSET, NSET=ROOT")
    L += [", ".join(str(int(n) + 1) for n in wb.root[k:k + 8]) for k in range(0, len(wb.root), 8)]
    L += ["*BOUNDARY", "ROOT, 1, 6", "*STEP", f"*FREQUENCY, STORAGE=YES", f"{nmodes}",
          "*NODE FILE, OUTPUT=2D", "U", "*END STEP"]
    from pathlib import Path
    Path(path).write_text("\n".join(L) + "\n")
