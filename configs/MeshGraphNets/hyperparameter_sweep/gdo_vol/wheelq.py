#!/usr/bin/env python3
"""Wheel quantities of the gdo sweep from nodal fields on a tetrahedral graph (numpy only).

A copy of the surrogate-side measures of the GDO paper's DeepWheel scripts (wheel_graphs.py and
wheel_vol_graphs.vol_metrics, paper/generative_design_optimization), so that the B300 node, which has no
paper folder, computes the same numbers. Same face rules and thresholds as the FEA boundary conditions
(wheel_fea.bc_and_loads); rim frame in mm, z = axle, the bounding-box centre at the origin.

    metrics(X, T, fields) -> dict(dR_mm, compC_J, vm999R, vm999C)
      X [n, 3] node coordinates (mm), T [m, 4] tetrahedra, fields [8, n] = uR_xyz, uC_xyz (mm), vm_R, vm_C (MPa)
      dR_mm   radial-load deflection: cosine-weighted mean u_y over the rim surface (r > 200 mm) in the bottom
              +-40 deg arc (does not depend on the mesh, unlike the radial compliance on a graph)
      compC_J cornering compliance: sum of the nodal cornering forces (2.5 kN*m on the inboard rim end) times u_C
      vm999R, vm999C volume-weighted nodal von Mises p99.9 per load case (13.5 kN / 2.5 kN*m, as solved)
"""
import numpy as np

R_HUB, HALF_ARC = 70.0, np.deg2rad(40.0)


def tet_volumes(X, T):
    a, b, c, d = (X[T[:, k]] for k in range(4))
    return np.abs(np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)) / 6.0


def node_volume(X, T):
    nv = np.zeros(len(X))
    np.add.at(nv, T.ravel(), np.repeat(tet_volumes(X, T) / 4.0, 4))
    return nv


def wpct(v, w, q):
    """Weighted percentile (q in [0, 1]): the value below which a fraction q of the weight lies."""
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return float(v[o][min(np.searchsorted(cw, q * cw[-1]), len(v) - 1)])


def boundary_faces(T):
    tri = T[:, [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]].reshape(-1, 3).astype(np.int64)
    s = np.sort(tri, axis=1)
    n = int(T.max()) + 1
    key = (s[:, 0] * n + s[:, 1]) * n + s[:, 2]
    _, first, count = np.unique(key, return_index=True, return_counts=True)
    return tri[first[count == 1]]


def outward(V, F):
    """Flip all faces if the surface encloses negative volume (normals must point out of the material)."""
    P = V[F]
    vol = np.einsum("ij,ij->i", P[:, 0], np.cross(P[:, 1], P[:, 2])).sum() / 6.0
    return F if vol > 0 else F[:, ::-1].copy()


def face_geometry(V, F):
    P = V[F]
    cen = P.mean(1)
    nrm = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    area = 0.5 * np.linalg.norm(nrm, axis=1)
    nrm = nrm / np.maximum(2 * area, 1e-300)[:, None]
    return cen, nrm, area


def wheel_face_weights(cen, nrm, area):
    """The face selection of wheel_fea.bc_and_loads (same thresholds), for any outward surface mesh."""
    r_c = np.hypot(cen[:, 0], cen[:, 1])
    hub_sel = (r_c > 35) & (r_c < 75)
    z_hub = float(np.percentile(cen[hub_sel, 2], 0.5))
    fix = (nrm[:, 2] < -0.9) & (np.abs(cen[:, 2] - z_hub) < 1.5) & (r_c <= R_HUB)
    er = np.c_[cen[:, 0], cen[:, 1], np.zeros(len(cen))] / np.maximum(r_c, 1e-9)[:, None]
    nr = np.einsum("ij,ij->i", nrm, er)
    az = np.abs(cen[:, 2])
    w_seat = (np.clip((az - 80.0) / 2.0, 0, 1) * np.clip((97.0 - az) / 2.0, 0, 1)
              * np.clip((nr - 0.6) / 0.2, 0, 1) * ((r_c > 224) & (r_c < 238)))
    phi = np.arctan2(cen[:, 1], cen[:, 0])
    dphi = np.abs(np.angle(np.exp(1j * (phi + np.pi / 2))))
    wR = np.where(dphi <= HALF_ARC, np.cos(np.pi / 2 * dphi / HALF_ARC), 0.0) * area * w_seat
    w_end = np.clip((-nrm[:, 2] - 0.7) / 0.2, 0, 1) * (cen[:, 2] < -104) * (r_c >= 226)
    return fix, wR, w_end * area, er, z_hub


def cornering_forces(V, F, m_corner=2.5e6):
    """Nodal forces (N) of the cornering load case: axial traction linear in y on the inboard rim end,
    moment m_corner (N*mm) about x, zero net force."""
    cen, nrm, area = face_geometry(V, F)
    _, _, wC, _, _ = wheel_face_weights(cen, nrm, area)
    ybar = (wC * cen[:, 1]).sum() / max(wC.sum(), 1e-300)
    q = wC * (cen[:, 1] - ybar)
    fz = m_corner * q / max((q * (cen[:, 1] - ybar)).sum(), 1e-300)
    fC = np.zeros_like(V)
    np.add.at(fC[:, 2], F.ravel(), np.repeat(fz / 3.0, 3))
    return fC


def node_area(V, F):
    _, _, area = face_geometry(V, F)
    a = np.zeros(len(V))
    np.add.at(a, F.ravel(), np.repeat(area / 3.0, 3))
    return a


def radial_deflection(V, F, uR_mm):
    r = np.hypot(V[:, 0], V[:, 1])
    dphi = np.abs(np.angle(np.exp(1j * (np.arctan2(V[:, 1], V[:, 0]) + np.pi / 2))))
    w = node_area(V, F) * np.where(dphi <= HALF_ARC, np.cos(np.pi / 2 * dphi / HALF_ARC), 0.0) * (r > 200.0)
    return float((w * uR_mm[:, 1]).sum() / w.sum())


def metrics(X, T, fs):
    X = np.asarray(X, np.float64)
    T = np.asarray(T, np.int64)
    fs = np.asarray(fs, np.float64)
    bf = outward(X, boundary_faces(T))
    nv = node_volume(X, T)
    return dict(dR_mm=radial_deflection(X, bf, fs[0:3].T),
                compC_J=float((cornering_forces(X, bf) * fs[3:6].T).sum() * 1e-3),
                vm999R=wpct(fs[6], nv, 0.999), vm999C=wpct(fs[7], nv, 0.999))
