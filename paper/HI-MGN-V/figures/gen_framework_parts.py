"""Rendered pieces of the framework and architecture figures (HI-MGN-V paper).

Everything is read from dataset/probabilistic/ex3_shell_buckling.h5, geometry
shape_idx 137 (a training geometry, lambda = 0.82, 23 of 64 draws buckle):
the nominal mesh, the stored dimple parameters, the FE displacement fields of
four draws, and the FPS-Voronoi hierarchy [N, 4096, 256] built by the model's
own hierarchy builder (general_modules/multiscale_helpers.py, cache seed of variant 0). Two drawing choices are
stated in the figure captions: the dimple is drawn x20 and the displacement x3.

Run once:  python -B gen_framework_parts.py
Writes:    parts/*.png  (transparent background)  and  parts/hist_137.tex
"""
import sys
from pathlib import Path

import h5py
import numpy as np
import pyvista as pv

pv.OFF_SCREEN = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
H5 = ROOT / "dataset" / "probabilistic" / "ex3_shell_buckling.h5"
OUT = HERE / "parts"
OUT.mkdir(exist_ok=True)

SHAPE = 137
DRAWS = {"fe_a": 8768, "fe_b": 8780, "fe_c": 8774, "fe_d": 8798}   # 2 unbuckled, 2 buckled
DIMPLES = {"dimple_a": 8768, "dimple_b": 8774, "dimple_c": 8798}
DENT, WARP = 20.0, 3.0
S_THRESH = 5.17                                  # buckling threshold on max |u|, mm

sys.path.insert(0, str(ROOT / "methods" / "MeshGraphNets_Variational"))
from general_modules.multiscale_helpers import build_multiscale_hierarchy  # noqa: E402

# ------------------------------------------------------------------ the data
with h5py.File(H5, "r") as f:
    grp = f["data"]
    ids = range(SHAPE * 64, SHAPE * 64 + 64)
    g0 = grp[str(SHAPE * 64)]
    nd0 = g0["nodal_data"][:, 0, :]
    edges = g0["mesh_edge"][:].astype(np.int64)
    A = {k: g0.attrs[k] for k in g0.attrs}
    U = {sid: grp[str(sid)]["nodal_data"][3:6, 0, :].T for sid in ids}
    ATT = {sid: {k: grp[str(sid)].attrs[k] for k in ("a_mm", "theta_dimple", "z_dimple", "sigma")}
           for sid in ids}
R, T, L, D = (float(A[k]) for k in ("R", "t", "L", "delta"))
xyz, ntype = nd0[0:3].T.astype(np.float64), nd0[8]
N = xyz.shape[0]
NJ = int(np.unique(np.round(xyz[:, 2], 6)).size)
NI = N // NJ
assert NI * NJ == N
theta = np.arctan2(xyz[:, 1], xyz[:, 0]) % (2 * np.pi)
rhat = np.column_stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)])
print(f"shape {SHAPE}: R={R:.1f} t={T:.2f} L={L:.1f} D={D:.2f}  N={N} ({NI} x {NJ})")

# ------------------------------------------------------------ the hierarchy
# exactly as the training cache builds variant 0 of the first draw of this geometry
SID0 = SHAPE * 64
np.random.seed(SID0 & 0x7FFFFFFF)                    # multiscale_cache.variant_seed(sid, 0)
ei = np.concatenate([edges, edges[[1, 0], :]], axis=1)
hier = build_multiscale_hierarchy(ei, N, xyz.astype(np.float32), 2,
                                  ["voronoi_seedmean"] * 2, [4096, 256])
f2c1, ce1, n1, seeds1 = (hier[0][k] for k in ("ftc", "c_ei", "n_c", "seeds"))
f2c2_c, ce2, n2, seeds2 = (hier[1][k] for k in ("ftc", "c_ei", "n_c", "seeds"))
pos1 = xyz[seeds1]
pos2 = pos1[seeds2]
f2c2 = f2c2_c[f2c1]
print(f"hierarchy: {N} -> {n1} -> {n2}; coarse edges {ce1.shape[1]} / {ce2.shape[1]}")

# --------------------------------------------------------------- rendering
AZ, EL = np.radians(35.0), np.radians(16.0)
VIEW = np.array([np.cos(AZ) * np.cos(EL), np.sin(AZ) * np.cos(EL), np.sin(EL)])
WIN = (1100, 1500)
PLATE_R, PLATE_H, RING_W, RING_H = 1.12 * R, 6.0, 7.0, 6.0


def shell(pts, scal=None, rgb=None):
    P = pts.reshape(NI, NJ, 3)
    P = np.concatenate([P, P[:1]], axis=0)                       # close the seam
    gd = pv.StructuredGrid(P[..., 0], P[..., 1], P[..., 2])
    if scal is not None:
        S = scal.reshape(NI, NJ)
        gd["s"] = np.concatenate([S, S[:1]], axis=0).ravel(order="F")
    if rgb is not None:
        C = rgb.reshape(NI, NJ, 3)
        C = np.concatenate([C, C[:1]], axis=0)
        gd["rgb"] = C.transpose(1, 0, 2).reshape(-1, 3)
    return gd


def plotter():
    pl = pv.Plotter(window_size=WIN, off_screen=True, lighting="three lights")
    pl.enable_anti_aliasing("ssaa")
    return pl


def fixtures(pl, top_z):
    plate = pv.Cylinder(center=(0, 0, -PLATE_H / 2), direction=(0, 0, 1), radius=PLATE_R,
                        height=PLATE_H, resolution=240)
    pl.add_mesh(plate, color="#4d4d4d", ambient=0.3, diffuse=0.7, smooth_shading=True)
    ring = pv.Disc(center=(0, 0, top_z), inner=R - RING_W, outer=R + RING_W,
                   normal=(0, 0, 1), r_res=2, c_res=240).extrude((0, 0, RING_H), capping=True)
    pl.add_mesh(ring, color="#3e6fae", ambient=0.3, diffuse=0.7, smooth_shading=True)


def shoot(pl, name):
    pl.enable_parallel_projection()
    c = np.array([0, 0, L / 2])
    pl.camera_position = [tuple(c + VIEW * 2000), tuple(c), (0, 0, 1)]
    pl.camera.parallel_scale = 0.5 * (L * np.cos(EL) + 2.1 * PLATE_R * np.sin(EL)) + 14
    pl.screenshot(str(OUT / f"{name}.png"), transparent_background=True)
    pl.close()
    print("wrote", name)


SURF = dict(smooth_shading=True, ambient=0.28, diffuse=0.75, specular=0.08)

# nominal mesh: light surface + every lattice line, the graph the model reads
pl = plotter()
pl.add_mesh(shell(xyz), color="#eeeeee", show_edges=True, edge_color="#7a7a7a",
            line_width=0.4, **SURF)
fixtures(pl, L)
shoot(pl, "nominal_mesh")

# nominal surface only (no lines), for small icons
pl = plotter()
pl.add_mesh(shell(xyz), color="#d9d9d9", **SURF)
fixtures(pl, L)
shoot(pl, "nominal_plain")


def dimple(sid):
    a, th, z0, sg = (float(ATT[sid][k]) for k in ("a_mm", "theta_dimple", "z_dimple", "sigma"))
    dth = np.abs(theta - th)
    dth = np.minimum(dth, 2 * np.pi - dth) * R
    return a * np.exp(-(dth ** 2 + (xyz[:, 2] - z0) ** 2) / sg ** 2), a, th


# the unmeasured imperfection, drawn x20; the view turns to face each dimple
from matplotlib.colors import LinearSegmentedColormap
dent_cmap = LinearSegmentedColormap.from_list(
    "dent", [(0.0, "#2c5f9e"), (0.42, "#d9d9d9"), (0.58, "#d9d9d9"), (1.0, "#c0392b")])
for name, sid in DIMPLES.items():
    w0, a, th = dimple(sid)
    pl = plotter()
    pl.add_mesh(shell(xyz + (DENT * w0)[:, None] * rhat, scal=w0), scalars="s",
                cmap=dent_cmap, clim=(-1.0, 1.0), show_scalar_bar=False, **SURF)
    fixtures(pl, L)
    az_keep = AZ
    AZ = th + np.radians(25.0)
    VIEW = np.array([np.cos(AZ) * np.cos(EL), np.sin(AZ) * np.cos(EL), np.sin(EL)])
    shoot(pl, name)
    AZ = az_keep
    VIEW = np.array([np.cos(AZ) * np.cos(EL), np.sin(AZ) * np.cos(EL), np.sin(EL)])
    print(f"  {name}: sample {sid}, a = {a:+.2f} mm, theta = {np.degrees(th):.0f} deg")

# FE displacement fields, |u| in jet with one colour range, drawn x3
mags = {k: np.linalg.norm(U[sid], axis=1) for k, sid in DRAWS.items()}
umax = float(np.ceil(max(m.max() for m in mags.values())))
for name, sid in DRAWS.items():
    pl = plotter()
    pl.add_mesh(shell(xyz + WARP * U[sid], scal=mags[name]), scalars="s", cmap="jet",
                clim=(0.0, umax), show_scalar_bar=False, **SURF)
    fixtures(pl, L - WARP * D)
    shoot(pl, name)
    print(f"  {name}: sample {sid}, s = {mags[name].max():.2f} mm")
print(f"  |u| colour range 0 .. {umax:.0f} mm")

# hierarchy levels as cluster colourings
rng = np.random.default_rng(7)


def cluster_rgb(labels, n, sat=0.55, val=0.95):
    import colorsys
    hues = rng.permutation(n) / n
    pal = np.array([colorsys.hsv_to_rgb(h, sat, val) for h in hues])
    return (pal[labels] * 255).astype(np.uint8)


def arc_lines(p, e, off):
    """Coarse edges drawn along the cylinder surface, slightly outside it."""
    th_p = np.arctan2(p[:, 1], p[:, 0])
    pts, lines = [], []
    m = e[0] < e[1]
    for a, b in e[:, m].T:
        ta, tb = th_p[a], th_p[b]
        dt = (tb - ta + np.pi) % (2 * np.pi) - np.pi
        s = np.linspace(0, 1, 9)
        th_s, z_s = ta + s * dt, p[a, 2] + s * (p[b, 2] - p[a, 2])
        rr = R + off
        k0 = len(pts)
        pts.extend(np.column_stack([rr * np.cos(th_s), rr * np.sin(th_s), z_s]))
        lines.append(np.concatenate([[9], np.arange(k0, k0 + 9)]))
    return pv.PolyData(np.array(pts), lines=np.concatenate(lines))


def radial_out(p, off):
    th_p = np.arctan2(p[:, 1], p[:, 0])
    return np.column_stack([(R + off) * np.cos(th_p), (R + off) * np.sin(th_p), p[:, 2]])


pl = plotter()
pl.add_mesh(shell(xyz, rgb=cluster_rgb(f2c1, n1)), scalars="rgb", rgb=True, **SURF)
fixtures(pl, L)
shoot(pl, "level1_clusters")

pl = plotter()
pl.add_mesh(shell(xyz, rgb=cluster_rgb(f2c2, n2, sat=0.45)), scalars="rgb", rgb=True, **SURF)
pl.add_mesh(arc_lines(pos2, ce2, 1.5), color="#222222", line_width=2.2)
pl.add_mesh(pv.PolyData(radial_out(pos2, 2.0)).glyph(geom=pv.Sphere(radius=2.4), scale=False,
                                                      orient=False),
            color="#c0392b", smooth_shading=True)
fixtures(pl, L)
shoot(pl, "level2_clusters")

# the 256 clusters alone, flat, as the support of the regional latent z_l
pl = plotter()
pl.add_mesh(shell(xyz, rgb=cluster_rgb(f2c2, n2, sat=0.30)), scalars="rgb", rgb=True, **SURF)
pl.add_mesh(pv.PolyData(radial_out(pos2, 2.0)).glyph(geom=pv.Sphere(radius=2.4), scale=False,
                                                      orient=False),
            color="#1e8449", smooth_shading=True)
shoot(pl, "zlocal_support")

# histogram of the peak displacement s over the 64 FE draws, as TikZ bars
s_all = np.array([np.linalg.norm(U[sid], axis=1).max() for sid in sorted(U)])
bins = np.arange(0.0, np.ceil(s_all.max() / 1.0) * 1.0 + 1.0, 1.0)
cnt, _ = np.histogram(s_all, bins)
with open(OUT / "hist_137.tex", "w", encoding="ascii") as fh:
    fh.write(f"% shape {SHAPE}: s = max|u| of 64 FE draws, 1 mm bins, generated by gen_framework_parts.py\n")
    fh.write(f"\\def\\histN{{{len(cnt)}}}\\def\\histMax{{{cnt.max()}}}"
             f"\\def\\histThresh{{{S_THRESH}}}\\def\\histPb{{{(s_all > S_THRESH).mean():.2f}}}\n")
    fh.write("\\def\\histBars{" + ",".join(f"{b:.0f}/{c}" for b, c in zip(bins[:-1], cnt)) + "}\n")
print(f"s: {s_all.min():.2f} .. {s_all.max():.2f} mm, P(s > {S_THRESH}) = {(s_all > S_THRESH).mean():.2f}")
print("counts", cnt.tolist())

# crop every render to its opaque pixels (+2% pad) so TikZ can place them by height
from PIL import Image
for p in sorted(OUT.glob("*.png")):
    im = Image.open(p)
    x0, y0, x1, y1 = im.getchannel("A").getbbox()
    pad = int(0.02 * max(x1 - x0, y1 - y0))
    im.crop((max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, im.width),
             min(y1 + pad, im.height))).save(p)
    print(f"cropped {p.name}: {x1 - x0} x {y1 - y0}")
