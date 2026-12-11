"""Rendered pieces of the online stage of the framework figure (HI-MGN-V paper).

Read from dataset/probabilistic/ex3_shell_buckling_infer.h5, geometry shape_idx 150
(R = 80 mm, outside the training range of R; 256 FE draws). Drawn with the same camera,
fixtures and colour map as gen_framework_parts.py: the nominal surface, four FE
displacement fields (two unbuckled, two buckled) drawn x3, the mesh and its FPS-Voronoi
hierarchy [N, 4096, 256], and the histogram of the peak displacement s over all 256 draws.

Run once:  python -B gen_online_parts.py
Writes:    parts/online_{nominal,a,b,c,d,mesh,l1,l2}.png  and  parts/hist_150.tex
"""
from pathlib import Path

import h5py
import numpy as np
import pyvista as pv
from PIL import Image

pv.OFF_SCREEN = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
H5 = ROOT / "dataset" / "probabilistic" / "ex3_shell_buckling_infer.h5"
OUT = HERE / "parts"
OUT.mkdir(exist_ok=True)

SHAPE, K = 150, 256
WARP, S_THRESH = 3.0, 5.17

with h5py.File(H5, "r") as f:
    grp = f["data"]
    ids = [sid for sid in range(SHAPE * K, SHAPE * K + K) if str(sid) in grp]
    g0 = grp[str(ids[0])]
    nd0 = g0["nodal_data"][:, 0, :]
    A = {k: g0.attrs[k] for k in g0.attrs}
    U = {sid: grp[str(sid)]["nodal_data"][3:6, 0, :].T for sid in ids}
R, T, L, D = (float(A[k]) for k in ("R", "t", "L", "delta"))
xyz = nd0[0:3].T.astype(np.float64)
N = xyz.shape[0]
NJ = int(np.unique(np.round(xyz[:, 2], 6)).size)
NI = N // NJ
assert NI * NJ == N
print(f"shape {SHAPE}: R={R:.1f} t={T:.2f} L={L:.1f} D={D:.2f}  N={N} ({NI} x {NJ}), {len(ids)} draws")

s_all = np.array([np.linalg.norm(U[sid], axis=1).max() for sid in ids])
order = np.argsort(s_all)
unb = [ids[i] for i in order if s_all[i] <= S_THRESH]
bkl = [ids[i] for i in order if s_all[i] > S_THRESH]
DRAWS = {"online_a": unb[len(unb) // 3], "online_b": bkl[len(bkl) // 2],
         "online_c": unb[2 * len(unb) // 3], "online_d": bkl[-2]}

AZ, EL = np.radians(35.0), np.radians(16.0)
VIEW = np.array([np.cos(AZ) * np.cos(EL), np.sin(AZ) * np.cos(EL), np.sin(EL)])
WIN = (1100, 1500)
PLATE_R, PLATE_H, RING_W, RING_H = 1.12 * R, 6.0, 7.0, 6.0
SURF = dict(smooth_shading=True, ambient=0.28, diffuse=0.75, specular=0.08)


def shell(pts, scal=None, rgb=None):
    P = np.concatenate([pts.reshape(NI, NJ, 3), pts.reshape(NI, NJ, 3)[:1]], axis=0)
    gd = pv.StructuredGrid(P[..., 0], P[..., 1], P[..., 2])
    if scal is not None:
        S = scal.reshape(NI, NJ)
        gd["s"] = np.concatenate([S, S[:1]], axis=0).ravel(order="F")
    if rgb is not None:
        C = rgb.reshape(NI, NJ, 3)
        C = np.concatenate([C, C[:1]], axis=0)
        gd["rgb"] = C.transpose(1, 0, 2).reshape(-1, 3)
    return gd


def render(name, mesh_kw, top_z):
    pl = pv.Plotter(window_size=WIN, off_screen=True, lighting="three lights")
    pl.enable_anti_aliasing("ssaa")
    pl.add_mesh(**mesh_kw)
    pl.add_mesh(pv.Cylinder(center=(0, 0, -PLATE_H / 2), direction=(0, 0, 1), radius=PLATE_R,
                            height=PLATE_H, resolution=240),
                color="#4d4d4d", ambient=0.3, diffuse=0.7, smooth_shading=True)
    ring = pv.Disc(center=(0, 0, top_z), inner=R - RING_W, outer=R + RING_W, normal=(0, 0, 1),
                   r_res=2, c_res=240).extrude((0, 0, RING_H), capping=True)
    pl.add_mesh(ring, color="#3e6fae", ambient=0.3, diffuse=0.7, smooth_shading=True)
    pl.enable_parallel_projection()
    c = np.array([0, 0, L / 2])
    pl.camera_position = [tuple(c + VIEW * 2000), tuple(c), (0, 0, 1)]
    pl.camera.parallel_scale = 0.5 * (L * np.cos(EL) + 2.1 * PLATE_R * np.sin(EL)) + 14
    path = OUT / f"{name}.png"
    pl.screenshot(str(path), transparent_background=True)
    pl.close()
    im = Image.open(path)
    x0, y0, x1, y1 = im.getchannel("A").getbbox()
    pad = int(0.02 * max(x1 - x0, y1 - y0))
    im.crop((max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, im.width),
             min(y1 + pad, im.height))).save(path)
    print("wrote", name, im.size)


render("online_nominal", dict(mesh=shell(xyz), color="#d9d9d9", **SURF), L)
mags = {k: np.linalg.norm(U[sid], axis=1) for k, sid in DRAWS.items()}
umax = 15.0                                         # same colour range as the offline renders
for name, sid in DRAWS.items():
    render(name, dict(mesh=shell(xyz + WARP * U[sid], scal=mags[name]), scalars="s", cmap="jet",
                      clim=(0.0, umax), show_scalar_bar=False, **SURF), L - WARP * D)
    print(f"  {name}: sample {sid}, s = {mags[name].max():.2f} mm")

# the mesh and its FPS-Voronoi hierarchy [N, 4096, 256], built by the model's own builder
# (cache seed of variant 0 of the first draw), coloured as in gen_framework_parts.py
import colorsys
import sys
sys.path.insert(0, str(ROOT / "methods" / "MeshGraphNets_Variational"))
from general_modules.multiscale_helpers import build_multiscale_hierarchy  # noqa: E402

with h5py.File(H5, "r") as f:
    edges = f["data"][str(ids[0])]["mesh_edge"][:].astype(np.int64)
np.random.seed(ids[0] & 0x7FFFFFFF)
ei = np.concatenate([edges, edges[[1, 0], :]], axis=1)
hier = build_multiscale_hierarchy(ei, N, xyz.astype(np.float32), 2,
                                  ["voronoi_seedmean"] * 2, [4096, 256])
f2c1, n1 = hier[0]["ftc"], hier[0]["n_c"]
f2c2, n2 = hier[1]["ftc"][f2c1], hier[1]["n_c"]
print(f"hierarchy: {N} -> {n1} -> {n2}")
rng = np.random.default_rng(7)


def cluster_rgb(labels, n, sat):
    pal = np.array([colorsys.hsv_to_rgb(h, sat, 0.95) for h in rng.permutation(n) / n])
    return (pal[labels] * 255).astype(np.uint8)


render("online_mesh", dict(mesh=shell(xyz), color="#eeeeee", show_edges=True,
                           edge_color="#7a7a7a", line_width=0.4, **SURF), L)
render("online_l1", dict(mesh=shell(xyz, rgb=cluster_rgb(f2c1, n1, 0.55)), scalars="rgb",
                         rgb=True, **SURF), L)
render("online_l2", dict(mesh=shell(xyz, rgb=cluster_rgb(f2c2, n2, 0.45)), scalars="rgb",
                         rgb=True, **SURF), L)

bins = np.arange(0.0, np.ceil(s_all.max()) + 1.0, 1.0)
cnt, _ = np.histogram(s_all, bins)
with open(OUT / "hist_150.tex", "w", encoding="ascii") as fh:
    fh.write(f"% shape {SHAPE}: s = max|u| of {len(ids)} FE draws, 1 mm bins, generated by gen_online_parts.py\n")
    fh.write(f"\\def\\ohistN{{{len(cnt)}}}\\def\\ohistMax{{{cnt.max()}}}"
             f"\\def\\ohistPb{{{(s_all > S_THRESH).mean():.2f}}}\\def\\ohistK{{{len(ids)}}}\n")
    fh.write("\\def\\ohistBars{" + ",".join(f"{b:.0f}/{c}" for b, c in zip(bins[:-1], cnt)) + "}\n")
print(f"s: {s_all.min():.2f} .. {s_all.max():.2f} mm, P(s > {S_THRESH}) = {(s_all > S_THRESH).mean():.2f}")
print("counts", cnt.tolist())
