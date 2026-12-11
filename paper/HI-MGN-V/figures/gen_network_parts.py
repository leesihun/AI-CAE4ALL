"""Rendered pieces of the architecture figure (network.tex, HI-MGN-V paper).

Same geometry and hierarchy as gen_framework_parts.py: shape_idx 137 of
dataset/probabilistic/ex3_shell_buckling.h5, FPS-Voronoi hierarchy [N, 4096, 256] built by
the model's own builder with the cache seed of variant 0. Writes

  parts/patch_pool.pdf     fine lattice in a 36 mm window, nodes coloured by their level-1
                           cluster, level-1 seeds marked (what mean pooling averages over)
  parts/patch_l1.pdf       level-1 graph in a 110 mm window, nodes coloured by level-2 cluster
  parts/patch_l2.pdf       level-2 graph (256 nodes) over the whole unrolled shell
  parts/patch_interp.pdf   coarse-to-fine graph C(i) of one fine node, same window as patch_pool
  parts/place_global.png   every node reads the same vector (one colour)
  parts/place_local.png    every node reads the vector of its coarsest cluster (one colour each)

Unrolled coordinates: arc length R*theta (mm) and axial position z (mm).
Run once:  python -B gen_network_parts.py
"""
import colorsys
import sys
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import pyvista as pv

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

pv.OFF_SCREEN = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
H5 = ROOT / "dataset" / "probabilistic" / "ex3_shell_buckling.h5"
OUT = HERE / "parts"
SHAPE = 137

sys.path.insert(0, str(ROOT / "methods" / "MeshGraphNets_Variational"))
from general_modules.multiscale_helpers import build_multiscale_hierarchy  # noqa: E402

with h5py.File(H5, "r") as f:
    g0 = f["data"][str(SHAPE * 64)]
    nd0 = g0["nodal_data"][:, 0, :]
    edges = g0["mesh_edge"][:].astype(np.int64)
    R, L = float(g0.attrs["R"]), float(g0.attrs["L"])
xyz = nd0[0:3].T.astype(np.float64)
N = xyz.shape[0]
NJ = int(np.unique(np.round(xyz[:, 2], 6)).size)
NI = N // NJ

SID0 = SHAPE * 64
np.random.seed(SID0 & 0x7FFFFFFF)                    # multiscale_cache.variant_seed(sid, 0)
ei = np.concatenate([edges, edges[[1, 0], :]], axis=1)
hier = build_multiscale_hierarchy(ei, N, xyz.astype(np.float32), 2,
                                  ["voronoi_seedmean"] * 2, [4096, 256])
f2c1, ce1, n1, seeds1 = (hier[0][k] for k in ("ftc", "c_ei", "n_c", "seeds"))
f2c2_c, ce2, n2, seeds2 = (hier[1][k] for k in ("ftc", "c_ei", "n_c", "seeds"))
f2c2 = f2c2_c[f2c1]
print(f"hierarchy: {N} -> {n1} -> {n2}")

theta = np.arctan2(xyz[:, 1], xyz[:, 0]) % (2 * np.pi)
uv = np.column_stack([R * theta, xyz[:, 2]])          # unrolled (arc length, z)
uv1 = uv[seeds1]
uv2 = uv1[seeds2]
CIRC = 2 * np.pi * R

rng = np.random.default_rng(7)


def palette(n, sat, val):
    hues = rng.permutation(n) / n
    return np.array([colorsys.hsv_to_rgb(h, sat, val) for h in hues])


pal1 = palette(n1, 0.55, 0.95)
pal2 = palette(n2, 0.55, 0.92)

# window centred away from the seam, at mid-height
U0, Z0 = 0.5 * CIRC, 0.5 * L


def in_win(p, w):
    return (np.abs(p[:, 0] - U0) <= w / 2) & (np.abs(p[:, 1] - Z0) <= w / 2)


def segs(p, e, mask_nodes, wrap=False):
    a, b = e
    keep = mask_nodes[a] & mask_nodes[b] & (a < b)
    pa, pb = p[a[keep]], p[b[keep]]
    if wrap:                                           # drop edges that cross the seam
        ok = np.abs(pa[:, 0] - pb[:, 0]) < 0.5 * CIRC
        pa, pb = pa[ok], pb[ok]
    return np.stack([pa, pb], axis=1)


def new_ax(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / name, transparent=True)
    plt.close(fig)
    print("wrote", name)


W1, W2 = 36.0, 110.0
# ---------------------------------------------------------------- pooling, level 0 -> 1
m0 = in_win(uv, W1 + 4)
pitch = float(np.median(np.linalg.norm(uv[edges[0]] - uv[edges[1]], axis=1)))
cell = (1.08 * pitch * 2.0 * 72 / W1) ** 2                 # one lattice cell, in points^2 (2 in = W1 mm)
fig, ax = new_ax(2.0, 2.0)
ax.scatter(uv[m0, 0], uv[m0, 1], s=cell, marker="s", c=pal1[f2c1[m0]], edgecolors="none", zorder=0)
ax.add_collection(LineCollection(segs(uv, edges, m0), colors="#7a7a7a", linewidths=0.3, zorder=1))
ax.scatter(uv[m0, 0], uv[m0, 1], s=3, c="#555555", edgecolors="none", zorder=2)
s_in = in_win(uv1, W1 + 4)
ax.scatter(uv1[s_in, 0], uv1[s_in, 1], s=22, c="#c0392b", edgecolors="black", linewidths=0.4, zorder=3)
ax.set_xlim(U0 - W1 / 2, U0 + W1 / 2)
ax.set_ylim(Z0 - W1 / 2, Z0 + W1 / 2)
save(fig, "patch_pool.pdf")

# ------------------------------------------------------- coarse-to-fine graph C(i), level 1 -> 0
d = np.linalg.norm(uv - [U0, Z0], axis=1)
d[~m0] = np.inf
i0 = int(np.argmin(d))                               # fine node closest to the window centre
own = f2c1[i0]
nbr = np.unique(np.concatenate([ce1[1, ce1[0] == own], ce1[0, ce1[1] == own]]))
src = np.unique(np.concatenate([[own], nbr]))
fig, ax = new_ax(2.0, 2.0)
ax.add_collection(LineCollection(segs(uv, edges, m0), colors="#c8c8c8", linewidths=0.35, zorder=1))
ax.scatter(uv[m0, 0], uv[m0, 1], s=5, c="#d0d0d0", edgecolors="none", zorder=2)
ax.add_collection(LineCollection(segs(uv1, ce1, s_in), colors="#555555", linewidths=0.6, zorder=2))
ax.scatter(uv1[s_in, 0], uv1[s_in, 1], s=16, c="#9a9a9a", edgecolors="black", linewidths=0.3, zorder=3)
for c in src:
    ax.annotate("", xy=uv[i0], xytext=uv1[c], zorder=4,
                arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color="#c0392b",
                                lw=0.9, shrinkA=2.5, shrinkB=2.5))
ax.scatter(uv1[src, 0], uv1[src, 1], s=24, c="#c0392b", edgecolors="black", linewidths=0.4, zorder=5)
ax.scatter([uv[i0, 0]], [uv[i0, 1]], s=30, c="#1f5fa8", edgecolors="black", linewidths=0.5,
           marker="s", zorder=6)
ax.set_xlim(U0 - W1 / 2, U0 + W1 / 2)
ax.set_ylim(Z0 - W1 / 2, Z0 + W1 / 2)
save(fig, "patch_interp.pdf")
print(f"  interpolation node {i0}: {len(src)} coarse sources")

# ---------------------------------------------------------------- level-1 graph, coloured by level 2
m1 = in_win(uv1, W2 + 8)
fig, ax = new_ax(2.0, 2.0)
ax.add_collection(LineCollection(segs(uv1, ce1, m1), colors="#8a8a8a", linewidths=0.4, zorder=1))
ax.scatter(uv1[m1, 0], uv1[m1, 1], s=6, c=pal2[f2c2_c[m1]], edgecolors="#555555", linewidths=0.2,
           zorder=2)
s2_in = in_win(uv2, W2 + 8)
ax.scatter(uv2[s2_in, 0], uv2[s2_in, 1], s=24, c="#c0392b", edgecolors="black", linewidths=0.4, zorder=3)
ax.add_patch(plt.Rectangle((U0 - W1 / 2, Z0 - W1 / 2), W1, W1, fill=False, ls=(0, (3, 2)), lw=0.7,
                           ec="black", zorder=4))
ax.set_xlim(U0 - W2 / 2, U0 + W2 / 2)
ax.set_ylim(Z0 - W2 / 2, Z0 + W2 / 2)
save(fig, "patch_l1.pdf")

# ---------------------------------------------------------------- level-2 graph, whole shell
fig, ax = new_ax(4.0, 4.0 * L / CIRC)
allm = np.ones(n2, bool)
ax.add_collection(LineCollection(segs(uv2, ce2, allm, wrap=True), colors="#555555", linewidths=0.5,
                                 zorder=1))
ax.scatter(uv2[:, 0], uv2[:, 1], s=7, c="#c0392b", edgecolors="black", linewidths=0.3, zorder=2)
ax.add_patch(plt.Rectangle((U0 - W2 / 2, Z0 - W2 / 2), W2, W2, fill=False, ls=(0, (3, 2)), lw=0.7,
                           ec="black", zorder=3))
ax.set_xlim(-2, CIRC + 2)
ax.set_ylim(-2, L + 2)
save(fig, "patch_l2.pdf")

# ---------------------------------------------------------------- latent placement renders
AZ, EL = np.radians(35.0), np.radians(16.0)
VIEW = np.array([np.cos(AZ) * np.cos(EL), np.sin(AZ) * np.cos(EL), np.sin(EL)])
PLATE_R = 1.12 * R
SURF = dict(smooth_shading=True, ambient=0.28, diffuse=0.75, specular=0.08)


def shell_rgb(rgb):
    P = xyz.reshape(NI, NJ, 3)
    P = np.concatenate([P, P[:1]], axis=0)
    gd = pv.StructuredGrid(P[..., 0], P[..., 1], P[..., 2])
    C = (rgb * 255).astype(np.uint8).reshape(NI, NJ, 3)
    C = np.concatenate([C, C[:1]], axis=0)
    gd["rgb"] = C.transpose(1, 0, 2).reshape(-1, 3)
    return gd


def shoot(rgb, name):
    pl = pv.Plotter(window_size=(1100, 1500), off_screen=True, lighting="three lights")
    pl.enable_anti_aliasing("ssaa")
    pl.add_mesh(shell_rgb(rgb), scalars="rgb", rgb=True, **SURF)
    pl.enable_parallel_projection()
    c = np.array([0, 0, L / 2])
    pl.camera_position = [tuple(c + VIEW * 2000), tuple(c), (0, 0, 1)]
    pl.camera.parallel_scale = 0.5 * (L * np.cos(EL) + 2.1 * PLATE_R * np.sin(EL)) + 14
    pl.screenshot(str(OUT / f"{name}.png"), transparent_background=True)
    pl.close()
    print("wrote", name)


base = np.array([0.93, 0.62, 0.30])                  # one vector for the whole shell
shoot(np.tile(base, (N, 1)), "place_global")
cmap = plt.get_cmap("PuOr")
vals = rng.uniform(0.12, 0.88, n2)                   # one vector per coarsest cluster
shoot(cmap(vals)[:, :3][f2c2], "place_local")

from PIL import Image  # noqa: E402
for nm in ("place_global", "place_local"):
    p = OUT / f"{nm}.png"
    im = Image.open(p)
    x0, y0, x1, y1 = im.getchannel("A").getbbox()
    pad = int(0.02 * max(x1 - x0, y1 - y0))
    im.crop((max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, im.width),
             min(y1 + pad, im.height))).save(p)
    print(f"cropped {nm}: {x1 - x0} x {y1 - y0}")
