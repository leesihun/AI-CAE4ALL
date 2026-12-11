"""Appendix figure: the known-answer synthetic plates, 1k-node vs ex3-sized meshes."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

d = np.load(sys.argv[1])
out = sys.argv[2]
picks = list(d["picks"])
p = d["small_p"]

CMAP = "RdBu_r"
fig = plt.figure(figsize=(13.5, 8.2))
gs = fig.add_gridspec(3, 6, width_ratios=[1.15, 1, 1, 1, 1, 1.1], wspace=0.25, hspace=0.32)


def tri_of(xyz):
    return mtri.Triangulation(xyz[0], xyz[1])


def field(ax, xyz, u, vmax, title, mesh_edges=None, zoom=None):
    t = tri_of(xyz)
    ax.tripcolor(t, u[2], cmap=CMAP, vmin=-vmax, vmax=vmax, shading="gouraud", rasterized=True)
    if mesh_edges is not None:
        x, y = xyz[0], xyz[1]
        e = mesh_edges
        segs = np.stack([np.stack([x[e[0]], y[e[0]]], 1), np.stack([x[e[1]], y[e[1]]], 1)], 1)
        from matplotlib.collections import LineCollection
        ax.add_collection(LineCollection(segs, colors="k", linewidths=0.25, alpha=0.45))
    if zoom is not None:
        ax.set_xlim(zoom[0], zoom[1]); ax.set_ylim(zoom[2], zoom[3])
    else:
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=9)


for r, s in enumerate(picks):
    xyz_s, e_s = d[f"small_{s}_xyz"], d[f"small_{s}_edges"]
    xyz_b, e_b = d[f"big_{s}_xyz"], d[f"big_{s}_edges"]
    bk = d[f"small_{s}_buckled"]
    bkb = d[f"big_{s}_buckled"]
    nb_k = int(np.flatnonzero(bk == 0)[0]) if (bk == 0).any() else None
    b_ks = np.flatnonzero(bk == 1)[:2]
    b_kb = int(np.flatnonzero(bkb == 1)[0])

    # geometry: 3D surface with the 1k mesh
    ax = fig.add_subplot(gs[r, 0], projection="3d")
    t = tri_of(xyz_s)
    ax.plot_trisurf(t, xyz_s[2], cmap="Greys", vmin=-0.15, vmax=0.3, linewidth=0.15, edgecolor="k",
                    antialiased=True, alpha=0.9)
    ax.set_zlim(0, 1); ax.set_box_aspect((1, 1, 0.45)); ax.view_init(22, -55)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_zticks([0, 0.25])
    ax.tick_params(labelsize=7, pad=0)
    ax.set_title(f"shape {s}: z = {xyz_s[2].max() * 2:.2f}((x-.5)²+(y-.5)²)\n"
                 f"1,024 nodes, P(non-buckled) = {p[s]:.2f}", fontsize=8.5)

    vmax = 11.0
    if nb_k is not None:
        field(fig.add_subplot(gs[r, 1]), xyz_s, d[f"small_{s}_u{nb_k}"], vmax,
              f"non-buckled draw (1k)", e_s)
    else:
        fig.add_subplot(gs[r, 1]).axis("off")
    for j, k in enumerate(b_ks):
        field(fig.add_subplot(gs[r, 2 + j]), xyz_s, d[f"small_{s}_u{k}"], vmax,
              f"buckled draw {j + 1} (1k)", e_s)
    field(fig.add_subplot(gs[r, 4]), xyz_b, d[f"big_{s}_u{b_kb}"], vmax,
          f"buckled draw ({xyz_b.shape[1]:,} nodes)")
    # inset: the big mesh close-up
    axi = fig.axes[-1].inset_axes([0.62, 0.62, 0.36, 0.36])
    field(axi, xyz_b, d[f"big_{s}_u{b_kb}"], vmax, "", e_b, zoom=(0.45, 0.5, 0.45, 0.5))
    for sp in axi.spines.values():
        sp.set_edgecolor("k"); sp.set_linewidth(0.6)

    # max|u| of the 64 draws
    ax = fig.add_subplot(gs[r, 5])
    mx = np.array([np.abs(d[f"small_{s}_u{k}"]).max() for k in range(64)])
    bins = np.linspace(0, 14, 29)
    ax.hist(mx[bk == 0], bins=bins, color="#7a7a7a", label="non-buckled")
    ax.hist(mx[bk == 1], bins=bins, color="#2b5d8a", label="buckled")
    ax.set_xlabel("max|u| per draw", fontsize=8); ax.tick_params(labelsize=7)
    ax.set_title(f"64 draws: {int((bk == 0).sum())} non-buckled", fontsize=8.5)
    if r == 0:
        ax.legend(fontsize=7, frameon=False)

sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(-11, 11))
cax = fig.add_axes([0.25, 0.04, 0.4, 0.012])
fig.colorbar(sm, cax=cax, orientation="horizontal", label="u_z")
fig.savefig(out, dpi=170, bbox_inches="tight")
print(out)
