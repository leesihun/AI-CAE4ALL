"""Figures of the shell-buckling test case (HI-MGN-V paper, Section 3.1).

  shell_geometry.pdf      geometry, boundary conditions and the dimple imperfection
  shell_imperfection.pdf  imperfection and FE displacement of three analyses of one geometry
  shell_scatter.pdf       scatter of the FE results (one geometry, and all 210 geometries)

Everything drawn from data is read from dataset/probabilistic/ex3_shell_buckling.h5
(geometry shape_idx 137, the geometry of the framework figure). The dimple is the
generator's own law, w = a exp(-d^2 / l_c^2) with a > 0 outward.

Run:  python -B gen_dataset_figs.py [geometry] [imperfection] [scatter]
"""
import sys
from pathlib import Path

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse, FancyArrowPatch, PathPatch, Polygon
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
H5 = ROOT / "dataset" / "probabilistic" / "ex3_shell_buckling.h5"

SHAPE = 137                     # R 111.2, t 1.94, L 260.7, Delta 2.25 mm, lambda 0.82
DRAWS = (0, 2, 30)              # unbuckled, buckled at the dimple, buckled away from it
S_THRESH = 5.17                 # mm, an analysis is buckled above this peak displacement

INK, GREY = "#333333", "#666666"
C_LHS, C_BAND, C_UNB, C_BUC = "#a6a39b", "#2a6fdb", "#2a6fdb", "#e8622c"
DENT = LinearSegmentedColormap.from_list(
    "dent", [(0.0, "#2c5f9e"), (0.5, "#f2f2f2"), (1.0, "#c0392b")])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.dpi": 400,
})


def save(fig, name):
    fig.savefig(HERE / name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


def arrow(ax, p, q, style="-|>", color=INK, lw=0.9, ms=7, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, color=color, lw=lw, mutation_scale=ms,
                                 shrinkA=0, shrinkB=0, **kw))


# ---------------------------------------------------------------------- Fig. 3
def fig_geometry():
    fig = plt.figure(figsize=(6.3, 2.75))
    ax = fig.add_axes([0.0, 0.0, 0.50, 1.0])
    bx = fig.add_axes([0.56, 0.20, 0.42, 0.58])

    # (a) the shell: radius 1, height H, viewed from slightly above
    H, E, TW = 1.55, 0.27, 0.075          # height, ellipse ratio, wall thickness as drawn
    ph = np.linspace(0, np.pi, 100)
    bot = np.column_stack([-np.cos(ph), -E * np.sin(ph)])              # front half, left to right
    body = np.vstack([bot, [[1, H]], np.column_stack([np.cos(ph), H - E * np.sin(ph)]), [[-1, 0]]])
    clip = PathPatch(MPath(body), fc="none", ec="none")
    ax.add_patch(clip)
    xs = np.linspace(-1, 1, 256)
    shade = 0.84 + 0.13 * np.sqrt(1 - ((xs + 0.3) / 1.3) ** 2)
    im = ax.imshow(shade[None, :], extent=(-1, 1, -E, H), cmap="gray", vmin=0, vmax=1,
                   aspect="auto", zorder=1)
    im.set_clip_path(clip)
    # clamped base
    for dy, fc in ((-0.07, "#8d8d8d"), (0.0, "#bdbdbd")):
        ax.add_patch(Ellipse((0, dy), 3.0, 3.0 * E, fc=fc, ec=GREY, lw=0.7, zorder=0))
    ax.plot(bot[:, 0], bot[:, 1], color=INK, lw=1.0, zorder=3)
    ax.plot([-1, -1], [0, H], color=INK, lw=1.0, zorder=3)
    ax.plot([1, 1], [0, H], color=INK, lw=1.0, zorder=3)
    # open top end with the wall thickness
    ax.add_patch(Ellipse((0, H), 2.0, 2.0 * E, fc="#f4f4f4", ec=INK, lw=1.0, zorder=3))
    ax.add_patch(Ellipse((0, H), 2.0 * (1 - TW), 2.0 * E * (1 - TW), fc="#9aa0a8", ec=INK,
                         lw=0.7, zorder=3))
    # dimple on the front surface
    dx, dy = -0.30, 0.78
    yy, xx = np.mgrid[-1:1:80j, -1:1:80j]
    blob = np.exp(-(xx ** 2 + yy ** 2) / 0.22)
    rgba = np.zeros(blob.shape + (4,))
    rgba[..., :3] = matplotlib.colors.to_rgb("#2c5f9e")
    rgba[..., 3] = 0.85 * blob
    ax.imshow(rgba, extent=(dx - 0.30, dx + 0.30, dy - 0.33, dy + 0.33), aspect="auto", zorder=2)
    ax.plot([dx - 0.16, -1.42], [dy + 0.04, dy + 0.22], color=GREY, lw=0.6, zorder=4)
    ax.text(-1.45, dy + 0.22, "dimple", ha="right", va="center", color=INK)
    # axis, R, t, L
    ax.plot([0, 0], [H - 0.16, H + 0.16], color=GREY, lw=0.6, ls=(0, (6, 2, 1, 2)), zorder=4)
    pr = np.array([np.cos(np.radians(-38)), H + E * np.sin(np.radians(-38))])
    arrow(ax, (0, H), tuple(pr), zorder=5)
    ax.text(0.36, H - 0.04, "$R$", ha="center", va="bottom", fontsize=9, zorder=5)
    arrow(ax, (-1.28, H), (-1.0, H), zorder=5)
    arrow(ax, (-0.72, H), (-1 + TW, H), zorder=5)
    ax.text(-1.33, H, "$t$", ha="right", va="center", fontsize=9)
    for y in (0, H):
        ax.plot([1.06, 1.42], [y, y], color=GREY, lw=0.5)
    arrow(ax, (1.34, 0), (1.34, H), style="<|-|>")
    ax.text(1.40, H / 2, "$L$", ha="left", va="center", fontsize=9)
    # prescribed end shortening of the top rim
    for a in (0, 36, 72, 108, 144, 180):
        p = np.array([np.cos(np.radians(a)) * (1 - TW / 2), H + E * np.sin(np.radians(a)) * (1 - TW / 2)])
        arrow(ax, (p[0], p[1] + 0.42), tuple(p), color="#1f6fb2", lw=1.1, ms=8, zorder=6)
    ax.text(1.08, H + 0.36, r"$\Delta$", ha="left", va="center", color="#1f6fb2", fontsize=10)
    ax.text(0, -0.60, "clamped", ha="center", va="center", color=INK)
    ax.set_xlim(-2.05, 1.75); ax.set_ylim(-0.72, H + 0.80)
    ax.set_aspect("equal"); ax.axis("off")
    fig.text(0.02, 0.97, "(a)", ha="left", va="top", fontsize=9)

    # (b) section through the dimple, w = a exp(-s^2 / l_c^2), drawn for a < 0
    s = np.linspace(-3.2, 3.2, 400)
    w = -np.exp(-s ** 2)
    th = 0.16
    bx.fill_between(s, w - th, w + th, color="#c9cdd3", ec=INK, lw=0.8, zorder=2)
    bx.plot(s, np.zeros_like(s), color=GREY, lw=0.7, ls="--", zorder=1)
    bx.plot(s, w, color=INK, lw=0.6, ls=":", zorder=3)
    arrow(bx, (0, 0), (0, -1), style="<|-|>", zorder=4)
    bx.text(0.10, -0.50, "$a$", ha="left", va="center", fontsize=9)
    arrow(bx, (0, -1.45), (1, -1.45), style="<|-|>", zorder=4)
    bx.plot([0, 0], [-1.20, -1.55], color=GREY, lw=0.5)
    bx.plot([1, 1], [-np.exp(-1) - th - 0.04, -1.55], color=GREY, lw=0.5)
    bx.plot([1], [-np.exp(-1)], "o", ms=2.5, color=INK, zorder=5)
    bx.text(0.5, -1.53, "$l_c$", ha="center", va="top", fontsize=9)
    arrow(bx, (-2.75, 0.30), (-2.75, 0.85))
    bx.text(-2.62, 0.60, "outward", ha="left", va="center", color=INK)
    bx.text(0.0, 0.07, "perfect shell", ha="center", va="bottom", color=GREY, fontsize=7)
    bx.set_xlim(-3.3, 3.3); bx.set_ylim(-1.95, 1.0)
    bx.axis("off")
    fig.text(0.56, 0.97, "(b)", ha="left", va="top", fontsize=9)
    save(fig, "shell_geometry.pdf")


# ------------------------------------------------------------------- the data
def load_geometry():
    with h5py.File(H5, "r") as f:
        g = f["data"]
        nd = g[str(SHAPE * 64)]["nodal_data"][:, 0, :]
        at = dict(g[str(SHAPE * 64)].attrs)
        xyz = nd[0:3].T.astype(np.float64)
        theta = np.arctan2(xyz[:, 1], xyz[:, 0]) % (2 * np.pi)
        order = np.lexsort((theta, np.round(xyz[:, 2], 4)))
        nj = np.unique(np.round(xyz[:, 2], 4)).size
        ni = xyz.shape[0] // nj
        assert ni * nj == xyz.shape[0]
        draws = {}
        for k in DRAWS:
            s = g[str(SHAPE * 64 + k)]
            u = s["nodal_data"][3:6, 0, :].T
            draws[k] = dict(mag=np.linalg.norm(u, axis=1), a=float(s.attrs["a_mm"]),
                            th=float(s.attrs["theta_dimple"]), z=float(s.attrs["z_dimple"]))
    return dict(R=float(at["R"]), t=float(at["t"]), L=float(at["L"]), delta=float(at["delta"]),
                lam=float(at["lam"]), sigma=float(at["sigma"]), theta=theta, z=xyz[:, 2],
                order=order, ni=ni, nj=nj, draws=draws)


def unroll(G, v):
    """Nodal values on the (z, R theta) lattice, with the seam closed."""
    grid = lambda q: q[G["order"]].reshape(G["nj"], G["ni"])
    X, Z, V = G["R"] * grid(G["theta"]), grid(G["z"]), grid(v)
    X = np.hstack([X, X[:, :1] + 2 * np.pi * G["R"]])
    return X, np.hstack([Z, Z[:, :1]]), np.hstack([V, V[:, :1]])


# ---------------------------------------------------------------------- Fig. 4
def fig_imperfection():
    G = load_geometry()
    R, L, sg = G["R"], G["L"], G["sigma"]
    print(f"geometry {SHAPE}: R {R:.1f} t {G['t']:.2f} L {L:.1f} Delta {G['delta']:.2f} "
          f"lambda {G['lam']:.2f} l_c {sg:.1f}")
    umax = float(np.ceil(max(d["mag"].max() for d in G["draws"].values())))
    wmax = 0.4
    W = 2 * np.pi * R
    fig, axes = plt.subplots(3, 2, figsize=(6.3, 3.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.985, bottom=0.215, wspace=0.06, hspace=0.16)
    for r, k in enumerate(DRAWS):
        d = G["draws"][k]
        dth = np.abs(G["theta"] - d["th"])
        dth = np.minimum(dth, 2 * np.pi - dth) * R
        w = d["a"] * np.exp(-(dth ** 2 + (G["z"] - d["z"]) ** 2) / sg ** 2)
        X, Z, V = unroll(G, w)
        m0 = axes[r, 0].pcolormesh(X, Z, V, cmap=DENT, vmin=-wmax, vmax=wmax, shading="gouraud",
                                   rasterized=True)
        X, Z, V = unroll(G, d["mag"])
        m1 = axes[r, 1].pcolormesh(X, Z, V, cmap="jet", vmin=0, vmax=umax, shading="gouraud",
                                   rasterized=True)
        axes[r, 1].plot([R * d["th"]], [d["z"]], "o", ms=7, mfc="none", mec="white", mew=1.0)
        axes[r, 0].text(0.015, 0.93, f"({'abc'[r]})", transform=axes[r, 0].transAxes,
                        ha="left", va="top", fontsize=9, color=INK)
        print(f"  ({'abc'[r]}) draw {k}: a {d['a']:+.2f} mm, peak {d['mag'].max():.2f} mm")
    for ax in axes.ravel():
        ax.set_xlim(0, W); ax.set_ylim(0, L); ax.set_aspect("equal")
        ax.set_xticks(np.arange(0, W, 200)); ax.set_yticks([0, 100, 200])
        for sp in ax.spines.values():
            sp.set_visible(True)
    for ax in axes[:, 0]:
        ax.set_ylabel("$z$ (mm)")
    for ax in axes[-1, :]:
        ax.set_xlabel(r"$R\theta$ (mm)")
    for ax, m, lab, ticks in ((axes[-1, 0], m0, "Imperfection $w$ (mm)", [-0.4, -0.2, 0, 0.2, 0.4]),
                              (axes[-1, 1], m1, r"Displacement $\|\mathbf{u}\|$ (mm)", None)):
        p = ax.get_position()
        cax = fig.add_axes([p.x0 + 0.12 * p.width, 0.075, 0.76 * p.width, 0.022])
        cb = fig.colorbar(m, cax=cax, orientation="horizontal", ticks=ticks)
        cb.set_label(lab, labelpad=2); cb.outline.set_linewidth(0.5)
    save(fig, "shell_imperfection.pdf")


# ---------------------------------------------------------------------- Fig. 5
def fig_scatter():
    keys = ("shape_idx", "seed", "lam", "a_mm", "max_deform")
    cache = HERE / "framework_src" / "data" / "ex3_attrs.npz"
    if cache.exists():
        T = np.load(cache)["table"]
    else:
        with h5py.File(H5, "r") as f:
            T = np.array([[float(s.attrs[k]) for k in keys] for s in f["data"].values()])
        np.savez_compressed(cache, table=T, columns=np.array(keys))
    shape, lam, amp, peak = T[:, 0].astype(int), T[:, 2], T[:, 3], T[:, 4]
    ids = np.unique(shape)
    lam_g = np.array([lam[shape == s][0] for s in ids])
    pb_g = np.array([(peak[shape == s] > S_THRESH).mean() for s in ids])
    band = ids >= 300
    m = shape == SHAPE
    buck = peak[m] > S_THRESH
    print(f"geometry {SHAPE}: {buck.sum()} of {m.sum()} analyses buckled; "
          f"{len(ids)} geometries ({(~band).sum()} + {band.sum()})")

    fig = plt.figure(figsize=(6.3, 2.55))
    ax = fig.add_axes([0.075, 0.165, 0.30, 0.80])
    hx = fig.add_axes([0.385, 0.165, 0.095, 0.80], sharey=ax)
    cx = fig.add_axes([0.60, 0.165, 0.385, 0.80])
    top = 16.0
    ax.axhline(S_THRESH, color=GREY, lw=0.7, ls="--", zorder=1)
    ax.scatter(amp[m][~buck], peak[m][~buck], s=14, color=C_UNB, ec="white", lw=0.4, zorder=3)
    ax.scatter(amp[m][buck], peak[m][buck], s=14, color=C_BUC, ec="white", lw=0.4, zorder=3)
    ax.set_xlim(-1.15, 1.15); ax.set_ylim(0, top)
    ax.set_xlabel("Dimple amplitude $a$ (mm)"); ax.set_ylabel("Peak displacement (mm)")
    ax.text(1.10, S_THRESH + 0.35, "buckled", ha="right", va="bottom", color=C_BUC, fontsize=7)
    ax.text(1.10, S_THRESH - 0.35, "not buckled", ha="right", va="top", color=C_UNB, fontsize=7)
    bins = np.arange(0, top + 0.01, 1.0)
    hx.hist([peak[m][~buck], peak[m][buck]], bins=bins, orientation="horizontal", stacked=True,
            color=[C_UNB, C_BUC], ec="white", lw=0.4)
    hx.axhline(S_THRESH, color=GREY, lw=0.7, ls="--", zorder=1)
    hx.tick_params(labelleft=False, left=False); hx.spines["left"].set_visible(False)
    hx.set_xlabel("Analyses"); hx.set_xticks([0, 20, 40])
    ax.text(0.03, 0.97, "(a)", transform=ax.transAxes, ha="left", va="top", fontsize=9, color=INK)

    cx.scatter(lam_g[~band], pb_g[~band], s=13, color=C_LHS, ec="white", lw=0.4, zorder=2,
               label="Latin hypercube (150)")
    cx.scatter(lam_g[band], pb_g[band], s=15, marker="^", color=C_BAND, ec="white", lw=0.4,
               zorder=3, label="Onset of buckling (60)")
    i = int(np.where(ids == SHAPE)[0][0])
    cx.scatter([lam_g[i]], [pb_g[i]], s=60, fc="none", ec=C_BUC, lw=1.2, zorder=4)
    cx.set_xlim(0.4, 3.6); cx.set_ylim(-0.04, 1.04)
    cx.set_xlabel(r"Load ratio $\lambda$"); cx.set_ylabel("Fraction of buckled analyses")
    cx.legend(loc="lower right", frameon=False, handletextpad=0.3, borderaxespad=0.6)
    cx.text(0.03, 0.97, "(b)", transform=cx.transAxes, ha="left", va="top", fontsize=9, color=INK)
    save(fig, "shell_scatter.pdf")


if __name__ == "__main__":
    which = sys.argv[1:] or ["geometry", "imperfection", "scatter"]
    for name in which:
        {"geometry": fig_geometry, "imperfection": fig_imperfection, "scatter": fig_scatter}[name]()
