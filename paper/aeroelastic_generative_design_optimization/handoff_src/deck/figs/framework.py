"""One-figure overview of the aeroelastic generative design framework.  python -I framework.py <img_dir> <out_dir>"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from PIL import Image
import numpy as np

IMG = Path(sys.argv[1]); OUT = Path(sys.argv[2])
plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "stix", "font.size": 9})
INK, MUTED = "#1A2230", "#5B6670"
C = dict(gen="#4F8A4C", ai="#D98A1C", calc="#2E6F8E", con="#C0533A", tool="#6E7B88")

fig = plt.figure(figsize=(16, 8.0))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 160); ax.set_ylim(0, 80); ax.set_aspect("equal"); ax.axis("off")


def panel(x0, y0, x1, y1, fc, title):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=fc, ec="none", zorder=0))
    ax.text(x0 + 6.0, y1 - 1.3, title, fontsize=9.5, color=MUTED, weight="bold", va="top", zorder=1)


def box(x0, y0, x1, y1, color, title, hh=4.6):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.8",
                                fc="white", ec=color, lw=1.3, zorder=2))
    ax.add_patch(FancyBboxPatch((x0, y1 - hh), x1 - x0, hh, boxstyle="round,pad=0,rounding_size=0.8",
                                fc=color, ec=color, lw=1.3, zorder=3))
    ax.add_patch(Rectangle((x0 + 0.05, y1 - hh), x1 - x0 - 0.1, 1.0, fc=color, ec="none", zorder=3))
    ax.text((x0 + x1) / 2, y1 - hh / 2, title, color="white", weight="bold", fontsize=10.5, ha="center", va="center", zorder=4)


def lines(x, y, rows, dy=3.1, size=9, color=INK, **kw):
    for r in rows:
        ax.text(x, y, r, fontsize=size, color=color, va="top", zorder=4, **kw); y -= dy
    return y


def arrow(p0, p1, color=INK, lw=1.4, style="-|>", ls="-", rad=0.0, z=5, ms=11):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))


def image(name, x0, y_top, w):
    im = np.asarray(Image.open(IMG / name)); h = w * im.shape[0] / im.shape[1]
    ax.imshow(im, extent=(x0, x0 + w, y_top - h, y_top), zorder=4, interpolation="lanczos")
    return y_top - h


# ------------------------------------------------------------------ lanes
panel(1, 30.5, 159, 72.5, "#F3F6F8", "ONLINE  |  generative design loop (surrogate + exact differentiable physics)")
panel(1, 0.5, 159, 28.0, "#F8F6F2", "OFFLINE  |  high-fidelity data generation, training and verification")

# ------------------------------------------------------------------ top row
T0, T1 = 32.5, 66.5
box(2.5, T0, 30, T1, C["gen"], "Generative model")
y = lines(4, T1 - 6.5, [r"$z \sim \mathcal{N}(0, I)\ \rightarrow\ $ design $\mathbf{x}$"], size=10)
y = lines(4, y - 1.0, ["Layout", r"  rib count $N_r \in [26, 58]$", r"  rib angles $\theta_i \in [-36^\circ, 36^\circ]$",
                       r"  spar control points (6, $x/c$)", "Sizing (per panel, 216)", r"  skin $t$, stiffener $h_s$, $t_s$",
                       r"  pitch $b$ = 0.15 m fixed"], dy=3.0)

box(33.5, T0, 61, T1, C["tool"], "Remesher")
y = lines(35, T1 - 6.5, ["Layout  →  shell FE mesh", "inside the fixed uCRM-9 OML"])
y = image("wingbox.png", 34.3, y - 0.6, 26.0)
y = lines(35, y - 1.2, [r"Graph $G=(\mathcal{V},\mathcal{E})$", "  node: coordinates, member type,", "           BC, lumped masses",
                        r"  element: $t,\ h_s,\ t_s$"], dy=2.9)

box(64.5, T0, 95, T1, C["ai"], "MeshGraphNets surrogate")
y = lines(66, T1 - 6.5, [r"Input:  $G$ + load case + fuel case"])
y = lines(66, y - 0.6, ["Output:", r"  $f_1 \ldots f_{10}$  natural frequencies",
                        r"  $\Phi_1 \ldots \Phi_{10}$  6-DOF, mass-normalised",
                        r"  $\mathbf{u}_{2.5g},\ \mathbf{u}_{-1g},\ \mathbf{u}_{1g}$  trim displacements"], dy=3.0)
y = image("mode1.png", 66.3, y - 0.2, 27.0)
lines(66, y - 0.8, [r"Loss: $\mathbf{u}$ + $\lambda\,\sigma(\mathbf{Bu})$ + $f$ + MAC-aligned $\Phi$"], size=8.5, color=MUTED)

box(98.5, T0, 137, T1, C["calc"], "Exact differentiable physics (PyTorch)")
rows = [("Stress & buckling", r"$\boldsymbol{\sigma}=\mathbf{D\,B\,u}_n$,  KS($\sigma_{vM}$, panel buckling),  $n$ = 2.5, $-1$"),
        ("Flutter & divergence", r"$\Phi\rightarrow$ spline $\rightarrow \mathbf{Q}(k)$ (DLM AIC once, fixed OML)"),
        (None, r"p-k (M 0.85), per fuel case:  $g(V)<0$ for $V \leq 1.15\,V_D$"),
        ("Gust (1-cos)", r"$\boldsymbol{\sigma}(t)=\boldsymbol{\sigma}_{1g}+\sum_i \eta_i(t)\,\boldsymbol{\sigma}_i$"),
        ("Mass (exact)", r"$m=\sum_e \rho\,(t + h_s t_s / b)\,A_e$")]
y = T1 - 6.6
for lab, eq in rows:
    if lab:
        ax.text(100, y, lab, fontsize=9, weight="bold", color=C["calc"], va="top", zorder=4); y -= 2.8
    ax.text(101, y, eq, fontsize=9, color=INK, va="top", zorder=4); y -= 3.4


box(140, T0, 158, T1, C["con"], "Optimisation")
y = lines(141.3, T1 - 6.5, [r"$\min_{\mathbf{x}}\ m(\mathbf{x})$", "subject to"], size=10.5, dy=3.6)
y = lines(141.3, y - 0.4, [r"$g_F \leq 0$   flutter", r"$g_D \leq 0$   divergence", r"$g_\sigma, g_b \leq 0$",
                           r"      2.5 g / $-$1 g", r"$g_G \leq 0$   gust"], size=9.5, dy=3.2)

ym = 49.5
for (a, b_, lab) in ((30, 33.5, r"$\mathbf{x}$"), (61, 64.5, r"$G$"), (95, 98.5, r"$f,\Phi,\mathbf{u}$"), (137, 140, r"$m,\ g$")):
    arrow((a, ym), (b_, ym)); ax.text((a + b_) / 2, ym + 1.0, lab, ha="center", va="bottom", fontsize=9.5, zorder=6)

# gradient guidance loop (top)
ax.plot([155, 155, 5], [T1, 76, 76], color=C["con"], lw=1.6, ls=(0, (5, 3)), zorder=5, solid_capstyle="butt")
arrow((5, 76), (5, T1), color=C["con"], lw=1.6, ls=(0, (5, 3)), ms=13)
ax.text(80, 76, r"Gradient guidance:  $\partial(m, g)\,/\,\partial(t,\ h_s,\ t_s,\ \mathrm{node\ coordinates})$"
        "     ·     rib count handled by sampling + selection",
        ha="center", va="center", fontsize=10, color=C["con"], zorder=6,
        bbox=dict(fc="white", ec="none", pad=1.5))

# ------------------------------------------------------------------ bottom row
B0, B1 = 1.8, 23.8
box(2.5, B0, 33, B1, C["gen"], "Training designs")
lines(4, B1 - 6.5, ["Parametric layouts (space-filling)", "+ generator samples", r"varied $N_r$, $\theta_i$, spars, sizing",
                    "Same remesher as online loop"], dy=3.2)

box(38, B0, 82, B1, C["tool"], "High-fidelity analysis")
y = lines(39.5, B1 - 6.5, ["FE (shell, uCRM-9 coarse class)", r"  modal: $f_{1..10}$, $\Phi_{1..10}$",
                           r"  static aeroelastic trim at $n$ = 2.5, $-1$, 1 g  $\rightarrow\ \mathbf{u}_n$",
                           "FLAAP (DLM, p-k)", r"  $V_F$ (auxiliary label), aero matrices"], dy=3.2)
image("vg.png", 68.3, B1 - 5.4, 13.2)

box(87, B0, 111, B1, C["ai"], "Dataset & training")
lines(88.5, B1 - 6.5, [r"$\mathcal{D}=\{G,\ f,\ \Phi,\ \mathbf{u}_n\}$", "Train one MGN on all", "outputs jointly"], dy=3.3)

box(116, B0, 158, B1, C["con"], "Verification & retraining")
lines(117.5, B1 - 6.5, ["Top-k candidates from online loop", "→  FE + FLAAP re-analysis (no surrogate)",
                        "→  check margins: flutter, divergence,", "     stress, buckling, gust",
                        r"Surrogate error $>$ tol  $\rightarrow$  add to $\mathcal{D}$"], dy=3.2)

ymb = 12.0
arrow((33, ymb), (38, ymb)); arrow((82, ymb), (87, ymb))
arrow((116, 5.0), (111, 5.0), color=C["con"], ls=(0, (4, 2)))
ax.text(113.5, 6.0, "retrain", ha="center", va="bottom", fontsize=8.5, color=C["con"], zorder=6)
arrow((99, B1), (88, T0), color=C["ai"], lw=1.6)
ax.text(95.6, 29.2, "train", ha="left", va="center", fontsize=9, color=C["ai"], weight="bold", zorder=6,
        bbox=dict(fc="white", ec="none", pad=0.6))
arrow((149, T0), (149, B1), color=C["con"], lw=1.6)
ax.text(150, 29.2, "candidates", ha="left", va="center", fontsize=9, color=C["con"], weight="bold", zorder=6,
        bbox=dict(fc="white", ec="none", pad=0.6))

for ext in ("pdf", "svg", "png"):
    fig.savefig(OUT / f"framework.{ext}", dpi=300 if ext == "png" else None, facecolor="white")
print("ok")
