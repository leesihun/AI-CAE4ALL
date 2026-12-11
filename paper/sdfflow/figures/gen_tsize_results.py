"""fig_tsize_results.png for paper/sdfflow/sdfflow.tex (fig:tsize): summary of the latent-size study.

The original figure had no generator; every value below is copied from it (and agrees with the paper's
generation table: single-body rates, pull indices). 32 unconditional samples per run.

  (a) DeepJEB stage-2 runs: single-body rate unconditional / with true conditions / inversion of real shapes
  (b) pull index of unconditional samples toward training shapes (0 = as far as unseen shapes)
  (c) stage-1 validation reconstruction error at the last epoch

Run from any directory:  python paper/sdfflow/figures/gen_tsize_results.py
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = pathlib.Path(__file__).resolve().parent
plt.rcParams["font.family"] = ["DejaVu Sans"]

UNC, CON, INV = "#4c72b0", "#dd8452", "#55a868"
C32, C128, C512 = "#2b7bba", "#59a14f", "#7b3fb5"

# (a) run, tick label, T, unconditional, true conditions, inversion
RUNS = [("J3", "T=32", 32, 72, 100, 96), ("K4", "2000 ep", 32, 81, 91, 96),
        ("J4", "T=128", 128, 59, 72, 88), ("K16", "all three", 128, 72, 78, 92),
        ("J1", "T=512", 512, 31, 38, 54), ("K1", "2000 ep", 512, 38, 53, 67),
        ("K6", "shift", 512, 44, 69, 71), ("K2", "K=8 draws", 512, 47, 62, 83),
        ("K3", "big DiT", 512, 56, 72, 71), ("K12", "K=8+shift", 512, 66, 72, 79),
        ("K15", "all three", 512, 84, 81, 71), ("K17", "all three,\nseed 7", 512, 66, 84, 92)]
# (b) dataset -> [(tick label, colour, light = with remedies, pull index)]
PULL = {"DeepJEB": [("32", C32, False, -0.10), ("128", C128, False, 0.12), ("128 all three", C128, True, 0.19),
                    ("512", C512, False, 0.62), ("512 shift", C512, True, 0.66), ("512 K=8 draws", C512, True, 0.16),
                    ("512 all three", C512, True, 0.16), ("512 all three, seed 7", C512, True, 0.26)],
        "MCB": [("32", C32, False, -0.34), ("512", C512, False, 0.48), ("512 shift", C512, True, 0.53),
                ("512 K=8+shift", C512, True, 0.26)],
        "DrivAerML": [("32", C32, False, -0.16), ("512", C512, False, 1.00), ("512 shift", C512, True, 1.18),
                      ("512 K=8+shift", C512, True, 0.72)]}
# (c) tick label, colour, reconstruction error x 1e-3, x position
RECON = [("JEB\n32", C32, 2.64, 0), ("JEB\n128", C128, 1.54, 1), ("JEB\n512", C512, 1.03, 2),
         ("MCB\n32", C32, 6.81, 3.65), ("MCB\n512", C512, 1.72, 4.65),
         ("DrivAer\n32", C32, 1.33, 6.3), ("DrivAer\n512", C512, 1.19, 7.3)]


def panel_a(ax):
    w = 0.27
    for i, (_, _, _, u, c, v) in enumerate(RUNS):
        for k, (val, col) in enumerate(((u, UNC), (c, CON), (v, INV))):
            x = i + (k - 1) * w
            ax.bar(x, val, w, color=col, label=("unconditional", "true conditions", "inversion of real shapes")[k]
                   if i == 0 else None)
            ax.text(x, val + 0.8, f"{val}", ha="center", va="bottom", fontsize=6.5)
    for val, col in ((RUNS[0][3], UNC), (RUNS[0][4], CON), (RUNS[0][5], INV)):
        ax.axhline(val, color=col, ls="--", lw=0.9)
    ax.set_xticks(range(len(RUNS)), [f"{r}\n{lab}" for r, lab, *_ in RUNS], fontsize=8)
    ax.set_xlim(-0.5, len(RUNS) - 0.5)
    ax.set_ylim(0, 118)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("single-body rate (%)")
    for lo, hi, T, col in ((0, 2, 32, "#4b8fc4"), (2, 4, 128, "#72af69"), (4, 12, 512, "#8f5cc0")):
        ax.add_patch(Rectangle((lo - 0.5, 113), hi - lo, 5, color=col, clip_on=False, lw=0))
        ax.text((lo + hi - 1) / 2, 115.5, f"T={T}", ha="center", va="center", color="white", fontsize=8.5,
                weight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.955), ncol=3, fontsize=8.5)
    ax.set_title("(a) DeepJEB: stage-2 generation quality per remedy (dashed = J3; K15 and K17 differ only in seed)",
                 loc="left", fontsize=10)


def panel_b(ax):
    x0, ticks, labs = 0.0, [], []
    for ds, bars in PULL.items():
        xs = [x0 + i for i in range(len(bars))]
        for x, (lab, col, light, v) in zip(xs, bars):
            ax.bar(x, v, 0.8, color=col, alpha=0.55 if light else 1.0)
            ax.text(x, v + (0.02 if v >= 0 else -0.05), f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=6.5)
            ticks.append(x), labs.append(lab)
        ax.text((xs[0] + xs[-1]) / 2, 1.27, ds, ha="center", va="center", fontsize=9.5, weight="bold")
        x0 = xs[-1] + 1.8
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(ticks, labs, rotation=50, ha="right", rotation_mode="anchor", fontsize=8)
    ax.set_xlim(-0.8, ticks[-1] + 0.8)
    ax.set_ylim(-0.45, 1.38)
    ax.set_ylabel("pull index (0 = as far as unseen shapes)")
    ax.set_title("(b) Pull of unconditional samples toward training shapes", loc="left", fontsize=10)


def panel_c(ax):
    for lab, col, v, x in RECON:
        ax.bar(x, v, 0.8, color=col)
        ax.text(x, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks([r[3] for r in RECON], [r[0] for r in RECON], fontsize=6.5)
    ax.set_xlim(-0.7, 8.0)
    ax.set_ylim(0, 7.2)
    ax.set_ylabel("stage-1 reconstruction error ×10$^{-3}$ (lower is better)")
    for T, col in ((32, C32), (128, C128), (512, C512)):
        ax.bar(0, 0, color=col, label=f"T={T}")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("(c) Stage-1 reconstruction", loc="left", fontsize=10)


if __name__ == "__main__":
    fig, axs = plt.subplots(1, 3, figsize=(18.9, 5.1), gridspec_kw=dict(width_ratios=[3, 2.18, 1]))
    panel_a(axs[0]), panel_b(axs[1]), panel_c(axs[2])
    fig.tight_layout()
    fig.savefig(HERE / "fig_tsize_results.png", dpi=160)
    print("written fig_tsize_results.png")
