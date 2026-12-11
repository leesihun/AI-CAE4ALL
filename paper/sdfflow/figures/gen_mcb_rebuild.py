"""fig_mcb_rebuild.png for paper/sdfflow/sdfflow.tex: the 2026-10-02 MCB rebuild and how the retrained
default does on it.

  (a) before / after table of the rebuild (static values, as in the original figure)
  (b)-(d) per-shape histograms over the 64 evaluated shapes, for four arms: stage-1 reconstruction, true
          conditions at CFG scale w=1 and w=2, unconditional. Read from
          output/geometry_generation/ex3_mcb/sdfflow/eval_real_conditions/cond_eval.json (rows), with the
          ground-truth genus from dataset/geometry_generation/ex3_mcb.h5 (shapes/<id>.attrs['genus']).

Run from any directory:  python paper/sdfflow/figures/gen_mcb_rebuild.py
"""
import json
import pathlib

import h5py
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
EVAL = REPO / "output/geometry_generation/ex3_mcb/sdfflow/eval_real_conditions/cond_eval.json"
DATA = REPO / "dataset/geometry_generation/ex3_mcb.h5"
plt.rcParams["font.family"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ARMS = [("recon", "reconstruction (stage 1)", "#3b82c4"),
        ("cfg1", "true cond., CFG w=1", "#e68a2e"),
        ("cfg2", "true cond., CFG w=2", "#c2571a"),
        ("uncond", "unconditional", "#8a8f98")]
OLD, NEW = "#117d80", "#6a4c9c"
TABLE = [("train / validation shapes", "1305 / 329", "1320 / 330"),
         ("nuts with hole axis z", "61%", "98%"),
         ("cut-away ground truths", "270 (castle 86%)", "dropped by coverage check"),
         ("ground truths without a hole", "—", "3"),
         ("castle-nut repair", "MeshFix only", "winding number instead"),
         ("number of conditions", "5", "11 (+5 class, hole count)"),
         ("stage-1 validation error", "3.17e-3", "1.51e-3")]


def load():
    d = json.loads(EVAL.read_text())
    with h5py.File(DATA, "r") as f:
        true_g = {r["shape_idx"]: int(f[f"shapes/{r['shape_idx']:05d}"].attrs["genus"]) for r in d["rows"]}
    out = {}
    for arm, _, _ in ARMS:
        rows = [r for r in d["rows"] if r["arm"] == arm]
        out[arm] = dict(dg=np.array([r["genus"] - true_g[r["shape_idx"]] for r in rows]),
                        bodies=np.array([r["bodies"] for r in rows]),
                        vol=np.array([r["rel_volume"] for r in rows if r["rel_volume"] is not None]))
    return out


def table(ax):
    ax.axis("off")
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    ax.text(0.0, 0.88, "(a) Rebuilding the MCB data", fontsize=10.5, va="center")
    ax.text(0.40, 0.775, "before", color=OLD, fontsize=9, va="center")
    ax.text(0.62, 0.775, "new data", color=NEW, fontsize=9, va="center")
    ax.plot([0, 0.99], [0.735, 0.735], color="#d4d4d4", lw=1)
    for i, (lab, a, b) in enumerate(TABLE):
        y = 0.68 - i * 0.0825
        ax.text(0.0, y, lab, fontsize=8.3, va="center")
        ax.text(0.40, y, a, fontsize=8.3, va="center", color=OLD)
        ax.text(0.62, y, b, fontsize=8.3, va="center", color=NEW, weight="bold")
    ax.text(0.0, 0.05, "Retrained with the same new default config (T=128 + remedies, 1000/250 epochs).\n"
                       "64 validation shapes, the same starting noise for every shape.",
            fontsize=7.4, color="#555555", va="center")


def hist(ax, D, key, bins, lo, hi, legend):
    for arm, lab, col in ARMS:
        v = np.clip(D[arm][key], lo, hi)
        ax.hist(v, bins=bins, histtype="step", lw=2, color=col, label=legend(arm, lab))
    ax.legend(fontsize=6.6, loc="upper right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


if __name__ == "__main__":
    D = load()
    fig = plt.figure(figsize=(15, 4.4))
    table(fig.add_axes([0.005, 0.0, 0.315, 1.0]))
    b = fig.add_axes([0.364, 0.152, 0.187, 0.72])
    c = fig.add_axes([0.578, 0.152, 0.187, 0.72])
    d = fig.add_axes([0.796, 0.152, 0.184, 0.72])
    hist(b, D, "dg", np.arange(-1.5, 5.0), -1, 4,
         lambda a, l: f"{l}: correct {100 * np.mean(D[a]['dg'] == 0):.0f}%")
    b.set_xticks([0, 2, 4])
    b.set_title("(b) genus − ground truth", loc="left", fontsize=10)
    hist(c, D, "bodies", np.arange(0.5, 6.0), 1, 5,
         lambda a, l: f"{l}: single body {100 * np.mean(D[a]['bodies'] == 1):.0f}%")
    c.set_xticks([1, 2, 3, 4, 5])
    c.set_title("(c) bodies (slivers < 0.5% of area ignored)", loc="left", fontsize=10)
    hist(d, D, "vol", np.linspace(0, 1, 26), 0, 0.999,
         lambda a, l: f"{l}: median {100 * np.median(D[a]['vol']):.1f}%")
    d.set_xlabel("the last bin collects every larger value", fontsize=8.5)
    d.set_title("(d) volume error / requested volume", loc="left", fontsize=10)
    for ax in (b, c, d):
        ax.set_ylabel("validation shapes")
    fig.savefig(HERE / "fig_mcb_rebuild.png", dpi=150)
    for arm, _, _ in ARMS:
        print(arm, "first volume bin", int(np.sum(D[arm]["vol"] < 0.04)), "n", len(D[arm]["vol"]))
    print("written fig_mcb_rebuild.png")
