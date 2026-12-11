"""Real-data figures for the aeroelastic GDO deck (uCRM-9 coarse, Brooks et al. 2018; FLAAP DLM run).
usage: python -I figs.py <paper_dir> <out_dir>"""
import sys, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.collections import PolyCollection, LineCollection
from matplotlib.patches import Polygon, Rectangle, FancyArrowPatch

P = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(P))
from ucrm_bdf import read_wingbox

plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "stix", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
INK, GRID = "#1A2230", "#D5DBE1"
COL = dict(skin="#B9C3CC", spar="#2E6F8E", rib="#D98A1C", fixed="#8A949E")

bdf = P / "ucrm_raw/x/uCRM9/Mesh/Coarse/FEM/uCRM-9_wingbox_coarse.bdf"
fams = re.findall(r"family\s+(\S+)", bdf.read_text())
grids, quads, pshell, mat2, spc = read_wingbox(bdf)
pids = sorted(pshell)
assert len(pids) == len(fams), (len(pids), len(fams))
fam = {pid: fams[i] for i, pid in enumerate(pids)}
X = {k: np.array(v) for k, v in grids.items()}


def kind(pid):
    f = fam[pid]
    if "SKIN" in f: return "uskin" if "U_SKIN" in f else "lskin"
    if "SPAR" in f: return "spar"
    if "RIB" in f: return "rib"
    return "other"


polys = {k: [] for k in ("uskin", "lskin", "spar", "rib", "other")}
for e, pid, a, b, c, d in quads:
    polys[kind(pid)].append(np.array([X[a], X[b], X[c], X[d]]))
for k, v in polys.items():
    v = np.array(v); polys[k] = v
    print(k, len(v), "zmean %.2f" % v[..., 2].mean() if len(v) else "")

from matplotlib.lines import Line2D
# ---------------------------------------------------------------- 2) planform + design variables
tab = np.loadtxt(P / "ucrm_planform_table.txt")
y, xle, xte = tab[:, 0], tab[:, 1], tab[:, 3]
fig, ax = plt.subplots(figsize=(6.6, 5.6))
ax.fill(np.r_[y, y[::-1]], np.r_[xle, xte[::-1]], color="#F2F5F7", ec="#6E7B88", lw=1.2, zorder=1)
# spar traces from BDF (min/max x of spar elements per span station)
def trace(pp, which):
    c = pp.reshape(-1, 3); ys = np.round(c[:, 1], 1)
    u = np.unique(ys); xs = np.array([c[ys == v, 0].mean() for v in u]); return u, xs
sp = polys["spar"]; cen = sp.mean(1)
# split front/rear by local chord fraction
xl = np.interp(cen[:, 1], y, xle); xt = np.interp(cen[:, 1], y, xte); xc = (cen[:, 0] - xl) / (xt - xl)
for m, lab in ((xc < 0.4, "front"), (xc >= 0.4, "rear")):
    yy, xx = trace(sp[m], lab); o = np.argsort(yy)
    ax.plot(yy[o], xx[o], color=COL["spar"], lw=2.4, zorder=4, solid_capstyle="round")
# ribs as plan-view segments
rb = polys["rib"]
from collections import defaultdict
ribseg = defaultdict(list)
for e, pid, a, b, c, d in quads:
    if kind(pid) == "rib": ribseg[pid] += [X[a], X[b], X[c], X[d]]
segs = []
for pid, pts in ribseg.items():
    pts = np.array(pts); i0, i1 = pts[:, 0].argmin(), pts[:, 0].argmax()
    segs.append([(pts[i0, 1], pts[i0, 0]), (pts[i1, 1], pts[i1, 0])])
ax.add_collection(LineCollection(segs, colors=COL["rib"], lw=1.1, zorder=3))
# reference stations
for yv, lab in ((3.10, "Wing root\ny = 3.10 m"), (10.87, "Trailing-edge\nkink\ny = 10.87 m")):
    ax.axvline(yv, color="#6E7B88", ls=(0, (4, 3)), lw=0.9, zorder=2)
    ax.text(yv + 0.3, 48.4, lab, fontsize=9, color="#4A5560", va="bottom", linespacing=1.15)
# spar control points (root fixed, 3 free per spar)
cy = np.array([3.10, 10.87, 20.0, 29.0])
for fr in (0.098, 0.60):
    xs_ = np.interp(cy, y, xle) + fr * (np.interp(cy, y, xte) - np.interp(cy, y, xle))
    ax.plot(cy[:1], xs_[:1], "s", ms=8, mfc="white", mec=INK, mew=1.4, zorder=6)
    ax.plot(cy[1:], xs_[1:], "o", ms=8, mfc="#C0533A", mec="white", mew=1.0, zorder=6)
    for yy_, xx_ in zip(cy[1:], xs_[1:]):
        ax.annotate("", xy=(yy_, xx_ - 1.2), xytext=(yy_, xx_ + 1.2),
                    arrowprops=dict(arrowstyle="<->", color="#C0533A", lw=1.0), zorder=5)
ax.text(29.9, 43.4, "tip\ny = 29.38 m", fontsize=9, color="#4A5560", va="bottom", ha="left")
ax.set_xlim(-0.5, 34.5); ax.set_ylim(49, 19.3)
ax.set_aspect("equal"); ax.set_xlabel("Spanwise y [m]"); ax.set_ylabel("Streamwise x [m]")
ax.spines["left"].set_color("#9AA5AF"); ax.spines["bottom"].set_color("#9AA5AF")
leg = [Line2D([], [], color=COL["spar"], lw=2.4, label="Spars (baseline)"),
       Line2D([], [], color=COL["rib"], lw=1.2, label="Ribs (baseline: 49)"),
       Line2D([], [], marker="s", ls="", ms=7, mfc="white", mec=INK, label="Spar point fixed at wing root"),
       Line2D([], [], marker="o", ls="", ms=7, mfc="#C0533A", mec="white", label="Free spar control point (x/c)")]
ax.legend(handles=leg, loc="upper right", frameon=False, fontsize=9, bbox_to_anchor=(1.02, 1.0))
fig.tight_layout(); fig.savefig(OUT / "planform_dv.png", dpi=260, transparent=True); plt.close(fig)

# ---------------------------------------------------------------- 3) stiffened panel section
fig, ax = plt.subplots(figsize=(4.2, 1.9))
b, t, hs, ts = 1.0, 0.06, 0.55, 0.07
ax.add_patch(Rectangle((-0.3, 0), 2 * b + 0.6, t, color="#B9C3CC", ec="#6E7B88", lw=0.8))
for k in range(3):
    ax.add_patch(Rectangle((k * b - ts / 2, t), ts, hs, color="#2E6F8E", ec="#1B4659", lw=0.8))
def dim(x0, y0, x1, y1, txt, off=(0, 0), ha="center"):
    ax.annotate("", xy=(x0, y0), xytext=(x1, y1), arrowprops=dict(arrowstyle="<->", lw=0.9, color=INK, shrinkA=0, shrinkB=0))
    ax.text((x0 + x1) / 2 + off[0], (y0 + y1) / 2 + off[1], txt, ha=ha, va="center", fontsize=12)
dim(0.0, t + hs + 0.12, b, t + hs + 0.12, r"$b = 0.15$ m (fixed)", (0, 0.1))
dim(b + 0.18, t, b + 0.18, t + hs, r"$h_s$", (0.12, 0))
xt_ = 2 * b + 0.45
ax.annotate("", xy=(xt_, t), xytext=(xt_, t + 0.22), arrowprops=dict(arrowstyle="->", lw=0.9, color=INK))
ax.annotate("", xy=(xt_, 0), xytext=(xt_, -0.22), arrowprops=dict(arrowstyle="->", lw=0.9, color=INK))
ax.text(xt_ + 0.08, t / 2, r"$t$", fontsize=12, va="center")
ax.annotate(r"$t_s$", xy=(2 * b + ts / 2, t + 0.35), xytext=(2 * b + 0.3, t + 0.42), fontsize=12,
            arrowprops=dict(arrowstyle="-", lw=0.7, color=INK))
ax.set_xlim(-0.4, 2.8); ax.set_ylim(-0.25, 0.95); ax.set_aspect("equal"); ax.axis("off")
fig.savefig(OUT / "panel.png", dpi=300, bbox_inches="tight", pad_inches=0.02, transparent=True); plt.close(fig)

# ---------------------------------------------------------------- 5) V-g / V-f (p-k, DLM M0.85)
d = P / "runs/ucrm_tsd/out_dlm/flutter_pk"
rho = 0.3494; eas = lambda v: v * np.sqrt(rho / 1.225)
Vlim_tas = 212.8 / np.sqrt(rho / 1.225)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.0, 5.0), sharex=True, gridspec_kw=dict(hspace=0.12))
cm = plt.cm.tab10
for m in range(1, 11):
    D = np.loadtxt(d / f"pk_results_mode{m}.dat")
    V, g, f = D[:, 0], D[:, 1], D[:, 2]
    hl = m == 2
    kw = dict(color="#C0533A" if hl else "#9AA5AF", lw=2.2 if hl else 0.9, zorder=3 if hl else 2)
    a1.plot(eas(V), g, **kw); a2.plot(eas(V), f, **kw)
    if hl: a1.text(eas(V[-1]) + 3, g[-1], "mode 2", color="#C0533A", fontsize=9, va="center")
Vf = 360.5487
for a in (a1, a2):
    a.axvline(eas(Vf), color=INK, lw=1.0, ls=(0, (3, 2)))
    a.axvline(212.8, color="#4F8A4C", lw=1.4)
    a.grid(color=GRID, lw=0.6); a.spines["left"].set_color("#9AA5AF"); a.spines["bottom"].set_color("#9AA5AF")
a1.axhline(0, color=INK, lw=0.8)
a1.set_ylim(-0.32, 0.06); a1.set_ylabel("Damping $g$")
a2.set_ylabel("Frequency [Hz]"); a2.set_xlabel("Equivalent airspeed [m/s EAS]")
a1.text(eas(Vf) - 3, 0.045, f"$V_F$ = {eas(Vf):.1f}", ha="right", fontsize=10, color=INK)
a1.text(212.8 + 3, 0.045, "1.15 $V_D$ = 212.8", ha="left", fontsize=10, color="#4F8A4C")
a1.plot(eas(Vf), 0, "o", color=INK, ms=5, zorder=5)
fig.savefig(OUT / "vg.png", dpi=260, bbox_inches="tight", pad_inches=0.03, transparent=True); plt.close(fig)
print("Vf EAS", eas(Vf), "limit TAS", Vlim_tas)
