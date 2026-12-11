"""Original uCRM-9 configuration figures: plan view of masses / RBE links / SPC, and a labelled 3D render.
python -I -X utf8 config_figs.py <paper_dir> <out_dir>"""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent))
from ucrm_common import Model

P = Path(sys.argv[1]); OUT = Path(sys.argv[2])
plt.rcParams.update({"font.family": "Arial", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
INK, MUT = "#1A2230", "#6E7B88"
C = dict(spar="#2E6F8E", rib="#D98A1C", eng="#C0533A", lete="#7A4E9C", fuel="#2E86C1", spc="#3E8E3A", mnt="#3B4650")
M = Model(P); X = M.XYZ
eng = M.masses("uCRM-9_engine_mass_coarse.bdf"); lete = M.masses("uCRM-9_LETE_masses_coarse.bdf")
fuel = M.masses("uCRM-9_fuel_mass_full_coarse.bdf")
gp = lambda D, n: M.xyz(n, D["g"])
ends = M.rib_ends()
spc123456 = X[M.spc["654321"]]; spc3 = X[M.spc["3"]]; spc1 = X[M.spc["1"]]
info = {}

# ---------------------------------------------------------------- plan view
fig, ax = plt.subplots(figsize=(7.4, 6.2))
ax.fill(np.r_[M.ty, M.ty[::-1]], np.r_[M.txle, M.txte[::-1]], color="#F2F5F7", ec=MUT, lw=1.1, zorder=1)
ax.add_collection(LineCollection([[(p0[1], p0[0]), (p1[1], p1[0])] for p0, p1 in ends.values()], colors=C["rib"], lw=0.8, alpha=0.8, zorder=2))
for k in ("fs", "rs"):
    yy, xx, _ = M.spar(k); ax.plot(yy, xx, color=C["spar"], lw=2.0, zorder=3)
mq = X[M.Q[M.QK == "mnt"]]
ax.add_collection(PolyCollection([q[:, [1, 0]] for q in mq], facecolors=C["mnt"], edgecolors=C["mnt"], lw=0.6, zorder=4))
# fuel
fm = np.array([m for n, m in fuel["conm2"]]); fpnt = np.array([gp(fuel, n) for n, m in fuel["conm2"]])
segs = []
for ref, nodes in fuel["rbe3"]:
    p = gp(fuel, ref); segs += [[(p[1], p[0]), (X[M.gix[n]][1], X[M.gix[n]][0])] for n in nodes]
ax.add_collection(LineCollection(segs, colors=C["fuel"], lw=0.35, alpha=0.35, zorder=5))
ax.scatter(fpnt[:, 1], fpnt[:, 0], s=fm / 12, color=C["fuel"], alpha=0.55, ec="white", lw=0.5, zorder=6)
# LE/TE
lm = np.array([m for n, m in lete["conm2"]]); lp = np.array([gp(lete, n) for n, m in lete["conm2"]])
segs = []
for ref, nodes in lete["rbe3"]:
    p = gp(lete, ref); segs += [[(p[1], p[0]), (X[M.gix[n]][1], X[M.gix[n]][0])] for n in nodes]
ax.add_collection(LineCollection(segs, colors=C["lete"], lw=0.8, alpha=0.8, zorder=7))
ax.scatter(lp[:, 1], lp[:, 0], s=lm / 2.2, color=C["lete"], ec="white", lw=0.6, zorder=8, marker="D")
# engine: CONM2 -> RBE2 -> hub -> RBE3 -> 8 wing nodes
ep = np.array([gp(eng, n) for n, m in eng["conm2"]]); em = np.array([m for n, m in eng["conm2"]])
hub_ref, hub_nodes = eng["rbe3"][0]; hub = gp(eng, hub_ref)
segs = []
for gn, gm in eng["rbe2"]:
    a = gp(eng, gn); segs += [[(a[1], a[0]), (gp(eng, g)[1], gp(eng, g)[0])] for g in gm]
ax.add_collection(LineCollection(segs, colors=C["eng"], lw=0.7, alpha=0.6, zorder=8))
ax.add_collection(LineCollection([[(hub[1], hub[0]), (X[M.gix[n]][1], X[M.gix[n]][0])] for n in hub_nodes],
                                 colors=C["eng"], lw=1.4, linestyles=(0, (3, 1.5)), zorder=9))
ax.scatter(ep[:, 1], ep[:, 0], s=em / 8, color=C["eng"], ec="white", lw=0.5, zorder=9)
cg = (ep * em[:, None]).sum(0) / em.sum()
ax.plot(cg[1], cg[0], marker="+", ms=12, mew=2, color=INK, zorder=10)
info["engine"] = dict(cg=cg.tolist(), hub=hub.tolist(), rbe2=[(gn, len(gm)) for gn, gm in eng["rbe2"]][:3], n_rbe2=len(eng["rbe2"]))
# SPC
ax.plot([0, 0], [spc123456[:, 0].min(), spc123456[:, 0].max()], color=C["spc"], lw=5, solid_capstyle="butt", zorder=10)
ax.plot([3.10, 3.10], [spc3[:, 0].min(), spc3[:, 0].max()], color=C["spc"], lw=2.4, ls=(0, (2, 1.2)), zorder=10)
ax.plot(spc1[:, 1], spc1[:, 0], ls="", marker=">", ms=6, color=C["spc"], mec="white", mew=0.5, zorder=11)
info["spc1_xyz"] = np.round(spc1, 3).tolist()
# labels
kw = dict(fontsize=8.6, color=INK, zorder=12)
ax.annotate("Engine 7,501 kg\n13 CONM2 → RBE2 → RBE3\n(8 nodes, ribs 16–18)", xy=(cg[1], cg[0]), xytext=(15.2, 23.6),
            arrowprops=dict(arrowstyle="-", color=C["eng"], lw=0.8), color=C["eng"], fontsize=8.6, zorder=12)
ax.annotate("LE devices: 9 CONM2 (1,200 kg)\nRBE3 → front spar ∩ rib", xy=(lp[3, 1], lp[3, 0]), xytext=(17.0, 28.6),
            arrowprops=dict(arrowstyle="-", color=C["lete"], lw=0.8), color=C["lete"], fontsize=8.6, zorder=12)
ite = np.argmax(lp[:, 0] - np.interp(lp[:, 1], M.ty, M.txle) > 0.5 * (np.interp(lp[:, 1], M.ty, M.txte) - np.interp(lp[:, 1], M.ty, M.txle)))
te_idx = [i for i in range(len(lp)) if lp[i, 0] > np.interp(lp[i, 1], M.ty, 0.5 * (M.txle + M.txte))]
ax.annotate("TE devices: 9 CONM2 (2,469 kg)\nRBE3 → rear spar ∩ rib", xy=(lp[te_idx[4], 1], lp[te_idx[4], 0]), xytext=(15.0, 45.6),
            arrowprops=dict(arrowstyle="-", color=C["lete"], lw=0.8), color=C["lete"], fontsize=8.6, zorder=12)
ax.annotate("Fuel: 43 CONM2, one per bay\nRBE3 → lower skin / spar / rib\n55,000 kg full · 11,000 kg at 20 %", xy=(fpnt[20, 1], fpnt[20, 0]),
            xytext=(20.2, 35.3), arrowprops=dict(arrowstyle="-", color=C["fuel"], lw=0.8), color=C["fuel"], fontsize=8.6, zorder=12)
ax.annotate("SPC 123456 (all 6 DOF)\nrib 00 at y = 0, 762 nodes", xy=(0, spc123456[:, 0].max()), xytext=(0.2, 44.4),
            arrowprops=dict(arrowstyle="-", color=C["spc"], lw=0.8, relpos=(0.02, 1.0)), color=C["spc"], fontsize=8.6, zorder=12)
ax.annotate("SPC 3 (z) at y = 3.10, 668 nodes\nSPC 1 (x) on rib 04, 11 nodes", xy=(3.10, spc3[:, 0].max()), xytext=(4.4, 40.5),
            arrowprops=dict(arrowstyle="-", color=C["spc"], lw=0.8, relpos=(0.02, 1.0)), color=C["spc"], fontsize=8.6, zorder=12)
ax.set_xlim(-0.6, 31.5); ax.set_ylim(48.6, 21.6); ax.set_aspect("equal")
ax.set_xlabel("Spanwise y [m]"); ax.set_ylabel("Streamwise x [m]")
for s in ("left", "bottom"): ax.spines[s].set_color("#9AA5AF")
ax.tick_params(colors="#4A5560")
fig.tight_layout(); fig.savefig(OUT / "cfg_plan.png", transparent=True); plt.close(fig)
info["lete_le_total"] = float(sum(lm[i] for i in range(len(lp)) if i not in te_idx)); info["lete_te_total"] = float(lm[te_idx].sum())
print(json.dumps(info, indent=0, default=float))

# ---------------------------------------------------------------- 3D render
import pyvista as pv
from PIL import Image
pv.OFF_SCREEN = True
cells = np.hstack([np.full((len(M.Q), 1), 4), M.Q]).ravel()
mesh = pv.PolyData(X, cells)
pl = pv.Plotter(window_size=(2400, 1400), off_screen=True); pl.set_background("white")
COL = {"ls": "#E3E8EC", "fs": C["spar"], "rs": C["spar"], "rib": C["rib"], "mnt": C["mnt"], "us": "#C9D2DA"}
for k in ("ls", "fs", "rs", "rib", "mnt", "us"):
    m = M.QK == k
    if k == "us": m &= M.QC[:, 1] > 21.0
    sub = mesh.extract_cells(np.where(m)[0])
    pl.add_mesh(sub, color=COL[k], show_edges=k in ("ls", "us"), edge_color="#8C969F", line_width=0.2,
                ambient=0.3, diffuse=0.75, specular=0.05, opacity=1.0)
def spheres(pts, ms, color, scale):
    for p, m in zip(pts, ms):
        pl.add_mesh(pv.Sphere(radius=scale * m ** (1 / 3), center=p, theta_resolution=24, phi_resolution=24), color=color,
                    ambient=0.35, diffuse=0.7, specular=0.2, smooth_shading=True)
def links(pairs, color, w):
    if not pairs: return
    pts = np.array([q for ab in pairs for q in ab]); n = len(pairs)
    ln = pv.PolyData(pts); ln.lines = np.hstack([np.full((n, 1), 2), np.arange(2 * n).reshape(-1, 2)]).ravel()
    pl.add_mesh(ln, color=color, line_width=w)
spheres(ep, em, C["eng"], 0.035); spheres(lp, lm, C["lete"], 0.045); spheres(fpnt, fm * 0.2, C["fuel"], 0.045)
links([(gp(eng, gn), gp(eng, g)) for gn, gm in eng["rbe2"] for g in gm], C["eng"], 2)
links([(hub, X[M.gix[n]]) for n in hub_nodes], C["eng"], 4)
links([(gp(lete, r), X[M.gix[n]]) for r, ns in lete["rbe3"] for n in ns], C["lete"], 2.5)
links([(gp(fuel, r), X[M.gix[n]]) for r, ns in fuel["rbe3"] for n in ns], C["fuel"], 1.2)
pl.add_mesh(pv.PolyData(spc123456), color=C["spc"], point_size=9, render_points_as_spheres=True)
pl.add_mesh(pv.PolyData(spc3), color="#7FBF6A", point_size=7, render_points_as_spheres=True)
pl.enable_anti_aliasing("ssaa")
fp = np.array([33.0, 13.0, 3.5]); e = np.radians(40.0); h = np.array([0.80, -0.60]); d = 62.0
pl.camera.focal_point = fp; pl.camera.position = (fp[0] + d * np.cos(e) * h[0], fp[1] + d * np.cos(e) * h[1], fp[2] + d * np.sin(e))
pl.camera.up = (0, 0, 1); pl.camera.zoom(1.25)
f3 = OUT / "cfg3d_raw.png"; pl.screenshot(str(f3), transparent_background=True)
ren = pl.renderer
def to_px(p):
    ren.SetWorldPoint(p[0], p[1], p[2], 1.0); ren.WorldToDisplay(); x, y, _ = ren.GetDisplayPoint()
    return x, pl.window_size[1] - y
anchors = {
    "eng": to_px(cg), "le": to_px(lp[4]), "te": to_px(lp[te_idx[3]]), "fuel": to_px(fpnt[25]),
    "spc0": to_px(spc123456.mean(0)), "spc3": to_px(spc3[np.argmax(spc3[:, 0])]),
    "fs": to_px(X[M.nodes_of(M.QK == "fs")][np.argmin(np.abs(X[M.nodes_of(M.QK == "fs")][:, 1] - 16))]),
    "rs": to_px(X[M.nodes_of(M.QK == "rs")][np.argmin(np.abs(X[M.nodes_of(M.QK == "rs")][:, 1] - 8))]),
    "rib": to_px(np.r_[0.5 * (ends[30][0] + ends[30][1]), 4.3]), "us": to_px(np.array([44.0, 25.0, 4.7])),
    "cb": to_px(np.array([30.0, 1.5, 3.9]))}
pl.close()
im = Image.open(f3); bb = im.getchannel("A").getbbox(); pad = 10
bb = (max(bb[0] - pad, 0), max(bb[1] - pad, 0), min(bb[2] + pad, im.width), min(bb[3] + pad, im.height)); im = im.crop(bb)
A = {k: (v[0] - bb[0], v[1] - bb[1]) for k, v in anchors.items()}
W, Hh = im.size
fig = plt.figure(figsize=(W / 300 * 1.0, Hh / 300 * 1.0), dpi=300); ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(im); ax.axis("off")
lab = {"eng": ("Engine CONM2 ×13\n→ RBE2 → RBE3", C["eng"], (-0.02, 0.22)),
       "le": ("LE device masses\n(RBE3 → front spar)", C["lete"], (0.0, 0.10)),
       "te": ("TE device masses\n(RBE3 → rear spar)", C["lete"], (0.06, -0.12)),
       "fuel": ("Fuel CONM2 per bay\n(RBE3 → lower skin)", C["fuel"], (0.10, 0.12)),
       "spc0": ("SPC 123456\n(rib 00, y = 0)", C["spc"], (-0.08, -0.16)),
       "spc3": ("SPC 3 at y = 3.10", C["spc"], (0.05, -0.16)),
       "fs": ("Front spar", C["spar"], (0.02, -0.14)), "rs": ("Rear spar", C["spar"], (-0.06, 0.16)),
       "rib": ("Ribs 00–48", C["rib"], (0.05, -0.16)), "us": ("Upper skin\n(cut away y < 21 m)", MUT, (0.04, 0.14)),
       "cb": ("Centre box\n(ribs 00–04)", INK, (-0.05, 0.14))}
for k, (t, c, (ox, oy)) in lab.items():
    x, y = A[k]; tx_, ty_ = x + ox * W, y - oy * Hh
    ax.annotate(t, xy=(x, y), xytext=(tx_, ty_), fontsize=7.2, color=c, ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color=c, lw=0.7), bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
ax.set_xlim(-0.12 * W, 1.12 * W); ax.set_ylim(1.15 * Hh, -0.15 * Hh)
fig.savefig(OUT / "cfg3d.png", transparent=True, dpi=300); plt.close(fig)
print("anchors", {k: (round(v[0]), round(v[1])) for k, v in A.items()}, "size", W, Hh)
