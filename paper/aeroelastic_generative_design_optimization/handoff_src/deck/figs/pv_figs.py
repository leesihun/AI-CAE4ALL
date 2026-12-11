"""pyvista renders (proper depth buffer): wingbox cutaway + 4 mode shapes.  python -I pv_figs.py <paper_dir> <out_dir>"""
import sys, re
from pathlib import Path
import numpy as np
import pyvista as pv

P = Path(sys.argv[1]); OUT = Path(sys.argv[2])
sys.path.insert(0, str(P))
from ucrm_bdf import read_wingbox
pv.OFF_SCREEN = True

bdf = P / "ucrm_raw/x/uCRM9/Mesh/Coarse/FEM/uCRM-9_wingbox_coarse.bdf"
fams = re.findall(r"family\s+(\S+)", bdf.read_text())
grids, quads, pshell, mat2, spc = read_wingbox(bdf)
fam = {pid: fams[i] for i, pid in enumerate(sorted(pshell))}
ids = sorted(grids); row = {g: i for i, g in enumerate(ids)}
pts = np.array([grids[g] for g in ids])

def kind(pid):
    f = fam[pid]
    if "U_SKIN" in f: return 0
    if "L_SKIN" in f: return 1
    if "SPAR" in f: return 2
    if "RIB" in f: return 3
    return 4
K = np.array([kind(q[1]) for q in quads])
conn = np.array([[row[g] for g in q[2:6]] for q in quads])
cells = np.hstack([np.full((len(conn), 1), 4), conn]).ravel()
mesh = pv.PolyData(pts, cells)
cen = pts[conn].mean(1)
COL = {0: "#C9D2DA", 1: "#E6EAEE", 2: "#2E6F8E", 3: "#D98A1C", 4: "#6E7B88"}

def camera(pl, zoom=1.0, elev=42.0, d=58.0, fp=(36.0, 14.0, 4.0)):
    # look from aft-inboard, along the rib planes (ribs edge-on -> lower skin visible between them)
    e = np.radians(elev); h = np.array([0.87, -0.48]) / np.hypot(0.87, 0.48)
    pl.camera.focal_point = fp
    pl.camera.position = (fp[0] + d * np.cos(e) * h[0], fp[1] + d * np.cos(e) * h[1], fp[2] + d * np.sin(e))
    pl.camera.up = (0.0, 0.0, 1.0)
    pl.camera.zoom(zoom)

pl = pv.Plotter(window_size=(2400, 1400), off_screen=True)
pl.set_background("white")
for k in (1, 2, 3, 4, 0):
    m = K == k
    if k == 0: m &= cen[:, 1] > 19.0           # upper skin: cut away inboard of y = 19 m
    if not m.any(): continue
    sub = mesh.extract_cells(np.where(m)[0])
    pl.add_mesh(sub, color=COL[k], show_edges=True, edge_color="#5B6670" if k in (0, 1) else "#40342A",
                line_width=0.25, smooth_shading=False, ambient=0.25, diffuse=0.8, specular=0.05)
pl.enable_anti_aliasing("ssaa")
camera(pl, 1.3, elev=58.0)
pl.screenshot(str(OUT / "wingbox.png"), transparent_background=True)
pl.close()

# ---------------------------------------------------------------- modes from FLAAP modes.txt
mt = (P / "runs/ucrm_tsd/out_dlm/modes.txt").read_text().splitlines()
def table(name):
    i = mt.index(f"table {name}") + 2; j = mt.index("end", i)
    return np.array([[float(v) for v in ln.split()] for ln in mt[i:j]])
nodes = table("nodes")[:, 1:]; q = table("quads").astype(int) - 1
i_m = mt.index("table modes"); freqs = [float(ln.split()[2]) for ln in mt[i_m + 2: i_m + 12]]
# skins only (match FLAAP node numbering to BDF by coordinates)
from scipy.spatial import cKDTree
dist, near = cKDTree(nodes).query(pts[np.unique(conn[K == 0].ravel())])
print("max match dist", dist.max())
skin_nodes = set(near.tolist())
qs = np.array([r for r in q if all(n in skin_nodes for n in r)])
cs = np.hstack([np.full((len(qs), 1), 4), qs]).ravel()
for k in range(4):
    u = table(f"shape.{k + 1}")[:, 1:]
    s = 1.6 / np.abs(u).max()
    m = pv.PolyData(nodes + s * u, cs)
    m.point_data["uz"] = u[:, 2] / np.abs(u[:, 2]).max()
    ref = pv.PolyData(nodes, cs).extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False, non_manifold_edges=False)
    pl = pv.Plotter(window_size=(2000, 1000), off_screen=True)
    pl.set_background("white")
    pl.add_mesh(m, scalars="uz", cmap="RdBu_r", clim=(-1, 1), show_scalar_bar=False, smooth_shading=True,
                ambient=0.3, diffuse=0.75, specular=0.1)
    pl.add_mesh(pv.PolyData(nodes, cs).extract_feature_edges(boundary_edges=True, feature_edges=True,
                manifold_edges=False, non_manifold_edges=False, feature_angle=60), color="#9AA5AF", line_width=1.0)
    pl.enable_anti_aliasing("ssaa")
    camera(pl, 1.15, elev=50.0, d=60.0, fp=(36.0, 15.0, 5.0))
    pl.screenshot(str(OUT / f"mode{k + 1}.png"), transparent_background=True)
    pl.close()
    print("mode", k + 1, freqs[k])


# autocrop transparent margins
from PIL import Image
for f in ["wingbox.png"] + [f"mode{k}.png" for k in range(1, 5)]:
    im = Image.open(OUT / f); bb = im.getchannel("A").getbbox()
    pad = 20; bb = (max(bb[0] - pad, 0), max(bb[1] - pad, 0), min(bb[2] + pad, im.width), min(bb[3] + pad, im.height))
    im.crop(bb).save(OUT / f); print(f, im.crop(bb).size)
