"""Mode-shape renders from FLAAP modes.txt.  python -I pv_modes.py <paper_dir> <out_dir>"""
import sys
from pathlib import Path
import numpy as np
import pyvista as pv
from PIL import Image

P = Path(sys.argv[1]); OUT = Path(sys.argv[2]); pv.OFF_SCREEN = True
mt = (P / "runs/ucrm_tsd/out_dlm/modes.txt").read_text().splitlines()


def table(name):
    i = mt.index(f"table {name}") + 2; j = mt.index("end", i)
    return np.array([[float(v) for v in ln.split()] for ln in mt[i:j]])


nodes = table("nodes")[:, 1:]; q = table("quads").astype(int) - 1
i_m = mt.index("table modes"); print("\n".join(mt[i_m:i_m + 6]))
cs = np.hstack([np.full((len(q), 1), 4), q]).ravel()
base = pv.PolyData(nodes, cs)
outline = base.extract_feature_edges(boundary_edges=False, feature_edges=True, manifold_edges=False, non_manifold_edges=False, feature_angle=50)
for k in range(4):
    u = table(f"shape.{k + 1}")[:, 1:4]
    tip = nodes[:, 1] > 28.5
    n = np.linalg.norm(u, axis=0); print("mode", k + 1, "component rms x,y,z", np.round(n / n.max(), 3),
                                        "tip uz LE/TE", np.round(u[tip][np.argsort(nodes[tip, 0])][[0, -1], 2], 4))
    s = 2.0 / np.linalg.norm(u, axis=1).max()
    m = pv.PolyData(nodes + s * u, cs); m.point_data["mag"] = np.linalg.norm(u, axis=1) / np.linalg.norm(u, axis=1).max()
    pl = pv.Plotter(window_size=(2200, 1100), off_screen=True); pl.set_background("white")
    pl.add_mesh(outline, color="#9AA5AF", line_width=2.0)
    pl.add_mesh(m, scalars="mag", cmap="YlOrRd", clim=(0, 1), show_scalar_bar=False, smooth_shading=True,
                ambient=0.35, diffuse=0.7, specular=0.1)
    pl.enable_anti_aliasing("ssaa")
    fp = np.array([30.0, 15.0, 5.0])
    pl.camera.focal_point = fp
    pl.camera.position = fp + 60.0 * np.array([0.70, -0.46, 0.45]); pl.enable_parallel_projection()   # ahead of LE, normal to span, above
    pl.camera.up = (0, 0, 1); pl.camera.zoom(1.15)
    f = OUT / f"mode{k + 1}.png"; pl.screenshot(str(f), transparent_background=True); pl.close()
    im = Image.open(f); bb = im.getchannel("A").getbbox(); pad = 20
    im.crop((max(bb[0] - pad, 0), max(bb[1] - pad, 0), min(bb[2] + pad, im.width), min(bb[3] + pad, im.height))).save(f)



