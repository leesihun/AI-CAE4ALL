"""fig_aerozoo_intro.png: what AeroZoo (nvidia/AeroZoo v1.3, CC-BY-4.0) is, from the 4 cases already on disk + the metadata.

python -I -B gen_aerozoo_intro.py <aerozoo raw root> <out png>
<root> holds boundary/<case>/{.done, case-manifest.json, domain.pdmsh/_tensordict/...} and meta/{index.json, splits/cases.json}
Only the boundary part of each sample was downloaded (no interior volume), so this shows the body surfaces.
"""
import collections
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from render3d import render, to_pv

root, out = sys.argv[1:3]
DT = {"torch.float32": np.float32, "torch.int64": np.int64, "torch.bool": np.bool_, "torch.uint8": np.uint8}


def td(path):
    """Read every leaf of one memory-mapped TensorDict directory into {name: array} (no torch, no pickle)."""
    meta = json.load(open(os.path.join(path, "meta.json")))
    outd = {}
    for k, v in meta.items():
        if isinstance(v, dict) and "dtype" in v:
            if 0 in v["shape"]:  # empty tensors are not written
                outd[k] = np.zeros(v["shape"], DT[v["dtype"]])
                continue
            a =np.fromfile(os.path.join(path, k + ".memmap"), dtype=DT[v["dtype"]])
            outd[k] = a.reshape(v["shape"]) if v["shape"] else a[0]
    return outd


def leaf(case, *parts):
    return td(os.path.join(case, "domain.pdmsh", "_tensordict", *parts))


cases_meta = {c["case_id"]: c for c in json.load(open(os.path.join(root, "meta", "splits", "cases.json")))["cases"]}
index = json.load(open(os.path.join(root, "meta", "index.json")))["samples"]
done = sorted(d for d in glob.glob(os.path.join(root, "boundary", "case-*")) if os.path.exists(os.path.join(d, ".done")))

import pyvista as pv
from render3d import crop


def setup_img(walls, body, uh, view, size=(900, 750)):
    """Enclosure walls translucent, body solid, an arrow for the reference inflow direction."""
    p = pv.Plotter(off_screen=True, window_size=size)
    p.set_background("white")
    p.add_mesh(walls, color="#9db4cf", opacity=0.18, smooth_shading=False)
    p.add_mesh(walls.extract_feature_edges(40), color="#556677", line_width=1.0)
    p.add_mesh(body, color="#d62728", smooth_shading=True)
    L = walls.length
    p.add_mesh(pv.Arrow(start=np.array(walls.center) - uh * 0.55 * L, direction=uh, scale=0.22 * L), color="#222222")
    d = np.asarray(view, float)
    p.camera_position = [tuple(np.array(walls.center) + d / np.linalg.norm(d) * L), tuple(walls.center), (0, 1, 0)]
    p.reset_camera()
    p.enable_anti_aliasing("ssaa")
    img = p.screenshot(return_img=True)
    p.close()
    return crop(img)


fig = plt.figure(figsize=(17, 17))
outer = fig.add_gridspec(4, 1, height_ratios=[1, 0.9, 0.9, 0.85], hspace=0.42)
top = [outer[i].subgridspec(1, len(done), wspace=0.12) for i in range(3)]

for k, case in enumerate(done):
    cid = os.path.basename(case)
    cm = cases_meta[cid]
    ref = leaf(case, "global_data", "reference")
    phys = leaf(case, "global_data", "physics")
    q = float(ref["dynamic_pressure"])
    U = ref["velocity"].astype(float)
    Re = float(ref["speed"]) * float(ref["length"]) / float(phys["kinematic_viscosity"])
    parts = []
    for b in ("no_slip", "slip"):
        p = os.path.join(case, "domain.pdmsh", "_tensordict", "boundaries", b, "_tensordict")
        if not os.path.isdir(p):
            continue
        g = td(p)
        sol = td(os.path.join(p, "cell_data", "solution"))
        m = to_pv(g["points"], g["cells"])
        m.cell_data["cp"] = sol["gauge_pressure"].astype(float) / q
        m.cell_data["slip"] = np.full(m.n_cells, b == "slip")
        ann = os.path.join(p, "cell_data", "annotation")
        m.cell_data["body"] = td(ann)["body_id"] == 1 if os.path.exists(os.path.join(ann, "body_id.memmap"))             else np.zeros(m.n_cells, bool)
        if b == "no_slip":
            tau = td(os.path.join(p, "cell_data", "derived"))["wall_shear_stress"].astype(float)
            m.cell_data["cf"] = np.linalg.norm(tau, axis=1) / q
        else:
            m.cell_data["cf"] = np.full(m.n_cells, np.nan)
        parts.append(m)
    surf = parts[0].merge(parts[1:]) if len(parts) > 1 else parts[0]
    surf = surf.extract_surface(algorithm="dataset_surface")
    isb = surf.cell_data["body"].astype(bool)
    body = surf.extract_cells(np.where(isb)[0]).extract_surface(algorithm="dataset_surface")
    walls = surf.extract_cells(np.where(~isb)[0]).extract_surface(algorithm="dataset_surface")
    uh = U / np.linalg.norm(U)
    side = np.cross(uh, [0, 1, 0])
    side = side / (np.linalg.norm(side) + 1e-12)
    view = tuple(-uh + 1.1 * side + 0.7 * np.array([0, 1, 0]))  # from upstream, to the side, above
    # close-up view: face the body's thinnest principal axis (pointing upstream/up), tilted toward the inflow
    P = np.asarray(body.points, float) - np.asarray(body.points, float).mean(0)
    n_thin = np.linalg.svd(P[:: max(1, len(P) // 20000)], full_matrices=False)[2][2]
    if n_thin @ (-uh + 0.5 * np.array([0, 1, 0])) < 0:
        n_thin = -n_thin
    bview = tuple(n_thin + 0.6 * np.asarray(view) / np.linalg.norm(view))
    enc = cm["family"] if cm["family"] != "external_box" else f"box, {cm['profile']}"
    ax = fig.add_subplot(top[0][0, k])
    ax.imshow(setup_img(walls, body, uh, view))
    ax.set_axis_off()
    ax.set_title(f"{cm['bank']}\nin {enc}\nRe = {Re:.1e}, body walls: {cm['body_layout']}", fontsize=10)
    slip = body.cell_data["slip"].astype(bool)
    cpv = body.cell_data["cp"]
    lim = float(np.percentile(np.abs(cpv), 98))
    ax = fig.add_subplot(top[1][0, k])
    ax.imshow(render(body, scalars="cp", cmap="coolwarm", clim=(-lim, lim), view=bview, up=(0, 1, 0),
                     size=(900, 750), smooth=False))
    ax.set_axis_off()
    ax.set_title(f"Cp, colour range +-{lim:.2f}\n{body.n_cells:,} body triangles", fontsize=10)
    cf = body.cell_data["cf"].copy()
    body.cell_data["cf_log"] = np.where(slip, np.nan, np.log10(np.maximum(cf, 1e-7)))
    v = body.cell_data["cf_log"][~slip]
    ax = fig.add_subplot(top[2][0, k])
    ax.imshow(render(body, scalars="cf_log", cmap="viridis", clim=tuple(np.percentile(v, [2, 98])), view=bview,
                     up=(0, 1, 0), size=(900, 750), smooth=False))
    ax.set_axis_off()
    ax.set_title(f"log10 Cf {np.percentile(v, 2):.1f} to {np.percentile(v, 98):.1f}\n"
                 f"gray = slip band ({100 * slip.mean():.0f}% of body)", fontsize=10)

# population of the whole release from the metadata (no sample download needed)
C = [c for c in cases_meta.values() if c["case_id"] in index]
bot = outer[3].subgridspec(1, 3, wspace=0.62, width_ratios=[1, 1, 1.1])
ax = fig.add_subplot(bot[0, 0])
cnt = collections.Counter(c["bank"] for c in C)
lab = [l for l, _ in cnt.most_common()]
ax.barh(lab[::-1], [cnt[l] for l in lab[::-1]], color="#4c78a8")
for y, l in enumerate(lab[::-1]):
    ax.text(cnt[l], y, f" {cnt[l]}", va="center", fontsize=9)
ax.set_xlim(0, max(cnt.values()) * 1.2)
ax.set_title(f"(d) geometry family ({len(C):,} samples)", fontsize=11)
ax = fig.add_subplot(bot[0, 1])
cnt = collections.Counter(c["family"] if c["family"] != "external_box" else f"box: {c['profile']}" for c in C)
lab = [l for l, _ in cnt.most_common()]
ax.barh(lab[::-1], [cnt[l] for l in lab[::-1]], color="#72b7b2")
for y, l in enumerate(lab[::-1]):
    ax.text(cnt[l], y, f" {cnt[l]}", va="center", fontsize=9)
ax.set_xlim(0, max(cnt.values()) * 1.25)
ax.set_title("(e) enclosure around the body", fontsize=11)
ax = fig.add_subplot(bot[0, 2])
dec = collections.Counter(int(round(np.log10(c["reynolds_decade"][0]))) for c in C)
stab = collections.Counter(index[c["case_id"]]["quality"]["solution_quality"] for c in C)
xs = sorted(dec)
ax.bar(xs, [dec[x] for x in xs], color="#f58518")
ax.set_xticks(xs, [f"1e{x}-1e{x + 1}" for x in xs], rotation=30, fontsize=9)
ax.set_xlabel("Reynolds number decade")
ax.set_title(f"(f) Re decade; {stab.get('mean_stable', 0):,} mean_stable / {stab.get('mean_unstable', 0):,} unstable",
             fontsize=11)

for i, t in enumerate(["(a) the posed problem: enclosure walls (blue, translucent), body (red), reference inflow (arrow)",
                       "(b) time-mean pressure coefficient on the body",
                       "(c) skin friction |wall shear| / dynamic pressure on the body (log scale)"]):
    bb = outer[i].get_position(fig)
    fig.text(0.02, bb.y1 + 0.045, t, fontsize=12.5, weight="bold")
fig.savefig(out, dpi=120, bbox_inches="tight")
print(out, [os.path.basename(d) for d in done])
