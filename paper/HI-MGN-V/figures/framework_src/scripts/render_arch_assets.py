"""Extra renders for the HI-MGN-V architecture figure (latent placement, z_l field)."""
import os, sys, json
import numpy as np
import matplotlib as mpl
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import render_assets as RA
from meshtools import load

DATA, OUT = RA.DATA, RA.OUT
g137 = load(os.path.join(DATA, 'g137.npz'))
mesh = RA.Mesh(g137['coords'])
H = np.load(os.path.join(DATA, 'hierarchy_g137_seed42.npz'))
a2, e2, s2 = H['a2'], H['e2'], H['s2']

# smooth random latent field on the 256 coarsest clusters (one channel shown)
rng = np.random.default_rng(7)
val = rng.standard_normal(256)
nb = [[] for _ in range(256)]
for a, b in e2.T:
    nb[a].append(b); nb[b].append(a)
for _ in range(2):
    val = np.array([0.5 * val[i] + 0.5 * np.mean(val[nb[i]]) for i in range(256)])
val = (val - val.min()) / (val.max() - val.min())

greens = mpl.colormaps['Greens']
node_rgb = greens(0.18 + 0.72 * val[a2])[:, :3]
face_rgb = node_rgb[mesh.F[:, 0]]


def overlay_edges(ax, C, front, fgrid):
    # thin outlines of the coarse clusters: draw fine edges whose ends lie in different clusters
    from matplotlib.collections import LineCollection
    e = g137['edges']
    m = a2[e[0]] != a2[e[1]]
    M = RA.view_matrix(RA.ELEV, -60)
    radial = np.c_[mesh.X0[:, 0], mesh.X0[:, 1], np.zeros(len(mesh.X0))] @ M.T
    vis = radial[:, 2] > 0.0
    ee = e[:, m]
    ee = ee[:, vis[ee[0]] & vis[ee[1]]]
    # convert boundary edges to their dual segment (perpendicular) is overkill; draw them thin
    segs = np.stack([C[ee[0], :2], C[ee[1], :2]], 1)
    ax.add_collection(LineCollection(segs, colors=[(0.15, 0.35, 0.18)], linewidths=0.35, alpha=0.55))


RA.draw(mesh, mesh.X0, face_rgb, RA.ELEV, -60, 'zl_field_g137.png', overlay=overlay_edges)
# global: one value shared by all nodes
orange = np.array([0.97, 0.70, 0.45])
RA.draw(mesh, mesh.X0, np.broadcast_to(orange, (len(mesh.F), 3)), RA.ELEV, -60, 'zg_uniform_g137.png')
json.dump(RA.META, open(os.path.join(OUT, 'meta_arch.json'), 'w'), indent=1)
print('ok')
