"""Render the raster assets of the HI-MGN-V framework figure from real FE data.

All renders: orthographic camera, painter's algorithm, transparent background.
Deformed shapes use the true FE displacement, magnified x MAG for visibility,
coloured by |u| (mm) with one colour scale shared by every field render.
"""
import json, sys, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection, LineCollection

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from meshtools import load, grid_index, quad_faces, fps_voronoi, greedy_colors, adjacency

DATA = os.path.join(HERE, '..', 'data')
OUT = os.path.join(HERE, '..', 'assets')
os.makedirs(OUT, exist_ok=True)

MAG = 4.0
VMAX = 14.5
CMAP = mpl.colormaps['viridis']
ELEV = 20.0
TARGET_PX = 1000          # image height in pixels (approx.)
META = {}


def view_matrix(elev_deg, azim_deg):
    e, a = -np.deg2rad(elev_deg), np.deg2rad(azim_deg)
    Rz = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
    P = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)
    Rx = np.array([[1, 0, 0], [0, np.cos(e), np.sin(e)], [0, -np.sin(e), np.cos(e)]])
    return Rx @ P @ Rz


class Mesh:
    def __init__(self, coords):
        self.X0 = coords.astype(np.float64)
        self.idx, self.th, self.z = grid_index(self.X0)
        self.F = quad_faces(self.idx)
        self.nz, self.nth = self.idx.shape


def shade(rgb, n, front, light=(-0.40, 0.55, 0.73), amb=0.52, dif=0.52, spec=0.12):
    L = np.asarray(light, float); L /= np.linalg.norm(L)
    nn = n.copy(); nn[~front] *= -1.0
    lam = np.clip(nn @ L, 0, 1)
    H = L + np.array([0, 0, 1.0]); H /= np.linalg.norm(H)
    sp = np.clip(nn @ H, 0, 1) ** 30
    k = amb + dif * lam
    k = np.where(front, k, 0.70 * k)
    out = rgb * k[:, None] + spec * sp[:, None] * front[:, None]
    return np.clip(out, 0, 1)


def draw(mesh, X, face_rgb, elev, azim, fname, inner_rgb=(0.78, 0.79, 0.82),
         outline=True, rims=None, wire=None, overlay=None, px=TARGET_PX, lw_out=1.1):
    M = view_matrix(elev, azim)
    C = X @ M.T
    P = C[mesh.F]
    n = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    # orientation check: outward normal should point away from axis
    cen = X[mesh.F].mean(1)
    radial = np.c_[cen[:, 0], cen[:, 1], np.zeros(len(cen))] @ M.T
    if (np.sum(n * radial, 1) < 0).mean() > 0.5:
        n = -n
    front = n[:, 2] > 0
    rgb = np.array(face_rgb, dtype=float).copy()
    rgb[~front] = inner_rgb
    rgb = shade(rgb, n, front)
    depth = P[:, :, 2].mean(1)
    order = np.argsort(depth)
    xmin, ymin = C[:, 0].min(), C[:, 1].min()
    xmax, ymax = C[:, 0].max(), C[:, 1].max()
    pad = 0.015 * max(xmax - xmin, ymax - ymin)
    xmin -= pad; xmax += pad; ymin -= pad; ymax += pad
    dpi = 300
    H = px / dpi
    W = H * (xmax - xmin) / (ymax - ymin)
    fig = plt.figure(figsize=(W, H), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax); ax.set_aspect('equal'); ax.axis('off')
    pc = PolyCollection(P[order][:, :, :2], facecolors=rgb[order], edgecolors=rgb[order],
                        linewidths=0.35, antialiased=True)
    ax.add_collection(pc)
    fgrid = front.reshape(mesh.nz - 1, mesh.nth)
    segs = []
    if wire is not None:
        sth, sz, wcol, wlw = wire
        # theta lines (constant theta, along z) on front faces
        for i in range(0, mesh.nth, sth):
            for j in range(mesh.nz - 1):
                if fgrid[j, i] or fgrid[j, i - 1]:
                    segs.append([C[mesh.idx[j, i], :2], C[mesh.idx[j + 1, i], :2]])
        for j in list(range(0, mesh.nz, sz)) + [mesh.nz - 1]:
            jj = min(j, mesh.nz - 2)
            for i in range(mesh.nth):
                if fgrid[jj, i]:
                    segs.append([C[mesh.idx[j, i], :2], C[mesh.idx[j, (i + 1) % mesh.nth], :2]])
        ax.add_collection(LineCollection(segs, colors=[wcol], linewidths=wlw, capstyle='round'))
    if overlay is not None:
        overlay(ax, C, front, fgrid)
    if outline:
        # outer silhouette: per axial row, the extreme left and right projected points
        rowpts = C[mesh.idx]                       # (nz, nth, 3)
        li = np.argmin(rowpts[:, :, 0], axis=1); ri = np.argmax(rowpts[:, :, 0], axis=1)
        jr = np.arange(mesh.nz)
        left = rowpts[jr, li, :2]; right = rowpts[jr, ri, :2]
        sil = [[left[j], left[j + 1]] for j in range(mesh.nz - 1)] + \
              [[right[j], right[j + 1]] for j in range(mesh.nz - 1)]
        top = [[C[mesh.idx[-1, i], :2], C[mesh.idx[-1, (i + 1) % mesh.nth], :2]] for i in range(mesh.nth)]
        bot = [[C[mesh.idx[0, i], :2], C[mesh.idx[0, (i + 1) % mesh.nth], :2]]
               for i in range(mesh.nth) if fgrid[0, i]]
        col = (0.18, 0.18, 0.20)
        ax.add_collection(LineCollection(sil + bot + top, colors=[col], linewidths=lw_out,
                                         capstyle='round', joinstyle='round'))
    if rims is not None:
        for which, colr, lw in rims:
            j = 0 if which == 'bottom' else mesh.nz - 1
            jj = 0 if which == 'bottom' else mesh.nz - 2
            seg = [[C[mesh.idx[j, i], :2], C[mesh.idx[j, (i + 1) % mesh.nth], :2]]
                   for i in range(mesh.nth) if (which == 'top' or fgrid[jj, i])]
            ax.add_collection(LineCollection(seg, colors=[colr], linewidths=lw, capstyle='round'))
    fig.savefig(os.path.join(OUT, fname), dpi=dpi, transparent=True)
    plt.close(fig)
    # key points (fractions of the image) for TikZ annotations
    def frac(p):
        return [float((p[0] - xmin) / (xmax - xmin)), float((p[1] - ymin) / (ymax - ymin))]
    top_c = C[mesh.idx[-1]].mean(0); bot_c = C[mesh.idx[0]].mean(0)
    topy = C[mesh.idx[-1], 1]; boty = C[mesh.idx[0], 1]
    meta = dict(aspect=float((xmax - xmin) / (ymax - ymin)),
                top_center=frac(top_c), bottom_center=frac(bot_c),
                top_front=frac(C[mesh.idx[-1]][np.argmin(topy)]),
                top_back=frac(C[mesh.idx[-1]][np.argmax(topy)]),
                bottom_front=frac(C[mesh.idx[0]][np.argmin(boty)]),
                left=frac(C[np.argmin(C[:, 0])]), right=frac(C[np.argmax(C[:, 0])]))
    META[fname] = meta
    return meta


def field_rgb(mesh, u):
    um = np.linalg.norm(u, axis=1)
    fv = um[mesh.F].mean(1)
    return CMAP(np.clip(fv / VMAX, 0, 1))[:, :3]


def azim_facing(mesh, u, offset=25.0):
    um = np.linalg.norm(u, axis=1)
    i = int(np.argmax(um))
    return np.degrees(mesh.th[i]) + 90.0 + offset


def render_field(mesh, u, fname, azim=None, elev=ELEV, px=TARGET_PX):
    if azim is None:
        azim = azim_facing(mesh, u)
    X = mesh.X0 + MAG * u
    return draw(mesh, X, field_rgb(mesh, u), elev, azim, fname, px=px)


NOMINAL = np.array([0.86, 0.84, 0.81])
NOMINAL_WIRE = (0.50, 0.47, 0.44)


def render_nominal(mesh, fname, azim=-60, base=NOMINAL, wire_step=(6, 6), px=TARGET_PX,
                   rims=True):
    rgb = np.broadcast_to(base, (len(mesh.F), 3))
    rr = [('bottom', (0.12, 0.12, 0.12), 2.6), ('top', (0.13, 0.40, 0.75), 2.6)] if rims else None
    return draw(mesh, mesh.X0, rgb, ELEV, azim, fname,
                wire=(wire_step[0], wire_step[1], NOMINAL_WIRE, 0.35), rims=rr, px=px)


PASTEL = np.array([
    [0.894, 0.769, 0.663], [0.651, 0.808, 0.890], [0.698, 0.875, 0.541],
    [0.984, 0.604, 0.600], [0.992, 0.749, 0.435], [0.792, 0.698, 0.839],
    [1.000, 0.929, 0.627], [0.553, 0.827, 0.780], [0.737, 0.502, 0.741] * np.array([1.15, 1.25, 1.1]),
    [0.800, 0.922, 0.773]])
PASTEL = np.clip(PASTEL, 0, 1)


def render_clusters(mesh, assign, ncl, ce, fname, azim=-60, seeds=None, cedges=None,
                    px=TARGET_PX, dot=4.0, elw=0.8):
    col = greedy_colors(ncl, ce, len(PASTEL))
    node_rgb = PASTEL[col[assign]]
    # face colour = colour of the majority (first) node
    face_rgb = node_rgb[mesh.F[:, 0]]

    def overlay(ax, C, front, fgrid):
        if seeds is None:
            return
        # visible seeds: node normals ~ radial direction facing the camera
        M = view_matrix(ELEV, azim)
        radial = np.c_[mesh.X0[:, 0], mesh.X0[:, 1], np.zeros(len(mesh.X0))] @ M.T
        vis = radial[:, 2] > 0.08 * np.linalg.norm(radial, axis=1)
        if cedges is not None:
            a, b = seeds[cedges[0]], seeds[cedges[1]]
            m = vis[a] & vis[b]
            segs = np.stack([C[a[m], :2], C[b[m], :2]], 1)
            ax.add_collection(LineCollection(segs, colors=[(0.15, 0.17, 0.22)], linewidths=elw))
        s = seeds[vis[seeds]]
        ax.scatter(C[s, 0], C[s, 1], s=dot, c=[(0.10, 0.12, 0.18)], zorder=5, linewidths=0)

    return draw(mesh, mesh.X0, face_rgb, ELEV, azim, fname, overlay=overlay, px=px)


def render_hierarchy(mesh, edges, tag, seed=42):
    """FPS-Voronoi hierarchy (4096 then 256 clusters, recursive as in HI-MGN) and its renders."""
    s1, a1, e1 = fps_voronoi(mesh.X0, edges, 4096, rng_seed=seed)
    s2c, a2c, e2 = fps_voronoi(mesh.X0[s1], e1, 256, rng_seed=seed)
    a2, s2 = a2c[a1], s1[s2c]
    render_nominal(mesh, f'hier0_{tag}.png', azim=-60, base=np.array([0.80, 0.86, 0.93]),
                   wire_step=(3, 3), rims=False)
    render_clusters(mesh, a1, 4096, e1, f'hier1_{tag}.png', azim=-60)
    render_clusters(mesh, a2, 256, e2, f'hier2_{tag}.png', azim=-60, seeds=s2, cedges=e2,
                    dot=7.0, elw=0.9)
    np.savez_compressed(os.path.join(DATA, f'hierarchy_{tag}_seed{seed}.npz'),
                        s1=s1, a1=a1, e1=e1, s2=s2, a2=a2, e2=e2)
    print(f'hierarchy {tag}: level-1 clusters {np.bincount(a1).min()}-{np.bincount(a1).max()} nodes, '
          f'level-2 {np.bincount(a2).min()}-{np.bincount(a2).max()} nodes')


def colorbar(fname, cmap=CMAP, horizontal=True):
    g = np.linspace(0, 1, 512)[None, :]
    fig = plt.figure(figsize=(3, 0.2) if horizontal else (0.2, 3), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
    ax.imshow(g if horizontal else g.T[::-1], aspect='auto', cmap=cmap)
    fig.savefig(os.path.join(OUT, fname), dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    g137 = load(os.path.join(DATA, 'g137.npz'))
    g25 = load(os.path.join(DATA, 'g25.npz'))
    ood = load(os.path.join(DATA, 'ood150_draws.npz'))
    m137, m25, mood = Mesh(g137['coords']), Mesh(g25['coords']), Mesh(ood['coords'])

    picks = {'M': (m137, g137, [30, 0, 21]), '1': (m25, g25, [21, 0, 47])}
    offsets = [25.0, 0.0, -55.0]      # back card: buckle turned to the exposed right side
    for tag, (mesh, d, ks) in picks.items():
        for j, k in enumerate(ks):
            u = d['u'][k].astype(np.float64)
            az = azim_facing(mesh, u, offsets[j]) if d['peak'][k] > 5.17 else -60.0
            render_field(mesh, u, f'stack{tag}_{j + 1}.png', azim=az)
            META[f'stack{tag}_{j + 1}.png'].update(draw=int(k), peak=float(d['peak'][k]),
                                                   amp=float(d['amp'][k]))
    # inference row: generated fields of HI-MGN-V if exported, otherwise FE placeholders.
    # To use real samples, save data/online_generated.npz with
    #   coords (N, 3) nominal coordinates of the new design, edges (2, E) its mesh edges,
    #   u (K >= 4, N, 3) generated displacement fields (mm)
    gen = os.path.join(DATA, 'online_generated.npz')
    if os.path.exists(gen):
        G = load(gen)
        mnew, enew, U = Mesh(G['coords']), G['edges'], G['u'][:4].astype(np.float64)
        print('inference cards: HI-MGN-V generated fields from', gen)
        src = 'HI-MGN-V generated'
    else:
        print('WARNING: inference cards show FE draws 4, 0, 8, 1 of shape 150 (R = 80 mm) as '
              'placeholders for generated fields; export data/online_generated.npz to replace them')
        mnew, enew, U = mood, ood['edges'], ood['u'][[4, 0, 8, 1]].astype(np.float64)
        src = 'FE placeholder'
    for j in range(4):
        u = U[j]
        peak = float(np.linalg.norm(u, axis=1).max())
        az = azim_facing(mnew, u) if peak > 5.17 else -60.0
        render_field(mnew, u, f'online_{j + 1}.png', azim=az)
        META[f'online_{j + 1}.png'].update(source=src, peak=peak)
    render_nominal(mnew, 'nominal_ood150.png', azim=-60)
    render_hierarchy(mnew, enew, 'ood150')

    render_nominal(m137, 'nominal_g137.png', azim=-60)

    render_hierarchy(m137, g137['edges'], 'g137')
    colorbar('cbar_viridis.png')
    META['peaks'] = {'g137': [float(x) for x in g137['peak']], 'g25': [float(x) for x in g25['peak']],
                     'ood150_draws': [float(x) for x in ood['peak']]}
    META['settings'] = dict(MAG=MAG, VMAX=VMAX, ELEV=ELEV)
    json.dump(META, open(os.path.join(OUT, 'meta.json'), 'w'), indent=1)
    print('done')
