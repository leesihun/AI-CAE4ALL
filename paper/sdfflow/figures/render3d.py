"""Shared pyvista off-screen renderer for the 2026-11 new-data figures (ShapeNet-Car, SFEM, AeroZoo).

render(mesh, scalars=None, ...) -> RGB uint8 image of one shaded mesh, white background, cropped.
"""
import numpy as np
import pyvista as pv

pv.OFF_SCREEN = True


def to_pv(v, f):
    f = np.asarray(f)
    cells = np.hstack([np.full((len(f), 1), f.shape[1]), f]).astype(np.int64).ravel()
    return pv.PolyData(np.asarray(v, dtype=np.float64), cells)


def crop(img, pad=6):
    m = (img < 250).any(axis=2)
    ys, xs = np.where(m)
    if len(ys) == 0:
        return img
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, img.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, img.shape[1])
    return img[y0:y1, x0:x1]


def render(mesh, scalars=None, cmap="coolwarm", clim=None, view=(1.0, -1.6, 0.8), up=(0, 0, 1), color="#8fb3d9",
           size=(900, 700), edges=False, smooth=True, zoom=1.0, edge_color="#33445566", lines=None, points=None,
           point_color="red", point_size=8, opacity=1.0, crop_it=True):
    p = pv.Plotter(off_screen=True, window_size=size)
    p.set_background("white")
    kw = dict(smooth_shading=smooth, show_edges=edges, edge_color="#2a3a4a", line_width=0.4, opacity=opacity,
              specular=0.25, ambient=0.25, diffuse=0.8)
    if scalars is not None:
        p.add_mesh(mesh, scalars=scalars, cmap=cmap, clim=clim, show_scalar_bar=False, **kw)
    else:
        p.add_mesh(mesh, color=color, **kw)
    if lines is not None:
        p.add_mesh(lines, color="#222222", line_width=1.2)
    if points is not None:
        p.add_points(np.asarray(points), color=point_color, point_size=point_size, render_points_as_spheres=True)
    c = np.array(mesh.center)
    r = mesh.length
    d = np.asarray(view, float)
    d /= np.linalg.norm(d)
    p.camera_position = [tuple(c + d * r * 1.25), tuple(c), up]
    p.reset_camera()  # keep the view direction, move back until the whole bounding box is in frame
    p.camera.zoom(zoom)
    p.enable_anti_aliasing("ssaa")
    img = p.screenshot(return_img=True)
    p.close()
    return crop(img) if crop_it else img
