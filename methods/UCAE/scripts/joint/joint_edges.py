"""Edges of the mesh graph for every converted dataset (used by joint_export.py, which writes the AI-CAE4ALL files).

  from joint_edges import edges
  e, text = edges("airfrans", points, key=dict(split="train", member=12, geom_id=...))   # int32 [2, E], what the edges are

  python joint_edges.py check [sets] [--items 1] [--root G:/CAE_datasets/ariadne_slim]    test items of every finished set

Every undirected edge is stored once with i < j, sorted by (i, j): this is the convention of the AI-CAE4ALL files; their
loader adds the opposite direction itself. The result depends only on the item, so a second run gives the same edges.

Where the edges come from:
  grids        neighbours along each axis (4 in 2D, 6 in 3D), rows in C order of grid_shape
  airfrans     the cells of the original mesh file of the case
  nasa_crm     the connectivity file that comes with the data (one mesh for all cases)
  superwing    the structured order of the surface points (128 sections with 256 points)
  drivaernet   the polygons of the original mesh file of the car. A car whose file is not on this PC is an error, so that the
               set does not get two kinds of edges unnoticed while the files are still downloaded. JOINT_CARS_NEAREST=1 in the
               environment gives such cars nearest neighbours instead (and says so in the description).
  all others   6 nearest neighbours: the points are a random part of the mesh, or the raw data have no cells (see NEAR)

A mesh is used only after a check against the points of the item (same number, same coordinates or plausible lengths).
If the check fails, edges() raises an error: nearest neighbours in place of a wrong mesh would hide the mistake.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np

RAW = "G:/CAE_datasets/ariadne_raw"
SLIM = "G:/CAE_datasets/ariadne_slim"
CARS = ["D:/CAE_datasets_raw/drivaernetpp_kasvii/pressure/PressureVTK",    # <car id>.vtk, polygon meshes
        f"{RAW}/shapes/drivaernet_vtk"]                     # the cars that lack there (joint_missing_geom.py fetch drivaernet)
CARS_NEAREST = os.environ.get("JOINT_CARS_NEAREST") == "1"
CRM_FILE = f"{RAW}/nasa_crm_src/connectivity_NASA-CRM.h5"
CRM_CACHE = "C:/tmp/cae4all_export/edges/crm_edges.npy"     # reading CRM_FILE takes a minute (454,404 small arrays)
K = 6                                                       # neighbours per point, as in AI-CAE4ALL's ex4_ellipseflow
WORKERS = int(os.environ.get("JOINT_EDGE_WORKERS", "2"))    # threads of one neighbour search

# grids: is the domain periodic along the axes? (registry of Ariadne; only for the text, see grid_edges)
GRID = {"riemann2d": (True, True), "ieu2d_gauss": (True, True), "pdebench_cns2d": (True, True),
        "awa2d_layer": (False, False), "alc2d_sin": (False, False),
        "shear3d": (True, True, True), "gencfd_tg3d": (True, True, True), "well_mhd64": (True, True, True),
        "gencfd_cloudshock3d": (False, False, False), "well_tgc64": (False, False, False), "cbl3d": (False, False, False)}

# point sets without usable cells: why nearest neighbours
_PART = "the points are a random part of the points of the simulation (nodes or cell centres), so its cells do not apply"
_NOCELL = "all points of the published raw file are kept, but that file has only coordinates and values, no cells"
NEAR = {"awa2d_csin": _NOCELL, "hea2d_lsin": _NOCELL,
        "olbc_sqh_linear": "the published raw file has coordinates, values and boundary node lists, but no cells",
        "olbc_sqh_rubber": "the published raw file has coordinates, values and boundary node lists, but no cells",
        "olbc_sqh_rubber_u": "the published raw file has coordinates, values and boundary node lists, but no cells",
        "gaot_naca2412": "the published raw file has 8,000 sampled points per case and no cells",
        "emmi_wing_surf": _NOCELL,
        "emmi_wing_vol": _PART, "superwing_vol": _PART, "hiliftaeroml_surf": _PART, "hiliftaeroml_vol": _PART,
        "drivaerml_surf": _PART, "drivaerml_vol": _PART,
        **dict.fromkeys(("abc", "thingi10k", "gso"), "the points are drawn from the surface, they are not the corners of its triangles")}


# ---------------------------------------------------------------------------------------------- general helpers
def unique_pairs(a, b, n):
    """Any list of node pairs -> int32 [2, E]: i < j, no self loops, every pair once, sorted by (i, j)."""
    a, b = np.asarray(a, np.int64).ravel(), np.asarray(b, np.int64).ravel()
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    if len(lo) and (lo.min() < 0 or hi.max() >= n):
        raise ValueError(f"node index outside 0..{n - 1}")
    k = np.unique((lo * n + hi)[lo != hi])
    return np.stack([k // n, k % n]).astype(np.int32)


def ring_edges(offsets, conn, n):
    """Polygons (VTK layout: cell c = conn[offsets[c]:offsets[c+1]]) -> their border edges, without the diagonals."""
    offsets, conn = np.asarray(offsets, np.int64), np.asarray(conn, np.int64)
    if offsets[0] != 0 or offsets[-1] != len(conn) or np.diff(offsets).min() < 3:
        raise ValueError("unexpected cell layout")
    nxt = np.empty_like(conn)
    nxt[:-1] = conn[1:]
    nxt[offsets[1:] - 1] = conn[offsets[:-1]]                # the last corner of a cell connects to its first
    return unique_pairs(conn, nxt, n)


def lengths(points, e):
    p = np.asarray(points, np.float64)
    return np.linalg.norm(p[e[0]] - p[e[1]], axis=1)


def check_lengths(name, points, e, limit):
    """Rows in a wrong order would give edges across the whole body; `limit` = longest edge allowed / diagonal of the box."""
    r = lengths(points, e).max() / np.linalg.norm(np.ptp(np.asarray(points, np.float64), axis=0))
    if r > limit:
        raise ValueError(f"{name}: the longest mesh edge is {r:.3f} of the domain (allowed {limit}): wrong row order?")


def member_of(name, key):
    if not key or key.get("member") is None:
        raise ValueError(f"{name}: key=dict(split=, member=) is needed to find the mesh of the case")
    return int(key["member"])


# ---------------------------------------------------------------------------------------------- nearest neighbours
def near_edges(points, k=K):
    """Every point with its k nearest others; a pair found from both sides is one edge, so the mean degree is above k.

    Copies of a point (same coordinates) would use up each other's places in the search and could form groups without a
    link to the rest. So the search runs on the distinct points, and a copy gets the same neighbours as its first
    occurrence plus an edge of length zero to it."""
    from scipy.spatial import cKDTree
    p = np.asarray(points, np.float64) + 0.0                 # + 0.0: turns -0.0 into 0.0, so that equal points compare equal
    n = len(p)
    if not np.isfinite(p).all():
        raise ValueError("coordinates with nan or inf")
    if n < 2:
        return np.zeros((2, 0), np.int32)
    d, j = cKDTree(p).query(p, min(k + 1, n), workers=WORKERS)
    i = np.arange(n)
    if (d[:, 1] > 0).all():                                  # no copies: column 0 is the point itself
        return unique_pairs(np.repeat(i, j.shape[1] - 1), j[:, 1:], n)
    _, first, inv = np.unique(p, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    if len(first) == 1:
        return unique_pairs(i, np.full(n, first[0]), n)
    q = p[first]
    j = first[cKDTree(q).query(q, min(k + 1, len(q)), workers=WORKERS)[1][:, 1:]][inv]
    return unique_pairs(np.concatenate([np.repeat(i, j.shape[1]), i]), np.concatenate([j.ravel(), first[inv]]), n)


def near_text(why, what="the mesh of the solver"):
    return f"{K} nearest neighbours of every point (undirected, not {what}): {why}"


# ---------------------------------------------------------------------------------------------- grids
def grid_edges(shape):
    """Neighbours along each axis, rows in C order. No edges across a periodic boundary: the loader computes the edge
    features from coordinate differences, so such an edge would look as long as the whole domain."""
    shape = tuple(int(s) for s in shape)
    idx = np.arange(int(np.prod(shape)), dtype=np.int64).reshape(shape)
    a, b = [], []
    for ax in range(len(shape)):
        a.append(np.take(idx, np.arange(shape[ax] - 1), ax).ravel())
        b.append(np.take(idx, np.arange(1, shape[ax]), ax).ravel())
    return unique_pairs(np.concatenate(a), np.concatenate(b), idx.size)


def check_grid(name, points, shape):
    """The rows must be in C order of the grid: a step along one axis changes one coordinate, always in the same direction."""
    if len(points) != int(np.prod(shape)):
        raise ValueError(f"{name}: {len(points)} points, grid {tuple(shape)}")
    p, used = np.asarray(points, np.float64).reshape(tuple(shape) + (-1,)), []
    for ax in range(len(shape)):
        d = np.diff(p, axis=ax).reshape(-1, p.shape[-1])
        big = np.abs(d).max(0)
        c = int(big.argmax())
        if (np.delete(big, c) > 1e-3 * big[c]).any() or np.abs(d[:, c]).min() < 0.1 * big[c] or np.ptp(np.sign(d[:, c])) or c in used:
            raise ValueError(f"{name}: the points are not in C order of the grid {tuple(shape)} (axis {ax})")
        used.append(c)


def grid(name, points, shape):
    if points is not None:
        check_grid(name, points, shape)
    per = GRID.get(name)
    t = f"grid neighbours along each axis ({2 * len(shape)} per inner node, no diagonals), rows in C order of the grid"
    if per and any(per):
        t += "; the domain is periodic, but there are no edges across the boundary, because edge features are computed from " \
             "coordinate differences and such an edge would look as long as the domain"
    return grid_edges(shape), t


# ---------------------------------------------------------------------------------------------- real meshes
_NAMES = {}


def _airfrans(points, key):
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy as v2n
    if "airfrans" not in _NAMES:                             # member = place in the sorted case names (Ariadne's airfrans_vtu.py)
        m = json.load(open(f"{RAW}/airfrans/Dataset/manifest.json", encoding="utf-8"))
        _NAMES["airfrans"] = sorted(m["full_train"] + m["full_test"])
    n = _NAMES["airfrans"][member_of("airfrans", key)]
    f = f"{RAW}/airfrans/Dataset/{n}/{n}_internal.vtu"
    if not os.path.isfile(f):
        raise FileNotFoundError(f)
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(f)
    r.UpdateInformation()
    r.GetPointDataArraySelection().DisableAllArrays()        # only the mesh is needed, not the values
    r.GetCellDataArraySelection().DisableAllArrays()
    r.Update()
    g = r.GetOutput()
    x = v2n(g.GetPoints().GetData())
    q = np.asarray(points, np.float32)
    if len(x) != len(q) or not np.array_equal(x[:, :2].astype(np.float32), q[:, :2]):
        raise ValueError(f"airfrans: {n} has other nodes than the converted item")
    types = np.unique(v2n(g.GetCellTypesArray()))
    if not np.isin(types, (5, 7, 9)).all():                  # triangle, polygon, quad: corners are stored around the cell
        raise ValueError(f"airfrans: {n} has cell types {types}")
    c = g.GetCells()
    return ring_edges(v2n(c.GetOffsetsArray()), v2n(c.GetConnectivityArray()), len(q)), \
        "true mesh: edges of the cells (quadrilaterals, no diagonals) of the original AirfRANS mesh file (*_internal.vtu) of the case"


def crm_connectivity():
    """The neighbour lists of the published connectivity file, as edges; kept in CRM_CACHE."""
    if "crm" not in _NAMES:
        if os.path.isfile(CRM_CACHE):
            _NAMES["crm"] = np.load(CRM_CACHE)
        else:
            import h5py
            with h5py.File(CRM_FILE, "r") as f:
                g = f["Connectivity"]
                nb = [g[str(i)][()] for i in range(len(g))]
            e = unique_pairs(np.repeat(np.arange(len(nb)), [len(x) for x in nb]), np.concatenate(nb), len(nb))
            os.makedirs(os.path.dirname(CRM_CACHE), exist_ok=True)
            tmp = f"{CRM_CACHE}.{os.getpid()}.npy"
            np.save(tmp, e)
            os.replace(tmp, CRM_CACHE)
            _NAMES["crm"] = e
    return _NAMES["crm"]


def _nasa_crm(points, key):
    e = crm_connectivity()
    if len(points) != 454404 or e.shape != (2, 909700):
        raise ValueError(f"nasa_crm: {len(points)} points, connectivity {e.shape}")
    check_lengths("nasa_crm", points, e, 0.02)               # the nodes move with the case; 0.004 in the case looked at
    return e, "true mesh: neighbour lists of the published connectivity file of the NASA CRM data; one mesh for all cases, " \
              "whose nodes move with the shape of the case"


def _superwing(points, key):
    n, m = 128, 256                                          # sections along the span, points around a section
    if len(points) != n * m:
        raise ValueError(f"superwing: {len(points)} points")
    s = np.arange(n * m).reshape(n, m)
    e = unique_pairs(np.concatenate([s.ravel(), s[:-1].ravel()]), np.concatenate([np.roll(s, -1, 1).ravel(), s[1:].ravel()]), n * m)
    check_lengths("superwing", points, e, 0.05)
    return e, "true mesh: neighbours in the structured surface grid of the raw file (128 sections along the span, 256 points " \
              "around each section, no diagonals); each section is closed at the trailing edge by an edge between its last " \
              "and first point (lower and upper side), a gap as small as the spacing there; the raw file does not list this edge"


def _sort_rows(p):
    p = np.asarray(p, np.float32)[:, :3] + np.float32(0)
    o = np.lexsort(p.T)
    return o, p[o]


def read_polygons(f):
    """Legacy VTK surface file -> points float32 [N, 3], offsets [cells + 1], corners. Two kinds occur among the cars."""
    with open(f, "rb") as fh:
        b = fh.read()
    if b"\nASCII" not in b[:200]:
        import vtk
        from vtk.util.numpy_support import vtk_to_numpy as v2n
        r = vtk.vtkPolyDataReader()
        r.SetFileName(f)
        r.Update()
        g = r.GetOutput()
        c = g.GetPolys()
        return [np.array(v2n(v)) for v in (g.GetPoints().GetData(), c.GetOffsetsArray(), c.GetConnectivityArray())]
    # Text files are parsed here: VTK's reader needed 3 s for one file, but stalled for over 30 s in a longer run.
    def numbers(word, end, kind):
        i = b.index(b"\n" + word + b" ") + 1
        j = b.index(b"\n", i)
        head = b[i:j].split()
        k = b.find(b"\n" + end, j)
        return head, list(map(kind, b[j:k if k > 0 else len(b)].split()))
    h, x = numbers(b"POINTS", b"POLYGONS ", float)
    q, size = numbers(b"POLYGONS", b"POINT_DATA ", int)      # every cell: its number of corners, then the corners
    n, m = int(h[1]), int(q[1])
    if len(x) != 3 * n or len(size) != int(q[2]):
        raise ValueError(f"{f}: {len(x)} coordinates and {len(size)} cell numbers do not fit the header")
    at, i = np.empty(m, np.int64), 0
    for r in range(m):
        at[r] = i
        i += size[i] + 1
    if i != len(size):
        raise ValueError(f"{f}: the cells do not end where the list ends")
    c = np.array(size, np.int64)
    return np.array(x, np.float32).reshape(n, 3), np.concatenate([[0], np.cumsum(c[at])]), np.delete(c, at)


def car_file(key):
    """-> car, its mesh file (None if it is not on this PC)."""
    if "cars" not in _NAMES:                                 # member = place in the sorted file names (Ariadne's converter)
        _NAMES["cars"] = sorted(f[len("drivaernet_"):-3] for f in os.listdir(f"{RAW}/drivaernet") if f.endswith(".h5"))
    if not os.path.isdir(CARS[0]):                           # a missing drive must not turn all cars into nearest neighbours
        raise FileNotFoundError(CARS[0])
    car = _NAMES["cars"][member_of("drivaernet", key)]
    return car, next((f for f in (f"{d}/{car}.vtk" for d in CARS) if os.path.isfile(f)), None)


def missing(name, key):
    """True if edges() would fail because the mesh file of this case is not on this PC (only drivaernet lacks files)."""
    return name in ("drivaernet", "drivaernet_shape") and not CARS_NEAREST and car_file(key)[1] is None


def _drivaernet(points, key):
    car, f = car_file(key)
    if f is None and not CARS_NEAREST:
        raise FileNotFoundError(f"{car}.vtk is in none of {CARS}: fetch it with joint_missing_geom.py, or set JOINT_CARS_NEAREST=1")
    if f is None:
        return near_edges(points), near_text("all surface nodes of the mesh are kept, but the mesh file of this car "
                                             "(DrivAerNet++ pressure VTK) is not on the PC that made this file")
    x, off, conn = read_polygons(f)
    o, a = _sort_rows(x)
    i, b = _sort_rows(points)                                # our rows are the same points in a shuffled order
    if a.shape != b.shape or not np.array_equal(a, b):
        raise ValueError(f"drivaernet: {car} has other nodes than the converted item")
    if (a[1:] == a[:-1]).all(1).any():
        raise ValueError(f"drivaernet: {car} has two nodes at the same place, they cannot be told apart by coordinates")
    row = np.empty(len(o), np.int64)
    row[o] = i                                               # node of the mesh file -> row of the item
    return ring_edges(off, row[conn], len(row)), \
        "true mesh: borders of the surface polygons (no diagonals) of the original DrivAerNet++ mesh file of this car, " \
        "matched to the points by their exact coordinates"


MESH = {"airfrans": _airfrans, "nasa_crm": _nasa_crm, "superwing": _superwing, "drivaernet": _drivaernet}
MESH.update(superwing_shape=_superwing, drivaernet_shape=_drivaernet)      # the same points (joint_part_shape.py)

# ---------------------------------------------------------------------------------------------- the interface
_LAST = OrderedDict()                                        # the last few results: items of one trajectory share their points


def edges(set_name, points, grid_shape=None, key=None):
    """-> (int32 [2, E] with i < j, sorted, read-only; description of the edges, to be stored in the file).

    points      [N, 2 or 3], rows as in the converted set (for a grid: C order of grid_shape; None is allowed there)
    grid_shape  for grids, else None
    key         dict(split=, member=, geom_id=): the case, needed for airfrans and drivaernet
    """
    h = None if points is None else hashlib.blake2b(np.ascontiguousarray(points).tobytes(), digest_size=16).digest()
    k = (set_name, None if grid_shape is None else tuple(int(s) for s in grid_shape), h)
    if k in _LAST:
        _LAST.move_to_end(k)
        return _LAST[k]
    if grid_shape is not None:
        out = grid(set_name, points, k[1])
    elif set_name in MESH:
        out = MESH[set_name](points, key)
    elif set_name in GRID:
        raise ValueError(f"{set_name} is a grid: grid_shape is missing")
    else:
        what = ("the triangles of the source mesh",) if set_name in ("abc", "thingi10k", "gso") else ()     # no solver
        out = near_edges(points), near_text(NEAR.get(set_name, "no cells are known for this set"), *what)
    out[0].setflags(write=False)                             # the array is shared by later calls
    _LAST[k] = out
    while len(_LAST) > 4:
        _LAST.popitem(last=False)
    return out


# ---------------------------------------------------------------------------------------------- check
def check(want, items, root):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    import joint_store as js
    have = js.names(root)
    bad = 0
    print(f"{'set':20s} {'split':5s} {'member':>6s} {'N':>8s} {'E':>9s} {'degree':>6s} {'min':>3s} {'max':>3s} {'alone':>5s} "
          f"{'parts':>5s} {'long/med':>8s} {'long/box':>8s} {'s':>5s}  edges")
    for name in want or sorted(set(GRID) | set(NEAR) | set(MESH)):
        if name not in have:
            print(f"{name:20s} not finished in {root}")
            continue
        d = js.Dataset(name, root)
        if d.kind == "grid" and tuple(bool(x) for x in d.manifest["periodic"]) != GRID.get(name):
            bad += 1
            print(f"{name:20s} WRONG: periodic {d.manifest['periodic']} in the manifest, {GRID.get(name)} here")
        done = set()
        for q in range(items):
            sp = ("test", "train")[q % 2]                    # items spread over both splits
            i = int(d.start[sp][-1] * (q // 2) // max(1, (items + 1) // 2))
            s, r = d.locate(sp, i)
            key = dict(split=sp, member=int(s["member"][r]), geom_id=None if d.kind == "grid" else int(s["geom"][r]))
            if (key["member"], key["geom_id"]) in done:
                continue
            done.add((key["member"], key["geom_id"]))
            if d.kind == "grid":                             # the store has no coordinates of grids
                p = np.stack(np.meshgrid(*[np.arange(n, dtype=np.float32) for n in d.grid_shape], indexing="ij"), -1)
                p = p.reshape(-1, len(d.grid_shape))
            else:
                p = d.points(sp, i)
            res = []
            for _ in range(2):                               # twice without the memory of the last result: same edges?
                _LAST.clear()
                t = time.time()
                try:
                    res.append(edges(name, p, d.grid_shape, key))
                except Exception as ex:
                    print(f"{name:20s} {sp:5s} {key['member']:6d} FAILED: {type(ex).__name__}: {ex}")
                    break
                t = time.time() - t
            if len(res) < 2:
                bad += 1
                continue
            (e, text), n = res[1], len(p)
            deg, L = np.bincount(e.ravel(), minlength=n), lengths(p, e)
            code = e[0].astype(np.int64) * n + e[1]
            faults = [w for w, ok in (("type", e.dtype == np.int32 and e.ndim == 2 and len(e) == 2), ("i<j", (e[0] < e[1]).all()),
                                      ("range", e.min() >= 0 and e.max() < n), ("sorted and unique", (np.diff(code) > 0).all()),
                                      ("second run", np.array_equal(res[0][0], e) and res[0][1] == text)) if not ok]
            bad += bool(faults)
            parts = connected_components(coo_matrix((np.ones(e.shape[1], np.int8), (e[0], e[1])), (n, n)), directed=False)[0]
            print(f"{name:20s} {sp:5s} {key['member']:6d} {n:8d} {e.shape[1]:9d} {deg.mean():6.2f} {deg.min():3d} {deg.max():3d} "
                  f"{int((deg == 0).sum()):5d} {parts:5d} {L.max() / np.median(L):8.1f} {L.max() / np.linalg.norm(np.ptp(p.astype(float), 0)):8.4f} "
                  f"{t:5.1f}  {text.split(':')[0][:48]}" + (f"  WRONG: {faults}" if faults else ""), flush=True)
    print("all rules hold" if not bad else f"{bad} PROBLEMS")
    return bad


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("cmd", choices=["check"])
    a.add_argument("sets", nargs="*")
    a.add_argument("--items", type=int, default=1)
    a.add_argument("--root", default=SLIM)
    a = a.parse_args()
    sys.exit(1 if check(a.sets, a.items, a.root) else 0)
