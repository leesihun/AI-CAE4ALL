"""The joint training data of Ariadne (arXiv 2612.19893) in the mesh HDF5 format of AI-CAE4ALL.

  python joint_export.py plan   [sets]                    dry run: samples, T, N, rows, bytes, free space
  python joint_export.py export [sets | all] [--splits train,test] [--workers 4]
  python joint_export.py check  [sets] [--items 8] [--full]         read back and compare with the source
  python joint_export.py list                             README.md and SHA256SUMS of the output folder

Input : --root, the converted sets (format phaedra-joint-v1, slim copies), never changed.
Output: --out, two files per set and nothing else.
  <set>.h5         the training split of Ariadne. AI-CAE4ALL makes its own val / test part from it (config: train_ratio,
                   split_seed), so there is no validation file; Ariadne's own val and calib items are only counted.
  <set>_infer.h5   the test split of Ariadne. A set without a training split has only this file.

One file: data/{id}/{nodal_data, mesh_edge, metadata}; nodal_data float32 [rows, T, N]: x, y, z, the state channels, then
the static channels as condition rows (no node-type row); mesh_edge int32 [2, E], every undirected edge once.
A sample is one member (one simulation) with all its time steps, because the loaders take T from the first sample of a
file and because two time steps of one simulation in different samples could end up on both sides of a random split.
Samples whose results still belong together (one wing design, one airfoil, one aircraft geometry) carry the same `split_group`.

How a file is written: HDF5 lays out all (empty, contiguous) arrays in a file that exists only in memory, with its own
metadata in one block at the front. Then the real file grows from front to back: the bytes of HDF5 and the numbers at their
places, written past the Windows write cache, because a cache that other programs have filled slows every cached write down to
a few MB/s. So a hard disk sees one long sequential write, the SHA-256 is computed on the way without reading the
file again, and later a file opens fast because its metadata lies together. (HDF5 on the disk itself was four times slower:
it writes the end of the file first, and Windows then fills everything before it with zeros.)
Exporting a set again gives the same values at the same places, but another SHA-256: HDF5 notes the time of creation.
A file is written as <name>.partial and gets its name after its own check; finished files are kept, so the same command resumes.
A finished file whose source, channel names, groups or root attributes are not those of today is an error; with --replace it is
written again (the old file stays until the new one has passed its check).

--max_items N writes only the first samples (about N items), as TEST<N>_<set>.h5 in a separate folder with complete = False.
Needs numpy, h5py, joint_store.py, joint_edges.py; the checks also use joint_data.py, the reader of our own training, so
that the exporter is not compared with itself.
"""
import argparse
import bisect
import collections
import ctypes
import gzip
import hashlib
import importlib.util
import json
import mmap
import multiprocessing
import os
import queue
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")             # the parallel work is the number of workers, nothing else
os.environ.setdefault("JOINT_EDGE_WORKERS", "1")   # threads of one neighbour search in joint_edges.py

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import joint_store

ROOT = "G:/CAE_datasets/ariadne_slim"
OUT = "F:/CAE_datasets/foundation_model"
TEST_OUT = "G:/CAE_datasets/_export_test"
REG = os.path.join(HERE, "joint_registry.json")
SUPERWING = os.path.join(HERE, "../../../../dataset/foundation_model/_ariadne_repo/ariadne/joint/index/superwing/attrs.json.gz")
EDGES = os.path.join(HERE, "joint_edges.py")
DROPPED = ("shift_crash", "shift_pump")        # not part of the export
GB = 1e9
BLOCK = 256 << 20                              # bytes of output that are decoded and written in one go
CHUNK = 1 << 16                                # values handled at once: they stay in the cache of a core
SPARE = 20 * GB                                # free space that must remain on the output disk

# Units per set: (coordinates, channels). "-" = dimensionless, or the source gives no unit.
_W = ["Pa"] * 4
UNITS = {
    "airfrans": ("m", ["m/s", "m/s", "m2/s2", "m2/s"]),          # incompressible: p is pressure / density
    "drivaernet": ("m", _W), "hiliftaeroml_surf": ("m", _W),
    "hiliftaeroml_vol": ("m", ["kg/m3", "Pa", "K", "m/s", "m/s", "m/s"]),
    "emmi_wing_surf": ("m", _W), "emmi_wing_vol": ("m", ["Pa", "kg/m3", "m/s", "m/s", "m/s"]),
    "nasa_crm": ("m", ["-"] * 4), "superwing": ("-", ["-"] * 3), "superwing_vol": ("-", ["-"] * 5),
    "olbc_sqh_linear": ("-", ["-"] * 5), "olbc_sqh_rubber": ("-", ["-"] * 5), "olbc_sqh_rubber_u": ("-", ["-"] * 2),
    "well_tgc64": ("-", ["-", "-", "K", "-", "-", "-"]), "gaot_naca2412": ("-", ["-"]),
    "awa2d_csin": ("-", ["-"]), "awa2d_layer": ("-", ["-", "-"]), "hea2d_lsin": ("-", ["-"]), "alc2d_sin": ("-", ["-"]),
    "ieu2d_gauss": ("-", ["-"] * 2), "riemann2d": ("-", ["-"] * 4), "pdebench_cns2d": ("-", ["-"] * 4),
    "shear3d": ("-", ["-"] * 3), "gencfd_tg3d": ("-", ["-"] * 3), "gencfd_cloudshock3d": ("-", ["-"] * 5),
    "well_mhd64": ("-", ["-"] * 7),
    "cbl3d": ("-", ["m/s", "m/s", "m/s", "K"]),
    "drivaerml_surf": ("m", ["m2/s2"] * 4), "drivaerml_vol": ("m", ["m2/s2", "m/s", "m/s", "m/s"]),   # see INFERRED
}
# Shape sets of Ariadne's geometry stream: points on the surface of a shape with the outward normal, no simulation.
# weight in the mixture (its option --geo_datasets), what the groups of its split are
SHAPES = {"abc": (1.5, "shapes with the same area, volume and bounding box (2 decimals)"),
          "thingi10k": (1.0, "Thingiverse thing: its files are parts or versions of one design"), "gso": (0.5, "scanned object")}
SHAPE_INDEX = os.path.join(HERE, "../../../../dataset/foundation_model/_ariadne_repo/ariadne/joint/index/{}/shapes.json.gz")
UNITS.update({n: ("-", ["-"] * 3) for n in SHAPES})
# The same stream also takes the shapes of two simulation sets (weight 1 each): their points and normals, joint_part_shape.py
SHAPE_OF = {"superwing_shape": "superwing", "drivaernet_shape": "drivaernet"}
UNITS.update({n: (UNITS[s][0], ["-"] * 3) for n, s in SHAPE_OF.items()})
# no unit in our source file: why we give one all the same
_SIZE = "units taken from the size of the values"
INFERRED = {"emmi_wing_surf": _SIZE, "emmi_wing_vol": _SIZE, "cbl3d": _SIZE}
_NOSE = _SIZE + ": the air (38.889 m/s) stops at the nose with a pressure of about 0.5 U^2 = 756, so it is pressure / density"
INFERRED.update(drivaerml_surf=_NOSE + "; the same is assumed for the wall shear stress", drivaerml_vol=_NOSE)
UNIT_NOTE = "(-) = dimensionless, or the source gives no unit"
# Grids: which axis of the array is x, y(, z), where it is not simply the first, second(, third). The shards do not say it; it
# was found with the channels: only this choice fits the continuity equation (riemann2d) and the symmetry of the momentum
# about the axis of the cloud (gencfd_cloudshock3d). The nodes keep the order of the source, only their coordinates change.
AXES = {"riemann2d": (1, 0), "gencfd_cloudshock3d": (2, 1, 0)}
# Grids whose cells are not cubes: length of a cell along x, y, z relative to the longest cell
CELL = {"cbl3d": (1, 1, 0.4)}
BOX = {"cbl3d": "; true box 5120 m x 5120 m x 2048 m (x, y, z of the source file; cells of 40 m x 40 m x 16 m, GenCFD, arXiv 2409.18359, "
                "sec. 6.7.5): x, y, z here times 5120 m"}

_TLS = threading.local()                       # scratch memory of each decoding thread


def idle():
    """Everything else on this PC goes first."""
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x40)
    else:
        os.nice(19)


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def clock(s):
    return f"{int(s) // 3600}:{int(s) % 3600 // 60:02d}:{int(s) % 60:02d}"


# ------------------------------------------------------------------------------------------------ edges
def edge_module(path):
    """joint_edges.py: edges(set_name, points, grid_shape=None, key=None) -> (int32 [2, E], description);
    key = dict(split=, member=, geom_id=) tells it which original mesh file belongs to the points."""
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing: it makes the mesh edges")
    s = importlib.util.spec_from_file_location("joint_edges_used", path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


_WORKER = {}


def _edge_start(path):
    def alone():                               # the main program was killed: a worker would wait for work forever
        multiprocessing.parent_process().join()
        os._exit(1)
    threading.Thread(target=alone, daemon=True).start()
    idle()
    _WORKER["m"] = edge_module(path)


def _edge_job(name, points, grid_shape, key, m=None):
    e, what = (m or _WORKER["m"]).edges(name, points, grid_shape=grid_shape, key=key)
    n = int(np.prod(grid_shape)) if grid_shape else len(points)
    e = np.ascontiguousarray(e)
    if e.dtype != np.int32 or e.ndim != 2 or e.shape[0] != 2 or not e.shape[1]:
        raise ValueError(f"{name} {key}: edges are {e.dtype} {e.shape}")
    if e.min() < 0 or e.max() >= n:
        raise ValueError(f"{name} {key}: an edge points outside the {n} nodes")
    if (e[0] == e[1]).any():
        raise ValueError(f"{name} {key}: self-loops")
    k = np.minimum(e[0], e[1]).astype(np.int64) * n + np.maximum(e[0], e[1])
    if len(np.unique(k)) != len(k):
        raise ValueError(f"{name} {key}: an edge is stored twice")
    return e, str(what)


class Edges:
    """The different edge arrays of a file. Sets with one mesh keep the array in memory; the others put them into a work
    file, because HDF5 must know all sizes before the first array is written. Equal arrays are kept once."""
    def __init__(self, index, counts, nodes, texts, kind=None, path=None, mem=None):
        self.index, self.counts, self.nodes, self.path, self.mem = index, counts, nodes, path, mem
        self.texts, self.kind = texts, kind    # what the edges are; kind = number of the text per sample, if there are several
        c = np.bincount(kind, minlength=len(texts)) if len(texts) > 1 else [0]
        self.what = texts[0] if len(texts) == 1 else " | ".join(f"{n:,} samples: {t}" for n, t in zip(c, texts))
        self.start = np.concatenate([[0], np.cumsum(np.asarray(counts, np.int64) * 8)])

    def get(self, k):
        if self.mem is not None:
            return self.mem[k]
        return joint_store.Array(self.path, self.start[k], (2, int(self.counts[k])), np.int32)[:]

    def close(self):
        """Forget and delete the work file."""
        if self.path:
            f = joint_store._OPEN.pop((os.getpid(), self.path), None)
            if f:
                f.close()
            for p in (self.path, self.path + ".json"):
                if os.path.exists(p):
                    os.remove(p)


def make_edges(p, a, work):
    """Edges of all samples of plan p (one array per different mesh)."""
    ds = p.ds
    if ds.kind == "grid":
        e, what = _edge_job(p.name, grid_points(ds.grid_shape, p.name), tuple(ds.grid_shape), None, a.edge_module)
        return Edges(np.zeros(p.n, np.int64), [e.shape[1]], [int(p.N[0])], [what], mem=[e])
    gone = no_mesh(p, a)
    if gone.any():                             # before hours of work, not in the middle
        raise RuntimeError(f"{p.file}: the mesh files of {gone.sum()} of {p.n} samples are not on this PC yet (first: {p.tag[gone.argmax()]}); "
                           "see _drivaernet in joint_edges.py")
    ids, first, inv = np.unique(p.geom, return_index=True, return_inverse=True)
    if len(ids) == 1:
        e, what = _edge_job(p.name, ds.points(p.split, int(p.first[0])), None, p.key(0), a.edge_module)
        return Edges(np.zeros(p.n, np.int64), [e.shape[1]], [int(p.N[0])], [what], mem=[e])
    order = np.argsort(first)                  # meshes in the order of their first sample
    rank = np.empty(len(ids), np.int64)
    rank[order] = np.arange(len(ids))
    mesh = rank[inv]                           # sample -> mesh
    path = os.path.join(work, p.file + ".edges")
    code = hashlib.md5(open(a.edges, "rb").read()).hexdigest()
    want = {"manifest": p.md5, "edges": code, "samples": p.fingerprint()}
    if os.path.exists(path + ".json"):
        r = json.load(open(path + ".json", encoding="utf-8"))
        if r["want"] == want and os.path.getsize(path) == 8 * sum(r["counts"]):
            say(f"{p.file}: edges of {len(ids)} meshes are there already")
            return Edges(np.asarray(r["slot"])[mesh], r["counts"], r["nodes"], r["texts"], np.asarray(r["kind"])[mesh], path=path)
    counts, nodes, slot, seen, texts, kind, t0, tl = [], [], [], {}, [], [], time.time(), time.time()
    with ProcessPoolExecutor(a.workers, multiprocessing.get_context("spawn"), _edge_start, (a.edges,)) as pool, open(path, "wb") as f:
        wait = collections.deque()

        def take():
            job, n = wait.popleft()
            arr, txt = job.result()
            h = (n, hashlib.md5(arr).digest())
            if h not in seen:
                seen[h] = len(counts)
                counts.append(int(arr.shape[1]))
                nodes.append(n)
                f.write(memoryview(arr).cast("B"))
            slot.append(seen[h])
            if txt not in texts:
                texts.append(txt)
            kind.append(texts.index(txt))
        for g, s in enumerate(first[order]):
            pts = ds.points(p.split, int(p.first[s]))
            wait.append((pool.submit(_edge_job, p.name, pts, None, p.key(s)), len(pts)))
            if len(wait) >= 2 * a.workers:     # not more meshes in memory than the workers need
                take()
            if time.time() - tl > 15:
                tl = time.time()
                say(f"{p.file}: edges {len(slot)}/{len(ids)} meshes, {clock((tl - t0) / max(len(slot), 1) * (len(ids) - len(slot)))} left")
        while wait:
            take()
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"want": want, "counts": counts, "nodes": nodes, "slot": slot, "texts": texts, "kind": kind}, f)
    os.replace(path + ".tmp", path + ".json")
    say(f"{p.file}: edges of {len(ids)} meshes in {clock(time.time() - t0)}, {len(counts)} different arrays, {sum(counts) * 8 / GB:.2f} GB")
    return Edges(np.asarray(slot)[mesh], counts, nodes, texts, np.asarray(kind)[mesh], path=path)


def no_mesh(p, a):
    """Per sample: joint_edges.py needs its original mesh file and does not find it."""
    f = getattr(a.edge_module, "missing", None)
    return np.array([f(p.name, p.key(i)) for i in range(p.n)]) if f else np.zeros(p.n, bool)


def grid_points(shape, name):
    """Cell centres in the unit square / cube, the longest side has length 1; nodes in C order of the array, columns x, y(, z)."""
    G = max(shape)
    c = np.meshgrid(*[(np.arange(s) + 0.5) / G for s in shape], indexing="ij")
    return np.stack([c[k].ravel() * w for k, w in zip(AXES.get(name, range(len(shape))), CELL.get(name, (1, 1, 1)))], 1)


# ------------------------------------------------------------------------------------------------ which items become which samples
def registry():
    return json.load(open(REG, encoding="utf-8"))["datasets"]


# samples in the 46 public volume files of SuperWing (data_vol.0, .1, .2, ...)
VOL_FILES = [744, 739, 705, 678, 656, 689, 648, 666, 644, 654, 694, 647, 692, 694, 731, 723, 700, 714, 671, 680, 680, 650, 667,
             645, 667, 665, 674, 717, 598, 538, 631, 575, 562, 605, 583, 643, 629, 520, 579, 572, 447, 469, 539, 500, 545, 187]
_WINGS = {}


def wing_designs():
    """Wing design of every public SuperWing sample, by its number."""
    import gzip
    t = json.load(gzip.open(SUPERWING))
    c = t["columns"].index("wing_shape_idx")
    return np.array([t["attrs"][f"superwing_{i:05d}.h5"][c] for i in range(len(t["attrs"]))])


def volume_designs(ds, md5):
    """Wing design of every sample number of superwing_vol. In Ariadne's copy the volume files are numbered in the order of a
    sorted file list (0, 1, 10, 11, ..., 2, 20, ...), so there the volume of a sample belongs to another wing than the index
    says; a set made in the order 0, 1, 2, ... follows the index. Which one this is can be seen in the data: two samples of
    one wing have the same mesh and share about 12 % of their randomly drawn nodes, samples of two wings share none."""
    if md5 not in _WINGS:
        first, by_name = np.r_[0, np.cumsum(VOL_FILES)], sorted(range(len(VOL_FILES)), key=str)
        index = wing_designs()
        maps = [index, index[np.concatenate([np.arange(first[k], first[k + 1]) for k in by_name])]]
        place = [(s, i) for s in ("train", "test") for i in range(int(ds.manifest["splits"][s]["n_items"]))]
        num = np.array([int(t.decode()[-5:]) for s in ("train", "test") for h, _ in ds.shards(s) for t in h["tag"].astype("S")])
        rows = lambda k: np.ascontiguousarray(ds.points(*place[k]), np.float32).view("V12").ravel()
        share = []
        for m, other in (maps, maps[::-1]):
            u, at, g = np.unique(m[num], return_index=True, return_inverse=True)
            pair = [(at[g[k]], k) for k in range(len(num)) if at[g[k]] != k and other[num[at[g[k]]]] != other[num[k]]][:3]
            share.append([float(np.isin(rows(i), rows(k)).mean()) for i, k in pair])
        fits = [len(x) == 3 and min(x) > 0.05 for x in share]
        if sum(fits) != 1:
            raise SystemExit(f"superwing_vol: the wing of the samples is not clear, shares of equal nodes {share}")
        _WINGS[md5] = (maps[fits.index(True)], ("the number in the source", "the sorted file list of Ariadne")[fits.index(True)])
    return _WINGS[md5]


_FOILS = {}


def airfoils(ds, md5):
    """Airfoil of every case of gaot_naca2412, by its sample number. The source does not tell it, but there are only 500 airfoils
    for all cases, so a random split would put the same airfoil on both sides. The nodes tell it: every case is a random part
    of the nodes of its own mesh, and the meshes of one airfoil have the nodes on the airfoil in common. Two cases of one
    airfoil share 8 nodes on average, two others none or one or two (thin places where the outlines meet). So cases are joined as
    long as the mean number of shared nodes is large: the last joins are at 2.3, 2.3 and 2.0, the next would be at 1.3, and between
    2.0 and 1.3 there are exactly 500 groups."""
    if md5 not in _FOILS:
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.sparse import csr_matrix
        from scipy.spatial.distance import squareform
        num = np.array([int(t.decode()[len("sample"):]) for s in ("train", "test") for h, _ in ds.shards(s) for t in h["tag"].astype("S")])
        nodes = [np.unique(np.ascontiguousarray(ds.points(s, i), np.float32).view(np.int64).ravel())
                 for s in ("train", "test") for i in range(int(ds.start[s][-1]))]
        case = np.repeat(np.arange(len(num)), [len(x) for x in nodes])
        _, node, n = np.unique(np.concatenate(nodes), return_inverse=True, return_counts=True)
        use = ((n > 1) & (n <= 60))[node]      # the two ends of the chord, (0, 0) and (1, 0), belong to thousands of cases
        m = csr_matrix((np.ones(use.sum(), np.float32), (case[use], node[use])), (len(num), len(n)))
        shared = (m @ m.T).toarray()
        np.fill_diagonal(shared, 0)
        top = float(shared.max())
        d = top - shared
        np.fill_diagonal(d, 0)
        g = fcluster(linkage(squareform(d, checks=False), "average"), top - 1.65, "distance")
        if len(set(g)) != 500:
            raise SystemExit(f"gaot_naca2412: {len(set(g))} airfoils found from shared nodes, 500 expected")
        _, first, g = np.unique(g, return_index=True, return_inverse=True)     # numbered by their first case
        _FOILS[md5] = dict(zip(num.tolist(), first.argsort().argsort()[g].tolist()))
    return _FOILS[md5]


def split_groups(name, member, tag, ds, md5):
    """What must stay on one side of a random split: the wing design, the airfoil or the aircraft, else the simulation itself."""
    name = SHAPE_OF.get(name, name)
    if name == "gaot_naca2412":
        g = airfoils(ds, md5)
        return [f"airfoil_{g[int(x[len('sample'):])]}" for x in tag], "airfoil (500 for all cases; found by the mesh nodes that cases share)"
    if name in ("superwing", "superwing_vol"):
        w, how = volume_designs(ds, md5) if name == "superwing_vol" else (wing_designs(), "the number in the source")
        return [f"design_{w[int(x[-5:])]}" for x in tag], f"wing design (wing_shape_idx of the source, found by {how})"
    if name in SHAPES:
        with gzip.open(SHAPE_INDEX.format(name), "rt", encoding="utf-8") as f:
            g = {x["member"]: x["group"] for x in json.load(f)["shapes"]}
        return [f"group_{g[int(m)]}" for m in member], SHAPES[name][1]
    if name.startswith("hiliftaeroml"):
        return [re.search(r"geo_(LHC\d+)_AoA", x).group(1) for x in tag], "aircraft geometry (all its angles of attack)"
    return [str(int(m)) for m in member], "member"


TGC_FILES = sorted(f"turbulence_gravity_cooling_rho0_{r}_Z_{z}_T0_{t}.hdf5" for r in ("0.445", "4.45", "44.5") for z in ("0", "0.1", "1")
                   for t in ("10", "100", "1000"))
TGC_NOTE = ("member of well_tgc64 = number of the run when the 27 parameter files of The Well are taken in the order of their sorted names (Z_0.1 "
            "before Z_0 and Z_1): 0..2159 training part (80 runs per file), 2160..2429 validation part (10), 2430..2699 test part (10)")


def source_run(name, m):
    """Attributes of one sample of well_tgc64: which simulation it is. The number alone does not tell it (see TGC_NOTE)."""
    if name != "well_tgc64":
        return {}
    first, n = (0, 80) if m < 2160 else (2160, 10) if m < 2430 else (2430, 10)
    file, run = divmod(int(m) - first, n)
    w = TGC_FILES[file][:-len(".hdf5")].split("_")
    return {"source_file": TGC_FILES[file], "source_run": np.int64(run), **{k: float(w[w.index(k) + 1]) for k in ("rho0", "Z", "T0")}}


def step_text(name, train, test):
    return (f"two neighbouring times lie {train} source step(s) apart in {name}.h5 but {test} in {name}_infer.h5: a model that learned to predict the "
            "next step of one file cannot be judged with the steps of the other")


class Plan:
    """The samples of one split: first item, member, times, mesh, and what is left out and why."""
    def __init__(self, name, root, split, keep_missing=False, limit=0):
        self.name, self.split, self.keep_missing, self.limit = name, split, keep_missing, limit
        self.ds = ds = joint_store.Dataset(name, root)
        self.md5 = joint_store.manifest_md5(name, root)
        self.K, self.S = len(ds.fields), len(ds.static_fields)
        self.rows = 3 + self.K + self.S
        self.file = (f"TEST{limit}_" if limit else "") + name + ("" if split == "train" else "_infer") + ".h5"
        special = ds.manifest.get("special") or {}
        if ds.manifest.get("valid_rules"):
            raise SystemExit(f"{name}: valid_rules {ds.manifest['valid_rules']} are not handled")
        # `valid` is False for a constant channel (the converter's rule: nothing to scale) and, only where the manifest
        # says so, for a channel with NaN in the source. The first has its true value in the shard, the second a 0.
        nan_rule = special.get("nonfinite") == "invalidate_field"
        mem, tim, val, geo, tag, npt, none = [], [], [], [], [], [], []
        for (h, n), s in zip(ds.shards(split), ds.manifest["splits"][split]["shards"]):
            if len(h["member"]) != n:
                raise SystemExit(f"{name}/{s['path']}: {len(h['member'])} items, the manifest says {n}")
            v = np.asarray(h["valid"], bool).reshape(n, self.K)
            no = np.zeros(n, bool)             # no static row at all: the value is unknown
            if self.S:
                r = np.asarray(h["static_row"], np.int64)
                no = r < 0
                v = np.concatenate([v, np.asarray(h["static_valid"], bool)[np.maximum(r, 0)] & ~no[:, None]], 1)
            mem.append(np.asarray(h["member"], np.int64)), tim.append(np.asarray(h["time"], np.int64)), val.append(v), none.append(no)
            tag.append(np.char.decode(h["tag"].astype("S"), "utf-8"))
            geo.append(np.asarray(h["geom"], np.int64) if ds.kind == "points" else np.full(n, -1, np.int64))
            npt.append(np.diff(np.asarray(h["val_ptr"], np.int64)) if ds.kind == "points" else np.full(n, int(np.prod(ds.grid_shape))))
        mem, tim, val, geo, tag, npt, none = (np.concatenate(x) for x in (mem, tim, val, geo, tag, npt, none))
        self.items = len(mem)
        self.valid, self.time = val, tim
        lost = (~val if nan_rule else np.zeros_like(val)) | none[:, None] & (np.arange(val.shape[1]) >= self.K)
        self.lost = lost                       # item, channel: the value does not exist
        self.constant = ~val & ~lost           # must be a constant, checked while decoding
        ex = (registry().get(name) or {}).get("train_exclude") if split == "train" else None
        out_reg = np.isin(mem, np.asarray((ex or {}).get("members", []), np.int64))
        out_miss = lost.any(1) & ~out_reg & (not keep_missing)
        # one member = one sample, when all members have the same list of times
        u, first, inv, cnt = np.unique(mem, return_index=True, return_inverse=True, return_counts=True)
        T = int(cnt[0])
        ok = (cnt == T).all()
        if ok:
            at = first[:, None] + np.arange(T)
            ok = at.max() < len(mem) and (mem[at] == u[:, None]).all() and (tim[at] == tim[at[0]]).all() \
                and (T == 1 or (np.diff(tim[at[0]]) > 0).all()) and (geo[at] == geo[at[:, :1]]).all()
        self.single = not ok                   # no common list of times: every item is a sample, split_group keeps them together
        if self.single:
            T, first = 1, np.arange(len(mem))
        self.T, first = T, np.sort(first)
        at = first[:, None] + np.arange(T)
        r, m = out_reg[at].any(1), out_miss[at].any(1)
        first = first[~r & ~m]
        self.left_out = {"registry_train_exclude": int(r.sum()) * T, "missing_channel": int((m & ~r).sum()) * T}
        self.first_all = len(first)
        if limit:
            first = first[:max(1, limit // T)]
        self.first, self.n = first, len(first)
        if not self.n:
            raise SystemExit(f"{name} {split}: no sample is left")
        self.member, self.geom, self.N, self.tag = mem[first], geo[first], npt[first], [str(x) for x in tag[first]]
        self.times = tim[first[0]:first[0] + T].tolist()
        self.group, self.group_is = split_groups(name, self.member, self.tag, ds, self.md5)
        used = (first[:, None] + np.arange(T)).ravel()
        self.kept_missing = int(lost[used].any(1).sum())
        names = ds.fields + ds.static_fields
        self.const_note = {names[k]: int(self.constant[used, k].sum()) for k in range(len(names)) if self.constant[used, k].any()}
        xu, cu = UNITS.get(name, (None, None))
        if cu is None or len(cu) != len(names):
            say(f"WARNING {name}: no units are known for {names}, the names are written without")
            xu, cu = "unknown", [None] * len(names)
        self.x_unit = xu
        self.names = ["x_coord", "y_coord", "z_coord"] + [n if c is None else f"{n}({c})" for n, c in zip(names, cu)]
        man = ds.manifest["splits"]
        self.unused = {s: int(man[s]["n_items"]) for s in man if s not in ("train", "test")}
        # Ariadne reconstructs single states, so its two splits may keep different times. For a model that predicts the next
        # step it matters: the same "one step" is then another interval.
        self.step_warning, step = None, {}
        if self.T > 1 and {"train", "test"} <= set(ds.start):
            for s in ("train", "test"):
                step[s] = sorted(set(np.diff(np.unique(np.concatenate([np.asarray(h["time"], np.int64) for h, _ in ds.shards(s)]))).tolist()))
            if step["train"] != step["test"]:
                self.step_warning = step_text(name, *("/".join(map(str, step[s])) for s in ("train", "test")))

    def key(self, i):
        """Which case of the source: joint_edges.py finds the original mesh file with it."""
        return dict(split=self.split, member=int(self.member[i]), geom_id=int(self.geom[i]))

    def fingerprint(self):
        return hashlib.md5(self.first.tobytes() + self.geom.tobytes()).hexdigest()

    def nodal(self, i=None):
        """Bytes of nodal_data, of one sample or of all."""
        return self.rows * self.T * 4 * int(self.N.sum() if i is None else self.N[i])

    def meta(self):
        """HDF5's own bytes (groups, headers, attributes, small tables), measured on 24 files, right to about 1 %."""
        own = len(np.unique(self.geom)) > 1
        return 24000 + self.n * ((1300 if own else 1040) + 3 * self.T)


def table_row(p, e_bytes, exact, e_text, size=None):
    N = f"{p.N.min():,}" if p.N.min() == p.N.max() else f"{p.N.min():,}..{p.N.max():,}"
    total = size or p.nodal() + e_bytes + p.meta()
    return [p.file, "train" if p.split == "train" else "test", f"{p.n:,}", str(p.T), N, str(p.rows), e_text, f"{'' if exact else '~'}{total:,}"], total


def show(rows, head):
    w = [max(len(r[i]) for r in rows + [head]) for i in range(len(head))]
    for r in [head] + rows:
        print("  ".join(c.ljust(w[i]) if i < 2 else c.rjust(w[i]) for i, c in enumerate(r)), flush=True)


def plan(a):
    a.edge_module = edge_module(a.edges)
    rows, total, notes, ready, again = [], 0, [], 0, {}
    for name in a.sets:
        base = None
        for split in a.splits:
            p = make_plan(a, name, split)
            if p is None:
                continue
            u, f = np.unique(p.geom, return_index=True)
            rec = record(a.out, p.file) if os.path.exists(os.path.join(a.out, p.file)) else None
            size = rec["bytes"] if rec else None
            if rec:                            # finished, but perhaps not as it would be written today
                bad = why_again(os.path.join(a.out, p.file), p, rec, base)
                if bad:
                    again[p.file] = f"{p.file} ({', '.join(bad)})"
                else:
                    ready += size
            base = rec if split == "train" and p.file not in again else None
            if rec:                            # written already: the true numbers
                eb, exact, et = 0, True, f"{rec['E'][0]:,}" if rec["E"][0] == rec["E"][1] else f"{rec['E'][0]:,}..{rec['E'][1]:,}"
            elif len(u) == 1:                  # one mesh for all samples: exact
                ed = make_edges(p, a, None)
                eb, exact, et = 8 * ed.counts[0], True, f"{ed.counts[0]:,}"
            else:                              # own meshes: edges per node from three of them
                gone = no_mesh(p, a)
                if gone.any():
                    notes.append(f"  {p.file}: NOT READY, the mesh files of {gone.sum()} of {p.n} samples are not on this PC yet; the export stops with an error")
                c = f[~gone[f]]
                q = [c[np.argsort(p.N[c])[k]] for k in {0, len(c) // 2, len(c) - 1}]
                x = [_edge_job(name, p.ds.points(split, int(p.first[s])), None, p.key(s), a.edge_module)[0] for s in q]
                r = np.mean([e.shape[1] / p.N[s] for e, s in zip(x, q)])
                same = len({e.tobytes() for e in x}) == 1 and len(x) > 1      # one connectivity for all, stored once
                eb, exact, et = int(8 * r * (p.N[0] if same else p.N[f].sum())), False, f"~{x[0].shape[1]:,}" if same else f"~{r:.2f} N"
            row, b = table_row(p, eb, exact, et, size)
            rows.append(row)
            total += b
            notes += notes_of(p)
    show(rows, ["file", "split", "samples", "T", "N", "rows", "E", "bytes"])
    print(f"total {total:,} bytes = {total / GB:.1f} GB in {len(rows)} files (~ = edges estimated from three meshes; a finished file has "
          "its true size, any other one without ~ is right to 0.01 %, because HDF5's own bytes are estimated)")
    print("\n".join(notes))
    d = a.out
    while not os.path.isdir(d):
        d = os.path.dirname(os.path.abspath(d))
    if again:
        print("finished, but not as it would be written today, needs --replace:\n  " + "\n  ".join(again.values()))
    free = shutil.disk_usage(d).free
    print(f"free on the disk of {a.out}: {free / GB:.0f} GB; still to write {(total - ready) / GB:.0f} GB" +
          ("" if free - (total - ready) > SPARE else "   WARNING: NOT ENOUGH SPACE"))


def notes_of(p):
    n = [f"  {p.file}: {p.items:,} items in the manifest, {p.first_all * p.T:,} exported"]
    n += [f"  {p.file}: {v:,} items left out, reason {k}" for k, v in p.left_out.items() if v]
    n += [f"  {p.file}: channel {k} is constant in {v:,} items (marked invalid in the source, written with its value)" for k, v in p.const_note.items()]
    if p.limit:
        n.append(f"  {p.file}: TEST, only {p.n * p.T:,} of {p.first_all * p.T:,} items")
    if p.kept_missing:
        n.append(f"  {p.file}: {p.kept_missing:,} items with a missing channel are written as NaN")
    if p.single:
        n.append(f"  {p.file}: " + ("every point cloud of a shape is a sample of its own" if p.name in SHAPES else
                 "WARNING, the members have different lists of times: every item is a sample of its own (T = 1)"))
    if p.step_warning:
        n.append(f"  {p.file}: WARNING, {p.step_warning}")
    if p.split == "train" or "train" not in p.ds.start:
        n += [f"  {p.name}: {v:,} {k} items of Ariadne are not exported" for k, v in p.unused.items()]
    return n


def make_plan(a, name, split):
    d = joint_store.Dataset(name, a.root)
    if split not in d.start:
        return None
    return Plan(name, a.root, split, a.keep_missing, a.max_items)


# ------------------------------------------------------------------------------------------------ reading and decoding
class Reads:
    """All array parts that a block of samples needs, read in disk order; parts that nearly touch are read in one go."""
    def __init__(self):
        self.want, self.got = {}, {}

    def add(self, arr, a, b):
        if isinstance(arr, joint_store.Array):
            self.want.setdefault(id(arr), (arr, set()))[1].add((int(a), int(b)))

    def load(self):
        n = 0
        for k, (arr, w) in sorted(self.want.items(), key=lambda x: (x[1][0].path, x[1][0].offset)):
            runs = []
            for a, b in sorted(w):
                if runs and (a - runs[-1][1]) * arr.row <= 1 << 20:
                    runs[-1][1] = max(b, runs[-1][1])
                else:
                    runs.append([a, b])
            self.got[k] = ([r[0] for r in runs], [arr[r[0]:r[1]] for r in runs])
            n += sum(x.nbytes for x in self.got[k][1])
        return n

    def get(self, arr, a, b):
        if not isinstance(arr, joint_store.Array):
            return arr[a:b]
        at, x = self.got[id(arr)]
        k = bisect.bisect_right(at, a) - 1
        return x[k][a - at[k]:b - at[k]]


class Stats:
    """min, max, mean and std per row in float64, from the float32 numbers of the file; NaN is not counted."""
    def __init__(self, rows):
        self.n, self.mean, self.m2 = np.zeros(rows), np.zeros(rows), np.zeros(rows)
        self.min, self.max = np.full(rows, np.inf), np.full(rows, -np.inf)

    def add(self, r, n, mean, m2, lo, hi):
        """Merge a part with n values (Chan's formula: no large sums of squares that cancel)."""
        if n:
            t, d = self.n[r] + n, mean - self.mean[r]
            self.m2[r] += m2 + d * d * self.n[r] * n / t
            self.mean[r] += d * n / t
            self.n[r], self.min[r], self.max[r] = t, min(self.min[r], lo), max(self.max[r], hi)

    def merge(self, o):
        for r in range(len(self.n)):
            self.add(r, o.n[r], o.mean[r], o.m2[r], o.min[r], o.max[r])

    def result(self):
        return {"min": self.min, "max": self.max, "mean": self.mean, "std": np.sqrt(self.m2 / np.maximum(self.n, 1))}


def _scratch():
    if not hasattr(_TLS, "s"):
        _TLS.s = np.empty(CHUNK, np.float64)
    return _TLS.s


def row_stats(st, r, x, times=1):
    s0 = _scratch()
    for a in range(0, len(x), CHUNK):
        c = x[a:a + CHUNK]
        s = s0[:len(c)]
        np.copyto(s, c)
        m = float(s.sum()) / len(s)
        if m != m:                             # NaN: only with --keep_missing
            s = s[~np.isnan(s)].copy()
            if not len(s):
                continue
            m = float(s.sum()) / len(s)
        s -= m
        st.add(r, len(s) * times, m, float(np.dot(s, s)) * times, float(np.nanmin(c)), float(np.nanmax(c)))


def decode(p, i, rd, xyz):
    """Sample i as nodal_data [rows, T, N], its statistics, and mean |x| per item and channel against the stored value."""
    N, K, ds = int(p.N[i]), p.K, p.ds
    out = np.empty((p.rows, p.T, N), np.float32)
    st, s0 = Stats(p.rows), _scratch()
    out[:3] = 0
    if xyz is None:
        h, j = ds.locate(p.split, int(p.first[i]))
        xyz = _points(p, h, j, rd)
    if xyz.shape[0] != N:
        raise ValueError(f"{p.file} sample {i}: {xyz.shape[0]} points and {N} values")
    for d in range(xyz.shape[1]):
        out[d, 0] = xyz[:, d]
    out[:3, 1:] = out[:3, :1]
    for d in range(3):
        row_stats(st, d, out[d, 0], p.T)
    worst = 0.0
    for t in range(p.T):
        it = int(p.first[i]) + t
        h, j = ds.locate(p.split, it)
        jobs = []                              # (row, stored numbers, scale, offset, stored mean |x|)
        if ds.kind == "grid":
            raw = rd.get(h["data"], j, j + 1)[0].reshape(K, -1)
            sc, of = _scale(h, "data", j, K)
            jobs += [(k, raw[k], sc[k], of[k], h["l1"][j][k]) for k in range(K)]
            if p.S:
                r = int(h["static_row"][j])
                if r >= 0:
                    raw = rd.get(h["static"], r, r + 1)[0].reshape(p.S, -1)
                    sc, of = _scale(h, "static", r, p.S)
                    jobs += [(K + k, raw[k], sc[k], of[k], h["static_l1"][r][k]) for k in range(p.S)]
        else:
            raw = rd.get(h["values"], int(h["val_ptr"][j]), int(h["val_ptr"][j + 1]))
            sc, of = _scale(h, "val", j, K)
            jobs += [(k, raw[:, k], sc[k], of[k], h["l1"][j][k]) for k in range(K)]
        done = set()
        for k, raw_k, sc_k, of_k, l1 in jobs:
            y, tot = out[3 + k, t], 0.0
            for b in range(0, N, CHUNK):       # the same three steps as the reader of our training, in float64
                c = raw_k[b:b + CHUNK]
                s = s0[:len(c)]
                np.copyto(s, c)
                s *= sc_k
                s += of_k
                y[b:b + CHUNK] = s
                np.abs(s, out=s)
                tot += float(s.sum())
            if p.lost[it, k]:
                y[:] = np.nan
            else:
                if not np.isfinite(tot):
                    raise ValueError(f"{p.file} sample {i}, item {it}, channel {p.names[3 + k]}: a value is not finite, "
                                     "but the source does not mark the channel as missing")
                worst = max(worst, abs(tot / N - l1) / max(abs(l1), 1e-300) if l1 else tot / N)
                if p.constant[it, k] and y.min() != y.max():
                    raise ValueError(f"{p.file} sample {i}, item {it}, channel {p.names[3 + k]}: marked invalid, but not constant")
            done.add(k)
        for k in set(range(K + p.S)) - done:   # no static row: only with --keep_missing
            out[3 + k, t] = np.nan
        for k in range(K + p.S):
            row_stats(st, 3 + k, out[3 + k, t])
    return out, st, worst


def _scale(h, what, j, k):
    return (np.asarray(h[what + "_scale"][j]) if what + "_scale" in h else np.ones(k),
            np.asarray(h[what + "_offset"][j]) if what + "_offset" in h else np.zeros(k))


def _mesh(p, h, j):
    r = h.row.get(int(h["geom"][j]))
    if r is None:                              # a mesh that all samples share lies in its own file
        h, r = p.ds.shard(p.ds.fixed[int(h["geom"][j])]), 0
    return h["points"], int(h["geom_pt_ptr"][r]), int(h["geom_pt_ptr"][r + 1])


def _points(p, h, j, rd):
    arr, a, b = _mesh(p, h, j)
    return rd.get(arr, a, b)


def reads_of(p, samples, shared_xyz):
    rd = Reads()
    for i in samples:
        for t in range(p.T):
            h, j = p.ds.locate(p.split, int(p.first[i]) + t)
            if p.ds.kind == "grid":
                rd.add(h["data"], j, j + 1)
                if p.S and h["static_row"][j] >= 0:
                    rd.add(h["static"], int(h["static_row"][j]), int(h["static_row"][j]) + 1)
            else:
                rd.add(h["values"], h["val_ptr"][j], h["val_ptr"][j + 1])
        if not shared_xyz:
            rd.add(*_mesh(p, h, j))
    return rd


# ------------------------------------------------------------------------------------------------ writing
class Memory:
    """A file in memory that keeps only what was written; everything else reads as zero."""
    PAGE = 1 << 12

    def __init__(self):
        self.page, self.pos, self.size = {}, 0, 0

    def _parts(self, n):
        while n > 0:
            k, a = divmod(self.pos, self.PAGE)
            m = min(n, self.PAGE - a)
            yield k, a, m
            self.pos, n = self.pos + m, n - m

    def write(self, b):
        b, at = memoryview(b).cast("B"), 0
        for k, a, m in self._parts(len(b)):
            if k in self.page or any(b[at:at + m]):        # zeros need no page
                self.page.setdefault(k, bytearray(self.PAGE))[a:a + m] = b[at:at + m]
            at += m
        self.size = max(self.size, self.pos)
        return at

    def readinto(self, b):
        b, at = memoryview(b).cast("B"), 0
        for k, a, m in self._parts(min(len(b), max(self.size - self.pos, 0))):
            b[at:at + m] = self.page[k][a:a + m] if k in self.page else bytes(m)
            at += m
        return at

    def read(self, n):
        b = bytearray(n)
        return b[:self.readinto(b)]

    def seek(self, pos, how=0):
        self.pos = pos + (0, self.pos, self.size)[how]
        return self.pos

    def tell(self):
        return self.pos

    def truncate(self, size=None):
        self.size = self.pos if size is None else size
        return self.size

    def flush(self):
        pass


def lay_out(p, ed, attrs):
    """An HDF5 file in memory with every group, attribute and small array, and the large arrays reserved but empty.
    The large arrays get their place last, so everything HDF5 needs to open the file lies together at the front.
    -> the file, and [(offset, bytes, what, number)] of the reserved arrays in file order."""
    mem = Memory()
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dcpl.set_layout(h5py.h5d.CONTIGUOUS)
    dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_LATE)
    dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
    late, where = [], {}

    def reserve(g, name, shape, dtype, what, k):
        d = g.create_dataset(name, shape=shape, dtype=dtype, dcpl=dcpl)
        late.append((d.name, what, k))
        return d

    def small(g, name, x):                     # inside its header if possible: else HDF5 opens a pool for small arrays at the
        x = np.asarray(x)                      # front, and the statistics would land in it instead of behind the data
        c = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        c.set_layout(h5py.h5d.COMPACT if 0 < x.nbytes <= 32768 else h5py.h5d.CONTIGUOUS)
        return g.create_dataset(name, data=x, dcpl=c)
    with h5py.File(mem, "w", libver=("v110", "v110"), alignment_threshold=64, alignment_interval=8) as f:
        for k, v in attrs.items():
            f.attrs[k] = v
        data = f.create_group("data")
        for i in range(p.n):
            g = data.create_group(str(i))
            m = g.create_group("metadata").attrs
            k = int(ed.index[i])
            m["num_nodes"], m["num_edges"], m["num_timesteps"] = np.int64(p.N[i]), np.int64(ed.counts[k]), np.int64(p.T)
            m["member"], m["geometry"], m["times"] = np.int64(p.member[i]), np.int64(p.geom[i]), sample_times(p, i)
            m["split_group"], m["filename_id"] = p.group[i], p.tag[i]
            for q, v in source_run(p.name, p.member[i]).items():
                m[q] = v
            if k in where:
                g["mesh_edge"] = where[k]      # a hard link: the same array under one more name
            else:
                where[k] = reserve(g, "mesh_edge", (2, ed.counts[k]), "<i4", "edges", k)
            reserve(g, "nodal_data", (p.rows, p.T, int(p.N[i])), "<f4", "nodal", i)
        m = f.create_group("metadata")
        small(m, "feature_names", np.array([n.encode() for n in p.names]))
        ids, none = np.arange(p.n, dtype=np.int64), np.zeros(0, np.int64)
        s = m.create_group("splits")
        for q in ("train", "val", "test"):
            small(s, q, ids if q == p.split else none)
        d = small(m, "source_items", p.first)
        d.attrs["meaning"] = f"number of the first item of each sample in the {p.split} split of the source; its T items follow each other"
        if len(ed.texts) > 1:
            d = small(m, "edge_source", np.asarray(ed.kind, np.int64))
            d.attrs["meaning"] = json.dumps({str(k): t for k, t in enumerate(ed.texts)})
        for g in ("normalization_params", "file_statistics"):
            g = m.create_group(g)
            own = p.split == "train" or "train" not in p.ds.start
            g.attrs["computed_from"] = "this file" if own or g.name.endswith("file_statistics") else \
                f"the training file {p.file.replace('_infer.h5', '.h5')}"
            for q in ("min", "max", "mean", "std"):
                reserve(g, q, (p.rows,), "<f8", g.name.rsplit("/", 1)[1], q)
        todo = []
        for name, what, k in late:
            d = f[name]
            d[(0,) * d.ndim] = 0               # the first write gives the whole array its place
            todo.append((d.id.get_offset(), d.nbytes, what, k))
    if todo != sorted(todo):                   # the statistics must come last, else no checksum on the way
        raise RuntimeError("HDF5 did not place the arrays in the order of writing")
    return mem, todo


def sample_times(p, i):
    return p.time[p.first[i]:p.first[i] + p.T].astype(np.int32)


# olbc_sqh_rubber is split into two files (joint_part_rubber.py): items with a complete stress and items whose stress is NaN at 1 to 3 nodes. Together they keep the weight of
# the set, shared by their numbers of training items, so that every item is drawn as often as in Ariadne.
PARTS = {"olbc_sqh_rubber": ("olbc_sqh_rubber", 7058 / 8093), "olbc_sqh_rubber_u": ("olbc_sqh_rubber", 1035 / 8093)}


def weight(name, e):
    if name in PARTS:
        return float(registry()[PARTS[name][0]]["sample_weight"] * PARTS[name][1])
    return float(SHAPES[name][0] if name in SHAPES else e.get("sample_weight") or 1.0)


def root_attrs(p, e, edges=""):
    ds, t = p.ds, p.times
    if ds.kind == "grid":
        ax = AXES.get(p.name)
        where = (f"cell centres of the {' x '.join(map(str, ds.grid_shape))} grid, (index + 0.5) / {max(ds.grid_shape)}; "
                 "node order: last axis fastest; the box is scaled to length 1" +
                 ("; the source stores " + ", ".join(f"{c} along array axis {k}" for c, k in zip("xyz", ax)) if ax else "") + BOX.get(p.name, ""))
    elif p.name in SHAPES:
        where = "every shape is moved and scaled: the centre of its bounding box is 0, the longest side is 1"
    else:
        where = "as in the source"
    steps = sorted(set(np.diff(t).tolist()))
    a = {
        "num_samples": np.int64(p.n), "num_features": np.int64(p.rows), "num_timesteps": np.int64(p.T),
        "builder_input_var": np.int64(p.K), "builder_output_var": np.int64(p.K), "builder_cond_var": np.int64(p.S),
        "input_var": np.int64(p.K), "output_var": np.int64(p.K), "cond_var": np.int64(p.S),
        "row_layout": f"0:3 = x, y, z; 3:{3 + p.K} = state channels" +
                      (f"; {3 + p.K}:{p.rows} = condition channels (static)" if p.S else "") + "; no node-type row",
        "id_scheme": "0 .. num_samples - 1, in the order of the source (metadata/source_items)",
        "source": f"joint training data of Ariadne (arXiv 2612.19893), set {p.name}, split {p.split}, "
                  f"{ds.manifest['format']}, manifest md5 {p.md5}",
        "edges": edges, "complete": not p.limit, "sample_weight": weight(p.name, e),
        "split_group_attr": "split_group", "split_group_is": p.group_is,
        "coordinates": where,
        "coordinate_unit": p.x_unit,
        "units_note": UNIT_NOTE + ("; " + INFERRED[p.name] if p.name in INFERRED else ""),
        "times": np.asarray(t, np.int32),
        "time_note": "no time: the number counts the point clouds drawn from one shape" if p.name in SHAPES else "steady, no time" if t == [-1] else
                     f"step numbers of the source, distance {'/'.join(map(str, steps)) or '-'}; Ariadne keeps no other time",
        "data_type": ds.manifest["type"],
        "items_in_source": np.int64(p.items), "items_left_out": json.dumps({**p.left_out, **({"test_limit": (p.first_all - p.n) * p.T} if p.limit else {})}),
        "items_with_nan": np.int64(p.kept_missing),
    }
    if p.name in SHAPE_OF:
        a["source"] += (f"; points of {SHAPE_OF[p.name]}, outward normals computed by us from the surface mesh (Ariadne reads them from its own "
                        "source files), stored as 16-bit numbers")
    if p.name in SHAPES or p.name in SHAPE_OF:
        a["stream"] = "geometry: a stream of its own in Ariadne, sample_weight counts only among the shape sets"
    if p.name == "well_tgc64":
        a["member_is"] = TGC_NOTE + "; source_file, source_run, rho0, Z and T0 are attributes of every sample"
    if p.const_note:
        a["constant_channels"] = json.dumps({"items": p.const_note, "why": "marked invalid in the source because constant, written with the value"})
    if ds.kind == "grid":
        a["grid_shape"] = np.asarray(ds.grid_shape, np.int64)
    w = ["several samples of one member (" + ("point clouds of one shape" if p.name in SHAPES else "different lists of times") + "): split by split_group"] if p.single else []
    w += [p.step_warning] if p.step_warning else []
    if w:
        a["warning"] = "; ".join(w)
    return a


class Direct:
    """A file that is only written from front to back, past the file cache of Windows. The cache is shared: when another
    program copies much data to a slow disk, every cached write waits, also to an idle disk (measured: 2-6 instead of 180 MB/s).
    Such writes must have whole sectors and an aligned buffer; the zeros behind the last byte are cut off at the end."""
    SECTOR = 4096

    def __init__(self, path):
        self.path, self.size, self.fill = path, 0, 0
        self.buf = memoryview(mmap.mmap(-1, 1 << 24))          # mmap: aligned to a page
        if os.name == "nt":
            import msvcrt
            k = ctypes.WinDLL("kernel32", use_last_error=True)
            k.CreateFileW.restype = ctypes.c_void_p
            k.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32,
                                      ctypes.c_uint32, ctypes.c_void_p]
            h = k.CreateFileW(os.path.abspath(path), 0x40000000, 1, None, 2, 0x20000080, None)    # write, new file, no cache
            if h in (None, ctypes.c_void_p(-1).value):
                raise ctypes.WinError(ctypes.get_last_error())
            self.f = os.fdopen(msvcrt.open_osfhandle(h, os.O_BINARY), "wb", buffering=0)
        else:
            self.f = open(path, "wb", buffering=0)

    def write(self, b):
        a = 0
        while a < len(b):
            n = min(len(b) - a, len(self.buf) - self.fill)
            self.buf[self.fill:self.fill + n] = b[a:a + n]
            a, self.fill, self.size = a + n, self.fill + n, self.size + n
            if self.fill == len(self.buf):
                self._out()

    def _out(self):
        n = -(-self.fill // self.SECTOR) * self.SECTOR
        self.buf[self.fill:n] = bytes(n - self.fill)
        if self.f.write(self.buf[:n]) != n:
            raise OSError(f"{self.path}: a write was cut short")
        self.fill = 0

    def finish(self):
        self._out()
        os.fsync(self.f.fileno())
        self.f.close()
        os.truncate(self.path, self.size)

    def close(self):
        self.f.close()


class Writer(threading.Thread):
    """Takes the decoded blocks in order and writes them from front to back, with the SHA-256 on the way."""
    def __init__(self, path, mem, todo, disk, room):
        super().__init__(daemon=True)
        self.f = Direct(path)
        self.mem, self.todo, self.disk, self.room = mem, todo, disk, room
        self.q, self.sha, self.pos, self.gap, self.error, self.next = queue.Queue(), hashlib.sha256(), 0, 0, None, 0
        self.stats, self.worst, self.busy = None, 0.0, 0.0

    def add(self, b):
        b = memoryview(b).cast("B")
        self.sha.update(b)
        self.f.write(b)
        self.pos += len(b)

    def upto(self, off):
        """HDF5's own bytes between the arrays."""
        self.gap += off - self.pos
        self.mem.seek(self.pos)
        while self.pos < off:
            self.add(self.mem.read(min(off - self.pos, 1 << 26)))

    def put(self, what, k, x):
        off, n, w, kk = self.todo[self.next]
        if (w, kk, n) != (what, k, x.nbytes):
            raise RuntimeError(f"{what} {k} with {x.nbytes} bytes comes when {w} {kk} with {n} bytes is due")
        self.upto(off)
        self.add(np.ascontiguousarray(x))
        self.next += 1

    def run(self):
        while True:
            x = self.q.get()
            if x is None:
                return
            try:
                if self.error is None:
                    self.block(x)
            except BaseException as e:         # the main thread stops and shows it
                self.error = e
            finally:
                self.room.release()

    def block(self, x):
        done = [(i, e, f.result()) for i, e, f in x]
        with self.disk:
            t = time.time()
            for i, e, (y, st, worst) in done:
                if e is not None:
                    self.put("edges", e[0], e[1])
                self.put("nodal", i, y)
                self.stats = self.stats or Stats(len(st.n))
                self.stats.merge(st)
                self.worst = max(self.worst, worst)
            self.busy += time.time() - t

    def finish(self, stats, own):
        for g, s in (("normalization_params", stats), ("file_statistics", own)):
            for _ in range(4):
                q = self.todo[self.next][3]
                self.put(g, q, np.asarray(s[q], "<f8"))
        self.upto(self.mem.size)
        self.f.finish()
        return self.sha.hexdigest()


def record(out, file):
    p = os.path.join(out, "_records", file + ".json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def save_record(path, r):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(r, f, indent=1)
    os.replace(path + ".tmp", path)


def outdated(path, p, r, base):
    """What of a finished file is not as this program would write it today (a repaired source, other groups or coordinates)."""
    if r["manifest_md5"] != p.md5 or r["keep_missing"] != p.keep_missing:
        return ["another version of the source or another --keep_missing"]
    want = root_attrs(p, registry().get(p.name) or {})
    del want["edges"]                          # needs all edges; joint_edges.py gives the same ones every time
    with h5py.File(path, "r", swmr=True) as f:
        have = dict(f.attrs)
    bad = [k for k in list(want) + [k for k in ("warning", "constant_channels") if k in have and k not in want]
           if k not in have or k not in want or not np.array_equal(np.asarray(have[k]), np.asarray(want[k]))]
    bad += ["channel names"] if r["names"] != p.names else []
    bad += ["split groups"] if r["groups"] != len(set(p.group)) else []
    bad += ["statistics of the training file"] if base and r["stats"] != base["stats"] else []
    return bad


def why_again(path, p, r, base):
    if r.get("pending") and abs(os.path.getmtime(path) - r["mtime"]) > 2:
        return ["its replacement was stopped between the record and the file"]
    return outdated(path, p, r, base)


def finished(a, p, base=None):
    """The record of a finished file. A file that does not fit its record is never replaced silently."""
    r, path = record(a.out, p.file), os.path.join(a.out, p.file)
    if not os.path.exists(path):
        return None
    if r is None:
        raise SystemExit(f"{path} exists without a record: not made by this program, move it away first")
    bad = why_again(path, p, r, base)
    if bad and a.replace:
        say(f"{p.file}: not as it would be written today ({', '.join(bad)}), it will be replaced")
        return None
    if bad:
        raise SystemExit(f"{path} is not as it would be written today ({', '.join(bad)}): use --replace, or move it away")
    if os.path.getsize(path) != r["bytes"]:
        say(f"WARNING {p.file}: {os.path.getsize(path):,} bytes, {r['bytes']:,} were written (a training run adds statistics); kept")
    return r


def export_one(a, name, split):
    p = make_plan(a, name, split)
    if p is None:
        return None
    path = os.path.join(a.out, p.file)
    base = None
    if split == "test" and "train" in p.ds.start:
        t = make_plan(a, name, "train")
        base = finished(a, t)
        if base is None:
            raise RuntimeError(f"{p.file} carries the statistics of {t.file}: export the training split first")
    r = finished(a, p, base)
    if r:
        say(f"{p.file}: finished before, kept")
        return r
    e = registry().get(name) or {}
    work = os.path.join(a.out, "_work")
    os.makedirs(work, exist_ok=True)
    for n in notes_of(p):
        say(n.strip())
    ed = make_edges(p, a, work)
    tmp, t0 = path + ".partial", time.time()
    edge_bytes = 8 * int(np.sum(ed.counts))
    need = p.nodal() + edge_bytes + p.meta()
    left = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    if shutil.disk_usage(a.out).free + left < need + SPARE:
        raise RuntimeError(f"{p.file} needs {need / GB:.1f} GB, too little space on the disk")
    if left or os.path.exists(tmp):
        os.remove(tmp)                         # of a run that was stopped
    mem, todo = lay_out(p, ed, root_attrs(p, e, ed.what))
    t_lay = time.time() - t0
    shared = grid_points(p.ds.grid_shape, p.name).astype(np.float32) if p.ds.kind == "grid" else \
        np.asarray(p.ds.points(split, int(p.first[0]))) if len(np.unique(p.geom)) == 1 else None
    disk, room, written, sent, t1, tl, n_read = threading.Lock(), threading.Semaphore(3), 0, set(), time.time(), time.time(), 0
    w = Writer(tmp, mem, todo, disk, room)
    w.start()
    ok = False
    try:
        with ThreadPoolExecutor(a.workers) as pool:
            i = 0
            while i < p.n:
                block, size = [], 0
                while i < p.n and (not block or size + p.nodal(i) <= BLOCK):
                    block.append(i)
                    size += p.nodal(i)
                    i += 1
                while not room.acquire(timeout=60):      # at most three blocks in memory
                    say(f"{p.file}: waiting for the disk")
                if w.error:
                    room.release()
                    break
                rd = reads_of(p, block, shared is not None)
                with disk:
                    n_read += rd.load()
                    edge = {}
                    for s in block:
                        k = int(ed.index[s])
                        if k not in sent:
                            sent.add(k)
                            edge[s] = (k, ed.get(k))
                            size += edge[s][1].nbytes
                w.q.put([(s, edge.get(s), pool.submit(decode, p, s, rd, shared)) for s in block])
                written += size
                if time.time() - tl > 15:
                    tl = time.time()
                    v = written / (tl - t1)
                    say(f"{p.file}: {100 * written / need:5.1f} %  {written / GB:.1f} of {need / GB:.1f} GB  {v / 1e6:.0f} MB/s  {clock((need - written) / v)} left")
            w.q.put(None)
            w.join()
        if w.error:
            raise w.error
        own = w.stats.result()
        if not p.kept_missing and not all(np.isfinite(v).all() for v in own.values()):
            raise RuntimeError(f"{p.file}: statistics are not finite")
        stats = {k: np.asarray(v) for k, v in base["stats"].items()} if base else own
        sha = w.finish(stats, own)
        dt = time.time() - t1
        ok = True
    finally:
        if not ok:
            w.q.put(None)
            w.join(60)
            w.f.close()
    size = os.path.getsize(tmp)
    if w.worst > 1e-3:
        raise RuntimeError(f"{p.file}: mean |x| of an item differs by {w.worst:.1e} from the value stored in the source")
    r = {"file": p.file, "set": name, "split": split, "samples": p.n, "T": p.T, "times": p.times, "N": [int(p.N.min()), int(p.N.max())],
         "rows": p.rows, "names": p.names, "x_unit": p.x_unit, "E": [int(np.min(ed.counts)), int(np.max(ed.counts))], "edge_arrays": len(ed.counts),
         "edge_bytes": edge_bytes, "edges": ed.what, "edges_md5": hashlib.md5(open(a.edges, "rb").read()).hexdigest(),
         "bytes": size, "sha256": sha, "manifest_md5": p.md5, "keep_missing": p.keep_missing, "limit": p.limit,
         "sample_weight": weight(p.name, e), "group": p.group_is, "groups": len(set(p.group)), "type": p.ds.manifest["type"],
         "items": p.items, "left_out": p.left_out, "unused": p.unused, "constant": p.const_note, "nan_items": p.kept_missing, "single": p.single,
         "axes": list(AXES.get(name, ())), "cell": list(CELL.get(name, ())), "l1_error": w.worst, "seconds": round(dt, 1), "MB_per_s": round(size / dt / 1e6, 1), "hdf5_own_bytes": w.gap,
         "made": time.strftime("%Y-%m-%d %H:%M"), "stats": {k: v.tolist() for k, v in stats.items()}, "own_stats": {k: v.tolist() for k, v in own.items()}}
    t2 = time.time()
    bad = compare(tmp, p, r, a, 3)
    if bad:
        raise RuntimeError(f"{tmp} fails its check, not renamed: " + "; ".join(bad[:5]))
    os.makedirs(os.path.join(a.out, "_records"), exist_ok=True)
    rp = os.path.join(a.out, "_records", p.file + ".json")
    r["mtime"] = os.path.getmtime(tmp)
    if os.path.exists(path) and not a.replace:
        raise RuntimeError(f"{path} has appeared in the meantime, the new file is still {tmp}")
    # The record first, because a file without a record counts as foreign. "pending" says that the file under this name may still
    # be the old one: Windows does not replace a file that another program (a training run) has open.
    save_record(rp, dict(r, pending=True))
    os.replace(tmp, path)
    save_record(rp, r)
    ed.close()
    say(f"{p.file}: {p.n:,} samples x {p.T}, {size / GB:.2f} GB in {clock(dt)} = {size / dt / 1e6:.0f} MB/s (read {n_read / GB:.2f} GB, disk writing "
        f"{w.busy:.0f} s, layout {t_lay:.0f} s), HDF5's own bytes {w.gap / 1e6:.1f} MB, check {clock(time.time() - t2)} passed, sha256 {sha[:12]}")
    return r


def export(a):
    if a.max_items and (os.path.abspath(a.out) == os.path.abspath(OUT) or os.path.isdir(a.out) and
                        any(f.endswith(".h5") and not f.startswith("TEST") for f in os.listdir(a.out))):
        raise SystemExit("--max_items writes test files: they do not go into a folder with real ones")
    a.edge_module = edge_module(a.edges)
    os.makedirs(a.out, exist_ok=True)
    t0, bad, n = time.time(), [], 0
    for name in a.sets:
        for split in a.splits:
            try:
                r = export_one(a, name, split)
                n += r["bytes"] if r else 0
            except (Exception, SystemExit) as e:   # the other sets go on; the end lists what failed
                if isinstance(e, KeyboardInterrupt):
                    raise
                say(f"FAILED {name} {split}: {type(e).__name__}: {e}")
                bad.append(f"{name} {split}")
    say(f"{n / GB:.1f} GB in finished files, {clock(time.time() - t0)}" + (f", FAILED: {bad}" if bad else ", no failure"))
    return not bad and not a.absent


# ------------------------------------------------------------------------------------------------ checks
def compare(path, p, r, a, items, seed=0):
    """Reads the file with h5py and the source with joint_data.Source.reader. -> list of errors."""
    import joint_data
    bad, S = [], p.S
    e = registry().get(p.name) or {}
    # a set that our training does not know yet has no channel names there; only its values are read here
    joint_data.NAMES.setdefault(p.name, [None] * (len(p.ds.fields) + len(p.ds.static_fields)))
    src = joint_data.Source(p.name, a.root, p.split, e.get("type", p.ds.manifest["type"]), geometry=False)
    with h5py.File(path, "r", swmr=True) as f:  # as the loaders open it
        ids = sorted(int(k) for k in f["data"])
        A = f.attrs
        man = int(p.ds.manifest["splits"][p.split]["n_items"])
        gone = sum(json.loads(A["items_left_out"]).values())
        for ok, text in (
                (ids == list(range(p.n)) and A["num_samples"] == p.n, "sample numbers"),
                (p.n * A["num_timesteps"] + gone == man, f"{p.n} x {A['num_timesteps']} + {gone} left out is not the {man} items of the manifest"),
                (A["num_features"] == p.rows == len(f["metadata/feature_names"]) == 3 + A["builder_output_var"] + A["builder_cond_var"], "rows"),
                (f[f"metadata/splits/{p.split}"][()].tolist() == ids, "metadata/splits"),
                (all(not len(f[f"metadata/splits/{q}"]) for q in ("train", "val", "test") if q != p.split), "metadata/splits of the other parts"),
                (bool(A["complete"]) == (not p.limit), "attribute complete"),
                (all(k in A for k in ("builder_input_var", "row_layout", "id_scheme", "source", "edges", "split_group_attr", "sample_weight", "coordinates")), "root attributes")):
            if not ok:
                bad.append(text)
        for g, want in (("normalization_params", r["stats"]), ("file_statistics", r["own_stats"])):
            for q in ("min", "max", "mean", "std"):
                x = f[f"metadata/{g}/{q}"][()]
                if x.shape != (p.rows,) or x.tolist() != want[q] or not (np.isfinite(x).all() or p.keep_missing):
                    bad.append(f"statistics {g}/{q}")
        total = set()
        for i in ids:                          # only headers, they lie together at the front
            g = f[f"data/{i}"]
            nd, me, m = g["nodal_data"], g["mesh_edge"], g["metadata"].attrs
            if nd.shape != (p.rows, p.T, int(p.N[i])) or nd.dtype != np.float32 or me.dtype != np.int32 or me.shape[0] != 2 or nd.chunks or me.chunks:
                bad.append(f"sample {i}: arrays {nd.shape} {nd.dtype} {me.shape} {me.dtype}")
            if (m["num_nodes"], m["num_edges"], m["num_timesteps"], m["member"], str(m["split_group"])) != (nd.shape[2], me.shape[1], p.T, p.member[i], p.group[i]):
                bad.append(f"sample {i}: attributes")
            total.add(me.id.get_offset())
        if len(total) != r["edge_arrays"]:
            bad.append(f"{len(total)} edge arrays, {r['edge_arrays']} expected")
        pick = {0, p.n - 1} | set(np.random.default_rng(seed).integers(0, p.n, items).tolist())
        have = {}                              # edges of shared meshes, computed once
        for i in sorted(pick):
            g = f[f"data/{i}"]
            nd, m = g["nodal_data"][()], g["metadata"].attrs
            at = np.flatnonzero(src.member == m["member"])   # the items of this member, found in the source again
            if p.single:
                at = at[[p.time[k] == m["times"][0] for k in at]]
            if len(at) != p.T:
                bad.append(f"sample {i}: {len(at)} items in the source")
                continue
            for t, it in enumerate(at):
                h, j = src.ds.locate(p.split, int(it))
                if int(h["time"][j]) != m["times"][t] or (t == 0 and h["tag"][j].decode() != m["filename_id"]):
                    bad.append(f"sample {i}: time or tag of step {t}")
                read, valid, _, _ = src.reader(int(it))
                v = read(np.arange(p.N[i])).astype(np.float32)
                v[:, p.lost[it]] = np.nan
                if v.T.tobytes() != np.ascontiguousarray(nd[3:, t]).tobytes():
                    bad.append(f"sample {i} step {t}: values differ from the source")
                if p.ds.kind == "grid":
                    x = np.unravel_index(np.arange(p.N[i]), p.ds.grid_shape)
                    x = np.stack([(x[q] + 0.5) / max(p.ds.grid_shape) * w for q, w in zip(AXES.get(p.name, range(len(x))), CELL.get(p.name, (1, 1, 1)))], 1)
                else:
                    x = src.ds.points(p.split, int(it))
                x = np.concatenate([x.astype(np.float32), np.zeros((len(x), 3 - x.shape[1]), np.float32)], 1)
                if x.T.tobytes() != np.ascontiguousarray(nd[:3, t]).tobytes():
                    bad.append(f"sample {i} step {t}: coordinates differ from the source")
            k = int(p.geom[i])
            if k not in have:
                have = {k: _edge_job(p.name, x[:, :2] if p.ds.kind == "points" and p.ds.manifest["dim"] == 2 else x if p.ds.kind == "points" else
                                     grid_points(p.ds.grid_shape, p.name), tuple(p.ds.grid_shape) if p.ds.kind == "grid" else None, p.key(i) if p.ds.kind == "points" else None,
                                     a.edge_module)[0]}
            if have[k].tobytes() != g["mesh_edge"][()].tobytes():
                bad.append(f"sample {i}: edges differ")
    return bad


def check(a):
    a.edge_module = edge_module(a.edges)
    good = True
    for name in a.sets:
        for split in a.splits:
            p = make_plan(a, name, split)
            if p is None:
                continue
            path, r, t0 = os.path.join(a.out, p.file), record(a.out, p.file), time.time()
            if not os.path.exists(path) or r is None:
                say(f"{p.file}: MISSING")
                good = False
                continue
            bad = compare(path, p, r, a, a.items, seed=a.seed)
            if os.path.getsize(path) != r["bytes"]:
                bad.append(f"{os.path.getsize(path):,} bytes instead of {r['bytes']:,} (a training run on this file adds statistics)")
            more = ""
            if a.full:
                h, st = hashlib.sha256(), Stats(p.rows)
                with open(path, "rb", buffering=0) as f:
                    while b := f.read(1 << 26):
                        h.update(b)
                if h.hexdigest() != r["sha256"]:
                    bad.append("sha256 differs")
                with h5py.File(path, "r") as f:
                    for i in range(p.n):
                        x = f[f"data/{i}/nodal_data"][()]
                        for q in range(p.rows):
                            row_stats(st, q, x[q].ravel())
                s = st.result()
                if any(s[q].tolist() != r["own_stats"][q] for q in ("min", "max")) or \
                        any(not np.allclose(s[q], r["own_stats"][q], rtol=1e-9, atol=1e-12 * np.abs(s["max"]).max(), equal_nan=True) for q in ("mean", "std")):
                    bad.append("the statistics are not those of the file")
                more = ", sha256 and statistics of the whole file recomputed"
            good &= not bad
            say(f"{p.file}: {'FAILED ' + '; '.join(bad[:8]) if bad else 'ok'} ({min(p.n, a.items + 2)} samples at most against the source{more}, {time.time() - t0:.1f} s)")
    return good


# ------------------------------------------------------------------------------------------------ README
README = """# Joint training data of Ariadne in the format of AI-CAE4ALL

Made by `joint_export.py list` on {date} from the converted sets (phaedra-joint-v1) of the paper Ariadne (arXiv 2612.19893).
{n} files, {gb:.1f} GB.

`<set>.h5` is Ariadne's training split, `<set>_infer.h5` its test split; same samples, same order, physical values as float32.
As in Ariadne, the training values come from 16-bit numbers (scaled per sample and channel, rounded by at most 1/2048 of their
distance from the mean), the test values are those of the source in 32 bits. Exception: the normals of superwing_shape and
drivaernet_shape are plain 16-bit numbers in both files (error up to about 0.0005), as in Ariadne's normals cache.
There is no validation file: AI-CAE4ALL makes its own validation part from `<set>.h5` (config: `train_ratio`, `split_seed`; with
`train_ratio 0.9` the other 10 % are divided into 5 % validation and 5 % test, which needs at least 3 split groups).
A set with only an `_infer` file is a test-only set of Ariadne.

Settings of AI-CAE4ALL that these files need:
- `train_ratio` below 1, for example 0.9: the default 1.0 means no validation at all.
- `split_group_attr split_group`: samples that belong together (one wing design, one airfoil, one aircraft geometry) stay on one side.
  Without it, after a random 90 % split, 97-100 % of the validation samples of gaot_naca2412, hiliftaeroml_surf, gso and thingi10k, 83 % of
  superwing and 8 % of superwing_vol have a training sample of the same shape, and no program reports it.
- `cond_var` = `builder_cond_var`. This is 1 for awa2d_layer (the wave speed c) and 0 for all other sets. Without it AI-CAE4ALL drops c
  without a message, although the solution depends on it.
- `infer_timesteps 1` for the sets with T = 1; for the others at most T - 1 of the `_infer` file (more steps have nothing to compare with;
  for sets whose two files have another time step see below).
- `use_node_types False`: there is no node-type row. Write it out for LDGN and SAR, whose default is True: they would take the last row
  (the wave speed c of awa2d_layer) as a node type.
- LDGN and SAR: `system_attr filename_id` together with `split_group_attr split_group`. Otherwise all samples of one split group are put
  on the points of the first one: without a message for gaot_naca2412, hiliftaeroml_surf and superwing_vol, with a size error for gso
  and thingi10k.
- LDGN and SAR learn only the last time step from the mesh and the conditions: for sets with T > 1 the other states are not used.
- LDGN: the default of 6 scales stops on superwing_vol, gso and thingi10k. Use at most 5 scales for superwing_vol, 4 for gso, 3 for
  thingi10k (scales = entries of `vae_depths` + entries of `ldgn_depths` - 1). SAR with its default of 3 works.
- HI-MGN and BSMS: `hierarchy_cache_build_workers` 2 or more (1 stops with an HDF5 error in the present version of AI-CAE4ALL).
- SimulGenVAE: `num_var` = the number of channels (default 1 = only the first). It ignores `split_group_attr`. It needs one common mesh:
  use it for the grids, awa2d_csin, hea2d_lsin and olbc_*; superwing, superwing_shape and nasa_crm have the same node order with moved
  nodes; never use it on gaot_naca2412, hiliftaeroml_surf, hiliftaeroml_vol, superwing_vol, emmi_wing_vol, drivaerml_surf or drivaerml_vol,
  which it accepts without a message although their points are unrelated from sample to sample.
- `use_deformed_edge False` (MeshGraphNets and its variational form): the default True takes the first three state channels for
  displacements and adds them to x, y, z. No set with T > 1 has displacements, so the edge lengths would be wrong. (The olbc sets have
  u_x, u_y, but T = 1: the state that goes in is zero there.)
- `write_preprocessing False` (MeshGraphNets and its variational form), or train on a copy: the default True writes six arrays of statistics into `<set>.h5`.
- `augment_geometry False`: True rotates the first three state channels like a vector, which they are only in some sets.
- `positional_features` 0 or 2 for large true meshes: from 3 on, random walks over the whole mesh are computed when a sample is
  loaded (a car of drivaernet with 483,023 nodes: 0.8 s with 2 features, 2.3 s with 3, 7.4 s with 4).

Layout: `data/{{id}}/nodal_data` [rows, T, N] = x, y, z, state channels, condition channels (static); `data/{{id}}/mesh_edge` [2, E], every
undirected edge once. For grids the root attribute `coordinates` says which array axis is x, y, z.
`input_var` = `output_var` = `builder_output_var`, `cond_var` = `builder_cond_var`.
Sets with T = 1 hold only the results of a simulation, not its inputs (Mach number, angle of attack, load), as in Ariadne; the name of the
source file is in `data/{{id}}/metadata` (`filename_id`). A model that predicts the result from the mesh alone can therefore learn only what
depends on the shape. The three olbc sets have one mesh for all samples: they fit reconstruction and generative models, not prediction.
`metadata/normalization_params` holds min, max, mean, std of the training split in both files (for a set with only an `_infer` file: of
that file), `metadata/file_statistics` those of the file itself.
`sample_weight` (root attribute) is the weight of a field set inside its data type in Ariadne's mixture. The shape sets (attribute
`stream` = geometry) are a separate stream with its own loss term in Ariadne: their weights count only among themselves. Test-only sets
have no weight in Ariadne; the 1 there is a filler.

Check a copy with `sha256sum -c SHA256SUMS`. A training run with `write_preprocessing True` changes `<set>.h5`; after that the
checksum of this file is no longer valid, although the data are the same. Exporting a set again also gives another checksum with
equal data, because HDF5 notes the time of creation.
{steps}
| file | type | samples | T | times | N | E | rows | channels | weight | GB | sha256 |
|---|---|---|---|---|---|---|---|---|---|---|---|
{table}

## Edges

{edges}

## Left out, and other facts

{notes}
"""
FACTS = {
    "gaot_naca2412": "All 47,925 cases of the source come from 500 airfoils, and Ariadne's splits do not separate them: the airfoil of every "
                     "test case is also in the training split. The test measures new flow conditions, not new shapes.",
    "well_tgc64": TGC_NOTE + ".",
    "olbc_sqh_rubber": "Items whose stress is NaN at 1 to 3 of the 15,074 nodes in the source are in olbc_sqh_rubber_u.h5 and "
                       "olbc_sqh_rubber_u_infer.h5: Ariadne drops the whole stress of such an item and uses u_x and u_y only. The two sets share the weight 0.5 of the set by their numbers of training items.",
    "olbc_sqh_rubber_u": "The items of olbc_sqh_rubber whose stress is NaN at 1 to 3 nodes in the source, with u_x and u_y; their stress is left out as "
                         "in Ariadne. Not a set of its own in Ariadne.",
    **dict.fromkeys(("awa2d_csin", "hea2d_lsin"), "The states at times 0 and 1 are identical in every sample, in the published raw file too; Ariadne "
                    "uses both. For a model of the next step start with time 1."),
    "awa2d_layer": "c is the wave speed, a condition channel that does not change in time.",
    "superwing_vol": "The designs 928 and 5076 occur in both files (one test sample each), because Ariadne numbers the volume files by their sorted names and "
                     "splits by these numbers. Its own data have the same two. The points come from the 50 inner of 70 wall-normal layers (no far field). "
                     "z has the opposite sign of superwing: reverse z and velocity_z before the two sets are combined. 77 of the 100 test wings are in "
                     "superwing.h5, as in Ariadne.",
    "superwing": "Cf_z is positive toward the wing root (-z). 97 of the 1,000 test samples have a wing that is also in superwing_vol.h5, as in Ariadne.",
    "cbl3d": "The box is 5120 m x 5120 m x 2048 m; the coordinates are scaled so that the width is 1 and the height 0.4 (times 5120 = metres).",
    "riemann2d": "The source stores the array as [y, x]; x and y in the file fit the velocities u and v.",
    "gencfd_cloudshock3d": "The source stores the array as [z, y, x]; x, y, z in the file fit the momentum mx, my, mz. my and mz are 0 at the first time "
                           "and written as 0; Ariadne marks them as not valid there and neither trains nor scores them: leave them out when you "
                           "compare with Ariadne.",
    **dict.fromkeys(SHAPES, "Shapes, no simulation: x, y, z on the surface and the outward normal nx, ny, nz (Ariadne's geometry stream; Ariadne "
                            "itself trains on the signed distance to these shapes, computed from their triangles)."),
    "superwing_shape": "Shapes, no simulation: the points of superwing with their outward normal nx, ny, nz, every wing once (Ariadne's geometry "
                       "stream draws from all items of superwing; up to 7 of them in the training split and 8 in the test split have the same wing, so it "
                       "draws a wing in proportion to this number). The normals were computed by us from the surface mesh.",
    "drivaernet_shape": "Shapes, no simulation: the points of the cars of drivaernet with their outward normal nx, ny, nz (Ariadne's geometry stream). "
                        "The normals were computed by us from the polygons of the surface meshes; Ariadne reads them from its own source files.",
    "hiliftaeroml_surf": "Ariadne's shuffled source files are not public. Same cases, channels and number of points, but another random part of the nodes. "
                         "596 of the 600 cases come from the processed copy ayz2/hiliftaeroml_processed, 4 from nvidia/HiLiftAeroML. About every third "
                         "sample has 1 or 2 pairs of points at the same place joined by an edge of length 0, as in the source: do not divide by the edge "
                         "length (LDGN: edge_cond_free_stream False).",
    "hiliftaeroml_vol": "Ariadne's shuffled source files are not public. Same cases, channels and number of points, but another random part of the nodes. "
                        "Read from the processed copy ayz2/hiliftaeroml_processed (and nvidia/HiLiftAeroML for what the copy does not hold).",
    "drivaernet": "Read from the processed copy ayz2/drivaernet_processed (DrivAerNet++, CC BY-NC 4.0).",
}


for _n in ("gso", "thingi10k", "abc"):
    FACTS[_n] += " A few open shapes made of several parts may have inward normals on some parts, by the same rule as Ariadne's."


def listing(a):
    if not os.path.isdir(a.out):
        raise SystemExit(f"{a.out} does not exist")
    recs, table, sums, notes, edges, total = [], [], [], [], [], 0
    order = {n: i for i, n in enumerate(registry())}
    d = os.path.join(a.out, "_records")
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.endswith(".h5.json"):
            r = json.load(open(os.path.join(d, f), encoding="utf-8"))
            if r["limit"]:                     # a test file is not part of the data
                say(f"{r['file']}: test file, not listed")
            elif not os.path.exists(os.path.join(a.out, r["file"])):
                say(f"WARNING {r['file']}: has a record, but the file is gone; not listed")
            else:
                recs.append(r)
    for f in sorted(os.listdir(a.out)):
        if f.endswith(".h5") and not f.startswith("TEST") and f not in [r["file"] for r in recs] or f.endswith(".partial"):
            say(f"WARNING {f}: not finished or not made by this program; not listed")
    span = lambda x: f"{x[0]:,}" if x[0] == x[1] else f"{x[0]:,}..{x[1]:,}"
    for r in sorted(recs, key=lambda r: (order.get(r["set"], 99), r["split"] != "train")):
        path, t = os.path.join(a.out, r["file"]), r["times"]
        touched = os.path.getsize(path) != r["bytes"] or abs(os.path.getmtime(path) - r["mtime"]) > 2
        times = "-" if t == [-1] else f"{t[0]}..{t[-1]} step {t[1] - t[0]}" if len(t) > 2 and len(set(np.diff(t))) == 1 else ", ".join(map(str, t))
        table.append(f"| {r['file']} | {r['type']} | {r['samples']:,} | {r['T']} | {times} | {span(r['N'])} | {span(r['E'])} | {r['rows']} | "
                     f"{', '.join(r['names'][3:])} | {r['sample_weight']:g} | {r['bytes'] / GB:.2f} | {r['sha256'][:16]}{' (changed since)' if touched else ''} |")
        sums.append(f"{r['sha256']} *{r['file']}")
        total += r["bytes"]
        if touched:
            say(f"WARNING {r['file']}: changed after it was written, the checksum may not fit any more")
        if not any(x.startswith(f"- {r['set']}: ") for x in edges):
            edges.append(f"- {r['set']}: {r['edges']}")
            right = r.get("axes", []) == list(AXES.get(r["set"], ())) and r.get("cell", []) == list(CELL.get(r["set"], ()))
            if r["set"] in FACTS and right:
                notes.append(f"- {r['set']}: {FACTS[r['set']]}")
            if r["unused"]:
                notes.append(f"- {r['set']}: not exported from Ariadne: " + ", ".join(f"{v:,} {k} items" for k, v in r["unused"].items()))
        if r.get("cell", []) != list(CELL.get(r["set"], ())):       # written before the size of the box was known
            say(f"WARNING {r['file']}: the box has wrong proportions, export it again with --replace")
            notes.append(f"- {r['file']}: WRONG PROPORTIONS of the box; to be exported again")
        if r.get("axes", []) != list(AXES.get(r["set"], ())):       # written before the order of the axes was known
            say(f"WARNING {r['file']}: x, y, z do not fit the vector channels, export it again with --replace")
            notes.append(f"- {r['file']}: WRONG ORDER of x, y, z: they do not fit the vector channels; to be exported again")
        for k, v in r["left_out"].items():
            if v:
                notes.append(f"- {r['file']}: {v:,} of {r['items']:,} items left out ({'excluded from training by the registry of Ariadne' if k.startswith('reg') else 'a channel is missing (NaN in the source); no loader of AI-CAE4ALL can read NaN'})")
        for k, v in r["constant"].items():
            notes.append(f"- {r['file']}: channel {k} is constant in {v:,} items (for example 0 at the first time); written with its value")
        if r["nan_items"]:
            notes.append(f"- {r['file']}: {r['nan_items']:,} items have NaN in a missing channel")
        if r["group"] != "member":
            notes.append(f"- {r['file']}: `split_group` = {r['group']}, {r['groups']:,} groups for {r['samples']:,} samples")
    # sets whose two files have another time step
    of, steps = {(r["set"], r["split"]): r for r in recs}, []
    for name in dict.fromkeys(r["set"] for r in recs):
        d = [sorted(set(np.diff(of[name, q]["times"]).tolist())) if (name, q) in of and of[name, q]["T"] > 1 else None for q in ("train", "test")]
        if None not in d and d[0] != d[1]:
            steps.append("- " + step_text(name, *("/".join(map(str, x)) for x in d)))
    if steps:
        steps = ["", "Different time steps in the two files of a set (Ariadne reconstructs single states, there it does not matter):", *steps,
                 "Where the training file has step 1 and the `_infer` file step 2, a model for the next step can still be judged: set `infer_timesteps` to "
                 "2 x (T - 1), T of the `_infer` file, and compare every second predicted state.", ""]
    text = README.format(steps="\n".join(steps), date=time.strftime("%Y-%m-%d"), n=len(recs), gb=total / GB, table="\n".join(table), edges="\n".join(edges), notes="\n".join(notes))
    open(os.path.join(a.out, "README.md"), "w", encoding="utf-8", newline="\n").write(text)
    open(os.path.join(a.out, "SHA256SUMS"), "w", encoding="utf-8", newline="\n").write("".join(s + "\n" for s in sums))
    say(f"{len(recs)} files, {total / GB:.1f} GB: {a.out}/README.md, SHA256SUMS")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "export", "check", "list"])
    ap.add_argument("sets", nargs="*", help="names, or all")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--out")
    ap.add_argument("--splits", default="train,test")
    ap.add_argument("--workers", type=int, default=4, help="decoding threads, and processes for the edges (at most 6)")
    ap.add_argument("--max_items", type=int, default=0, help="test: only the first samples")
    ap.add_argument("--replace", action="store_true", help="export: write finished files again that are not as they would be written today")
    ap.add_argument("--keep_missing", action="store_true", help="write NaN for a missing channel instead of leaving the item out")
    ap.add_argument("--items", type=int, default=8, help="check: number of random samples")
    ap.add_argument("--seed", type=int, default=1, help="check: another random choice")
    ap.add_argument("--full", action="store_true", help="check: also the SHA-256 and the statistics of the whole file")
    ap.add_argument("--edges", default=EDGES, help="module with edges()")
    a = ap.parse_intermixed_args()
    a.workers = max(1, min(6, a.workers))
    a.out = a.out or (TEST_OUT if a.max_items else OUT)
    a.splits = [s for s in ("train", "test") if s in a.splits.split(",")]   # train first: test takes its statistics
    if not a.splits:
        raise SystemExit("--splits is train, test or both")
    idle()
    if a.cmd == "list":
        return listing(a)
    have, reg = joint_store.names(a.root), registry()
    every = [n for n in list(reg) + sorted(set(have) - set(reg)) if n not in DROPPED]
    want = every if not a.sets or a.sets == ["all"] else a.sets
    if [n for n in want if n in DROPPED]:
        raise SystemExit(f"{DROPPED} are not part of the export")
    if [n for n in want if n not in every]:
        raise SystemExit(f"unknown: {[n for n in want if n not in every]}")
    a.absent = [n for n in want if n not in have]
    a.sets = [n for n in want if n in have]
    if a.absent:
        say(f"not complete in {a.root}, skipped: {', '.join(a.absent)}")
    if a.cmd == "plan":
        plan(a)
        return True
    return export(a) if a.cmd == "export" else check(a)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
