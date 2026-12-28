"""Held-out (zero-shot) test sets of Ariadne: smallest exact download, then Ariadne's own converter.

  alc2d_sin       ACE of camlab-ethz (Hugging Face): 240 test members x 20 times + 64 calib members x 4 times
  well_mhd64      The Well, MHD_64 (Hugging Face): 10 test + 8 calib members, 10 times each, uncompressed frames
  drivaerml_surf  DrivAerML (Hugging Face): 50 test + 8 calib runs. "Points" are the CELL CENTRES of boundary_N.vtp
  drivaerml_vol   with its CellData, and of volume_N.vtu (two or three parts). Only the needed arrays are read
                  (base64 text inside the XML), and only the 262,144 rows that Ariadne's converter would draw are kept
                  (same generator, same seed, same row order), so its result is unchanged.
  cbl3d           convective boundary layer (Zenodo 21340739, Table 1 of the paper; it is in no registry file, only in
                  scripts/joint/cbl_patch_test.py): test trajectories 1,3,5,7,9 at times 12 and 24, mean and std from
                  trajectories 0,2,4,6,8 at the same times. Our own registry entry CBL_ENTRY says exactly this.

  python -I -X utf8 joint_missing_heldout.py fetch   <set> [--one] [--runs 11,12]    # resumes; --one: one test item
         DrivAerML also: --part 0/4 (every 4th run, for four processes or two computers), --conn 6 (connections)
  python -I -X utf8 joint_missing_heldout.py convert <set> [--one]                   # plan, convert, finalize, slim
  python -I -X utf8 joint_missing_heldout.py compare <set> [--one]                   # statistics against the registry

Raw files go to <RAW>/<set>/. With --one everything goes to <RAW>/<set>_proto/ (raw, joint, slim, registry).
No existing file is changed: the registry copy is <RAW>/registry_heldout_<set>.yaml, not registry_local.yaml.
"""
import argparse
import base64
import json
import os
import re
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_AFFINITY", "disabled")           # else OMP error 135 when cpu_guard.py sets the processors at start
import h5py                                                 # noqa: E402
import numpy as np                                          # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import joint_fetch as F                                      # noqa: E402
import joint_convert as C                                    # noqa: E402

HF = F.HF
F.SOURCES["alc2d_sin"] = dict(files=[HF + f"camlab-ethz/ACE/resolve/main/solution_{i}.nc" for i in range(4)],
                              var="solution", n_file=[3750] * 4, channels=dict(u=None), n=15000)
RAWNAME = {"alc2d_sin": "ALC_2D_Sin.nc", "well_mhd64": "MHD_64_3D.nc", "cbl3d": "CBL_3D.nc"}
MHD = HF + "polymathic-ai/MHD_64/resolve/main/data/"
RUNS = [f"Ma_{a}_Ms_{s}" for a in ("0.7", "2") for s in ("0.5", "0.7", "1.5", "2", "7")]        # sorted file names
MHD_VARS = {"density": "t0_fields/density", "magnetic_field": "t1_fields/magnetic_field",
            "velocity": "t1_fields/velocity"}
MHD_FIELDS = ["density"] + [f"{v}_{c}" for v in ("magnetic_field", "velocity") for c in "xyz"]
DML = HF + "neashton/drivaerml/resolve/main/"
CBL = "https://zenodo.org/api/records/21340739/files/DryConvectivePlanetaryBoundaryLayer.nc/content"
CBL_FIELDS, CBL_TIMES = ["u", "v", "w", "temperature"], [12, 24]
CBL_ENTRY = """  cbl3d:
    type: grid3d
    role: heldout
    kind: grid
    reader: grid_nc
    source: SOURCE
    fields: [u, v, w, temperature]
    dim: 3
    grid_shape: [128, 128, 128]
    n_members: 10
    n_times: 25
    split: {rule: well_split, test: [test], calib: {n: 5, seed: 0, from_codes: [train]}}
    subsample:
      test: {members: all, times: [12, 24]}
      calib: {members: all, times: [12, 24]}
    stats: {norm: standard}
    periodic: [false, false, false]
    budget_gb: {test: 0.35, calib: 0.35}
    jobs: {n_tasks: 1}

"""


def folder(name, one):
    return F.RAW / (f"{name}_proto/raw" if one else name)


def atomic(p, write):
    tmp = Path(str(p) + ".partial")
    with h5py.File(tmp, "w", libver="latest") as o:
        write(o)
    os.replace(tmp, p)


def part(p, make):
    """Resume by file: make the .npy only if it is not there yet."""
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        F.save_part(p, make())
    return np.load(p)


# ---------- alc2d_sin ----------
class Probe(F.Remote):
    """Answers the read of one element with zeros and notes its place, so that a chunk is found without reading it."""
    size, hits = 0, None

    def readinto(self, m):
        if self.hits is not None and len(m) == self.size:
            self.hits.append(self.p)
            self.p += len(m)
            m[:] = bytes(len(m))
            return len(m)
        return super().readinto(m)


def chunk_places(u, var, want, cache):
    """{member: [byte offset of the chunk of each time]} for chunks (1, 1, ...). Follows the index tree only to the asked
    chunks (about one small request per 64 chunks); the index of the whole file needs more than a thousand requests."""
    if cache.exists():
        d = {int(k): v for k, v in json.loads(cache.read_text()).items()}
        if all(m in d and len(d[m]) == len(ts) for m, ts in want):
            return d
    d, r = {}, Probe(u)
    with h5py.File(r, "r", rdcc_nbytes=0) as h:
        x = h[var]
        assert x.shape == (3750, 20, 128, 128) and x.chunks == (1, 1, 128, 128) and x.dtype == np.dtype("<f4")
        assert x.compression is None and not x.shuffle and x.scaleoffset is None and not x.fletcher32
        r.size = x.dtype.itemsize
        for m, ts in want:
            d[m] = []
            for t in ts:
                r.hits = []
                x[m, t, 0, 0]
                assert len(r.hits) == 1, r.hits
                d[m] += r.hits
        r.hits = None
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(d))
    return d


def alc_fetch(one):
    name, s, d = "alc2d_sin", F.SOURCES["alc2d_sin"], folder("alc2d_sin", one)
    mt = F.members_times(name)
    print({k: (len(m), m[0], m[-1], t) for k, (m, t) in mt.items()}, flush=True)
    if one:
        mt = {k: (m[:1], t) for k, (m, t) in mt.items()}
    todo, urls, at, nb = [(m, ts) for ms, ts in mt.values() for m in ms], {}, {}, 4 * 128 * 128
    for i in sorted({m // 3750 for m, _ in todo}):
        t0, urls[i] = time.time(), F.Url(s["files"][i])
        w = [(m % 3750, ts) for m, ts in todo if m // 3750 == i]
        at[i] = chunk_places(urls[i], s["var"], w, d / f"index/places_{i}.json")
        print(f"places of {len(w)} members in solution_{i}.nc: {time.time() - t0:.0f} s", flush=True)

    def get(a):
        m, ts = a

        def make():
            x = np.full((20, 128, 128), np.nan, np.float32)
            for t, o in zip(ts, at[m // 3750][m % 3750]):
                x[t] = np.frombuffer(urls[m // 3750].read(o, nb), "<f4").reshape(128, 128)
            return x
        return part(d / f"parts/m{m:05d}.npy", make)
    t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        arr = dict(zip([m for m, _ in todo], ex.map(get, todo)))
    print(f"{len(arr)} members in {time.time() - t0:.0f} s", flush=True)

    def write(o):
        u = o.create_dataset("u", (15000, 20, 128, 128), "f4", chunks=(1, 20, 128, 128), fillvalue=np.nan)
        for m, a in arr.items():
            u[m] = a
        o["member"] = np.arange(15000)
    atomic(d / RAWNAME[name], write)


# ---------- well_mhd64 ----------
def mhd_table():
    """member id -> (file, row): the ten train files (77 trajectories), then valid (10), then test (10)."""
    t = []
    for sp in ("train", "valid", "test"):
        for r in RUNS:
            t += [(f"{sp}/MHD_{r}.hdf5", j) for j in range(1 if sp != "train" else (5 if r == "Ma_0.7_Ms_0.5" else 8))]
    assert len(t) == 97
    return t


def mhd_fetch(one):
    name, d = "well_mhd64", folder("well_mhd64", one)
    from ariadne.joint.run import ConverterBase
    cb = ConverterBase(F.registry()[name], None, source_path="-")
    code = np.repeat([0, 1, 2], [77, 10, 10])
    mem = cb.split_members(ids=np.arange(97), codes=np.array(["train", "valid", "test"])[code])
    mt = {s: ([int(x) for x in m], [int(t) for t in cb.times(s, 100)]) for s, m in mem.items()}
    print(mt, flush=True)
    if one:
        mt = {k: (m[-1:], t) for k, (m, t) in mt.items()}
    table, urls, info, nb = mhd_table(), {}, {}, 4 * 64 ** 3
    for f in {table[m][0] for ms, _ in mt.values() for m in ms}:
        urls[f] = F.Url(MHD + f)
        p = d / "index" / (f.replace("/", "_") + ".json")
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(F.Remote(urls[f]), "r") as h:
                for v in MHD_VARS.values():
                    x = h[v]
                    assert x.chunks is None and x.dtype == np.float32 and x.shape[1:5] == (100, 64, 64, 64), v
                p.write_text(json.dumps({"off": {k: h[v].id.get_offset() for k, v in MHD_VARS.items()},
                                         "n": h["t0_fields/density"].shape[0],
                                         "time": h["dimensions/time"][()].reshape(-1).tolist()}))
        info[f] = json.loads(p.read_text())

    def get(a):
        m, ts = a
        f, r = table[m]
        assert r < info[f]["n"]

        def make():
            x = np.empty((7, len(ts), 64, 64, 64), np.float32)
            for j, t in enumerate(ts):
                k = r * 100 + t
                x[0, j] = np.frombuffer(urls[f].read(info[f]["off"]["density"] + k * nb, nb), "<f4").reshape(64, 64, 64)
                for i, v in ((1, "magnetic_field"), (4, "velocity")):
                    b = urls[f].read(info[f]["off"][v] + 3 * k * nb, 3 * nb)
                    x[i:i + 3, j] = np.moveaxis(np.frombuffer(b, "<f4").reshape(64, 64, 64, 3), -1, 0)
            return x
        return part(d / f"parts/m{m:02d}.npy", make)
    t0 = time.time()
    todo = [(m, ts) for ms, ts in mt.values() for m in ms]
    with ThreadPoolExecutor(4) as ex:
        arr = list(ex.map(get, todo))
    print(f"{len(arr)} members, {sum(a.nbytes for a in arr) / 1e6:.0f} MB in {time.time() - t0:.0f} s", flush=True)

    def write(o):
        ds = [o.create_dataset(f, (97, 100, 64, 64, 64), "f4", chunks=(1, 1, 64, 64, 64), fillvalue=np.nan)
              for f in MHD_FIELDS]
        for (m, ts), a in zip(todo, arr):
            for i, x in enumerate(ds):
                for j, t in enumerate(ts):
                    x[m, t] = a[i, j]
        o["member"] = np.arange(97)
        o["time"] = np.asarray(next(iter(info.values()))["time"])
        o["split"] = code.astype(np.int8)
        o["split"].attrs["convention"] = "0=train, 1=valid, 2=test"
    atomic(d / RAWNAME[name], write)


# ---------- cbl3d ----------
def cbl_fetch(one):
    """20 snapshots x 4 fields x 8.4 MB. The other times stay NaN in the small file; no converter reads them."""
    d, u = folder("cbl3d", one), F.Url(CBL)
    ix = {}
    for f in CBL_FIELDS:
        t0, ix[f] = time.time(), F.var_index(u, f, d / f"index/{f}")
        print(f"index of {f}: {ix[f]['shape']} {ix[f]['dtype']} chunks {ix[f]['chunks']}, {time.time() - t0:.0f} s", flush=True)
        assert ix[f]["shape"] == [10, 25, 128, 128, 128] and ix[f]["dtype"] == "<f4" and not ix[f]["chunks"], ix[f]
    todo, nb = [(m, t, f) for m in ([0, 1] if one else range(10)) for t in CBL_TIMES for f in CBL_FIELDS], 4 * 128 ** 3

    def get(a):
        m, t, f = a

        def make():                                          # Zenodo is slow (0.2-0.3 MB/s a connection): 1 MB at a time
            t0, o = time.time(), ix[f]["off"] + (m * 25 + t) * nb
            b = b"".join(u.read(o + i, min(1 << 20, nb - i)) for i in range(0, nb, 1 << 20))
            x = np.frombuffer(b, "<f4").reshape(128, 128, 128)
            print(f"  member {m} time {t} {f}: {time.time() - t0:.0f} s, {x.min():.3f} .. {x.max():.3f}", flush=True)
            return x
        return part(d / f"parts/m{m}_t{t}_{f}.npy", make)
    t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        arr = list(ex.map(get, todo))
    print(f"{sum(a.nbytes for a in arr) / 1e6:.0f} MB in {time.time() - t0:.0f} s", flush=True)

    def write(o):
        for f in CBL_FIELDS:
            o.create_dataset(f, (10, 25, 128, 128, 128), "f4", chunks=(1, 1, 128, 128, 128), fillvalue=np.nan)
        for (m, t, f), x in zip(todo, arr):
            o[f][m, t] = x
        o["member"] = np.arange(10)
        o["split"] = np.array([0, 2] * 5, np.int8)           # even = calib (statistics), odd = test
        o["split"].attrs["convention"] = "0=train, 1=valid, 2=test"
    atomic(d / RAWNAME["cbl3d"], write)


# ---------- DrivAerML ----------
class Parts:
    """Several files of a server read as one."""

    def __init__(self, urls):
        self.u, self.o = [F.Url(x) for x in urls], [0]
        for x in self.u:
            x.resolve()
            self.o.append(self.o[-1] + x.size)
        self.size, self.nb, self.lock = self.o[-1], 0, threading.Lock()

    def read(self, a, n):
        n, out = min(n, self.size - a), []
        for i, x in enumerate(self.u):
            lo, hi = max(a, self.o[i]), min(a + n, self.o[i + 1])
            if lo < hi:
                out.append(x.read(lo - self.o[i], hi - lo))
        with self.lock:
            self.nb += n
        return b"".join(out)


def vtk_table(p, need):
    """Positions of the inline base64 arrays of a VTK XML file: {section/name: (start, number of bytes)}. The byte
    count in the header of the vtp connectivity is four times too large, so the end tag is checked for each count."""
    out, pos, sec, counts = {}, 0, "", None
    while need - set(out) and pos < p.size:
        b = p.read(pos, min(1 << 14, p.size - pos))
        k = b.find(b"<DataArray")
        if k < 0:
            break
        for m in re.findall(rb"<Piece[^>]*>", b[:k]):
            counts = {x.decode(): int(y) for x, y in re.findall(rb"(NumberOf\w+)=.(\d+)", m)}
        for m in re.findall(rb"<(FieldData|Points|Verts|Lines|Strips|Polys|Cells|CellData|PointData)[ >]", b[:k]):
            sec = m.decode()
        e = b.index(b">", k)
        name = re.search(rb"Name=.([^'\"]+)", b[k:e]).group(1).decode()
        q = e + 1
        while b[q:q + 1].isspace():
            q += 1
        n = int.from_bytes(base64.b64decode(b[q:q + 12])[:8], "little")
        for div in (1, 4, 2, 8):
            ch = 4 * ((8 + n // div + 2) // 3)
            end = pos + q + ch
            if n % div == 0 and end + 40 <= p.size and p.read(end, 40).strip().startswith(b"</DataArray"):
                break
        else:
            raise ValueError(f"end of array {name} not found")
        out[f"{sec}/{name}"] = (pos + q, n // div)
        pos += q + ch
    if need - set(out):
        raise ValueError(f"arrays not found: {need - set(out)}")
    return out, counts


CONN = 4                                                     # connections (blocks read at the same time)


def stream(p, entry, dtype, width=1, block=12 << 20):
    """Yield (first row, rows) of one array: ranged reads of whole base64 groups, CONN blocks at the same time."""
    start, n = entry
    ch, row = 4 * ((8 + n + 2) // 3), np.dtype(dtype).itemsize * width
    rest, r0, ahead, todo = b"", 0, deque(), iter(range(0, ch, block))
    with ThreadPoolExecutor(CONN) as ex:
        def submit(k):
            for a in islice(todo, k):
                ahead.append((a, ex.submit(p.read, start + a, min(block, ch - a))))
        submit(CONN)
        while ahead:
            a, b = ahead.popleft()
            b = b.result()
            submit(1)
            b = rest + base64.b64decode(b)[8 if a == 0 else 0:]
            k = len(b) // row
            rest = b[k * row:]
            x = np.frombuffer(b, dtype, k * width)
            yield r0, x.reshape(-1, width) if width > 1 else x
            r0 += k
    assert not rest and r0 * row == n, (r0, n)


def drawn(run, n_rows, n=262144, seed=0):
    """Rows that Ariadne's converter draws from a file of n_rows finite rows (h5_schema.read_item_sub, mode random)."""
    from ariadne.joint.converters.h5_schema import subsample_seed
    g = np.random.default_rng(subsample_seed(seed, f"drivaerml_run_{run}"))
    return np.sort(g.choice(np.arange(n_rows), size=n, replace=False))


def picked(p, entry, dtype, rows, width=1, log=None):
    """The given sorted rows of an array, and the number of non-finite rows of the whole array."""
    out, bad = np.empty((len(rows), width) if width > 1 else len(rows), dtype), 0
    for r0, x in stream(p, entry, dtype, width):
        a, b = np.searchsorted(rows, [r0, r0 + len(x)])
        out[a:b] = x[rows[a:b] - r0]
        if np.dtype(dtype).kind == "f" and not np.isfinite(x.sum(dtype=np.float64)):
            bad += int((~np.isfinite(x.reshape(len(x), -1)).all(1)).sum())
    if log:
        print(f"    {log}: {p.nb / 1e9:.2f} GB read", flush=True)
    return out, bad


def vol_files(run):
    """The parts of volume_<run>.vtu from the public file list: most runs have two, some (133, 158, 203, 226, 249) three."""
    for k in range(8):
        try:
            r = F.requests.get(HF.replace("/datasets/", "/api/datasets/") + f"neashton/drivaerml/tree/main/run_{run}", timeout=60)
            r.raise_for_status()
            f = sorted(x["path"] for x in r.json() if re.fullmatch(rf"run_{run}/volume_{run}\.vtu\.\d\d\.part", x["path"]))
            break
        except F.requests.RequestException:
            time.sleep(2 ** k)
    else:
        raise SystemExit(f"run {run}: no file list")
    assert len(f) >= 2 and [int(x[-7:-5]) for x in f] == list(range(len(f))), f
    return f


def vtk_centre(v, first):
    """vtkCellCenters (what pyvista's cell_centers() returns) of polygons with the vertices v[first[i]:first[i + 1]]. For
    triangles and quads this is the mean of the vertices; for the 3 % with 5-7 vertices it differs by about 0.1 mm."""
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    from vtkmodules.vtkFiltersCore import vtkCellCenters
    p, c, g, f = vtkPoints(), vtkCellArray(), vtkPolyData(), vtkCellCenters()
    p.SetData(numpy_to_vtk(v, deep=1))
    c.SetData(numpy_to_vtkIdTypeArray(first.astype(np.int64), deep=1), numpy_to_vtkIdTypeArray(np.arange(len(v)), deep=1))
    g.SetPoints(p)
    g.SetPolys(c)
    f.SetInputData(g)
    f.Update()
    return np.array(vtk_to_numpy(f.GetOutput().GetPoints().GetData()))


def dml_one(run, kind, dst):
    """One run: draw the rows, read the vertex numbers of the drawn cells, then their coordinates and values."""
    t0, surf = time.time(), kind == "surf"
    if surf:
        p, cells = Parts([DML + f"run_{run}/boundary_{run}.vtp"]), "Polys"
        vals = {"pressure": ("CellData/pMeanTrim", 1), "wall_shear_stress": ("CellData/wallShearStressMeanTrim", 3)}
    else:
        p, cells = Parts([DML + x for x in vol_files(run)]), "Cells"
        vals = {"pressure": ("CellData/pMeanTrim", 1), "velocity": ("CellData/UMeanTrim", 3)}
    need = {"Points/Points", f"{cells}/connectivity", f"{cells}/offsets"} | {a for a, _ in vals.values()}
    tab, cnt = vtk_table(p, need)
    nc, nv = tab[f"{cells}/offsets"][1] // 4, tab["Points/Points"][1] // 12
    assert nc == cnt["NumberOfPolys" if surf else "NumberOfCells"] and nv == cnt["NumberOfPoints"], (nc, nv, cnt)
    for a, w in vals.values():
        assert tab[a][1] == 4 * w * nc, a
    rows, say = drawn(run, nc), not surf
    want = np.union1d(rows, rows[rows > 0] - 1)               # offsets = end of each cell in the vertex list
    o, _ = picked(p, tab[f"{cells}/offsets"], "<i4", want, log=say and "offsets")
    # the vertex list of a volume has more than 2^31 bytes but fewer than 2^31 entries: int32 offsets are enough
    end = o[np.searchsorted(want, rows)].astype(np.int64)
    beg = np.where(rows > 0, o[np.searchsorted(want, np.maximum(rows - 1, 0))], 0).astype(np.int64)
    k = end - beg
    assert (k >= 3).all() and end[-1] <= tab[f"{cells}/connectivity"][1] // 4
    first = np.concatenate([[0], np.cumsum(k)])
    idx = np.arange(first[-1]) - np.repeat(first[:-1], k) + np.repeat(beg, k)
    con, _ = picked(p, tab[f"{cells}/connectivity"], "<i4", idx, log=say and "connectivity")
    assert con.min() >= 0 and con.max() < nv
    uv, inv = np.unique(con, return_inverse=True)
    xyz, bad = picked(p, tab["Points/Points"], "<f4", uv, 3, log=say and "points")
    v = xyz[inv.reshape(-1)].astype(np.float64)
    mean = np.add.reduceat(v, first[:-1]) / k[:, None]        # volume: 96 % hexahedra, for which VTK gives the mean
    if surf:
        x = vtk_centre(v.astype(np.float32), first)
        assert np.abs(x - mean).max() < 0.01, "VTK centre"
        mean = x
    box = 0.5 * (np.minimum.reduceat(v, first[:-1]) + np.maximum.reduceat(v, first[:-1]))
    side = "surface" if surf else "volume"
    cols = {f"geometry/{side}_points_{c}": mean[:, j].astype(np.float32) for j, c in enumerate("xyz")}
    for name, (a, w) in vals.items():
        x, b = picked(p, tab[a], "<f4", rows, w, log=say and name)
        bad += b
        if w == 1:
            cols[f"{side}/{name}"] = x
        else:
            for j, c in enumerate("xyz"):
                cols[f"{side}/{name}_{c}"] = x[:, j]
    if bad:                                                  # then the pool of the draw would be smaller
        raise ValueError(f"run {run}: {bad} non-finite rows, the draw is not the one of the converter")

    def write(h):
        for q, x in cols.items():
            h[q] = np.ascontiguousarray(x)
        h["extra/cell_row"], h["extra/n_vertices"] = rows, k.astype(np.int16)
        h["extra/box_centre"] = box.astype(np.float32)
        h["extra/vertices"], h["extra/vertex_ptr"] = v.astype(np.float32), first
        for q, x in dict(n_cells=nc, n_vertices=nv, run=run, bytes_read=p.nb,
                         centre="vtkCellCenters" if surf else "mean of the cell vertices").items():
            h.attrs[q] = x
    atomic(dst, write)
    t = time.time() - t0
    print(f"  run {run} {kind}: {nc:,} cells, read {p.nb / 1e9:.2f} of {p.size / 1e9:.1f} GB in {t:.0f} s "
          f"({p.nb / t / 1e6:.1f} MB/s)", flush=True)


def dml_runs():
    """(test runs, calib runs, all 484 runs) as _units_drivaerml selects them when every run has a file."""
    man = json.loads((F.REPO / "ariadne/joint/index/drivaerml/manifest.json").read_text())["manifest"]
    s = {k: sorted(int(x.split("_")[1]) for x in man[f"full_{k}"]) for k in ("train", "val", "test")}
    cal = np.sort(np.random.default_rng(0).choice(np.array(s["train"]), size=8, replace=False))
    return s["test"], cal.tolist(), sorted(sum(s.values(), []))


def dml_fetch(name, one, runs, share=(0, 1)):
    d, kind = folder(name, one), name.split("_")[1]
    d.mkdir(parents=True, exist_ok=True)
    test, cal, every = dml_runs()
    todo = (runs or (test[:1] if one else cal + test))[share[0]::share[1]]
    print(f"[{name}] {len(every)} runs listed, test {len(test)}, calib {cal}, now {todo}", flush=True)
    for r in every:                                          # empty files: the calib draw needs the whole listing
        (d / f"drivaerml_run_{r}.h5").touch()
    for i, r in enumerate(todo):
        p = d / f"drivaerml_run_{r}.h5"
        if not p.stat().st_size:
            dml_one(r, kind, p)
            print(f"[{name}] {i + 1}/{len(todo)}", flush=True)


# ---------- convert ----------
def convert(name, one):
    d = folder(name, one)
    C.LOCAL = {} if name == "cbl3d" else {name: d / RAWNAME[name] if name in RAWNAME else d}
    C.REG = F.RAW / f"registry_heldout_{name}.yaml"
    if one:
        C.REG, C.ROOT, C.SLIM = d.parent / "registry.yaml", d.parent / "joint", d.parent / "slim"
    C.write_registry()
    if name == "cbl3d":                                      # one more entry, the official ones stay as they are
        t = C.REG.read_text(encoding="utf8")
        assert t.count("\n  well_mhd64:\n") == 1
        new = CBL_ENTRY.replace("SOURCE", (d / RAWNAME[name]).as_posix())
        C.REG.write_text(t.replace("\n  well_mhd64:\n", "\n" + new + "  well_mhd64:\n"), encoding="utf8")
    os.environ["JOINT_REGISTRY"], os.environ["JOINT_ROOT"] = str(C.REG), str(C.ROOT)
    os.environ.pop("TMPDIR", None)
    import ariadne.joint.run as R
    from ariadne.joint.registry import load_registry
    C.no_patch_cache()
    R.main(["plan", "--dataset", name])
    if one:                                                  # only the units whose raw data are here
        cls = R.get_converter(load_registry(str(C.REG))[name])
        full, width = cls.units, {"alc2d_sin": 5, "well_mhd64": 2}.get(name)
        here = (lambda m: (d / f"parts/m{m:0{width}d}.npy").exists()) if width else \
               (lambda m: (d / f"parts/m{m}_t12_u.npy").exists()) if name == "cbl3d" else \
               (lambda m: (d / f"drivaerml_run_{m}.h5").stat().st_size > 0)
        cls.units = lambda self: [u for u in full(self) if here(int(u["member"]))]
    if R.main(["convert", "--dataset", name, "--task", "0", "--n-tasks", "1"]):
        raise SystemExit("convert failed")
    if R.main(["finalize", "--dataset", name] + (["--allow-missing"] if one else [])):
        raise SystemExit("finalize failed")
    C.check([name])
    C.slim(name)
    compare(name)


REMARKS = {                                                  # numbers in the comments of the official registry.yaml
    "well_mhd64": "density: std 0.76, clipped 0.69, IQR 0.37",
    "drivaerml_surf": "IQR/clipped: pressure 0.58, wss_x 0.71, wss_y 0.20, wss_z 0.30; largest |z| <= 25.8",
    "drivaerml_vol": "IQR/clipped: pressure 0.62, velocity_x 1.33, velocity_y 0.43, velocity_z 0.42; largest |z| <= 14.7",
    "alc2d_sin": "u over all times (constants of GAOT for the same public set): mean 0.0025, std 0.6535"}


def compare(name):
    """Held-out sets have no released value transform, so the calib statistics are compared with these remarks."""
    m = json.loads((C.SLIM / name / "manifest.json").read_text())
    if m["splits"].get("calib", {}).get("n_items"):
        for f, x in m["stats"].items():
            c, k = m["norm"][f]
            print(f"  {f:18s} std {x['std']:.4g}  clipped {x['clipped']['std']:.4g}  IQR {x['iqr_std']:.4g}  IQR/clipped "
                  f"{x['iqr_std'] / x['clipped']['std']:.3f}  min {x['min']:.4g}  max {x['max']:.4g}  "
                  f"largest |z| {max(abs(x['min'] - c), abs(x['max'] - c)) / k:.2f}")
    print("  registry:", REMARKS.get(name, "-"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "convert", "compare"])
    ap.add_argument("name", choices=["alc2d_sin", "well_mhd64", "cbl3d", "drivaerml_surf", "drivaerml_vol"])
    ap.add_argument("--one", action="store_true")
    ap.add_argument("--runs", type=lambda s: [int(x) for x in s.split(",")])
    ap.add_argument("--part", type=lambda s: tuple(int(x) for x in s.split("/")), default=(0, 1))
    ap.add_argument("--conn", type=int, default=CONN)
    a = ap.parse_args()
    CONN = a.conn
    if a.cmd == "compare":
        C.SLIM = folder(a.name, True).parent / "slim" if a.one else C.SLIM
        compare(a.name)
    elif a.cmd == "convert":
        convert(a.name, a.one)
    elif a.name.startswith("drivaerml"):
        dml_fetch(a.name, a.one, a.runs, a.part)
    else:
        {"alc2d_sin": alc_fetch, "well_mhd64": mhd_fetch, "cbl3d": cbl_fetch}[a.name](a.one)
