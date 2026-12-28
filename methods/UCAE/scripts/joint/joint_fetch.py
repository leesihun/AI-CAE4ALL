"""Download exactly the members of Ariadne's training/validation/test sets from their public sources.

Ariadne's converters (dataset/foundation_model/_ariadne_repo, ariadne.joint.run) read whole raw files, but the registry only uses a
subset of the members. This script reads the needed members with HTTP byte ranges, stores each one as a .npy part
(resumable), and `pack` writes a raw file in the layout that the official converter expects: every variable has its
full (member, time, ...) shape, members that were not downloaded are unallocated chunks with fill value NaN, so the
converter would report them as non-finite if it ever touched one.

  python -I -X utf8 joint_fetch.py fetch riemann2d --splits val,test [--order both]
  python -I -X utf8 joint_fetch.py pack  riemann2d          # parts -> raw file for the converter
  python -I -X utf8 joint_fetch.py whole awa2d_csin         # small files: complete download with md5 check
  python -I -X utf8 joint_fetch.py status
(-X utf8: the registry is UTF-8 and the Windows default here is cp949.)
"""
import argparse
import hashlib
import io
import json
import os
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import requests

HERE = Path(__file__).resolve().parent
# on the server: ARIADNE_REPO = the official repository, JOINT_DEPS = folder with yaml etc. (-I ignores PYTHONPATH)
REPO = Path(os.environ["ARIADNE_REPO"] if "ARIADNE_REPO" in os.environ else HERE.parents[3] / "dataset/foundation_model/_ariadne_repo")
sys.path[:0] = [str(REPO)] + [os.environ[k] for k in ["JOINT_DEPS"] if k in os.environ]
RAW = Path(os.environ.get("JOINT_RAW", "G:/CAE_datasets/ariadne_raw"))
HF = "https://huggingface.co/datasets/"
GCS = "https://storage.googleapis.com/gencfd/"

# file order of the original member axis: "lexi" = the order of the authors' assemble_data.py (sorted file names),
# "num" = data_0, data_1, ..., data_13
SOURCES = {
    "riemann2d": dict(files=[HF + f"camlab-ethz/CE-CRP/resolve/main/data_{i}.nc" for i in range(14)],
                      var="data", n_file=[715] * 13 + [705], channels=dict(rho=0, u=1, v=2, p=3), n=10000),
    "ieu2d_gauss": dict(files=[HF + f"camlab-ethz/NS-Gauss/resolve/main/velocity_{i}.nc" for i in range(17)],
                        var="velocity", n_file=[1177] * 16 + [1168], channels=dict(u=0, v=1), n=20000),
    "awa2d_layer": dict(files=[HF + f"camlab-ethz/Wave-Layer/resolve/main/solution_{i}.nc" for i in range(3)],
                        var="solution", n_file=[3504] * 3, channels=dict(u=None), n=10512,
                        static=dict(c=(HF + "camlab-ethz/Wave-Layer/resolve/main/c_0.nc", "c"))),
    "pdebench_cns2d": dict(url="https://darus.uni-stuttgart.de/api/access/datafile/164690", n=10000,
                           vars=["density", "pressure", "Vx", "Vy"],
                           copy=["t-coordinate", "x-coordinate", "y-coordinate"]),
    "shear3d": dict(url=GCS + "csf/dst_r0_N128_down.nc", vars=["u", "v", "w"], n=10000, copy=["member", "time"]),
    "gencfd_tg3d": dict(url=GCS + "tg/tg.nc", vars=["u", "v", "w"], n=8776, copy=["member", "time"]),
    "gencfd_cloudshock3d": dict(url=GCS + "cloudshock/3dcloudshock_nocorrupt.nc",
                                vars=["rho", "mx", "my", "mz", "E"], n=9977, copy=["member", "time"]),
    "gaot_naca2412": dict(url=HF + "shiwen0710/Datasets_for_GAOT/resolve/main/time_indep/NACA2412.nc",
                          vars=["x", "u"], n=47925, copy=[], plain=True),
}
WHOLE = {   # small files that are simply downloaded completely: url, bytes, md5
    "awa2d_csin": ("https://zenodo.org/api/records/15397980/files/Wave-C-Sines.nc/content", 2070439496,
                   "a1f3cb629326b1cf02ee21d93a15f43a"),
    "hea2d_lsin": ("https://zenodo.org/api/records/15397980/files/Heat-L-Sines.nc/content", 1770036424,
                   "c8d4df85d4b6365bab6509064dff8453"),
}


class Url:
    """A public URL with byte-range reads; follows the redirect once and again when the signed address expires."""
    _tl = threading.local()

    def __init__(self, url):
        self.url, self.real, self.t, self.lock = url, None, 0.0, threading.Lock()

    def _sess(self):
        if not hasattr(self._tl, "s"):
            self._tl.s = requests.Session()
        return self._tl.s

    def resolve(self, force=False):
        with self.lock:
            age = time.time() - self.t
            if self.real is None or age > 1800 or (force and age > 5):
                r = self._sess().get(self.url, headers={"Range": "bytes=0-0"}, timeout=60)
                r.raise_for_status()
                self.real, self.t = r.url, time.time()
                self.size = int(r.headers["Content-Range"].split("/")[1])
            return self.real

    def read(self, a, n):
        err = None
        for k in range(12):
            try:
                r = self._sess().get(self.resolve(force=err in (401, 403, 404)),
                                     headers={"Range": f"bytes={a}-{a + n - 1}"}, timeout=(30, 120))
                if r.status_code == 206 and len(r.content) == n and \
                        r.headers.get("Content-Range", "").startswith(f"bytes {a}-{a + n - 1}/"):
                    return r.content
                err = r.status_code
            except (requests.RequestException, OSError) as e:
                err = repr(e)[:200]
            time.sleep(min(60, 2 ** k))
        raise IOError(f"{self.url} [{a}, +{n}): {err}")


class Remote(io.RawIOBase):
    """Seekable read-only view for h5py (headers and chunk indices only)."""

    def __init__(self, u, block=1 << 15):
        u.resolve()
        self.u, self.n, self.p, self.b, self.c = u, u.size, 0, block, {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.p

    def seek(self, o, w=0):
        self.p = o if w == 0 else (self.p + o if w == 1 else self.n + o)
        return self.p

    def readinto(self, m):
        n = min(len(m), self.n - self.p)
        if n <= 0:
            return 0
        out, p = bytearray(), self.p
        while len(out) < n:
            i = p // self.b
            if i not in self.c:
                a = i * self.b
                self.c[i] = self.u.read(a, min(self.b, self.n - a))
            q = self.c[i][p - i * self.b:][:n - len(out)]
            out += q
            p += len(q)
        m[:n] = bytes(out)
        self.p = p
        return n


def var_index(u, var, cache):
    """Byte layout of one variable: dict(shape, dtype, chunks, off); off = int (contiguous) or the int64 array of
    chunk offsets on the chunk grid."""
    meta, npy = Path(f"{cache}.json"), Path(f"{cache}.npy")
    if meta.exists():
        d = json.loads(meta.read_text())
        if d["chunks"]:
            d["off"] = np.load(npy)
        return d
    meta.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(Remote(u), "r") as h:
        ds = h[var]
        assert ds.compression is None and ds.scaleoffset is None and not ds.shuffle and not ds.fletcher32
        d = dict(shape=list(ds.shape), dtype=ds.dtype.str, chunks=list(ds.chunks) if ds.chunks else None)
        if ds.chunks is None:
            d["off"] = int(ds.id.get_offset())
        else:
            off = np.full([-(-s // c) for s, c in zip(ds.shape, ds.chunks)], -1, np.int64)
            nb, ch = int(np.prod(ds.chunks)) * ds.dtype.itemsize, ds.chunks

            def cb(info):
                assert info.size == nb and info.filter_mask == 0
                off[tuple(o // c for o, c in zip(info.chunk_offset, ch))] = info.byte_offset
            ds.id.chunk_iter(cb)
            assert (off >= 0).all(), "unallocated chunks"
            np.save(npy, off)
            d["off"] = off
    meta.write_text(json.dumps({k: v for k, v in d.items() if not (k == "off" and d["chunks"])}))
    return d


def read_member(u, ix, m, times):
    """(T, ...) array of member m, NaN at times that were not asked for."""
    shape, dt = ix["shape"], np.dtype(ix["dtype"])
    T, rest = shape[1], tuple(shape[2:])
    cnt = int(np.prod(rest))
    nb = cnt * dt.itemsize
    if ix["chunks"]:
        c = ix["chunks"]
        assert c[0] == 1 and c[1] == 1 and tuple(c[2:]) == rest, c
        offs = [int(ix["off"].reshape(shape[0], T)[m, t]) for t in times]
    else:
        offs = [ix["off"] + (m * T + t) * nb for t in times]
    out = np.full((T, *rest), np.nan, np.float64 if dt.itemsize == 8 else np.float32)
    k = 0
    while k < len(times):                                   # one request per run of (nearly) adjacent frames
        e = k
        while e + 1 < len(times) and 0 <= offs[e + 1] - offs[e] - nb <= 1 << 18 \
                and offs[e + 1] + nb - offs[k] < 1 << 25:
            e += 1
        buf = u.read(offs[k], offs[e] + nb - offs[k])
        for j in range(k, e + 1):
            out[times[j]] = np.frombuffer(buf, dt, cnt, offs[j] - offs[k]).reshape(rest)
        k = e + 1
    return out


def registry():
    from ariadne.joint.registry import load_registry
    return load_registry(str(REPO / "ariadne" / "joint" / "registry.yaml"))


def members_times(name):
    """{split: (member ids, time indices)} exactly as the official converter selects them."""
    from ariadne.joint.run import ConverterBase
    e = registry()[name]
    cb = ConverterBase(e, None, source_path="-")
    mem = cb.split_members(ids=np.arange(SOURCES[name]["n"]))
    return {s: ([int(x) for x in m], [int(t) for t in cb.times(s, int(e["n_times"]))] if "n_times" in e else [0])
            for s, m in mem.items()}


_ORD = {}


def file_of(name, order):
    """member id -> (file index, position in the file) for sources that are split over several files."""
    if (name, order) not in _ORD:
        s = SOURCES[name]
        idx = list(range(len(s["files"])))
        if order == "lexi":
            idx.sort(key=str)
        _ORD[name, order] = [(i, j) for i in idx for j in range(s["n_file"][i])]
        assert len(_ORD[name, order]) == s["n"]
    return _ORD[name, order]


def part_path(name, key):
    return RAW / name / "parts" / f"{key}.npy"


def part_key(name, m, order):
    if "files" in SOURCES[name]:
        return "f%02d_%05d" % file_of(name, order)[m]
    return f"m{m:05d}"


def save_part(p, a):
    tmp = p.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.save(f, a)
    os.replace(tmp, p)


def complete(name, key, ts):
    """The part holds all wanted times. A member can be fetched under two file orders with different times: a part of a
    validation member (every 2nd time) must not pass as that of a training member (all times)."""
    p = part_path(name, key)
    if not p.exists():
        return False
    if SOURCES[name].get("plain"):
        return True
    a = np.load(p, mmap_mode="r")                           # (F, T, *g): times that were not asked for are NaN
    return bool(np.isfinite(a[(slice(None), ts) + (0,) * (a.ndim - 2)]).all())


def fetch(name, split, order, workers, limit=0):
    s = SOURCES[name]
    mem, ts = members_times(name)[split]
    tasks = {}                                              # part key -> member id
    for m in mem[:limit or None]:
        for o in (["num", "lexi"] if order == "both" else [order]):
            tasks[part_key(name, m, o)] = (m, o)
    todo = {k: v for k, v in tasks.items() if not complete(name, k, ts)}
    print(f"[{name}] {split} {order}: {len(tasks)} members, {len(todo)} to download", flush=True)
    if not todo:
        return
    part_path(name, "x").parent.mkdir(parents=True, exist_ok=True)
    idxdir = RAW / name / "index"
    if "files" in s:
        urls, ix, st = {}, {}, {}
        for i in sorted({file_of(name, o)[m][0] for m, o in todo.values()}):      # h5py has a global lock
            urls[i] = Url(s["files"][i])
            ix[i] = var_index(urls[i], s["var"], idxdir / f"{s['var']}_{i:02d}")
            assert ix[i]["shape"][0] == s["n_file"][i], (i, ix[i]["shape"])
        for f, (x, v) in s.get("static", {}).items():
            u0 = Url(x)
            st[f] = (u0, var_index(u0, v, idxdir / v))
        chans = list(s["channels"].values())
    else:
        u, ix = Url(s["url"]), {}
        for v in s["vars"]:
            t0 = time.time()
            ix[v] = var_index(u, v, idxdir / v)
            print(f"[{name}] index of {v}: {ix[v]['shape']} in {time.time() - t0:.0f}s", flush=True)

    def one(k):
        m, o = todo[k]
        if "files" in s:
            i, j = file_of(name, o)[m]
            a = read_member(urls[i], ix[i], j, ts)          # (T, C, x, y) or (T, x, y)
            a = a[:, None] if chans == [None] else a[:, chans]
            for u0, c in st.values():                       # static channel: same single-file member index
                n = int(np.prod(c["shape"][1:]))
                pos = int(np.asarray(c["off"]).reshape(-1)[m])
                cc = np.frombuffer(u0.read(pos, 4 * n), c["dtype"]).reshape(1, 1, *c["shape"][1:])
                a = np.concatenate([a, np.repeat(cc, len(a), 0)], 1)
            a = a.swapaxes(0, 1).astype(np.float32)         # (F + static, T, *g)
        elif s.get("plain"):
            a = np.concatenate([read_member(u, ix[v], m, [0])[0] for v in s["vars"]], -1)          # f64 (P, x | u)
        else:
            a = np.stack([read_member(u, ix[v], m, ts) for v in s["vars"]])
        save_part(part_path(name, k), a)
        return a.nbytes

    t0 = last = time.time()
    done = nb = 0
    with ThreadPoolExecutor(workers) as ex:
        for f in as_completed([ex.submit(one, k) for k in todo]):
            nb += f.result()
            done += 1
            if time.time() - last > 60 or done == len(todo):
                last = time.time()
                el = last - t0
                print(f"[{name}] {split} {done}/{len(todo)}  {nb / 1e9:.1f} GB  {nb / el / 1e6:.1f} MB/s  "
                      f"eta {(len(todo) - done) * el / done / 60:.0f} min", flush=True)


def _index_one(a):
    url, var, cache = a
    t0 = time.time()
    d = var_index(Url(url), var, cache)
    return cache, d["shape"], time.time() - t0


def build_index(names, procs=12):
    """Chunk indices of all files, one process per file: reading one needs several hundred small requests, and h5py
    lets only one thread of a process in at a time."""
    jobs = []
    for nm in names:
        s, d = SOURCES[nm], RAW / nm / "index"
        d.mkdir(parents=True, exist_ok=True)
        if "files" in s:
            jobs += [(f, s["var"], str(d / f"{s['var']}_{i:02d}")) for i, f in enumerate(s["files"])]
            jobs += [(x, v, str(d / v)) for x, v in s.get("static", {}).values()]
        else:
            jobs += [(s["url"], v, str(d / v)) for v in s["vars"]]
    jobs = [j for j in jobs if not Path(j[2] + ".json").exists()]
    print(f"{len(jobs)} indices to read", flush=True)
    if jobs:
        with ProcessPoolExecutor(min(procs, len(jobs))) as ex:
            for f in as_completed([ex.submit(_index_one, j) for j in jobs]):
                c, sh, t = f.result()
                print(f"{Path(c).parts[-3]}/{Path(c).name} {sh} {t:.0f}s", flush=True)


def fetch_whole(name, workers=4, block=1 << 24):
    url, size, md5 = WHOLE[name]
    d = RAW / name
    d.mkdir(parents=True, exist_ok=True)
    dst, state = d / "source.nc", d / "source.state"
    done = set(json.loads(state.read_text())) if state.exists() and dst.exists() else set()
    if not dst.exists():
        with open(dst, "wb") as f:
            f.truncate(size)
    u = Url(url)
    u.resolve()
    assert u.size == size
    todo = [a for a in range(0, size, block) if a not in done]
    print(f"[{name}] {len(todo)} blocks of {block >> 20} MiB", flush=True)
    lock = threading.Lock()

    def one(a):
        b = u.read(a, min(block, size - a))
        with lock:
            with open(dst, "r+b") as f:
                f.seek(a)
                f.write(b)
            done.add(a)
            state.write_text(json.dumps(sorted(done)))
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    h = hashlib.md5()
    with open(dst, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    ok = h.hexdigest() == md5
    print(f"[{name}] md5 {'OK' if ok else 'BAD ' + h.hexdigest()}", flush=True)
    assert ok


def pack(name, order="num", splits=None, out=None, move=False):
    """Parts -> <RAW>/<name>/<registry file name>, in the layout of the official converter. move: delete each part
    after it has been written, so that parts and packed file together never need twice the space."""
    s = SOURCES[name]
    mt = members_times(name)
    out = Path(out) if out else RAW / name / Path(registry()[name]["source"]).name
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(out) + ".partial")
    n = s["n"]
    mem = sorted({m for sp, (ms, _) in mt.items() if splits is None or sp in splits for m in ms})
    path = {m: part_path(name, part_key(name, m, order)) for m in mem}
    miss = [m for sp, (ms, ts) in mt.items() if splits is None or sp in splits for m in ms
            if not complete(name, part_key(name, m, order), ts)]
    if miss:
        raise SystemExit(f"[{name}] {len(miss)} parts missing, first {miss[:5]}")
    with h5py.File(tmp, "w", libver="latest") as h:
        if s.get("plain"):
            P = 8000
            x = h.create_dataset("x", (n, 1, P, 2), "f8", chunks=(1, 1, P, 2), fillvalue=np.nan)
            u = h.create_dataset("u", (n, 1, P, 1), "f8", chunks=(1, 1, P, 1), fillvalue=np.nan)
            for m in mem:
                a = np.load(path[m])
                x[m, 0], u[m, 0] = a[:, :2], a[:, 2:]
        else:
            fields = list(s["channels"]) if "files" in s else s["vars"]
            stat = list(s.get("static", {}))
            a = np.load(path[mem[0]], mmap_mode="r")
            T, g = a.shape[1], a.shape[2:]
            ds = {f: h.create_dataset(f, (n, T, *g), "f4", chunks=(1, 1 if len(g) == 3 else T, *g), fillvalue=np.nan)
                  for f in fields}
            for f in stat:
                ds[f] = h.create_dataset(f, (n, *g), "f4", chunks=(1, *g), fillvalue=np.nan)
            if s.get("copy"):
                with h5py.File(Remote(Url(s["url"])), "r") as r:
                    for c in s["copy"]:
                        h[c] = r[c][()]
            if "member" not in h:
                h["member"] = np.arange(n)
            t0 = time.time()
            for q, m in enumerate(mem):
                a = np.load(path[m])
                for k, f in enumerate(fields):
                    ds[f][m] = a[k]
                for k, f in enumerate(stat):
                    ds[f][m] = a[len(fields) + k][0]
                if move:
                    del a
                    os.remove(path[m])
                if q % 500 == 499:
                    print(f"[{name}] pack {q + 1}/{len(mem)} {time.time() - t0:.0f}s", flush=True)
        h.attrs["subset"] = json.dumps(dict(order=order if "files" in s else "source", n_downloaded=len(mem),
                                            source=s.get("files", s.get("url"))))
    os.replace(tmp, out)
    print(f"[{name}] packed {len(mem)} members -> {out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["index", "fetch", "pack", "status", "whole"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--splits", default="test,val,train")
    ap.add_argument("--order", default="num", choices=["num", "lexi", "both"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--move", action="store_true", help="pack: delete the parts while packing")
    a = ap.parse_args()
    if a.cmd == "index":
        build_index(a.names)
        sys.exit()
    for nm in a.names or (list(SOURCES) if a.cmd == "status" else []):
        if a.cmd == "fetch":
            for sp in a.splits.split(","):
                fetch(nm, sp, a.order, a.workers, a.limit)
        elif a.cmd == "whole":
            fetch_whole(nm)
        elif a.cmd == "pack":
            pack(nm, a.order, None if a.splits == "test,val,train" else a.splits.split(","), a.out, a.move)
        else:
            d = RAW / nm / "parts"
            print(nm, {k: (len(v[0]), len(v[1])) for k, v in members_times(nm).items()},
                  "parts on disk:", len(list(d.glob("*.npy"))) if d.exists() else 0, flush=True)
