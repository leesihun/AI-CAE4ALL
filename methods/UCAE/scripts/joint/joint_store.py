"""The converted datasets (format phaedra-joint-v1, slim copies with l1), either as folders or packed into ONE file.

  python joint_store.py pack <out.h5> --root <slim folder> [names]     all complete datasets of the folder -> one HDF5 file
  python joint_store.py list <root>                                    what is in a pack (or a folder)
  python joint_store.py verify <pack.h5> [--workers 8]                 checksums of every array (after a copy)
  python joint_store.py compare <pack.h5> --root <slim folder>         pack against the folders, byte by byte

Pack layout: /<dataset>/manifest (JSON as bytes), /<dataset>/files/<path of the shard>/<array>; every array is contiguous
and uncompressed and carries its CRC-32. The file is written as <out>.partial and renamed at the end.

Reading needs only numpy and h5py (not Ariadne's code). Every process opens the file itself and reads an item with one
seek + read, so any number of data-loader workers can share one file.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import zlib

import h5py
import numpy as np

FIELD = ("data", "values", "points", "static")  # field arrays stay on disk; the index arrays are kept in memory
SMALL = 1 << 18                                 # ... as are field arrays below 256 kB
_OPEN = {}                                     # (process, path) -> file


def _handle(path):
    k = (os.getpid(), path)
    if k not in _OPEN:
        _OPEN[k] = open(path, "rb", buffering=0)
    return _OPEN[k]


class Array:
    """A contiguous array inside a file; [i] and [a:b] on the first axis read from disk."""
    def __init__(self, path, offset, shape, dtype):
        self.path, self.offset, self.shape, self.dtype = path, int(offset), tuple(shape), np.dtype(dtype)
        self.row = int(np.prod(self.shape[1:], dtype=np.int64)) * self.dtype.itemsize

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, i):
        if isinstance(i, slice):
            a, b, st = i.indices(self.shape[0])
            assert st == 1
            b = max(a, b)
            return self._read(a, b - a)
        return self._read(int(i), 1)[0]

    def _read(self, a, n):
        out = np.empty((n,) + self.shape[1:], self.dtype)
        if out.nbytes:
            if not 0 <= a <= a + n <= self.shape[0]:
                raise IndexError(a)
            f, mv, p, pos = _handle(self.path), memoryview(out).cast("B"), 0, self.offset + a * self.row
            f.seek(pos)
            while p < len(mv):
                r = f.readinto(mv[p:p + (1 << 28)])
                if not r:
                    raise EOFError(f"{self.path}: {len(mv) - p} bytes missing at {pos + p}")
                p += r
        return out


class Shard(dict):
    """{array name: numpy array (index arrays) or Array (field data)} of one shard file or one group of a pack."""
    def __init__(self, path, h):
        super().__init__()
        for k, d in h.items():
            if not isinstance(d, h5py.Dataset):
                continue
            off = d.id.get_offset()
            if k in FIELD and d.nbytes > SMALL and off is not None and d.chunks is None:
                self[k] = Array(path, off, d.shape, d.dtype)
            else:
                self[k] = d[()]
        self.row = {int(g): j for j, g in enumerate(self.get("geom_id", ()))}


class Dataset:
    """One dataset: manifest, items and geometries (same meaning as ariadne.joint.format.JointDataset)."""
    def __init__(self, name, root):
        self.name, self.where = name, find(root, name)
        if self.where is None:
            raise FileNotFoundError(f"{name} is not in {root}")
        self.packed = os.path.isfile(self.where)
        if self.packed:
            with h5py.File(self.where, "r") as h:
                self.manifest = json.loads(h[name]["manifest"][()].tobytes())
        else:
            self.manifest = json.load(open(os.path.join(self.where, name, "manifest.json"), encoding="utf-8"))
        m = self.manifest
        self.kind, self.fields, self.static_fields, self.grid_shape = m["kind"], m["fields"], m["static_fields"] or [], m.get("grid_shape")
        self.start = {s: np.concatenate([[0], np.cumsum([x["n_items"] for x in r["shards"]])]).astype(np.int64) for s, r in m["splits"].items()}
        self.fixed = {int(g): rel for g, rel in (m.get("shared_geoms") or {}).items()}
        self.open = {}

    def shard(self, rel):
        if rel not in self.open:
            if self.packed:
                with h5py.File(self.where, "r") as h:
                    self.open[rel] = Shard(self.where, h[f"{self.name}/files/{rel}"])
            else:
                p = os.path.join(self.where, self.name, rel)
                with h5py.File(p, "r") as h:
                    self.open[rel] = Shard(p, h)
        return self.open[rel]

    def shards(self, split):
        return [(self.shard(s["path"]), int(s["n_items"])) for s in self.manifest["splits"][split]["shards"]]

    def locate(self, split, i):
        c = self.start[split]
        if not 0 <= i < c[-1]:
            raise IndexError(i)
        s = int(np.searchsorted(c, i, side="right") - 1)
        return self.shard(self.manifest["splits"][split]["shards"][s]["path"]), int(i - c[s])

    def points(self, split, i):
        h, j = self.locate(split, i)
        g = int(h["geom"][j])
        r = h.row.get(g)
        if r is None:
            h, r = self.shard(self.fixed[g]), 0
        p = h["geom_pt_ptr"]
        return np.asarray(h["points"][int(p[r]):int(p[r + 1])])


def roots(root):
    return [r for r in (root if isinstance(root, (list, tuple)) else str(root).split(",")) if r]


def names(root):
    """{dataset: folder or pack that holds it}; `root` = folders and pack files, separated by commas."""
    out = {}
    for r in roots(root):
        if os.path.isfile(r):
            with h5py.File(r, "r") as h:
                if not h.attrs.get("complete", False):
                    raise ValueError(f"{r} is not complete")
                for n in h:
                    out.setdefault(n, r)
        elif os.path.isdir(r):
            for n in sorted(os.listdir(r)):
                if os.path.exists(os.path.join(r, n, "_COMPLETE")):
                    out.setdefault(n, r)
        else:
            raise FileNotFoundError(r)
    return out


def find(root, name):
    return names(root).get(name)


def manifest_md5(name, root):
    where = find(root, name)
    if os.path.isfile(where):
        with h5py.File(where, "r") as h:
            b = h[f"{name}/manifest"][()].tobytes()
    else:
        b = open(os.path.join(where, name, "manifest.json"), "rb").read()
    return hashlib.md5(b).hexdigest()


# ------------------------------------------------------------------------------------------------ one file
def _files(d):
    m = json.load(open(os.path.join(d, "manifest.json"), encoding="utf-8"))
    return [s["path"] for sp in m["splits"].values() for s in sp["shards"]] + sorted(set((m.get("shared_geoms") or {}).values()))


def pack(out, root, want=None):
    have = names(root)
    want = want or sorted(have)
    miss = [n for n in want if n not in have]
    if miss:
        raise SystemExit(f"not complete on disk: {miss}")
    tmp, t0, tot = out + ".partial", time.time(), 0
    with h5py.File(tmp, "w", libver="latest") as o:
        o.attrs["format"] = "phaedra-joint-v1 slim, packed"
        for n in want:
            d, sz = os.path.join(have[n], n), 0
            b = open(os.path.join(d, "manifest.json"), "rb").read()
            o.create_dataset(f"{n}/manifest", data=np.frombuffer(b, np.uint8)).attrs["crc32"] = zlib.crc32(b)
            sz += len(b)
            for rel in _files(d):
                with h5py.File(os.path.join(d, rel), "r") as h:
                    g = o.create_group(f"{n}/files/{rel}")
                    if "n_items" in h.attrs and "l1" not in h and ("data" in h or "values" in h):
                        raise SystemExit(f"{n}/{rel}: no l1, pack the slim copies")
                    for k, v in h.items():
                        if not isinstance(v, h5py.Dataset):
                            raise SystemExit(f"{n}/{rel}/{k}: not a slim copy")
                        e = g.create_dataset(k, shape=v.shape, dtype=v.dtype)
                        step = max(1, int(2 ** 27 // max(v[:1].nbytes, 1))) if v.shape and v.shape[0] else 1
                        crc = 0
                        for a in range(0, v.shape[0] if v.shape else 0, step):
                            x = v[a:a + step]
                            crc = zlib.crc32(memoryview(np.ascontiguousarray(x)).cast("B"), crc)
                            e[a:a + step] = x
                        e.attrs["crc32"] = crc
                        sz += v.nbytes
            tot += sz
            o.flush()
            print(f"  {n:20s} {sz / 1e9:7.2f} GB  ({time.time() - t0:.0f} s)", flush=True)
        o.attrs["bytes"] = tot
        o.attrs["datasets"] = len(want)
        o.attrs["complete"] = True
    os.replace(tmp, out)
    print(f"{out}: {len(want)} datasets, {os.path.getsize(out) / 1e9:.2f} GB")


def _arrays(path):
    out = []
    with h5py.File(path, "r") as h:
        def f(name, d):
            if isinstance(d, h5py.Dataset):
                if "crc32" not in d.attrs:
                    raise SystemExit(f"{path}: {name} has no checksum, pack again")
                out.append((name, d.id.get_offset(), d.nbytes, int(d.attrs["crc32"])))
        if not h.attrs.get("complete", False) or len(h) != h.attrs["datasets"]:
            raise SystemExit(f"{path} is not complete")
        h.visititems(f)
        size = int(h.attrs["bytes"])
    return out, size


def _crc(job):
    path, name, off, n, want = job
    if not n:
        return name, want == 0
    f, crc = _handle(path), 0
    f.seek(off)
    while n > 0:
        b = f.read(min(n, 1 << 26))
        if not b:
            return name, False
        crc = zlib.crc32(b, crc)
        n -= len(b)
    return name, crc == want


def verify(path, workers=8):
    from multiprocessing import Pool
    arr, size = _arrays(path)
    if sum(a[2] for a in arr) != size:
        raise SystemExit(f"{path}: {sum(a[2] for a in arr)} bytes in the arrays, {size} expected")
    t0, bad = time.time(), []
    jobs = [(path,) + a for a in sorted(arr, key=lambda a: -a[2])]
    with Pool(workers) as p:
        for name, ok in p.imap_unordered(_crc, jobs):
            if not ok:
                bad.append(name)
    print(f"{path}: {len(arr)} arrays, {size / 1e9:.2f} GB read in {time.time() - t0:.0f} s, {len(bad)} damaged")
    for b in bad:
        print("  DAMAGED", b)
    return not bad


def compare(path, root):
    """Every array of the pack, read with this module, against the folder read with h5py."""
    bad = n_arr = 0
    with h5py.File(path, "r") as h:
        packed = list(h)
    where = names(root)
    for n in packed:
        a = Dataset(n, path)
        d = os.path.join(where[n], n)
        assert a.manifest == json.load(open(os.path.join(d, "manifest.json"), encoding="utf-8")), n
        for rel in _files(d):
            with h5py.File(os.path.join(d, rel), "r") as h:
                s = a.shard(rel)
                assert set(s) == set(h), (n, rel)
                for k in h:
                    n_arr += 1
                    L = h[k].shape[0]
                    step = max(1, int(2 ** 27 // max(h[k][:1].nbytes, 1))) if L else 1
                    ok = tuple(s[k].shape) == h[k].shape and all(
                        np.asarray(s[k][i:i + step]).tobytes() == h[k][i:i + step].tobytes() for i in range(0, L, step))
                    bad += not ok
                    if not ok:
                        print("DIFFERENT", n, rel, k)
        print(f"  {n}: compared", flush=True)
    print(f"{n_arr} arrays, {bad} different")
    return not bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pack", "list", "verify", "compare"])
    ap.add_argument("path")
    ap.add_argument("names", nargs="*")
    ap.add_argument("--root")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_intermixed_args()
    if a.cmd == "pack":
        pack(a.path, a.root, a.names or None)
    elif a.cmd == "list":
        for n, w in names(a.path).items():
            d = Dataset(n, w)
            print(f"{n:20s} {d.manifest['type']:9s} " + "  ".join(f"{s} {int(c[-1])}" for s, c in d.start.items()) + f"  {d.fields + d.static_fields}")
    else:
        sys.exit(0 if (verify(a.path, a.workers) if a.cmd == "verify" else compare(a.path, a.root)) else 1)
