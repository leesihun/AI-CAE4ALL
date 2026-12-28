"""superwing_vol with the SAME samples as Ariadne: its volume files were numbered in the ALPHABETICAL order of the shards.

joint_missing_superwing_vol.py took sample i from row i of the public files in the order data_vol.0, .1, .2, ..., .45 and got
other extremes than Ariadne. Ariadne's copy has the shards one after another in the order of a sorted file list:
data_vol.0, .1, .10, .11, ..., .19, .2, .20, ..., .29, .3, ... So its sample 3113 holds the flow of public sample 8453
(shard 12, row 289): the largest velocity_y that Ariadne released (1.83698797 as float32) is exactly block 12, layer 20,
cell 711 of public sample 8453, and it is in the draw of sample 3113, with none of the 9 larger values of that sample.
(The surface set is one file, so its numbering is right. In Ariadne's copy the volume of a sample therefore belongs to
another wing and another Mach number than the index says, except in shards 0 and 1.)

Everything else is as before: first 50 of the 70 public layers, rows in the public order, 262,144 rows drawn by the
generator of the file name superwing_<Ariadne's number>, splits from Ariadne's index.

  python -I -X utf8 joint_fix_superwing_vol.py list                       # Ariadne's number -> public number, shard, row
  python -I -X utf8 joint_fix_superwing_vol.py fetch [--workers 3] [--splits test,val,train] [--ids 3113]
  python -I -X utf8 joint_fix_superwing_vol.py zmax                       # largest |z| of the training samples against Ariadne's record
  python -I -X utf8 joint_fix_superwing_vol.py pack
  python -I -X utf8 joint_fix_superwing_vol.py convert plan --dataset superwing_vol       (then convert, finalize)
fetch can be stopped and started again. Output: <JOINT_RAW>/superwing_vol_try/raw (8.4 MB per sample) and, from convert,
<JOINT_RAW>/superwing_vol_try/joint. Nothing that exists is changed.
"""
import argparse
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import joint_missing_superwing_vol as V                      # noqa: E402  (sets the thread limits before numpy)
import h5py                                                  # noqa: E402
import numpy as np                                           # noqa: E402

BASE = V.F.RAW / "superwing_vol_try"
OLD, PUBLIC_FIRST, old_members = V.OUT, V.FIRST, V.members
ORDER = sorted(range(46), key=str)                           # 0, 1, 10, 11, ..., 19, 2, 20, ..., 9
START = np.zeros(47, np.int64)                               # shard -> Ariadne's number of its first sample
START[ORDER] = np.r_[0, np.cumsum(np.array(V.N_FILE)[ORDER])][:-1]
START[46] = PUBLIC_FIRST[-1]
_S = START[ORDER]


def where(i):
    """Ariadne's sample number -> (shard, row in the shard)."""
    q = int(np.searchsorted(_S, i, side="right")) - 1
    return ORDER[q], int(i - _S[q])


def public(i):
    """Ariadne's sample number -> public sample number (row of data.npy, index.npy and of the shards 0, 1, 2, ... in a row)."""
    k, j = where(i)
    return int(PUBLIC_FIRST[k]) + j


def members():
    mem, tab, sub = old_members()
    return mem, tab[[public(i) for i in range(len(tab))]], sub      # Mach number and angle of the flow that is really in the file


read_middle = V.read_sample


def read_sample(url, j, start, per, log, lead=6 * V.MB):
    """Row 0 has no sample before it, so there is no border to look for: decode the file from its first byte (all bytes known)."""
    if j:
        return read_middle(url, j, start, per, log, lead)
    import pyarrow as pa
    b, size, pos, blocks = b"", V.HEAD + V.SAMPLE, [14], (V.HEAD + V.SAMPLE) // V.BLOCK      # 14 = length of the frame header
    while len(pos) <= blocks + 1:                            # up to the end of the block in which sample 1 starts
        while pos[-1] + 3 > len(b):
            b += url.read(len(b), min(8 * V.MB, url.size - len(b)))
        h = int.from_bytes(b[pos[-1]:pos[-1] + 3], "little")
        if h & 7 != 4 or h >> 3 > V.BLOCK:                   # compressed and not the last block, as everywhere in these files
            raise V.NotFound("broken chain of blocks")
        pos.append(pos[-1] + 3 + (h >> 3))
    while len(b) < pos[-1]:
        b += url.read(len(b), min(8 * V.MB, url.size - len(b)))
    raw = pa.CompressedInputStream(pa.BufferReader(b), "zstd").read(size)
    if len(raw) != size or raw[:6] != b"\x93NUMPY":
        raise V.NotFound(f"{len(raw)} bytes from the start of the file")
    log.append("first sample, read from the start of the file")
    return np.frombuffer(raw[V.HEAD:], "<f8").reshape(8, V.ROWS).copy(), np.zeros(0, np.int64), 14, pos[blocks], len(b)


V.OUT, V.where, V.members, V.read_sample = BASE / "raw", where, members, read_sample


def positions(k, size):
    """row -> compressed position in shard k, from all samples that were read before (either numbering)."""
    known, n = {0: 14, V.N_FILE[k]: size - 4}, V.N_FILE[k]
    for folder, first in ((OLD, PUBLIC_FIRST), (V.OUT, START)):
        for j in range(n):
            f = folder / f"superwing_{int(first[k]) + j:05d}.h5"
            if f.exists() and f.stat().st_size:
                with h5py.File(f, "r") as h:
                    known[j], known[j + 1] = int(h.attrs["compressed_start"]), int(h.attrs["compressed_end"])
    return known


def fetch(ids, workers):
    _, tab, sub = members()
    V.OUT.mkdir(parents=True, exist_ok=True)
    same = [i for i in ids if not V.done(i) and public(i) == i and (OLD / V.file_of(i).name).exists()
            and (OLD / V.file_of(i).name).stat().st_size]
    for i in same:                                           # shards 0 and 1: same number, same draw, already here
        tmp = V.file_of(i).with_suffix(".tmp")
        shutil.copyfile(OLD / V.file_of(i).name, tmp)
        os.replace(tmp, V.file_of(i))
    todo = [i for i in ids if not V.done(i)]
    print(f"[{V.NAME}] {len(ids)} samples, {len(same)} copied, {len(todo)} to download", flush=True)
    by = {}
    for i in todo:
        by.setdefault(where(i)[0], []).append(i)
    t0, stat, failed = time.time(), [0, 0], []

    def shard(k):
        url = V.F.Url(V.URL.format(k))
        url.resolve()
        known = positions(k, url.size)
        for i in sorted(by[k]):
            j, r = where(i)[1], sorted(known)
            try:
                known[j], known[j + 1], got = V.one(url, i, j, np.interp(j, r, [known[x] for x in r]),
                                                    (url.size - 18) / V.N_FILE[k], tab, sub)
                stat[0] += 1
                stat[1] += got
            except (V.NotFound, AssertionError, OSError) as e:
                failed.append(i)
                print(f"[{V.NAME}] {i}: FAILED {e!r}", flush=True)
            s = time.time() - t0
            if stat[0] and stat[0] % 10 == 0:
                print(f"[{V.NAME}] {stat[0]}/{len(todo)}  {stat[1] / 1e9:.1f} GB  {stat[1] / 1e6 / s:.1f} MB/s  "
                      f"eta {(len(todo) - stat[0]) * s / stat[0] / 60:.0f} min", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(shard, sorted(by, key=lambda k: -len(by[k]))))
    print(f"[{V.NAME}] {stat[0]} samples, {stat[1] / 1e9:.2f} GB in {time.time() - t0:.0f} s, {len(failed)} failed {failed}", flush=True)
    if failed:
        sys.exit(1)


def convert(argv):
    """V.convert with its own registry copy and its own output folder."""
    import joint_convert as J
    J.ROOT = BASE / "joint"
    os.environ["JOINT_ROOT"] = str(J.ROOT)
    V.convert(argv)                                          # its registry: BASE/registry_superwing_vol.yaml


if __name__ == "__main__":
    if sys.argv[1:2] == ["convert"]:
        convert(sys.argv[2:])
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "fetch", "zmax", "pack"])
    ap.add_argument("--splits", default="test,val,train")
    ap.add_argument("--ids")
    ap.add_argument("--workers", type=int, default=3)
    o = ap.parse_args()
    if o.cmd == "zmax":
        V.zmax()
        sys.exit()
    mem, tab, _ = members()
    if o.cmd == "list":
        for s, m in mem.items():
            for i in m:
                print(s, i, "= public", public(i), "file data_vol.%d.npy.zst row %d" % where(i), "Mach %.4f AoA %.3f" % tuple(tab[i, 3:5]))
    elif o.cmd == "fetch":
        fetch([int(x) for x in o.ids.split(",")] if o.ids else [i for s in o.splits.split(",") for i in mem[s]], o.workers)
    else:
        miss = [i for m in mem.values() for i in m if not V.done(i)]
        if miss:
            raise SystemExit(f"[{V.NAME}] {len(miss)} samples missing, first {miss[:5]}")
        V.placeholders([V.file_of(i) for i in range(int(START[-1]))])
