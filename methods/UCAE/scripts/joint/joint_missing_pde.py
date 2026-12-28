"""pdebench_cns2d from a public mirror, because the DaRUS server (doi:10.18419/darus-2986) did not answer on 2026-12-22.

File 2D_CFD_Rand_M1.0_Eta0.01_Zeta0.01_periodic_128_Train.hdf5 of PDEBench (CC BY 4.0), 55,050,245,208 bytes. The copy on
Hugging Face is not gated; its revision is fixed here, so the file cannot change later. HDF5 stores every field as one
plain float32 block, so only the needed members are read (byte ranges), about 18.5 of 55 GB.

The commands are those of joint_fetch.py, so joint_pipe.sh can use this file (FETCH=.../joint_missing_pde.py):
  python -I -X utf8 joint_missing_pde.py check                      # mirror = DaRUS? layout, and members 0 and 1 bit by bit
  python -I -X utf8 joint_missing_pde.py index pdebench_cns2d       # check + byte layout; not needed, fetch does both
  python -I -X utf8 joint_missing_pde.py fetch pdebench_cns2d       # test, val, train parts (can be stopped and restarted)
  python -I -X utf8 joint_missing_pde.py zmax                       # largest |z|, mean and std of the parts against Ariadne
  python -I -X utf8 joint_missing_pde.py pack  pdebench_cns2d       # parts -> file for Ariadne's converter
  python -I -X utf8 joint_missing_pde.py darus --members 3000,9999  # compare members with DaRUS when it answers again
  python -I -X utf8 joint_missing_pde.py whole                      # optional: MD5 of all 55 GB = the official MD5? (nothing
                                                                    # is stored, about 2 h, starts from zero when stopped)
JOINT_RAW, ARIADNE_REPO and JOINT_DEPS work as in joint_fetch.py.
"""
import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import joint_fetch as F

NAME = "pdebench_cns2d"
DARUS = F.SOURCES[NAME]["url"]
MIRROR = ("https://huggingface.co/datasets/Evan903155535/cfd/resolve/84e4113299f4258f393023fb466c1484c968c637/data/"
          "2D_CFD_Rand_M1.0_Eta0.01_Zeta0.01_periodic_128_Train.hdf5")
SIZE = 55050245208
# byte offsets of the fields and md5 of members 0 and 1 (four fields, frames 0, 2, ..., 20), both read from DaRUS itself
OFFSET = {"density": 2048, "pressure": 13762562048, "Vx": 27525122048, "Vy": 41287684096}
MD5 = {0: "3105ccc9cede27b4cea77c94472f5d97", 1: "4663a33e7adfd98f28751574d3467c73"}
# MD5 of the whole file: pdebench/data_download/pdebench_data_urls.csv of github.com/pdebench/PDEBench (datafile/164690)
WHOLE = "21969082d0e9524bcc4708e216148e60"
F.SOURCES[NAME]["url"] = MIRROR


def digest(a):
    return hashlib.md5(np.ascontiguousarray(a[:, ::2], "<f4").tobytes()).hexdigest()


def member(u, m):
    ix = {v: dict(shape=[10000, 21, 128, 128], dtype="<f4", chunks=None, off=o) for v, o in OFFSET.items()}
    return np.stack([F.read_member(u, ix[v], m, list(range(21))) for v in OFFSET])


def check():
    u = F.Url(MIRROR)
    u.resolve()
    assert u.size == SIZE, u.size
    with h5py.File(F.Remote(u), "r") as h:
        for v, o in OFFSET.items():
            d = h[v]
            assert d.shape == (10000, 21, 128, 128) and d.dtype.str == "<f4" and d.chunks is None, (v, d)
            assert d.id.get_offset() == o, (v, d.id.get_offset())
    for m, x in MD5.items():
        assert digest(member(u, m)) == x, f"member {m} is not equal to DaRUS"
    print("mirror: size, layout and members 0 and 1 are equal to DaRUS", flush=True)


def whole(workers, block=1 << 24):
    """Read the mirror file once, in order, and compare its MD5 with the one PDEBench publishes."""
    u, h, t0 = F.Url(MIRROR), hashlib.md5(), time.time()
    u.resolve()
    assert u.size == SIZE, u.size
    pos = list(range(0, SIZE, block))
    with ThreadPoolExecutor(workers) as ex:
        for a in range(0, len(pos), workers):                # a few blocks at a time: little memory
            for b in ex.map(lambda p: u.read(p, min(block, SIZE - p)), pos[a:a + workers]):
                h.update(b)
            if a // workers % 50 == 0:
                n = min(SIZE, pos[a] + workers * block)
                print(f"{n / 1e9:.1f} of {SIZE / 1e9:.1f} GB, {n / (time.time() - t0) / 1e6:.1f} MB/s", flush=True)
    print("whole file:", h.hexdigest(), "SAME as the official MD5" if h.hexdigest() == WHOLE else f"DIFFERENT from {WHOLE}")


def zmax():
    rec = json.loads((F.REPO / "weights/config.json").read_text())["transforms"][NAME]["fields"]
    for sp, (mem, ts) in F.members_times(NAME).items():
        top, n, bad, s1, s2 = np.zeros(4), 0, 0, np.zeros(4), np.zeros(4)
        for m in mem:
            p = F.part_path(NAME, F.part_key(NAME, m, "num"))
            if p.exists():
                a = np.load(p)[:, ts].astype(np.float64)
                bad += int(not np.isfinite(a).all())
                z = [np.abs(a[k] - rec[v]["center"]).max() / rec[v]["scale"] for k, v in enumerate(OFFSET)]
                top, n = np.fmax(top, z), n + 1
                s1, s2 = s1 + a.mean((1, 2, 3)), s2 + (a ** 2).mean((1, 2, 3))
        for k, v in enumerate(OFFSET):
            r = top[k] / rec[v]["zmax"]
            say = "SAME" if abs(r - 1) < 1e-6 else ("below" if r < 1 else "ABOVE") if n < len(mem) else "DIFFERENT"
            print(f"{sp:5s} {n}/{len(mem)} members, {bad} non-finite  {v:8s} |z| max {top[k]:.9g}, record of the whole "
                  f"training set {rec[v]['zmax']:.9g}  {say if sp == 'train' else ''}", flush=True)
            if sp == "train" and n:                          # the norm is "standard": center = mean, scale = std
                c, d = s1[k] / n, (s2[k] / n - (s1[k] / n) ** 2) ** .5
                print(f"      {v:8s} mean {c:.9g}, released {rec[v]['center']:.9g}; std {d:.9g}, released "
                      f"{rec[v]['scale']:.9g}", flush=True)


def darus(members):
    a, b = F.Url(MIRROR), F.Url(DARUS)
    for m in members:
        print(m, "equal" if np.array_equal(member(a, m), member(b, m)) else "DIFFERENT", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "index", "fetch", "zmax", "pack", "darus", "whole"])
    ap.add_argument("names", nargs="*")                     # always pdebench_cns2d; kept for joint_pipe.sh
    ap.add_argument("--splits", default="test,val,train")
    ap.add_argument("--order", default="num")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--move", action="store_true", help="pack: delete the parts while packing")
    ap.add_argument("--partial", action="store_true", help="pack: only the parts on disk (for a test)")
    ap.add_argument("--members", default="3000,9999")
    a = ap.parse_args()
    assert set(a.names) <= {NAME}, a.names
    splits = a.splits.split(",")
    if a.cmd in ("check", "index"):
        check()
    if a.cmd == "index":
        F.build_index([NAME], 1)
    elif a.cmd == "fetch":
        check()
        for sp in splits:
            F.fetch(NAME, sp, "num", a.workers, a.limit)
    elif a.cmd == "zmax":
        zmax()
    elif a.cmd == "pack":
        if a.partial:
            full = F.members_times(NAME)
            F.members_times = lambda n: {s: ([m for m in ms if F.part_path(n, F.part_key(n, m, "num")).exists()], t)
                                         for s, (ms, t) in full.items()}
        F.pack(NAME, "num", None if len(splits) == 3 else splits, a.out, a.move)
    elif a.cmd == "whole":
        whole(min(a.workers, 4))
    elif a.cmd == "darus":
        darus([int(x) for x in a.members.split(",")])
