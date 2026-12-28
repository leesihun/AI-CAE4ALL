"""Ariadne's geometry stream: the shape sets abc, thingi10k and gso (surface points + exact outward normals + meshes).

Raw shapes come from their official public places, Ariadne's own code (dataset/foundation_model/_ariadne_repo, not modified) checks, orients,
normalises and samples them, and the result is stored like the other converted sets.

  python -I -X utf8 joint_missing_geom.py fetch gso       [--members 0 1 2] [--workers 4]
  python -I -X utf8 joint_missing_geom.py fetch thingi10k [--members 32770]          # without --members: the whole tar.gz
  python -I -X utf8 joint_missing_geom.py fetch abc       [--chunks 0000] [--wait]   # --wait: retry while the server is off
  python -I -X utf8 joint_missing_geom.py registry                                   # only `source:` differs from Ariadne's
  python -I -X utf8 joint_missing_geom.py plan    gso                                # items per split, no raw data needed
  python -I -X utf8 joint_missing_geom.py prove   gso --random 5                     # recomputed check vs the released index
  python -I -X utf8 joint_missing_geom.py convert gso [--workers 4] [--tasks 0 1] [--limit-units N]
  python -I -X utf8 joint_missing_geom.py finalize gso
  python -I -X utf8 joint_missing_geom.py check   gso                                # counts, index, points lie on the mesh
  python -I -X utf8 joint_missing_geom.py slim    gso
  python -I -X utf8 joint_missing_geom.py fetch superwing                            # the wings' official corner grid
  python -I -X utf8 joint_missing_geom.py normals superwing                          # our points are its cell centres
  python -I -X utf8 joint_missing_geom.py fetch drivaernet  [--limit-units N]        # cars whose surface file is not here
  python -I -X utf8 joint_missing_geom.py normals drivaernet [--workers 4]           # normals from the cars' own polygons

Folders (environment variables in brackets):
  raw     [SHAPES_RAW]  G:/CAE_datasets/ariadne_raw/shapes/{abc,thingi10k,gso}
  shards  [JOINT_ROOT]  G:/CAE_datasets/ariadne_joint/<set>          points (N, 3), values nx, ny, nz
  slim    [JOINT_SLIM]  G:/CAE_datasets/ariadne_slim/<set>
  meshes  [GEOM_MESH]   G:/CAE_datasets/ariadne_shape_meshes/<set>/<member>.npz   V (nv, 3) float32, F (nf, 3) int32
          the same frame as the points; Ariadne's signed-distance target is computed from these triangles
  normals               G:/CAE_datasets/ariadne_shape_meshes/normals/<set>_<split>_{normals,ptr}.npy
  cars    [DNPP_VTK]    D:/CAE_datasets_raw/drivaernetpp_kasvii/pressure/PressureVTK (only read), missing ones are fetched
          to $SHAPES_RAW/drivaernet_vtk
"""
import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("joint_convert", HERE / "joint_convert.py")
JC = importlib.util.module_from_spec(_s)
_s.loader.exec_module(JC)
REPO, ROOT, SLIM = JC.REPO, JC.ROOT, JC.SLIM
SRC = Path(os.environ.get("SHAPES_RAW", "G:/CAE_datasets/ariadne_raw/shapes"))
MESH = Path(os.environ.get("GEOM_MESH", "G:/CAE_datasets/ariadne_shape_meshes"))
REG = SRC / "registry_shapes_local.yaml"
OFFICIAL = REPO / "ariadne/joint/registry_new_shapes.yaml"
os.environ["SHAPES_RAW"] = str(SRC)                    # read by ariadne.joint.converters.shape_sources at import
os.environ["SCRATCH"] = str(SRC / "none")
sys.path[:0] = [str(REPO)] + JC.DEPS
SETS = ("abc", "thingi10k", "gso")
UA = {"User-Agent": "python"}
CARS = [SRC / "drivaernet_vtk", Path(os.environ.get("DNPP_VTK", "D:/CAE_datasets_raw/drivaernetpp_kasvii/pressure/PressureVTK"))]
WINGS = "https://huggingface.co/datasets/yunplus/SuperWing/resolve/main/"
WING_FILES = {"index.npy": (2770304, "661086e4629c083b3359d5d78268972cfb86a1150118a64ca354645aa3e160c5"),
              "origingeom.npy": (3372853736, "74dc08f26e92c00c8c59b4abd562e58ced9cefbf737ec55702ab02aadaf70cff")}
CARS_HF = "https://huggingface.co/{}datasets/kasvii/drivaernet_plus"        # public copy, one file per car

HF = "https://huggingface.co/datasets/Thingi10K/Thingi10K/resolve/main/"
THINGI_TAR = (4085347936, "e34ac24ff99cee4f194878740451527973db6427870516c964434f91140c7fee")
FUEL = "https://fuel.gazebosim.org/1.0/GoogleResearch/models/"
ABC = {"0000": (89085, 7940858722, "ea309106810d4e4b1acea8f2d805e281"),
       "0001": (89088, 6938954286, "e3a51ec0f87cf223deeca0d57f8ab009"),
       "0002": (89091, 7251743225, "0a120c5a2c8e6bd6ec73ca06dc3090ef"),
       "0003": (89094, 6769307185, "41d4c83494aef998da3f8c4a2a27c67f"),
       "0004": (89097, 6757911207, "a1e65563a4b38328a7afde4d92fdd8f6")}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def index(ds):
    with gzip.open(REPO / "ariadne/joint/index" / ds / "shapes.json.gz", "rt") as f:
        return json.load(f)


def idle():
    """Lowest priority for this process and its children (Windows)."""
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x40)


# ── fetch ────────────────────────────────────────────────────────────────────────────────────────────────────────────
def request(url, rng=None, tries=6):
    """GET, optionally a byte range; busy answers are retried as the server asks. -> open response"""
    for t in range(tries):
        try:
            h = dict(UA, Range=f"bytes={rng}") if rng else UA
            return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120)
        except urllib.error.HTTPError as ex:
            if ex.code not in (429, 500, 502, 503, 504) or t == tries - 1:
                raise
            wait = ex.headers.get("Retry-After") or ""
            if wait.isdigit() and int(wait) > 600:       # a long outage is the caller's business
                raise
            time.sleep(int(wait) if wait.isdigit() else 5 * 2 ** t)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if t == tries - 1:
                raise
            time.sleep(5 * 2 ** t)


def download(url, dst, size, digest, algo):
    """Whole file with resume where the server allows it; the size and the checksum are verified."""
    dst = Path(dst)
    if dst.exists() and dst.stat().st_size == size:
        return log(f"{dst.name}: already there")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(dst) + ".partial")
    fails = 0
    while not tmp.exists() or tmp.stat().st_size < size:
        have = tmp.stat().st_size if tmp.exists() else 0
        t0 = time.time()
        try:
            with request(url, f"{have}-" if have else None) as r:
                if "text/html" in (r.headers.get("Content-Type") or ""):
                    raise SystemExit(f"{dst.name}: the server sent a web page, not the file")
                if have and r.status != 206:
                    log(f"{dst.name}: no resume on this server, starting again")
                    have = 0
                n, last = have, time.time()
                with open(tmp, "ab" if have else "wb") as o:
                    while b := r.read(1 << 20):
                        o.write(b)
                        n += len(b)
                        if time.time() - last > 60:
                            last = time.time()
                            log(f"{dst.name}: {n / 1e9:.2f} / {size / 1e9:.2f} GB, {(n - have) / (last - t0) / 1e6:.2f} MB/s")
            fails = 0 if n > have else fails + 1
        except (urllib.error.URLError, TimeoutError, ConnectionError) as ex:
            if isinstance(ex, urllib.error.HTTPError):
                raise
            fails += 1
            log(f"{dst.name}: {ex!r}")
        if fails > 20:
            raise SystemExit(f"{dst.name}: gave up")
    h = hashlib.new(algo)
    with open(tmp, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    if tmp.stat().st_size != size or h.hexdigest() != digest:
        raise SystemExit(f"{dst.name}: size {tmp.stat().st_size} (want {size}), {algo} {h.hexdigest()} (want {digest})")
    os.replace(tmp, dst)
    log(f"{dst.name}: {size} bytes, {algo} correct")


def zip_member(url, member):
    """One file out of a remote zip by byte ranges (end directory, then the file). -> (content, zip size, crc)"""
    with request(url, "-65536") as r:
        if r.status != 206:
            raise RuntimeError("no byte ranges")
        total, tail = int(r.headers["Content-Range"].rsplit("/", 1)[1]), r.read()
    e = tail.rfind(b"PK\x05\x06")
    csize, cpos = struct.unpack("<II", tail[e + 12:e + 20])
    start = total - len(tail)
    if cpos >= start:
        cd = tail[cpos - start:cpos - start + csize]
    else:
        with request(url, f"{cpos}-{cpos + csize - 1}") as r:
            cd = r.read()
    p = 0
    while cd[p:p + 4] == b"PK\x01\x02":
        meth, crc, comp, size, nl, xl, cl, off = struct.unpack("<10xH4xIIIHHH8xI", cd[p:p + 46])
        name = cd[p + 46:p + 46 + nl].decode()
        p += 46 + nl + xl + cl
        if name != member:
            continue
        with request(url, f"{off}-{min(off + 30 + nl + 1024 + comp, total) - 1}") as r:
            b = r.read()
        a = 30 + sum(struct.unpack("<HH", b[26:30]))
        raw = b[a:a + comp]
        out = zlib.decompress(raw, -15) if meth == 8 else raw
        if len(raw) != comp or len(out) != size or zlib.crc32(out) != crc:
            raise RuntimeError("size or CRC-32 differs from the zip's own directory")
        return out, total, crc
    raise KeyError(member)


def fetch_gso(sel, workers):
    """Only meshes/model.obj of each zip is read by Ariadne; the pictures (most of the bytes) are not downloaded."""
    dst = SRC / "gso"
    dst.mkdir(parents=True, exist_ok=True)
    todo = [s for s in sel if not (dst / s["key"]).exists()]
    log(f"gso: {len(sel)} shapes, {len(todo)} to fetch")
    n, t0 = [0, 0, 0], time.time()                                         # files, bytes kept, bytes of the full zips

    def one(s):
        url = FUEL + urllib.parse.quote(s["key"])
        for t in range(5):
            try:
                obj, total, crc = zip_member(url, "meshes/model.obj")
                break
            except Exception as ex:                                        # noqa: BLE001
                if t == 4:
                    return s["key"], repr(ex)
                time.sleep(5 * 2 ** t)
        tmp = dst / (s["key"] + ".partial")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("meshes/model.obj", obj)
        os.replace(tmp, dst / s["key"])
        n[0] += 1
        n[1] += (dst / s["key"]).stat().st_size
        n[2] += total
        if n[0] % 25 == 0:
            log(f"gso: {n[0]}/{len(todo)}, {n[1] / 1e6:.0f} MB (full zips {n[2] / 1e6:.0f} MB) in {time.time() - t0:.0f} s")
        return None
    with ThreadPoolExecutor(workers) as ex:
        bad = [b for b in ex.map(one, todo) if b]
    log(f"gso: {n[0]} fetched, {n[1] / 1e6:.1f} MB instead of {n[2] / 1e6:.1f} MB, {time.time() - t0:.0f} s, failed: {bad}")
    if bad:
        raise SystemExit("run the same command again for the failed ones")


def fetch_thingi(sel, whole):
    d = SRC / "thingi10k"
    for f in ("contextual_data.csv", "geometry_data.csv", "input_summary.csv", "tag_data.csv", "file_ids.txt"):
        if not (d / "metadata" / f).exists():
            (d / "metadata").mkdir(parents=True, exist_ok=True)
            with request(HF + "metadata/" + f) as r:
                (d / "metadata" / f).write_bytes(r.read())
    if whole:
        return download(HF + "Thingi10K_npz.tar.gz", d / "Thingi10K_npz.tar.gz", *THINGI_TAR, "sha256")
    for s in sel:                                                          # single files, for a small test
        if not (d / s["key"]).exists():
            (d / "npz").mkdir(exist_ok=True)
            with request(HF + s["key"]) as r:
                b = r.read()
            (d / s["key"]).write_bytes(b)
            log(s["key"], len(b))


def joint(ds):
    from ariadne.joint.format import JointDataset
    return JointDataset(ds, root=str(ROOT if (ROOT / ds / "_COMPLETE").exists() else SLIM))


def fetch_cars(limit):
    """Surface files (official pressure VTK) of the cars in our drivaernet set that are not on this PC yet."""
    D, tags = joint("drivaernet"), []
    for sp in ("val", "test", "train"):
        at = (D.locate(sp, i) for i in range(D.n_items(sp)))
        tags += [h["tag"][j].decode().rstrip("\0").replace("drivaernet_", "") for h, j in at]
    todo = [t for t in tags if not any((c / f"{t}.vtk").exists() for c in CARS)]
    info, url = {}, CARS_HF.format("api/") + "/tree/main/pressure/PressureVTK?limit=1000"
    while url:
        with request(url) as r:
            info.update({x["path"].rsplit("/", 1)[1]: x["lfs"] for x in json.load(r) if "lfs" in x})
            link = r.headers.get("Link") or ""
        url = link[link.index("<") + 1:link.index(">")] if 'rel="next"' in link else None
    lack = [t for t in todo if t + ".vtk" not in info]
    todo = [t for t in todo if t + ".vtk" in info]
    log(f"drivaernet: {len(tags)} cars, {len(todo)} to fetch, {sum(info[t + '.vtk']['size'] for t in todo) / 1e9:.2f} GB, "
        f"not offered: {lack}")
    for t in todo[:limit or None]:
        f = info[t + ".vtk"]
        download(CARS_HF.format("") + f"/resolve/main/pressure/PressureVTK/{t}.vtk", CARS[0] / f"{t}.vtk", f["size"], f["oid"],
                 "sha256")


def fetch_abc(chunks, wait):
    for c in chunks or list(ABC):
        bit, size, md5 = ABC[c]
        while True:
            try:
                download(f"https://archive.nyu.edu/rest/bitstreams/{bit}/retrieve", SRC / "abc" / f"abc_{c}_obj_v00.7z",
                         size, md5, "md5")
                break
            except urllib.error.HTTPError as ex:
                after = ex.headers.get("Retry-After") or ""
                log(f"abc {c}: HTTP {ex.code}, Retry-After {after or 'not given'} s")
                if ex.code != 503 or not wait:
                    raise SystemExit("the archive of New York University does not deliver the file now; try later")
                time.sleep(int(after) if after.isdigit() else 3600)


# ── Ariadne's reader, with two replacements: py7zr for the 7z program, single npz files besides the tar ──────────────────
def sources():
    from ariadne.joint.converters import shape_sources as SS
    if getattr(SS, "_local", False):
        return SS
    prepare = SS.Raw.prepare

    def local_prepare(self, mem):
        mem = [m for m in mem if m["key"] not in self.have]
        if self.ds == "thingi10k":
            for m in mem:
                p = SRC / "thingi10k" / m["key"]
                if p.exists():
                    self.have[m["key"]] = p.read_bytes()
            return prepare(self, mem)
        if self.ds != "abc":
            return prepare(self, mem)
        import py7zr
        for c in sorted({m["chunk"] for m in mem}):
            keys = [m["key"] for m in mem if m["chunk"] == c]
            arc, dst, t0 = SS.raw_file("abc", f"abc_{c}_obj_v00.7z"), self.tmp / f"abc_{c}", time.time()
            dst.mkdir(parents=True, exist_ok=True)
            with py7zr.SevenZipFile(arc) as z:
                bad = [k for k in keys if ".." in k or ":" in k or k.startswith("/")]
                if bad:
                    raise ValueError(f"unsafe names {bad[:3]}")
                z.extract(dst, targets=keys)
            miss = [k for k in keys if not (dst / k).exists()]
            if miss:
                raise FileNotFoundError(f"abc {c}: {len(miss)} files not in the archive, first {miss[:3]}")
            SS.log(f"extracted {len(keys)} files of ABC chunk {c} in {time.time() - t0:.0f} s")
            self.have.update({k: dst / k for k in keys})
    SS.Raw.prepare = local_prepare
    SS._local = True
    return SS


KEYS = ("area", "volume", "n_faces", "n_components", "closed", "sharp_edges", "sharp_length", "bbox_sorted")


def compare(rec, ref):
    """-> (bit-equal, largest relative difference) of a recomputed shape record to the released index. The area and the
    volume are sums over all triangles: another processor can round the 16th digit differently."""
    exact, rel = True, 0.0
    for k in KEYS:
        if k not in ref:
            continue
        a, b = np.atleast_1d(np.asarray(rec.get(k, np.nan), np.float64)), np.atleast_1d(np.asarray(ref[k], np.float64))
        exact &= bool(a.shape == b.shape and (a == b).all())
        rel = max(rel, float((np.abs(a - b) / np.maximum(np.abs(b), 1e-12)).max()) if a.shape == b.shape else np.inf)
    return exact, rel


def save_mesh(ds, member, mesh):
    """As scripts/joint/shapes_mesh_cache.py: V float32, F int32."""
    out = MESH / ds / f"{member}.npz"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f".{member}.{os.getpid()}.npz")
        np.savez(tmp, V=np.asarray(mesh[0], np.float32), F=np.asarray(mesh[1], np.int32))
        os.replace(tmp, out)


def write_registry():
    import re
    name, out, done = None, [], {}
    for line in OFFICIAL.read_text(encoding="utf8").split("\n"):
        m = re.match(r"^  ([a-z0-9_]+):\s*$", line)
        name = m.group(1) if m else name
        m = re.match(r"^(    source: )(\S+)(.*)$", line)
        if m and name in SETS:
            line = f"{m.group(1)}{(SRC / name).as_posix()}{m.group(3)}"
            done[name] = 1
        out.append(line)
    assert set(done) == set(SETS)
    SRC.mkdir(parents=True, exist_ok=True)
    REG.write_text("\n".join(out), encoding="utf8")
    from ariadne.joint.registry import load_registry
    a, b = load_registry(OFFICIAL), load_registry(REG)
    assert list(a) == list(b)
    for n in a:
        x, y = dict(a[n]), dict(b[n])
        x.pop("source"), y.pop("source")
        assert x == y, n
    log(f"{REG}: only the `source` of {', '.join(SETS)} differs from Ariadne's registry_new_shapes.yaml")


def run(args):
    """Ariadne's command line (python -m ariadne.joint.run) with the local registry."""
    if not REG.exists():
        write_registry()
    os.environ["JOINT_REGISTRY"] = str(REG)
    os.environ["JOINT_ROOT"] = str(ROOT)
    os.environ.pop("TMPDIR", None)
    from ariadne.joint.run import main
    return main(args)


def task(ds, t, n_tasks, limit, tmpdir):
    """One conversion task: Ariadne's converter; the checked mesh of every shape is compared with the index and kept."""
    idle()
    SS = sources()
    JC.no_patch_cache()
    ref = {int(s["member"]): s for s in index(ds)["shapes"]}
    check, stat = SS.check_member, dict(shapes=0, exact=0, largest=0.0, not_kept=[], differ=[])

    def checked(d, m, raw, meta):
        rec, mesh = check(d, m, raw, meta)
        stat["shapes"] += 1
        if mesh is None:
            stat["not_kept"].append((m["member"], rec.get("status")))
        else:
            e, r = compare(rec, ref[m["member"]])
            stat["exact"] += e
            stat["largest"] = max(stat["largest"], r)
            if r > 1e-12:
                stat["differ"].append((m["member"], r))
            save_mesh(d, m["member"], mesh)
        return rec, mesh
    SS.check_member = checked
    a = ["convert", "--dataset", ds, "--task", str(t), "--n-tasks", str(n_tasks), "--tmpdir", str(tmpdir)]
    if limit:
        a += ["--limit-units", str(limit), "--root", str(ROOT)]
    t0 = time.time()
    rc = run(a)
    stat["seconds"] = round(time.time() - t0, 1)
    d = ROOT / ds / "index_check"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"part_t{t:03d}.json").write_text(json.dumps(stat, default=str))
    log(f"{ds} task {t}: {json.dumps(stat, default=str)[:600]}")
    return rc or 0


def convert(ds, workers, tasks, n_tasks, limit, tmpdir):
    """All tasks, `workers` at a time, each in its own idle-priority process. Finished tasks are skipped."""
    n_tasks = n_tasks or {"abc": 96, "thingi10k": 32, "gso": 16}[ds]
    write_registry()
    todo = [t for t in (tasks if tasks is not None else range(n_tasks))
            if not (ROOT / ds / "index_check" / f"part_t{t:03d}.json").exists()]
    log(f"{ds}: {len(todo)} of {n_tasks} tasks to do, {workers} at a time")
    logs = SRC / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    live, bad = {}, []
    while todo or live:
        while todo and len(live) < workers:
            t = todo.pop(0)
            cmd = [sys.executable, "-I", "-X", "utf8", str(Path(__file__).resolve()), "task", ds, "--task", str(t),
                   "--n-tasks", str(n_tasks), "--limit-units", str(limit), "--tmpdir", str(tmpdir)]
            live[t] = subprocess.Popen(cmd, stdout=open(logs / f"{ds}_t{t:03d}.log", "w"), stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL)
        for t, p in list(live.items()):
            if p.poll() is not None:
                live.pop(t)
                log(f"{ds} task {t}: exit {p.returncode}, {len(todo)} waiting, {len(live)} running")
                if p.returncode:
                    bad.append(t)
        time.sleep(1)
    if bad:
        raise SystemExit(f"{ds}: tasks {bad} failed, see {logs}")
    log(f"{ds}: all tasks done; next: finalize {ds}")


def prove(ds, members, rand, seed):
    """Recompute Ariadne's stage-1 record of some shapes from the raw files and compare it with the released index."""
    SS = sources()
    ref = {int(s["member"]): s for s in index(ds)["shapes"]}
    sel = pick(ds, members, rand, seed, with_dropped=True)
    raw = SS.Raw(ds, SRC / f"tmp_prove_{os.getpid()}")
    raw.prepare(sel)
    meta = SS.thingi_meta() if ds == "thingi10k" else None
    n = 0
    for m in sel:
        t0 = time.time()
        rec, mesh = SS.check_member(ds, m, raw, meta)
        dt, r = time.time() - t0, ref.get(m["member"])
        if mesh is None or r is None:
            log(f"{ds} {m['member']}: status now {rec.get('status')}, in the index: {'kept' if r else 'not kept'}")
            n += mesh is None and r is None
            continue
        e, rel = compare(rec, r)
        n += rel < 1e-12
        log(f"{ds} {m['member']}: {'bit-equal' if e else 'EQUAL to rounding' if rel < 1e-12 else 'DIFFERENT'} "
            f"(largest relative difference {rel:.1e}); area {rec['area']!r} "
            f"index {r['area']!r}; volume {rec['volume']!r} index {r['volume']!r}; faces {rec['n_faces']} / {r['n_faces']}; "
            f"sharp edges {rec['sharp_edges']} / {r['sharp_edges']}; {dt:.1f} s")
    log(f"{ds}: {n} of {len(sel)} agree with the released index")


def pick(ds, members, rand, seed, with_dropped=False):
    sh = index(ds)["shapes"]
    by = {int(s["member"]): s for s in sh}
    if members:
        out = [by.get(m) for m in members]
        if with_dropped and ds == "thingi10k":
            out = [s or dict(member=m, key=f"npz/{m}.npz", chunk="npz") for s, m in zip(out, members)]
        if any(s is None for s in out):
            raise SystemExit(f"not in the released index: {[m for m, s in zip(members, out) if s is None]}")
    elif rand:
        out = [sh[i] for i in sorted(np.random.default_rng(seed).choice(len(sh), rand, replace=False))]
    else:
        out = sh
    return [dict(member=int(s["member"]), key=s["key"], chunk=s["chunk"]) for s in out]


def check(ds, n_items=20):
    """Counts of the finished set, index agreement of every shape, and the stored points against the stored meshes."""
    from ariadne.joint.format import JointDataset
    man = json.loads((ROOT / ds / "manifest.json").read_text())
    c = {s: v["n_items"] for s, v in man["splits"].items()}
    want = {"abc": 27239, "thingi10k": 10204, "gso": 3078}[ds]
    st = [json.loads(p.read_text()) for p in sorted((ROOT / ds / "index_check").glob("part_*.json"))]
    log(f"{ds}: items {c}, sum {sum(c.values())} (Ariadne {want}{', EQUAL' if sum(c.values()) == want else ', DIFFERENT'})")
    log(f"{ds}: shapes {sum(s['shapes'] for s in st)}, records bit-equal to the index {sum(s['exact'] for s in st)}, largest "
        f"relative difference {max(s['largest'] for s in st):.2e}, not kept {sum((s['not_kept'] for s in st), [])[:10]}, "
        f"more than 1e-12 apart {sum((s['differ'] for s in st), [])[:10]}")
    os.environ["JOINT_REGISTRY"] = str(REG)
    sys.path.insert(0, str(REPO / "scripts/joint"))
    from mesh_field import closest_on_triangles                            # Ariadne's exact point-triangle formula
    D = JointDataset(ds, root=str(ROOT))
    rng, dist, cos, n = np.random.default_rng(0), [], [], 0
    for sp in c:
        for i in rng.permutation(c[sp])[:n_items]:
            it, P = D.item(sp, int(i)), np.asarray(D.geometry(sp, int(i)).points, np.float64)
            N = np.asarray(it["values"], np.float64)
            N /= np.linalg.norm(N, axis=1, keepdims=True)
            z = np.load(MESH / ds / f"{int(it['member'])}.npz")
            T = z["V"].astype(np.float64)[z["F"]]
            lo, hi = T.min(1).T.copy() - 1e-6, T.max(1).T.copy() + 1e-6    # a point of a triangle lies in its box
            for j in rng.permutation(len(P))[:200]:
                m = np.arange(len(T))
                for k in range(3):
                    m = m[(lo[k][m] <= P[j, k]) & (P[j, k] <= hi[k][m])]
                if not len(m):
                    dist.append(np.inf)
                    cos.append(-1.0)
                    continue
                t = T[m]
                X, _ = closest_on_triangles(np.repeat(P[j][None], len(m), 0), t[:, 0], t[:, 1], t[:, 2])
                d = np.linalg.norm(X - P[j], axis=1)
                f = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
                f /= np.maximum(np.linalg.norm(f, axis=1), 1e-300)[:, None]
                dist.append(d.min())
                cos.append((f[d < d.min() + 1e-7] @ N[j]).max())
            n += 1
    log(f"{ds}: {n} items, {len(dist)} points: largest distance of a stored point to its mesh {max(dist):.1e} (longest side "
        f"= 1), largest angle between its stored normal and that triangle's {np.degrees(np.arccos(min(1, min(cos)))):.3f} deg, "
        f"angles above 0.2 deg: {int((np.array(cos) < np.cos(np.radians(0.2))).sum())}")


# ── normals of superwing and drivaernet (and a repack for the shape sets) ───────────────────────────────────────────────
def wing_corners(row):
    """Corner grid (129, 257, 3) of one wing; a byte range from the server when the file is not here (tests)."""
    f, n = SRC / "superwing/origingeom.npy", 3 * 129 * 257 * 8
    if f.exists():
        return np.load(f, mmap_mode="r")[row].transpose(1, 2, 0).astype(np.float64)
    with request(WINGS + "origingeom.npy", f"{128 + row * n}-{128 + row * n + n - 1}") as r:
        return np.frombuffer(r.read(), "<f8").reshape(3, 129, 257).transpose(1, 2, 0)


def cell_normals(C):
    """Outward unit normals of the grid's cells and the cells' centres; the sign comes from the wing's volume."""
    a, b, c, d = C[:-1, :-1], C[:-1, 1:], C[1:, 1:], C[1:, :-1]
    N, mid = np.cross(c - a, d - b).reshape(-1, 3), ((a + b + c + d) / 4).reshape(-1, 3)
    vol = ((mid - mid.mean(0)) * N).sum() / 6
    N *= np.sign(vol)
    return N / np.linalg.norm(N, axis=1, keepdims=True), mid, float(vol)


def read_vtk(path):
    """Points and polygons of a legacy VTK polygon file (ASCII 2.0 or binary 5.1). -> P (n, 3), offsets, corner ids"""
    b = Path(path).read_bytes()
    i = b.index(b"POINTS ")
    e = b.index(b"\n", i)
    n = int(b[i:e].split()[1])
    if b[:200].split(b"\n")[2].strip() == b"ASCII":
        q = b.index(b"POLYGONS ", e)
        P = np.array(b[e:q].split(), np.float32).reshape(n, 3)
        e = b.index(b"\n", q)
        m, size = (int(x) for x in b[q:e].split()[1:3])
        c = np.array(b[e:b.index(b"POINT_DATA", e)].split(), np.int64)     # "count id id id ..." per polygon
        assert len(c) == size
        cl, start, k = c.tolist(), np.empty(m, np.int64), 0
        for j in range(m):
            start[j] = k
            k += cl[k] + 1
        assert k == size
        keep = np.ones(size, bool)
        keep[start] = False
        return P, np.concatenate([[0], np.cumsum(c[start])]), c[keep]
    P = np.frombuffer(b, ">f4", 3 * n, e + 1).reshape(n, 3).astype(np.float32)
    i = b.index(b"POLYGONS ", e + 12 * n)
    no, nc = (int(x) for x in b[i:b.index(b"\n", i)].split()[1:3])
    i = b.index(b"OFFSETS vtktypeint64\n", i) + 21
    off = np.frombuffer(b, ">i8", no, i).astype(np.int64)
    i = b.index(b"CONNECTIVITY vtktypeint64\n", i + 8 * no) + 26
    return P, off, np.frombuffer(b, ">i8", nc, i).astype(np.int64)


def polygon_normals(P, off, con):
    """Outward unit normals at the points: area-weighted mean of the touching polygons. The files wind the two halves of
    a car oppositely, so the winding is first made consistent across the shared edges; each closed body (car, wheels) is
    then turned to positive volume. -> normals, facts"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    P = P.astype(np.float64)
    X, cnt = P - P.mean(0), np.diff(off)
    M, f = len(cnt), np.repeat(np.arange(len(cnt)), cnt)
    nxt = np.arange(len(con)) + 1
    nxt[off[1:] - 1] = off[:-1]
    a, b = con, con[nxt]
    key = np.minimum(a, b) * len(P) + np.maximum(a, b)
    o = np.argsort(key, kind="stable")
    first, count = np.unique(key[o], return_index=True, return_counts=True)[1:]
    two = first[count == 2]            # only edges of exactly 2 polygons say how two windings belong together; with the
    i, j = o[two], o[two + 1]          # edges of 3 or more linked as well, 10 of the 650 cars came out inside out
    same, fi, fj = (a[i] < b[i]) == (a[j] < b[j]), f[i], f[j]              # same direction = the two are wound oppositely
    r, c = np.concatenate([fi, fi + M]), np.concatenate([fj + M * same, fj + M * (~same)])
    n, lab = connected_components(coo_matrix((np.ones(len(r), np.int8), (r, c)), (2 * M, 2 * M)), directed=False)
    cr = np.cross(X[a], X[b]) / 2
    fa = np.stack([np.bincount(f, cr[:, k], M) for k in range(3)], 1)
    mid = np.stack([np.bincount(f, X[a][:, k], M) for k in range(3)], 1) / cnt[:, None]
    v = (mid * fa).sum(1) / 3
    vol = np.bincount(lab, np.concatenate([v, -v]), n)
    fa[vol[lab[:M]] < 0] *= -1
    w = np.repeat(fa, cnt, 0)
    N = np.stack([np.bincount(con, w[:, k], len(P)) for k in range(3)], 1)
    ln = np.linalg.norm(N, axis=1)
    fact = dict(bodies=n // 2, not_orientable=int((lab[:M] == lab[M:]).sum()), volume=float(vol[vol > 0].sum()),
                open_edges=int((np.unique(key, return_counts=True)[1] == 1).sum()), zero_normals=int((ln == 0).sum()))
    zero, ok = np.flatnonzero(ln == 0), np.flatnonzero(ln > 0)            # corners of polygons without area only
    if len(zero):
        from scipy.spatial import cKDTree
        k = ok[cKDTree(P[ok]).query(P[zero])[1]]                           # they take the normal of the nearest point
        N[zero], ln[zero] = N[k], ln[k]
    N = N / ln[:, None]
    fact["outer_part"] = 0.0                  # the test of outer_reversed for every part of 100 polygons or more
    of = np.repeat(lab[:M], cnt)
    for c in np.flatnonzero(np.bincount(lab[:M]) >= 100):
        q = np.unique(con[of == c])
        fact["outer_part"] = max(fact["outer_part"], outer_reversed(P[q], N[q]))
    return N, fact


def outer_reversed(P, N, n=500):
    """A test that does not use the mesh: the outermost point in a direction d has a normal with n.d > 0. -> share that has not"""
    d = np.random.default_rng(0).standard_normal((n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    i = np.array([np.argmax(P @ x) for x in d])
    return float((np.einsum("ij,ij->i", N[i], d) < 0).mean())


def car(job):
    """One car of our set: normals in the order of its stored points."""
    from scipy.spatial import cKDTree
    sp, i = job
    D = joint("drivaernet")
    tag, Q = D.item(sp, i)["tag"].replace("drivaernet_", ""), np.asarray(D.geometry(sp, i).points, np.float32)
    src = [c / f"{tag}.vtk" for c in CARS if (c / f"{tag}.vtk").exists()]
    if not src:
        return i, tag, None, None
    P, off, con = read_vtk(src[0])
    N, fact = polygon_normals(P, off, con)
    d, j = cKDTree(P).query(Q)
    fact.update(points=len(P), one_to_one=len(P) == len(Q) and len(np.unique(j)) == len(P), largest=float(d.max()),
                outer=outer_reversed(Q.astype(np.float64), N[j]))
    return i, tag, N[j].astype(np.float16), fact


def car_normals(splits, limit, workers):
    from multiprocessing import Pool
    out = MESH / "normals"
    out.mkdir(parents=True, exist_ok=True)
    for sp in splits:
        n, t0 = joint("drivaernet").n_items(sp), time.time()
        n = min(limit or n, n)
        with Pool(workers) as pool:
            res = pool.map(car, [(sp, i) for i in range(n)], chunksize=1)
        lack = [r[1] for r in res if r[2] is None]
        F = [r[3] for r in res if r[3]]
        equal = [x["one_to_one"] and x["largest"] == 0 for x in F]
        odd = [(r[1], r[3]) for r in res if r[3] and not (r[3]["one_to_one"] and r[3]["largest"] == 0
                                                          and r[3]["not_orientable"] == 0 and r[3]["zero_normals"] < 20)]
        log(f"drivaernet {sp}: {len(F)} of {n} cars, {sum(x['points'] for x in F):,} points, {time.time() - t0:.0f} s; "
            f"points bit-equal to our items: {sum(equal)} of {len(F)}; bodies per car {sorted({x['bodies'] for x in F})}, "
            f"volume {min((x['volume'] for x in F), default=0):.2f}..{max((x['volume'] for x in F), default=0):.2f} m3, open "
            f"edges up to {max((x['open_edges'] for x in F), default=0)}, points without a direction of their own "
            f"{sum(x['zero_normals'] for x in F)}; to look at {len(odd)}: {odd[:4]}")
        if lack:
            log(f"drivaernet {sp}: surface file missing for {len(lack)} cars (run `fetch drivaernet`): {lack[:5]}")
            if not limit:
                continue                                                   # a full file only when every car is there
        bad = [(r[1], round(r[3]["outer"], 4), round(r[3]["outer_part"], 4), r[3]["not_orientable"]) for r in res
               if r[3] and (r[3]["outer"] > 0.03 or r[3]["outer_part"] > 0.2 or r[3]["not_orientable"])]
        log(f"drivaernet {sp}: outermost points with a reversed normal, largest share of a car {max(x['outer'] for x in F):.4f}, "
            f"of a part {max(x['outer_part'] for x in F):.4f} (sharp edges give a few percent, an inside-out part about 0.9); "
            f"cars with a wrong part or not orientable: {len(bad)} {bad[:12]}")
        if bad:
            raise SystemExit(f"drivaernet {sp}: normals of {len(bad)} cars are wrong, nothing written")
        got = [r[2] for r in res if r[2] is not None]
        tag = "" if not limit else "_test"
        np.save(out / f"drivaernet_{sp}_normals{tag}.npy", np.concatenate(got))
        np.save(out / f"drivaernet_{sp}_ptr{tag}.npy", np.concatenate([[0], np.cumsum([len(x) for x in got])]).astype(np.int64))


def normals(ds, splits, limit):
    """<MESH>/normals/<ds>_<split>_normals.npy (M, 3) float16 + _ptr.npy, the layout of heightfield_normals_cache.py."""
    if ds in SETS:
        os.environ["JOINT_REGISTRY"] = str(REG)
    D, out = joint(ds), MESH / "normals"
    out.mkdir(parents=True, exist_ok=True)
    for sp in splits:
        n = D.n_items(sp) if not limit else min(limit, D.n_items(sp))
        res, t0, off, sign = [], time.time(), 0.0, []
        for i in range(n):
            it = D.item(sp, i)
            if ds in SETS:
                N = np.asarray(it["values"], np.float64)
                N /= np.linalg.norm(N, axis=1, keepdims=True)
            else:
                wing = int(np.load(SRC / "superwing/index.npy", mmap_mode="r")[int(it["member"]), 0])
                N, mid, v = cell_normals(wing_corners(wing))
                off = max(off, float(np.abs(mid - D.geometry(sp, i).points).max()))
                if off > 1e-6:
                    raise SystemExit(f"{ds} {sp} {i}: our points are not the cell centres of wing {wing} ({off:.1e})")
                sign.append(v > 0)
            res.append(N.astype(np.float16))
        ptr = np.concatenate([[0], np.cumsum([len(x) for x in res])]).astype(np.int64)
        tag = "" if not limit else "_test"
        np.save(out / f"{ds}_{sp}_normals{tag}.npy", np.concatenate(res))
        np.save(out / f"{ds}_{sp}_ptr{tag}.npy", ptr)
        more = f"; cell centres equal our points to {off:.1e}, {sum(sign)} of {n} grids wound outward" if sign else ""
        log(f"{ds} {sp}: {n} items, {ptr[-1]:,} points, {time.time() - t0:.0f} s{more}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd")
    ap.add_argument("ds", nargs="?")
    ap.add_argument("--members", type=int, nargs="*")
    ap.add_argument("--random", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunks", nargs="*")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tasks", type=int, nargs="*")
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--n-tasks", type=int, default=0)
    ap.add_argument("--limit-units", type=int, default=0)
    ap.add_argument("--allow-missing", action="store_true", help="finalize a part of the tasks (tests only)")
    ap.add_argument("--splits", nargs="*", default=["train", "val", "test"])
    ap.add_argument("--tmpdir", default=str(SRC / "tmp"))
    a = ap.parse_args()
    if a.cmd in ("check", "normals"):
        idle()
    if a.cmd == "fetch" and a.ds == "drivaernet":
        fetch_cars(a.limit_units)
    elif a.cmd == "fetch" and a.ds == "superwing":
        for f, (size, sha) in WING_FILES.items():
            if f == "index.npy" or not a.limit_units:
                download(WINGS + f, SRC / "superwing" / f, size, sha, "sha256")
    elif a.cmd == "fetch":
        sel = pick(a.ds, a.members, a.random, a.seed, a.ds == "thingi10k")
        if a.ds == "gso":
            fetch_gso(sel, a.workers)
        elif a.ds == "thingi10k":
            fetch_thingi(sel, not (a.members or a.random))
        else:
            fetch_abc(a.chunks, a.wait)
    elif a.cmd == "registry":
        write_registry()
    elif a.cmd == "prove":
        prove(a.ds, a.members, a.random, a.seed)
    elif a.cmd == "convert":
        Path(a.tmpdir).mkdir(parents=True, exist_ok=True)
        convert(a.ds, a.workers, a.tasks, a.n_tasks, a.limit_units, a.tmpdir)
    elif a.cmd == "task":
        sys.exit(task(a.ds, a.task, a.n_tasks, a.limit_units, a.tmpdir))
    elif a.cmd in ("plan", "finalize"):
        sys.exit(run([a.cmd, "--dataset", a.ds] + (["--allow-missing"] if a.allow_missing else [])))
    elif a.cmd == "check":
        check(a.ds)
    elif a.cmd == "slim":
        JC.slim(a.ds)
    elif a.cmd == "normals" and a.ds == "drivaernet":
        car_normals(a.splits, a.limit_units, a.workers)
    elif a.cmd == "normals":
        normals(a.ds, a.splits, a.limit_units)
    else:
        ap.error(f"unknown command {a.cmd}")


if __name__ == "__main__":
    main()
