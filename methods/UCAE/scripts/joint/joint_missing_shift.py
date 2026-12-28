"""shift_crash (training set) and shift_pump (held-out set) of Ariadne from the gated Hugging Face sets of Luminary.

ACCESS FIRST. luminary-shift/SHIFT-Crash and luminary-shift/Pump are gated: the authors approve each request by hand
(licence CC BY-NC 4.0). Log in on huggingface.co, open the two pages, press "Agree and access repository", wait for the
approval, then run `hf auth login` once on this PC. This script never asks for, prints or stores a token: huggingface_hub
uses the standard login. The small sets SHIFT-Crash-sample and Pump-sample are approved at once: use them first (--sample).

Ariadne read converted files (VTKHDF per crash case, HDF5 per pump sample). The public sets hold merged_surfaces.vtp
files, so each needed file is downloaded, checked (sha256), rewritten into the layout that Ariadne's converter reads,
and deleted (--keep keeps it). Points, order and float32 values are those of the VTP file.

  python -I -X utf8 joint_missing_shift.py plan    shift_crash            # needed cases and bytes (no login needed)
  python -I -X utf8 joint_missing_shift.py access  shift_crash            # may this login read the files?
  python -I -X utf8 joint_missing_shift.py peek    shift_crash --sample   # array names and ranges of one file
  python -I -X utf8 joint_missing_shift.py fetch   shift_crash [--sample] [--limit N] [--workers 2]   # can be restarted
  python -I -X utf8 joint_missing_shift.py convert shift_crash [--sample | --partial]   # Ariadne's converter, SAME check, slim
--sample / --partial work in <JOINT_RAW>/<set>_proto and never touch the full set. JOINT_RAW, JOINT_ROOT, JOINT_SLIM,
ARIADNE_REPO and JOINT_DEPS work as in joint_convert.py.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import joint_convert as C                                    # noqa: E402

SETS = {
    "shift_crash": dict(repo="luminary-shift/SHIFT-Crash", rev="6faa776f7e363ce39d43eb8dc8b0d9c7d0c83049", n=5183,
                        pat=r"yaris_x(\d+)/merged_surfaces\.vtp$", out="{:05d}.vtkhdf"),
    "shift_pump": dict(repo="luminary-shift/Pump", rev="b5b493ccfcbd68d4c9d977d6335a2700889dec4c", n=5646,
                       pat=r"sample_(\d+)/merged_surfaces\.vtp$", out="luminary_pump_sample_{:06d}.h5"),
}
CRASH_NODES, CRASH_FRAMES = 376593, 13                       # weights/config.json mean_points; frames 0, 10, ..., 120 ms


def entry(name):
    sys.path[:0] = [p for p in [str(C.REPO)] + C.DEPS if p not in sys.path]
    from ariadne.joint.registry import load_registry
    return load_registry(C.OFFICIAL)[name]


# ---------- which files ----------
def listing(name, sample=False):
    """{case id: [path, bytes, sha256]} from the public file list (kept on disk; asked without any login)."""
    s = SETS[name]
    f = C.RAW / f"{name}_src" / ("listing_sample.json" if sample else "listing.json")
    if not f.exists():
        from huggingface_hub import HfApi
        r = {}
        for x in HfApi().list_repo_tree(s["repo"] + ("-sample" if sample else ""), repo_type="dataset", recursive=True,
                                        revision=None if sample else s["rev"], token=False):
            m = re.search(s["pat"], x.path)
            if m:
                r[int(m[1])] = [x.path, x.size, x.lfs.sha256]
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(r))
    r = {int(k): v for k, v in json.loads(f.read_text()).items()}
    assert sample or len(r) == s["n"], f"{len(r)} cases, expected {s['n']}: the seeded split depends on this number"
    return r


def selected(name):
    """{split: (case ids, frames)} with Ariadne's own split code over ALL case ids."""
    from ariadne.joint.run import ConverterBase
    e = entry(name)
    cb = ConverterBase(e, None, source_path="-")
    mem = cb.split_members(ids=np.array(sorted(listing(name))))
    return {s: ([int(i) for i in m], [int(t) for t in cb.times(s, CRASH_FRAMES)] if name == "shift_crash" else [])
            for s, m in mem.items()}


def plan(name):
    li, tot = listing(name), 0
    have = listing(name, True)
    for s, (ids, ts) in selected(name).items():
        b = sum(li[i][1] for i in ids)
        tot += b
        same = [i for i in ids if i in have]
        ok = all(have[i][2] == li[i][2] for i in same)
        print(f"{name} {s:5s} {len(ids)} cases, frames {ts}, {b / 1e9:.2f} GB, first {ids[:5]}; also in the sample set: "
              f"{same} {'(identical files)' if ok else '(DIFFERENT files)'}")
    print(f"{name}: {tot} bytes, {tot / 8.7e6 / 3600:.2f} h at 8.7 MB/s")


def access(name, sample=False):
    from huggingface_hub import auth_check
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    repo = SETS[name]["repo"] + ("-sample" if sample else "")
    try:
        auth_check(repo, repo_type="dataset")
    except (GatedRepoError, RepositoryNotFoundError) as e:
        raise SystemExit(f"NO ACCESS to {repo} ({type(e).__name__}).\n1. log in on huggingface.co and open "
                         f"https://huggingface.co/datasets/{repo}\n2. press 'Agree and access repository' (shares user name "
                         f"and e-mail with Luminary; {'approved at once' if sample else 'approved by hand, wait for it'})\n"
                         "3. run `hf auth login` once on this PC, then start this command again")
    print(f"access to {repo}: yes", flush=True)


# ---------- one VTP file -> one file in Ariadne's layout ----------
def vtp_reader(path):
    from vtkmodules.vtkIOXML import vtkXMLPolyDataReader
    r = vtkXMLPolyDataReader()
    r.SetFileName(str(path))
    r.UpdateInformation()
    return r


def read_vtp(path, names=None):
    """-> points (N, 3), {point array: values}; only the arrays in names are read (None: all)."""
    from vtkmodules.util.numpy_support import vtk_to_numpy
    r = vtp_reader(path)
    sel = r.GetPointDataArraySelection()
    r.GetCellDataArraySelection().DisableAllArrays()
    have = [sel.GetArrayName(k) for k in range(sel.GetNumberOfArrays())]
    if names is not None:
        lack = [x for x in names if x not in have]
        if lack:
            raise SystemExit(f"{path}: point arrays {lack} are missing; the file has {have}")
        sel.DisableAllArrays()
        for x in names:
            sel.EnableArray(x)
    r.Update()
    o = r.GetOutput()
    pd = o.GetPointData()
    return (np.array(vtk_to_numpy(o.GetPoints().GetData())),
            {x: np.array(vtk_to_numpy(pd.GetArray(x))) for x in (have if names is None else names)})


def peek(path):
    r = vtp_reader(path)
    c = r.GetCellDataArraySelection()
    print("cell arrays:", [c.GetArrayName(k) for k in range(c.GetNumberOfArrays())])
    p, a = read_vtp(path)
    print(f"points {p.shape} {p.dtype}, from {p.min(0)} to {p.max(0)}")
    for k, v in a.items():
        print(f"  {k:40s} {str(v.shape):14s} {v.dtype}  {np.nanmin(v):.6g} .. {np.nanmax(v):.6g}  "
              f"mean {np.nanmean(v):.6g}  zeros {np.mean(v == 0):.3f}")


def crash_file(vtp, out, frames):
    """The VTKHDF layout that vtkhdf.MultiFileConverter reads: static reference Points + 13 frames of point data. Only
    the needed frames are filled (the others are NaN and take no space)."""
    fr = sorted({0, CRASH_FRAMES - 1} | set(frames))
    key = {"u": "displacement", "stress_vm": "stress_vm", "effective_plastic_strain": "effective_plastic_strain",
           "thickness": "thickness"}
    need = {(f, t): f"{k}_t{t * 0.01:.3f}" for f, k in key.items() for t in fr if t or f in ("u", "thickness")}
    pts, a = read_vtp(vtp, list(need.values()))
    N = len(pts)
    if N != CRASH_NODES:
        raise SystemExit(f"{vtp}: {N} nodes, Ariadne has {CRASH_NODES} in every item")
    size = float(np.ptp(pts, 0).max())
    if not 3000 < size < 6000:
        raise SystemExit(f"{vtp}: the car is {size:.4g} long, expected 3000-6000 mm")
    # Ariadne's stress is in MPa (released center 12.33, largest value 2491); the card of the public set says Pa
    q = max(float(np.percentile(a[need["stress_vm", t]], 99)) for t in fr if t)
    fac = 1e-6 if q > 1e4 else 1.0
    tmp = Path(str(out) + ".partial")
    with h5py.File(tmp, "w", libver="latest") as h:
        g = h.create_group("VTKHDF")
        g["Points"], g["NumberOfPoints"] = pts, np.full(CRASH_FRAMES, N, np.int64)
        s = g.create_group("Steps")
        s.attrs["NSteps"] = CRASH_FRAMES
        s["PointOffsets"], s["Values"] = np.zeros(CRASH_FRAMES, np.int64), np.arange(CRASH_FRAMES) * 0.01
        for f in ("u_0", "u_1", "u_2", "stress_vm", "effective_plastic_strain", "thickness"):
            d = g.create_dataset(f"PointData/{f}", (CRASH_FRAMES * N,), "f4", chunks=(N,), fillvalue=np.nan)
            s[f"PointDataOffsets/{f}"] = np.arange(CRASH_FRAMES, dtype=np.int64) * N
            for t in fr:
                if f[:2] == "u_":
                    v = a[need["u", t]][:, int(f[2])]
                elif (f, t) in need:
                    v = a[need[f, t]]
                    v = (v.astype(np.float64) * fac) if f == "stress_vm" and fac != 1 else v
                else:
                    v = np.zeros(N, np.float32)              # stress and strain are not defined at t = 0; never used
                d[t * N:(t + 1) * N] = v
        h.attrs["vtp"], h.attrs["stress_factor"] = Path(vtp).parent.name, fac
    os.replace(tmp, out)
    return f"{N} nodes, stress p99 {q:.4g} in the file, factor {fac:g}"


def pump_file(vtp, out, frames=None):
    """The HDF5 layout that h5_schema.py reads for shift_pump."""
    from vtkmodules.vtkCommonDataModel import vtkDataObject  # noqa: F401  (registers the output type)
    pts, a = read_vtp(vtp)
    p = [k for k, v in a.items() if v.ndim == 1 and "press" in k.lower() and not re.search("total|coef|stagn", k.lower())]
    w = [k for k, v in a.items() if v.ndim == 2 and v.shape[1] == 3 and "shear" in k.lower()]
    if len(p) != 1 or len(w) != 1:
        raise SystemExit(f"{vtp}: cannot choose pressure {p} / wall shear stress {w} among the point arrays "
                         f"{ {k: v.shape for k, v in a.items()} }")
    p, w = a[p[0]], a[w[0]]
    tmp = Path(str(out) + ".partial")
    with h5py.File(tmp, "w", libver="latest") as h:
        h["surface/pressure"] = p.astype(np.float32)
        for k, c in enumerate("xyz"):
            h[f"geometry/surface_points_{c}"] = pts[:, k].astype(np.float32)
            h[f"surface/wall_shear_stress_{c}"] = w[:, k].astype(np.float32)
        h.attrs["vtp"] = Path(vtp).parent.name
    os.replace(tmp, out)
    # registry: pressure -9.8e5 .. 1.6e6 Pa, WSS +-2.8e4 Pa, about 29 % of the points have WSS exactly 0
    return f"{len(pts)} points, p {p.min():.4g}..{p.max():.4g}, |wss| {np.abs(w).max():.4g}, zero {np.mean((w == 0).all(1)):.2f}"


# ---------- folder ----------
def dirs(name, proto):
    if not proto:
        return C.RAW / f"{name}_src", C.RAW / name
    d = C.RAW / f"{name}_proto"
    return d / "src", d / "raw"


def real(p):
    """Converted from a VTP file (True), or missing / only a placeholder (False)."""
    if not p.exists() or p.stat().st_size == 0:
        return False
    with h5py.File(p, "r") as h:
        return "vtp" in h.attrs


def placeholders(name, raw, skip):
    """Ariadne's split is computed from the file names of ALL cases, so the cases we do not need get empty files. The
    crash converter also opens the excluded cases (names of the point data) and the first case (its layout)."""
    raw.mkdir(parents=True, exist_ok=True)
    ids = sorted(listing(name))
    ex = [int(x) for x in entry(name)["split"].get("exclude") or []]
    for i in ids:
        p = raw / SETS[name]["out"].format(i)
        if i in skip or p.exists():
            continue
        if name == "shift_crash" and (i in ex or i == ids[0]):
            with h5py.File(p, "w", libver="latest") as h:
                g = h.create_group("VTKHDF")
                g["Points"], g["NumberOfPoints"] = np.zeros((1, 3), "f4"), np.ones(CRASH_FRAMES, np.int64)
                s = g.create_group("Steps")
                s.attrs["NSteps"] = CRASH_FRAMES
                s["PointOffsets"] = np.zeros(CRASH_FRAMES, np.int64)
                for f in ("u_0", "u_1", "u_2", "stress_vm", "effective_plastic_strain", "thickness"):
                    g[f"PointData/{f}"] = np.zeros(CRASH_FRAMES, "f4")
                    s[f"PointDataOffsets/{f}"] = np.arange(CRASH_FRAMES)
                h.attrs["placeholder"] = "not a simulation"
        else:
            p.touch()


def fetch(name, sample, limit, workers, keep):
    from huggingface_hub import hf_hub_download
    s, li = SETS[name], listing(name, sample)
    src, raw = dirs(name, sample or limit)
    raw.mkdir(parents=True, exist_ok=True)
    todo = [(i, ts) for sp in ("test", "val", "calib", "train") for ids, ts in [selected(name).get(sp, ([], []))]
            for i in ids if i in li][:limit or None]
    todo = [(i, ts) for i, ts in todo if not real(raw / s["out"].format(i))]
    print(f"[{name}] {len(todo)} files to fetch, {sum(li[i][1] for i, _ in todo) / 1e9:.1f} GB", flush=True)
    if not todo:
        return
    access(name, sample)

    def get(i):
        p = Path(hf_hub_download(s["repo"] + ("-sample" if sample else ""), li[i][0], repo_type="dataset", local_dir=src,
                                 revision=None if sample else s["rev"]))
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
        if h.hexdigest() != li[i][2]:
            p.unlink()
            raise SystemExit(f"{p}: wrong sha256, removed; start again")
        return p
    make = crash_file if name == "shift_crash" else pump_file
    with ThreadPoolExecutor(workers) as ex:                  # few files ahead: the VTP files do not pile up
        for a in range(0, len(todo), 2 * workers):
            part = todo[a:a + 2 * workers]
            for (i, ts), p in zip(part, ex.map(get, [i for i, _ in part])):
                say = make(p, raw / s["out"].format(i), ts)
                if not keep:
                    p.unlink()
                print(f"[{name}] {a + 1}+/{len(todo)} case {i}: {say}", flush=True)


def convert(name, proto):
    src, raw = dirs(name, proto)
    sel = sorted({i for ids, _ in selected(name).values() for i in ids})
    ok = [i for i in sel if real(raw / SETS[name]["out"].format(i))]
    if not proto and len(ok) < len(sel):
        raise SystemExit(f"[{name}] {len(sel) - len(ok)} of {len(sel)} files are missing: run fetch again")
    if not ok:
        raise SystemExit(f"[{name}] no files in {raw}")
    placeholders(name, raw, set(ok))
    C.LOCAL, C.REG = {name: raw}, raw.parent / f"registry_{name}.yaml"
    if proto:
        C.ROOT, C.SLIM = raw.parent / "joint", raw.parent / "slim"
    C.write_registry()
    os.environ["JOINT_REGISTRY"], os.environ["JOINT_ROOT"] = str(C.REG), str(C.ROOT)
    os.environ.pop("TMPDIR", None)
    C.no_patch_cache()
    import ariadne.joint.run as R
    if proto:                                                # only the cases that are here; ids and frames stay the same
        cls = R.ConverterBase                                # the reader classes inherit split_members from it
        full = cls.split_members
        cls.split_members = lambda self, **k: {s: np.array([m for m in ms if int(m) in set(ok)], np.int64)
                                               for s, ms in full(self, **k).items()}
    print(f"[{name}] {len(ok)} of {len(sel)} selected cases", flush=True)
    if R.main(["convert", "--dataset", name, "--task", "0", "--n-tasks", "1"]):
        raise SystemExit("convert failed")
    if proto:
        ranges(name, raw, ok)
        return
    norm = C.ROOT.parent / f"{name}_norm.json"               # Ariadne's released center and scale
    tool = [sys.executable, "-I", "-X", "utf8", str(Path(__file__).with_name("joint_norm.py"))]
    arg = []
    if name == "shift_crash":                                # config.json has no record for the held-out pump set
        subprocess.run(tool + ["write", str(norm)], check=True)
        arg = ["--norm-from", str(norm)]
    if R.main(["finalize", "--dataset", name] + arg):
        raise SystemExit("finalize failed")
    if name == "shift_crash":
        subprocess.run(tool + ["compare", str(C.ROOT), name], check=True)
    C.slim(name)


def ranges(name, raw, ok):
    """A few cases cannot give the SAME check: their |z| must stay below the largest |z| of the whole training set."""
    rec = json.loads((C.REPO / "weights/config.json").read_text())["transforms"].get(name)
    if rec is None:
        print(f"[{name}] no released record for this held-out set; compare with the ranges in the registry")
        return
    e, top = entry(name), {}
    tr, ts = selected(name)["train"]
    for i in [i for i in ok if i in tr] or ok:
        with h5py.File(raw / SETS[name]["out"].format(i), "r") as h:
            for f in e["fields"]:
                d = h["VTKHDF/PointData"][e["field_map"].get(f, f)]
                N = d.shape[0] // CRASH_FRAMES
                x = np.stack([d[t * N:(t + 1) * N] for t in ts if t in (6, 12) or i in tr]).astype(np.float64)
                r = rec["fields"][f]
                top[f] = max(top.get(f, 0), np.abs(x - r["center"]).max() / r["scale"])
    for f, z in top.items():
        r = rec["fields"][f]["zmax"]
        print(f"[{name}] {f:26s} largest |z| {z:.6g}, released {r:.6g}: {'below' if z < r * (1 + 1e-6) else 'ABOVE'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "access", "peek", "fetch", "convert"])
    ap.add_argument("name", choices=list(SETS))
    ap.add_argument("--sample", action="store_true", help="the small set that is approved at once")
    ap.add_argument("--partial", action="store_true", help="convert: the cases fetched with --limit")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--keep", action="store_true", help="keep the VTP files")
    ap.add_argument("--file", help="peek: a VTP file that is already here")
    a = ap.parse_args()
    entry(a.name)
    if a.cmd == "plan":
        plan(a.name)
    elif a.cmd == "access":
        access(a.name, a.sample)
    elif a.cmd == "peek":
        if not a.file:
            access(a.name, a.sample)
            from huggingface_hub import hf_hub_download
            li = listing(a.name, a.sample)
            a.file = hf_hub_download(SETS[a.name]["repo"] + ("-sample" if a.sample else ""), li[min(li)][0],
                                     repo_type="dataset", local_dir=dirs(a.name, a.sample)[0])
        peek(a.file)
    elif a.cmd == "fetch":
        fetch(a.name, a.sample, a.limit, a.workers, a.keep)
    else:
        convert(a.name, a.sample or a.partial)
