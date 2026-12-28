"""Run Ariadne's own converters (dataset/foundation_model/_ariadne_repo, ariadne.joint.run) on the locally downloaded raw files.

The registry (splits, subsamples, statistics, encodings) is the official one; only the `source:` paths are replaced.
The official repository is not modified.

  python -I -X utf8 joint_convert.py registry                         # write the registry copy with local paths
  python -I -X utf8 joint_convert.py rigno awa2d_csin                 # RIGNO .nc -> the VTKHDF layout of the reader
  python -I -X utf8 joint_convert.py plan     --dataset riemann2d
  python -I -X utf8 joint_convert.py convert  --dataset riemann2d --task 0 --n-tasks 4
  python -I -X utf8 joint_convert.py finalize --dataset riemann2d
  python -I -X utf8 joint_convert.py check riemann2d ...              # manifests vs the counts of the paper
  python -I -X utf8 joint_convert.py slim riemann2d ...               # copy without Ariadne's patch caches, plus l1 = mean |x|
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ["ARIADNE_REPO"] if "ARIADNE_REPO" in os.environ else HERE.parents[3] / "dataset/foundation_model/_ariadne_repo")
DEPS = [os.environ[k] for k in ["JOINT_DEPS"] if k in os.environ]
RAW = Path(os.environ.get("JOINT_RAW", "G:/CAE_datasets/ariadne_raw"))
ROOT = Path(os.environ.get("JOINT_ROOT", "G:/CAE_datasets/ariadne_joint"))
SLIM = Path(os.environ.get("JOINT_SLIM", "G:/CAE_datasets/ariadne_slim"))
REG = RAW / "registry_local.yaml"
OFFICIAL = REPO / "ariadne" / "joint" / "registry.yaml"

# only datasets whose raw files are here; the others keep the placeholder path of the official file
LOCAL = {
    "riemann2d": RAW / "riemann2d/CEU_2D_RiemannCurvedLowRes.nc",
    "ieu2d_gauss": RAW / "ieu2d_gauss/IEU_2D_Gauss.nc",
    "awa2d_layer": RAW / "awa2d_layer/AWA_2D_Layer.nc",
    "pdebench_cns2d": RAW / "pdebench_cns2d/2D_CFD_Rand_M1.0_Eta0.01_Zeta0.01_periodic_128_Train.hdf5",
    "awa2d_csin": RAW / "awa2d_csin/AWA_2D_C-Sin.vtkhdf",
    "hea2d_lsin": RAW / "hea2d_lsin/HEA_2D_L-Sin.vtkhdf",
    "gaot_naca2412": RAW / "gaot_naca2412/NACA2412.nc",
    "olbc_sqh_linear": Path("D:/CAE_datasets_raw/ariadne_olbc_links"),
    "olbc_sqh_rubber": Path("D:/CAE_datasets_raw/ariadne_olbc_links"),
    "airfrans": RAW / "airfrans/Dataset",
    "shear3d": RAW / "shear3d/IEU_3D_CylindricalShearFlowLowRes.nc",
    "gencfd_tg3d": RAW / "gencfd_tg3d/IEU_3D_TaylorGreenLowRes.nc",
    "gencfd_cloudshock3d": RAW / "gencfd_cloudshock3d/CEU_3D_Cloudshock.nc",
    "well_tgc64": RAW / "well_tgc64/turbulence_gravity_cooling_3D.nc",
    "nasa_crm": RAW / "nasa_crm",
    "drivaernet": RAW / "drivaernet",
    "superwing": RAW / "superwing",
    "emmi_wing_surf": RAW / "emmi_wing",
    "emmi_wing_vol": RAW / "emmi_wing",
}


def write_registry():
    name, out, done = None, [], {}
    for line in OFFICIAL.read_text(encoding="utf8").split("\n"):
        m = re.match(r"^  ([a-z0-9_]+):\s*$", line)
        if m:
            name = m.group(1)
        m = re.match(r"^(    source: )(\S+)(.*)$", line)
        if m and name in LOCAL:
            assert name not in done
            line = f"{m.group(1)}{LOCAL[name].as_posix()}{m.group(3)}"
            done[name] = m.group(2)
        out.append(line)
    assert set(done) == set(LOCAL), set(LOCAL) - set(done)
    REG.write_text("\n".join(out), encoding="utf8")
    sys.path[:0] = [str(REPO)] + DEPS
    from ariadne.joint.registry import load_registry
    a, b = load_registry(OFFICIAL), load_registry(REG)
    for n in a:                                             # nothing but the path may differ
        x, y = dict(a[n]), dict(b[n])
        x.pop("source"), y.pop("source")
        assert x == y, n
    print(f"{REG}: {len(done)} of {len(list(a))} sources set, all other keys equal to the official registry")


def local_superwing_index():
    """The official index file (one row of attributes per sample) names the authors' folder and is refused for any other
    folder. It holds for the local copy too: the sample numbers are the rows of the public files (joint_fetch_hf.py)."""
    from ariadne.joint.converters import h5_schema as H
    orig = H.superwing_index

    def index(src, build=False, workers=8):
        if build or str(src) != LOCAL["superwing"].as_posix():
            return orig(src, build, workers)
        return H._read_gz_json(H._index_path("superwing", "attrs.json.gz"))["attrs"]
    H.superwing_index = index


def slot(n):
    """Shared server: wait until fewer than n converter processes run (over all datasets), then hold a slot until exit."""
    import fcntl
    import time
    while True:
        for k in range(n):
            f = open(RAW / f"converter_{k}.lock", "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return f
            except OSError:
                f.close()
        time.sleep(5)


def no_patch_cache():
    """Do not compute Ariadne's patches (most of the conversion time): only its own model reads them and `slim` drops
    them. Points, values, splits and statistics are written as before."""
    import ariadne.joint.format as fm
    write = fm._write_geometries
    fm.build_patch_cache = lambda *a, **k: {}
    fm._write_geometries = lambda f, geoms, n_max, n_phases, attrs: write(f, geoms, (), n_phases, attrs)


def rigno(name):
    """RIGNO file u (member, 21, N, 1), x (1, 1, N, 2) -> the VTKHDF layout that vtkhdf.VTKHDFSource reads."""
    import h5py
    src, dst = RAW / name / "source.nc", LOCAL[name]
    with h5py.File(src, "r") as h:
        u, x = h["u"], h["x"][0, 0]
        M, T, N, _ = u.shape
        assert x.shape == (N, 2) and u.shape[3] == 1
        tmp = Path(str(dst) + ".partial")
        with h5py.File(tmp, "w", libver="latest") as o:
            g = o.create_group("VTKHDF")
            S = M * T
            g["NumberOfPoints"] = np.full(S, N, np.int64)
            g["Points"] = np.concatenate([x, np.zeros((N, 1), x.dtype)], 1)
            d = g.create_dataset("PointData/u", (S * N,), "f4")
            for m in range(M):
                d[m * T * N:(m + 1) * T * N] = u[m, :, :, 0].astype(np.float32).reshape(-1)
            s = g.create_group("Steps")
            s.attrs["NSteps"] = S
            s["PointOffsets"] = np.zeros(S, np.int64)
            s["PointDataOffsets/u"] = np.arange(S, dtype=np.int64) * N
            s["Values"] = np.tile(np.arange(T, dtype=np.float64), M)
            o["SampleOffsets"] = np.arange(M + 1, dtype=np.int64) * T
        os.replace(tmp, dst)
    print(f"[{name}] {M} samples x {T} steps x {N} points -> {dst}")


# items per split of the paper's dataset table (train / test); None = not stated there
PAPER = {"riemann2d": (63000, 5040), "ieu2d_gauss": (63000, 5040), "awa2d_layer": (63000, 5040),
         "pdebench_cns2d": (63000, 2640), "awa2d_csin": (23940, 5040), "gaot_naca2412": (5000, 256),
         "olbc_sqh_linear": (16384, 512), "olbc_sqh_rubber": (8192, 256), "airfrans": (760, 200)}


def check(names):
    for n in names or [d.name for d in sorted(ROOT.iterdir()) if (d / "_COMPLETE").exists()]:
        m = json.loads((ROOT / n / "manifest.json").read_text())
        c = {s: v["n_items"] for s, v in m["splits"].items()}
        p = PAPER.get(n)
        ok = "" if p is None else ("  = paper" if (c.get("train"), c.get("test")) == p else f"  PAPER {p}")
        print(n, c, f"{sum(v['bytes'] for v in m['splits'].values()) / 1e9:.1f} GB{ok}")


def _l1(x, valid, off, sc, axis):
    """Mean |x| per field over all points of an item (decoded values), 0 for an invalid field."""
    x = np.asarray(x, np.float64)
    shp = [1] * x.ndim
    shp[axis] = -1
    x = x * np.reshape(sc, shp) + np.reshape(off, shp)
    m = np.abs(x).mean(axis=tuple(a for a in range(x.ndim) if a != axis))
    m = np.where(np.asarray(valid, bool), m, 0.0)
    if not np.isfinite(m).all():
        raise ValueError("a valid field has non-finite values")
    return m


def complete(name, man):
    """Stop if items are missing: the converter silently leaves out a time step with non-finite or only zero values, and
    in our partly downloaded grid files values that were not downloaded are NaN. (Centre, scale and zmax do not show it.)"""
    c = {s: v["n_items"] for s, v in man["splits"].items()}
    p = PAPER.get(name)
    if p and (c.get("train"), c.get("test")) != p:
        raise SystemExit(f"{name}: INCOMPLETE, {c}, the paper has {p}")
    bad = {}
    for f in sorted((ROOT / name / "parts").glob("part_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        for k in ("nonfinite", "dropped_all_zero"):
            bad[k] = bad.get(k, 0) + len(d.get("notes", {}).get(k) or [])
    if any(bad.values()):
        print(f"[{name}] notes of the converter: {bad}")
        if man.get("kind") == "grid":
            raise SystemExit(f"{name}: INCOMPLETE, time steps were left out: {bad}")


def slim(name):
    """<ROOT>/<name> -> <SLIM>/<name>: the same shards without cache/ (Ariadne's patches), with l1 (n, F) and
    static_l1 per item."""
    import shutil
    import h5py
    src, dst = ROOT / name, SLIM / name
    man = json.loads((src / "manifest.json").read_text())
    if not (src / "_COMPLETE").exists():
        raise SystemExit(f"{name}: not finalized")
    complete(name, man)
    files = [s["path"] for sp in man["splits"].values() for s in sp["shards"]] + sorted(set(man.get("shared_geoms", {}).values()))
    tot = [0, 0]
    for rel in files:
        out = dst / rel
        tot[0] += (src / rel).stat().st_size
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = Path(str(out) + ".partial")
            with h5py.File(src / rel, "r") as h, h5py.File(tmp, "w", libver="latest") as o:
                for k, v in h.attrs.items():
                    o.attrs[k] = v
                for k in h:
                    if k != "cache":
                        d = h[k]
                        e = o.create_dataset(k, shape=d.shape, dtype=d.dtype)
                        step = max(1, int(2 ** 28 // max(d[:1].nbytes, 1))) if d.shape and d.shape[0] else 1
                        for a in range(0, d.shape[0] if d.shape else 0, step):
                            e[a:a + step] = d[a:a + step]
                n = int(h.attrs["n_items"])
                if "data" in h or "values" in h:
                    grid = "data" in h
                    F = h["valid"].shape[1]
                    pre = "data" if grid else "val"
                    off = h[pre + "_offset"][()] if pre + "_offset" in h else np.zeros((n, F))
                    sc = h[pre + "_scale"][()] if pre + "_scale" in h else np.ones((n, F))
                    val = h["valid"][()].reshape(n, F)
                    ptr = None if grid else h["val_ptr"][()]
                    o["l1"] = np.stack([_l1(h["data"][i] if grid else h["values"][ptr[i]:ptr[i + 1]], val[i], off[i], sc[i],
                                            0 if grid else 1) for i in range(n)])
                if "static" in h:
                    S = h["static"].shape[0]
                    fs = h["static"].shape[1]
                    off = h["static_offset"][()] if "static_offset" in h else np.zeros((S, fs))
                    sc = h["static_scale"][()] if "static_scale" in h else np.ones((S, fs))
                    o["static_l1"] = np.stack([_l1(h["static"][i], h["static_valid"][i], off[i], sc[i], 0) for i in range(S)])
            os.replace(tmp, out)
        tot[1] += out.stat().st_size
    for f in ("manifest.json", "_COMPLETE"):
        shutil.copy2(src / f, dst / f)
    print(f"[{name}] slim: {len(files)} files, {tot[0] / 1e9:.2f} -> {tot[1] / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "registry":
        write_registry()
    elif cmd == "rigno":
        for nm in rest:
            rigno(nm)
    elif cmd == "check":
        check(rest)
    elif cmd == "slim":
        for nm in rest:
            slim(nm)
    else:
        os.environ["JOINT_REGISTRY"] = str(REG)
        os.environ.setdefault("JOINT_ROOT", str(ROOT))
        os.environ.pop("TMPDIR", None)                      # the sources are local files already: no staging copy
        sys.path[:0] = [str(REPO)] + DEPS
        from ariadne.joint.run import main
        if "superwing" in rest:
            local_superwing_index()
        if cmd == "convert" and os.environ.get("JOINT_CACHE") != "1":
            no_patch_cache()
        if cmd == "convert" and os.name == "posix":
            held = slot(int(os.environ.get("JOINT_PROCS", "2")))
        sys.exit(main([cmd] + rest))
