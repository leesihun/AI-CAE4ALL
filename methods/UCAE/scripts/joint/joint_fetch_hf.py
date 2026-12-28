"""Three more sources of Ariadne's training sets, read member by member with byte ranges (see joint_fetch.py).

  well_tgc64      The Well, turbulence_gravity_cooling: 27 parameter files per split, uncompressed
  emmi_wing_surf  Emmi-Wing: one zip per run; surface + volume arrays (the vorticity is skipped). Both Emmi sets use
  emmi_wing_vol   the same runs and the same folder. The volume is reduced to the 262,144 points that Ariadne's
                  converter would draw (same generator, same seed, same row order), so its result is unchanged.
  superwing       SuperWing surface: data.npy (sample rows) and geom0.npy (one mesh per wing shape)

  python -I -X utf8 joint_fetch_hf.py index <name>
  python -I -X utf8 joint_fetch_hf.py fetch <name> [--splits test,val,train] [--workers N] [--limit K]
  python -I -X utf8 joint_fetch_hf.py pack  <name> [--move]

Sets with one file per sample get empty files for the samples that are not used, because Ariadne's converter takes the
member numbers from the complete listing.
"""
import argparse
import gzip
import io
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import joint_fetch as F                                      # noqa: E402  (also puts the official repository on the path)

RAW, HF = F.RAW, F.HF
INDEX = F.REPO / "ariadne" / "joint" / "index"


def splitter(name):
    from ariadne.joint.run import ConverterBase
    e = F.registry()[name]
    return e, ConverterBase(e, None, source_path="-")


def run_jobs(name, split, todo, one, workers):
    """one(key) -> bytes written; progress once a minute."""
    t0 = last = time.time()
    done = nb = 0
    with ThreadPoolExecutor(workers) as ex:
        for f in as_completed([ex.submit(one, k) for k in todo]):
            nb += f.result()
            done += 1
            if time.time() - last > 60 or done == len(todo):
                last = time.time()
                print(f"[{name}] {split} {done}/{len(todo)}  {nb / 1e9:.1f} GB kept  "
                      f"eta {(len(todo) - done) * (last - t0) / done / 60:.0f} min", flush=True)


# ── The Well ─────────────────────────────────────────────────────────────────
WELL = HF + "polymathic-ai/turbulence_gravity_cooling/resolve/main/data/"
COMBOS = [(r, z, t) for r in ("0.445", "4.45", "44.5") for z in ("0", "0.1", "1") for t in ("10", "100", "1000")]
WELL_SPLIT = {"train": ("train", 80, 0), "val": ("valid", 10, 2160), "test": ("test", 10, 2430)}
WELL_VARS = {"density": "t0_fields/density", "pressure": "t0_fields/pressure", "temperature": "t0_fields/temperature",
             "velocity": "t1_fields/velocity"}
WELL_FIELDS = ["density", "pressure", "temperature", "velocity_x", "velocity_y", "velocity_z"]


def well_url(split, k):
    r, z, t = COMBOS[k]
    return WELL + f"{split}/turbulence_gravity_cooling_rho0_{r}_Z_{z}_T0_{t}.hdf5"


def _well_index(a):
    split, k = a
    n = {v[0]: v[1] for v in WELL_SPLIT.values()}[split]
    with h5py.File(F.Remote(F.Url(well_url(split, k))), "r") as h:
        out = {}
        for v, p in WELL_VARS.items():
            d = h[p]
            assert d.shape == (n, 50, 64, 64, 64) + ((3,) if v == "velocity" else ()), (split, k, d.shape)
            assert d.dtype == np.dtype("<f4") and d.chunks is None and d.compression is None
            out[v] = int(d.id.get_offset())
        tm = h["dimensions/time"][()].reshape(-1)[:50].tolist()
        at = {x: float(h.attrs[x]) for x in h.attrs if x in ("rho0", "Z", "T0")}
        if "scalars" in h:
            at.update({x: float(np.asarray(h["scalars"][x][()]).reshape(-1)[0]) for x in h["scalars"]})
    return f"{split}/{k}", dict(off=out, time=tm, params=at)


def well_index():
    p = RAW / "well_tgc64/index/offsets.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    ix = json.loads(p.read_text()) if p.exists() else {}
    todo = [(s, k) for s in ("train", "valid", "test") for k in range(27) if f"{s}/{k}" not in ix]
    print(f"{len(todo)} file headers to read", flush=True)
    if todo:
        with ProcessPoolExecutor(9) as ex:
            for key, d in ex.map(_well_index, todo):
                ix[key] = d
        p.write_text(json.dumps(ix))
    return ix


def well_members():
    e, cb = splitter("well_tgc64")
    mem = cb.split_members(ids=np.arange(2700))
    return {s: ([int(x) for x in m], [int(t) for t in cb.times(s, 50)]) for s, m in mem.items()}


def well_part(m):
    return RAW / "well_tgc64/parts" / f"m{m:04d}.npy"


def well_fetch(split, workers, limit):
    ix = well_index()
    mem, ts = well_members()[split]
    folder, per, start = WELL_SPLIT[split]
    urls = {k: F.Url(well_url(folder, k)) for k in range(27)}
    todo = [m for m in mem[:limit or None] if not well_part(m).exists()]
    print(f"[well_tgc64] {split}: {len(mem)} members x times {ts}, {len(todo)} to download", flush=True)
    well_part(0).parent.mkdir(parents=True, exist_ok=True)
    nb = 64 ** 3 * 4

    def one(m):
        k, run = divmod(m - start, per)
        off = ix[f"{folder}/{k}"]["off"]
        a = np.empty((6, len(ts), 64, 64, 64), np.float32)
        for j, t in enumerate(ts):
            for i, v in enumerate(("density", "pressure", "temperature")):
                a[i, j] = np.frombuffer(urls[k].read(off[v] + (run * 50 + t) * nb, nb), "<f4").reshape(64, 64, 64)
            b = urls[k].read(off["velocity"] + (run * 50 + t) * 3 * nb, 3 * nb)
            a[3:, j] = np.moveaxis(np.frombuffer(b, "<f4").reshape(64, 64, 64, 3), -1, 0)
        F.save_part(well_part(m), a)
        return a.nbytes
    run_jobs("well_tgc64", split, todo, one, workers)


def well_pack(move):
    ix = well_index()
    mt = well_members()
    out = RAW / "well_tgc64/turbulence_gravity_cooling_3D.nc"
    miss = [m for ms, _ in mt.values() for m in ms if not well_part(m).exists()]
    if miss:
        raise SystemExit(f"[well_tgc64] {len(miss)} parts missing, first {miss[:5]}")
    tmp = Path(str(out) + ".partial")
    combo = np.concatenate([np.repeat(np.arange(27), per) for _, per, _ in WELL_SPLIT.values()])
    with h5py.File(tmp, "w", libver="latest") as h:
        ds = [h.create_dataset(f, (2700, 50, 64, 64, 64), "f4", chunks=(1, 1, 64, 64, 64), fillvalue=np.nan) for f in WELL_FIELDS]
        h["member"] = np.arange(2700)
        h["time"] = np.asarray(ix["train/0"]["time"])
        h["split"] = np.repeat([0, 1, 2], [2160, 270, 270]).astype(np.int8)
        h["split"].attrs["convention"] = "0=train, 1=valid, 2=test"
        for j, p in enumerate(("rho0", "Z", "T0")):
            h[p] = np.array([float(COMBOS[c][j]) for c in combo])
        for ms, ts in mt.values():
            for m in ms:
                a = np.load(well_part(m))
                for i, d in enumerate(ds):
                    for j, t in enumerate(ts):
                        d[m, t] = a[i, j]
                if move:
                    os.remove(well_part(m))
    os.replace(tmp, out)
    print(f"[well_tgc64] packed -> {out}")


# ── Emmi-Wing ────────────────────────────────────────────────────────────────
EMMI = RAW / "emmi_wing"
NOT_LOCAL = {476, 944, 1179, 29094}                          # registry note: absent from Ariadne's copy, also ids > 29,727


def emmi_members():
    sets = json.loads((INDEX / "emmi_wing/official_split.json").read_text())["sets"]
    have = sorted({x for k in ("train", "val", "test", "test_extrapol", "test_interpol") for x in sets[k]
                   if x <= 29727} - NOT_LOCAL)
    assert len(have) == 29452, len(have)
    e, cb = splitter("emmi_wing_vol")
    hs = set(have)
    off = {s: np.array(sorted(set(sets[s]) & hs), np.int64) for s in ("train", "val", "test")}
    mem = cb.split_members(ids=np.array(have, np.int64), official=off)
    return {s: [int(x) for x in m] for s, m in mem.items()}, have, e


def emmi_file(i):
    return EMMI / f"emmi_wing_run_{i}.h5"


def emmi_fetch(split, workers, limit):
    import torch
    from ariadne.joint.converters.h5_schema import subsample_seed
    torch.set_num_threads(1)
    mem, _, e = emmi_members()
    n, seed = int(e["subsample"]["points"]["n"]), int(e["subsample"]["points"]["seed"])
    ids = mem[split][:limit or None]
    todo = [i for i in ids if not (emmi_file(i).exists() and emmi_file(i).stat().st_size)]
    print(f"[emmi_wing] {split}: {len(ids)} runs, {len(todo)} to download", flush=True)
    EMMI.mkdir(parents=True, exist_ok=True)
    want = ("surface_position", "surface_pressure", "surface_wall_shear_stress", "volume_position", "volume_pressure",
            "volume_velocity", "volume_rho")

    def one(i):
        u = F.Url(HF + f"EmmiAI/Emmi-Wing/resolve/main/full_dataset/part_{i // 1000:02d}/run_{i}.zip")
        z = zipfile.ZipFile(F.Remote(u, block=1 << 23))      # blocks of 8 MiB: the big vorticity array is not read
        a = {}
        for w in want:
            t = torch.load(io.BytesIO(z.read(w + ".pt")), map_location="cpu", weights_only=True)
            a[w] = t.numpy()
            assert a[w].dtype == np.float32, (i, w, a[w].dtype)
        S, V = len(a["surface_pressure"]), len(a["volume_pressure"])
        assert a["surface_position"].shape == a["surface_wall_shear_stress"].shape == (S, 3), i
        assert a["volume_position"].shape == a["volume_velocity"].shape == (V, 3) and a["volume_rho"].size == V, i
        cols = {f"volume/{k}": a[f"volume_{k}"].reshape(-1) for k in ("pressure", "rho")}
        for j, c in enumerate("xyz"):
            cols[f"volume/velocity_{c}"] = a["volume_velocity"][:, j]
            cols[f"geometry/volume_points_{c}"] = a["volume_position"][:, j]
        ok = np.logical_and.reduce([np.isfinite(v) for v in cols.values()])      # = _pool_mask of the converter
        pool = np.flatnonzero(ok)
        if len(pool) > n:                                    # = read_item_sub, mode random
            pool = np.sort(np.random.default_rng(subsample_seed(seed, emmi_file(i).stem)).choice(pool, size=n, replace=False))
        cols = {k: v[pool] for k, v in cols.items()}
        cols["surface/pressure"] = a["surface_pressure"].reshape(-1)
        for j, c in enumerate("xyz"):
            cols[f"surface/wall_shear_stress_{c}"] = a["surface_wall_shear_stress"][:, j]
            cols[f"geometry/surface_points_{c}"] = a["surface_position"][:, j]
        tmp = emmi_file(i).with_suffix(".tmp")
        with h5py.File(tmp, "w", libver="latest") as o:
            for k, v in cols.items():
                o[k] = np.ascontiguousarray(v)
            o.attrs["n_volume_source"] = V
        os.replace(tmp, emmi_file(i))
        return emmi_file(i).stat().st_size
    run_jobs("emmi_wing", split, todo, one, workers)


def placeholders(paths):
    k = 0
    for p in paths:
        if not p.exists():
            p.touch()
            k += 1
    print(f"{k} empty files written, {len(paths)} files listed")


def emmi_pack():
    mem, have, _ = emmi_members()
    miss = [i for m in mem.values() for i in m if not (emmi_file(i).exists() and emmi_file(i).stat().st_size)]
    if miss:
        raise SystemExit(f"[emmi_wing] {len(miss)} runs missing, first {miss[:5]}")
    placeholders([emmi_file(i) for i in have])


# ── SuperWing (surface) ──────────────────────────────────────────────────────
SW = RAW / "superwing"
SW_URL = HF + "yunplus/SuperWing/resolve/main/"
SW_ROW = 3 * 128 * 256 * 8                                   # one row of data.npy / geom0.npy, both '<f8', header 128 bytes


def sw_members():
    """Splits and the wing number of each sample. Row number = Ariadne's sample_idx. Ariadne's wing numbers (0-5871 with gaps) are
    those of the index before 12 March 2026; they decide the split. Today's index.npy and geom0.npy number the same 4,239 wings
    without gaps, in the same order (sw_wing)."""
    with gzip.open(INDEX / "superwing/attrs.json.gz", "rt") as f:
        A = json.load(f)["attrs"]
    tab = np.array([A[k][:2] for k in sorted(A)], np.int64)
    assert np.array_equal(tab[:, 0], np.arange(28856))
    _, cb = splitter("superwing")
    mem = cb.split_members(ids=tab[:, 0], keys=tab[:, 1])
    return {s: [int(x) for x in m] for s, m in mem.items()}, tab[:, 1]


def sw_wing(design):
    """Row of geom0.npy for every sample; equal to column 0 of today's index.npy for all 28,856 samples."""
    row = np.unique(design, return_inverse=True)[1]
    pub = np.load(__import__("io").BytesIO(F.Url(SW_URL + "index.npy").read(0, 128 + 28856 * 12 * 8)))
    assert pub.shape[0] == 28856 and np.array_equal(pub[:, 0].astype(np.int64), row), "wing numbers do not match the public index"
    return row


def sw_file(i):
    return SW / f"superwing_{i:05d}.h5"


def sw_fetch(split, workers, limit):
    mem, design = sw_members()
    ids = mem[split][:limit or None]
    todo = [i for i in ids if not (sw_file(i).exists() and sw_file(i).stat().st_size)]
    print(f"[superwing] {split}: {len(ids)} samples, {len(todo)} to download", flush=True)
    SW.mkdir(parents=True, exist_ok=True)
    U, G = F.Url(SW_URL + "data.npy"), F.Url(SW_URL + "geom0.npy")
    for u, n in ((U, 28856), (G, 4239)):
        h = u.read(0, 128)
        assert h[:6] == b"\x93NUMPY" and b"'<f8'" in h and f"({n}, 3, 128, 256)".encode() in h, h
    row, by = sw_wing(design), {}
    for i in todo:
        by.setdefault(int(row[i]), []).append(i)

    def one(g):
        x = np.frombuffer(G.read(128 + g * SW_ROW, SW_ROW), "<f8").reshape(3, -1).astype(np.float32)
        nb = 0
        for i in by[g]:
            y = np.frombuffer(U.read(128 + i * SW_ROW, SW_ROW), "<f8").reshape(3, -1).astype(np.float32)
            tmp = sw_file(i).with_suffix(".tmp")
            with h5py.File(tmp, "w", libver="latest") as o:
                for j, c in enumerate("xyz"):
                    o[f"geometry/surface_points_{c}"] = x[j]
                for j, f in enumerate(("Cp", "Cf_tau", "Cf_z")):
                    o[f"surface/{f}"] = y[j]
                o.attrs["sample_idx"], o.attrs["wing_shape_idx"], o.attrs["geom0_row"] = i, int(design[i]), g
            os.replace(tmp, sw_file(i))
            nb += x.nbytes + y.nbytes
        return nb
    run_jobs("superwing", split + " (wing shapes)", sorted(by), one, workers)


def sw_pack():
    mem, design = sw_members()
    miss = [i for m in mem.values() for i in m if not (sw_file(i).exists() and sw_file(i).stat().st_size)]
    if miss:
        raise SystemExit(f"[superwing] {len(miss)} samples missing, first {miss[:5]}")
    placeholders([sw_file(i) for i in range(len(design))])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["index", "fetch", "pack"])
    ap.add_argument("name", choices=["well_tgc64", "emmi_wing_surf", "emmi_wing_vol", "superwing"])
    ap.add_argument("--splits", default="test,val,train")
    ap.add_argument("--order")                               # accepted for joint_pipe.sh, not used here
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--move", action="store_true")
    a = ap.parse_args()
    fam = "emmi" if a.name.startswith("emmi") else a.name.split("_")[0]
    if a.cmd == "index":
        if fam == "well":
            well_index()
    elif a.cmd == "fetch":
        for sp in a.splits.split(","):
            {"well": well_fetch, "emmi": emmi_fetch, "superwing": sw_fetch}[fam](sp, a.workers, a.limit)
    else:
        {"well": lambda: well_pack(a.move), "emmi": emmi_pack, "superwing": sw_pack}[fam]()
