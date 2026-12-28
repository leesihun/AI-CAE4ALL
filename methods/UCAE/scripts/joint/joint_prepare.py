"""Bring downloaded surface data into the file layout that Ariadne's h5_schema reader expects.

  python -I -X utf8 joint_prepare.py crm                     # two benchmark files -> {train,test}/<sample>.h5
  python -I -X utf8 joint_prepare.py cars_missing            # which 4 training ids had no file in Ariadne's copy
  python -I -X utf8 joint_prepare.py cars --missing <4 ids>  # .npy -> drivaernet_<id>.h5, empty files for the cars not used

The empty files keep the position of every car in the sorted listing (= Ariadne's member number) unchanged.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RAW = Path(os.environ.get("JOINT_RAW", "G:/CAE_datasets/ariadne_raw"))
CFG = HERE.parents[3] / "dataset/foundation_model/_ariadne_repo/weights/config.json"
CAR_FIELDS = ("pressure", "wss_x", "wss_y", "wss_z")


def ariadne_stats(name):
    return json.loads(CFG.read_text())["transforms"][name]["fields"]


# ── NASA CRM ─────────────────────────────────────────────────────────────────
CRM = ("CoordinateX", "CoordinateY", "CoordinateZ", "PressureCoefficient", "cfx", "cfy", "cfz")     # names of the public files


def crm():
    import h5py
    src, dst = RAW / "nasa_crm_src", RAW / "nasa_crm"
    for split, f in (("train", "trainingData_NASA-CRM.h5"), ("test", "testData_NASA-CRM.h5")):
        (dst / split).mkdir(parents=True, exist_ok=True)
        with h5py.File(src / f, "r") as h:
            names = sorted(h.keys())
            print(split, len(names), names[:3], names[-3:], {k: v.shape for k, v in h[names[0]].items()}, dict(h[names[0]].attrs))
            for n in names:
                out = dst / split / f"{n}.h5"
                if out.exists():
                    continue
                c = {k: h[n][k][()] for k in CRM}
                assert len({len(v) for v in c.values()}) == 1 and all(np.isfinite(v).all() for v in c.values()), n
                tmp = out.with_suffix(".tmp")
                with h5py.File(tmp, "w", libver="latest") as o:
                    for k, v in c.items():
                        o[k] = v.astype(np.float32)
                    for k, v in h[n].attrs.items():
                        o.attrs[k] = v
                os.replace(tmp, out)


# ── DrivAerNet++ ─────────────────────────────────────────────────────────────
RHO = 1.184                 # the public copy has the solver's p / rho and tau / rho; Ariadne's files are in Pa (rho of air at 25 C)


def _car_max(stem):
    """min and max of the four channels, solver units."""
    p = RAW / "drivaernet_src/samples" / f"{stem}.npy"
    if not p.exists():
        return stem, None
    a = np.load(p, allow_pickle=False)[:, 3:7].astype(np.float64)
    return stem, a.min(0).tolist() + a.max(0).tolist()


def car_table(workers=6):
    """-> full training list (5,819 ids), the 500 draws, z[i, k] = maxima of the car at position draw_i + k (nan: not here)."""
    import joint_fetch_cars as jc
    f = RAW / "drivaernet_src/minmax.json"
    z = json.loads(f.read_text()) if f.exists() else {}
    s = sorted(x.strip() for x in open(jc.LISTS / "train_design_ids.txt") if x.strip())
    d = jc.draw(len(s) - 4, 500)
    todo = sorted({s[i + k] for i in d for k in range(5)} - set(z))
    with ProcessPoolExecutor(workers) as ex:
        for k, v in ex.map(_car_max, todo, chunksize=4):
            if v is not None:
                z[k] = v
    f.write_text(json.dumps(z))
    m = RHO * np.array([[z.get(s[i + k], [np.nan] * 8) for k in range(5)] for i in d]).reshape(len(d), 5, 2, 4)
    st = ariadne_stats("drivaernet")
    c, sc = (np.array([st[f][x] for f in CAR_FIELDS]) for x in ("center", "scale"))
    return s, d, np.abs((m - c) / sc).max(2)


def cars_missing(show=20):
    """All sets of 4 missing training ids: car i of the selection is the id at draw_i + k_i, k_i = number of missing ids
    before it (0..4, never decreasing). A set is possible if no selected car exceeds Ariadne's maxima and each of the
    four maxima is reached."""
    s, d, z = car_table()
    ref = np.array([ariadne_stats("drivaernet")[f]["zmax"] for f in CAR_FIELDS])
    unread = np.isnan(z).any(-1)
    r = z / ref - 1
    ok = unread | (r < 1e-6).all(-1)
    hit = np.where(unread[..., None], False, np.abs(r) < 1e-6)
    print(f"{int((~unread).sum())} of {unread.size} (draw, shift) pairs read, {len({s[i + k] for a, i in enumerate(d) for k in range(5) if unread[a, k]})} ids not here: "
          f"{sorted({s[i + k] for a, i in enumerate(d) for k in range(5) if unread[a, k]})[:8]}")
    for c, f in enumerate(CAR_FIELDS):
        print(f"  {f}: Ariadne {ref[c]:.6f}, cars with this maximum: {[(int(a), int(k), s[d[a] + k]) for a, k in zip(*np.where(hit[..., c]))]}, "
              f"cars above it: {len({s[d[a] + k] for a, k in zip(*np.where(r[..., c] > 1e-6))})}, largest below {np.nanmax(np.where(r[..., c] < -1e-6, z[..., c], np.nan)):.4f}")
    paths = {}                                              # (k, set of reached maxima) -> list of k sequences, stored as step positions
    for k in range(5):
        if ok[0, k]:
            paths.setdefault((k, tuple(hit[0, k])), []).append((0,) * k)
    for a in range(1, len(d)):
        new = {}
        for (k, h), ps in paths.items():
            for q in range(k, 5):
                if ok[a, q]:
                    new.setdefault((q, tuple(np.logical_or(h, hit[a, q]))), []).extend(p + (a,) * (q - k) for p in ps)
        paths = new
        if sum(map(len, paths.values())) > 2_000_000:
            print(f"more than 2,000,000 sequences at draw {a}: maxima alone do not decide")
            return None
    sol = [p for (k, h), ps in paths.items() if all(h) for p in ps]
    print(f"{len(sol)} different selections agree with all four maxima")
    for p in sol[:show]:
        print("  steps at draws", p, [f"{s[d[a - 1]] if a else '-'} .. {s[d[a] + j + 1]}" for j, a in enumerate(p)])
    return s, d, sol


def _car_h5(stem):
    import h5py
    out = RAW / "drivaernet" / f"drivaernet_{stem}.h5"
    if out.exists() and out.stat().st_size:
        return 0
    a = np.load(RAW / "drivaernet_src/samples" / f"{stem}.npy", allow_pickle=False)      # x y z p tau_xyz
    assert a.ndim == 2 and a.shape[1] == 7 and np.isfinite(a).all(), stem
    tmp = out.with_suffix(".tmp")
    with h5py.File(tmp, "w", libver="latest") as o:
        for i, c in enumerate("xyz"):
            o[f"geometry/surface_points_{c}"] = a[:, i].astype(np.float32)
            o[f"surface/wall_shear_stress_{c}"] = (RHO * a[:, 4 + i].astype(np.float64)).astype(np.float32)
        o["surface/pressure"] = (RHO * a[:, 3].astype(np.float64)).astype(np.float32)
    os.replace(tmp, out)
    return 1


def cars(missing, workers=6):
    """missing: the 4 training ids without a file (any ids that give the selection found by cars_missing)."""
    import joint_fetch_cars as jc
    lists = {sp: sorted(x.strip() for x in open(jc.LISTS / f"{sp}_design_ids.txt") if x.strip()) for sp in ("train", "val", "test")}
    assert len(set(missing)) == 4 and set(missing) <= set(lists["train"]), missing
    (RAW / "drivaernet").mkdir(parents=True, exist_ok=True)
    every = {x["stem"] for x in json.load(open(RAW / "drivaernet_src/manifest.json"))} | {x for v in lists.values() for x in v}
    every -= set(missing)
    assert len(every) == 8127, len(every)
    tr, te, va = [x for x in lists["train"] if x not in missing], lists["test"], lists["val"]
    use = [te[i] for i in jc.draw(len(te), 150)] + [va[i] for i in jc.draw(len(va), 20)] + [tr[i] for i in jc.draw(len(tr), 500)]
    for x in sorted(every - set(use)):
        p = RAW / "drivaernet" / f"drivaernet_{x}.h5"
        if not p.exists():
            p.touch()
    with ProcessPoolExecutor(workers) as ex:
        n = sum(ex.map(_car_h5, use, chunksize=4))
    print(f"{len(every)} names, {len(use)} cars with data ({n} written now)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["crm", "cars_missing", "cars"])
    ap.add_argument("--missing", nargs=4)
    a = ap.parse_args()
    {"crm": crm, "cars_missing": cars_missing, "cars": lambda: cars(a.missing)}[a.cmd]()
