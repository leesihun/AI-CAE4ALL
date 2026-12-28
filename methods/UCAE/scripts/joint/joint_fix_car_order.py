"""drivaernet with the points of every car in Ariadne's order, which is the order of the original DrivAerNet++ files.

The public per-car copy that the set was made from (ayz2/drivaernet_processed) has the rows of a car shuffled. The original
pressure files (PressureVTK, public copy kasvii/drivaernet_plus) hold the same points with the same coordinates and the same
pressure, bit for bit after sorting, and no point twice, so every row has exactly one place there. With the rows in that
order Ariadne's own draw (4 tasks, 262,144 smallest keys) gives its released centre and scale of all four channels, to
1.1e-16. The product 1.184 * x has to be taken in single precision for that (in double precision and then rounded the shear
stress differs in the last digit of some values).

  python -I -X utf8 joint_fix_car_order.py <new folder> <folder with .vtk> [<more folders with .vtk>]
writes <new folder>/{order/<id>.npy, drivaernet/drivaernet_<id>.h5, registry_local.yaml}; can be stopped and started again.
Then, with JOINT_RAW=<new folder>, JOINT_ROOT and JOINT_SLIM set to new folders:
  python -I -X utf8 joint_convert.py convert  --dataset drivaernet --task 0..3 --n-tasks 4
  python -I -X utf8 joint_convert.py finalize --dataset drivaernet
  python -I -X utf8 joint_convert.py slim drivaernet
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import h5py
import numpy as np

RAW = Path("G:/CAE_datasets/ariadne_raw")
SAMPLES = RAW / "drivaernet_src/samples"
RHO = np.float32(1.184)


def vtk(path):
    """Points and point values `p` of a legacy VTK file (ASCII or binary) as float32."""
    b = path.read_bytes()
    i = b.index(b"POINTS ") + 7
    j = b.index(b"\n", i)
    n = int(b[i:j].split()[0])
    k = b.index(b"\np 1 ", b.index(b"POINT_DATA")) + 1
    e = b.index(b"\n", k)
    assert int(b[k:e].split()[2]) == n, path
    if b"\nASCII" in b[:200]:
        end = min(x for x in (b.find(t, j) for t in (b"\nPOLYGONS", b"\nMETADATA", b"\nCELLS")) if x > 0)
        x = np.array(b[j + 1:end].split(), np.float64).reshape(n, 3)
        p = np.array(b[e + 1:].split(None, n)[:n], np.float64)
    else:
        x, p = np.frombuffer(b, ">f4", 3 * n, j + 1).reshape(n, 3), np.frombuffer(b, ">f4", n, e + 1)
    return x.astype(np.float32), p.astype(np.float32)


def car(out, folders, stem):
    dst, od = out / "drivaernet" / f"drivaernet_{stem}.h5", out / "order" / f"{stem}.npy"
    if dst.exists() and dst.stat().st_size:
        return 0
    x, p = vtk(next(f / f"{stem}.vtk" for f in folders if (f / f"{stem}.vtk").exists()))
    a = np.load(SAMPLES / f"{stem}.npy", allow_pickle=False)                 # x y z p tau_xyz, solver units
    assert a.shape == (len(x), 7) and a.dtype == np.float32, (stem, a.shape, a.dtype, len(x))
    v, w = np.lexsort((p, x[:, 2], x[:, 1], x[:, 0])), np.lexsort((a[:, 3], a[:, 2], a[:, 1], a[:, 0]))
    assert (np.diff(x[v], axis=0) != 0).any(1).all(), f"{stem}: a point is there twice"
    row = np.empty(len(x), np.int32)
    row[v] = w                                                               # row of the shuffled copy = point i of the VTK
    a = a[row]
    assert np.array_equal(a[:, :3], x) and np.array_equal(a[:, 3], p), f"{stem}: other values"
    np.save(od, row)
    tmp = dst.with_suffix(".tmp")
    with h5py.File(tmp, "w", libver="latest") as o:
        for i, c in enumerate("xyz"):
            o[f"geometry/surface_points_{c}"] = a[:, i]
            o[f"surface/wall_shear_stress_{c}"] = RHO * a[:, 4 + i]
        o["surface/pressure"] = RHO * a[:, 3]
    os.replace(tmp, dst)
    return 1


def main(out, *folders):
    out, folders = Path(out), [Path(f) for f in folders]
    (out / "drivaernet").mkdir(parents=True, exist_ok=True)
    (out / "order").mkdir(exist_ok=True)
    use = []
    for f in sorted((RAW / "drivaernet").glob("drivaernet_*.h5")):           # 8,127 names; the cars not used are empty files
        if f.stat().st_size:
            use.append(f.stem[len("drivaernet_"):])
        elif not (out / "drivaernet" / f.name).exists():
            (out / "drivaernet" / f.name).touch()
    miss = [s for s in use if not any((f / f"{s}.vtk").exists() for f in folders)]
    assert len(use) == 670 and not miss, (len(use), "without a VTK file:", miss)
    with ProcessPoolExecutor(3) as ex:
        n = sum(ex.map(partial(car, out, folders), use, chunksize=4))
    src = (RAW / "drivaernet").as_posix()
    reg = (RAW / "registry_local.yaml").read_text(encoding="utf8")
    assert reg.count(f"source: {src}\n") == 1
    (out / "registry_local.yaml").write_text(reg.replace(f"source: {src}\n", f"source: {(out / 'drivaernet').resolve().as_posix()}\n"),
                                             encoding="utf8")
    print(f"{out}: {n} cars written now, {len(use)} in all, coordinates and pressure equal to the original files")


if __name__ == "__main__":
    main(*sys.argv[1:])
