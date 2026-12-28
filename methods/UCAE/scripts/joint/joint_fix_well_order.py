"""well_tgc64 with the member numbers of Ariadne.

Ariadne took the 27 parameter files of The Well (turbulence_gravity_cooling) in the order of the sorted file names, where
"Z_0.1_" comes before "Z_0_" and "Z_1_". Our raw file has the metallicities in rising order (0, 0.1, 1). The runs of every
split are the same, only their numbers (and so the order of the items, which the clipped statistics of density and
pressure depend on) differ. The fields are not copied: a small file links to them and carries the right `member` variable;
the registry entry already has `member_coord: permutation`, so that the reader numbers the members by it.

  python -I -X utf8 joint_fix_well_order.py <raw file> <new folder>      # writes <new folder>/{*.nc, registry_local.yaml}
then, with JOINT_RAW=<new folder>, JOINT_ROOT and JOINT_SLIM set to new folders:
  python -I -X utf8 joint_convert.py convert  --dataset well_tgc64 --task 0..7 --n-tasks 8
  python -I -X utf8 joint_convert.py finalize --dataset well_tgc64
  python -I -X utf8 joint_convert.py slim well_tgc64
"""
import sys
from pathlib import Path

import h5py
import numpy as np

FIELDS = ["density", "pressure", "temperature", "velocity_x", "velocity_y", "velocity_z"]
OURS = [(r, z, t) for r in ("0.445", "4.45", "44.5") for z in ("0", "0.1", "1") for t in ("10", "100", "1000")]
RUNS = [("train", 80, 0), ("valid", 10, 2160), ("test", 10, 2430)]


def main(raw, out):
    raw, out = Path(raw).resolve(), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    name = lambda c: f"turbulence_gravity_cooling_rho0_{c[0]}_Z_{c[1]}_T0_{c[2]}.hdf5"
    theirs = sorted(OURS, key=name)
    pos = np.concatenate([start + n * theirs.index(c) + np.arange(n) for _, n, start in RUNS for c in OURS])
    dst = out / raw.name
    with h5py.File(raw, "r") as h, h5py.File(dst, "x", libver="latest") as o:
        # the parameters stored with each member must be those of the file name
        for k, j in (("rho0", 0), ("Z", 1), ("T0", 2)):
            want = np.concatenate([np.full(n, float(c[j])) for _, n, _ in RUNS for c in OURS])
            assert np.array_equal(h[k][()], want), k
            o[k] = h[k][()]
        assert np.array_equal(h["member"][()], np.arange(2700)) and np.array_equal(np.sort(pos), np.arange(2700))
        o["member"] = pos.astype(np.int64)
        o["time"] = h["time"][()]
        o["split"] = h["split"][()]
        for k, v in h["split"].attrs.items():
            o["split"].attrs[k] = v
        for f in FIELDS:
            o[f] = h5py.ExternalLink(raw.as_posix(), "/" + f)
    reg = (raw.parents[1] / "registry_local.yaml").read_text(encoding="utf8")
    assert reg.count(f"source: {raw.as_posix()}\n") == 1
    (out / "registry_local.yaml").write_text(reg.replace(raw.as_posix(), dst.resolve().as_posix()), encoding="utf8")
    moved = int((pos != np.arange(2700)).sum())
    print(f"{dst}: {moved} of 2700 members renumbered; first runs in Ariadne's order: {[name(c) for c in theirs[:9:3]]}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
