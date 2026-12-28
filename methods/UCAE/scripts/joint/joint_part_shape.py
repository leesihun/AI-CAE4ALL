"""The shapes that Ariadne's geometry stream takes from two simulation sets, as sets of their own: points and outward unit normals.

  python -I -X utf8 joint_part_shape.py <slim root> <normals folder> <out root> superwing|drivaernet    -> <out root>/<set>_shape

Ariadne (--geo_datasets superwing:1, drivaernet:1) draws an item of the set and reads the normals of its points from
<set>_<split>_normals.npy (scripts/joint/heightfield_normals_cache.py; ours: joint_missing_geom.py normals). The normals are kept
apart, so that the files of the simulation sets have exactly Ariadne's channels. SuperWing: up to 8 flow conditions have the same
wing, so only the first item of every wing is kept (checked here: same points, same normals); drivaernet: every item is one car.
Points are copied bit by bit, the normals are the 16-bit numbers of the cache.
"""
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
src, cache, dst, SET = Path(sys.argv[1]) / sys.argv[4], Path(sys.argv[2]), Path(sys.argv[3]) / f"{sys.argv[4]}_shape", sys.argv[4]
NAMES = ["nx", "ny", "nz"]
assert SET in ("superwing", "drivaernet")
if dst.exists():
    raise SystemExit(f"{dst} exists")
m = json.loads((src / "manifest.json").read_text())
assert m["kind"] == "points" and not m["shared_geoms"]
if SET == "superwing":
    sys.path.insert(0, str(HERE))
    from joint_export import wing_designs
    wing = wing_designs()
for sp, r in m["splits"].items():
    N, P = np.load(cache / f"{SET}_{sp}_normals.npy", mmap_mode="r"), np.load(cache / f"{SET}_{sp}_ptr.npy")
    assert len(P) == r["n_items"] + 1 and P[-1] == len(N) and N.dtype == np.float16
    first, members, off, same = {}, [], 0, 0
    for s in r["shards"]:
        (dst / s["path"]).parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(src / s["path"], "r") as h, h5py.File(dst / s["path"], "w") as o:
            mem, tag, ptr, gp, geom, gid = (h[k][:] for k in ("member", "tag", "val_ptr", "geom_pt_ptr", "geom", "geom_id"))
            assert np.array_equal(ptr, gp) and np.array_equal(geom, gid) and np.array_equal(np.diff(ptr), np.diff(P[off:off + len(mem) + 1]))
            pts, at = h["points"], []
            for i in range(len(mem)):
                k = int(wing[int(tag[i].decode()[-5:])]) if SET == "superwing" else int(mem[i])
                x, n = pts[int(ptr[i]):int(ptr[i + 1])], np.asarray(N[P[off + i]:P[off + i + 1]])
                code = hashlib.blake2b(x.tobytes() + n.tobytes()).digest()
                if k in first:                 # another flow condition of a wing that we have
                    if first[k] != code:
                        raise SystemExit(f"{SET} {sp} item {off + i}: not the points or normals of the first item of wing {k}")
                    same += 1
                    continue
                first[k] = code
                size = np.linalg.norm(n.astype(np.float64), axis=1)
                if not (abs(size - 1) < 2e-3).all():
                    raise SystemExit(f"{SET} {sp} item {off + i}: normals of length {size.min()} to {size.max()}")
                at.append(i)
            at = np.array(at, np.int64)
            cnt = np.diff(ptr)[at]
            new = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
            half = h.attrs["encoding"] == "f16_affine"
            dp = o.create_dataset("points", (int(new[-1]), 3), pts.dtype)
            dv = o.create_dataset("values", (int(new[-1]), 3), np.float16 if half else np.float32)
            l1 = np.zeros((len(at), 3))
            for j, i in enumerate(at):
                n = np.asarray(N[P[off + i]:P[off + i + 1]])
                dp[new[j]:new[j + 1]] = pts[int(ptr[i]):int(ptr[i + 1])]
                dv[new[j]:new[j + 1]] = n if half else n.astype(np.float32)
                l1[j] = np.abs(n.astype(np.float64)).mean(0)
            o["geom_pt_ptr"], o["val_ptr"], o["l1"], o["valid"] = new, new, l1, np.ones((len(at), 3), np.uint8)
            if half:
                o["val_scale"], o["val_offset"] = np.ones((len(at), 3)), np.zeros((len(at), 3))
            for k in h:
                if k not in o and k not in ("val_scale", "val_offset"):
                    assert len(h[k]) == len(mem), k
                    o[k] = h[k][:][at]
            for k, v in h.attrs.items():
                o.attrs[k] = len(at) if k == "n_items" else json.dumps(NAMES) if k == "fields" else f"{SET}_shape" if k == "dataset" else v
        off += len(mem)
        members += mem[at].tolist()
        s.update(n_items=len(at), bytes=(dst / s["path"]).stat().st_size)
        print(f"{sp} {s['path']}: {len(at)} shapes from {len(mem)} items", flush=True)
    r.update(n_items=len(members), n_members=len(members), members=members, bytes=sum(s["bytes"] for s in r["shards"]))
    print(f"{sp}: {len(members)} shapes; {same} more items are other flow conditions of these shapes, bit-equal in points and normals", flush=True)
m.update(dataset=dst.name, fields=NAMES, part_of=SET, part="points and outward unit normals (geometry stream)", valid_rules=[],
         norm={f: [0.0, 1.0] for f in NAMES}, norm_source={f: "none: unit vectors" for f in NAMES}, stats={},
         special={"surface_only": True, "geometry_only": True}, total_bytes=sum(r["bytes"] for r in m["splits"].values()))
(dst / "manifest.json").write_text(json.dumps(m, indent=1))
(dst / "_COMPLETE").write_text(json.dumps({"dataset": dst.name, "part_of": SET}))
