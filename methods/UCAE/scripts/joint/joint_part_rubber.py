"""The items of olbc_sqh_rubber whose stress is NaN at 1 to 3 of the 15,074 nodes in the source, as a set of their own with u_x and u_y.

  python -I -X utf8 joint_part_rubber.py <slim root> <out root>      -> <out root>/olbc_sqh_rubber_u

Ariadne drops the whole stress of such an item and uses u_x and u_y only (`valid` = 0 for the stresses). A file of AI-CAE4ALL has the same
channels for all samples and no missing value, so olbc_sqh_rubber.h5 leaves them out and olbc_sqh_rubber_u.h5 holds them.
Items that Ariadne excludes from training (registry, train_exclude) are left out here too. Values are copied bit by bit.
"""
import json
import os
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np

SET, NEW, KEEP = "olbc_sqh_rubber", "olbc_sqh_rubber_u", [0, 1]

src, dst = Path(sys.argv[1]) / SET, Path(sys.argv[2]) / NEW
if dst.exists():
    raise SystemExit(f"{dst} exists")
m = json.loads((src / "manifest.json").read_text())
assert m["fields"] == ["u_x", "u_y", "s_xx", "s_xy", "s_yy"] and not m["static_fields"]
reg = json.loads((Path(__file__).resolve().parent / "joint_registry.json").read_text(encoding="utf-8"))["datasets"][SET]
gone = set(reg["train_exclude"]["members"])
for rel in set(m["shared_geoms"].values()):
    (dst / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / rel, dst / rel)
for sp, r in m["splits"].items():
    members = []
    for s in r["shards"]:
        (dst / s["path"]).parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(src / s["path"], "r") as h, h5py.File(dst / s["path"], "w") as o:
            v, mem, ptr = h["valid"][:].astype(bool), h["member"][:], h["val_ptr"][:]
            assert ((v == [1, 1, 1, 1, 1]).all(1) | (v == [1, 1, 0, 0, 0]).all(1)).all()       # no other pattern
            at = np.flatnonzero(~v.all(1) & ~(np.isin(mem, list(gone)) if sp == "train" else np.zeros(len(mem), bool)))
            n = np.diff(ptr)[at]
            for k, d in h.items():
                if k == "values":
                    e = o.create_dataset(k, (int(n.sum()), 2), d.dtype)
                    a = 0
                    for i in at:
                        x = d[int(ptr[i]):int(ptr[i + 1])][:, KEEP]
                        assert np.isfinite(x).all()
                        e[a:a + len(x)] = x
                        a += len(x)
                elif k == "val_ptr":
                    o[k] = np.concatenate([[0], np.cumsum(n)]).astype(np.int64)
                elif k in ("l1", "valid", "val_scale", "val_offset"):
                    o[k] = d[:][at][:, KEEP]
                elif k in ("geom", "member", "tag", "time"):
                    o[k] = d[:][at]
                else:                          # geometries of the shard: none here, the meshes lie in their own files
                    assert k.startswith("geom_") or k == "points", k
                    o[k] = d[:]
            for k, x in h.attrs.items():
                o.attrs[k] = len(at) if k == "n_items" else x
        s["n_items"] = len(at)
        members += [int(x) for x in mem[at]]
        print(f"{sp} {s['path']}: {len(at)} of {len(mem)} items")
    r["n_items"] = len(members)
    if "members" in r:
        r["members"] = members
    r["bytes"] = sum((dst / s["path"]).stat().st_size for s in r["shards"])
m.update(dataset=NEW, fields=["u_x", "u_y"], part_of=SET, part="the items without stress")
for k in ("stats", "norm", "norm_source"):
    m[k] = {f: m[k][f] for f in m["fields"]}
m["special"] = {"nonfinite": "invalidate_field"}
(dst / "manifest.json").write_text(json.dumps(m, indent=1))
(dst / "_COMPLETE").write_text(json.dumps({"dataset": NEW, "part_of": SET}))
