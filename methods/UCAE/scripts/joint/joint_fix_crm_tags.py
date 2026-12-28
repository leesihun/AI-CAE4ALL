"""NASA-CRM shards: Ariadne's files are named test_Sample001.h5 ... (scripts/joint/eval_joint.py PRIOR_KEYS, results_sources.yaml:845),
the public file holds groups Sample001 ..., so our shards carry the tag 'Sample001'. Copies the data set and writes Ariadne's tags
(<split folder>_<name>; val items come from the train folder). Nothing else changes.

  python -I -X utf8 joint_fix_crm_tags.py <folder of the data set> <new folder>
"""
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
assert src.name == "nasa_crm" and not dst.exists()
shutil.copytree(src, dst)
for f in sorted(dst.glob("*/*.h5")):
    if f.parent.name not in ("train", "val", "test"):
        continue
    pre = b"test_" if f.parent.name == "test" else b"train_"
    with h5py.File(f, "r+") as h:
        t = h["tag"][()]
        new = np.array([x if x.startswith((b"test_", b"train_")) else pre + x for x in t.tolist()], dtype=t.dtype)
        h["tag"][...] = new
        print(f.name, len(t), t[0], "->", new[0])
