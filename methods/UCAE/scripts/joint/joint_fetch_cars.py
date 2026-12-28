"""DrivAerNet++ surfaces (all points, pressure and wall shear stress in the solver's units) for the cars of Ariadne's selection.

Ariadne: official design-id lists, 500 train / 20 val / 150 test cars drawn with seed 0 from the sorted ids that have a file.
Its copy had no file for 4 training ids; 3 are known (NO_FILE), the 4th shifts the positions of the draw by one from
there on. 'fetch' therefore takes both possible cars of every draw; joint_convert decides with the recorded maxima.

  python -I -X utf8 joint_fetch_cars.py [--workers 8]
"""
import argparse
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LISTS = HERE.parents[3] / "dataset/foundation_model/_ariadne_repo/ariadne/joint/index/drivaernet"
OUT = Path("G:/CAE_datasets/ariadne_raw/drivaernet_src")
URL = "https://huggingface.co/datasets/ayz2/drivaernet_processed/resolve/main/collated/samples/{}.npy"
NO_FILE = ("E_S_WWC_WM_485", "F_D_WM_WW_0978", "F_D_WM_WW_3641")


def ids(split):
    return sorted(x.strip() for x in open(LISTS / f"{split}_design_ids.txt") if x.strip() and x.strip() not in NO_FILE)


def draw(n_ids, n):
    return np.sort(np.random.default_rng(0).choice(n_ids, size=n, replace=False))


def train_selection(missing):
    """The 500 training cars if `missing` (a training id) is the 4th one without a file."""
    s = [x for x in ids("train") if x != missing]
    return [s[i] for i in draw(len(s), 500)]


def candidates():
    s = ids("train")
    d = draw(len(s) - 1, 500)
    te, va = ids("test"), ids("val")
    return ([te[i] for i in draw(len(te), 150)] + [va[i] for i in draw(len(va), 20)]
            + sorted({s[i] for i in d} | {s[i + 1] for i in d}))


def candidates_wide():
    """Without any assumption on the 4 ids: every draw i can be one of the ids i .. i+4 of the complete training list."""
    s = sorted(x.strip() for x in open(LISTS / "train_design_ids.txt") if x.strip())
    c = {s[i + k] for i in draw(len(s) - 4, 500) for k in range(5)} - set(NO_FILE)
    return sorted(c, key=lambda x: (not x.startswith("F_D_WM_WW"), x))       # the largest values are in this family


def get(stem, points):
    p = OUT / "samples" / f"{stem}.npy"
    if p.exists():
        return 0
    for k in range(8):
        try:
            r = urllib.request.Request(URL.format(stem), headers={"User-Agent": "python"})
            with urllib.request.urlopen(r, timeout=120) as f:
                n = int(f.headers["Content-Length"])
                b = f.read()
            if len(b) != n:
                raise OSError(f"{len(b)} of {n} bytes")
            t = p.with_suffix(".tmp")
            t.write_bytes(b)
            a = np.load(t, mmap_mode="r", allow_pickle=False)
            if a.shape != (points, 7):
                raise SystemExit(f"{stem}: shape {a.shape}, {points} points in the manifest")
            del a
            os.replace(t, p)
            return n
        except (OSError, ValueError) as e:
            err = e
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"{stem}: {err}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--wide", action="store_true")
    a = ap.parse_args()
    (OUT / "samples").mkdir(parents=True, exist_ok=True)
    m = {x["stem"]: x["n_points"] for x in json.load(open(OUT / "manifest.json"))}
    c = candidates_wide() if a.wide else candidates()
    c = [x for x in c if not (OUT / "samples" / f"{x}.npy").exists()]
    print(f"{len(c)} cars, {sum(m[x] for x in c) * 28 / 1e9:.1f} GB", flush=True)
    t0, done, last = time.time(), 0, time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for i, n in enumerate(ex.map(lambda x: get(x, m[x]), c), 1):
            done += n
            if time.time() - last > 30 or i == len(c):
                last = time.time()
                r = done / (last - t0)
                print(f"{i}/{len(c)} {done / 1e9:.1f} GB {r / 1e6:.1f} MB/s", flush=True)
