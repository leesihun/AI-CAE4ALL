"""Which member order do Ariadne's 2D files have? The training members are read into memory only, and the largest
|normalised value| per channel is compared with Ariadne's released record. Only the min/max per member is stored
(order_<name>.json), so a stopped run goes on where it was.

An order is wrong as soon as one member exceeds Ariadne's maximum (the run stops there), and right when all training
members are read and every maximum is equal.

  python -I -X utf8 joint_order.py <riemann2d|ieu2d_gauss> <num|lexi> [workers]
"""
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import joint_fetch as F                                      # noqa: E402

name, order, workers = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 16
s = F.SOURCES[name]
mem, ts = F.members_times(name)["train"]
rec = json.loads((F.REPO / "weights/config.json").read_text())["transforms"][name]["fields"]
urls = [F.Url(u) for u in s["files"]]
ix = [F.var_index(u, s["var"], F.RAW / name / "index" / f"{s['var']}_{i:02d}") for i, u in enumerate(urls)]
chans, names = list(s["channels"].values()), list(s["channels"])
store = F.RAW / f"order_{name}_{order}.json"                 # {"file:position": [min per channel, max per channel]}
seen = json.loads(store.read_text()) if store.exists() else {}
lock, stop = threading.Lock(), threading.Event()


def one(m):
    i, j = F.file_of(name, order)[m]
    key = f"{i}:{j}"
    if stop.is_set() or key in seen:
        return
    a = F.read_member(urls[i], ix[i], j, ts)[ts]
    a = a[:, None] if chans == [None] else a[:, chans]
    v = [a.min((0, 2, 3)).astype(float).tolist(), a.max((0, 2, 3)).astype(float).tolist()]
    with lock:
        seen[key] = v


def report(final=False):
    with lock:
        r = np.array(list(seen.values()))                    # (members, 2, channels)
        store.write_text(json.dumps(seen))
    out, worse = [], False
    for k, n in enumerate(names):
        if n in rec:
            c, sc, z = rec[n]["center"], rec[n]["scale"], rec[n]["zmax"]
            q = max(abs(r[:, 0, k].min() - c), abs(r[:, 1, k].max() - c)) / sc / z
            worse |= q > 1 + 1e-6
            out.append(f"{n} {q:.7f}" + (" SAME" if abs(q - 1) < 1e-6 else ""))
    print(f"{name} order {order}: {len(r)}/{len(mem)} members, {time.time() - t0:.0f} s, our max / Ariadne's: "
          + ", ".join(out) + ("   WRONG ORDER" if worse else ""), flush=True)
    return worse


t0 = time.time()
with ThreadPoolExecutor(workers) as ex:
    fs = [ex.submit(one, m) for m in mem]
    while not all(f.done() for f in fs):
        time.sleep(30)
        if seen and report():
            stop.set()
            break
for f in fs:
    f.result()
report()
