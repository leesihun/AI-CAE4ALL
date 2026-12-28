"""References without any learning, on exactly the items and hidden nodes of joint_eval.py: what the model has to beat between nodes.

The TRUE values at the encoded nodes are interpolated to the hidden ones:
  near   value of the nearest encoded node
  raw    weighted least-squares quadratic polynomial through the 24 nearest encoded nodes, values y / s
  asinh  the same through asinh(y / s)
raw and asinh are held within the neighbours' range, half of the range outside of it at most (as in joint_model.fit_read).

  python joint_ref.py --root <shards> --split val --max_items 48 --offnode 0.5 [--max_q 16384] [--sets ...] --out refs
  -> refs/<split>_off50[_n48][_q16384]__<set>.json   (one file per set, finished sets are skipped)
  python joint_ref.py --show refs
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch

import joint_data as J
from joint_eval import EXCLUDE, Items
from joint_model import wls

HOW = ("near", "raw", "asinh")


@torch.no_grad()
def interpolate(it, chunk=2 ** 14):
    """-> {how: values (Q, K) in physical units}, from the values at the encoded nodes."""
    x, qx = (torch.as_tensor(it[k]).float() for k in ("x", "qx"))
    if torch.cuda.is_available():
        x, qx = x.cuda(), qx.cuda()
    dev = x.device
    nb, d = torch.as_tensor(it["nb"]).to(dev), torch.as_tensor(it["nbd"]).to(dev)
    s = torch.as_tensor(it["s"]).to(dev).float()
    y = torch.as_tensor(it["y_in"]).to(dev) / s                       # (N, K)
    out = {h: [] for h in HOW}
    for a in range(0, len(qx), chunk):
        i, ok = nb[a:a + chunk], torch.isfinite(d[a:a + chunk])
        W = wls(x[i] - qx[a:a + chunk, None], ok)[2]                  # (Q, k)

        def poly(u):                                                  # (Q, k, K)
            c0 = u[:, :1]
            du = (u - c0) * ok[..., None]
            lo, hi = du.amin(1), du.amax(1)
            m = 0.5 * (hi - lo)
            return c0[:, 0] + torch.minimum(torch.maximum((W[..., None] * du).sum(1), lo - m), hi + m)
        u = y[i]
        out["near"].append(u[:, 0])
        out["raw"].append(poly(u))
        out["asinh"].append(torch.sinh(poly(torch.asinh(u))))
    zero = torch.as_tensor(it["zeta"]).to(dev) > 0
    return {h: (torch.where(zero, 0.0, torch.cat(v)) * s).double().cpu().numpy() + it["c"] for h, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--split", default="val")
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max_items", type=int, default=None)
    ap.add_argument("--offnode", type=float, default=0.5)
    ap.add_argument("--max_q", type=int, default=0)
    ap.add_argument("--k", type=int, default=24)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out", default="refs")
    ap.add_argument("--show", metavar="FOLDER")
    a = ap.parse_args()
    if a.show:
        rows = [(os.path.basename(p)[:-5], json.load(open(p))) for p in sorted(glob.glob(os.path.join(a.show, "*.json")))]
        print(f"{'mean rel-L1 %, exact values at the encoded nodes':56s}" + "".join(f"{h:>9s}" for h in HOW))
        for n, r in rows:
            print(f"{n:56s}" + "".join(f"{r['mean_relL1'][h]:9.3f}" for h in HOW))
        return
    os.makedirs(a.out, exist_ok=True)
    tag = a.split + f"_off{round(100 * a.offnode)}" + (f"_s{a.stride}" if a.stride > 1 else "") + (f"_n{a.max_items}" if a.max_items else "") + \
        (f"_q{a.max_q}" if a.max_q else "")
    for s in [s for v in J.build(a.root, a.split, a.sets).values() for s in v[0]]:
        f = os.path.join(a.out, f"{tag}__{s.name}.json")
        if os.path.exists(f):
            continue
        t0, idx = time.time(), np.setdiff1d(np.arange(0, s.n, a.stride), EXCLUDE.get((s.name, s.split), []))
        if a.max_items and len(idx) > a.max_items:                    # the same choice as in joint_eval.evaluate
            idx = idx[np.linspace(0, len(idx) - 1, a.max_items).round().astype(int)]
        names = list(s.ds.fields) + list(s.ds.static_fields or [])
        e, t = np.zeros((len(HOW), len(names))), np.zeros(len(names))
        for it in torch.utils.data.DataLoader(Items(s, idx, a.k, a.offnode, 1, a.max_q), batch_size=None, num_workers=a.workers):
            it = {k: (v.numpy() if torch.is_tensor(v) else v) for k, v in it.items()}
            for j, v in enumerate(interpolate(it).values()):
                e[j, it["ch"]] += np.abs(v - it["y"]).sum(0)
            t[it["ch"]] += np.abs(it["y"]).sum(0)
        per = {h: {n: 100 * e[j, k] / t[k] for k, n in enumerate(names) if t[k] > 0} for j, h in enumerate(HOW)}
        r = dict(mean_relL1={h: float(np.mean([p[n] for n in s.ds.fields if n in p])) for h, p in per.items()}, per_field_relL1=per,
                 type=s.typ, n_items=len(idx), offnode=a.offnode, k=a.k, max_q=a.max_q, seconds=time.time() - t0)
        with open(f + ".tmp", "w") as g:
            json.dump(r, g, indent=1)
        os.replace(f + ".tmp", f)
        print(f"{s.typ:9s} {s.name:20s} " + " ".join(f"{h} {v:8.3f} %" for h, v in r["mean_relL1"].items()) + f"  n={len(idx)}  {r['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
