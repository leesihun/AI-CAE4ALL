"""The three r19 metrics (R, FD, W2 QoI) of generated fields, with the FE floor (eflow, wing, shell).

    python score_sets.py --dataset eflow \
        --released sar=output/validation/released/sar_ellipseflow ldgn=output/validation/released/ldgn_ellipseflow \
        --rollouts hybrid=output/aarl_3090/r19/eflow_hybrid_s42/infer det=output/aarl_3090/r19/eflow_himgn_det_s42/infer

The evaluation AE is output/metric_ae/<dataset>_ae.pt (frozen 12-14: shell/wing/eflow trained 20/20/10 epochs
on the training set only). Per inference geometry (eflow/wing simulation, shell shape) its FE states, capped at
--cap, are cut --splits times into a reference half A and a held-out half B; the cuts are the same for every
set. Every set is scored against A with |B| fields drawn from it:
  R       mean AE reconstruction error of the set / that of all the geometry's FE states (1 = FE)
  FD      Frechet distance of AE latents (z / training-latent sd) to A; floor = B's own FD to A
  W2 QoI  1-D W2 of the QoI to A over ONE dataset ruler, S_REF = RMS over geometries of the FE QoI sd (x100)
          QoI: eflow C_D (qoi_cd.py), wing max |p|, shell max |u|
Each value is the median over the splits; tables give the median over geometries.
--released NAME=DIR: DIR/sample{sim}.npy = [m, N, F] (released checkpoints; eflow sims 0-49, wing 0-15).
--rollouts NAME=DIR[,DIR...]: rollout_sample*.h5 of an inference run (last step, grouped by sim_idx/shape_idx).
A deterministic model (one field per geometry) repeats its field.
Writes <out>/<dataset>_scores.json and <dataset>_scores.png (per-geometry histograms).
"""
import argparse, json, math, os, sys, time, zlib
from pathlib import Path

import numpy as np
import torch
import h5py

HERE = Path(__file__).resolve().parent
SWEEP = HERE.parents[1]
ROOT = HERE.parents[4]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(SWEEP))
from ae_lib import SPECS, build, statics, collate, node_batches   # noqa: E402
import plots, field_scores, qoi_cd as QC   # noqa: E402

ATTR = {"eflow": "sim_idx", "wing": "sim_idx", "shell": "shape_idx"}
QOI = {"eflow": "C_D", "wing": "max|p|", "shell": "max|u|"}


def _psd_sqrt(c):
    w, v = np.linalg.eigh((c + c.T) / 2)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.T


def frechet(a, b):
    """FD of two latent sets. tr sqrt(ca cb) = tr sqrt(ca^1/2 cb ca^1/2) by eigendecomposition
    (stable for singular covariances)."""
    ma, mb = a.mean(0), b.mean(0)
    ca, cb = np.atleast_2d(np.cov(a, rowvar=False)), np.atleast_2d(np.cov(b, rowvar=False))
    sa = _psd_sqrt(ca)
    cross = np.sqrt(np.clip(np.linalg.eigvalsh(sa @ cb @ sa), 0, None)).sum()
    fd = float(((ma - mb) ** 2).sum()) + float(np.trace(ca) + np.trace(cb) - 2 * cross)
    return max(fd, 0.0)


class Encoder:
    def __init__(self, ck, spec, dev, budget):
        self.m = build(ck, spec).to(dev).eval()
        self.spec, self.dev, self.budget = spec, dev, budget
        self.mean, self.std = ck["mean"], ck["std"]
        self.z_sd = np.where(ck["z_sd"] > 1e-6, ck["z_sd"], 1.0)
        self.st = ck["static_norm"]
        self.k = ck["cfg"].get("regions", 0)
        self.amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    def geometry(self, nodal, edge):
        self.s, self.e, self.ef, self.rg = statics(nodal, edge, self.spec, self.st, self.k)

    @torch.no_grad()
    def __call__(self, fields):
        """fields [m, N, F] -> z [m, L] / training-latent sd, recon mse [m]."""
        x = (fields - self.mean) / self.std
        n = np.full(len(x), x.shape[1])
        zs, rs = [], []
        for idx in node_batches(np.arange(len(x)), n, self.budget):
            f, s, ef, src, dst, bt, k, rg = collate([(x[i].astype(np.float32), self.s, self.e, self.ef, self.rg)
                                                     for i in idx], self.dev)
            with torch.autocast("cuda", dtype=self.amp):
                rec, z = self.m(f, s, ef, src, dst, bt, k, rg)
            e = ((rec.float() - f) ** 2).mean(1)
            rs.append((torch.zeros(k, device=self.dev).index_add_(0, bt, e) / x.shape[1]).cpu().numpy())
            zs.append(z.float().cpu().numpy())
        return np.concatenate(zs) / self.z_sd, np.concatenate(rs)


def geometry_groups(ds, order):
    if ds == "eflow":
        return {"interp (sims 0-49)": [s for s in order if s < 50], "extrap (sims 100-449)": [s for s in order if s >= 100]}
    return {f"all {len(order)} geometries": order}


def run(ds, released=None, rollouts=None, ae=None, cap=512, splits=20, n_sims=0, node_budget=60000, out=None, log=print):
    """Score every set; returns {set: {geometry: {R, FD, W2}}} and writes the json + figure."""
    ae = ae or str(ROOT / f"output/metric_ae/{ds}_ae.pt")
    out = Path(out or ROOT / f"output/metric_ae/{ds}_scores")
    out.mkdir(parents=True, exist_ok=True)
    spec = SPECS[ds]
    F = len(spec["field"])
    ck = torch.load(ae, map_location="cpu", weights_only=False)
    enc = Encoder(ck, spec, "cuda", node_budget)
    log(f"AE {ae}: epoch {ck.get('epoch')}, train recon {ck.get('train_recon_median')}")
    h5p = ROOT / "dataset/probabilistic" / spec["infer"]
    t0 = time.time()

    # ---- FE side, once: latents, recon errors, QoI and the A/B cuts per geometry
    sims = {}
    with h5py.File(h5p, "r") as f:
        for sid in sorted(f["data"].keys(), key=int):
            s = int(sid) // spec["per_infer"]
            if s not in sims:
                nd = f[f"data/{sid}/nodal_data"]
                sims[s] = dict(nodal=nd[:, 0, :], edge=f[f"data/{sid}/mesh_edge"][...],
                               geo=QC.sim_geometry(nd[...]) if ds == "eflow" else None, ids=[])
            sims[s]["ids"].append(sid)
        order = sorted(sims)
        if n_sims:
            order = [s for g in geometry_groups(ds, order).values() for s in g[:n_sims]]
        rng0 = np.random.default_rng(1)
        for s in sorted(sims):
            d = sims[s]
            ids = d["ids"] if len(d["ids"]) <= cap else sorted(rng0.choice(d["ids"], cap, replace=False), key=int)
            if s in order:
                d["X"] = np.stack([f[f"data/{i}/nodal_data"][3:3 + F, -1, :].T.astype(np.float32) for i in ids])
    log(f"{len(order)} geometries [{time.time() - t0:.0f}s]")

    def qoi(G, s):
        if ds == "eflow":
            wall, y, u, h = sims[s]["geo"]
            return QC.drag(G[:, wall, QC.P_CHANNEL], y, u, h)
        if ds == "wing":
            return np.abs(G[..., 0]).max(1)
        return np.linalg.norm(G, axis=2).max(1)

    for s in order:
        d = sims[s]
        enc.geometry(d["nodal"], d["edge"])
        d["z"], d["r"] = enc(d["X"])
        d["q"] = qoi(d["X"], s)
        n = len(d["X"])
        prng = np.random.default_rng([0, s])
        d["cuts"] = [prng.permutation(n) for _ in range(splits)]
    S_REF = math.sqrt(np.mean([np.std(sims[s]["q"]) ** 2 for s in order]))
    log(f"FE encoded, QoI ruler S_REF = {S_REF:.4g} [{time.time() - t0:.0f}s]")

    def score(name, s, z, r, q):
        d = sims[s]
        h = len(d["X"]) // 2
        drng = np.random.default_rng([1, s, zlib.crc32(name.encode())])
        acc = {"R": [], "FD": [], "W2": []}
        for p in d["cuts"]:
            A, B = p[:h], p[h:]
            k = len(B)
            if name == "FE floor":
                j = B
            elif len(z) == 1:   # deterministic: its one field is every draw
                j = np.zeros(k, dtype=int)
            else:
                j = drng.choice(len(z), k, replace=len(z) < k)
            acc["R"].append(r[j].mean() / d["r"].mean())
            acc["FD"].append(frechet(z[j], d["z"][A]))
            acc["W2"].append(100 * math.sqrt(plots.w2_parts(d["q"][A], q[j])[0]) / S_REF)
        return {m: float(np.median(v)) for m, v in acc.items()}

    res = {"FE floor": {s: score("FE floor", s, sims[s]["z"], sims[s]["r"], sims[s]["q"]) for s in order}}

    # ---- generated sets, one at a time
    def score_set(name, per_sim):
        res[name] = {}
        crng = np.random.default_rng([2, zlib.crc32(name.encode())])
        for s, G in per_sim.items():
            if s not in order:
                continue
            if G.shape[1] != sims[s]["X"].shape[1]:
                log(f"  {name} geometry {s}: {G.shape[1]} nodes vs FE {sims[s]['X'].shape[1]}, skipped"); continue
            if len(G) > cap:
                G = G[np.sort(crng.choice(len(G), cap, replace=False))]
            enc.geometry(sims[s]["nodal"], sims[s]["edge"])
            z, r = enc(G)
            res[name][s] = score(name, s, z, r, qoi(G, s))
        log(f"  {name}: {len(res[name])} geometries [{time.time() - t0:.0f}s]")

    for name, d in (released or {}).items():
        score_set(name, {s: np.load(Path(d) / f"sample{s}.npy").astype(np.float32).reshape(-1, len(sims[s]["nodal"][0]), F)
                         for s in order if (Path(d) / f"sample{s}.npy").is_file()})
    if rollouts:
        spread = plots.load_spread_module()
        groups = {k: int(v) for k, v in spread._eval_dataset_groups(str(h5p), ATTR[ds]).items()}
        for name, d in rollouts.items():
            files = field_scores.rollout_files(d.split(",") if isinstance(d, str) else d)
            g = field_scores.load_gen(files, groups, F)
            score_set(name, {int(s): x[0].reshape(len(x[0]), -1, F) for s, x in g.items()})
            del g

    json.dump({"dataset": ds, "S_REF": S_REF, "ae": str(ae), "epoch": ck.get("epoch"), "splits": splits, "cap": cap,
               "res": {k: {str(s): v for s, v in d.items()} for k, d in res.items()}},
              open(out / f"{ds}_scores.json", "w"), indent=1)
    groups = geometry_groups(ds, order)
    for gname, gs in groups.items():
        log(f"\n== {ds} {gname}: median over geometries (R = 1 at FE; FD/W2 floor = FE row)")
        log(f"{'set':<28}{'n':>5}{'R':>8}{'FD':>8}{'W2 QoI':>8}")
        for nm, d in res.items():
            ss = [s for s in gs if s in d]
            if ss:
                md = lambda m: np.median([d[s][m] for s in ss])
                log(f"{nm:<28}{len(ss):>5}{md('R'):8.2f}{md('FD'):8.2f}{md('W2'):8.1f}")
    figure(res, groups, out / f"{ds}_scores.png", ck.get("epoch"), ds)
    log(f"\nwrote {out}")
    return res


def figure(res, groups, png, epoch, ds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mets = [("R", "reconstruction ratio R (1 = FE)"), ("FD", "AE-latent Frechet distance"),
            ("W2", f"W2 QoI ({QOI[ds]}, x100 of S_REF)")]
    shown = list(res)
    cols = plt.get_cmap("tab10" if len(shown) <= 10 else "tab20")
    fig, axs = plt.subplots(len(groups), 3, figsize=(16, 4.2 * len(groups)), squeeze=False)
    for gi, (gname, gs) in enumerate(groups.items()):
        for mi, (m, label) in enumerate(mets):
            ax = axs[gi, mi]
            vals = {n: np.array([res[n][s][m] for s in gs if s in res[n]]) for n in shown}
            vals = {n: v for n, v in vals.items() if len(v)}
            allv = np.concatenate(list(vals.values()))
            lo, hi = max(np.percentile(allv, 1), 1e-3), max(np.percentile(allv, 99.5), 2e-3)
            bins = np.geomspace(lo, hi, 40)
            for ci, n in enumerate(shown):
                if n in vals:
                    ax.hist(np.clip(vals[n], lo, hi), bins=bins, histtype="step", lw=2.4 if n == "FE floor" else 1.6,
                            color=cols(ci % cols.N), label=f"{n} (med {np.median(vals[n]):.2g})")
            ax.set_xscale("log")
            ax.set_title(f"{gname}: {label}", fontsize=9)
            ax.set_ylabel("geometries")
            ax.legend(fontsize=7)
    fig.suptitle(f"{ds}, per-geometry scores (eval AE epoch {epoch})", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(png, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(SPECS))
    ap.add_argument("--ae", help="default output/metric_ae/<dataset>_ae.pt")
    ap.add_argument("--cap", type=int, default=512)
    ap.add_argument("--released", nargs="*")
    ap.add_argument("--rollouts", nargs="*")
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--sims", type=int, default=0, help="smoke test: first N geometries of each group")
    ap.add_argument("--node-budget", type=int, default=60000)
    ap.add_argument("--out", help="default output/metric_ae/<dataset>_scores")
    a = ap.parse_args()
    kv = lambda items: dict(x.split("=", 1) for x in (items or []))
    run(a.dataset, kv(a.released), kv(a.rollouts), a.ae, a.cap, a.splits, a.sims, a.node_budget, a.out,
        log=lambda *x: print(*x, flush=True))


if __name__ == "__main__":
    main()
