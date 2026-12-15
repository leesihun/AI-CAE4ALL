"""The three r19 metrics (R, FD, W2 QoI) of generated fields, with the FE floor (eflow, wing, shell).

    python score_sets.py --dataset eflow \
        --released sar=output/validation/released/sar_ellipseflow ldgn=output/validation/released/ldgn_ellipseflow \
        --rollouts hybrid=output/aarl_3090/r19/eflow_hybrid_s42/infer det=output/aarl_3090/r19/eflow_himgn_det_s42/infer

The evaluation AE is --ae (default output/metric_ae/<dataset>_ae.pt). Any train_ae.py checkpoint works: a
--residual one (field minus the geometry's FE mean; at scoring the mean of that geometry's FE results is
subtracted from FE and generated fields alike) and a mid-training one (no stored training-latent sd: the pooled
sd of the FE latents is used instead and the run says so).

AE check, first, on the inference FE results: per geometry the AE's reconstruction mse (normalized units) and
the seed-to-seed variance (= mse of predicting the geometry's mean field); the AE is adequate as a ruler when
mse <= 10 % of that variance (pooled over geometries). Also: mse when every state is decoded from the
geometry's mean z (an AE that ignores z gives the same mse as its own z) and the spread of reconstructions
relative to the FE spread.

Per inference geometry (eflow/wing simulation, shell shape) its FE states, capped at --cap, are cut --splits
times into a reference half A and a held-out half B; the cuts are the same for every set. Every set is scored
against A with |B| fields drawn from it:
  R       mean AE reconstruction error of the set / that of all the geometry's FE states (1 = FE)
  FD      Frechet distance of AE latents (z / training-latent sd) to A; floor = B's own FD to A
          FDm = its mean term, SP = latent spread ratio sqrt(tr cov(set) / tr cov(A)) (1 = FE, 0 = one field)
  W2 QoI  1-D W2 of the QoI to A over ONE dataset ruler, S_REF = RMS over geometries of the FE QoI sd (x100)
          QoI: eflow C_D (qoi_cd.py), wing max |p|, shell max |u|
Each value is the median over the splits; tables give the median over geometries.
--released NAME=DIR: DIR/sample{sim}.npy = [m, N, F] (released checkpoints; eflow sims 0-49, wing 0-15).
--rollouts NAME=DIR[,DIR...]: rollout_sample*.h5 of an inference run (last step, grouped by sim_idx/shape_idx).
A deterministic model (one field per geometry) repeats its field.
Writes <out>/<dataset>_scores.json and <dataset>_scores.png (per-geometry histograms).
"""
import argparse, hashlib, json, math, os, sys, time, zlib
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
ADEQUATE = 0.10        # AE mse / seed-to-seed variance at or below this: the ruler resolves the seed spread
CHECK_STATES = 16      # FE states per geometry for the decode-from-mean-z and spread checks
METRICS = ("R", "FD", "FDm", "SP", "W2")


def _psd_sqrt(c):
    w, v = np.linalg.eigh((c + c.T) / 2)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.T


def frechet_parts(a, b):
    """FD of latent set a to reference b, its mean term and the spread ratio sqrt(tr ca / tr cb).
    tr sqrt(ca cb) = tr sqrt(ca^1/2 cb ca^1/2) by eigendecomposition (stable for singular covariances)."""
    ma, mb = a.mean(0), b.mean(0)
    ca, cb = np.atleast_2d(np.cov(a, rowvar=False)), np.atleast_2d(np.cov(b, rowvar=False))
    sa = _psd_sqrt(ca)
    cross = np.sqrt(np.clip(np.linalg.eigvalsh(sa @ cb @ sa), 0, None)).sum()
    mterm = float(((ma - mb) ** 2).sum())
    fd = mterm + float(np.trace(ca) + np.trace(cb) - 2 * cross)
    return max(fd, 0.0), mterm, math.sqrt(max(np.trace(ca), 0.0) / max(np.trace(cb), 1e-12))


def frechet(a, b):
    return frechet_parts(a, b)[0]


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


class Encoder:
    def __init__(self, ck, spec, dev, budget):
        self.m = build(ck, spec).to(dev).eval()
        self.spec, self.dev, self.budget = spec, dev, budget
        self.mean, self.std = ck["mean"], ck["std"]
        self.residual = bool(ck.get("residual", False))
        zs = ck.get("z_sd")
        self.z_sd = None if zs is None else np.where(zs > 1e-6, zs, 1.0)   # None: mid-training checkpoint
        self.st = ck["static_norm"]
        self.k = ck["cfg"].get("regions", 0)
        self.amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.gmean = 0.0

    def geometry(self, nodal, edge, gmean=None):
        """statics of one geometry; gmean [N, F] = its FE mean field (subtracted by a residual AE)."""
        self.s, self.e, self.ef, self.rg = statics(nodal, edge, self.spec, self.st, self.k)
        self.gmean = gmean if self.residual else 0.0

    def normalized(self, fields):
        return (fields - self.gmean - self.mean) / self.std

    @torch.no_grad()
    def __call__(self, fields, z_fix=None, keep_rec=False):
        """fields [m, N, F] -> raw z [m, L], recon mse per field [m] (normalized units)
        (+ reconstructions [m, N, F] with keep_rec). z_fix [L]: decode every field from this z."""
        x = self.normalized(fields)
        n = np.full(len(x), x.shape[1])
        zs, rs, recs = [], [], []
        for idx in node_batches(np.arange(len(x)), n, self.budget):
            f, s, ef, src, dst, bt, k, rg = collate([(x[i].astype(np.float32), self.s, self.e, self.ef, self.rg)
                                                     for i in idx], self.dev)
            with torch.autocast("cuda", dtype=self.amp):
                if z_fix is None:
                    rec, z = self.m(f, s, ef, src, dst, bt, k, rg)
                else:
                    z = torch.as_tensor(z_fix, dtype=torch.float32, device=self.dev)[None].expand(k, -1)
                    rec = self.m.decode(z, s, ef, src, dst, bt, rg)
            e = ((rec.float() - f) ** 2).mean(1)
            rs.append((torch.zeros(k, device=self.dev).index_add_(0, bt, e) / x.shape[1]).cpu().numpy())
            zs.append(z.float().cpu().numpy())
            if keep_rec:
                recs.append(rec.float().cpu().numpy().reshape(k, x.shape[1], -1))
        out = (np.concatenate(zs), np.concatenate(rs))
        return out + (np.concatenate(recs),) if keep_rec else out


def geometry_groups(ds, order):
    if ds == "eflow":
        return {"interp (sims 0-49)": [s for s in order if s < 50], "extrap (sims 100-449)": [s for s in order if s >= 100]}
    return {f"all {len(order)} geometries": order}


def ae_check(enc, sims, order, log):
    """Is the AE a usable ruler? Pooled over geometries, on the inference FE results."""
    per = {}
    for s in order:
        d = sims[s]
        enc.geometry(d["nodal"], d["edge"], d["gm"])
        xn = enc.normalized(d["X"])
        var = float(xn.var(0).mean())                 # seed-to-seed variance = mse of the geometry-mean field
        sub = np.random.default_rng([3, s]).permutation(len(d["X"]))[:CHECK_STATES]
        _, _, rec = enc(d["X"][sub], keep_rec=True)
        _, r_mz = enc(d["X"][sub], z_fix=d["z_raw"].mean(0))
        fe_sd = float(xn[sub].var(0).mean())
        per[s] = dict(mse=float(d["r"].mean()), var=var, mse_mean_z=float(r_mz.mean()),
                      spread=math.sqrt(float(rec.var(0).mean()) / max(fe_sd, 1e-12)))
    mse = np.mean([per[s]["mse"] for s in order]); var = np.mean([per[s]["var"] for s in order])
    out = dict(mse=float(mse), var=float(var), ratio=float(mse / max(var, 1e-12)),
               mse_mean_z=float(np.mean([per[s]["mse_mean_z"] for s in order])),
               spread=float(np.median([per[s]["spread"] for s in order])), per_geometry=per)
    out["ok"] = out["ratio"] <= ADEQUATE
    log(f"AE check on {len(order)} inference geometries: recon mse {mse:.4g} = {100 * out['ratio']:.1f} % of the "
        f"seed-to-seed variance {var:.4g} (target <= {100 * ADEQUATE:.0f} %): {'OK' if out['ok'] else 'NOT ADEQUATE'}")
    log(f"  z use: mse with own z {mse:.4g}, decoded from the geometry-mean z {out['mse_mean_z']:.4g} "
        f"(same = z ignored); recon spread / FE spread {out['spread']:.2f} (median over geometries)")
    return out


def run(ds, released=None, rollouts=None, ae=None, cap=512, splits=20, n_sims=0, node_budget=60000, out=None, log=print,
        cache=None, on_set=None):
    """Score every set; returns {set: {geometry: {R, FD, FDm, SP, W2}}} and writes the json + figure.
    cache: {set: {"key": ..., "res": {geometry: scores}}} from an earlier run with the same AE; a rollout set whose
    key (files, sizes, mtimes, AE md5, cap, splits) matches is not re-scored. Updated in place.
    The json is rewritten after the FE floor and after every set (a reader sees the sets scored so far);
    on_set() is called after every newly scored set (eval_r19.py saves the cache there)."""
    ae = ae or str(ROOT / f"output/metric_ae/{ds}_ae.pt")
    out = Path(out or ROOT / f"output/metric_ae/{ds}_scores")
    out.mkdir(parents=True, exist_ok=True)
    spec = SPECS[ds]
    F = len(spec["field"])
    ck = torch.load(ae, map_location="cpu", weights_only=False)
    ae_md5 = file_md5(ae)
    enc = Encoder(ck, spec, "cuda", node_budget)
    log(f"AE {ae} (md5 {ae_md5[:8]}): epoch {ck.get('epoch')}, latent {ck['cfg'].get('latent')}, "
        f"layers {ck['cfg'].get('enc_layers')}, residual {enc.residual}, train recon {ck.get('train_recon_median')}")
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
                d["gm"] = d["X"].mean(0)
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
        enc.geometry(d["nodal"], d["edge"], d["gm"])
        d["z_raw"], d["r"] = enc(d["X"])
        d["q"] = qoi(d["X"], s)
        n = len(d["X"])
        prng = np.random.default_rng([0, s])
        d["cuts"] = [prng.permutation(n) for _ in range(splits)]
    z_sd_from = "checkpoint (training latents)"
    if enc.z_sd is None:
        zs = np.concatenate([sims[s]["z_raw"] for s in order]).std(0)
        enc.z_sd = np.where(zs > 1e-6, zs, 1.0)
        z_sd_from = "inference FE latents (mid-training checkpoint without z_sd)"
        log(f"NOTE: {ae} has no training-latent sd; FD uses the pooled sd of the FE latents")
    for s in order:
        sims[s]["z"] = sims[s]["z_raw"] / enc.z_sd
    S_REF = math.sqrt(np.mean([np.std(sims[s]["q"]) ** 2 for s in order]))
    log(f"FE encoded, QoI ruler S_REF = {S_REF:.4g} [{time.time() - t0:.0f}s]")
    check = ae_check(enc, sims, order, log)
    check["epoch"] = ck.get("epoch")

    def score(name, s, z, r, q):
        d = sims[s]
        h = len(d["X"]) // 2
        drng = np.random.default_rng([1, s, zlib.crc32(name.encode())])
        acc = {m: [] for m in METRICS}
        for p in d["cuts"]:
            A, B = p[:h], p[h:]
            k = len(B)
            if name == "FE floor":
                j = B
            elif len(z) == 1:   # deterministic: its one field is every draw
                j = np.zeros(k, dtype=int)
            else:
                j = drng.choice(len(z), k, replace=len(z) < k)
            fd, fdm, sp = frechet_parts(z[j], d["z"][A])
            acc["R"].append(r[j].mean() / d["r"].mean())
            acc["FD"].append(fd); acc["FDm"].append(fdm); acc["SP"].append(sp)
            acc["W2"].append(100 * math.sqrt(plots.w2_parts(d["q"][A], q[j])[0]) / S_REF)
        return {m: float(np.median(v)) for m, v in acc.items()}

    res = {"FE floor": {s: score("FE floor", s, sims[s]["z"], sims[s]["r"], sims[s]["q"]) for s in order}}

    def save(complete=False):
        tmp = out / f"{ds}_scores.json.tmp"
        json.dump({"dataset": ds, "complete": complete, "time": time.time(), "S_REF": S_REF, "ae": str(ae),
                   "ae_md5": ae_md5, "epoch": ck.get("epoch"), "ae_cfg": ck["cfg"], "residual": enc.residual,
                   "z_sd_from": z_sd_from,
                   "ae_check": {**check, "per_geometry": {str(s): v for s, v in check["per_geometry"].items()}},
                   "splits": splits, "cap": cap,
                   "res": {k: {str(s): v for s, v in d.items()} for k, d in res.items()}}, open(tmp, "w"), indent=1)
        os.replace(tmp, out / f"{ds}_scores.json")   # atomic: a reader never sees half a file
    save()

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
            enc.geometry(sims[s]["nodal"], sims[s]["edge"], sims[s]["gm"])
            z, r = enc(G)
            res[name][s] = score(name, s, z / enc.z_sd, r, qoi(G, s))
        log(f"  {name}: {len(res[name])} geometries [{time.time() - t0:.0f}s]")

    for name, d in (released or {}).items():
        score_set(name, {s: np.load(Path(d) / f"sample{s}.npy").astype(np.float32).reshape(-1, len(sims[s]["nodal"][0]), F)
                         for s in order if (Path(d) / f"sample{s}.npy").is_file()})
    if rollouts:
        spread = plots.load_spread_module()
        groups = {k: int(v) for k, v in spread._eval_dataset_groups(str(h5p), ATTR[ds]).items()}
        for name, d in rollouts.items():
            files = field_scores.rollout_files(d.split(",") if isinstance(d, str) else d)
            key = [ae_md5, cap, splits, n_sims] + [[str(p), p.stat().st_size, int(p.stat().st_mtime)] for p in files]
            if cache is not None and name in cache and cache[name]["key"] == key:
                res[name] = {int(s): v for s, v in cache[name]["res"].items()}
                log(f"  {name}: {len(res[name])} geometries (cached)")
                continue
            g = field_scores.load_gen(files, groups, F)
            score_set(name, {int(s): x[0].reshape(len(x[0]), -1, F) for s, x in g.items()})
            del g
            if cache is not None:
                cache[name] = {"key": key, "res": {str(s): v for s, v in res[name].items()}}
            save()
            if on_set:
                on_set()

    save(complete=True)
    groups = geometry_groups(ds, order)
    for gname, gs in groups.items():
        log(f"\n== {ds} {gname}: median over geometries (R = 1 at FE; FD/W2 floor = FE row; SP 1 = FE spread)")
        log(f"{'set':<28}{'n':>5}{'R':>8}{'FD':>8}{'FDm':>8}{'SP':>7}{'W2 QoI':>8}")
        for nm, d in res.items():
            ss = [s for s in gs if s in d]
            if ss:
                md = lambda m: np.median([d[s][m] for s in ss])
                log(f"{nm:<28}{len(ss):>5}{md('R'):8.2f}{md('FD'):8.2f}{md('FDm'):8.2f}{md('SP'):7.2f}{md('W2'):8.1f}")
    figure(res, groups, out / f"{ds}_scores.png", ck.get("epoch"), ds, check)
    log(f"\nwrote {out}")
    return res, check


def figure(res, groups, png, epoch, ds, check=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mets = [("R", "reconstruction ratio R (1 = FE)"), ("FD", "AE-latent Frechet distance"),
            ("SP", "latent spread ratio (1 = FE)"), ("W2", f"W2 QoI ({QOI[ds]}, x100 of S_REF)")]
    shown = list(res)
    cols = plt.get_cmap("tab10" if len(shown) <= 10 else "tab20")
    fig, axs = plt.subplots(len(groups), len(mets), figsize=(5.3 * len(mets), 4.2 * len(groups)), squeeze=False)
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
    ok = "" if check is None else (f"; AE mse = {100 * check['ratio']:.1f} % of seed variance "
                                   f"({'OK' if check['ok'] else 'NOT ADEQUATE'})")
    fig.suptitle(f"{ds}, per-geometry scores (eval AE epoch {epoch}{ok})", fontsize=11)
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
