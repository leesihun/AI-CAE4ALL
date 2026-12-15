"""The r19 paper metrics from a per-geometry PCA (no training, no GPU): FD, residual, W2 QoI.

    python configs/MeshGraphNets_Variational/hyperparameter_sweep/r19/metric_pca/score_pca.py [--node 135]
        [--datasets shell eflow wing] [--jobs job ...] [--splits 20] [--rescore]
    ... score_pca.py --datasets wing --sets sar=output/validation/released/sar_wing [NAME=DIR ...] --out DIR

Without --sets it scores every job of ../jobs.txt that has rollouts (--node: that node's jobs) into
output/metric_pca/r19/. Run it again whenever more jobs finish: unchanged jobs come from <dataset>_cache.json.
A --sets directory holds rollout_sample*.h5 files, or sample{geometry}.npy = [m, N, F] (released models).
brief.py starts this script in the background.

Replaces the evaluation autoencoder of ../metric_ae (2026-12-15: it resolved the seed spread only on
EllipseFlow). Meshes differ between geometries, so every inference geometry gets its own PCA:

  1. Fields: last step, every output channel c divided by one dataset-wide sd (all FE inference results).
  2. The geometry's FE results (all of them) are cut --splits times into a reference half A and a held-out
     half B, the same cuts for every set.
  3. Modes: PCA of A about A's mean field, the leading ones that hold 95 % of A's seed-to-seed variance.
     The mean is subtracted first: 95 % of the raw energy would be mostly the mean field.
  4. |B| fields of the scored set, against A:
       FD   Frechet distance, in mode coordinates (not whitened), between the set and A. Mean and spread.
       res  mean squared part of (field - A's mean) that lies outside the modes: patterns the FE results lack.
       W2   1-D W2 of the QoI to A, x100 of S_QOI = RMS over geometries of the FE QoI sd.
            QoI: eflow C_D (qoi_cd.py), wing max |p|, shell max |u|.
     FD and res are in % of S2 = the mean over the dataset's geometries of the seed-to-seed variance, one ruler
     per dataset: a ratio to the geometry's own FE value explodes where the FE results barely vary (half the wings).
  5. Median over the splits, per geometry; tables give the median over geometries.

'FE floor' scores B itself: what a perfect sampler gets. Read FD and W2 as lower = better (floor = perfect), res as
closer to the floor = better: a model without spread has res near 0 and a large FD, so res never stands alone.
Not seen: PCA is linear, so the average of two FE results has a small res; its FD is above the floor.
A post_* job (posterior encoder: one field per FE result, made from it) is paired: each split scores the fields
made from B only, since a field made from A would be compared with its own source. Its floor is the same B.
A deterministic model (one field per geometry) is that field repeated. A set with fewer draws than |B| is scored
with all its draws (noted in the log; its FD floor would be a little higher).

Writes <out>/<dataset>_scores.json ({set: {geometry: {FD95, res95, SP95, W2}}}, SP = spread
ratio in the modes, 1 = FE) and <dataset>_scores.png (per-geometry histograms, mean over a model's seeds).
"""
import argparse, json, math, os, re, sys, time, zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import h5py

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(HERE.parents[1]))
import plots, field_scores, qoi_cd as QC   # noqa: E402

VERSION = 2                    # bump when a score changes: it is part of the cache key
LEVELS = {"95": 0.95}          # share of the FE seed variance the modes hold (95 only: user 2026-12-15)
METRICS = [m + q for q in LEVELS for m in ("FD", "res", "SP")] + ["W2"]
# group of a scene = id // per; field = nodal_data rows of the output channels
SPECS = {"shell": dict(infer="ex3_shell_buckling_infer.h5", per=256, F=3),
         "eflow": dict(infer="ex4_ellipseflow_infer.h5", per=1000, F=3),
         "wing": dict(infer="ex5_wing_infer.h5", per=10000, F=1)}
QOI = {"eflow": "C_D", "wing": "max |p|", "shell": "max |u|"}
LETTER = {"shell": "S", "eflow": "E", "wing": "W"}
CHUNK = 1 << 14


def geometry_groups(ds, order):
    if ds == "eflow":
        return {"Ei interp (sims 0-49)": [s for s in order if s < 50],
                "Ee extrap (sims 100-449)": [s for s in order if s >= 100]}
    if ds == "shell":
        return {"So outside the box (150-157)": [s for s in order if s < 200],
                "Si inside the box (200-207)": [s for s in order if s >= 200]}
    return {f"W all {len(order)} wings": order}


# ------------------------------------------------------------------ loading
def read_rollouts(job):
    """[(scene id, field [N, F] last step)] of a batch of rollout files (runs in a worker process)."""
    paths, F = job
    out = []
    for p in paths:
        with h5py.File(p, "r") as f:
            sid = next(iter(f["data"]))
            out.append((int(sid), f[f"data/{sid}/nodal_data"][3:3 + F, -1, :].T.astype(np.float32)))
    return out


def load_set(path, spec, order, n_nodes, pool, ids=None):
    """{geometry: [m, N, F]} of a rollout directory or a released-model directory.

    ids {geometry: FE scene ids} (a paired set): row i = the field made from FE result i, in the order of the FE fields.
    """
    path = Path(path)
    F = spec["F"]
    if any((path / f"sample{s}.npy").is_file() for s in order):
        return {s: np.load(path / f"sample{s}.npy").astype(np.float32).reshape(-1, n_nodes[s], F)
                for s in order if (path / f"sample{s}.npy").is_file()}
    files = [str(p) for p in field_scores.rollout_files(path)]
    jobs = [(files[i:i + 64], F) for i in range(0, len(files), 64)]
    out = {}
    for batch in (pool.map(read_rollouts, jobs) if pool else map(read_rollouts, jobs)):
        for sid, x in batch:
            out.setdefault(sid // spec["per"], []).append((sid, x))
    if ids is not None:
        for s, v in out.items():
            by = dict(v)
            if len(by) != len(v) or sorted(by) != sorted(ids[s]):
                raise ValueError(f"{path} geometry {s}: a paired set needs one field per FE result ({len(v)} vs {len(ids[s])})")
            out[s] = [(i, by[i]) for i in sorted(by)]
    out = {s: [x for _, x in v] for s, v in out.items()}
    return {s: np.stack(v) for s, v in out.items()}


# ------------------------------------------------------------------ linear algebra (everything from inner products)
def gram(X, Y):
    """[len(X), len(Y)] inner products / number of nodes, float64, over feature chunks."""
    k = np.zeros((len(X), len(Y)))
    for i in range(0, X.shape[1], CHUNK):
        k += X[:, i:i + CHUNK].astype(np.float64) @ Y[:, i:i + CHUNK].astype(np.float64).T
    return k


def frechet(c, w_a, q):
    """c [k, N] coordinates of a set (A's mean at 0), w_a [N] A's variances -> (FD, spread ratio) in the first q modes."""
    c, w = c[:, :q], w_a[:q]
    m = c.mean(0)
    if len(c) < 2:
        return float(m @ m + w.sum()), 0.0
    cov = np.atleast_2d(np.cov(c, rowvar=False))
    s = np.sqrt(w)
    cross = np.sqrt(np.clip(np.linalg.eigvalsh(s[:, None] * cov * s[None]), 0, None)).sum()
    tr = float(np.trace(cov))
    return max(float(m @ m) + tr + float(w.sum()) - 2 * float(cross), 0.0), math.sqrt(tr / max(float(w.sum()), 1e-300))


class Geometry:
    """One inference geometry: its FE results, QoI and the modes of every split."""

    def __init__(self, s, X, qoi, splits):
        self.s, self.X, self.qoi = s, X, qoi       # X [n, N, F] raw
        self.q = qoi(X)
        rng = np.random.default_rng([0, s])
        h = len(X) // 2
        self.cuts = [(p[:h], p[h:]) for p in (rng.permutation(len(X)) for _ in range(splits))]

    def scaled(self, G, sd):
        return ((G - self.mean) / sd).reshape(len(G), -1)

    def fit(self, sd):
        n, N, _ = self.X.shape
        self.N = N
        self.mean = self.X.mean(0, dtype=np.float64).astype(np.float32)
        self.Z = self.scaled(self.X, sd)
        self.K = gram(self.Z, self.Z) / N
        self.var = float(np.trace(self.K) / n - self.K.mean())   # seed-to-seed variance, sum over channels
        self.modes = []
        for A, _ in self.cuts:
            kaa = self.K[np.ix_(A, A)]
            ra, g = kaa.mean(1), kaa.mean()
            w, U = np.linalg.eigh(kaa - ra[:, None] - ra[None] + g)
            w, U = np.clip(w[::-1], 0, None), U[:, ::-1]
            frac = np.cumsum(w) / max(w.sum(), 1e-300)
            nq = {q: int(np.searchsorted(frac, v) + 1) for q, v in LEVELS.items()}
            m = max(nq.values())
            self.modes.append((U[:, :m] / np.sqrt(np.maximum(w[:m], 1e-300)), w[:m] / (len(A) - 1), ra, g, nq))

    def score(self, name, G, S2, SQ, sd, paired=False):
        """G [m, N, F] or None (the FE floor) -> {metric: median over the splits}. paired: G[i] was made from X[i]."""
        if G is None:
            K, d, q = self.K, np.diag(self.K), self.q
        else:
            Z = self.scaled(G, sd)
            K = gram(Z, self.Z) / self.N
            d = np.einsum("ij,ij->i", Z, Z, dtype=np.float64) / self.N
            q = self.qoi(G)
        rng = np.random.default_rng([1, self.s, zlib.crc32(name.encode())])
        acc = {m: [] for m in METRICS}
        for (A, B), (V, w, ra, g, nq) in zip(self.cuts, self.modes):
            j = B if G is None or paired else rng.permutation(len(G))[:len(B)]
            kja = K[np.ix_(j, A)]
            rj = kja.mean(1)
            c = (kja - rj[:, None] - ra[None] + g) @ V
            e = d[j] - 2 * rj + g                          # squared distance to A's mean field
            for lv, n in nq.items():
                fd, sp = frechet(c, w, n)
                acc["FD" + lv].append(100 * fd / S2)
                acc["res" + lv].append(100 * max(float((e - (c[:, :n] ** 2).sum(1)).mean()), 0.0) / S2)
                acc["SP" + lv].append(sp)
            acc["W2"].append(100 * math.sqrt(plots.w2_parts(self.q[A], q[j])[0]) / SQ)
        return {m: float(np.median(v)) for m, v in acc.items()}


# ------------------------------------------------------------------ one dataset
def run(ds, sets, out, splits=20, n_geo=0, workers=8, cache=None, save_cache=None, log=print):
    """sets {name: directory} -> {name: {geometry: scores}}; writes the json after the floor and after every set."""
    spec, out, t0 = SPECS[ds], Path(out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    h5p = ROOT / "dataset/probabilistic" / spec["infer"]
    F = spec["F"]
    ids = {}
    geos = {}
    with h5py.File(h5p, "r") as f:
        for k in f["data"]:
            ids.setdefault(int(k) // spec["per"], []).append(int(k))
        order = sorted(ids)
        if n_geo:
            order = [s for g in geometry_groups(ds, order).values() for s in g[:n_geo]]
        for s in order:
            nd = [f[f"data/{i}/nodal_data"] for i in sorted(ids[s])]
            X = np.stack([x[3:3 + F, -1, :].T.astype(np.float32) for x in nd])
            if ds == "eflow":
                wall, y, u, h = QC.sim_geometry(nd[0][...])
                qoi = lambda G, a=(wall, y, u, h): QC.drag(G[:, a[0], QC.P_CHANNEL], *a[1:])
            elif ds == "wing":
                qoi = lambda G: np.abs(G[..., 0]).max(1)
            else:
                qoi = lambda G: np.linalg.norm(G, axis=2).max(1)
            geos[s] = Geometry(s, X, qoi, splits)
    n = sum(g.X.shape[0] * g.X.shape[1] for g in geos.values())   # dataset-wide sd per channel
    mu = sum(g.X.sum((0, 1), dtype=np.float64) for g in geos.values()) / n
    sd = np.sqrt(sum(((g.X - mu) ** 2).sum((0, 1), dtype=np.float64) for g in geos.values()) / n).astype(np.float32)
    nfe = [len(g.X) for g in geos.values()]
    log(f"== {ds}: {len(order)} geometries, {min(nfe)}-{max(nfe)} FE results each, channel sd {sd} [{time.time() - t0:.0f}s]")
    for s in order:
        geos[s].fit(sd)
    S2 = float(np.mean([g.var for g in geos.values()]))
    SQ = math.sqrt(np.mean([np.std(g.q) ** 2 for g in geos.values()]))
    n_modes = {s: {lv: float(np.median([m[4][lv] for m in g.modes])) for lv in LEVELS} for s, g in geos.items()}
    vary = [s for s in order if geos[s].var > 0.05 * S2]
    log(f"modes (median over geometries whose FE results vary, {len(vary)}/{len(order)}): "
        + ", ".join(f"{lv} % = {np.median([n_modes[s][lv] for s in vary]):.0f}" for lv in LEVELS)
        + f"; S2 = {S2:.4g}, S_QOI = {SQ:.4g} [{time.time() - t0:.0f}s]")
    res = {"FE floor": {s: geos[s].score("FE floor", None, S2, SQ, sd) for s in order}}

    def save(complete=False):
        tmp = out / f"{ds}_scores.json.tmp"
        with open(tmp, "w") as fh:
            json.dump(dict(dataset=ds, version=VERSION, complete=complete, time=time.time(), splits=splits, S2=S2, S_QOI=SQ,
                           channel_sd=[float(v) for v in sd], seed_var={str(s): geos[s].var for s in order},
                           n_fe={str(s): len(geos[s].X) for s in order}, n_modes={str(s): v for s, v in n_modes.items()},
                           res={k: {str(s): v for s, v in d.items()} for k, d in res.items()}), fh, indent=1)
        os.replace(tmp, out / f"{ds}_scores.json")   # atomic: brief.py never reads half a file
    save()
    log(f"FE floor scored [{time.time() - t0:.0f}s]")

    nn = {s: g.X.shape[1] for s, g in geos.items()}
    pool = ProcessPoolExecutor(workers) if workers > 1 and sets else None
    try:
        for name, d in sets.items():
            files = field_scores.rollout_files(d) or sorted(Path(d).glob("sample*.npy"))
            paired = name.startswith("post_")
            key = (["paired"] if paired else []) + [VERSION, splits, n_geo, h5p.stat().st_size] + [[p.name, p.stat().st_size, int(p.stat().st_mtime)] for p in files]
            key = zlib.crc32(json.dumps([str(d)] + key).encode())
            if cache is not None and cache.get(name, {}).get("key") == key:
                res[name] = {int(s): v for s, v in cache[name]["res"].items()}
                log(f"  {name}: {len(res[name])} geometries (cached)")
                continue
            gen = load_set(d, spec, order, nn, pool, ids if paired else None)
            res[name] = {}
            few = []
            for s in order:
                if s not in gen:
                    continue
                G = gen.pop(s)
                if G.shape[1] != nn[s]:
                    log(f"  {name} geometry {s}: {G.shape[1]} nodes vs FE {nn[s]}, skipped")
                    continue
                if 1 < len(G) < len(geos[s].cuts[0][1]):
                    few.append(len(G))
                res[name][s] = geos[s].score(name, G, S2, SQ, sd, paired)
            log(f"  {name}: {len(res[name])} geometries [{time.time() - t0:.0f}s]"
                + (f"; NOTE {len(few)} geometries have only {min(few)}-{max(few)} draws, fewer than the FE half" if few else ""))
            if cache is not None:
                cache[name] = {"key": key, "res": {str(s): v for s, v in res[name].items()}}
            save()
            if save_cache:
                save_cache()
    finally:
        if pool:
            pool.shutdown()
    save(complete=True)
    figure(ds, res, geometry_groups(ds, order), out / f"{ds}_scores.png")
    return res


def model_of(job):
    m = re.sub(r"_s\d+$", "", job)
    for pre in ("fields_noprior_shell_", "fields_shell_", "eflow_", "wing_"):
        if m.startswith(pre):
            return ("noprior_" if "noprior" in pre else "") + m[len(pre):]
    return m


def by_model(res):
    out = {}
    for name in res:
        out.setdefault(model_of(name), []).append(name)
    return out


def table(ds, res, log=print):
    for gname, gs in geometry_groups(ds, sorted(res["FE floor"])).items():
        log(f"\n{gname}: median over geometries (FD, res in % of the dataset's seed variance)")
        log(f"{'set':<30}{'n':>4} |{'FD95':>7}{'res95':>7}{'SP95':>6} |{'W2 QoI':>7}")
        for name, d in res.items():
            ss = [s for s in gs if s in d]
            if ss:
                v = [np.median([d[s][m] for s in ss]) for m in METRICS]
                log(f"{name:<30}{len(ss):>4} |{v[0]:7.1f}{v[1]:7.2f}{v[2]:6.2f} |{v[3]:7.1f}")


def figure(ds, res, groups, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mets = [("FD95", "FD in the modes (95 %)"), ("res95", "residual outside the modes"), ("W2", f"W2 QoI ({QOI[ds]}), x100 of S_QOI")]
    models = by_model(res)
    cols = plt.get_cmap("tab10" if len(models) <= 11 else "tab20")
    fig, axs = plt.subplots(len(groups), len(mets), figsize=(5 * len(mets), 4 * len(groups)), squeeze=False)
    for gi, (gname, gs) in enumerate(groups.items()):
        for mi, (m, label) in enumerate(mets):
            vals = {}
            for mod, names in models.items():
                v = [np.mean([res[k][s][m] for k in names if s in res[k]]) for s in gs if any(s in res[k] for k in names)]
                if v:
                    vals[mod] = np.array(v)
            ax = axs[gi, mi]
            if not vals:
                continue
            allv = np.concatenate(list(vals.values()))
            lo = max(allv.min(), 1e-2)
            bins = np.geomspace(lo, max(allv.max(), 2 * lo) * 1.05, 30)
            for ci, (mod, v) in enumerate(vals.items()):
                ref = mod == "FE floor"
                ax.hist(np.clip(v, lo, None), bins=bins, histtype="step", lw=2.6 if ref else 1.6,
                        color="black" if ref else cols((ci - 1) % cols.N), label=f"{mod} (median {np.median(v):.2g})")
            ax.set_xscale("log")
            ax.set_title(f"{gname}\n{label}", fontsize=9)
            ax.set_xlabel("% of the dataset's seed variance" if m != "W2" else "x100 of S_QOI", fontsize=8)
            ax.set_ylabel("geometries")
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--node", help="only this node's jobs (jobs.txt column 1)")
    ap.add_argument("--jobs", nargs="*")
    ap.add_argument("--datasets", nargs="*", default=list(SPECS), choices=list(SPECS))
    ap.add_argument("--sets", nargs="*", help="NAME=DIR: score these directories instead of the r19 jobs (one dataset)")
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--geometries", type=int, default=0, help="smoke test: first N geometries of each group")
    ap.add_argument("--workers", type=int, default=8, help="processes reading rollout files")
    ap.add_argument("--rescore", action="store_true", help="ignore the cache")
    ap.add_argument("--out", help="default output/metric_pca/r19")
    a = ap.parse_args()
    if a.sets and len(a.datasets) != 1:
        ap.error("--sets needs exactly one --datasets")
    log = lambda *x: print(*x, flush=True)
    out = Path(a.out) if a.out else ROOT / "output/metric_pca/r19"
    jobs = [] if a.sets else [j for j in plots.read_jobs(HERE.parent) if (not a.node or j["node"] == a.node)
                              and (not a.jobs or j["job"] in a.jobs)]
    for ds in a.datasets:
        if a.sets:
            sets = {k: str(ROOT / v) for k, v in (x.split("=", 1) for x in a.sets)}   # an absolute v stays itself
            for k, v in sets.items():
                if not field_scores.rollout_files(v) and not any(Path(v).glob("sample*.npy")):
                    ap.error(f"--sets {k}: no rollout_sample*.h5 or sample*.npy in {v}")
        else:
            sets = {}
            for j in jobs:
                cfg = plots.cfg_values(j["infer"])
                ev = cfg.get("eval_dataset") or cfg.get("infer_dataset") or ""
                if Path(ev).name != SPECS[ds]["infer"] or str(cfg.get("save_rollouts", "")).lower() != "true":
                    continue
                d = plots.method_path(j["method"], cfg["inference_output_dir"])
                if field_scores.rollout_files(d):
                    sets[j["job"]] = str(d)
                else:
                    log(f"  {j['job']}: no rollouts yet in {d}")
            if not sets:
                log(f"{ds}: no rollouts")
                continue
        out.mkdir(parents=True, exist_ok=True)
        cache_p = out / f"{ds}_cache.json"
        cache = {} if a.rescore or not cache_p.is_file() else json.load(open(cache_p))

        def save_cache():
            tmp = Path(str(cache_p) + ".tmp")
            tmp.write_text(json.dumps(cache))
            os.replace(tmp, cache_p)
        res = run(ds, sets, out, a.splits, a.geometries, a.workers, cache, save_cache, log)
        save_cache()
        table(ds, res, log)
        log(f"\nwrote {out / f'{ds}_scores.json'} and .png\n")


if __name__ == "__main__":
    main()
