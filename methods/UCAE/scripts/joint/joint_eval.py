"""Reconstruction error on the evaluation sets of Ariadne's joint benchmark, with Ariadne's metric
(ariadne/joint/metrics.py): per field, rel-L1 % = 100 sum|x_hat - x| / sum|x| pooled over all items and points of the
set, physical units; the mean of a set is the average over its dynamic fields (a static field is listed, not averaged).

Two decoded scales: 'input' = mean |x| of the channel (one number per channel, stored with the latent) and
'decoded' = the scale head's estimate.

  python joint_eval.py --run runs/joint_a --root <shards> [--split test] [--sets riemann2d ...] [--stride 10] [--offnode 0.5]
  -> runs/joint_a/<checkpoint>/<split>[_off50][_s10]__<set>.json, one file per set; sets that are finished for these very
     weights ("weights" in the file = md5 of the checkpoint) are skipped. A training set of the run that is not in <shards> is an error.

Further passes (each with its own file name):
  --stress unk|one|two|scale|size|shift   the same items described differently (STRESS below)
  --part 16                               tokens on every 16th node only, the error over all nodes
  --step 0.05                             input values rounded to multiples of 0.05 mean |x| (what a storage codec returns)
  --rate 4 8                              4 numbers of 8 bits per node (runs with --code)
  --tags 4                                mean of 4 reconstructions with different random tags: how much of the error comes from the tags

"by_size" of a result: error by the size of the value, bins of |asinh(y / s)| with the edges BINS.
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

import h5data
import joint_data as J
import joint_store
from joint_model import UCAE2


def device():
    """The GPU, or the CPU for tests. A card that was asked for by number and does not answer is an error, not a reason to use the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1"):
        raise SystemExit(f"GPU {os.environ['CUDA_VISIBLE_DEVICES']} cannot be used")
    return torch.device("cpu")


def make_model(args):
    g = args.get
    m = UCAE2(len(J.VOCAB), d=args["d"], heads=g("heads", 4), use_proc=False, n_states=h5data.N_STATES, bottleneck=args["bottleneck"],
              knn_k=args["knn"], sfeat=True, spath=args["spath"], dec_layers=args["dec_layers"], own=g("own", False), fit=g("fit", 0),
              msg=g("msg", 0), rel_n=g("rel_n", 8), dbias=g("dbias", False), content=g("content", False), nologs=g("nologs", False),
              phi_n=g("phi_n", 8), step_in=g("p_step", 0) > 0, code=g("code", False), sdetach=g("sdetach", False))
    m.tag, m.known = g("tag", "normal"), g("known")          # how the tags are drawn; the names that occur in the training sets
    return m


# The same items described differently; a universal encoder-decoder should not care.
STRESS = dict(unk=dict(unk=True),                             # no channel has a name
              one=dict(unk=True, n_ch=1),                     # one channel alone, without a name
              two=dict(n_ch=2),                               # two of the channels
              scale=dict(dlog=3.0),                           # values in a unit 1000 times smaller
              size=dict(dL=0.3),                              # lengths in a unit 2 times smaller
              shift=dict(dx=0.1))                             # the domain moved by 5 % of its width


BINS = (1, 2, 3, 4, 6)                                        # edges of |asinh(y / s)| for "by_size"

# test items that Ariadne leaves out of its own numbers (rubber: the solver did not converge), 251 of 256 remain
EXCLUDE = {("olbc_sqh_rubber", "test"): [34, 77, 138, 223, 231]}


class Items(torch.utils.data.Dataset):
    """Whole items: all input nodes, all query nodes, their k nearest input nodes. max_q: at most so many query nodes
    (at random, for the validation during training). part = m: only every m-th node is encoded, all nodes are asked for."""
    def __init__(self, src, idx, k, offnode=0.0, seed=1, max_q=0, own=False, tag="normal", known=None, stress=None, part=1, n_tags=1):
        self.src, self.idx, self.k, self.off, self.seed, self.max_q = src, idx, k, offnode, seed, max_q
        self.own, self.tag, self.known, self.stress, self.part = own, tag, known, stress or {}, part
        self.n_tags = n_tags

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, a):
        torch.set_num_threads(1)
        i, s = int(self.idx[a]), self.src
        geo = s.geometry(i)
        read, valid, sc, zeta = s.reader(i)
        ch, t = np.flatnonzero(valid), self.stress
        if t.get("n_ch"):                                     # only a few channels of the item, always the same ones
            ch = np.sort(np.random.default_rng([self.seed, i, 2]).permutation(ch)[:t["n_ch"]])
        every = np.arange(geo.n)
        p = np.random.default_rng([self.seed, i]).permutation(geo.n)
        if self.off > 0:
            m = int(round(self.off * geo.n))
            qn, inn = np.sort(p[:min(m, self.max_q or m)]), np.sort(p[m:])
            d, nb = cKDTree(geo.pts[inn]).query(geo.pts[qn], k=self.k)
        else:
            qn = inn = every
            if self.max_q and self.max_q < geo.n:
                qn = np.sort(p[:self.max_q])
            if self.part > 1:                                 # fewer nodes than neighbours: at least k nodes are encoded
                inn, tree = geo.part(max(1, min(self.part, geo.n // self.k)), 0)
                d, nb = tree.query(geo.pts[qn], k=self.k)
                if self.own:
                    d[d[:, 0] == 0, 1:] = np.inf
            elif self.own:                                    # the query node itself, nothing else
                nb, d = np.repeat(qn[:, None], self.k, 1), np.full((len(qn), self.k), np.inf)
                d[:, 0] = 0
            else:
                nb, d = geo.nn(qn, self.k)
        g = 10.0 ** t.get("dlog", 0.0)
        y = read(every)[:, ch] * g
        names = s.names[ch].copy()
        names[names < 0] = len(J.VOCAB)
        if self.known is not None:                            # a name that no training set has: its embedding is still random
            names[~np.isin(names, self.known)] = len(J.VOCAB)
        if t.get("unk"):
            names[:] = len(J.VOCAB)
        r = np.random.default_rng([self.seed, i, 1])
        tags = np.stack([J.codes(r, len(ch)) if self.tag == "code" else r.standard_normal((len(ch), 64)).astype(np.float32)
                         for _ in range(self.n_tags)])
        on = J.tag_needed(names, names, s.states[ch], len(J.VOCAB)) if self.tag == "needed" else np.ones(len(ch), bool)
        c = getattr(read, "offset", np.zeros(len(valid)))[ch] * g                                      # y = c + s sinh(v)
        x = geo.x + np.float32(t["dx"]) if "dx" in t else geo.x
        return dict(item=i, ch=ch, x=x[inn], qx=x[qn], y_in=y[inn].astype(np.float32), y=y[qn] + c, c=c, s=sc[ch] * g, size=read.size[ch] * g, zeta=zeta[ch],
                    names=names, states=s.states[ch], tags=tags, tag_on=on, nb=np.asarray(nb, np.int64), nbd=np.asarray(d, np.float32),
                    logL=geo.logL + t.get("dL", 0.0))


@torch.no_grad()
def reconstruct(model, it, chunk=2 ** 16, amp=False):
    """-> v_hat (Q, K), log10 s_hat (K,). float32 unless amp: rounding in float16 / bfloat16 would add to the error.
    it["step"] (K,): rounding step of the stored values in units of s; it["n_num"], it["n_bit"]: numbers per node and bits per number."""
    dev = next(model.parameters()).device
    K, N, Q = len(it["ch"]), len(it["x"]), len(it["qx"])
    t = lambda a, dt=None: torch.as_tensor(a, dtype=dt).to(dev)[None]
    b = dict(log_s=t(np.log10(it["s"]), torch.float32), zeta=t(it["zeta"]), names=t(it["names"]), qnames=t(it["names"]), states=t(it["states"]),
             tags=t(it["tags"]), enc_tag=torch.ones(1, K, dtype=torch.bool, device=dev), tag_on=t(it["tag_on"]), logL=t(it["logL"], torch.float32))
    if "step" in it:
        b["step"] = t(it["step"], torch.float32) * (1 - b["zeta"]).float()
    if "n_num" in it:
        b.update(n_num=t(it["n_num"], torch.long), n_bit=t(it["n_bit"], torch.long))
    x, y = t(it["x"]), t(it["y_in"])
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp and dev.type == "cuda"):
        h = []
        step = max(1, chunk // K)
        for a in range(0, N, step):
            n = min(step, N - a)
            h.append(model.encode(dict(b, x=x[:, a:a + n], vals=y[:, a:a + n], node_valid=torch.ones(1, n, dtype=torch.bool, device=dev),
                                       bmask=torch.ones(1, n, K, dtype=torch.bool, device=dev))))
        h = torch.cat(h, 1)
        qx, nb, nbd = t(it["qx"]), t(it["nb"]), t(it["nbd"])
        if model.fit:                                        # the values at all encoded nodes, once per item
            b["_tab"] = model.table(h, dict(b, x=x))
        out = []
        for a in range(0, Q, step):
            n = min(step, Q - a)
            rep = lambda z: z[:, a:a + n].repeat_interleave(K, 1)
            v, ls = model.decode(h, dict(b, x=x, qx=rep(qx), qk=torch.arange(K, device=dev).repeat(n)[None], _knn=(rep(nb), rep(nbd))))
            out.append(v.float().view(n, K))
    return torch.cat(out).cpu().numpy().astype(np.float64), ls.float()[0].cpu().numpy().astype(np.float64)


def evaluate(model, sources, stride=1, max_items=None, offnode=0.0, workers=4, log=print, max_q=0, stress=None, part=1, step=0.0,
             rate=None, tags=1):
    """{dataset: result}. sources: list of joint_data.Source; every `stride`-th item, at most max_items, evenly spaced.
    stress: a key of STRESS; part, step, rate = (numbers per node, bits per number): see the top of the file."""
    model.eval()
    res = {}
    for s in sources:
        t0 = time.time()
        idx = np.arange(0, s.n, stride)
        idx = np.setdiff1d(idx, EXCLUDE.get((s.name, s.split), []))
        if max_items and len(idx) > max_items:
            idx = idx[np.linspace(0, len(idx) - 1, max_items).round().astype(int)]
        F = s.F + s.S
        acc = np.zeros((len(idx), 2, F, 5))                    # item, (input, decoded) scale, field, (l1e, l1t, l2e, l2t, sum |x - mean|)
        se = np.full((len(idx), F), np.nan)
        big = np.zeros((F, len(BINS) + 1, 3))                  # field, size of the value, (number, sum |e|, sum of squared error in v)
        dl = torch.utils.data.DataLoader(Items(s, idx, max(model.knn_k, model.fit), offnode, 1, max_q, model.own, model.tag, model.known,
                                               STRESS[stress] if stress else None, part, tags), batch_size=None, num_workers=workers,
                                         prefetch_factor=2 if workers else None)
        for a, it in enumerate(dl):
            it = {k: (v.numpy() if torch.is_tensor(v) else v) for k, v in it.items()}
            if step:
                w = step * it["size"]                              # the same width in physical units whether or not s is the centered scale
                it.update(y_in=(np.round(it["y_in"] / w) * w).astype(np.float32), step=w / it["s"])
            if rate:
                it.update(n_num=rate[0], n_bit=rate[1])
            many = [reconstruct(model, dict(it, tags=g)) for g in it["tags"]]
            va, ls = (sum(q[j] for q in many) / len(many) for j in (0, 1))
            v = np.sinh(va) * (1.0 - it["zeta"])                  # a channel that is zero everywhere: the flag is stored, the answer is 0
            for m, sc in enumerate((it["s"], 10.0 ** ls)):
                y = it["y"]
                e = v * sc + it["c"] - y
                acc[a, m][it["ch"]] = np.stack([np.abs(e).sum(0), np.abs(y).sum(0), (e * e).sum(0), (y ** 2).sum(0),
                                                np.abs(y - y.mean(0)).sum(0)], 1)
            vt = np.arcsinh((it["y"] - it["c"]) / it["s"])
            d, w = np.abs(v * it["s"] + it["c"] - it["y"]), np.digitize(np.abs(vt), BINS)
            for j, k in enumerate(it["ch"]):
                for q, z in enumerate((None, d[:, j], (va[:, j] - vt[:, j]) ** 2 * (1 - it["zeta"][j]))):
                    big[k, :, q] += np.bincount(w[:, j], z, len(BINS) + 1)
            se[a, it["ch"]] = np.where(it["zeta"] > 0, np.nan, np.abs(ls - np.log10(it["s"])))
        out = {}
        tot = acc.sum(0)
        names = list(s.ds.fields) + list(s.ds.static_fields or [])
        for m, tag in enumerate(("input", "decoded")):
            r1 = {f: 100 * tot[m, k, 0] / tot[m, k, 1] for k, f in enumerate(names) if tot[m, k, 1] > 0}
            r2 = {f: 100 * float(np.sqrt(tot[m, k, 2] / tot[m, k, 3])) for k, f in enumerate(names) if tot[m, k, 3] > 0}
            rv = {f: 100 * tot[m, k, 0] / tot[m, k, 4] for k, f in enumerate(names) if tot[m, k, 4] > 0}
            with np.errstate(divide="ignore", invalid="ignore"):                    # error of an item: mean over its dynamic fields
                it1 = np.where(acc[:, m, :s.F, 1] > 0, 100 * acc[:, m, :s.F, 0] / acc[:, m, :s.F, 1], np.nan)
            it1 = [np.nanmean(q) for q in it1 if np.isfinite(q).any()]
            out[tag] = dict(per_field_relL1=r1, per_field_relL2=r2, per_field_rel_variation=rv,          # error / sum |x - mean of the item|
                            median_relL1=float(np.median(it1)) if it1 else float("nan"),
                            mean_rel_variation=float(np.mean([rv[f] for f in s.ds.fields if f in rv])),
                            mean_relL1=float(np.mean([r1[f] for f in s.ds.fields if f in r1])),
                            mean_relL2=float(np.mean([r2[f] for f in s.ds.fields if f in r2])))
        out["abs_dlog10_s"] = {f: float(np.nanmean(se[:, k])) for k, f in enumerate(names) if np.isfinite(se[:, k]).any()}
        out.update(type=s.typ, split=s.split, n_items=len(idx), n_items_split=s.n, offnode=offnode, seconds=time.time() - t0,
                   stress=stress, part=part, step=step, rate=rate, max_q=max_q, tags=tags,
                   by_size={f: dict(n=big[k, :, 0].astype(int).tolist(), abs_err=big[k, :, 1].tolist(), sq_err_v=big[k, :, 2].tolist())
                            for k, f in enumerate(names) if big[k, :, 0].any()})
        out["_acc"] = acc
        out["_items"] = idx
        res[s.name] = out
        if log:
            log(f"  {s.typ:9s} {s.name:20s} rel-L1 {out['input']['mean_relL1']:7.3f} % (input scale) {out['decoded']['mean_relL1']:8.3f} % (decoded)  "
                f"rel-L2 {out['input']['mean_relL2']:7.3f} %  n={len(idx)}/{s.n}  {out['seconds']:.0f}s  "
                + " ".join(f"{f}:{v:.2f}" for f, v in out["input"]["per_field_relL1"].items()))
    model.train()
    return res


def save(res, path):
    """JSON of the summary, .npz of the per-item sums (for paired comparisons)."""
    np.savez_compressed(os.path.splitext(path)[0] + "_items.npz",
                        **{f"{n}__{k[1:]}": r[k] for n, r in res.items() for k in ("_acc", "_items")})
    with open(path + ".tmp", "w") as f:
        json.dump({n: {k: v for k, v in r.items() if k[0] != "_"} for n, r in res.items()}, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)


def finished(path, mark):
    """The result file exists and was made with these weights."""
    if not os.path.exists(path):
        return False
    with open(path) as f:
        try:
            old = {r.get("weights") for r in json.load(f).values()}
        except ValueError:
            old = "unreadable"
    if old != {mark}:
        print(f"{path}: made with other weights ({old}), done again", flush=True)
    return old == {mark}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max_items", type=int, default=None)
    ap.add_argument("--offnode", type=float, default=0.0)
    ap.add_argument("--max_q", type=int, default=0, help="at most so many query nodes per item")
    ap.add_argument("--stress", choices=list(STRESS), default=None)
    ap.add_argument("--part", type=int, default=1)
    ap.add_argument("--step", type=float, default=0.0)
    ap.add_argument("--rate", type=int, nargs=2, default=None)
    ap.add_argument("--tags", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ckpt", default="model.pt")
    a = ap.parse_args()
    dev = device()
    if a.part > 1 and a.offnode:
        raise SystemExit("--part and --offnode do not combine")
    args = json.load(open(os.path.join(a.run, "args.json")))
    if a.rate and not args.get("code"):
        raise SystemExit("--rate needs a run with --code")
    have = joint_store.names(a.root)
    miss = [n for n in (a.sets or [n for v in args.get("train", {}).values() for n in v]) if n not in have]
    if miss:
        raise SystemExit(f"not in {a.root}: {miss}")
    model = make_model(args).to(dev)
    p = os.path.join(a.run, a.ckpt)
    model.load_state_dict(torch.load(p, map_location=dev, weights_only=True))
    with open(p, "rb") as f:
        mark = hashlib.md5(f.read()).hexdigest()[:12]
    out = os.path.join(a.run, os.path.splitext(a.ckpt)[0])
    os.makedirs(out, exist_ok=True)
    tag = a.split + (f"_off{round(100 * a.offnode)}" if a.offnode else "") + (f"_s{a.stride}" if a.stride > 1 else "") + \
        (f"_n{a.max_items}" if a.max_items else "") + (f"_{a.stress}" if a.stress else "") + (f"_part{a.part}" if a.part > 1 else "") + \
        (f"_step{a.step:g}" if a.step else "") + (f"_rate{a.rate[0]}x{a.rate[1]}" if a.rate else "") + (f"_tags{a.tags}" if a.tags > 1 else "") + \
        (f"_q{a.max_q}" if a.max_q else "")
    for v in J.build(a.root, a.split, a.sets, center=args.get("center", False)).values():
        for s in v[0]:
            f = os.path.join(out, f"{tag}__{s.name}.json")
            if finished(f, mark):
                continue
            r = evaluate(model, [s], a.stride, a.max_items, a.offnode, a.workers, lambda m: print(m, flush=True), a.max_q,
                         a.stress, a.part, a.step, a.rate, a.tags)
            r[s.name]["weights"] = mark
            save(r, f)


if __name__ == "__main__":
    main()
