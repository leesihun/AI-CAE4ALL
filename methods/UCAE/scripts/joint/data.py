"""Batches of masked channel samples for the universal encoder (paper Sec. 2.6)."""
import pickle
import numpy as np
import torch

from preprocess import VOCAB, NID, CACHE

UNK = len(VOCAB)


def rms_scale(y):
    """RMS over the finite entries; (s, zeta). s = 1, zeta = 1 for an all-zero channel."""
    f = y[np.isfinite(y)]
    if f.size == 0:
        return 1.0, 0.0
    s = float(np.sqrt(np.mean(f.astype(np.float64) ** 2)))
    return (1.0, 1.0) if s == 0 else (s, 0.0)


def normalise(coords):
    lo, hi = coords.min(0), coords.max(0)
    x0 = (lo + hi) / 2
    L = float((hi - lo).max() / 2)
    return (coords - x0) / L, L


class Data:
    unk = None            # id of <unk>; None = the module-level UNK (train.py sets it on the object, which reaches
                          # DataLoader workers started by spawn, where the module-level value would be the default)

    def __init__(self, datasets, split):
        self.ds = {}
        for name in datasets:
            with open(CACHE + name + ".pkl", "rb") as fh:
                d = pickle.load(fh)[split]
            for s in d:
                if "names_str" in s:
                    s["names"] = np.array([NID[n] for n in s["names_str"]])
                st = [rms_scale(s["vals"][:, k]) for k in range(s["vals"].shape[1])]
                s["s_true"] = np.array([a for a, _ in st])
                s["z_true"] = np.array([b for _, b in st])
            self.ds[name] = d
        self.names = list(self.ds)

    # ------------------------------------------------------------------ one item
    def item(self, rng, s, forward=None, ni=2048, nq=512, qmax=2048, p_full=0.3, p_part=0.3, p_name=0.1,
             nodes_in=None, nodes_q=None, recon=False, p_anon=0.0, q_off=0.0, _try=0):
        """p_name: the name of an input channel is replaced by <unk> in the encoder only (the query keeps the name).
        p_anon: the name is replaced by <unk> in the encoder and in the query; the channel is then identified by its
        state and its tag alone (an anonymous channel)."""
        unk = UNK if self.unk is None else self.unk
        if recon:
            return self.item_recon(rng, s, ni, nq, qmax, p_name, nodes_in, p_anon, q_off)
        fwd_arg = forward
        coords, vals = s["coords"], s["vals"]
        N, K = vals.shape
        xh, L = normalise(coords)
        idx_in = nodes_in if nodes_in is not None else rng.choice(N, min(N, ni), replace=False)
        idx_q = nodes_q if nodes_q is not None else rng.choice(N, min(N, nq), replace=False)
        present = np.isfinite(vals)
        role = s["role"]
        if forward is None:
            forward = rng.random() < 0.5
        if forward:
            full = role == 1
            part = np.zeros(K, bool)
        else:
            full = rng.random(K) < p_full
            part = (~full) & (rng.random(K) < p_part)
            if not full.any() and not part.any():
                full[rng.integers(K)] = True
            if K > 1 and full.all():                            # K = 1: the one channel stays hidden; the input is
                full[rng.integers(K)] = False                   # then the geometry alone (a coordinate-only problem)
        pin = present[idx_in]                                   # (Ni, K)
        bm = pin & ~full[None]
        hid_part = np.zeros_like(bm)
        for k in np.where(part)[0]:
            r = np.where(bm[:, k])[0]
            if len(r) < 4:
                part[k] = False
                continue
            h = rng.choice(r, len(r) // 2, replace=False)
            bm[h, k] = False
            hid_part[h, k] = True
        y_in = vals[idx_in]
        log_s, zeta = np.zeros(K, np.float32), np.zeros(K, np.float32)
        for k in range(K):
            if bm[:, k].any():
                sv, zv = rms_scale(y_in[bm[:, k], k])
                log_s[k], zeta[k] = np.log10(sv), zv
        enc_tag = bm.any(0)
        names = s["names"].copy()
        qnames = s["names"].copy()
        drop = enc_tag & (rng.random(K) < p_name)
        names[drop] = unk
        anon = enc_tag & (rng.random(K) < p_anon)
        names[anon] = unk
        qnames[anon] = unk
        # queries
        qx, qk, qv = [], [], []
        for k in np.where(full)[0]:
            r = idx_q[present[idx_q, k]]
            if len(r) == 0:
                continue
            qx.append(xh[r]); qk.append(np.full(len(r), k)); qv.append(np.arcsinh(vals[r, k] / s["s_true"][k]))
        for k in np.where(part)[0]:
            r = idx_in[hid_part[:, k]][:nq]
            sv = 10.0 ** log_s[k]
            qx.append(xh[r]); qk.append(np.full(len(r), k)); qv.append(np.arcsinh(vals[r, k] / sv))
        qx = np.concatenate(qx) if qx else np.zeros((0, 3), np.float32)
        qk = np.concatenate(qk) if qk else np.zeros(0, int)
        qv = np.concatenate(qv) if qv else np.zeros(0, np.float32)
        if len(qk) == 0 and nodes_q is None and _try < 8:      # a training item without any target: draw again
            return self.item(rng, s, fwd_arg if _try < 6 else True, ni, nq, qmax, p_full, p_part, p_name,
                             nodes_in, None, False, p_anon, q_off, _try + 1)
        if len(qk) > qmax:
            c = rng.choice(len(qk), qmax, replace=False)
            qx, qk, qv = qx[c], qk[c], qv[c]
        tags = rng.standard_normal((K, 64)).astype(np.float32)
        # scale target only for a hidden channel that has values: a channel without any value has no scale
        full_sup = full & present.any(0)
        return dict(x=xh[idx_in].astype(np.float32), vals=np.nan_to_num(y_in).astype(np.float32), bmask=bm,
                    log_s=log_s, zeta=zeta, names=names, qnames=qnames, states=s["states"], tags=tags,
                    enc_tag=enc_tag, qx=qx.astype(np.float32), qk=qk, qv=qv.astype(np.float32),
                    full=full_sup, hidden=full, log_s_true=np.log10(s["s_true"]).astype(np.float32),
                    logL=np.float32(np.log10(L)), L=L, idx_in=idx_in)

    def item_recon(self, rng, s, ni, nq, qmax, p_name, nodes_in, p_anon=0.0, q_off=0.0):
        """Reconstruction (autoencoding): every channel visible; queries = visible channels at input nodes.
        Scale target = the visible scale (the decoder must return the input's own scale).
        p_name: <unk> in the encoder only; p_anon: <unk> in the encoder and in the query (see item).
        q_off: share of the query nodes that are left out of the input (the decoder has to interpolate there)."""
        unk = UNK if self.unk is None else self.unk
        coords, vals = s["coords"], s["vals"]
        N, K = vals.shape
        xh, L = normalise(coords)
        idx_off = np.zeros(0, int)
        if nodes_in is not None:
            idx_in = nodes_in
        elif q_off > 0 and nq > 0 and N >= 8:
            n_off = min(int(round(q_off * min(nq, N))), N // 4)       # at most a quarter of a small mesh is held out
            perm = rng.permutation(N)
            idx_off, idx_in = perm[:n_off], perm[n_off:n_off + min(N - n_off, ni)]
        else:
            idx_in = rng.choice(N, min(N, ni), replace=False)
        y_in = vals[idx_in]
        bm = np.isfinite(y_in)
        log_s, zeta = np.zeros(K, np.float32), np.zeros(K, np.float32)
        for k in range(K):
            if bm[:, k].any():
                sv, zv = rms_scale(y_in[bm[:, k], k])
                log_s[k], zeta[k] = np.log10(sv), zv
        enc_tag = bm.any(0)
        names = s["names"].copy()
        qnames = s["names"].copy()
        drop = enc_tag & (rng.random(K) < p_name)
        names[drop] = unk
        anon = enc_tag & (rng.random(K) < p_anon)
        names[anon] = unk
        qnames[anon] = unk
        n_on = max(nq - len(idx_off), 0)
        qpos = rng.choice(len(idx_in), min(n_on, len(idx_in)), replace=False) if n_on > 0 else np.zeros(0, int)
        qx, qk, qv = [], [], []
        for k in np.where(enc_tag)[0]:
            r = qpos[bm[qpos, k]]
            if len(r):
                qx.append(xh[idx_in[r]]); qk.append(np.full(len(r), k)); qv.append(np.arcsinh(y_in[r, k] / 10.0 ** log_s[k]))
            o = idx_off[np.isfinite(vals[idx_off, k])]                # nodes that the encoder does not see
            if len(o):
                qx.append(xh[o]); qk.append(np.full(len(o), k)); qv.append(np.arcsinh(vals[o, k] / 10.0 ** log_s[k]))
        qx = np.concatenate(qx) if qx else np.zeros((0, 3), np.float32)
        qk = np.concatenate(qk) if qk else np.zeros(0, int)
        qv = np.concatenate(qv) if qv else np.zeros(0, np.float32)
        if len(qk) > qmax:
            c = rng.choice(len(qk), qmax, replace=False)
            qx, qk, qv = qx[c], qk[c], qv[c]
        tags = rng.standard_normal((K, 64)).astype(np.float32)
        return dict(x=xh[idx_in].astype(np.float32), vals=np.nan_to_num(y_in).astype(np.float32), bmask=bm,
                    log_s=log_s, zeta=zeta, names=names, qnames=qnames, states=s["states"], tags=tags,
                    enc_tag=enc_tag, qx=qx.astype(np.float32), qk=qk, qv=qv.astype(np.float32),
                    full=enc_tag.copy(), log_s_true=log_s.copy(), logL=np.float32(np.log10(L)), L=L, idx_in=idx_in)

    def batch(self, rng, bs, device="cuda", **kw):
        items = []
        for _ in range(bs):
            name = self.names[rng.integers(len(self.names))]
            d = self.ds[name]
            items.append(self.item(rng, d[rng.integers(len(d))], **kw))
        return collate(items, device, self.unk)


class BatchStream(torch.utils.data.IterableDataset):
    """Endless CPU batches for DataLoader workers (each worker its own random stream)."""
    def __init__(self, data, bs, seed, **kw):
        self.data, self.bs, self.seed, self.kw = data, bs, seed, kw

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        seed = list(self.seed) if isinstance(self.seed, (list, tuple)) else [self.seed]
        rng = np.random.default_rng(seed + [wi.id if wi else 0])
        while True:
            yield self.data.batch(rng, self.bs, device="cpu", **self.kw)


def collate(items, device="cuda", unk=None):
    unk = UNK if unk is None else unk
    B = len(items)
    N = max(len(it["x"]) for it in items)
    K = max(len(it["names"]) for it in items)
    Q = max(max(len(it["qk"]) for it in items), 1)
    b = dict(x=np.zeros((B, N, 3), np.float32), node_valid=np.zeros((B, N), bool),
             vals=np.zeros((B, N, K), np.float32), bmask=np.zeros((B, N, K), bool),
             log_s=np.zeros((B, K), np.float32), zeta=np.zeros((B, K), np.float32),
             names=np.full((B, K), unk), qnames=np.full((B, K), unk), states=np.full((B, K), 2),
             tags=np.zeros((B, K, 64), np.float32), enc_tag=np.zeros((B, K), bool),
             qx=np.zeros((B, Q, 3), np.float32), qk=np.zeros((B, Q), int), qv=np.zeros((B, Q), np.float32),
             qvalid=np.zeros((B, Q), bool), full=np.zeros((B, K), bool), log_s_true=np.zeros((B, K), np.float32),
             logL=np.zeros(B, np.float32))
    for i, it in enumerate(items):
        n, k, q = len(it["x"]), len(it["names"]), len(it["qk"])
        b["x"][i, :n] = it["x"]; b["node_valid"][i, :n] = True
        b["vals"][i, :n, :k] = it["vals"]; b["bmask"][i, :n, :k] = it["bmask"]
        for key in ["log_s", "zeta", "names", "qnames", "states", "enc_tag", "full", "log_s_true"]:
            b[key][i, :k] = it[key]
        b["tags"][i, :k] = it["tags"]
        b["qx"][i, :q] = it["qx"]; b["qk"][i, :q] = it["qk"]; b["qv"][i, :q] = it["qv"]; b["qvalid"][i, :q] = True
        b["logL"][i] = it["logL"]
    out = {}
    for key, v in b.items():
        t = torch.from_numpy(v)
        if t.dtype == torch.float64:
            t = t.float()
        out[key] = t if device == "cpu" else t.to(device, non_blocking=True)
    return out
