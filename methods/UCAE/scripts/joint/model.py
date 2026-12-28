"""Universal CAE encoder/decoder (paper/encoder_method), reduced size for one 8 GB GPU.

Encoder: value tokenizer (no name) -> + identity (name, state, tag) -> per-node channel attention + 2-query pooling
         -> + position, size -> node tokens H -> FPS supernodes (3-NN mean) -> Perceiver latent Z (M tokens).
Decoder: query (position, identity) cross-attends to Z -> compressed value v; scale head -> log10 s.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

N_STATES = 3
SEQ_CHUNK = 32768        # per-node channel attention runs one short sequence per node; CUDA grid y/z limit is 65,535


def fourier(v, n=8):
    """gamma of Eq. (fourier): [v, sin(2^j pi v), cos(2^j pi v)], j = 0..n-1 -> last dim 2n+1."""
    f = (2.0 ** torch.arange(n, device=v.device, dtype=v.dtype)) * math.pi
    a = v[..., None] * f
    return torch.cat([v[..., None], a.sin(), a.cos()], -1)


def gamma3(x):
    return fourier(x).flatten(-2)          # (..., 3) -> (..., 51)


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class Periodic(nn.Module):
    """phi of Eq. (periodic), learnable frequencies initialised log-uniformly in [1/8, 16]."""
    def __init__(self, n=8):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        u = torch.rand(n, generator=g)
        self.c = nn.Parameter(torch.exp(math.log(1 / 8) + u * (math.log(16) - math.log(1 / 8))))

    def forward(self, v):
        a = 2 * math.pi * v[..., None] * self.c
        return torch.cat([v[..., None], a.sin(), a.cos()], -1)


class MHA(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)

    def forward(self, x, y, mask=None):
        """x (B, Lq, d), y (B, Lk, d), mask (B, Lk) bool, True = attend."""
        B, Lq, d = x.shape
        Lk, h = y.shape[1], self.h
        q = self.q(x).view(B, Lq, h, d // h).transpose(1, 2)
        k, v = self.kv(y).view(B, Lk, 2, h, d // h).permute(2, 0, 3, 1, 4)
        am = None if mask is None else mask[:, None, None, :]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=am)
        return self.o(o.transpose(1, 2).reshape(B, Lq, d))


class Block(nn.Module):
    """Pre-LN attention block; self-attention if y is None."""
    def __init__(self, d, h):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = MHA(d, h)
        self.ff = mlp(d, 4 * d, d)

    def forward(self, x, y=None, mask=None):
        xn = self.n1(x)
        yn = xn if y is None else self.n3(y)
        x = x + self.att(xn, yn, mask)
        return x + self.ff(self.n2(x))


@torch.no_grad()
def fps(x, valid, m):
    """Farthest point sampling. x (B, N, 3), valid (B, N) -> (B, m) indices."""
    B, N, _ = x.shape
    idx = torch.zeros(B, m, dtype=torch.long, device=x.device)
    dist = torch.full((B, N), float("inf"), device=x.device)
    dist[~valid] = -1.0
    far = torch.zeros(B, dtype=torch.long, device=x.device)
    ar = torch.arange(B, device=x.device)
    for i in range(m):
        idx[:, i] = far
        c = x[ar, far][:, None, :]
        d = ((x - c) ** 2).sum(-1)
        dist = torch.minimum(dist, d)
        dist[~valid] = -1.0
        far = dist.argmax(-1)
    return idx


@torch.no_grad()
def knn(qx, x, valid, k, budget=2 ** 25):
    """k nearest valid nodes of every query. qx (B, Q, 3), x (B, N, 3), valid (B, N) bool or None
    -> idx (B, Q, k), dist (B, Q, k) ascending; dist = inf where a sample has fewer than k valid nodes."""
    with torch.autocast("cuda", enabled=False):
        qx, x = qx.float(), x.float()
        B, Q, _ = qx.shape
        N = x.shape[1]
        k = min(k, N)
        step = max(1, budget // (B * N))                         # at most `budget` distances at a time
        idx, dist = [], []
        for c0 in range(0, Q, step):
            d = ((qx[:, c0:c0 + step, None] - x[:, None]) ** 2).sum(-1)       # exact differences (torch.cdist is slow here)
            if valid is not None:
                d = d.masked_fill(~valid[:, None, :], float("inf"))
            t = d.topk(k, dim=-1, largest=False)
            idx.append(t.indices); dist.append(t.values.sqrt())
        return torch.cat(idx, 1), torch.cat(dist, 1)


class UCAE(nn.Module):
    def __init__(self, n_names, d=128, heads=4, n_super=256, n_latent=128, depth=4, dec_layers=2, tag_dim=64, use_proc=True,
                 n_states=N_STATES, bottleneck=0, knn_k=0, sfeat=False, bind=False, spath=False):
        super().__init__()
        self.use_proc = use_proc
        self.knn_k = knn_k                                        # > 0: the decoder reads the k nearest node tokens only
        self.sfeat = sfeat                                        # log10 s enters through Fourier features
        self.bind = bind                                          # the identity gates the value token and the read-out
        self.spath = spath                                        # scale path: [scale feature, zeta, identity] of every channel -> node token
        if spath:
            self.mlp_sc = mlp((17 if sfeat else 1) + 1 + d, d, d)
        if bind:
            self.gate_e = nn.Linear(d, d)
            self.gate_q = nn.Linear(d, d)
        if knn_k:
            self.mlp_r = mlp(51, d, d)                            # relative position of a neighbour, scale-free
        self.r = bottleneck                                       # > 0: per-node latent of r numbers (compression)
        if bottleneck:
            self.down = nn.Linear(d, bottleneck)                  # node content (before position) -> r
            self.up = nn.Linear(bottleneck, d)
        self.d, self.n_super, self.unk = d, n_super, n_names      # name id n_names = <unk>
        self.tag_dim = tag_dim
        # value tokenizer: [phi(v) 17, log10 s / 10, zeta] -> d
        self.phi = Periodic(8)
        self.mlp_v = mlp(17 + (17 if sfeat else 1) + 1, d, d)
        # identity
        self.w_name = nn.Embedding(n_names + 1, d)
        self.w_state = nn.Embedding(n_states, d)              # cur, next, none (+ prev for second-order dynamics)
        self.w_tag = nn.Linear(tag_dim, d, bias=False)
        # per-node aggregation
        self.e_empty = nn.Parameter(torch.randn(d) * 0.02)   # always-present token = e_empty for nodes without channels
        self.sab = Block(d, heads)
        self.pool_q = nn.Parameter(torch.randn(2, d) * 0.02)
        self.pool = MHA(d, heads)
        self.pool_n = nn.LayerNorm(d)
        self.w_o = nn.Linear(2 * d, d)
        self.mlp_p = mlp(51 + 17, d, d)
        self.e_static = nn.Parameter(torch.zeros(d))
        # processor (minimal): supernodes + Perceiver. use_proc=False: the decoder reads the node tokens H directly
        if use_proc:
            self.mlp_n = mlp(d + 51, d, d)
            self.sup_pos = mlp(51, d, d)
            self.latents = nn.Parameter(torch.randn(n_latent, d) * 0.02)
            self.cross = Block(d, heads)
            self.selfs = nn.ModuleList([Block(d, heads) for _ in range(depth)])
            self.zn = nn.LayerNorm(d)
        # decoder
        self.mlp_q = mlp(51 + d, d, d)
        self.dec = nn.ModuleList([Block(d, heads) for _ in range(dec_layers)])
        self.mlp_o = nn.Sequential(nn.LayerNorm(d), mlp(d, d, 1))
        self.mlp_s = mlp(2 * d, d, 1)

    # ---------------------------------------------------------------- identity
    def identity(self, names, states, tags, use_tag):
        """names, states (B, K) long; tags (B, K, 64); use_tag (B, K) bool -> (B, K, d)."""
        e = self.w_name(names) + self.w_state(states)
        return e + self.w_tag(tags) * use_tag[..., None].to(tags.dtype)

    # ---------------------------------------------------------------- encoder
    def encode(self, b, sel=None):
        """sel (B, N) bool: the nodes to encode (default: every valid node). The encoder never mixes nodes, so the
        token of a node does not depend on which other nodes are encoded; the tokens of the others stay zero."""
        x, nvalid = b["x"], b["node_valid"]                      # (B, N, 3), (B, N)
        y, bm = b["vals"], b["bmask"]                            # (B, N, K), bool
        logs, zeta = b["log_s"], b["zeta"]                       # (B, K) log10 of the visible scale, flag
        B, N, K = y.shape
        sel = nvalid if sel is None else sel
        bi = sel.nonzero()[:, 0]                                 # sample of every selected node, (n,)
        n = bi.shape[0]
        y, bm = y[sel], bm[sel]                                  # (n, K)
        v = torch.asinh(torch.where(bm, y, torch.zeros_like(y)) / (10.0 ** logs)[bi])
        fs = fourier(logs / 3) if self.sfeat else (logs / 10)[..., None]          # (B, K, 17 or 1)
        feat = torch.cat([self.phi(v), fs[bi], zeta[bi][..., None]], -1)
        e = self.identity(b["names"], b["states"], b["tags"], b["enc_tag"])
        z = self.mlp_v(feat)
        if self.bind:                                            # multiplicative binding: the identity selects where the value is written
            z = z * (2 * torch.sigmoid(self.gate_e(e)))[bi]
        z = z + e[bi]                                            # (n, K, d)
        tok = torch.cat([self.e_empty.expand(n, 1, self.d), z], 1)
        msk = torch.cat([torch.ones(n, 1, dtype=torch.bool, device=x.device), bm], 1)
        sel = sel.reshape(-1)
        a = []
        for c0 in range(0, tok.shape[0], SEQ_CHUNK):             # SDPA grid limit: <= 65,535 sequences per call
            t, m = tok[c0:c0 + SEQ_CHUNK], msk[c0:c0 + SEQ_CHUNK]
            t = self.sab(t, mask=m)
            q = self.pool_q[None].expand(t.shape[0], 2, self.d)
            pooled = self.pool(q, self.pool_n(t), m)             # (n, 2, d)
            a.append(self.w_o(pooled.reshape(-1, 2 * self.d)))
        a = torch.cat(a, 0)
        if self.spath:                                           # the scale of every channel present at the node, bound to its identity
            u = self.mlp_sc(torch.cat([fs, zeta[..., None].to(fs.dtype), e], -1))            # (B, K, d)
            a = a + (u[bi] * bm[..., None].to(u.dtype)).sum(1).to(a.dtype)
        h = torch.zeros(B * N, self.d, device=x.device, dtype=a.dtype)
        h[sel] = a
        h = h.view(B, N, self.d)
        if self.r:                                               # the latent: r numbers per node; position re-added below
            h = self.up(self.latent(h))
        logL = b["logL"]                                       # (B,)
        pos = torch.cat([gamma3(x), fourier(logL / 3)[:, None, :].expand(B, N, 17)], -1)
        h = h + self.mlp_p(pos) + self.e_static
        return h

    def latent(self, h):
        """Bottleneck latent (B, N, r): what would be stored or transmitted per node (plus 1 scale per channel)."""
        return self.down(h)

    def process(self, h, b):
        x, nvalid = b["x"], b["node_valid"]
        B, N, d = h.shape
        m = self.n_super
        si = fps(x.float(), nvalid, m)                           # (B, m)
        xs = torch.gather(x, 1, si[..., None].expand(B, m, 3))
        d2 = torch.cdist(x.float(), xs.float())                  # (B, N, m)
        nn3 = d2.topk(3, dim=-1, largest=False).indices          # (B, N, 3)
        xn = torch.gather(xs[:, None].expand(B, N, m, 3), 2, nn3[..., None].expand(B, N, 3, 3))
        msg = self.mlp_n(torch.cat([h[:, :, None].expand(B, N, 3, d), gamma3(x[:, :, None] - xn)], -1))
        w = nvalid[:, :, None].expand(B, N, 3).to(msg.dtype)
        tgt = (nn3 + torch.arange(B, device=x.device)[:, None, None] * m).reshape(-1)
        u = torch.zeros(B * m, d, device=x.device, dtype=msg.dtype).index_add_(0, tgt, (msg * w[..., None]).reshape(-1, d))
        cnt = torch.zeros(B * m, device=x.device, dtype=msg.dtype).index_add_(0, tgt, w.reshape(-1))
        u = (u / cnt.clamp(min=1)[:, None]).view(B, m, d) + self.sup_pos(gamma3(xs))
        z = self.latents[None].expand(B, -1, -1)
        z = self.cross(z, u)
        for blk in self.selfs:
            z = blk(z)
        return self.zn(z)

    def memory(self, h, b):
        """What the decoder reads: the latent Z (with processor) or the node tokens H and their validity mask."""
        if self.use_proc:
            return self.process(h, b), None
        return h, b["node_valid"]

    def decode(self, z, b, mask=None):
        """Queries: qx (B, Q, 3), qk (B, Q) channel index, qvalid (B, Q). Returns v_hat (B, Q), log10 s_hat (B, K)."""
        e = self.identity(b["qnames"], b["states"], b["tags"], b["enc_tag"])   # query identity, (B, K, d)
        eq = torch.gather(e, 1, b["qk"][..., None].expand(-1, -1, self.d))
        q = self.mlp_q(torch.cat([gamma3(b["qx"]), eq], -1))
        if self.knn_k:
            q = self.local_read(q, z, b, mask)
        else:
            for blk in self.dec:
                q = blk(q, z, mask)
        if self.bind:                                            # the query identity selects what is read out
            q = q * 2 * torch.sigmoid(self.gate_q(eq))
        with torch.autocast("cuda", enabled=False):              # float16 resolves 0.004 at |v| > 4: the head runs in float32
            v = self.mlp_o(q.float()).squeeze(-1)
        if mask is None:
            zm = z.mean(1, keepdim=True)
        else:
            w = mask[..., None].to(z.dtype)
            zm = (z * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp(min=1)
        ls = self.mlp_s(torch.cat([zm.expand(-1, e.shape[1], -1), e], -1)).squeeze(-1)
        return v, ls

    def local_read(self, q, z, b, mask):
        """Each query cross-attends to its k nearest node tokens; every token carries its relative position
        (x_i - x_q) / r_k, r_k = distance of the k-th neighbour (independent of the mesh density)."""
        B, Q, d = q.shape
        idx, dist = b["_knn"] if "_knn" in b else knn(b["qx"], b["x"], mask, self.knn_k)       # (B, Q, k)
        k = idx.shape[-1]
        bi = torch.arange(B, device=q.device)[:, None, None]
        ok = torch.isfinite(dist)
        rel = (b["x"][bi, idx] - b["qx"][:, :, None]).float()
        rk = torch.where(ok, rel.norm(dim=-1), torch.zeros_like(dist)).amax(-1).clamp(min=1e-12)
        rel = torch.where(ok[..., None], rel / rk[..., None, None], torch.zeros_like(rel))
        mem = (z[bi, idx] + self.mlp_r(gamma3(rel).to(z.dtype))).reshape(B * Q, k, d)
        q, ok = q.reshape(B * Q, 1, d), ok.reshape(B * Q, k)
        ok[:, 0] = True                                           # a row without any valid node (padding) stays finite
        allok = bool(ok.all())
        out = []
        for c0 in range(0, B * Q, SEQ_CHUNK):
            t, m = q[c0:c0 + SEQ_CHUNK], mem[c0:c0 + SEQ_CHUNK]
            mk = None if allok else ok[c0:c0 + SEQ_CHUNK]
            for blk in self.dec:
                t = blk(t, m, mk)
            out.append(t)
        return torch.cat(out, 0).view(B, Q, d)

    def forward(self, b):
        if self.knn_k and self.training and not self.use_proc:
            # training with the local read: only the neighbours of the queries are encoded (same result, less memory);
            # the scale head then reads the mean of these tokens instead of all
            b = dict(b)
            b["_knn"] = knn(b["qx"], b["x"], b["node_valid"], self.knn_k)
            sel = torch.zeros_like(b["node_valid"]).scatter_(1, b["_knn"][0].flatten(1), True) & b["node_valid"]
            return self.decode(self.encode(b, sel), b, sel)
        h = self.encode(b)
        z, mask = self.memory(h, b)
        return self.decode(z, b, mask)
