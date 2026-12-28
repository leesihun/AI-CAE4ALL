"""UCAE2: the encoder-decoder of model.py plus the options that the improvement runs compare (joint_train.py).

With all options at their defaults it has the same weights (names, shapes, random initial values) and returns the same numbers
as model.UCAE, bit for bit. The encoder never mixes nodes, whatever the options.

decoder
  own      a query at an encoded node reads the token of that node only (joint_data.neighbours returns no other node)
  fit      > 0: between nodes, polynomials through the values decoded at the `fit` nearest nodes + a learned correction (implies own)
  msg      message-passing layers among the k tokens that a query reads
  rel_n    frequencies of the encoding of the relative position (8)
  dbias    distance bias in the read, one slope per head
encoder
  content  the token holds what the channels say, not the position and the size of the domain
  nologs   the token holds y / s only: the scale is stored next to the tokens
  phi_n    frequencies of the value tokenizer (8, up to 16; more: up to 2 * phi_n)
storage
  step_in  the rounding step of the stored input values is told to the value tokenizer (b["step"], units of s)
  code     the r numbers of a node (bottleneck) are rounded; how many numbers and bits varies per sample (b["n_num"], b["n_bit"])
  sdetach  the scale head does not train the encoder
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import MHA, N_STATES, SEQ_CHUNK, UCAE, Block, Periodic, fourier, gamma3, knn, mlp

CODE_N, CODE_B = (1, 2, 4, 8, 16), (0, 2, 4, 6, 8)       # numbers per node and bits per number of the rounded code (0 = not rounded)


class BiasMHA(MHA):
    """MHA that also takes an additive mask (B, heads, Lk)."""
    def forward(self, x, y, mask=None):
        if mask is None or mask.dtype == torch.bool:
            return super().forward(x, y, mask)
        B, Lq, d = x.shape
        Lk, h = y.shape[1], self.h
        q = self.q(x).view(B, Lq, h, d // h).transpose(1, 2)
        k, v = self.kv(y).view(B, Lk, 2, h, d // h).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, :, None, :].to(q.dtype))
        return self.o(o.transpose(1, 2).reshape(B, Lq, d))


def spd_solve(G, R):
    """X with G X = R for many small symmetric positive definite matrices: G (M, n, n), R (M, n, k). Gauss-Jordan elimination without
    pivoting in plain tensor operations: the library's batched solvers differ between torch versions, some work matrix by matrix."""
    n = G.shape[1]
    A = torch.cat([G, R], -1)
    for j in range(n):
        row = A[:, j:j + 1] / A[:, j:j + 1, j:j + 1]
        A = A - A[:, :, j:j + 1] * row
        A[:, j:j + 1] = row
    return A[..., n:]


def wls(rel, ok, ridge=1e-6):
    """Weighted least squares with a quadratic polynomial around the query; the weights are singular at a node, so the fit passes
    through it. rel (M, k, 3) = x_i - x_q, ok (M, k) bool -> t (M, k, 3) offsets / largest distance, w (M, k) weights with maximum 1,
    W (M, k): value at the query = sum_i W_i y_i, H (M, k, k): fitted values at the neighbours = H y.
    Geometry only: no gradient, float64."""
    with torch.no_grad(), torch.autocast(rel.device.type, enabled=False):
        z = torch.zeros((), dtype=torch.float64, device=rel.device)
        dd = torch.where(ok, rel.double().norm(dim=-1), z)
        r = dd.amax(-1, keepdim=True).clamp(min=1e-12)
        t, a = torch.where(ok[..., None], rel.double() / r[..., None], z), dd / r
        w = torch.exp(-(2 * a) ** 2) / (a ** 2 + 1e-6) * ok
        w = w / w.amax(-1, keepdim=True).clamp(min=1e-300)
        n = ok.sum(-1)[:, None, None]                             # few neighbours: lower degree
        x, y, c = t.unbind(-1)
        P = torch.stack([torch.ones_like(x), x, y, c, x * x, y * y, c * c, x * y, y * c, c * x], -1)
        P = torch.cat([P[..., :1], P[..., 1:4] * (n >= 5), P[..., 4:] * (n >= 12)], -1)
        Pw = (P * w[..., None]).transpose(1, 2)                   # (M, 10, k)
        G = Pw @ P
        g = torch.diagonal(G, dim1=1, dim2=2)
        s = (g + 1e-13 * g.sum(-1, keepdim=True) + 1e-300).rsqrt()                       # unit diagonal; flat directions stay at 0
        G = G * s[:, :, None] * s[:, None] + torch.diag_embed(torch.full_like(g, ridge))
        A = spd_solve(G, Pw * s[..., None]) * s[..., None]                                # (M, 10, k)
        A[:, 0] += (1 - A[:, 0].sum(-1, keepdim=True)) * w / w.sum(-1, keepdim=True).clamp(min=1e-300)                   # constants stay exact
        return t.float(), w.float(), A[:, 0].float(), (P @ A).float()


class UCAE2(UCAE):
    def __init__(self, n_names, d=128, heads=4, n_super=256, n_latent=128, depth=4, dec_layers=2, tag_dim=64, use_proc=False,
                 n_states=N_STATES, bottleneck=0, knn_k=8, sfeat=True, bind=False, spath=False,
                 own=False, fit=0, msg=0, rel_n=8, dbias=False, content=False, nologs=False, phi_n=8, step_in=False, code=False,
                 sdetach=False):
        super().__init__(n_names, d, heads, n_super, n_latent, depth, dec_layers, tag_dim, use_proc, n_states, bottleneck, knn_k, sfeat,
                         bind, spath)
        if not knn_k or not sfeat or use_proc:
            raise ValueError("UCAE2 is the nearest-token decoder without a processor, with Fourier features of the scale")
        if fit and (msg or dbias or bind):
            raise ValueError("fit does not combine with msg, dbias or bind")
        if code and bottleneck != CODE_N[-1]:
            raise ValueError(f"code needs a bottleneck of {CODE_N[-1]} numbers")
        self.own, self.fit, self.rel_n = bool(own or fit), fit, rel_n
        self.content, self.nologs, self.step_in, self.code, self.sdetach = content, nologs, step_in, code, sdetach
        if rel_n != 8:
            self.mlp_r = mlp(3 * (2 * rel_n + 1), d, d)
        if phi_n != 8:
            self.phi = Periodic(phi_n)
            with torch.no_grad():                                 # log-uniform in [1/8, 2 phi_n]
                self.phi.c.copy_(torch.exp(torch.linspace(math.log(1 / 8), math.log(2 * phi_n), phi_n)))
        if phi_n != 8 or step_in:
            self.mlp_v = mlp(2 * phi_n + 1 + 17 + 1 + 2 * step_in, d, d)
        if content:
            self.mlp_p = None
        if code:
            self.w_rate = nn.Embedding(len(CODE_N) * len(CODE_B), d)                      # tells the decoder the rate of the sample
            nn.init.zeros_(self.w_rate.weight)
        if msg:
            self.msg = nn.ModuleList([Block(d, heads) for _ in range(msg)])
        else:
            self.msg = ()
        self.beta = None
        if dbias:
            self.beta = nn.Parameter(torch.linspace(-3, 2, heads))
            for blk in self.dec:
                att = BiasMHA(d, heads)
                att.load_state_dict(blk.att.state_dict())
                blk.att = att
        if fit:
            self.mlp_c, self.mlp_f = mlp(4, d, d), mlp(5, d, d)   # decoded neighbour values, statistics of the fit
            self.out_f = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 5))
            nn.init.zeros_(self.out_f[1].weight)
            nn.init.zeros_(self.out_f[1].bias)
            with torch.no_grad():
                self.out_f[1].bias[2] = -3                        # start: half polynomial of v, half polynomial of sinh(v), 2 % weighted mean

    # ---------------------------------------------------------------- encoder
    def ident(self, b, which):
        """Identity of the channels, (B, K, d). b["tag_on"] (B, K) bool: the channels whose random tag is used (default: all)."""
        return self.identity(b[which], b["states"], b["tags"], b.get("tag_on", b["enc_tag"]))

    def encode(self, b, sel=None):
        """As model.UCAE.encode, with the options."""
        x, nvalid = b["x"], b["node_valid"]                      # (B, N, 3), (B, N)
        y, bm = b["vals"], b["bmask"]                            # (B, N, K), bool
        logs, zeta = b["log_s"], b["zeta"]                       # (B, K) log10 of the visible scale, flag
        B, N, K = y.shape
        sel = nvalid if sel is None else sel
        bi = sel.nonzero()[:, 0]                                 # sample of every selected node, (n,)
        n = bi.shape[0]
        y, bm = y[sel], bm[sel]                                  # (n, K)
        v = torch.asinh(torch.where(bm, y, torch.zeros_like(y)) / (10.0 ** logs)[bi])
        fs = fourier((logs * 0 if self.nologs else logs) / 3)    # (B, K, 17)
        feat = [self.phi(v), fs[bi], zeta[bi][..., None]]
        if self.step_in:                                         # rounding step of the stored values in units of s, 0 = exact values
            st = b["step"] if "step" in b else torch.zeros_like(logs)
            on = (st > 0).to(logs.dtype)
            feat.append(torch.stack([on, on * (1 + st.clamp(min=1e-6).log10() / 1.5)], -1)[bi])
        e = self.ident(b, "names")
        z = self.mlp_v(torch.cat(feat, -1))
        if self.bind:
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
        if self.spath:
            u = self.mlp_sc(torch.cat([fs, zeta[..., None].to(fs.dtype), e], -1))            # (B, K, d)
            a = a + (u[bi] * bm[..., None].to(u.dtype)).sum(1).to(a.dtype)
        h = torch.zeros(B * N, self.d, device=x.device, dtype=a.dtype)
        h[sel] = a
        h = h.view(B, N, self.d)
        if self.code:                                            # stored: the rounded numbers and the rate
            b = self.with_rate(b)
            h = self.up(self.round_code(self.latent(h), b)) + self.rate(b)
        elif self.r:
            h = self.up(self.latent(h))
        if not self.content:
            pos = torch.cat([gamma3(x), fourier(b["logL"] / 3)[:, None, :].expand(B, N, 17)], -1)
            h = h + self.mlp_p(pos)
        return h + self.e_static

    # ---------------------------------------------------------------- rounded node code
    def with_rate(self, b):
        """Without a rate: all numbers, not rounded."""
        if "n_num" in b:
            return b
        B, dev = b["log_s"].shape[0], b["log_s"].device
        return dict(b, n_num=torch.full((B,), CODE_N[-1], device=dev), n_bit=torch.zeros(B, dtype=torch.long, device=dev))

    @staticmethod
    def levels(b):
        return ((2.0 ** b["n_bit"].float() - 1) / 2).clamp(min=0.5)[:, None, None]

    def round_code(self, z, b, integers=False):
        """z (B, N, r) -> code in [-1, 1]: the first b['n_num'] numbers of every node, each on 2^b['n_bit'] levels (0 = not rounded);
        straight-through gradient. integers=True: what is stored."""
        with torch.autocast(z.device.type, enabled=False):
            z = torch.tanh(z.float())
            keep = torch.arange(z.shape[-1], device=z.device) < b["n_num"][:, None, None]
            S = self.levels(b)
            q = torch.round((z + 1) * S)
            if integers:
                return (q * keep).long()
            zq = torch.where(b["n_bit"][:, None, None] > 0, q / S - 1, z)
            return (z + (zq - z).detach()) * keep

    def unround(self, q, b):
        """Stored integers -> the same code as in training."""
        keep = torch.arange(q.shape[-1], device=q.device) < b["n_num"][:, None, None]
        return (q / self.levels(b) - 1) * keep

    def rate(self, b):
        a = torch.bucketize(b["n_num"], torch.tensor(CODE_N, device=b["n_num"].device))
        c = torch.bucketize(b["n_bit"], torch.tensor(CODE_B, device=b["n_bit"].device))
        return self.w_rate(a * len(CODE_B) + c)[:, None]

    # ---------------------------------------------------------------- decoder
    def query(self, x, e):
        """x (..., 3) position of the queries, e (..., d) identity of the queried channels."""
        return self.mlp_q(torch.cat([gamma3(x * 0 if self.content else x), e], -1))

    def decode(self, z, b, mask=None):
        e = self.ident(b, "qnames")                              # (B, K, d)
        eq = torch.gather(e, 1, b["qk"][..., None].expand(-1, -1, self.d))
        q = self.query(b["qx"], eq)
        if self.fit:
            return self.fit_read(q, e, z, b), self.scale_head(z, e, mask)
        q = self.local_read(q, z, b, mask)
        if self.bind:
            q = q * 2 * torch.sigmoid(self.gate_q(eq))
        with torch.autocast(q.device.type, enabled=False):
            v = self.mlp_o(q.float()).squeeze(-1)
        return v, self.scale_head(z, e, mask)

    def scale_head(self, z, e, mask):
        if mask is None:
            zm = z.mean(1, keepdim=True)
        else:
            w = mask[..., None].to(z.dtype)
            zm = (z * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp(min=1)
        if self.sdetach:
            zm, e = zm.detach(), e.detach()                      # the identity comes from layers the encoder uses too
        return self.mlp_s(torch.cat([zm.expand(-1, e.shape[1], -1), e], -1)).squeeze(-1)

    def local_read(self, q, z, b, mask):
        """As model.UCAE.local_read, with rel_n, msg and dbias."""
        B, Q, d = q.shape
        idx, dist = b["_knn"] if "_knn" in b else knn(b["qx"], b["x"], mask, self.knn_k)       # (B, Q, k)
        k = idx.shape[-1]
        bi = torch.arange(B, device=q.device)[:, None, None]
        ok = torch.isfinite(dist)
        rel = (b["x"][bi, idx] - b["qx"][:, :, None]).float()
        rk = torch.where(ok, rel.norm(dim=-1), torch.zeros_like(dist)).amax(-1).clamp(min=1e-12)
        rel = torch.where(ok[..., None], rel / rk[..., None, None], torch.zeros_like(rel))
        mem = (z[bi, idx] + self.mlp_r(fourier(rel, self.rel_n).flatten(-2).to(z.dtype))).reshape(B * Q, k, d)
        q, ok = q.reshape(B * Q, 1, d), ok.reshape(B * Q, k)
        ok[:, 0] = True                                           # a row without any valid node (padding) stays finite
        allok = bool(ok.all())
        read = None if allok else ok
        if self.beta is not None:                                 # every head has its own reach
            a2 = (rel ** 2).sum(-1).reshape(B * Q, 1, k)
            read = (-F.softplus(self.beta.float())[:, None] * 4 * a2).masked_fill(~ok[:, None], float("-inf"))         # (B Q, heads, k)
        out = []
        for c0 in range(0, B * Q, SEQ_CHUNK):
            t, m = q[c0:c0 + SEQ_CHUNK], mem[c0:c0 + SEQ_CHUNK]
            for blk in self.msg:                                  # the k tokens exchange messages; the encoder stays node-wise
                m = blk(m, None, None if allok else ok[c0:c0 + SEQ_CHUNK])
            mk = None if read is None else read[c0:c0 + SEQ_CHUNK]
            for blk in self.dec:
                t = blk(t, m, mk)
            out.append(t)
        return torch.cat(out, 0).view(B, Q, d)

    def own_read(self, z, e, b, bi, ni, ki):
        """Values v (P,) of channel ki at encoded node ni of sample bi, each read from the token of that node alone."""
        out = []
        r0 = self.mlp_r(fourier(torch.zeros(3, device=z.device), self.rel_n).flatten())          # relative position 0
        for c0 in range(0, max(len(bi), 1), SEQ_CHUNK):
            i, n, k = bi[c0:c0 + SEQ_CHUNK], ni[c0:c0 + SEQ_CHUNK], ki[c0:c0 + SEQ_CHUNK]
            q, m = self.query(b["x"][i, n], e[i, k])[:, None], (z[i, n] + r0)[:, None]
            for blk in self.dec:
                q = blk(q, m)
            with torch.autocast(z.device.type, enabled=False):
                out.append(self.mlp_o(q[:, 0].float()).squeeze(-1))
        return torch.cat(out)

    def table(self, z, b):
        """All values v (B, N, K) read from the own tokens: once per item in the evaluation (b["_tab"])."""
        B, N, K = z.shape[0], z.shape[1], b["names"].shape[1]
        g = torch.meshgrid(*[torch.arange(n, device=z.device) for n in (B, N, K)], indexing="ij")
        return self.own_read(z, self.ident(b, "qnames"), b, *[a.reshape(-1) for a in g]).view(B, N, K)

    def fit_read(self, q, e, z, b):
        """At an encoded node: the value read from its own token. Elsewhere: quadratic polynomials through the values v_i and sinh(v_i)
        of the nearest encoded nodes and their weighted mean (safe next to a singular point), mixed and corrected by the decoder; the
        correction is multiplied by 1 - (largest weight / sum of weights) and by the local misfit / spread, so it vanishes at a node and
        where the values are constant."""
        idx, dist = b["_knn"]                                     # (B, Q, k)
        bi, qk = torch.arange(idx.shape[0], device=q.device)[:, None, None], b["qk"][..., None]
        ok = torch.isfinite(dist)
        if "bmask" in b:                                          # only neighbours that hold the queried channel
            ok = ok & b["bmask"][bi, idx, qk]
        hid = ok.sum(-1) > 1                                      # the other queries sit on an encoded node (or have one neighbour)
        if "_tab" in b:
            v = b["_tab"][bi, idx[..., :1], qk][..., 0].float()
        else:
            s = ~hid
            v = z.new_zeros(hid.shape, dtype=torch.float32).masked_scatter(
                s, self.own_read(z, e, b, s.nonzero()[:, 0], idx[..., 0][s], b["qk"][s]))
        if not bool(hid.any()):
            return v
        idx, ok, qk, bi = idx[hid], ok[hid], qk[hid], hid.nonzero()[:, :1]                       # (M, k), (M, 1)
        if "_tab" in b:
            y = b["_tab"][bi, idx, qk].float()
        else:
            with torch.no_grad():                                 # the polynomial does not train the tokens; every (node, channel) once
                N, K = z.shape[1], b["names"].shape[1]
                u, inv = torch.unique((bi * N + idx) * K + qk, return_inverse=True)
                y = self.own_read(z, e, b, u // (N * K), u // K % N, u % K)[inv]
        x = b["x"]
        with torch.autocast(q.device.type, enabled=False):
            t, w, W, H = wls(x[bi, idx] - b["qx"][hid][:, None], ok)
            i0 = ok.float().argmax(-1, keepdim=True)              # nearest neighbour that holds the channel

            def poly(y):                                          # value at the query, at most half the neighbours' range outside of it
                c0 = y.gather(1, i0)
                dy = torch.where(ok, y - c0, torch.zeros_like(y))
                lo, hi = dy.amin(-1), dy.amax(-1)
                m = 0.5 * (hi - lo)
                return dy, c0[:, 0] + torch.minimum(torch.maximum((W * dy).sum(-1), lo - m), hi + m)
            dv, p1 = poly(y)
            p2 = torch.asinh(poly(torch.sinh(y.clamp(-12, 12)))[1])
            res = torch.where(ok, dv - torch.einsum("mij,mj->mi", H, dv), torch.zeros_like(dv))
            sw = w.sum(-1).clamp(min=1e-12)
            p0 = y.gather(1, i0)[:, 0] + (w * dv).sum(-1) / sw
            rho, sig = ((w * res ** 2).sum(-1) / sw).sqrt(), ((w * dv ** 2).sum(-1) / sw).sqrt()
            g, s1 = 1 - 1 / sw, 1 / (sig + 1e-5)
            c = lambda u: u.clamp(-10, 10)
            fn = torch.stack([c((y - p1[:, None]) * s1[:, None]) * ok, c(res * s1[:, None]), w, y * ok / 4], -1)
            fq = torch.stack([torch.log10(rho + 1e-5), torch.log10(sig + 1e-5), c((p2 - p1) * s1), p1 / 4, g], -1)
        k = self.knn_k
        mem = z[bi, idx[:, :k]] + self.mlp_r(fourier(t[:, :k], self.rel_n).flatten(-2)) + self.mlp_c(fn[:, :k])
        t, mk, out = (q[hid] + self.mlp_f(fq))[:, None], ok[:, :k].clone(), []
        mk[:, 0] = True
        for c0 in range(0, t.shape[0], SEQ_CHUNK):
            u, m = t[c0:c0 + SEQ_CHUNK], mem[c0:c0 + SEQ_CHUNK]
            for blk in self.dec:
                u = blk(u, m, mk[c0:c0 + SEQ_CHUNK])
            out.append(u[:, 0])
        with torch.autocast(q.device.type, enabled=False):
            o = self.out_f(torch.cat(out).float())
            vh = (torch.softmax(o[:, :3], -1) * torch.stack([p1, p2, p0], -1)).sum(-1) + g * (rho * o[:, 3] + sig * o[:, 4])
        return v.masked_scatter(hid, vh.to(v.dtype))
