"""Encoder, decoder and stage-1 loss (design note 4, 5, 6.1).

Encoder (one, shared by table A and table B):
  h_ik = MLP_v(v_ik) + c_k,   c_k = MLP_c(vbar_k, ell_k) + e_k,   e_k = E[j(k)]   (name table E: n_name x d)
  L pre-LN Transformer blocks of self-attention over the K_i channels of ONE node (channels with B = 0 left out)
  t_i = MHA(q, LN(H), LN(H)): attention pooling with one learned query q -> token t_i (d)
Decoder (one MLP per node, input = token only):
  z <- z + W2 GELU(W1 LN(z) + b1) + b2   (M blocks, hidden 4d)
  o = W_out LN(z) + b_out;   O_i = reshape(o) (n_name x 3)
  channel k uses row j(k) of O_i: (v_hat_ik, vbar_hat_ik, ell_hat_ik); vbar_hat_k, ell_hat_k = mean over I_k
  y_hat_ik = 10^ell_hat_k (sinh v_hat_ik + sinh vbar_hat_k)
Optional variational token (kl_weight > 0): t_i is the mean mu_i of a Gaussian with log variance W_lv t_i + b_lv;
training decodes z_i = mu_i + sigma_i * eps and adds kl_weight * KL(N(mu_i, sigma_i^2) || N(0, I)) (summed over the d
numbers, mean over the node rows) to every table loss; evaluation and inference use the token mu_i itself.
Optional presence head (presence_weight > 0): O_i is n_name x 4, the 4th number p_ij is the logit that name j was
GIVEN at node i in the input (presence_terms). Optional subset pair (subset_pair): every training sample also has a
subset view of table A; consistency_terms compares the two views (stage1_loss).
"""
from dataclasses import dataclass

import torch
from torch import nn

from general_modules.names import INDEX, N_NAME, TABLE_A_NAMES

A_NAME_MASK = torch.zeros(N_NAME, dtype=torch.bool)                 # names of table A (physics field)
A_NAME_MASK[[INDEX[n] for n in TABLE_A_NAMES]] = True
B_NAME_MASK = ~A_NAME_MASK                                           # names of table B (coordinates + condition)


TF32_SPLIT = False     # set by training_profiles/setup.set_matmul_precision: True while TF32 products are on


def set_tf32_split(on):
    global TF32_SPLIT
    TF32_SPLIT = bool(on)


def _tf32_head(x):
    """x with the low 13 mantissa bits cleared: the 10 mantissa bits a TF32 product keeps, so exact in TF32."""
    return (x.view(torch.int32) & -8192).view(torch.float32)


def exact_linear(x, linear):
    """linear(x) of a 32-bit x that stays at about full 32-bit precision while TF32 products are on (TF32_SPLIT).
    TF32 rounds the inputs of a product to 10 mantissa bits (~5e-4 relative): an input or output exponent ell near 10
    would then move by ~1e-2, i.e. ~2 % in the scale 10^ell. Split product (as cuBLAS' 3xTF32): x = xh + xl and
    W = Wh + Wl with TF32-exact heads, x W^T = xh Wh^T + xh Wl^T + xl Wh^T; the dropped xl Wl^T and the rounding of the
    remainders are ~2^-22 relative. Three tensor-core products, still several times faster than one plain 32-bit
    product. The gradients are those of the plain product (the heads pass the gradient straight through). With TF32
    off or on the CPU: linear(x)."""
    if not (TF32_SPLIT and x.is_cuda):
        return linear(x)
    w = linear.weight
    xl = (x - _tf32_head(x.detach())).detach()
    wl = (w - _tf32_head(w.detach())).detach()
    xh, wh = x - xl, w - wl                                 # values: the heads; gradient: straight to x and W
    out = nn.functional.linear(xh, wh) + nn.functional.linear(xh, wl) + nn.functional.linear(xl, wh)
    return out if linear.bias is None else out + linear.bias


class SmallMLP(nn.Module):
    """MLP_v (1 -> d) and MLP_c (2 -> d). Always 32-bit: in bf16 the rounding of an input ell alone changes the scale
    10^ell by up to 7 % (with TF32 products on, exact_linear keeps them at ~32-bit precision).
      'layernorm': fc2(GELU(LN(fc1 x))), the first models. With only 1 or 2 inputs, LN(fc1 x) tends to one fixed
                   direction as |x| grows, so large ell (stress, Young's modulus) are told apart several times less
                   well than ell near 0 (measured on the trained models 2026-12-26).
      'linear':    fc2(GELU(fc1 x)) + W x: no LayerNorm, and a linear path that keeps the size of x."""
    def __init__(self, n_in, d, kind='layernorm'):
        super().__init__()
        self.kind = kind
        self.fc1, self.fc2 = nn.Linear(n_in, d), nn.Linear(d, d)
        if kind == 'layernorm':
            self.norm = nn.LayerNorm(d)
        elif kind == 'linear':
            self.lin = nn.Linear(n_in, d, bias=False)
        else:
            raise ValueError(f"input layer {kind!r}")

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            if self.kind == 'layernorm':
                return exact_linear(nn.functional.gelu(self.norm(exact_linear(x, self.fc1))), self.fc2)
            return exact_linear(nn.functional.gelu(exact_linear(x, self.fc1)), self.fc2) + exact_linear(x, self.lin)


def pad_bias(pad, dtype):
    """key_padding_mask (R, K) bool -> (R, 1, 1, K) additive mask: -inf where True (left out), else 0."""
    return torch.zeros(pad.shape, dtype=dtype, device=pad.device).masked_fill(pad, float('-inf'))[:, None, None, :]


def attend(mha, q, kv, bias):
    """mha(q, kv, kv, key_padding_mask=pad, need_weights=False)[0] of a batch_first nn.MultiheadAttention without
    dropout, with its weights and the same formula, but without the copies and zero-filled gradients of its general
    path (about a third of the GPU time of a training step, 2026-12-27). q (R or 1, Kq, d), kv (R, K, d), bias from
    pad_bias. Every node row has at least one channel, so no row of the softmax is all -inf."""
    d, h = mha.embed_dim, mha.num_heads
    w, b = mha.in_proj_weight, mha.in_proj_bias
    if q is kv:                                                               # self-attention: one projection
        qh, kh, vh = nn.functional.linear(kv, w, b).unflatten(-1, (3, h, d // h)).permute(2, 0, 3, 1, 4).unbind(0)
    else:
        qh = nn.functional.linear(q, w[:d], b[:d]).unflatten(-1, (h, d // h)).transpose(1, 2)
        qh = qh.expand(kv.shape[0], -1, -1, -1)
        kh, vh = nn.functional.linear(kv, w[d:], b[d:]).unflatten(-1, (2, h, d // h)).permute(2, 0, 3, 1, 4).unbind(0)
    out = nn.functional.scaled_dot_product_attention(qh, kh, vh, attn_mask=bias.to(qh.dtype))
    return mha.out_proj(out.transpose(1, 2).flatten(2))


class ChannelBlock(nn.Module):
    """Pre-LN Transformer block over the channels of one node: H' = H + MHA(LN H); H = H' + MLP(LN H')."""
    def __init__(self, d, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, h, bias):
        """bias: pad_bias of the key padding mask, or the mask itself (bool, True = left out)."""
        if bias.dtype == torch.bool:
            bias = pad_bias(bias, h.dtype)
        x = self.norm1(h)
        h = h + attend(self.attn, x, x, bias)
        return h + self.mlp(self.norm2(h))


def heads_of(d, head_size):
    h = max(1, d // head_size)
    if d % h:
        raise ValueError(f"token size {d} is not divisible into {h} heads of size {head_size}")
    return h


class Encoder(nn.Module):
    def __init__(self, d, blocks, head_size, n_name=N_NAME, input_layer='layernorm'):
        super().__init__()
        heads = heads_of(d, head_size)
        self.mlp_v, self.mlp_c = SmallMLP(1, d, input_layer), SmallMLP(2, d, input_layer)
        self.E = nn.Parameter(0.02 * torch.randn(n_name, d))           # name table, small random start
        self.blocks = nn.ModuleList(ChannelBlock(d, heads) for _ in range(blocks))
        self.pool_norm = nn.LayerNorm(d)
        self.query = nn.Parameter(0.02 * torch.randn(1, 1, d))          # q, the same for every node
        self.pool = nn.MultiheadAttention(d, heads, batch_first=True)

    def forward(self, pack):
        """Pack -> tokens (R, d), one per node row."""
        c = self.mlp_c(torch.stack([pack.ch_vbar, pack.ch_ell], -1)) + self.E[pack.ch_name]     # (C, d)
        h = self.mlp_v(pack.row_v.unsqueeze(-1)) + pick_rows(c, pack.row_ch)                       # (R, Kmax, d)
        bias = pad_bias(~pack.row_mask, h.dtype)                                                    # B = 0: left out
        for block in self.blocks:
            h = block(h, bias)
        x = self.pool_norm(h)
        t = attend(self.pool, self.query, x, bias)
        return t[:, 0]                                                                               # (R, d)


class DecoderBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm, self.fc1, self.fc2 = nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, z):
        return z + self.fc2(nn.functional.gelu(self.fc1(self.norm(z))))


class Decoder(nn.Module):
    def __init__(self, d, blocks, n_name=N_NAME, n_out=3):
        super().__init__()
        self.n_name, self.n_out = n_name, n_out
        self.blocks = nn.ModuleList(DecoderBlock(d) for _ in range(blocks))
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, n_out * n_name)

    def forward(self, t):
        """tokens (R, d) -> O (R, n_name, n_out): (normalized value, mean input, scale input[, presence logit]) for
        every name."""
        z = t
        for block in self.blocks:
            z = block(z)
        with torch.autocast(z.device.type, enabled=False):          # 32-bit output, same reason as SmallMLP
            return exact_linear(self.norm(z.float()), self.out).reshape(t.shape[0], self.n_name, self.n_out)


@dataclass
class Reconstruction:
    v_hat: torch.Tensor          # (R, Kmax) normalized values
    vbar_node: torch.Tensor      # (R, Kmax) mean input of each node (before the channel mean)
    ell_node: torch.Tensor       # (R, Kmax) scale input of each node
    vbar_ch: torch.Tensor       # (C,) channel mean over I_k, float64
    ell_ch: torch.Tensor        # (C,) float64
    kl: torch.Tensor = None     # () KL per node row (variational training only), else None
    p_logit: torch.Tensor = None    # (R, n_name) presence logit of every name (presence head only), else None


def channel_mean(values, pack):
    """values (R, Kmax) -> (C,) float64 mean over the nodes I_k of every channel (masked slots ignored).
    Summed in 64 bit: a 32-bit index_add of ~2e4 values of ell near 8-11 drifts by ~1e-3, i.e. ~0.2 % in the scale
    10^ell (2026-12-26, exact decoder outputs on the 720 validation analyses: 0.158 % median rel-L2 in 32 bit,
    0.00003 % in 64 bit).
    Masked slots are summed as 0 instead of being picked out with the mask: same sums, but no wait of the CPU for the
    GPU (picking out needs the count first)."""
    return channel_sum(values.double(), pack) / channel_sum(torch.ones_like(pack.row_v, dtype=torch.float64),
                                                            pack).clamp(min=1)


def channel_sum(x, pack):
    """x (R, Kmax) -> (C,) sum over the nodes of every channel, masked slots ignored; the dtype of x."""
    x = torch.where(pack.row_mask, x, torch.zeros((), dtype=x.dtype, device=x.device))
    return x.new_zeros(len(pack.ch_name)).index_add(0, pack.row_ch.reshape(-1), x.reshape(-1))


def pick_rows(x, index):
    """x[index] for x (C,) or (C, d) and an integer index of any shape, written as a gather. Same values; its backward
    is a scatter-add instead of the sorting index_put of advanced indexing (about 6 % of a bf16 + compile training step
    on a 3090, profile of 2026-12-28)."""
    flat = index.reshape(-1)
    if x.dim() == 1:
        return x.gather(0, flat).view(index.shape)
    return x.gather(0, flat.unsqueeze(1).expand(-1, x.shape[1])).view(*index.shape, x.shape[1])


class UCAE(nn.Module):
    def __init__(self, d=128, encoder_blocks=2, decoder_blocks=2, head_size=16, n_name=N_NAME,
                 input_layer='layernorm', variational=False, presence=False):
        super().__init__()
        self.settings = dict(d=d, encoder_blocks=encoder_blocks, decoder_blocks=decoder_blocks, head_size=head_size,
                             n_name=n_name, input_layer=input_layer, variational=variational, presence=presence)
        self.encoder = Encoder(d, encoder_blocks, head_size, n_name, input_layer)
        self.decoder = Decoder(d, decoder_blocks, n_name, 4 if presence else 3)
        self.logvar = nn.Linear(d, d) if variational else None        # log sigma^2 of the token, from mu

    @staticmethod
    def from_config(cfg, n_name=N_NAME):
        return UCAE(cfg["latent_dim"], cfg["encoder_blocks"], cfg["decoder_blocks"], cfg["head_size"], n_name,
                    cfg.get("input_layer", "layernorm"), float(cfg.get("kl_weight", 0.0)) > 0,
                    float(cfg.get("presence_weight", 0.0)) > 0)

    def encode(self, pack):
        """Tokens (R, d); for a variational model the mean mu of the token distribution."""
        return self.encoder(pack)

    def sample(self, t):
        """(tokens to decode, KL summed over the rows): z = mu + sigma eps while a variational model trains, else t."""
        if self.logvar is None or not self.training:
            return t, None
        logvar = self.logvar(t)
        z = t + torch.exp(0.5 * logvar) * torch.randn_like(t)
        return z, 0.5 * (t ** 2 + logvar.exp() - logvar - 1).sum()

    def decode(self, tokens, pack):
        """tokens (R, d) -> ((R, Kmax, 3) the rows j(k) of O_i for the channels of each node row,
        (R, n_name) presence logits of every name or None without a presence head)."""
        o_all = self.decoder(tokens)
        j = pack.ch_name[pack.row_ch]                                                  # (R, Kmax)
        rows = o_all[..., :3].gather(1, j.unsqueeze(-1).expand(-1, -1, 3))
        return rows, (o_all[..., 3] if o_all.shape[-1] == 4 else None)

    def decode_rows(self, tokens, pack):
        """tokens (R, d) -> (R, Kmax, 3): the rows j(k) of O_i for the channels of each node row."""
        return self.decode(tokens, pack)[0]

    def reconstruct(self, pack, chunk=0):
        """Encode and decode every node row; chunk > 0 runs the rows in pieces (memory only, same result)."""
        R = pack.n_rows
        step = chunk if chunk > 0 else max(R, 1)
        parts, logits, kl = [], [], None
        for p in (pack.rows(s, s + step) for s in range(0, R, step)):
            z, k = self.sample(self.encode(p))
            rows, logit = self.decode(z, p)
            parts.append(rows)
            logits.append(logit)
            kl = k if kl is None else kl + k
        out = torch.cat(parts, 0)
        v_hat, vbar_node, ell_node = out.unbind(-1)
        return Reconstruction(v_hat, vbar_node, ell_node, channel_mean(vbar_node, pack), channel_mean(ell_node, pack),
                              None if kl is None else kl / max(R, 1),
                              None if logits[0] is None else torch.cat(logits, 0))


def decoded_values(rec, pack):
    """y_hat (R, Kmax) with the DECODED channel mean and scale; 0 at masked slots. Computed in float64."""
    ch = pack.row_ch
    ell, vbar = rec.ell_ch.double()[ch], rec.vbar_ch.double()[ch]
    y = torch.pow(10.0, ell) * (torch.sinh(rec.v_hat.double()) + torch.sinh(vbar))
    return torch.where(pack.row_mask, y, torch.zeros_like(y))


ZERO_ELL = -11.999        # ell_k of a channel whose scale sits at the 1e-12 floor of preprocess.py: every value 0


def physical_terms(rec, pack):
    """Physical-value loss per channel, (C,) float64, and (C,) True where it counts:
      e_k^2 = sum_{i in I_k} (y_hat_ik - y_ik)^2 / max(sum_{i in I_k} y_ik^2, |I_k| tau_k^2),   term_k = log(1 + e_k^2)
    y_hat with the DECODED channel mean and scale (as decoded_values), y the true values, I_k the node rows of the sample.
    tau_k^2 = mu_k^2 + s_k^2, about the mean of y^2 over ALL nodes of the analysis: e_k is close to the relative L2 of
    the inference, and a node block in which the channel is nearly 0 (a local load) is not divided by almost nothing.
    Computed in units of s_k: y / s = sinh v + sinh vbar, y_hat / s = 10^(ell_hat - ell) (sinh v_hat + sinh vbar_hat),
    tau / s = cosh vbar. Channels with every value 0 (ell_k at the floor) have no relative error: they give 0 and do
    not count (the inference reports them as absolute error; the ell term of the loss still trains them).
    With a_k = 10^(ell_hat_k - ell_k), b_k = sinh vbar_hat_k and s_i = sinh v_hat_ik the error is summed per channel
    from node sums, sum_i (a_k (s_i + b_k) - y_i)^2 = a^2 (S2 + 2 b S1 + n b^2) - 2 a (SY + b Y1) + Y2, so the decoded
    channel values are never spread back to the nodes: same value and gradient as the direct sum (float64; the
    cancellation costs ~1e-16 Y2 / err, i.e. nothing at relative errors above 1e-6), but no 64-bit index_put in the
    backward (2.5 % of a bf16 + compile step, 2026-12-28)."""
    ch = pack.row_ch
    vbar, ell = pack.ch_vbar.double(), pack.ch_ell.double()
    y = torch.sinh(pack.row_v.double()) + torch.sinh(vbar)[ch]                 # target: no gradient flows here
    s = torch.sinh(rec.v_hat.double())
    a, b = torch.pow(10.0, rec.ell_ch.double() - ell), torch.sinh(rec.vbar_ch.double())     # (C,)
    count, size = channel_sum(torch.ones_like(y), pack), channel_sum(y ** 2, pack)
    s1, s2, sy, y1 = (channel_sum(x, pack) for x in (s, s * s, s * y, y))
    err = (a * a * (s2 + 2 * b * s1 + count * b * b) - 2 * a * (sy + b * y1) + size).clamp(min=0)
    e2 = err / torch.maximum(size, count * torch.cosh(vbar) ** 2).clamp(min=1e-300)
    counts = (ell > ZERO_ELL) & (count > 0)
    return torch.where(counts, torch.log1p(e2), torch.zeros_like(e2)), counts


def channel_weight(pack, like):
    """(C,) 1 per channel, 0 per dummy channel of a padded pack (batch.make_pack pad), in the dtype of `like`. A dummy
    channel has no slot, so its channel means are 0 and only the channel counts of the tables need this."""
    return torch.ones_like(like) if pack.ch_weight is None else pack.ch_weight.to(like.dtype)


def table_losses(rec, pack, lambda_vbar=1.0, lambda_ell=1.0, physical_weight=0.0):
    """Design note 6.1. Per channel: mean over I_k of (v_hat - v)^2 + lambda_vbar (vbar_hat_ik - vbar_k)^2
    + lambda_ell (ell_hat_ik - ell_k)^2 with the PER-NODE vbar_hat_ik, ell_hat_ik. Per table: mean over its channels,
    plus physical_weight * the mean of physical_terms over the channels that count (added only when > 0).
    Returns (T,) table losses and a dict of the terms (mean over the tables, for the log; phys is always logged)."""
    ch = pack.row_ch
    terms = [(rec.v_hat - pack.row_v) ** 2, (rec.vbar_node - pack.ch_vbar[ch]) ** 2,
             (rec.ell_node - pack.ch_ell[ch]) ** 2]
    per_ch = [channel_mean(t, pack).to(t.dtype) for t in terms]                  # loss keeps the dtype of its terms
    T = pack.n_tables
    n_ch = per_ch[0].new_zeros(T).index_add(0, pack.ch_table, channel_weight(pack, per_ch[0]))

    def per_table(x, n=n_ch):
        return x.new_zeros(T).index_add(0, pack.ch_table, x) / n.clamp(min=1)

    tv, tb, tl = (per_table(x) for x in per_ch)
    loss = tv + lambda_vbar * tb + lambda_ell * tl
    phys, counts = physical_terms(rec, pack)
    tp = per_table(phys, phys.new_zeros(T).index_add(0, pack.ch_table, counts.double()))
    if physical_weight > 0:
        loss = loss + physical_weight * tp.to(loss.dtype)
    return loss, dict(v=tv.mean(), vbar=tb.mean(), ell=tl.mean(), phys=tp.mean().detach().to(loss.dtype))


def presence_terms(rec, pack, names):
    """Presence loss of one kind of table. names: (n_name,) bool, the names of that kind (A_NAME_MASK or B_NAME_MASK).
    Target of (node row i, name j) = 1 if name j has a value at node i IN THE INPUT, else 0: a node without a support or
    load, a channel of table A left out by the channel subset and a name the analysis does not have all give 0.
    Per table and name: binary cross-entropy of the presence logit, averaged over the rows with target 1 and separately
    over the rows with target 0, then the mean of the two (only the one that exists when a class is empty), so 100
    fixed nodes among 20,000 count as much as the free ones. Per table: mean over the names of its kind.
    Returns ((T,) loss, recall, false-positive rate); the two rates (p > 0.5) are over the (table, name) pairs that
    have both targets, e.g. supports and loads, and are for the log only."""
    z = rec.p_logit.float()                                                            # (R, n_name)
    R, J = z.shape
    given = z.new_zeros(R, J).scatter_add_(1, pack.ch_name[pack.row_ch], pack.row_mask.float())
    target = given > 0                                                                 # (no CPU wait, as channel_sum)
    t = target.float()
    bce = nn.functional.binary_cross_entropy_with_logits(z, t, reduction='none')
    T = pack.n_tables

    def per_table(x):                                                                  # (R, J) -> (T, J)
        return x.new_zeros(T, J).index_add(0, pack.row_table, x)

    n_pos, n_neg = per_table(t), per_table(1.0 - t)
    l_pos = per_table(bce * t) / n_pos.clamp(min=1)
    l_neg = per_table(bce * (1.0 - t)) / n_neg.clamp(min=1)
    both = (n_pos > 0) & (n_neg > 0)
    per_name = torch.where(both, 0.5 * (l_pos + l_neg), l_pos + l_neg)
    kind = names[:J].to(z.device)                                                     # a model of fewer names: its own
    loss = (per_name * kind).sum(1) / kind.sum()
    mixed = both[pack.row_table] & kind                                                # (R, J)
    hit = (z > 0).float()
    pos, neg = mixed & target, mixed & ~target
    recall = torch.where(pos.any(), (hit * pos).sum() / pos.sum().clamp(min=1), z.new_tensor(1.0))
    fpr = (hit * neg).sum() / neg.sum().clamp(min=1)
    return loss, recall, fpr


def consistency_terms(rec_full, rec_sub, pack_sub, pair_slot, lambda_vbar=1.0, lambda_ell=1.0):
    """subset_pair: (T,) per table A, the squared difference between the outputs of the subset view and of the full
    view for the same node and channel, weighted like table_losses (v + lambda_vbar vbar + lambda_ell ell), mean per
    channel, then per table. pair_slot (R_s, Kmax_s) is the flat index into the full view's (R, Kmax) arrays."""
    def full(x):
        return pick_rows(x.reshape(-1), pair_slot)

    terms = [(rec_sub.v_hat - full(rec_full.v_hat)) ** 2, (rec_sub.vbar_node - full(rec_full.vbar_node)) ** 2,
             (rec_sub.ell_node - full(rec_full.ell_node)) ** 2]
    per_ch = [channel_mean(t, pack_sub).to(t.dtype) for t in terms]
    T = pack_sub.n_tables
    n = per_ch[0].new_zeros(T).index_add(0, pack_sub.ch_table, channel_weight(pack_sub, per_ch[0])).clamp(min=1)
    tv, tb, tl = (x.new_zeros(T).index_add(0, pack_sub.ch_table, x) / n for x in per_ch)
    return tv + lambda_vbar * tb + lambda_ell * tl


def stage1_loss(model, batch, lambda_vbar=1.0, lambda_ell=1.0, kl_weight=0.0, physical_weight=0.0,
                consistency_weight=0.0, presence_weight=0.0):
    """L = mean over the samples of (L^A + L^B), plus kl_weight (KL^A + KL^B) for a variational model in training
    (KL per node row).
    Subset pair (batch.pack_s, training only): L^A = (L^A_full + L^A_subset) / 2 + consistency_weight * C, with C the
    consistency_terms of the channels both views have; KL^A is the mean of the two views too.
    Presence head: + presence_weight * presence_terms on table A (mean of the two views) and on table B.
    The logged parts A, B and their terms are always the plain reconstruction of the full tables (as in Valid);
    S, C, A_pres, S_pres, B_pres, B_recall, B_fpr are logged when they exist. Returns the loss and the parts."""
    S = batch.n_samples
    lam = (lambda_vbar, lambda_ell, physical_weight)
    rec_a, rec_b = model.reconstruct(batch.pack_a), model.reconstruct(batch.pack_b)
    loss_a, parts_a = table_losses(rec_a, batch.pack_a, *lam)
    loss_b, parts_b = table_losses(rec_b, batch.pack_b, *lam)
    parts = dict(A=loss_a.mean(), B=loss_b.mean(), **{f"A_{k}": v for k, v in parts_a.items()},
                 **{f"B_{k}": v for k, v in parts_b.items()})
    kl_a = rec_a.kl
    presence = rec_a.p_logit is not None
    if presence:
        pres_a, _, _ = presence_terms(rec_a, batch.pack_a, A_NAME_MASK)
        pres_b, recall, fpr = presence_terms(rec_b, batch.pack_b, B_NAME_MASK)
        parts.update(A_pres=pres_a.mean(), B_pres=pres_b.mean(), B_recall=recall, B_fpr=fpr)
    if batch.pack_s is not None:
        rec_s = model.reconstruct(batch.pack_s)
        loss_s, _ = table_losses(rec_s, batch.pack_s, *lam)
        cons = consistency_terms(rec_a, rec_s, batch.pack_s, batch.pair_slot, lambda_vbar, lambda_ell)
        parts.update(S=loss_s.mean(), C=cons.mean())
        loss_a = 0.5 * (loss_a + loss_s) + consistency_weight * cons
        if kl_a is not None:
            kl_a = 0.5 * (kl_a + rec_s.kl)
        if presence:
            pres_s, _, _ = presence_terms(rec_s, batch.pack_s, A_NAME_MASK)
            parts['S_pres'] = pres_s.mean()
            pres_a = 0.5 * (pres_a + pres_s)
    if presence:
        loss_a = loss_a + presence_weight * pres_a
        loss_b = loss_b + presence_weight * pres_b
    per_sample = loss_a.new_zeros(S).index_add(0, batch.pack_a.table_sample, loss_a)
    per_sample = per_sample.index_add(0, batch.pack_b.table_sample, loss_b)
    loss = per_sample.mean()
    if rec_a.kl is not None:
        parts.update(A_kl=rec_a.kl, B_kl=rec_b.kl)
        loss = loss + kl_weight * (kl_a + rec_b.kl)
    return loss, parts
