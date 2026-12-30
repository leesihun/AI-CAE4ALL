"""Stage 2 (design note 2, 6.2): the processor is trained alone, encoder and decoder of stage 1 stay frozen.

One sample = one step n -> n+1 of one analysis (static: 0 -> 1, the unloaded state to the loaded one):

  a_i  = Enc(table A at n)_i            physics field of now                 (frozen, no gradient)
  b_i  = Enc(table B of the step)_i     coordinates + conditions of the step (frozen, no gradient)
  a'_i = Processor(a, b, pos, mesh)_i   the only trained part
  O_i  = Dec(a'_i)                      frozen weights; the gradient passes through to a'
  loss = table loss of stage 1 between O and table A at n+1 (model/ucae.table_losses): the normalized values,
         the mean input and the scale input of every channel, plus physical_weight * log(1 + relative L2^2) of
         the values with the DECODED mean and scale.

So the loss is on what the decoder gives, never on the tokens. The channels of the target say which rows of O are
compared; they are not an input (the processor learns which channels an analysis has from token A at n).
Only some of the nodes may enter the loss (StepSample.loss_rows): the channel mean over I_k is then over these.
"""
from dataclasses import dataclass, fields

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from general_modules.batch import Pack, merge_packs
from model.ucae import Reconstruction, channel_mean, table_losses


@dataclass
class StepSample:
    pack_a: Pack                 # table A at n at the K kept nodes (one table)
    pack_b: Pack                 # table B of the step n -> n+1, same nodes
    pack_y: Pack                 # table A at n+1 at the loss nodes
    pos: torch.Tensor            # (K, 3) float32 centred coordinates / coordinate scale
    loss_rows: torch.Tensor = None   # (K_loss,) long: the loss nodes among the K nodes; None = all K
    mesh: dict = None            # what the processor's prepare gave (needs_mesh), else None

    @property
    def n_nodes(self):
        return self.pos.shape[0]

    def _map(self, f):
        out = {}
        for fl in fields(self):
            x = getattr(self, fl.name)
            if isinstance(x, dict):
                x = {k: f(v) for k, v in x.items()}
            elif x is not None:
                x = f(x)
            out[fl.name] = x
        return StepSample(**out)

    def to(self, device, non_blocking=False):
        return self._map(lambda x: x.to(device, non_blocking=non_blocking))

    def pin_memory(self):
        return self._map(lambda x: x.pin_memory())


GRAD_CHUNK = 4096   # node rows per encoder call when the encoder trains (encoder_train finetune / scratch)


def compile_encoder(ucae):
    """use_compile with a frozen encoder: _encode then runs the encoder's forward pass compiled (torch.compile,
    dynamic shapes: the node rows and channels change from sample to sample) whenever no gradient is recorded; the
    model and its weights are unchanged. A trained encoder (encoder_train finetune / scratch) stays eager."""
    ucae.compiled_encode = torch.compile(ucae.encode, dynamic=True)


def _encode(ucae, pack):
    with sdpa_kernel([SDPBackend.MATH]):        # also in the recomputation of the backward pass (same saved tensors)
        compiled = getattr(ucae, 'compiled_encode', None)
        if compiled is not None and not torch.is_grad_enabled():
            return compiled(pack)
        return ucae.encode(pack)


class _SampledEncoderGradient(torch.autograd.Function):
    """Tokens of every row from the encoder without a graph; in the backward pass the encoder's weights get the
    gradient of `m` rows drawn at random, scaled by rows / m.

    The encoder treats every row (node) on its own, so its weight gradient is a sum over the rows of what each row
    gives for the gradient its token receives; m rows drawn without replacement, times rows / m, give that sum in
    expectation (unbiased, with noise that falls as m grows). The tokens and the gradient every token receives are
    exact; only the encoder's weight gradient is sampled. Cost: one encoder pass without a graph over all rows (as
    with a frozen encoder) plus one pass with a graph over m rows."""

    @staticmethod
    def forward(ctx, anchor, ucae, pack, m, chunk):
        ctx.ucae, ctx.pack, ctx.m = ucae, pack, m
        kind = pack.row_v.device.type                   # the backward pass encodes again with the same autocast
        ctx.amp = (torch.is_autocast_enabled(kind), torch.get_autocast_dtype(kind))
        step = chunk if chunk > 0 else max(pack.n_rows, 1)
        with torch.no_grad():
            return torch.cat([_encode(ucae, pack.rows(s, s + step)) for s in range(0, pack.n_rows, step)], 0)

    @staticmethod
    def backward(ctx, g):
        n = ctx.pack.n_rows
        m = min(ctx.m, n)
        rows = torch.randperm(n, device=g.device)[:m]
        with torch.enable_grad(), torch.autocast(g.device.type, dtype=ctx.amp[1], enabled=ctx.amp[0]):
            part = _encode(ctx.ucae, ctx.pack.take(rows))
        torch.autograd.backward(part, (g[rows] * (n / m)).to(part.dtype))
        return None, None, None, None, None


def encode_tokens(ucae, pack, n_nodes, chunk=0, grad=False, grad_nodes=0, index=None):
    """(n_nodes, d) tokens of one table (index given: of the tables of several analyses, row r at node index[r]) from
    the encoder (frozen unless grad: encoder_train finetune / scratch); a
    node without any value in the table gets the zero token. chunk > 0: that many node rows per encoder call (memory
    only). The channel attention has few channels per node: the plain attention kernel is the fast one there.

    With grad, two ways to give the encoder its gradient (config key encoder_grad_nodes):
      grad_nodes 0   exact: the encoder runs in GRAD_CHUNK row pieces under activation checkpointing (only the tokens
                     are kept, each piece is computed again in the backward pass): memory of one piece whatever the
                     number of nodes (one channel token per channel of every node: est. ~40 GB for a 26k-node
                     analysis, ~120 GB for 86k, at once), but about 4x the encoder work of a frozen encoder;
      grad_nodes m   sampled: _SampledEncoderGradient, the weight gradient of m random rows scaled to all rows
                     (unbiased): about the cost of a frozen encoder plus m rows."""
    if grad and grad_nodes > 0:
        anchor = next(ucae.parameters())                # a weight that trains: the backward pass reaches the Function
        tokens = _SampledEncoderGradient.apply(anchor, ucae, pack, int(grad_nodes), chunk)
    elif grad:
        step = GRAD_CHUNK
        with torch.enable_grad():
            parts = [checkpoint(_encode, ucae, pack.rows(s, s + step), use_reentrant=False)
                     for s in range(0, pack.n_rows, step)]
    else:
        step = chunk if chunk > 0 else max(pack.n_rows, 1)
        with torch.no_grad():
            parts = [_encode(ucae, pack.rows(s, s + step)) for s in range(0, pack.n_rows, step)]
    if not (grad and grad_nodes > 0):
        tokens = torch.cat(parts, 0)
    out = tokens.new_zeros(n_nodes, tokens.shape[1])
    out[pack.row_node if index is None else index] = tokens
    return out


def decode_rows(ucae, tokens, pack):
    """Tokens of the node rows of `pack` (R, d) -> Reconstruction with the channel means over these rows. Gradients
    pass through the decoder to the tokens."""
    rows, _ = ucae.decode(tokens, pack)
    v_hat, vbar_node, ell_node = rows.unbind(-1)
    return Reconstruction(v_hat, vbar_node, ell_node, channel_mean(vbar_node, pack), channel_mean(ell_node, pack))


def predict_tokens(ucae, processor, sample, chunk=0, grad=False, grad_nodes=0):
    """Token A' (K, d) of every kept node of the sample (grad: the encoder is trained too; grad_nodes: encode_tokens)."""
    a = encode_tokens(ucae, sample.pack_a, sample.n_nodes, chunk, grad, grad_nodes)
    b = encode_tokens(ucae, sample.pack_b, sample.n_nodes, chunk, grad, grad_nodes)
    return processor(a, b, sample.pos, sample.mesh)


def predict(ucae, processor, sample, chunk=0, grad=False, grad_nodes=0):
    """Reconstruction of table A at n+1 at the loss nodes, from the predicted tokens."""
    tokens = predict_tokens(ucae, processor, sample, chunk, grad, grad_nodes)
    if sample.loss_rows is not None:
        tokens = tokens[sample.loss_rows]
    return decode_rows(ucae, tokens[sample.pack_y.row_node], sample.pack_y)


def stage2_loss(ucae, processor, sample, lambda_vbar=1.0, lambda_ell=1.0, physical_weight=0.0, chunk=0,
                grad_encoder=False, grad_nodes=0):
    """-> (loss, parts v / vbar / ell / phys as in table_losses). grad_encoder: the gradient reaches the encoder
    too (encoder_train finetune / scratch), all rows exactly (grad_nodes 0) or sampled (grad_nodes m: encode_tokens);
    the decoder always passes it on, and gets it when its weights train."""
    rec = predict(ucae, processor, sample, chunk, grad_encoder and torch.is_grad_enabled(), grad_nodes)
    loss, parts = table_losses(rec, sample.pack_y, lambda_vbar, lambda_ell, physical_weight)
    return loss.mean(), parts


@dataclass
class StepBatch:
    """Several StepSamples in one forward pass (batch_size > 1 in training, model/stage2 combine): their nodes one
    after the other (sample b = nodes offset_b ... offset_b + sizes[b] - 1), their tables merged (batch.merge_packs).
      pack_a, pack_b, pack_y   the merged packs of tables A at n, B and A at n+1 (table b = sample b)
      index_a, index_b         (R,) long: the node of every row of pack_a / pack_b among all the nodes
      index_y                  (R_y,) long: the node every row of pack_y is read from (the loss nodes of its sample)
      pos                      (sum of sizes, 3)
      sizes                    (B,) long node counts, kept on the CPU (the cores split by them without a GPU wait)
      mesh                     the meshes joined into one (the core's join), or None"""
    pack_a: Pack
    pack_b: Pack
    pack_y: Pack
    index_a: torch.Tensor
    index_b: torch.Tensor
    index_y: torch.Tensor
    pos: torch.Tensor
    sizes: torch.Tensor
    mesh: dict = None

    @property
    def n_nodes(self):
        return self.pos.shape[0]

    def _map(self, f):
        out = {}
        for fl in fields(self):
            x = getattr(self, fl.name)
            if fl.name == 'sizes':
                pass
            elif isinstance(x, dict) and '_parts' in x:                  # meshes that could not be joined
                x = {'_parts': [{k: f(v) for k, v in m.items()} for m in x['_parts']]}
            elif isinstance(x, dict):
                x = {k: f(v) for k, v in x.items()}
            elif x is not None:
                x = f(x)
            out[fl.name] = x
        return StepBatch(**out)

    def to(self, device, non_blocking=False):
        return self._map(lambda x: x.to(device, non_blocking=non_blocking))

    def pin_memory(self):
        return self._map(lambda x: x.pin_memory())


def combine(samples, join=None):
    """StepSamples (CPU) -> one StepBatch. join: the core's join of meshes (needs_mesh), or None."""
    sizes = torch.tensor([s.n_nodes for s in samples], dtype=torch.long)
    offset = torch.cat([sizes.new_zeros(1), sizes.cumsum(0)[:-1]])

    def index(packs, rows=None):
        out = []
        for b, p in enumerate(packs):
            node = p.row_node if rows is None or rows[b] is None else rows[b][p.row_node]
            out.append(node + offset[b])
        return torch.cat(out)

    pa, pb, py = ([getattr(s, k) for s in samples] for k in ('pack_a', 'pack_b', 'pack_y'))
    mesh = None
    if samples[0].mesh is not None:
        mesh = join([s.mesh for s in samples], sizes.tolist())
    return StepBatch(merge_packs(pa), merge_packs(pb), merge_packs(py), index(pa), index(pb),
                     index(py, [s.loss_rows for s in samples]), torch.cat([s.pos for s in samples]), sizes, mesh)


def stage2_loss_batch(ucae, processor, batch, lambda_vbar=1.0, lambda_ell=1.0, physical_weight=0.0, chunk=0,
                      grad_encoder=False, grad_nodes=0):
    """stage2_loss of a StepBatch: the mean over its samples of their losses (the parts too), in one encoder call per
    kind of table, one processor call and one decoder call. The same loss and gradients as the samples one at a time
    with their losses averaged, up to the order of floating-point sums (the AB-UPT core in training draws its
    random anchors and supernodes per sample in the same order)."""
    grad = grad_encoder and torch.is_grad_enabled()
    n = batch.n_nodes
    a = encode_tokens(ucae, batch.pack_a, n, chunk, grad, grad_nodes, batch.index_a)
    b = encode_tokens(ucae, batch.pack_b, n, chunk, grad, grad_nodes, batch.index_b)
    tokens = processor(a, b, batch.pos, batch.mesh, sizes=batch.sizes)
    rec = decode_rows(ucae, tokens[batch.index_y], batch.pack_y)
    loss, parts = table_losses(rec, batch.pack_y, lambda_vbar, lambda_ell, physical_weight)
    return loss.mean(), parts


def token_statistics(ucae, samples, chunk=0):
    """Mean and std per token number over the nodes of `samples`: of token A at n+1 (what the processor has to give;
    token A at n is standardized with the same numbers) and of token B. -> (a_mean, a_std, b_mean, b_std)."""
    sums = {}
    for s in samples:
        for key, pack in (('a', s.pack_y), ('b', s.pack_b)):
            t = encode_tokens(ucae, pack, int(pack.row_node.max()) + 1, chunk)[pack.row_node].double()
            n, s1, s2 = sums.get(key, (0, 0.0, 0.0))
            sums[key] = (n + len(t), s1 + t.sum(0), s2 + (t ** 2).sum(0))
    out = []
    for key in ('a', 'b'):
        n, s1, s2 = sums[key]
        mean = s1 / n
        out += [mean.float(), (s2 / n - mean ** 2).clamp(min=0).sqrt().float()]
    return tuple(out)
