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

from general_modules.batch import Pack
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


def _encode(ucae, pack):
    with sdpa_kernel([SDPBackend.MATH]):        # also in the recomputation of the backward pass (same saved tensors)
        return ucae.encode(pack)


def encode_tokens(ucae, pack, n_nodes, chunk=0, grad=False):
    """(n_nodes, d) tokens of one table from the encoder (frozen unless grad: encoder_train finetune / scratch); a
    node without any value in the table gets the zero token. chunk > 0: that many node rows per encoder call (memory
    only). With grad the encoder runs in GRAD_CHUNK row pieces under activation checkpointing: only the tokens are
    kept, each piece is computed again in the backward pass, so the memory is that of one piece whatever the number
    of nodes (all nodes of an analysis, up to ~86k, would need hundreds of GB otherwise). The channel attention has
    few channels per node: the plain attention kernel is the fast one there."""
    if grad:
        step = GRAD_CHUNK
        with torch.enable_grad():
            parts = [checkpoint(_encode, ucae, pack.rows(s, s + step), use_reentrant=False)
                     for s in range(0, pack.n_rows, step)]
    else:
        step = chunk if chunk > 0 else max(pack.n_rows, 1)
        with torch.no_grad():
            parts = [_encode(ucae, pack.rows(s, s + step)) for s in range(0, pack.n_rows, step)]
    tokens = torch.cat(parts, 0)
    out = tokens.new_zeros(n_nodes, tokens.shape[1])
    out[pack.row_node] = tokens
    return out


def decode_rows(ucae, tokens, pack):
    """Tokens of the node rows of `pack` (R, d) -> Reconstruction with the channel means over these rows. Gradients
    pass through the decoder to the tokens."""
    rows, _ = ucae.decode(tokens, pack)
    v_hat, vbar_node, ell_node = rows.unbind(-1)
    return Reconstruction(v_hat, vbar_node, ell_node, channel_mean(vbar_node, pack), channel_mean(ell_node, pack))


def predict_tokens(ucae, processor, sample, chunk=0, grad=False):
    """Token A' (K, d) of every kept node of the sample (grad: the encoder is trained too)."""
    a = encode_tokens(ucae, sample.pack_a, sample.n_nodes, chunk, grad)
    b = encode_tokens(ucae, sample.pack_b, sample.n_nodes, chunk, grad)
    return processor(a, b, sample.pos, sample.mesh)


def predict(ucae, processor, sample, chunk=0, grad=False):
    """Reconstruction of table A at n+1 at the loss nodes, from the predicted tokens."""
    tokens = predict_tokens(ucae, processor, sample, chunk, grad)
    if sample.loss_rows is not None:
        tokens = tokens[sample.loss_rows]
    return decode_rows(ucae, tokens[sample.pack_y.row_node], sample.pack_y)


def stage2_loss(ucae, processor, sample, lambda_vbar=1.0, lambda_ell=1.0, physical_weight=0.0, chunk=0,
                grad_encoder=False):
    """-> (loss, parts v / vbar / ell / phys as in table_losses). grad_encoder: the gradient reaches the encoder
    too (encoder_train finetune / scratch); the decoder always passes it on, and gets it when its weights train."""
    rec = predict(ucae, processor, sample, chunk, grad_encoder and torch.is_grad_enabled())
    loss, parts = table_losses(rec, sample.pack_y, lambda_vbar, lambda_ell, physical_weight)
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
