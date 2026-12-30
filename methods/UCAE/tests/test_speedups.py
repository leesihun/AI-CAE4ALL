"""The 2026-12-28 speed-ups give the same numbers: pick_rows = advanced indexing, physical_terms from node sums =
the direct per-node sum, both in value and gradient."""
import numpy as np
import torch

from general_modules.batch import make_batch
from general_modules.preprocess import normalize
from model.ucae import ZERO_ELL, UCAE, channel_sum, physical_terms, pick_rows
from tests.test_model import random_table

torch.set_num_threads(2)


def physical_direct(rec, pack):
    """physical_terms as written before 2026-12-28: decoded channel values spread to the nodes, error summed there."""
    ch = pack.row_ch
    vbar, ell = pack.ch_vbar.double(), pack.ch_ell.double()
    y = torch.sinh(pack.row_v.double()) + torch.sinh(vbar)[ch]
    y_hat = torch.pow(10.0, (rec.ell_ch.double() - ell)[ch]) * (torch.sinh(rec.v_hat.double())
                                                                + torch.sinh(rec.vbar_ch.double())[ch])
    err, size = channel_sum((y_hat - y) ** 2, pack), channel_sum(y ** 2, pack)
    count = channel_sum(torch.ones_like(y), pack)
    e2 = err / torch.maximum(size, count * torch.cosh(vbar) ** 2).clamp(min=1e-300)
    counts = (ell > ZERO_ELL) & (count > 0)
    return torch.where(counts, torch.log1p(e2), torch.zeros_like(e2)), counts


def batch_and_model(seed):
    rng = np.random.default_rng(seed)
    samples = [(normalize(random_table(rng, n, "A")), normalize(random_table(rng, n, "B"))) for n in (12, 30, 7)]
    torch.manual_seed(seed)
    return make_batch(samples), UCAE(16, 1, 1, 8).train()


def test_pick_rows_equals_indexing():
    torch.manual_seed(0)
    idx = torch.randint(0, 5, (7, 3))
    for shape in ((5,), (5, 4)):
        x1 = torch.randn(*shape, dtype=torch.float64, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        g = torch.randn(*idx.shape, *shape[1:], dtype=torch.float64)
        a, b = pick_rows(x1, idx), x2[idx]
        assert torch.equal(a, b)
        (a * g).sum().backward()
        (b * g).sum().backward()
        assert torch.allclose(x1.grad, x2.grad, rtol=0, atol=1e-12)


def test_physical_terms_from_node_sums_equals_direct_sum():
    for seed in (1, 2, 3):
        batch, m = batch_and_model(seed)
        for pack in (batch.pack_a, batch.pack_b):
            values, grads = [], []
            for fn in (physical_terms, physical_direct):
                m.zero_grad()
                rec = m.reconstruct(pack)
                phys, counts = fn(rec, pack)
                phys.sum().backward()
                values.append((phys.detach(), counts))
                grads.append([p.grad.clone() for p in m.parameters() if p.grad is not None])
            assert torch.equal(values[0][1], values[1][1])
            assert torch.allclose(values[0][0], values[1][0], rtol=1e-9, atol=1e-12), seed
            assert len(grads[0]) == len(grads[1]) and len(grads[0]) > 0
            for g1, g2 in zip(*grads):
                assert torch.allclose(g1, g2, rtol=1e-5, atol=1e-9), seed


def test_padded_batch_gives_the_same_loss_and_gradients():
    """use_cudagraphs pads every batch to fixed shapes (masked channel slots, dummy channels of weight 0): loss, logged
    parts and gradients equal the unpadded batch, with subset pair, variational token, physical and presence terms."""
    from general_modules.batch import PAD_K
    from model.ucae import stage1_loss
    from tests.test_pair_presence import partial_a, static_a
    rng = np.random.default_rng(3)
    samples = []
    for _ in range(3):
        a = static_a(rng)
        samples.append((a, normalize(random_table(rng, 30, "B")), partial_a(a, rng)))
    plain, padded = make_batch(samples), make_batch(samples, pad=True)
    for p, q in ((plain.pack_a, padded.pack_a), (plain.pack_b, padded.pack_b), (plain.pack_s, padded.pack_s)):
        assert q.row_v.shape[1] % PAD_K == 0 and q.row_v.shape[1] >= p.row_v.shape[1]
        assert len(q.ch_name) == q.n_tables * q.row_v.shape[1] >= len(p.ch_name)
    assert len(padded.pack_s.ch_name) > len(plain.pack_s.ch_name)          # dummy channels in the subset view
    torch.manual_seed(0)
    m = UCAE(16, 2, 1, 8, variational=True, presence=True).train()
    out = []
    for batch in (plain, padded):
        m.zero_grad()
        torch.manual_seed(1)
        loss, parts = stage1_loss(m, batch, 1.0, 10.0, 1e-3, 1.0, 1.0, 1.0)
        loss.backward()
        out.append((loss.detach(), {k: v.detach() for k, v in parts.items()},
                    [p.grad.clone() for p in m.parameters()]))
    (l0, p0, g0), (l1, p1, g1) = out
    assert torch.allclose(l0, l1, rtol=1e-5, atol=1e-7)
    assert p0.keys() == p1.keys()
    for k in p0:
        assert torch.allclose(p0[k].double(), p1[k].double(), rtol=1e-5, atol=1e-7), k
    for a, b in zip(g0, g1):
        assert (a - b).abs().max() <= 1e-5 * a.abs().max().clamp(min=1e-12)
