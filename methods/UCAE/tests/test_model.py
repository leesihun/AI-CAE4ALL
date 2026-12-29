"""Checks without data files and without GPU: preprocessing, invariances, array sizes, loss, decoder channel mean."""
import numpy as np
import pytest
import torch

from general_modules.batch import make_batch, make_pack
from general_modules.data import Table
from model.ucae import UCAE, Reconstruction, channel_mean, decoded_values, physical_terms, stage1_loss, table_losses
from general_modules.names import INDEX, N_NAME
from general_modules.preprocess import denormalize, normalize, statistics

torch.set_num_threads(2)


def random_table(rng, n=50, kind="B"):
    """A table with coordinates, a sparse channel (with 0 values), a constant channel and a wide-range channel."""
    if kind == "A":
        chs = dict(displacement_x=rng.normal(1e-4, 3e-5, n), displacement_y=rng.normal(0, 1e-6, n),
                   von_mises_stress=np.abs(rng.normal(7e7, 5e7, n)))
    else:
        some = rng.random(n) < 0.3
        some[:2] = True
        chs = dict(x=rng.normal(0.01, 0.05, n), y=rng.normal(-0.07, 0.03, n), z=np.zeros(n),
                   prescribed_displacement_x=np.where(some, 0.0, np.nan),
                   traction_z=np.where(~some, 3.327e5, np.nan), youngs_modulus=np.full(n, 113.8e9),
                   temperature_change=np.where(some, rng.normal(0, 1, n) * 10.0 ** rng.integers(-3, 3, n), np.nan))
    names = list(chs)
    y = np.stack([chs[k] for k in names], 1)
    B = np.isfinite(y)
    return Table(np.array([INDEX[k] for k in names]), np.where(B, y, 0.0), B)


def model(d=32, L=2, M=2, head_size=16):
    torch.manual_seed(0)
    return UCAE(d, L, M, head_size).eval()


# ----------------------------------------------------------------------------------------------- preprocessing
def rel_l2(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


@pytest.mark.parametrize("kind", ["A", "B"])
def test_round_trip(kind):
    rng = np.random.default_rng(1)
    t = random_table(rng, 200, kind)
    nt = normalize(t)
    for k in range(t.K):
        m = t.B[:, k]
        if np.abs(t.y[m, k]).max() == 0:
            continue
        back = denormalize(nt.v[m, k], nt.vbar[k], nt.ell[k])
        assert rel_l2(back, t.y[m, k]) < 1e-6
        f32 = denormalize(nt.v[m, k].astype(np.float32).astype(np.float64), np.float64(np.float32(nt.vbar[k])),
                          np.float64(np.float32(nt.ell[k])))
        assert rel_l2(f32, t.y[m, k]) < 1e-5                           # 32-bit storage (design note 3.6: 1.1e-6)


def test_statistics():
    rng = np.random.default_rng(2)
    t = random_table(rng, 100, "B")
    mu, s = statistics(t.y, t.B, t.names)
    xyz = t.y[:, :3]
    assert np.allclose(mu[:3], xyz.mean(0))
    shared = np.sqrt(((xyz - xyz.mean(0)) ** 2).sum(1).mean())
    assert np.allclose(s[:3], shared)                                  # one scale for the three axes
    k = list(t.names).index(INDEX["prescribed_displacement_x"])        # all values 0 -> lower bound 1e-12
    assert s[k] == 1e-12 and mu[k] == 0
    k = list(t.names).index(INDEX["youngs_modulus"])                     # constant -> 1e-6 |mu|
    assert np.isclose(s[k], 1e-6 * 113.8e9)
    nt = normalize(t)
    assert np.all(nt.v[~t.B] == 0)
    assert np.isclose(nt.ell[list(t.names).index(INDEX["prescribed_displacement_x"])], -12)


# ----------------------------------------------------------------------------------------------- invariances
def tokens(m, table):
    nt = normalize(table)
    pack = make_pack([nt])
    with torch.no_grad():
        t = m.encode(pack)
    out = torch.full((table.N, t.shape[1]), float("nan"))
    out[pack.row_node] = t
    return out


def test_token_invariance_channel_order():
    m, t = model(), random_table(np.random.default_rng(3), 40, "B")
    p = np.random.default_rng(4).permutation(t.K)
    a, b = tokens(m, t), tokens(m, Table(t.names[p], t.y[:, p], t.B[:, p]))
    assert torch.allclose(a, b, atol=1e-5)


def test_token_invariance_node_order():
    m, t = model(), random_table(np.random.default_rng(5), 40, "B")
    p = np.random.default_rng(6).permutation(t.N)
    a, b = tokens(m, t), tokens(m, Table(t.names, t.y[p], t.B[p]))
    assert torch.allclose(a[p], b, atol=1e-5)


def test_token_invariance_missing_values():
    m, t = model(), random_table(np.random.default_rng(7), 40, "B")
    junk = np.where(t.B, t.y, np.random.default_rng(8).normal(0, 1e6, t.y.shape))
    assert torch.allclose(tokens(m, t), tokens(m, Table(t.names, junk, t.B)), atol=1e-6)


def test_nodes_not_mixed():
    """The token of a node depends only on its own row (and the channel statistics)."""
    m = model()
    rng = np.random.default_rng(9)
    t = random_table(rng, 30, "A")
    nt = normalize(t)
    pack = make_pack([nt])
    with torch.no_grad():
        full = m.encode(pack)
        part = m.encode(pack.rows(5, 12))
    assert torch.allclose(full[5:12], part, atol=1e-6)


# ---------------------------------------------------------------------------------------------- sizes (design note 5.5)
def test_sizes_every_stage():
    d, L, M = 32, 2, 2
    m = model(d, L, M)
    rng = np.random.default_rng(10)
    tabs = [normalize(random_table(rng, n, "B")) for n in (20, 30)]
    pack = make_pack(tabs)
    C, R, kmax = len(pack.ch_name), pack.n_rows, pack.row_ch.shape[1]
    assert C == sum(t.K for t in tabs) and kmax == max(t.K for t in tabs)
    assert R == sum(int(t.B.any(1).sum()) for t in tabs)
    enc, dec = m.encoder, m.decoder
    with torch.no_grad():
        c = enc.mlp_c(torch.stack([pack.ch_vbar, pack.ch_ell], -1)) + enc.E[pack.ch_name]
        assert c.shape == (C, d)                                                     # K x 2 -> K x d
        h = enc.mlp_v(pack.row_v.unsqueeze(-1)) + c[pack.row_ch]
        assert h.shape == (R, kmax, d)                                               # N x K x 1 -> N x K x d
        for block in enc.blocks:
            h = block(h, ~pack.row_mask)
            assert h.shape == (R, kmax, d)                                           # K_i x d -> K_i x d
        t = enc(pack)
        assert t.shape == (R, d)                                                     # -> 1 x d per node
        assert enc.E.shape == (N_NAME, d) and enc.blocks[0].attn.num_heads == d // 16
        z = t
        for block in dec.blocks:
            z = block(z)
            assert z.shape == (R, d)                                                 # N x d -> N x d
        o = dec.out(dec.norm(z))
        assert o.shape == (R, 3 * N_NAME)                                            # -> N x 3 n_name
        o_all = dec(t)
        assert o_all.shape == (R, N_NAME, 3)                                             # -> N x n_name x 3
        g = m.decode_rows(t, pack)
        assert g.shape == (R, kmax, 3)                                               # -> N x K x 3
        rec = m.reconstruct(pack)
        assert rec.v_hat.shape == (R, kmax) and rec.vbar_ch.shape == (C,) and rec.ell_ch.shape == (C,)
        assert decoded_values(rec, pack).shape == (R, kmax)                          # -> N x K
        j = pack.ch_name[pack.row_ch]
        assert torch.allclose(g[..., 0], o_all[torch.arange(R)[:, None], j, 0])          # row j(k) of O_i


def test_chunked_reconstruction_is_the_same():
    m = model()
    pack = make_pack([normalize(random_table(np.random.default_rng(11), 64, "B"))])
    with torch.no_grad():
        a, b = m.reconstruct(pack), m.reconstruct(pack, chunk=10)
    assert torch.allclose(a.v_hat, b.v_hat, atol=1e-6) and torch.allclose(a.ell_ch, b.ell_ch, atol=1e-6)


# ----------------------------------------------------------------------------------------------- decoder mean, loss
def test_decoder_channel_mean():
    rng = np.random.default_rng(12)
    tabs = [normalize(random_table(rng, n, "B")) for n in (15, 25)]
    pack = make_pack(tabs)
    vals = torch.from_numpy(rng.normal(size=tuple(pack.row_v.shape)).astype(np.float32))
    got = channel_mean(vals, pack).numpy()
    v, ch, mask = vals.numpy(), pack.row_ch.numpy(), pack.row_mask.numpy()
    for c in range(len(pack.ch_name)):
        expect = v[(ch == c) & mask].mean()
        assert np.isclose(got[c], expect, atol=1e-6)


def test_channel_mean_64_bit_on_a_large_mesh():
    """A constant ell = 11.3 (Young's modulus scale) on 20,000 nodes: a 32-bit sum drifts by ~1e-3, i.e. ~0.2 % in
    10^ell; the 64-bit mean must keep it to rounding."""
    pack = make_pack([normalize(random_table(np.random.default_rng(13), 20000, "B"))])
    vals = torch.full(tuple(pack.row_v.shape), 11.3, dtype=torch.float32)
    got = channel_mean(vals, pack)
    assert got.dtype == torch.float64
    assert (got - float(np.float32(11.3))).abs().max().item() < 1e-9


def perfect(pack):
    ch = pack.row_ch
    return Reconstruction(pack.row_v.clone(), pack.ch_vbar[ch].clone(), pack.ch_ell[ch].clone(),
                          pack.ch_vbar.clone(), pack.ch_ell.clone())


def test_loss_zero_for_perfect_output():
    rng = np.random.default_rng(13)
    tabs = [normalize(random_table(rng, n, "A")) for n in (10, 20)]
    pack = make_pack(tabs)
    loss, parts = table_losses(perfect(pack), pack, 1.0, 1000.0)
    assert torch.all(loss == 0)
    y_hat = decoded_values(perfect(pack), pack).numpy()                 # perfect outputs give back the values
    for t, tab in enumerate(tabs):
        rows = (pack.row_table == t).numpy()
        y = tab.y[pack.row_node.numpy()[rows]]
        assert rel_l2(y_hat[rows][:, :tab.K], y) < 1e-6


def test_stage1_loss_formula():
    """L = mean over samples of (L^A + L^B); L^A = mean over channels of the per-channel mean over I_k."""
    rng = np.random.default_rng(14)
    samples = [(normalize(random_table(rng, n, "A")), normalize(random_table(rng, n, "B"))) for n in (12, 18)]
    batch = make_batch(samples)
    m = model(16, 1, 1).train()
    loss, parts = stage1_loss(m, batch, 1.0, 10.0)
    loss.backward()
    assert all(p.grad is not None for p in m.parameters())
    with torch.no_grad():
        per = []
        for s, (ta, tb) in enumerate(samples):
            total = 0.0
            for tab in (ta, tb):
                pack = make_pack([tab])
                rec = m.reconstruct(pack)
                total = total + table_losses(rec, pack, 1.0, 10.0)[0][0]
                manual = []
                for k in range(tab.K):
                    sel = pack.row_mask[:, k]
                    e = (rec.v_hat[sel, k] - pack.row_v[sel, k]) ** 2 + (rec.vbar_node[sel, k] - tab.vbar[k]) ** 2 \
                        + 10.0 * (rec.ell_node[sel, k] - tab.ell[k]) ** 2
                    manual.append(e.mean())
                assert torch.isclose(torch.stack(manual).mean(), table_losses(rec, pack, 1.0, 10.0)[0][0], rtol=1e-4)
            per.append(total)
        assert torch.isclose(loss, torch.stack(per).mean(), rtol=1e-4)


def test_physical_terms_by_hand():
    """Decoded scale 10^0.1 too large: term_k = log(1 + (10^0.1 - 1)^2 sum y^2 / max(sum y^2, n (mu^2 + s^2))) with the
    values in physical units; perfect output gives 0; an all-zero channel does not count."""
    rng = np.random.default_rng(21)
    tabs = [normalize(random_table(rng, n, kind)) for n, kind in ((30, "A"), (40, "B"))]
    pack = make_pack(tabs)
    phys, counts = physical_terms(perfect(pack), pack)
    assert float(phys.abs().max()) < 1e-10
    rec = perfect(pack)
    rec = Reconstruction(rec.v_hat, rec.vbar_node, rec.ell_node, rec.vbar_ch, rec.ell_ch + 0.1)
    phys, counts = physical_terms(rec, pack)
    node, table, mask = pack.row_node.numpy(), pack.row_table.numpy(), pack.row_mask.numpy()
    c = 0
    for t, tab in enumerate(tabs):
        rows = table == t
        for k in range(tab.K):
            sel = mask[rows][:, k]
            y = tab.y[node[rows][sel], k]
            zero = tab.s[k] <= 1e-12                    # scale at the floor (z = 0 shares the coordinate scale: counts)
            assert bool(counts[c]) == (not zero), (t, k)
            if not zero:
                ref = max(np.sum(y ** 2), len(y) * (tab.mu[k] ** 2 + tab.s[k] ** 2))
                expect = np.log1p((10 ** 0.1 - 1) ** 2 * np.sum(y ** 2) / ref)
                assert np.isclose(float(phys[c]), expect, rtol=1e-5), (t, k)
            c += 1
    assert not bool(counts.all())                       # prescribed_displacement_x is 0 at every node


def test_physical_weight_adds_alpha_times_term_and_trains():
    rng = np.random.default_rng(22)
    samples = [(normalize(random_table(rng, n, "A")), normalize(random_table(rng, n, "B"))) for n in (12, 18)]
    batch = make_batch(samples)
    m = model(16, 1, 1).eval()
    with torch.no_grad():
        rec = m.reconstruct(batch.pack_a)
        l0, p0 = table_losses(rec, batch.pack_a, 1.0, 10.0)
        l2, p2 = table_losses(rec, batch.pack_a, 1.0, 10.0, physical_weight=2.0)
        phys, counts = physical_terms(rec, batch.pack_a)
    assert torch.isclose(p0["phys"], p2["phys"]) and float(p0["phys"]) > 0
    T = batch.pack_a.n_tables
    tp = phys.new_zeros(T).index_add(0, batch.pack_a.ch_table, phys) / \
        phys.new_zeros(T).index_add(0, batch.pack_a.ch_table, counts.double()).clamp(min=1)
    assert torch.allclose(l2 - l0, 2.0 * tp.float(), rtol=1e-5, atol=1e-7)
    m.train()
    loss, parts = stage1_loss(m, batch, 1.0, 10.0, physical_weight=1.0)
    loss.backward()
    assert torch.isfinite(loss) and "A_phys" in parts and "B_phys" in parts
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_select_keeps_statistics():
    rng = np.random.default_rng(15)
    nt = normalize(random_table(rng, 100, "B"))
    sub = nt.select(np.arange(0, 100, 7))
    for k, j in enumerate(sub.names):
        kk = list(nt.names).index(j)
        assert sub.ell[k] == nt.ell[kk] and sub.vbar[k] == nt.vbar[kk]
    assert sub.B.any(0).all()


def test_accumulated_gradient_equals_one_batch():
    rng = np.random.default_rng(15)
    samples = [(normalize(random_table(rng, n, "A")), normalize(random_table(rng, n, "B"))) for n in (12, 18, 9, 15)]
    m = model(16, 1, 1).train()
    stage1_loss(m, make_batch(samples), 1.0, 10.0)[0].backward()
    whole = [p.grad.clone() for p in m.parameters()]
    m.zero_grad(set_to_none=True)
    for part in (samples[:2], samples[2:]):
        (stage1_loss(m, make_batch(part), 1.0, 10.0)[0] / 2).backward()
    for g, p in zip(whole, m.parameters()):
        assert torch.allclose(g, p.grad, rtol=1e-3, atol=1e-6 * (1 + float(g.abs().max())))   # float32 sums of large grads


def test_input_and_output_layers_stay_32_bit_under_autocast():
    m = model(16, 1, 1)
    x = torch.randn(5, 2)
    c, o = m.encoder.mlp_c(x), m.decoder(torch.zeros(3, 16))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.equal(m.encoder.mlp_c(x), c)
        o16 = m.decoder(torch.zeros(3, 16))
    assert o16.dtype == torch.float32 and torch.allclose(o16, o, atol=0.05)
