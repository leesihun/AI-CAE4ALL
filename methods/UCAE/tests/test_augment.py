"""Rotation / reflection and origin shift (general_modules/augment.py): the augmented pair must equal the analysis
seen in the new frame, statistics of all nodes included, also when only some nodes are kept."""
import numpy as np
import pytest
import torch

from general_modules.augment import (AXIS_MAPS, augment_pair, choose, group_moments, random_orthogonal, tensor_map,
                                     transform)
from general_modules.data import Table
from general_modules.names import INDEX
from general_modules.preprocess import statistics
from model.ucae import UCAE

VEC = {g: [INDEX[f"{g}_{c}"] for c in "xyz"] for g in ("displacement", "prescribed_displacement", "traction")}
TEN = {g: [INDEX[f"{g}_{c}"] for c in ("xx", "yy", "zz", "xy", "yz", "zx")] for g in ("stress", "strain")}
XYZ = [INDEX[c] for c in "xyz"]


def table(cols, N):
    """{name index: (values (N,), mask (N,))} -> Table with names in increasing order."""
    names = sorted(cols)
    y = np.stack([np.where(cols[j][1], cols[j][0], 0.0) for j in names], 1)
    B = np.stack([cols[j][1] for j in names], 1)
    return Table(np.array(names), y, B)


def analysis(rng, N=300, partial=False):
    """A synthetic pair: table A (displacement, stress, strain, von Mises), table B (coordinates of a thin plate away
    from the origin, fixed nodes, loaded nodes, Young's modulus)."""
    every = np.ones(N, bool)
    x = rng.normal(size=(N, 3)) * [1.0, 0.3, 0.02] + [5.0, -2.0, 0.5]
    u = rng.normal(size=(N, 3)) * 1e-4
    S = rng.normal(size=(N, 3, 3)) * 1e7
    S = S + S.transpose(0, 2, 1)
    e = S * 1e-11
    A = {j: (u[:, k], every) for k, j in enumerate(VEC["displacement"])}
    for g, T in (("stress", S), ("strain", e)):
        for p, (i, k) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0))):
            A[TEN[g][p]] = (T[:, i, k], every)
    A[INDEX["von_mises_stress"]] = (np.sqrt(1.5 * ((S - np.trace(S, axis1=1, axis2=2)[:, None, None] / 3 * np.eye(3))
                                                   ** 2).sum((1, 2))), every)
    fixed, loaded = np.arange(N) < 40, np.arange(N) >= N - 50
    Bt = {j: (x[:, k], every) for k, j in enumerate(XYZ)}
    for k, j in enumerate(VEC["prescribed_displacement"]):
        mask = fixed if not partial else (fixed if k == 0 else np.zeros(N, bool))
        if mask.any():
            Bt[j] = (np.zeros(N), mask)
    trac = rng.normal(size=(N, 3)) * 1e5
    for k, j in enumerate(VEC["traction"]):
        Bt[j] = (trac[:, k], loaded)
    Bt[INDEX["youngs_modulus"]] = (np.full(N, 2.1e11), every)
    return table(A, N), table(Bt, N), (x, u, S, e, trac)


def full_pair_in_frame(A, B, Q, t):
    """Direct transformation of full tables (every node): vectors Q y, tensors Q S Q^T, coordinates Q x + t."""
    def turn(tab):
        y, Bm = tab.y.copy(), tab.B.copy()
        col = {int(j): k for k, j in enumerate(tab.names)}
        for g in [XYZ] + list(VEC.values()):
            if all(j in col for j in g):
                c = [col[j] for j in g]
                y[:, c] = tab.y[:, c] @ Q.T
                if g == XYZ:
                    y[:, c] += t
        for g in TEN.values():
            if all(j in col for j in g):
                c = [col[j] for j in g]
                y[:, c] = tab.y[:, c] @ tensor_map(Q).T
        return Table(tab.names, np.where(Bm, y, 0.0), Bm)
    return turn(A), turn(B)


def test_tensor_map_is_q_s_qt():
    rng = np.random.default_rng(3)
    Q = random_orthogonal(rng)
    S = rng.normal(size=(3, 3))
    S = S + S.T

    def voigt(M):
        return np.array([M[0, 0], M[1, 1], M[2, 2], M[0, 1], M[1, 2], M[2, 0]])

    assert np.allclose(tensor_map(Q) @ voigt(S), voigt(Q @ S @ Q.T))
    assert np.allclose(Q @ Q.T, np.eye(3)) and len(AXIS_MAPS) == 48


@pytest.mark.parametrize("seed", range(4))
def test_statistics_of_all_nodes_are_exact(seed):
    rng = np.random.default_rng(seed)
    A, B, _ = analysis(rng)
    stats = tuple(statistics(t.y, t.B, t.names) for t in (A, B))
    moments = group_moments((A, B))
    Q, t = random_orthogonal(rng), rng.normal(size=3) * 3
    want = full_pair_in_frame(A, B, Q, t)
    for tab, st, ref in zip((A, B), stats, want):
        new, (mu, s) = transform(tab, *st, moments, Q, t)
        assert np.array_equal(new.names, ref.names) and np.array_equal(new.B, ref.B)
        assert np.allclose(new.y, ref.y, rtol=1e-12, atol=1e-12 * np.abs(ref.y).max())
        mu_ref, s_ref = statistics(ref.y, ref.B, ref.names)
        assert np.allclose(mu, mu_ref, rtol=1e-9, atol=1e-9 * np.abs(mu_ref).max())
        assert np.allclose(s, s_ref, rtol=1e-9)
        vm = list(ref.names).index(INDEX["von_mises_stress"]) if INDEX["von_mises_stress"] in ref.names else None
        if vm is not None:                                           # scalars do not change
            assert np.allclose(new.y[:, vm], tab.y[:, list(tab.names).index(INDEX["von_mises_stress"])])


def test_some_nodes_equal_all_nodes_then_selection():
    rng = np.random.default_rng(7)
    A, B, _ = analysis(rng)
    stats = tuple(statistics(t.y, t.B, t.names) for t in (A, B))
    moments = group_moments((A, B))
    nodes = rng.choice(A.N, 64, replace=False)
    sub = []
    for tab, (mu, s) in zip((A, B), stats):
        keep = tab.B[nodes].any(0)
        sub.append((Table(tab.names[keep], tab.y[nodes][:, keep], tab.B[nodes][:, keep]), (mu[keep], s[keep])))
    one, two = np.random.default_rng(11), np.random.default_rng(11)
    full_t, full_s = augment_pair((A, B), stats, moments, one, True, 2.0)
    part_t, part_s = augment_pair(tuple(x[0] for x in sub), tuple(x[1] for x in sub), moments, two, True, 2.0)
    for ft, fs, pt, ps in zip(full_t, full_s, part_t, part_s):
        keep = ft.B[nodes].any(0)
        assert np.array_equal(pt.names, ft.names[keep])
        assert np.allclose(pt.y, ft.y[nodes][:, keep]) and np.array_equal(pt.B, ft.B[nodes][:, keep])
        assert np.allclose(ps[0], fs[0][keep]) and np.allclose(ps[1], fs[1][keep])


def test_components_at_different_nodes_use_axis_maps():
    rng = np.random.default_rng(5)
    A, B, _ = analysis(rng, partial=True)                            # only prescribed_displacement_x is given
    stats = tuple(statistics(t.y, t.B, t.names) for t in (A, B))
    moments = group_moments((A, B))
    for _ in range(20):
        Q = choose((A, B), moments, rng)
        if Q is None:                                                # original frame
            continue
        assert any(np.allclose(Q, M) for M in AXIS_MAPS)
        want = full_pair_in_frame(A, B, Q, np.zeros(3))
        new, (mu, s) = transform(B, *stats[1], moments, Q, np.zeros(3))
        # the fixed component moves to another axis, with its mask and statistics
        ref_names = sorted(set(B.names) - set(VEC["prescribed_displacement"]) |
                           {VEC["prescribed_displacement"][int(np.argmax(np.abs(Q[:, 0])))]})
        assert list(new.names) == ref_names
        mu_ref, s_ref = statistics(new.y, new.B, new.names)
        assert np.allclose(mu, mu_ref, atol=1e-9 * np.abs(mu_ref).max()) and np.allclose(s, s_ref, rtol=1e-9)
        common = [k for k, j in enumerate(want[1].names) if j not in VEC["prescribed_displacement"]]
        assert np.allclose(new.y[:, [list(new.names).index(want[1].names[k]) for k in common]], want[1].y[:, common])
    with pytest.raises(ValueError):
        transform(B, *stats[1], moments, random_orthogonal(rng), np.zeros(3))


def test_frame_shares_and_original_frame_unchanged():
    """30 % original frame (pair returned as it is, no shift), 20 % axis maps, 50 % any angle."""
    rng = np.random.default_rng(12)
    A, B, _ = analysis(rng)
    stats = tuple(statistics(t.y, t.B, t.names) for t in (A, B))
    moments = group_moments((A, B))
    kinds = {"original": 0, "axis": 0, "angle": 0}
    for _ in range(4000):
        Q = choose((A, B), moments, rng)
        kinds["original" if Q is None else "axis" if any(np.allclose(Q, M) for M in AXIS_MAPS) else "angle"] += 1
    assert abs(kinds["original"] / 4000 - 0.3) < 0.03 and abs(kinds["axis"] / 4000 - 0.2) < 0.03
    for seed in range(40):
        one = np.random.default_rng(seed)
        if choose((A, B), moments, np.random.default_rng(seed)) is None:
            (A2, B2), (sa, sb) = augment_pair((A, B), stats, moments, one, True, 2.0)
            assert A2 is A and B2 is B and sa is stats[0] and sb is stats[1]


def test_shift_moves_only_the_coordinate_mean():
    rng = np.random.default_rng(9)
    A, B, _ = analysis(rng)
    stats = tuple(statistics(t.y, t.B, t.names) for t in (A, B))
    (A2, B2), (sa, sb) = augment_pair((A, B), stats, group_moments((A, B)), rng, rotate=False, shift=2.0)
    assert np.allclose(A2.y, A.y) and np.allclose(sa[0], stats[0][0]) and np.allclose(sa[1], stats[0][1])
    xyz = np.isin(B.names, XYZ)
    move = sb[0][xyz] - stats[1][0][xyz]
    assert np.all(np.abs(move) <= 2.0 * stats[1][1][xyz][0] + 1e-12) and np.abs(move).max() > 0
    assert np.allclose(B2.y[:, xyz] - B.y[:, xyz], move) and np.allclose(sb[1], stats[1][1])


def test_input_layers():
    torch.manual_seed(0)
    new, old = UCAE(32, 1, 1, 16, input_layer="linear"), UCAE(32, 1, 1, 16)
    assert old.settings["input_layer"] == "layernorm" and not hasattr(new.encoder.mlp_c, "norm")
    settings = dict(old.settings)
    settings.pop("input_layer")                                      # checkpoints written before 2026-12-26
    settings.pop("variational")
    UCAE(**settings).load_state_dict(old.state_dict())
    x = torch.linspace(-12, 8, 41)[:, None].repeat(1, 2)
    y = new.encoder.mlp_c(x)
    assert torch.isfinite(y).all() and (y[1:] - y[:-1]).norm(dim=1).min() > 0
    m = new.encoder.mlp_v                                            # no factor on the input: W x + fc2(GELU(fc1 x))
    v = torch.tensor([[3.0]])
    assert torch.allclose(m(v), m.fc2(torch.nn.functional.gelu(m.fc1(v))) + m.lin(v))


def test_variational_token():
    from general_modules.batch import make_batch
    from model.ucae import stage1_loss
    from tests.test_model import random_table
    from general_modules.preprocess import normalize
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    batch = make_batch([(normalize(random_table(rng, 30, 'A')), normalize(random_table(rng, 30, 'B')))
                        for _ in range(3)])
    plain = UCAE(32, 1, 1, 16, input_layer="linear")
    var = UCAE.from_config(dict(latent_dim=32, encoder_blocks=1, decoder_blocks=1, head_size=16, input_layer="linear",
                                kl_weight=1e-6))
    var.load_state_dict(plain.state_dict(), strict=False)            # same weights except the log-variance head
    assert var.settings["variational"] and not plain.settings["variational"]
    var.eval(), plain.eval()
    with torch.no_grad():                                            # evaluation: the token is mu, no noise, no KL
        a, b = var.reconstruct(batch.pack_a), plain.reconstruct(batch.pack_a)
        assert a.kl is None and torch.equal(a.v_hat, b.v_hat)
        assert stage1_loss(var, batch, 1.0, 10.0, 1e-6)[0] == stage1_loss(plain, batch, 1.0, 10.0)[0]
    var.train()
    loss, parts = stage1_loss(var, batch, 1.0, 10.0, 1e-6)
    no_kl = stage1_loss(var, batch, 1.0, 10.0, 0.0)[0]
    assert parts["A_kl"] > 0 and parts["B_kl"] > 0 and torch.isfinite(loss)
    loss.backward()
    assert var.logvar.weight.grad is not None and var.logvar.weight.grad.abs().sum() > 0
    assert no_kl.requires_grad
