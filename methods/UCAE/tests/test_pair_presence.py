"""Subset pair of table A (full view + subset view, consistency) and the presence head (model/ucae.py)."""
import math

import numpy as np
import pytest
import torch

from general_modules.batch import make_batch, make_pack
from general_modules.channel_subset import FULL_SHARE, GROUP_SHARE, keep_mask, partial_a, quantity_ids
from general_modules.config_validation import validate_config
from general_modules.data import Table
from general_modules.names import INDEX, N_NAME
from general_modules.preprocess import normalize
from model.ucae import (A_NAME_MASK, B_NAME_MASK, UCAE, Reconstruction, consistency_terms, presence_terms,
                        stage1_loss)
from tests.test_channel_subset import NAMES_A
from tests.test_model import random_table


def static_a(rng, n=30):
    y = rng.normal(size=(n, len(NAMES_A))) * 10.0 ** rng.integers(-4, 8, len(NAMES_A))
    return normalize(Table(NAMES_A, y, np.ones_like(y, bool)))


# ----------------------------------------------------------------------------------------------- channel choice
def old_keep_mask(names, rng):
    """keep_mask before the full_share argument (2026-12-26), to check that the default draws exactly as before."""
    K = len(names)
    keep = np.ones(K, bool)
    u = rng.random()
    if K < 2 or u < FULL_SHARE:
        return keep
    if u < FULL_SHARE + GROUP_SHARE:
        q = quantity_ids(names)
        ids = np.unique(q)
        if len(ids) < 2:
            return keep
        while True:
            dropped = rng.random(len(ids)) < 0.5
            if dropped.any() and not dropped.all():
                return ~np.isin(q, ids[dropped])
    m = int(rng.integers(1, K))
    keep[rng.choice(K, m, replace=False)] = False
    return keep


def test_default_channel_choice_is_unchanged():
    for seed in range(300):
        a, b = np.random.default_rng(seed), np.random.default_rng(seed)
        assert np.array_equal(keep_mask(NAMES_A, a), old_keep_mask(NAMES_A, b))
        assert a.random() == b.random()                                  # same number of draws used


def test_subset_view_always_drops_a_channel():
    rng = np.random.default_rng(3)
    q = quantity_ids(NAMES_A)
    whole = 0
    for _ in range(3000):
        keep = keep_mask(NAMES_A, rng, full_share=0.0)
        assert 1 <= keep.sum() < len(keep)
        whole += all(len(set(keep[q == g])) == 1 for g in np.unique(q))
    assert whole / 3000 > 0.6 - 0.03                                     # group kind 60 %, single kind 40 %


# ----------------------------------------------------------------------------------------------- pair batch
def test_pair_slot_points_at_the_same_node_and_channel():
    rng = np.random.default_rng(4)
    n = 25
    names = np.array([INDEX['displacement_x'], INDEX['stress_xx'], INDEX['von_mises_stress']])
    y = rng.normal(size=(n, 3))
    B = np.ones((n, 3), bool)
    B[: n // 2, 1] = False                                               # stress only at the second half ...
    B[n // 2:, 2] = False                                                # ... von Mises only at the first half
    full = normalize(Table(names, np.where(B, y, 0.0), B))
    sub = full.channels(np.array([False, True, False]))                  # stress only: the first half has no row
    tb = normalize(random_table(rng, n, 'B'))
    other = static_a(rng, n)
    batch = make_batch([(other, tb, partial_a(other, rng)), (full, tb, sub)])
    pa, ps, slot = batch.pack_a, batch.pack_s, batch.pair_slot
    m = ps.row_mask
    assert ps.n_rows < pa.n_rows
    assert torch.equal(pa.row_v.reshape(-1)[slot][m], ps.row_v[m])
    assert torch.equal(pa.ch_name[pa.row_ch].reshape(-1)[slot][m], ps.ch_name[ps.row_ch][m])
    assert torch.equal(pa.row_node.unsqueeze(1).expand_as(pa.row_v).reshape(-1)[slot][m],
                       ps.row_node.unsqueeze(1).expand_as(ps.row_v)[m])


def test_consistency_is_zero_for_equal_views_and_the_loss_combines_both_views():
    rng = np.random.default_rng(5)
    a, tb = static_a(rng), normalize(random_table(rng, 30, 'B'))
    torch.manual_seed(0)
    m = UCAE(16, 1, 1, 16).eval()
    same = make_batch([(a, tb, a)])
    with torch.no_grad():
        c = consistency_terms(m.reconstruct(same.pack_a), m.reconstruct(same.pack_s), same.pack_s, same.pair_slot)
    assert float(c.abs().max()) < 1e-10

    sub = a.channels(np.arange(len(NAMES_A)) < 9)
    pair = make_batch([(a, tb, sub)])
    with torch.no_grad():
        plain, _ = stage1_loss(m, make_batch([(a, tb)]), 1.0, 10.0)
        only_sub, _ = stage1_loss(m, make_batch([(sub, tb)]), 1.0, 10.0)
        l0, p0 = stage1_loss(m, pair, 1.0, 10.0)
        l1, p1 = stage1_loss(m, pair, 1.0, 10.0, consistency_weight=2.0)
    assert torch.isclose(l0, 0.5 * (plain + only_sub), rtol=1e-5)       # same table B in all three
    assert torch.isclose(l1 - l0, 2.0 * p1['C'], rtol=1e-4) and float(p1['C']) > 0
    assert torch.isclose(p0['A'], stage1_loss(m, make_batch([(a, tb)]), 1.0, 10.0)[1]['A'])  # A = full view


def test_pair_training_step_has_gradients():
    rng = np.random.default_rng(6)
    torch.manual_seed(0)
    m = UCAE(16, 1, 1, 16, variational=True, presence=True).train()
    samples = []
    for _ in range(3):
        a = static_a(rng)
        samples.append((a, normalize(random_table(rng, 30, 'B')), partial_a(a, rng)))
    loss, parts = stage1_loss(m, make_batch(samples), 1.0, 10.0, 1e-6, 0.0, 1.0, 1.0)
    loss.backward()
    assert torch.isfinite(loss) and {'S', 'C', 'A_pres', 'S_pres', 'B_pres', 'B_recall', 'B_fpr', 'A_kl'} <= set(parts)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


# ----------------------------------------------------------------------------------------------- presence
def presence_target(pack):
    t = torch.zeros(pack.n_rows, N_NAME, dtype=torch.bool)
    rows = torch.arange(pack.n_rows).unsqueeze(1).expand_as(pack.row_mask)[pack.row_mask]
    t[rows, pack.ch_name[pack.row_ch][pack.row_mask]] = True
    return t


def rec_with_logits(pack, z):
    zero = torch.zeros(pack.row_v.shape)
    return Reconstruction(zero, zero, zero, None, None, None, z)


def test_presence_loss_is_balanced_and_finds_the_supports():
    pack = make_pack([normalize(random_table(np.random.default_rng(7), 200, 'B'))])
    target = presence_target(pack)
    j = INDEX['prescribed_displacement_x']
    assert 0 < target[:, j].float().mean() < 0.6                         # a support at some nodes only
    loss0, _, _ = presence_terms(rec_with_logits(pack, torch.zeros(pack.n_rows, N_NAME)), pack, B_NAME_MASK)
    assert abs(float(loss0[0]) - math.log(2)) < 1e-6                     # balanced: ln 2 whatever the class counts
    good = 12.0 * target.float() - 6.0
    loss, recall, fpr = presence_terms(rec_with_logits(pack, good), pack, B_NAME_MASK)
    assert float(loss[0]) < 0.01 and float(recall) == 1.0 and float(fpr) == 0.0
    blind = good.clone()
    blind[:, j] = -6.0                                                   # supports not found
    loss_b, recall_b, _ = presence_terms(rec_with_logits(pack, blind), pack, B_NAME_MASK)
    assert float(loss_b[0]) > float(loss[0]) and float(recall_b) < 1.0


def test_a_dropped_channel_has_presence_zero():
    rng = np.random.default_rng(8)
    a = static_a(rng)
    sub = a.channels(np.arange(len(NAMES_A)) < 9)                        # strain, EQPS, von Mises left out
    pack = make_pack([sub])
    target = presence_target(pack)
    assert not target[:, INDEX['strain_xx']].any() and target[:, INDEX['stress_xx']].all()
    loss_sub, _, _ = presence_terms(rec_with_logits(pack, 12.0 * target.float() - 6.0), pack, A_NAME_MASK)
    full_target = presence_target(make_pack([a]))
    loss_full, _, _ = presence_terms(rec_with_logits(pack, 12.0 * full_target.float() - 6.0), pack, A_NAME_MASK)
    assert float(loss_sub[0]) < 0.01 < float(loss_full[0])


def test_presence_head_shapes_and_old_checkpoints():
    rng = np.random.default_rng(9)
    pack = make_pack([normalize(random_table(rng, 20, 'B'))])
    torch.manual_seed(0)
    m = UCAE(16, 1, 1, 16, presence=True).eval()
    assert m.decoder(torch.zeros(5, 16)).shape == (5, N_NAME, 4)
    rec = m.reconstruct(pack)
    assert rec.p_logit.shape == (pack.n_rows, N_NAME) and rec.v_hat.shape == pack.row_v.shape
    old = UCAE(16, 1, 1, 16)
    settings = {k: v for k, v in old.settings.items() if k != 'presence'}  # a checkpoint from before 2026-12-27
    UCAE(**settings).load_state_dict(old.state_dict())
    assert UCAE(**settings).reconstruct(pack).p_logit is None


@pytest.mark.parametrize('bad, message', [
    (dict(subset_pair=True, channel_subset=True), 'exclude each other'),
    (dict(consistency_weight=1.0), 'needs subset_pair'),
    (dict(presence_weight=-1.0), 'presence_weight must be >= 0'),
])
def test_config_checks(bad, message):
    cfg = dict(model='ucae', mode='train', gpu_ids=0, dataset_dir='x', datasets=['static'], modelpath='m.pth',
               log_file_dir='l.log', **bad)
    with pytest.raises(ValueError, match=message):
        validate_config(cfg, 'test')
