"""Channel subset of table A (general_modules/channel_subset.py): shares, whole quantities, unchanged statistics."""
import numpy as np
import torch

from general_modules.batch import make_batch
from general_modules.channel_subset import keep_mask, quantity_ids, subset_a
from general_modules.data import Table
from general_modules.names import INDEX
from general_modules.preprocess import normalize
from model.ucae import UCAE, stage1_loss
from tests.test_model import random_table

STATIC_A = ([f'displacement_{c}' for c in 'xyz'] + [f'stress_{c}' for c in ('xx', 'yy', 'zz', 'xy', 'yz', 'zx')]
            + [f'strain_{c}' for c in ('xx', 'yy', 'zz', 'xy', 'yz', 'zx')]
            + ['equivalent_plastic_strain', 'von_mises_stress'])
NAMES_A = np.array([INDEX[n] for n in STATIC_A])


def test_quantities_of_the_static_table():
    q = quantity_ids(NAMES_A)
    assert len(np.unique(q)) == 5                                       # displacement, stress, strain, EQPS, von Mises
    assert len(set(q[:3])) == 1 and len(set(q[3:9])) == 1 and len(set(q[9:15])) == 1


def test_shares_and_whole_quantities():
    rng = np.random.default_rng(0)
    q = quantity_ids(NAMES_A)
    full = whole = n = 0
    for _ in range(4000):
        keep = keep_mask(NAMES_A, rng)
        assert 1 <= keep.sum() <= len(keep)
        if keep.all():
            full += 1
            continue
        n += 1
        whole += all(len(set(keep[q == g])) == 1 for g in np.unique(q))
    assert abs(full / 4000 - 0.5) < 0.03
    assert whole / 4000 > 0.3 - 0.03                                     # group mode (30 %) is always whole quantities


def test_kept_channels_keep_their_values_and_statistics():
    rng = np.random.default_rng(1)
    nt = normalize(random_table(rng, 40, 'A'))
    for seed in range(30):
        sub = subset_a(nt, np.random.default_rng(seed))
        idx = [list(nt.names).index(j) for j in sub.names]
        assert np.array_equal(sub.v, nt.v[:, idx]) and np.array_equal(sub.vbar, nt.vbar[idx])
        assert np.array_equal(sub.ell, nt.ell[idx]) and np.array_equal(sub.y, nt.y[:, idx])


def test_loss_only_on_the_kept_channels():
    rng = np.random.default_rng(2)
    n = 30
    y = rng.normal(size=(n, len(NAMES_A))) * 10.0 ** rng.integers(-4, 8, len(NAMES_A))
    full = normalize(Table(NAMES_A, y, np.ones_like(y, bool)))
    tb = normalize(random_table(rng, n, 'B'))
    sub = full.channels(np.arange(len(NAMES_A)) < 9)                    # displacement + stress only
    torch.manual_seed(0)
    m = UCAE(16, 1, 1, 16).train()
    batch = make_batch([(sub, tb)])
    assert len(batch.pack_a.ch_name) == 9
    loss, parts = stage1_loss(m, batch, 1.0, 10.0)
    loss.backward()
    assert torch.isfinite(loss)
