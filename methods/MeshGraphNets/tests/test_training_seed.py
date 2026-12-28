"""`training_seed`: seed repeats that share one train/val/test split."""

import random

import numpy as np
import torch

from training_profiles.setup import seed_training


def _draws(config, rank=0):
    used = seed_training(config, rank)
    return used, (random.random(), float(np.random.random()), torch.rand(4).tolist())


def test_defaults_to_split_seed_and_keeps_the_former_torch_stream():
    used, draws = _draws({'split_seed': 7})
    assert used == 7
    torch.manual_seed(7)
    assert draws[2] == torch.rand(4).tolist()
    assert _draws({})[0] == 42


def test_training_seed_changes_every_stream_and_repeats():
    a = _draws({'split_seed': 42, 'training_seed': 43})
    b = _draws({'split_seed': 42, 'training_seed': 44})
    assert a[0] == 43 and b[0] == 44
    assert all(x != y for x, y in zip(a[1], b[1]))
    assert _draws({'split_seed': 42, 'training_seed': 43}) == a
    # the split seed plays no part once training_seed is given
    assert _draws({'split_seed': 1, 'training_seed': 43}) == a


def test_ranks_draw_different_noise():
    base = {'split_seed': 42, 'training_seed': 43}
    assert _draws(base, 0)[1] != _draws(base, 1)[1]
    assert _draws(base, 1)[0] == 43
