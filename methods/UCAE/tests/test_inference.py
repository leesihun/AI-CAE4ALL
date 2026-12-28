"""Presence metrics of the inference (inference_profiles/reconstruction.py)."""
import numpy as np
import torch

from general_modules.batch import make_pack
from general_modules.names import INDEX, N_NAME
from general_modules.preprocess import normalize
from inference_profiles.reconstruction import PRESENCE, presence_errors, table_errors
from model.ucae import UCAE
from tests.test_model import random_table


def given_matrix(pack):
    """(R, n_name) True where the name has a value at the node row in the input."""
    out = np.zeros((pack.n_rows, N_NAME), bool)
    names = pack.ch_name.numpy()[pack.row_ch.numpy()]
    rows = np.nonzero(pack.row_mask.numpy())
    out[rows[0], names[rows]] = True
    return out


def test_presence_errors_by_hand():
    rng = np.random.default_rng(3)
    pack = make_pack([normalize(random_table(rng, 40, "B"))])
    given = given_matrix(pack)
    logit = np.where(given, 4.0, -4.0)
    sup, tra, body = INDEX["prescribed_displacement_x"], INDEX["traction_z"], INDEX["body_acceleration_x"]
    free = np.flatnonzero(~given[:, sup])
    logit[free[:3], sup] = 4.0                                    # 3 false positives of the support
    fixed = np.flatnonzero(given[:, tra])
    logit[fixed[:2], tra] = -4.0                                  # 2 loaded nodes missed
    logit[:10, body] = 4.0                                        # a name the analysis does not have, at 10 nodes
    out = presence_errors(torch.tensor(logit), pack, "B")
    assert set(out) == set(PRESENCE)
    assert out["presence_recall"]["prescribed_displacement_x"] == 1.0
    assert np.isclose(out["presence_fpr"]["prescribed_displacement_x"], 3 / len(free))
    assert np.isclose(out["presence_recall"]["traction_z"], 1 - 2 / len(fixed))
    assert out["presence_fpr"]["traction_z"] == 0.0
    assert np.isclose(out["presence_absent"]["body_acceleration_x"], 10 / pack.n_rows)
    assert out["presence_absent"]["friction_coefficient"] == 0.0
    assert "youngs_modulus" not in out["presence_recall"]            # given at every node: no recall / fpr
    assert "displacement_x" not in out["presence_absent"]            # a name of table A, not of table B


def test_table_errors_adds_presence_only_with_the_head():
    rng = np.random.default_rng(4)
    table = random_table(rng, 30, "B")
    torch.manual_seed(0)
    plain, head = UCAE(32, 1, 1, 16).eval(), UCAE(32, 1, 1, 16, presence=True).eval()
    out = table_errors(plain, table, "cpu", kind="B")
    assert not any(out.get(m) for m in PRESENCE)
    out = table_errors(head, table, "cpu", kind="B")
    assert set(out["presence_recall"]) == {"prescribed_displacement_x", "traction_z", "temperature_change"}
    assert all(0.0 <= v <= 1.0 for m in PRESENCE for v in out[m].values())
