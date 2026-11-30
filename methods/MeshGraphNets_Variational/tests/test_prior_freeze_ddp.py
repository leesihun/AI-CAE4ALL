"""The prior-only tail under DDP: two gloo ranks on CPU.

Each rank sees only its shard of the training set, so two things must hold for
the tail to be the same recipe as on one GPU:

  1. freeze_for_prior_fit fits the latent standardization on the POOLED shards:
     every rank ends with the same buffers, equal to a single-process fit over
     the whole set (a per-shard fit would give each rank its own coordinates);
  2. train_prior_epoch averages the prior's gradients over the ranks: the tail
     steps the bare prior outside the DDP wrapper, so without that the ranks'
     priors (and the EMA rank 0 saves) drift apart after one step.
"""

from pathlib import Path
import os
import socket
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

MGN_ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
for p in (MGN_ROOT, TESTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from general_modules.mesh_dataset import MeshGraphDataset          # noqa: E402
from model.MeshGraphNets import MeshGraphNets                       # noqa: E402
from training_profiles.training_loop import (                       # noqa: E402
    build_ema_model, freeze_for_prior_fit, train_prior_epoch,
)
from torch.utils.data import Subset                                 # noqa: E402
from torch_geometric.loader import DataLoader                       # noqa: E402
from test_prior_freeze import _config, _write_dataset               # noqa: E402

WORLD = 2
NUM_SAMPLES = 8


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _build(ds_path):
    cfg = _config(ds_path)
    dataset = MeshGraphDataset(str(ds_path), cfg)
    train, _, _ = dataset.split(0.5, 0.25, 0.25, seed=0)
    train.prepare_preprocessing()
    cfg["num_timesteps"] = train.num_timesteps
    torch.manual_seed(0)                    # same initial weights on every rank
    model = MeshGraphNets(cfg, "cpu")
    ema = build_ema_model(model, cfg)
    return cfg, train, model, ema


def _worker(rank, ds_path, out_dir, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    try:
        cfg, train, model, ema = _build(ds_path)
        shard = Subset(train, list(range(rank, len(train), WORLD)))
        loader = DataLoader(shard, batch_size=1, shuffle=False)
        optimizer, _ = freeze_for_prior_fit(model, ema, loader, torch.device("cpu"), cfg,
                                            remaining_epochs=1)
        buffers = {n: getattr(model.prior, n).clone() for n in ("z_shift", "z_scale")}
        ema_buffers = {n: getattr(ema.module.prior, n).clone() for n in ("z_shift", "z_scale")}
        torch.manual_seed(100 + rank)       # different reparam draws per rank
        train_prior_epoch(model, loader, optimizer, torch.device("cpu"), cfg, 0, ema_model=ema)
        torch.save({
            "buffers": buffers, "ema_buffers": ema_buffers,
            "prior": [p.detach().clone() for p in model.prior.parameters()],
            "ema_prior": [p.detach().clone() for p in ema.module.prior.parameters()],
        }, Path(out_dir) / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed unavailable")
def test_prior_tail_is_one_recipe_across_ranks(tmp_path):
    ds_path = tmp_path / "tiny.h5"
    _write_dataset(ds_path, num_samples=NUM_SAMPLES)
    mp.spawn(_worker, args=(str(ds_path), str(tmp_path), _free_port()),
             nprocs=WORLD, join=True)
    ranks = [torch.load(tmp_path / f"rank{r}.pt") for r in range(WORLD)]

    # reference: one process, the whole training set
    cfg, train, model, ema = _build(ds_path)
    freeze_for_prior_fit(model, ema, DataLoader(train, batch_size=1, shuffle=False),
                         torch.device("cpu"), cfg, remaining_epochs=1)
    for name in ("z_shift", "z_scale"):
        ref = getattr(model.prior, name)
        assert not torch.equal(ref, torch.full_like(ref, float(name == "z_scale")))
        for r in ranks:
            # 1. pooled, not per-shard; identical on every rank, mirrored into EMA
            assert torch.equal(r["buffers"][name], ranks[0]["buffers"][name])
            assert torch.allclose(r["buffers"][name], ref, rtol=1e-5, atol=1e-6)
            assert torch.equal(r["ema_buffers"][name], r["buffers"][name])

    # 2. after a tail epoch with different draws per rank, the priors still agree
    for a, b in zip(ranks[0]["prior"], ranks[1]["prior"]):
        assert torch.allclose(a, b, rtol=0, atol=1e-6)
    for a, b in zip(ranks[0]["ema_prior"], ranks[1]["ema_prior"]):
        assert torch.allclose(a, b, rtol=0, atol=1e-6)


def test_rank0_only_eval_switches_the_mmd_gather_off_and_restores_it():
    """Validation runs on rank 0 alone; a live MMD all_gather there deadlocks
    against the ranks waiting at the loss broadcast."""
    from types import SimpleNamespace
    from training_profiles.distributed_training import _rank0_only_eval

    module = SimpleNamespace(model=SimpleNamespace(mmd_gather_ranks=True))
    with _rank0_only_eval(module):
        assert module.model.mmd_gather_ranks is False
    assert module.model.mmd_gather_ranks is True
    with pytest.raises(RuntimeError):
        with _rank0_only_eval(module):
            raise RuntimeError("eval failed")
    assert module.model.mmd_gather_ranks is True
