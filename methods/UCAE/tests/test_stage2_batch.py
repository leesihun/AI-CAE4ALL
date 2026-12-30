"""Stage 2 with several analyses per forward pass (batch_size > 1): the same loss and gradients as one at a time."""
import numpy as np
import pytest
import torch

import training_profiles.processor_training as processor_training
from general_modules import data
from general_modules.batch import make_pack, merge_packs
from general_modules.preprocess import normalize
from model.processors import CORES, Processor
from model.stage2 import combine, stage2_loss, stage2_loss_batch
from tests.test_stage2 import folder, stage1  # noqa: F401  (fixture)

torch.set_num_threads(2)

BATCH_CORES = {           # every node an anchor (ab_upt), supernodes fewer than the nodes: the batched paths run
    "ab_upt": dict(layers=2, heads=4, mlp_ratio=2, nodes=512, infer_nodes=0, supernodes=16, neighbors=4),
    "transolver": dict(layers=2, heads=4, mlp_ratio=2, slices=8),
    "himgn": dict(mp_per_level=[1, 1, 1], clusters=[0.2], checkpointing=False),
}


def test_merge_packs_is_make_pack_of_the_tables(folder):
    tables = []
    for name in ("plate", "steps"):
        a = data.open_dataset(name, str(folder), "train")[0]
        t, s, nodes = a.stage2_step(0)
        tables += [normalize(t[0], nodes, s[0]), normalize(t[1], nodes, s[1])]
    merged = merge_packs([make_pack([t]) for t in tables])
    whole = make_pack(tables)
    for k in ("ch_name", "ch_vbar", "ch_ell", "ch_table", "table_sample", "row_ch", "row_v", "row_mask", "row_table",
              "row_node"):
        assert torch.equal(getattr(merged, k), getattr(whole, k)), k


@pytest.mark.parametrize("loss_nodes", [0, 48])
@pytest.mark.parametrize("name", list(BATCH_CORES))
def test_batch_is_the_samples_one_at_a_time(folder, name, loss_nodes):
    pytest.importorskip(CORES[name][0])
    out = (folder / "out").as_posix()
    stage1(folder, out)
    ucae = processor_training.load_frozen(f"{out}/stage1.pth", "cpu")
    torch.manual_seed(0)
    processor = Processor(name, 16, 48, BATCH_CORES[name]).train()
    sets = {k: data.open_dataset(k, str(folder), "train") for k in ("plate", "steps")}
    sampler = processor_training.StepSampler(sets, processor.preparer(), 0, loss_nodes, rotate=True, shift=1.0)
    samples = [sampler.sample(np.random.default_rng([3, i])) for i in range(4)]
    assert len({s.n_nodes for s in samples}) > 1                     # analyses of different sizes: padding

    def run(fn):
        processor.zero_grad(set_to_none=True)
        torch.manual_seed(5)                                          # the same anchors / supernodes in both
        loss, parts = fn()
        loss.backward()
        return float(loss), {k: float(v) for k, v in parts.items()}, [p.grad.clone() for p in processor.parameters()]

    def one_at_a_time():
        res = [stage2_loss(ucae, processor, s, 1.0, 10.0, 1.0) for s in samples]
        return (sum(r[0] for r in res) / len(res),
                {k: sum(r[1][k] for r in res) / len(res) for k in res[0][1]})

    batch = combine(samples, sampler.prepare.join if sampler.prepare is not None else None)
    assert batch.n_nodes == sum(s.n_nodes for s in samples)
    single = run(one_at_a_time)
    together = run(lambda: stage2_loss_batch(ucae, processor, batch, 1.0, 10.0, 1.0))
    assert together[0] == pytest.approx(single[0], rel=1e-5)
    assert together[1] == pytest.approx(single[1], rel=1e-5, abs=1e-8)
    for g1, g2 in zip(single[2], together[2]):
        torch.testing.assert_close(g2, g1, rtol=1e-4, atol=1e-6)


def test_himgn_join_falls_back_when_the_levels_differ():
    from model.processors.himgn import HIMGNCore
    a = {"edge_index_0": torch.zeros(2, 1, dtype=torch.long), "edge_attr_0": torch.zeros(1, 4)}
    b = dict(a, cluster_1=torch.zeros(1, dtype=torch.long))
    assert "_parts" in HIMGNCore.join([a, b], [1, 1])
