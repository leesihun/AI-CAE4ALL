"""Stage 2 on CPU with small synthetic SI files: the step tables, the frame of a step, the AB-UPT core, and
train (stage 1) -> train_processor -> predict end to end for every processor."""
import json
import os
import re

import h5py
import numpy as np
import pytest
import torch

import inference_profiles.prediction as prediction
import training_profiles.processor_training as processor_training
import training_profiles.single_training as single_training
from general_modules import data
from general_modules.augment import augment_step
from general_modules.config_validation import PROCESSORS, validate_config, with_defaults
from general_modules.load_config import load_config
from general_modules.names import INDEX, NAMES
from general_modules.preprocess import normalize
from model.processors import CORES, Processor
from model.processors.ab_upt import ABUPTCore
from model.stage2 import predict, stage2_loss
from tests.test_cache import write_static

torch.set_num_threads(2)


def write_mesh(path, n_analyses, nodes, seed, times=2):
    """write_static plus mesh_edge: a chain through all nodes and some random extra edges (connected, each once)."""
    write_static(path, n_analyses, nodes, seed, times)
    rng = np.random.default_rng(seed + 1000)
    with h5py.File(path, "a") as f:
        for i in range(n_analyses):
            chain = np.stack([np.arange(nodes - 1), np.arange(1, nodes)])
            extra = np.sort(rng.integers(0, nodes, (2, nodes)), 0)
            extra = extra[:, extra[0] + 1 < extra[1]]                       # no self loops, no chain edges
            edges = np.unique(np.concatenate([chain, extra], 1), axis=1)
            f.create_dataset(f"data/{i}/mesh_edge", data=edges.astype(np.int32))


@pytest.fixture
def folder(tmp_path):
    write_mesh(tmp_path / "plate.h5", 3, 300, 1)
    write_mesh(tmp_path / "plate_infer.h5", 2, 300, 2)
    write_mesh(tmp_path / "steps.h5", 2, 200, 3, times=4)
    write_mesh(tmp_path / "steps_infer.h5", 1, 200, 4, times=4)
    return tmp_path


def same(a, b):
    return all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("names", "v", "B", "vbar", "ell", "mu", "s", "y"))


# ------------------------------------------------------------------------------------------------- step tables
def test_step_tables(folder):
    a = data.open_dataset("steps", str(folder), "train")[0]
    assert a.steps == 3
    for n in range(a.steps):
        tables, stats, nodes = a.stage2_step(n)
        assert nodes is None
        now, _ = a.stage1_pair(n)
        nxt, step = a.stage1_pair(n + 1)
        for mine, ref in zip(tables, (now, step, nxt)):
            assert np.array_equal(mine.names, ref.names) and np.array_equal(mine.y, ref.y)
            assert np.array_equal(mine.B, ref.B)
        for (mu, s), ref in zip(stats, (now, step, nxt)):                  # statistics of all nodes of each table
            assert same(normalize(ref, None, (mu, s)), normalize(ref))
    assert np.all(a.stage2_step(0)[0][0].y == 0)                            # the unloaded state
    with pytest.raises(IndexError):
        a.stage2_step(3)
    edges = a.edges()
    assert edges.shape[0] == 2 and edges.dtype == np.int64 and edges.max() == a.n_nodes - 1


@pytest.mark.parametrize("key", ["plate", "steps"])
def test_step_blocks_with_and_without_cache(folder, tmp_path, key):
    plain = data.open_dataset(key, str(folder), "train")
    fast = data.open_dataset(key, str(folder), "train", cache_dir=str(tmp_path / "cache"), use_cache=True)
    data.ensure_moments(fast)
    for a, b in zip(plain, fast):
        for n in range(a.steps):
            full = [normalize(t, None, s) for t, s in zip(*a.stage2_step(n)[:2])]
            for start, count in ((0, 64), (a.n_nodes - 10, 64), (5, 10 * a.n_nodes)):
                ta, sa, na = a.stage2_step(n, start, count)
                tb, sb, nb = b.stage2_step(n, start, count)
                block = a.block_nodes(start, count) if count < a.n_nodes else np.arange(a.n_nodes)
                assert nb is None and (na is None) == (count >= a.n_nodes)
                for f, x, sx, y, sy in zip(full, ta, sa, tb, sb):
                    ref = f.select(block)
                    assert same(normalize(x, na, sx), ref) and same(normalize(y, nb, sy), ref)
            for ma, mb in zip(a.step_moments(n), b.step_moments(n)):
                assert np.allclose(ma, mb, equal_nan=True)


def test_step_in_another_frame(folder):
    """One orthogonal map for all three tables: lengths of vectors, von Mises stress and node distances stay."""
    a = data.open_dataset("steps", str(folder), "train")[0]
    tables, stats, _ = a.stage2_step(1)
    seen = set()
    for seed in range(12):
        new, new_stats = augment_step(tables, stats, a.step_moments(1), np.random.default_rng(seed), True, 2.0)
        col = [{NAMES[j]: k for k, j in enumerate(t.names)} for t in new]
        old = [{NAMES[j]: k for k, j in enumerate(t.names)} for t in tables]
        moved = not np.array_equal(new[1].y, tables[1].y)
        seen.add(moved)
        for i in (0, 2):                                                    # table A at n and at n+1
            d_new = new[i].y[:, [col[i][f"displacement_{c}"] for c in "xyz"]]
            d_old = tables[i].y[:, [old[i][f"displacement_{c}"] for c in "xyz"]]
            assert np.allclose(np.linalg.norm(d_new, axis=1), np.linalg.norm(d_old, axis=1), rtol=1e-9, atol=1e-18)
            assert np.array_equal(new[i].y[:, col[i]["von_mises_stress"]], tables[i].y[:, old[i]["von_mises_stress"]])
        x_new = new[1].y[:, [col[1][c] for c in "xyz"]]
        x_old = tables[1].y[:, [old[1][c] for c in "xyz"]]
        assert np.allclose(np.linalg.norm(x_new[1:] - x_new[:-1], axis=1), np.linalg.norm(x_old[1:] - x_old[:-1], axis=1))
        if moved:                                                           # the same Q turned input and target
            q_in = np.linalg.lstsq(tables[1].y[:, :3] - stats[1][0][:3], new[1].y[:, :3] - new_stats[1][0][:3],
                                   rcond=None)[0].T
            d_old = tables[2].y[:, [old[2][f"displacement_{c}"] for c in "xyz"]]
            d_new = new[2].y[:, [col[2][f"displacement_{c}"] for c in "xyz"]]
            assert np.allclose(d_old @ q_in.T, d_new, rtol=1e-6, atol=1e-12)
        for t, (mu, s) in zip(new, new_stats):
            assert len(mu) == len(s) == t.K and np.all(s > 0)
    assert seen == {True, False}                                            # original frame and turned frames


# ------------------------------------------------------------------------------------------------ AB-UPT core
def anchor(nodes=8, infer_nodes=0, width=48, supernodes=64, neighbors=5):
    """supernodes 64: every anchor of these small tests is a supernode (nothing random in the geometry encoder)."""
    torch.manual_seed(0)
    return ABUPTCore(width, layers=2, heads=4, mlp_ratio=2, nodes=nodes, infer_nodes=infer_nodes,
                     supernodes=supernodes, neighbors=neighbors)


@pytest.mark.parametrize("supernodes", [0, 64, 4])
def test_anchor_queries_do_not_change_other_nodes(supernodes):
    """The nodes 0 .. 7 are the anchors (fixed here): a query gives the same output whichever other queries are in the
    call, with and without the geometry encoder (its points are the anchors, so it does not see the queries)."""
    core = anchor(supernodes=supernodes).eval()
    core.split = lambda n, device: (torch.arange(8), torch.arange(8, n))
    h, pos = torch.randn(30, 48), torch.randn(30, 3)
    with torch.no_grad():
        out = core(h, pos)
        assert out.shape == h.shape
        assert torch.allclose(out[:20], core(h[:20], pos[:20]), atol=1e-5)          # fewer query nodes
        moved = h.clone()
        moved[:8] = torch.randn(8, 48)
        assert float((out[8:] - core(moved, pos)[8:]).abs().max()) > 1e-5           # the anchors do matter
    core.train()
    core(h, pos).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in core.parameters())
    assert (core.geometry is None) == (supernodes == 0)


def test_training_anchors_are_a_new_random_draw():
    """Whatever the order of the nodes given (max_nodes 0 gives mesh order), the anchors of a training pass are
    random and change from pass to pass; at inference the draw is fixed by the number of nodes."""
    core = anchor(nodes=16, infer_nodes=16).train()
    draws = [core.split(200, torch.device('cpu')) for _ in range(4)]
    for ia, iq in draws:
        assert len(ia) == 16 and len(iq) == 184 and len(set(ia.tolist()) | set(iq.tolist())) == 200
        assert ia.tolist() != list(range(16))                                # not the first nodes of the mesh
    assert len({tuple(ia.tolist()) for ia, _ in draws}) == 4
    assert core.split(12, torch.device('cpu'))[1] is None                    # fewer nodes than anchors: all of them
    core.eval()
    a, b = core.split(200, torch.device('cpu')), core.split(200, torch.device('cpu'))
    assert torch.equal(a[0], b[0]) and a[0].tolist() != list(range(16))
    h, pos = torch.randn(200, 48), torch.randn(200, 3)
    with torch.no_grad():
        assert torch.equal(core(h, pos), core(h, pos))                       # a rerun gives the same result
    core.train()
    assert not torch.allclose(core(h, pos), core(h, pos), atol=1e-4)         # other anchors, another result


def test_anchor_inference_and_relative_positions():
    h, pos = torch.randn(30, 48), torch.randn(30, 3)
    every = anchor().eval()
    with torch.no_grad():
        full = every(h, pos)
        assert torch.allclose(full, anchor(nodes=30).train()(h, pos), atol=1e-5)     # all nodes are anchors
        assert not torch.allclose(full, every(h, 1.5 * pos), atol=1e-3)
        perm = torch.randperm(30)
        assert torch.allclose(full[perm], every(h[perm], pos[perm]), atol=1e-4)      # no node order
        some = anchor(infer_nodes=10, supernodes=4).eval()
        assert torch.allclose(some(h, pos), some(h, pos)) and some(h, pos).shape == h.shape
        # without the geometry encoder (it embeds the supernode positions themselves) only differences of the
        # positions count; the angles are of order 10^3 rad in 32 bits, hence the tolerance
        plain = anchor(supernodes=0).eval()
        assert torch.allclose(plain(h, pos), plain(h, pos + torch.tensor([0.3, -0.1, 0.05])), atol=5e-3)
        assert not torch.allclose(full, every(h, pos + torch.tensor([0.3, -0.1, 0.05])), atol=5e-3)


def test_ab_upt_follows_the_reference_layout():
    """Coordinates x 1000 with the Transformer frequencies 10000^(-k/m), LayerNorm eps 1e-6, truncated-normal start,
    no LayerNorm before the output layer, and the geometry block read once by every node before the physics blocks."""
    from model.processors.ab_upt import COORDINATE_SCALE, CrossBlock, GeometryEncoder, rope_table
    core = anchor(nodes=6, infer_nodes=6, supernodes=3, neighbors=2).eval()
    m = 12 // 6
    assert COORDINATE_SCALE == 1000.0 and core.output_norm is False
    assert torch.allclose(core.freqs, torch.tensor([10000.0 ** (-k / m) for k in range(m)]))
    assert isinstance(core.geometry, GeometryEncoder) and isinstance(core.geometry_block, CrossBlock)
    assert len(core.geometry.blocks) == 1 and core.geometry.radius == 0 and core.geometry.selection == 'nearest'
    assert all(mod.eps == 1e-6 for mod in core.modules() if isinstance(mod, torch.nn.LayerNorm))
    assert all(float(mod.bias.detach().abs().max()) == 0 and abs(float(mod.weight.detach().std()) - 0.02) < 0.003
               for mod in core.modules() if isinstance(mod, torch.nn.Linear))
    assert isinstance(Processor("ab_upt", 16, 48, dict(layers=1, heads=4)).norm, torch.nn.Identity)
    assert isinstance(Processor("transolver", 16, 48, dict(layers=1, heads=4)).norm, torch.nn.LayerNorm)

    h, pos = torch.randn(9, 48), torch.randn(9, 3)
    ia, iq = core.split(9, h.device)
    c = pos * 1000.0
    with torch.no_grad():
        tokens, geo_table = core.geometry(c[ia], core.freqs)                 # the geometry points are the anchors
        geo_keys = core.geometry_block.keys(tokens, geo_table)
        x, u = (core.geometry_block(h[i], rope_table(c[i], core.freqs), geo_keys) for i in (ia, iq))
        for block in core.blocks:
            x_new, keys = block.anchors(x, rope_table(c[ia], core.freqs))
            u = block.queries(u, rope_table(c[iq], core.freqs), keys)
            x = x_new
        out = core(h, pos)
    assert torch.allclose(out[ia], x, atol=1e-5) and torch.allclose(out[iq], u, atol=1e-5)


def test_ab_upt_code_is_the_standalone_method():
    """The functions and blocks of the core are the code of methods/AB_UPT/model (the implementation that was compared
    with the reference AB-UPT), unchanged."""
    import inspect
    import model.processors.ab_upt as core
    folder = os.path.join(os.path.dirname(__file__), '..', '..', 'AB_UPT', 'model')
    if not os.path.isdir(folder):
        pytest.skip('methods/AB_UPT is not in this checkout')
    source = ''.join(open(os.path.join(folder, f), encoding='utf-8').read()
                     for f in ('anchor_attention.py', 'geometry.py', 'positional.py', 'checkpointing.py'))
    for name in ('rope_table', 'rope_turn', 'AnchorBlock', 'CrossBlock', 'transformer_frequencies', 'rope_frequencies',
                 'sincos_embed', 'nearest_within', 'GeometryEncoder', 'run_checkpointed'):
        assert inspect.getsource(getattr(core, name)) in source, name


def test_anchor_block_matches_the_reference_layout():
    """The block computed by hand: pre-LN (eps 1e-6), queries read the anchors' keys/values, RoPE pairs (0,1),(2,3)..
    turned by [x f.., y f.., z f..] (the layout of the reference AB-UPT block, checked there with its weights)."""
    from model.processors.ab_upt import AnchorBlock
    torch.manual_seed(1)
    blk = AnchorBlock(24, 2, 2).eval()
    assert blk.norm1.eps == blk.norm2.eps == 1e-6
    x, u, pos_a, pos_u = torch.randn(6, 24), torch.randn(4, 24), torch.randn(6, 3), torch.randn(4, 3)
    freqs = torch.tensor([1.0, 0.3])

    def turn(t, pos):                                                       # t (N, heads, 12)
        ang = (pos[:, :, None] * freqs).flatten(1)[:, None, :]              # (N, 1, 6)
        z = torch.view_as_complex(t.reshape(*t.shape[:-1], -1, 2).contiguous())
        return torch.view_as_real(z * torch.polar(torch.ones_like(ang), ang)).flatten(-2)

    def attend(nq, src, pos_q, pos_s):
        q = turn(blk.q(nq).unflatten(-1, (2, 12)), pos_q)
        k, v = blk.kv(src).unflatten(-1, (2, 2, 12)).unbind(1)
        k = turn(k, pos_s)
        w = torch.softmax(torch.einsum('qhd,khd->hqk', q, k) / 12 ** 0.5, -1)
        return blk.o(torch.einsum('hqk,khd->qhd', w, v).flatten(1))

    with torch.no_grad():
        ln = torch.nn.functional.layer_norm
        src = ln(x, (24,), blk.norm1.weight, blk.norm1.bias, 1e-6)
        xa = x + attend(src, src, pos_a, pos_a)
        xa = xa + blk.mlp(ln(xa, (24,), blk.norm2.weight, blk.norm2.bias, 1e-6))
        uq = u + attend(ln(u, (24,), blk.norm1.weight, blk.norm1.bias, 1e-6), src, pos_u, pos_a)
        uq = uq + blk.mlp(ln(uq, (24,), blk.norm2.weight, blk.norm2.bias, 1e-6))
        from model.processors.ab_upt import rope_table
        got_a, keys = blk.anchors(x, rope_table(pos_a, freqs))
        got_u = blk.queries(u, rope_table(pos_u, freqs), keys)
    assert torch.allclose(got_a, xa, atol=1e-5) and torch.allclose(got_u, uq, atol=1e-5)


def test_processor_standardizes_tokens():
    torch.manual_seed(0)
    p = Processor("ab_upt", 16, 48, dict(layers=1, heads=4, mlp_ratio=2, nodes=8, infer_nodes=0)).eval()
    a, b, pos = 5 + 3 * torch.randn(20, 16), torch.randn(20, 16), torch.randn(20, 3)
    with torch.no_grad():
        plain, inner = p(a, b, pos), p((a - 5) / 3, b, pos)                # statistics still 0 and 1
        p.set_token_statistics(torch.full((16,), 5.0), torch.full((16,), 3.0), torch.zeros(16), torch.ones(16))
        scaled = p(a, b, pos)
        assert torch.allclose(scaled, 5 + 3 * inner, atol=1e-4)            # in and out in standardized units
        p2 = Processor("ab_upt", 16, 48, p.core_settings).eval()
        p2.load_state_dict(p.state_dict())                                 # the statistics travel with the weights
        assert torch.allclose(p2(a, b, pos), scaled) and not torch.allclose(plain, scaled)
    assert set(CORES) == set(PROCESSORS)


# --------------------------------------------------------------------------------------------- end to end
def stage1(folder, out):
    cfg = folder / "config_train_ucae.txt"
    cfg.write_text(
        f"model ucae\nmode train\ngpu_ids -1\ndataset_dir {folder.as_posix()}\ndatasets plate, steps\n"
        f"cache_dir {out}/cache\nmodelpath {out}/stage1.pth\nlog_file_dir {out}/stage1.log\ninput_layer linear\n"
        "latent_dim 16\nencoder_blocks 1\ndecoder_blocks 1\ntraining_epochs 1\nbatch_size 2\n"
        "max_nodes 64\nval_batches 1\n", encoding="utf-8")
    single_training.single_worker(with_defaults(load_config(str(cfg))), str(cfg))


CORE_KEYS = {                # with the kind of recipe of configs/UCAE/stage2: Lion + average, AdamW + average, plain
    "ab_upt": "max_nodes 96\nanchor_nodes 64\nanchor_infer_nodes 64\ngeometry_supernodes 16\ngeometry_neighbors 4\n"
              "optimizer lion\nlearningr 0.00005\nema_decay 0.9999\n",
    "transolver": "max_nodes 96\nema_decay 0.5\n",
    "himgn": "",
}


@pytest.mark.parametrize("name", PROCESSORS)
@pytest.mark.parametrize("extra", ["", "augment_rotation True\naugment_shift 2.0\nloss_nodes 48\nuse_data_cache True\n"])
def test_train_processor_then_predict(folder, name, extra):
    pytest.importorskip(CORES[name][0])
    out = (folder / "out").as_posix()
    stage1(folder, out)
    train = folder / "config_train_processor_ucae.txt"
    train.write_text(
        f"model ucae\nmode train_processor\ngpu_ids -1\ndataset_dir {folder.as_posix()}\ndatasets plate, steps\n"
        f"cache_dir {out}/cache\nencoder_modelpath {out}/stage1.pth\nmodelpath {out}/processor.pth\n"
        f"log_file_dir {out}/processor.log\nprocessor {name}\nprocessor_width 48\nprocessor_layers 2\n"
        "processor_heads 4\ntraining_epochs 3\nwarmup_epochs 1\nbatch_size 2\n"
        "grad_accum_steps 1\nval_interval 2\nval_batches 1\nphysical_weight 1.0\nphysical_start_epoch 1\n"
        "resume_training True\nresume_interval_minutes 0\n" + CORE_KEYS[name] + extra, encoding="utf-8")
    processor_training.processor_worker(with_defaults(load_config(str(train))), str(train))

    log = (folder / "out" / "processor.log").read_text()
    epochs = re.findall(r"^Elapsed: [\d.]+s Epoch (\d+) TrainOpt (\S+) (Valid \S+|Valid skipped) LR: (\S+)$", log, re.M)
    assert [e[0] for e in epochs] == ["0", "1", "2"]
    assert epochs[1][2] == "Valid skipped" and epochs[2][2].startswith("Valid ")
    assert all(np.isfinite(float(e[1])) for e in epochs)
    parts = (folder / "out" / "loss_parts.log").read_text()
    assert "Epoch 0 train v " in parts and "Epoch 2 valid plate loss " in parts and "train_fixed steps" in parts
    assert re.search(r"^Epoch 2 optim grad \S+ clipped \S+$", parts, re.M)
    check = (folder / "out" / "training_check.txt").read_text()          # the report at the end of the training
    assert "3 epochs written of 3" in check and "verdict:" in check and "train v ended at" in check
    ck = torch.load(folder / "out" / "processor.pth", weights_only=False)
    assert ck["stage"] == "processor" and ck["epoch"] == 2 and ck["settings"]["name"] == name and ck["ucae"]["settings"]["d"] == 16
    assert not os.path.exists(f"{out}/processor.pth.resume")
    stage1_weights = torch.load(folder / "out" / "stage1.pth", weights_only=False)["model"]
    assert all(torch.equal(v, stage1_weights[k]) for k, v in ck["ucae"]["model"].items())   # frozen

    infer = folder / "config_predict_ucae.txt"
    infer.write_text(f"model ucae\nmode predict\ngpu_ids -1\ndataset_dir {folder.as_posix()}\ndatasets plate, steps\n"
                     f"cache_dir {out}/cache\nmodelpath {out}/processor.pth\ninference_output_dir {out}/predict\n"
                     "infer_max_times 2\n",
                     encoding="utf-8")
    prediction.run_prediction(with_defaults(load_config(str(infer))), str(infer))
    res = json.loads((folder / "out" / "predict" / "results.json").read_text())["results"]
    assert len(res["plate"]["A"]["relative"]["von_mises_stress"]) == 2 and len(res["steps"]["A"]["relative"]["(table)"]) == 1
    for key in ("plate", "steps"):
        floor, pred = res[key]["A_floor"]["relative"], res[key]["A"]["relative"]
        assert set(floor) == set(pred) and all(np.isfinite(pred[c]).all() for c in pred)
    assert (folder / "out" / "predict" / "summary.txt").read_text().startswith("plate table A predicted")


def test_weight_average_and_optimizers():
    """ema_decay: w_avg <- g w_avg + (1 - g) w with g = min(decay, (1 + t) / (10 + t)); the copy stays in inference
    mode. optimizer lion: one step moves every weight by lr against the sign of its gradient."""
    torch.manual_seed(0)
    p = Processor("transolver", 16, 32, dict(layers=1, heads=2, mlp_ratio=1, slices=4)).train()
    avg = processor_training.WeightAverage(p, 0.9)
    assert not avg.model.training and not any(q.requires_grad for q in avg.model.parameters())
    w0 = p.out.weight.detach().clone()
    with torch.no_grad():
        p.out.weight.add_(1.0)
    avg.update(p)                                                   # t = 1: g = 2 / 11
    assert torch.allclose(avg.model.out.weight, w0 + 1 - 2 / 11, atol=1e-6)
    for _ in range(200):
        avg.update(p)                                               # g has reached the decay 0.9
    assert avg.updates == 201 and torch.allclose(avg.model.out.weight, w0 + 1, atol=1e-5)
    other = processor_training.WeightAverage(p, 0.9)
    other.load(avg.state())                                         # what a resume state carries
    assert other.updates == 201 and torch.equal(other.model.out.weight, avg.model.out.weight)

    lion = processor_training.build_optimizer(dict(optimizer="lion", learningr=0.01, weight_decay=0.0), p.parameters())
    adamw = processor_training.build_optimizer(dict(optimizer="adamw", learningr="0.001", weight_decay=0.05),
                                               p.parameters())
    assert type(lion).__name__ == "Lion" and isinstance(adamw, torch.optim.AdamW)
    assert adamw.defaults["lr"] == 1e-3 and adamw.defaults["weight_decay"] == 0.05
    before = p.in_a.weight.detach().clone()
    p.in_a.weight.grad = torch.ones_like(before)
    lion.step()
    assert torch.allclose(p.in_a.weight, before - 0.01)
    here = os.path.dirname(os.path.abspath(processor_training.__file__))    # lion.py is the standalone method's file
    theirs = os.path.join(here, "..", "..", "AB_UPT", "training_profiles", "lion.py")
    if os.path.exists(theirs):
        with open(os.path.join(here, "lion.py"), "rb") as a, open(theirs, "rb") as b:
            assert a.read() == b.read()


def test_training_check(tmp_path):
    """general_modules/training_check.py on a written log: a run whose loss falls passes, one that does not fall, one
    with a jump and one whose validation loss rises are flagged; a repeated epoch (resume) counts once, the last."""
    from general_modules import training_check

    def run(name, v, valid=None):
        d = tmp_path / name
        d.mkdir()
        log = ["UCAE training epoch log file", "training_epochs        %d" % len(v), "physical_weight 1.0",
               "physical_start_epoch 2"]
        parts = []
        for k, x in enumerate(v):
            val = valid[k] if valid else x
            log.append(f"Elapsed: {60.0 * (k + 1):.2f}s Epoch {k} TrainOpt {x:.4e} Valid {val:.4e} LR: 1.0000e-04")
            parts += [f"Epoch {k} train v {x:.4e} vbar {x:.4e} ell {x:.4e} phys {x:.4e}",
                      f"Epoch {k} optim grad 2.0000e+00 clipped 5.0000e-01",
                      f"Epoch {k} valid plate loss {val:.4e} v {val:.4e} phys {val:.4e}",
                      f"Epoch {k} train_fixed plate loss {x:.4e} v {x:.4e} phys {x:.4e}"]
        (d / "train.log").write_text("\n".join(log) + "\n")
        (d / "loss_parts.log").write_text("\n".join(parts) + "\n")
        return d

    falling = [2.0 * 0.8 ** k for k in range(20)]
    good = run("good", falling)
    lines, failed = training_check.report(good)
    assert failed == 0 and lines[-1].strip() == "verdict: OK" and "20 epochs written of 20, 1.0 min per epoch" in lines[0]
    assert training_check.cell(good) == "2>0.029 g1"
    assert abs(training_check.relative_l2(np.log(1 + 0.25 ** 2)) - 0.25) < 1e-12
    r = training_check.read(good)
    assert r["physical_start"] == 2 and r["parts"]["valid plate"]["loss"][19] == pytest.approx(falling[19], rel=1e-3)

    flat = training_check.report(run("flat", [1.0 - 0.01 * k for k in range(20)]))
    assert flat[1] == 1 and any("hardly fell" in x for x in flat[0])
    jump = falling[:10] + [5.0] + falling[11:]
    assert any("2 jumps" in x for x in training_check.report(run("jump", jump))[0])
    rising = training_check.report(run("rising", falling, valid=falling[:10] + [falling[9] * 1.3 ** k for k in range(10)]))
    assert rising[1] == 1 and any("rose x" in x for x in rising[0])
    nan = training_check.report(run("nan", falling[:5] + [float("nan")]))
    assert nan[1] >= 1 and any("NaN" in x for x in nan[0])

    with open(good / "loss_parts.log", "a") as f:                   # an epoch written again after a resume
        f.write("Epoch 19 train v 1.0000e-03 vbar 1.0000e-03 ell 1.0000e-03 phys 1.0000e-03\n")
    assert training_check.read(good)["parts"]["train"]["v"][19] == 1e-3
    assert training_check.report(tmp_path / "missing")[1] is None and training_check.cell(tmp_path / "missing") == "-"
    pytest.importorskip("matplotlib")
    assert os.path.exists(training_check.plot(good)) and (good / "loss_curve.png").stat().st_size > 1000


@pytest.mark.parametrize("mode,grad_nodes", [("finetune", 0), ("scratch", 0), ("finetune", 16)])
def test_encoder_train_one_stage_controls(folder, mode, grad_nodes, capsys):
    """encoder_train finetune / scratch: the encoder-decoder trains with the processor and the checkpoint holds it;
    a cut-off run resumes (state of both), mode predict reads the trained encoder-decoder."""
    out = (folder / "out").as_posix()
    stage1(folder, out)
    train = folder / "config_train_processor_ucae.txt"
    text = (f"model ucae\nmode train_processor\ngpu_ids -1\ndataset_dir {folder.as_posix()}\ndatasets plate, steps\n"
            f"cache_dir {out}/cache\nencoder_modelpath {out}/stage1.pth\nmodelpath {out}/processor.pth\n"
            f"log_file_dir {out}/processor.log\nprocessor transolver\nprocessor_width 48\nprocessor_layers 2\n"
            "processor_heads 4\ntraining_epochs 3\nwarmup_epochs 1\nbatch_size 2\n"
            "grad_accum_steps 1\nval_interval 2\nval_batches 1\nmax_nodes 96\nema_decay 0.5\n"
            "resume_training True\nresume_interval_minutes 0\n"
            f"encoder_train {mode}\nencoder_lr_scale 0.5\nencoder_grad_nodes {grad_nodes}\n")
    train.write_text(text, encoding="utf-8")
    processor_training.processor_worker(with_defaults(load_config(str(train))), str(train))
    ck = torch.load(folder / "out" / "processor.pth", weights_only=False)
    assert ck["epoch"] == 2 and not os.path.exists(f"{out}/processor.pth.resume")
    s1 = torch.load(folder / "out" / "stage1.pth", weights_only=False)
    assert ck["ucae"]["settings"] == s1["settings"]
    changed = [k for k, v in ck["ucae"]["model"].items() if not torch.equal(v, s1["model"][k])]
    assert len(changed) > len(ck["ucae"]["model"]) // 2                   # encoder and decoder trained (or new)
    printed = capsys.readouterr().out
    assert re.search(r"encoder-decoder trained too: [\d,]+ weights at learningr x " + ("0.5" if mode == "finetune"
                                                                                         else "1"), printed)
    assert ("from 16 random node rows" in printed) == (grad_nodes == 16)

    infer = folder / "config_predict_ucae.txt"
    infer.write_text(f"model ucae\nmode predict\ngpu_ids -1\ndataset_dir {folder.as_posix()}\ndatasets plate, steps\n"
                     f"cache_dir {out}/cache\nmodelpath {out}/processor.pth\ninference_output_dir {out}/predict\n"
                     "infer_max_times 2\n", encoding="utf-8")
    prediction.run_prediction(with_defaults(load_config(str(infer))), str(infer))
    res = json.loads((folder / "out" / "predict" / "results.json").read_text())["results"]
    assert all(np.isfinite(res["plate"]["A"]["relative"]["(table)"]))


def test_processor_epoch_is_one_pass(folder, capsys):
    out = (folder / "out").as_posix()
    stage1(folder, out)
    sets = {"plate": data.open_dataset("plate", str(folder), "train"), "steps": data.open_dataset("steps", str(folder), "train")}
    n = sum(len(v) for v in sets.values())
    train = folder / "config_train_processor_ucae.txt"
    train.write_text(
        f"model ucae\nmode train_processor\ngpu_ids -1\ndataset_dir {folder.as_posix()}\ndatasets plate, steps\n"
        f"cache_dir {out}/cache\nencoder_modelpath {out}/stage1.pth\nmodelpath {out}/processor.pth\n"
        f"log_file_dir {out}/processor.log\nprocessor transolver\nprocessor_width 48\nprocessor_layers 2\n"
        "processor_heads 4\ntraining_epochs 2\nwarmup_epochs 1\nbatch_size 2\nnum_workers 0\n"
        "grad_accum_steps 1\nval_interval 1\nval_batches 1\nmax_nodes 96\n", encoding="utf-8")
    processor_training.processor_worker(with_defaults(load_config(str(train))), str(train))
    printed = capsys.readouterr().out
    assert f"one pass over the {n} training analyses = {-(-n // 2)} optimizer steps of 2 analyses" in printed
    assert torch.load(folder / "out" / "processor.pth", weights_only=False)["epoch"] == 1


def _errors(config):
    try:
        validate_config(config)
    except ValueError as e:
        return str(e).split(": ", 1)[1].split("; ")
    return []


def test_encoder_train_keys_are_checked():
    base = {"model": "ucae", "mode": "train_processor", "encoder_modelpath": "x.pth", "modelpath": "y.pth",
            "datasets": "plate"}
    assert not [e for e in _errors(dict(base, encoder_train="finetune", encoder_lr_scale=0.1)) if "encoder" in e]
    assert any("encoder_train must be" in e for e in _errors(dict(base, encoder_train="joint")))
    assert any("encoder_lr_scale must be > 0" in e for e in _errors(dict(base, encoder_lr_scale=0.0)))
    assert any("read by mode train_processor only" in e
               for e in _errors(dict(base, mode="train", encoder_train="scratch")))
    assert any("encoder_grad_nodes needs encoder_train" in e for e in _errors(dict(base, encoder_grad_nodes=64)))
    assert any("encoder_grad_nodes must be" in e
               for e in _errors(dict(base, encoder_train="scratch", encoder_grad_nodes=-1)))
    assert not [e for e in _errors(dict(base, encoder_train="scratch", encoder_grad_nodes=64)) if "encoder" in e]
    assert "encoder_train" not in with_defaults({})         # not a default: old resume fingerprints stay valid
    assert "encoder_grad_nodes" not in with_defaults({})


def test_only_the_processor_is_trained(folder):
    out = (folder / "out").as_posix()
    stage1(folder, out)
    ucae = processor_training.load_frozen(f"{out}/stage1.pth", "cpu")
    sets = {"plate": data.open_dataset("plate", str(folder), "train")}
    torch.manual_seed(0)
    processor = Processor("ab_upt", 16, 48, dict(layers=1, heads=4, mlp_ratio=2, nodes=32, infer_nodes=0)).train()
    sampler = processor_training.StepSampler(sets, None, max_nodes=64, loss_nodes=40)
    sample = sampler.sample(np.random.default_rng(0))
    assert sample.n_nodes == 64 and len(sample.loss_rows) == 40 and sample.pack_y.n_rows == 40
    loss, parts = stage2_loss(ucae, processor, sample, 1.0, 10.0, 1.0)
    loss.backward()
    assert set(parts) == {"v", "vbar", "ell", "phys"} and torch.isfinite(loss)
    assert all(p.grad is None for p in ucae.parameters()) and not ucae.training
    assert all(p.grad is not None for p in processor.parameters())
    full = sampler.build(sets["plate"][0], 0)                               # validation: all nodes, mesh order
    assert full.n_nodes == 300 and full.loss_rows is None and full.mesh is None
    with torch.no_grad():
        rec = predict(ucae, processor.eval(), full)
    assert rec.v_hat.shape == full.pack_y.row_v.shape
    target = full.pack_y
    assert INDEX["displacement_x"] in target.ch_name.tolist()


def test_trained_encoder_runs_in_checkpointed_pieces(folder, monkeypatch):
    """encoder_train finetune / scratch: the encoder runs in GRAD_CHUNK node-row pieces under activation
    checkpointing (memory of one piece for any number of nodes); loss and every gradient equal one plain call."""
    import model.stage2 as stage2
    out = (folder / "out").as_posix()
    stage1(folder, out)
    ucae = processor_training.load_frozen(f"{out}/stage1.pth", "cpu").requires_grad_(True)
    sets = {"plate": data.open_dataset("plate", str(folder), "train")}
    torch.manual_seed(0)
    processor = Processor("ab_upt", 16, 48, dict(layers=1, heads=4, mlp_ratio=2, nodes=32, infer_nodes=0)).eval()
    sample = processor_training.StepSampler(sets, None, max_nodes=64).sample(np.random.default_rng(0))
    grads = []
    for piece in (10 ** 9, 7):                                   # one call, then 7-row pieces (64 nodes: 10 pieces)
        monkeypatch.setattr(stage2, "GRAD_CHUNK", piece)
        ucae.zero_grad(set_to_none=True)
        processor.zero_grad(set_to_none=True)
        loss, _ = stage2_loss(ucae, processor, sample, 1.0, 10.0, 1.0, grad_encoder=True)
        loss.backward()
        grads.append((loss.detach(), [p.grad.clone() for p in ucae.encoder.parameters()]))
    assert torch.allclose(grads[0][0], grads[1][0], rtol=1e-5, atol=1e-7)
    assert all((a - b).abs().max() <= 1e-5 * a.abs().max() for a, b in zip(grads[0][1], grads[1][1]))  # rounding
    assert any(g.abs().sum() > 0 for g in grads[1][1])


def test_sampled_encoder_gradient(folder):
    """encoder_grad_nodes m: tokens exact; the encoder's weight gradient from m random rows scaled to all rows equals
    the exact one when m covers every row, and on average over draws when it does not (unbiased)."""
    import model.stage2 as stage2
    out = (folder / "out").as_posix()
    stage1(folder, out)
    ucae = processor_training.load_frozen(f"{out}/stage1.pth", "cpu").requires_grad_(True)
    sets = {"plate": data.open_dataset("plate", str(folder), "train")}
    pack = processor_training.StepSampler(sets, None, max_nodes=64).sample(np.random.default_rng(0)).pack_a
    n = pack.n_rows
    weight = torch.randn(64, ucae.settings["d"], generator=torch.Generator().manual_seed(1))   # loss = <weight, tokens>
    params = list(ucae.encoder.parameters())

    def grads(m):
        ucae.zero_grad(set_to_none=True)
        tokens = stage2.encode_tokens(ucae, pack, 64, grad=True, grad_nodes=m)
        (tokens * weight).sum().backward()
        return tokens.detach(), [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in params]

    exact_tokens, exact = grads(0)
    tokens, full = grads(n)                                   # every row drawn, scale 1
    assert torch.allclose(tokens, exact_tokens, atol=1e-6)
    assert all((a - b).abs().max() <= 1e-5 * a.abs().max() + 1e-9 for a, b in zip(exact, full))
    torch.manual_seed(0)
    draws = 300
    mean = [torch.zeros_like(p) for p in params]
    for _ in range(draws):
        for acc, g in zip(mean, grads(max(1, n // 4))[1]):
            acc += g / draws
    flat = lambda xs: torch.cat([x.flatten() for x in xs])
    err = (flat(mean) - flat(exact)).norm() / flat(exact).norm()
    one = (flat(grads(max(1, n // 4))[1]) - flat(exact)).norm() / flat(exact).norm()
    assert err < 0.15 and err < one / 5                       # averaging draws converges to the exact gradient


# ------------------------------------------------------------------------------- precision and optimizer speed-ups
AMP_CORES = {
    "ab_upt": dict(layers=1, heads=4, mlp_ratio=2, nodes=48, infer_nodes=0, supernodes=16, neighbors=4),
    "transolver": dict(layers=1, heads=4, mlp_ratio=2, slices=8),
    "himgn": dict(mp_per_level=[1, 1, 1], clusters=[0.2], checkpointing=False),
}


@pytest.mark.parametrize("name", PROCESSORS)
def test_stage2_loss_under_bf16_autocast(folder, name):
    """use_amp: frozen encoder, core and frozen decoder under bf16 autocast give a finite 32-bit loss, a gradient
    for every processor weight and 32-bit predicted tokens, close to the 32-bit run."""
    import model.stage2 as stage2
    pytest.importorskip(CORES[name][0])
    out = (folder / "out").as_posix()
    stage1(folder, out)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ucae = processor_training.load_frozen(f"{out}/stage1.pth", dev)
    torch.manual_seed(0)
    processor = Processor(name, 16, 48, AMP_CORES[name]).to(dev).train()
    sets = {"plate": data.open_dataset("plate", str(folder), "train")}
    sampler = processor_training.StepSampler(sets, processor.preparer(), max_nodes=0 if processor.needs_mesh else 64)
    sample = sampler.sample(np.random.default_rng(0)).to(dev)
    losses = {}
    for amp in (False, True):
        processor.zero_grad(set_to_none=True)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
            torch.manual_seed(1)                                    # the same anchors / supernodes in both runs
            tokens = stage2.predict_tokens(ucae, processor, sample)
            torch.manual_seed(1)
            loss, parts = stage2_loss(ucae, processor, sample, 1.0, 10.0, 1.0)
        loss.backward()
        assert tokens.dtype == torch.float32 and loss.dtype == torch.float32 and torch.isfinite(loss)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in processor.parameters())
        losses[amp] = float(loss.detach())
    assert abs(losses[True] - losses[False]) <= 0.05 * abs(losses[False]) + 1e-3, losses


def test_himgn_scatter_sum_half_in_fp32():
    """The himgn message sums: 32-bit input is the plain index_add; bf16 is summed in fp32 and given back in bf16."""
    from model.processors.himgn import scatter_sum
    torch.manual_seed(0)
    src, index = torch.randn(500, 8), torch.randint(0, 3, (500,))
    assert torch.equal(scatter_sum(src, index, 3), torch.zeros(3, 8).index_add_(0, index, src))
    half = scatter_sum(src.bfloat16(), index, 3)
    exact = torch.zeros(3, 8, dtype=torch.float64).index_add_(0, index, src.bfloat16().double())
    assert half.dtype == torch.bfloat16 and torch.equal(half, exact.float().bfloat16())


def test_lion_multi_tensor_is_the_per_weight_update():
    """Lion.step (multi-tensor) gives the weights and momenta of the per-weight loop bit for bit; a weight without a
    gradient is left alone."""
    from training_profiles.lion import Lion
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        torch.manual_seed(0)
        a = [torch.randn(5, 3, device=dev, requires_grad=True), torch.randn(7, device=dev, requires_grad=True),
             torch.randn(2, device=dev, requires_grad=True)]
        b = [p.detach().clone().requires_grad_(True) for p in a]
        oa, ob = Lion(a, lr=1e-2, weight_decay=0.1), Lion(b, lr=1e-2, weight_decay=0.1)
        for _ in range(5):
            for p, q in zip(a[:2], b[:2]):
                g = torch.randn_like(p)
                p.grad, q.grad = g.clone(), g.clone()
            oa.step()
            ob.step_reference()
        assert all(torch.equal(p, q) for p, q in zip(a, b)), dev
        assert all(torch.equal(oa.state[p]['exp_avg'], ob.state[q]['exp_avg']) for p, q in zip(a[:2], b[:2]))
        assert not oa.state[a[2]]


def test_weight_average_multi_tensor_is_the_per_weight_lerp():
    import copy
    torch.manual_seed(0)
    p = Processor("transolver", 16, 32, dict(layers=1, heads=2, mlp_ratio=1, slices=4))
    avg = processor_training.WeightAverage(p, 0.9)
    ref = copy.deepcopy(avg.model)
    for t in range(1, 6):
        with torch.no_grad():
            for w in p.parameters():
                w.add_(torch.randn_like(w))
        avg.update(p)
        g = min(0.9, (1 + t) / (10 + t))
        with torch.no_grad():
            for r, w in zip(ref.parameters(), p.parameters()):
                r.lerp_(w, 1 - g)
    assert all(torch.equal(x, y) for x, y in zip(avg.model.parameters(), ref.parameters()))


def test_adamw_is_fused_on_cuda_only():
    p = Processor("transolver", 16, 32, dict(layers=1, heads=2, mlp_ratio=1, slices=4))
    cfg = dict(optimizer="adamw", learningr="0.001", weight_decay=0.0)
    assert not processor_training.build_optimizer(cfg, p.parameters()).defaults["fused"]
    groups = [{'params': list(p.in_a.parameters())}, {'params': list(p.out.parameters()), 'lr': 1e-5}]
    assert not processor_training.build_optimizer(cfg, groups).defaults["fused"]
    if torch.cuda.is_available():
        p.cuda()
        opt = processor_training.build_optimizer(cfg, p.parameters())
        assert opt.defaults["fused"]
        for w in p.parameters():
            w.grad = torch.ones_like(w)
        opt.step()
        state = opt.state_dict()                                    # what a resume state carries
        plain = torch.optim.AdamW(p.parameters(), lr=1e-3, weight_decay=0.0)
        plain.load_state_dict(state)
        assert set(state["state"][0]) == {"step", "exp_avg", "exp_avg_sq"}


def test_compiled_encoder_only_without_gradient(folder):
    """compile_encoder: _encode uses the compiled forward pass when no gradient is recorded, the eager one otherwise
    (here a stand-in for torch.compile)."""
    import model.stage2 as stage2
    out = (folder / "out").as_posix()
    stage1(folder, out)
    ucae = processor_training.load_frozen(f"{out}/stage1.pth", "cpu")
    sets = {"plate": data.open_dataset("plate", str(folder), "train")}
    pack = processor_training.StepSampler(sets).sample(np.random.default_rng(0)).pack_a
    calls = []
    ucae.compiled_encode = lambda p: calls.append(p) or ucae.encode(p)
    with torch.no_grad():
        frozen = stage2._encode(ucae, pack)
    assert len(calls) == 1
    eager = stage2._encode(ucae, pack)
    assert len(calls) == 1 and torch.equal(frozen, eager.detach())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="bf16 autocast in training needs CUDA")
@pytest.mark.parametrize("name", PROCESSORS)
def test_train_processor_with_amp_on_cuda(folder, name, capsys):
    pytest.importorskip(CORES[name][0])
    out = (folder / "out").as_posix()
    stage1(folder, out)
    train = folder / "config_train_processor_ucae.txt"
    train.write_text(
        f"model ucae\nmode train_processor\ngpu_ids 0\ndataset_dir {folder.as_posix()}\ndatasets plate, steps\n"
        f"cache_dir {out}/cache\nencoder_modelpath {out}/stage1.pth\nmodelpath {out}/processor.pth\n"
        f"log_file_dir {out}/processor.log\nprocessor {name}\nprocessor_width 48\nprocessor_layers 2\n"
        "processor_heads 4\ntraining_epochs 2\nwarmup_epochs 1\nbatch_size 2\nval_interval 1\nval_batches 1\n"
        "physical_weight 1.0\nphysical_start_epoch 1\nuse_amp True\n" + CORE_KEYS[name], encoding="utf-8")
    processor_training.processor_worker(with_defaults(load_config(str(train))), str(train))
    assert "(bf16 autocast: True)" in capsys.readouterr().out
    log = (folder / "out" / "processor.log").read_text()
    epochs = re.findall(r"^Elapsed: [\d.]+s Epoch (\d+) TrainOpt (\S+) Valid (\S+) LR", log, re.M)
    assert len(epochs) == 2 and all(np.isfinite(float(e[1])) and np.isfinite(float(e[2])) for e in epochs)


def test_same_rows_are_encoded_once(folder):
    """Table A at n = 0 of a static analysis (the unloaded state, every value 0): every node gives the encoder the same
    input, so encode_tokens runs one row and copies its token; the result equals encoding every row."""
    import model.stage2 as stage2
    out = (folder / "out").as_posix()
    stage1(folder, out)
    ucae = processor_training.load_frozen(f"{out}/stage1.pth", "cpu")
    a = data.open_dataset("plate", str(folder), "train")[0]
    sample = processor_training.StepSampler({"plate": [a]}, None).build(a, 0)
    assert stage2.same_rows(sample.pack_a) and not stage2.same_rows(sample.pack_b)
    calls = []
    real = stage2._encode
    def counting(model, pack):
        calls.append(pack.n_rows)
        return real(model, pack)
    for pack in (sample.pack_a, sample.pack_b):
        with torch.no_grad():
            full = torch.zeros(sample.n_nodes, ucae.settings["d"])
            full[pack.row_node] = ucae.encode(pack)
        stage2._encode, calls[:] = counting, []
        try:
            tokens = stage2.encode_tokens(ucae, pack, sample.n_nodes)
        finally:
            stage2._encode = real
        assert calls == ([1] if pack is sample.pack_a else [pack.n_rows])
        assert torch.allclose(tokens, full, rtol=1e-5, atol=1e-6)
