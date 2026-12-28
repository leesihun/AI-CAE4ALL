"""Transolver core of the stage-2 processor, without data files and without GPU: sizes, the formulas by hand,
gradients, node order, small cases, the wrapper Processor, training on a subset and inference on all nodes."""
import numpy as np
import pytest
import torch

from model.processors import Processor
from model.processors.transolver import EPS, T_MAX, T_MIN, T_START, TransolverCore

torch.set_num_threads(2)

SMALL = dict(layers=2, heads=4, mlp_ratio=2, slices=8)
BLOCK_NAMES = {'ln_1.weight', 'ln_1.bias', 'ln_2.weight', 'ln_2.bias', 'attn.temperature',       # of the original
               'attn.in_project_x.weight', 'attn.in_project_x.bias', 'attn.in_project_fx.weight',
               'attn.in_project_fx.bias', 'attn.in_project_slice.weight', 'attn.in_project_slice.bias',
               'attn.to_q.weight', 'attn.to_k.weight', 'attn.to_v.weight', 'attn.to_out.weight', 'attn.to_out.bias',
               'ffn.linear_pre.weight', 'ffn.linear_pre.bias', 'ffn.linear_post.weight', 'ffn.linear_post.bias'}


def core(width=32, **settings):
    torch.manual_seed(0)
    return TransolverCore(width, **dict(SMALL, **settings))


def shaken(m, scale=0.3, seed=7):
    """Biases are 0 and weights small at the start: move every parameter, so that each term of the formulas counts
    (some temperatures leave [0.1, 5] and are held at the bound)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(scale * torch.randn(p.shape, generator=g).to(p.dtype))
    return m


def nodes(n, width=32, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, width, generator=g), torch.randn(n, 3, generator=g)


def rel(a, b):
    return float((a - b).norm() / b.norm())


# ------------------------------------------------------------------------------------------- sizes, start, formulas
def test_output_size_and_parameter_names():
    m = core()
    for n in (1, 5, 200):
        h, pos = nodes(n)
        out = m(h, pos)
        assert out.shape == (n, 32) and out.dtype == torch.float32 and torch.isfinite(out).all()
    assert TransolverCore.needs_mesh is False and TransolverCore.prepare(None, None, SMALL) is None
    assert len(m.blocks) == 2
    for block in m.blocks:                                  # a state_dict of the original's blocks loads as it is
        assert set(block.state_dict()) == BLOCK_NAMES


def test_start_of_the_original():
    m = core()
    for block in m.blocks:
        s = block.attn.in_project_slice.weight
        assert torch.allclose(s @ s.T, torch.eye(8), atol=1e-5)                          # orthogonal slice map
        assert torch.all(block.attn.temperature == T_START) and block.attn.temperature.shape == (1, 4, 1, 1)
        assert abs(float(block.ffn.linear_pre.weight.detach().std()) - 0.02) < 0.002    # 2048 numbers, std 0.02
    assert all(float(p.detach().abs().max()) == 0 for k, p in m.named_parameters() if k.endswith('bias'))


def attention_by_hand(attn, x):
    """The formulas of the module text with a loop over the heads, in the order of Transolver v1 (every node goes
    through in_project_fx first, then the sum over the nodes)."""
    H, D = attn.heads, x.shape[1] // attn.heads
    out = []
    for h in range(H):
        rows = slice(h * D, (h + 1) * D)
        xs = x @ attn.in_project_x.weight[rows].T + attn.in_project_x.bias[rows]                  # (N, D)
        fs = x @ attn.in_project_fx.weight[rows].T + attn.in_project_fx.bias[rows]
        w = torch.softmax(attn.in_project_slice(xs) / attn.temperature[0, h, 0, 0].clamp(T_MIN, T_MAX), -1)
        z = w.T @ fs / (w.sum(0)[:, None] + EPS)                                                  # (M, D)
        a = torch.softmax(attn.to_q(z) @ attn.to_k(z).T / D ** 0.5, -1)
        out.append(w @ (a @ attn.to_v(z)))                                                        # (N, D)
    return attn.to_out(torch.cat(out, 1))


@pytest.mark.parametrize("n, width, heads, slices", [(50, 32, 4, 8), (7, 30, 3, 5), (1, 16, 2, 4), (40, 16, 1, 1)])
def test_attention_formula_by_hand(n, width, heads, slices):
    m = shaken(core(width, heads=heads, slices=slices).double())
    x = nodes(n, width)[0].double()
    with torch.no_grad():
        m.blocks[0].attn.temperature[0, 0], m.blocks[1].attn.temperature[0, -1] = 0.01, 9.0      # outside [0.1, 5]
        for block in m.blocks:
            got, expect = block.attn(x), attention_by_hand(block.attn, x)
            assert got.shape == (n, width) and rel(got, expect) < 1e-12
            u = x + block.attn(block.ln_1(x))                                            # pre-LN: attention, then FFN
            assert rel(block(x), u + block.ffn(block.ln_2(u))) < 1e-12


def test_one_slice_gives_every_node_the_same_update():
    m = shaken(core(slices=1))
    with torch.no_grad():
        out = m.blocks[0].attn(nodes(30)[0])
    assert torch.allclose(out, out[:1].expand_as(out), atol=1e-6)


# ------------------------------------------------------------------------------------------- gradients, node order
def test_gradients_reach_every_parameter():
    m = core().train()
    h, pos = nodes(64)
    m(h, pos).pow(2).mean().backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max()) > 0, name


def test_node_order():
    """Permuting the nodes permutes the output: the nodes meet only in sums over all nodes."""
    m = shaken(core()).eval()
    h, pos = nodes(100)
    p = torch.from_numpy(np.random.default_rng(2).permutation(100))
    with torch.no_grad():
        a, b, moved = m(h, pos), m(h[p], pos[p]), m(h, pos + 1.0)
    assert torch.allclose(a[p], b, atol=1e-5) and rel(b, a[p]) < 1e-5
    assert torch.equal(moved, a)        # `pos` is not read: positions reach the blocks through token B alone


@pytest.mark.parametrize("n, width, settings", [
    (1, 32, {}),                                                    # one node: every slice token is that node
    (3, 32, {}),                                                    # fewer nodes than slices: nearly empty slices
    (20, 32, dict(slices=1)),                                       # one slice: every node reads the same token
    (20, 32, dict(heads=1, slices=64)),                             # more slices than the head is wide
    (20, 30, dict(layers=1, heads=3, mlp_ratio=1, slices=5)),
])
def test_small_cases(n, width, settings):
    m = shaken(core(width, **settings)).train()
    h, pos = nodes(n, width)
    out = m(h, pos)
    out.pow(2).mean().backward()
    assert out.shape == (n, width) and torch.isfinite(out).all()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())


def test_settings_are_checked():
    with pytest.raises(ValueError, match="processor_heads"):
        TransolverCore(30, heads=4)
    with pytest.raises(ValueError, match="transolver_slices"):
        TransolverCore(32, slices=0)


# ------------------------------------------------------------------------------------------- the wrapper
def tokens(n, d=16, seed=3):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, d, generator=g), torch.randn(n, d, generator=g), torch.randn(n, 3, generator=g)


def test_through_the_wrapper():
    torch.manual_seed(0)
    p = Processor('transolver', d=16, width=32, core_settings=SMALL).train()
    assert isinstance(p.core, TransolverCore) and p.needs_mesh is False
    assert p.prepare(np.zeros((40, 3), np.float32), np.zeros((2, 0), np.int64)) is None
    a, b, pos = tokens(40)
    out = p(a, b, pos)
    assert out.shape == (40, 16)
    out.pow(2).mean().backward()
    assert all(q.grad is not None and float(q.grad.abs().max()) > 0 for q in p.parameters())


def test_from_config_and_rebuild_from_settings():
    config = dict(processor='transolver', processor_width=32, processor_layers=3, processor_heads=2,
                  processor_mlp_ratio=1, transolver_slices=5, learningr='1e-4')
    torch.manual_seed(0)
    p = Processor.from_config(config, d=16).eval()
    assert p.core_settings == dict(layers=3, heads=2, mlp_ratio=1, slices=5)
    block = p.core.blocks[0]
    assert len(p.core.blocks) == 3 and (block.attn.heads, block.attn.slices) == (2, 5)
    assert block.ffn.linear_pre.out_features == 32 and block.attn.in_project_slice.weight.shape == (5, 16)
    del config['transolver_slices']                                 # the default of the original's configs
    assert Processor.from_config(config, d=16).core_settings['slices'] == 64
    q = Processor(**p.settings).eval()                              # what inference does with a checkpoint
    q.load_state_dict(p.state_dict())
    a, b, pos = tokens(25)
    with torch.no_grad():
        assert torch.equal(p(a, b, pos), q(a, b, pos))


def test_train_on_a_subset_then_all_nodes():
    """Training gets `train_nodes` random nodes in random order, inference all nodes in mesh order. A node's output
    depends on the other nodes of the call through the slice tokens (sums over the nodes of the call): a random
    subset gives it approximately, the better the larger the subset, and not exactly (unlike the AB-UPT core).
    The weights here are far from the start, where the core changes h several times over: the differences are large."""
    torch.manual_seed(0)
    p = Processor('transolver', d=16, width=32, core_settings=SMALL)
    shaken(p.core)
    a, b, pos = tokens(3000)
    target = torch.randn(3000, 16, generator=torch.Generator().manual_seed(4))
    opt = torch.optim.AdamW(p.parameters(), lr=1e-3)
    p.train()
    losses = []
    for step in range(3):
        sub = torch.randperm(3000, generator=torch.Generator().manual_seed(step))[:256]
        loss = (p(a[sub], b[sub], pos[sub]) - target[sub]).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert all(np.isfinite(losses))
    p.eval()
    with torch.no_grad():
        full = p(a, b, pos)
        order = torch.randperm(3000, generator=torch.Generator().manual_seed(9))
        few, half, every = (rel(p(a[s], b[s], pos[s]), full[s]) for s in (order[:150], order[:1500], order))
    assert full.shape == (3000, 16) and torch.isfinite(full).all()
    assert every < 1e-5 < half < few < 1.0


def test_slice_kernel_stays_32_bit_under_autocast():
    m = shaken(core()).eval()
    h, pos = nodes(200)
    seen = []
    hooks = [b.attn.register_forward_hook(lambda mod, args, out: seen.append(out.dtype)) for b in m.blocks]
    with torch.no_grad():
        ref = m(h, pos)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            out = m(h, pos)
    for hook in hooks:
        hook.remove()
    assert seen == [torch.float32] * 4 and out.dtype == torch.float32
    assert rel(out, ref) < 0.05                                     # only the FFN and the position MLP are in bf16
