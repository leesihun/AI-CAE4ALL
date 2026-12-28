"""The model: anchor/query semantics, RoPE, chunked inference, geometry encoder, branches, Lion."""
import inspect
import os

import pytest
import torch
from torch_geometric.data import Data

from model.ab_upt import ABUPT
from model.anchor_attention import AnchorBlock, CrossBlock, rope_table, rope_turn
from model.checkpointing import run_checkpointed
from model.geometry import GeometryEncoder, nearest_within
from model.positional import rope_frequencies, sincos_embed, transformer_frequencies
from training_profiles.lion import Lion

N = 90
UCAE_CORE = os.path.join(os.path.dirname(__file__), '..', '..', 'UCAE', 'model', 'processors', 'ab_upt.py')


def make(**overrides):
    torch.manual_seed(0)
    cfg = dict(input_var=3, output_var=3, cond_var=2, positional_features=0, use_node_types=True, num_node_types=2,
               latent_dim=24, num_layers=3, num_heads=2, mlp_ratio=2, anchor_nodes=20, query_nodes=10,
               anchor_infer_nodes=25, infer_chunk_size=6, small_output_init=False)
    cfg.update(overrides)
    return ABUPT(cfg)


def graph(n=N, seed=1):
    g = torch.Generator().manual_seed(seed)
    part = (torch.arange(n) % 4 == 0).long()
    return Data(x=torch.randn(n, 7, generator=g), pos_normalized=torch.randn(n, 3, generator=g),
                y=torch.randn(n, 3, generator=g), part_ids=part)


VARIANTS = {
    'anchor only': {},
    'geometry': dict(geometry_supernodes=12, geometry_neighbors=5),
    'geometry radius': dict(geometry_supernodes=12, geometry_neighbors=8, geometry_radius=800.0),
    'two branches': dict(surface_node_types=1, geometry_supernodes=10, geometry_neighbors=4, num_layers=5,
                         cross_branch_blocks=1, branch_specific_blocks=2, anchor_nodes=[8, 20],
                         anchor_infer_nodes=[9, 25]),
}


@pytest.mark.parametrize('name', VARIANTS)
def test_a_query_never_changes_another_query(name):
    """Inference: perturb the input features of one query node; every other node's prediction is unchanged."""
    model = make(**VARIANTS[name]).eval()
    g = graph()
    with torch.no_grad():
        base, _ = model(g)
        anchors = set()
        for b, members in enumerate(model._branch_members(g.part_ids, N, 'cpu')):
            ia, iq = model._split(members, b, subset=False, all_nodes=False)
            anchors.update(ia.tolist())
        query = next(i for i in range(N) if i not in anchors)
        g2 = g.clone()
        g2.x[query] += 3.0
        moved, _ = model(g2)
    others = torch.ones(N, dtype=torch.bool)
    others[query] = False
    torch.testing.assert_close(moved[others], base[others], rtol=0, atol=0)
    assert not torch.allclose(moved[query], base[query])


@pytest.mark.parametrize('name', VARIANTS)
def test_training_on_a_subset_is_exact(name):
    """Training forward: the same anchors with 3 or with 10 queries give the same outputs for the shared queries
    (and anchors), so the loss on a subset is the loss of the full model on those nodes."""
    model = make(**VARIANTS[name]).train()
    g = graph()
    outs = []
    for q in (3, 10):
        model.query_nodes = [q] * model.branches
        torch.manual_seed(7)
        outs.append(model(g, add_noise=False))
    (small, ys), (large, yl) = outs
    keep = []
    offset_s = offset_l = 0
    for b, members in enumerate(model._branch_members(g.part_ids, N, 'cpu')):
        m = min(model.anchor_nodes[b], members.numel())
        n_s, n_l = m + min(3, members.numel() - m), m + min(10, members.numel() - m)
        keep.append((offset_s, offset_l, n_s))
        offset_s, offset_l = offset_s + n_s, offset_l + n_l
    for s0, l0, k in keep:
        torch.testing.assert_close(small[s0:s0 + k], large[l0:l0 + k], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(ys[s0:s0 + k], yl[l0:l0 + k])


@pytest.mark.parametrize('name', VARIANTS)
def test_chunked_queries_agree_with_one_chunk(name):
    model = make(**VARIANTS[name]).eval()
    g = graph()
    with torch.no_grad():
        model.query_chunk = 1 << 20
        whole, _ = model(g)
        model.query_chunk = 4
        chunked, _ = model(g)
        again, _ = model(g)
    assert whole.shape == (N, 3)
    torch.testing.assert_close(chunked, whole, rtol=1e-5, atol=1e-6)
    assert torch.equal(chunked, again)                       # inference draws are fixed: reruns agree


def test_every_node_an_anchor_at_inference_is_full_attention():
    """anchor_infer_nodes 0: no queries at all; the prediction does not depend on the query chunk."""
    model = make(anchor_infer_nodes=0).eval()
    with torch.no_grad():
        a, _ = model(graph())
        model.query_chunk = 3
        b, _ = model(graph())
    assert torch.equal(a, b)


def test_all_nodes_training_forward_covers_the_mesh_in_order():
    model = make(geometry_supernodes=12, geometry_neighbors=5).train()
    g = graph()
    pred, target = model(g, add_noise=False, all_nodes=True)
    assert pred.shape == (N, 3) and torch.equal(target, g.y)
    pred.square().mean().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_rope_depends_only_on_relative_position():
    torch.manual_seed(0)
    freqs = rope_frequencies(18)
    q, k = torch.randn(5, 2, 18), torch.randn(7, 2, 18)
    pq, pk = torch.randn(5, 3) * 30, torch.randn(7, 3) * 30
    shift = torch.tensor([[12.3, -4.5, 67.8]])

    def scores(a, b):
        qt, kt = rope_turn(q, rope_table(a, freqs)), rope_turn(k, rope_table(b, freqs))
        return torch.einsum('ihd,jhd->hij', qt, kt)
    torch.testing.assert_close(scores(pq, pk), scores(pq + shift, pk + shift), rtol=1e-4, atol=1e-3)
    assert not torch.allclose(scores(pq, pk), scores(pq, pk + shift), atol=1e-2)
    # the anchor block (attention + MLP) only sees positions through RoPE: translation does not change it
    block = AnchorBlock(36, 2, 2)                            # heads of 18 channels, as the frequencies
    x = torch.randn(6, 36)
    p = torch.randn(6, 3) * 100
    out, _ = block.anchors(x, rope_table(p, freqs))
    out_shifted, _ = block.anchors(x, rope_table(p + shift, freqs))
    torch.testing.assert_close(out, out_shifted, rtol=1e-4, atol=1e-4)


def test_anchor_attention_is_the_ucae_code():
    """The UCAE stage-2 `ab_upt` processor holds this method's attention blocks, positional functions and geometry
    encoder unchanged (one file there), so the two implement the same AB-UPT body."""
    if not os.path.exists(UCAE_CORE):
        pytest.skip('methods/UCAE is not in this checkout')
    source = open(UCAE_CORE, encoding='utf-8').read()
    for obj in (rope_table, rope_turn, AnchorBlock, CrossBlock, transformer_frequencies, rope_frequencies,
                sincos_embed, nearest_within, GeometryEncoder, run_checkpointed):
        assert inspect.getsource(obj) in source, obj.__name__


def test_sincos_and_rope_frequencies_follow_the_transformer_formula():
    v = torch.tensor([[2.0, -1.0]])
    emb = sincos_embed(v, 9)                                 # 2 values x 2 frequencies x (sin, cos) + 1 pad
    w = torch.tensor([1.0, 10000.0 ** -0.5])
    # per value: the sines of all frequencies, then the cosines (the reference implementation's layout)
    expected = torch.cat([torch.cat([(x * w).sin(), (x * w).cos()]) for x in v[0]])
    torch.testing.assert_close(emb[0, :8], expected)
    assert emb[0, 8] == 0
    torch.testing.assert_close(rope_frequencies(64), 10000.0 ** (-torch.arange(10) / 10.0))
    # frequencies are computed on the CPU and moved, so they are bit-identical on every device
    assert torch.equal(rope_frequencies(64), 1.0 / 10000.0 ** (torch.arange(0, 20, 2, dtype=torch.float32) / 20))


def test_neighbour_search_matches_brute_force():
    torch.manual_seed(0)
    pts = torch.rand(50, 3)
    centres = pts[:7]
    d = ((centres[:, None] - pts[None]) ** 2).sum(-1).sqrt()
    index, valid = nearest_within(centres, pts, 6, 0.0)
    assert torch.equal(index.sort(1).values, d.argsort(1)[:, :6].sort(1).values)
    assert valid.all() and torch.equal(index[:, 0], torch.arange(7))
    picked = {}
    for selection in ('nearest', 'index'):
        idx, val = nearest_within(centres, pts, 6, 0.4, selection)
        for c in range(7):
            within = (d[c] < 0.4).nonzero().flatten()
            want = within[d[c, within].argsort()[:6]] if selection == 'nearest' else within[:6]
            got = sorted(idx[c][val[c]].tolist())
            assert got == sorted(want.tolist()), (selection, c)
            picked[selection, c] = got
    assert any(picked['nearest', c] != picked['index', c] for c in range(7))    # the cap binds somewhere


def test_neighbour_radius_is_strict_and_coordinates_of_order_1000_are_exact():
    pts = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.25, 0.0, 0.0]])
    for selection in ('nearest', 'index'):
        idx, val = nearest_within(pts[:1], pts, 3, 0.5, selection)
        assert sorted(idx[0][val[0]].tolist()) == [0, 2]                        # distance == radius is outside
    # small distances far from the origin: no |x|^2 + |y|^2 - 2xy cancellation
    torch.manual_seed(0)
    base = torch.tensor([[812.0, 377.0, 905.0]])
    cloud = base + torch.rand(200, 3) * 0.6
    idx, val = nearest_within(cloud[:5], cloud, 200, 0.25, 'nearest')
    dd = ((cloud[:5, None].double() - cloud[None].double()) ** 2).sum(-1).sqrt()
    for c in range(5):
        assert sorted(idx[c][val[c]].tolist()) == (dd[c] < 0.25).nonzero().flatten().tolist()


def test_supernode_pooling_by_hand():
    """message = MLP(sincos[s - p, |s - p|]) averaged over the neighbourhood, then [pooled | sincos(s)] -> d."""
    torch.manual_seed(0)
    enc = GeometryEncoder(24, 2, 2, supernodes=5, radius=0.35, neighbors=4, blocks=1, selection='index').eval()
    pts = torch.rand(40, 3)
    sup = torch.tensor([3, 10, 17, 22, 39])
    with torch.no_grad():
        tokens, centres = enc.pool(pts, sup)
        expected = []
        for s in sup:
            nb = (((pts[s] - pts) ** 2).sum(-1) < 0.35 ** 2).nonzero().flatten()[:4]
            rel = pts[s] - pts[nb]
            msg = enc.message(sincos_embed(torch.cat([rel, rel.norm(dim=1, keepdim=True)], 1), 24)).mean(0)
            expected.append(enc.project(torch.cat([msg, sincos_embed(pts[s][None], 24)[0]])))
    assert torch.equal(centres, pts[sup])
    torch.testing.assert_close(tokens, torch.stack(expected), rtol=1e-5, atol=1e-6)


def test_layer_norms_use_eps_1e6():
    model = make(**VARIANTS['two branches'], decoder_norm=True)
    norms = [m for m in model.modules() if isinstance(m, torch.nn.LayerNorm)]
    assert norms and all(m.eps == 1e-6 for m in norms)


def test_fixed_supernodes_override_the_draw():
    model = make(geometry_supernodes=12, geometry_neighbors=5).eval()
    g = graph()
    g.supernode_index = torch.arange(12)
    with torch.no_grad():
        a, _ = model(g)
        g.supernode_index = torch.arange(12, 24)
        b, _ = model(g)
    assert not torch.allclose(a, b)


def test_module_layout_for_weight_mapping():
    model = make(**VARIANTS['two branches'])
    names = {n for n, _ in model.named_parameters()}
    for prefix in ('geometry.message.0.weight', 'geometry.project.weight', 'geometry.blocks.0.q.weight',
                   'encoders.0.0.weight', 'encoders.1.0.weight', 'geometry_block.norm_kv.weight',
                   'blocks.0.kv.weight', 'blocks.1.norm_q.weight', 'blocks.3.0.q.weight', 'blocks.4.1.mlp.2.weight',
                   'decoders.0.1.weight', 'decoders.1.1.weight'):
        assert prefix in names, prefix
    assert model.kinds == ['self', 'cross', 'self', 'self', 'self'] and model.unshared == [False] * 3 + [True] * 2
    assert make().decoders[0][0].__class__.__name__ == 'Identity'          # the paper's linear decoder by default
    assert make(decoder_norm=True).decoders[0][0].__class__.__name__ == 'LayerNorm'


def test_lion_step_follows_the_update_rule():
    p = torch.nn.Parameter(torch.tensor([1.0, -2.0, 0.5]))
    opt = Lion([p], lr=0.1, betas=(0.9, 0.99), weight_decay=0.5)
    p.grad = torch.tensor([0.3, -0.1, 0.0])
    opt.step()
    torch.testing.assert_close(p.data, torch.tensor([1.0, -2.0, 0.5]) * (1 - 0.05) - 0.1 * torch.tensor([1.0, -1.0, 0.0]))
    p.grad = torch.tensor([-1.0, -1.0, -1.0])
    m = 0.01 * torch.tensor([0.3, -0.1, 0.0])
    before = p.data.clone()
    opt.step()
    c = 0.9 * m + 0.1 * torch.tensor([-1.0, -1.0, -1.0])
    torch.testing.assert_close(p.data, before * 0.95 - 0.1 * c.sign())
