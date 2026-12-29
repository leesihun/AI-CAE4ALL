"""Level cache of the HI-MGN core (himgn_hierarchy.levels / build(found=...) / LevelCache, MeshPreparer with cache_dir):
the cached levels give the same arrays as building from scratch, a rotated frame keeps the levels and turns only the
edge inputs, a broken cache file is computed again. Small synthetic meshes, CPU, tmp folders only."""
import os

import numpy as np
import pytest

from model.processors import Processor
from model.processors.himgn_hierarchy import LevelCache, build, levels
from test_processor_himgn import SMALL, grid_mesh, parts_mesh

INDEX_KEYS = ('edge_index_', 'cluster_', 'seed_', 'unpool_index_')


def same(a, b):
    assert sorted(a) == sorted(b)
    for k in a:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        assert x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y), k


def rotation(seed=3):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return (q * np.sign(np.diag(r))).astype(np.float32)


@pytest.mark.parametrize('mesh, clusters', [(grid_mesh(3, 4, 5), [0.2, 4]), (grid_mesh(2, 2, 4), [0.1, 100]),
                                            (parts_mesh(), [2, 2]), (grid_mesh(3, 3, 3), [1000, 1000, 1000])])
def test_build_with_found_levels_is_identical(mesh, clusters):
    pos, edges = mesh
    same(build(pos, edges, clusters, levels(pos, edges, clusters)), build(pos, edges, clusters))


def preparer(tmp_path):
    p = Processor('himgn', 8, 16, dict(SMALL, checkpointing=False))
    return p, p.preparer(str(tmp_path))


def test_cache_writes_then_loads_the_same(tmp_path):
    pos, edges = grid_mesh(3, 4, 5)
    p, prep = preparer(tmp_path)
    key = ('plate', 'g7', len(pos))
    first = prep(pos, edges, key=key, level_pos=pos)
    files = [os.path.join(r, f) for r, _, fs in os.walk(tmp_path) for f in fs]
    assert len(files) == 1 and files[0].endswith(os.path.join('himgn_levels', 'plate_0.2-4', 'g7.npz'))
    calls = []
    again = prep(pos, edges, key=key, level_pos=lambda: calls.append(1) or pos)     # a hit: level_pos not called
    assert not calls
    plain = p.prepare(pos, edges)                                                     # no cache: as before
    for mesh in (first, again):
        assert sorted(mesh) == sorted(plain)
        for k in mesh:
            assert np.array_equal(mesh[k].numpy(), plain[k].numpy()), k
    assert not [f for _, _, fs in os.walk(tmp_path) for f in fs if f.endswith('.tmp.npz')]


def test_rotated_frame_keeps_levels_and_turns_edge_inputs(tmp_path):
    pos, edges = grid_mesh(3, 4, 5)
    turned = (pos @ rotation().T + np.float32(0.3)).astype(np.float32)
    _, prep = preparer(tmp_path)
    key = ('plate', 'g1', len(pos))
    mesh = prep(turned, edges, key=key, level_pos=lambda: pos)                   # miss: levels from the original frame
    original = build(pos, edges, SMALL['clusters'])
    for k in original:
        if k.startswith(INDEX_KEYS):
            assert np.array_equal(mesh[k].numpy(), original[k]), k
    expected = build(turned, edges, SMALL['clusters'], levels(pos, edges, SMALL['clusters']))
    for k in expected:
        assert np.array_equal(mesh[k].numpy(), expected[k]), k
    lengths = mesh['edge_attr_0'].numpy()[:, 3]                                  # lengths do not depend on the frame
    assert np.allclose(lengths, original['edge_attr_0'][:, 3], atol=1e-5)


def test_broken_or_mismatched_file_is_computed_again(tmp_path):
    pos, edges = grid_mesh(3, 4, 5)
    cache = LevelCache(str(tmp_path), SMALL['clusters'])
    key = ('plate', 'g2', len(pos))
    path = cache.path(key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(b'not an npz file')
    found = cache.get(key, edges, pos)
    reference = levels(pos, edges, SMALL['clusters'])
    assert len(found) == len(reference)
    for (c, s), (rc, rs) in zip(found, reference):
        assert np.array_equal(c, rc) and np.array_equal(s, rs)
    assert cache.load(key, len(pos)) is not None                                 # rewritten, readable
    assert cache.load(key, len(pos) + 1) is None                                 # another node count: a miss
    other = ('plate', 'g2', len(pos) + 1)
    assert cache.path(other) == path and cache.load(other, len(pos) + 1) is None
