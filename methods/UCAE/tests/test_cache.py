"""New file format and data cache on small synthetic SI files: rows named by the name table, NaN = no value, time 0
stored. The cache path (own layout, stored statistics, node-block reads) must give exactly the tables of the
plain h5 path."""
import h5py
import numpy as np
import pytest

from general_modules import data
from general_modules.names import NAMES
from general_modules.preprocess import normalize
from training_profiles.single_training import Sampler

STATIC = ["x", "y", "z", "displacement_x", "displacement_y", "displacement_z", "stress_xx", "stress_yy", "stress_zz",
          "stress_xy", "stress_yz", "stress_zx", "von_mises_stress", "prescribed_displacement_x",
          "prescribed_displacement_y", "prescribed_displacement_z", "traction_x", "traction_y", "traction_z",
          "youngs_modulus", "poisson_ratio", "node_type"]


def write_static(path, n_analyses, nodes, seed, times=2):
    """Minimal static linear-elastic file: time 0 unloaded (results 0, traction 0), later times loaded."""
    rng = np.random.default_rng(seed)
    row = {n: r for r, n in enumerate(STATIC)}
    with h5py.File(path, "w") as f:
        f.attrs["unit_system"] = "SI"
        f.create_dataset("metadata/feature_names", data=np.array(STATIC, dtype="S"))
        for i in range(n_analyses):
            x = np.full((len(STATIC), times, nodes), np.nan, np.float32)
            xyz = rng.normal(0, 0.05, (3, nodes))
            fixed, loaded = rng.random(nodes) < 0.05, rng.random(nodes) < 0.08
            E, nu = rng.uniform(70e9, 210e9), rng.uniform(0.25, 0.35)
            for t in range(times):
                x[0:3, t] = xyz
                load = t / (times - 1)
                x[3:6, t] = load * rng.normal(0, 1e-4, (3, nodes))
                x[6:12, t] = load * rng.normal(0, 5e7, (6, nodes))
                x[12, t] = np.abs(x[6, t]) + 1.0 if t else 0.0
                x[13:16, t][:, fixed] = 0.0
                x[16:19, t][:, loaded] = load * np.array([[0.0], [0.0], [-1e5]])
                x[19, t], x[20, t] = E, nu
                x[row["node_type"], t] = fixed.astype(np.float32)
            f.create_dataset(f"data/{i}/nodal_data", data=x, compression="gzip", chunks=(1, 1, nodes))


@pytest.fixture
def folder(tmp_path):
    write_static(tmp_path / "static_big.h5", 3, 3000, 1)
    write_static(tmp_path / "static_big_infer.h5", 2, 3000, 2)
    write_static(tmp_path / "steps.h5", 3, 700, 3, times=4)
    write_static(tmp_path / "steps_infer.h5", 1, 700, 4, times=4)
    return tmp_path


def same(a, b):
    return all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("names", "v", "B", "vbar", "ell", "mu", "s", "y"))


def test_tables_follow_the_row_names(folder):
    a = data.open_dataset("static_big", str(folder), "train")[0]
    assert a.times == 2 and a.steps == 1
    ta, tb = a.stage1_pair(1)
    assert [NAMES[j] for j in ta.names] == STATIC[3:13]
    assert [NAMES[j] for j in tb.names] == STATIC[:3] + STATIC[13:21]                  # node_type is not a channel
    k = [NAMES[j] for j in tb.names].index("traction_z")
    assert tb.B[:, k].mean() < 0.15 and np.all(tb.y[tb.B[:, k], k] == np.float32(-1e5))  # only the loaded nodes
    t0a, t0b = a.stage1_pair(0)                                                         # unloaded state, step 0 -> 1
    assert np.all(t0a.y == 0) and np.array_equal(t0b.y, tb.y)


def test_unknown_rows_are_refused(tmp_path):
    with pytest.raises(ValueError, match="not in the name table"):
        data.Layout.from_feature_names(["x", "y", "z", "sigma"])
    with h5py.File(tmp_path / "bad.h5", "w") as f:
        f.attrs["unit_system"] = "mm-N-s"
        f.create_dataset("metadata/feature_names", data=np.array(["x", "y", "z"], dtype="S"))
        f.create_dataset("data/0/nodal_data", data=np.zeros((3, 2, 5), np.float32))
    with pytest.raises(ValueError, match="not 'SI'"):
        data.open_dataset("bad", str(tmp_path), "train")


@pytest.mark.parametrize("key,max_nodes", [("static_big", 256), ("steps", 100), ("steps", 0)])
def test_cache_gives_the_same_samples(folder, tmp_path, key, max_nodes):
    plain = data.open_dataset(key, str(folder), "train")
    fast = data.open_dataset(key, str(folder), "train", cache_dir=str(tmp_path / "cache"), use_cache=True)
    assert [a.group for a in plain] == [a.group for a in fast] and all(a.stats is not None for a in fast)
    for a, b in zip(plain, fast):
        for n in range(a.times):
            for ta, tb in zip(a.stage1_pair(n), b.stage1_pair(n)):
                assert np.array_equal(ta.y, tb.y) and np.array_equal(ta.B, tb.B)
    s_plain, s_fast = Sampler({key: plain}, max_nodes, 0.3), Sampler({key: fast}, max_nodes, 0.3)
    r1, r2 = np.random.default_rng(0), np.random.default_rng(0)
    for _ in range(12):
        (pa, pb), (fa, fb) = s_plain.sample(r1), s_fast.sample(r2)
        assert same(pa, fa) and same(pb, fb)


def test_subset_equals_full_then_select(folder, tmp_path):
    a = data.open_dataset("static_big", str(folder), "train", cache_dir=str(tmp_path / "cache"), use_cache=True)[0]
    assert np.array_equal(np.sort(a.node_order()), np.arange(a.n_nodes))
    for n in (0, 1):
        full_a, full_b = a.stage1_pair(n)
        for start in (0, 1234, a.n_nodes - 50):                                         # the last one wraps around
            nodes = a.block_nodes(start, 200)
            assert len(set(nodes)) == 200
            ta, tb, sa, sb = a.stage1_pair_nodes(n, start, 200)
            assert same(normalize(ta, stats=sa), normalize(full_a).select(nodes))
            assert same(normalize(tb, stats=sb), normalize(full_b).select(nodes))


def test_cache_is_reused_and_rebuilt(folder, tmp_path):
    cache = tmp_path / "cache"
    data.open_dataset("steps", str(folder), "train", cache_dir=str(cache), use_cache=True)
    files = sorted(p.name for p in cache.glob("data_*"))
    data.open_dataset("steps", str(folder), "train", cache_dir=str(cache), use_cache=True)
    assert sorted(p.name for p in cache.glob("data_*")) == files                       # reused
    data.open_dataset("steps", str(folder), "train", limit=2, cache_dir=str(cache), use_cache=True)
    assert len(list(cache.glob("data_*.json"))) == 2                                    # other analyses: new cache


def test_dataset_sampling_power():
    sets = {"a": [0] * 100, "b": [0] * 400, "c": []}
    assert np.allclose(Sampler(sets, power=0.0).p, [0.5, 0.5])
    assert np.allclose(Sampler(sets, power=1.0).p, [0.2, 0.8])
    assert np.allclose(Sampler(sets, power=0.5).p, [1 / 3, 2 / 3])
    assert Sampler(sets, power=0.5).keys == ["a", "b"]


def test_channel_selection(folder, tmp_path):
    keep = ["von_mises_stress", "traction_z", "youngs_modulus"]
    for kw in ({}, {"cache_dir": str(tmp_path / "cache"), "use_cache": True}):
        a = data.open_dataset("static_big", str(folder), "train", channels=keep, **kw)[0]
        ta, tb = a.stage1_pair(1)
        assert [NAMES[j] for j in ta.names] == ["von_mises_stress"]
        assert [NAMES[j] for j in tb.names] == ["x", "y", "z", "traction_z", "youngs_modulus"]   # coordinates kept
        full = data.open_dataset("static_big", str(folder), "train", **kw)[0].stage1_pair(1)[1]
        k = list(full.names).index(tb.names[3])
        assert np.array_equal(tb.y[:, 3], full.y[:, k])
    _, tb, _, (mu, s) = a.stage1_pair_nodes(1, 0, 400)                                   # statistics stay per channel
    assert len(mu) == tb.K == 5


def test_check_data_script(folder):
    from misc.check_data import check_file
    errors, warnings, info = check_file(str(folder / "static_big.h5"))
    assert errors == [] and warnings == [] and "static" in info[0]
    with h5py.File(folder / "static_big.h5", "a") as f:
        x = f["data/0/nodal_data"][()]
        x[16:19] = 1.0                                                                  # traction everywhere
        del f["data/0/nodal_data"]
        f.create_dataset("data/0/nodal_data", data=x)
    errors, warnings, _ = check_file(str(folder / "static_big.h5"))
    assert errors == [] and any("loaded surface only" in w for w in warnings)


def test_a_model_with_fewer_names_leaves_the_newer_channels_out():
    """A checkpoint trained before node_area / node_volume were appended (54 names) reads a file that has them:
    the two channels are left out, everything else is unchanged."""
    lay = data.Layout.from_feature_names(STATIC[:-1] + ["node_area", "node_volume", "node_type"])
    old = lay.known(54)
    assert [n for n, _ in old.rows_b] == [n for n, _ in lay.rows_b if n not in ("node_area", "node_volume")]
    assert old.rows_a == lay.rows_a and lay.known(0) is lay and lay.known(len(NAMES)).rows_b == lay.rows_b


def test_compressed_cache_reads_the_same_values(folder, tmp_path):
    """cache_compress: the same tables as the plain cache bit for bit, block starts that straddle blocks and wrap
    around included; smaller on disk; delete_cache removes it all."""
    plain = data.open_dataset("static_big", str(folder), "train", cache_dir=str(tmp_path / "p"), use_cache=True)
    small = data.open_dataset("static_big", str(folder), "train", cache_dir=str(tmp_path / "z"), use_cache=True,
                              compress=True)
    assert all(b.store[0].endswith(".z") for b in small)
    for a, b in zip(plain, small):
        for n in range(a.times):
            for start, count in ((0, 512), (300, 512), (a.n_nodes - 100, 512), (7, 3000), (0, a.n_nodes)):
                assert np.array_equal(a._stored(n, start, count), b._stored(n, start, count), equal_nan=True)
            for x, y in zip(a.stage1_pair_nodes(n, 1000, 512), b.stage1_pair_nodes(n, 1000, 512)):
                if isinstance(x, tuple):
                    assert all(np.array_equal(u, v, equal_nan=True) for u, v in zip(x, y))
                else:
                    assert all(np.array_equal(getattr(x, k), getattr(y, k)) for k in ("names", "y", "B"))
    size = lambda d: sum(p.stat().st_size for p in (tmp_path / d).glob("data_*"))
    assert size("z") < 0.8 * size("p")
    data.ensure_moments(small)
    assert data.delete_cache(small) > 0 and not list((tmp_path / "z").glob("data_*"))
    # reopening after deletion writes it again
    again = data.open_dataset("static_big", str(folder), "train", cache_dir=str(tmp_path / "z"), use_cache=True,
                              compress=True)
    assert np.array_equal(again[0]._stored(1, 5, 50), plain[0]._stored(1, 5, 50), equal_nan=True)
