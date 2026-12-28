"""Training batches for the encoder-decoder on the training data of Ariadne (arXiv 2612.19893).

Same data as Ariadne: the shards written by the official converters (ariadne/joint, format phaedra-joint-v1), i.e. the
same datasets, members, time steps, point subsamples and train / val / test splits, and the same training exclusions
(registry `train_exclude`). Same mixture: the five data types have equal weight, the datasets of a type have equal
weight (registry `sample_weight`: the two OLBC plates share one slot), and inside a dataset every valid
(item, field) pair is equally likely. Different by design: all valid fields of an item enter together as the channels
of one sample, whereas Ariadne encodes one field at a time.

One training sample = Q queries (node, channel) of one item: clusters of query nodes, the k nearest input nodes of each,
and only those nodes are read and encoded (the encoder never mixes nodes, so the tokens are those of the whole item).
A share q_off of the query nodes is hidden from its own query (and up to half of the neighbours, at random), so that
the decoder also learns to interpolate.

`root` is a folder with the converted sets, a pack (all sets in one file, joint_store.py), or several of them separated by
commas.

  python joint_data.py check <root> [names]       one batch per dataset, shapes and timing
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

import h5data
import joint_store

REG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "joint_registry.json")
TYPES = ("grid2d", "grid3d", "mesh2d", "surface3d", "volume3d")

# name vocabulary: the ids of h5data.VOCAB are kept, the names of the new fields are appended
VOCAB = h5data.VOCAB + ["rho", "v_x", "v_y", "v_z", "p", "wave_u", "wave_speed", "cp", "cf_x", "cf_y", "cf_z", "cf_tau",
                        "wss_x", "wss_y", "wss_z", "m_x", "m_y", "m_z", "E_tot", "T", "nut", "eps_p", "thickness"]
NID = {n: i for i, n in enumerate(VOCAB)}
_V = ["v_x", "v_y", "v_z"]
_W = ["wss_x", "wss_y", "wss_z"]
# channel names in the order of the registry's `fields` (then `static_fields`); None = a quantity without a name in the
# training data (held-out sets): <unk>
NAMES = {
    "riemann2d": ["rho", "v_x", "v_y", "p"], "ieu2d_gauss": ["v_x", "v_y"], "awa2d_layer": ["wave_u", "wave_speed"],
    "pdebench_cns2d": ["rho", "p", "v_x", "v_y"], "alc2d_sin": [None],
    "shear3d": _V, "gencfd_tg3d": _V, "gencfd_cloudshock3d": ["rho", "m_x", "m_y", "m_z", "E_tot"],
    "well_tgc64": ["rho", "p", "T"] + _V, "well_mhd64": ["rho", None, None, None] + _V,
    "gaot_naca2412": ["rho"], "awa2d_csin": ["wave_u"], "hea2d_lsin": ["T"],
    "olbc_sqh_linear": ["u_x", "u_y", "s_xx", "s_xy", "s_yy"], "olbc_sqh_rubber": ["u_x", "u_y", "s_xx", "s_xy", "s_yy"],
    "airfrans": ["v_x", "v_y", "p", "nut"],
    "nasa_crm": ["cp", "cf_x", "cf_y", "cf_z"], "drivaernet": ["p"] + _W, "superwing": ["cp", "cf_tau", "cf_z"],
    "emmi_wing_surf": ["p"] + _W, "hiliftaeroml_surf": ["p"] + _W, "drivaerml_surf": ["p"] + _W, "shift_pump": ["p"] + _W,
    "shift_crash": ["u_x", "u_y", "u_z", "von_mises", "eps_p", "thickness"],
    "emmi_wing_vol": ["p", "rho"] + _V, "hiliftaeroml_vol": ["rho", "p", "T"] + _V, "superwing_vol": ["rho", "p"] + _V,
    "drivaerml_vol": ["p"] + _V,
}
KK = 24                                        # candidate neighbours per query node (some are hidden for q_off)
PARTS = (4, 16, 64)                            # p_part: tokens on every m-th node only


def normalise(p):
    p = np.asarray(p, np.float64)
    if p.shape[1] == 2:
        p = np.concatenate([p, np.zeros((len(p), 1))], 1)
    lo, hi = p.min(0), p.max(0)
    L = float((hi - lo).max() / 2)
    return ((p - (lo + hi) / 2) / L).astype(np.float32), L


class Geo:
    """Point set of an item: normalised coordinates, log10 of the size, and the nearest nodes of a node."""
    def __init__(self, pts, table=False):
        self.x, L = normalise(pts)
        self.logL = float(np.log10(L))
        self.n = len(self.x)
        self.tree = cKDTree(np.asarray(pts, np.float64), balanced_tree=False, compact_nodes=False)
        self.pts = np.asarray(pts, np.float64)
        self.tab = None
        if table:                              # fixed geometry: all neighbours once
            d, i = self.tree.query(self.pts, k=min(KK, self.n), workers=8)
            self.tab = (i.astype(np.int32), d.astype(np.float32))        # the tree stays: some options look further than the table

    def nn(self, nodes, k):
        """-> idx, dist (len(nodes), k), ascending; the node itself comes first (distance 0)."""
        if self.tab is not None and min(k, self.n) <= self.tab[0].shape[1]:
            return self.tab[0][nodes, :k], self.tab[1][nodes, :k]
        d, i = self.tree.query(self.pts[nodes], k=min(k, self.n))
        return i, d

    def part(self, m, a):
        """Subset a (0..3) of four with every m-th node in k-d order, which follows the density of the mesh
        -> node ids, search tree of these nodes."""
        self.parts = getattr(self, "parts", {})
        if (m, a) not in self.parts:
            ids = np.asarray(self.tree.indices)[a * m // 4::m].copy()
            self.parts[m, a] = (ids, cKDTree(self.pts[ids], balanced_tree=False, compact_nodes=False))
        return self.parts[m, a]


_GRID = {}


def grid_geo(shape):
    """Cell centres of a grid in a unit square / cube (as Ariadne), shared by all datasets of the same shape."""
    shape = tuple(int(s) for s in shape)
    if shape not in _GRID:
        G = max(shape)
        ax = [(np.arange(s) + 0.5) / G for s in shape]
        _GRID[shape] = Geo(np.stack([a.ravel() for a in np.meshgrid(*ax, indexing="ij")], 1), table=True)
    return _GRID[shape]


class Source:
    """One split of one dataset."""
    def __init__(self, name, root, split, typ, exclude=(), geometry=True, center=False):
        self.name, self.split, self.typ, self.center = name, split, typ, center
        self.ds = ds = joint_store.Dataset(name, root)
        self.grid = ds.kind == "grid"
        self.F, self.S = len(ds.fields), len(ds.static_fields)
        names = NAMES[name]
        if len(names) != self.F + self.S:
            raise ValueError(f"{name}: {len(names)} channel names for {self.F} + {self.S} fields")
        self.names = np.array([-1 if n is None else NID[n] for n in names])            # -1 -> <unk>
        self.states = np.array([h5data.NEXT] * self.F + [h5data.NONE] * self.S)
        v, m, gid = [], [], []
        for h, n in ds.shards(split):
            v.append(np.asarray(h["valid"], bool).reshape(n, -1))
            m.append(np.asarray(h["member"], np.int64))
            if not self.grid:
                gid.append(np.asarray(h["geom"], np.int64))
        self.valid, self.member = np.concatenate(v), np.concatenate(m)
        w = self.valid.sum(1).astype(np.float64)
        w[np.isin(self.member, np.asarray(list(exclude), np.int64))] = 0
        self.n_excluded = int((w == 0).sum())
        self.cdf = np.cumsum(w)
        self.n = len(w)
        self.gid = None if self.grid else np.concatenate(gid)
        self.shared = set()
        self.geos = {}
        self.pool = []
        if self.grid:
            self.geo0 = grid_geo(ds.grid_shape) if geometry else None
        else:
            u, c = np.unique(self.gid, return_counts=True)
            if len(u) <= 4:                    # fixed meshes: neighbour tables, kept for the whole run
                self.shared = set(int(a) for a in u)
                if geometry:
                    for a in u:
                        i = int(np.flatnonzero(self.gid == a)[0])
                        self.geos[int(a)] = Geo(ds.points(split, i), table=True)
            npts = [np.diff(np.asarray(h["val_ptr"], np.int64)) for h, _ in ds.shards(split)]
            self.npts = np.concatenate(npts)
        # items stay in memory for `reuse` samples, `held` items at a time: the shards are on a hard disk, so an item is
        # read once as a whole instead of node by node. An item with its own mesh also needs its search tree.
        own = not self.grid and not self.shared
        npt = self.npts.mean() if not self.grid else np.prod(ds.grid_shape)
        small = npt * (self.F + self.S) <= 2 ** 18         # a plane of 128 x 128 or a small mesh: read once per sample
        self.held = 2 if own else 16
        self.reuse = int(np.clip(np.ceil(4 * npt / 48000), 8, 64)) if own else (1 if small else 4)
        # a static field (the wave speed) counts once per member, not once per item (Ariadne draws (item, field) pairs):
        # it is always an input channel, but the loss asks for it only in this share of the samples
        self.p_static = 0.0
        if self.S:
            n_st = sum(int(np.asarray(h["static_valid"], bool).sum()) for h, _ in ds.shards(split) if "static_valid" in h) / self.S
            f = n_st / max(self.valid.sum() / self.F, 1)
            self.p_static = min(1.0, f * (self.F + self.S) / (self.F + self.S * f))

    # ---------------------------------------------------------------- items
    def draw(self, rng):
        return int(min(np.searchsorted(self.cdf, rng.random() * self.cdf[-1], side="right"), self.n - 1))

    def geometry(self, i):
        if self.grid:
            return self.geo0
        g = int(self.gid[i])
        if g in self.geos:
            return self.geos[g]
        return Geo(self.ds.points(self.split, i))

    def draw_item(self, rng):
        """-> (Geo, reader(i)) of a random item among those in memory."""
        j = int(rng.integers(self.held))
        if j >= len(self.pool):
            j = len(self.pool)
            i = self.draw(rng)
            self.pool.append([self.geometry(i), self.reader(i), 0])
        geo, item, used = self.pool[j]
        self.pool[j][2] = used + 1
        if used + 1 >= self.reuse:
            del self.pool[j]
        return geo, item

    def reader(self, i):
        """-> (read, valid (K,), s (K,), zeta (K,)): read(nodes) = values (n, K) of item i in physical units;
        s_k = mean |x| over all points of the item (stored next to the shard by `joint_convert.py slim`), also as read.size.
        center: values x - c_k (read.offset = c) with c_k = mean and s_k = mean |x - c_k| over at most 65,536 nodes, for the
        channels whose scale shrinks at least two times by it."""
        h, j = self.ds.locate(self.split, i)
        valid = np.asarray(h["valid"][j], bool)
        l1 = np.asarray(h["l1"][j], np.float64)
        if self.grid:
            raw = np.array(h["data"][j]).reshape(self.F, -1)             # (F, N), as stored
            off = np.asarray(h["data_offset"][j]) if "data_offset" in h else np.zeros(self.F)
            sc = np.asarray(h["data_scale"][j]) if "data_scale" in h else np.ones(self.F)
            st = None
            if self.S:
                r = int(h["static_row"][j])
                valid = np.concatenate([valid, np.asarray(h["static_valid"][r], bool) if r >= 0 else np.zeros(self.S, bool)])
                l1 = np.concatenate([l1, np.asarray(h["static_l1"][r], np.float64) if r >= 0 else np.zeros(self.S)])
                if r >= 0:
                    st = (np.array(h["static"][r]).reshape(self.S, -1),
                          np.asarray(h["static_offset"][r]) if "static_offset" in h else np.zeros(self.S),
                          np.asarray(h["static_scale"][r]) if "static_scale" in h else np.ones(self.S))

            def read(nodes):
                out = np.empty((len(nodes), self.F + self.S), np.float64)
                for f in range(self.F):
                    out[:, f] = np.asarray(raw[f][nodes], np.float64) * sc[f] + off[f]
                for f in range(self.S):
                    out[:, self.F + f] = 0.0 if st is None else np.asarray(st[0][f][nodes], np.float64) * st[2][f] + st[1][f]
                return out
        else:
            a, b = int(h["val_ptr"][j]), int(h["val_ptr"][j + 1])
            raw = np.array(h["values"][a:b])
            off = np.asarray(h["val_offset"][j]) if "val_offset" in h else np.zeros(self.F)
            sc = np.asarray(h["val_scale"][j]) if "val_scale" in h else np.ones(self.F)

            def read(nodes):
                return np.asarray(raw[nodes], np.float64) * sc + off
        zeta = (l1 == 0).astype(np.float32)
        sc_ = size = np.where(l1 > 0, l1, 1.0)
        if self.center:
            n, plain = raw.shape[1] if self.grid else raw.shape[0], read
            y = plain(some_nodes(n, 2 ** 16))
            c = y.mean(0)
            r = np.abs(y - c).mean(0)
            use = valid & (r > 1e-6 * l1) & (r < 0.5 * l1)
            c, sc_ = np.where(use, c, 0.0), np.where(use, r, sc_)

            def read(nodes):
                return plain(nodes) - c
            read.offset = c
        read.size = size                                                     # mean |x|, whatever s is
        return read, valid, sc_, zeta


def some_nodes(n, m):
    """All nodes, or m of them, always the same ones."""
    return np.arange(n) if n <= m else np.sort(np.random.default_rng(n).choice(n, m, replace=False))


def build(root, split, names=None, geometry=True, log=print, center=False):
    """{type: ([Source], within-type weights)} of the training datasets that are on disk. joint_registry.json holds the
    type, role, sample_weight and train_exclude of the official registry."""
    reg = json.load(open(REG, encoding="utf-8"))["datasets"]
    have = joint_store.names(root)
    out = {}
    for n, e in reg.items():
        if names is not None and n not in names:
            continue
        if names is None and e["role"] != "train":
            continue
        if n not in have:
            if log:
                log(f"  not on disk: {n}")
            continue
        if split not in joint_store.Dataset(n, have[n]).start:
            continue
        ex = [int(m) for m in (e.get("train_exclude") or {}).get("members", [])] if split == "train" else []
        t0 = time.time()
        s = Source(n, have[n], split, e["type"], ex, geometry, center)
        out.setdefault(e["type"], ([], []))
        out[e["type"]][0].append(s)
        out[e["type"]][1].append(float(e.get("sample_weight") or 1.0))
        if log:
            log(f"  {split:5s} {e['type']:9s} {n:20s} {s.n:6d} items ({s.n_excluded} excluded), "
                f"{int(s.valid.sum())} (item, field) pairs  {time.time() - t0:.1f}s")
    return {t: (out[t][0], np.array(out[t][1]) / np.sum(out[t][1])) for t in TYPES if t in out}


# ---------------------------------------------------------------------------------------------- samples
def neighbours(geo, qn, k, rng, q_off, own=False, wide=False, sub=None):
    """The k nearest input nodes of every query node -> idx (len(qn), k), dist with inf where there is none.
    A share q_off of the query nodes is hidden, with up to half of its neighbours, at random.
    own: a query at an encoded node gets that node only.
    wide: up to 90 % of the neighbours are hidden and, for half of the samples, all nodes in a ball around the query.
    sub = (node ids, tree): only these nodes are encoded; the other query nodes are hidden anyway."""
    n = len(qn)
    kk = min(96 if wide else max(KK, 2 * k), geo.n if sub is None else len(sub[0]))
    off = np.zeros(n, bool)
    if q_off > 0:
        off = rng.random(n) < q_off
        drop = rng.random((n, kk)) < (0.9 if wide else 0.5) * rng.random()       # a thinner neighbourhood
    I, D = np.zeros((n, k), np.int64), np.full((n, k), np.inf, np.float32)
    row = np.arange(n)
    if own and sub is None:
        I[~off, 0], D[~off, 0] = qn[~off], 0
        row = np.flatnonzero(off)
        if not len(row):
            return I, D
    q, h = qn[row], off[row]
    if sub is None:
        idx, dist = geo.nn(q, kk)
    else:
        dist, idx = sub[1].query(geo.pts[q], k=kk)
        idx = sub[0][idx]
    keep = np.ones(idx.shape, bool)
    if h.any():
        keep[h] = ~drop[row][h] & (idx[h] != q[h, None])                 # and not the query node itself
        if wide and rng.random() < 0.5:                                  # a ball around a node near the query that contains the query
            m = int(h.sum())
            j, r = rng.integers(1, min(16, idx.shape[1]), size=m), np.arange(m)
            far = np.linalg.norm(geo.pts[idx[h]] - geo.pts[idx[h][r, j]][:, None], axis=2)
            keep[h] &= far > dist[h][r, j][:, None] * (1 + 0.5 * rng.random((m, 1)))
        keep[~keep.any(1), -1] = True                                    # never without a neighbour: then the farthest candidate
    order = np.argsort(~keep, axis=1, kind="stable")[:, :k]
    c = order.shape[1]
    ok = np.take_along_axis(keep, order, 1)
    I[row, :c] = np.take_along_axis(np.asarray(idx), order, 1)
    D[row, :c] = np.where(ok, np.take_along_axis(np.asarray(dist), order, 1), np.inf)
    if own and sub is not None:                                          # visible queries on an encoded node
        t = row[~h & (idx[:, 0] == q)]
        D[t, 0], D[t, 1:] = 0, np.inf
    return I, D


def peak_nodes(read, n, valid, rng, m=256):
    """m nodes per valid channel among at most 2^18 nodes, drawn with probability |x| / sum |x|."""
    i = some_nodes(n, 2 ** 18)
    cum = np.abs(read(i)[:, valid]).cumsum(0)
    return np.stack([i[np.searchsorted(c, rng.random(m) * c[-1]).clip(max=len(i) - 1)] for c in cum.T])


def synth(rng, x, y, h):
    """A new channel z (n,): a deterministic function of the position and of the channels at the same node.
    x (n, 3) normalised coordinates, y (n, K) channels in units of their scale, h = node spacing in units of x."""
    K = y.shape[1]

    def waves():                                                         # smooth random function, wavelengths from 6 h to twice the domain
        m = int(rng.integers(4, 25))
        lam = np.exp(rng.uniform(math.log(min(6 * h, 2.0)), math.log(4.0), m))
        d = rng.standard_normal((m, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        a = rng.standard_normal(m) * lam ** rng.uniform(0, 2)
        return np.cos(x @ (d * (2 * math.pi / lam)[:, None]).T + rng.uniform(0, 2 * math.pi, m)) @ (a / np.abs(a).sum())

    def pick():
        return y[:, int(rng.integers(K))]
    kind = int(rng.integers(5))
    if kind == 0:
        z = waves()
    elif kind == 1:
        z = y @ (rng.standard_normal(K) * (rng.random(K) < 0.6)) + 0.5 * rng.standard_normal() * pick()
    elif kind == 2:
        z = pick() * pick()
    elif kind == 3:
        z = pick() * waves()
    else:
        z = pick().copy()
    z = z / max(np.abs(z).mean(), 1e-300)
    if kind == 4 or rng.random() < 0.5:                                  # power, saturation, offset, exponential or 0/1 label
        t = int(rng.integers(5))
        if t == 0:
            z = np.sign(z) * np.abs(z) ** math.exp(rng.uniform(-math.log(3), math.log(3)))
        elif t == 1:
            z = np.tanh(z * math.exp(rng.uniform(-1, 1.5)))
        elif t == 2:
            z = z + rng.choice([-1, 1]) * math.exp(rng.uniform(-1, 3))
        elif t == 3:
            z = np.exp(np.clip(z * rng.uniform(-2, 2), -12, 6))
        else:
            z = (z > np.quantile(z, rng.uniform(0.05, 0.95))).astype(np.float64)
    return z


def add_synth(rng, x, y, h, p_rep=0.5):
    """Replaces every channel with probability p_rep (at least one) by a synthetic one in a random unit system.
    y (n, K) in units of s -> new y, new s (nan = unchanged), mask of the new channels."""
    K = y.shape[1]
    r = rng.random(K) < p_rep
    if not r.any():
        r[rng.integers(K)] = True
    out, sc = y.copy(), np.full(K, np.nan)
    for k in np.flatnonzero(r):
        z = synth(rng, x, y, h)
        m = np.abs(z).mean()
        if not np.isfinite(m) or m < 1e-12:
            r[k] = False
            continue
        out[:, k] = z / m
        sc[k] = 10 ** rng.uniform(-9, 9)
    return out, sc, r


_CODE = np.linalg.qr(np.random.default_rng(0).standard_normal((64, 64)))[0] * 8.0        # 64 orthogonal tags, as long as N(0, 1)^64


def codes(rng, K):
    """K tags that are as different as possible, in random order."""
    if K <= 64:
        return _CODE[rng.permutation(64)[:K]].astype(np.float32)
    i = np.array([(a, b) for a in range(64) for b in range(a)])          # more channels: sums of two
    i = i[rng.permutation(len(i))[:K]]
    return ((_CODE[i[:, 0]] + _CODE[i[:, 1]]) / math.sqrt(2)).astype(np.float32)


def tag_needed(names, qnames, states, unk):
    """A channel needs its random tag only if its name does not single it out: no name on a side, or the same name and state twice."""
    _, inv, cnt = np.unique(qnames * 8 + states, return_inverse=True, return_counts=True)
    return (names == unk) | (qnames == unk) | (cnt[inv.reshape(-1)] > 1)


def sample(src, rng, Q, k, q_off, unk, cluster=8, p_name=0.1, p_anon=0.0, own=False, wide=False, p_part=0.0, p_peak=0.0,
           p_syn=0.0, p_sub=0.0, p_paste=0.0, tag="normal"):
    """One training sample: Q (node, channel) queries of one item with their k nearest input nodes.
    own, wide, p_part (share of the samples with tokens on 1/4, 1/16 or 1/64 of the nodes): see neighbours().
    p_peak   share of the query clusters around nodes drawn in proportion to |x|
    p_syn    share of the samples in which about half of the channels are replaced by synthetic unnamed ones
    p_sub    share of the samples with a random subset of the channels
    p_paste  share of the samples that also hold channels of one or two other items on the same mesh
    tag      normal: random tags; code: orthogonal tags; needed: random tags, only where the name does not single out the channel
    With these at their defaults the random numbers are drawn in the same order as before the options existed."""
    geo, item = src.draw_item(rng)
    parts = [(item, np.flatnonzero(item[1]))]

    def some(c):
        return np.sort(rng.permutation(c)[:rng.integers(1, len(c) + 1)])
    if p_sub and rng.random() < p_sub:
        c = some(parts[0][1])
        dyn = parts[0][1][parts[0][1] < src.F]
        if len(dyn) and not (c < src.F).any() and rng.random() >= src.p_static:      # a static channel is not asked for more often than without p_sub
            c = np.append(rng.choice(dyn), c)
        parts = [(item, c)]
    if p_paste and (src.grid or src.shared) and rng.random() < p_paste:
        for _ in range(int(rng.integers(1, 3))):
            g2, it2 = src.draw_item(rng)
            if g2 is geo and it2 is not item:
                parts.append((it2, some(np.flatnonzero(it2[1]))))
    ch = np.concatenate([c for _, c in parts])
    s, zeta = (np.concatenate([it[j][c] for it, c in parts]) for j in (2, 3))

    def read(nodes):
        return np.concatenate([it[0](nodes)[:, c] for it, c in parts], 1)
    K = len(ch)
    ask = np.arange(K)                                                   # queried channels: all, a static one only sometimes
    if src.S and (ch < src.F).any() and rng.random() >= src.p_static:
        ask = np.flatnonzero(ch < src.F)
    A = len(ask)
    nq = min(max(Q // A, 1), geo.n)                                      # query nodes; every node asks for all these channels
    c = min(cluster, geo.n)
    seeds = rng.integers(geo.n, size=max(1, int(np.ceil(1.15 * nq / c))))
    if p_peak:
        r = item[0]
        if not hasattr(r, "peak"):                                       # once per item in memory
            r.peak = peak_nodes(r, geo.n, item[1], rng)
        t = rng.random(len(seeds)) < p_peak
        seeds[t] = r.peak[rng.integers(len(r.peak), size=t.sum()), rng.integers(r.peak.shape[1], size=t.sum())]
    qn = np.unique(geo.nn(seeds, c)[0])
    if len(qn) < nq:
        qn = np.union1d(qn, rng.integers(geo.n, size=2 * nq))
    if len(qn) > nq:
        qn = np.sort(rng.permutation(qn)[:nq])
    sub = None
    if p_part and rng.random() < p_part:
        m, a = int(rng.choice(PARTS)), int(rng.integers(4))
        if geo.n // m >= max(KK, k):
            sub = geo.part(m, a)
    idx, dist = neighbours(geo, qn, k, rng, q_off, own, wide, sub)
    ok = np.isfinite(dist)
    inn, loc = np.unique(idx[ok], return_inverse=True)
    nb = np.zeros(idx.shape, np.int64)
    nb[ok] = loc.reshape(-1)
    y_in, y_q, sc, states, syn = read(inn), read(qn), s, src.states[ch].copy(), np.zeros(K, bool)
    if p_syn and rng.random() < p_syn:
        near = geo.nn(qn[:256], 2)[1][:, -1]
        y, s2, syn = add_synth(rng, np.concatenate([geo.x[inn], geo.x[qn]]).astype(np.float64), np.concatenate([y_in, y_q]) / sc,
                               float(np.quantile(near, 0.9)) / 10 ** geo.logL)
        sc = np.where(syn, s2, sc)
        y_in, y_q = np.split(y * sc, [len(inn)])
        zeta = np.where(syn, 0, zeta).astype(np.float32)
        states[syn] = rng.integers(h5data.N_STATES, size=int(syn.sum()))
    names = src.names[ch].copy()
    names[names < 0] = unk
    qnames = names.copy()
    names[rng.random(K) < p_name] = unk
    an = rng.random(K) < p_anon                                         # no name on either side: the tag alone tells the channels apart
    if p_anon and rng.random() < 0.5 * p_anon:
        an[:] = True
    an |= syn                                                            # a synthetic channel has no name
    names[an] = unk
    qnames[an] = unk
    n = len(qn)
    tags = codes(rng, K) if tag == "code" else rng.standard_normal((K, 64)).astype(np.float32)
    on = tag_needed(names, qnames, states, unk) if tag == "needed" else np.ones(K, bool)
    return dict(x=geo.x[inn], vals=y_in.astype(np.float32), log_s=np.log10(sc).astype(np.float32), zeta=zeta,
                names=names, qnames=qnames, states=states, tags=tags, tag_on=on,
                qx=np.repeat(geo.x[qn], A, 0), qk=np.tile(ask, n), qv=np.arcsinh(y_q / sc)[:, ask].astype(np.float32).ravel(),
                nb=np.repeat(nb, A, 0), nbd=np.repeat(dist, A, 0), logL=geo.logL)


def collate(items, unk):
    B, k = len(items), items[0]["nb"].shape[1]
    N = max(len(it["x"]) for it in items)
    K = max(len(it["names"]) for it in items)
    Q = max(len(it["qk"]) for it in items)
    b = dict(x=np.zeros((B, N, 3), np.float32), node_valid=np.zeros((B, N), bool), vals=np.zeros((B, N, K), np.float32),
             bmask=np.zeros((B, N, K), bool), log_s=np.zeros((B, K), np.float32), zeta=np.zeros((B, K), np.float32),
             names=np.full((B, K), unk), qnames=np.full((B, K), unk), states=np.full((B, K), h5data.NONE),
             tags=np.zeros((B, K, 64), np.float32), enc_tag=np.zeros((B, K), bool),
             tag_on=np.zeros((B, K), bool), qx=np.zeros((B, Q, 3), np.float32),
             qk=np.zeros((B, Q), np.int64), qv=np.zeros((B, Q), np.float32), qvalid=np.zeros((B, Q), bool),
             nb=np.zeros((B, Q, k), np.int64), nbd=np.full((B, Q, k), np.inf, np.float32), logL=np.zeros(B, np.float32))
    for i, it in enumerate(items):
        n, c, q = len(it["x"]), len(it["names"]), len(it["qk"])
        b["x"][i, :n] = it["x"]; b["node_valid"][i, :n] = True
        b["vals"][i, :n, :c] = it["vals"]; b["bmask"][i, :n, :c] = True
        for key in ("log_s", "zeta", "names", "qnames", "states", "tags", "tag_on"):
            b[key][i, :c] = it[key]
        b["enc_tag"][i, :c] = True
        for key in ("qx", "qk", "qv", "nb", "nbd"):
            b[key][i, :q] = it[key]
        b["qvalid"][i, :q] = True
        b["logL"][i] = it["logL"]
    return {key: torch.from_numpy(v) for key, v in b.items()}


class Stream(torch.utils.data.IterableDataset):
    """Endless batches: `per_type` samples of every data type (equal type weight, as Ariadne)."""
    def __init__(self, sources, per_type, seed, unk, **kw):
        self.src, self.per_type, self.seed, self.unk, self.kw = sources, per_type, list(seed), unk, kw

    def batch(self, rng):
        items = []
        for t, (srcs, w) in self.src.items():
            for _ in range(self.per_type):
                items.append(sample(srcs[int(rng.choice(len(srcs), p=w))], rng, unk=self.unk, **self.kw))
        return collate(items, self.unk)

    def __iter__(self):
        torch.set_num_threads(1)
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + [wi.id if wi else 0])
        while True:
            yield self.batch(rng)


if __name__ == "__main__":
    root = sys.argv[2]
    names = sys.argv[3:] or None
    src = build(root, "train", names)
    rng = np.random.default_rng(0)
    for t, (srcs, w) in src.items():
        for s in srcs:
            its, t0 = [], time.time()
            for _ in range(24):
                its.append(sample(s, rng, 2048, 8, 0.25, len(VOCAB)))
            dt = (time.time() - t0) / 24
            v = np.concatenate([it["qv"] for it in its])
            print(f"{s.name:20s} {1e3 * dt:6.1f} ms/sample, input nodes {np.mean([len(it['x']) for it in its]):6.0f}, "
                  f"queries {np.mean([len(it['qk']) for it in its]):5.0f}, |v| median {np.median(abs(v)):.2f} max {abs(v).max():.2f}, "
                  f"finite {np.isfinite(v).all()}", flush=True)
