"""Small utilities for the HI-MGN-V figure renders (structured cylinder meshes)."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def load(fn):
    d = np.load(fn, allow_pickle=True)
    return {k: d[k] for k in d.files}


def grid_index(coords, decimals=3):
    """Return (idx[nz, nth], theta, z) for a structured cylinder mesh."""
    c = coords.astype(np.float64)
    th = np.arctan2(c[:, 1], c[:, 0])
    z = c[:, 2]
    zr = np.round(z, decimals)
    zu = np.unique(zr)
    nz = len(zu)
    nth = len(c) // nz
    assert nth * nz == len(c), (nth, nz, len(c))
    order = np.lexsort((th, zr))          # sort by z then theta
    idx = order.reshape(nz, nth)
    return idx, th, z


def quad_faces(idx):
    nz, nth = idx.shape
    j, i = np.meshgrid(np.arange(nz - 1), np.arange(nth), indexing='ij')
    ip = (i + 1) % nth
    f = np.stack([idx[j, i], idx[j, ip], idx[j + 1, ip], idx[j + 1, i]], -1)
    return f.reshape(-1, 4)


def adjacency(edges, n):
    a, b = edges
    data = np.ones(2 * len(a))
    A = coo_matrix((data, (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    return A


def fps(pos, k, start):
    n = len(pos)
    seeds = np.empty(k, dtype=np.int64)
    seeds[0] = start
    d = np.linalg.norm(pos - pos[start], axis=1)
    for j in range(1, k):
        s = int(np.argmax(d))
        seeds[j] = s
        d = np.minimum(d, np.linalg.norm(pos - pos[s], axis=1))
    return seeds


def voronoi_hops(A, seeds):
    dist, pred, src = dijkstra(A, directed=False, indices=seeds, unweighted=True,
                               min_only=True, return_predecessors=True)
    # src holds the seed node id of the nearest seed -> map to cluster index
    lut = -np.ones(A.shape[0], dtype=np.int64)
    lut[seeds] = np.arange(len(seeds))
    return lut[src]


def coarse_edges(edges, assign):
    a, b = assign[edges[0]], assign[edges[1]]
    m = a != b
    e = np.stack([np.minimum(a[m], b[m]), np.maximum(a[m], b[m])], 0)
    e = np.unique(e, axis=1)
    return e


def fps_voronoi(pos, edges, k, rng_seed=42):
    rng = np.random.default_rng(rng_seed)
    start = int(rng.integers(len(pos)))
    seeds = fps(pos, k, start)
    A = adjacency(edges, len(pos))
    assign = voronoi_hops(A, seeds)
    ce = coarse_edges(edges, assign)
    return seeds, assign, ce


def greedy_colors(n, e, ncol):
    """Greedy graph colouring of n nodes with edge list e (2, E)."""
    nbrs = [[] for _ in range(n)]
    for a, b in e.T:
        nbrs[a].append(b); nbrs[b].append(a)
    deg = np.array([len(x) for x in nbrs])
    col = -np.ones(n, dtype=int)
    rng = np.random.default_rng(3)
    for v in np.argsort(-deg, kind='stable'):
        used = {col[u] for u in nbrs[v] if col[u] >= 0}
        free = [c for c in range(ncol) if c not in used]
        col[v] = free[rng.integers(len(free))] if free else rng.integers(ncol)
    return col
