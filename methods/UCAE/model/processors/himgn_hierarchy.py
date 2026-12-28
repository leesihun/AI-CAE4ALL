"""Coarse levels of the HI-MGN core, built once per analysis on the CPU (numpy only; runs in a DataLoader worker).

Ported from methods/MeshGraphNets (model/coarsening.py, general_modules/multiscale_helpers.py) for its coarsening
`voronoi_seedmean`, the one every checked-in HI-MGN config uses. No scipy: the breadth-first search is done on
whole fronts, and gives the same seeds, clusters, coarse edges and unpool links (in the same order) as the original.

Level 0 is the mesh. Level l+1 is made from level l (n nodes at `pos`, directed edges in both directions):

  seeds     k of them by farthest point sampling: node 0 first, then always the node farthest (straight-line
            distance) from all seeds so far
  cluster   a node goes to the seed with the fewest hops along the edges; among equally near seeds to the lowest
            seed number found on its neighbours one hop nearer. A connected part that got no seed becomes one more
            cluster (seed = its lowest node), so a level can have more than k nodes.
  position  of a coarse node = the position of its seed (not the centroid of the cluster)
  edges     two coarse nodes are linked (both directions) when a level-l edge runs between their clusters
  unpool    a level-l node is linked to its own coarse node and to the coarse nodes linked to that one

  k = himgn_clusters[l]: a value below 1 is a share of the N nodes of the analysis (rounded down), a value >= 1 a
  count; at least 2 and at most n - 1. No further level is made when a level has 2 nodes or no edges.

Edge inputs, O(1) for any mesh density and any size of part (the original z-scores them with dataset statistics):

  edge_attr_l   = (pos[receiver] - pos[sender], length) / mean length of the edges of level l           4 numbers
  unpool_attr_l = (pos of the level l-1 node - pos of the level l node) / mean length of these links    3 numbers

Node 0 starts the sampling and the lower number wins between two nodes that are exactly equally far, so the levels
depend on the numbering of the nodes: the same mesh numbered in another way gives the same levels (and the processor
the same output up to rounding) when node 0 stays the same node and the sampling meets no exact tie; otherwise other
seeds, hence other levels of the same kind.
"""
import numpy as np


def fps(pos, k):
    """k seeds (int64) by farthest point sampling from node 0. float64 and the squares summed x, y, z with reused
    buffers, as the original: the same seeds bit for bit."""
    n = len(pos)
    if k >= n:
        return np.arange(n)
    x, y, z = (np.ascontiguousarray(pos[:, j], dtype=np.float64) for j in range(3))
    seeds = np.zeros(k, np.int64)
    near, d2, tmp = np.full(n, np.inf), np.empty(n), np.empty(n)
    for i in range(k):
        s = seeds[i]
        np.subtract(x, x[s], out=tmp)
        np.multiply(tmp, tmp, out=d2)
        for c in (y, z):
            np.subtract(c, c[s], out=tmp)
            np.multiply(tmp, tmp, out=tmp)
            np.add(d2, tmp, out=d2)
        np.minimum(near, d2, out=near)
        near[s] = -1.0                                                  # a seed is never taken again
        if i < k - 1:
            seeds[i + 1] = near.argmax()
    return seeds


def ranges(first, count):
    """The indices first[i], .., first[i] + count[i] - 1 of every i, one i after the other."""
    return np.arange(count.sum()) + np.repeat(first - (np.cumsum(count) - count), count)


def grow(cluster, front, start, nbr):
    """Breadth-first from the nodes `front` (their cluster is set), in place: a node reached for the first time takes
    the lowest cluster number among its neighbours of the hop before. This is what the original's queue does: its
    queue holds every hop sorted by cluster number, and the first neighbour taken from it gives the cluster."""
    while len(front):
        count = start[front + 1] - start[front]
        to, c = nbr[ranges(start[front], count)], np.repeat(cluster[front], count)
        new = cluster[to] < 0
        to, c = to[new], c[new]
        order = np.argsort(c, kind='stable')
        front, first = np.unique(to[order], return_index=True)          # first occurrence = lowest cluster number
        cluster[front] = c[order[first]]


def voronoi(pos, ei, k):
    """-> (cluster (n,) of every node, seeds (n_c,)): the node each cluster is grown from."""
    n = len(pos)
    start = np.zeros(n + 1, np.int64)
    np.cumsum(np.bincount(ei[0], minlength=n), out=start[1:])
    nbr = ei[1][np.argsort(ei[0], kind='stable')]                       # receivers of node i: nbr[start[i]:start[i+1]]
    seeds = fps(pos, k)
    cluster = np.full(n, -1, np.int64)
    cluster[seeds] = np.arange(len(seeds))
    grow(cluster, seeds, start, nbr)
    extra = []
    for s in np.flatnonzero(cluster < 0).tolist():                      # connected parts without a seed, lowest first
        if cluster[s] < 0:
            cluster[s] = len(seeds) + len(extra)
            extra.append(s)
            if start[s + 1] > start[s]:
                grow(cluster, np.array([s]), start, nbr)
    return cluster, np.concatenate([seeds, np.array(extra, np.int64)])


def coarse_edges(cluster, ei, n_c):
    """(2, E_c): every pair of clusters joined by an edge, first all (low, high) sorted, then all (high, low)."""
    a, b = cluster[ei[0]], cluster[ei[1]]
    cross = a != b
    pair = np.unique(np.minimum(a, b)[cross] * (n_c + 1) + np.maximum(a, b)[cross])
    lo, hi = pair // (n_c + 1), pair % (n_c + 1)
    return np.stack([np.concatenate([lo, hi]), np.concatenate([hi, lo])])


def unpool_links(cluster, c_ei, n_c):
    """(2, U): row 0 coarse node, row 1 node of the level below. Order of the original: cluster by cluster, in it
    coarse node by coarse node (own and linked ones, ascending), in it the nodes of the cluster ascending."""
    own = np.arange(n_c)
    key = np.sort(np.concatenate([c_ei[0], own]) * n_c + np.concatenate([c_ei[1], own]))
    c, t = key // n_c, key % n_c                                        # cluster, coarse node its members are linked to
    members = np.argsort(cluster, kind='stable')                        # the nodes, cluster by cluster
    size = np.bincount(cluster, minlength=n_c)
    count = size[c]
    return np.stack([np.repeat(t, count), members[ranges((np.cumsum(size) - size)[c], count)]])


def relative(pos_from, pos_to, index, with_length):
    """(pos_to[index[1]] - pos_from[index[0]] [, length]) / mean length, float32 (module text)."""
    rel = pos_to[index[1]] - pos_from[index[0]]
    length = np.linalg.norm(rel, axis=1, keepdims=True)
    scale = float(length.mean(dtype=np.float64)) if len(rel) else 1.0
    out = np.concatenate([rel, length], 1) if with_length else rel
    return (out / (scale if scale > 0 else 1.0)).astype(np.float32)


def build(pos, edges, clusters):
    """pos (N, 3), edges (2, E) undirected and each once, clusters: wanted coarse nodes per level (module text)
    -> flat dict of numpy arrays, l = level:

      edge_index_l    (2, E_l) int64    l >= 0   row 0 sender, row 1 receiver; every edge in both directions
      edge_attr_l     (E_l, 4) float32  l >= 0
      cluster_l       (n_{l-1},) int64  l >= 1   the level-l node of every node of level l-1 (pooling = cluster mean)
      seed_l          (n_l,) int64      l >= 1   the level l-1 node every level-l node sits on; its length is n_l
      unpool_index_l  (2, U_l) int64    l >= 1   row 0 node of level l, row 1 node of level l-1
      unpool_attr_l   (U_l, 3) float32  l >= 1
    """
    pos = np.ascontiguousarray(pos, dtype=np.float32)
    ei = np.concatenate([edges, edges[::-1]], 1).astype(np.int64)
    n0 = len(pos)
    out = dict(edge_index_0=ei, edge_attr_0=relative(pos, pos, ei, True))
    for l, want in enumerate(clusters, 1):
        k = min(max(int(want * n0 + 1e-6) if want < 1 else int(want), 2), len(pos) - 1)
        if k < 2 or ei.shape[1] == 0:                                   # nothing left to coarsen
            break
        cluster, seeds = voronoi(pos, ei, k)
        ei = coarse_edges(cluster, ei, len(seeds))
        unpool = unpool_links(cluster, ei, len(seeds))
        out.update({f'edge_index_{l}': ei, f'edge_attr_{l}': relative(pos[seeds], pos[seeds], ei, True),
                    f'cluster_{l}': cluster, f'seed_{l}': seeds, f'unpool_index_{l}': unpool,
                    f'unpool_attr_{l}': relative(pos[seeds], pos, unpool, False)})
        pos = pos[seeds]
    return out
