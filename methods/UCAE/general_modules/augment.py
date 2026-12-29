"""Realistic augmentation of a stage-1 pair: the same analysis seen in another frame.

One orthogonal map Q (rotation, or rotation with reflection) turns the whole analysis: the coordinates and every
vector y -> Q y, every symmetric tensor S -> Q S Q^T; scalars (von Mises stress, material constants, ...) stay. Then
the origin moves: x -> x + t. Both are exact for every analysis of the name table (isotropic material, global
components), so the result is an analysis the solver would have produced in that frame. Table A and table B of one
pair get the same Q and t.

Statistics stay those of ALL nodes of the analysis (design note 2): the mean turns with Q (it is linear), and the
standard deviation of a turned component needs the covariance of the group, which `group_moments` computes from the
full tables (the data cache stores it per stage-1 pair). The shared coordinate scale sqrt(sx^2 + sy^2 + sz^2) is the
trace of the covariance and does not change. s is then floored exactly as in preprocess.statistics.

A group whose components are given at different nodes (e.g. only prescribed_displacement_x is fixed at some nodes)
cannot turn by any angle; then Q is one of the 48 maps that permute the axes and flip their signs, which carry every
component, its mask and its statistics onto another component exactly.

Frames (augment_rotation, 2026-12-26): 30 % of the pairs stay in the original frame (no shift either), so components
that are exactly 0 there (e.g. body acceleration z = 0) are seen as 0; 20 % get an axis map (axes swapped and signs
flipped: a 0 component stays exactly 0, on another axis); 50 % get any angle.
"""
from itertools import permutations, product

import numpy as np

from general_modules.names import COORDINATE_INDEX, INDEX, LATER_VECTOR_GROUPS, N_NAME, TENSOR_GROUPS, VECTOR_GROUPS

VECTORS = [np.array([INDEX[n] for n in g]) for g in VECTOR_GROUPS]
TENSORS = [np.array([INDEX[n] for n in g]) for g in TENSOR_GROUPS]
GROUPS = VECTORS + TENSORS + [np.array([INDEX[n] for n in g]) for g in LATER_VECTOR_GROUPS]
#        order of the moments (n_group, 6, 6); vectors use the top-left 3 x 3; groups are only ever appended
N_GROUP = len(GROUPS)
VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0))
AXIS_MAPS = [np.diag(sign) @ np.eye(3)[list(p)] for p in permutations(range(3)) for sign in product((1, -1), repeat=3)]
COORD = np.array(COORDINATE_INDEX)
ORIGINAL_SHARE, AXIS_SHARE = 0.3, 0.2          # frames of augment_rotation: original 30 %, axis map 20 %, any angle 50 %


def tensor_map(Q):
    """6 x 6 T with voigt(Q S Q^T) = T voigt(S), voigt = (xx, yy, zz, xy, yz, zx) of a symmetric S."""
    T = np.zeros((6, 6))
    for p, (i, j) in enumerate(VOIGT):
        for q, (k, l) in enumerate(VOIGT):
            T[p, q] = Q[i, k] * Q[j, l] + (Q[i, l] * Q[j, k] if k != l else 0.0)
    return T


def group_map(g, Q):
    return Q if len(GROUPS[g]) == 3 else tensor_map(Q)


def random_orthogonal(rng):
    """Uniformly random over all rotations and reflections (Haar measure on O(3))."""
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    return q * np.sign(np.diag(r))


def group_moments(tables):
    """(n_group, 6, 6) covariance over all nodes of every group whose components are all given at the same nodes;
    NaN for a group that is absent or given at different nodes. tables: the full tables of one pair (A, B)."""
    out = np.full((N_GROUP, 6, 6), np.nan)
    for table in tables:
        col = {int(j): k for k, j in enumerate(table.names)}
        for g, names in enumerate(GROUPS):
            if not all(int(j) in col for j in names):
                continue
            c = [col[int(j)] for j in names]
            B = table.B[:, c]
            if not (B == B[:, :1]).all():
                continue
            vals = table.y[B[:, 0]][:, c]
            d = vals - vals.mean(0)
            out[g, :len(c), :len(c)] = d.T @ d / len(vals)
    return out


def _full(table, mu, s):
    """Table + statistics aligned with its names -> arrays over all n_name names (NaN statistics = absent)."""
    Y, B = np.zeros((table.N, N_NAME)), np.zeros((table.N, N_NAME), bool)
    MU, S = np.full(N_NAME, np.nan), np.full(N_NAME, np.nan)
    Y[:, table.names], B[:, table.names] = table.y, table.B
    MU[table.names], S[table.names] = mu, s
    return Y, B, MU, S


def choose(tables, moments, rng):
    """Q for this pair, or None for the original frame (ORIGINAL_SHARE; no origin shift either). Else one of the 48
    axis maps (AXIS_SHARE), else any angle; a pair with a group whose components are given at different nodes always
    gets an axis map instead of an angle."""
    u = rng.random()
    if u < ORIGINAL_SHARE:
        return None
    if has_partial_group(tables, moments) or u < ORIGINAL_SHARE + AXIS_SHARE:
        return AXIS_MAPS[rng.integers(len(AXIS_MAPS))]
    return random_orthogonal(rng)


def has_partial_group(tables, moments):
    """True if a group of these tables has components given at different nodes (its moments are NaN)."""
    present = set().union(*({int(j) for j in t.names} for t in tables))
    return any(any(int(j) in present for j in names) and np.isnan(moments[g, 0, 0])
               for g, names in enumerate(GROUPS))


def transform(table, mu, s, moments, Q, t):
    """One table with its statistics (mu, s aligned with table.names) in the frame (Q, t): -> (table, (mu, s))."""
    from general_modules.data import Table                          # data imports preprocess; avoid a cycle here
    Y, B, MU, S = _full(table, mu, s)
    Y2, B2, MU2, S2 = Y.copy(), B.copy(), MU.copy(), S.copy()
    for g, cols in enumerate(GROUPS):
        here = np.isfinite(MU[cols])
        if not here.any():
            continue
        M = group_map(g, Q)
        Y2[:, cols] = Y[:, cols] @ M.T
        if np.isfinite(moments[g, 0, 0]) and here.all():               # complete group: any angle
            k = len(cols)
            MU2[cols] = M @ MU[cols]
            if cols[0] == COORD[0]:
                Y2[:, cols] += t
                MU2[cols] += t                                         # shared scale (trace) unchanged
            else:
                sigma = np.sqrt(np.maximum(np.diag(M @ moments[g, :k, :k] @ M.T), 0.0))
                S2[cols] = np.maximum(np.maximum(sigma, 1e-6 * np.abs(MU2[cols])), 1e-12)
        else:                                                          # axis map: carry everything along
            P = np.abs(M) > 0.5
            if not np.allclose(np.abs(M), P):
                raise ValueError("a group with components at different nodes needs an axis map")
            B2[:, cols] = B[:, cols] @ P.T
            MU2[cols] = M @ np.nan_to_num(MU[cols])
            S2[cols] = P @ np.nan_to_num(S[cols])
            gone = ~(P @ here)
            MU2[cols[gone]], S2[cols[gone]] = np.nan, np.nan
    keep = np.flatnonzero(B2.any(0))
    Y2 = np.where(B2, Y2, 0.0)
    return Table(keep, Y2[:, keep], B2[:, keep]), (MU2[keep], S2[keep])


def augment_pair(tables, stats, moments, rng, rotate=True, shift=0.0):
    """tables (A, B) of one pair, possibly only some nodes; stats ((mu_a, s_a), (mu_b, s_b)) of all nodes, aligned with
    each table's names; moments = group_moments of the full pair. -> (tables, stats) in a random frame: Q as in
    `choose` (identity when rotate is False) and an origin moved by up to `shift` coordinate scales per axis.
    The original frame of `choose` returns the pair unchanged (no shift)."""
    Q = choose(tables, moments, rng) if rotate else np.eye(3)
    if Q is None:
        return list(tables), list(stats)
    scale = [s[np.isin(table.names, COORD)] for table, (_, s) in zip(tables, stats)]
    scale = next((x[0] for x in scale if len(x)), 0.0)                 # the shared coordinate scale
    t = rng.uniform(-shift, shift, 3) * scale if shift else np.zeros(3)
    out_t, out_s = [], []
    for table, (mu, s) in zip(tables, stats):
        new, st = transform(table, mu, s, moments, Q, t)
        out_t.append(new)
        out_s.append(st)
    return out_t, out_s


def augment_step(tables, stats, moments, rng, rotate=True, shift=0.0):
    """The same for the three tables of a stage-2 step (table A at n, table B of the step, table A at n+1): one Q and
    one t for all of them, so the step stays an analysis the solver would have produced in that frame.
    moments = (group_moments of the pair at n, of the pair at n+1): table A at n turns with the first, the other two
    with the second (Analysis.step_moments). Frames as in `choose`."""
    now, nxt = moments
    if rotate:
        u = rng.random()
        if u < ORIGINAL_SHARE:
            return list(tables), list(stats)
        partial = has_partial_group(tables[:1], now) or has_partial_group(tables[1:], nxt)
        axis = partial or u < ORIGINAL_SHARE + AXIS_SHARE
        Q = AXIS_MAPS[rng.integers(len(AXIS_MAPS))] if axis else random_orthogonal(rng)
    else:
        Q = np.eye(3)
    scale = [s[np.isin(table.names, COORD)] for table, (_, s) in zip(tables, stats)]
    scale = next((x[0] for x in scale if len(x)), 0.0)                 # the shared coordinate scale
    t = rng.uniform(-shift, shift, 3) * scale if shift else np.zeros(3)
    out = [transform(table, mu, s, m, Q, t) for table, (mu, s), m in zip(tables, stats, (now, nxt, nxt))]
    return [o[0] for o in out], [o[1] for o in out]
