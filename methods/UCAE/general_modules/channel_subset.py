"""Channel subset of table A for training (channel_subset True): the same analysis is seen with different input channels.

Per training sample, table A keeps
  FULL_SHARE    (50 %)  every channel,
  GROUP_SHARE   (30 %)  whole quantities only: every quantity (a vector, a symmetric tensor or a scalar name, the groups
                        of names.py) is dropped with probability 1/2, drawn again until at least one quantity is dropped
                        and one is kept,
  the rest      (20 %)  single channels: m channels drawn at random are dropped, m uniform in 1 .. K - 1.
A dropped channel is left out of the input AND of the loss (the decoder is not asked for it; predicting a missing
quantity is the processor's task). The statistics of the kept channels are those of the full table, unchanged.
Table B, validation and train_fixed batches always keep every channel. Applied after the rotation / shift augmentation,
which needs complete vector and tensor groups.
"""
import numpy as np

from general_modules.names import INDEX, TENSOR_GROUPS, VECTOR_GROUPS

FULL_SHARE, GROUP_SHARE = 0.5, 0.3
GROUP_OF = {INDEX[n]: g for g, group in enumerate(VECTOR_GROUPS + TENSOR_GROUPS) for n in group}


def quantity_ids(names):
    """(K,) one id per quantity: the vector / tensor group of a name, else the name itself (offset past the groups)."""
    n_groups = len(VECTOR_GROUPS) + len(TENSOR_GROUPS)
    return np.array([GROUP_OF.get(int(j), n_groups + int(j)) for j in names])


def keep_mask(names, rng, full_share=FULL_SHARE):
    """(K,) bool: the channels of table A that a training sample keeps. full_share = 0 (subset_pair, whose full view
    exists already): always a real subset when K >= 2, the two subset kinds keeping their 3 : 2 ratio. The default
    draws exactly as before."""
    K = len(names)
    keep = np.ones(K, bool)
    u = rng.random()
    if K < 2 or u < full_share:
        return keep
    group_share = GROUP_SHARE if full_share == FULL_SHARE else GROUP_SHARE * (1 - full_share) / (1 - FULL_SHARE)
    if u < full_share + group_share:
        q = quantity_ids(names)
        ids = np.unique(q)
        if len(ids) < 2:
            return keep
        while True:
            dropped = rng.random(len(ids)) < 0.5
            if dropped.any() and not dropped.all():
                return ~np.isin(q, ids[dropped])
    m = int(rng.integers(1, K))
    keep[rng.choice(K, m, replace=False)] = False
    return keep


def subset_a(table_a, rng):
    """Normalized table A -> the same table with only the kept channels."""
    keep = keep_mask(table_a.names, rng)
    return table_a if keep.all() else table_a.channels(keep)


def partial_a(table_a, rng):
    """subset_pair: the subset view of table A, without at least one channel when K >= 2 (group 60 %, single 40 %)."""
    keep = keep_mask(table_a.names, rng, full_share=0.0)
    return table_a if keep.all() else table_a.channels(keep)
