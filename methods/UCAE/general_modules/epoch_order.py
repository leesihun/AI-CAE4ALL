"""One epoch = one pass over the training data (stage 1 and stage 2; there is no other epoch since 2026-12-29).

Every epoch visits every training analysis exactly once, in a new random order fixed by (seed, epoch), so a resumed
run sees the same order. The analyses of all datasets are pooled, so dataset_sampling_power is not used (each dataset
counts with its number of analyses). An epoch has ceil(N / samples per step) optimizer steps; the few samples past N in
the last step repeat the first analyses of the order.

Sample number j (counted from the start of the training) -> (dataset number, analysis number) by pick(j).
"""
import numpy as np


class EpochOrder:
    def __init__(self, sets, seed, per_step):
        """sets: the lists of training analyses, in the order the sampler keeps them (empty lists left out)."""
        self.flat = [(d, i) for d, analyses in enumerate(sets) for i in range(len(analyses))]
        self.n, self.seed = len(self.flat), seed
        if not self.n:
            raise ValueError('training needs training analyses (one epoch = one pass over them)')
        self.per_epoch = -(-self.n // per_step)                    # optimizer steps per epoch
        self.length = self.per_epoch * per_step                    # samples per epoch (>= n)
        self._epoch, self._perm = None, None

    def pick(self, j):
        epoch, place = divmod(int(j), self.length)
        if epoch != self._epoch:
            self._epoch = epoch
            self._perm = np.random.default_rng([self.seed, 7919, epoch]).permutation(self.n)
        return self.flat[self._perm[place % self.n]]
