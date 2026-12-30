"""Stage-2 processors: token A of now + token B of the step -> token A' of the next time (design note 2, 6.2).

Node-to-node context exists only here: the encoder and the decoder of stage 1 see one node at a time. A processor
handles ONE analysis per call.

  h_i  = W_a a_i + W_b b_i + c        token A and token B enter through separate linear layers      (N, width)
  h    = core(h, pos, mesh)           the exchangeable part                                           (N, width)
  a'_i = W_out LN(h_i)                (no LN for a core with output_norm False)                       (N, d)

These linear layers stand where the original method had its own encoder and decoder: the node features come from
the frozen UCAE encoder and the result goes to the frozen UCAE decoder, so a core holds only what lies between
them in its method (what a core keeps and drops is listed at the top of its file).

a_i, b_i and a'_i are in standardized token units, (token - mean) / std per number, with the mean and std of the
frozen encoder's tokens kept in the processor (set_token_statistics): the caller passes and gets plain tokens.
pos (N, 3) are the coordinates of the nodes centred and divided by the coordinate scale of the analysis (the same
mu and s as the encoder input; no asinh). They are also inside token B; a core may use them for distances.

A core (CORES) is an nn.Module over the nodes of one analysis:

  needs_mesh                    False: the core works on any subset of the nodes. Training gives it `max_nodes`
                                random nodes (0 = all nodes, in mesh order), inference all nodes in mesh order.
                                True: the core needs the mesh. It always gets ALL nodes in mesh order and the
                                result of `prepare`.
  output_norm                   optional, default True: the wrapper normalizes h (LayerNorm) before W_out.
  settings_from_config(config)  classmethod -> the keyword arguments of __init__ (after width), read from the
                                config; they are saved in the checkpoint, so inference rebuilds the core from them.
  prepare(pos, edges, settings) staticmethod, runs in a DataLoader worker on the CPU. pos (N, 3) float32 numpy,
                                edges (2, E) int64 numpy: the undirected mesh edges, each stored once.
                                -> a flat dict of torch tensors (moved to the device by the caller) or None.
  forward(h, pos, mesh=None)    h (N, width), pos (N, 3), mesh = the dict of prepare -> (N, width).
  forward_batch(h, pos, mesh, sizes)
                                several analyses in one call (training with batch_size > 1, model/stage2.StepBatch):
                                their nodes one after the other, sizes (B,) the node counts (CPU), mesh = join of
                                their meshes -> (sum of sizes, width), the same as forward on each analysis.
  join(meshes, sizes)           staticmethod (needs_mesh): the meshes of several analyses (sizes = their node counts)
                                as the mesh of one graph made of them (node numbers shifted), CPU, in a DataLoader
                                worker; {'_parts': meshes} when they cannot be joined (forward_batch then goes one
                                analysis at a time).
"""
import importlib
import os

import torch
from torch import nn

CORES = {
    'ab_upt': ('model.processors.ab_upt', 'ABUPTCore'),
    'transolver': ('model.processors.transolver', 'TransolverCore'),
    'himgn': ('model.processors.himgn', 'HIMGNCore'),
}


def core_class(name):
    if name not in CORES:
        raise ValueError(f"processor must be one of {', '.join(CORES)}, got {name!r}")
    module, cls = CORES[name]
    return getattr(importlib.import_module(module), cls)


class MeshPreparer:
    """A core's `prepare` as a small picklable object, so DataLoader workers do not carry the model.
    cache_dir (optional): a core with `level_cache` (himgn) keeps what it finds per analysis on disk under
    cache_dir/himgn_levels; a call with key = (file stem, analysis id, node count) uses it, with level_pos = the
    positions in the original frame (array, or a function without arguments called only on a miss)."""
    def __init__(self, name, core_settings, cache_dir=None):
        self.name, self.core_settings, self.cache_dir = name, dict(core_settings), cache_dir
        self._cache = None

    def cache(self):
        cls = core_class(self.name)
        if self.cache_dir and hasattr(cls, 'level_cache'):
            if self._cache is None:
                self._cache = cls.level_cache(os.path.join(self.cache_dir, 'himgn_levels'), self.core_settings)
            return self._cache
        return None

    def join(self, meshes, sizes):
        return core_class(self.name).join(meshes, sizes)

    def __call__(self, pos, edges, key=None, level_pos=None):
        cache = self.cache() if key is not None else None
        if cache is None:
            return core_class(self.name).prepare(pos, edges, self.core_settings)
        return core_class(self.name).prepare(pos, edges, self.core_settings, cache=cache, key=key, level_pos=level_pos)


class Processor(nn.Module):
    def __init__(self, name, d, width, core_settings):
        super().__init__()
        self.settings = dict(name=name, d=d, width=width, core_settings=dict(core_settings))
        self.name, self.core_settings = name, dict(core_settings)
        self.in_a, self.in_b = nn.Linear(d, width), nn.Linear(d, width, bias=False)
        self.core = core_class(name)(width, **core_settings)
        self.norm = nn.LayerNorm(width) if getattr(self.core, 'output_norm', True) else nn.Identity()
        self.out = nn.Linear(width, d)
        for key in ('a_mean', 'b_mean'):
            self.register_buffer(key, torch.zeros(d))
        for key in ('a_std', 'b_std'):
            self.register_buffer(key, torch.ones(d))

    @staticmethod
    def from_config(config, d):
        cls = core_class(config['processor'])
        return Processor(config['processor'], d, config['processor_width'], cls.settings_from_config(config))

    @property
    def needs_mesh(self):
        return self.core.needs_mesh

    def preparer(self, cache_dir=None):
        """prepare(pos, edges[, key, level_pos]) -> what the core needs of the mesh (CPU tensors); None for a core
        without mesh. cache_dir: see MeshPreparer."""
        return MeshPreparer(self.name, self.core_settings, cache_dir) if self.needs_mesh else None

    def prepare(self, pos, edges):
        return MeshPreparer(self.name, self.core_settings)(pos, edges)

    def set_token_statistics(self, a_mean, a_std, b_mean, b_std):
        """Mean and std per token number of the frozen encoder's tokens A and B (d,). A std below 1e-3 of the largest
        one counts as that floor, so a number that hardly varies is not blown up."""
        for key, value in (('a_mean', a_mean), ('b_mean', b_mean)):
            getattr(self, key).copy_(value)
        for key, value in (('a_std', a_std), ('b_std', b_std)):
            getattr(self, key).copy_(value.clamp(min=1e-3 * float(value.max())))

    def forward(self, a, b, pos, mesh=None, sizes=None):
        """a, b (N, d) tokens of the frozen encoder, pos (N, 3) -> token A' (N, d) for the frozen decoder.
        sizes (B,) given: the N nodes are B analyses one after the other (the core's forward_batch)."""
        h = self.in_a((a - self.a_mean) / self.a_std) + self.in_b((b - self.b_mean) / self.b_std)
        if sizes is not None and len(sizes) > 1:
            h = self.core.forward_batch(h, pos, mesh, sizes)
        else:
            h = self.core(h, pos, mesh)
        return self.a_mean + self.a_std * self.out(self.norm(h))
