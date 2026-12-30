"""Batching: all tables of one kind (A or B) of a batch, flattened to node rows for the channel attention.

Nodes are the batch dimension of the channel attention: one row = one node of one table, its channels on a padded
channel axis with a mask (row_mask = Boolean B). Nodes without any value in a table are skipped for that table.
Every channel of every table gets one global channel index (ch_*), used for the channel vector c_k, for the decoder's
channel mean over I_k and for the loss.

Fixed shapes (`pad`, for use_cudagraphs): the channel list is padded to tables x channel width with dummy channels
that no slot uses and whose ch_weight is 0, so they count in no mean (and the channel axis to a multiple of PAD_K, with
masked slots as the padding that is always there; PAD_K 1 keeps it). Same loss and gradients. The channel list is the
size that changes every batch (Deformed-ABC v2, 60 batches of 16: 57 shape sets unpadded, 3 padded: node rows and
widths hardly change), so a CUDA graph recorded once per shape is replayed almost every step.
"""
from dataclasses import dataclass, fields

import numpy as np
import torch


@dataclass
class Pack:
    ch_name: torch.Tensor       # (C,) long  closed-name index j(k) of every channel
    ch_vbar: torch.Tensor       # (C,) float mean input vbar_k
    ch_ell: torch.Tensor        # (C,) float scale input ell_k
    ch_table: torch.Tensor      # (C,) long  table of the channel (0 ... T-1)
    table_sample: torch.Tensor   # (T,) long  sample of the table
    row_ch: torch.Tensor        # (R, Kmax) long  global channel index of every slot (padding: 0, masked)
    row_v: torch.Tensor          # (R, Kmax) float normalized values v_ik (0 where masked)
    row_mask: torch.Tensor       # (R, Kmax) bool  B_ik (False = no value or padding)
    row_table: torch.Tensor      # (R,) long  table of the row
    row_node: torch.Tensor       # (R,) long  node index of the row within its table
    ch_weight: torch.Tensor = None   # (C,) float 1 = channel, 0 = dummy channel of a padded pack; None = no dummies

    @property
    def n_tables(self):
        return len(self.table_sample)

    @property
    def n_rows(self):
        return self.row_v.shape[0]

    def to(self, device, non_blocking=False):
        return Pack(**{f.name: _opt(getattr(self, f.name), lambda x: x.to(device, non_blocking=non_blocking))
                       for f in fields(self)})

    def pin_memory(self):
        """Called by the DataLoader with pin_memory=True (faster, asynchronous copies to the GPU)."""
        return Pack(**{f.name: _opt(getattr(self, f.name), lambda x: x.pin_memory()) for f in fields(self)})

    def rows(self, start, stop):
        """The rows start ... stop-1 (channel tensors unchanged); used to run the encoder in chunks."""
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        for name in ("row_ch", "row_v", "row_mask", "row_table", "row_node"):
            out[name] = out[name][start:stop]
        return Pack(**out)

    def take(self, index):
        """The rows `index` (long tensor, any order; channel tensors unchanged): a random part of the rows."""
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        for name in ("row_ch", "row_v", "row_mask", "row_table", "row_node"):
            out[name] = out[name][index]
        return Pack(**out)


PAD_K = 1      # pad: the channel axis to a multiple of this (1: kept; 8 cost +30 % on 17 channels -> 24)


def _opt(x, f):
    return None if x is None else f(x)


def make_pack(tables, table_sample=None, pad=False):
    """tables: list of Normalized (one kind, A or B). table_sample: sample index of every table (default 0, 1, ...).
    pad: fixed shapes (module docstring)."""
    T = len(tables)
    table_sample = np.arange(T) if table_sample is None else np.asarray(table_sample)
    kmax = max(t.K for t in tables)
    if pad:
        kmax = -(-kmax // PAD_K) * PAD_K
    keeps = [t.B.any(1) for t in tables]
    R = int(sum(k.sum() for k in keeps))
    row_ch = np.zeros((R, kmax), np.int64)
    row_v = np.zeros((R, kmax), np.float32)
    row_mask = np.zeros((R, kmax), bool)
    row_table = np.zeros(R, np.int64)
    row_node = np.zeros(R, np.int64)
    names, vbar, ell, ch_table = [], [], [], []
    r = c = 0
    for t, (tab, keep) in enumerate(zip(tables, keeps)):
        n, K = int(keep.sum()), tab.K
        nodes = np.flatnonzero(keep)
        row_ch[r:r + n, :K] = c + np.arange(K)
        row_v[r:r + n, :K] = np.where(tab.B[nodes], tab.v[nodes], 0.0)
        row_mask[r:r + n, :K] = tab.B[nodes]
        row_table[r:r + n] = t
        row_node[r:r + n] = nodes
        names.append(tab.names)
        vbar.append(tab.vbar)
        ell.append(tab.ell)
        ch_table.append(np.full(K, t))
        r += n
        c += K
    weight = None
    if pad:                                    # dummy channels up to T x kmax: name 0, mean 0, scale 0, weight 0
        extra = T * kmax - c
        names.append(np.zeros(extra, np.int64))
        vbar.append(np.zeros(extra))
        ell.append(np.zeros(extra))
        ch_table.append(np.zeros(extra, np.int64))
        weight = torch.from_numpy(np.r_[np.ones(c), np.zeros(extra)].astype(np.float32))
    cat = np.concatenate
    return Pack(torch.from_numpy(cat(names).astype(np.int64)), torch.from_numpy(cat(vbar).astype(np.float32)),
                torch.from_numpy(cat(ell).astype(np.float32)), torch.from_numpy(cat(ch_table).astype(np.int64)),
                torch.from_numpy(table_sample.astype(np.int64)), torch.from_numpy(row_ch), torch.from_numpy(row_v),
                torch.from_numpy(row_mask), torch.from_numpy(row_table), torch.from_numpy(row_node), weight)


def merge_packs(packs):
    """One pack of the tables of several packs, in order (stage 2: the tables of several analyses in one encoder or
    decoder call). Channel and table numbers are shifted, table_sample numbers the packs 0 ... P-1, the channel axis
    is padded to the widest pack with masked slots (the padding make_pack also has). Unpadded packs only (no dummy
    channels, ch_weight None). The same rows and channels as the packs one by one: the channel attention and every
    mean over a channel's nodes are per row and per channel, so nothing mixes between the packs."""
    if any(p.ch_weight is not None for p in packs):
        raise ValueError('merge_packs takes packs without dummy channels (make_pack pad False)')
    kmax = max(p.row_v.shape[1] for p in packs)

    def wide(x, fill):
        k = x.shape[1]
        return x if k == kmax else torch.cat([x, x.new_full((x.shape[0], kmax - k), fill)], 1)

    out = {n: [] for n in ('ch_name', 'ch_vbar', 'ch_ell', 'ch_table', 'table_sample', 'row_ch', 'row_v', 'row_mask',
                           'row_table', 'row_node')}
    c = t = 0
    for i, p in enumerate(packs):
        out['ch_name'].append(p.ch_name)
        out['ch_vbar'].append(p.ch_vbar)
        out['ch_ell'].append(p.ch_ell)
        out['ch_table'].append(p.ch_table + t)
        out['table_sample'].append(torch.full_like(p.table_sample, i))
        width = torch.bincount(p.ch_table, minlength=p.n_tables)[p.row_table]       # channels of the row's table
        inside = torch.arange(p.row_ch.shape[1], device=width.device)[None, :] < width[:, None]   # past them: 0
        out['row_ch'].append(wide(p.row_ch + c * inside, 0))
        out['row_v'].append(wide(p.row_v, 0.0))
        out['row_mask'].append(wide(p.row_mask, False))
        out['row_table'].append(p.row_table + t)
        out['row_node'].append(p.row_node)
        c += len(p.ch_name)
        t += p.n_tables
    return Pack(**{n: torch.cat(v) for n, v in out.items()})


@dataclass
class Batch:
    """S samples: pack_a holds their tables A, pack_b their tables B. With subset_pair also pack_s, a subset view of
    every table A (same nodes, fewer channels), and pair_slot (R_s, Kmax_s): for every slot of pack_s the flat index
    into pack_a's (R, Kmax) arrays of the same node and channel (0 at padding)."""
    pack_a: Pack
    pack_b: Pack
    n_samples: int
    pack_s: Pack = None
    pair_slot: torch.Tensor = None

    def to(self, device, non_blocking=False):
        return Batch(self.pack_a.to(device, non_blocking), self.pack_b.to(device, non_blocking), self.n_samples,
                     None if self.pack_s is None else self.pack_s.to(device, non_blocking),
                     None if self.pair_slot is None else self.pair_slot.to(device, non_blocking=non_blocking))

    def pin_memory(self):
        return Batch(self.pack_a.pin_memory(), self.pack_b.pin_memory(), self.n_samples,
                     None if self.pack_s is None else self.pack_s.pin_memory(),
                     None if self.pair_slot is None else self.pair_slot.pin_memory())


def pair_slots(full_tables, sub_tables, pack_full, pack_sub):
    """(R_s, Kmax_s) long: flat index into pack_full's (R, Kmax) of the same node and channel as every slot of pack_sub.
    Every subset table has a subset of the channels of its full table (same nodes, same statistics)."""
    kmax = pack_full.row_v.shape[1]
    out = np.zeros(tuple(pack_sub.row_v.shape), np.int64)
    rt_f, rn_f = pack_full.row_table.numpy(), pack_full.row_node.numpy()
    rt_s, rn_s = pack_sub.row_table.numpy(), pack_sub.row_node.numpy()
    for t, (full, sub) in enumerate(zip(full_tables, sub_tables)):
        row_of = np.full(full.N, -1, np.int64)
        mine = rt_f == t
        row_of[rn_f[mine]] = np.flatnonzero(mine)
        position = {int(j): k for k, j in enumerate(full.names)}
        slot = np.array([position[int(j)] for j in sub.names], np.int64)
        rows_s = np.flatnonzero(rt_s == t)
        rows_f = row_of[rn_s[rows_s]]
        assert (rows_f >= 0).all(), "a node of the subset view is missing in the full view"
        out[rows_s, :sub.K] = rows_f[:, None] * kmax + slot[None, :]
    return torch.from_numpy(out)


def make_batch(samples, pad=False):
    """samples: list of (Normalized table A, Normalized table B) or, with subset_pair, of
    (table A, table B, subset view of table A). pad: fixed shapes (module docstring)."""
    pack_a, pack_b = make_pack([s[0] for s in samples], pad=pad), make_pack([s[1] for s in samples], pad=pad)
    if len(samples[0]) == 2:
        return Batch(pack_a, pack_b, len(samples))
    full, subs = [s[0] for s in samples], [s[2] for s in samples]
    pack_s = make_pack(subs, pad=pad)
    return Batch(pack_a, pack_b, len(samples), pack_s, pair_slots(full, subs, pack_a, pack_s))
