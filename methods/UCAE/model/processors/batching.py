"""Several analyses in one call of a core (forward_batch, training with batch_size > 1): their nodes come one after
the other, (N_total, width), with `sizes` (B,) the node counts on the CPU. A core that mixes nodes (attention, slice
sums) pads them to (B, N_max, width) and masks the padding; a graph core joins the meshes instead.
"""
import torch


def sizes_list(sizes):
    return [int(n) for n in (sizes.tolist() if torch.is_tensor(sizes) else sizes)]


def one_at_a_time(forward, h, pos, sizes, meshes=None):
    """forward(h_b, pos_b, mesh_b) on every analysis, results one after the other (the exact fallback)."""
    out, start = [], 0
    for b, n in enumerate(sizes_list(sizes)):
        out.append(forward(h[start:start + n], pos[start:start + n], None if meshes is None else meshes[b]))
        start += n
    return torch.cat(out)


def pad_index(sizes, device):
    """(flat index into (B * N_max) of every node, N_max, mask (B, N_max) bool or None when no analysis is shorter)."""
    n = sizes_list(sizes)
    n_max = max(n)
    flat = torch.cat([torch.arange(k) + b * n_max for b, k in enumerate(n)]).to(device, non_blocking=True)
    if min(n) == n_max:
        return flat, n_max, None
    mask = torch.arange(n_max)[None, :] < torch.tensor(n)[:, None]
    return flat, n_max, mask.to(device, non_blocking=True)


def pad(x, flat, batch, n_max):
    """(N_total, ...) -> (B, N_max, ...), zeros at the padding."""
    out = x.new_zeros((batch * n_max,) + tuple(x.shape[1:]))
    return out.index_copy(0, flat, x).unflatten(0, (batch, n_max))


def unpad(x, flat):
    """(B, N_max, ...) -> (N_total, ...)."""
    return x.flatten(0, 1)[flat]
