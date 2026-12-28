"""Positional functions of AB-UPT: the Transformer sinusoidal encoding and the RoPE frequencies.

The paper embeds the (scaled) 3D coordinates "using the Transformer positional encoding" and uses rotary embeddings
(RoPE, Su et al.) in every attention block, both kept in fp32. Both use the base 10000 of Vaswani et al. (2017):

  sincos_embed   value v, D = 2 * half channels per value: sin(v w_k) for k = 0 .. half - 1, then cos(v w_k),
                 w_k = 10000^(-2k / D) = 10000^(-k / half)
  RoPE           per axis m channel pairs, angle = coordinate * w_k with w_k = 10000^(-k / m)

so the frequencies assume coordinates of order 10^3 (the paper scales every coordinate to [0, 1000]; here the model
multiplies the normalized coordinates by `coordinate_scale`, default 1000). Both were checked against the reference
implementation with its trained weights (README, "Verification").
"""
import torch
import torch.nn.functional as F

TRANSFORMER_BASE = 10000.0


def transformer_frequencies(count, device=None):
    """w_k = 1 / 10000^(2k / (2 count)), k = 0 .. count - 1 (fp32), written as in the Transformer formula (reciprocal of
    the power) so the rounded values are the ones of the reference implementation: at coordinates of order 10^3 an
    ulp in w_0 moves the angle by ~1e-4. Computed on the CPU (CUDA's pow may round differently), then moved."""
    two_k = torch.arange(0, 2 * count, 2, dtype=torch.float32)
    return (1.0 / TRANSFORMER_BASE ** (two_k / (2 * count))).to(device)


def rope_frequencies(head_dim):
    """RoPE frequencies for 3D positions: m = head_dim // 6 pairs per axis (so 6 m <= head_dim channels turn)."""
    m = head_dim // 6
    if m < 1:
        raise ValueError(f"heads of size {head_dim} are too small for 3D rotary embeddings (need >= 6)")
    return transformer_frequencies(m)


def sincos_embed(values, dim):
    """values (N, A) -> (N, dim): the Transformer sinusoidal encoding of each of the A scalars.

    Layout (the layout of the reference AB-UPT implementation, so its weights map one to one): per value a block of
    half = dim // (2 A) sines followed by the half cosines of the same frequencies,
        [value 0: sin w_0 .. sin w_{half-1}, cos w_0 .. cos w_{half-1} | value 1: ... | ...],
    zero-padded at the end to `dim` when 2 A half < dim. Always computed in fp32.
    """
    n_values = values.shape[1]
    half = dim // (2 * n_values)
    if half < 1:
        raise ValueError(f"cannot embed {n_values} values in {dim} channels")
    with torch.autocast(device_type=values.device.type, enabled=False):
        angle = values.float()[:, :, None] * transformer_frequencies(half, values.device)   # (N, A, half)
        emb = torch.cat([angle.sin(), angle.cos()], -1).flatten(1)                         # (N, 2 A half)
    pad = dim - emb.shape[1]
    return F.pad(emb, (0, pad)) if pad else emb
