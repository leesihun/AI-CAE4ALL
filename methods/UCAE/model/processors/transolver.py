"""Transolver-3 core: the Physics-Attention block stack of methods/Transolver (model/blocks.py and
model/physics_attention.py, kernel `slice_space`, the one of every transolver3 config), ported for one analysis per
call. Parameter names are the original's: the state_dict of its `blocks` (without ln_3 and head of the last block,
which are the wrapper's LN and output layer) loads into `TransolverCore.blocks` as it is.

  every block (pre-LN; x_n = LN(h_n), C = width, H heads of size D = C / H, M slices per head):
    w_nhm = softmax_m([S (X_h x_n + b_h) + c]_m / T_h)                     node n -> slice m of head h     (N, H, M)
    z_hm  = (F_h sum_n w_nhm x_n + f_h sum_n w_nhm) / (sum_n w_nhm + 1e-5) slice tokens                    (H, M, D)
    z'_h  = softmax(Q z_h (K z_h)^T / sqrt(D)) V z_h                       attention among the M slices    (H, M, D)
    h_n  <- h_n + O [sum_m w_nhm z'_hm]_(h = 1..H) + o                     back to the nodes, the same w   (N, C)
    h_n  <- h_n + W2 GELU(W1 LN(h_n) + b1) + b2

X_h, b_h and F_h, f_h: the D rows of head h of in_project_x and in_project_fx. S, c: in_project_slice (one for all
heads, orthogonal at the start). Q, K, V: to_q, to_k, to_v (one for all heads, no bias). O, o: to_out. T_h:
temperature, starts at 0.5 and is held in [0.1, 5]. Every other weight starts as in the original (truncated normal,
std 0.02, biases 0).
The nodes talk to each other only through the H M slice tokens: time and memory per block grow with N H M, there is
no N x N term, so all nodes of a mesh fit in one call without tiles (measured 2026-12-28, width 256, 8 layers,
8 heads x 64 slices: 4e4 nodes without gradients 0.4 GiB, a training step on 6144 nodes 0.6 GiB).

A slice token is a ratio of two sums over the nodes of the call. A random subset of the nodes gives nearly the tokens
of all nodes (a ratio estimator: close for many nodes, not exact), so training on `train_nodes` random nodes and
inference on all nodes is the original's amortized training with the same nodes as cache and as query stream.
Unlike the AB-UPT core, the output of a node does depend on which other nodes are in the call.

The blocks of the original do not see positions: they enter only its embedding MLP([p | features]), which is the
method's encoder. Here the frozen UCAE encoder stands in its place, so the positions reach the blocks through
token B alone and `pos` is not read (until 2026-12-28 a position MLP of this core added them a second time).
Not ported: embedding MLP, placeholder and output head (the wrapper has them), the `naive` kernel, tiles
(chunk_size), gradient checkpointing, the two-stream forwards (amortized training, decoupled inference), node
shards, dropout (0 in every config).

Several analyses per call (forward_batch, training with batch_size > 1): padded to (B, N_max, C); the slice weights
of the padding are set to 0, so every analysis has its own slice tokens, as in a call of its own.
"""
import torch
import torch.nn.functional as F
from torch import nn

from model.processors.batching import pad, pad_index, unpad

EPS = 1e-5                                          # in the denominator of a slice token
T_START, T_MIN, T_MAX = 0.5, 0.1, 5.0               # temperature T_h of the slice softmax


class PhysicsAttention(nn.Module):
    def __init__(self, width, heads, slices):
        super().__init__()
        self.heads, self.slices = heads, slices
        d = width // heads
        self.in_project_x, self.in_project_fx = nn.Linear(width, width), nn.Linear(width, width)
        self.in_project_slice = nn.Linear(d, slices)
        self.to_q, self.to_k, self.to_v = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.to_out = nn.Linear(width, width)
        self.temperature = nn.Parameter(torch.full((1, heads, 1, 1), T_START))

    def forward(self, x):
        """x (N, C), LN'd -> (N, C). Always 32-bit (the original's `_stable`): the softmax over the slices and
        the sums over 1e4 nodes are not safe in bf16."""
        H, M, C = self.heads, self.slices, x.shape[1]
        D = C // H
        with torch.autocast(x.device.type, enabled=False):
            x = x.to(self.to_out.weight.dtype)
            # in_project_x, in_project_slice and 1 / T_h as ONE map C -> H M: it does not depend on the nodes
            s = self.in_project_slice.weight                                                    # (M, D)
            t = self.temperature.clamp(T_MIN, T_MAX).view(H, 1, 1)
            fw = s @ self.in_project_x.weight.view(H, D, C) / t                                 # (H, M, C)
            fb = (self.in_project_x.bias.view(H, D) @ s.T + self.in_project_slice.bias) / t[:, 0]       # (H, M)
            w = F.linear(x, fw.flatten(0, 1), fb.flatten()).view(-1, H, M).softmax(-1).flatten(1)       # (N, H M)
            # slice tokens: sum the nodes first, then in_project_fx; its bias counts once per unit of slice mass
            mass = w.sum(0).view(H, M, 1)
            z = (w.T @ x).view(H, M, C) @ self.in_project_fx.weight.view(H, D, C).transpose(1, 2)
            z = (z + mass * self.in_project_fx.bias.view(H, 1, D)) / (mass + EPS)               # (H, M, D)
            z = (self.to_q(z) @ self.to_k(z).transpose(1, 2) * D ** -0.5).softmax(-1) @ self.to_v(z)
            # back to the nodes: to_out on the M tokens of every head, then one (N, H M) x (H M, C) product
            z = z @ self.to_out.weight.view(C, H, D).permute(1, 2, 0)                           # (H, M, C)
            return w @ z.flatten(0, 1) + self.to_out.bias

    def forward_padded(self, x, mask=None):
        """x (B, N, C), LN'd, mask (B, N) bool (False = padding) or None -> (B, N, C): forward on every analysis
        (the padding gets slice weight 0, so it adds nothing to the slice tokens; its own output is not used)."""
        H, M, C = self.heads, self.slices, x.shape[-1]
        D = C // H
        B, N = x.shape[:2]
        with torch.autocast(x.device.type, enabled=False):
            x = x.to(self.to_out.weight.dtype)
            s = self.in_project_slice.weight
            t = self.temperature.clamp(T_MIN, T_MAX).view(H, 1, 1)
            fw = s @ self.in_project_x.weight.view(H, D, C) / t
            fb = (self.in_project_x.bias.view(H, D) @ s.T + self.in_project_slice.bias) / t[:, 0]
            w = F.linear(x, fw.flatten(0, 1), fb.flatten()).view(B, N, H, M).softmax(-1).flatten(2)   # (B, N, H M)
            if mask is not None:
                w = w * mask[..., None].to(w.dtype)
            mass = w.sum(1).view(B, H, M, 1)
            z = (w.transpose(1, 2) @ x).view(B, H, M, C) @ self.in_project_fx.weight.view(H, D, C).transpose(1, 2)
            z = (z + mass * self.in_project_fx.bias.view(H, 1, D)) / (mass + EPS)                   # (B, H, M, D)
            z = (self.to_q(z) @ self.to_k(z).transpose(-1, -2) * D ** -0.5).softmax(-1) @ self.to_v(z)
            z = z @ self.to_out.weight.view(C, H, D).permute(1, 2, 0)                              # (B, H, M, C)
            return w @ z.flatten(1, 2) + self.to_out.bias


class FFN(nn.Module):
    def __init__(self, width, mlp_ratio):
        super().__init__()
        self.linear_pre, self.linear_post = nn.Linear(width, mlp_ratio * width), nn.Linear(mlp_ratio * width, width)

    def forward(self, x):
        return self.linear_post(F.gelu(self.linear_pre(x)))


class TransolverBlock(nn.Module):
    def __init__(self, width, heads, slices, mlp_ratio):
        super().__init__()
        self.ln_1, self.ln_2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attn, self.ffn = PhysicsAttention(width, heads, slices), FFN(width, mlp_ratio)

    def forward(self, h):
        h = h + self.attn(self.ln_1(h))
        return h + self.ffn(self.ln_2(h))

    def forward_padded(self, h, mask=None):
        h = h + self.attn.forward_padded(self.ln_1(h), mask)
        return h + self.ffn(self.ln_2(h))


class TransolverCore(nn.Module):
    needs_mesh = False

    def __init__(self, width, layers=8, heads=8, mlp_ratio=2, slices=64):
        super().__init__()
        if width % heads:
            raise ValueError(f"processor_width {width} is not divisible by processor_heads {heads}")
        if slices < 1:
            raise ValueError(f"transolver_slices must be at least 1, got {slices}")
        self.blocks = nn.ModuleList(TransolverBlock(width, heads, slices, mlp_ratio) for _ in range(layers))
        for m in self.modules():                                        # the start of the original
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for block in self.blocks:                                       # after the pass above, as there
            nn.init.orthogonal_(block.attn.in_project_slice.weight)

    @classmethod
    def settings_from_config(cls, config):
        return dict(layers=config['processor_layers'], heads=config['processor_heads'],
                    mlp_ratio=config['processor_mlp_ratio'], slices=config.get('transolver_slices', 64))

    @staticmethod
    def prepare(pos, edges, settings):
        return None

    def forward(self, h, pos, mesh=None):
        for block in self.blocks:
            h = block(h)
        return h

    def forward_batch(self, h, pos, mesh, sizes):
        flat, n_max, mask = pad_index(sizes, h.device)
        x = pad(h, flat, len(sizes), n_max)
        for block in self.blocks:
            x = block.forward_padded(x, mask)
        return unpad(x, flat)
