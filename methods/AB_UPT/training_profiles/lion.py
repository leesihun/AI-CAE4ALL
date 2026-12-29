"""Lion optimizer (Chen et al. 2023, "Symbolic Discovery of Optimization Algorithms", arXiv:2302.06675).

The AB-UPT paper trains with Lion. Written from the published update rule:

    c = beta1 * m + (1 - beta1) * g              (interpolation used for the step)
    p = p - lr * (sign(c) + weight_decay * p)    (decoupled weight decay)
    m = beta2 * m + (1 - beta2) * g              (momentum update)

Defaults beta1 = 0.9, beta2 = 0.99 (the Lion paper's). Lion's sign update has a larger norm than Adam's, so its
learning rate is usually 3-10x smaller (and its weight decay 3-10x larger) for the same effect.

The update runs as multi-tensor (torch._foreach_*) operations, one kernel per operation for all weights of the same
device and dtype instead of one per weight: the same arithmetic in the same order as the per-weight loop
(`step_reference`, kept for the test), so the same result; the state (`exp_avg` per weight) is unchanged.
"""

import torch
from torch.optim import Optimizer


class Lion(Optimizer):
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        if lr <= 0:
            raise ValueError(f"Lion: lr must be > 0, got {lr}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"Lion: betas must be in [0, 1), got {betas}")
        super().__init__(params, dict(lr=lr, betas=tuple(betas), weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group['betas']
            lr, wd = group['lr'], group['weight_decay']
            lists = {}                                           # (device, dtype) -> (weights, gradients, momenta)
            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                ps, gs, ms = lists.setdefault((p.device, p.dtype), ([], [], []))
                ps.append(p)
                gs.append(p.grad)
                ms.append(state['exp_avg'])
            for ps, gs, ms in lists.values():
                if wd:
                    torch._foreach_mul_(ps, 1.0 - lr * wd)
                c = torch._foreach_mul(ms, beta1)
                torch._foreach_add_(c, gs, alpha=1.0 - beta1)
                torch._foreach_sign_(c)
                torch._foreach_add_(ps, c, alpha=-lr)
                torch._foreach_mul_(ms, beta2)
                torch._foreach_add_(ms, gs, alpha=1.0 - beta2)
        return loss

    @torch.no_grad()
    def step_reference(self):
        """The same update, one weight at a time (the first implementation; tests compare the two)."""
        for group in self.param_groups:
            beta1, beta2 = group['betas']
            lr, wd = group['lr'], group['weight_decay']
            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                m = state['exp_avg']
                if wd:
                    p.mul_(1.0 - lr * wd)
                p.add_(torch.sign(m.mul(beta1).add_(p.grad, alpha=1.0 - beta1)), alpha=-lr)
                m.mul_(beta2).add_(p.grad, alpha=1.0 - beta2)
