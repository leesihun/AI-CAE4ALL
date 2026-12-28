"""MuonAdamW and SOAP: one optimizer object (one state_dict, one scaler.step) for joint_train.py."""
import torch


def split_params(model):
    """Hidden matrices -> True; embeddings, vectors, output layers (one row) -> False."""
    emb = {id(m.weight) for m in model.modules() if isinstance(m, torch.nn.Embedding)}
    mats, rest = [], []
    for p in model.parameters():
        (mats if p.ndim == 2 and min(p.shape) > 8 and id(p) not in emb and id(p) != id(getattr(model, "pool_q", None)) else rest).append(p)
    return mats, rest


class MuonAdamW(torch.optim.Optimizer):
    """Muon (orthogonalised momentum) for the hidden matrices, AdamW for the rest. The step of a matrix is scaled by
    0.2 sqrt(max(rows, columns)), so its entries change as much as under AdamW and the same learning rate fits both."""
    def __init__(self, model, lr, weight_decay=0.01, momentum=0.95, betas=(0.9, 0.999), eps=1e-8, ns=5):
        mats, rest = split_params(model)
        super().__init__([dict(params=mats, muon=True), dict(params=rest, muon=False)],
                         dict(lr=lr, weight_decay=weight_decay, momentum=momentum, betas=betas, eps=eps, ns=ns))

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            ps = [p for p in g["params"] if p.grad is not None]
            if g["muon"]:
                by = {}
                for p in ps:
                    by.setdefault(tuple(p.shape), []).append(p)
                for shape, q in by.items():                          # one batched Newton-Schulz per shape
                    for p in q:
                        if "m" not in self.state[p]:
                            self.state[p]["m"] = torch.zeros_like(p)
                    m = [self.state[p]["m"] for p in q]
                    torch._foreach_lerp_(m, [p.grad for p in q], 1 - g["momentum"])
                    x = torch.stack([p.grad.lerp(a, g["momentum"]) for p, a in zip(q, m)]).float()     # Nesterov
                    tall = shape[0] > shape[1]
                    x = x.mT if tall else x
                    x = x / x.flatten(1).norm(dim=1).clamp(min=1e-20)[:, None, None]
                    for _ in range(g["ns"]):
                        s = x @ x.mT
                        x = 3.4445 * x + (-4.7750 * s + 2.0315 * s @ s) @ x
                    x = x.mT if tall else x
                    f = -g["lr"] * 0.2 * max(shape) ** 0.5
                    torch._foreach_mul_(q, 1 - g["lr"] * g["weight_decay"])
                    torch._foreach_add_(q, list(x.unbind(0)), alpha=f)
            else:
                b1, b2 = g["betas"]
                for p in ps:
                    s = self.state[p]
                    if not s:
                        s["t"], s["m"], s["v"] = 0, torch.zeros_like(p), torch.zeros_like(p)
                    s["t"] += 1
                    s["m"].lerp_(p.grad, 1 - b1); s["v"].lerp_(p.grad ** 2, 1 - b2)
                    p.mul_(1 - g["lr"] * g["weight_decay"])
                    p.addcdiv_(s["m"], (s["v"] / (1 - b2 ** s["t"])).sqrt_().add_(g["eps"]), value=-g["lr"] / (1 - b1 ** s["t"]))


class SOAP(torch.optim.Optimizer):
    """Adam in the slowly updated eigenbasis of the gradient covariances (Vyas et al. 2024), hidden matrices only."""
    def __init__(self, model, lr, weight_decay=0.01, betas=(0.95, 0.95), eps=1e-8, freq=10):
        mats, rest = split_params(model)
        super().__init__([dict(params=mats, soap=True), dict(params=rest, soap=False)],
                         dict(lr=lr, weight_decay=weight_decay, betas=betas, eps=eps, freq=freq))

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                s, d = self.state[p], p.grad
                if not s:
                    s.update(t=0, m=torch.zeros_like(p), v=torch.zeros_like(p))
                    if g["soap"]:
                        s["L"], s["R"] = d @ d.T, d.T @ d
                        s["Ql"], s["Qr"] = (torch.linalg.eigh(a.double())[1].flip(-1).to(p.dtype) for a in (s["L"], s["R"]))
                        continue                                      # first step only builds the basis
                s["t"] += 1
                s["m"].lerp_(d, 1 - b1)
                r = (lambda a: s["Ql"].T @ a @ s["Qr"]) if g["soap"] else (lambda a: a)
                s["v"].lerp_(r(d) ** 2, 1 - b2)
                u = r(s["m"]) / ((s["v"] / (1 - b2 ** s["t"])).sqrt() + g["eps"])
                u = s["Ql"] @ u @ s["Qr"].T if g["soap"] else u
                p.mul_(1 - g["lr"] * g["weight_decay"]).add_(u, alpha=-g["lr"] / (1 - b1 ** s["t"]))
                if g["soap"]:
                    s["L"].lerp_(d @ d.T, 1 - b2); s["R"].lerp_(d.T @ d, 1 - b2)
                    if s["t"] % g["freq"] == 0:
                        for G, Q, dim in ((s["L"], "Ql", 0), (s["R"], "Qr", 1)):
                            e = torch.einsum("ij,ij->j", s[Q], G @ s[Q])
                            o = e.argsort(descending=True)
                            s["v"] = s["v"].index_select(dim, o)
                            s[Q] = torch.linalg.qr(G @ s[Q][:, o])[0]
