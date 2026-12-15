"""Evaluation autoencoder for generated fields (r19 metrics, 2026-12-14). Plain torch, no PyG.

One frozen graph autoencoder per dataset, trained on the TRAINING-set FE results only:
  encoder  field + node statics -> MeshGraphNets-style message passing -> global mean+max
           pooling over the nodes (graph readout) -> MLP -> z (latent, 8)
  decoder  z copied to every node, concatenated with the node statics (coordinates,
           conditions, node type) -> message passing -> per-node MLP -> field
Regional latent (regions K > 0): K anchor nodes by farthest-point sampling; the encoder pools each anchor's
region (nodes nearest to it) into its own z_k (latent per region), the decoder gives every node the
inverse-distance blend of its 3 nearest anchors' z_k. z = [z_1 .. z_K] flattened (K * latent).
A single global z cannot place seed-dependent patterns (Shell buckling): with it the AE learned only the
shape-mean field (12-14 diagnosis).
Encoder and decoder have the same depth (8 message-passing layers, h = 128).
Scores built on it (eval_ae.py): reconstruction error of each generated field relative to the
FE results, and the Frechet distance between the z of generated fields and of FE results.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

# ------------------------------------------------------------------ datasets
# rows of nodal_data[:, 0, :]; groups = one geometry/case (fixed mesh, statics and conditions),
# group of a sample = id // per.
SPECS = {
    "eflow": dict(train="ex4_ellipseflow.h5", infer="ex4_ellipseflow_infer.h5", per_train=1000, per_infer=1000,
                  pos=[0, 1], field=[3, 4, 5], cond=[6], type_row=7, n_types=3, states=5, epochs=15),
    "shell": dict(train="ex3_shell_buckling.h5", infer="ex3_shell_buckling_infer.h5", per_train=64, per_infer=256,
                  pos=[0, 1, 2], field=[3, 4, 5], cond=[6, 7], type_row=8, n_types=3, states=8, epochs=20),
    "wing": dict(train="ex5_wing.h5", infer="ex5_wing_infer.h5", per_train=1000, per_infer=10000,
                 pos=[0, 1, 2], field=[3], cond=[4, 5, 6], type_row=None, n_types=0, states=8, epochs=20),
}


def n_static(spec):
    return len(spec["pos"]) + len(spec["cond"]) + spec["n_types"]


def edge_in(spec):
    return len(spec["pos"]) + 1


def sym_edges(edge):
    """symmetric unique edge list without self loops."""
    e = np.concatenate([edge, edge[::-1]], 1)
    e = np.unique(e, axis=1)
    return e[:, e[0] != e[1]].astype(np.int64)


def norm_stats(groups, spec):
    """centre and one isotropic scale for the coordinates, mean/sd per condition row (training groups)."""
    pos = np.concatenate([g["nodal"][spec["pos"]].T for g in groups])
    c = pos.mean(0)
    s = float(np.sqrt(((pos - c) ** 2).sum(1).mean() / pos.shape[1]))
    out = dict(pos_c=c.astype(np.float32), pos_s=s)
    if spec["cond"]:
        cond = np.concatenate([g["nodal"][spec["cond"]].T for g in groups])
        sd = cond.std(0)
        out.update(cond_m=cond.mean(0).astype(np.float32), cond_s=np.where(sd > 1e-8, sd, 1.0).astype(np.float32))
    return out


def regions(pos, k):
    """anchors by farthest-point sampling (start: the node farthest from the centroid, so the result does
    not depend on node order) -> dict(region [N] nearest anchor, nn [N, 3] nearest anchors, w [N, 3])."""
    d = ((pos - pos.mean(0)) ** 2).sum(1)
    idx = [int(np.argmax(d))]
    dmin = ((pos - pos[idx[0]]) ** 2).sum(1)
    for _ in range(k - 1):
        idx.append(int(np.argmax(dmin)))
        dmin = np.minimum(dmin, ((pos - pos[idx[-1]]) ** 2).sum(1))
    da = np.sqrt(((pos[:, None, :] - pos[idx][None]) ** 2).sum(-1))          # [N, K]
    m = min(3, k)
    nn3 = np.argsort(da, 1)[:, :m]
    w = 1.0 / (np.take_along_axis(da, nn3, 1) + 1e-6)
    return dict(k=k, region=nn3[:, 0].astype(np.int64), nn=nn3.astype(np.int64),
                w=(w / w.sum(1, keepdims=True)).astype(np.float32))


def statics(nodal, edge, spec, st, k=0):
    """nodal [rows, N] (one state; statics are the same for every state of a group) ->
    static [N, S], edges [2, E], efeat [E, dim+1], regions (k > 0) or None."""
    pos = (nodal[spec["pos"]].T - st["pos_c"]) / st["pos_s"]
    parts = [pos]
    if spec["cond"]:
        parts.append((nodal[spec["cond"]].T - st["cond_m"]) / st["cond_s"])
    if spec["type_row"] is not None:
        nt = np.clip(np.rint(nodal[spec["type_row"]]).astype(int), 0, spec["n_types"] - 1)
        parts.append(np.eye(spec["n_types"], dtype=np.float32)[nt])
    e = sym_edges(edge)
    d = pos[e[1]] - pos[e[0]]
    ef = np.concatenate([d, np.linalg.norm(d, axis=1, keepdims=True)], 1)
    return np.concatenate(parts, 1).astype(np.float32), e, ef.astype(np.float32), (regions(pos, k) if k else None)


def group_ids(f, per):
    """{group: [sample ids]} of an h5 file."""
    out = {}
    for k in f["data"].keys():
        i = int(k)
        out.setdefault(i // per, []).append(i)
    return {g: sorted(v) for g, v in out.items()}


# ------------------------------------------------------------------ model
def mlp(i, h, o, layers=2, norm=True):
    mods, d = [], i
    for _ in range(layers - 1):
        mods += [nn.Linear(d, h), nn.SiLU()]
        d = h
    mods.append(nn.Linear(d, o))
    if norm:
        mods.append(nn.LayerNorm(o))
    return nn.Sequential(*mods)


class MP(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.edge = mlp(3 * h, h, h)
        self.node = mlp(2 * h, h, h)

    def forward(self, x, e, src, dst):
        m = self.edge(torch.cat([x[src], x[dst], e], -1))
        agg = torch.zeros_like(x).index_add_(0, dst, m)
        return x + self.node(torch.cat([x, agg], -1)), e + m


class GNN(nn.Module):
    def __init__(self, nin, h, layers, edge_in):
        super().__init__()
        self.enc = mlp(nin, h, h)
        self.eenc = mlp(edge_in, h, h)
        self.layers = nn.ModuleList(MP(h) for _ in range(layers))
        self.ckpt = False   # recompute each layer in backward: memory ~ one layer instead of all

    def forward(self, xin, ein, src, dst):
        x, e = self.enc(xin), self.eenc(ein)
        for l in self.layers:
            if self.ckpt and self.training:
                x, e = checkpoint(l, x, e, src, dst, use_reentrant=False)
            else:
                x, e = l(x, e, src, dst)
        return x


def pool(x, batch, n_graphs):
    """global graph readout: mean and max over the nodes of each graph (float32)."""
    x = x.float()
    cnt = torch.zeros(n_graphs, device=x.device).index_add_(0, batch, torch.ones_like(batch, dtype=x.dtype))
    mean = torch.zeros(n_graphs, x.shape[1], device=x.device).index_add_(0, batch, x) / cnt[:, None]
    mx = torch.full((n_graphs, x.shape[1]), -1e9, device=x.device).scatter_reduce(
        0, batch[:, None].expand_as(x), x, "amax")
    return torch.cat([mean, mx], -1)


class FieldAE(nn.Module):
    def __init__(self, n_field, n_static, edge_in, latent=8, h=128, enc_layers=8, dec_layers=8, regions=0):
        super().__init__()
        self.regions = regions
        self.state = GNN(n_field + n_static, h, enc_layers, edge_in)
        self.to_z = mlp(2 * h, h, latent, norm=False)
        self.dec = GNN(n_static + latent, h, dec_layers, edge_in)
        self.out = mlp(h, h, n_field, norm=False)
        self.latent = latent

    def encode(self, field, static, ein, src, dst, batch, n, reg=None):
        h = self.state(torch.cat([field, static], -1), ein, src, dst)
        if self.regions:   # one z per anchor region -> [n, K * latent]
            return self.to_z(pool(h, reg["region"], n * self.regions)).reshape(n, -1)
        return self.to_z(pool(h, batch, n))

    def decode(self, z, static, ein, src, dst, batch, reg=None):
        if self.regions:   # blend of the 3 nearest anchors' z_k
            zr = z.reshape(-1, self.latent)
            zn = (zr[reg["nn"]] * reg["w"][..., None]).sum(1)
        else:
            zn = z[batch]   # z broadcast
        h = self.dec(torch.cat([static, zn.to(static.dtype)], -1), ein, src, dst)
        return self.out(h)

    def forward(self, field, static, ein, src, dst, batch, n, reg=None):
        z = self.encode(field, static, ein, src, dst, batch, n, reg)
        return self.decode(z, static, ein, src, dst, batch, reg), z


def build(ck, spec):
    m = FieldAE(len(spec["field"]), n_static(spec), edge_in(spec), **ck["cfg"])
    m.load_state_dict(ck["model"])
    return m


def collate(items, device):
    """items: (field [N, F] normalized or None, static [N, S], edges [2, E], efeat [E, D], regions or None)
    -> batched tensors (f, s, ef, src, dst, batch, n, reg); reg indexes anchors globally (graph * K + k)."""
    fs, ss, src, dst, es, bs, rr, nn_, ww = [], [], [], [], [], [], [], [], []
    off = 0
    for i, (f, s, e, ef, rg) in enumerate(items):
        fs.append(f); ss.append(s); es.append(ef)
        src.append(e[0] + off); dst.append(e[1] + off)
        bs.append(np.full(len(s), i))
        if rg is not None:
            K = rg["k"]
            rr.append(rg["region"] + i * K); nn_.append(rg["nn"] + i * K); ww.append(rg["w"])
        off += len(s)
    t = lambda a, dt=torch.float32: torch.from_numpy(np.concatenate(a)).to(device=device, dtype=dt)
    reg = dict(region=t(rr, torch.long), nn=t(nn_, torch.long), w=t(ww)) if rr else None
    return (t(fs) if fs[0] is not None else None, t(ss), t(es), t(src, torch.long), t(dst, torch.long),
            t(bs, torch.long), len(items), reg)


def node_batches(order, n_nodes, budget):
    """consecutive items of `order` until the node budget (a graph larger than the budget goes alone)."""
    out, cur, tot = [], [], 0
    for k in order:
        if cur and tot + n_nodes[k] > budget:
            out.append(cur); cur, tot = [], 0
        cur.append(k); tot += n_nodes[k]
    if cur:
        out.append(cur)
    return out
