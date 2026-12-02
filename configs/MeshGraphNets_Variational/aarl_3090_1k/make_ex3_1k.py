"""ex3 at ~1k nodes: keep a sub-lattice of the FE nodes, no interpolation, no new FE.

The Radioss meshes are structured quad lattices on the cylinder (attrs node_order
'analytic==lattice'): node = i_theta * nz + i_z, edges are the lattice edges with the
theta direction periodic. Every draw of a shape shares the mesh. We keep n_theta_c x nz_c
of the FE nodes (both clamped rings included, spacing as square as the shape allows),
copy their FE values unchanged, and rebuild the lattice edges. Labels, draws, conditions
and split groups are untouched.

    python make_ex3_1k.py SRC.h5 DST.h5 [target_nodes=1024]
"""
import sys

import h5py
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
TARGET = int(sys.argv[3]) if len(sys.argv) > 3 else 1024


def plan(nd):
    """Pick the kept lattice indices for one shape's mesh."""
    x, y, z = nd[0], nd[1], nd[2]
    N = nd.shape[1]
    nz = int(np.flatnonzero(np.diff(z) < 0)[0]) + 1          # z restarts at the next theta column
    nth = N // nz
    assert nz * nth == N, (nz, nth, N)
    zz = z.reshape(nth, nz); th = np.arctan2(y, x).reshape(nth, nz)
    assert np.allclose(zz, zz[:1], atol=1e-4), "z not shared across columns"
    assert np.allclose(th, th[:, :1], atol=1e-5), "theta not shared along a column"
    R = float(np.median(np.hypot(x, y))); L = float(z.max() - z.min())
    nz_c = int(round(np.sqrt(TARGET * L / (2 * np.pi * R))))
    nth_c = int(round(TARGET / nz_c))
    iz = np.unique(np.round(np.linspace(0, nz - 1, nz_c)).astype(int))
    it = np.unique(np.round(np.arange(nth_c) * nth / nth_c).astype(int))
    keep = (it[:, None] * nz + iz[None, :]).ravel()          # lattice order kept: i_theta * nz_c + i_z
    a, b = len(it), len(iz)
    idx = np.arange(a * b).reshape(a, b)
    e_z = np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()])
    e_t = np.stack([idx.ravel(), np.roll(idx, -1, axis=0).ravel()])
    edges = np.concatenate([e_z, e_t], 1).astype(np.int64)
    info = dict(n_theta=a, n_z=b, n_theta_fine=nth, n_z_fine=nz,
                ds=2 * np.pi * R / a, dz=L / (b - 1), R=R, L=L, N_fine=N)
    return keep, edges, info


def check_fine_edges(edges_f, nth, nz):
    """The source mesh must be exactly the lattice we assume."""
    idx = np.arange(nth * nz).reshape(nth, nz)
    ref = {tuple(sorted(p)) for p in zip(idx[:, :-1].ravel(), idx[:, 1:].ravel())}
    ref |= {tuple(sorted(p)) for p in zip(idx.ravel(), np.roll(idx, -1, axis=0).ravel())}
    got = {tuple(sorted(p)) for p in edges_f.T.tolist()}
    assert got == ref, f"fine mesh is not the assumed lattice ({len(got)} vs {len(ref)} edges)"


with h5py.File(src, "r") as fs, h5py.File(dst, "w") as fd:
    for k, v in fs.attrs.items():
        fd.attrs[k] = v
    fd.attrs["contents"] = str(fs.attrs.get("contents", "")) + \
        f" | COARSENED: sub-lattice of the FE nodes, ~{TARGET} nodes per shape, values copied (no interpolation)"
    fd.attrs["coarsened_from"] = src.replace("\\", "/").split("/")[-1]
    for grp in ("latent", "metadata"):
        if grp in fs:
            fs.copy(fs[grp], fd, name=grp)
    gd = fd.create_group("data")
    keys = sorted(fs["data"].keys(), key=int)
    cache = {}
    log = []
    for n, k in enumerate(keys):
        g = fs["data"][k]
        nd = g["nodal_data"][...]
        sh = str(g["metadata"].attrs.get("shape_idx", g.attrs.get("shape_idx")))
        if sh not in cache:
            keep, edges, info = plan(nd[:, 0, :])
            check_fine_edges(g["mesh_edge"][...], info["n_theta_fine"], info["n_z_fine"])
            cache[sh] = (keep, edges, info, nd[0:3, 0, :].copy())
            log.append((sh, info))
        keep, edges, info, ref = cache[sh]
        assert np.array_equal(nd[0:3, 0, :], ref), f"sample {k}: mesh differs from its shape's first draw"
        o = gd.create_group(k)
        for a, v in g.attrs.items():
            o.attrs[a] = v
        o.attrs["n_nodes"] = len(keep)
        o.attrs["n_elements"] = info["n_theta"] * (info["n_z"] - 1)
        o.attrs["n_nodes_fine"] = info["N_fine"]
        o.create_dataset("nodal_data", data=nd[:, :, keep], compression="gzip", compression_opts=4)
        o.create_dataset("mesh_edge", data=edges, compression="gzip", compression_opts=4)
        m = o.create_group("metadata")
        for a, v in g["metadata"].attrs.items():
            m.attrs[a] = v
        if n % 1000 == 0:
            print(f"{n}/{len(keys)}", flush=True)

ns = np.array([i["n_theta"] * i["n_z"] for _, i in log])
asp = np.array([i["ds"] / i["dz"] for _, i in log])
h = np.array([max(i["ds"], i["dz"]) for _, i in log])
print(f"shapes {len(log)}: nodes min/med/max {ns.min()}/{int(np.median(ns))}/{ns.max()}, "
      f"element aspect ds/dz {asp.min():.2f}..{asp.max():.2f}, element size {h.min():.1f}..{h.max():.1f} mm")
