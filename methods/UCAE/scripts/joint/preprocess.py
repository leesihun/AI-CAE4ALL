"""Convert the structural datasets of AI-CAE4ALL/dataset/deterministic into channel samples.

A sample is a dict:
  ds      dataset name
  coords  (N, 3) float32, SI where the unit is known
  vals    (N, K) float32, NaN where a channel has no value (B = 0)
  names   (K,) int   canonical name ids (NAMES)
  states  (K,) int   0 cur, 1 next, 2 none
  role    (K,) int   0 input, 1 response (hidden in the forward task)
Output: one pickle per dataset in CACHE, with 'train' and 'test' lists (split by sample/trajectory, seed 0).
"""
import os, sys, pickle, time
import numpy as np
import h5py

SRC = "C:/Users/Lee/Desktop/Huni/AI-CAE4ALL/dataset/deterministic/"
CACHE = "D:/ucae_cache/"
NAMES = ["u_x", "u_y", "u_z", "von_mises", "part_id", "fixed", "ubar_x", "ubar_y", "ubar_z", "F_z", "die_profile"]
EXTRA = ["t_x", "t_y", "E", "nu", "s_xx", "s_xy", "s_yy"]       # added for OLBC (appended: old ids unchanged)
VOCAB = NAMES + EXTRA
NID = {n: i for i, n in enumerate(VOCAB)}
CUR, NEXT, NONE = 0, 1, 2
IN, OUT = 0, 1


def split(n, frac=0.1):
    rng = np.random.default_rng(0)
    p = rng.permutation(n)
    nt = max(1, int(round(n * frac)))
    return set(p[:-nt].tolist()), set(p[-nt:].tolist())


def make(ds, coords, cols):
    """cols: list of (name, state, role, values (N,))"""
    vals = np.stack([c[3] for c in cols], 1).astype(np.float32)
    return dict(ds=ds, coords=coords.astype(np.float32), vals=vals,
                names=np.array([NID[c[0]] for c in cols]), states=np.array([c[1] for c in cols]),
                role=np.array([c[2] for c in cols]))


def nanwhere(mask, v):
    out = np.full(mask.shape, np.nan, np.float32)
    out[mask] = v[mask] if np.ndim(v) else v
    return out


def ex1():
    out = {"train": [], "test": []}
    with h5py.File(SRC + "ex1_static_thermoelastic.h5") as f:
        keys = sorted(f["data"].keys(), key=int)
        tr, te = split(len(keys))
        for j, k in enumerate(keys):
            nd = f["data"][k]["nodal_data"][:, 0, :]          # (8, N)
            xyz = nd[0:3].T / 1000.0                         # mm -> m
            ux, uy = nd[3] / 1000.0, nd[4] / 1000.0          # mm -> m
            vm = nd[6] * 1e6                                 # labelled MPa -> Pa
            part = nd[7]
            fixed = ((nd[3] == 0) & (nd[4] == 0)).astype(np.float32)
            s = make("ex1_thermoelastic", xyz, [
                ("part_id", NONE, IN, part), ("fixed", NONE, IN, fixed),
                ("u_x", NEXT, OUT, ux), ("u_y", NEXT, OUT, uy), ("von_mises", NEXT, OUT, vm)])
            out["train" if j in tr else "test"].append(s)
    return out


def ex5(stride=10):
    out = {"train": [], "test": []}
    with h5py.File(SRC + "ex5_deforming_plate.h5") as f:
        keys = sorted(f["data"].keys())
        tr, te = split(len(keys))
        for j, k in enumerate(keys):
            nd = f["data"][k]["nodal_data"][()]              # (8, T, N), SI
            xyz = nd[0:3, 0].T
            nt = nd[7, 0]
            act, fix = nt == 1, nt == 3
            T = nd.shape[1]
            steps = list(range(0, T, stride))
            for a, b in zip(steps[:-1], steps[1:]):
                cols = [("fixed", NONE, IN, fix.astype(np.float32))]
                for c, nm in enumerate(["u_x", "u_y", "u_z"]):
                    cols.append((nm, CUR, IN, nd[3 + c, a]))
                cols.append(("von_mises", CUR, IN, nd[6, a]))
                for c, nm in enumerate(["ubar_x", "ubar_y", "ubar_z"]):
                    cols.append((nm, NEXT, IN, nanwhere(act, nd[3 + c, b])))
                for c, nm in enumerate(["u_x", "u_y", "u_z"]):
                    cols.append((nm, NEXT, OUT, nd[3 + c, b]))
                cols.append(("von_mises", NEXT, OUT, nd[6, b]))
                out["train" if j in tr else "test"].append(make("ex5_deforming_plate", xyz, cols))
    return out


def ex8():
    out = {"train": [], "test": []}
    with h5py.File(SRC + "ex8_elasticity.h5") as f:
        keys = sorted(f["data"].keys())
        tr, te = split(len(keys))
        for j, k in enumerate(keys):
            nd = f["data"][k]["nodal_data"][:, 0, :]
            s = make("ex8_elasticity", nd[0:3].T, [("von_mises", NEXT, OUT, nd[3])])
            out["train" if j in tr else "test"].append(s)
    return out


def ex9():
    out = {"train": [], "test": []}
    with h5py.File(SRC + "ex9_plasticity.h5") as f:
        keys = sorted(f["data"].keys())
        tr, te = split(len(keys))
        for j, k in enumerate(keys):
            nd = f["data"][k]["nodal_data"][()]              # (7, 20, N)
            xyz = nd[0:3, 0].T
            for a in range(nd.shape[1] - 1):
                b = a + 1
                cols = [("die_profile", NONE, IN, nd[6, 0]),
                        ("u_x", CUR, IN, nd[3, a]), ("u_y", CUR, IN, nd[4, a]),
                        ("u_x", NEXT, OUT, nd[3, b]), ("u_y", NEXT, OUT, nd[4, b])]
                out["train" if j in tr else "test"].append(make("ex9_plasticity", xyz, cols))
    return out


def ex10():
    out = {"train": [], "test": []}
    with h5py.File(SRC + "ex10_deepjeb_ver.h5") as f:
        keys = sorted(f["data"].keys())
        tr, te = split(len(keys))
        for j, k in enumerate(keys):
            nd = f["data"][k]["nodal_data"][:, 0, :]
            xyz = nd[0:3].T / 1000.0
            nt = nd[7]
            ear = nt == 2
            fz = nanwhere(ear, np.float32(35600.0 / max(ear.sum(), 1)))   # 35.6 kN vertical, shared by the ear nodes
            cols = [("fixed", NONE, IN, (nt == 1).astype(np.float32)), ("F_z", NEXT, IN, fz)]
            for c, nm in enumerate(["u_x", "u_y", "u_z"]):
                cols.append((nm, NEXT, OUT, nd[3 + c] / 1000.0))
            cols.append(("von_mises", NEXT, OUT, nd[6] * 1e6))
            out["train" if j in tr else "test"].append(make("ex10_deepjeb", xyz, cols))
    return out


if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    todo = sys.argv[1:] or ["ex1", "ex5", "ex8", "ex9", "ex10"]
    for name in todo:
        t0 = time.time()
        d = globals()[name]()
        with open(CACHE + name + ".pkl", "wb") as fh:
            pickle.dump(d, fh, protocol=4)
        s = d["train"][0]
        print(f"{name}: train {len(d['train'])} test {len(d['test'])}  N0={len(s['coords'])} K={s['vals'].shape[1]}  "
              f"{time.time() - t0:.0f}s", flush=True)
