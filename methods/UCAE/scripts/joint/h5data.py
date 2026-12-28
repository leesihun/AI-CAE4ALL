"""Channel samples read directly from the AI-CAE4ALL structural .h5 files (no pickle cache).

Train = the main file of each dataset, validation = its _infer file. The arrays a dataset needs are read into RAM once
at start-up; increments n -> n+1 are cut from the trajectories on the fly.

Leak guard (2026-12-22): a group of the main file whose nodal_data array is byte-identical (SHA-256) to a group of the
_infer file, or to an earlier group of the main file, is dropped from training. ex9 needs it: all 87 _infer
trajectories are copies of main groups 13..99 (the raw Geo-FNO file repeats them), and 12 more main groups are
repeated, so that 801 of the 900 main trajectories are used. The other six datasets have no such copies.
  python h5data.py audit [src]     prints the copies of every dataset

Channel specification (SI units; NaN = channel has no value at that node, i.e. B = 0):

  ex1  static thermoelastic, 2D, 100 samples (HI-MGN paper ex1)
       Part No. 0 inclusion, 1 matrix, 2 left edge (u = 0), 3 right edge (heat flux 100 W/m^2)
       in : part_id (0 inclusion, 1 matrix)  fixed (Part 2)  q_flux 100 at Part 3   [state none / next]
            E 1 Pa, nu 0.3 (both), k_cond / alpha_th: inclusion = material B (10, 1e-4), matrix = A (1, 1e-5)
       out: u_x, u_y, von_mises (next)            mm -> m, MPa -> Pa
  ex2  3D nonlinear contact, 50 trajectories x 50 steps (HI-MGN paper ex2)
       Part No. 0 indenter, 1 foundation, 2 foundation bottom (fixed), 3 indenter top (u_y = -3.2 (t+1) mm)
       in : part_id (0 indenter, 1 foundation)  fixed (Part 2)  E (indenter 100 Pa, foundation 1 Pa)  nu 0.3
            u, von_mises (cur)  ubar_x/y/z at Part 3 (next)
       out: u_x, u_y, u_z, von_mises (next)       step a -> a+1, a = -1 (rest) .. 48
  ex5  deforming plate (MeshGraphNets), 100 x 400 steps
       in : fixed (node_type 3)  u, von_mises (cur)  ubar at actuator nodes (node_type 1, next)
       out: u, von_mises (next)
  ex6  flag_simple (MeshGraphNets cloth), 100 x 401 steps, second order in time
       in : u (prev), u (cur), ubar at handle nodes (node_type 3, next)
       out: u (next)
  ex8  elasticity, 1000 samples: out von_mises (next)
  ex9  plasticity, 801 x 20 steps after the leak guard (900 in the file): in die_profile, u_x, u_y (cur);
       out u_x, u_y (next)
  ex10 DeepJEB bracket, 1697 samples: in fixed (bolt bore, type 1), F_z = 35.6 kN / n_ear at lug ears (type 2, next)
       out u_x, u_y, u_z, von_mises (next)        mm -> m, MPa -> Pa
"""
import hashlib
import time
from functools import partial
import numpy as np
import h5py

import data as D
from data import rms_scale

SRC = "C:/Users/Lee/Desktop/Huni/AI-CAE4ALL/dataset/deterministic/"
FILES = {"ex1": "ex1_static_thermoelastic", "ex2": "ex2_dynamic_contact", "ex5": "ex5_deforming_plate",
         "ex6": "ex6_flag_simple", "ex8": "ex8_elasticity", "ex9": "ex9_plasticity", "ex10": "ex10_deepjeb_ver"}
ALL = list(FILES)
# name vocabulary: the ids of preprocess.VOCAB are kept, new names appended
VOCAB = ["u_x", "u_y", "u_z", "von_mises", "part_id", "fixed", "ubar_x", "ubar_y", "ubar_z", "F_z", "die_profile",
         "t_x", "t_y", "E", "nu", "s_xx", "s_xy", "s_yy", "q_flux", "k_cond", "alpha_th"]
NID = {n: i for i, n in enumerate(VOCAB)}
CUR, NEXT, NONE, PREV = 0, 1, 2, 3
N_STATES = 4
STATE_TXT = {CUR: "(cur)", NEXT: "(next)", NONE: "", PREV: "(prev)"}
IN, OUT = 0, 1
UXYZ = ["u_x", "u_y", "u_z"]
UBAR = ["ubar_x", "ubar_y", "ubar_z"]


def nanwhere(mask, v):
    out = np.full(mask.shape, np.nan, np.float32)
    out[mask] = v[mask] if np.ndim(v) else v
    return out


def sample(ds, coords, cols):
    """cols: list of (name, state, role, values (N,))  ->  sample dict used by data.Data.item."""
    vals = np.stack([c[3] for c in cols], 1).astype(np.float32)
    s = dict(ds=ds, coords=coords.astype(np.float32), vals=vals, names=np.array([NID[c[0]] for c in cols]),
             states=np.array([c[1] for c in cols]), role=np.array([c[2] for c in cols]))
    st = [rms_scale(vals[:, k]) for k in range(vals.shape[1])]
    s["s_true"] = np.array([a for a, _ in st])
    s["z_true"] = np.array([b for _, b in st])
    return s


def keys_of(f):
    return sorted(f["data"].keys(), key=lambda k: int(k) if k.isdigit() else k)


class Guard:
    """Leak guard over the nodal_data arrays of a file. drop=False (validation file): records the SHA-256 of every
    group. drop=True (training file): a group that is in `seen` (the validation file) or was already read is dropped."""
    def __init__(self, seen=(), drop=True):
        self.val, self.own, self.drop = set(seen), set(), drop
        self.in_val, self.repeated = [], []

    def keep(self, key, nd):
        h = hashlib.sha256(np.ascontiguousarray(nd)).hexdigest()
        if self.drop and h in self.val:
            self.in_val.append(key)
            return False
        if self.drop and h in self.own:
            self.repeated.append(key)
            return False
        self.own.add(h)
        return True


def groups(f, guard=None):
    """(key, nodal_data) of every group of the file that the guard keeps."""
    for k in keys_of(f):
        nd = f["data"][k]["nodal_data"][()]
        if guard is None or guard.keep(k, nd):
            yield k, nd


# --------------------------------------------------------------------------------------------- items
class Static:
    """One sample per h5 group (static analyses)."""
    def __init__(self, samples):
        self.s = samples

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        return self.s[int(i)]


class Steps:
    """Increments cut from trajectories on the fly. pairs[i] = (trajectory, step a); build(traj, a) -> sample.
    build is a module-level function, so that the object can be pickled for DataLoader workers (Windows spawn)."""
    def __init__(self, trajs, pairs, build):
        self.t, self.pairs, self.build = trajs, pairs, build

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        j, a = self.pairs[int(i)]
        return self.build(self.t[j], a)


# -------------------------------------------------------------------------------------------- readers
def ex1(f, guard=None):
    out = []
    for _, nd in groups(f, guard):
        nd = nd[:, 0, :]                                           # (8, N)
        part = nd[7]
        inc = part == 0                                            # inclusion = material B, matrix (+ edges) = A
        pid = np.where(inc, 0.0, 1.0).astype(np.float32)
        one = np.ones(len(part), np.float32)
        out.append(sample("ex1", nd[0:3].T / 1000.0, [
            ("part_id", NONE, IN, pid), ("fixed", NONE, IN, (part == 2).astype(np.float32)),
            ("E", NONE, IN, one * 1.0), ("nu", NONE, IN, one * 0.3),
            ("k_cond", NONE, IN, np.where(inc, 10.0, 1.0).astype(np.float32)),
            ("alpha_th", NONE, IN, np.where(inc, 1e-4, 1e-5).astype(np.float32)),
            ("q_flux", NEXT, IN, nanwhere(part == 3, np.float32(100.0))),
            ("u_x", NEXT, OUT, nd[3] / 1000.0), ("u_y", NEXT, OUT, nd[4] / 1000.0),
            ("von_mises", NEXT, OUT, nd[6] * 1e6)]))
    return Static(out)


def build_ex2(t, a):
    b = a + 1
    part, N = t["part"], len(t["part"])
    u0 = t["u"][a] if a >= 0 else np.zeros((N, 3), np.float32)          # a = -1: undeformed rest state
    vm0 = t["vm"][a] if a >= 0 else np.zeros(N, np.float32)
    top = part == 3
    ind = (part == 0) | (part == 3)                                       # indenter E 100 Pa, foundation E 1 Pa
    cols = [("part_id", NONE, IN, np.where(ind, 0.0, 1.0).astype(np.float32)),
            ("fixed", NONE, IN, (part == 2).astype(np.float32)),
            ("E", NONE, IN, np.where(ind, 100.0, 1.0).astype(np.float32)),
            ("nu", NONE, IN, np.full(N, 0.3, np.float32))]
    cols += [(UXYZ[c], CUR, IN, u0[:, c]) for c in range(3)] + [("von_mises", CUR, IN, vm0)]
    cols += [(UBAR[c], NEXT, IN, nanwhere(top, t["u"][b][:, c])) for c in range(3)]
    cols += [(UXYZ[c], NEXT, OUT, t["u"][b][:, c]) for c in range(3)] + [("von_mises", NEXT, OUT, t["vm"][b])]
    return sample("ex2", t["x"], cols)


def ex2(f, guard=None):
    trajs = []
    for _, g in groups(f, guard):
        x = g[0:3, 0, :].T / 1000.0
        part = g[7, 0, :].copy()
        u = np.ascontiguousarray(g[3:6].transpose(1, 2, 0)) / np.float32(1000.0)   # (T, N, 3) m
        vm = g[6] * np.float32(1e6)                                                 # (T, N) Pa
        trajs.append(dict(x=x.astype(np.float32), part=part, u=u.astype(np.float32), vm=vm.astype(np.float32)))
    T = trajs[0]["u"].shape[0]
    return Steps(trajs, [(j, a) for j in range(len(trajs)) for a in range(-1, T - 1)], build_ex2)


def build_ex5(t, a, stride=1):
    b = a + stride
    act = t["nt"] == 1
    cols = [("fixed", NONE, IN, (t["nt"] == 3).astype(np.float32))]
    cols += [(UXYZ[c], CUR, IN, t["u"][a][:, c]) for c in range(3)] + [("von_mises", CUR, IN, t["vm"][a])]
    cols += [(UBAR[c], NEXT, IN, nanwhere(act, t["u"][b][:, c])) for c in range(3)]
    cols += [(UXYZ[c], NEXT, OUT, t["u"][b][:, c]) for c in range(3)] + [("von_mises", NEXT, OUT, t["vm"][b])]
    return sample("ex5", t["x"], cols)


def ex5(f, guard=None, stride=1):
    trajs = []
    for _, nd in groups(f, guard):                                   # (8, T, N) SI
        trajs.append(dict(x=nd[0:3, 0].T.copy(), nt=nd[7, 0].copy(),
                          u=np.ascontiguousarray(nd[3:6].transpose(1, 2, 0)), vm=nd[6].copy()))
    T = trajs[0]["u"].shape[0]
    return Steps(trajs, [(j, a) for j in range(len(trajs)) for a in range(T - stride)], partial(build_ex5, stride=stride))


def build_ex6(t, a):
    h = t["nt"] == 3                                                 # handle nodes: prescribed position
    cols = [(UXYZ[c], PREV, IN, t["u"][a - 1][:, c]) for c in range(3)]
    cols += [(UXYZ[c], CUR, IN, t["u"][a][:, c]) for c in range(3)]
    cols += [(UBAR[c], NEXT, IN, nanwhere(h, t["u"][a + 1][:, c])) for c in range(3)]
    cols += [(UXYZ[c], NEXT, OUT, t["u"][a + 1][:, c]) for c in range(3)]
    return sample("ex6", t["x"], cols)


def ex6(f, guard=None):
    trajs = []
    for _, nd in groups(f, guard):                                   # (7, T, N)
        trajs.append(dict(x=nd[0:3, 0].T.copy(), nt=nd[6, 0].copy(),
                          u=np.ascontiguousarray(nd[3:6].transpose(1, 2, 0))))
    T = trajs[0]["u"].shape[0]
    return Steps(trajs, [(j, a) for j in range(len(trajs)) for a in range(1, T - 1)], build_ex6)


def ex8(f, guard=None):
    out = []
    for _, nd in groups(f, guard):
        nd = nd[:, 0, :]
        out.append(sample("ex8", nd[0:3].T, [("von_mises", NEXT, OUT, nd[3])]))
    return Static(out)


def build_ex9(t, a):
    cols = [("die_profile", NONE, IN, t["die"]),
            ("u_x", CUR, IN, t["u"][a][:, 0]), ("u_y", CUR, IN, t["u"][a][:, 1]),
            ("u_x", NEXT, OUT, t["u"][a + 1][:, 0]), ("u_y", NEXT, OUT, t["u"][a + 1][:, 1])]
    return sample("ex9", t["x"], cols)


def ex9(f, guard=None):
    trajs = []
    for _, nd in groups(f, guard):                                   # (7, T, N)
        trajs.append(dict(x=nd[0:3, 0].T.copy(), die=nd[6, 0].copy(), u=np.ascontiguousarray(nd[3:5].transpose(1, 2, 0))))
    T = trajs[0]["u"].shape[0]
    return Steps(trajs, [(j, a) for j in range(len(trajs)) for a in range(T - 1)], build_ex9)


def ex10(f, guard=None):
    out = []
    for _, nd in groups(f, guard):
        nd = nd[:, 0, :]
        nt = nd[7]
        ear = nt == 2
        fz = nanwhere(ear, np.float32(35600.0 / max(ear.sum(), 1)))  # 35.6 kN vertical, shared by the ear nodes
        cols = [("fixed", NONE, IN, (nt == 1).astype(np.float32)), ("F_z", NEXT, IN, fz)]
        cols += [(UXYZ[c], NEXT, OUT, nd[3 + c] / 1000.0) for c in range(3)] + [("von_mises", NEXT, OUT, nd[6] * 1e6)]
        out.append(sample("ex10", nd[0:3].T / 1000.0, cols))
    return Static(out)


READERS = dict(ex1=ex1, ex2=ex2, ex5=ex5, ex6=ex6, ex8=ex8, ex9=ex9, ex10=ex10)


def val_hashes(fn):
    """SHA-256 of every nodal_data array of a validation file."""
    g = Guard(drop=False)
    with h5py.File(fn, "r") as f:
        for _ in groups(f, g):
            pass
    return g.own


class H5Data(D.Data):
    """Same interface as data.Data (ds, names, item, batch); split = 'main' (training) or 'infer' (validation).
    guard=True: the leak guard drops the copies of validation groups and the repeated groups from 'main';
    self.dropped[name] lists their keys."""
    def __init__(self, datasets, split, src=SRC, guard=True):
        self.ds, self.dropped = {}, {}
        for name in datasets:
            fn = src + FILES[name] + ("_infer" if split == "infer" else "") + ".h5"
            t0 = time.time()
            g = None
            if split == "main" and guard:
                g = Guard(val_hashes(src + FILES[name] + "_infer.h5"))
            with h5py.File(fn, "r") as f:
                self.ds[name] = READERS[name](f, g)
            msg = ""
            if g is not None:
                self.dropped[name] = dict(in_validation=g.in_val, repeated=g.repeated)
                if g.in_val or g.repeated:
                    msg = f"  leak guard: dropped {len(g.in_val)} copies of validation groups, {len(g.repeated)} repeated"
            print(f"  {split:5s} {name:5s} {len(self.ds[name]):6d} items  {time.time() - t0:.0f}s{msg}", flush=True)
        self.names = list(self.ds)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "audit":                 # copies between and within the two files
        src = sys.argv[2] if len(sys.argv) > 2 else SRC
        for name in ALL:
            g = Guard(val_hashes(src + FILES[name] + "_infer.h5"))
            with h5py.File(src + FILES[name] + ".h5", "r") as f:
                n = sum(1 for _ in groups(f, g))
            print(f"{name}: validation {len(g.val)}, main kept {n}, copies of validation {len(g.in_val)} "
                  f"{g.in_val[:6]}, repeated {len(g.repeated)} {g.repeated[:6]}", flush=True)
        sys.exit()
    src = sys.argv[1] if len(sys.argv) > 1 else SRC                  # quick check of every reader
    for split in ["infer"]:
        d = H5Data(ALL, split, src)
        for n, items in d.ds.items():
            s = items[len(items) // 2]
            txt = ", ".join(f"{VOCAB[a]}{STATE_TXT[int(b)]}" for a, b in zip(s["names"], s["states"]))
            print(f"{n}: N={len(s['coords'])} K={s['vals'].shape[1]} [{txt}] s={np.array2string(s['s_true'], precision=2)}")
