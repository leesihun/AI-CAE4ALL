"""joint_hilift_units.py: makes the values of our HiLiftAeroML samples equal to those in Ariadne's h5 files, node by node.

The nodes stay our own random subset. The values differ in three small ways, all corrected here:
1. Unit of pressure. The released maxima of pressure (surface and volume) come out to the last bit when the raw value in
   slug/(in s^2) is multiplied by 6894.76/12 (psi = 6894.76 Pa). Our files use 14.593902937/0.0254, which is 3.9e-7
   smaller (0.04 Pa at 100 kPa). The wall shear stress has the same raw unit and gets the same factor: its three released
   maxima are float32 values that raw * 6894.76/12 can produce, but 14.593902937/0.0254 (wss_y) and 14.5939/0.0254 (wss_z) cannot.
2. Raw values. Our files took pressure and shear stress from a copy that stores cp = (p - Pinf)/Q. With Pinf and Q as
   float32 this formula reproduces the copy bit for bit, and p = Pinf + cp Q gives back the raw float32 value itself.
   With the double constants used before, some values were one float32 step off.
3. Density of the volume. Our files hold P/(R T); the raw file has avg(rho), up to about 1.5e-4 of the value away.
   The command "density" reads avg(rho) for the stored node numbers (raw_row). Unit: the released maximum comes out to
   the last bit with 14.5939/0.0254^3 (raw row 120772200 of geo_LHC138_AoA_22), not with 14.593902937/0.0254^3.

  python -I -X utf8 joint_hilift_units.py units   --src DIR --out DIR [--cases a,b] [--part i/n]   7.5 MB per case (the copy)
  python -I -X utf8 joint_hilift_units.py density --src DIR --out DIR [--cases a,b] [--part i/n]   volume: units, and density where it is
                                                                                              still the one of the gas law
Files of --src are only read. A finished case in --out is skipped, so the same command resumes and repeats failed cases."""
import argparse, glob, json, os, sys, time
import h5py
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import joint_missing_hilift as M

PSI = 6894.76 / 12                                     # slug/(in s^2) to Pa as in Ariadne's files; ours: M.PA
SLUG_IN3 = 14.5939 / 0.0254 ** 3                       # slug/in^3 to kg/m^3 as in Ariadne's files; ours: M.RHO
P32, Q32 = np.float32(M.PINF), np.float32(M.Q)         # constants of the copy: 176.352 and 4.937856


def step(x, s): return np.nextafter(x, np.float32(s * np.inf), dtype="f4")


def solve(guess, ok):
    """The float32 value nearest to guess for which ok() holds; number of values without one, and with more than one."""
    x = guess.astype("f4"); good = ok(x); n = good.astype(int)
    for s in (1, -1):
        c = step(x, s); g = ok(c); n += g; x = np.where(~good & g, c, x); good |= g
    return x, int((~good).sum()), int((n > 1).sum())


def stored(old):
    """The raw values behind our stored ones, which are float32(raw * M.PA): values, number without one, number with more than one."""
    return solve(old.astype("f8") / M.PA, lambda x: (x.astype("f8") * M.PA).astype("f4") == old)


def density(case, rows):
    """avg(rho) of the raw volume file at the given node numbers, file units."""
    url = f"{M.RAW}{case}/volume_{case}.vtu.tgz"; size = M.fetch(url, 0, 1)[1]; p = M.Points(url)
    return M.take(url, M.locate(url, size, "vol", "rho", p.npt, p.extra), p.npt, 1, rows, 1, p.extra)[:, 0, 0], p.npt


def one(src, dst, read):
    with h5py.File(src, "r") as h:
        d = {}; h.visititems(lambda k, o: d.__setitem__(k, o[()]) if isinstance(o, h5py.Dataset) else None); attrs = dict(h.attrs)
    note, case = json.loads(attrs["note"]), os.path.basename(src)[len("hiliftaeroml_"):-3]
    kind = "surface" if "surface/pressure" in d else "volume"
    assert "pressure_unit" not in note, "already converted"
    if note["source"].startswith("copy"):
        w = M.window("surf" if kind == "surface" else "vol", case)
        same = np.all([(w[:, i].astype("f8") * M.INCH).astype("f4") == d[f"geometry/{kind}_points_{c}"] for i, c in enumerate("xyz")], 0)
        c, old = w[:, 3 if kind == "surface" else 6], d[kind + "/pressure"]
        p, none, two = solve(float(P32) + c.astype("f8") * float(Q32), lambda x: (x - P32) / Q32 == c); rep = {"pressure": [int(same.sum()), none, two]}
        if kind == "surface": assert same.all()
        else:                                          # nodes outside the copy's box were read from raw; empty rows are 0
            q, bad, more = stored(old)
            assert not bad_rows(bad, q, old, same), "raw pressure not recovered"; p = np.where(same & (old != 0), p, q)
        assert np.abs(p[old != 0] * M.PA / old[old != 0] - 1).max() < 1e-6 and not none
        d[kind + "/pressure"] = (p.astype("f8") * PSI).astype("f4")
        if kind == "surface":
            for i, x in enumerate("xyz"):
                c = w[:, 4 + i]; t, none, two = solve(c.astype("f8") * float(Q32), lambda v: v / Q32 == c); rep["wss_" + x] = [int(same.sum()), none, two]
                assert not none; d["surface/wall_shear_stress_" + x] = (t.astype("f8") * PSI).astype("f4")
    else:                                              # the few cases that are not in the copy: all nodes were read from raw
        assert note["source"] == "raw", note["source"]; rep = {}
        for k in [kind + "/pressure"] + ["surface/wall_shear_stress_" + x for x in "xyz"] * (kind == "surface"):
            q, none, two = stored(d[k]); rep[k] = [0, none, two]; assert not none, k + " not recovered"
            d[k] = (q.astype("f8") * PSI).astype("f4")
    note["pressure_unit"] = "raw * 6894.76/12"; note["recovered [nodes of the copy, without raw value, with two]"] = rep
    if read and note["density"].startswith("from the gas law"):   # the other cases were read from avg(rho), with Ariadne's unit
        old = d["volume/density"]; r, n = density(case, d["raw_row"]); assert n == note["raw_rows"]
        d["volume/density"] = (r.astype("f8") * SLUG_IN3).astype("f4"); note["density"] = "read from avg(rho), raw * 14.5939/0.0254^3"; ok = old != 0
        dev = np.abs(d["volume/density"][ok] / old[ok].astype("f8") - 1); rep["density was off by, median and largest"] = [float(np.median(dev)), float(dev.max())]
        assert ((d["volume/density"] == 0) == ~ok).all() and dev.max() < .02, f"density does not fit: {dev.max()}"
    with h5py.File(dst + ".part", "w") as h:
        for k, v in d.items(): h[k] = v
        for k, v in attrs.items(): h.attrs[k] = v
        h.attrs["note"] = json.dumps(note)
    os.replace(dst + ".part", dst); return rep


def bad_rows(n, q, old, same):
    """True when a node that does not come from the copy has no raw value that gives back our stored one."""
    return n and bool((((q.astype("f8") * M.PA).astype("f4") != old) & ~same).any())


if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("what", choices=["units", "density"]); q.add_argument("--src", required=True); q.add_argument("--out", required=True)
    q.add_argument("--cases"); q.add_argument("--part", default="0/1"); a = q.parse_args(); assert os.path.abspath(a.src) != os.path.abspath(a.out)
    if os.name == "nt": import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x40)   # idle priority
    os.makedirs(a.out, exist_ok=True); i, m = map(int, a.part.split("/")); bad = []
    f = [f"{a.src}/hiliftaeroml_{c}.h5" for c in a.cases.split(",")] if a.cases else sorted(glob.glob(a.src + "/hiliftaeroml_geo_*.h5"))
    for k, s in enumerate(f[i::m]):
        o = f"{a.out}/{os.path.basename(s)}"; t, b = time.time(), M.NET["bytes"]
        if os.path.exists(o): continue
        try: r = one(s, o, a.what == "density")
        except Exception as e: bad.append(s); print(s, "FAILED", type(e).__name__, e, flush=True); continue
        print(f"{k + 1}/{len(f[i::m])} {os.path.basename(s)} {r} {(M.NET['bytes'] - b) / 1e6:.0f} MB {time.time() - t:.0f} s", flush=True)
    print("failed", bad); raise SystemExit(bool(bad))
