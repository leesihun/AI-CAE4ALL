"""HiLiftAeroML surface and volume for the joint set, without downloading the 22 TB of raw archives.

Ariadne reads the first 262,144 valid rows of its OWN shuffled h5 files. Those files are not public, so the
exact rows cannot be rebuilt. This script makes the closest substitute: same cases, same fields, same units,
same number of points, same region of space, but another uniform random subset of the nodes. It writes small h5
files in Ariadne's source layout (attr point_order = "shuffled"), so Ariadne's own h5_schema converter reads them.

Two public sources, anonymous access:
  copy : ayz2/hiliftaeroml_processed. Rows are shuffled, so the first rows are a uniform subset (7.5 MB / case).
         Surface: x y z cp cf. Volume: x y z u cp, inside a box that holds 99.9 % of the points. No rho, no T.
         - Points outside the box (about 290 of 262,144 per case) are added from the raw file: Ariadne keeps the whole
           domain of +-623 m, and without them it would shrink to about 100 m.
         - Zero-filled placeholder rows of the raw file have cp = -35.7 in the copy: set back to 0, so the reader drops them.
  raw  : nvidia/HiLiftAeroML, one .vtu inside each .tgz. gzip has no seek, but a deflate block can be entered
         in the middle. For float arrays the unknown 32 KB window clears after about 30 KB. Each array starts
         with its byte length (8 bytes, known; boundary files count these 8 bytes too), which
         gives the exact row number. So only the wanted arrays are read, not the 70 GB of cell data in between.

  python -I -X utf8 joint_missing_hilift.py surf  --out DIR [--cases a,b]          copy; raw if not in the copy
  python -I -X utf8 joint_missing_hilift.py vol   --out DIR --gas [--cases a,b]    copy + raw points and T; density = P / (R T)
  python -I -X utf8 joint_missing_hilift.py vol   --out DIR [--cases a,b]          the same, density read too (0.7 GB more per case)
  python -I -X utf8 joint_missing_hilift.py vol   ... --raw                        all six fields from raw (5.2 GB per case)
  python -I -X utf8 joint_missing_hilift.py stats --out DIR --config weights/config.json       compare with released stats
  python -I -X utf8 joint_missing_hilift.py shards --data hiliftaeroml_vol --out DIR [--joint DIR]   Ariadne's converter
The 620 cases follow from Ariadne's registry (500 / 20 / 100, seed 0). Nothing raw is stored: a case is one h5 of
7.5 MB (surface) or 11.7 MB (volume). A finished case is skipped, so the same command resumes and also repeats failed
cases. --part i/n splits the cases over processes or machines. A cut connection is reopened.
"""
import argparse, ctypes as C, http.client, json, os, struct, time, urllib.error, urllib.request, zlib
os.environ.setdefault("OMP_NUM_THREADS", "1")
from xml.etree import ElementTree
import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HF = "https://huggingface.co/datasets/"
RAW = HF + "nvidia/HiLiftAeroML/resolve/bbec30bcfc6103309c1375c5228b3ad0a586bfaf/"
COPY = HF + "ayz2/hiliftaeroml_processed/resolve/6dad35fe0f50acf21430192957c0a40e654cbeec/"
ROWS = 262144 + 4096                                   # what Ariadne's reader asks for
Q, PINF = 4.937856, 4.937856 / (0.5 * 1.4 * 0.2 ** 2)  # slug/(in s^2)
SLUG, INCH = 14.593902937, 0.0254
PA, RHO, KEL = SLUG / INCH, SLUG / INCH ** 3, 5 / 9    # to Pa, kg/m^3, K
RHO_READ = 14.5939 / INCH ** 3                         # avg(rho) to kg/m^3 as in Ariadne's files (their maximum comes out to the last bit)
GAS = 247189.226                                       # P / (rho T) in file units, median of 9,619 nodes; spread 1.5e-4 at most
NET = {"bytes": 0}
HOT = [(288.754654 + s * 31.692771 * 1.27735512) * 1.8 for s in (-1, 1)]    # T of the released |z| maximum, file units
FOUND = []                                             # raw rows with that value: such a row is one of Ariadne's points


# ---------- network ----------
def fetch(url, a, n, tries=8):
    """n bytes from offset a; returns (bytes, file size)."""
    for t in range(tries):
        try:
            r = urllib.request.Request(url, headers={"User-Agent": "python", "Range": f"bytes={a}-{a + n - 1}"})
            with urllib.request.urlopen(r, timeout=60) as x:
                b = x.read(); size = int(x.headers["Content-Range"].split("/")[1])
            assert len(b) == min(n, size - a), "short read"
            NET["bytes"] += len(b); return b, size
        except urllib.error.HTTPError as e:
            if e.code == 404: raise FileNotFoundError(url)
            err = e
        except Exception as e:
            err = e
        time.sleep(min(60, 2 ** t))
    raise err


def pieces(url, a, chunk=4 << 20):
    """Compressed bytes from offset a on, chunk by chunk, over one long request; reopened after an error."""
    size, fails = None, 0
    while size is None or a < size:
        try:
            q = urllib.request.Request(url, headers={"User-Agent": "python", "Range": f"bytes={a}-"})
            with urllib.request.urlopen(q, timeout=60) as x:
                size = int(x.headers["Content-Range"].split("/")[1])
                while b := x.read(chunk): a += len(b); NET["bytes"] += len(b); fails = 0; yield b
                if a < size: raise ConnectionError("closed early")
        except (OSError, http.client.HTTPException):
            fails += 1; time.sleep(min(60, 2 ** fails))
            if fails > 8: raise


# ---------- inflate from the middle ----------
class ZS(C.Structure):
    _fields_ = [("next_in", C.c_void_p), ("avail_in", C.c_uint), ("total_in", C.c_ulong), ("next_out", C.c_void_p),
                ("avail_out", C.c_uint), ("total_out", C.c_ulong), ("msg", C.c_char_p), ("state", C.c_void_p),
                ("zalloc", C.c_void_p), ("zfree", C.c_void_p), ("opaque", C.c_void_p), ("data_type", C.c_int),
                ("adler", C.c_ulong), ("reserved", C.c_ulong)]


Z = C.CDLL(r"C:\Program Files\Git\mingw64\bin\zlib1.dll" if os.name == "nt" else "libz.so.1")
Z.zlibVersion.restype = C.c_char_p


class Inflate:
    """Raw inflate that starts at any bit, with a filler dictionary in place of the unknown window."""
    def __init__(s, buf, bit, fill=0):
        z = s.z = ZS(); assert Z.inflateInit2_(C.byref(z), -15, Z.zlibVersion(), C.sizeof(ZS)) == 0
        Z.inflateSetDictionary(C.byref(z), bytes([fill]) * 32768, 32768)
        by, k = bit >> 3, bit & 7
        if k: Z.inflatePrime(C.byref(z), 8 - k, buf[by] >> k); by += 1
        s.feed(buf, by)

    def feed(s, buf, skip=0):
        s.buf = buf; s.z.next_in = C.cast(C.c_char_p(buf), C.c_void_p).value + skip; s.z.avail_in = len(buf) - skip

    def into(s, out):
        """Fill the uint8 array out; returns the number of bytes written (less when the input is used up)."""
        s.z.next_out = out.ctypes.data; s.z.avail_out = out.size
        r = Z.inflate(C.byref(s.z), 2)
        if r not in (0, 1, -5): raise ValueError(f"inflate error {r}")
        return out.size - s.z.avail_out

    def __del__(s): Z.inflateEnd(C.byref(s.z))


def entry(buf, need=1 << 16, look=1 << 18):
    """Bit offset of the first dynamic deflate block in buf from which `need` bytes decode."""
    b = np.unpackbits(np.frombuffer(buf[:look], np.uint8), bitorder="little").astype(np.int16); n = b.size - 80
    v = lambda o, w: sum(b[o + i:o + i + n] << i for i in range(w))
    p = np.flatnonzero((b[:n] == 0) & (b[1:n + 1] == 0) & (b[2:n + 2] == 1) & (v(3, 5) <= 29) & (v(8, 5) <= 29))
    hc = b[p + 13] + 2 * b[p + 14] + 4 * b[p + 15] + 8 * b[p + 16] + 4; kraft = np.zeros(p.size, np.int32)
    for i in range(19):
        L = b[p + 17 + 3 * i] + 2 * b[p + 18 + 3 * i] + 4 * b[p + 19 + 3 * i]
        kraft += np.where((i < hc) & (L > 0), 1 << (7 - L).clip(0, 7), 0)
    out = np.empty(need, np.uint8)
    for q in p[kraft == 128]:
        try:
            if Inflate(buf, int(q)).into(out) == need: return int(q)
        except ValueError: pass
    return None


def peek(url, off, n):
    """Decode n compressed bytes at off: (entry bit, bytes, mask of bytes that depend on the unknown window)."""
    buf, _ = fetch(url, off, n); bit = entry(buf)
    if bit is None: return None, np.zeros(0, np.uint8), np.zeros(0, bool)
    o = [np.empty(20 * n, np.uint8) for _ in "ab"]; k = [Inflate(buf, bit, f).into(x) for f, x in zip((0, 165), o)]
    return bit, o[0][:k[0]], o[0][:k[0]] != o[1][:k[1]]


# ---------- which array is this ----------
def quant(x, bad):
    """List of 1 / 50 / 99 % quantiles of a piece read as float32; empty = not floats, None = undecided.
    One entry per byte alignment that looks like floats (a wrong alignment can look fine too, so the caller tests all).
    When fewer than 2000 values are fully clean, only their two high bytes must be (0.8 % precision names the array)."""
    for low in (0, 2):
        got = []
        for s in range(4):
            n = (x.size - s) // 4; y = x[s:s + 4 * n].reshape(-1, 4).copy(); y[:, :low] = 0
            z = y.view("<f4")[:, 0][~bad[s:s + 4 * n].reshape(-1, 4)[:, low:].any(1)]
            if z.size < 2000: continue
            with np.errstate(all="ignore"): ok = np.isfinite(z) & (np.abs(z) < 1e6) & ((np.abs(z) > 1e-14) | (z == 0))
            got.append((ok.mean(), z[ok]))
        if got: return [np.quantile(z, [.01, .5, .99]) for r, z in got if r > .98]
    return None


IS = {"T": lambda a, m, b: a > 380 and 480 < m < 560 and b < 640, "P": lambda a, m, b: a > 40 and 140 < m < 200 and b < 280,
      "rho": lambda a, m, b: a > 3e-7 and 1e-6 < m < 1.6e-6 and b < 2.5e-6,
      "u": lambda a, m, b: a < 0 and b > 1000 and b < 2e4 and a > -2e4, "tau": lambda a, m, b: abs(m) < .05 and b < 1 and a > -1}
# loose tests: only tell an array from the one stored BEFORE it (the strict tests above fail in calm or in strong suction zones)
PAST = {"T": lambda a, m, b: a > 250 and b < 800, "P": lambda a, m, b: a > 5 and 50 < m < 400, "rho": lambda a, m, b: 4e-7 < m < 3e-6,
        "u": lambda a, m, b: b > 100, "tau": IS["tau"]}
# array name in the file, components, where its middle lies in the compressed file (measured on geo_LHC001_AoA_8)
ARR = {"vol": {"u": ("avg(u)", 3, .47), "T": ("avg(T)", 1, .775), "P": ("avg(P)", 1, .833), "rho": ("avg(rho)", 1, .885)},
       "surf": {"P": ("PROJ(AVG(P))", 1, .275), "tau": ("AVG(TAU_WALL(0))", 1, .75)}}


def locate(url, size, kind, key, npt, extra):
    """(compressed offset, bit, bytes to skip, unclean first rows) of an array, by bisection on what the data look like."""
    name, nc, mid = ARR[kind][key]

    def test(o, rule):
        for d in range(10):                            # undecided (no block entry, or window never clears): a little further on
            _, x, bad = peek(url, o + d * 120_000, 150_000); q = quant(x, bad)
            # before u lies the cell list: its integers can look like velocities, but there the unknown window never clears (> 50 %; in u < 10 %)
            if q is not None: return not (key == "u" and bad.mean() > .3) and any(bool(rule[key](*v)) for v in q)
        raise ValueError(f"{key}: undecided near {o}")
    c = int(mid * size); step = int(.006 * size); hi = None
    for d in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5):
        if test(c + d * step, IS): hi = c + d * step; break
    if hi is None: raise ValueError(f"{key}: not found near {mid}")
    head = struct.pack("<Q", npt * nc * 4 + extra)
    for _ in range(8):                                 # a probe inside the array can fail: no mark there means go on downwards
        lo = hi - step
        while test(lo, PAST): hi = lo; lo -= step
        while hi - lo > 1_500_000:
            m = (lo + hi) // 2
            if test(m, PAST): hi = m
            else: lo = m
        end = hi + 1_400_000                           # a retried test can answer for data up to 1.2 MB further on
        bit, x, bad = peek(url, lo - 400_000, end - lo + 400_000); i = x.tobytes().find(head)
        if bit is not None and i >= 0 and not bad[-32768:].any():
            j = np.flatnonzero(bad[i + 8:]); return lo - 400_000, bit, i + 8, int(j[-1]) // (4 * nc) + 1 if j.size else 0
        hi = lo
    raise ValueError(f"{key}: length mark not found")


def take(url, at, npt, nc, rows, narr=1, extra=0, first=None, look=()):
    """Values (len(rows), nc, narr) of narr neighbouring arrays. first: stop after so many rows. look: note rows with these values."""
    lo, bit, skip, dirty = at; order = np.argsort(rows); r = rows[order]; out = np.full((rows.size, nc, narr), np.nan, np.float32)
    src = pieces(url, lo); inf = Inflate(next(src), bit); row = 4 * nc; buf = np.empty((1 << 21) * row, np.uint8)

    def fill(view):
        k = 0
        while k < view.size:
            g = inf.into(view[k:]); k += g
            if k < view.size and inf.z.avail_in == 0: inf.feed(next(src))
    junk = np.empty(skip, np.uint8); fill(junk)
    for a in range(narr):
        if a: h = np.empty(8, np.uint8); fill(h); assert int(h.view("<u8")[0]) == npt * row + extra, "next array: wrong length mark"
        i = j = 0; end = npt if first is None else min(first, npt)
        while i < end:
            n = min(1 << 21, end - i); fill(buf[:n * row]); e = int(np.searchsorted(r, i + n))
            out[order[j:e], :, a] = buf[:n * row].view("<f4").reshape(n, nc)[r[j:e] - i]; j = e
            for v in look: FOUND.extend((i + np.flatnonzero(np.abs(buf[:n * row].view("<f4") - np.float32(v)) < 1.5e-7 * v)).tolist())
            i += n
    out[rows < dirty, :, 0] = np.nan                   # first rows that still depend on the unknown window; the reader drops them
    return out


def align(x, nc, rows, val):
    """Byte position in x of row 0 of the array (usually negative), by a vote of the known rows; None if unclear.
    val: component 0 of the known rows. Its 4 bytes are looked up at every place of x; the true position gets many hits."""
    good = np.abs(val) > 1e-3; rows = rows[good]; k = val[good].astype("<f4").view("<u4"); o = np.argsort(k); k = k[o]; pos = []
    for s in range(4):
        v = x[s:s + (x.size - s) // 4 * 4].view("<u4"); e = np.searchsorted(k, v).clip(0, k.size - 1); i = np.flatnonzero(k[e] == v)
        pos.append(s + 4 * i - 4 * nc * rows[o[e[i]]])
    p, c = np.unique(np.concatenate(pos), return_counts=True)
    if not c.size: return None
    j = int(c.argmax()); c2 = np.delete(c, j).max(initial=0)
    return int(p[j]) if c[j] >= 8 and c[j] > 3 * c2 else None


def scattered(url, at, npt, nc, rate, want, rows, val):
    """Values (len(want), nc) of a few sorted rows. They lie in short runs of the array: jump to each run and find the
    row number there with the known rows (row numbers, component 0). rate: compressed bytes per row, first guess.
    A run counts only if at least 10 known rows read with it have their known values; if not, it is read again from
    further up, the last time from the start of the array."""
    out = np.empty((want.size, nc), np.float32); rb = 4 * nc; far = 8e6 / rate; o = np.argsort(rows); rows, val = rows[o], val[o]
    tab = [(0, at[0] + at[2] * rate / rb)]; n = 400_000; i = 0

    def guess(row, lead):                              # compressed offset about `lead` bytes before this row
        t = max(0, row - lead / rate); lo = max(q for q in tab if q[0] <= t); hi = min((q for q in tab if q[0] > t), default=None)
        r = rate if hi is None else (hi[1] - lo[1]) / (hi[0] - lo[0]); return int(lo[1] + (t - lo[0]) * r)

    def jump(a, lead):                                 # (where to start decoding, its row number)
        p = guess(a, lead); back = 200_000
        for _ in range(20):
            if p <= at[0]: break
            bit, x, bad = peek(url, p, n)
            d = 0 if bit is None else int(np.flatnonzero(bad)[-1]) + 1 if bad.any() else 0
            b = None if bit is None or x.size - d < 40_000 else align(x[d:], nc, rows, val)
            if b is None: p -= back; back *= 2; continue       # no block entry, or too few known rows here: further up
            b += d; r1 = -((b - d) // rb); tab.append((r1, p + bit / 8 + (n - bit / 8) * d / x.size))
            if r1 <= a and (a - r1) * rate < 6 * lead: return (p, bit, b + r1 * rb, 0), r1
            p = guess(a, lead)
        return at, 0
    for w in np.split(want, np.flatnonzero(np.diff(want) > far) + 1):
        a, z = int(w[0]), int(w[-1])
        for t in range(5):
            start, r1 = jump(a, 5e5 * 2 ** t) if a > far and t < 4 else (at, 0)
            k0 = int(np.searchsorted(rows, max(r1, at[3]))); k1 = max(int(np.searchsorted(rows, z, "right")), k0 + 30)
            k = np.arange(k0, min(k1, k0 + 2000, rows.size))
            v = take(url, start, npt - r1, nc, np.concatenate([w, rows[k]]) - r1, first=max(z, int(rows[k].max(initial=0))) - r1 + 1)[:, :, 0]
            ok = np.abs(v[w.size:, 0] - val[k]) <= 1e-6 * np.abs(val[k]) + 1e-4
            if k.size >= 10 and ok.mean() > .98: break
            tab = tab[:1]                              # a wrong row number may have entered the table
            print(f"  rows {a}..{z}: try {t + 1} from row {r1}, {int(ok.sum())} of {k.size} known rows agree", flush=True)
        else: raise ValueError(f"rows {a}..{z} do not line up")
        out[i:i + w.size] = v[:w.size]; i += w.size
    return out


# ---------- raw points: first array of the file ----------
class Points:
    """Header and point array from the start of the archive, streamed in blocks of 2M rows."""
    def __init__(s, url):
        s.src = pieces(url, 0); s.d = zlib.decompressobj(31); s.buf = bytearray()
        while (i := s.buf.find(b"<AppendedData")) < 0: s.buf += s.d.decompress(next(s.src))
        j = s.buf.find(b"_", i); piece = ElementTree.fromstring(bytes(s.buf[512:i]) + b"</VTKFile>").find(".//Piece")
        s.npt = int(piece.get("NumberOfPoints")); s.names = [a.get("Name") for sec in piece for a in sec]
        s.offset = {a.get("Name"): int(a.get("offset")) for sec in piece for a in sec}
        assert min(s.offset.values()) == s.offset[s.names[0]] and "Points" == piece[0].tag or piece.find("Points")[0].get("offset") == "0"
        del s.buf[:j + 1]
        while len(s.buf) < 8: s.buf += s.d.decompress(next(s.src))
        s.extra = struct.unpack("<Q", s.buf[:8])[0] - 12 * s.npt; assert s.extra in (0, 8), "length mark"; del s.buf[:8]

    def __iter__(s):
        i = 0
        while i < s.npt:
            n = min(1 << 21, s.npt - i)
            while len(s.buf) < 12 * n: s.buf += s.d.decompress(next(s.src))
            yield i, np.frombuffer(bytes(s.buf[:12 * n]), "<f4").reshape(n, 3); del s.buf[:12 * n]; i += n


def key(xyz):
    w = (xyz + 0.0).astype("<f4").view("<u4").astype(np.uint64)                       # + 0.0 turns -0 into 0
    return ((w[:, 0] * np.uint64(0x9E3779B97F4A7C15)) ^ (w[:, 1] * np.uint64(0xC2B2AE3D27D4EB4F))) * np.uint64(0x165667B19E3779F9) + w[:, 2] * np.uint64(0xD6E8FEB86659FD93)


def join(points, xyz):
    """Raw row number of every xyz (exact float32 match); also how many raw rows match in total."""
    k = key(xyz); o = np.argsort(k); ks = k[o]; sh = np.uint64(38); mark = np.zeros(1 << 26, bool); mark[k >> sh] = True
    row = np.full(len(xyz), -1, np.int64); hits = 0
    for i, p in points:
        q = key(p); c = np.flatnonzero(mark[q >> sh]); e = np.searchsorted(ks, q[c]).clip(0, len(ks) - 1); ok = ks[e] == q[c]
        c, e = c[ok], e[ok]; hits += c.size; row[o[e[::-1]]] = i + c[::-1]
    same = np.searchsorted(ks, k, "left"); row = np.where(row < 0, row[o[same]], row)  # equal points share one row
    return row, hits


def watch(points, lo, hi, out):
    """Pass the blocks on; add (rows, points) outside the box lo..hi to the list out."""
    for i, p in points: j = np.flatnonzero(((p < lo) | (p > hi)).any(1)); out.append((i + j, p[j].copy())); yield i, p


def pick(points, rows):
    out = np.empty((rows.size, 3), np.float32); o = np.argsort(rows); r = rows[o]; j = 0
    for i, p in points: e = int(np.searchsorted(r, i + len(p))); out[o[j:e]] = p[r[j:e] - i]; j = e
    return out


# ---------- the two data sets ----------
def window(kind, case):
    """First rows of the shuffled copy, (n, 7) float32."""
    d = {"surf": "collated", "vol": "volume_collated"}[kind]
    b, size = fetch(f"{COPY}{d}/samples/{case}.npy", 0, 128 + 28 * ROWS)
    h = eval(b[10:128].decode(), {"__builtins__": {}}) if b[:6] == b"\x93NUMPY" else {}
    assert h["descr"] == "<f4" and not h["fortran_order"] and size == 128 + 28 * h["shape"][0] and h["shape"][1] == 7
    return np.frombuffer(b, "<f4", offset=128).reshape(-1, 7)


def saved(f, make):
    """What make() returns (a list of arrays), kept in the file f: when a case fails later on, its next try does not read them again."""
    if f and os.path.exists(f):
        with np.load(f) as d: return [d[k] for k in d.files]
    v = make()
    if f: os.makedirs(os.path.dirname(f), exist_ok=True); np.savez(f + ".tmp.npz", *v); os.replace(f + ".tmp.npz", f)
    return v


def build(kind, case, raw, gas=False, keep=""):
    """({h5 path: (n,) float32}, note) of one case. keep: start of the names of the files for saved()."""
    url = f"{RAW}{case}/{'boundary' if kind == 'surf' else 'volume'}_{case}.vtu.tgz"; note = {}; w = rows = None
    if not raw:
        try: w = window(kind, case)
        except FileNotFoundError: raw = True
    if kind == "surf" and not raw:
        xyz, p, t = w[:, :3], PINF + w[:, 3].astype("f8") * Q, w[:, 4:7].astype("f8") * Q
    else:
        size = fetch(url, 0, 1)[1]
        if raw:                                        # own uniform draw, the same rule as Ariadne's mode "random"
            pts = Points(url); n, extra = pts.npt, pts.extra; note["raw_rows"] = n
            rows = np.random.default_rng([0, zlib.crc32(case.encode())]).choice(n, ROWS, replace=False); xyz = pick(pts, rows)
        else:
            xyz = w[:, :3].copy(); p, u = (PINF + w[:, 6].astype("f8") * Q).astype("f4"), w[:, 3:6].copy()

            def scan():
                pts, away = Points(url), []; rows, hits = join(watch(pts, xyz.min(0), xyz.max(0), away), xyz)
                assert (rows >= 0).all(), "points not found in raw"
                return [np.array([pts.npt, pts.extra, hits]), rows, *map(np.concatenate, zip(*away))]
            (n, extra, hits), rows, r, x = saved(keep and keep + ".points.npz", scan)
            n, extra = int(n), int(extra); note["raw_rows"], note["raw_rows_matched"] = n, int(hits)
            known, p0, u0 = rows.copy(), p.copy(), u[:, 0].copy()
            rng = np.random.default_rng([1, zlib.crc32(case.encode())]); m = rng.hypergeometric(r.size, n - r.size, ROWS)   # as many as a uniform draw has
            j = np.sort(rng.choice(r.size, m, replace=False)); slot = rng.choice(ROWS, m, replace=False); rows[slot] = r[j]; xyz[slot] = x[j]
            note["outside_box"] = [int(r.size), int(m)]
        at = lambda k: locate(url, size, kind, k, n, extra)
        get = lambda k, narr=1: take(url, at(k), n, ARR[kind][k][1], rows, narr, extra, look=HOT if k == "T" else ())
        if kind == "surf": p, t = get("P")[:, 0, 0].astype("f8"), get("tau", 3)[:, 0, :].astype("f8")
        else:
            FOUND.clear(); T, hot = saved(keep and keep + ".T.npz", lambda: [get("T")[:, 0, 0], np.array(FOUND, np.int64)])
            if hot.size: note["rows_with_released_T_maximum"] = hot[:100].tolist()
            if raw: p, u = get("P")[:, 0, 0], get("u")[:, :, 0]
            else:                                      # points outside the box; then the placeholder rows
                p[slot] = scattered(url, at("P"), n, 1, 3.1, rows[slot], known, p0)[:, 0]; u[slot] = scattered(url, at("u"), n, 3, 11.3, rows[slot], known, u0)
                p[(T == 0) & (u == 0).all(1)] = 0
            p = p.astype("f8"); note["zero_rows"] = int((T == 0).sum())
            with np.errstate(all="ignore"): rho = np.where(T > 0, p / (GAS * T.astype("f8")), T) if gas else get("rho")[:, 0, 0]
            note["density"] = "from the gas law, not read" if gas else "read from avg(rho), raw * 14.5939/0.0254^3"
    note["source"] = "raw" if raw else "copy" if kind == "surf" else "copy + raw T" + ("" if gas else ", rho") + " + raw P, u outside the box"
    g = "surface" if kind == "surf" else "volume"
    out = {f"geometry/{g}_points_{c}": xyz[:, i].astype("f8") * INCH for i, c in enumerate("xyz")}
    out[f"{g}/pressure"] = p * PA
    if kind == "surf": out.update({f"surface/wall_shear_stress_{c}": t[:, i] * PA for i, c in enumerate("xyz")})
    else:
        out.update({"volume/density": rho.astype("f8") * (RHO if gas else RHO_READ), "volume/temperature": T.astype("f8") * KEL})
        out.update({f"volume/velocity_{c}": u[:, i].astype("f8") * INCH for i, c in enumerate("xyz")})
    out = {k: v.astype(np.float32) for k, v in out.items()}
    if rows is not None: out["raw_row"] = rows         # node number in the raw .vtu
    return out, note


def members():
    """The cases of Ariadne's registry: official family "geometry", sorted, default_rng(0).choice; test and val first."""
    f = os.path.join(HERE, "../../../../dataset/foundation_model/_ariadne_repo/ariadne/joint/index/hiliftaeroml/manifest.json")
    if not os.path.exists(f):                    # a computer without Ariadne's repository: a copy of the file next to this one
        f = os.path.join(HERE, "hiliftaeroml_manifest.json")
    man = json.load(open(f))["manifest"]; out = []
    for s, n in (("test", 100), ("val", 20), ("train", 500)):
        d = {1000 * int(c[7:10]) + int(c.split("_")[-1]): c for c in man["geometry_" + s]}
        out += [d[int(i)] for i in np.sort(np.random.default_rng(0).choice(np.array(sorted(d)), n, replace=False))]
    return out


def run(a):
    os.makedirs(a.out, exist_ok=True); cases = a.cases.split(",") if a.cases else members()
    i, m = map(int, a.part.split("/")); cases = cases[i::m]; bad = []
    for k, c in enumerate(cases):
        f = f"{a.out}/hiliftaeroml_{c}.h5"
        if os.path.exists(f): continue
        t, b0, c0 = time.time(), NET["bytes"], time.process_time()
        keep = f"{a.out}/unfinished/{c}{'_raw' if a.raw else ''}"
        try: d, note = build(a.what, c, a.raw, a.gas, keep)
        except Exception as e: bad.append(c); print(c, "FAILED", type(e).__name__, e, flush=True); continue
        with h5py.File(f + ".part", "w") as h:
            for p, v in d.items(): h[p] = v
            h.attrs["point_order"] = "shuffled"; h.attrs["note"] = json.dumps(note); h.attrs["subset"] = "uniform random subset, not Ariadne's rows"
        os.replace(f + ".part", f)
        for e in (".points.npz", ".T.npz"):
            if os.path.exists(keep + e): os.remove(keep + e)
        print(f"{k + 1}/{len(cases)} {c} {note} {(NET['bytes'] - b0) / 1e6:.0f} MB {time.time() - t:.0f} s cpu {time.process_time() - c0:.0f} s", flush=True)
    print("failed", bad); return bool(bad)


def stats(a):
    """Pooled centre and scale by Ariadne's rule (robust = median, IQR / 1.349; clipped = 0.1-99.9 %) and largest |z|."""
    import glob
    files = sorted(glob.glob(a.out + "/*.h5")); h0 = h5py.File(files[0]); kind = "surf" if "surface" in h0 else "vol"
    cfg = json.load(open(a.config))["transforms"]["hiliftaeroml_" + kind]["fields"]; print(len(files), "cases,", kind)
    for f, c in cfg.items():
        p = ("surface/" if kind == "surf" else "volume/") + f.replace("wss", "wall_shear_stress")
        x = np.concatenate([h5py.File(q)[p][:262144] for q in files]).astype("f8"); ql, q1, m, q3, qh = np.quantile(x, [.001, .25, .5, .75, .999])
        y = np.clip(x, ql, qh); ce, sc = (y.mean(), y.std()) if f in ("wss_y", "wss_z", "velocity_z") else (m, (q3 - q1) / 1.349)
        print(f"  {f:12s} centre {ce:12.5f} / {c['center']:12.5f} (off {(ce - c['center']) / c['scale']:+.4f} scale)  scale {sc:10.5f} / {c['scale']:10.5f} "
              f"(ratio {sc / c['scale']:.4f})  max|z| {np.abs((x - c['center']) / c['scale']).max():7.3f} / {c['zmax']:.3f}")


def shards(a):
    """Ariadne's own converter on the h5 files of --out, then the copy without its patch caches. The registry copy with
    the local path is a new file beside --out; registry_local.yaml and the official repository stay as they are."""
    import sys
    from pathlib import Path
    sys.path.insert(0, HERE); import joint_convert as J
    out = Path(a.out); J.LOCAL = {a.data: out}; J.REG = out.parent / f"registry_{a.data}_{out.name}.yaml"
    if a.joint: J.ROOT, J.SLIM = Path(a.joint), Path(a.joint + "_slim")
    J.write_registry(); os.environ["JOINT_REGISTRY"], os.environ["JOINT_ROOT"] = str(J.REG), str(J.ROOT); os.environ.pop("TMPDIR", None)
    from ariadne.joint.run import main; J.no_patch_cache()
    for c in (["plan"], ["convert", "--task", "0", "--n-tasks", "1"], ["finalize"]):
        if main(c + ["--dataset", a.data]): raise SystemExit(c[0] + " failed")
    J.check([a.data]); J.slim(a.data)


if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("what", choices=["surf", "vol", "stats", "shards"]); q.add_argument("--out", required=True)
    q.add_argument("--data", choices=["hiliftaeroml_surf", "hiliftaeroml_vol"]); q.add_argument("--joint"); q.add_argument("--cases"); q.add_argument("--part", default="0/1"); q.add_argument("--raw", action="store_true")
    q.add_argument("--gas", action="store_true"); q.add_argument("--config"); a = q.parse_args()
    if os.name == "nt": C.windll.kernel32.SetPriorityClass(C.c_void_p(-1), 0x4000)      # below normal: shared PC
    raise SystemExit({"stats": stats, "shards": shards}.get(a.what, run)(a))
