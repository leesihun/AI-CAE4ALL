"""superwing_vol: the 620 volume samples of Ariadne, read out of the 3.4 TB of public files with byte ranges.

Source: Hugging Face yunplus/SuperWing (public, not gated), data_vol/data_vol.{0..45}.npy.zst. Each file is one zstd frame
with a float64 array (samples, 8, 3086720); the 8 rows are x, y, z, rho, p, u, v, w. The files follow the sample number.
zstd has no index, but the middle of a frame can be decoded:
  1. blocks follow each other with a 3-byte header, so block borders are found by following the chain of headers;
  2. a block may copy from the 4 MiB before it, which we do not have. We put other bytes there and decode twice (float
     number 0.0005 repeated; random bytes) from different first blocks. A byte is known when both results agree. When
     4 MiB in a row agree, everything after that is exact, because nothing older can be copied any more;
  3. every block holds 131,072 bytes, so the start of a sample has a fixed place inside its block (this gives the sample
     number modulo 16; the file position gives the rest). Mach number and angle of attack of the outer flow are compared
     with Ariadne's index as a second check.
Rows: 13 mesh blocks one after another, inside a block layer after layer from the wall outwards. The public files have 70
layers; Ariadne's copy has 50 (2,204,800 rows, the older version of the public files), so rows of layers 51-70 are left
out. Then the 262,144 rows that Ariadne's converter would draw (same generator, same seed) are stored in the same order,
so the result of the converter does not change.

NOT THE SAME VALUES AS ARIADNE (measured): training sample 23321 has pressures down to 0.0526 in the drawn points, but the
largest |z| that Ariadne released allows no training pressure below 0.0766. Leaving this sample out does not help: the
next lowest pressure is about 0.173 (sample 12781 and a scan of the public surface pressure of all 500). Most likely
Ariadne has the 50-layer files that the dataset card described until April 2026; they were not found in public. Cases,
fields, layers and the draw follow Ariadne's rules, but the numbers differ from the ones it was trained on.
Wing numbers: Ariadne's index has the old ones (0-5871, with gaps), today's index.npy has 0-4238 for the same wings. The
split needs the old ones (used here). Only today's numbers are rows of geom0.npy.

  python -I -X utf8 joint_missing_superwing_vol.py list                  # which sample is where
  python -I -X utf8 joint_missing_superwing_vol.py fetch [--workers 3] [--splits test,val,train] [--ids 28671]
  python -I -X utf8 joint_missing_superwing_vol.py zmax                  # largest |z| against Ariadne's record
  python -I -X utf8 joint_missing_superwing_vol.py pack                  # empty files for the samples that are not used
  python -I -X utf8 joint_missing_superwing_vol.py convert plan --dataset superwing_vol          (then convert, finalize)
fetch can be stopped and started again. Nothing but the small result files is written (8.4 MB per sample).
JOINT_RAW, ARIADNE_REPO and JOINT_DEPS work as in joint_fetch.py; needs pyarrow (zstd decoder).
"""
import argparse
import gzip
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_AFFINITY", "disabled")         # cpu_guard.py may change our processors while MKL starts (OMP error 135)
import h5py                                                  # noqa: E402
import numpy as np                                           # noqa: E402
import pyarrow as pa                                         # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import joint_fetch as F                                      # noqa: E402
from joint_fetch_hf import INDEX, placeholders, splitter     # noqa: E402

NAME = "superwing_vol"
OUT = F.RAW / NAME
REVISION = "ea3b9c4a1db6cf642ebc9d3fc6abf239d82d9dca"        # fixed, so the files cannot change later
URL = F.HF + "yunplus/SuperWing/resolve/" + REVISION + "/data_vol/data_vol.{}.npy.zst"
N_FILE = [744, 739, 705, 678, 656, 689, 648, 666, 644, 654, 694, 647, 692, 694, 731, 723, 700, 714, 671, 680, 680, 650, 667,
          645, 667, 665, 674, 717, 598, 538, 631, 575, 562, 605, 583, 643, 629, 520, 579, 572, 447, 469, 539, 500, 545, 187]
FIRST = np.r_[0, np.cumsum(N_FILE)]                          # samples per file, from the frame headers; sum = 28,856
ROWS, BLOCK, HEAD = 3086720, 131072, 128                     # points per sample, bytes per zstd block, .npy header
CHANNEL, SAMPLE = ROWS * 8, ROWS * 64                        # bytes
VARS = ["geometry/volume_points_x", "geometry/volume_points_y", "geometry/volume_points_z", "volume/density",
        "volume/pressure", "volume/velocity_x", "volume/velocity_y", "volume/velocity_z"]
# mesh blocks: (first row, cells per layer)
MESH = [(0, 4480), (313600, 320), (336000, 4480), (649600, 320), (672000, 13888), (1644160, 992), (1713600, 13888),
        (2685760, 992), (2755200, 1792), (2880640, 128), (2889600, 1792), (3015040, 128), (3024000, 896)]
KEEP = np.concatenate([np.arange(s, s + 50 * f) for s, f in MESH])
FAR = np.concatenate([np.arange(s + 69 * f, s + 70 * f) for s, f in MESH])
assert len(KEEP) == 2204800 and sum(70 * f for _, f in MESH) == ROWS and FIRST[-1] == 28856
MB = 10 ** 6
LEADS = (6, 30, 90, 180, 360)                                # MB read before the sample; the next one only if a check fails


class NotFound(Exception):
    pass


# ── zstd ─────────────────────────────────────────────────────────────────────
class Piece:
    """A growing part [lo, lo + len(b)) of a compressed file, with the zstd block borders inside it."""

    def __init__(self, url, lo, n):
        self.u, self.lo, self.b, self.last = url, lo, b"", False       # last: the chain has reached the end of the frame
        self.more(n)
        self.pos = [self._sync()]
        self._chain()

    def more(self, n):
        n = min(n, self.u.size - self.lo - len(self.b))
        a0 = self.lo + len(self.b)
        self.b = b"".join([self.b] + [self.u.read(a0 + a, min(8 * MB, n - a)) for a in range(0, n, 8 * MB)])

    def _sync(self):
        """First position from which a chain of 9 plausible block headers starts (type 2 = compressed, not the last)."""
        b = np.frombuffer(self.b[:2 * MB], np.uint8).astype(np.uint32)
        h = b[:-2] | b[1:-1] << 8 | b[2:] << 16
        size = h >> 3
        ok = ((h & 7) == 4) & (size > 1000) & (size <= BLOCK)
        p = np.flatnonzero(ok)
        q, good = p.copy(), np.ones(len(p), bool)
        for _ in range(8):
            q = q + 3 + size[q]
            good &= q < len(h)
            q[~good] = p[0]
            good &= ok[q]
        ends = [int(x + 3 + size[x]) for x in p[good]]       # one step further: false starts have joined the real chain
        if not ends:
            raise NotFound("no zstd block found")
        return min(ends)

    def _chain(self):
        while not self.last and self.pos[-1] + 3 <= len(self.b):
            h = int.from_bytes(self.b[self.pos[-1]:self.pos[-1] + 3], "little")
            end = self.pos[-1] + 3 + (h >> 3)
            if h & 6 != 4 or h >> 3 > BLOCK or h & 1 and self.lo + end != self.u.size - 4:     # lowest bit: last block of the frame
                raise NotFound("broken chain of blocks")
            if end > len(self.b):
                break
            self.pos.append(end)
            self.last = bool(h & 1)

    def grow(self, n):
        if n > 0:
            self.more(n)
            self._chain()

    def decode(self, i, j, guess):
        """Bytes of blocks i..j-1. The 4 MiB before them are not known: a likely number (guess) or random bytes."""
        hist = np.full(4 * BLOCK, 0x3F00004000000000, "<u8").tobytes() if guess else \
            np.random.default_rng(0).integers(0, 256, 32 * BLOCK, np.uint8).tobytes()
        raw = (BLOCK << 3).to_bytes(3, "little")
        parts = [b"\x28\xb5\x2f\xfd\x00\x60"] + [raw + hist[k * BLOCK:(k + 1) * BLOCK] for k in range(32)]
        whole = self.last and j == len(self.pos) - 1            # with the last block, which is shorter and ends the frame itself
        parts += [self.b[self.pos[i]:self.pos[j]], b"" if whole else b"\x01\x00\x00"]
        out = pa.CompressedInputStream(pa.BufferReader(b"".join(parts)), "zstd").read()
        full = (32 + j - i) * BLOCK
        if len(out) != full and not (whole and full - BLOCK < len(out) < full):
            raise NotFound(f"{len(out)} bytes from {j - i} blocks")
        return np.frombuffer(out, np.uint8)[32 * BLOCK:]

    def first(self, i):
        """First block >= i where decoding can start (it must have its own Huffman and sequence tables)."""
        for k in range(i, min(i + 60, len(self.pos) - 4)):
            if self.b[self.pos[k] + 3] & 3 == 2:
                try:
                    self.decode(k, k + 3, False)
                    return k
                except OSError:
                    pass
        raise NotFound("no block to start from")


def offset_in_block(j):
    return (HEAD + j * SAMPLE) % BLOCK


def find_start(pc, j):
    """-> (row found - j, block where that sample starts, first block of decode A, of decode B), or (None, share of field
    values at the end, ...). Fields are float32 numbers stored as float64, so their three lowest bytes are 0 (or
    unknown); coordinates are real float64 numbers."""
    n = len(pc.pos) - 1
    a = pc.first(0)
    b = pc.first(a + 1)
    A, B = pc.decode(a, n, True)[(b - a) * BLOCK:], pc.decode(b, n, False)
    lowA, lowB = A.reshape(-1, 8)[:, :3], B.reshape(-1, 8)[:, :3]
    field = ((lowA != lowB) | (lowA == 0)).all(1)
    c = np.r_[0, np.cumsum(field)]
    w = 2048
    for d in (0, 1, -1, 2, -2, 3, -3):
        p = np.arange(n - b) * (BLOCK // 8) + offset_in_block(j + d) // 8
        p = p[(p >= w) & (p + w < len(field))]
        hit = p[(c[p] - c[p - w] > .9 * w) & (c[p + w] - c[p] < .1 * w)]
        if len(hit) > 1:
            raise NotFound(f"{len(hit)} sample borders")
        if len(hit):
            return d, b + int(hit[0]) * 8 // BLOCK, a, b
    return None, float(field[-w:].mean()), a, b


# ── one sample ───────────────────────────────────────────────────────────────
def members():
    with gzip.open(INDEX / "superwing/attrs.json.gz", "rt") as f:
        A = json.load(f)["attrs"]
    tab = np.array([A[k] for k in sorted(A)], np.float64)    # sample, wing shape, operating condition, Mach, AoA
    assert np.array_equal(tab[:, 0], np.arange(FIRST[-1]))
    e, cb = splitter(NAME)
    mem = cb.split_members(ids=tab[:, 0].astype(np.int64), keys=tab[:, 1].astype(np.int64))
    return {s: [int(x) for x in m] for s, m in mem.items()}, tab, e["subsample"]["points"]


def where(i):
    k = int(np.searchsorted(FIRST, i, side="right")) - 1
    return k, i - int(FIRST[k])


def file_of(i):
    return OUT / f"superwing_{i:05d}.h5"


def done(i):
    return file_of(i).exists() and file_of(i).stat().st_size > 0


def read_sample(url, j, start, per, log, lead=6 * MB):
    """All 8 x 3,086,720 numbers of row j of a file; start = expected position, per = compressed bytes per sample."""
    W, got = 6 * MB, 0
    lo, hi = int(start) - lead, int(start) + W
    for _ in range(14):
        lo = max(lo, 14)
        pc = Piece(url, lo, hi - lo)
        d, bi, a, b = find_start(pc, j)
        if d == 0:
            break
        got += len(pc.b)
        if d is not None:                                    # start of another sample: now we know where we are
            lo, hi = lo - int(d * per), hi - int(d * per)
        elif bi > .5:                                        # inside the fields: the next sample starts later
            lo, hi = hi - 2 * MB, hi + 2 * W
        else:                                                # inside the coordinates: the sample started before
            lo, hi = lo - 2 * W, lo + 2 * MB
    else:
        raise NotFound(f"row {j} not found")
    pos = pc.lo + pc.pos[bi]
    log.append(f"found {(pos - start) / MB:+.1f} MB from the estimate")
    off = offset_in_block(j)
    need = bi + (off + SAMPLE + BLOCK - 1) // BLOCK          # blocks up to the end of the sample
    pc.grow(int(pos + 1.004 * per) - pc.lo - len(pc.b))
    while len(pc.pos) - 1 < need:
        if pc.last:
            raise NotFound("the file ends inside the sample")
        pc.grow(int((need + 1 - len(pc.pos)) * per * BLOCK / SAMPLE * 1.02) + 200000)
    A = pc.decode(a, need, True)[(bi - a) * BLOCK + off:]
    if pc.last and need == len(pc.pos) - 1 and len(A) != SAMPLE:
        raise NotFound(f"last sample of the file with {len(A)} bytes")
    A = A[:SAMPLE]
    m = 96
    while True:                                              # second decode until 4 MiB in a row agree
        B = pc.decode(b, bi + m, False)[(bi - b) * BLOCK + off:]
        bad = np.flatnonzero(A[:len(B)] != B)
        if not len(bad) or bad[-1] < len(B) - 33 * BLOCK:
            break
        m *= 2
        if m > 700:
            raise NotFound("the two decodes do not meet")
    end = pc.lo + pc.pos[need - 1]                           # block in which the next sample starts
    return np.frombuffer(A.tobytes(), "<f8").reshape(8, ROWS).copy(), bad, pos, end, got + len(pc.b)


def check_sample(a, mach, aoa):
    """Is this one complete sample with the expected order of the mesh and the expected operating condition?"""
    assert not (a[3:].view(np.uint64) & 0x1FFFFFFF).any(), "a field value is not a float32 number"
    assert np.isfinite(a).all(), "not finite"
    for s, f in MESH:
        x = a[:3, s:s + 70 * f].reshape(3, 70, f)
        gap = np.sqrt((np.diff(x[:, :51], axis=1) ** 2).sum(0))
        assert gap[0].max() < 1e-4 and np.median(gap[49] / gap[0]) > 50, ("layers", s, gap[0].max())
    x, u, v = a[0, FAR], a[5, FAR], a[6, FAR]
    up = x < np.quantile(x, .05)                             # outermost layer upstream: undisturbed flow
    u, v = np.median(u[up]), np.median(v[up])
    al, ma = np.degrees(np.arctan2(v, u)), np.hypot(u, v) / np.sqrt(1.4)
    assert abs(ma / mach - 1) < 4e-3 and abs(al - aoa) < .3, ("Mach, AoA", ma, mach, al, aoa)
    return float(ma), float(al)


def beside(x, r):
    """Value expected in row r from the same cell in the layers next to it (steps between layers are tiny near the wall)."""
    s, f = [m for m in MESH if m[0] <= r][-1]
    n = (r - s) // f
    if n == 0:
        return 2 * x[r + f] - x[r + 2 * f]
    return 2 * x[r - f] - x[r - 2 * f] if n == 69 else (x[r - f] + x[r + f]) / 2


def repair(a, bad, rows, log):
    """Bytes that stayed unknown (0 to 5 per sample, all in x near its start, copied from the end of the sample before).
    Unknown lowest bytes change nothing after rounding to float32 (they are 0 in the source). For an unknown first byte
    (sign and exponent) the four possible numbers are far apart: take the one next to the value expected from the layers
    beside it. A value that is not drawn and has another unknown byte is replaced by the expected one (it is not stored).
    Returns the number of drawn values that are still open."""
    left = 0
    for q in np.unique(bad // 8):
        k, r = divmod(int(q), ROWS)
        s = np.searchsorted(rows, r)
        drawn = bool(s < len(rows) and rows[s] == r)
        byte = set((bad[bad // 8 == q] % 8).tolist())
        near = beside(a[k], r)
        c = [np.frombuffer(a[k, r].tobytes()[:7] + bytes([t]), "<f8")[0] for t in (63, 191, 64, 192)] if 7 in byte else [a[k, r]]
        e = sorted(abs(x - near) for x in c)
        ok = byte <= {0, 1, 7} and e[0] < .05 and (len(e) == 1 or e[0] < e[1] / 4)
        a[k, r] = min(c, key=lambda x: abs(x - near)) if ok else near
        log.append(f"variable {k} row {r} ({'drawn' if drawn else 'not drawn'}), bytes {sorted(byte)} unknown: {a[k, r]:.6f}, "
                   f"expected {near:.6f}, {'clear' if ok else 'OPEN' if drawn else 'expected value taken'}")
        left += drawn and not ok
    return left


def one(url, i, j, start, per, tab, sub):
    from ariadne.joint.converters.h5_schema import subsample_seed
    t0, c0, log = time.time(), time.thread_time(), []
    draw = np.random.default_rng(subsample_seed(int(sub["seed"]), file_of(i).stem)).choice(
        np.arange(len(KEEP)), size=int(sub["n"]), replace=False)     # = read_item_sub, mode random (all rows are finite)
    rows = KEEP[np.sort(draw)]
    pos, more, got = start, 0, 0
    for lead in LEADS:                                       # rare: start earlier, then more bytes are known
        more += got
        a, bad, pos, end, got = read_sample(url, j, pos, per, log, lead * MB)
        try:
            if repair(a, bad, rows, log):
                raise NotFound("a drawn number is unknown")
            ma, al = check_sample(a, tab[i, 3], tab[i, 4])
            break
        except (NotFound, AssertionError) as e:
            log.append(f"lead {lead} MB: {e!r}")
            if lead == LEADS[-1] or not len(bad):            # nothing is unknown, so an earlier start changes nothing
                raise NotFound("; ".join(log)) from None
    y = a[:, rows].astype(np.float32)
    tmp = file_of(i).with_suffix(".tmp")
    with h5py.File(tmp, "w", libver="latest") as o:
        for k, v in enumerate(VARS):
            o[v] = y[k]
        o.attrs["n_volume_source"], o.attrs["n_rows_70_layers"] = len(KEEP), ROWS
        (o.attrs["file"], o.attrs["row"]), o.attrs["compressed_start"], o.attrs["compressed_end"] = where(i), pos, end
        o.attrs["mach_from_flow"], o.attrs["aoa_from_flow"] = ma, al
        o.attrs["min_50_layers"], o.attrs["max_50_layers"] = a[:, KEEP].min(1), a[:, KEEP].max(1)
    os.replace(tmp, file_of(i))
    print(f"[{NAME}] {i}: file {where(i)[0]} row {j}, {(got + more) / MB:.0f} MB in {time.time() - t0:.0f} s (cpu {time.thread_time() - c0:.0f} "
          f"s), Mach {ma:.4f} / {tab[i, 3]:.4f}, AoA {al:.2f} / {tab[i, 4]:.2f}, {len(bad)} bytes unknown; {'; '.join(log)}", flush=True)
    return pos, end, got + more


def fetch(ids, workers):
    _, tab, sub = members()
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [i for i in ids if not done(i)]
    print(f"[{NAME}] {len(ids)} samples, {len(todo)} to download", flush=True)
    by = {}
    for i in todo:
        by.setdefault(where(i)[0], []).append(i)
    t0, stat, failed = time.time(), [0, 0], []

    def file(k):
        url = F.Url(URL.format(k))
        url.resolve()
        n = N_FILE[k]
        known = {0: 14, n: url.size - 4}                     # row -> compressed position of its start
        for i in range(FIRST[k], FIRST[k] + n):              # samples that are here already make the estimate better
            if done(i):
                with h5py.File(file_of(i), "r") as h:
                    known[i - FIRST[k]], known[i - FIRST[k] + 1] = int(h.attrs["compressed_start"]), int(h.attrs["compressed_end"])
        for i in sorted(by[k]):
            j = i - int(FIRST[k])
            r = sorted(known)
            est = np.interp(j, r, [known[x] for x in r])
            try:
                known[j], known[j + 1], got = one(url, i, j, est, (url.size - 18) / n, tab, sub)
                stat[0] += 1
                stat[1] += got
            except (NotFound, AssertionError, OSError) as e:
                failed.append(i)
                print(f"[{NAME}] {i}: FAILED {e!r}", flush=True)
            if stat[0] and stat[0] % 10 == 0:
                s = time.time() - t0
                print(f"[{NAME}] {stat[0]}/{len(todo)}  {stat[1] / 1e9:.1f} GB  {stat[1] / 1e6 / s:.1f} MB/s  "
                      f"eta {(len(todo) - stat[0]) * s / stat[0] / 60:.0f} min", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(file, sorted(by, key=lambda k: -len(by[k]))))
    print(f"[{NAME}] {stat[0]} samples, {stat[1] / 1e9:.2f} GB in {time.time() - t0:.0f} s, {len(failed)} failed {failed}", flush=True)


def zmax():
    rec = json.loads((F.REPO / "weights/config.json").read_text())["transforms"][NAME]["fields"]
    train = members()[0]["train"]
    have = [i for i in train if done(i)]
    print(f"{len(have)} of {len(train)} training samples")
    for v in VARS[3:]:
        r, best = rec[v.split("/")[1]], (0, 0, 0)
        for i in have:
            with h5py.File(file_of(i), "r") as h:
                x = h[v][()].astype(np.float64)
            z = np.abs(x - r["center"]) / r["scale"]
            m = int(z.argmax())
            best = max(best, (float(z[m]), i, float(x[m])))
        print(f"{v:18s} largest |z| {best[0]:.9g} (sample {best[1]}, value {best[2]:.7g})   record {r['zmax']:.9g}   "
              f"{'SAME' if abs(best[0] / r['zmax'] - 1) < 1e-6 else 'different'}")


def convert(argv):
    """joint_convert.py with this source added (own copy of the registry, nothing that exists is changed)."""
    import joint_convert as J
    J.LOCAL[NAME] = OUT
    J.REG = OUT.parent / f"registry_{NAME}.yaml"
    if not J.REG.exists():
        J.write_registry()
    sys.path[:0] = [str(J.REPO)] + J.DEPS
    os.environ["JOINT_REGISTRY"] = str(J.REG)
    os.environ.setdefault("JOINT_ROOT", str(J.ROOT))
    os.environ.pop("TMPDIR", None)
    from ariadne.joint.converters import h5_schema as H
    # the official index names the authors' folder; the sample numbers are the rows of the public files
    H.superwing_index = lambda src, build=False, workers=8: H._read_gz_json(H._index_path("superwing", "attrs.json.gz"))["attrs"]
    from ariadne.joint.run import main
    if argv[0] == "convert":
        J.no_patch_cache()
        if "--task" not in argv:                             # all 4 tasks of the official job, one after another
            for t in range(4):
                if main(argv + ["--task", str(t), "--n-tasks", "4"]):
                    sys.exit(1)
            sys.exit()
    sys.exit(main(argv))


if __name__ == "__main__":
    if sys.argv[1:2] == ["convert"]:
        convert(sys.argv[2:])
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "fetch", "zmax", "pack"])
    ap.add_argument("name", nargs="?")                       # accepted for joint_pipe.sh, not used here
    ap.add_argument("--splits", default="test,val,train")
    ap.add_argument("--ids")
    ap.add_argument("--workers", type=int, default=3)
    o = ap.parse_args()
    if o.cmd == "zmax":
        zmax()
        sys.exit()
    mem, tab, _ = members()
    if o.cmd == "list":
        for s, m in mem.items():
            for i in m:
                print(s, i, "file data_vol.%d.npy.zst row %d" % where(i), "Mach %.4f AoA %.3f" % tuple(tab[i, 3:5]))
    elif o.cmd == "fetch":
        fetch([int(x) for x in o.ids.split(",")] if o.ids else [i for s in o.splits.split(",") for i in mem[s]], o.workers)
    else:
        miss = [i for m in mem.values() for i in m if not done(i)]
        if miss:
            raise SystemExit(f"[{NAME}] {len(miss)} samples missing, first {miss[:5]}")
        placeholders([file_of(i) for i in range(FIRST[-1])])
