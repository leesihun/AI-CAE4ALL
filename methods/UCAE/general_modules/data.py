"""Reads the structural .h5 files and turns them into tables (design note 1-2, appendix A).

File format (AI-CAE4ALL mesh HDF5):
  root attribute unit_system = "SI"
  metadata/feature_names       one name per row: a name of names.NAMES, or an ignored label row (IGNORED_ROWS)
  data/{id}/nodal_data         float32, rows x times x nodes; NaN = no value (B = 0), 0 is a value
  data/{id}/mesh_edge          (2, E) undirected mesh edges, each once; read only for a stage-2 processor that
                               needs the mesh (Analysis.edges)
Every row holds the value AT time n, results and conditions alike. Time 0 is stored: the unloaded state of a static
analysis, the initial condition of a transient one. Coordinates x, y, z are read at time 0.

  table A at time n          physics field at time n                               (names.TABLE_A_NAMES)
  table B of step n -> n+1   coordinates + condition rows at time n+1              (names.TABLE_B_NAMES)
  stage-1 pair at time n     table A at n and table B of the step that leads to n (n-1 -> n; 0 -> 1 for n = 0)
  stage-2 step n -> n+1      table A at n, table B of the step, table A at n+1 (Analysis.stage2_step)
A table is (closed-name indices K, values N x K, Boolean B N x K); channels without any value are dropped.

Training file = <name>.h5, validation file = <name>_infer.h5 in dataset_dir. Training analyses that are byte-identical
to a validation analysis or to an earlier training analysis are dropped; the kept list is cached in `cache_dir`.

Data cache (use_data_cache): the h5 files are compressed in chunks that span many nodes and times, so reading a few
nodes of one analysis decompresses far more than it uses. The cache holds the same float32 values uncompressed, one flat
file per h5 file, arranged so that a training sample is ONE short contiguous read (also fast on a hard disk):
  - per analysis times x nodes x rows, with the nodes in a fixed random order (node_order). `count` consecutive nodes
    from a random start are then `count` random nodes of the mesh;
  - x, y, z are repeated at every time (their time-0 values), so one time holds everything of a stage-1 pair at n >= 1;
  - rows without any value in the analysis and label rows are left out.
It also holds mu, s of table A and table B of every stage-1 pair (analysis, n), computed from all nodes. A sample read
from the cache (stage1_pair_nodes) equals the full read followed by node selection bit for bit. A cache is rebuilt when
its h5 file changes (size, modification time) or the kept analyses change.

Compressed cache (cache_compress, 2026-12-30): the same values, cut into blocks of BLOCK nodes per analysis and time and
each block compressed on its own (bytes shuffled, zlib level 1): <cache>.z + <cache>.zidx.npy (byte offset of every
block). About 40 % of the plain cache on the structural files; a sample reads the one or two blocks it needs. Reads
give the same values bit for bit as the plain cache.

The rotation augmentation (augment.py) also needs the covariance of every vector and tensor group of every stage-1
pair; ensure_moments writes it once next to the statistics (<cache>.moments.npy), read from the cache itself.
"""
import dataclasses
import hashlib
import json
import os
import shutil
import time
import zlib
from dataclasses import dataclass, field
from typing import Optional

import h5py
import numpy as np

from general_modules.augment import N_GROUP, group_moments
from general_modules.names import INDEX, N_NAME, TABLE_A_NAMES, TABLE_B_NAMES
from general_modules.preprocess import statistics

IGNORED_ROWS = ("node_type", "part_id")      # label rows that AI-CAE4ALL files may carry; not channels
CACHE_VERSION = "v5"                         # v5 (2026-12-29): statistics rows have 56 names (node_area, node_volume)


@dataclass
class Table:
    """One table: names (K,) closed-name indices, y (N, K) float64 with 0 where missing, B (N, K) bool."""
    names: np.ndarray
    y: np.ndarray
    B: np.ndarray

    @staticmethod
    def from_channels(channels, order, n_nodes):
        """channels: name -> n_nodes values (NaN = missing). Channels follow `order`; a channel without any value is
        dropped."""
        names, ys, bs = [], [], []
        for name in order:
            if name not in channels:
                continue
            ch = np.asarray(channels[name], np.float64)
            present = np.isfinite(ch)
            if not present.any():
                continue
            names.append(INDEX[name])
            ys.append(np.where(present, ch, 0.0))
            bs.append(present)
        if not names:
            return Table(np.zeros(0, np.int64), np.zeros((n_nodes, 0)), np.zeros((n_nodes, 0), bool))
        return Table(np.array(names, np.int64), np.stack(ys, 1), np.stack(bs, 1))

    @property
    def K(self):
        return len(self.names)

    @property
    def N(self):
        return self.y.shape[0]


@dataclass(frozen=True)
class Layout:
    """Which row of nodal_data holds which name (read from metadata/feature_names)."""
    rows_a: tuple                            # ((name, row), ...) in TABLE_A_NAMES order
    rows_b: tuple                            # ((name, row), ...) in TABLE_B_NAMES order, coordinates first

    @staticmethod
    def from_feature_names(names, path=""):
        unknown = [n for n in names if n not in INDEX and n not in IGNORED_ROWS]
        if unknown:
            raise ValueError(f"{path}: rows {unknown} are not in the name table (names.py) nor {IGNORED_ROWS}")
        if len(set(names)) != len(names):
            raise ValueError(f"{path}: repeated row names in feature_names")
        missing = [c for c in ("x", "y", "z") if c not in names]
        if missing:
            raise ValueError(f"{path}: coordinate rows {missing} missing")
        row = {n: r for r, n in enumerate(names)}
        return Layout(tuple((n, row[n]) for n in TABLE_A_NAMES if n in row),
                      tuple((n, row[n]) for n in TABLE_B_NAMES if n in row))

    def only(self, channels):
        """The same layout with only the named channels (config key `channels`); the coordinates are always kept.
        Empty = all channels."""
        if not channels:
            return self
        keep = set(channels) | {"x", "y", "z"}
        return Layout(tuple(p for p in self.rows_a if p[0] in keep), tuple(p for p in self.rows_b if p[0] in keep))

    def known(self, n_name):
        """The same layout without the names a model with the first n_name names of names.py does not know (names
        appended later, e.g. node_area for a model trained before 2026-12-29). 0 = keep all."""
        if not n_name:
            return self
        return Layout(tuple(p for p in self.rows_a if INDEX[p[0]] < n_name),
                      tuple(p for p in self.rows_b if INDEX[p[0]] < n_name))


def read_layout(f, path):
    """Checks the file (SI, known row names) and returns its Layout."""
    system = f.attrs.get("unit_system")
    system = system.decode() if isinstance(system, bytes) else system
    if system != "SI":
        raise ValueError(f"{path}: unit_system is {system!r}, not 'SI'; refusing to read it")
    names = [x.decode() if isinstance(x, bytes) else str(x) for x in f["metadata/feature_names"][()]]
    return Layout.from_feature_names(names, path)


BLOCK = 512                                  # nodes per compressed block (cache_compress)
ZLIB_LEVEL = 1                               # 1, 4 and 6 give 40, 39, 38 % of the plain cache: the fastest is kept


def pack_block(a):
    """float32 array -> compressed bytes (bytes of each float shuffled first, as the h5 shuffle filter)."""
    return zlib.compress(np.ascontiguousarray(np.ascontiguousarray(a, np.float32).view(np.uint8).reshape(-1, 4).T)
                         .tobytes(), ZLIB_LEVEL)


def unpack_block(b, rows):
    """pack_block's bytes -> float32 (count, rows)."""
    u = np.frombuffer(zlib.decompress(b), np.uint8)
    return np.ascontiguousarray(u.reshape(4, -1).T).view(np.float32).reshape(-1, rows)


# ------------------------------------------------------------------------------------------------------- file access
_FILES = {}
_STORES = {}
_STATS = {}


def _file(path):
    """h5py file handle, opened once per process (handles are not passed to worker processes)."""
    key = (os.getpid(), path)
    if key not in _FILES:
        _FILES[key] = h5py.File(path, "r")
    return _FILES[key]


def _read_into(file, start_byte, view):
    key = (os.getpid(), file)
    if key not in _STORES:
        _STORES[key] = open(file, "rb", buffering=0)
    _STORES[key].seek(start_byte)
    done = 0
    while done < len(view):
        got = _STORES[key].readinto(view[done:])
        if not got:
            raise OSError(f"{file} ends before byte {start_byte + len(view)}")
        done += got


def _read(file, start, count):
    """`count` float32 values of a cache file from value number `start`, in one read (file opened once per process)."""
    out = np.empty(count, np.float32)
    _read_into(file, 4 * start, memoryview(out).cast("B"))
    return out


_ZINDEX = {}


def _read_block(file, number, rows):
    """Block `number` of a compressed cache file -> float32 (nodes, rows)."""
    key = (os.getpid(), file)
    if key not in _ZINDEX:
        _ZINDEX[key] = np.load(file + "idx.npy", mmap_mode="r")
    start, end = int(_ZINDEX[key][number]), int(_ZINDEX[key][number + 1])
    buf = bytearray(end - start)
    _read_into(file, start, memoryview(buf))
    return unpack_block(bytes(buf), rows)


def close_cache_files():
    """Closes every cache file this process holds (before the cache is deleted; Windows cannot delete open files)."""
    for d in (_STORES, _ZINDEX, _MOMENTS, _STATS):
        for v in d.values():
            if hasattr(v, "close"):
                v.close()
            elif hasattr(v, "_mmap") and v._mmap is not None:
                v._mmap.close()
        d.clear()


def _stats(file):
    """Precomputed statistics of a cache (arrays (pairs, n_name), NaN = channel absent), loaded once per process."""
    key = (os.getpid(), file)
    if key not in _STATS:
        with np.load(file) as z:
            _STATS[key] = {k: z[k] for k in z.files}
    return _STATS[key]


@dataclass
class Analysis:
    """One analysis of one file. Nothing is held in memory; every call reads the rows it needs."""
    key: str                                 # dataset name (file stem)
    path: str
    group: str                               # id under data/
    n_nodes: int
    times: int                               # stored times n = 0 ... times-1 (time 0 included)
    layout: Layout = field(repr=False)
    store: Optional[tuple] = field(default=None, repr=False)   # (cache file, offset, stored rows, file rows) or None
    stats: Optional[tuple] = field(default=None, repr=False)   # (statistics file, first row) of the cache, or None

    @property
    def steps(self):
        """Number of steps n -> n+1."""
        return self.times - 1

    def _check_time(self, n):
        if not 0 <= n < self.times:
            raise IndexError(f"time {n} outside 0 ... {self.times - 1}")

    def _check_step(self, n):
        if not 0 <= n < self.steps:
            raise IndexError(f"step {n} -> {n + 1} outside 0 ... {self.steps - 1}")

    def node_order(self):
        """The fixed random order of the nodes, (N,): the same in every process and for every way of reading."""
        seed = hashlib.sha256(f"{self.key}/{self.group}".encode()).digest()[:8]
        return np.random.default_rng([int.from_bytes(seed, "little"), self.n_nodes]).permutation(self.n_nodes)

    def block_nodes(self, start, count):
        """Mesh node numbers of the block of `count` nodes from place `start` of node_order (wraps around)."""
        return self.node_order()[(start + np.arange(count)) % self.n_nodes]

    def _rows(self, n):
        """rows x N float64 at time n in mesh order, NaN = no value; x, y, z always at time 0."""
        self._check_time(n)
        if self.store is not None:
            out = np.empty((self.store[3], self.n_nodes))
            out[:, self.node_order()] = self._stored(n, 0, self.n_nodes)
            return out
        arr = _file(self.path)["data"][self.group]["nodal_data"]
        out = np.asarray(arr[:, n, :], np.float64)
        if n:
            xyz = [r for name, r in self.layout.rows_b if name in ("x", "y", "z")]
            out[xyz] = np.stack([arr[r, 0, :] for r in xyz])
        return out

    def _stored(self, n, start, count):
        """rows x count float64 at time n from the cache: the block of node_order that starts at `start` (wraps)."""
        file, offset, rows, n_rows = self.store
        if file.endswith(".z"):                             # compressed cache: offset = number of the first block
            place = (start + np.arange(count)) % self.n_nodes
            per_time = -(-self.n_nodes // BLOCK)
            values = np.empty((count, len(rows)), np.float32)
            for b in np.unique(place // BLOCK):
                at = place // BLOCK == b
                values[at] = _read_block(file, offset + n * per_time + int(b), len(rows))[place[at] - b * BLOCK]
            out = np.full((n_rows, count), np.nan)
            out[rows] = values.T
            return out
        first = min(count, self.n_nodes - start)
        place = offset + n * self.n_nodes * len(rows)
        parts = [_read(file, place + start * len(rows), first * len(rows))]
        if first < count:
            parts.append(_read(file, place, (count - first) * len(rows)))
        out = np.full((n_rows, count), np.nan)
        out[rows] = np.concatenate(parts).reshape(count, len(rows)).T
        return out

    def _table_a(self, rows):
        return Table.from_channels({n: rows[r] for n, r in self.layout.rows_a}, TABLE_A_NAMES, rows.shape[1])

    def _table_b(self, rows):
        return Table.from_channels({n: rows[r] for n, r in self.layout.rows_b}, TABLE_B_NAMES, rows.shape[1])

    def table_a(self, n):
        """Table A: physics field at time n."""
        return self._table_a(self._rows(n))

    def table_b(self, n):
        """Table B: coordinates (time 0) + condition rows at time n+1, i.e. what is given for the step n -> n+1."""
        self._check_step(n)
        return self._table_b(self._rows(n + 1))

    def _pair(self, n, read):
        """(table A at n, table B of the step that leads to n); read(time) gives the rows of one time."""
        m = max(n, 1)
        self._check_step(m - 1)
        now = read(n)
        return self._table_a(now), self._table_b(now if m == n else read(m))

    def stage1_pair(self, n):
        """Stage-1 sample at time n: table A at n and table B of the step that leads to n (n-1 -> n; 0 -> 1 for
        n = 0)."""
        return self._pair(n, self._rows)

    def pair_statistics(self, n):
        """Precomputed (mu, s) by closed name (n_name,) of table A and of table B of stage1_pair(n)."""
        file, row = self.stats
        z = _stats(file)
        return (z["mu_a"][row + n], z["s_a"][row + n]), (z["mu_b"][row + n], z["s_b"][row + n])

    def pair_moments(self, n):
        """augment.group_moments of the full stage1_pair(n): from the data cache (ensure_moments), else computed."""
        if self.stats is None:
            return group_moments(self.stage1_pair(n))
        file, row = self.stats
        m = _moments(moments_file(file))[row + n]
        if len(m) < N_GROUP:                     # cache written before groups were appended: those are absent (NaN)
            m = np.concatenate([m, np.full((N_GROUP - len(m), 6, 6), np.nan)])
        return m

    def stage1_pair_nodes(self, n, start, count):
        """stage1_pair(n) at the nodes block_nodes(start, count) only, plus the statistics of the full tables as (mu, s)
        aligned with the channels of each returned table. Needs the data cache; one short read for n >= 1. Equal to
        the full pair followed by node selection (channels without a value at these nodes are dropped)."""
        table_a, table_b = self._pair(n, lambda time: self._stored(time, start, count))
        (mu_a, s_a), (mu_b, s_b) = self.pair_statistics(n)
        return table_a, table_b, (mu_a[table_a.names], s_a[table_a.names]), (mu_b[table_b.names], s_b[table_b.names])

    def stage2_step(self, n, start=0, count=0):
        """Stage-2 sample of the step n -> n+1: [table A at n, table B of the step, table A at n+1], their statistics
        [(mu, s), ...] of ALL nodes aligned with each table's channels, and `nodes`.
        count = 0 (or >= all nodes): the full tables, nodes = None.
        Else the block block_nodes(start, count): with the data cache the tables hold only these nodes (one short read
        per time) and nodes = None; without it the tables are full and nodes = the block, for normalize(table, nodes,
        stats). Either way normalize(table, nodes, stats) gives the same result."""
        self._check_step(n)
        block = 0 < count < self.n_nodes
        if block and self.store is not None:
            now, nxt = self._stored(n, start, count), self._stored(n + 1, start, count)
        else:
            now, nxt = self._rows(n), self._rows(n + 1)
        tables = [self._table_a(now), self._table_b(nxt), self._table_a(nxt)]
        if self.stats is not None:                                       # B of the step n -> n+1 belongs to pair n+1
            (a_now, _), (a_next, b_step) = self.pair_statistics(n), self.pair_statistics(n + 1)
            stats = [(mu[t.names], s[t.names]) for t, (mu, s) in zip(tables, (a_now, b_step, a_next))]
        else:
            stats = [statistics(t.y, t.B, t.names) for t in tables]
        nodes = self.block_nodes(start, count) if block and self.store is None else None
        return tables, stats, nodes

    def step_moments(self, n):
        """(group moments of table A at n, group moments of table B of the step n -> n+1 and of table A at n+1), for
        augment.augment_step."""
        return self.pair_moments(n), self.pair_moments(n + 1)

    def edges(self):
        """(2, E) int64: the undirected mesh edges of the analysis, each stored once (data/{id}/mesh_edge)."""
        group = _file(self.path)["data"][self.group]
        if "mesh_edge" not in group:
            raise ValueError(f"{self.path}: analysis {self.group} has no mesh_edge; this processor needs the mesh")
        edges = np.asarray(group["mesh_edge"][()], np.int64)
        if edges.ndim != 2 or edges.shape[0] != 2:
            raise ValueError(f"{self.path}: mesh_edge of analysis {self.group} has shape {edges.shape}, not (2, E)")
        return edges


def moments_file(stats_file):
    return stats_file[:-len(".stats.npz")] + ".moments.npy"


_MOMENTS = {}


def _moments(file):
    key = (os.getpid(), file)
    if key not in _MOMENTS:
        _MOMENTS[key] = np.load(file, mmap_mode="r")
    return _MOMENTS[key]


def _moments_item(item):
    """(first stats row, times x n_group x 6 x 6) of one analysis (a, layout with every channel)."""
    a, layout = item
    full = dataclasses.replace(a, layout=layout)
    rows = [full._rows(t) for t in range(full.times)]
    return a.stats[1], np.stack([group_moments(full._pair(n, lambda time_: rows[time_])) for n in range(full.times)])


def ensure_moments(analyses, wait_hours=12.0):
    """Writes <cache>.moments.npy (pairs x n_group x 6 x 6, see augment.group_moments) once for every data cache the
    analyses use: read from the cache (all nodes, every channel) and written atomically. Several processes may start
    at once: the first one takes a lock file and writes, the others wait for the file."""
    by_file = {}
    for a in analyses:
        if a.stats is not None:
            by_file.setdefault(a.stats[0], []).append(a)
    for stats_file, items in by_file.items():
        target = moments_file(stats_file)
        if os.path.exists(target):
            continue
        lock = target + ".lock"
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            print(f"waiting for another process to write {target} (delete {lock} if no process does) ...", flush=True)
            t0 = time.time()
            while not os.path.exists(target):
                if time.time() - t0 > 3600 * wait_hours:
                    raise TimeoutError(f"{target} not written after {wait_hours} h; is {lock} left over?")
                time.sleep(20)
            continue
        try:
            print(f"writing the group moments of {len(items)} analyses to {target} ...", flush=True)
            out = np.full((len(_stats(stats_file)["mu_a"]), N_GROUP, 6, 6), np.nan)
            t0, layouts = time.time(), {}
            for a in items:
                if a.path not in layouts:
                    with h5py.File(a.path, "r") as f:
                        layouts[a.path] = read_layout(f, a.path)              # every channel, not `channels`
            work = [(a, layouts[a.path]) for a in items]
            # UCAE_CACHE_WORKERS > 1: that many processes compute the analyses (one process is CPU-bound here);
            # every analysis fills its own rows, so the file is the same as with one process
            workers = int(os.environ.get("UCAE_CACHE_WORKERS", "1") or 1)
            pool = None
            if workers > 1:
                import multiprocessing
                pool = multiprocessing.get_context("spawn").Pool(workers)
                results = pool.imap_unordered(_moments_item, work, chunksize=8)
            else:
                results = map(_moments_item, work)
            try:
                for i, (first, moments) in enumerate(results):
                    out[first:first + len(moments)] = moments
                    if (i + 1) % max(1, len(items) // 10) == 0:
                        print(f"  {i + 1}/{len(items)} analyses, {time.time() - t0:.0f} s", flush=True)
            finally:
                if pool is not None:
                    pool.terminate()
            tmp = f"{target[:-4]}.{os.getpid()}.tmp.npy"
            np.save(tmp, out)
            os.replace(tmp, target)
        finally:
            os.remove(lock)


# ---------------------------------------------------------------------------------------------- opening a dataset
def file_path(folder, name, split):
    return f"{folder}/{name}" + (".h5" if split == "train" else "_infer.h5")


def _digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def _sorted_groups(f):
    return sorted(f["data"], key=lambda k: (len(k), k))


def _kept_groups(name, folder, split, cache_dir, limit=0):
    """Ids of the analyses to use. Training: without analyses that repeat a validation or an earlier training one.
    With limit > 0 the scan stops after `limit` kept analyses (and nothing is cached)."""
    path = file_path(folder, name, split)
    with h5py.File(path, "r") as f:
        groups = _sorted_groups(f)
    if split != "train":
        return groups[:limit] if limit else groups
    infer = file_path(folder, name, "infer")
    stamp = [(os.path.getsize(p), os.path.getmtime(p)) for p in (path, infer) if os.path.exists(p)]
    cache = None
    if cache_dir and not limit:
        key = hashlib.sha256(repr((path, stamp)).encode()).hexdigest()[:12]
        cache = f"{cache_dir}/kept_{name}_{key}.json"
        if os.path.exists(cache):
            with open(cache, encoding="utf-8") as fh:
                return json.load(fh)
    # Reads every analysis of both files once (hours for the largest files, CPU and disk only, GPU idle); the list is
    # cached, so this happens once per file. A progress line every minute, so a waiting run is not silent.
    t0 = last = time.time()

    def progress(i, n, what):
        nonlocal last
        if time.time() - last >= 60:
            last = time.time()
            print(f"  {name}: checking for repeated analyses, {what} {i}/{n} ({time.time() - t0:.0f} s)", flush=True)
    print(f"{name}: checking {len(groups)} training analyses for repeats of each other and of the test file "
          f"(once; CPU and disk only, the GPU waits) ...", flush=True)
    seen = set()
    if os.path.exists(infer):
        with h5py.File(infer, "r") as f:
            tg = _sorted_groups(f)
            for i, g in enumerate(tg):
                seen.add(_digest(f["data"][g]["nodal_data"][()]))
                progress(i + 1, len(tg), "test file")
    kept = []
    with h5py.File(path, "r") as f:
        for i, g in enumerate(groups):
            h = _digest(f["data"][g]["nodal_data"][()])
            if h not in seen:
                seen.add(h)
                kept.append(g)
                if len(kept) == limit:
                    break
            progress(i + 1, len(groups), "training file")
    print(f"{name}: {len(kept)} of {len(groups)} training analyses kept ({time.time() - t0:.0f} s)", flush=True)
    if cache:
        os.makedirs(cache_dir, exist_ok=True)
        with open(cache + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(kept, fh)
        os.replace(cache + ".tmp", cache)
    return kept


def _cache_index(name, path, layout, groups, cache_dir, compress=False):
    """{group: ((file, offset, stored rows, file rows), (statistics file, first row))} of the data cache of one h5
    file; written first when missing (see top). compress: the compressed cache (its own name; offset = first block)."""
    stamp = (CACHE_VERSION, os.path.basename(path), os.path.getsize(path), os.path.getmtime(path), groups)
    if compress:
        stamp += (("zlib-blocks", BLOCK),)          # added only when compressed: plain caches keep their names
    tag = hashlib.sha256(repr(stamp).encode()).hexdigest()[:12]
    base = f"{cache_dir}/data_{os.path.splitext(os.path.basename(path))[0]}_{tag}"
    if not os.path.exists(base + ".json"):
        _write_cache(name, path, layout, groups, base, compress)
    with open(base + ".json", encoding="utf-8") as fh:
        index = json.load(fh)
    data_file = base + (".z" if compress else ".f32")
    return {g: ((data_file, offset, rows, n_rows), (base + ".stats.npz", first))
            for g, (offset, rows, n_rows, first) in index.items()}


def cache_files(analyses):
    """Every file of the data caches that these analyses read (data, block index, statistics, moments, index)."""
    out = set()
    for a in analyses:
        if a.store is not None:
            out.add(a.store[0])
            if a.store[0].endswith(".z"):
                out.add(a.store[0] + "idx.npy")
        if a.stats is not None:
            base = a.stats[0][:-len(".stats.npz")]
            out |= {a.stats[0], moments_file(a.stats[0]), base + ".json"}
    return sorted(out)


def delete_cache(analyses):
    """Deletes the data caches these analyses read (delete_cache_at_end) and returns the bytes freed. The kept-list
    files (kept_*.json, a few kB) stay."""
    close_cache_files()
    freed = 0
    for f in cache_files(analyses):
        if os.path.exists(f):
            size = os.path.getsize(f)
            try:
                os.remove(f)
                freed += size
            except OSError as e:                     # still open in another process (Windows): left, said
                print(f"  could not delete {f}: {e}")
    return freed


def stored_rows(x, layout):
    """The rows of x (rows x times x nodes) that the cache keeps: named channels with at least one value."""
    named = sorted({r for _, r in layout.rows_a + layout.rows_b})
    return [r for r in named if np.isfinite(x[r]).any()]


def stored_array(x, layout, rows, order):
    """x (rows x times x nodes) as it is written to the cache: times x nodes x stored rows, float32, nodes in `order`,
    x, y, z of time 0 at every time."""
    out = np.ascontiguousarray(x[rows][:, :, order].transpose(1, 2, 0), np.float32)
    for name, r in layout.rows_b:
        if name in ("x", "y", "z"):
            out[:, :, rows.index(r)] = out[0, :, rows.index(r)]
    return out


def _write_cache(name, path, layout, groups, base, compress=False):
    os.makedirs(os.path.dirname(base), exist_ok=True)
    with h5py.File(path, "r") as f:
        need = sum(4 * int(np.prod(f["data"][g]["nodal_data"].shape)) for g in groups)
    free = shutil.disk_usage(os.path.dirname(base)).free
    if need > 0.9 * free:
        raise OSError(f"the data cache of {path} needs up to {need / 1e9:.1f} GB, {os.path.dirname(base)} has "
                      f"{free / 1e9:.1f} GB free; set use_data_cache false or move cache_dir")
    data_file = base + (".z" if compress else ".f32")
    print(f"writing the data cache of {path} ({len(groups)} analyses, at most {need / 1e9:.2f} GB"
          + (", compressed to about 40 %" if compress else "") + f") to {data_file} ...", flush=True)
    blocks = [0]                                 # compressed: byte offset of every block, then the end
    index, offset, first, t0 = {}, 0, 0, time.time()
    out = {k: [] for k in ("mu_a", "s_a", "mu_b", "s_b")}
    # UCAE_CACHE_WORKERS > 1: that many processes decode the analyses (the single process is CPU-bound on h5
    # decoding); this process writes them in the same order, so the cache is byte-identical to the 1-process one.
    workers = int(os.environ.get("UCAE_CACHE_WORKERS", "1") or 1)
    pool = None
    if workers > 1:
        import multiprocessing
        pool = multiprocessing.get_context("spawn").Pool(workers, _cache_worker_init, (name, path, layout, compress))
        items = pool.imap(_cache_item, groups, chunksize=4)
    else:
        _cache_worker_init(name, path, layout, compress)
        items = map(_cache_item, groups)
    try:
        with open(data_file + ".tmp", "wb") as fh:
            for i, (g, stored, rows, n_rows, times, parts) in enumerate(items):
                if compress:                             # stored = list of compressed blocks (time-major)
                    index[g] = [len(blocks) - 1, rows, n_rows, first]
                    for b in stored:
                        fh.write(b)
                        blocks.append(blocks[-1] + len(b))
                else:
                    stored.tofile(fh)
                    index[g] = [offset, rows, n_rows, first]
                    offset += stored.size
                first += times
                for k, v in parts.items():
                    out[k].extend(v)
                if (i + 1) % max(1, len(groups) // 10) == 0:
                    print(f"  {i + 1}/{len(groups)} analyses, {time.time() - t0:.0f} s", flush=True)
    finally:
        if pool is not None:
            pool.terminate()
        if "file" in _CACHE_WORKER:
            _CACHE_WORKER["file"].close()
        _CACHE_WORKER.clear()
    if compress:
        np.save(base + ".zidx.tmp.npy", np.array(blocks, np.int64))
        os.replace(base + ".zidx.tmp.npy", data_file + "idx.npy")
    os.replace(data_file + ".tmp", data_file)
    np.savez(base + ".stats.tmp.npz", **{k: np.array(v).reshape(-1, N_NAME) for k, v in out.items()})
    os.replace(base + ".stats.tmp.npz", base + ".stats.npz")
    with open(base + ".json.tmp", "w", encoding="utf-8") as fh:
        json.dump(index, fh)
    os.replace(base + ".json.tmp", base + ".json")


_CACHE_WORKER = {}


def _cache_worker_init(name, path, layout, compress=False):
    _CACHE_WORKER.clear()
    _CACHE_WORKER.update(name=name, path=path, layout=layout, compress=compress, file=h5py.File(path, "r"))


def _cache_item(g):
    """One analysis as the cache writer needs it: (group, stored array, stored rows, file rows, times, statistics)."""
    w = _CACHE_WORKER
    x = w["file"]["data"][g]["nodal_data"][()]
    a = Analysis(w["name"], w["path"], g, x.shape[2], x.shape[1], w["layout"])
    rows = stored_rows(x, w["layout"])
    parts = {k: [] for k in ("mu_a", "s_a", "mu_b", "s_b")}
    _append_statistics(parts, a, x)
    stored = stored_array(x, w["layout"], rows, a.node_order())         # times x nodes x stored rows
    if w["compress"]:                          # compressed here, in the worker: blocks of BLOCK nodes, time by time
        stored = [pack_block(stored[t, s:s + BLOCK]) for t in range(stored.shape[0])
                  for s in range(0, stored.shape[1], BLOCK)]
    return g, stored, rows, x.shape[0], a.times, parts


def _append_statistics(out, a, x):
    """mu, s of table A and table B of every stage-1 pair (a, n), from all nodes (x = rows x times x nodes)."""
    xyz = [r for name, r in a.layout.rows_b if name in ("x", "y", "z")]

    def read(n):
        rows = np.asarray(x[:, n], np.float64)
        rows[xyz] = x[xyz, 0]
        return rows

    for n in range(a.times):
        for kind, table in zip("ab", a._pair(n, read)):
            full_mu, full_s = np.full(N_NAME, np.nan), np.full(N_NAME, np.nan)
            if table.K:
                full_mu[table.names], full_s[table.names] = statistics(table.y, table.B, table.names)
            out[f"mu_{kind}"].append(full_mu)
            out[f"s_{kind}"].append(full_s)


def open_dataset(name, folder, split, limit=0, cache_dir=None, use_cache=False, channels=(), n_name=0, compress=False):
    """All analyses of the file <name>.h5 (split 'train') or <name>_infer.h5 (split 'infer') in `folder`; limit > 0
    keeps only the first ones. use_cache: read the values from the data cache in cache_dir (written first when
    missing). channels: use only these channels (plus the coordinates); empty = all. The cache always holds every
    channel and the statistics of every channel, so changing `channels` does not rebuild it (statistics are per channel,
    so they do not depend on which other channels are kept). n_name > 0: drop the names of the file that a model with
    only the first n_name names does not know (Layout.known); 0 = all. compress: the compressed data cache
    (cache_compress)."""
    if split not in ("train", "infer"):
        raise ValueError(split)
    if use_cache and not cache_dir:
        raise ValueError("use_data_cache needs cache_dir")
    path = file_path(folder, name, split)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found (dataset {name!r}, split {split})")
    with h5py.File(path, "r") as f:
        layout = read_layout(f, path)
    groups = _kept_groups(name, folder, split, cache_dir, limit)
    store = _cache_index(name, path, layout, groups, cache_dir, compress) if use_cache else {}
    used = layout.only(channels)
    dropped = [n for n, _ in used.rows_a + used.rows_b if n_name and INDEX[n] >= n_name]
    if dropped:
        print(f"  {name} ({split}): channels {dropped} are not among the model's {n_name} names; left out")
    used = used.known(n_name)
    out = []
    with h5py.File(path, "r") as f:
        for g in groups:
            rows, times, nodes = f["data"][g]["nodal_data"].shape
            if times < 2:
                raise ValueError(f"{path}: analysis {g} has {times} stored time; time 0 and at least one more needed")
            out.append(Analysis(name, path, g, nodes, times, used, *store.get(g, (None, None))))
    return out
