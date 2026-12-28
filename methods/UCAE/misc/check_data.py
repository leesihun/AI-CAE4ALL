"""Checks structural .h5 files against the storage rules before training; reads only, writes nothing.

  python misc/check_data.py <file.h5> [<file.h5> ...] [--max-analyses 50]

Run from methods/UCAE. Errors (training would fail or learn something wrong) and warnings (worth a look) per file:
  - root attribute unit_system = "SI"; every row name in the name table (names.py) or node_type / part_id
  - nodal_data float32, rows x times x nodes, at least 2 stored times (time 0 included)
  - x, y, z finite at every node and equal at every time
  - no infinite values; NaN only as "no value"
  - material rows (youngs_modulus ... friction_coefficient) equal at every time
  - static analyses (no time_step value): table A at time 0 all zero or NaN (unloaded state)
  - traction rows: value only on part of the nodes (a loaded surface, not the whole body)
  - prescribed_displacement rows: some nodes fixed, some free
  - stored magnitudes plausible in SI (|displacement| < 10 m, |stress| < 1e11 Pa, E in 1e5 ... 1e13 Pa)
  - <name>.h5 and <name>_infer.h5: no analysis repeated byte for byte in both
Prints per file the rows, how many nodes carry each row, value ranges, times and node counts.
"""
import argparse
import hashlib
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from general_modules.data import IGNORED_ROWS, read_layout  # noqa: E402
from general_modules.names import TABLE_A_NAMES  # noqa: E402

MATERIAL = ("youngs_modulus", "poisson_ratio", "thermal_expansion", "density", "rayleigh_alpha", "rayleigh_beta",
            "yield_strength", "hardening_modulus", "hyperelastic_c10", "hyperelastic_d1", "friction_coefficient")
LIMITS = {"displacement": 10.0, "stress": 1e11}


def _names(f):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in f["metadata/feature_names"][()]]


def _groups(f):
    return sorted(f["data"], key=lambda k: (len(k), k))


def check_file(path, max_analyses=0):
    errors, warnings, info = [], [], []
    with h5py.File(path, "r") as f:
        try:
            read_layout(f, path)
        except ValueError as e:
            return [str(e)], [], []
        names = _names(f)
        row = {n: r for r, n in enumerate(names)}
        groups = _groups(f)
        if max_analyses:
            groups = groups[:max_analyses]
        n_transient = 0
        present = {n: 0 for n in names}            # analyses in which the row holds any value
        share = {n: [] for n in names}             # share of nodes with a value (last time)
        lo = {n: np.inf for n in names}
        hi = {n: -np.inf for n in names}
        times, nodes = set(), []
        for g in groups:
            ds = f["data"][g]["nodal_data"]
            where = f"{os.path.basename(path)} data/{g}"
            if ds.dtype != np.float32:
                warnings.append(f"{where}: dtype {ds.dtype}, expected float32")
            if ds.ndim != 3 or ds.shape[0] != len(names):
                errors.append(f"{where}: shape {ds.shape}, expected ({len(names)}, times, nodes)")
                continue
            x = ds[()].astype(np.float64)
            times.add(x.shape[1])
            nodes.append(x.shape[2])
            if x.shape[1] < 2:
                errors.append(f"{where}: {x.shape[1]} stored time; time 0 and at least one more needed")
            if np.isinf(x).any():
                errors.append(f"{where}: infinite values in rows "
                              f"{sorted({names[r] for r in np.where(np.isinf(x).any((1, 2)))[0]})}")
            xyz = x[[row["x"], row["y"], row["z"]]]
            if not np.isfinite(xyz).all():
                errors.append(f"{where}: x, y, z missing at some nodes")
            elif not np.allclose(xyz, xyz[:, :1]):
                warnings.append(f"{where}: x, y, z change over time (should be the undeformed position)")
            for n in MATERIAL:
                if n in row:
                    m = x[row[n]]
                    if not np.array_equal(np.isnan(m), np.isnan(m[:1]).repeat(m.shape[0], 0)) or \
                            not np.allclose(np.nan_to_num(m), np.nan_to_num(m[:1])):
                        warnings.append(f"{where}: {n} changes over time")
            transient = "time_step" in row and np.isfinite(x[row["time_step"]]).any()
            n_transient += transient
            if not transient:
                a0 = np.array([x[row[n], 0] for n in TABLE_A_NAMES if n in row])
                if a0.size and np.nanmax(np.abs(a0), initial=0) > 0:
                    warnings.append(f"{where}: static file, but results at time 0 are not zero (unloaded state)")
            for n in names:
                if n in IGNORED_ROWS:
                    continue
                v = x[row[n]]
                ok = np.isfinite(v)
                if ok.any():
                    present[n] += 1
                    share[n].append(ok[-1].mean())
                    lo[n], hi[n] = min(lo[n], v[ok].min()), max(hi[n], v[ok].max())
            for n in ("traction_x", "traction_y", "traction_z"):
                if n in row and np.isfinite(x[row[n], -1]).all():
                    warnings.append(f"{where}: {n} has a value at every node (should be the loaded surface only)")
            fixed = [n for n in names if n.startswith("prescribed_displacement")]
            if fixed and not any(np.isfinite(x[row[n], -1]).any() for n in fixed):
                warnings.append(f"{where}: no node is fixed")
        info.append(f"{len(groups)} analyses, stored times {sorted(times)}, nodes {min(nodes, default=0)} ... "
                    f"{max(nodes, default=0)}, {len(nodes) - n_transient} static, {n_transient} transient")
        for n in names:
            if n in IGNORED_ROWS:
                info.append(f"  {n:28s} (label row, not read)")
                continue
            if present[n] == 0:
                warnings.append(f"row {n} has no value in any analysis")
                continue
            info.append(f"  {n:28s} in {present[n]:5d} analyses, nodes with a value {np.mean(share[n]):6.1%}, "
                        f"range {lo[n]:+.3e} ... {hi[n]:+.3e}")
            for key, limit in LIMITS.items():
                if n.startswith(key) and max(abs(lo[n]), abs(hi[n])) > limit:
                    warnings.append(f"{n}: |value| up to {max(abs(lo[n]), abs(hi[n])):.3e}, not plausible in SI")
            if n == "youngs_modulus" and not (1e5 <= lo[n] and hi[n] <= 1e13):
                warnings.append(f"youngs_modulus {lo[n]:.3e} ... {hi[n]:.3e} Pa, not plausible in SI")
    return errors, warnings, info


def overlap(train, infer, max_analyses=0):
    """Analyses of the training file that repeat one of the validation file byte for byte."""
    def digests(path):
        with h5py.File(path, "r") as f:
            groups = _groups(f)[:max_analyses or None]
            return {hashlib.sha256(np.ascontiguousarray(f["data"][g]["nodal_data"][()])).hexdigest(): g
                    for g in groups}
    a, b = digests(train), digests(infer)
    return sorted(a[h] for h in set(a) & set(b))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--max-analyses", type=int, default=0, help="check only the first analyses of every file")
    args = ap.parse_args()
    bad = False
    for path in args.files:
        print(f"== {path}")
        errors, warnings, info = check_file(path, args.max_analyses)
        if path.endswith(".h5") and not path.endswith("_infer.h5") and os.path.exists(path[:-3] + "_infer.h5"):
            same = overlap(path, path[:-3] + "_infer.h5", args.max_analyses)
            if same:
                warnings.append(f"{len(same)} training analyses repeat a validation analysis (dropped in training): "
                                f"{same[:5]}")
        for line in info:
            print(line)
        for w in dict.fromkeys(warnings):
            print("WARNING", w)
        for e in dict.fromkeys(errors):
            print("ERROR", e)
        print(f"-> {len(errors)} errors, {len(set(warnings))} warnings")
        bad |= bool(errors)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
