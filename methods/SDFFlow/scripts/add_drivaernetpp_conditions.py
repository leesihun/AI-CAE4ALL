#!/usr/bin/env python3
"""
Append DrivAerNet++ drag labels to an SDFFlow HDF5 as the ``cond_extra`` sidecar.

    python scripts/add_drivaernetpp_conditions.py \
        --h5 ../../dataset/geometry_generation/ex2_drivaernetpp.h5 \
        --cd_csv D:/CAE_datasets_raw/drivaernetpp/DrivAerNetPlusPlus_Cd_8k_Updated.csv \
        --area_csv D:/CAE_datasets_raw/drivaernetpp/DrivAerNetPlusPlus_CarDesign_Areas.csv \
        --dims_csv D:/CAE_datasets_raw/drivaernetpp_build/out/dims.csv --dry_run
    python scripts/add_drivaernetpp_conditions.py --list_names

The join key is the per-shape ``source`` attr's file stem (the car id, e.g.
``.../shells/F_D_WM_WW_0864.ply`` -> ``F_D_WM_WW_0864``) against the first
column of each CSV. Same refuse-first CLI contract as
``add_drivaerml_conditions.py``, against ``general_modules.drivaernetpp_conditions``.

What is written (root of the HDF5, append-only, nothing else is touched):

    cond_extra                 float32 [num_shapes, k]   row i = shape i
    cond_extra_names           attr: array of str, length k
    cond_extra_source          attr: "<cd_csv> + <area_csv>"
    cond_extra_transforms      attr: JSON {name: 'identity'}
    cond_extra_created         attr: ISO-8601 timestamp
    cond_extra_csv_columns     attr: JSON {name: source}
    cond_extra_missing_count   attr: int, rows written with a NaN
    cond_extra_missing_rows    attr: int32 indices of those rows
"""

import argparse
import csv
import datetime
import json
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from general_modules.drivaernetpp_conditions import (
    DIM_NAMES, DRIVAERNETPP_CONDITIONS, SIDECAR_CREATED_ATTR, SIDECAR_CSV_COLUMNS_ATTR,
    SIDECAR_DATASET, SIDECAR_MISSING_ATTR, SIDECAR_MISSING_ROWS_ATTR,
    SIDECAR_NAMES_ATTR, SIDECAR_SOURCE_ATTR, SIDECAR_TRANSFORMS_ATTR,
    all_names, car_id_from_source, describe, to_stored, value)

EXIT_OK = 0
EXIT_REFUSED = 2
MISSING_ROWS_ATTR_CAP = 8192


class Refusal(Exception):
    """A precondition the user must resolve (unmatched shapes, existing sidecar, ...)."""


def parse_names(arg, have_dims=False):
    if arg is None or not str(arg).strip():
        return [n for n in all_names() if have_dims or n not in DIM_NAMES]
    names = [p.strip().lower() for p in str(arg).split(',') if p.strip()]
    if not names:
        raise Refusal('--names parsed to an empty list')
    unknown = [n for n in names if n not in DRIVAERNETPP_CONDITIONS]
    if unknown:
        raise Refusal(f'Unknown DrivAerNet++ condition name(s) {unknown}. Registered: {all_names()}')
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise Refusal(f'--names contains duplicates: {dupes}')
    if not have_dims and any(n in DIM_NAMES for n in names):
        raise Refusal(f'{[n for n in names if n in DIM_NAMES]} need --dims_csv')
    return names


def load_dims_csv(path):
    """car_id,<DIM_NAMES...> with a header row -> {car_id: {name: value}}."""
    if not os.path.isfile(path):
        raise Refusal(f'dims CSV not found: {path}')
    with open(path, 'r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        missing = [n for n in DIM_NAMES if n not in (reader.fieldnames or [])]
        if missing or 'car_id' not in (reader.fieldnames or []):
            raise Refusal(f'{path} needs columns car_id,{",".join(DIM_NAMES)}; missing {missing}')
        rows = {rec['car_id'].strip(): {n: float(rec[n]) for n in DIM_NAMES} for rec in reader}
    if not rows:
        raise Refusal(f'dims CSV {path} has no data rows')
    return rows


def load_two_column_csv(path):
    """First column = car id, second = value; the header row is skipped (any non-numeric second cell)."""
    if not os.path.isfile(path):
        raise Refusal(f'CSV not found: {path}')
    rows = {}
    with open(path, 'r', encoding='utf-8-sig', errors='replace', newline='') as f:
        for rec in csv.reader(f):
            if len(rec) < 2 or not rec[0].strip():
                continue
            try:
                rows[rec[0].strip()] = float(rec[1])
            except ValueError:
                continue
    if not rows:
        raise Refusal(f'CSV {path} has no numeric data rows')
    return rows


def read_h5_shapes(h5_path):
    if not os.path.isfile(h5_path):
        raise Refusal(f'HDF5 not found: {h5_path}')
    with h5py.File(h5_path, 'r') as h5:
        if 'shapes' not in h5:
            raise Refusal(f'{h5_path} has no "shapes" group; is it an SDFFlow dataset?')
        shapes = h5['shapes']
        num_shapes = int(h5.attrs.get('num_shapes', len(shapes)))
        base_names = [str(n) for n in h5.attrs.get('cond_names', [])]
        entries = []
        for idx in range(num_shapes):
            grp = shapes.get(f'{idx:05d}')
            if grp is None:
                raise Refusal(f'shape group {idx:05d} is missing although num_shapes={num_shapes}')
            source = grp.attrs.get('source')
            entries.append((idx, source, car_id_from_source(source)))
        exists = SIDECAR_DATASET in h5
    return num_shapes, base_names, entries, exists


def build_matrix(names, entries, cd_rows, area_rows, dims_rows=None):
    matrix = np.full((len(entries), len(names)), np.nan, dtype=np.float64)
    unmatched = []
    for idx, source, car_id in entries:
        if car_id is None or (car_id not in cd_rows and car_id not in area_rows):
            unmatched.append((idx, source, car_id))
            continue
        for j, name in enumerate(names):
            matrix[idx, j] = to_stored(name, value(name, car_id, cd_rows, area_rows, dims_rows))
    matched = np.ones(len(entries), dtype=bool)
    for idx, _, _ in unmatched:
        matched[idx] = False
    nonfinite = {name: int((~np.isfinite(matrix[matched, j])).sum())
                 for j, name in enumerate(names) if (~np.isfinite(matrix[matched, j])).any()}
    return matrix.astype(np.float32), unmatched, nonfinite


def print_table(names, matrix):
    print(f'Value statistics over {matrix.shape[0]} shapes:')
    print(f'{"name":<20} {"n":>6} {"mean":>11} {"std":>11} {"min":>11} {"max":>11}')
    for j, name in enumerate(names):
        col = matrix[:, j].astype(np.float64)
        col = col[np.isfinite(col)]
        if col.size == 0:
            print(f'{name:<20} {0:>6d}')
            continue
        print(f'{name:<20} {col.size:>6d} {col.mean():>11.5g} {col.std():>11.5g} '
              f'{col.min():>11.5g} {col.max():>11.5g}')


def write_sidecar(h5_path, names, matrix, cd_csv, area_csv, overwrite, missing_count, dims_csv=None):
    with h5py.File(h5_path, 'r+') as h5:
        if SIDECAR_DATASET in h5:
            if not overwrite:
                raise Refusal(f'{h5_path} already has {SIDECAR_DATASET!r}; pass --overwrite to replace it')
            del h5[SIDECAR_DATASET]
        h5.create_dataset(SIDECAR_DATASET, data=matrix.astype(np.float32))
        h5.attrs[SIDECAR_NAMES_ATTR] = np.array(names, dtype=h5py.string_dtype(encoding='utf-8'))
        h5.attrs[SIDECAR_SOURCE_ATTR] = f'{os.path.abspath(cd_csv)} + {os.path.abspath(area_csv)}' + (
            f' + {os.path.abspath(dims_csv)}' if dims_csv else '')
        h5.attrs[SIDECAR_TRANSFORMS_ATTR] = json.dumps({n: 'identity' for n in names})
        h5.attrs[SIDECAR_CREATED_ATTR] = datetime.datetime.now().isoformat(timespec='seconds')
        h5.attrs[SIDECAR_CSV_COLUMNS_ATTR] = json.dumps(
            {n: DRIVAERNETPP_CONDITIONS[n]['source'] for n in names})
        h5.attrs[SIDECAR_MISSING_ATTR] = int(missing_count)
        missing_rows = np.flatnonzero((~np.isfinite(matrix)).any(axis=1))
        h5.attrs[SIDECAR_MISSING_ROWS_ATTR] = missing_rows[:MISSING_ROWS_ATTR_CAP].astype(np.int32)


def verify(h5_path, names, matrix):
    from general_modules.sdf_dataset import SDFShapeDataset, read_cond_extra

    with h5py.File(h5_path, 'r') as h5:
        stored_names, stored = read_cond_extra(h5)
    if stored_names != list(names):
        raise RuntimeError(f'verify: names round-trip mismatch {stored_names} != {list(names)}')
    if stored.shape != matrix.shape or not np.array_equal(np.isfinite(stored), np.isfinite(matrix)) \
            or not np.array_equal(np.nan_to_num(stored), np.nan_to_num(matrix)):
        raise RuntimeError('verify: sidecar values do not round-trip')
    ds = SDFShapeDataset(h5_path, [0], num_encoder_points=1, num_query_points=1, deterministic=True)
    try:
        cond = ds.get_cond(0)
        if ds.cond_names != ds.base_cond_names + list(names) or cond.shape[0] != ds.cond_dim:
            raise RuntimeError(f'verify: dataset merge failed: cond_names={ds.cond_names}')
        print(f'Verified: SDFShapeDataset reports cond_dim={ds.cond_dim} '
              f'({len(ds.base_cond_names)} geometric + {len(names)} DrivAerNet++)')
    finally:
        ds.close()


def build_parser():
    p = argparse.ArgumentParser(
        description='Append DrivAerNet++ drag labels to an SDFFlow HDF5 as cond_extra.',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--h5', help='SDFFlow HDF5 dataset to extend in place')
    p.add_argument('--cd_csv', help='DrivAerNetPlusPlus_Cd_8k_Updated.csv')
    p.add_argument('--area_csv', help='DrivAerNetPlusPlus_CarDesign_Areas.csv')
    p.add_argument('--dims_csv', default=None,
                   help='car_id,length_m,width_m,height_m,wheelbase_m,track_m,clearance_m measured on '
                        'the shells; required for those names')
    p.add_argument('--names', default=None,
                   help='Comma-separated condition names to store (default: every registered name; '
                        'the dimension names only with --dims_csv)')
    p.add_argument('--dry_run', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--allow_missing', action='store_true')
    p.add_argument('--list_names', action='store_true')
    return p


def run(args):
    if args.list_names:
        print('Registered DrivAerNet++ condition names (name <- source [unit, kind]):')
        for name in all_names():
            e = describe(name)
            print(f'  {name:<20} <- {e["source"]:<22} [{e["unit"]}, {e["kind"]}]')
        return EXIT_OK
    if not args.h5 or not args.cd_csv or not args.area_csv:
        raise Refusal('--h5, --cd_csv and --area_csv are required (or use --list_names)')

    names = parse_names(args.names, have_dims=bool(args.dims_csv))
    print(f'Conditions ({len(names)}): {names}')
    num_shapes, base_names, entries, exists = read_h5_shapes(args.h5)
    print(f'HDF5: {args.h5} -> {num_shapes} shapes, geometric cond_names={base_names}, '
          f'{SIDECAR_DATASET} {"present" if exists else "absent"}')
    if exists and not args.overwrite:
        if args.dry_run:
            print(f'NOTE: {SIDECAR_DATASET!r} already exists; a real run needs --overwrite')
        else:
            raise Refusal(f'{args.h5} already has {SIDECAR_DATASET!r}; pass --overwrite to replace it')

    cd_rows = load_two_column_csv(args.cd_csv)
    area_rows = load_two_column_csv(args.area_csv)
    dims_rows = load_dims_csv(args.dims_csv) if args.dims_csv else None
    print(f'cd_csv: {len(cd_rows)} rows; area_csv: {len(area_rows)} rows'
          + (f'; dims_csv: {len(dims_rows)} rows' if dims_rows else ''))

    matrix, unmatched, nonfinite = build_matrix(names, entries, cd_rows, area_rows, dims_rows)
    print(f'Join on car id: {num_shapes - len(unmatched)}/{num_shapes} shapes matched')
    if unmatched:
        for idx, source, car_id in unmatched[:20]:
            print(f'  unmatched shape {idx:05d}: source={source!r} -> id={car_id!r}')
        if not args.allow_missing:
            raise Refusal(f'{len(unmatched)} shape(s) have no CSV row; pass --allow_missing to write NaN rows')
        print(f'WARNING: --allow_missing: {len(unmatched)} shape(s) written as NaN rows')
    if nonfinite:
        print(f'Non-finite stored values among matched shapes: {nonfinite}')
        if not args.allow_missing:
            raise Refusal('non-finite stored values; drop those names with --names or pass --allow_missing')
        print('WARNING: --allow_missing: non-finite values written as NaN')

    print_table(names, matrix)
    missing_count = int((~np.isfinite(matrix)).any(axis=1).sum())
    if args.dry_run:
        print(f'DRY RUN: nothing written. Would create {SIDECAR_DATASET} float32 {tuple(matrix.shape)} in {args.h5}'
              + (' (replacing the existing sidecar)' if exists else ''))
        return EXIT_OK
    write_sidecar(args.h5, names, matrix, args.cd_csv, args.area_csv, args.overwrite, missing_count,
                  args.dims_csv)
    print(f'Wrote {SIDECAR_DATASET} float32 {tuple(matrix.shape)} to {args.h5}')
    verify(args.h5, names, matrix)
    return EXIT_OK


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except Refusal as exc:
        print(f'REFUSED: {exc}', file=sys.stderr)
        return EXIT_REFUSED


if __name__ == '__main__':
    sys.exit(main())
