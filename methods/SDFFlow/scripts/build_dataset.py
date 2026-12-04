"""
Build an SDFFlow HDF5 dataset from a directory of meshes or from the synthetic
analytic shape family.

Usage:
    python scripts/build_dataset.py --output dataset/synthetic64.h5 --synthetic 64
    python scripts/build_dataset.py --output dataset/brackets.h5 --mesh_dir ./meshes

HDF5 layout (one group per shape):
    shapes/00000/surface_points   (S, 3) float32   normalized coords in [-0.9, 0.9]
    shapes/00000/surface_normals  (S, 3) float32
    shapes/00000/sdf_points       (Q, 3) float32   near-surface + uniform queries
    shapes/00000/sdf_values       (Q,)   float32   negative inside, positive outside
    shapes/00000/cond             (C,)   float32   geometric descriptors
    shapes/00000 attrs: source (+ center, scale, original_faces, processed_faces,
                        repair_path, area_retention, added_area,
                        body_count, genus, and
                        canonical_rotation / group when requested, for real
                        meshes)
    root attrs: num_shapes, cond_names, num_near, num_uniform, and builder
                provenance num_surface, max_faces, sharp_edge_fraction,
                sharp_edge_angle, near_sigmas (float array), seed, sdf_backend
                ('igl' | 'open3d' | 'trimesh' | 'analytic' for --synthetic),
                plus repair, min_area_retention, repair_fallback,
                winding_resolution, canonicalize, include_list, split_groups,
                fixed_frame (empty = per-shape normalization) for --mesh_dir builds

Repair (--repair) runs trimesh's cheap tier, then MeshFix. MeshFix closes a
mesh by keeping only what it can stitch and capping what it cannot, so its
output is checked against the surface it was given, point by point: it is
rejected when less than --min_area_retention of the input surface lies on it,
or when more than --max_added_area of its own surface lies on no input face,
and --repair_fallback winding then rebuilds the surface from the generalized
winding number (general_modules/winding_remesh.py) instead of skipping it.
The per-shape repair_path attr records which tier produced each shape:
none | trimesh | meshfix | winding.
"""

import os
import sys

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import argparse
import glob
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
from tqdm import tqdm

# Run from methods/SDFFlow as `python scripts/<name>.py`: general_modules lives
# one directory up.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from general_modules.sdf_sampling import (
    COND_NAMES,
    canonical_rotation,
    mesh_descriptors,
    normalize_mesh,
    sample_mesh_sdf,
    sdf_backend_name,
    synthetic_sample,
)

MESH_EXTENSIONS = ('*.stl', '*.obj', '*.ply', '*.off')

MESHFIX_TIMEOUT_S = 45

# Fraction of the pre-MeshFix surface area MeshFix must keep. On the raw MCB
# castle nuts (seams that share no vertices) it kept a median 24% of the faces,
# and normalize_mesh then scaled the fragment to fill the box: 270 of the 1263
# ex3 train labels built without this check were such fragments.
DEFAULT_MIN_AREA_RETENTION = 0.8
# Fraction of the MeshFix surface allowed to lie on no input face. A total-area
# ratio cannot see a capped bore -- the cap replaces the area MeshFix dropped --
# and 77 of the 1650 MCB nuts came out of MeshFix with genus 0 while passing an
# 80% area-ratio check: sampled ones lay 12-43% off the input surface and kept
# only 51-98% of it, against 0-0.8% off for a clean MeshFix close.
DEFAULT_MAX_ADDED_AREA = 0.05
# A surface point "lies on" the other surface within this fraction of the input
# bounding-box diagonal.
SURFACE_MATCH_TOL = 0.005
SURFACE_MATCH_POINTS = 20000


def _meshfix_worker_target(vertices, faces, queue):
    import pymeshfix

    try:
        meshfix = pymeshfix.MeshFix(vertices, faces)
        meshfix.repair(joincomp=True, remove_smallest_components=False)
        queue.put((meshfix.points, meshfix.faces))
    except Exception:
        queue.put(None)


def _meshfix_repair_with_timeout(vertices, faces, timeout_s=MESHFIX_TIMEOUT_S):
    """Run pymeshfix's repair() in its own subprocess with a hard kill on timeout.

    pymeshfix wraps a C++ library that can loop forever on certain degenerate,
    non-manifold input (observed hanging a whole 16-worker MCB build on one
    pathological nut mesh); it isn't interruptible from Python once inside the
    C call, so the only way to reclaim a wedged repair is to kill the process
    running it. Returns (points, faces) or None if it timed out or errored.

    The result is read BEFORE the join: a child blocks in ``queue.put`` until
    the parent drains the pipe, so joining first deadlocked every repair whose
    output exceeded the pipe buffer (~64 kB, a few thousand faces) and turned
    a 0.1 s MeshFix success into a 45 s timeout and a skipped mesh.
    """
    import queue as queue_module

    ctx = mp.get_context('spawn')
    queue = ctx.Queue()
    proc = ctx.Process(target=_meshfix_worker_target, args=(vertices, faces, queue))
    proc.start()
    try:
        result = queue.get(timeout=timeout_s)
    except queue_module.Empty:
        result = None
    proc.join(5)
    if proc.is_alive():
        proc.terminate()
        proc.join()
    return result
DEFAULT_NEAR_SIGMAS = '0.01,0.05'


def parse_near_sigmas(text):
    """'0.01,0.05' -> (0.01, 0.05); any length >= 1 of positive floats."""
    parts = [p.strip() for p in str(text).replace(';', ',').split(',') if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError('--near_sigmas needs at least one value')
    try:
        values = tuple(float(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f'--near_sigmas must be comma-separated floats: {text!r}') from exc
    if any(not np.isfinite(v) or v <= 0 for v in values):
        raise argparse.ArgumentTypeError(
            f'--near_sigmas values must be positive and finite: {text!r}')
    return values


FIXED_FRAME_LIMIT = 0.95


def parse_fixed_frame(text):
    """'cx,cy,cz,scale' -> (cx, cy, cz, scale) with a positive finite scale."""
    try:
        values = tuple(float(p) for p in str(text).split(','))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f'--fixed_frame must be CX,CY,CZ,SCALE: {text!r}') from exc
    if len(values) != 4 or not all(np.isfinite(values)) or values[3] <= 0:
        raise argparse.ArgumentTypeError(f'--fixed_frame must be CX,CY,CZ,SCALE with SCALE > 0: {text!r}')
    return values


def apply_fixed_frame(mesh, frame):
    """(mesh, center, scale) like normalize_mesh, but in one dataset-wide frame."""
    center = np.asarray(frame[:3], dtype=np.float64)
    scale = float(frame[3])
    mesh = mesh.copy()
    mesh.apply_translation(-center)
    mesh.apply_scale(scale)
    reach = float(np.abs(mesh.bounds).max())
    if reach > FIXED_FRAME_LIMIT:
        raise ValueError(f'leaves the fixed frame: |coord| reaches {reach:.3f} > {FIXED_FRAME_LIMIT}')
    return mesh, center, scale


def main():
    parser = argparse.ArgumentParser(description='SDFFlow dataset builder')
    parser.add_argument('--output', type=str, required=True, help='Output HDF5 path')
    parser.add_argument('--mesh_dir', type=str, default=None, help='Directory of input meshes')
    parser.add_argument('--synthetic', type=int, default=0, help='Number of synthetic shapes')
    parser.add_argument('--num_surface', type=int, default=16384)
    parser.add_argument('--num_near', type=int, default=65536)
    parser.add_argument('--num_uniform', type=int, default=16384)
    parser.add_argument('--near_sigmas', type=parse_near_sigmas, default=DEFAULT_NEAR_SIGMAS,
                        help='Comma-separated Gaussian scales for near-surface queries; '
                             'each near point picks one uniformly at random '
                             f'(default {DEFAULT_NEAR_SIGMAS})')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--repair', action='store_true',
                        help='Conservatively repair small holes before watertightness validation')
    parser.add_argument('--max_faces', type=int, default=0,
                        help='Simplify real meshes above this face count (0 disables)')
    parser.add_argument('--sharp_edge_fraction', type=float, default=0.0,
                        help='Fraction of surface points routed onto sharp edges '
                             '(Dora-style Sharp Edge Sampling; 0 disables)')
    parser.add_argument('--sharp_edge_angle', type=float, default=0.5236,
                        help='Dihedral angle (radians) above which an edge is '
                             'treated as sharp (default 30 deg)')
    parser.add_argument('--min_area_retention', type=float, default=DEFAULT_MIN_AREA_RETENTION,
                        help='With --repair: reject a MeshFix result on which less than this '
                             'fraction of the input surface lies (0 disables; default '
                             f'{DEFAULT_MIN_AREA_RETENTION})')
    parser.add_argument('--max_added_area', type=float, default=DEFAULT_MAX_ADDED_AREA,
                        help='With --repair: reject a MeshFix result when more than this fraction '
                             'of its surface lies on no input face, e.g. a capped bore (1 '
                             f'disables; default {DEFAULT_MAX_ADDED_AREA})')
    parser.add_argument('--repair_fallback', choices=('none', 'winding'), default='none',
                        help='With --repair: what to do when MeshFix fails, times out or is '
                             'rejected by --min_area_retention or --max_added_area. none skips '
                             'the mesh; winding '
                             'rebuilds it from the generalized winding number')
    parser.add_argument('--winding_resolution', type=int, default=192,
                        help='Grid resolution of the winding fallback along the longest side')
    parser.add_argument('--canonicalize', choices=('none', 'inertia'), default='none',
                        help='inertia: rotate each shape so its symmetry axis is z and its '
                             'outermost corner is +x before normalization (MCB nuts); none '
                             'keeps the file orientation')
    parser.add_argument('--fixed_frame', type=parse_fixed_frame, default=None,
                        help='CX,CY,CZ,SCALE: one frame for every shape, normalized = (x - C) * SCALE, '
                             'instead of each shape centred and scaled to its own box. For families whose '
                             'absolute size and placement are design quantities (cars: length, height, '
                             'ground plane); a shape that leaves [-0.95, 0.95]^3 is skipped')
    parser.add_argument('--include_list', type=str, default=None,
                        help='Text file of mesh stems (file names without extension), one per '
                             'line; only these meshes are built')
    parser.add_argument('--split_groups', type=str, default=None,
                        help='CSV of stem,group (header row allowed). With --infer_output, whole '
                             'groups go to one side of the split; the group is also stored as '
                             'the per-shape "group" attr, which split_by_parent reads')
    parser.add_argument('--workers', type=int, default=0,
                        help='Parallel real-mesh workers (0 or 1 runs sequentially)')
    parser.add_argument('--append_missing', action='store_true',
                        help='Append sources not already recorded in an existing HDF5 file')
    parser.add_argument('--infer_output', type=str, default=None,
                        help='If given (with --mesh_dir), split the found meshes once, '
                             'seeded by --seed, and write the held-out fraction here instead '
                             'of reprocessing them: --output gets the rest. Mirrors the exN.h5 '
                             '/ exN_infer.h5 convention used by the other method repos.')
    parser.add_argument('--infer_fraction', type=float, default=0.2,
                        help='Fraction of meshes routed to --infer_output (default 0.2, i.e. an '
                             '80/20 split); ignored without --infer_output')
    args = parser.parse_args()

    if (args.mesh_dir is None) == (args.synthetic == 0):
        raise SystemExit('Specify exactly one of --mesh_dir or --synthetic N')
    if args.infer_output is not None:
        if args.mesh_dir is None:
            raise SystemExit('--infer_output requires --mesh_dir')
        if args.append_missing:
            raise SystemExit('--infer_output and --append_missing are mutually exclusive')
        if not (0.0 < args.infer_fraction < 1.0):
            raise SystemExit('--infer_fraction must be in (0, 1)')

    # argparse applies `type` to string defaults, but be explicit in case the
    # default is ever handed in as a tuple.
    near_sigmas = args.near_sigmas
    if isinstance(near_sigmas, str):
        near_sigmas = parse_near_sigmas(near_sigmas)
    near_sigmas = tuple(float(s) for s in near_sigmas)

    rng = np.random.default_rng(args.seed)
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    if args.append_missing and args.synthetic > 0:
        raise SystemExit('--append_missing is supported only with --mesh_dir')

    # Provenance: which signed-distance backend labels the real meshes. The
    # synthetic family uses the exact analytic SDF instead.
    sdf_backend = 'analytic' if args.synthetic > 0 else sdf_backend_name()
    print(f'near_sigmas: {list(near_sigmas)}  sdf_backend: {sdf_backend}')

    groups = _read_split_groups(args.split_groups) if args.split_groups else {}
    if groups and args.infer_output is None:
        print('NOTE: --split_groups without --infer_output only records the per-shape group attr')
    if args.repair_fallback == 'winding' and args.workers > 1:
        # The winding number runs in torch: one thread per worker, or N workers
        # x all cores oversubscribe the machine. Spawned workers read this when
        # they first import torch.
        os.environ.setdefault('OMP_NUM_THREADS', '1')

    def write_root_attrs(h5, written, split_role=None, split_sibling=None):
        h5.attrs['num_shapes'] = written
        h5.attrs['cond_names'] = COND_NAMES
        h5.attrs['num_near'] = args.num_near
        h5.attrs['num_uniform'] = args.num_uniform
        # Builder provenance (all of the run's sampling knobs, so a dataset can
        # be rebuilt or audited without the shell history).
        h5.attrs['num_surface'] = int(args.num_surface)
        h5.attrs['max_faces'] = int(args.max_faces)
        h5.attrs['sharp_edge_fraction'] = float(args.sharp_edge_fraction)
        h5.attrs['sharp_edge_angle'] = float(args.sharp_edge_angle)
        h5.attrs['near_sigmas'] = np.asarray(near_sigmas, dtype=np.float64)
        h5.attrs['seed'] = int(args.seed)
        h5.attrs['sdf_backend'] = str(sdf_backend)
        if split_role is not None:
            h5.attrs['split_role'] = split_role
            h5.attrs['split_fraction'] = float(args.infer_fraction)
            h5.attrs['split_seed'] = int(args.seed)
            h5.attrs['split_sibling'] = os.path.abspath(split_sibling)
            h5.attrs['split_by'] = 'group' if groups else 'mesh'
        if args.mesh_dir is not None:
            h5.attrs['repair'] = bool(args.repair)
            h5.attrs['min_area_retention'] = float(args.min_area_retention)
            h5.attrs['max_added_area'] = float(args.max_added_area)
            h5.attrs['repair_fallback'] = str(args.repair_fallback)
            h5.attrs['winding_resolution'] = int(args.winding_resolution)
            h5.attrs['canonicalize'] = str(args.canonicalize)
            # [] = per-shape normalize_mesh; else (cx, cy, cz, scale) shared by every shape.
            h5.attrs['fixed_frame'] = np.asarray(args.fixed_frame if args.fixed_frame else [], dtype=np.float64)
            h5.attrs['include_list'] = os.path.abspath(args.include_list) if args.include_list else ''
            h5.attrs['split_groups'] = os.path.abspath(args.split_groups) if args.split_groups else ''

    if args.synthetic > 0:
        with h5py.File(args.output, 'w') as h5:
            shapes_grp = h5.require_group('shapes')
            written = 0
            for i in tqdm(range(args.synthetic), desc='Synthetic shapes'):
                sample, cond = synthetic_sample(
                    rng, args.num_surface, args.num_near, args.num_uniform,
                    near_sigmas=near_sigmas)
                _write_shape(shapes_grp, written, sample, cond, source=f'synthetic_{i}')
                written += 1
            write_root_attrs(h5, written)
        print(f'\nWrote {written} shapes to {args.output}')
        if written == 0:
            raise SystemExit('Dataset is empty.')
        return

    paths = sorted(p for ext in MESH_EXTENSIONS
                   for p in glob.glob(os.path.join(args.mesh_dir, '**', ext), recursive=True))
    if not paths:
        raise SystemExit(f'No meshes found under {args.mesh_dir}')
    print(f'Found {len(paths)} meshes')
    if args.include_list:
        with open(args.include_list, encoding='utf-8') as handle:
            include = {line.strip() for line in handle if line.strip()}
        paths = [p for p in paths if _stem(p) in include]
        print(f'--include_list keeps {len(paths)} meshes ({len(include)} stems listed)')
        if not paths:
            raise SystemExit('No mesh matches --include_list')
    if groups:
        missing = [p for p in paths if _stem(p) not in groups]
        if missing:
            raise SystemExit(f'{len(missing)} meshes have no group in --split_groups, '
                             f'e.g. {missing[0]}')

    h5_mode = 'a' if args.append_missing and os.path.exists(args.output) else 'w'
    with h5py.File(args.output, h5_mode) as h5:
        shapes_grp = h5.require_group('shapes')
        written = len(shapes_grp)
        if args.append_missing:
            existing_sources = {
                os.path.normcase(str(grp.attrs.get('source', '')))
                for grp in shapes_grp.values()
            }
            paths = [
                path for path in paths
                if os.path.normcase(path) not in existing_sources
            ]
            print(f'Processing {len(paths)} sources missing from the existing dataset')

        infer_paths = set()
        if args.infer_output is not None and groups:
            infer_paths = _group_split(paths, groups, args.infer_fraction, rng)
            n_groups = len({groups[_stem(p)] for p in paths})
            n_infer_groups = len({groups[_stem(p)] for p in infer_paths})
            print(f'Split by group: {len(paths) - len(infer_paths)} train / {len(infer_paths)} '
                  f'infer meshes, {n_groups - n_infer_groups} / {n_infer_groups} groups '
                  f'(seed {args.seed}, infer_fraction {args.infer_fraction})')
        elif args.infer_output is not None:
            shuffled = rng.permutation(len(paths))
            n_infer = round(len(paths) * args.infer_fraction)
            infer_paths = {paths[i] for i in shuffled[:n_infer]}
            print(f'Split: {len(paths) - len(infer_paths)} train / {len(infer_paths)} infer '
                  f'(seed {args.seed}, infer_fraction {args.infer_fraction})')

        tasks = [
            (path, args.num_surface, args.num_near, args.num_uniform,
             args.seed + i, args.repair, args.max_faces,
             args.sharp_edge_fraction, args.sharp_edge_angle, near_sigmas,
             {'min_area_retention': args.min_area_retention,
              'max_added_area': args.max_added_area,
              'repair_fallback': args.repair_fallback,
              'winding_resolution': args.winding_resolution,
              'canonicalize': args.canonicalize,
              'fixed_frame': args.fixed_frame,
              'group': groups.get(_stem(path))})
            for i, path in enumerate(paths)
        ]

        infer_h5 = h5py.File(args.infer_output, 'w') if args.infer_output is not None else None
        try:
            infer_grp = infer_h5.require_group('shapes') if infer_h5 is not None else None
            written_infer = 0

            def consume(result):
                nonlocal written, written_infer
                if infer_h5 is not None and result.get('path') in infer_paths:
                    written_infer += _consume_mesh_result(infer_grp, written_infer, result)
                else:
                    written += _consume_mesh_result(shapes_grp, written, result)

            repair_paths = {}

            def consume_counted(result):
                key = result.get('repair_path', 'error' if 'error' in result else 'none')
                repair_paths[key] = repair_paths.get(key, 0) + 1
                consume(result)

            if args.workers > 1:
                # 'spawn', not the platform default 'fork': sdf_sampling imports
                # open3d at module scope (for the banner below) before any pool
                # exists, which initializes open3d's native TBB thread pool in
                # this process. Forking after that leaves every worker with a
                # half-inherited thread pool (fork only preserves the calling
                # thread; TBB's worker threads and their internal locks do not
                # survive it), so workers deadlock in futex waits the first time
                # they touch open3d. 'spawn' gives each worker a clean interpreter
                # that imports open3d fresh, with no pre-fork thread-pool state.
                with ProcessPoolExecutor(max_workers=args.workers,
                                          mp_context=mp.get_context('spawn')) as executor:
                    for result in tqdm(executor.map(_process_mesh, tasks, chunksize=1),
                                        total=len(tasks), desc='Meshes'):
                        consume_counted(result)
            else:
                for task in tqdm(tasks, desc='Meshes'):
                    consume_counted(_process_mesh(task))
            print(f'Repair paths: {repair_paths}')

            write_root_attrs(h5, written,
                              split_role='train' if infer_h5 is not None else None,
                              split_sibling=args.infer_output)
            if infer_h5 is not None:
                write_root_attrs(infer_h5, written_infer, split_role='infer',
                                  split_sibling=args.output)
        finally:
            if infer_h5 is not None:
                infer_h5.close()

    print(f'\nWrote {written} shapes to {args.output}')
    if args.infer_output is not None:
        print(f'Wrote {written_infer} shapes to {args.infer_output}')
    if written == 0 or (args.infer_output is not None and written_infer == 0):
        raise SystemExit('Dataset is empty.')


def _process_mesh(task):
    """Load, optionally repair/simplify, normalize, and sample one real mesh.

    This function stays module-level so it is picklable by Windows spawn workers.
    HDF5 writes remain in the parent process.
    """
    import trimesh

    (path, num_surface, num_near, num_uniform, seed, repair, max_faces,
     sharp_edge_fraction, sharp_edge_angle, near_sigmas) = task[:10]
    opts = task[10] if len(task) > 10 else {}
    min_area_retention = float(opts.get('min_area_retention', 0.0))
    max_added_area = float(opts.get('max_added_area', 1.0))
    try:
        mesh = trimesh.load(path, force='mesh')
        if repair and mesh.is_empty:
            mesh = _load_partial_ascii_stl(path, trimesh)
        original_faces = len(mesh.faces)
        repair_path = 'none'
        area_retention, added_area = 1.0, 0.0

        if repair and not mesh.is_watertight:
            repair_path = 'trimesh'
            mesh.remove_unreferenced_vertices()
            mesh.merge_vertices()
            mesh.update_faces(mesh.unique_faces())
            mesh.update_faces(mesh.nondegenerate_faces())
            trimesh.repair.fix_normals(mesh, multibody=True)
            trimesh.repair.fill_holes(mesh)

        if repair and not mesh.is_watertight:
            before = mesh
            reason = 'MeshFix failed or timed out'
            try:
                fixed = _meshfix_repair_with_timeout(mesh.vertices, mesh.faces)
            except (ImportError, RuntimeError, ValueError):
                fixed = None
            if fixed is not None:
                points, faces = fixed
                candidate = trimesh.Trimesh(vertices=points, faces=faces, process=True)
                trimesh.repair.fix_normals(candidate, multibody=True)
                if not candidate.is_watertight:
                    reason = 'MeshFix output is not watertight'
                else:
                    retention, added = _surface_match(before, candidate, seed)
                    if retention < min_area_retention:
                        reason = (f'MeshFix kept {retention:.0%} of the surface '
                                  f'(< --min_area_retention {min_area_retention:g})')
                    elif added > max_added_area:
                        reason = (f'{added:.0%} of the MeshFix surface lies on no input face '
                                  f'(> --max_added_area {max_added_area:g})')
                    else:
                        mesh, repair_path = candidate, 'meshfix'
                        area_retention, added_area = retention, added
                        reason = None
            if reason is not None:
                if opts.get('repair_fallback', 'none') != 'winding':
                    return {'path': path, 'error': reason, 'repair_path': 'rejected'}
                mesh = _winding_fallback(before, int(opts.get('winding_resolution', 192)))
                if mesh is None:
                    return {'path': path, 'error': f'{reason}; winding fallback found no solid',
                            'repair_path': 'rejected'}
                repair_path = 'winding'
                # Recorded, not gated: winding is the last tier, so the numbers
                # say how far it moved the surface rather than decide anything.
                area_retention, added_area = _surface_match(before, mesh, seed)

        if not mesh.is_watertight:
            return {'path': path, 'error': 'not watertight after preprocessing',
                    'repair_path': 'rejected'}

        if max_faces > 0 and len(mesh.faces) > max_faces:
            simplified = mesh.simplify_quadric_decimation(face_count=max_faces)
            # Some otherwise valid DeepJEB meshes acquire boundary edges during
            # decimation. Keep the repaired full-resolution mesh in that case.
            if simplified.is_watertight:
                mesh = simplified

        rotation = None
        if opts.get('canonicalize', 'none') == 'inertia':
            rotation, _ = canonical_rotation(mesh, seed=seed)
            transform = np.eye(4)
            transform[:3, :3] = rotation
            mesh = mesh.copy()
            mesh.apply_transform(transform)

        processed_faces = len(mesh.faces)
        if opts.get('fixed_frame') is not None:
            mesh, center, scale = apply_fixed_frame(mesh, opts['fixed_frame'])
        else:
            mesh, center, scale = normalize_mesh(mesh)
        sample = sample_mesh_sdf(
            mesh, num_surface, num_near, num_uniform,
            near_sigmas=near_sigmas,
            rng=np.random.default_rng(seed),
            sharp_edge_fraction=sharp_edge_fraction,
            sharp_edge_angle=sharp_edge_angle)
        cond = mesh_descriptors(mesh)
        body_count = int(mesh.body_count)
        result = {
            'path': path,
            'sample': sample,
            'cond': cond,
            'center': center,
            'scale': scale,
            'original_faces': original_faces,
            'processed_faces': processed_faces,
            'repair_path': repair_path,
            'area_retention': area_retention,
            'added_area': added_area,
            'body_count': body_count,
            # Watertight here, so Euler's formula gives the total genus.
            'genus': int(round((2 * body_count - int(mesh.euler_number)) / 2)),
            'group': opts.get('group'),
        }
        if rotation is not None:
            result['canonical_rotation'] = rotation
        return result
    except Exception as exc:
        return {'path': path, 'error': str(exc)}


def _surface_match(before, after, seed):
    """(kept, added) between a mesh and its repaired version, by surface sampling.

    kept is the fraction of ``before``'s area within SURFACE_MATCH_TOL of
    ``after``; added is the fraction of ``after``'s area farther than that from
    every face of ``before`` (caps, bridges, invented walls). Both are area
    weighted because sample_surface draws points uniformly by area.
    """
    import trimesh

    from general_modules.winding_remesh import _unsigned_distance

    tol = SURFACE_MATCH_TOL * float(np.linalg.norm(before.extents))
    p_before, _ = trimesh.sample.sample_surface(before, SURFACE_MATCH_POINTS, seed=seed)
    p_after, _ = trimesh.sample.sample_surface(after, SURFACE_MATCH_POINTS, seed=seed)
    kept = float((_unsigned_distance(after.vertices, after.faces, p_before) <= tol).mean())
    added = float((_unsigned_distance(before.vertices, before.faces, p_after) > tol).mean())
    return kept, added


def _winding_fallback(mesh, resolution):
    """Winding-number remesh, then drop floaters below MIN_BODY_FRACTION."""
    import trimesh

    from general_modules.mesh_extraction import MIN_BODY_FRACTION
    from general_modules.winding_remesh import winding_remesh

    out, _ = winding_remesh(mesh, resolution=resolution)
    if out is None:
        return None
    if out.body_count > 1:
        bodies = out.split(only_watertight=False)
        floor = MIN_BODY_FRACTION * len(out.faces)
        largest = max(len(b.faces) for b in bodies)
        kept = [b for b in bodies if len(b.faces) >= floor or len(b.faces) == largest]
        out = trimesh.util.concatenate(kept) if len(kept) > 1 else kept[0]
    return out


def _stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def _read_split_groups(csv_path):
    """{stem: group} from a stem,group CSV; a header row is skipped."""
    import csv

    groups = {}
    with open(csv_path, newline='', encoding='utf-8') as handle:
        for row in csv.reader(handle):
            if len(row) < 2 or not row[0].strip():
                continue
            if not groups and row[0].strip().lower() in ('stem', 'file_id', 'id', 'name'):
                continue
            groups[row[0].strip()] = row[1].strip()
    if not groups:
        raise SystemExit(f'--split_groups {csv_path} has no stem,group rows')
    return groups


def _group_split(paths, groups, infer_fraction, rng):
    """Whole groups go to infer, in seeded random order, until infer_fraction of the meshes."""
    members = {}
    for p in paths:
        members.setdefault(groups[_stem(p)], []).append(p)
    names = sorted(members)
    target = round(len(paths) * infer_fraction)
    infer = set()
    for i in rng.permutation(len(names)):
        if len(infer) >= target:
            break
        infer.update(members[names[i]])
    return infer


def _load_partial_ascii_stl(path, trimesh_module):
    """Salvage complete triangles from a truncated ASCII STL.

    A small number of DeepJEB files end part-way through their final facet.
    Both trimesh and VTK reject the complete file, although all preceding
    triangles are valid. MeshFix closes the resulting boundary afterward.
    """
    vertices = []
    with open(path, 'rb') as handle:
        for line in handle:
            stripped = line.lstrip()
            if not stripped.startswith(b'vertex '):
                continue
            point = np.fromstring(stripped[7:], sep=' ', dtype=np.float64)
            if point.size == 3 and np.isfinite(point).all():
                vertices.append(point)

    vertices = np.asarray(vertices, dtype=np.float64)
    vertices = vertices[:len(vertices) // 3 * 3]
    if len(vertices) == 0:
        raise ValueError('STL contains no complete triangles')
    faces = np.arange(len(vertices), dtype=np.int64).reshape(-1, 3)
    return trimesh_module.Trimesh(vertices=vertices, faces=faces, process=True)


def _consume_mesh_result(shapes_grp, written, result):
    if 'error' in result:
        print(f"  [skip] {result['path']}: {result['error']}")
        return 0

    grp = _write_shape(
        shapes_grp, written, result['sample'], result['cond'],
        source=result['path'])
    grp.attrs['center'] = result['center']
    grp.attrs['scale'] = result['scale']
    grp.attrs['original_faces'] = result['original_faces']
    grp.attrs['processed_faces'] = result['processed_faces']
    for key in ('repair_path', 'area_retention', 'added_area', 'body_count', 'genus'):
        if key in result:
            grp.attrs[key] = result[key]
    if result.get('canonical_rotation') is not None:
        grp.attrs['canonical_rotation'] = np.asarray(result['canonical_rotation'], dtype=np.float64)
    if result.get('group') is not None:
        grp.attrs['group'] = str(result['group'])
    return 1


def _write_shape(shapes_grp, index, sample, cond, source=''):
    grp = shapes_grp.create_group(f'{index:05d}')
    for key, arr in sample.items():
        grp.create_dataset(key, data=arr, compression='gzip', compression_opts=4)
    grp.create_dataset('cond', data=cond)
    grp.attrs['source'] = source
    return grp


if __name__ == '__main__':
    main()
