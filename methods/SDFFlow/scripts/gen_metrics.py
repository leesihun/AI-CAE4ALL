#!/usr/bin/env python3
"""
Score an unconditional `mode sample` run as a generative model of the training distribution.

    python scripts/gen_metrics.py --samples ../../output/<run>/samples \
        --dataset ../../dataset/geometry_generation/ex1_deepjeb_fullres.h5 \
        --reference ../../dataset/geometry_generation/ex1_deepjeb_fullres_infer.h5 \
        --split_seed 42 --split_by_parent --train_ratio 0.8

Run from methods/SDFFlow in the SDFFlow environment (torch, h5py, trimesh); a GPU is used when
present. Writes <samples>/gen_metrics.json (+ _per_sample.json) and prints one JSON line.

The protocol is output/geogen_bench/eval_bench.py's (PointFlow / PVD / LION), so these numbers
line up with the geometry-generation baselines:

* 2048 surface points per shape (`--num_points`), all in the dataset's normalized frame (the
  sample STLs are written in it, so a model's scale or centering error counts against it; no
  per-shape renormalization). On a fixed-frame set whose shapes differ less than the 2048-point
  resampling noise (DrivAerNet++ cars: the same car resampled scores about the train-to-test
  nearest distance), raise it: the noise floor falls roughly as 1/num_points.
* Chamfer = the sum of the two mean squared nearest-neighbour distances.
* Two references:
    ref      every shape of --reference (the held-out-parent file, 424 DeepJEB shapes)
    valtest  the val + test shapes of --dataset under the training split (unseen parents);
             skipped when --train_ratio is 1.0 (no val/test). Pass the run's train_ratio
             (0.8 for a checkpoint trained before the key existed).
  each scored against the first n_ref valid samples (equal set sizes) by 1-NNA (leave-one-out
  1-NN accuracy over ref + generated; 0.5 is ideal),
  COV (share of reference shapes some sample is nearest to) and MMD (mean over reference
  shapes of the Chamfer to the nearest sample).
* Memorization: each sample's Chamfer to its nearest TRAIN shape (median), the same for the
  reference shapes as the yardstick, and the share of samples closer to a train shape than the
  5% quantile of the reference shapes' nearest-train distances (near copies).
* Meshes: valid (an STL was written; sample mode writes only valid ones), watertight, one body
  raw, and one body after dropping bodies under 0.5% of the faces (SDFFlow's floater rule).
Invalid samples are left out of the point metrics; the valid rate says how many.

Writes <samples>/gen_metrics<--tag>.json (summary) and gen_metrics<--tag>_per_sample.json (each
valid sample's nearest-train Chamfer and per reference its nearest-reference Chamfer, and each
reference shape's nearest-sample and nearest-train Chamfer), so the scores can be drawn as
histograms.
"""
import argparse
import glob
import json
import os
import re
import sys
import time
import zlib
from functools import partial

import h5py
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from general_modules.sdf_dataset import (  # noqa: E402
    _read_parent_keys, _split_indices_by_parent, _split_indices_plain)

NP = 2048   # default --num_points
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
STL_RE = re.compile(r'^sample_(\d+)_(\d+)\.stl$')


def subsample(pc, n, seed):
    rng = np.random.default_rng(seed)
    return pc[rng.choice(len(pc), n, replace=len(pc) < n)]


def load_clouds(h5_path, indices, seed=0, n_points=NP):
    with h5py.File(h5_path, 'r') as h5:
        shapes = h5['shapes']
        return np.stack([subsample(np.asarray(shapes[f'{int(i):05d}']['surface_points']), n_points,
                                   seed * 100003 + int(i)) for i in indices]).astype(np.float32)


def mesh_stats(path, n_points=NP):
    import trimesh
    m = trimesh.load(path, force='mesh', process=True)
    if len(m.faces) == 0:
        return None
    parts = m.split(only_watertight=False) if m.body_count > 1 else [m]
    nf = np.array([len(p.faces) for p in parts])
    tot = nf.sum()
    kept = int((nf >= 0.005 * tot).sum()) if len(parts) > 1 else 1
    pts, _ = trimesh.sample.sample_surface(m, n_points, seed=zlib.crc32(os.path.basename(path).encode()))
    return (dict(watertight=bool(m.is_watertight), bodies_raw=int(len(parts)), bodies_kept=kept),
            pts.astype(np.float32))


@torch.no_grad()
def cd_matrix(A, B, bs=64):
    """Chamfer between every A[i] and B[j]; A, B: [n, P, 3]."""
    At, Bt = torch.from_numpy(A).to(DEV), torch.from_numpy(B).to(DEV)
    M = torch.empty(len(A), len(B))
    for i in range(len(A)):
        a = At[i:i + 1]
        for j in range(0, len(B), bs):
            b = Bt[j:j + bs]
            d = torch.cdist(a.expand(len(b), -1, -1), b).pow(2)
            M[i, j:j + bs] = (d.min(2).values.mean(1) + d.min(1).values.mean(1)).cpu()
    return M.numpy()


def gen_metrics(Mrg, Mrr, Mgg):
    nr, ng = Mrg.shape
    cov = len(np.unique(Mrg.argmin(0))) / nr
    mmd = Mrg.min(1).mean()
    big = np.block([[Mrr, Mrg], [Mrg.T, Mgg]]).astype(np.float64)
    np.fill_diagonal(big, np.inf)
    nn = big.argmin(1)
    label = np.r_[np.ones(nr), np.zeros(ng)]
    return dict(nna=float((label[nn] == label).mean()), nna_ref=float((label[nn][:nr] == 1).mean()),
                nna_gen=float((label[nn][nr:] == 0).mean()), cov=float(cov), mmd=float(mmd))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--samples', required=True, help='a sample run output_dir (sample_<seed>_<i>.stl)')
    ap.add_argument('--dataset', required=True, help='the training HDF5 (its val+test is one reference)')
    ap.add_argument('--reference', required=True, help='the held-out HDF5 (every shape is the other)')
    ap.add_argument('--split_seed', type=int, default=42)
    ap.add_argument('--split_by_parent', action='store_true')
    ap.add_argument('--train_ratio', type=float, default=1.0,
                    help="the run's train_ratio (default 1.0 = no val/test, so no valtest "
                         'reference; 0.8 = the split of runs trained before the key existed)')
    ap.add_argument('--num_samples', type=int, default=0,
                    help='samples asked for (default: sample_<seed>_meta.json, else the STL count)')
    ap.add_argument('--num_points', type=int, default=NP,
                    help='surface points per shape (default 2048, the baselines\' protocol)')
    ap.add_argument('--tag', default='',
                    help='suffix for the output files (gen_metrics<tag>.json), so a rerun at '
                         'another --num_points does not overwrite the first')
    args = ap.parse_args()
    npts = args.num_points
    t0 = time.time()

    stls = sorted(p for p in glob.glob(os.path.join(args.samples, 'sample_*.stl'))
                  if STL_RE.match(os.path.basename(p)))
    if not stls:
        raise SystemExit(f'no sample_<seed>_<i>.stl in {args.samples}')
    n_asked = args.num_samples
    if not n_asked:
        for meta in glob.glob(os.path.join(args.samples, 'sample_*_meta.json')):
            try:
                n_asked = max(n_asked, int(json.load(open(meta)).get('num_samples') or 0))
            except (OSError, ValueError, AttributeError):
                pass
    n_asked = max(n_asked, len(stls))

    from concurrent.futures import ProcessPoolExecutor
    workers = max(1, min(16, (os.cpu_count() or 4) // 4))
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(partial(mesh_stats, n_points=npts), stls, chunksize=4))
    names = [os.path.basename(p) for p, r in zip(stls, res) if r is not None]
    rows = [r[0] for r in res if r is not None]
    gen = np.stack([r[1] for r in res if r is not None])

    with h5py.File(args.dataset, 'r') as h5:
        n_data = int(h5.attrs['num_shapes'])
    if args.split_by_parent:
        tr_idx, va_idx, te_idx, _, _ = _split_indices_by_parent(
            _read_parent_keys(args.dataset, n_data), args.split_seed, args.train_ratio)
    else:   # build_dataset_splits' plain per-shape split
        tr_idx, va_idx, te_idx = _split_indices_plain(n_data, args.split_seed, args.train_ratio)
    with h5py.File(args.reference, 'r') as h5:
        n_ref = int(h5.attrs.get('num_shapes', len(h5['shapes'])))
    train = load_clouds(args.dataset, tr_idx, n_points=npts)
    refs = {'ref': load_clouds(args.reference, range(n_ref), n_points=npts)}
    valtest_idx = np.r_[va_idx, te_idx]
    if len(valtest_idx):
        refs['valtest'] = load_clouds(args.dataset, valtest_idx, n_points=npts)
    else:
        print(f'NOTE: train_ratio {args.train_ratio} leaves no val/test shapes; '
              'the valtest reference is skipped', flush=True)

    Mgg, Mgt = cd_matrix(gen, gen), cd_matrix(gen, train)
    nn_train = Mgt.min(1)
    per = dict(samples=names, nn_train=nn_train.tolist())
    out = dict(samples=os.path.abspath(args.samples), num_points=npts, num_samples=n_asked, valid=len(rows),
               valid_rate=len(rows) / n_asked, n_train=len(tr_idx),
               watertight=float(np.mean([r['watertight'] for r in rows])),
               one_body_raw=float(np.mean([r['bodies_raw'] == 1 for r in rows])),
               one_body_kept=float(np.mean([r['bodies_kept'] == 1 for r in rows])),
               nn_train_median=float(np.median(nn_train)))
    Mrg_all = {name: cd_matrix(ref, gen) for name, ref in refs.items()}
    for name, ref in refs.items():
        ref_nn_train = cd_matrix(ref, train).min(1)
        thr = float(np.quantile(ref_nn_train, 0.05))
        # 1-NNA's 0.5 ideal assumes as many samples as reference shapes: score the first n_ref
        # valid samples (all of them when there are fewer).
        ng = min(len(gen), len(ref))
        per[name] = dict(gen_nn_ref=Mrg_all[name].min(0).tolist(),
                         ref_nn_gen=Mrg_all[name][:, :ng].min(1).tolist(),
                         ref_nn_train=ref_nn_train.tolist())
        out[name] = dict(n_ref=len(ref), n_gen=ng,
                         **gen_metrics(Mrg_all[name][:, :ng], cd_matrix(ref, ref), Mgg[:ng, :ng]),
                         ref_nn_train_median=float(np.median(ref_nn_train)),
                         near_copy_share=float((nn_train < thr).mean()), near_copy_thr=thr)
    out['seconds'] = time.time() - t0
    with open(os.path.join(args.samples, f'gen_metrics{args.tag}.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(args.samples, f'gen_metrics{args.tag}_per_sample.json'), 'w') as fh:
        json.dump(per, fh)
    print(json.dumps(out), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
