"""Pack the per-draw rollout files of one MGN-V inference run into one array per test simulation.

    python pack_rollouts.py ROLLOUT_DIR OUT_DIR [--delete] [--expect N_DRAWS]

ROLLOUT_DIR holds rollout_sample<id>[_vaesample<k>]_steps<n>.h5 (inference_profiles/rollout.py). For every
sample id, OUT_DIR/sample<id>.npy = float32 [draws, nodes, output_var]: the predicted rows 3 : 3 + output_var at
the last step, in physical units, draws in vaesample order. A Wing run with 3,000 draws writes 48,000 files of
about 0.7 MB (coordinates and edges repeated in each); packed it is 16 arrays of about 80 MB.
--delete removes the rollout files of a sample id after its array was written and read back.
--expect fails when a sample id has a different number of draws.
Needs h5py and numpy only (runs in the aarl mgn310 env). The scorer eval_lino.py reads OUT_DIR directly.
"""
import argparse
import glob
import os
import re

import h5py
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rollout_dir')
    ap.add_argument('out_dir')
    ap.add_argument('--delete', action='store_true')
    ap.add_argument('--expect', type=int, default=None)
    args = ap.parse_args()
    by = {}
    for fn in glob.glob(os.path.join(args.rollout_dir, 'rollout_sample*_steps*.h5')):
        m = re.search(r'rollout_sample(\d+)(?:_vaesample(\d+))?_steps', os.path.basename(fn))
        by.setdefault(int(m.group(1)), []).append((int(m.group(2) or 0), fn))
    if not by:
        raise SystemExit(f'no rollout files in {args.rollout_dir}')
    os.makedirs(args.out_dir, exist_ok=True)
    for sid in sorted(by):
        files = sorted(by[sid])
        if args.expect is not None and len(files) != args.expect:
            raise SystemExit(f'sample {sid}: {len(files)} draws, expected {args.expect}')
        assert [k for k, _ in files] == list(range(len(files))), f'sample {sid}: draw indices not 0..{len(files) - 1}'
        out = []
        for _, fn in files:
            with h5py.File(fn, 'r') as f:
                n_out = int(f.attrs['output_var'])
                g = f['data'][next(iter(f['data']))]
                out.append(g['nodal_data'][3:3 + n_out, -1].T.astype(np.float32))
        arr = np.stack(out)                                               # [draws, nodes, output_var]
        dst = os.path.join(args.out_dir, f'sample{sid}.npy')
        np.save(dst, arr)
        back = np.load(dst, mmap_mode='r')
        assert back.shape == arr.shape and np.array_equal(back[-1], arr[-1]), dst
        print(f'sample {sid}: {arr.shape} -> {dst}', flush=True)
        if args.delete:
            for _, fn in files:
                os.remove(fn)


if __name__ == '__main__':
    main()
