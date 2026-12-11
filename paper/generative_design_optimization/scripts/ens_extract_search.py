"""max|u_z| of the step-1 rollout (row 5) per (model, sid) for the 182 candidates on their SEARCH mesh (cand_search.h5)
-> csv. Runs on aarl: python ens_extract_search.py OUT.csv"""
import csv, glob, re, sys
import h5py, numpy as np
OUT = '/data/Lee/lee_scratch/mgn_ft/output/eval_cand'
w = csv.writer(open(sys.argv[1], 'w', newline=''))
w.writerow(['model', 'sid', 'uz'])
for m in ('base', 'aug0', 'aug_s1', 'aug_s2', 'aug_s3'):
    for p in glob.glob(f'{OUT}/{m}/search/infer/rollout_sample*_steps1.h5'):
        sid = re.search(r'sample(\d+)_', p).group(1)
        with h5py.File(p, 'r') as r:
            w.writerow([m, sid, float(np.abs(r['data'][sid]['nodal_data'][5, -1]).max())])
