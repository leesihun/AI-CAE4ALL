"""score_roll.py ROLLOUT_DIR OUT.csv -> sid, uz (max|u_z| of predicted step), nodes"""
import sys, re, glob, h5py, numpy as np
rows = []
for p in glob.glob(f"{sys.argv[1]}/rollout_sample*_steps1.h5"):
    sid = int(re.search(r"sample(\d+)_", p).group(1))
    with h5py.File(p) as f:
        nd = f["data"][next(iter(f["data"]))]["nodal_data"]
        rows.append((sid, float(np.abs(nd[5, -1]).max()), nd.shape[2]))
rows.sort()
with open(sys.argv[2], "w") as o:
    o.write("sid,uz,nodes\n"); o.writelines(f"{s},{u:.6f},{n}\n" for s, u, n in rows)
print(len(rows), "rows")
