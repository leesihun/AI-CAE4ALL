"""On aarl: pull a few synthetic shapes (1k triangulated grid vs 28k-76k quad grid) for the
appendix geometry figure. Same shape index = same curvature/thickness in both files."""
import sys

import h5py
import numpy as np

root = sys.argv[1]
out = sys.argv[2]
D = 64
res = {}
for tag, fn in (("small", "synth_multi.h5"), ("big", "synth_bigvar.h5")):
    with h5py.File(f"{root}/{fn}", "r") as f:
        S = len(f["data"]) // D
        p = np.array([f["data"][str(s * D)]["metadata"].attrs["p_nonbuckled"] for s in range(S)])
        res[f"{tag}_p"] = p
        if tag == "small":
            picks = [int(np.argmin(np.abs(p - q))) for q in (0.1, 0.5, 0.9)]
        for s in picks:
            g0 = f["data"][str(s * D)]
            nd = g0["nodal_data"][:, 0, :]
            res[f"{tag}_{s}_xyz"] = nd[0:3].astype(np.float32)
            res[f"{tag}_{s}_edges"] = g0["mesh_edge"][:]
            bk = [int(f["data"][str(s * D + k)]["metadata"].attrs["buckled"]) for k in range(D)]
            res[f"{tag}_{s}_buckled"] = np.array(bk)
            for k in range(D):
                res[f"{tag}_{s}_u{k}"] = f["data"][str(s * D + k)]["nodal_data"][3:6, 0, :].astype(np.float32)
        res["picks"] = np.array(picks)
np.savez_compressed(out, **res)
print("picks", picks, "p", [round(float(res['small_p'][s]), 3) for s in picks])
for s in picks:
    print(s, "nodes small", res[f"small_{s}_xyz"].shape[1], "big", res[f"big_{s}_xyz"].shape[1])
