import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from ucrm_common import Model

P = Path(sys.argv[1])
M = Model(P)
eng = M.masses("uCRM-9_engine_mass_coarse.bdf")
print("CONM2:", [(n, m, np.round(M.xyz(n, eng["g"]), 2).tolist()) for n, m in eng["conm2"]])
print("RBE2:", eng["rbe2"])
for ref, nodes in eng["rbe3"]:
    print("RBE3 ref", ref, np.round(M.xyz(ref, eng["g"]), 2).tolist())
    for g in nodes:
        i = M.gix[g]
        qs = np.where((M.Q == i).any(1))[0]
        kinds = sorted({(M.QK[q], int(M.QR[q])) for q in qs})
        print("  node", g, np.round(M.XYZ[i], 3).tolist(), kinds)
# rib y-range at front spar for ribs 14..20, and mount extent
for r in range(14, 21):
    A = M.XYZ[M.nodes_of(M.QR == r)]
    print("rib", r, "y", A[:, 1].min().round(2), A[:, 1].max().round(2), "x", A[:, 0].min().round(2), A[:, 0].max().round(2))
A = M.XYZ[M.nodes_of(M.QK == "mnt")]
print("mount xyz min", A.min(0).round(2), "max", A.max(0).round(2))
