import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from ucrm_common import Model

M = Model(Path(sys.argv[1]))
L = M.masses("uCRM-9_LETE_masses_coarse.bdf")
cm = dict(L["conm2"])
for ref, nodes in L["rbe3"]:
    p = np.round(M.xyz(ref, L["g"]), 2).tolist()
    info = []
    for g in nodes:
        i = M.gix[g]
        qs = np.where((M.Q == i).any(1))[0]
        ribs = sorted({int(M.QR[q]) for q in qs if M.QK[q] == "rib"})
        kinds = sorted({M.QK[q] for q in qs})
        info.append((np.round(M.XYZ[i, :2], 2).tolist(), ribs, kinds))
    print(ref, cm.get(ref), p, len(nodes))
    for x in info:
        print("   ", x)
