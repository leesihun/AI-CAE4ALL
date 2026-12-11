import sys, re
from pathlib import Path
import numpy as np
P = Path(sys.argv[1]); sys.path.insert(0, str(P))
from ucrm_bdf import read_wingbox
bdf = P / "ucrm_raw/x/uCRM9/Mesh/Coarse/FEM/uCRM-9_wingbox_coarse.bdf"
txt = bdf.read_text()
fams = re.findall(r"family\s+(\S+)", txt)
grids, quads, pshell, mat2, spc = read_wingbox(bdf)
X = {k: np.array(v) for k, v in grids.items()}
# where do family comments sit relative to cards? print card following first 3 family comments
lines = txt.splitlines()
idx = [i for i, l in enumerate(lines) if "family" in l]
for i in idx[:2] + idx[95:97]:
    print(lines[i].strip()[:70], "|", lines[i + 1][:60])
from collections import defaultdict
nrm = defaultdict(list)
for e, pid, a, b, c, d in quads:
    n = np.cross(X[c] - X[a], X[d] - X[b]); n /= np.linalg.norm(n); nrm[pid].append(np.abs(n))
pids = sorted(pshell)
for i, pid in enumerate(pids):
    if i % 12 == 0 or i > 236:
        n = np.mean(nrm[pid], 0) if nrm[pid] else [0, 0, 0]
        print(pid, fams[i][:28], len(nrm[pid]), np.round(n, 2))
