import sys, numpy as np
from pathlib import Path
mt=(Path(sys.argv[1])/"runs/ucrm_tsd/out_dlm/modes.txt").read_text().splitlines()
def table(n):
    i=mt.index(f"table {n}")+2; j=mt.index("end",i); return np.array([[float(v) for v in l.split()] for l in mt[i:j]])
X=table("nodes")[:,1:]
for k in range(1,5):
    u=table(f"shape.{k}")[:,1:]; m=np.linalg.norm(u[:,:3],axis=1); i=m.argmax()
    tip=X[:,1]>28.5
    print(k, u.shape, "max at", np.round(X[i],2), "max", m.max().round(3), "p99", np.percentile(m,99).round(3), "tip median", np.median(m[tip]).round(3), "rot rms", np.round(np.linalg.norm(u[:,3:6],axis=0),3) if u.shape[1]>=6 else "")
