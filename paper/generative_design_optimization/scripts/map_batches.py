import h5py, numpy as np, pandas as pd, glob, re, sys
from pathlib import Path
B = Path(r"C:/Users/Lee/Desktop/Huni/AI-CAE4ALL/output/geometry_generation/search_025/surrogate_batches")
ev = pd.read_csv("all_evals.csv")
ev["id"] = [("b" if s == "baseline" else "s") + f"{i:03d}" for s, i in zip(ev.src, ev.i)]
rows = []
for bf in sorted(B.glob("batch*.h5")):
    with h5py.File(bf) as f:
        for k in f["data"]:
            r = B / f"{bf.stem}_rollout" / f"rollout_sample{k}_steps1.h5"
            if not r.exists(): continue
            with h5py.File(r) as g:
                nd = g["data"][next(iter(g["data"]))]["nodal_data"][()]
            rows.append(dict(batch=bf.name, key=k, bracket=f["data"][k]["metadata"].attrs["bracket"],
                             uz=float(np.abs(nd[5, -1]).max())))
m = pd.DataFrame(rows)
out = []
for _, e in ev.iterrows():
    d = (m.uz - e.uz).abs(); j = d.idxmin()
    out.append(dict(id=e.id, batch=m.batch[j], key=m.key[j], bracket=m.bracket[j], uz_eval=e.uz, uz_roll=m.uz[j], dmin=d[j]))
o = pd.DataFrame(out); o.to_csv("batch_map.csv", index=False)
print(o.head(30).to_string()); print("max dmin", o.dmin.max(), "dups", o.duplicated(["batch","key"]).sum())
