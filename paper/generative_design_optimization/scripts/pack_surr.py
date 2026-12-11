import h5py, numpy as np, pandas as pd
from pathlib import Path
B = Path(r"C:/Users/Lee/Desktop/Huni/AI-CAE4ALL/output/geometry_generation/search_025/surrogate_batches")
m = pd.read_csv("batch_map.csv")
with h5py.File("surr264.h5.tmp", "w") as f:
    g = f.create_group("data")
    for sid, r in enumerate(m.itertuples(), 1):
        with h5py.File(B / r.batch) as src:
            src.copy(src["data"][str(r.key)], g, name=str(sid))
            if sid == 1:
                src.copy(src["metadata/feature_names"], f.create_group("metadata"), name="feature_names")
                for k, v in src.attrs.items(): f.attrs[k] = v
        g[str(sid)]["metadata"].attrs["filename_id"] = r.id
        g[str(sid)]["metadata"].attrs["bracket"] = r.id
        g[str(sid)]["metadata"].attrs["parent"] = r.id
    n = len(m); f.attrs["num_samples"] = n
    s = f["metadata"].create_group("splits")
    s["train"] = np.zeros(0, np.int64); s["val"] = np.zeros(0, np.int64); s["test"] = np.arange(1, n + 1, dtype=np.int64)
Path("surr264.h5.tmp").replace("surr264.h5")
m[["id"]].assign(sid=range(1, len(m) + 1)).to_csv("surr264_ids.csv", index=False)
with h5py.File("surr264.h5") as f:
    nd = f["data/5/nodal_data"][()]; print(len(f["data"]), nd.shape, np.abs(nd[3:7]).max(), np.unique(nd[7]))
