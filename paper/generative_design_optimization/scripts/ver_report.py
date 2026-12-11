"""Final verification report: 26 FEA-checked designs vs HI-MGN, plus the full 264-eval search cloud."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = Path(__file__).parent
OUT = S / "final"; OUT.mkdir(exist_ok=True)
LIM = 0.25
man = pd.concat([pd.read_csv(S / "ver2/manifest.csv"), pd.read_csv(S / "ver3/manifest.csv")], ignore_index=True)
rows = []
for js in sorted((S / "fea_json").glob("*.json")):
    r = json.loads(js.read_text())
    rows.append({"id": js.stem, "status": r.get("status"), "uz_fea": r.get("abs_max_z"),
                 "vm_fea_p995": r.get("vm_p995"), "vol_fea": r.get("volume")})
df = man.merge(pd.DataFrame(rows), on="id", how="left")
ev = pd.read_csv(S / "all_evals.csv")
ev["id"] = [("b" if s == "baseline" else "s") + f"{i:03d}" for s, i in zip(ev.src, ev.i)]
ev = ev[ev.ok_frame].reset_index(drop=True)

def front(m, u):
    o = np.argsort(m); best = np.inf; keep = []
    for i in o:
        if u[i] < best: best = u[i]; keep.append(i)
    return np.array(keep)

sf = ev.iloc[front(ev.mass.values, ev.uz.values)]
df["on_surr_front"] = df.id.isin(sf.id)
df["err_pct"] = (df.uz_pred - df.uz_fea) / df.uz_fea * 100
df["feas_pred"] = df.uz_pred <= LIM
df["feas_fea"] = df.uz_fea <= LIM
d = df[df.status == "ok"].sort_values("mass_pred").reset_index(drop=True)
d.to_csv(OUT / "verification_table.csv", index=False)

pd.set_option("display.width", 220)
print(d[["id", "mass_pred", "uz_pred", "uz_fea", "err_pct", "feas_pred", "feas_fea", "on_surr_front", "watertight"]]
      .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("pending:", df[df.status != "ok"].id.tolist())
print(f"surrogate front: {len(sf)} points; verified on-front {int(d.on_surr_front.sum())}")
for name, sub in (("all", d), (">=1kg", d[d.mass_pred >= 1.0])):
    e = sub.err_pct
    print(f"{name:6s} n={len(sub):2d} bias {e.mean():+.2f}%  MAE {e.abs().mean():.2f}%  RMSE {np.sqrt((e**2).mean()):.2f}%  max|e| {e.abs().max():.2f}%")
agree = d.feas_pred == d.feas_fea
print("feasibility agree", int(agree.sum()), "/", len(d), "disagree:",
      [(r.id, "pred" + ("✓" if r.feas_pred else "✗"), "fea" + ("✓" if r.feas_fea else "✗")) for r in d[~agree].itertuples()])
fb = d[d.feas_fea]
best_fea = fb.loc[fb.mass_pred.idxmin()]
best_pred = d[d.feas_pred].loc[d[d.feas_pred].mass_pred.idxmin()]
b0 = d[d.id == "b000"].iloc[0] if (d.id == "b000").any() else None
print("best by surrogate:", best_pred.id, f"{best_pred.mass_pred:.3f} kg uz_fea {best_pred.uz_fea:.4f}")
print("best by FEA      :", best_fea.id, f"{best_fea.mass_pred:.3f} kg uz_fea {best_fea.uz_fea:.4f}")
if b0 is not None:
    print(f"baseline b000 {b0.mass_pred:.3f} kg -> best FEA-feasible saves {(1 - best_fea.mass_pred / b0.mass_pred) * 100:.1f}%")

fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6), gridspec_kw=dict(width_ratios=[1, 1.35, 0.9]))
a = ax[0]
lo, hi = min(d.uz_fea.min(), d.uz_pred.min()) * 0.97, max(d.uz_fea.max(), d.uz_pred.max()) * 1.03
a.plot([lo, hi], [lo, hi], "k-", lw=0.8)
a.fill_between([lo, hi], [lo * 0.95, hi * 0.95], [lo * 1.05, hi * 1.05], color="0.9", lw=0)
a.axhline(LIM, color="tab:red", lw=0.8, ls="--"); a.axvline(LIM, color="tab:red", lw=0.8, ls="--")
sc = a.scatter(d.uz_fea, d.uz_pred, c=d.mass_pred, cmap="viridis", s=36, edgecolor="k", lw=0.4)
a.set_xlim(lo, hi); a.set_ylim(lo, hi); a.set_aspect("equal")
a.set_xlabel("FEA max$|u_z|$ [mm]"); a.set_ylabel("HI-MGN max$|u_z|$ [mm]")
plt.colorbar(sc, ax=a, label="mass [kg]", fraction=0.046)
a = ax[1]
a.scatter(ev.mass, ev.uz, s=6, color="0.75", lw=0, label="search evals (HI-MGN)")
a.step(sf.mass, sf.uz, where="post", color="tab:blue", lw=1, label="HI-MGN front")
for r in d.itertuples():
    a.annotate("", xy=(r.mass_pred, r.uz_fea), xytext=(r.mass_pred, r.uz_pred),
               arrowprops=dict(arrowstyle="->", color="0.45", lw=0.6))
a.scatter(d.mass_pred, d.uz_pred, facecolor="none", edgecolor="tab:blue", s=30)
a.scatter(d.mass_pred, d.uz_fea, color="tab:orange", s=20, zorder=3, label="FEA")
k = front(d.mass_pred.values, d.uz_fea.values)
a.step(d.mass_pred.values[k], d.uz_fea.values[k], where="post", color="tab:orange", lw=1, label="FEA front")
a.axhline(LIM, color="tab:red", lw=0.8, ls="--")
a.set_xlim(0.6, 1.9); a.set_ylim(0.17, 0.49)
a.set_xlabel("mass [kg]"); a.set_ylabel("max$|u_z|$ [mm]"); a.legend(frameon=False, fontsize=8)
a = ax[2]
a.hist(d.err_pct, bins=np.arange(-32, 14, 2), color="tab:blue", edgecolor="k", lw=0.4)
a.axvline(0, color="k", lw=0.8)
a.set_xlabel("(HI-MGN − FEA) / FEA [%]"); a.set_ylabel("designs")
fig.tight_layout(); fig.savefig(OUT / "verification.png", dpi=170)
print("saved", OUT / "verification.png")
