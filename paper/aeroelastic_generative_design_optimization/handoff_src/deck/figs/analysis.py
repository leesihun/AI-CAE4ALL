"""Original uCRM-9 configuration vs the OML, and a modified layout ("variant A") built from the OML.
python -I -X utf8 analysis.py <paper_dir> <out_dir>
Writes figures to <out_dir> and numbers to <out_dir>/analysis.json."""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent))
from ucrm_common import Model, oml

P = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "stix", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
INK, GRID, MUT = "#1A2230", "#D5DBE1", "#6E7B88"
C = dict(skin="#B9C3CC", spar="#2E6F8E", rib="#D98A1C", new="#C0533A", eng="#C0533A", lete="#7A4E9C",
         fuel="#2E86C1", spc="#4F8A4C", oml="#1A2230")
R = {}
M = Model(P); zu, zl = oml(P, 300)
YR = 3.10                                  # wing / centre-box boundary (rib 04)
XYZ = M.XYZ


def ax_style(a):
    a.spines["left"].set_color("#9AA5AF"); a.spines["bottom"].set_color("#9AA5AF"); a.tick_params(colors="#4A5560")


# ================================================================ 1) skin nodes vs OML
dz = {}
for k, f in (("us", zu), ("ls", zl)):
    n = M.nodes_of(M.QK == k); p = XYZ[n]; d = (p[:, 2] - f(p[:, :2])) * 1e3
    ok = ~np.isnan(d); dz[k] = (d[ok], p[ok, 1])
    R[f"dz_{k}_mm"] = dict(n=int(ok.sum()), n_outside=int((~ok).sum()), mean=float(d[ok].mean()), absmax=float(np.abs(d[ok]).max()),
                          p99=float(np.percentile(np.abs(d[ok]), 99)), wing_absmax=float(np.abs(d[ok][p[ok, 1] > YR + 0.01]).max()))
print("dz", json.dumps({k: v for k, v in R.items() if k.startswith("dz")}, indent=0))

fig, ax = plt.subplots(figsize=(5.4, 3.0))
allv = np.r_[dz["us"][0], dz["ls"][0]]; lim = max(1.0, np.ceil(np.percentile(np.abs(allv), 99.9)))
bins = np.linspace(-lim, lim, 41)
ax.hist(dz["us"][0], bins, color=C["spar"], alpha=0.85, label=f"Upper-skin nodes (n = {len(dz['us'][0]):,})")
ax.hist(dz["ls"][0], bins, color=C["rib"], alpha=0.65, label=f"Lower-skin nodes (n = {len(dz['ls'][0]):,})")
ax.set_xlabel(r"$z_\mathrm{node} - z_\mathrm{OML}(x, y)$ [mm]"); ax.set_ylabel("Nodes")
ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.grid(axis="y", color=GRID, lw=0.6); ax_style(ax)
fig.tight_layout(); fig.savefig(OUT / "oml_dev.png", transparent=True); plt.close(fig)

# ================================================================ 2) original layout lines
yf, xf_n, hf_n = M.spar("fs"); yr_, xr_n, hr_n = M.spar("rs")
xf = lambda y: np.interp(y, yf, xf_n); xr = lambda y: np.interp(y, yr_, xr_n)
ends = M.rib_ends()
xc_f = lambda y: (xf(y) - M.xle(y)) / M.chord(y); xc_r = lambda y: (xr(y) - M.xle(y)) / M.chord(y)

# spar web height: mesh vs OML thickness at the spar line
for k, (yy, xx, hh) in (("fs", (yf, xf_n, hf_n)), ("rs", (yr_, xr_n, hr_n))):
    ho = zu(np.c_[xx, yy]) - zl(np.c_[xx, yy]); ok = ~np.isnan(ho) & (yy > YR)
    R[f"h_{k}"] = dict(n=int(ok.sum()), max_abs_err_mm=float(np.abs(hh[ok] - ho[ok]).max() * 1e3),
                       mean_abs_err_mm=float(np.abs(hh[ok] - ho[ok]).mean() * 1e3), h_root=float(ho[ok][0]), h_tip=float(ho[ok][-1]))
print("spar h", R["h_fs"], R["h_rs"])

# ================================================================ 3) box grid, bays, fuel density
dx = 0.04
gx, gy = np.meshgrid(np.arange(22.5, 48.5, dx), np.arange(0.0 + dx / 2, 29.38, dx))
GX, GY = gx.ravel(), gy.ravel()
H = (zu(np.c_[GX, GY]) - zl(np.c_[GX, GY]))


def bay_index(px, py, rib_lines, yroot=YR):
    """bay k = between rib k-1 and rib k; streamwise ribs 0-4 for the centre box, oblique ribs outboard."""
    b = np.zeros(len(px), int); inb = py < yroot
    for j, (p0, p1) in enumerate(rib_lines):
        d = p1 - p0; n = np.array([-d[1], d[0]]); n /= np.linalg.norm(n)
        s = (px - p0[0]) * n[0] + (py - p0[1]) * n[1] > 0
        if j <= 4: b += s
        else: b += s & ~inb
    return b


def box_mask(fx, rx, px, py):
    return (px >= fx(py)) & (px <= rx(py)) & ~np.isnan(H)


orig_lines = [ends[r] for r in range(49)]
inbox = box_mask(xf, xr, GX, GY)
bay = bay_index(GX, GY, orig_lines)
Vb = np.bincount(bay[inbox], weights=H[inbox] * dx * dx, minlength=50)
R["box_volume_m3"] = dict(total=float(Vb.sum()), centre=float(Vb[1:5].sum()), wing=float(Vb[5:].sum()))

fuel = M.masses("uCRM-9_fuel_mass_full_coarse.bdf")
fp = np.array([fuel["g"][n] for n, m in fuel["conm2"]]); fm = np.array([m for n, m in fuel["conm2"]])
fb = bay_index(fp[:, 0], fp[:, 1], orig_lines)
mb = np.bincount(fb, weights=fm, minlength=50)
used = np.unique(fb); rho_b = mb[used] / Vb[used]
R["fuel"] = dict(total_kg=float(fm.sum()), bays=used.tolist(), n_conm2=len(fm), n_bays=len(used),
                 rho_mean=float(rho_b.mean()), rho_min=float(rho_b.min()), rho_max=float(rho_b.max()),
                 rho_cv=float(rho_b.std() / rho_b.mean()), V_fuelled=float(Vb[used].sum()),
                 dry_bays=[int(b) for b in range(1, 49) if b not in used],
                 rho_by_bay={int(b): round(float(r), 1) for b, r in zip(used, rho_b)})
print("fuel", {k: v for k, v in R["fuel"].items() if k != "rho_by_bay"})

fig, ax = plt.subplots(figsize=(6.4, 2.7))
ax.bar(used, rho_b, color=[C["fuel"] if b > 4 else "#7FB3D5" for b in used], width=0.8)
ax.axhline(rho_b.mean(), color=INK, lw=0.9, ls=(0, (3, 2)))
ax.text(used.max() + 0.6, rho_b.mean() - 25, f"mean {rho_b.mean():.0f} kg/m$^3$\n(CV {100 * rho_b.std() / rho_b.mean():.1f} %)", va="top", fontsize=9, color=INK)
ax.set_xlabel("Bay index (bay k between rib k-1 and rib k)"); ax.set_ylabel(r"$m_\mathrm{fuel}/V_\mathrm{bay}$ [kg/m$^3$]")
ax.set_ylim(0, rho_b.max() * 1.25); ax.set_xlim(0, 50); ax.grid(axis="y", color=GRID, lw=0.6); ax_style(ax)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#7FB3D5", label="Centre box (bays 1-4)"),
                   plt.Rectangle((0, 0), 1, 1, color=C["fuel"], label="Wing bays")], frameon=False, fontsize=9, loc="upper right", ncol=2)
fig.tight_layout(); fig.savefig(OUT / "fuel_density.png", transparent=True); plt.close(fig)

# ================================================================ 4) parametrizer reproduction (y > 3.10)
Hg = H.reshape(gx.shape)
ZU = zu(np.c_[GX, GY]).reshape(gx.shape); ZL = zl(np.c_[GX, GY]).reshape(gx.shape)
def surf_area(Z, mask):
    zy, zx = np.gradient(Z, dx, dx); w = np.sqrt(1 + zx ** 2 + zy ** 2)
    return float(np.nansum(np.where(mask, w, 0)) * dx * dx)
wing = (inbox & (GY > YR)).reshape(gx.shape)


def line_integral(p0, p1, n=400):
    t = np.linspace(0, 1, n); q = p0[None] + t[:, None] * (p1 - p0)[None]
    h = zu(q) - zl(q); L = np.linalg.norm(p1 - p0)
    return float(np.trapezoid(np.nan_to_num(h), t) * L), q, h


def spar_web(fx, y0=YR, y1=29.38, n=800):
    y = np.linspace(y0, y1, n); x = fx(y); h = np.nan_to_num(zu(np.c_[x, y]) - zl(np.c_[x, y]))
    ds = np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2); return float(np.sum(0.5 * (h[1:] + h[:-1]) * ds))


def seg_x(p0, d, fx, lo=-30, hi=30):
    """parameter t where p0 + t d meets the curve x = fx(y) (bisection)."""
    g = lambda t: (p0[0] + t * d[0]) - fx(p0[1] + t * d[1])
    a, b = lo, hi
    for _ in range(80):
        m = 0.5 * (a + b)
        if np.sign(g(m)) == np.sign(g(a)): a = m
        else: b = m
    return 0.5 * (a + b)


def rib_between(p_ref, ang_deg, fx, rx, yclip=None):
    d = np.array([np.cos(np.radians(ang_deg)), np.sin(np.radians(ang_deg))])
    a = p_ref + seg_x(p_ref, d, fx) * d; b = p_ref + seg_x(p_ref, d, rx) * d
    if yclip is not None and b[1] < yclip:                       # truncated at rib 04 (y = 3.10)
        b = a + (yclip - a[1]) / d[1] * d
    return a, b


mesh_area = lambda mask: float(M.QA[mask].sum())
cw = M.QC[:, 1] > YR
rib_ang = {r: float(np.degrees(np.arctan2(*(ends[r][1] - ends[r][0])[::-1]))) for r in range(49)}
rep_ribs = []
for r in range(5, 48):
    p0 = 0.5 * (ends[r][0] + ends[r][1])
    a, b = rib_between(p0, rib_ang[r], xf, xr, yclip=YR if r <= 7 else None)
    A_o, _, _ = line_integral(a, b); A_m = mesh_area(M.QR == r)
    rep_ribs.append((r, A_m, A_o))
rep_ribs = np.array(rep_ribs)
R["repro"] = dict(
    upper_skin=[mesh_area((M.QK == "us") & cw), surf_area(ZU, wing)],
    lower_skin=[mesh_area((M.QK == "ls") & cw), surf_area(ZL, wing)],
    front_spar=[mesh_area((M.QK == "fs") & cw), spar_web(xf)],
    rear_spar=[mesh_area((M.QK == "rs") & cw), spar_web(xr)],
    ribs_5_47=[float(rep_ribs[:, 1].sum()), float(rep_ribs[:, 2].sum())],
    rib_err_pct_max=float(np.abs(rep_ribs[:, 2] / rep_ribs[:, 1] - 1).max() * 100),
    rib_err_pct_mean=float(np.abs(rep_ribs[:, 2] / rep_ribs[:, 1] - 1).mean() * 100),
    wing_volume=float(np.nansum(np.where(wing, Hg, 0)) * dx * dx))
print("repro", json.dumps(R["repro"], indent=0))

fig, ax = plt.subplots(figsize=(3.4, 3.2))
ax.plot(rep_ribs[:, 1], rep_ribs[:, 2], "o", ms=4.5, mfc=C["rib"], mec="white", mew=0.5)
m_ = rep_ribs[:, 1:].max() * 1.08; ax.plot([0, m_], [0, m_], color=INK, lw=0.8, ls=(0, (3, 2)))
ax.set_xlim(0, m_); ax.set_ylim(0, m_); ax.set_aspect("equal")
ax.set_xlabel(r"Original FE rib area [m$^2$]"); ax.set_ylabel(r"Rib area from OML [m$^2$]")
ax.grid(color=GRID, lw=0.6); ax_style(ax)
fig.tight_layout(); fig.savefig(OUT / "repro_ribs.png", transparent=True); plt.close(fig)

# ================================================================ 5) variant A (offsets on the original spar curves)
CY = np.array([YR, 10.87, 20.0, 29.38])
DF = np.array([0.0, +0.05, +0.05, +0.04])     # front spar x/c offset (aft)
DR = np.array([0.0, -0.05, -0.06, -0.05])     # rear spar x/c offset (forward)
xfA = lambda y: xf(y) + np.interp(y, CY, DF) * M.chord(y) * (y >= YR)
xrA = lambda y: xr(y) + np.interp(y, CY, DR) * M.chord(y) * (y >= YR)
# hard-point ribs: 05-07 (side of body) and the pylon ribs 16-18. Their rib PLANES are fixed in space (same line as the
# original rib), only clipped by the new spars. Generated ribs (30 over 08-47, same angle) closer than 0.45 m to a pylon
# rib at the new front spar are dropped.
keep = [5, 6, 7, 16, 17, 18]
yfront = {r: ends[r][0][1] for r in range(49)}
hardA = {r: rib_between(0.5 * (ends[r][0] + ends[r][1]), rib_ang[r], xfA, xrA, yclip=YR if r <= 7 else None) for r in keep}
free_y = np.linspace(yfront[8], yfront[47], 30)
free_y = [y for y in free_y if min(abs(y - hardA[k][0][1]) for k in (16, 17, 18)) > 0.45]
angA = rib_ang[30]
A_lines = [ends[r] for r in range(5)]           # centre-box ribs unchanged
specA = [(hardA[r][0][1], r) for r in keep] + [(y, None) for y in free_y]
specA.sort()
ribsA = []
for yk, r in specA:
    if r is not None:
        a, b = hardA[r]
    else:
        a, b = rib_between(np.array([xfA(yk), yk]), angA, xfA, xrA)
    ribsA.append((a, b, r))
A_lines += [(a, b) for a, b, r in ribsA] + [ends[48]]
inboxA = box_mask(xfA, xrA, GX, GY)
wingA = (inboxA & (GY > YR)).reshape(gx.shape)

# same gauges: areal density rho*t+nsm of the nearest original element of the same family
from scipy.spatial import cKDTree
def nn_density(kind_mask, pts):
    T = cKDTree(M.QC[kind_mask][:, :2]); _, i = T.query(pts); return M.QRHO[kind_mask][i]
def skin_mass(Z, mask, kind):
    zy, zx = np.gradient(Z, dx, dx); w = np.sqrt(1 + zx ** 2 + zy ** 2) * dx * dx
    m = mask.ravel(); dens = nn_density((M.QK == kind) & cw, np.c_[GX[m], GY[m]])
    return float(np.sum(w.ravel()[m] * dens))
def spar_mass(fx, kind, y0=YR, y1=29.38, n=800):
    y = np.linspace(y0, y1, n); x = fx(y); h = np.nan_to_num(zu(np.c_[x, y]) - zl(np.c_[x, y]))
    dens = nn_density((M.QK == kind) & cw, np.c_[np.interp(y, *{"fs": (yf, xf_n), "rs": (yr_, xr_n)}[kind]), y])
    ds = np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2); hd = h * dens
    return float(np.sum(0.5 * (hd[1:] + hd[:-1]) * ds))
rib_dens = {r: float((M.QRHO[M.QR == r] * M.QA[M.QR == r]).sum() / M.QA[M.QR == r].sum()) for r in range(49)}
rib_mid_y = {r: float(0.5 * (ends[r][0][1] + ends[r][1][1])) for r in range(5, 48)}
def rib_mass(lines_with_id):
    tot, area = 0.0, 0.0
    for a, b, r in lines_with_id:
        A_, _, _ = line_integral(a, b); ym = 0.5 * (a[1] + b[1])
        rr = r if r is not None else min(rib_mid_y, key=lambda k: abs(rib_mid_y[k] - ym))
        tot += A_ * rib_dens[rr]; area += A_
    return tot, area


orig_rib_list = []
for r in range(5, 48):
    p0 = 0.5 * (ends[r][0] + ends[r][1]); a, b = rib_between(p0, rib_ang[r], xf, xr, yclip=YR if r <= 7 else None)
    orig_rib_list.append((a, b, r))
def summary(fx, rx, wmask, ribs):
    mr, ar = rib_mass(ribs)
    return dict(
        upper_skin_area=surf_area(ZU, wmask), lower_skin_area=surf_area(ZL, wmask),
        front_spar_area=spar_web(fx), rear_spar_area=spar_web(rx), rib_area=ar, n_wing_ribs=len(ribs),
        m_upper=skin_mass(ZU, wmask, "us"), m_lower=skin_mass(ZL, wmask, "ls"),
        m_fs=spar_mass(fx, "fs"), m_rs=spar_mass(rx, "rs"), m_ribs=mr,
        wing_volume=float(np.nansum(np.where(wmask, Hg, 0)) * dx * dx))
S0 = summary(xf, xr, wing, orig_rib_list); SA = summary(xfA, xrA, wingA, ribsA)
for S in (S0, SA): S["m_struct_wing"] = S["m_upper"] + S["m_lower"] + S["m_fs"] + S["m_rs"] + S["m_ribs"]
VA_tot = SA["wing_volume"] + R["box_volume_m3"]["centre"]
R["variantA"] = dict(CY=CY.tolist(), DF=DF.tolist(), DR=DR.tolist(), orig=S0, A=SA,
                     mesh_struct_wing=float((M.QA * M.QRHO)[cw & (M.QK != "mnt")].sum()),
                     fuel_capacity_orig_kg=float(R["fuel"]["rho_mean"] * Vb[used].sum()))
# fuel capacity of A: same bays fuelled (by span range of the original fuelled bays)
yfuel_max = float(fp[:, 1].max()) + 1.0
ylast_wet = max(rib_mid_y[r] for r in range(5, 48) if r + 1 in used) if (used.max() < 48) else 29.38
wetA = inboxA & (GY <= ends[used.max()][0][1])
wet0 = inbox & np.isin(bay, used)
R["variantA"]["V_wet_orig"] = float(np.sum(H[wet0]) * dx * dx)
R["variantA"]["V_wet_A_approx"] = float(np.sum(H[inboxA & (GY <= GY[wet0].max())]) * dx * dx)
R["variantA"]["fuel_full_A_kg_at_same_rho"] = R["variantA"]["V_wet_A_approx"] * R["fuel"]["rho_mean"]

# spar heights at stations, LE/TE arms, engine attachment shift
st = [5.0, 10.87, 18.0, 26.0]
R["stations"] = []
for y0 in st:
    row = dict(y=y0)
    for nm, fx_ in (("fs0", xf), ("rs0", xr), ("fsA", xfA), ("rsA", xrA)):
        x0 = float(fx_(y0)); row[nm + "_x"] = x0; row[nm + "_xc"] = float((x0 - M.xle(y0)) / M.chord(y0))
        row[nm + "_h"] = float(zu([[x0, y0]])[0] - zl([[x0, y0]])[0])
    R["stations"].append(row)
lete = M.masses("uCRM-9_LETE_masses_coarse.bdf")
arms = []; cm = dict(lete["conm2"])
for ref, nodes in lete["rbe3"]:
    pm = lete["g"][ref]; att = XYZ[[M.gix[n] for n in nodes]].mean(0)
    fx_, fA_ = (xf, xfA) if pm[0] < att[0] else (xr, xrA)
    arms.append(dict(y=float(pm[1]), m=float(cm.get(ref, np.nan)), side="LE" if pm[0] < att[0] else "TE",
                     arm0=float(abs(pm[0] - fx_(att[1]))), armA=float(abs(pm[0] - fA_(att[1]))), dxA=float(fA_(att[1]) - fx_(att[1]))))
R["lete_arms"] = arms
eng = M.masses("uCRM-9_engine_mass_coarse.bdf")
en = eng["rbe3"][0][1]; ea = XYZ[[M.gix[n] for n in en]]
R["engine"] = dict(total=float(sum(m for n, m in eng["conm2"])), attach_nodes=len(en),
                   attach_y=sorted(set(np.round(ea[:, 1], 2).tolist())),
                   dx_front_spar_A=[float(xfA(y) - xf(y)) for y in sorted(set(np.round(ea[:, 1], 2).tolist()))])
print("variantA", json.dumps({k: v for k, v in R["variantA"].items()}, indent=0))
print("stations", json.dumps(R["stations"], indent=0))
print("engine", R["engine"])

# ---- fixed-in-space masses: engine re-attachment, LE/TE re-attachment at the original y, fuel with a fixed spanwise law
hub = eng["rbe3"][0][0]; hubp = eng["g"][hub]
mnt_nodes = set(M.nodes_of(M.QK == "mnt").tolist())
engA = []                                                        # (orig xyz, A xyz, kind)
for n, p in zip(en, ea):
    i = M.gix[n]
    if i in mnt_nodes:
        engA.append((p, p.copy(), "mount web (fixed)"))
    else:
        r = min((16, 17, 18), key=lambda k: np.linalg.norm(ends[k][0] - p[:2]))
        q = hardA[r][0]; up = p[2] > 0.5 * (zu([p[:2]])[0] + zl([p[:2]])[0])
        engA.append((p, np.r_[q, (zu if up else zl)([q])[0]], f"front spar x rib {r}"))
ymnt = np.linspace(10.46, 11.30, 50)
R["engine"].update(hub=hubp.tolist(),
                   attach=[dict(kind=k, orig=np.round(a, 3).tolist(), A=np.round(b, 3).tolist(), dx=float(b[0] - a[0]), dy=float(b[1] - a[1]))
                           for a, b, k in engA],
                   mount_clearance_A=float((32.98 - xfA(ymnt)).min()), mount_clearance_0=float((32.98 - xf(ymnt)).min()),
                   n_free_ribs=len(free_y), n_wing_ribs_A=len(ribsA))
print("engine attach", json.dumps(R["engine"]["attach"], indent=0), R["engine"]["mount_clearance_A"])

# fuel: line density lambda(y) from the original bays (each bay's mass spread over its cells by volume), then in any layout
# every grid row y gets the same lambda(y) dy, split among the new box cells by volume. New bay mass = sum of its cells.
rho_cell = np.zeros(len(GX)); wetb = inbox & np.isin(bay, used)
rho_cell[wetb] = (mb / np.maximum(Vb, 1e-12))[bay[wetb]]
m0c = rho_cell * H * dx * dx * wetb                              # original fuel per cell
row = np.round((GY - GY.min()) / dx).astype(int); nrow = row.max() + 1
lam = np.bincount(row, weights=np.nan_to_num(m0c), minlength=nrow)
HA = np.where(inboxA, np.nan_to_num(H), 0.0); HrowA = np.bincount(row, weights=HA, minlength=nrow)
mAc = np.where(HrowA[row] > 0, lam[row] * HA / np.maximum(HrowA[row], 1e-12), 0.0)
bayA = bay_index(GX, GY, A_lines)
mbA = np.bincount(bayA, weights=mAc, minlength=len(A_lines) + 1)
usedA = np.where(mbA > 1.0)[0]
cxA = np.bincount(bayA, weights=mAc * GX, minlength=len(mbA))[usedA] / mbA[usedA]
cyA = np.bincount(bayA, weights=mAc * GY, minlength=len(mbA))[usedA] / mbA[usedA]
VbA = np.bincount(bayA[inboxA], weights=np.nan_to_num(H[inboxA]) * dx * dx, minlength=len(mbA))
rhoA = mbA[usedA] / VbA[usedA]
R["fuel_A"] = dict(total_kg=float(mbA.sum()), n_bays=int(len(usedA)), lam_total=float(lam.sum()),
                   cg_orig_conm2=[float((fp[:, 0] * fm).sum() / fm.sum()), float((fp[:, 1] * fm).sum() / fm.sum())],
                   cg_A=[float((GX * mAc).sum() / mAc.sum()), float((GY * mAc).sum() / mAc.sum())],
                   rho_A_mean=float(rhoA.mean()), rho_A_max=float(rhoA.max()),
                   rho_A_by_y={f"{y:.2f}": round(float(r), 1) for y, r in zip(cyA, rhoA)})
print("fuel_A", R["fuel_A"])

# ================================================================ figures: planform overlay, sections, rib profile
tab_y = M.ty
def planform(ax, lw_out=1.2):
    ax.fill(np.r_[tab_y, tab_y[::-1]], np.r_[M.txle, M.txte[::-1]], color="#F2F5F7", ec=MUT, lw=lw_out, zorder=1)

fig, ax = plt.subplots(figsize=(6.8, 5.6))
planform(ax)
yy = np.linspace(0.0, 29.38, 400); yw = np.linspace(YR, 29.38, 300)
ax.add_collection(LineCollection([[(p0[1], p0[0]), (p1[1], p1[0])] for p0, p1 in orig_lines], colors=C["rib"], lw=0.9, zorder=3, alpha=0.75))
ax.plot(yy, xf(yy), color=C["spar"], lw=2.2, zorder=4); ax.plot(yy, xr(yy), color=C["spar"], lw=2.2, zorder=4)
ax.add_collection(LineCollection([[(a[1], a[0]), (b[1], b[0])] for a, b, r in ribsA], colors=C["new"], lw=1.0, zorder=5, linestyles=(0, (3, 2))))
ax.plot(yw, xfA(yw), color=C["new"], lw=2.0, ls=(0, (5, 2)), zorder=6); ax.plot(yw, xrA(yw), color=C["new"], lw=2.0, ls=(0, (5, 2)), zorder=6)
for fx_, fA_, D in ((xf, xfA, DF), (xr, xrA, DR)):
    ax.plot([CY[0]], [fx_(CY[0])], "s", ms=7, mfc="white", mec=INK, mew=1.3, zorder=8)
    ax.plot(CY[1:], fA_(CY[1:]), "o", ms=6.5, mfc=C["new"], mec="white", mew=0.9, zorder=8)
    for c_ in CY[1:]:
        ax.annotate("", xy=(c_, fA_(c_)), xytext=(c_, fx_(c_)), arrowprops=dict(arrowstyle="->", color=C["new"], lw=1.0), zorder=7)
for r in (16, 17, 18):
    p0, p1 = hardA[r]; ax.plot([p0[1], p1[1]], [p0[0], p1[0]], color="#8A3B12", lw=1.8, zorder=6)
ax.axvline(YR, color=MUT, ls=(0, (4, 3)), lw=0.9, zorder=2)
ax.text(YR + 0.3, 48.6, "wing / centre box\ny = 3.10 m", fontsize=8.5, color="#4A5560", va="bottom")
ax.set_xlim(-0.5, 31.0); ax.set_ylim(49, 21.0); ax.set_aspect("equal")
ax.set_xlabel("Spanwise y [m]"); ax.set_ylabel("Streamwise x [m]"); ax_style(ax)
leg = [Line2D([], [], color=C["spar"], lw=2.2, label="Original spars"),
       Line2D([], [], color=C["rib"], lw=1.0, label=f"Original ribs (49)"),
       Line2D([], [], color=C["new"], lw=2.0, ls=(0, (5, 2)), label=f"Variant A spars / ribs ({5 + len(ribsA) + 1})"),
       Line2D([], [], color="#8A3B12", lw=1.8, label="Pylon hard-point ribs (planes fixed in space)"),
       Line2D([], [], marker="s", ls="", ms=6, mfc="white", mec=INK, label=r"Fixed at y = 3.10 ($\delta$ = 0)"),
       Line2D([], [], marker="o", ls="", ms=6, mfc=C["new"], mec="white", label=r"Control point, offset $\delta\,(x/c)$")]
ax.legend(handles=leg, loc="upper right", frameon=False, fontsize=8.5, bbox_to_anchor=(1.03, 1.0))
fig.tight_layout(); fig.savefig(OUT / "layoutA_plan.png", transparent=True); plt.close(fig)

# zoom: masses fixed in space, links re-made to the new structure (engine pylon zone + neighbouring LE/TE masses)
PUR, BRN, GRY = "#7B4F9E", "#8A3B12", "#9AA5AF"
fig, ax = plt.subplots(figsize=(4.3, 6.0))
planform(ax)
y_lo, y_hi = 6.3, 14.6
sel = [r for r in range(49) if y_lo - 2 < 0.5 * (ends[r][0][1] + ends[r][1][1]) < y_hi + 2]
ax.add_collection(LineCollection([[(ends[r][0][1], ends[r][0][0]), (ends[r][1][1], ends[r][1][0])] for r in sel], colors=C["rib"], lw=0.8, alpha=0.6, zorder=3))
ax.add_collection(LineCollection([[(a[1], a[0]), (b[1], b[0])] for a, b, r in ribsA if r is None], colors=C["new"], lw=1.0, linestyles=(0, (3, 2)), zorder=5))
for r in (16, 17, 18):
    a, b = hardA[r]; ax.plot([a[1], b[1]], [a[0], b[0]], color=BRN, lw=2.0, zorder=6)
yz = np.linspace(y_lo - 2, y_hi + 2, 200)
ax.plot(yz, xf(yz), color=C["spar"], lw=2.2, zorder=4); ax.plot(yz, xr(yz), color=C["spar"], lw=2.2, zorder=4)
ax.plot(yz, xfA(yz), color=C["new"], lw=2.0, ls=(0, (5, 2)), zorder=6); ax.plot(yz, xrA(yz), color=C["new"], lw=2.0, ls=(0, (5, 2)), zorder=6)
ax.plot([10.46, 11.30], [32.98, 32.98], color="#1F2A33", lw=3.2, solid_capstyle="butt", zorder=7)
ec = np.array([eng["g"][n] for n, m in eng["conm2"]])
ax.plot(ec[:, 1], ec[:, 0], ".", color="#C0533A", ms=4, zorder=7)
for a, b, k in engA:
    ax.plot([hubp[1], a[1]], [hubp[0], a[0]], color=GRY, lw=0.8, zorder=6)
    ax.plot([hubp[1], b[1]], [hubp[0], b[0]], color="#C0533A", lw=0.9, zorder=6)
    ax.plot([b[1]], [b[0]], "o", ms=4, mfc="#C0533A", mec="white", mew=0.5, zorder=8)
ax.plot([hubp[1]], [hubp[0]], "*", ms=14, mfc="#C0533A", mec="white", mew=0.8, zorder=9)
for ref, nodes in lete["rbe3"]:
    pm = lete["g"][ref]
    if not (y_lo < pm[1] < y_hi): continue
    att = XYZ[[M.gix[n] for n in nodes]].mean(0); fA_ = xfA if pm[0] < att[0] else xrA
    ax.plot([pm[1], att[1]], [pm[0], att[0]], color=GRY, lw=0.8, zorder=6)
    ax.plot([pm[1], att[1]], [pm[0], fA_(att[1])], color=PUR, lw=1.0, zorder=6)
    ax.plot([att[1]], [fA_(att[1])], "o", ms=4, mfc=PUR, mec="white", mew=0.5, zorder=8)
    ax.plot([pm[1]], [pm[0]], "s", ms=7, mfc=PUR, mec="white", mew=0.8, zorder=9)
ax.set_xlim(y_lo, y_hi); ax.set_ylim(40.2, 22.8); ax.set_aspect("equal")
ax.set_xlabel("Spanwise y [m]"); ax.set_ylabel("Streamwise x [m]"); ax_style(ax)
leg = [Line2D([], [], color=C["spar"], lw=2.2, label="Original spars / ribs"),
       Line2D([], [], color=C["new"], lw=2.0, ls=(0, (5, 2)), label="Variant A spars / generated ribs"),
       Line2D([], [], color=BRN, lw=2.0, label="Pylon hard-point ribs (fixed planes)"),
       Line2D([], [], color="#1F2A33", lw=3.2, label="Engine mount web x = 32.98 (fixed)"),
       Line2D([], [], marker="*", ls="", ms=11, mfc="#C0533A", mec="white", label="Engine CG hub (fixed)"),
       Line2D([], [], marker="s", ls="", ms=7, mfc=PUR, mec="white", label="LE/TE device mass (fixed)"),
       Line2D([], [], color=GRY, lw=0.8, label="RBE3, original"),
       Line2D([], [], color="#C0533A", lw=0.9, label="RBE3 to variant A (engine / LE-TE purple)")]
ax.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False, fontsize=7.2)
fig.tight_layout(); fig.savefig(OUT / "fixed_masses.png", transparent=True); plt.close(fig)

# fuel: cumulative spanwise mass, original CONM2 vs variant A bays; chordwise fuel CG per bay
ord0 = np.argsort(fp[:, 1]); ordA = np.argsort(cyA)
yrow = GY.min() + np.arange(nrow) * dx
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.6), gridspec_kw=dict(width_ratios=[1.15, 1.0]))
a1.plot(yrow, np.cumsum(lam) / 1e3, color=INK, lw=1.0, label=r"$\int\lambda\,dy$ (fixed law)")
a1.step(np.r_[0, fp[ord0, 1]], np.r_[0, np.cumsum(fm[ord0])] / 1e3, where="post", color=C["spar"], lw=1.6, label=f"Original CONM2 ({len(fm)})")
a1.step(np.r_[0, cyA[ordA]], np.r_[0, np.cumsum(mbA[usedA][ordA])] / 1e3, where="post", color=C["new"], lw=1.4, ls=(0, (4, 2)), label=f"Variant A bays ({len(usedA)})")
a1.set_xlabel("Spanwise y [m]"); a1.set_ylabel("Cumulative fuel [t]"); a1.set_xlim(0, 29.4); a1.set_ylim(0, 58)
a1.legend(frameon=False, fontsize=7.8, loc="lower right"); a1.grid(color=GRID, lw=0.6); ax_style(a1)
xc0 = (fp[:, 0] - M.xle(fp[:, 1])) / M.chord(fp[:, 1]); xcA = (cxA - M.xle(cyA)) / M.chord(cyA)
a2.plot(fp[:, 1], xc0, "o", ms=3.6, color=C["spar"], label="Original CONM2")
a2.plot(cyA, xcA, "o", ms=3.6, mfc="none", mec=C["new"], mew=1.1, label="Variant A bay centroid")
a2.set_xlabel("Spanwise y [m]"); a2.set_ylabel("Fuel CG  x/c"); a2.set_xlim(0, 29.4); a2.set_ylim(0.15, 0.6)
a2.legend(frameon=False, fontsize=7.8, loc="upper left"); a2.grid(color=GRID, lw=0.6); ax_style(a2)
fig.tight_layout(); fig.savefig(OUT / "fuel_span.png", transparent=True); plt.close(fig)


def fe_section(y0, kinds):
    segs = []
    m = np.isin(M.QK, kinds); V = XYZ[M.Q[m]]
    for i, j in ((0, 1), (1, 2), (2, 3), (3, 0)):
        pass
    d = V[:, :, 1] - y0; out = []
    pts = [[] for _ in range(len(V))]
    for i, j in ((0, 1), (1, 2), (2, 3), (3, 0)):
        s = (d[:, i] * d[:, j] < 0); t = d[s, i] / (d[s, i] - d[s, j])
        p = V[s, i] + t[:, None] * (V[s, j] - V[s, i])
        for k, q in zip(np.where(s)[0], p): pts[k].append(q)
    for k, pp in enumerate(pts):
        if len(pp) >= 2: segs.append([(pp[0][0], pp[0][2]), (pp[1][0], pp[1][2])])
    return segs


fig, axs = plt.subplots(len(st), 1, figsize=(6.8, 6.6))
for ax, row in zip(axs, R["stations"]):
    y0 = row["y"]; xs = np.linspace(M.xle(y0), M.xte(y0), 500)
    u_ = zu(np.c_[xs, np.full_like(xs, y0)]); l_ = zl(np.c_[xs, np.full_like(xs, y0)])
    ax.plot(xs, u_, color=C["oml"], lw=0.9); ax.plot(xs, l_, color=C["oml"], lw=0.9)
    ax.add_collection(LineCollection(fe_section(y0, ["us", "ls"]), colors=C["spar"], lw=2.6, alpha=0.55))
    ax.add_collection(LineCollection(fe_section(y0, ["fs", "rs"]), colors=C["spar"], lw=2.6))
    for nm in ("fsA", "rsA"):
        x0 = row[nm + "_x"]; zt, zb = zu([[x0, y0]])[0], zl([[x0, y0]])[0]
        ax.plot([x0, x0], [zb, zt], color=C["new"], lw=2.0, ls=(0, (3, 1.5)))
    for nm in ("fs0", "rs0", "fsA", "rsA"):
        x0 = row[nm + "_x"]; isA = nm.endswith("A"); col = C["new"] if isA else C["spar"]
        if isA: ax.text(x0, zu([[x0, y0]])[0] + 0.05, f"{row[nm + '_h']:.2f}", color=col, fontsize=8, ha="center", va="bottom")
        else: ax.text(x0, zl([[x0, y0]])[0] - 0.05, f"{row[nm + '_h']:.2f}", color=col, fontsize=8, ha="center", va="top")
    ax.set_aspect("equal"); ax.set_xlim(M.xle(y0) - 0.3, M.xte(y0) + 0.3)
    ax.set_ylim(np.nanmin(l_) - 0.3, np.nanmax(u_) + 0.3)
    ax.text(0.0, 1.0, f"y = {y0:.2f} m", transform=ax.transAxes, fontsize=9, va="top", color=INK, fontweight="bold")
    ax.axis("off")
axs[-1].legend(handles=[Line2D([], [], color=C["oml"], lw=0.9, label="OML airfoil (IGES)"),
                        Line2D([], [], color=C["spar"], lw=2.6, alpha=0.55, label="Original FE skin (section)"),
                        Line2D([], [], color=C["spar"], lw=2.6, label="Original FE spar web"),
                        Line2D([], [], color=C["new"], lw=2.0, ls=(0, (3, 1.5)), label="Variant A spar, OML-bounded"),
                        Line2D([], [], ls="", label="numbers: spar web height h [m]")],
               loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=3, frameon=False, fontsize=8.5)
fig.tight_layout(h_pad=0.2); fig.savefig(OUT / "sections.png", transparent=True); plt.close(fig)

# rib profile: original rib 20 nodes vs OML along the rib line; a streamwise rib through the same rear-spar point
r = 20
nr = M.nodes_of(M.QR == r); pr = XYZ[nr]; a0, b0 = ends[r]; u0 = (b0 - a0) / np.linalg.norm(b0 - a0)
s_node = (pr[:, :2] - a0) @ u0
_, q, h = line_integral(a0, b0, 300); sq = (q - a0) @ u0
pS0 = np.array([xf(b0[1]), b0[1]]); pS1 = np.array([xr(b0[1]), b0[1]])       # streamwise rib at the rear end station
_, qS, hS = line_integral(pS0, pS1, 300); sS = (qS - pS0) @ np.array([1.0, 0.0])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw=dict(width_ratios=[1.3, 1.0]))
a1.plot(sq, zu(q), color=C["oml"], lw=1.0); a1.plot(sq, zl(q), color=C["oml"], lw=1.0)
a1.plot(s_node, pr[:, 2], ".", ms=3.0, color=C["rib"])
a1.set_title(f"Original rib {r} (sweep {rib_ang[r]:.0f}°): FE nodes vs OML", fontsize=9, loc="left")
a2.plot(sS, zu(qS), color=C["new"], lw=1.2); a2.plot(sS, zl(qS), color=C["new"], lw=1.2)
a2.fill_between(sS, zl(qS), zu(qS), color=C["new"], alpha=0.12)
a2.set_title("Rotated to 0°: profile cut from OML", fontsize=9, loc="left")
for a in (a1, a2):
    a.set_aspect("equal"); a.set_xlabel("distance along rib [m]", fontsize=9); a.tick_params(labelsize=8); ax_style(a)
a1.set_ylabel("z [m]", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "rib_profile.png", transparent=True); plt.close(fig)
R["rib_profile"] = dict(rib=r, node_dev_mm=float(np.nanmax(np.abs(np.minimum(np.abs(pr[:, 2] - zu(pr[:, :2])), np.abs(pr[:, 2] - zl(pr[:, :2]))))
                                                         [np.isin(nr, np.r_[M.nodes_of(M.QK == "us"), M.nodes_of(M.QK == "ls")])]) * 1e3),
                        L0=float(np.linalg.norm(b0 - a0)), LS=float(np.linalg.norm(pS1 - pS0)))

(OUT / "analysis.json").write_text(json.dumps(R, indent=1, default=float))
print("done")
