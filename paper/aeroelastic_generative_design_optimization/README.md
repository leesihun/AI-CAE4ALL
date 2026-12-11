# Aeroelastic generative design optimization (working folder)

Goal: OML fixed, internal wing-box structure designed, structural mass minimised, subject to
flutter / divergence / pull-up / gust. Structure = CalculiX (ccx 2.17, WSL Ubuntu-22.04);
aeroelasticity = FLAAP (`C:\Users\Lee\Desktop\Huni\FLAAP`, edited by session `flaap-ab`).

| file | role |
|---|---|
| `wingbox_param.py` | design variables -> wing-box mesh -> ccx `.inp` (S4 shells, `*MASS` point masses) |
| `ccx_run.py` | runs ccx in WSL (2 threads, nice 19; machine cap 50% CPU) and parses frequencies |
| `ccx_static.py` | static + buckling decks, von Mises / buckling-factor parsers, PLACEHOLDER elliptic load |
| `evaluate.py` | one design -> mass, modal (full/empty fuel), stress ratio, buckling; flutter hook |
| `check_modal.py`, `check_static.py` | smoke tests (modal vs FLAAP FE; static + buckling) |
| `runs/` | generated decks and results |

## Status (2026-11-30)
- Verified: ccx modal 1-5 within ~1% of FLAAP's own shell FE (same mesh); static + separate buckling run;
  fuel as point masses changes f1 2.28 -> 1.27 Hz. One full evaluation = 4 ccx runs, ~3.5 s (450 nodes).
- PLACEHOLDERS: planform (uCRM-9-like, not the Brooks et al. mesh), fuel 20 t/half wing, engine 6 t,
  MTOW 297 t, allowable 450 MPa, elliptic load (inertia relief ignored).
- `*NONSTRUCTURAL MASS` had no effect in ccx 2.17 here -> not used. Fuel is smeared into the lower-skin
  density instead (`nsm` kg/m2 -> effective rho in `write_inp`); the engine stays a point mass.
- Decks use `*NODE FILE, OUTPUT=2D` (default 3D writes expanded brick nodes; FLAAP maps via `deck=`).
- Buckling must run as its own `*BUCKLE` job with the load inside the buckling step
  (a preceding `*STATIC` step's load is added as preload and gave factors ~1e7).
- Pending in FLAAP (asked of flaap-ab): (A) `structure calculix` reads these `.frd`, (B) headless
  flutter/divergence margin function, (D) trim loads -> ccx `*CLOAD`.
- Mesh convergence (`check_convergence*.py`): EMPTY structure -> ccx and FLAAP MITC4 agree within ~1% for
  modes 1-5 on 24x8, 48x16, 96x32. FUEL-LOADED -> modes 1-2 converge (1.28/1.27/1.26, 3.40/3.39/3.13 Hz) but
  modes 3+ keep dropping with refinement (3.9 -> 3.8 -> 3.4; 8.1 -> 6.5 -> 4.6): heavy fuel on an unstiffened
  12 mm skin gives local panel modes (coarse meshes lock). Use >=48x16 and only the first ~3 modes (or a
  mode-shape filter) for flutter; adding smeared stringer stiffness is the model-side fix.
- Not done: flutter screening (needs B), real uCRM geometry, gust, optimisation loop.

## Flutter screening, first pass (2026-11-30; placeholder planform/masses, 48x16, DLM M=.4/.6/.7 envelope, 15% margin)
`screen_flutter.py`: all thicknesses scaled by s; FLAAP `flaap.margin` (B done; first GAF/LU build 28 s, then 0.5 s/case).
| s | mass kg | margin full / empty fuel |
|---|---|---|
| 1.00 | 6549 | +0.35 / +0.77 |
| 0.50 | 3275 | -0.07 / +0.05 |
| 0.25 | 1637 | -0.36 / -0.39 |
| 0.12 | 786 | -0.57 / -0.59 |
Flutter (mode 2 full tanks, 3.4 Hz; mode 3 empty) turns active at s~0.5, i.e. ~3.3 t; divergence margin huge (never active).
`screen_static.py` (elliptic load, no inertia relief) is NOT usable as a sizing proxy yet: vm_max/allow 2.35 at s=1
(root-clamp singularity / point loads) and buckling factor ~1.0 for every s (load-application artefact).
Go/no-go therefore still open: needs trim loads (flaap-ab item D) and a real statically sized reference mass.

## uCRM-9 real data (2026-11-30)
- Downloaded Brooks/Kenway/Martins 2018 `uCRM9.zip` (Mendeley gpk4zn73xn v1, sha256 231ef07e...2b50, 510 MB) to
  `ucrm_raw/` (extracted: FEM BDFs for Coarse/Medium, panel sizing txt, Results/Design-spec xlsx). Use
  `https://data.mendeley.com/v1/datasets/gpk4zn73xn/1/files/<id>/file_downloaded` (the `public-files` URL gives 502).
- Coarse wingbox: 23738 nodes, 25055 CQUADR, 242 PSHELL (smeared stiffened panels; MID1 membrane, MID2 bending
  with 12I/T^3=0.71 and G11 ~86x membrane, MID3 shear, MID4 coupling), half wing. `ucrm_bdf.py` reads it:
  shell mass 11958 kg/half wing -> x2x1.5 = 35.9 t vs paper 34.5 t (4 % high).
- Reference (Nastran, coarse, 20 % fuel+engine+LE/TE masses): f1-6 = 1.629 2.632 3.816 4.684 6.315 8.112 Hz,
  1 g + cruise aero tip dz 2.524 m. MTOW 297.5 t, fuel 110 t, wing 34.5 t (both, incl. 1.5 factor), M .85 @ 37000 ft.
- ccx cannot represent separate membrane/bending stiffness -> asked flaap-ab to add PSHELL/MAT2 (ABD + shear)
  to FLAAP's MITC4 and validate against the numbers above.
- Planform from IGES (`ucrm_planform.py`, `ucrm_planform_table.txt`): Yehudi kink y=10.87 m (eta .37), chords
  root 13.46 (y=0) / Yehudi 7.26 / tip 2.73, LE straight at 37.1 deg, TE kink at the Yehudi.

## uCRM-9 Coarse flutter screening (2026-11-30, `screen_ucrm.py`, FLAAP FE + B, DLM M0.85, one corner h 11277.6 m EAS 133.95)
All PSHELL T x s (membrane ~s, bending ~s^3, mass ~s); fuel/engine/LETE unchanged. "mass" = FEM shell mass x2 wings x1.5 (s=1: 35.9 t vs published 34.5 t).
FE check at s=1, 20 % fuel: f1-4 = 1.629 2.626 3.814 4.682 Hz (Nastran 1.629 2.632 3.816 4.684).

| s | mass t | margin, fuel 100 % | margin, fuel 20 % |
|---|---|---|---|
| 1.0 | 35.9 | +0.71 (m1) | +0.195 (m2, 184 m/s) |
| 0.8 | 28.7 | +0.51 | +0.01 |
| 0.6 | 21.5 | +0.30 | -0.17 |
| 0.5 | 17.9 | +0.20 | -0.27 |
| 0.4 | 14.4 | +0.04 | -0.30 |
| 0.3 | 10.8 | -0.15 | -0.22 |
| 0.2 | 7.2 | -0.35 | 0.00 (m4, suspect) |

Flutter binds (20 % fuel) at s ~ 0.8 = ~29 t, BELOW the static sizing mass -> go/no-go criterion not met at this envelope.
Envelope is a placeholder (cruise EAS only), DLM is not Mach matched (no transonic dip), uniform scaling is crude.
flaap-ab's own run gave +0.241 (Vf 191.1) vs my +0.195 (184.0): aero mesh differs (mine 8x12 + 8x20 boxes).

## TSD validation status (2026-12-01)

**Reproduced (FLAAP pipeline).** AGARD 445.6 weakened model 3, M 0.954: TSD Vf 307.79 m/s vs experiment 307.4 m/s (+0.13 %), converged, 31 s.
FLAAP README: +1.1 / -2.6 / +0.2 / -3.5 % at M 0.499 / 0.901 / 0.954 / 0.960. This is the only swept-wing structure with published TSD flutter numbers we can rebuild.

**uCRM-9 TSD is NOT validated.** Single panel, NACA0012, alpha = 0, M 0.85 (outside the validated 0.9-0.96), no reference value.
10 modes, 10 k: TSD Vf 369.35 m/s vs DLM 360.55 m/s (TAS, density 0.3494; EAS 197.3 vs 192.6), i.e. +2.4 %. No transonic dip seen.

**Update 2026-12-04/05 (cost fixed, mode/spline/mean-flow sweeps).**
- The 2.5 h per TSD run was the mode spline, not the flow solve: FLAAP splined all 23,738 FE nodes (dense pinv) for TSD while DLM uses a 68-node planform subset. flaap-51 fixed it in the FLAAP tree on 2026-12-04 (TSD now uses the DLM subset). Confirmed on uCRM without any patch: 4 modes / 6 k, 94 s, Vf 379.22 m/s vs 379.61 m/s all nodes (-0.10 %).
- `runs/ucrm_tsd/tsd_thin_driver.py <cfg> N1 N2` overrides the subset density (0 0 = plain FLAAP, 8 threads, BelowNormal).
- Mode count (24x10 subset, 10 k): 4 / 6 / 8 / 10 / 15 modes -> 383.6 / 385.0 / 374.6 / 365.1 / 363.1 m/s. Converges from ~10 modes; 4-6 modes overestimate by ~5 %.
- Spline density (10 modes): 68 / 126 / 225 nodes -> 365.06 / 363.79 / 363.80 m/s; all 23,738 nodes 369.35 m/s (that run's pk not converged).
- Mean flow (10 modes, 126 nodes): flat 363.23; NACA0012 alpha 0 363.79; lifting alpha 1 / 2 / 3 deg (CL 0.107 / 0.215 / 0.324, upper shock x/c 0.76 / 0.84 / 0.89) -> 363.99 / 364.64 / 366.32 m/s.
- Best estimate: TSD 363.8 m/s vs DLM 360.55 m/s = +0.9 %; thickness and lift (up to CL 0.32) move it < 1 %. All crossings are weak (max g - g_struct ~0.03); 10-mode pk flags non-converged roots and roots beyond kmax 0.9.
- Finer TSD grid (40x16x30, alpha 2) did not converge its mean flow (190 it, residual 1.8e-3, 63 min); grid convergence of the lifting case is unchecked.

**Literature (agent search, secondary; figures not all checked against the originals).**
- No published flutter speed, margin or transonic dip exists for uCRM-9 / uCRM-13.5 (DLM, TSD, Euler or URANS).
- Jonsson et al. 2017 (AIAA 2017-4455): uCRM-9 DLM, thickness scale 0.8-1.75, no flutter up to TAS ~305 m/s (no engine / LETE mass). Not contradicted by DLM 360 m/s here (different masses).
- Bartels & Stanford 2017 (NTRS 20170005757): at M 0.85 the URANS onset is "much lower" than DLM; at margin 1.2 the URANS-constrained wingbox is 4.3 % heavier. Our TSD (+2.4 % above DLM) goes the other way; single-panel/alpha=0 TSD cannot settle it.
- Stanford, Wieseman, Jutte 2015 (NTRS 20150006025, ZTRAN TSD, CRM wingbox): flutter analysed at M 0.9 (M 0.85 is the static load case), margin 47 % vs an unstated reference; no absolute speed, no modal table, no mass values, no TSD-vs-DLM numbers, different structure (own MATLAB model), no public deck. Not reproducible.
- Stanford & Jutte (NTRS 20160010113, AR 13.5 CRM, ZTRAN): TSD U_EAS vs Mach read off a plot, dip minimum at M 0.875 (~216 m/s). Different wing; shape/location of the dip only.
- Gibbons business-jet wing (NASA CR-4753): tabulated experiment, linear and nonlinear CAP-TSD, Euler, NS (e.g. M 0.85 linear q 104 psf vs nonlinear 59.7 psf). Mode shapes exist only as a figure and no FEM/CAD is public -> not reproducible; dropped.
- No usable public FEM + TSD flutter number: HIRENASD (solid-element deck, no flutter experiment), pCRM9 (uCRM-derived, SOL103 only), AGARD SOLID (decided against, user 2026-12-01).

**How the paper should use it.** TSD enters as a *sensitivity* (method reproduced on AGARD; applied to uCRM as the change relative to DLM), not as a validated transonic flutter prediction. The decision stays DLM + margin.
Mean-flow question (2026-12-04): thickness and alpha up to 3 deg change the uCRM TSD Vf by < 1 %, so at M 0.85 this single-panel TSD sees no transonic dip. It does not include the real supercritical section, twist or the static aeroelastic deformed shape, which the Gibbons tables and Bartels & Stanford point to; those remain untested.
