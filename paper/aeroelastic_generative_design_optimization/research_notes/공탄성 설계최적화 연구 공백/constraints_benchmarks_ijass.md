# Problem definition for aeroelastic wingbox optimization (uCRM-9): certification constraints, load cases, transonic corrections, uncertainty, benchmarks, and the IJASS landscape (2005-2026)

Verification legend used throughout:
- **[V-orig]** = read in the original source during this session (regulation text, or the paper PDF itself).
- **[V-sec]** = taken from a secondary page (search-engine snippet, abstract page, Crossref metadata) and not read in full.
- **[U]** = my background knowledge, not verified this session. These items are in the Gaps sections, not in Cited Findings.

---

## Q1. Certification: 25.629, 25.341, 25.333/25.337, 25.335, fail-safe and fuel cases, and how optimization papers turn them into constraints (including a defensible VD/MD for a CRM-class transport)

### Takeaway
On paper, a defensible constraint set is: no flutter or divergence up to **1.15 × VD (EAS) at constant Mach**, capped at M 1.0, from 14 CFR/CS 25.629(b)(1); limit maneuver **n = +2.5 / -1.0** (25.337, since MTOW > 50,000 lb); and a **1-cos discrete gust** with H = 30-350 ft, U_ref = 56 ft/s EAS at sea level falling to 44 ft/s at 15,000 ft, times Fg (25.341). NASA's uCRM flutter-optimization papers set the margin as a **15 % or 20 % equivalent-airspeed margin**. One of them uses a **dive speed of 185 m/s EAS at sea level (about 360 KEAS)** with full fuel, which is a usable, citable VD for a 777-200ER-class CRM.

### Cited Findings

**14 CFR 25.629 Aeroelastic stability [V-orig, regulation text via Cornell LII]**
- (a) Scope: the evaluation covers "flutter, divergence, control reversal and any undue loss of stability and control" from structural deformation, over any condition in the maneuvering envelope. It may be shown by analysis, wind-tunnel tests, ground vibration tests, flight tests or other means. — [14 CFR 25.629, LII](https://www.law.cornell.edu/cfr/text/14/25.629)
- (b)(1) Normal conditions: the airplane must be free from aeroelastic instability over the VD/MD-vs-altitude envelope, enlarged "at all points by an increase of 15 percent in equivalent airspeed" at constant Mach and constant altitude. A "proper margin of stability" must exist up to VD/MD, with no large and rapid reduction in stability as VD/MD is approached. The enlarged envelope may be limited to Mach 1.0 when MD < 1.0 at all design altitudes. — [14 CFR 25.629](https://www.law.cornell.edu/cfr/text/14/25.629)
- (b)(2) Failure conditions (the items in (d)): the airplane must be free from instability up to the greater of (i) the VD/MD envelope of 25.335(b), or (ii) an envelope at 15 % EAS above VC at constant altitude, extended to MC + 0.05, with a further Mach increase at higher altitudes. — [14 CFR 25.629](https://www.law.cornell.edu/cfr/text/14/25.629)
- (d) Failure, malfunction and adverse conditions. Those relevant to a wingbox paper:
  - (d)(1) "critical fuel loading" that is not extremely improbable and may result from fuel mismanagement;
  - (d)(2) a single failure of any flutter damper system;
  - (d)(3) maximum likely ice accumulation, for airplanes not approved for icing;
  - (d)(4) failure of a single structural element supporting an engine or a large external body;
  - (d)(8) damage or failure conditions selected under 25.571 (damage tolerance);
  - (d)(9) flight-control failure combinations;
  - (d)(10) the conditions of 25.631/25.671/25.672/25.1309;
  - (d)(11) any other combination not shown to be extremely improbable.
  — [14 CFR 25.629](https://www.law.cornell.edu/cfr/text/14/25.629)
- The regulation itself has **no numeric damping value**. The words are "proper margin of stability" (b)(1) and, per the fetch, "a proper margin of damping" in (e). The numeric damping criteria sit in the advisory circular: AC 25.629-1B section 7.1.3 "Damping Requirements", with figures "Damping versus Velocity - Method 1/2". AC 25.629-1B (27 Oct 2014) was **cancelled 30 Aug 2024 and replaced by AC 25.629-1C**. — [FAA AC 25.629-1B](https://www.faa.gov/documentLibrary/media/Advisory_Circular/AC_25_629-1B.pdf); [AC 25.629-1C](https://www.faa.gov/documentLibrary/media/Advisory_Circular/AC_25.629-1C.pdf) [V-sec: table of contents and cancellation notice only; both PDFs returned 403 or HTML to automated fetch]

**14 CFR 25.335(b) Design dive speed VD/MD [V-orig, LII]**
- "VD must be selected so that VC/MC is not greater than 0.8 VD/MD, or so that the minimum speed margin between VC/MC and VD/MD is the greater of" two values:
  - (b)(1) the upset criterion: from stabilized flight at VC/MC, the airplane is upset, flown 20 s along a path 7.5° below the initial path, then pulled up at 1.5 g;
  - (b)(2) "The margin at altitude where MC is limited by compressibility effects must not [be] less than 0.07M" unless rational analysis allows less, and "In any case, the margin may not be reduced to less than 0.05M."
  — [14 CFR 25.335](https://www.law.cornell.edu/cfr/text/14/25.335)
- (a)(2): VC may not be less than VB + 1.32 U_REF. — [14 CFR 25.335](https://www.law.cornell.edu/cfr/text/14/25.335)

**14 CFR 25.337 Limit maneuvering load factors (25.333 defines the V-n envelope) [V-orig, LII]**
- (b) n+ ≥ 2.1 + 24,000/(W + 10,000), with W = maximum design takeoff weight in lb, "except that n may not be less than 2.5 and need not be greater than 3.8". For any transport above about 50,000 lb the value is therefore **2.5**.
- (c) n− ≥ −1.0 up to VC, varying linearly to **0 at VD**.
- (d) Lower factors are allowed only if design features make the values impossible to exceed.
- Source: [14 CFR 25.337](https://www.law.cornell.edu/cfr/text/14/25.337)
- Implication, my reading of (c): a −1 g case evaluated *at VD* exceeds the regulation (n− = 0 at VD). Bartels & Stanford (below) nevertheless run −1 g at the dive speed, which is a conservative simplification.

**14 CFR 25.341 Gust and turbulence loads [V-orig, LII; one formula flagged]**
- (a)(4) Discrete 1-cosine gust: U_ds = U_ref · Fg · (H/350)^(1/6). Gust gradients H "in the range 30 feet to 350 feet must be investigated". — [14 CFR 25.341](https://www.law.cornell.edu/cfr/text/14/25.341)
- (a)(5) U_ref between VB and VC: 56.0 ft/s EAS at sea level, decreasing linearly to 44.0 ft/s EAS at 15,000 ft, then linearly to 20.86 ft/s EAS at 60,000 ft. **At VD, U_ref is 0.5 times these values.** — [14 CFR 25.341](https://www.law.cornell.edu/cfr/text/14/25.341)
- (a)(6) Flight-profile alleviation factor:
  - Fg increases linearly from its sea-level value to 1.0 at the maximum operating altitude Z_mo.
  - Sea-level value: Fg = 0.5(Fgz + Fgm), with Fgz = 1 − Z_mo/250,000, R1 = MLW/MTOW and R2 = MZFW/MTOW.
  - **Formula conflict:** the fetched summary rendered Fgm as "(R2/2)·tan(πR1/4)". I believe the regulation reads Fgm = √(R2·tan(πR1/4)) [U]. Check the exact form in the eCFR before using it.
  — [14 CFR 25.341](https://www.law.cornell.edu/cfr/text/14/25.341)
- (b) Continuous turbulence:
  - Design load P_L = P_L-1g ± U_σ·Ā, where Ā is the ratio of rms load to rms turbulence velocity.
  - U_σref = 90 ft/s TAS at sea level, decreasing linearly to 79 ft/s TAS at 24,000 ft, constant to 60,000 ft. U_σ = U_σref·Fg.
  - At VD, half the value.
  — [14 CFR 25.341](https://www.law.cornell.edu/cfr/text/14/25.341)

**How CRM/uCRM optimization papers turn these into constraints [V-orig unless marked]**
- **Bartels & Stanford (NASA LaRC, AIAA Aviation 2017), "Economical Unsteady High-Fidelity Aerodynamics for Structural Optimization with a Flutter Constraint", on the uCRM** — [NTRS 20170005757](https://ntrs.nasa.gov/citations/20170005757):
  - Flutter constraint at **Mach 0.85**, written as a damping-bound curve η(U_EAS) (Ringertz/Hajela form) aggregated by a KS function.
  - "U* is the minimum allowable flutter equivalent air speed, **typically based on a 20 % margin**"; η* is the required damping at that margin.
  - Static aeroelastic stress and buckling constraints over four trimmed maneuvers: **2.5 g pull-up, −1 g push-over, a roll maneuver, and a 2 g landing load. "All cases are run at the aircraft dive speed at sea level with full fuel."**
  - **Dive speed = 185 m/s** (EAS; sea level).
  - Design variables: 237 patches, 711 variables. Skin thickness 3-30 mm, stiffener thickness 2.5-30 mm, stiffener height 30-150 mm. Optimizer: GCMMA.
  - Baseline optimum with flutter inactive: **8,631 kg** (wingbox).
- **Stanford, Wieseman & Jutte (NASA LaRC), "Aeroelastic Tailoring of Transport Wings Including Transonic Flutter Constraints" (AIAA SciTech 2015), on the CRM wingbox** — [NTRS 20150006025](https://ntrs.nasa.gov/api/citations/20150006025/downloads/20150006025.pdf):
  - Three static cases, each at **M 0.85 and q = 13.8 kPa**: 2.5 g pull-up, −1 g push-over, and a roll maneuver (non-dimensional roll rate 0.065). All at **half fuel**.
  - Stress knock-up (safety) factor 30 % on each element stress. Thicknesses 3-30 mm.
  - Flutter evaluated at a **single Mach number of 0.9**. "Any flutter point that occurs within the vicinity of the flight envelope by less than a **15 % margin** (as measured by equivalent air speed) is considered unacceptable."
  - Baseline flutter margin 47 % (constraint inactive). It becomes active (15 %) only for the lighter tailored designs.
  - Wing geometry: span 58.7 m, MAC 7.0 m.
- **uCRM benchmark (Brooks, Kenway, Martins, AIAA Aviation 2017 / AIAA J 56(7) 2018)**:
  - Mass data: MTOW 297,500 kg, MLW 213,180 kg, MZFW 195,040 kg, OEW 138,100 kg, reserve fuel 34,000 kg, initial cruise altitude 37,000 ft.
  - Load-case stencil: cruise M 0.85, CL 0.5 at 37,000 ft. **2.5 g maneuver at M 0.64 and −1 g maneuver at M 0.64, both with zero fuel-burn weight fraction (i.e., at MTOW)**, plus a "1 g cruise with gust" case at M 0.86.
  - The altitude column extracted ambiguously: maneuvers appear to be at 0 ft, and 27,300 ft appears tied to the gust case.
  - Failure and buckling are KS-aggregated with a **1.5 safety factor** (in the earlier CRM sizing it describes).
  - Sources: [AIAA 2017-4456 (NASA mirror)](https://www.nasa.gov/wp-content/uploads/2018/01/AIAA-2017-4456.pdf); [MDO Lab uCRM wiki](https://mdolab.engin.umich.edu/wiki/ucrm) [V-sec for the wiki]
- Other flutter-constrained CRM wingbox work also defines flutter as a margin above a critical speed, not as a regulatory 1.15 VD. E.g. Stanford et al. use V_c = min(V_flutter, V_divergence) ≥ a fixed fraction. — [NTRS search result 20160006015/20160010113](https://ntrs.nasa.gov/api/citations/20160006015/downloads/20160006015.pdf) [V-sec]

**CRM-class (777-200ER) speeds**
- Boeing 777-200 series: **VMO/MMO = 330 KIAS / 0.87** (JCAB TCDS No. 37, Rev. 15, June 2026). The ER variant is not named separately in the snippet. — [JCAB TCDS No.37](https://asims.cab.mlit.go.jp/fsdb/a_katashikisyoumei.nsf/6b3e09b1290c32b7492574fd0029b17c/85c1cde1123af932492575850030a170/$FILE/JCAB%20TCDS%20No37_Rev.15_June%203%2C%202026.pdf) [V-sec]
- The uCRM MTOW of 297,500 kg matches the 777-200ER class. — [AIAA 2017-4456](https://www.nasa.gov/wp-content/uploads/2018/01/AIAA-2017-4456.pdf) [V-orig]
- No TCDS or open source found states the 777's VD/MD. Type certificate data sheets list VMO/MMO only.

### Inferences
- **Defensible VD/MD for the paper:** use **VD = 185 m/s EAS (≈ 360 KEAS)**, citing Bartels & Stanford 2017 on this same uCRM. This sits about 30 kt above VMO = 330 KIAS, a margin consistent with the 25.335(b) upset criterion.
  - The alternative rule VD ≥ VC/0.8 would give about 412 KEAS. That is permitted but not required ("or"), and transports normally use the upset/0.05-0.07 M rule.
  - For MD: MC = MMO = 0.87 plus a 0.05-0.07 margin gives **MD ≈ 0.92-0.94**.
- **Flutter clearance speed:** 1.15 × 185 = **212.8 m/s EAS (≈ 414 KEAS)** per 25.629(b)(1), at constant Mach, capped at M 1.0.
  - The literature on this aircraft uses 15 % (Stanford 2015) or 20 % (Bartels & Stanford 2017) EAS margins.
  - A paper that applies 1.15 VD with zero damping as the boundary, plus a run at 1.20 as conservatism for the transonic dip, is aligned with both.
- **Mach/altitude points for flutter:** M 0.85 (cruise) and M 0.87-0.90, i.e. MMO up to about MD, since the transonic dip is worst near MD.
  - Stanford 2015 used M 0.9; Bartels used M 0.85.
  - The 1.15 VD line at constant Mach intersects altitude where EAS = 212.8 m/s.
  - Matched-point p-k (Mach fixed, altitude/density swept) is how both NASA papers present it (Bartels plots damping vs density at fixed Mach).
- **Fuel/mass cases:** at least full fuel (Bartels) and a low-fuel or zero-fuel case. 25.629(d)(1) "critical fuel loading" makes several fuel states mandatory in spirit. Stanford 2015 used half fuel for loads. A minimal defensible set: MTOW/full fuel, MZFW/empty, and one intermediate.
- **Maneuver/gust points:** 2.5 g at VD at sea level (Bartels) or at VA-VC (uCRM M 0.64 at SL is about 423 KEAS, above the inferred VD, so it is conservative/non-physical). −1 g at VC. Discrete gust at VC near 20,000-27,000 ft (the uCRM uses 27,300 ft at M 0.86) with U_ref·Fg.
- **Fg estimate for uCRM masses:** R1 = 213,180/297,500 = 0.717 and R2 = 195,040/297,500 = 0.656. Then Fgm = √(0.656·tan(π·0.717/4)) ≈ 0.643. With Z_mo ≈ 43,100 ft [U], Fgz ≈ 0.828, so Fg(SL) ≈ 0.736.
  - This uses the square-root form of Fgm, which I believe is correct but which conflicts with the fetched rendering; see Gaps.

### Gaps
- Exact numeric damping criteria in AC 25.629-1B/-1C were not retrieved (403/HTML on fetch). I recall [U] that the AC asks analyses to use measured structural damping (or a conservative value around g = 0.02-0.03) and to show a minimum damping in flight test, but I could not verify this. **Read AC 25.629-1C §7 before writing the damping sentence.**
- Exact form of Fgm (√ vs the "(R2/2)" rendering) and the 777 Z_mo (≈ 43,100 ft [U]) are unverified.
- The uCRM table's altitude column alignment (2.5 g at 0 ft? gust at 27,300 ft?) was ambiguous in the extracted text. Check Brooks et al. 2018 Table 4.
- No public Boeing VD/MD for the 777. The 185 m/s value is a NASA research assumption, not a certified number.
- Wright & Cooper (2nd ed.) chapters on loads and certification were not accessed this session.
- CS-25 text (EASA) was not separately fetched. In my understanding [U], CS 25.629/25.341 are harmonized with FAR for these numbers.

---

## Q2. Transonic dip and correction strategies in design optimization; how large is the dip for transport wings at M 0.8-0.9; what is "good enough" for preliminary design

### Takeaway
On the uCRM itself, NASA found that URANS (FUN3D) flutter onset at M 0.85 is "clearly much lower" than DLM, while DLM onset barely changes between M 0.70 and 0.85. Yet the resulting mass penalty of designing to URANS instead of DLM was only **+4.3 % at a 1.2 flutter margin** (8,631 kg unconstrained baseline), and the thickness redistribution differed qualitatively. The established middle ground in optimization papers is a frozen transonic AIC computed once offline: ZTRAN (Euler steady flow + time-linearized TSD), a URANS system-ID gAIC projected onto new modes, or DLM corrected with CFD (lift-slope or pressure weighting).

### Cited Findings
- **Bartels & Stanford 2017** [V-orig, PDF read] — [NTRS 20170005757](https://ntrs.nasa.gov/citations/20170005757):
  - "Using DLM aerodynamics, the onset of instability is generally around the same density at Mach 0.70 and 0.85. Using a URANS analysis, however, the onset of aeroelastic instability is clearly much lower at Mach 0.85." Shown as damping vs density at fixed Mach in their Figs. 4-5; the onset density is not tabulated.
  - Method: FUN3D v12.8 URANS with Spalart-Allmaras, tetrahedral mesh. System identification with a Gaussian pulse per mode gives the generalized AIC by FFT. A Roger rational-function approximation is fitted, and the baseline gAIC is projected into the modified mode space via Q_m = Cᵀ Q_b C, with C = Φ_bᵀ M_b Φ_m. The URANS is computed only once.
  - Verification: frequency-domain damping is about 1 % below time-marching URANS near onset.
  - Result: "At a margin of 1.2, the URANS flutter model is **4.3 % heavier**." DLM causes "a global thickness increase across most of the skin", whereas URANS "forces an increase in thickness localized near span location of 10 m" (near the Yehudi break) in the lower skin.
  - Caveat (authors): "Neither model … is able to account for changes in the underlying shock structure with changes in the structural sizing variables."
  - Also: "Linear flutter constraint boundaries are nonconservative (i.e., they overpredict the flutter dynamic pressure)", and "URANS-based aeroelastic optimization still seems to be years away from routine use."
- **Stanford, Wieseman & Jutte 2015 (CRM)** [V-orig, PDF text] — [NTRS 20150006025](https://ntrs.nasa.gov/api/citations/20150006025/downloads/20150006025.pdf):
  - Uses **ZTRAN**: the Euler code ZEUS computes the steady transonic flow. It is then linearized "via the time-linearized transonic small disturbance equations" over a range of reduced frequencies and interpolated onto a flat-plate mesh via a field-panel scheme.
  - "These transonic AICs … can be computed a single time off-line, and then used for the duration of the optimization process."
  - The transonic AICs depend on wing shape and angle of attack, "a dependency that increases with Mach number". The change of the 1-g shape during optimization was ignored for flutter.
- **Correction-factor approaches** [V-sec]:
  - "In transonic flow, correction methods to the doublet lattice method are typically employed by … correcting the lift curve slope of a doublet lattice model with the lift curve slope obtained from a high-fidelity CFD simulation." — [Nguyen & Xiong, AIAA 2021, Transonic Correction to Theodorsen's Theory (NASA)](https://ntrs.nasa.gov/api/citations/20205011495/downloads/AIAA_2021_Transonic_Correction_Rev_2.pdf) [V-orig for this sentence; the PDF text was extracted]
  - Nguyen & Xiong apply amplitude/phase correction functions from FUN3D URANS to the Transonic Truss-Braced Wing MAC airfoil. Lift curves become nonlinear above about M 0.745, and the aerodynamic center moves about 2.3 % chord at k = 0.02. — same source [V-orig]
  - Pitt & Goodman (1987) post-multiplied DLM AICs with TSD-derived corrections and reproduced the transonic dip. CREAM corrects with CFD surface pressures (zeroth order quasi-steady, first order adds an unsteady sample). For BSCW, dip depth and extent depend on angle of attack. — [ICAS 2024-0162 (Liège)](https://orbi.uliege.be/bitstream/2268/321596/1/ICAS2024_0162.pdf); [JoA Transonic Corrections (Liège)](https://orbi.uliege.be/handle/2268/323751) [V-sec]
- Bartels & Stanford also cite overset-field-panel methods (oscillatory linearization about a steady CFD solution, interpolated to a linear panel mesh) and Chen et al.'s TSD-based modal transformation as the established "offline transonic AIC database" class. — [NTRS 20170005757](https://ntrs.nasa.gov/citations/20170005757) [V-orig]

### Inferences
- **Your TSD result in context:** +0.9 % vs DLM from a single panel, with lifting mean flow up to CL 0.32 changing it by less than 1 %. This agrees with the observation that **linear/near-linear methods (DLM, small-disturbance about a weak mean flow) do not show the dip on this wing**. The dip that Bartels & Stanford see comes from shock motion and viscous effects in URANS at the cruise CL.
  - A TSD solver that cannot hold a strong shock at the actual cruise lift (CL ≈ 0.5 for uCRM at 37,000 ft) will not reproduce it.
  - The paper should therefore not claim TSD "validates" DLM at M 0.85. It should claim that the linear tools agree, and cite NASA's URANS result as the known non-conservatism.
- **A defensible "good enough" for an IJASS preliminary-design paper**, following the pattern NASA itself used:
  - (a) Optimize with DLM p-k.
  - (b) Add a dip allowance, either by raising the margin from 1.15 to 1.20 (Bartels's 20 % "typical" margin) or by a knock-down on flutter EAS.
  - (c) Report the mass sensitivity to the margin as a Pareto curve (both NASA papers do this).
  - (d) Cite the +4.3 % URANS mass penalty at 1.2 margin as the expected size of the effect.
  - If feasible, a single post-optimum URANS or Euler check of the final design is the strongest addition.
- The NASA result suggests that the dip changes *where* material goes (localized near the Yehudi break), not just how much. A data-driven correction that only scales flutter speed may miss this, which is worth acknowledging as a limitation.

### Gaps
- No source found gives a single quantified "percent flutter-speed reduction from the transonic dip" for a transport wing at M 0.8-0.9.
  - Bartels's figures show onset density visibly lower under URANS, but I did not read numeric densities off the plots.
  - Classic numbers: AGARD 445.6 dip minimum near M ≈ 0.95-1.0; BSCW at M 0.8 with 5° AoA. These are background [U], not verified here.
- Whether AC 25.629-1C explicitly requires transonic correction of DLM (e.g., wind-tunnel or CFD weighting) was not verified.
- CAP-TSD papers on transport wings (e.g., Silva/Bartels/Batina) were not fetched this session.

---

## Q3. Uncertainty: robust or reliability-based aeroelastic optimization (damping, mass/fuel, stiffness) and the margins used

### Takeaway
The robust/reliability-based aeroelastic optimization literature is mostly European, academic, and from the 2010s-2020s. It propagates uncertainty in structural properties (ply angles, stiffness, mass) into flutter and gust constraints using polynomial chaos or Kriging, and it usually replaces the deterministic 15-20 % flutter margin with a probability-of-failure or mean-plus-k·σ constraint. One IJASS paper (Wansaseub et al. 2020) does exactly this with Kriging for static and dynamic aeroelastic constraints.

### Cited Findings
- **Saporito, Da Ronch, Bartoli & Defoort (2023, Aerospace Science and Technology)**: a robust multidisciplinary optimization framework for flexible aircraft under dynamic aeroelastic constraints. It propagates uncertainty in key structural model inputs into flutter and gust-load constraints and "provides the designer with an assessment on the reliability of the optimal design solution". — [Southampton eprint](https://eprints.soton.ac.uk/477582/1/AESCTE_D_22_03002_R2_clean.pdf) [V-sec]
- **Othman et al. (2019, Composite Structures)**: robust and reliability-based aeroelastic tailoring of composite wings, using polynomial chaos expansion to approximate probabilistic structural-performance uncertainty. — [Bristol repository](https://research-information.bris.ac.uk/ws/files/172921569/1_s2.0_S0263822318314387_main.pdf) [V-sec]
- **Marques & Badcock (2012)**: structural variability in robust flutter optimization. Mode shapes can be a dominant factor on aeroelastic damping. — [core.ac.uk](https://core.ac.uk/download/161510712.pdf) [V-sec]
- **SMO paper (2017)**: efficient handling of material uncertainty in composite-wing design under aeroelastic stability constraints. It cites prior work on uncertain structural damping in bifurcating 2-DOF aerofoils. — [Springer s00158-017-1838-6](https://link.springer.com/article/10.1007/s00158-017-1838-6) [V-sec]
- **NASA report (2003)**: reliability-based design of a plate-like wing against strength and flutter, started from a deterministic optimum with margins on allowables. — [NTRS 20030007849](https://ntrs.nasa.gov/api/citations/20030007849/downloads/20030007849.pdf) [V-sec]
- **Wansaseub, Sleesongsom, Panagant, Pholdee et al. (IJASS 21, 2020, pp. 723-732)**: "Surrogate-Assisted Reliability Optimisation of an Aircraft Wing with Static and Dynamic Aeroelastic Constraints". RBDO of a wing structure with a Kriging surrogate. — [Springer](https://link.springer.com/article/10.1007/s42405-019-00246-6); Crossref metadata [V-sec]
- **IJASS 13(1) 2012**: "Validation of a Robust Flutter Prediction by Optimization" compares a μ-method robust flutter boundary with an optimization-based worst-case search. The μ method was more efficient as the number of uncertain variables grows. — [KoreaScience](https://koreascience.or.kr/article/JAKO201213549741868.page) [V-sec]
- The deterministic counterpart used in uCRM work is the 15-20 % EAS margin plus a stress knock-up of 30 % or a safety factor of 1.5 (Q1). — [NTRS 20150006025](https://ntrs.nasa.gov/api/citations/20150006025/downloads/20150006025.pdf); [AIAA 2017-4456](https://www.nasa.gov/wp-content/uploads/2018/01/AIAA-2017-4456.pdf) [V-orig]

### Inferences
- For an AI + optimization IJASS paper, a light uncertainty layer is defensible and on-trend:
  - Monte Carlo through the trained surrogate over structural damping (e.g., g ∈ [0, 0.03]), fuel state (empty to full), and ±5-10 % stiffness scatter.
  - Report P(V_f < 1.15 VD) or a mean − 3σ flutter EAS.
  - This also shows a concrete benefit of a cheap ML surrogate, since MC over p-k is otherwise expensive.
- Treating the transonic dip as an epistemic uncertainty with a bounded knock-down is a clean way to connect Q2 and Q3.

### Gaps
- Specific named papers (Allen & Maute 2004/2005 RBDO aeroelastic; Stanford & Beran; Scarth et al. 2014 UQ of composite plate flutter; Pettit 2004 review) were not surfaced by the search. They exist in my memory [U] and must be checked before citing.
- No source found states an industry-standard probabilistic flutter target (e.g., a 10⁻⁹ link via 25.1309).

---

## Q4. Open benchmark datasets and problems for aeroelastic optimization

### Takeaway
For a wingbox-sizing paper the relevant open models are:
- the **uCRM-9/uCRM-13.5** (Mendeley dataset with BDF structure and loads, and MDO Lab wiki);
- the **pCRM9 NASTRAN aeroelastic model** (4TU/figshare);
- the NASA CRM wingbox models used by Stanford, Jutte and Bartels.

Validation-only flutter cases come from the AIAA Aeroelastic Prediction Workshops (RSW, BSCW, HIRENASD in AePW-1; BSCW high-angle flutter at M 0.8 and α 5° in AePW-3).

### Cited Findings
- uCRM: Brooks, Kenway & Martins, AIAA J 56(7):2840-2855, 2018 ("Benchmark Aerostructural Models for the Study of Transonic Aircraft Wings"). uCRM-9 (AR 9) and uCRM-13.5. The jig shape is from an inverse design so that the 1 g deflected shape matches the CRM. Nominal condition M 0.85, CL 0.5, 37,000 ft, Re 43.1 M. — [MDO Lab bibliography](https://mdolab.engin.umich.edu/bibliography/Brooks2018a.html); [MDO Lab uCRM wiki](https://mdolab.engin.umich.edu/wiki/ucrm) [V-sec]
- The uCRM Mendeley dataset includes the structural BDF, nominal-cruise aerodynamic loads, and reference solutions from MACH and NASTRAN. — [Mendeley Data gpk4zn73xn](https://data.mendeley.com/datasets/gpk4zn73xn) [V-sec]
- pCRM9 aeroelastic aircraft wing model for NASTRAN. — [4TU.ResearchData](https://data.4tu.nl/datasets/577c922a-c3b0-444e-bf3b-292c7e44100f); [figshare](https://figshare.com/articles/dataset/pCRM9_aeroelastic_aircraft_wing_model_for_NASTRAN/16834387/1) [V-sec, listing only]
- Jutte, Stanford & Wieseman (NASA TM-2015-218697): internal structural design of the CRM wingbox for aeroelastic tailoring. — [NASA TM 2015-218697](https://www.nasa.gov/wp-content/uploads/2018/01/NASA-TM-2015-218697.pdf) [V-sec]
- Low-fidelity CRM characterization for aerostructural tools (AIAA 2021-1591). — [AIAA](https://arc.aiaa.org/doi/10.2514/6.2021-1591) [V-sec]
- AePW-1 (2012):
  - Configurations: RSW, BSCW, HIRENASD. 17 teams from 10 nations.
  - HIRENASD (aft-swept wing with fuselage fairing) has static cases at M 0.8 and forced motion in the 2nd bending mode.
  - BSCW is a 16 × 32 in rectangular wing with an SC(2)-0414 airfoil.
  - Sources: [NTRS 20130013395](https://ntrs.nasa.gov/api/citations/20130013395/downloads/20130013395.pdf); [AePW overview](https://c3.ndc.nasa.gov/dashlink/static/media/dataset/AePW_Welcome_and_Overview_v3.pdf) [V-sec]
- AePW-3 (2023-24): High Angle Working Group, BSCW at M 0.8, α = 5°, with a flutter case (PAPA test data) and an unforced shock-buffet case (OTT data). Other groups are Large Deflection and Flight Test. — [AePW3 High Angle WG summary](https://ntrs.nasa.gov/api/citations/20230000706/downloads/High_Angle_Working_Group_Introduction_and_Summary_AePW3.pdf); [AePW3 flutter paper](https://ntrs.nasa.gov/api/citations/20230015705/downloads/AePW3-Flutter_Paper_to_STRIVES_final.pdf) [V-sec]
- Chwalowski et al. (SciTech 2021): BSCW/FUN3D flutter analyses. — [NTRS 20210024437](https://ntrs.nasa.gov/api/citations/20210024437/downloads/SciTech2021_Chwalowski_Final1123.pdf) [V-sec]

### Inferences
- The uCRM-9 is the right anchor: it has open structure and loads, a 777-200ER mass set, and NASA flutter-optimization precedents (Stanford 2015 CRM; Bartels & Stanford 2017 uCRM). These give *two published reference optima* (about 8.6 t wingbox under 2.5 g/−1 g/roll/landing at VD with full fuel) to compare against.
- **The AePW cases are validation cases, not optimization benchmarks.** The paper could validate its DLM/TSD tool on AGARD 445.6 or BSCW and then optimize on uCRM-9.

### Gaps
- Goland wing, AGARD 445.6 (Yates 1987) data, Pazy wing (Technion; AePW-3 Large Deflection WG) and X-56A were not verified in this session [U]. The search did not surface the Pazy wing within AePW-3 results.
- Whether a public uCRM *flutter* reference (mode set, flutter speed) exists alongside the static benchmark was not established.

---

## Q5. IJASS (Springer, journal 42405; ISSN 2093-274X / 2093-2480): what it publishes on aeroelasticity, flutter, wing structural optimization and ML (2015-2026), Korean groups, length and style, and any CRM/uCRM paper

### Takeaway
IJASS publishes few fixed-wing aeroelastic-optimization papers. Across 2015-2026, Crossref finds only a handful directly on wing aeroelastic optimization, and many of those are from non-Korean groups (China, Thailand, Iran). Korean aeroelastic output in IJASS leans toward rotorcraft and tiltrotor aeroelasticity, flutter testing and emulation (KAIST), transonic flutter with damage and stores (KAIST, Lee In), and HAR flexible-wing surrogate optimization (SNU). ML papers are plentiful but mostly guidance, control, imaging, or missile aerodynamics. **No IJASS paper on CRM/uCRM was found.**

### Cited Findings
All entries are from a Crossref API query filtered to IJASS ISSNs, pub-date ≥ 2015 (titles, authors, DOIs, pages) [V-sec: metadata only; Springer article pages blocked automated access]. Source for all: [Crossref API](https://api.crossref.org/works?filter=issn:2093-274X,issn:2093-2480).

**Fixed-wing aeroelastic or flutter optimization (most relevant)**
- Wan Zhiqiang, Wang Xiaozhe, Yang Chao (Beihang [U for affiliation]), "A Highly Efficient Aeroelastic Optimization Method Based on a Surrogate Model", IJASS 17(4):491-500, 2016. DOI 10.5139/ijass.2016.17.4.491.
- Wansaseub K., Sleesongsom S., Panagant N., Pholdee N. et al., "Surrogate-Assisted Reliability Optimisation of an Aircraft Wing with Static and Dynamic Aeroelastic Constraints", IJASS 21:723-732, 2020. DOI 10.1007/s42405-019-00246-6. Uses a Kriging surrogate and RBDO, per the Springer snippet. — [Springer](https://link.springer.com/article/10.1007/s42405-019-00246-6)
- Rafiee R., Farsadi T., Ahmadi Tehrani M., Sharifi P. et al., "Linkage Learning Optimization of Aeroelastic and Structural Behavior of Composite Wings", IJASS 24:1187-1198, 2023. DOI 10.1007/s42405-023-00603-6. — [Springer](https://link.springer.com/article/10.1007/s42405-023-00603-6)
- Cheng Yunhe, Sun Qin, "Design Sensitivity Analysis of Static Aeroelastic Stresses via Iterative Adjoint-Based Method", IJASS 22:1365-1382, 2021. DOI 10.1007/s42405-021-00402-x.
- Im Sunyoung, Kim Euiyoung, Park Kyunghyun, Lee Dong-Ho et al. (SNU group of Lee Dong-Ho [U for affiliation]), "Surrogate Model Considering Trim Condition for Design Optimization of High-Aspect-Ratio Flexible Wing", IJASS 23:288-302, 2022. DOI 10.1007/s42405-021-00438-z.
- Kim Young Sang, Park Chanwoo, "Multi-disciplinary Optimization of Wing Sandwich Structure using Proper Orthogonal Decomposition and Automatic Machine Learning", IJASS 22:1085-1091, 2021. DOI 10.1007/s42405-021-00378-8.
- Son Seok-Ho, Choi Byung-Lyul, Jin Won-Jin, Lee Yung-Gyo (KARI [U]), "Wing Design Optimization for a Long-Endurance UAV using FSI Analysis and the Kriging Method", IJASS 17(3):423-431, 2016.
- Sivanandi P., Gupta C., Durai H., "A Review on Evolution of Aeroelastic Assisted Wing", IJASS 24:652-688, 2023 (37 pages, a review).
- Wang Junli et al., "Geometric Nonlinear Static Aeroelastic Characteristics Analysis of High-Aspect-Ratio Wing with Large Deformation", IJASS 23:315-325, 2022.
- Zhu Wensheng, Yu Xiongqing, Wang Yu, "Layout Optimization for Blended Wing Body Aircraft Structure", IJASS 20:879-890, 2019.
- Tang Jiapeng et al., "Rapid Design Method and System Development for Aircraft Wing Structure", IJASS 17(1):45-53, 2016.

**Flutter analysis and testing (Korean groups prominent)**
- Kwon Jaeryong, Yoo Jae-Han, **Lee In** (KAIST [U]), "Effects of Structural Damage and External Stores on Transonic Flutter Stability", IJASS 19:636-644, 2018. DOI 10.1007/s42405-018-0063-x.
- Yun Jong-Min, **Han Jae-Hung** (KAIST [U]), "Application of Ground Flutter Emulation Test Technique for the Passive Flutter Suppression Effect Validation", IJASS 22:1344-1355, 2021.
- Dhital Kailash, Han Jae-Hung, "Panel Flutter Emulation Using a Few Concentrated Forces", IJASS 19:80-88, 2018.
- Hwang Ui-Jin, **Park Jae-Sang** (Chungnam National Univ. [U]), Lee Myeong-Kyu, two tiltrotor whirl-flutter papers, IJASS 25:1310-1318 and 25:1632-1648, 2024.
- Lee Namhun, Lee Seungsoo, **Cho Haeseong, Shin SangJoon** (SNU/Jeonbuk [U]), "A Computational Study of Wall Effects on the Aeroelastic Behavior of Spanwise Flexible Wings", IJASS 20:596-610, 2019.
- Nguyen Phuc Anh, Rho Hong-Gi, Pyeon Bong-Do, **Cho Moon-Sung**, "Aeroelastic Analysis Considering the Coupling Effect Between the Reference and Elastic Displacements in Flexible Multibody Dynamics", IJASS 24:468-486, 2023.
- Rotorcraft aeroelastic loads:
  - Kim Youngjin, **Kwon Oh Joon** (KAIST [U]), HART II, IJASS 20:1-15, 2019;
  - Jeong Inho et al., mid-fidelity main-rotor loads, IJASS 2025;
  - Hong Hyeokseong, Jeong Inho, Cho Haeseong, wake-resolved rotor aeroelastic framework, IJASS 2026.
- Bae Jae-Sung (Korea Aerospace Univ. [U]) & Inman, "A Preliminary Study on Piezo-aeroelastic Energy Harvesting Using a Nonlinear Trailing-Edge Flap", IJASS 16(3):407-417, 2015.

**ML for structures and aeroelastic responses**
- Nguyen Anh Tuan, **Han Jae-Hung**, Nguyen Anh Tu, "Application of Artificial Neural Networks to Predict Dynamic Responses of Wing Structures due to Atmospheric Turbulence", IJASS 18(3):474-484, 2017. This is the closest IJASS precedent for ML plus gust.
- Jeong Seon Ho et al. (**Kim Jeong Ho**, SNU [U]), "Estimation of Maximum Strains and Loads in Aircraft Landing Using Artificial Neural Network", IJASS 21:117-132, 2020.
- Park Eun Gyo et al. (**Cho Jin Yeon**, Inha [U]), "Development of a Machine Learning-Based Load Monitoring System for Aircraft Fatigue Life Management", IJASS 2025:1392-1411.
- Tyan Maxim, ..., **Lee Jae-Woo** (Konkuk [U]), "Rapid Airfoil Inverse Design Method with a Deep Neural Network and Hyperparameter Selection", IJASS 24:33-46, 2023 (vol. per DOI year 2022).
- Lee Sanga, Kim Sunghyun, **Son Chankyu**, "Airfoil Inverse Design Using a Deep Neural Net with an Explainable Attention Mechanism", IJASS 2024:399-409.
- Nam Hansol, Yoo Hanphil, Kim Hyoungjin (KARI [U]), Kim Kyu Hong, "Corrected Multi-Fidelity Surrogate Model Based on Deep Neural Networks for Predicting Aerodynamic Loads of Missile", IJASS 2025:190-206.
- Kim Dong-Gyue, **Park Jae-Sang** et al., "Deep Neural Network Based Optimization of Individual Blade Pitch Control Input Scenarios for Helicopter Rotor Vibration Reductions", IJASS 2025:1458-1476.
- Konkuk MDO (Lee Jae-Woo group [U]):
  - Tyan, Nguyen, Lee, "A Tailless UAV Multidisciplinary Design Optimization Using Global Variable Fidelity Modeling", IJASS 18(4):662-674, 2017;
  - Park Hyeong-Uk, Chung Joon, Lee Jae-Woo, "Aircraft derivative design optimization considering global sensitivity and uncertainty of analysis models", IJASS 17(2):268-283, 2016.

**Gust**
- Zhang Haiyan et al., "Gust Alleviation Approach for Flying Wing Aircraft Based on Wing Root Bending Moment Signals", IJASS 2026:3157-3173.
- Sharma, Agrawal, Misra, LCO suppression with gust disturbance, IJASS 2025:2391-2405.

**Pre-2015 IJASS (KSAS-hosted era) [V-sec, KoreaScience]**
- Multi-objective (response-surface) wing design: about 25 % wing-weight reduction while keeping a sufficient flutter margin, IJASS 15(3) (2014). — [KoreaScience v15n3](https://koreascience.kr/journal/HGJHC0/v15n3.page)
- "Validation of a Robust Flutter Prediction by Optimization", IJASS 13(1):43-57 (2012). — [KoreaScience](https://koreascience.or.kr/article/JAKO201213549741868.page)
- Petrolo, "Advanced 1D Structural Models for Flutter Analysis of Lifting Surfaces" (CUF + DLM), IJASS 2012. — [KoreaScience](https://koreascience.or.kr/article/JAKO201225067515759.page)
- Lee Seung-Jun, Lee In, Han Jae-Hung, "Transonic Flutter Suppression of the 2-D Flap Wing with External Store using CFD-based Aeroservoelasticity" (TSD aerodynamics, LQR), IJASS 7(2) (2006). — [KoreaScience v7n2](https://www.koreascience.kr/journal/HGJHC0/v7n2.view?orgId=anpor&hide=breadcrumb%2Cjournalinfo)
- "Flutter Suppression of Cantilevered Plate Wing using Piezoelectric Materials", IJASS 2006. — [KoreaScience](https://koreascience.or.kr/article/JAKO200616049040677.page)

**Journal format facts [V-sec, from DOIs and page ranges]**
- DOIs change from 10.5139/ijass.* (KSAS self-published, through 2017) to 10.1007/s42405-* (Springer, from 2018).
- Typical research articles run **9-15 journal pages**: e.g., 636-644 (9), 723-732 (10), 491-500 (10), 1187-1198 (12), 288-302 (15), 1365-1382 (18). Reviews run up to about 37 pages.
- 2026 issues reach page about 4,476, i.e. high volume.
- Searches for "Common Research Model"/CRM restricted to IJASS returned nothing. — [search result set](https://arc.aiaa.org/doi/pdf/10.2514/1.J056603)

### Inferences
- **Gap in IJASS:** no paper combines (i) a transport-class benchmark wing (CRM/uCRM), (ii) certification-derived flutter, divergence, maneuver and gust constraints, and (iii) ML/AI-assisted structural optimization. The nearest are Wansaseub 2020 (Kriging RBDO, generic wing), Wan 2016 (surrogate aeroelastic optimization), Im 2022 (HAR flexible wing, trim-aware surrogate) and Nguyen/Han 2017 (ANN gust response). The proposed paper would be the first uCRM paper in IJASS as far as Crossref shows.
- **Style and length to target:** about 12-15 pages in Springer two-column style. Typically a clear problem statement, a method, one benchmark case and a parametric study. Korean-author IJASS papers in this area usually use NASTRAN/DLM or in-house CFD/CSD, Kriging or ANN surrogates, and GA/PSO or gradient optimizers.
- **Likely reviewers and citations to include for a Korean audience:**
  - KAIST: Lee In (transonic flutter), Han Jae-Hung (flutter emulation, ANN gust), Kwon Oh Joon.
  - SNU: Lee Dong-Ho (HAR wing surrogate), Shin SangJoon / Cho Haeseong (aeroelastic frameworks), Kim Jeong Ho (ANN loads).
  - Konkuk: Lee Jae-Woo (MDO, DNN design).
  - Chungnam: Park Jae-Sang (whirl flutter, DNN).
  - Inha: Cho Jin Yeon (ML loads).
  - KARI: Kim Hyoungjin (DNN surrogates).
  - Affiliations are [U] unless shown on the paper.

### Gaps
- Crossref metadata has no abstracts or affiliations for these IJASS items, and Springer pages refused automated access. Methods and affiliations marked [U] need checking on the article pages.
- Kim Dong-Hyun (Gyeongsang National Univ.; CFD/CSD transonic flutter) and Bae Jae-Sung show IJASS presence pre-2015 or in other KSAS journals (JKSAS). Their post-2015 IJASS flutter-optimization papers were not found.
- The Crossref keyword query is relevance-ranked and capped (25-40 rows per query), so the list is representative, not exhaustive. A full count of IJASS aeroelastic papers per year was not obtained.
- No IJASS author guideline page (word or page limit) was fetched. The length estimate comes from page ranges only.
