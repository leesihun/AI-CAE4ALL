# Layout and topology optimization of wing internal structure under aeroelastic (flutter/divergence/gust) constraints, 2005-2026

Verification legend used throughout:
- **[FT]**: read in the original full text during this session (PDF text extracted and checked).
- **[AB]**: abstract, publisher/repository landing page, or a reference list in another full text. Not checked against the paper body.
- **[SN]**: search-engine snippet or secondary summary only. Treat the numbers as provisional.

Nothing is listed from memory alone. Items I believe exist but could not source are in the Gaps sections.

---

## Q1. Curvilinear spars and ribs (SpaRibs; Kapania/Virginia Tech; NASA Langley): were they optimized with flutter, and what did they save?

### Takeaway
Curvilinear spars, ribs and stiffeners have been optimized with flutter constraints, mostly on the CRM wingbox (AR 9 or the 13.5 span extension) and on a Boeing supersonic transport. Savings depend strongly on the setup:
- **~15-24%**: SpaRibs layout plus sizing, against a Boeing baseline whose own sizing carried an 18.5% flutter penalty.
- **5.2%**: curved stiffeners added to an already optimal metallic CRM sizing, with flutter as a constraint.
- **1.18%**: curved versus straight ribs and stiffeners, each with full nested sizing. Most of the earlier gain came from the sizing, not from the curvature.

Nearly all of this work fixes the OML and uses linear DLM/p-k flutter (NASTRAN or an in-house equivalent).

### Cited Findings

**Catalogue (curvilinear / layout + flutter)**

| Paper | Model / OML | Layout variables | Aeroelastic constraints and solver | Optimizer | Result vs conventional | Verif. |
|---|---|---|---|---|---|---|
| Jutte, Stanford & Wieseman, NASA/TM-2015-218697, "Internal Structural Design of the CRM Wing Box for Aeroelastic Tailoring" | CRM AR 9, full-scale cantilever wingbox, **OML fixed** (10-70% chord box). Baseline: 3 full-depth spars, **37 straight streamwise ribs**, 7 stringer pairs, Al 2024-T3 | Number, location, orientation and curvature of spars, ribs and stringers. **Twelve parametric studies, not an optimization.** Thicknesses held at baseline | NASTRAN static aeroelastic at α = -2..6°, M 0.85, 35 kft (KS stress); buckling; **p-k flutter, 20 modes, M 0.85**, q swept 0-14.8 psi in 250 steps; flat-plate DLM 10×10 inboard + 10×40 outboard | None (design-of-experiments style permutations) | Best: inner spar removed + curvilinear ribs → **-5.6% weight, +13.9% flutter speed, +3.0% stress**. Straight rotated ribs held flutter but at 4.2% lower flutter speed than the curved ribs of similar weight. Fewer inboard / more outboard ribs can be lighter *and* raise flutter speed. Combined curved spars + ribs: -1.2% weight, +11.3% flutter | [FT] |
| Stanford & Jutte, "Comparison of Curvilinear Stiffeners and Tow Steered Composites for Aeroelastic Tailoring of Transports" (NTRS 20160010113) | **High-AR CRM (span-extended AR 9 → 13.5)**, 72 m span, 58 ribs, jig-shape wingbox after Kenway et al., OML fixed | Curvilinear skin-stiffener path control knots at each rib (+108 DVs) on top of 849 sizing DVs (283 patches × thickness, stiffener thickness, stiffener height) | 4 load cases (2.5 g pull-up, -1 g, roll, 3 g inertial); KS stress and buckling; **flutter via a Ringertz-type damping-envelope constraint** (g ≤ 0 below U\*, g ≤ c(U−U\*)² above, U\* = 1.15 × dive speed 185 m/s), local minima KS-aggregated per Mach; adjoint static sensitivities; flutter eigen-derivatives that neglect mode-shape derivatives | Gradient-based (GCMMA) | Metallic, straight → curved stiffeners: 16,146 → 15,308 kg (**-5.2%**); the optimizer drops the tip web mass it had added to quench flutter. Composite: tow steering -8.8%, curved stiffeners -8.5%, both -11.4% (diminishing returns) | [FT] |
| Locatelli, Mulani, Liu, Tamijani & Kapania, NASA/CR-2014-218537, "Supersonic Wing Optimization Using SpaRibs" (EBF3SSWingOpt) | Boeing high-speed civil transport (M 1.6 cruise), wing/tail load-carrying structure | **53 topology DVs setting the number and shape of SpaRibs** (Linked Shape parameterization, quadrilateral wing-box sections), then **31 sizing DVs** | MSC.NASTRAN SOL 144 (DLM subsonic, ZONA51 supersonic); **SOL 145 PKNL flutter** with two constraints (subsonic M 0.836 and supersonic M 1.6); 2.5 g pull-up, roll and other maneuvers | Sequential two-step: topology loop (thickness fixed), then sizing loop; VisualDOC | **18.1-24.3% mass reduction** depending on the baseline estimate (CR abstract says "about 15 percent"). Baseline flutter penalty on Boeing's sizing was 18.5%. **Rib count was unconstrained**, so the optimizer added internal members everywhere | [FT] |
| Stanford, Jutte & Coker, "Sizing and Layout Design of an Aeroelastic Wingbox through Nested Optimization," AIAA J 57(2):848-857 (NTRS 20190000445) | CRM wingbox, OML (jig) **frozen**; TOGW ~300 t | Outer level: rib and skin-stiffener layout (**10 integer/topological DVs straight; 24 with curvature**). Inner level: 75 sizing DVs | Stress and buckling over trimmed static aeroelastic maneuvers (flutter not in the abstract or conclusion) | **Nested: MISO-CPTV mixed-integer surrogate (outer) + gradient sizing (inner)**; beats a hybrid GA | 12,258 kg (straight) vs 12,114 kg (curved) = **-1.18%**. Authors call the method computationally expensive | [FT] |
| Locatelli, Mulani & Kapania, "Wing-Box Weight Optimization Using Curvilinear Spars and Ribs (SpaRibs)," J Aircraft 48(5):1671-1684, 2011 | — | SpaRibs | — | — | (the foundational paper) | [AB] (cited in Stanford et al. 2019) |
| Jrad, De & Kapania, "Global-Local Aeroelastic Optimization of Internal Structure of Transport Wing," AIAA MAO 2017 | CRM | SpaRibs | Aeroelastic | Global-local | — | [AB] (reference list) |
| Baker/Jrad/Kapania et al., "SpaRibs geometry parameterization for wings with multiple sections using a single design space" (NTRS 20170000460) | CRM, M 0.85 | One design space for SpaRibs across wing sections (fewer DVs) | — | Global-local | Final wing weight reported as 19,090.61 lb | [SN] |
| VT thesis, "Structural Modeling and Optimization of Aircraft Wings having Curvilinear Spars and Ribs (SpaRibs)" | — | Python successor to EBF3GLWingOpt | Multi-objective: weight and flutter velocity | Parallel | — | [AB] |
| Chinese study, "Aeroelastic optimization design of SpaRibs wing structure" (JBUAA, 2023-0343) | Flying wing | Curvilinear ribs | Flutter speed and static aeroelastic deformation | GA | **+20.34% flutter velocity for +1.321% weight** | [SN] |
| Dubois, Farhat et al., "Parameterization Framework for the MDAO of Wing Structural Layouts," AIAA J (DOI 10.2514/1.J056752, 2018); SDM 2016 conference version "bio-inspired wing structural layouts" | — | **Dragonfly-inspired** parameterization: curved, intersecting members, large design space, analytical sensitivities | Aeroelastic optimization (whether flutter was included is not confirmed) | Gradient | — | [AB] |

**Other details from the full texts**
- Jutte et al. state that the small curved-versus-straight differences in some configurations "provide motivation for future optimization-based studies to fully exploit the trade-offs." They also note that NASA was working with Kapania's group on a tool that populates a transport wing with curvilinear spars, ribs and stiffeners — [Jutte et al. 2015, NASA/TM-2015-218697](https://ntrs.nasa.gov/citations/20150003788) [FT]
- Jutte et al.: the flutter speed was "influenced most by the position of the two control points located closest to the wing tip." Moving them toward the LE raised the flutter speed through a forward CG shift. Rib orientation showed a flutter maximum at +24° and a minimum at -36° — [NASA TM PDF](https://www.nasa.gov/wp-content/uploads/2018/01/NASA-TM-2015-218697.pdf) [FT]
- Stanford & Jutte: curvilinear stiffeners give "a stiffness-centric solution to meeting this flutter constraint, as opposed to an inertial-centric solution (and its concomitant weight penalty), by angling the stiffener path ahead of the wing tip." Their AM rationale: a metal stiffened panel "may potentially be built as a single piece through the metal deposition process" — [Stanford & Jutte, NTRS 20160010113](https://ntrs.nasa.gov/api/citations/20160010113/downloads/20160010113.pdf) [FT]
- Locatelli et al.: "No constraint was prescribed on the number of SpaRibs... the optimizer drives the number of the internal stiffening element to the optimum." Topology and sizing loops "are executed sequentially, and convergence must be achieved in both steps separately" — [NASA/CR-2014-218537](https://ntrs.nasa.gov/citations/20140013263) [FT]
- The "Electron Beam Free Form Fabrication" (EBF3) naming of the Kapania tools ties curvilinear SpaRibs to additive manufacturing — [NASA/CR-2014-218537](https://ntrs.nasa.gov/citations/20140013263) [FT]; [VT thesis](https://vtechworks.lib.vt.edu/handle/10919/88467) [AB]

### Inferences
- The size of the "curvilinear benefit" depends on the comparison. Against a fixed or heuristically sized baseline it looks large (5-24%). Against an equally well sized straight layout (Stanford et al. 2019) it is about 1%. An IJASS paper should report layout gains *after* re-sizing both layouts. Otherwise the gain is mostly a sizing effect.
- Flutter is a main driver of where layout helps. The optimizer otherwise adds tip mass to quench flutter, and curvature (or LE-shifted members) replaces that inertial fix with a stiffness fix near the tip.
- No SpaRibs/curvilinear study found here uses gust or divergence as an explicit constraint together with flutter on the uCRM-9 specifically. The CRM AR 9 and AR 13.5 models are close relatives of uCRM-9.

### Gaps
- Kapania-group journal papers that report flutter-constrained SpaRibs optimization on the CRM, with numbers (e.g., Jrad/De/Kapania 2017-2019, De et al., Liu et al.), were not retrieved in full text. Only reference-list or abstract evidence was found.
- "SpaRibMorph" (a title seen in a search listing) could not be located.
- Whether Dubois/Farhat include a flutter constraint is unverified.
- Public code and data: none of the SpaRibs tools (EBF3GLWingOpt, EBF3SSWingOpt, the Python successor) were found publicly released. The NASA FE models in these papers are not stated to be public.

---

## Q2. Continuum topology optimization with flutter or aeroelastic constraints (density/SIMP, level set, giga-voxel)

### Takeaway
Continuum topology optimization (TO) of the wingbox interior with **flutter as a constraint** has been demonstrated, but only a handful of times and only at conceptual level. The main example is Dunning, Stanford & Kim (level set, CRM wingbox, continuous flutter constraint). Most other wing TO uses static aeroelastic or static aerodynamic loads only: Kambampati et al. 2020, James & Martins, Høghøj et al. 2023, and very likely Aage et al. 2017.

These flutter-constrained TO results share the same limitations:
- coarse resolution
- artificially scaled material properties
- dependence on the initial design
- spurious local panel modes
- mode switching

### Cited Findings

**Catalogue (continuum TO with aeroelastic metrics)**

| Paper | Model | TO variables | Aeroelastic metrics | Optimizer and handling | Key results and caveats | Verif. |
|---|---|---|---|---|---|---|
| Dunning, Stanford & Kim, "Level-Set Topology Optimization with Aeroelastic Constraints" (AIAA SDM 2015; NTRS 20150006020) | **CRM (AR 9, taper 0.275, 35° sweep, M 0.85), representative jig-shape OML**, box at 10-70% chord, Al | **3D level-set function over the whole wingbox volume** (154,560 bricks). Skins and LE/TE spars are shells (59,248) with fixed or sizing thickness. 597,954 DOF. Engine and LE/TE devices as lumped masses | DLM 20×100 boxes, FPS spline; **2.5 g pull-up trimmed static aeroelastic load** (q = 8.8 kPa); skin buckling (75 lowest eigenvalues, KS); **p-k flutter with 15-mode reduced basis**, fixed speed 250 m/s, flutter defined in dynamic pressure; validated against MSC NASTRAN | SLP level-set method; coupled adjoint; flutter eigen-derivatives under a **fixed-mode assumption**; **continuous (parametric) flutter constraint G_f(q) after Haftka**, with each local maximum near Re(p) = 0 added as its own SLP constraint | Three problems: (a) min mass s.t. buckling → ribs shrink to chordwise stiffeners at the initial rib positions ("solution may be dependent on the initial design"); (b) max flutter q at 50% volume → LE reinforcement outboard (mass balancing) and a lattice near the root; **mode switch 2→13→2 at iterations 42-44 caused by a spurious local panel mode**; (c) min mass s.t. q_F ≥ 38.2 kPa → almost all internal structure removed, final design feasible, oscillations from a hump mode. **Internal material E and ρ scaled to 1-20% of real Al** because the mesh is too coarse for thin members | [FT] |
| Stanford & Dunning, "Optimal Topology of Aircraft Rib and Spar Structures under Aeroelastic Loads," J Aircraft 52(4):1298-1311, 2015 (NTRS 20140007307) | CRM wingbox, OML populated with a **fixed lattice of orthogonal ribs and spars** | **SIMP inside each rib and spar shell** (3.3×10⁵ quads, 3.5×10⁴ designable), 50% volume | Trim compliance, taxi bump, stress, Brazier crushing, aileron effectiveness and reversal, natural frequencies, **p-k flutter (6 modes, M 0.85, 250 m/s)** | Gradient (MMA-type); **mode switching deliberately ignored** | Flutter-optimal topology raises q_F by **10.9%** at constant mass, with rib material spread root to tip. Two discontinuities (iterations 12 and 14) did not block convergence. Authors warn that larger changes than "10-15%" may converge worse. One metric at a time, not a full design | [FT] |
| Townsend, Picelli, Stanford & Kim, "Structural Optimization of Plate-Like Aircraft Wings under Flutter and Divergence Constraints," AIAA J 56(8), 2018, DOI 10.2514/1.J056748 | Rectangular plates at several sweeps (validation), then **delta, high-AR, swept transport planforms** | Plate (level-set/thickness) design | **Flutter and divergence speed constraints**, min mass | Level set | "Significantly reduce wing mass while maintaining flutter and divergence speed above a specified limit" (no number in the abstract) | [AB] |
| Kambampati, Townsend & Kim, "Coupled aerostructural level set topology optimization of aircraft wing boxes," AIAA J 58(8):3614-3624, 2020 | Tapered swept wingbox | Level set on **1.47 M isoparametric hex elements**; separate design/FE meshes | **Static aerostructural** compliance and tip displacement (**no flutter**) | Level set | — | [AB] |
| Seow (MPhil, Univ. of Bath, 2017; supervisors H.A. Kim, C. Bowen, R. Butler; Airbus-sponsored), "Aeroelastic Topology Optimisation of Aircraft High Aspect Ratio Wings" | High-AR wing boxes | Level set | Mass, compliance, **flutter** | Improved eigenvector orthogonality correlation (mode tracking), **continuous flutter constraint, effective modal mass method** against local modes | Abstract gives no numbers | [AB] |
| Stanford & Beran, "Aerothermoelastic topology optimization with flutter and buckling metrics," SMO (cited) | Supersonic panels | SIMP | Flutter + buckling | — | Found mode-switching discontinuities strong enough to hamper convergence (reported in Stanford & Dunning) | [AB] |
| Unnamed AIAA paper, "aileron reversal ... maneuvers," AIAA J 46(3):548-556, 2008 (cited by Dunning et al. as aileron-reversal TO, ref. [6]) | Reinforced wingbox | Density TO | Aileron reversal speed | — | — | [AB] |
| Aage, Andreassen, Lazarov & Sigmund, "Giga-voxel computational morphogenesis for structural design," Nature 550:84-86, 2017 | Full-scale aircraft wing (internal structure) | Density TO at **>1 billion voxels** | Not stated as aeroelastic in what I could access | PETSc multigrid, large supercomputer | Bone-like designs "with more similarities to animal bone structures than to current aeroplane wing designs." Needs "massive computational resources" | [AB]/[SN] |
| Høghøj et al., "Simultaneous shape and topology optimization of wings," SMO 2023, DOI 10.1007/s00158-023-03569-x | Wing OML + interior | Shape + density TO | Drag min s.t. lift and **compliance** (multiple load cases), not flutter | — | — | [SN] |
| Stanford, "Topology Optimization of Low-Speed Aeroelastic Wind Tunnel Models," AIAA SciTech 2021 | Wind-tunnel model | Two-material TO | **Equality constraints on flutter speed and reduced frequency.** Notes that the critical flutter mechanism may change during optimization and cause discontinuities | Gradient | — | [SN] |
| Unattributed ResearchGate study, "3D Topology Optimization of Aircraft Wings with Conventional and Non-conventional Layouts: A Comparative Study" | — | SIMP | Compliance under coupled aeroelastic load at fixed mass | — | Snippet claims **-17.7% mass and +22.8% flutter speed**. Authors, venue and method unverified | [SN] |

**Other details from the full texts**
- Dunning et al. explain that spline points are normally placed at rib/spar "hard points" to avoid spurious panel modes, but "for topology optimization of a wing-box there are no set hard points as the positions and number of internal member can change during optimization" — [Dunning, Stanford & Kim, NTRS 20150006020](https://ntrs.nasa.gov/citations/20150006020) [FT]
- Dunning et al. on SIMP: it "can produce optimal designs with a significant amount of intermediate density material, which can be difficult to interpret as a manufacturable design... particularly noticeable when the problem includes multiple constraints and the aeroelastic coupling" — [NTRS 20150006020](https://ntrs.nasa.gov/citations/20150006020) [FT]
- Stanford & Dunning list why their topologies are not final designs: one metric at a time; panel buckling, drag and fuel burn not modeled; fuel, engine and landing-gear loads omitted; and TO "should be done in conjunction with additional tailoring tools (focused on the wing skins)" — [Stanford & Dunning, NTRS 20140007307](https://ntrs.nasa.gov/citations/20140007307) [FT]
- The Stanford & Dunning abstract and publication record — [Univ. of Aberdeen portal](https://abdn.elsevierpure.com/en/publications/optimal-topology-of-aircraft-rib-and-spar-structures-under-aeroel/) [AB]
- Townsend et al. abstract — [Cardiff ORCA 111081](https://orca.cardiff.ac.uk/id/eprint/111081/); [eScholarship PDF](https://escholarship.org/content/qt5jb4v5g2/qt5jb4v5g2.pdf) [AB]
- Kambampati et al. abstract — [Cardiff ORCA 134628](https://orca.cardiff.ac.uk/id/eprint/134628/) [AB]
- Seow thesis — [Bath research portal](https://researchportal.bath.ac.uk/en/studentTheses/aeroelastic-topology-optimisation-of-aircraft-high-aspect-ratio-w/) [AB]
- Aage et al. — [Nature](https://www.nature.com/articles/nature23911); [DTU Orbit](https://orbit.dtu.dk/en/publications/giga-voxel-computational-morphogenesis-for-structural-design/) [AB]
- Høghøj et al. — [Springer SMO](https://link.springer.com/10.1007/s00158-023-03569-x) [SN]
- Stanford 2021 — [NTRS PDF](https://ntrs.nasa.gov/api/citations/20205002901/downloads/2021%20SciTech%20Bret%20Stanford.pdf?attachment=true) [SN]
- The Dunning et al. literature review classifies earlier wing TO as compliance-only [Balabanov & Haftka 1996; James & Martins], aileron reversal, natural frequencies, aeroelastic stability, tip-twist with an extrusion constraint (Eves et al.), drag minimization under static aeroelastic loading (James et al.) and mass minimization with static aero coupling (Maute & Allen) — [NTRS 20150006020](https://ntrs.nasa.gov/citations/20150006020) [FT]
- A general review of flutter-constrained plate/shell optimization — [Optimal Design of Plated/Shell Structures under Flutter Constraints — A Literature Review (PMC6947328)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6947328/) [AB]

### Inferences
- **Flutter-constrained continuum TO of a transport wingbox exists only at proof-of-concept level.** It uses scaled material properties, a coarse level-set mesh, initial-design dependence and linear DLM aerodynamics. No result reports a realistic mass saving against a sized conventional layout. That leaves room for a paper that hands a TO- or generator-proposed layout to a high-fidelity sizing step with flutter, divergence, 2.5 g and gust constraints on uCRM-9.
- Giga-voxel TO (Aage 2017) has, as far as I could verify, no flutter or aeroelastic coupling. It is good context for "bone-like layouts" but not a precedent for flutter-constrained layout.
- Gust appears in none of the TO papers found.

### Gaps
- Aage et al. 2017 load case and mass-saving numbers could not be read (Nature paywall, CORE PDF 403). I recall a static cruise-pressure load and a few-percent mass reduction, but this is **not verified** and must be checked before citing.
- Maute & Allen (2004, SMO), James, Kennedy & Martins (2014, "Concurrent aerostructural topology optimization of a wing box"), Oktay et al. (CFD-coupled wing TO), Stanford & Ifju (MAV membrane-wing aeroelastic TO) and Gomes & Suleman (aileron-reversal TO) were not opened. Their constraint sets (static vs flutter) are not confirmed here beyond Dunning et al.'s one-line characterizations.
- Townsend et al. 2018 mass-reduction numbers and design parameterization (level-set holes vs thickness) were not verified; the PDF download failed.
- A Journal of Aircraft paper "Shape, Sizing, and Topology Design of a Wingbox Under Aeroelastic Constraints" (DOI 10.2514/1.C036315; a NASA presentation with a near-identical title by B. Stanford, NTRS 20230002157) exists, but its content (flutter? gust?) could not be retrieved — [arc.aiaa.org](https://arc.aiaa.org/doi/10.2514/1.C036315); [NTRS 20230002157](https://ntrs.nasa.gov/citations/20230002157). **This is probably the closest recent precedent to the planned paper and should be read first.**
- No 2024-2026 SMO, AIAA J or AST paper on flutter-constrained wingbox TO was found in this session. This could be search coverage, not absence.

---

## Q3. Rib/spar count and position optimization with flutter in transport wings; bio-inspired, generative and AM layouts

### Takeaway
Rib count and position as explicit optimization variables have been handled mostly with **static aeroelastic stress and buckling constraints** (Stanford/Jutte/Coker nested MINLP, Roy et al. AMIEGO, Stanford & Roy under uncertainty). Flutter enters rib-layout studies mainly through:
- parametric sweeps (Jutte 2015)
- SpaRibs topology loops (Locatelli 2014)
- small-wing GA studies (UAV rib spacing)

I found **no paper that couples a deep generative model of rib/spar layout with flutter constraints**. The ML-for-layout work found (VAE internal layouts for a BWB, dragonfly-inspired ML layouts, DNN surrogates for sizing) does not mention flutter.

### Cited Findings
- **Stanford & Roy, IFASD 2019, "Sizing and Topology Design of an Aeroelastic Wingbox under Uncertainty"** — CRM. The outer level sets the number and placement of stringers and ribs; the inner level does adjoint-gradient sizing. Stress and buckling safety factors are stochastic (non-intrusive PCE). Minimizing σ(mass) halves σ at **+16% mean mass**. The robust topologies have fewer stiffeners, rotate stiffeners ahead of the LE in the lower skin, and shift ribs from outboard to inboard. The authors call the problem "mixed-integer-nonlinear-programming." Constraints are stress and buckling, **no flutter** — [NTRS 20200002634](https://ntrs.nasa.gov/citations/20200002634) [FT]
- **Roy, Crossley, Stanford, Moore & Gray, "A Mixed Integer Efficient Global Optimization Algorithm with Multiple Infill Strategy — Applied to a Wing Topology Optimization Problem," AIAA 2019-2356** — AMIEGO, an OpenMDAO driver combining surrogate/EGO, gradient, PLS, evolutionary and branch-and-bound concepts. On the wing topology problem the CPTV infill beat the multi-infill MIMOS in the end, though MIMOS converged faster early. "No single strategy proving superior for all problems" — [NTRS 20190004989](https://ntrs.nasa.gov/citations/20190004989) [FT]
- **Stanford, Jutte & Coker (2019)** — integer rib and stiffener counts through the MISO-CPTV surrogate (see Q1). They argue that evolutionary topology optimization, typical in earlier layout work, is "relatively inefficient." A hybrid GA comparison converged to a worse design — [NTRS 20190000445](https://ntrs.nasa.gov/citations/20190000445) [FT]
- Stanford et al. 2019 list prior layout work [FT, reference list]:
  - Balabanov & Haftka 1996 (J Aircraft 33(1)): transport wing internal-structure TO
  - Wang, Guo & Yang 2011 (Eng. Optim. 43(4)): ant colony + gradient partial topology/size
  - Kolonay & Kobayashi 2015 (J Aircraft 52(6)): cellular division method for lifting surfaces
  - Dubois, Farhat & Abukhwejah 2016: bio-inspired layouts
  - Jrad, De & Kapania 2017: global-local SpaRibs
  - Hansen & Horst 2008: multilevel
  - Source: [NTRS 20190000445](https://ntrs.nasa.gov/citations/20190000445)
- Kobayashi, Pedro, Kolonay & Reich, "On a cellular division method for aircraft structural design," Aeronautical Journal 113(1150):821-831, 2009. This is a growth-rule-based generative layout method — [BibBase](https://bibbase.org/network/publication/kobayashi-pedro-kolonay-reich-onacellulardivisionmethodforaircraftstructuraldesign-2009) [AB]
- MIT/ESP (AIAA 2019-3369) treats the integer numbers of ribs and spars as variables under a **tip-deflection** constraint. Result: 5 ribs and 2 spars for an X-15-like wing. Static only — [AIAA 2019-3369 (MIT ACDL)](https://acdl.mit.edu/ESP/Publications/AIAApaper2019-3369.pdf) [SN]
- A GA-based rib-spacing optimization of a generic UAV wing for "aeroelastic endurance" — [ResearchGate 337974599](https://www.researchgate.net/publication/337974599_Rib_Spacing_Optimization_of_a_Generic_UAV_Wing_to_Increase_the_Aeroelastic_Endurance) [SN]
- Jutte et al. 2015 (parametric, CRM): **"designs with fewer ribs in the inboard and more ribs in the outboard can have both lighter weight and an increase in flutter speed."** Adding spars raises flutter speed, and LE-shifted spars match a design with more spars — [NASA/TM-2015-218697](https://www.nasa.gov/wp-content/uploads/2018/01/NASA-TM-2015-218697.pdf) [FT]
- ML/generative layout work found, none with flutter [SN]:
  - a 2025-era arXiv BWB study using a VAE to generate internal structural layouts conditioned on skin geometry
  - a dragonfly-data ML generator of internal structures
  - an April 2025 Chinese paper (Jixie Qiangdu) on a supersonic civil aircraft combining parametric layout with a DNN surrogate for sizing
  - a 2024 Georgia Tech thesis using cGAN/RL for morphing wings
  - Source: search summary pointing to [DOAJ Jixie Qiangdu 2025](https://doaj.org/article/c871e976ca3941dc8fe144e85bfe6c30) and [Georgia Tech repository](https://repository.gatech.edu/entities/publication/53818758-41c7-4c21-8b88-6bf671593c30). Titles and authors of the arXiv items were not captured.
- Additive manufacturing rationale: EBF3 (electron-beam freeform fabrication) for curvilinear SpaRibs — [NASA/CR-2014-218537](https://ntrs.nasa.gov/citations/20140013263) [FT]. Single-piece metal-deposited stiffened panels — [Stanford & Jutte](https://ntrs.nasa.gov/api/citations/20160010113/downloads/20160010113.pdf) [FT]. Opgenoord & Willcox studied aeroelastic tailoring with AM, but the PDF could not be opened — [UT Austin PDF](https://kiwi.ices.utexas.edu/papers/aeroelastic-tailoring-additive-manufacturing-Opgenoord-Willcox.pdf) [SN]
- Related layout-style idea: "Optimal Control Surface Layout for an Aeroservoelastic Wingbox" (Stanford) ties control-surface effectiveness to a TO-like layout variable for active flutter suppression — [PMC7816829](https://pmc.ncbi.nlm.nih.gov/articles/PMC7816829/) [SN]

### Inferences
- **Open niche:** an AI generative model (VAE, diffusion or flow) of internal rib/spar layouts on a fixed uCRM-9 OML, screened by a flutter/divergence/gust surrogate and then re-sized. I found no direct precedent. The nearest are:
  - Stanford/Jutte/Coker nested surrogate MINLP: layout + sizing, static constraints only
  - Locatelli SpaRibs: layout + sizing + flutter, but a hand-crafted parameterization and GA/VisualDOC
  - Dunning level set: flutter, but conceptual
- The CRM results suggest which layout knobs matter most for flutter: outboard member placement and orientation (forward CG, tip stiffness), the inboard/outboard rib distribution, and spar position. A generative model should at least span these.

### Gaps
- Whether Kolonay & Kobayashi 2015 or Dubois/Farhat included flutter is unverified.
- No transport-wing study was found that optimizes the integer rib count **with an explicit flutter constraint** in the loop. Locatelli 2014 is the closest (SpaRibs count + PKNL flutter, but a supersonic transport, not CRM).
- No ML-generative wing-layout paper with flutter was found. Search coverage of 2025-2026 arXiv and AIAA SciTech 2026 was limited.

---

## Q4. Mixed-integer / discrete layout handling, and flutter mode switching/tracking when layout changes

### Takeaway
Three strategies recur for discrete layout:
1. **Nested optimization**: a global or surrogate optimizer over integer and topology variables, wrapped around gradient sizing (Stanford/Jutte/Coker; Stanford & Roy; Locatelli's sequential two-loop).
2. **Continuous relaxation** via SIMP or level set, so that the rib count emerges from the material distribution (Dunning; Stanford & Dunning).
3. **Fixing the count and optimizing continuous shape/orientation** (Jutte; Stanford & Jutte).

Flutter mode switching is handled in five ways:
1. ignoring it (Stanford & Dunning)
2. Haftka/Ringertz-type continuous damping-envelope constraints with KS aggregation of local maxima (Dunning; Stanford & Jutte)
3. mode tracking through eigenvector orthogonality (Seow)
4. an effective-modal-mass filter against spurious local modes (Seow)
5. spline points at structural hard points, which TO cannot use (Dunning)

### Cited Findings
- Dunning et al. use a continuous parametric flutter constraint G_f(q) over q ∈ [q_min, q_max]. It combines 1 − q/q_lim and Re(p)/p_ref branches, and they added a third branch to make it continuous everywhere. Each local maximum near Re(p) = 0 becomes a separate SLP constraint, and far-from-critical maxima are dropped. Flutter is computed at fixed speed and Mach, defined as the minimum dynamic pressure (altitude-like), to avoid re-interpolating the AIC over Mach — [NTRS 20150006020](https://ntrs.nasa.gov/citations/20150006020) [FT]
- Dunning et al. failure modes:
  - In the flutter-max case, a spurious local panel mode near the root became critical: "the DLM panel method assumes that the upper and lower surfaces move in tandem."
  - In the flutter-constrained case, a hump mode caused oscillations after iteration 35. The authors attribute this to sensitivity inaccuracies from the **fixed-mode derivative assumption** and say it "requires further investigation."
  - Source: [NTRS 20150006020](https://ntrs.nasa.gov/citations/20150006020) [FT]
- Stanford & Dunning ignored mode switching. Two discontinuities appeared but the optimizer still converged. They cite one reference finding subsonic-wing switching "not strong enough to prevent convergence" and another (Stanford & Beran, supersonic panels) finding the opposite. They also warn that more intrusive designs may "experience greater convergence problems" — [NTRS 20140007307](https://ntrs.nasa.gov/citations/20140007307) [FT]
- Stanford & Jutte use a Ringertz damping-envelope constraint at all equivalent airspeeds, with local minima KS-aggregated per Mach. Gradients neglect mode-shape derivatives, though modes are recomputed each iteration. Hump modes being "quenched" produced apparent discontinuities in flutter-speed histories — [NTRS 20160010113](https://ntrs.nasa.gov/api/citations/20160010113/downloads/20160010113.pdf) [FT]
- Seow (Bath 2017): "improved eigenvector orthogonality correlation," continuous flutter constraint, and an effective-modal-mass method against local modes in level-set TO — [Bath portal](https://researchportal.bath.ac.uk/en/studentTheses/aeroelastic-topology-optimisation-of-aircraft-high-aspect-ratio-w/) [AB]
- Integer handling:
  - Stanford/Jutte/Coker: MISO-CPTV, 10 or 24 outer topology DVs, 75 inner sizing DVs
  - Roy et al.: AMIEGO (EGO + branch-and-bound + gradient)
  - Locatelli et al.: integer SpaRib count unconstrained inside a 53-DV topology vector, thicknesses fixed during the topology step
  - Sources: [NTRS 20190000445](https://ntrs.nasa.gov/citations/20190000445); [NTRS 20190004989](https://ntrs.nasa.gov/citations/20190004989); [NASA/CR-2014-218537](https://ntrs.nasa.gov/citations/20140013263) [FT]
- Jutte et al.: aero-structure interpolation uses FE nodes at upper-skin/rib and upper-skin/spar intersections. These move when the layout changes, which affects spline consistency across layouts — [NASA/TM-2015-218697](https://www.nasa.gov/wp-content/uploads/2018/01/NASA-TM-2015-218697.pdf) [FT]

### Inferences
- For an AI-surrogate approach on uCRM-9, flutter constraints should be learned or evaluated as a **continuous damping-envelope / KS margin over a q- or V-range** rather than a single flutter speed. The single speed is discontinuous across layouts because of mode switching, hump modes and spurious panel modes. This is a concrete design choice supported by Dunning, Stanford & Jutte, and Seow.
- When the layout changes, the spline/hard-point set changes too. A layout-generative pipeline needs a layout-independent aero-structure coupling, such as fixed skin-surface spline points with a modal-mass or local-mode filter. Otherwise surrogate training data will contain spurious flutter points.

### Gaps
- No study found compares the mode-switching handlers head-to-head on the same wing.
- No study tracks flutter modes across discrete layout changes (as opposed to continuous TO iterations).

---

## Q5. Open gaps stated by the authors themselves

### Takeaway
The authors repeatedly name the following gaps:
- multi-metric, simultaneous constraint sets
- flutter in TO (convergence, local modes, sensitivity accuracy)
- dependence on the initial design (local optima)
- unrealistic resolution or material scaling
- missing loads (fuel, engine, gear, gust)
- OML/jig shape frozen, with no fuel-burn objective
- computational expense of nested MINLP
- manufacturability of TO results and of ply drops

Gust and transonic (non-linear) flutter are almost entirely absent from layout/TO work.

### Cited Findings
- Dunning et al.: "it appears that solutions may be dependent on the initial design." The coarse level-set mesh cannot represent thin semi-monocoque members, so designs are "likely to be much heavier and stiffer than real wing boxes" and material had to be scaled. The hump-mode switch "requires further investigation" — [NTRS 20150006020](https://ntrs.nasa.gov/citations/20150006020) [FT]
- Stanford & Dunning: a single topology must eventually satisfy all metrics simultaneously; panel buckling, drag and fuel burn are un-modeled; fuel, engine and landing-gear loads are omitted; TO should be combined with skin tailoring — [NTRS 20140007307](https://ntrs.nasa.gov/citations/20140007307) [FT]
- Stanford, Jutte & Coker: "Future work may expand the scope here to include design changes to the jig shape outer mold line (which is frozen here), and move from a structural weight reduction objective function, to one that accounts also for fuel burn." Also how the optimal rib/stiffener topology changes with span extension. The algorithm is "computationally expensive" — [NTRS 20190000445](https://ntrs.nasa.gov/citations/20190000445) [FT]
- Stanford & Jutte: explicit ply-drop manufacturing constraints are not included, only a spatial filter. Curvilinear stiffeners and tow steering show diminishing returns together — [NTRS 20160010113](https://ntrs.nasa.gov/api/citations/20160010113/downloads/20160010113.pdf) [FT]
- Jutte et al.: their parametric results "provide motivation for future optimization-based studies to fully exploit the trade-offs" — [NASA/TM-2015-218697](https://ntrs.nasa.gov/citations/20150003788) [FT]
- Roy et al.: no single infill strategy is best. A hybrid infill criterion is future work — [NTRS 20190004989](https://ntrs.nasa.gov/citations/20190004989) [FT]
- A 2025 AeroBest paper (Roncolini et al., Politecnico di Milano) notes "growing interest in incorporating flutter constraints into standard MDO frameworks," comparing optimizations with and without flutter — [re.public.polimi.it](https://re.public.polimi.it/bitstream/11311/1299135/1/Roncolini%20AeroBest2025%20rev.pdf) [SN]
- Brooks, Kenway & Martins, "Benchmark Aerostructural Models for the Study of Transonic Aircraft Wings," AIAA J 56(7):2840-2855, 2018 (the uCRM). It is the reference geometry cited by the CRM layout papers — [NTRS 20200002634, reference list](https://ntrs.nasa.gov/citations/20200002634) [AB]

### Inferences
These gaps map directly onto the planned IJASS paper on the fixed uCRM-9 OML:
1. **Combined constraint set:** flutter + divergence + 2.5 g + gust in one layout-plus-sizing optimization. No reviewed layout or TO paper includes gust; divergence appears only in Townsend 2018 (plates).
2. **Layout plus re-sizing, compared fairly:** gains reported against an equally re-sized conventional layout. The literature shows these can shrink to ~1%, so honest reporting is itself a contribution.
3. **Escaping initial-design dependence / local optima:** a generative model plus global search over layouts could address this. Dunning et al. and Roy et al. both flag it.
4. **Cost:** a surrogate for the flutter KS margin over layouts could replace the nested MINLP that Stanford et al. call expensive.
5. **Manufacturability:** discrete ribs and spars from a generator are more manufacturable than SIMP/level-set lattices, and curvilinear members tie to AM (EBF3).

Remaining open items beyond the plan's scope: transonic (CFD-based) flutter in layout optimization, uncertainty in flutter margins, and fuel-burn objectives with OML change.

### Gaps
- Whether the 2020s Stanford J Aircraft "Shape, Sizing, and Topology Design of a Wingbox Under Aeroelastic Constraints" already includes flutter, gust or uCRM is unknown and critical to novelty. Read it via AIAA ARC.
- No layout or TO study with gust constraints was found. Gust-constrained *sizing* studies (e.g., MDO Lab, NASA uCRM) are outside this note's scope and were not searched.
- Public code and data: no layout/TO paper here states public code. The uCRM geometry and FE models are public (MDO Lab), but that was not verified in this session.
