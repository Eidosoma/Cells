# Vesicle pores, Phase B: the declared laws (FR-39)

*Status: a desk draft of 28 November 2026, revised the same day after the user's decisions and the
adviser's conditions. It is not tagged and nothing in it is registered. No code was written and
nothing was run.*

*This file is the sheet to be tagged. A code-blind reference agent reads only the tagged sheet, so
everything a reference needs is here, and the sheet points to no other working file.*

*It builds on Phase A's sheet (docs/VESICLE_PORES_LAWS.md, tag
`pores-laws-sheet-registered-2026-11-22`) and on the landed deterministic representation (OL6).
The rulings it carries:*
- *D287's: line-tension nucleation, a hazard per membrane area, and σ_max kept;*
- *one line tension per composition (the user, 28 November);*
- *transient pores in the deterministic representation only;*
- *two landings, with the permeating lumen and area elasticity first and the pore episodes second;*
- *the family word `assembly_mechanics`.*

**What this sheet is.**
- **Its laws.** These are given in physical terms:
  - **Landing 1:** a vesicle whose lumen volume is a coordinate, filled by water through the
    membrane, and whose tension comes from a linear area-stretch law. Under it Phase A's hazard
    opens a pore, which ruptures as in Phase A.
  - **Landing 2:** the pore no longer ruptures at once. It grows, leaks volume, solute and cargo,
    and then reseals, or ruptures as the limit.
- **Its reference worlds** (§11). Every parameter in them has a written source or a stated
  numerical reason.
- **Only what someone has read.** Each form and value cites a source read directly, or read by
  the sourcing pass of 28 November (§13). Anything else is marked: derived, declared with a
  numerical reason, or named and not read.

**Words used.**
- **Declared:** a form or value this sheet sets. Each declared constant has a written source or a
  numerical reason (§12).
- **Cited:** read in the source named.
- **Derived:** computed here from declared and cited values.
- **Named, not read:** a work a read source cites. It carries no claim here.

## 0. Conventions

- **Units.** SI: V in m³, r and R in m, σ in N/m and Γ in N. η_s is in Pa·s, and η_m, a surface
  viscosity, in Pa·s·m. L_p is in m/(Pa·s), D in m²/s and c in mol/m³. F, heat and work are in
  k_BT, and pressures, water potentials and Δπ in Pa.
- **Constants.** k_B and N_A are exact (SI 2019), and R_gas = N_A·k_B. M_w = 18.0153 g/mol (NIST
  Chemistry WebBook).
- **IDs** are the post-rename ones (D345, D346, D371). The new interface is
  `cells.assembly_mechanics@1` and its laws are `cells.assembly_mechanics.<name>@1`. The new IDs are
  proposals.
- **Temperature.** T is the world's. Each parameter is declared at T, with its provenance. Only η_m
  has a temperature law in version 1 (Phase A's §4). L_p has none here, as the engine's water
  operator has none.

## 1. What each landing adds, and what it reuses

| Piece | Landing | Status | Role |
| --- | --- | --- | --- |
| `cells.assembly_hazard.pore_nucleation@1` | 1 | Reused: its functions, formulas and registration unchanged | The opening (Phase A §2, §4, §5, §7). σ comes from F, so w = 0 (OL6 S3, S4). It gains a third tension source: the elastic F under `permeating` (§5) |
| `cells.assembly_geometry.bilayer_geometry@1` | 1 | Reused | A_ref = q·W/2 through the geometry's own quanta (§2.1); the closure cost; the floor; σ_max |
| `cells.free_energy.ideal_mixing@1` | 1 | Reused | Its Stirling form in (d) |
| The water operator's flux law (§4) | 1 | Reused: one home | J = conductance × availability × drive, and its dissipation. The water operator `cells.operator.ideal_osmosis_linear_compliance_water@1` already holds it |
| `cells.assembly_mechanics.permeating_lumen@1` | 1 | New | The lumen's volume V as a coordinate, its osmotic F at V, and water's flow through the membrane (§4) |
| `cells.assembly_mechanics.area_elasticity@1` | 1 | New | The membrane's tension from its projected-area strain: the linear stretch law alone in version 1 (§3) |
| `lumen_volume: permeating` | 1 | New convention value | V is a coordinate, beside `declared` and `osmotic` |
| `cells.assembly_mechanics.pore_episode@1` | 2 | New | The pore radius as a coordinate, the edge energy, friction, leak-out, transport through the pore, resealing, and rupture as the limit (§6–§8) |
| Domain 7, `pore` | 2 | Reused | Its counter now counts a vesicle's openings: 0 at birth, plus 1 at each reseal. Phase A's §5 already defines the counter as the vesicle's pore draws |

**Exact events stay rupture only.** Every new piece is refused there by name, and so is
`lumen_volume: permeating`, since the exact kernel has no volume coordinate.

## 2. The vesicle's state and its free energy

### 2.1 Coordinates and areas

**Each living vesicle carries:**
- its real counts n (OL6's representation);
- its lumen volume V;
- in landing 2, its pore radius r while a pore is open, and none otherwise;
- its clock: H, the threshold E and the counter.

**Derived from them:**
- **The radius,** R = (3V/(4π))^(1/3). The vesicle is a sphere when tense. Idiart and Levin 2004
  write, in §II: "considering, for mathematical simplicity, a spherical vesicle of radius R, and a
  circular pore of radius r".
- **The membrane's projected area,** A_proj = 4πR² − πr², with r = 0 while closed. This is Idiart
  and Levin's "A = 4πR² − πr² is the total membrane area" (after their Eq. 8), and Karatekin et
  al. 2003's count 4πR² = A_p + πr² (their Eq. 1, checked on its equation image).
- **The reference area,** A_ref = q·W/2: the bilayer's area at zero tension, from the geometry's
  quanta and the counts. This is the area the landed lumen law uses, so the reference area has one
  home. If a later geometry varies its quanta with temperature, A_ref follows them.
- **The dilation,** α = A_proj/A_ref − 1.

### 2.2 The free energy (k_BT)

    F_cont(n, V, r) = F_ideal(n) + F_lumen(N_L, V) + F_el(α; A_ref) + C_close + [open]·2πrΓ/(k_BT)

- **F_ideal** is the declared ideal term (`cells.free_energy.ideal_mixing@1`) in its Stirling form
  (OL6, arithmetic A: every ln k! becomes k·ln k − k). In the lumen, with the landed law's
  convention of X = 1 there, F_ideal + F_lumen = Σ_s n_s·[μ°_s + ln(n_s/(N_A·c0·V_L)) − 1] +
  N_A·c_ext·V_L: an ideal dilute solution against a held bath. In the membrane, with the declared
  measure's offset c, it is Σ_i n_i·[μ°_i + ln(n_i/(N − c))]. That is zero mixing for a membrane
  of one species, plus its μ° terms. Held places carry no term.
- **F_lumen = −N_L·ln(N_A·c0·V_L) + N_A·c_ext·V_L,** with V_L the volume in litres and c0 and c_ext
  in mol/L.
  - This is the landed lumen law's closed form (`cells.free_energy.osmotic_lumen@1`, its module
    docstring), with V now a coordinate rather than min(V_osm, V_sph).
  - Its derivative is the osmotic pressure difference: −k_BT·∂F_lumen/∂V = k_BT·(N_L/V − N_A·c_ext)
    = Δπ, with V in m³ and c_ext in mol/m³ (derived).
  - That is van 't Hoff's law, which Idiart and Levin write as Δp_o = k_BT·N_A·c (their Eq. 2).
- **F_el** is §3's. **C_close** is the geometry's, counted once per living vesicle.
- **The edge energy** counts in landing 2, while the pore is open.
  - Γ is the composition's one line tension: the hazard's declared gamma_N (the user's ruling of
    28 November).
  - DOPC's two values for Γ are on record in §5.4.

### 2.3 Forces (derived)

- **On V:** −∂F/∂V·k_BT = Δπ − 2σ/R, the osmotic pressure less the Laplace pressure. It follows
  from ∂A_proj/∂V = 2/R and σ = k_BT·∂F_el/∂A_proj.
- **On r:** ∂F/∂r·k_BT = 2πΓ − 2πσr, the edge against the tension, as in Phase A §1.

### 2.4 The limit identity (derived; a test row)

As L_p → ∞ (§4), V minimises F at fixed counts. As K → ∞ (§3), α ≤ 0 is enforced. Together they
give the landed law: V = min(V_osm, V_sph(A_ref)) and σ = Δπ·R/2 (Laplace). So the landed osmotic
lumen is this sheet's double limit.

## 3. Area elasticity, version 1: the linear stretch law (`cells.assembly_mechanics.area_elasticity@1`)

    F_el = ½·K·A_ref·max(0, α)²/(k_BT),   σ = K·max(0, α)

### 3.1 Sources (cited)

- **Idiart and Levin 2004, Eqs. 8 and 9:** E_s = κ(A − A_0)²/(2A_0) and σ = κ(A − A_0)/A_0, with
  A = 4πR² − πr².
  - Their justification: "For large osmotic pressures, which are of interest to us, the membrane
    thermal undulations can be ignored and the membrane elastic energy takes a Hooke-like form".
- **Ryham, Berezovik and Cohen 2011:** "σ = S(A − A_0)/A_0 + W".
- **Kwok and Evans 1981:** a measured linear law. "The slope of the linear correlation is the
  elastic area compressibility modulus" (the text before their Fig. 7).

### 3.2 The one-sided rule (declared)

- σ = 0 at α ≤ 0, a floppy vesicle. This keeps the landed lumen law's floppy branch, where σ is 0
  (the osmotic_lumen@1 docstring), and refuses any compressive tension. A floppy vesicle's shape
  is not represented.
- σ is continuous at α = 0 and its slope jumps from 0 to K. So the crossing α = 0 restarts the
  integration, as the landed lumen's kink does (OL6 §3.2).

### 3.3 The modulus K: measured in a read source only

Version 1 admits a K measured in a source that was read. One composition qualifies:

| Composition | K | Source (read) | Note |
| --- | --- | --- | --- |
| Egg PC ("egg lecithin") | 0.140 N/m, SD 0.016 N/m: the single-walled group of their 35 vesicle tests (the double-walled group has a mean of 0.227 N/m) | Kwok and Evans 1981, abstract and the text of Fig. 7 (p. 644), by micropipette | Their stated lytic range is 3–4 dyn/cm, "equivalent to 2–3% area increase" (abstract) |

**Not admitted:**
- **Rawicz et al. 2000's twelve diacyl PCs,** SOPC (C18:0/1) among them. The abstract (read) gives
  only their mean, 0.243 N/m, "< ±10%", not each lipid's own measured value. Each lipid's value is
  in the full text, which is wanted (§3.6). The abstract describes the method: moduli "obtained from
  measurements of vesicle surface expansion under high tensions (>0.5 mN/m), which involve an
  increase in area per molecule and a small-but important-contribution from smoothing of residual
  thermal undulations".
- **POPC's 278 dyn/cm** in Mathai et al. 2008's Table I. It is computed from an X-ray bending
  modulus by the polymer-brush relation K_A = 24K_C/d_C², as Mathai et al.'s Materials and Methods
  state (read by the sourcing pass). It is not a measured stretch modulus.
- **Any composition without a read measurement.** A world declaring one is refused by its
  provenance's own words. The parse cannot check this, so the reviewer of each world does.

### 3.4 What K means here (declared)

- K is a measured modulus over the measured tension range: "apparent" in the sense of Rawicz et
  al.'s quotation above. Kwok and Evans's dilating tensions were above 1 dyn/cm (their p. 642, the legend of their pressure-length figure).
- Version 1 has no separate undulation regime, so a vesicle reaches tension sooner than it would
  with one. This is a stated simplification.

### 3.5 Domain (declared)

- **0 ≤ α ≤ α_max = 0.05.** Beyond it the run stops `outside_domain` (§8.4).
- **Its source:** egg PC's measured lytic strain, "2–3% area increase" (Kwok and Evans 1981).
- **Its numerical reason:** twice the largest measured lytic strain, so a vesicle at its measured
  lysis is inside the domain.

### 3.6 Wanted: the two-regime form (not in version 1)

- **What it is.** The unfolding of thermal undulations plus the direct stretch. Its source is
  Evans and Rawicz 1990, and Rawicz et al. 2000 in full. Neither was available.
- **It waits for Rawicz et al. 2000 (Biophys J 79:328–339) in full.** That paper also gives each
  lipid's own direct stretch modulus, which would admit SOPC and the other PCs to version 1's
  linear law.
- **When it comes,** it reads κ from the geometry's declared `kappa_kT`, so κ has one home. A world
  whose geometry declares `closure_cost_kT` instead has no κ, and the form refuses it.

## 4. The lumen's volume and water (`cells.assembly_mechanics.permeating_lumen@1`)

    dV/dt = J_w − [open]·Q,   J_w = conductance·availability·drive

with conductance = A_proj·L_p, availability = 1, and drive = ψ_bath − ψ_lumen.

### 4.1 One law with the engine's water operator

**The engine already holds this flux law.** `cells.operator.ideal_osmosis_linear_compliance_water@1`
(docs/PUMP_WATER_MODEL.md, read) states:

    Q = 1e15·A·Lp·a·(ψ_cell − ψ_outside),   ψ = P − Π,   D = 1e-3·Q·(ψ_cell − ψ_outside) ≥ 0

(pL/s and pJ/s). In its numerics the kernel is flow = conductance × availability × drive, and
heat = 1e-3 × flow × drive.

**This law is the same flux and dissipation, with the vesicle's own pressure term.**
- Inside: ψ_lumen = 2σ/R − k_BT·N_L/V.
- Outside: ψ_bath = −k_BT·N_A·c_ext, with the bath's pressure taken as the reference.
- So drive = Δπ − 2σ/R = −∂F/∂V·k_BT (§2.3).
- The dissipation is J_w·drive/k_BT ≥ 0 per second, booked as heat.

**Units.** The operator's scales (1e15 to pL, 1e-3 to pJ) become 1 and 1/k_BT here.

**What differs, so the operator itself is not reused.**
- Its pressure law is linear compliance, P = K_v(V/V_ref − 1) + P₀. The vesicle's is Laplace's
  2σ/R, with σ from §3.
- Its areas are fixed, while the vesicle's A_proj moves with V and r.
- Its host is the pump composite, not the assembly family.

**One home for the flux itself.**
- The flux function and its dissipation are shared with the operator, not copied.
- The water operator's records and programs stay bit for bit.

**Other read forms of the same law:**
- Idiart and Levin 2004, Eqs. 1 and 4: 4πρR²·dR/dt = j_w − πr²ρv, with j_w = P(4πR² −
  πr²)[c − Δp_L/(10³·k_BT·N_A)]. Their P is mass-based; its units were not read.
- Mathai et al. 2008, Eq. 2 (read by the sourcing pass).

### 4.2 The membrane's water parameter: one convention, L_p

- **The key.** Each world declares L_p under the water operator's own name,
  `hydraulic_permeability_m_per_Pa_s`, as {value, provenance}.
- **A source that reports P_f, the osmotic water permeability,** is converted in the provenance
  by L_p = P_f·v_w/(R_gas·T), at the source's temperature.
  - The water operator's documentation states this relation, citing Manning and Kay 2023, Eq. 6
    (named, not read).
  - It follows from Mathai et al. 2008's Eq. 2, dV_r/dt = P_f × SAV × V_w × (C_in/V_r − C_out),
    with van 't Hoff (derived; read by the sourcing pass).
- **v_w = M_w/ρ_w(T).** ρ_w is from the NIST Chemistry WebBook (IAPWS-95), read by the sourcing
  pass. At 298.15 K, v_w = 1.80686 × 10⁻⁵ m³/mol.
- **Sources for P_f** (none for POPC from a GUV method):
  - **Olbrich et al. 2000, abstract** (read by the sourcing pass): "the apparent coefficient for
    water permeability at 21 degrees C varied modestly in a range from approximately 30 to 40
    microm/s for mono- and dimono-unsaturated PCs" (GUVs, micropipette).
  - **Mathai et al. 2008, Table I,** at 30 °C (LUVs, stopped flow): POPC (13.0 ± 0.44) × 10⁻³
    cm/s; DOPC (15.8 ± 0.58) × 10⁻³ cm/s.
  - **The methods disagree.** Mathai et al.'s Discussion quotes Olbrich's DOPC as 0.0042 cm/s at
    21 °C, "∼0.0067 cm/s at 30°C" by their extrapolation, against their own 0.0158 cm/s. So a P_f
    is declared with its method.

### 4.3 The bath (declared)

- **c_ext** is declared and held, as the landed lumen law declares it.
- **In landing 2,** every species that crosses the pore has a held bath place at c_s,out, and the
  parse requires c_ext = Σ_s c_s,out.
- **A finite bath** for a species that crosses the pore is refused in version 1. The held c_ext
  and the bath's real dilution would differ.

### 4.4 Domain (declared)

- **A dilute lumen,** an ideal Δπ: Σ_s c_s,in ≤ 0.25 M (§12).
- **A sphere when tense** (§2.1). At α ≤ 0, R is the volume-equivalent radius, and the shape is not
  represented.
- **V > 0** on every accepted step; otherwise the step is retried, as OL6's envelope does.

## 5. Opening (reused) and the clock

### 5.1 The opening law

The opening is `cells.assembly_hazard.pore_nucleation@1`, unchanged:

    k_v = A_ref·ν_A·σ^(1/2)·T^(−3/2)·exp(−E_A/(R_gas·T))·exp(−πΓ²/(σ·k_B·T))

- σ is §3's, from F, so w = 0.
- **The event pair,** restated from Phase A's tagged sheet (§7 there), where σ comes from F:
  - σ_β = πΓ²/(k_B·T), and the critical radius is r_c = Γ/σ;
  - the damping is ζ = 4π·η_m(T), with η_m(T) = η₂₉₈·(T/298.15 K)·exp[(E_A/R_gas)·(1/T −
    1/298.15 K)];
  - the reverse rate is the collapse of a critical pore, P = (σ_β·σ)^(1/2)/ζ;
  - the site density is n_s = 4π·η₂₉₈·ν_A·exp(−E_A/(R_gas·298.15 K)) / (π^(1/2)·Γ·k_B^(−1/2)·
    298.15 K), per m²;
  - the opening's ΔF_open = σ_β/σ − ln(A_ref·n_s) (k_BT), to leading order in r_c/R;
  - so q_open = −ΔF_open = ln(A_ref·n_s) − σ_β/σ = ln(k_v/P), with w = 0.
- **The parse** admits it under `permeating` with area elasticity, and requires σ_max ≤ σ_β/4, as
  OL6 S3 requires under the osmotic lumen.

### 5.2 Landing 1: rupture at opening

The opening is Phase A's rupture: the existing release, with cause `pore`, booked as OL6 books it.

### 5.3 Landing 2: the episode starts, and the clock re-arms

**The clock.**
- **Before an opening,** H integrates k_v, as in OL6 S3, under D309's bound.
- **While a pore is open,** H is frozen and no second opening is drawn. One pore is open at a time:
  - Karatekin et al. 2003, abstract: "Only a single pore is observed at a time in a given vesicle";
  - Idiart and Levin 2004, §II: "Here we consider the opening of a single pore".
- **At birth,** the counter is c = 0 and E_0 = −ln u(7, key, 0).
- **At each reseal,** c ← c + 1, E_c = −ln u(7, key, c) and H ← 0. One key draws the same E
  sequence in every run.

**The start.** The open pore starts at r_0 = r_c + δr, with r_c = Γ/σ and δr = (k_BT/(πσ))^(1/2).
- E(r) = 2πrΓ − πr²σ has curvature −2πσ at r_c. So δr is where E falls k_BT below the barrier
  (derived).
- **The numerical reason:** near r_c the pore leaves as exp(t/τ_esc), with τ_esc = (2η_m +
  Cη_s·r_c)/σ. Doubling δr shifts every later time by τ_esc·ln 2: 1.3 × 10⁻⁷ s in reference world
  R1 (§11; derived).

**The settling booking.** q_settle = −(F_cont(n, V, r_0) − [F_cont(n, V, closed) + ΔF_open]). So
the opening's bookings sum to −(F_cont(r_0) − F_cont(closed)), with no work.

### 5.4 One line tension per composition, and DOPC's two values on record

**The ruling.** Γ is the hazard's declared gamma_N, and it sets both the barrier and the open
pore's edge (the user's ruling, 28 November 2026).

**The values read:**

| Composition | Γ | Kind | Source (read) |
| --- | --- | --- | --- |
| DOPC | 10.97 pN | Rupture kinetics | Phase A's registered fit (FR-31, 22 November 2026) |
| DOPC (diC18:1) | 11.5 pJ/m | Rupture kinetics | Evans, Heinrich, Ludwig and Rawicz 2003, Table 1 |
| DOPC | 27.7 ± 2.5 pN | Pore closure (electroporation) | Portet and Dimova 2010 |
| SOPC (C18:0/1) | 13 pJ/m | Rupture kinetics | Evans et al. 2003, Table 1 |
| Egg PC (with 1 mol% rhodamine-PE) | 14.2 ± 0.7 pN | Pore closure | Portet and Dimova 2010 |

- **Portet and Dimova's other edge tensions:** DOPC/cholesterol (5:1) 36.4 ± 1.9 pN and DOPC/DOPE
  (5:1) 15.6 ± 1.3 pN. They quote a DOPC literature range of 3.9 to 25 pN.
- **On record: DOPC's two kinds differ by a factor of about 2.5.**
  - Under the ruling, a DOPC world takes the kinetic value, Phase A's, for both. Its open pore then
    closes more slowly than the closure measurement implies. This is a scope line.
  - Taking the closure value with only ν_A refitted is excluded by the rupture data: at 27.7 pN
    the law makes the rate rise about e^10.5 from 7.0 to 8.0 mN/m at 25 °C, against about e^1.76
    read (derived).
- **SOPC's kinetic value and egg PC's closure value agree within 10%,** though they are two
  compositions. No composition was read with both kinds. Reference world R1 takes egg PC (§11).

### 5.5 Disclosed: the mechanism of nucleation

Karatekin et al. 2003 judge that nucleation "is likely to be induced by a surface defect, and not
by thermal activation" ("Growth" stage). Phase A's law is thermal (D287).

## 6. The open pore's radius (`cells.assembly_mechanics.pore_episode@1`, landing 2)

    (2η_m + C·η_s·r)·dr/dt = σ·r − Γ

### 6.1 Sources (cited)

- **Ryham, Berezovik and Cohen 2011, Eq. 1:** C·η_s·r·r′ + 2η_m·r′ = σr − γ, with η_m = η_l·d.
  - The membrane friction is F_m = 2η_m·r′ (the paper's Conclusions: "We adopted the BGS formalism
    … to define the total internal membrane friction as F_m = 2η_m·r′").
  - The aqueous friction is F_s = Cη_s·r·r′.
- **Karatekin et al. 2003, Eq. 3** (equation image checked): 2η_s·ṙ/r = σ − 𝒯/r, with their η_s
  "the surface viscosity in N s/m". It is the C = 0 case, with the same factor 2.
- **The gradient form (derived).** dr/dt = −(∂F/∂r)·k_BT/(2π(2η_m + Cη_s·r)). It dissipates
  2π(2η_m + Cη_s·r)·ṙ²/k_BT ≥ 0.
- **One membrane friction.** Ryham's 2η_m, times 2π, is Phase A's ζ = 4πη_m. So one friction serves
  the opening's damping and the open pore.

### 6.2 Parameters

- **C = 8.085.** Ryham et al., Appendix A ("Calculating C numerically"): "The constant C = 8.085
  was evaluated by applying a numerical quadrature to the integral expressions for the lateral
  friction F_s".
  - Their curve fits, 8.16 and 8.4469, are not used.
  - **Disclosed:** Appendix A's opening paragraph ("How do the friction coefficients compare?")
    calls 8.085 "determined from a curve fit to experimental data", which contradicts the
    quadrature sentence. The quadrature value is used.
- **η_m(T)** is Phase A's §7 scale: η₂₉₈ = 3 × 10⁻¹⁰ Pa·s·m, with E_A = 27 kJ/mol. A cross-check:
  Ryham et al. take η_l = 1 P and d = 3 nm, which is 3 × 10⁻¹⁰ Pa·s·m.
- **η_s:** one aqueous viscosity per world, declared with its provenance (§12). These sources were
  read by the sourcing pass:
  - water, from the NIST WebBook (IAPWS 2008): 0.8900 mPa·s at 298.15 K;
  - sucrose solutions, Nain, Pal and Neetu 2013;
  - glucose solutions, Comesaña et al. 2003.
- **Γ** (§5.4).

### 6.3 Domain

- Ryham et al.'s derivation "assumes that the efflux of the aqueous solution is through a small
  hole in an infinite plane. However, experimentally, r can become appreciable relative to R"
  ("Improvements that can be made to DAV").
- So r stays below R/2, the rupture limit of §8.2.

## 7. Leak-out and transport through the pore (part of `pore_episode@1`, landing 2)

### 7.1 Volume

    Q = r³·Δp_L/(3η_s),   Δp_L = 2σ/R

- **Ryham et al. 2011:** "This flux is Pr³/(3η_s), where P is the pressure drop across the pore
  (see pg. 153 of Happel and Brenner)". Happel and Brenner 1983 is named, not read.
- **Karatekin et al. 2003, Eq. 4** (equation image checked): Q = 2σr³/(3η_o·R), with η_o "the
  viscosity of the internal liquid".
- **Idiart and Levin 2004, Eq. 5:** v = Δp_L·r/(3πη), "For low Reynolds numbers".
- **Only the hydrostatic (Laplace) pressure drives flow through the hole** (declared: a hole is not
  selective). The osmotic difference drives water through the membrane only (§4).

### 7.2 Each species s

**Convection,** J_s,conv = Q·c_s,in. Q ≥ 0, since σ ≥ 0, so it is upwind from the lumen.
- Idiart and Levin 2004, Eq. 7: (4π/3)R³·dc/dt = −4πR²c·dR/dt − πr²cv.

**Diffusion, in both directions:**

    J_s,diff = G_D(r)·D_s·(c_s,in − c_s,out),   G_D(r) = [h_m/(πr²) + 1/(2r)]⁻¹,   h_m = 3 nm

- **The form.** The total resistance of a pore of length h_p and radius a, with access on both
  sides, is γ[h_p/(πa²) + 1/(2a)]: Sahu and Zwolak 2019, Eq. 4, read by the sourcing pass.
  - Their Eq. 3 gives the access resistance per side, γ_b/(4a), "normally credited" to Hall 1975
    and derived earlier by Maxwell. Hall 1975 and Maxwell are named, not read.
  - The diffusive analogue maps electrical current to molar flux, 1/γ to D, and potential to
    concentration (derived). So the flux is G_D·D·Δc.
  - For r ≫ h_m, G_D → 2r.
- **The length,** h_m = 3 nm: Ryham et al.'s bilayer thickness ("We let d = 3 nm").
- **Read support for the scaling:** Idiart and Levin 2004's effusion time, "τ_e ≈ R₀³/(rD)" (their
  Eq. 49), is the time scale of a current ∝ r·D·c.
- **A bath-only species** enters the lumen by the same law. Its lumen place starts at the trace
  count of §12.

**The per-species balance (derived).**
- Idiart and Levin's c is "the difference between the internal and the external molar
  concentrations of solute" (§II), and their Eq. 7 conserves V·c while the pore is closed. That
  equals the lumen's count only when the bath holds none.
- This sheet balances each species' count exactly, against the held bath.

### 7.3 The second law, channel by channel (derived)

- **Convection:** Q·[Δp_L + k_BT·Σ_s(c_s,in·ln(c_s,in/c_s,out) − c_s,in + c_s,out)]/k_BT ≥ 0 for
  Q ≥ 0, since x·ln(x/y) − x + y ≥ 0.
- **Diffusion:** Σ_s J_s,diff·ln(c_s,in/c_s,out) ≥ 0.
- **Each channel's margin is checked** at every stage, as (d) checks its steps.

### 7.4 Parameters

**D_s, per species at T** (declared, with provenance). The sources were read by the sourcing pass
as NIST TRC's ThermoML transcriptions of the papers' data:

| Solute | Source | 298.15 K |
| --- | --- | --- |
| Sucrose | Ribeiro et al. 2006 | 5.20 × 10⁻¹⁰ m²/s (0.01 M), 5.04 × 10⁻¹⁰ m²/s (0.1 M) |
| Glucose | Ribeiro et al. 2006 | 6.76 × 10⁻¹⁰ m²/s (0.01 M) |

Mogi et al. 2007 give sucrose's dilute value 4% higher at 298.2 K.

### 7.5 Domain (declared)

- **The Reynolds number,** Re = ρ_w·v_L·r/η_s with v_L = Q/(πr²), stays at or below Re_max = 1.
- Beyond it, the run stops `outside_domain`. The thin-hole limit is not a stop: r = R/2 is the
  rupture of §8.2.

## 8. Resealing, rupture and stops (landing 2, except §8.3 and §8.6)

### 8.1 Resealing

- **The reseal is the downward crossing r = r_min, at r_min = 5 nm** (§12).
- **The booking** is q_reseal = −(F_cont(closed) − F_cont(r_min)).
- **Then:**
  - the pore is removed;
  - the clock re-arms (§5.3);
  - the vesicle keeps its counts and V.
- **A reseal writes the pore records (§10) and no relations row.** It is neither a fission nor a
  break.

### 8.2 Rupture, the limit

- **The rupture is the upward crossing r = r_term = R/2** (§12). Its outcome is Phase A's: the
  release from the open state, with cause `pore`.
- **Why R/2 (derived).** With σ from F, the pore's own area relieves the strain at r = 2R·α^(1/2).
  This is Karatekin et al.'s critical radius, "the radius corresponding to the complete
  relaxation of the membrane tension" (their equation image M4, with R_i ≈ R).
  - At α ≤ α_max = 0.05 that radius is at most 0.447R, below R/2.
  - So R/2 is reached only if the tension cannot relax. That is the limit FR-39 asks for.

### 8.3 Lysis at σ_max (both landings)

OL5's rule stands (D287): the upward crossing σ = σ_max lyses, with cause `threshold`. Whichever
crossing comes first acts.

### 8.4 The domain stop

- **Re > Re_max, or α > α_max,** stops the run `outside_domain`.
- The status joins episode and permeating worlds' own lifecycle table, as `pore_clock.lifecycle`
  extends pore worlds'. The representation's registered statuses are unchanged.

### 8.5 Ties and restarts

- **Ties are refused.** Two crossings within `same_instant` of each other, or a crossing at a stop,
  are refused (FR-20's rule, as in (d)). The crossings are opening, reseal, rupture and σ_max.
- **The integration restarts** at every opening and reseal, where the coordinates change, and at
  α = 0.

### 8.6 Stops (both landings, declared)

- **A shear on a closed vesicle under `permeating`:**
  - Its admission is the existing operator's (OL6 §3.4), with the reduced volume read from the
    coordinate: v = V/V_sph(A_ref). So a tense parent (v ≥ 1) is refused by v ≤ k^(−1/2), as
    today.
  - The mean split extends to V: each daughter takes V/k, and the last takes the complement.
  - Each daughter draws its own clock at birth: counter 0 on its new key (OL6 S3).
- **A shear on a vesicle with an open pore** is refused, with the outcome `refused_open_pore`
  (landing 2).
- **A serial transfer beside `permeating`** is refused by name in version 1. It would change the
  bath under a held c_ext.

## 9. The ledger

Every booking keeps q = −ΔF + w, with F_cont now holding V and r.

| Booking | Landing | What pays | Where it goes | Form |
| --- | --- | --- | --- | --- |
| Water through the membrane (continuous) | 1 | F: osmotic against Laplace | Heat. Volume from the held bath, recorded as ∫J_w dt | J_w·(Δπ − 2σ/R)/k_BT ≥ 0 per second |
| Opening (event) | 1, 2 | F | Heat: q_open (landing 1), or q_open + q_settle (landing 2); w = 0 | §5.1, §5.3 |
| Rupture (event) | 1, 2 | F | Phase A's release, from the open state | §5.2, §8.2 |
| σ_max lysis (event) | 1, 2 | F | The existing release | Unchanged |
| Pore friction (continuous) | 2 | F: edge against tension | Heat | 2π(2η_m + Cη_s·r)·ṙ²/k_BT ≥ 0 |
| Leak-out (continuous) | 2 | F: Laplace and mixing | Heat. Volume out (∫Q dt). Each species' count to its held bath place, with that place's reservoir work, w_r = −μ_held × the amount taken | §7.3, ≥ 0 |
| Diffusion through the pore (continuous) | 2 | Each species' μ_in − μ_out | Heat. Counts to or from the held places, with their reservoir work | Σ_s J_s,diff·ln(c_in/c_out) ≥ 0 |
| Reseal (event) | 2 | F (the edge at r_min) | Heat q_reseal | §8.1 |

**What closes, and how.**
- **Energy:** F_cont(t) − F_cont(0) = W − Q − S at every row, to OL6 §2.2's tolerance. Events close
  exactly.
- **Moieties:** to 10⁻¹². The fluxes move counts linearly, and a Rosenbrock step with an exact
  Jacobian keeps linear invariants.
- **Volume:** V(t) − V(0) = ∫J_w dt − ∫Q dt. These are two quadrature components, so the identity
  is linear and closes to rounding.
- **Cargo:** each lumen species' change equals minus the sum of its convective and diffusive
  transfers, plus any other law's terms. It is recorded per episode and per channel.

## 10. Records

Following FR-47's precedent, each record is written only where its law is declared.

- **Landing 1, in `permeating` worlds:**
  - each row adds V, R, A_proj, α and σ;
  - the heat by channel adds `water`;
  - the lifecycle adds `outside_domain`.
- **Landing 2, in episode worlds,** run.json's `pores.episodes` holds one entry per episode:
  - its slot, key and counter, and the threshold E drawn;
  - the opening's time, σ, k_v, r_c, r_0, q_open and q_settle;
  - the peak radius and its time;
  - the end's time and its fate (`resealed`, `ruptured`, `threshold`, `outside_domain` or
    `open at horizon`), and the duration;
  - ∫J_w and ∫Q;
  - each species' leaked count, convective and diffusive;
  - the heat by channel, q_reseal, the largest Re and the largest r/R.
- **Rows** in episode worlds add r (null when closed), H and the counter.
- **Worlds without these laws** write nothing new. Phase A's and OL6's pore records are unchanged.

## 11. Reference worlds, and what the references compute

### 11.1 The inputs

A reference is computed from this sheet alone. Its inputs:
- the world's parameters, in §11.3;
- for each run, the thresholds E_c the engine drew, as numbers taken from its records. These are
  draws, not physics, so no generator is reproduced.

### 11.2 What it computes

1. **F_cont and its partial derivatives;** σ(α) by §3; the forces of §2.3.
2. **The ODE system for one vesicle against a held bath:** the counts, V, r while open and H while
   closed, with these event rules:
   - the opening at H = E_c, and the start at r_0 (§5.3);
   - the reseal at r_min, with the re-arm at c + 1;
   - the rupture at r_term;
   - σ_max;
   - restarts at openings, reseals and α = 0;
   - ties refused;
   - the domain stop;
   - in landing 1, the opening is the rupture.
3. **Per run:** every event's time; V(t), σ(t), r(t) and each species' count at the registered
   times; ∫J_w and ∫Q; each species' leaked count by channel; the heat by channel; every event
   booking.
4. **The books:** the energy closure, each channel's margin, and the volume and species identities.
5. **Before any opening,** H(t) along the deterministic trajectory. Landing 1's opening statistics
   use it: P(no opening by t) = exp(−H(t)).
6. **Closed-form checks,** in worlds made for each:
   - **slow closure:** R²·ln r linear in t, with slope −2Γ/(3πη). This is Karatekin et al.'s text
     after their Eq. 12, and Portet and Dimova's Eq. 1;
   - **fast closure:** t = t_c − Cη_s·r²/(2Γ) − 2η_m·r/Γ (Ryham et al., stage 3);
   - **the double limit** (§2.4);
   - **Phase A's pair identity** (§5.1).

### 11.3 World R1: egg PC, T = 298.15 K

Every value has a written source or a numerical reason. "Proxy" marks a written source for another
composition.

| Quantity | Value | Source or numerical reason |
| --- | --- | --- |
| Founder radius R_0 | 10 µm, at α = 0 (just spherical): V_0 = (4/3)πR_0³ | Numerical: the size of the GUVs in the read sources, about 20 µm across (Evans et al. 2003, methods) |
| K | 0.140 N/m | Kwok and Evans 1981, egg PC, measured |
| Γ (barrier and edge) | 14.2 pN | Portet and Dimova 2010, egg PC, closure. SOPC's kinetic 13 pJ/m is within 10% (§5.4) |
| σ_β, σ_β/4 | 0.15389 N/m, 0.03847 N/m | Derived |
| ν_A | 9.27 × 10³⁷ m⁻²·s⁻¹·(N/m)^(−1/2)·K^(3/2) | Numerical. It gives k_v = 2 s⁻¹ at σ = 3.5 mN/m on A_0, so the first opening falls inside egg PC's measured lytic range, 3–4 dyn/cm (Kwok and Evans 1981). k_v is 1.2 × 10⁻³ s⁻¹ at 3.0 mN/m and 521 s⁻¹ at 4.0 mN/m (derived). No egg PC rupture kinetics was read, so this is not a physical claim |
| E_A, η₂₉₈ | 27 kJ/mol, 3 × 10⁻¹⁰ Pa·s·m | Phase A's tagged sheet (DOPC). A proxy |
| σ_max | 6 mN/m | Numerical. It is above the measured lytic range, so the hazard opens first. It is below K·α_max = 7 mN/m, so the domain stop comes after it. It is below σ_β/4, as the parse requires |
| L_p | 2.551 × 10⁻¹³ m/(Pa·s) | From P_f = 35 µm/s, the middle of Olbrich et al.'s 30–40 µm/s at 21 °C for mono- and dimono-unsaturated PCs (a proxy), by L_p = P_f·v_w/(R_gas·T) at 298.15 K. The 4 K difference is declared, as no temperature law exists for L_p |
| v_w | 1.80686 × 10⁻⁵ m³/mol | NIST WebBook (IAPWS-95), 298.15 K |
| η_s | 1.069 mPa·s | 200 mM sucrose at 298.15 K, derived from Nain et al. 2013's data (sourcing pass): the lumen's liquid, which is the one that leaks out (Karatekin et al.'s η_o is "the viscosity of the internal liquid"). The 151 mM bath is about 1.014 mPa·s by the same interpolation, about 5% lower (derived). The gap is recorded, as §12 requires |
| Lumen solutes | sucrose 200 mM, and glucose 1 mM as a second species | Sucrose: the GUV interior in Evans et al. 2003's methods, "sucrose solution (200 mM)". Glucose: numerical, a second species with a different D |
| Bath | sucrose 151 mM (held), plus glucose held at a trace c_trace = 10⁻⁹ M | Numerical. The lumen's 201 mM against the bath's 151 mM gives Δc = 50 mM. A burst expels about 1.5·α_open ≈ 3.8% of the lumen at its concentration, so Δc must be several times that for the vesicle to tense again. A quasi-static estimate, in which each burst returns the vesicle to α = 0 at its concentration (derived), gives openings near 4, 10, 16, 24, 35, 51 and 83 s. With Δc = 10 mM it would open once, near 35 s, and then tense to only about 1.2 mN/m, where k_v is effectively zero (derived) |
| D | sucrose 5.04 × 10⁻¹⁰ m²/s; glucose 6.76 × 10⁻¹⁰ m²/s | Ribeiro et al. 2006 at 298.15 K, the 0.1 M and 0.01 M rows (sourcing pass). The 0.2 M sucrose value is about 4% lower by the rows' trend: a declared approximation |
| C, h_m | 8.085; 3 nm | Ryham et al. 2011 |
| Area per lipid, for the counts only | 0.683 nm² per lipid per leaflet | Kučerka et al. 2006, POPC at 30 °C (sourcing pass), a proxy. It sets N = 2A/a, about 3.7 × 10⁹ lipids, and nothing in the dynamics |
| Closure cost | 250 k_BT | Numerical. It enters no rate, and cancels from every booking except a lysis's release, where it is released whole |
| min_count | 98 | The envelope's qualified n_min (D368) |
| Horizon, observation times | 120 s, every 1 s | Numerical: the quasi-static estimate's seven openings fall by about 83 s, so the horizon holds them all, with margin |
| Standard state | c0 = 1 M; μ° = 0 for sucrose and glucose, in the lumen and in the bath; the lipid's μ° = 0 | Numerical. The lumen and the bath are one aqueous solvent, so nothing partitions between them, and a held place's μ is ln(c_out/c0). R1's membrane has one species and no membrane step, so the lipid's μ° enters no rate and no booking's difference |
| Membrane, conventions | one lipid species, area quantum q = 0.683 × 10⁻¹⁸ m² at one quantum per lipid; vesicle floor 1 quantum; tokens `discrete`, `multinomial`, `count_on_m`, `permeating`, `uncatalysed`, `kept` | Numerical. With one species and no membrane step, the measure's offset and the membrane kinetics enter no rate. The floor is required by the geometry and lies far below the envelope. `kept` is the floor's required token |

### 11.4 The worlds built on R1

| World | Landing | What it is | What it checks |
| --- | --- | --- | --- |
| R1-swell | 1 | R1 with the pore law, rupture at opening | The swelling trajectory, and H(t) until the opening. The independent acceptance's populations of identical founders use it, with every bath place held, so each vesicle's σ(t) is the same until its own opening |
| R1-limit | 1 | R1 without the pore law, with K scaled by 10⁵ and the bath at 200.84 mM sucrose (Δc = 0.16 mM against the lumen's 201 mM), against the landed osmotic lumen world with the same counts | The stiff limit of §2.4, at equilibrium: σ and V within 2 × 10⁻³ relative. Numerical reasons: the inextensible tension Δπ·R/2 = 1.98 mN/m stays below σ_max; the gap near the limit is about 1.5·c_in·R_gas·T·R/(2K), which is 2.7 × 10⁻⁴ at this K (derived); equilibrium does not depend on L_p, and the stiff vesicle relaxes in about 7 ms at R1's L_p (derived) |
| R1-episode | 2 | R1 with the episode law | Each episode and the cycle |
| R1-closure | 2 | R1 opened by a declared initial pore at fixed counts, with leak-out set where the stage holds | The closed forms of §11.2, item 6 |

## 12. Every declared constant: a written source or a numerical reason

| Constant | Value | Written source | Numerical reason |
| --- | --- | --- | --- |
| The one-sided rule | σ = 0 at α ≤ 0 | The landed lumen law's floppy branch (osmotic_lumen@1) | No compressive tension, and a floppy shape is not represented |
| α_max | 0.05 | Kwok and Evans 1981: lysis at "2–3% area increase" | Twice the largest measured lytic strain |
| Re_max | 1 | Idiart and Levin 2004: the leak-out holds "For low Reynolds numbers" | R1's Re stays below 0.7 even if its opening tension, about 3.6 mN/m, were held while r reached the complete-relaxation radius, about 3.2 µm (derived, an upper bound). Beyond 1, the cited form's assumption is lost |
| r_min | 5 nm | Ryham et al.'s bilayer thickness, d = 3 nm | The closure time left from r_min, (2η_m·r_min + Cη_s·r_min²/2)/Γ, is 2.2 × 10⁻⁷ s in R1 (derived) |
| r_term | R/2 | Ryham et al.'s thin-hole domain sentence; Karatekin et al.'s M4 | 2R·α^(1/2) ≤ 0.447R at α ≤ α_max, so R/2 is reached only if the tension cannot relax |
| δr | (k_BT/(πσ))^(1/2) | — (derived from E″(r_c) = −2πσ) | Doubling it moves later times by 1.3 × 10⁻⁷ s in R1 |
| h_m | 3 nm | Ryham et al., d | — |
| Lumen trace count | 1,000 molecules | — | At least the envelope's 98 (D368), times 10. In R1's lumen that is 4 × 10⁻¹⁰ M, 2 × 10⁻⁹ of its 0.2 M (derived) |
| Bath trace | 10⁻⁹ M | — | 7 × 10⁻⁹ of R1's 0.151 M bath. Back-diffusion is under 10⁻⁶ of the cargo's outward diffusion at 1 mM |
| One pore at a time; H frozen while open | — | Karatekin et al. 2003; Idiart and Levin 2004 | — |
| One η_s per world | — | Nain 2013; Comesaña 2003 (sourcing pass); Karatekin et al.'s η_o | The lumen's, the liquid that leaks. R1's two sides differ by about 5% (derived). Unequal solutions record the gap, which is up to about 10% for 200 mM sucrose against dilute glucose |
| Dilute-lumen bound | Σ_s c_s,in ≤ 0.25 M | — | The reference worlds' lumens are at most 0.201 M. The bound fences the ideal van 't Hoff law to the range the reference worlds use. A source for sucrose's osmotic coefficient is to be read before the bound is raised |
| Restarts at α = 0, openings and reseals | — | OL6 §3.2's rule at a kink | The method keeps its order across the kink |
| σ_max ≤ σ_β/4 at parse | — | Phase A §2; OL6 S3 | The law's domain holds on every trajectory that has not lysed |

## 13. Sources, and how each was read

**Read directly by this sheet's author:**
- **Idiart MA, Levin Y (2004).** Rupture of a liposomal vesicle. *Phys Rev E* 69:061922 (arXiv
  cond-mat/0404557, https://ar5iv.labs.arxiv.org/html/cond-mat/0404557). Read: §II and Eqs. 1–9,
  and Eq. 49 with the sentence after it.
- **Ryham R, Berezovik I, Cohen FS (2011),** *Biophys J* 101:2929, doi:10.1016/j.bpj.2011.11.009
  (Phase A's saved PMC text). Read: Eq. 1; the leak-out; d; C; the domain sentence; stage 3.
- **Karatekin E et al. (2003),** *Biophys J* 84:1734, doi:10.1016/S0006-3495(03)74981-9 (Phase
  A's saved PMC text). Read: the text, and the equation images M1–M4 and M8–M10.
- **Portet T, Dimova R (2010),** *Biophys J* 99:3264, doi:10.1016/j.bpj.2010.09.032 (Phase A's
  saved PMC text). Read: Eq. 1, the edge tensions, and η for 260 mM glucose.
- **Kwok R, Evans E (1981),** *Biophys J* 35:637, doi:10.1016/S0006-3495(81)84817-5 (the user's
  download). Read: the abstract, the text of Figs. 6–7 and the method.
- **Evans E, Heinrich V, Ludwig F, Rawicz W (2003),** *Biophys J* 85:2342,
  doi:10.1016/S0006-3495(03)74658-X (the user's download). Read: Table 1 and the methods.
- **Rawicz W et al. (2000),** *Biophys J* 79:328, doi:10.1016/S0006-3495(00)76295-3. The abstract
  only.
- **Mathai JC et al. (2008),** *J Gen Physiol* 131:69 (Europe PMC JATS,
  https://www.ebi.ac.uk/europepmc/webservices/rest/PMC2174160/fullTextXML). Read: Table I.
- **The engine:**
  - docs/PUMP_WATER_MODEL.md;
  - `src/cells/numerics/osmotic_water.py`;
  - `src/cells/operators/osmotic_water.py`, its conductance;
  - `src/cells/models/assembly_lineages_v2/lumen.py`;
  - Phase A's tagged sheet.

**Read by the sourcing pass of 28 November, from these copies:**
- **Sahu S, Zwolak M (2019).** Colloquium: Ionic phenomena in nanoscale pores through 2D materials.
  *Rev Mod Phys* (arXiv:1809.05098, https://arxiv.org/abs/1809.05098). Read: Eq. 3 (§III.B) and
  Eq. 4 (§III.C).
- **Olbrich K, Rawicz W, Needham D, Evans E (2000).** Water permeability and mechanical strength of
  polyunsaturated lipid bilayers. *Biophys J* 79:321. Read: the abstract (PubMed 10866958, through
  NCBI's E-utilities), its sentences on water permeability only.
- **Kučerka N, Tristram-Nagle S, Nagle JF (2006).** *J Membr Biol* 208:193–202 (the Nagle
  laboratory's copy, https://lipid.phys.cmu.edu/papers05/JMBUnsat-05.pdf). Read: Table 1, p. 198.
- **Mathai et al. 2008** (the Europe PMC copy above). Read: Materials and Methods ("Structural
  Measurements"), Eq. 2, and the Discussion.
- **Ribeiro ACF et al. (2006),** *J Chem Eng Data* 51:1836–1840, as NIST TRC's ThermoML
  transcription (https://trc.nist.gov/ThermoML/10.1021/je0602061.xml).
- **Mogi N, Sugai E, Fuse Y, Funazukuri T (2007),** *J Chem Eng Data* 52:40–43, as ThermoML
  (https://trc.nist.gov/ThermoML/10.1021/je0601816.xml).
- **The NIST Chemistry WebBook,** SRD 69 (https://webbook.nist.gov/chemistry/fluid/): water at
  0.101325 MPa. Its density is IAPWS-95 (Wagner and Pruß 2002) and its viscosity IAPWS 2008 (Huber
  et al. 2009). Checked against IAPWS R12-08, Table 4, p. 8.
- **Nain AK, Pal R, Neetu (2013),** *J Chem Thermodyn* 64:172–181, as ThermoML
  (https://trc.nist.gov/ThermoML/10.1016/j.jct.2013.05.012.xml).
- **Comesaña JF et al. (2003),** *J Chem Eng Data* 48:362–366, as ThermoML
  (https://trc.nist.gov/ThermoML/10.1021/je020153x.xml).

**Named, not read:**
- Hall 1975 (*J Gen Physiol* 66:531);
- Maxwell 1892;
- Happel and Brenner 1983;
- Brochard-Wyart, de Gennes and Sandre 2000;
- Evans and Rawicz 1990;
- Manning and Kay 2023;
- Rawicz et al. 2000 in full, which is **wanted** for §3.6.

## Amendment 1 (29 November 2026)

**Why.** The code-blind references found 22 gaps (G1–G22) and structural findings (F2, F3, F5, F6)
in this sheet as tagged, and the builder raised two items (B1, B2).

**How it reads.**
- This amendment resolves each item. It states requirements and the rules that fix values. It writes
  no value that a reference computes.
- Where there was a choice, it takes the strict side.
- It overrides any earlier line of the sheet that it contradicts. Everything else stands.
- The table gives each item's ruling, its reason, and whether an acceptance may depend on it.
  §A1.1–§A1.7 give the rulings that need more than a line.

| Item | Ruling | Reason | Acceptance may depend on it |
| --- | --- | --- | --- |
| G1 | A1's population is N = 1,536 vesicles: 48 independent runs of R1-swell, each a population of 32 identical founders, pooled (§A1.1) | The clock bound tightens as a population's slots grow, so no population exceeds 32 slots. N is set by the plants' power at FR-60's levels, computed from the reference alone before any run; whole runs are added if a plant falls short | Yes |
| G2 | A1's checkpoints are the 19 opening quantiles (§A1.1). The 1 s observation grid is not used for A1 | F5: that grid holds one informative point | Yes |
| G3 | FR-60's levels, per checkpoint: pass band at 10⁻⁵, fail band at 10⁻⁹. No widening for the number of checkpoints (§A1.1) | The plan fixed FR-60's levels. Not widening is the strict side of multiplicity | Yes |
| G4 | A1's plants P1–P3 and A2's plants Q1–Q6 (§A1.1, §A1.2) | An acceptance needs a plant that shows each check can fail (D430) | Yes |
| G5 | Landing 1 records every threshold drawn, opened or not, with its fate and time (§A1.4) | The per-vesicle check and the quantile counts need them | Yes |
| G6 | A2's comparison rule (§A1.2) | The sheet lacked one | Yes |
| G7 | The engine's settings, the clock bound, the decade check, ties and the closure (§A1.3) | The bands are valid only where the engine's error moves no count | Yes |
| G8 | W = Σ_i k_i·n_i, the footprint in quanta, real in (d). A_ref = q·W/2. R1's lipid count is N_lipid = round(8π·R_nom²/q), with R_nom = 10⁻⁵ m and one quantum per lipid, so A_ref = q·N_lipid/2 is not exactly 4π·R_nom² (§A1.5) | The world's founder counts are integers at parse, whichever representation runs | Yes |
| G9 | Founder counts are integers: each is round() (to the nearest, half to even) of its expression in §A1.5, as the engine declares it. In (d) the state is real from then on | Forced by the world's parser, not chosen. The reference recomputes at these integers | Yes |
| G10 | Derived inputs are defined by formula, not by their printed roundings (§A1.5) | So both sides use the same inputs | Yes |
| G11 | ρ in Re is the leaking liquid's density, the lumen's (§A1.5) | It is larger than water's, so Re is larger and the domain stop is stricter | Only through the domain stop. An acceptance run that stops fails |
| G12 | R1-closure is withdrawn from version 1 (§A1.6) | An under-declared world cannot be accepted | No: §11.2 item 6 stays a development check |
| G13 | At an opening, σ is the closed state's at the located crossing H = E, with r = 0: the hazard's σ. It sets r_c, δr and ΔF_open. After the start, σ is the state's, with A_proj less πr_0² | The pair and the start are defined at the instant of opening | Yes |
| G14 | R1 declares `multinomial`, so c = 0 (§11.3's tokens). With one membrane species and no membrane step, the membrane's term is constant and cancels from every booking | Stated already, now pointed to | No |
| G15 | The release booking at a rupture or a σ_max lysis (§A1.7) | It was the existing release in name only | Yes, in A1's books (the engine's own check), and in A2 if a release occurs |
| G16 | S is the sinks' total (OL6 §2.1). No sink acts in R1's worlds, so S = 0 there. The bath's water is no work column: N_A·c_ext·V is inside F_lumen, so J_w books heat only. W is the held places' reservoir work, continuous and at events. F_cont(t) − F_cont(0) = W(t) − Q(t) − S(t), where Q is the continuous heat plus every event's booking | Each term named | Yes |
| G17 | R1-limit changes only K (× 10⁵), the sucrose bath (200.84 mM) and the pore law (absent). Every other place and value of R1 stays, glucose included | The fewest unstated changes | Yes, for R1-limit |
| G18 | §11.3's quasi-static estimate is illustrative. It assumed E = ln 2, the median threshold, and an instant burst to α = 0 | It is not a law | No |
| G19 | Observation times are 0, 1, 2, … s, up to and including the horizon. The start row is written | As OL6's rows: the start, each observation, each event, the end | Yes |
| G20 | Extrema are refined, not taken at accepted steps (§A1.4) | A time band means nothing at step resolution | Yes |
| G21 | Each episode records V and every vesicle place's count at its opening and at its end. Rows carry the full state (§A1.4) | Recorded, not derived | Yes |
| G22 | The pending threshold is recorded (§A1.4) | A reference needs every E drawn | Yes |
| F2 | The reseal is the first strict downward crossing of r_min after the pore has been above it (§A1.6) | The start r_0 may lie below r_min | Yes |
| F3 | R1-episode's horizon is extended to 300 s, about twelve swelling relaxation times. Every episode that begins before it is judged (§A1.2) | The strict side judges more episodes | Yes |
| F5 | As G2 and G5 | — | Yes |
| F6 | q_settle's closed form is an A2 check (§A1.2) | It is exact, and derived from §5.3 | Yes |
| B1 | The founder's reduced volume v_0 = V_0/V_sph(A_ref) is declared by `permeating_lumen@1`, as `founder_reduced_volume`, with its provenance, and V_0 = v_0·A_ref^(3/2)/(6√π). R1 declares v_0 = 1, so α_0 = 0 to rounding, and R_0 := (A_ref/(4π))^(1/2), not R_nom | A founder just spherical at zero tension | Yes |
| B2 | Σ_s c_s,in ≤ 0.25 M is refused at parse on the founder, by name. At run time its upward crossing stops the run `outside_domain`, as Re > Re_max and α > α_max do | A domain bound is checked where the state can cross it | An acceptance run that stops fails |
| B3 | R1 carries the scaffolding the engine requires of every world: a step (a decoupled pool pair X ⇌ Y), a pool place for the lipid (held at the trace), and c_ext at least the pool's declared solutes. All three are part of R1, and they leave its physics unchanged (§A1.5) | The engine's parse rules: a world declares a step; a lysis returns its lipids to a pool place; c_ext covers the pool's solutes (§0.2c rule 6) | Yes: c_ext includes the pair |

**One more requirement, not among the gaps.** R1's founder counts exceed the world parser's
founder bound of 2³¹ − 1.
- Under `lumen_volume: permeating`, whose worlds run only in (d), a founder count may be any
  integer up to 2⁵³, which is exact in binary64. This covers single lineages and populations
  alike.
- Every other world keeps 2³¹ − 1, with its refusal unchanged.
- Acceptance: yes. R1 cannot be declared without it.

### A1.1 A1, landing 1: the opening statistics under a changing tension (G1–G4, F5)

**The world and the seeds.**
- **The world** is R1-swell: R1 with the pore law, where an opening is Phase A's rupture. It runs
  as independent populations of 32 identical founders under `cells.population.shared_pool@1`, with
  every bath place held. There are 48 runs, so N = 1,536.
- **The slot count** is at most 32, since the clock bound (§A1.3) tightens as a population's slots
  grow.
  - It is fixed before any honest run, from development runs on seeds disjoint from the
    acceptance's.
  - If those runs show the bound near its limit, the slot count is lowered and the run count
    raised, to keep N.
  - A run that the bound refuses in the honest set fails A1.
- **The pooling rule.** Each checkpoint's count is the sum over the runs. Independent runs give
  independent Bin(n_run, q) counts under the law, so the pooled count is Bin(N, q) exactly.
- **Each run's seed and slot count** are fixed in the acceptance's spec before any run. The seeds
  are disjoint from every spent seed.

**The checkpoints.** t_q, where 1 − exp(−H_ref(t_q)) = q, for q = 0.05, 0.10, …, 0.95.
- They come from the reference's H_ref alone.
- They are fixed in the acceptance's spec before any engine run.

**The statistic.** The number of vesicles opened by t_q, cumulative. Under the law it is
Bin(N, q) exactly:
- σ(t) is the same for every vesicle until its own opening;
- each threshold is an independent unit exponential;
- a release goes to held places and reaches no other vesicle.

**The bands.** FR-60's shape: each checkpoint's band is the largest central one with at most half
its level in either tail.
- **Pass:** every count lies in its pass band, at the level 10⁻⁵ per checkpoint. The family-wise
  false-failure level is then at most 19 × 10⁻⁵. Its exact value, from a dynamic program over the
  multinomial increments, is computed in the spec before any run.
- **A plant must land outside the fail band,** at the level 10⁻⁹ per checkpoint, at one checkpoint
  or more. Its escape probability must be at most 10⁻⁶, computed from the reference alone before
  any run.

**The plants** (G4), each in the engine only, through a scoped registry or a planted layout:
- **P1:** ν_A × 1.5. Caught by the counts and by the per-vesicle check: it moves every opening far
  beyond δt_H.
- **P2:** K × 1.2. Caught by the counts and by the per-vesicle check: σ(t), and so every opening,
  moves.
- **P3:** the threshold taken as 1 − u in place of −ln u. Caught by the counts only. The per-vesicle
  check reads the engine's own recorded E, so a wrong transform from u to E is invisible to it.

**The counts do not depend on the clock.** A D309-sized error in H moves an opening probability by
at most 2 × 10⁻³·max(H·e^(−H)) = 7.4 × 10⁻⁴ (derived), far less than a band's half-width at
N = 1,536. So the counts are A1's statistical test.

**The per-vesicle check tests the engine's declared clock accuracy, D309's, and no tighter one**
(rtol does not control H). Each vesicle's recorded opening time t_open is compared with the
reference's t_ref(E) for its recorded threshold E (§A1.4):

    |t_open − t_ref(E)| ≤ δt_H + e_t,   δt_H = (2 × 10⁻³·E + 10⁻¹⁰·N_acc)/k_ref

- **The numerator** is D309's per-step bound on H, |U^H| ≤ 10⁻¹⁰ + 2 × 10⁻³·|ΔH|, summed over the
  accepted steps to the opening, where H = E. N_acc is the number of those steps. Where the
  per-opening count is not recorded, the run's total is used, an upper bound.
- **k_ref** is dH/dt = k_v at t_ref(E), from the reference.
- **e_t** is the reference's own event-time error.

**The swelling.** One founder's V, σ and H at the observation times are compared with the reference
under §A1.2's band form.

### A1.2 A2, landing 2: the relaxation after an opening (G4, G6, F3, F6)

**The world.** R1-episode, as 128 single-lineage runs. Their seeds are fixed in the spec before any
run.

**The horizon** (F3) is 300 s, with observations every 1 s.
- It is about twelve τ_sw, where τ_sw = 1/λ is R1's founder's swelling relaxation time about
  α = 0: λ = (2L_p/R_0)·(1.5·c_in·R_gas·T + 2K/R_0), with c_in the founder's lumen concentration
  in mol/m³ (derived by linearising §2–§4; τ_sw ≈ 25 s in R1).
- **Reason:** the drive left after each burst shrinks, so the late intervals grow toward the
  relaxation scale.
- **What is judged.** Every episode that begins before the horizon: whole if it ends before it,
  and up to it otherwise. The number of episodes is not a criterion.
- **Near the horizon.** Comparison stops at T_h − δt*(T_h).
  - An opening that either side places within its own δt_H + e_t of the horizon is not compared,
    and neither is anything after it.
  - An event either side places after the stop is not compared, and neither is any threshold it
    would re-arm.

**The inputs.** The engine's recorded thresholds E_c, every one, the pending one included (§A1.4).

**The comparison** (G6):
- **Event times.**
  - An opening is a clock crossing, so it takes §A1.1's per-vesicle band, δt_H + e_t.
  - A state event (the refined peak, a reseal, a rupture, a σ_max lysis, a domain stop) is compared
    in time since its episode's opening, within δt* = 10·(rtol·max(1 s, |t|) + e_t). Here e_t is the
    reference's own event-time error from its rtol ladder.
  - Absolute times after an opening inherit its δt_H.
- **Within an episode,** quantities are compared at registered times τ after each side's own
  opening: r, V, each count, ∫J_w, ∫Q, the leaked counts by channel and the heat by channel. Each
  agrees within 10·(rtol·|y_ref| + atol_y) + e_y.
  - atol_y = rtol × the quantity's scale: V_0 for V, r_min for r, the founder's count for a count,
    and max(1, |q_open|) k_BT for a heat;
  - e_y is the reference's own error.
- **Between episodes,** at absolute times, the band adds |dy/dt|·(δt_H + δt*), with δt_H that of
  the last opening.
- **The refined extrema** (§A1.4) take the same bands.
- **q_settle against its closed form** (F6): q_settle = 1 − ln(A_ref·n_s) − K·π²·r_0⁴/(2·A_ref·k_B·T),
  at the recorded σ_open, r_0, A_ref and n_s. It holds within 64ε × the sum of its terms'
  magnitudes. It follows from §5.3 with r_0 = r_c + δr.
- **The books:**
  - every run's closure holds to OL6 §2.2's tolerance;
  - each channel's margin is ≥ −64ε·|term|;
  - the volume and species identities hold to rounding.
- **The re-armed draws.** FR-60's bands, at §A1.1's levels:
  - for each counter c ≥ 1, the counts of u_c = exp(−E_c) below 0.1, 0.5 and 0.9, each
    Bin(N_c, q);
  - the count of runs with u_1 < u_0, which is Bin(N, ½).

**The plants,** each in the engine only:
- **Q1:** C = 0;
- **Q2:** the leak-out off;
- **Q3:** the pore's diffusion off;
- **Q4:** the reseal located at its step's end, which must fail its event-time band;
- **Q5:** a reused draw (u_1 = u_0), which must fail the u_1 < u_0 band;
- **Q6:** δr × 10, which must fail the in-episode bands. Its departure, about τ_esc·ln 10 (§5.3),
  lies far outside δt*, so it checks that the engine's start is the declared one.

Which check catches each: Q1–Q3 the in-episode bands; Q6 those and the state events' δt*; Q4 the
state events' δt*; Q5 the u_1 < u_0 band.

**Each plant's power is shown before the honest comparison is evaluated:**
- for a change of law (Q1–Q3, Q6), from the reference with the plant applied;
- for a change of procedure (Q4, Q5), from the plant run's own records.

A plant that cannot leave its band is replaced, before the honest comparison, by a stronger one of
the same kind, and the replacement is recorded.

**A2 fails** on any run that stops `stalled`, `step_limit` or `outside_domain`, or that is refused
for a tie.

### A1.3 The engine's settings for the acceptances (G7)

- **`execution.representation`:**
  - the integrator is `cells.solver.rosenbrock_rodas4_dense@1`, starting at rtol = 10⁻¹⁰, with
    atol_count = 10⁷·rtol at every setting (10⁻³ at that rtol) and step_limit = 10⁷;
  - the envelope's min_count is 98 (D368).
  - **Numerical reasons:** rtol × R1's smallest founder count stays far above atol_count at every
    setting, so the relative error governs. A run that reaches step_limit fails.
- **The clock.** D309's bound, |U^H| ≤ 10⁻¹⁰ + 2 × 10⁻³·|ΔH| per accepted step, is unchanged. H
  takes no part in step selection, so R1-swell, whose hazard rises fast near the opening, may break
  it at rtol = 10⁻¹⁰.
  - The builder probes this first.
  - If the bound refuses, rtol is tightened as far as the engine's floor, 10⁻¹³. The setting used is
    recorded.
  - If 10⁻¹³ still refuses, or if an H error moves a count in the decade check, that is an engine
    gap. It is reported, not worked around.
  - **H stays out of step selection,** as OL6's S3 designed it. That keeps OL6's property that a pore
    world takes exactly its pore-free twin's steps.
  - The per-vesicle band is the engine's declared accuracy (D309), so version 1 needs no engine
    change.
  - **A named follow-up, not in version 1:** a tighter clock, by H in step selection or by a step
    cap from the hazard's rise time. It would be a separate engine change, and it would give up the
    twin property.
- **The decade check.** Each acceptance's runs are repeated a decade from the setting used, with
  atol_count scaled the same way.
  - The repeat is at a tenth of the setting where that lies inside the engine's range [10⁻¹³, 10⁻³],
    and at ten times it otherwise, if the clock bound admits that.
  - A1's 19 counts must be identical.
  - A2's quantities must stay within their bands at the setting used.
  - A verdict that moves with the tolerance fails.
  - If neither repeat is admitted, the record says so. The per-vesicle check (§A1.1) and A2's bands
    against the reference then stand alone, since they bound the engine's error directly.
- **Ties.** A refusal under `same_instant` (4 ulps) fails the acceptance. Among distinct thresholds a
  tie at that width is negligible, so a tie means duplicated draws.
- **The closure** holds to OL6 §2.2's tolerance in every run, and moieties to 10⁻¹².

### A1.4 Records (G5, G20, G21, G22)

**Landing 1,** in pore worlds under `permeating` only, so OL6's pore worlds keep their records:
- **one entry per threshold drawn,** opened or not, in draw order. Each carries its key, counter, E,
  the time drawn, and its fate with its time and its clock H:
  - `opened` at the opening, which is the rupture;
  - `lysed` at σ_max;
  - `split` at a shear;
  - `alive` at the run's end, whose E is the pending threshold.
- The build's `statistics.pores.vesicles` is this record.
- Each rupture's event keeps Phase A's and OL6's fields.

**Landing 2,** in episode worlds:
- **the same per-threshold entries,** one per counter c, with each fate's time, including every
  pending threshold at the horizon (G22);
- **each episode's record** adds V and every vesicle place's count at its opening and at its end
  (G21), besides §10's fields;
- **refined extrema** (G20): the peak radius and its time, the largest Re and the largest r/R.
  - Each is located as the root of its time derivative on the dense output, by OL6 §3.2's crossing
    method: bracketing at the 10 points, the Illinois method, and the re-step.
  - Each is recorded, and none stops or restarts the integration.
  - An extremum at an episode's start or end is recorded there.
- **Rows** carry the full state: every count, V, r (null when closed), H and the counter.

### A1.5 Inputs defined exactly (G10, G11; with G8, G9 and B1)

**R1's declared integers and c_ext, exactly as the engine declares them** (G8, G9, B1, B3). Each
is computed in binary64 in the order written, and the reference recomputes at the same integers:
- **The lipids:** N_lipid = round(8·π·R_nom²/q), with R_nom = 10⁻⁵ m and q = 0.683 × 10⁻¹⁸ m².
  Then A_ref = q·N_lipid/2.
- **The volume:** V_0 = v_0·A_ref^(3/2)/(6·√π) in m³, with v_0 = 1, and V_0,L = 10³·V_0 in litres.
- **The lumen:** each count is round(c × 10⁻³ × V_0,L × N_A), with c in mM: sucrose 200 and glucose 1.
- **The scaffold.** A decoupled pool pair X ⇌ Y by `cells.reaction.stochastic_mass_action@1`, with
  forward rate 1 s⁻¹ and μ° = 0 for both. X and Y are finite pool places of 1,000 molecules each, in
  a pool of volume V_pool = 10⁻⁶ L.
- **The lipid's pool place** is held at the trace, 10⁻⁶ mM, with μ° = 0.
- **c_ext** (mM) is the sum, in the pool's place order, of its declared solutes' concentrations:
  - the lipid's trace (10⁻⁶ mM);
  - the sucrose bath (151 mM);
  - the glucose trace (10⁻⁶ mM);
  - then each of the pair's two places, at 1,000/(N_A·V_pool) × 10³ mM.

  So c_ext equals the pool's declared solutes, which is §0.2c rule 6 at its limit.
- **Why R1's physics is unchanged.** The pair touches no vesicle place, and it sits at equilibrium
  (equal counts and equal μ°), so its net flux and its heat are zero at all times. It enters only
  c_ext, where its share is below 10⁻¹³ (derived). Its counts exceed the envelope's 98. The lipid's
  pool place enters only the release (§A1.7).

**The derived inputs** are computed in binary64, in the order written, and the world file declares
each value with its formula as provenance. §11.3's printed values are roundings, for reading only.
- v_w = M_w/ρ_w, with M_w = 18.0153 × 10⁻³ kg/mol and ρ_w = 997.0476 kg/m³ (NIST Chemistry
  WebBook, water at 298.15 K and 0.101325 MPa);
- L_p = P_f·v_w/(R_gas·T), with P_f = 3.5 × 10⁻⁵ m/s and T = 298.15 K;
- σ_β = πΓ²/(k_B·T);
- ν_A = (2 s⁻¹)/[A_ref·σ_*^(1/2)·T^(−3/2)·exp(−E_A/(R_gas·T))·exp(−σ_β/σ_*)], with σ_* = 3.5 ×
  10⁻³ N/m and A_ref the founder's.

**Every other input** (K, Γ, E_A, η₂₉₈, C, h_m, D_s, η_s, the concentrations, r_min and the
traces) is exactly its printed value.

**ρ in Re** (G11) is the lumen liquid's density. For R1 that is 1024 kg/m³, derived by linear
interpolation in mass fraction between Nain et al. 2013's densities at 298.15 K (1017.19 kg/m³ at
w = 0.05 and 1037.45 kg/m³ at w = 0.10), at the lumen's sucrose mass fraction.

**The acceptance's first check.** Before any comparison, it requires:
- the recorded founder counts equal to these rules' integers;
- v_0 and every derived input within 4 ulps of the rules' values.

### A1.6 The reseal (F2), and R1-closure (G12)

**The reseal.**
- The guard r − r_min, with direction down, is armed by the pore's upward crossing of r_min. It is
  armed at the start if r_0 ≥ r_min.
- The reseal is the first strict downward crossing after arming. The upward crossing is not an
  event.
- r_0 < r_min whenever Γ/σ_open + δr < r_min (derived).
- An episode whose pore turns back below r_0 before arming stops the run `outside_domain`. The
  start's rule assumes the pore grows past r_min. At the start σ·r_0 − Γ = σ·δr > 0 (derived), so no
  acceptance world is expected to reach this stop, and none may.

**R1-closure is withdrawn.**
- The closed forms' stages are asymptotic inside R1-episode. A world built for them would need a
  declared initial pore, which no other consumer needs yet.
- §11.2 item 6's slow- and fast-closure forms stay as development checks for the builder and the
  reference, never acceptance criteria.
- F6's exact closed form for q_settle is an A2 check instead.

### A1.7 The release at a rupture or a σ_max lysis (G15)

**One event booking:**
- each of the vesicle's membrane and lumen molecules goes to its species' pool place (each has one:
  Phase A's parse rule);
- a held place takes them back, with reservoir work w_r = −Σ_s μ_held,s·m_s, where μ_held,s = μ°_s +
  ln(c_s,out/c0) and m_s is the amount taken back;
- a finite place adds them;
- the vesicle's V and r are dropped, and its closure cost is released.

**The heat** is q = −(F_cont(after) − F_cont(before)) + w_r.
- F_cont(before) is at the vesicle's state at the event: the open state at r_term for a rupture
  (its edge energy included), and the closed state for a σ_max lysis.
- F_cont(after) holds no term of that vesicle: no F_lumen, F_el, edge or C_close.
- A landing-1 rupture keeps OL6's two-part booking, whose ΔF_open cancels.

**R1's lipid** declares its pool place held at the trace 10⁻⁹ M (10⁻⁶ mM), with μ° = 0. Numerical reason: it
enters no rate and only the release's w_r, and the booking closes for any value.

**What an acceptance reads of it:**
- A1's runs end each vesicle with a release, and their books close by the engine's own check
  (§A1.3).
- A2 compares a release's time and booking if one occurs.

## Amendment 2 (29 November 2026)

**Why.** The code-blind references were redone at amendment 1. They found one blocking gap (A-F1),
ten smaller ones (A-G1–A-G4 and A-G6–A-G10), and a wording to correct.

**How it reads.** As amendment 1: requirements only, no value that a reference computes, the strict
side wherever there is a choice. It overrides amendment 1 and the sheet wherever they contradict it.

| Item | Ruling | Reason | Acceptance may depend on it |
| --- | --- | --- | --- |
| A-F1 | A2's comparison is conditioned: each episode's reference starts from the engine's recorded opening state (§A2.1) | Each opening may be off by up to D309's bound, which moves every in-episode quantity beyond A2's bands. Conditioning leaves in-episode error only, with no engine change | Yes: it is A2's rule |
| A-G1 | Comparison is at the engine's own row times, with the reference evaluated there (§A2.1) | A binary64 time t_open + τ is placed only to within half an ulp | Yes |
| A-G2 | Each band scale is stated (§A2.2) | Several were unstated | Yes |
| A-G3 | δt*'s \|t\| is stated for each use (§A2.2) | It was ambiguous | Yes |
| A-G4 | ρ enters Re, which serves both the domain stop and the recorded largest Re that A2 compares. The declared ρ = 1024 kg/m³ is an input, and its derivation used sucrose's molar mass, 342.30 g/mol (§A2.2) | Re is recorded and compared, not only used as a stop | Through Re's comparison only. Both sides use the declared ρ, so the check tests Re's arithmetic and extremum, not ρ's value |
| A-G6 | The convective heat is stated in its general form (§A2.3) | B3 makes c_ext larger than the leaking solutes' Σc_out | Yes: A2's heat by channel |
| A-G7 | The band shape is stated (§A2.2) | FR-60's wording was ambiguous | Yes |
| A-G8 | OL6 §2.2's energy-closure tolerance is stated (§A2.2) | It was cited, not given | Yes |
| A-G9 | Resolved by A-F1's conditioning. Each episode starts from the engine's own state, so no opening error carries into the counts after it | — | Yes |
| A-G10 | A landing-1 rupture's two-part booking is defined (§A2.3) | It was named, not defined | Yes: A1's books, by the engine's own check |
| r_0 | An opening starts below r_min for most openings, not all (§A2.3) | Amendment 1's rule covers both cases | No |

### A2.1 A2's conditioned comparison (A-F1, A-G1, A-G9)

This replaces §A1.2's rules for event times, for quantities within an episode, between episodes
and near the horizon. §A1.2's world, horizon, inputs, books, re-armed draws, plants and plant power
stand.

**Segments.** Each run splits at the engine's recorded openings into segments [t_k, t_k+1). Segment
k begins at the k-th opening, with these recorded values (§A1.4):
- its time t_k and its threshold E_k;
- V, and every vesicle place's count, at that opening.

The first segment begins at t = 0, from the founder.

**The reference for segment k:**
- It starts from the engine's recorded state at the engine's recorded time.
- It computes σ_open from that state: the closed state, with r = 0, by §3. From σ_open it takes
  r_c, δr and r_0 (§5.3).
- It solves the episode to its end, and the swelling after it, until the next recorded opening or
  the horizon.
- After the reseal, H runs from 0, with the next recorded threshold E_k+1.

**The comparison points** are the engine's own row times, as recorded in binary64. The reference is
evaluated at exactly those times, and the time since the opening is t_row − t_k, in binary64.

**The bands.**
- At each row, |y_engine − y_ref| ≤ 10·(rtol·|y_ref| + atol_y) + e_y. This holds within an episode
  and after it alike, with the scales of §A2.2.
- After an episode's end, the band adds |dy/dt|·δt*_end, where δt*_end is the δt* of that end.

**The events:**
- **An episode's end and its refined peak** are compared in time since its opening, within δt*.
- **A state event in the swelling segment** (a σ_max lysis or a domain stop) is compared in time
  since that segment's start, within δt*.
- **The next opening** is compared with the reference's crossing, from its own continued state,
  within §A1.1's per-vesicle band δt_H + e_t.

**The opening's bookings,** q_open and q_settle, are compared at the recorded opening state. F6's
closed form stands.

**Near the horizon:**
- Comparison stops at T_h − δt*, with |t| = T_h − t_s, where t_s is the start of the current
  segment.
- An opening that either side places within its own δt_H + e_t of the horizon is not compared, and
  neither is anything after it.

**Withdrawn from amendment 1:**
- "absolute times after an opening inherit its δt_H";
- the between-episode term |dy/dt|·(δt_H + δt*).

**Why this is the rule.**
- Each episode's comparison carries in-episode error only.
- The count shift between episodes that an opening error would cause is gone (A-G9), since every
  episode begins from the engine's own state.
- The opening's own error is judged once, at the opening, by the per-vesicle band.

### A2.2 Scales, |t|, the band shape, ρ and the closure (A-G2, A-G3, A-G4, A-G7, A-G8)

**Band scales.** atol_y = rtol × scale_y:

| Quantity | scale_y |
| --- | --- |
| V | V_0 |
| α | α_max |
| r | r_min |
| r/R | 1/2 (that is, r_term/R) |
| σ | σ_max |
| Re | Re_max |
| H | max(1, E) of the current threshold |
| A count | the founder's count of that place |
| A leaked count, by channel | the founder's lumen count of that species |
| ∫J_w, ∫Q (over an episode, or since t = 0) | V_0 |
| A heat, by channel, or an event's booking | max(1, \|q_open\|) k_BT |

**δt* = 10·(rtol·max(1 s, |t|) + e_t).** |t| for each use:
- **An episode's end and its refined peak:** the time since that episode's opening, t_k.
- **A state event in a swelling segment:** the time since that segment's start.
- **δt*_end in the after-end band:** the episode's duration.
- **The horizon's stop:** T_h − t_s.

**The band shape** (it replaces "largest central"). For a count K ~ Bin(n, p) at the level ℓ, the
band is [a, b], where:
- a = max{k : P(K < k) ≤ ℓ/2};
- b = min{k : P(K > k) ≤ ℓ/2};
- each probability is computed exactly, with no normal approximation.

This is the narrowest band whose two tails each hold at most half the level.
- **Pass:** a ≤ K ≤ b at ℓ = 10⁻⁵.
- **A plant lands outside** when K < a or K > b at ℓ = 10⁻⁹.

**ρ.** The declared ρ = 1024 kg/m³ is the input.
- It enters Re, which is read by the domain stop and by the recorded largest Re. A2 compares the
  latter at scale Re_max.
- **Its derivation:** w = c·M/ρ by fixed point, interpolated linearly between Nain et al. 2013's
  densities (§A1.5). It uses M = 342.30 g/mol for sucrose, C₁₂H₂₂O₁₁, from the conventional
  standard atomic weights of C, H and O. Those weights are standard values not read for this sheet.
- No acceptance depends on the derivation.

**The energy-closure tolerance** (OL6 §2.2, as the engine implements it). At every row:

    |(F_cont(t) − F_cont(0)) − (W − Q − S)| ≤ 100·rtol·max(1, |Q_c| + |W_c| + B) + 64·ε·(|F_cont(t)| + |F_cont(0)| + B)

- Q_c and W_c are the continuous heat and reservoir work, the integrated components.
- B is the sum of the event bookings' magnitudes up to that row: heat, reservoir work, shear,
  transfer, sink and hold.
- ε = 2⁻⁵², binary64's epsilon.

### A2.3 The convective heat, a landing-1 rupture's booking, and r_0 (A-G6, A-G10)

**The convective heat, general form** (the law; it replaces §7.3's printed form):

    q̇_conv = (Q/(k_B·T))·[Δp_L + R_gas·T·Σ_s(c_s,in·ln(c_s,in/c_s,out) − c_s,in + c_s,out) + R_gas·T·(c_ext − Σ_s c_s,out)]

- **Units:** q̇_conv is in k_BT per second, and the concentrations are in mol/m³. The sums run over
  the species that cross the pore.
- **§7.3's form** is the special case c_ext = Σ_s c_s,out.
- **Where it comes from (derived).** The convective outflow of dV of lumen solution, booked against
  F_cont with F_lumen's bath term N_A·c_ext·V and the held places' reservoir work, gives
  dV·[Δp_L − R_gas·T·(Σ_s c_s,in − c_ext) + R_gas·T·Σ_s c_s,in·ln(c_s,in/c_s,out)], which is the
  bracket above.
- **The second law still holds.** c_ext ≥ Σ_s c_s,out (§0.2c rule 6, and B3), so for Q ≥ 0 every
  term is ≥ 0, and the channel's margin stays ≥ 0.

**A landing-1 rupture's two-part booking,** as OL6 books it. It is one event:
- **The opening:** q_open = −ΔF_open + w. Here w = 0 with σ from F, and ΔF_open = σ_β/σ − ln(A_ref·n_s)
  (§5.1).
- **The release from the open state** (§A1.7): q_release = −(F_cont(after) − [F_cont(before) +
  ΔF_open]) + w_r.
- **The event's total** is q_open + q_release = −(F_cont(after) − F_cont(before)) + w_r, so ΔF_open
  cancels.
- **Records:** both parts are kept, as `opening_heat_kT` and `release_heat_kT`, with w_r as
  `release_reservoir_work_kT`.

**r_0 and r_min.**
- An opening starts below r_min only when Γ/σ_open + δr < r_min. That holds for most openings, not
  all.
- No line of the sheet or its amendments is to be read as saying that every opening starts below
  r_min.
- Amendment 1's rule covers both cases: arming by the upward crossing, or at the start when
  r_0 ≥ r_min.

## Amendment 3 (29 November 2026)

**Why.** Under amendment 2's conditioned rule, the references accept an honest engine and catch
every plant. They found two small gaps, which this amendment closes.

**How it reads.** As before: requirements only, no value that a reference computes, the strict side.
Nothing else in the sheet or its amendments changes. How the records map onto these quantities
(A2-G2) is the acceptance's to fix, not the sheet's.

**A2-G1: event rows are judged as events.**
- **The problem.** At an engine's event row, r and the other fast quantities cannot be judged by
  §A2.1's row band alone. The event rows are an opening, a refined peak, a reseal, or an episode's
  other end (a rupture, a σ_max lysis or a domain stop). A pore that closes fast moves r by many
  bands within the event's own time error, and even within the binary64 placement of the event.
- **The event's time** is judged in time since the episode's opening, within δt*, with |t| as in
  §A2.2. At the opening row itself that time is 0 on both sides, by the conditioning.
- **The quantities an event row judges:**
  - V and α;
  - σ;
  - r, where a pore is open;
  - H and the counter;
  - every count;
  - ∫J_w and ∫Q;
  - the leaked counts by channel;
  - the heat by channel.

  Each gets §A2.1's row band plus |dy/dt|·(δt* + e_t), where dy/dt is the reference's derivative at
  its own event time.
- **The event's own booking** (q_open and q_settle at an opening, q_reseal at a reseal, the release
  at a rupture or a lysis) is booked by each side at its own event. It gets the heat band of §A2.2,
  plus the change of its value along the reference's trajectory over δt* + e_t.
- **Rows that are not event rows** keep §A2.1's band unchanged.

**A2-G3: H while the pore is open.** H is frozen at the opening's threshold E_k from the opening to
the episode's end (§5.3).
- The next threshold, E_k+1, is drawn only at the reseal, and H restarts from 0 then.
- While the pore is open, H's band scale is max(1, E_k).

## Amendment 4 (29 November 2026)

**Why.** This band issue was found before any run.
- §A1.1 compares one founder's H under §A1.2's band form, and §A2.2 gives H the scale max(1, E)
  with atol_y = rtol × scale.
- So in A1's swelling and in A2's swelling segments, H would be judged at an rtol band.
- But rtol does not control H. §A1.1 tests the clock at D309's accuracy "and no tighter one", and
  §A1.3 keeps H out of step selection.
- An honest engine's H can therefore sit at D309's bound, far outside an rtol band. That is the
  same class of failure as A-F1.

**How it reads.** As before: requirements only, no value that a reference computes, the strict side.
Nothing else changes.

**1. H in a swelling is judged at D309's declared accuracy, not at rtol.** At every row where H is
compared in a swelling, H agrees within

    |H − H_ref| ≤ 2 × 10⁻³·H_ref + 10⁻¹⁰·N_acc + e_H

- **Where:** A1's swelling, and A2's swelling-segment rows, including the event rows in a swelling
  segment.
- **Where the form comes from.** It is D309's per-step bound, |U^H| ≤ 10⁻¹⁰ + 2 × 10⁻³·|ΔH|,
  summed over the accepted steps since the segment's start, where H starts from 0. Since H only
  grows, the increments sum to H. It is the same numerator §A1.1's δt_H uses.
- **N_acc** is the number of accepted steps since the segment's start, which is t = 0 or the
  reseal. Where that count is not recorded, the run's total is used, an upper bound.
- **e_H** is the reference's own error in H.
- **This replaces H's rtol band.** §A2.1's after-end term |dH/dt|·δt*_end still adds to it after an
  episode, and so does amendment 3's term |dH/dt|·(δt* + e_t) at an event row.

**2. While a pore is open,** H stays frozen at E_k, as amendment 3 says. Only rows in a swelling
change.

**3. V, σ and every other quantity** keep their bands.

**4. A1's swelling.**
- The acceptance's spec fixes the compared founder, by its run and slot, before any run.
- Every observation time before that founder's own recorded opening is compared. Its V and σ keep
  §A2.2's bands, and its H takes rule 1's.

## Amendment 5 (29 November 2026)

**Why.** The sheet holds every moiety to a fixed 10⁻¹² (§9). §9 also reads the volume book "to
rounding" and gives no form for it.
- In an episode world over R1-episode's horizon, an honest engine's moiety book passes the fixed
  10⁻¹², and its volume book reaches it. So the engine would refuse its own honest A2 runs.
- **The drift is the integrator's rounding, not a leak.** The build's development runs show this:
  - it grows only inside episodes, where the steps are, and stays flat across every swelling;
  - no opening or reseal changes the volume total or any moiety total;
  - on an rtol ladder of one episode it falls with the step count, which a per-molecule leak would
    not do.

**How it reads.** As before: requirements only, no value that a reference computes, the strict side.
The energy ledger keeps OL6 §2.2's tolerance (§A2.2). §A5.1–§A5.3 hold the linear books; §A5.4–§A5.8
give A2's bands the engine's rounding, measure e_t and e_y within the conditioned segment, and
restate the plants and their power. Nothing else changes.

### A5.1 The rounding bound, in episode worlds only

**Scope.** This applies in a world that declares `cells.assembly_mechanics.pore_episode@1`. Every
other world keeps the fixed 10⁻¹² for both books, landing 1's permeating worlds included.

**The bound.** At every row, each linear book's relative residual holds to

    max(10⁻¹², ε·(4N + 2n_c)·S)

- **ε** = 2⁻⁵², binary64's epsilon.
- **N** is the run's accepted steps since t = 0: the record's `statistics.accepted`, the run's total.
  One N serves every row of the run, as the engine applies it.
- **S** is the book's components' largest total over its scale, formed below.
- **n_c** is the number of terms in the book's total.

**Why this form (a worst case, re-derived for six roundings).**
- Each accepted step adds the method's six terms onto every component of y, one at a time. So each
  component rounds six times per step, each time by at most half an ulp of a partial sum (§A5.6).
  Summed over the book's components, one step moves the residual by at most 3ε times the
  components' largest total in that step.
- S is formed at the rows. The constant 4 in place of 3 covers a step's total above S, between rows
  or within its additions, up to a third of S: the condition of §A5.6.
- Forming each total from the records, a sum of n_c terms after a unit conversion and a product
  each, rounds by at most (n_c + 1)·(ε/2)·S. For the two totals that is at most 2n_c·ε·S.
- So under that condition ε·(4N + 2n_c)·S bounds any rounding, and rounding alone cannot trip it.
  The fixed 10⁻¹² stays as its floor, so a short run is judged as before.
- The draft's 2ε·N·S counted one rounding per step. It is withdrawn, and the engine's own book
  takes this form.

**The moiety book.** For each moiety m, the total at a row is

    T_m(t) = Σ_i a_m,i·n_i(t) − Σ_i a_m,i·supplied_i(t) + out_m(t)

- **The terms:**
  - the first sum runs over the pool's places and every living vesicle's places;
  - a_m,i is the moiety count of place i's species, from the world's declaration;
  - supplied_i is a held place's net supply;
  - out_m is the moiety's net loss to the sinks. That is 0 in every acceptance world, since no sink
    acts there (G16). A world with a sink must record out_m per row before this bound can be formed
    from its records.
- **The residual** is |T_m(t) − T_m(0)| / max(1, |T_m(0)|).
- **S_m** is the maximum over the rows of
  [Σ_i |a_m,i·n_i(t)| + Σ_i |a_m,i·supplied_i(t)| + |out_m(t)|] / max(1, |T_m(0)|).
- **Record fields:**
  - `counts` (a single lineage), or `pool_counts` and `slot_counts` (a population), with `alive`;
  - `supplied`;
  - the world's species moieties.

**The volume book.** The identity at a row is

    Σ_living V(t) + V_released(t) + ∫Q dt − Σ V(0) = ∫J_w dt

- **The terms:**
  - ∫Q dt is summed over the slots, and is what left through the pores;
  - V_released is the volume of the vesicles released.
- **The residual** is |(Σ_living V(t) + V_released(t) + ∫Q(t)) − Σ V(0) − ∫J_w(t)| / Σ V(0).
- **S_V** is the maximum over the rows of [Σ_living V(t) + V_released(t) + ∫Q(t) + |∫J_w(t)|] /
  Σ V(0).
  - The engine keeps this book in a volume count and floors its scale at one unit of that count.
    No reference world comes near that floor, so the form in m³ is exact for them.
- **Record fields:**
  - `volume_m3` (each slot's, 0 when empty);
  - `volume_released_m3`;
  - `water_in_m3` (∫J_w);
  - `pore_out_m3` (∫Q, summed over the slots);
  - the volume book's `founder_volume_m3`, each founder's V(0).

**The acceptance forms each tolerance itself,** from these records, never from a tolerance field the
engine writes. The engine's own book must agree with it.

### A5.2 Power, and its plant

**What the bound can catch.** It refuses an accounting defect whose relative size exceeds the
bound. A smaller defect passes.
- The bound sits far above the drift an honest engine shows. That gap is the price of a bound that
  rounding alone can never trip.
- It is the engine's declared accuracy for these books, as D309's is for the clock.

**A plant must be refused** (D430). In an episode world, each in the engine only, each injected once
inside an episode:
- a moiety defect of twice the bound;
- a volume defect of twice the bound.

Each is sized from the honest run's own N and S. The plant run's own books must refuse it, at the
plant run's own bound.

### A5.3 A clock refusal in A2

A refusal by D309's clock bound in A2's honest set fails A2. It is reported as an engine gap under
§A1.3. §A1.2's fail list gains it, beside runs that stop `stalled`, `step_limit` or
`outside_domain` and runs refused for a tie.

### A5.4 A2's bands: why they change

- **The integrals the engine carries beside the state are not error-controlled.** Each heat by
  channel, each leaked count by channel, ∫Q and ∫J_w enter step selection at weight 0. Their sums,
  Q_c and W_c, and the state (counts, V, x, r) are controlled.
- **Their error is rounding, not truncation.** On an engine-only rtol ladder they move with the
  number of steps, not tenfold per decade of rtol, while the controlled r moves tenfold. Controlling
  them would add no steps and cure nothing, so no engine change follows.
- **The reference's own error was overstated.** Measured within the conditioned segment, rather than
  as drift over many cycles, the references' e_t and e_y fall far below their former values (§A5.5).
- **So every numerical band gains the engine's rounding** (§A5.6). The engine's own part,
  10·(rtol·|y_ref| + atol_y) and that rounding, then sets most of each band. 10·(rtol·|y_ref| +
  atol_y) stays.
- **A frozen channel had no time term.** At a reseal a pore channel's rate falls to 0. So §A2.1's
  after-end term gave its heat no time allowance on the swelling rows that follow, although the heat
  it holds depends on when the pore closed. §A5.7 takes the open side's rate.
- **An ordinary row inside an episode had no phase term.** Close to a reseal, r moves fast enough
  that the trajectory's own phase error, the small time shift that its controlled error amounts
  to, moves r far beyond the row band. λ covers only the clock's rounding lag. So an honest run
  could fail by chance wherever a row falls close to a reseal. §A5.7 gives these rows amendment 3's
  time term.

**Scope.** A2's bands, and A1's that share them: amendment 4's founder swelling and §A1.1's
per-vesicle opening band. The binomial bands of the draws count events, and take no rounding term.

### A5.5 e_t and e_y, the reference's own error

- **e_t** is the reference's own error in a compared event's time, for each event.
- **e_y** is its own error in a judged quantity, for each quantity and each channel separately (each
  heat channel, each leaked count by channel). At each of a record's own compared rows, the
  engine's row times, it is the larger of the reference's measurement at that row and its tabled
  figure for that quantity and channel. The tabled figure, and this rule, are fixed before any run,
  so a per-row difference that crosses zero never understates e_y. Where a reference cannot measure
  it at a row, the tabled figure alone serves. Amendment 4's e_H is H's e_y.
- **Where they are measured:** within the conditioned segment (§A2.1), from the segment's start at
  the engine's recorded state; in A1, from t = 0. Never as drift over many cycles, which is not an
  error the conditioned comparison carries.
- **How:** the larger of the change when the reference's rung is tightened a decade and, where the
  reference has two methods, their difference. Each is rounded up to one significant figure.
- **They replace** every earlier e_t, e_y and e_H of §A1.1, §A1.2, §A2.1 and amendments 3 and 4.

### A5.6 The engine's rounding, derived

**The mechanism** (the build's reading of the engine's code):
- **Every component of the state y, the integrals included,** is updated once per accepted step by
  the method's combination: six additions onto the running value, one at a time, all six weights
  nonzero. A crossing's re-step recomputes its step from the start, so it too rounds six times, and
  the discarded step leaves none.
- **Each addition rounds by at most half an ulp of the partial sum,** that is by at most ε/2 times
  its magnitude. So each component rounds by at most 3ε times its largest partial sum per step. The
  stage terms' own rounding is at the scale of the step's terms, not of the running value, and is
  counted with them.
- **Host edits** at openings, reseals and releases copy y exactly, except the radius and a released
  slot's x. Units are converted only when rows are written.
  - One step rewrites a component: a step from an E2 zero (FR-47), in a world that declares E2
    places, books Q_c by the closure identity. It touches no judged channel, and the ledger's
    tolerance covers it.
- **The clock H** is carried outside y. Each step's increment is formed from its six terms, then
  added once.
- **Time** is accumulated as t ← t + h, one rounding per ordinary step. A stop sets t exactly to the
  stop, and a crossing adds θ·h.

**The condition** (for (a) and for §A5.1's books). Each takes a magnitude M formed at the rows. It
is a worst case when, at every step it covers, the step's partial sums stay within 4M/3 in
magnitude.
- A partial sum exceeds M only by the step's own terms, or by a running value's rise above its row
  values between two rows.
- The integrals' rates have one sign: each heat channel's by the second law, and ∫Q's and each
  convective leak's since Q ≥ 0. So their running values lie between their row values, and for them
  the condition asks only that each step's terms stay below a third of the cumulative value.

**(a) An accumulated component c** (a count, V, r, ∫J_w, ∫Q, a leaked count by channel, a heat by
channel), judged at a row as its value or as its change since the segment's start:

    ρ_c = ε·(4n + 2)·M_c

- **n** is the accepted steps over which the judged value accumulated: from the segment's start (the
  opening in A2, t = 0 in A1) to the row. For a pore's integral that the end freezes (a heat or a
  leak channel, or ∫Q), the range ends at the episode's end.
  - If the record carries the run's accepted-step count at each row, n is the difference between
    the range's ends.
  - Otherwise n is the run's total N, `statistics.accepted`, an upper bound.
- **M_c** is c's largest magnitude at the rows of that range, its ends included.
  - An integral's running value is cumulative since t = 0, not the episode's own amount. So M_c is
    its cumulative magnitude, and a late episode's is the larger.
- **The constant:**
  - 3 from the six half-ulp roundings per step at M_c;
  - 1 for the condition's third;
  - 2 for the record's unit conversion of the range's two ends, ε/2 each, and their difference, at
    most ε.
- **A worst case** under the condition.

**(b) A quantity formed from the state,** g(y): σ, α, Re, r/R, or an event's booking.

    ρ_g = Σ_c |∂g/∂y_c|·ρ_c + 64ε·Σ_j |g_j|

- The partial derivatives are the reference's, at its own row or event.
- **The g_j** are the terms g is formed from. The second part is g's own evaluation, the allowance
  F6 makes for a closed form: up to 128 operations, each rounding by at most half an ulp of a term.
- **A worst case to first order in ε.**

**(c) H in a swelling:**

    ρ_H = ε·n·H_ref

- n is the accepted steps since H's own start, t = 0 or the reseal, as amendment 4's N_acc. The same
  fallback holds.
- **The constant.** Adding each step's increment rounds H once, by at most (ε/2)·H_ref, since H only
  grows: a hazard rate is ≥ 0, so H at every step up to a row is at most H there. Forming the
  increment from its six terms rounds at the increment's own scale. That is at most as much again
  while each step's terms stay below a fifth of H_ref.
- **A worst case** under that condition. It is far below D309's terms, and is stated so that every
  band carries its rounding.

**(d) Time:**

    λ = (ε/2)·(n + n_x + 1)·|t|

- **n** is the accepted steps from the comparison's origin, as in (a), to the row or event.
- **n_x** is the located crossings in that range: from a per-row count if the record carries one,
  otherwise the run's total, `statistics.crossings`.
- **|t|** is the absolute time at the row or event. t only grows, so |t| bounds every step's.
- **The state's lag** (this sheet's reading of the step loop, where a landing step is taken as
  h = stop − t and t is then set to the stop). The state at a label t sits at the exact sum of its
  steps' h. The difference is its lag, and each accepted step moves it by at most half an ulp of
  |t|:
  - an ordinary step rounds t ← t + h once;
  - a step that lands on a stop is taken as h = stop − t, and t is then set to the stop. The label
    is exact, but the state arrives with the lag it had, and forming h can add half an ulp of the
    stop;
  - a crossing step adds θ·h, a product and a sum, so it counts twice (n_x);
  - the time since the opening, t − t_k, is one more subtraction: the 1.
- **So the lag accumulates over every step since the comparison's origin, not only since the last
  stop.** A stop makes the label exact, not the state's time.
- **The origin** is the segment's start because none of this sheet's laws reads the absolute time,
  and R1 declares no schedule (§11.3). A world with a schedule takes n from t = 0.
- **A worst case.**

**Where λ enters.** A label is compared with a time on the reference's own clock in two places:
- an event's time since its opening or its segment's start, and an opening's time;
- a row at a label, where the engine's state sits within λ of the label, on either side. So its
  band takes |ẏ_ref|·λ, or, inside an episode, §A5.7's larger time term, which contains λ.

An event row and an event's booking are compared at the events themselves, the engine's at its own
and the reference's at its own. So λ does not enter them.

### A5.7 A2's bands, restated

Each band is the existing part, the reference's part and the engine's rounding. Whatever this list
does not change stands as amendments 2 to 4 have it.

- **A row that is not an event row,** within an episode or after it:

      |y − y_ref| ≤ 10·(rtol·|y_ref| + atol_y) + e_y + ρ_y + |ẏ_ref|·λ

  - ρ_y is ρ_c, or ρ_g for a quantity formed from the state, and atol_y is §A2.2's.
- **An ordinary row inside an episode,** from its opening to its end, takes |ẏ_ref|·(δt_eng + e_t)
  in place of |ẏ_ref|·λ (§A5.4). This is amendment 3's event-row term, now on ordinary rows:

      δt_eng = 10·rtol·max(1 s, |τ|) + λ

  - **δt_eng** is the engine's own time allowance for the row. |τ| is the time since the
    episode's opening, as for its events (§A2.2).
  - **e_t** is the larger e_t of the episode's two events that bracket the row: the opening, whose
    e_t is 0 by the conditioning, the refined peak, or the end. A row past the reference's end
    takes the end's.
  - **ẏ_ref** is the reference's rate at the row. Where one of the reference's events lies within
    δt_eng + e_t of the row, it is the largest of that rate and the reference's two one-sided
    rates at the event, as the one-sided rule takes them.
  - **A row that falls between the two sides' times of an episode's end** does not compare r, since
    one side's pore is closed there. Every other quantity is compared, under this rule.
- **After an episode's end,** §A2.1's term |ẏ|·δt*_end is added. Here |ẏ| is the largest of the
  reference's rate at the row and its two one-sided rates at its end. So a pore's integral that the
  reseal freezes (a heat or a leak channel, or ∫Q) keeps the rate it had while the pore was open.
- **An event row** (amendment 3) takes the same band, with |ẏ_ref|·(δt* + e_t) in place of
  |ẏ_ref|·λ. Here |ẏ_ref| is the larger of the reference's one-sided rates at its event.
- **An event that a guard locates** (an opening, a reseal, a rupture, a σ_max lysis, a domain stop)
  pins the guarded quantity g on both sides: H − E, r, r/R, σ, or the domain's quantity.
  - At that event's row, g takes no ρ, and its ρ enters no booking there.
  - Its rounding moves the located crossing instead. So that event's time band gains ρ_g/|ġ_ref|,
    with ġ_ref the reference's rate of g at its event: δt* for a state event, and the opening's
    band below.
- **An event's time,** since its episode's opening or its segment's start:

      |τ − τ_ref| ≤ δt* + λ,   δt* = 10·(rtol·max(1 s, |τ|) + e_t)

  - |τ| is as in §A2.2.
- **An opening's time** (§A1.1 in A1, and the next opening in A2 by §A2.1): δt_H + e_t + λ +
  ρ_H/k_ref, the last being the guard's term above, with Ḣ = k.
- **An event's booking** (q_open, q_settle, q_reseal, a release): amendment 3's band, plus ρ_g.
- **H in a swelling** (amendment 4): 2 × 10⁻³·H_ref + 10⁻¹⁰·N_acc + e_H + ρ_H, plus |Ḣ_ref|·λ at a
  row. At an event row, amendment 3's term replaces |Ḣ_ref|·λ.
- **The leaked counts by channel** are judged at every in-episode row, as their change since the
  opening, with the row band and §A2.2's scale. They are also judged at the episode's end.
- **Unchanged:**
  - the energy ledger's tolerance (§A2.2), which judges the controlled sums Q_c and W_c;
  - q_settle's closed form (F6), which is evaluated at recorded values and accumulates nothing;
  - each channel's margin;
  - the binomial bands.

### A5.8 The plants and their power, restated

**Q1 is replaced:**
- **Q1: C × 2,** twice the aqueous friction's constant, applied to §6's law as a whole: the radius
  equation and its dissipation. The plant run's books are then those of a law with that friction.
- **Its named catch:** the in-episode bands of r and of the friction heat.
- It replaces C = 0.

**No refusal by the engine's own books** (the ledger, a moiety or the volume book), no stop and no
refusal for a tie is ever a plant's catch. A plant run that the engine refuses or stops shows
nothing. The plant is then replaced by another of the same kind, and the replacement is recorded.

**Q4's catch is named:**
- **Q4: the reseal located at its step's end.** Its booking is then taken at the step's end, with r
  past r_min.
- **Its named catch:** q_reseal's band (§A5.7).
- **The reseal's event-time band** is a second named catch only if the power check shows the plant
  outside it. λ is a worst case, and may hold the plant inside it.

**The other plants' catches,** under §A5.7's bands:
- **Q2** (the leak-out off): ∫Q, the convective leaks and the convection heat, at in-episode rows;
- **Q3** (the pore's diffusion off): the diffusive leaks and the diffusion heat, at in-episode rows;
- **Q5:** the u_1 < u_0 band, unchanged;
- **Q6:** the in-episode bands and the state events' times.

**The power, restated** (D430). Each plant's named catch is shown to fire under §A5.7's bands,
before the honest comparison is evaluated. It is shown from the reference alone, with no engine run,
before this amendment is tagged:
- **A change of law (Q1–Q3, Q6).** The reference runs with the plant applied, from the same
  conditioned starts, and is compared with the honest reference at the honest run's row times.
  - Each band is formed from the honest run's records (its n, n_x, M and row times) and from the
    reference's e_t and e_y.
- **Q5, by construction.** With u_1 = u_0 in every run, the count of runs with u_1 < u_0 is 0, below
  the band's lower end.
- **Q4, as a threshold.** At each reseal, the reference gives the smallest move past its crossing,
  along its own trajectory, that takes q_reseal out of its band. When the plant runs, its own
  records must show a step-end reseal beyond that threshold, at one reseal at least.
- **To fire,** the plant leaves its named band at one judged row or event at least. A plant that
  cannot is replaced before the honest comparison by a stronger one of the same kind, and the
  replacement is recorded.
