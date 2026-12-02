# Reversible transport into an initially empty ion pool (FR-59): design note

**Status: a design, written 25 November 2026 at main 0767867f on branch `fr59-design`. Nothing is built.**
- **Answered on 28 November 2026** (D430), and recorded on 29 November at main 407e9ed3, on branch `fr59-build`
  (§15). Where §15 differs from §1 to §14, it holds.
- **Landing 1 built on 29 November 2026,** on branch `fr59-build` (§16). Where §16 differs from §1 to §15, it holds.

Integration would grant no acceptance (D143). **S** marks this note's own reading, derivation or desk figure. Paths,
lines and IDs in §1 to §14 are those of 0767867f, before the rename (D345, D346).

**The request:** FR-59 in [FEATURE_REQUESTS.md](FEATURE_REQUESTS.md), normal priority (the user, D365).

**Engine models it would run:** `resolved_pump_tissue@3`, with `constant_field@1` and the Na/K cycle, under
ARS(2,2,2) (`imex_ars222_face_electromigration@1`) and IMEX Euler. The composite `resolved_pump_composite@1` runs it
only with no operator in version 1 (§6).

**Words.** A *row* is one species at one node. *Empty* is an amount of exactly 0 at a positive volume (§2).

**The probes** (§14) ran on the host, on CPU 4 under the timed lock, with no compile and no source change:
`/mnt/workspaces/Cells/fr59-design-20261125/probes/`. Their inputs are invented. None is a registered run.

## 0. Summary

| | |
| --- | --- |
| **What fails today** | Not the flux. The constant-field flux is linear in the row's amount, and the Na/K cycle's rate has a finite limit at an empty row. What fails is every logarithm of the row: the affinity, the heat rates, the energy ledger's anchored term, the reservoir-work terms and the face weights (§1.2) |
| **Why a trace does not answer it** | A start at a trace is refused at row 1 by the energy check: at 10⁻¹⁵ mM the residual is 374 times its bound (ARS, 1 ms), and still 2.1 times at 10⁻⁶ mM. The heat is booked from a rate that diverges as ln(1/t) |
| **The rate at zero** | The law read by its two one-way rates, each finite at the empty row: the one-sided limit, with no trace and no floor (§3.1, §4.1). The parity law stays as it is; a new law ID has the closed domain |
| **The heat** | Each mover books its exact share of the step's free-energy change, from divided-difference potentials and the step's mean patch voltage: `exact_free_energy_heat@1` for charged rows, seam D's branch X, at every step. On the engine's own rows, with and without a held bath, it closes the ledger within 3.3 eps of the flows (§4.2) |
| **E2's rule does not carry over** | FR-47 closes the first step's heat by remainder and then integrates. At a fixed step that is first order in h, and rows 2 to 6 stand at 0.5 to 1.5 times the energy bound, so a coarse step is refused (§4.2) |
| **Order to expect** | Amounts, voltage, work and total heat at the scheme's order, at a fixed time. Each mover's own heat at h² ln(1/h). The first step's heat per ion grows as ln(1/h), which is physics, not error (§3.2) |
| **General** | A row-level declaration, a static rule that admits a law at an empty row, and a heat booking picked per mover class. The mechanism names no species (D136, D142, D144) |
| **Two landings** | First the exact charged booking, which already lets a trace start run. Then the true zero. Either can be the end (Q2) |
| **Held zero bath** | Stays refused. §7 states the physics it would need |
| **Evidence** | With the exact booking the energy ledger closes by construction, so only an independent reference tests work and heat: a small registered comparison (§9, Q4) |
| **Price** | 4.8 to 6.1 agent-days, with the registered comparison (§12) |

## 1. What FR-59 asks, and what today's engine refuses

### 1.1 The request

- **The start:** inside potassium, sodium and fuel positive; the outside pool finite, with no potassium.
- **The comparison:** the initial signed current, against the analytic one-sided limit from the positive domain.
- **Over an interval, under step refinement:** a positive potassium gain, 3 Na : 2 K, the capacitor charge, and the
  integrated work and heat. The free energy uses n ln n → 0.
- **Documentation:** the physics needed to hold a reservoir at zero activity.

### 1.2 Every refusal, and why it exists

| Where | What it does at an empty row | Why it is there |
| --- | --- | --- |
| `surface_tissue_spec.py:193`; `surface_tissue.py:489` | The parse: "amount must be finite and positive" (probed), then the concentration check | μ = RT ln c needs c > 0 (D150 §1.3) |
| `surface_tissue.py:414` | `domain_valid` needs amount > 0, at each RK4 trial, IMEX end state and saved row | The same. "No repair" |
| `surface_transport.py:315–316, 350, 370–373` | Needs c > 0; forms μ = RT ln(c_in/c_out), the heat J μ, and refuses non-finite heat | μ is infinite there |
| `nak_atp_mass_action_positive.py:83–84, 115, 148` | The saturation's log, K_o > 0, and \|a\| ≤ 80. At zero the rate is NaN (probed) | A positive-domain law by design. `KINETIC_PUMP_INTEGRATION.md:36` and `BETSE_PUMP_CONTACT.md:57` left zero-substrate kinetics to a separate law, and refused BETSE's zero guard as biology |
| `surface_pump_v3.py:673, 1475, 1558–1565, 1656` | The channels' and the pump's heat rates, the chemical-energy rate and the reservoir power, all required finite. So even an observation of row 0 is refused (4922) | Rates are read at the row's own state |
| `surface_pump_v3.py:2787`, `surface_imex.py:132`, `extracellular_field.py:54` | The predicted amount must be > 0; a face's log-mean at an empty end is 0 × ∞ | The face weight is a log-mean |
| `surface_pump_v3.py:2983`; `surface_tissue.py:594`; `surface_pump.py:646`; `surface_pump_checks.py:94` | Reservoir work, μ × supply, at every outside node: −∞ × 0 at a finite empty one | It sums over all nodes and relies on finite logs |
| `surface_tissue.py:577`, `surface_pump_checks.py:77` | The ledger's chemical term, anchored at the start: δ(ln(a/V) − 1) + (a + δ) ln(1 + δ/a), NaN at a = 0 (probed) | A change is never a difference of bulk energies |
| `surface_field.py:802–809`; `pump_composite_adapter.py:866, 901, 913`; `energy_check.py:264–265` | The same logs in the field's energy rates, the adapter and X2's magnitude, which already drops non-finite terms | The same forms |

A design that mends only the pump still stops at row 0.

**A trace start** (probe B: K_o = ε, one step; residual over its bound at row 1):

| ε, mM | 10⁻³ | 10⁻⁶ | 10⁻⁹ | 10⁻¹² | 10⁻¹⁵ |
| --- | --- | --- | --- | --- | --- |
| ARS(2,2,2), 1 ms | 10⁻⁵ | 2.1 | 94 | 262 | 374 |
| ARS(2,2,2), 0.25 ms | 10⁻⁶ | 0.19 | 50 | 151 | 278 |
| Euler, 1 ms | 0.003 | 1.2 | 10.5 | 17.8 | 22.8 |

The steps themselves are valid; only the energy ledger refuses. ARS's explicit weight on the start stage is δ =
−0.71, so the heat it books falls as ε falls, and turns negative (probe C). This is FR-10's onset limit and
`CHARGED_TRACE_SPECIES_DESIGN` §11's finding, on a charged row.

### 1.3 What exists already

- **Water reads zeros:** `numerics/osmotic_water.py:104, 116` admits amounts ≥ 0 and takes n ln n → 0.
- **The neutral exact booking takes a zero end:** `passive_permeation.divided_potential_RT` (line 62) gives RT
  (ln(n₁/V) − 1) for n₀ = 0, and D280 uses it for neutral face rows. It refuses charged rows.
- **`surface_pump_v3.one_way_fluxes`** (2540, FR-42) gives the constant-field routes' two directions, linear in c
  and defined at 0.
- **Branch X,** the exact booking of charged rows and cycles, is sketched in `CORE_SEAMS_DESIGN` §6.3 and unbuilt.
  D217 left it for approval. D231 set a trigger for it under FR-8; this note found no record of it firing.
- **E2** (FR-47): true zeros for first-order places, by the difference form J = a⁺ − a⁻.
- **D150 §1.3** (`SECRETED_SPECIES_TRANSPORT_DESIGN.md:227`) rejected "a positivity-free @3 version" as heavy, with
  μ and the free energy undefined at zero. The free energy is defined there (0); only μ is not. This note changes
  declared rows only, and D150's rule then reads "positive, unless the definition declares the row initially empty"
  (L5).

## 2. What "empty" means

- **An exact zero of one ion's continuum amount in a finite compartment of positive volume.** Its concentration is
  0, its free energy is 0 (the limit of RT n (ln(n/V) − 1)), and its chemical potential is −∞ and is never used.
- **The node is otherwise an ordinary electrolyte,** electroneutral up to its plate charge. Its other ions, its
  fixed charge and its capacitor carry the voltage as they do now. A zero adds no charge and no rounding to the
  charge anchor. Each reverse cycle gives the pool 2 K and takes 3 Na, one charge net, which its plate charge takes
  exactly (the amounts set it). Version 1 needs at least one positive cation row and one positive anion row at the
  node (S), since with no ions the model's dilute electrolyte and its electroneutral interior do not apply.
- **Not FR-57's record.** A record at zero volume has no concentration, so its first portion takes the arriving
  liquid's composition and loses exactly 0 (F is homogeneous of degree 1). Here the first ions spread into a volume
  V > 0, and their free energy falls to RT n (ln(n/V) − 1): a real dilution loss, booked as the mover's heat (§5.2).
- **Not FR-1's trace.** A compartment "empty" of cargo there holds a trace of it beside a full ion complement
  (`CLOSED_COMPARTMENT_DESIGN.md:189`). An empty ion row has no trace.
- **A start, never reached by draining.** A pool drained from a positive anchor stalls near eps times that anchor,
  and an event that empties one gives NaN in some ledgers (`SITE_OCCUPANCY_DESIGN` §4.3). Both stay as they are. A
  row that starts at 0 keeps its whole amount in the increment, at full relative precision.
- **A continuum.** 10² molecules are 1.7 × 10⁻⁷ fmol. Below that, nothing is claimed about one realisation (§10).

## 3. The limit at zero (S)

### 3.1 Which laws have one

The Na/K cycle's rate (`KINETIC_PUMP_PROCESS.md`), with Λ = (ADP·Pi / (1000 mM·ATP)) e^((ΔG₀ − FV)/RT), multiplied
out:

    J = k a · ATP/(K_ATP + ATP) · (Na_i³ K_o² − Λ Na_o³ K_i²) / ((K_Na³ + Na_i³)(K_K² + K_o²))  =  J⁺ − J⁻

- **At K_o = 0:** J₀ = −k a · ATP/(K_ATP + ATP) · Λ Na_o³ K_i² / ((K_Na³ + Na_i³) K_K²), and the current is I₀ = F
  J₀ (one charge out per forward cycle). It is negative: the pump runs in reverse whatever the fuel's drive.
- **The positive law tends to it.** In probe A's state, J differs from J₀ by 1.2 × 10⁻⁹ at 10⁻⁶ mM and by rounding
  (10⁻¹⁴) from 10⁻⁹ mM down. The law's own cap \|a\| ≤ 80 refuses K_o below 1.3 × 10⁻¹⁹ mM. At 0 it returns NaN.
- **The closed form is exact there:** the rational form at 0 is within 1 ulp of a 60-digit evaluation.

**The static rule.** A mover may touch an empty row only if its law gives both one-way rates, each with a finite
one-sided value and slope in that row's amount at 0, the other rows positive.
- **A factored cycle** has J⁺ ∝ Π c_r^H_r and J⁻ ∝ Π c_r^(H_r + ν_r), with H_r the sum of the Hill numbers on row r
  and ν_r its count per cycle (negative where a forward cycle takes it). It needs H_r + ν_r ≥ 0 at every row.
  - At a row the forward cycle produces (ν_r > 0), that always holds, and J⁻ is 0 there.
  - At a row it consumes, H_r = |ν_r| gives a finite reverse rate at 0 (Na/K: Na_i 3 and 3, K_o 2 and 2, ATP 1 and
    1), and H_r > |ν_r| gives 0. H_r < |ν_r| makes J⁻ diverge as c^(H_r − |ν_r|): refused at that row, by name.
- **A diagram cycle's** two rates are polynomials over a positive sum, so they have the limit. **A law that gives a
  net rate only** (a net-flow cycle, a linear driving force) has no one-way rates and is refused by name, as FR-50
  and FR-42 refuse it.

**What a law declares, and where the rule is read.** The new Na/K law carries its `CycleForm` (`CycleLaw.cycle`, data
the template already has), so its Hill numbers and counts are read, not derived by hand, and the cycle kind would run
the same form (Q3 b). A route law is listed in the host's table beside `OWN_HEAT_BOOKINGS` (`inner_laws.py:84`), by law
ID and the rows it admits. @3's `check_definition` reads both through `moved_nodes`. A host test takes each admitted
row's one-sided limit in decimal. No field joins the law template in version 1, so the declarations manifest keeps its
format.

| Law | Its rate as c → 0 | At an empty row |
| --- | --- | --- |
| `constant_field@1`: patches and every channel population | J = A P m (c_i B(−x) − c_o B(x)): linear | Admitted |
| The Na/K cycle | Rational in each row, as above | Admitted, by the new law (§4.1) |
| `ca_atp_mass_action_positive@1` and the cycle kind's factored and diagram laws | By the static rule | Later (Q3) |
| Mass-action reactions (`local_species_reactions@1`) | Polynomial: both one-way rates | Never met: neutral species only, and an operator |
| The cycle kind's monomial form | S is a product of real powers: the same test on the row's total exponents | Later (Q3) |
| `logmean_electrodiffusion@1`, an ion | (c_a − c_b) plus L(c_a, c_b)·zFΔφ/RT: continuous, but the slope of L diverges at 0 wherever Δφ ≠ 0, so the order drops | Refused |
| `inward_rectifier_linear_driving_force@1` | A net rate only. I ∝ c_o^(1/2 + RT/(F s)) ln c_o → 0, and for s above about 53 mV (37 °C) its slope diverges | Refused |
| `k_anion_symport_mass_action@1` | Polynomial, but its heat is a trapezoid of powers, singular at 0 | Refused |
| A block on the reversal reference (FR-51), and FR-64's reversal shift | E of the row's ion goes to ±∞ | Refused |

### 3.2 The driving force and the first step

- **Well posed.** For every admitted mover the flux is analytic in the empty amount on [0, ∞), so the trajectory is
  unique and smooth from t = 0. At 0 the outflow terms vanish, so the net flux points into the row. The amounts, the
  voltage, the cycles and the held-fuel work keep the scheme's order.
- **The heat rate is not.** With J at J₀ and n ≈ 2|J₀|t, it grows as 2 RT |J₀| ln(1/t). The integral converges: a
  first step of length h books about |J₀| h (A₀ + 2 RT (ln(c_K,i V/(2|J₀|h)) + 1)), with A₀ the rest of the
  affinity. It tends to 0 as h ln(1/h), while **the heat per ion grows as RT ln(1/h)**. So a refinement is compared
  at a fixed time, never per step.
- **A quadrature of the rate** cannot use t = 0, and from the second step on it errs by about 2RT |J₀| h κ/k² at
  step k. The sum over k converges, so the total heat is first order in h however accurate the scheme.
- **A state function is immune.** F is continuous at 0, so the step's exact free-energy change carries only the
  trajectory's error. The row-1 heat is then right to a relative O(h^p).

## 4. Options and the recommendation

### 4.1 The rate at an empty row

| Option | For | Against |
| --- | --- | --- |
| **A. A new law with the closed domain, read by its one-way rates (recommended)** | The one-sided limit, by construction; the parity law is never edited; one form at every state; its J⁺ and J⁻ serve FR-50's records and FR-42 later | A second law for the same cycle. It is checked equal to the parity law on the positive domain |
| B. The limit patched in where the row is exactly 0 | No new ID | Two forms that meet at one point, and @3 silently running a law outside its declared domain |
| C. An optional boundary kernel on the parity law's own record | One law | It edits a parity law (provenance `parity`, by the template's default) |
| D. A trace | No law change | §4.3 |

- **The law** (S, the name): `nak_atp_mass_action_nonnegative@1`, on @3's pump, with the same parameters,
  stoichiometry and held fuel. It gives J⁺ and J⁻. Its domain is each of the four ion rows ≥ 0 (the rule holds at all
  four) and the pools, constants, temperature and voltage as today's; \|a\| ≤ 80 goes, since no affinity enters the
  rate.
- **Its identity with the parity law** is a row on random positive states: |J_parity − (J⁺ − J⁻)| against a bound
  derived from the parity law's log sum. In probe A the largest was 169 eps (J⁺ + J⁻), the parity law's own log
  rounding. Near stall the difference loses the parity law's expm1 precision: an error of a few eps of J⁺, which
  cannot change an accepted share's sign beyond its floor (§5.2).

### 4.2 The heat

| Option | Total heat at a fixed time | Energy check | What it costs |
| --- | --- | --- | --- |
| **A. The exact booking at every step (recommended)** | The scheme's order | Closes at rounding | Branch X (Q1) |
| B. E2's rule: the first step by closure, then the tableau | First order | Rows 2 to 6 at 1.1 to 1.5 of the bound at h = 1 s, and 0.5 to 0.8 at 0.125 s | Cheapest. The first step's heat is a remainder, which checks nothing |
| C. B with the trapezoid after | First order | 1.4 to 1.7, and 0.4 to 0.6 | The same |
| D. The tableau from a trace | None (§1.2) | Refuses row 1 | Nothing |

Desk (probe C, pump only, 8 s, ARS(2,2,2), error over the total heat; S):

| Booking | 16 steps | 32 | 64 | 128 | Ratio |
| --- | --- | --- | --- | --- | --- |
| A | 4.4 × 10⁻⁴ | 1.0 × 10⁻⁴ | 2.5 × 10⁻⁵ | 6.3 × 10⁻⁶ | 4.1 to 4.5 |
| B | 7.4 × 10⁻³ | 3.5 × 10⁻³ | 1.6 × 10⁻³ | 7.9 × 10⁻⁴ | 2.1 |

- **Why exact at every step, not only at the first.** E2 runs an adaptive integrator with the heat under error
  control, so it resolves the logarithm's tail. @3's fixed step does not, and the tail is what makes B first order.
- **On the engine's own rows** (probe D: trace starts from 10⁻⁶ to 10⁻¹⁵ mM, pump alone and with leaks, 1 ms and
  0.125 s), the shares of §5.2 recomputed from the saved states close @3's energy ledger within 3.3 eps of the
  flows. Today's booked heat there is up to 42% short. Every share was positive. A cell that also faces a held bath,
  through a Cl route and K and Na leak populations, closes within 2.4 eps (probe F; one bath, at 0 V).
- **What it does not test.** The ledger becomes an identity for those rows (D280 said so for faces), so it no longer
  tests work or heat. §9's references do.

### 4.3 A true zero, or a trace with the exact booking

With §4.2's booking, a trace start runs. Desk (probe D, against the zero start, ARS, 64 steps): at 10⁻⁹ mM the K
gain differs by 1.3 × 10⁻⁸ and the heat by 1.2 × 10⁻⁶, and they fall as ε and as ε ln(1/ε). At 10⁻¹⁵ mM that
extrapolates to 10⁻¹⁴ and 2 × 10⁻¹² (S). So:

| | **Z. A true zero (recommended, after the booking)** | T. The booking alone, with a declared trace |
| --- | --- | --- |
| What a world says | "No potassium" | "10⁻¹⁵ mM of potassium", below one molecule in 1 pL by six orders |
| The limit | The law's own, at 0 | The parity law at ε, within rounding of it from 10⁻⁹ mM down |
| What each world needs | Nothing more | A trace to choose, and a ladder to show it does not matter |
| Row 0 | Amounts, flux and current defined; the affinity is not (§5.3) | An affinity of ln ε, which reads as physics |
| Price | +1.65 to 2.2 agent-days (§12) | 0 |

T is the first landing, so the user can stop there (Q2).

## 5. The design

### 5.1 Declaration, domain and step

- **`initially_empty`,** an optional model key: {node: [species, ...]}, sorted and refused when empty. A listed
  row's declared amount must be exactly 0, and a zero anywhere else is refused as today. A definition without the
  key keeps its fingerprint, structure and programs (D148): `InnerStructure` holds the rows as a static field, `()`
  by default, so they are part of a batch's signature.
- **The domain** is n ≥ 0 at a listed row, n > 0 elsewhere. A negative trial refuses the step, never clipped. Under
  dt·L ≤ 1, with L the row's material slope, a row with non-negative inflow stays ≥ 0 at both explicit stages and at
  the end of ARS(2,2,2) (S: n(1 − z + z²/2) + ha(1 − z/2) for linear decay z = hL ≤ 1). The step rule gains that
  slope at listed rows, where FR-51's `block_material_rates` adds its own.
- **No step is special.** The first step is the ordinary step: its start stage has finite rates, so there is no
  starter, no smaller step and no floor. A row that receives nothing stays exactly 0.
- **Logs at a listed row** are taken at a placeholder while the row is 0 and their results are unused: rates come
  from the one-way forms, and heats from §5.2.
- **Mass and charge are exact as today.** Every move is one flux at both its ends, the increments carry it, and the
  plate charge follows from the amounts. The zero row adds no term.

### 5.2 The exact heat of a charged row

Over one step, for a row r: μ̄_r = RT [F(n₁) − F(n₀)]/(n₁ − n₀), F(n) = n(ln(n/V) − 1), in `divided_potential_RT`'s
stable form, with F(0) = 0. For a patch m, V̄_m is the mean of its voltages at the step's two ends, in the ledger's
own form (V₀ + δV). The capacitor energy is quadratic in the charges, so Σ V̄ × (charge moved) is its exact change
(S, with the CORE_SEAMS §6.3 sketch).

    route, species s:  Q = 10⁻³ ΔT_s (μ̄_s,in − μ̄_s,out + z_s F V̄)            ΔT outward over the step
    cycle:             Q = −10⁻³ Δξ (drive + Σ_r ν_r μ̄_r − F V̄ · charge out per cycle)

- **One share per mover.** The shares at a row sum to its exact change, so the ledger closes to rounding. A cycle
  books the same affinity at its own count, so fuel work is cycles × drive, as now.
- **Held baths.** A patch to a held bath is booked with the bath's own potential, RT ln c_b + z F φ_b. Probe F is the
  evidence, at φ_b = 0; a nonzero φ_b is this note's derivation (S) and has its row in landing 1, which depends on it,
  since most pump worlds on main face held baths. A scheduled bath (FR-10) is refused.
  - **Corrected 29 November 2026,** at the build's plan, with the lead's adoption.
    - **The fault.** Paired with the patch's mean voltage V̄, the added z F φ_b counts φ_b twice. At a bath patch, V̄
      is already φ_cell − φ_b.
    - **The form.** The booking is the general one: each end's divided potential and the patch's mean voltage, with
      no case of its own for a bath. At a held node, whose amount the supply holds, that potential is exactly
      RT ln c_b.
    - **The evidence.** On the engine's own rows at φ_b = 0, +20 and −30 mV, the general form closes @3's ledger within
      2.4 eps of the flows. With z F φ_b added, it misses by 9.2 to 9.8% of the flows. The probes are 1 and 3 in
      `/mnt/workspaces/Cells/fr59-build-20261129/plan/`.
    - **What follows.** The added z F φ_b is a plant for landing 1's independent acceptance. A held bath at +20 mV
      joins the registered comparison as arm 3, its outside reference.
- **The picks** are `heat_bookings: {"membranes": …, "channels": …, "pumps": …}` (and `calcium_pumps`), each
  `exact_free_energy_heat@1`: no new booking ID. A row that a tableau mover also moves is refused, as D280 rules for
  faces. A listed row's movers must all be under it.
- **The sign.** A share below −16 eps of its terms refuses the step, with no clamp (INNER_MODEL_V4 §7.5), **except**
  that of a mover that reverses within the step: one whose rates at the start, the stage and the end do not share
  one sign. A reversing mover's share below its floor books the trapezoid of its two end powers instead, which is
  never negative.
  - **The difference is recorded,** never hidden: a cumulative level [patch], present only where the booking is
    picked, holds each step's trapezoid less its share. The raw-sum check is on the shares, before this, so it holds
    at every step. Where every mover in the world books exactly, the energy ledger then equals the recorded excess to
    rounding (S), and the check's own truncation bound (2 × 10⁻⁸ pJ + 2 × 10⁻³ of the flows) holds it.
  - **Why.** At a reversal the applied cycles and the mean affinity can disagree in sign. In probe E's world, when
    the pump's stall fell inside a step, 1.5% of the step's phases gave it a share of down to −8 × 10⁻¹⁰ pJ at h =
    0.2 s, against 2 × 10⁻² pJ an ordinary step, and none at 0.05 s and below. With a pump 100 times larger 3.5% did
    at 0.05 s and 3% at 0.025 s: the case persists as the step is refined. Refusing would stop a run by the phase of
    its step. D152 met it at its mixed nodes and sent the route to its stage quadrature; ARS's negative weight rules
    that out here, so seam D's trapezoid takes its place. It needs the lead's ruling (L1).
  - A mover that reverses in a step that starts at an empty row it moves is refused: its start power is unbounded.
- **Floor and raw sum** as D280's, with its factor.

### 5.3 Ledgers and readouts

- **The energy ledger** uses F(n) = n(ln(n/V) − 1) directly at a row whose anchor is 0, where nothing cancels. The
  reservoir-work sums and the magnitudes run over held nodes only, where the world has a listed row.
- **Two saved columns have no value while a row is exactly 0:** `pump_affinity_J_mol` at its patches and
  `energy_balance_pJ_s`. They are saved as NaN and named in the summary. The run view's JSON admits no NaN
  (`run_view.py:1901`), and the builder settles its form. Every amount, flux, current, voltage and integrated energy
  is defined at row 0.
- **X2** (`step_doubled_energy@1`, required of registered runs) applies unchanged. The booking closes to rounding, so
  only a step with a recorded excess is counted, as X2 counts any step (its held cap allows up to 8, or 2%).
  - **Corrected 29 November 2026,** at the build, with the lead's ruling (a).
    - **The fault.** X2 does not apply unchanged. Take a full step that books a reversing mover's trapezoid while
      its two half steps book exactly. X2 neither counted nor held that step, and its a = 4/3 d over-corrected by
      d/3. That is four times its allowance, whatever the excess's size (an invented world: the build's
      development run 7).
    - **The fix.** X2 now holds a step whose recorded excess changes, as it holds an operator's event step: a =
      0, today's bound at its row. Such a step is never counted, and it counts toward the held cap.
    - **What does not change.** The mask is read on the host from the segment's accepted states
      (`execution/energy_check.excess_mask`), so no rollout program changes. A world without the booking has no
      mask.
  - **Corrected again 29 November 2026,** after the independent acceptance (its qualification 2; the lead's
    ruling).
    - **The mirror case.** A half can change the excess while the full step does not, and X2 then refused an
      honest run. It never occurred in the reviewer's 2,181 honest doubled steps.
    - **The fix.** The doubled step returns a sixth value, whether either half changed the excess. It does so only
      where the state carries the excess field, so every other world's doubled program is today's. The hold
      covers that step too.

## 6. Composition and restart

| With | Version 1 | What the next step needs |
| --- | --- | --- |
| Changing volume (water, lumens) | Refused | Water already admits zeros (§1.3) and its ledger reads totals only. The shares would read the view's volume, which the composite passes to @3's step (S), and one row showing closure. First widening |
| FR-1's compartments | Refused | A lumen is an outside node with one patch: the natural next consumer. The operator's admission list and one row |
| Labels (FR-42) | Refused, as every operator | A pump's rows cannot be labelled (`species_labels.py:595`), and a label's own zero start is exact already: nothing on the label's side |
| FR-50's one-way records | None on @3's pump | The new law's J± are what such a record would read |
| Washes, the router | Refused. `wash_schedule.py:525` requires `after > 0` for every species of a washed node, so an ion row at 0 refuses the event, though the wash leaves ions bit for bit (`same_as_compartment`) | `after ≥ 0` at listed rows, there and in the router's run-time rule. Ions are not washed, so a wash never empties one |
| FR-57's record | A different object (§2) | — |
| FR-47's E2 | Another engine, the same shape: a regular form (J = J⁺ − J⁻), an identity check against the positive law, a rule below zero, a rule for the heat. Two differences: E2 admits only first-order places, because its means must equal the ensemble's, which @3 does not claim; and E2 retries a step, where @3's fixed step refuses | — |
| Junctions, faces, kinds, other operators, N2, RK4 | Refused at any node of a patch that touches the row; kinds and operators world-wide | Each widening with its own row. RK4 refuses every booking option already (`surface_pump_v3_spec.py:673`) |

**Restart.** The empty row adds no state: it is increments on a zero anchor, and the booking's recorded excess is a
cumulative record like any other. A cut at row 0, or one step later, resumes bit for bit. The rows are a cut at row 0,
at row 1 and mid-run.

## 7. Holding a reservoir at zero activity (the documentation FR-59 asks for)

- **The flux is finite, the books are not.** At a bath held at c = 0 a law's one-way limit gives a finite rate J.
  But every ion delivered falls to μ = −∞, so the heat rate is infinite at every instant, not only the first, and
  the work that keeps the bath empty is infinite too. With c_b > 0 both are J RT ln(c/c_b), which grows without
  bound as c_b → 0. No finite world has such a bath as its limit.
- **So the boundary is a mechanism, not a number.** Whatever holds it removes the ions, and its free energy is
  finite:
  - **perfusion** by clean liquid at volume rate Q (FR-57): the surface concentration is J/Q, never 0;
  - **a binder or scavenger** of finite capacity and dissociation constant, whose free ions are positive at
    equilibrium;
  - **an electrode or a pump** with a declared potential and fuel;
  - **a large finite pool,** which dilutes (this note's world).
- **Each has a declared capacity and source of free energy,** and gives c_b > 0.
- **Version 1 refuses** a held node at 0 by name, with this text in the library page and in the refusal's message.

## 8. Refusals and domains

**At the definition, each by name:** a zero amount not listed, or a listed row whose amount is not 0; a listed row
at a held bath (§7); a neutral row (version 1); a node with no positive cation or no positive anion row; a mover of
the row whose law fails §3.1's rule, with its reason; a mover not booked exactly, or another mover of one of its
rows that is not; a junction, face, forms face or declared kind at a node of a patch that touches the row; any
composite operator; RK4 and N2; a law other than the admitted ones; dt·L > 1 at the declared state.

**At run time** (the step is refused and fails closed): a negative or non-finite amount at any stage; a share below
its floor for a mover that does not reverse in the step; a raw sum of the shares that misses; a mover that reverses in
a step starting at an empty row it moves.

**Domains:** an ideal, dilute, well-mixed compartment at fixed volume; a finite node, cell or outside, with a listed
ion; the continuum, so nothing is claimed below about 10² ions (§10).

## 9. Acceptance, references, plants, cost

**Three readout classes.** Each is set before its tolerance, so an exact readout is never judged by an order window,
nor an order readout by rounding (FR-38's amendment 3, D354). Tolerances are derived, never tuned (D354, D370).

| Class | Readouts | Judged by |
| --- | --- | --- |
| **Exact (rounding bound)** | The initial current and cycle rate at K_o = 0; 3 Na : 2 K; the material ledgers; plate charge against cycles; the raw sum of the shares on every step, and the energy ledger less the recorded excess on every row (the excess is exactly 0 in arm 1); restart | The current: (\|ln Λ\| + 16) u, from the closed form's operations. The ledgers: @3's own, 2.5 eps k of the increments (`LEDGER_STEP_ROUNDING`). Energy: D280's raw-sum bound |
| **Order window** | K gain, voltage, cycles, fuel work, total heat at fixed times | ARS(2,2,2): ratio in [3.6, 4.4] at the finest pair, and the error ≤ 3 est + e_round. Euler (near 2) in test rows only, since X2 is for ARS(2,2,2) |
| **Reported** | Each mover's heat where several move the row: h² ln(1/h), ratio 3.3 to 3.6 in probe C. The recorded excess in arm 2: each such step's trapezoid less its negative share | Reported, not judged |

**The acceptance worlds** (S; the registration re-chooses the inputs). One cell and one finite pool, 1 pL each, the
pool the gauge, one patch of 1000 µm² and 10 pF at −50 mV, the Na/K cycle at the fixture's constants
(`validation/tissue/surface_pump_v3_fixtures.py`), K_o = 0.
- **Arm 1, pump only.** One extent, so a closed form: t = ∫ dξ/J(ξ), a one-dimensional quadrature in 50 digits; the
  amounts, the plate charge, the work and the heat follow from ξ(T) by state functions. The current is row 0's saved
  cycle rate times F. Probe C gave J₀ = −8.24 × 10⁻⁴ fmol/s, I₀ = −0.080 pA, and after 8 s a K gain of 6.5 × 10⁻³
  fmol, V = −18.6 mV, W = −0.22 pJ (fuel gains) and Q = 0.037 pJ. Those are **desk figures, non-blind**, and not the
  registered targets.
- **Arm 2, pump and Na, K and Cl leaks:** two movers of the empty row, and a pool that fills past the pump's
  reversal, so it runs in reverse and then forward in one world. Reference: an independent high-precision
  integration.
- **Controls:** the trace ladder, ε = 10⁻⁶, 10⁻⁹ and 10⁻¹² mM, whose honest readouts converge to the zero start (the
  K gain as ε, the heat as ε ln(1/ε)) and whose only ε-dependent plant is today's booking, which must stay refused
  and whose residual grows as ln(1/ε); the twin whose key is absent, bit for bit; a held zero bath, refused.

**The registered comparison: yes, small** (Q4). With §5.2 the ledger is an identity, so work and heat are tested by
nothing but an independent reference; the shared risks are the −n term, the sign of W, the standard state and the
mean voltage. The references come from a separate agent, from a value-silent spec drawn from the request, never from
this note, and are tagged before any engine run. The protocol is one set of arms, with a pass per arm, X2 selected
at a declared cap, run detached in minutes of CPU.

**Plants** (each fails a named check; sizes from probe D, ARS, 64 steps, where the honest heat error is 2.5 × 10⁻⁵
of Q):

| Plant | Fails | Size |
| --- | --- | --- |
| The rate read as 0 at an empty row (a masked kernel) | K gain: 0 | — |
| J₀ missing K_K² | The initial current, by 96%; K gain | 5.9 × 10⁻³ |
| The logs floored at 10⁻⁶ mM in the heat | Total heat | 2.4 × 10⁻² |
| The end state's potential in place of the mean | Total heat | 3.1 × 10⁻² |
| F without its −n term | Total heat | 0.45 |
| V at the step's start, not the mean | Total heat | 2.4 × 10⁻³ |
| 2 Na : 3 K | The stoichiometry row | 50% |
| A wrong sign of the capacitor term; the 1 M standard state dropped | Total heat; initial current | To be sized at registration |
| The trapezoid removed at a reversal | A host step whose phase makes the share negative (probe E) refuses | — |

- **Corrected 29 November 2026,** after the independent acceptance (its qualification 4; the lead's ruling).
  - **The trapezoid plant, named as it acts.** The row above is the reversal exemption's removal: any share below its
    floor refuses, and the acceptance caught it.
  - **Removing the swap alone is a different plant.** There a reversing mover books its own negative share.
    Removing the swap alone is caught by the dissipation check wherever an element's heat would fall by more than
    its 10⁻¹² pJ resolution, and changes no checked quantity below it. Holding each mover's heat non-negative
    above resolution is the swap's purpose (the reviewer's re-check at 7fa7400e).
  - **The swap as built is patch-wide for a patch's own routes** (§16.1). The recorded excess is then dominated by
    the routes that do not reverse. This is accepted as L1 (c) for landing 1.

Every sized plant stands at least 90 times its honest error (93 for V at the start, 97 for the missing K_K²). The
heat plants are read against arm 1's quadrature, and arm 2 repeats them where several movers share the row.

**Tests and their cost (D224; seconds from `tests/test_tiers.json` and the probes' host steps).**

| File | Change | Seconds |
| --- | --- | --- |
| `test_kinetic_pump.py` (tier 1, 3.9 s) | The law at each empty row and against the parity law, in decimal; two plants | +0.5 |
| `test_heat_bookings.py` (tier 1, 4.3 s) | The definition's refusals and the booking's scope | +0.7 |
| `test_heat_bookings_formula.py` (tier 2, 35 s) | Host NumPy steps: closure on a trace start and from zero, the order ladder, a reversing mover, the plants | +10 |
| `test_surface_pump_v3_definitions.py` (tier 2, 28 s) | The key's parse and refusals | +1 |
| **New** `test_initially_empty_rows.py` (tier 2) | One compiled world through the runner, host and device checks on every row; a resume cut at rows 0 and 1 | About 45 |

The new file's reason: it is the only compiled path through an exactly empty row, its device checks and its restart.
Total about +57 s, under 1% of tiers 1 and 2. The registered run is not a tier file.

## 10. What is not claimed

- **Below about 10² ions, nothing about one realisation.** J⁺ is nonlinear in K_o, so the ensemble mean is not the
  continuum's there, and E2's argument does not apply.
- **No claim of biology:** the fixture's constants have no biological calibration. That the pump reverses is a check
  of the law's arithmetic.
- **No held zero bath, no draining to exact zero, no zero-volume node.**
- **Nothing about faces, junctions, kinds, water or compartments at an empty row,** until each has its row.
- **The energy ledger at these rows is an identity,** not evidence. The evidence is §9's.
- **One mover's share of a row's heat** is second order with a logarithm, and is an attribution, not a measured
  quantity.
- **No GPU claim.** D336's refusal of the composite stands.

## 11. IDs

| Today | After the rename | Role |
| --- | --- | --- |
| `nak_atp_mass_action_positive@1` | `cells.cycle.nak_atp_mass_action_positive@1` | Parity, unedited and unretired: registered worlds and the BETSE contact name it |
| — | `cells.cycle.nak_atp_mass_action_nonnegative@1` (S) | The closed-domain law, minted after the rename, provenance `cited` with Cells' own documents as its source, as `atp_driven_transporter_mass_action_positive@1` is |
| `exact_free_energy_heat@1` | `cells.heat.exact_free_energy_heat@1` | Widened, not re-issued: the same booking |
| `initially_empty` | unchanged | A model key, no ID and no family word |

No new family word is needed. `cells.cycle` and `cells.heat` are the closed list's own.

## 12. Price and order

| Part | Agent-days |
| --- | --- |
| **Landing 1, the exact booking:** the shares for patches, channels and pumps, the floor, the raw sum, a reversing mover's trapezoid, scope refusals, the composite's admission | 1.5 to 1.9 |
| Its tests and rows | 0.4 to 0.5 |
| **Landing 2, the empty row:** the key, domain, ledger and readout forms, step rule | 0.75 to 1 |
| The closed-domain law, its admission rule, registry entry, library page and identity row | 0.5 to 0.7 |
| Its tests and the compiled file | 0.4 to 0.5 |
| The registered comparison: spec, references by another agent, judge, run | 1 to 1.25 |
| Docs | 0.25 |
| **Total** | **4.8 to 6.1** |
| Landing 1 alone, with its tests and docs, without the protocol | 2.15 to 2.65 |

**The order:** after the rename, so the law is minted once. The registered protocol is tagged before the engine
reads anything (landing 1's own tests may go first). Landing 1 is useful without FR-59: it lets a charged trace
start run on @3's own patches, channels and pumps, at nodes with no junction or face. `passive_routes@1`'s charged
law (`CHARGED_TRACE_SPECIES_DESIGN` §11) and N2's implicit heat are later widenings.

## 13. Questions

**For the user:**

| Question | Options | Recommendation |
| --- | --- | --- |
| **Q1. Build the exact charged booking** (seam D's branch X)? D217 left it for your approval | (a) Yes, as landing 1 (1.9 to 2.4 days with its tests); (b) E2's rule instead: cheaper, first order, and refused at coarse steps; (c) not now, and FR-59 waits | **(a).** It is the only option that gives FR-59's heat at the scheme's order at a fixed step, and charged trace starts run with it too |
| **Q2. A true zero, or a trace with the exact booking?** | (a) Both landings; (b) stop after landing 1, with a declared trace of 10⁻¹⁵ mM | **(a).** FR-59 asks for a boundary-capable path, and (b) leaves every world a trace to choose and defend. But (b) meets FR-59's numbers to about 10⁻¹² (extrapolated), so it is a sound place to stop |
| **Q3. Which laws in version 1?** | (a) Constant-field patches and channels and the Na/K cycle, in @3 alone; (b) plus the cycle kind's factored and diagram laws (+1 to 1.5 days), which cover the proton pump and the transporters; (c) plus FR-1's compartments and water (+0.5 to 1 day) | **(a),** then (c), then (b), as each has a consumer. The static rule is written for all of them |
| **Q4. A registered comparison?** | (a) A small one, with code-blind references (1 to 1.25 days); (b) test rows only, and a "development-only" label | **(a).** The energy ledger is an identity here, so only an independent reference tests work and heat |

**For the lead:**

- **L1.** A reversing mover whose share falls below its floor: (a) refuse the step (D280's rule); (b) the trapezoid,
  for every reversing mover (D152's sign test, with the trapezoid in place of its stage quadrature); (c) the
  trapezoid only there, with the difference recorded (§5.2). Recommended: (c).
- **L2.** The law's name and provenance (§11), and whether the parity law stays unretired (recommended).
- **L3.** Version 1's composite scope: no operator (recommended), or FR-1's compartments now.
- **L4.** An explicit `initially_empty` key (recommended), or a declared amount of 0 alone, which would make a
  typing slip an empty row. And NaN for the two undefined columns (§5.3, recommended), or refusing to observe an
  empty row.
- **L5.** D150 §1.3 is amended by declared rows (§1.3).

## 14. Probes

Host only, CPU 4, the timed lock released between probes, no compile. `probes/*.py` and `*.log` in the evidence
folder.

| Probe | What it did |
| --- | --- |
| A `probe_a_kernel` | The positive law's rate as K_o → 0 against 60-digit decimal: the limit, its cap, the rational form |
| B `probe_b_engine` | @3's refusals at exactly zero (a zero anchor put into the layout), then trace starts by `imex_step` |
| C `probe_c_desk` | A desk prototype with no engine import: orders of amounts and heat under each booking, against a 50-digit quadrature and DOP853 |
| D `probe_d_checks` | The shares recomputed on the engine's own rows; the trace ladder; the plants |
| E `probe_e_reversal` | The shares' sign where the pump reverses inside a step |
| F `probe_f_bath` | Probe D's check with a held bath, a passive Cl route and two leak populations |

## 15. Answers (28 November 2026, D430)

The user delegated the four questions to the lead, who ruled with the adviser (D430, item 3): 1a, 3a and 4a, with Q2
decided after landing 1. D430's general rule (item 2) applies as well. Recorded on 29 November 2026 at main 407e9ed3,
before the build's plan.

1. **Q1, the exact charged booking: (a).** Seam D's branch X is built, as landing 1 (§4.2, §5.2, §12).
   - It books each patch's, channel population's and Na/K pump's exact share.
   - It brings the floor, the raw sum, a reversing mover's trapezoid, the scope's refusals and the composite's
     admission.
   - D217 left branch X for approval. This is that approval, given under the user's delegation.
2. **Q2, a true zero or a declared trace: decided after landing 1.**
   - Landing 2 waits for that ruling: the key, the domain, the closed-domain law and the readout forms (§5.1, §5.3,
     §11).
   - Landing 1 alone already runs a trace start (§4.3), so it is a sound end either way.
3. **Q3, the laws in version 1: (a).** Constant-field patches and channel populations, and the Na/K cycle, in @3 alone.
   - The static rule of §3.1 is written for every law.
   - Later widenings are not ruled. The note's order was (c), then (b), each when it has a consumer.
4. **Q4, a registered comparison: (a).** A small one, with code-blind references (§9).
   - **D430's general rule.** A claim that is an identity or a closed form needs no registered comparison, provided
     two things hold: an agent who is not the builder evaluates it as an independent acceptance, and a plant shows
     that each check can fail.
   - **Where the energy ledger itself becomes an identity, an outside reference is still needed.** That is this note's
     case (§4.2, §10). Under the exact booking the ledger no longer tests work or heat, so work and heat keep the
     code-blind references.
   - The build's plan names, for each claim of §9, whether it goes to the registered comparison or to an independent
     acceptance, and its plants.
5. **The points for the lead (§13, L1 to L5)** were not among D430's rulings. They stay open, for the lead at the plan
   step. L1 and L3 bind landing 1; L2, L4 and L5 bind landing 2.

## 16. As built: landing 1 (29 November 2026)

**The build.** Landing 1 was built on branch `fr59-build` after the plan
(`/mnt/workspaces/Cells/fr59-build-20261129/PLAN.md`), which the lead accepted on 29 November.

**The lead's rulings of 29 November:**
- L1 (c);
- L3: no composite operator beside the booking;
- the calcium pumps' pick refused by name;
- the note's order;
- the independent acceptance before landing;
- the held bath's general form (§5.2, as corrected);
- the scope read by `moved_rows`' law IDs;
- X2's option (a) (§5.3, as corrected).

**Where this section holds:** where it differs from §1 to §15. Integration grants no acceptance (D143).

### 16.1 What it does

- **Seam D's table** (`models/inner_laws.OWN_HEAT_BOOKINGS`): membranes, channels and pumps admit
  `cells.heat.exact_free_energy_heat@1` beside the trapezoid. Calcium pumps keep the trapezoid alone (Q3 (a)).
- **The booking** (`models/surface_pump_v3.exact_patch_heat`). Each patch's own route, per species, each channel
  population, per species, and each Na/K pump books its share of the step's exact free-energy change.
  - The share reads d_s = RT(μ̄_in − μ̄_out) + z_s F V̄.
  - Each end contributes its divided potential. At a held bath that potential is RT ln c_b.
  - V̄ is the patch's mean voltage in the ledger's own form.
  - The floors and raw sums are the faces' (D280).
- **A reversing mover.** A mover reverses where its rate does not keep one sign at the step's start, its explicit
  stages and its end.
  - Where its share is below its floor, it books its trapezoid instead.
  - The state field `exact_heat_excess_pJ` [membrane slot] records the trapezoid less the share. The field is
    present only where the booking is picked.
  - **The swap is patch-wide for a patch's own routes,** as built. A patch's routes keep one heat field per patch,
    so when any route of a patch reverses below its floor, the whole patch books its trapezoid. The recorded excess
    is then dominated by the routes that do not reverse: in the reviewer's RB world, about 4,900 times the
    reversing route's own share. A channel population swaps per species, and a pump alone.
  - This is accepted as L1 (c) for landing 1 (the lead's ruling after the acceptance). A swap per route would be a
    later refinement.
- **Refused by name:**
  - a row another mover also moves;
  - N2;
  - the projective mode, at its parse;
  - a batch and vector windows, at their parse;
  - every composite operator (L3); the composite with no operator is admitted;
  - the water and replacement families, whose fixed fields drop the recorded excess;
  - declared kinds and forms faces, whose closures and stage reads can make free amounts differ from the stored
    totals the shares read (D327);
  - the pick on calcium pumps.
- **X2** (`execution/energy_check.py`). A step whose recorded excess changes, in its full step or in either half,
  is held as an out-of-band step.
  - It is never counted.
  - It counts toward the held cap.
  - The full step's change is read on the host from the segment's accepted states (`excess_mask`).
  - The halves' change comes from a sixth value of the doubled step, present only where the state carries the
    excess (§5.3, as corrected again).
- **The identity's check at run time** (the acceptance's qualification 3; the lead's ruling (iii)). It is a ledger
  of its own, `exact_energy`: the energy ledger less the recorded excess, on the host and the device alike, and
  under X2.
  - **In an exact-alone world** (`InnerStructure.exact_alone`: every mover in the world books exactly) the ledger
    is held to B_K = 2.5 ε (K·M_K + S_K), the reviewer's form (`surface_pump_v3.exact_identity_bound`):
    - K is the row's accepted steps, at least 1;
    - M_K is X2's magnitude, the energy flows and the stored terms;
    - S_K is the shares' floor terms summed over the steps, a second state field, `exact_heat_terms_pJ`.
  - **In a mixed world** (a tableau mover beside the booking, on other rows) it is held to today's energy bound.
  - **Where the booking is picked,** today's bound is no verdict on the raw ledger, which would count the recorded
    excess, an honest booking difference, as error. X2's residual stays the raw ledger.
  - **The limit:** in a mixed world, a dropped level is caught only when it is large against the truncation of the
    tableau movers.
- **Unchanged:** a definition without the pick keeps its fingerprint, structure, types, layouts and programs
  (§16.4).

### 16.2 Findings at the build

1. **The held bath's term.** §5.2's wording counted φ_b twice. It is corrected there (probes 1 and 3).
2. **X2 at a step with a recorded excess.** X2 refused such a step at four times its allowance (development run 7).
   It is corrected in §5.3 and built as the lead ruled.
3. **ARS(2,2,2) near a large pump's stall.**
   - The world: an invented one, with a pump of 10 fmol/s and steps of 50 ms.
   - At such a step, the applied cycles can oppose all three of the pump's rates. A mover that does not reverse
     then has a share below its floor, and the step is refused, with no clamp.
   - Today's booking of the same steps fails its own energy ledger (422 times its tolerance) and its dissipation
     check (development run 6).
   - The step rule does not count the pump's own relaxation, a known gap (N2's notes in `surface_pump_v3`). The
     booking fails closed there.
4. **An engine reversal.**
   - On the same world, steps 28 to 30 hold the stall's crossing. The pump books its trapezoid there.
   - The energy ledger equals the recorded excess within 2.14 eps of the flows on every row. That figure is
     world-dependent: the rounding scales with X2's magnitude M, not with the flows. The reviewer's
     near-equilibrium world reached 2.6 × 10⁴ ε of the flows, but only 0.42 ε of M.
   - X2, compiled through the runner, holds the three steps, counts none, and passes (development run 10).

The development runs are in `/mnt/workspaces/Cells/fr59-build-20261129/dev/`, each an invented world.

### 16.3 D327: what the landing admits

`validation/empty_pool_transport/d327_probe.py`, host only, at the head's and the base's frozen snapshots.
- **At the base** every option is refused at its parse, so each admission at the head is new. The records are in
  `/mnt/workspaces/Cells/fr59-build-20261129/d327/`.
- **The worlds:**
  - E: a cell, a finite pool at a trace of 10⁻¹⁵ mM, and a held bath at +20 mV;
  - C: E under the composite with no operator;
  - K: a declared kind's world;
  - F: a forms face's world.

| Beside the booking | At the head | Its check |
| --- | --- | --- |
| E as declared; IMEX Euler | Admitted | `test_heat_bookings_formula.py`: the ledger to rounding on trace starts, with and without a held bath, under both tableaux |
| The device's row checks, windows, a restart | Admitted | `test_exact_charged_heat_runs.py`: host and device windows bit for bit from a checkpoint |
| X2 | Admitted | `test_step_doubled_energy_windows.py`'s three rows (the hold, the hold patched out, the cap); development run 10, compiled |
| FR-51's block, FR-64's shift, @3's own one-way records | Admitted | A host row each, with the ledger to rounding |
| The field solvers @3 and sparse (@2 is the default) | Admitted | A host row each, with the ledger to rounding |
| A calcium pump, or a neutral face, on rows no exact mover moves | Admitted | A host row each: the host checks pass |
| The composite with no operator | Admitted | Two host steps and its host checks (`test_heat_bookings.py`) |
| RK4 | Refused | Existing: any booking needs an IMEX solver |
| N2; the projective mode; a batch; vector windows | Refused by name | Rows in `test_heat_bookings.py` |
| Every one of the 28 composite operators (L3) | Refused by name | The composite's refusal (`pump_composite.exact_patch_errors`) |
| The water and replacement families | Refused by name | A row in `test_heat_bookings.py` (the water family; the replacement family shares the refusal) |
| A junction, a face, an unpicked class or a calcium pump moving an exact row; the pick on calcium pumps | Refused by name | Rows in `test_heat_bookings.py` |
| A declared kind (K, the passive routes' closed pair); a forms face (F, the rapid-binding world's) | Refused by name | A row each in `test_heat_bookings.py` |

### 16.4 D148's round

- **The setup:**
  - the worlds: `validation/empty_pool_transport/d148_round.py` writes 16 that do not pick the booking;
  - the tool: `validation/fr43_part3/pair_check.py` reads them at frozen guards-scope snapshots of the head
    (cc9fe22f, after the acceptance's qualifications and main 1ea8ab80 merged) and of main 1ea8ab80;
  - the lane: lane B's CPUs 8 and 11, under its lock, from 23:45:48 to 23:58:56 UTC on 29 November;
  - the record: `/mnt/workspaces/Cells/fr59-build-20261129/d148-5/`.
  - The later commits change the note and a test's docstring alone.
- **Verdict: pass, 16 of 16.** For each world:
  - the four traced programs (the checked step, the right-hand side, the device's row checks and their margins)
    are identical in full text and after dead-code elimination, with their constants;
  - all 2,004 bindings are equal;
  - every state field at every step is equal bit for bit, over 154 rows;
  - no field is on one side only.
- **X2's records and its doubled program** (`x2`) are identical at both revisions on the three worlds that
  select X2:
  - FR-18's network at 3e-2, X2's own;
  - the cycle kind's exchange and the N2 world at 2e-3, as registered protocols carry it.

  The doubled step's jaxpr text is byte-equal on all three (1.0 to 1.9 million characters each), so a world
  without the booking keeps the five-value doubled program. pair_check does not trace that program, so the round
  shows it directly.
- **The worlds:**
  - the booking probe's world, by the tableau, the trapezoid, and the trapezoid under N2;
  - the faces' world, by the tableau and by D280's exact booking;
  - FR-59's invented worlds, by the tableau and the trapezoid;
  - FR-18's network under X2;
  - the exact passive routes;
  - the water operator under the composite;
  - FR-51's block and FR-64's shift;
  - the cycle kind, by the trapezoid, with its records, and under X2.
- **Earlier passes:**
  - Two stopped at a world of the round's own making, not at a difference:
    - the faces' default world at a trace start, which the tableau refuses by design;
    - the N2 world without X2, which N2 requires.

    Both are fixed, and each world now plans before it is written.
  - Round 3, at 62b4237a, passed in the same way, before the refusal of kinds and forms faces (`d148-3/`).
  - Round 4, at 2e51f240, passed in the same way, before the acceptance's qualifications (`d148-4/`).

### 16.5 Tests (D224)

The seconds below were measured on CPU 6 beside other jobs, at a machine load average of 29 to 70 on 32 CPUs, and
the lead's cold measurement replaces them. A fix adds a row; there are two new files. At the head cc9fe22f, all 73
IDs of the six files passed in 9 min 9 s.

| File (tier) | IDs, base to head | What it gains | Seconds, beside other jobs |
| --- | --- | --- | --- |
| `test_heat_bookings.py` (1) | 14 to 24 | The calcium pumps' refused pick (the renamed row), the scope's five refusals with their no-pick control, declared kinds and forms faces refused, the composite with no operator (two host steps) and the water family, X2 binding beside the projective mode's and the batch paths' refusals, and the recorded excess only where picked | 15.4 wall (4.25 cold before) |
| `test_kind_contract_hooks.py` (1) | 15 to 15 | Three plants flipped to admissions; the calcium pumps stay planted | 5.9 wall (4.47 cold before) |
| `test_heat_bookings_formula.py` (2) | 11 to 25 | Four trace starts, default against exact, within B_K; the floor, trapezoid and raw-sum plants; the share at 0.99 of its floor, refused by the identity's ledger; seven D327 admissions, mixed ones under today's bound; the engine reversal, with its dropped level refused | 81.5 wall (37.28 cold before; its two old compiled tests took 133 s to 205 s of it under load) |
| **New** `test_exact_charged_heat_runs.py` (2) | 0 to 1 | One compiled world: host and device windows, a restart, bit for bit, within B_K | 50.5 wall, 40.6 to 42.9 in its call |
| `test_step_doubled_energy_windows.py` (2) | 5 to 6 | X2's hold, the hold patched out, the cap; the mirror case held, refused with its flag patched out, and counted toward the cap | 82.0 wall (92.54 cold before) |
| **New** `test_exact_charged_heat_x2.py` (3) | 0 to 2 | The reversal world under X2, compiled, within B_K, with the dropped level refused at its cut row; the compiled state against the default's (claim 3) | 139 in its two calls (84.5 and 54.7) |

**Why two new files:**
- the tier-2 one is the only compiled path through the booking and its recorded excess.
  `test_heat_bookings_probe.py`, at 67 s, could not take it under the 90 s cap;
- the tier-3 one compiles X2's doubled program on a booked world, which is too slow for tier 2.

### 16.6 What rests on development evidence alone

**Now covered.** The lead asked for one tier-3 row, and `tests/unit/test_exact_charged_heat_x2.py` is it: the
reversal world under X2, through the windows. It covers two items:
- the trapezoid's values on the compiled path;
- the runner handing a booked world's history to X2. With the hold patched out, the same run is refused at
  accepted step 29.

**Still without a committed test:**
- **The composite's device row checks:** planned only.
- **The replacement family's refusal.** It shares the water family's code, and only the water family has a row.

Three stated limits of what is tested:
- **The held cap's row** seeds a record with six held steps. It is not a world with nine.
- **`held_out_of_band`** and its stop message now also count the steps held for a recorded excess.
- **The round's X2 worlds are stand-ins** for the registered protocols': FR-18's own world, FR-61/62's D148
  world and the N2 world. Rung 1, XC0 and X2's qualification harness are not among them. The hold is decided
  on the host, and its mask is None wherever no recorded excess exists, so every X2 world's record goes through
  today's arithmetic. The lead ruled on 29 November that this suffices.

**Blindness.** The committed worlds reuse the design probes' constants, so FR-59's registration must choose
other inputs (§9).

### 16.7 For the independent acceptance

The claims below are identities. Each comes with its plants.
- **The raw sum of the shares on every step:** a raw-sum miss (cycles that the amounts do not carry).
- **The energy ledger less the recorded excess on every row**, within B_K (§16.1):
  - a share planted below its floor, and one planted at 0.99 of it, which its floor admits and the identity's
    ledger refuses;
  - the reversal exemption removed (any share below its floor refuses). Removing the swap alone is caught by the
    dissipation check wherever an element's heat would fall by more than its 10⁻¹² pJ resolution (§9, as
    corrected);
  - the bath's z F φ_b counted twice (0.09 of the flows in the committed world, a world-dependent figure).
- **The state bit for bit the default's under the booking:** a booking that moves one transfer by one ulp. Also
  compiled, in tier 3.
- **The restart:** a restart that drops the recorded level is refused at its cut row by the identity's check.
- **X2's hold:** the hold patched out, for the full step's change and for the halves' (the mirror case).

**The acceptance,** by a reviewer who is not the builder, at 66ced021: all five claims held on the reviewer's own
invented worlds, and every plant was caught. The record is in `/mnt/workspaces/Cells/fr59-acceptance-20261129/out/`.
Its four qualifications are built here (§16.1, §5.3 and §9 as corrected, and §16.5's rows), and the reviewer
re-checks the changed parts.

**The figures quoted against the flows are world-dependent:** §4.2's 3.3 ε, §5.2's 2.4 ε and 9.2 to 9.8 %, and
§16.2's 2.14 ε. The identity's rounding scales with X2's magnitude M, as B_K does.

Work and heat keep the registered comparison's code-blind references, with arm 3 for the held bath (§15, item 4).

## 17. As built: landing 2 (Q2(a), narrow scope Q3(a))

Landing 2 adds exact `c = 0` starts on `cells.model.resolved_pump_tissue@3` behind static switches, within Q3(a)'s narrow scope and with D148 static absence when undeclared.

### 17.1 Closed-domain Na/K law and static admission rule

- **`src/cells/laws/pumps/nak_atp_mass_action_nonnegative.py`** (`cells.cycle.nak_atp_mass_action_nonnegative@1`, `provenance="cited"`, `CycleForm` with `kinetics="factored"`): evaluates J+ and J- directly on `[0, inf)^4` via normalized Hill denominators (overflow-safe log-space fallback for extreme `|exp_arg|` or ratios; `expm1` cancellation-free branch near stall on the positive interior), returns `cycle_free_energy_J_mol = NaN` when any ion row is 0, exposes exact nonnegative `material_slopes` `|nu_r dJ/dc_r|` (in `(fmol/s)/mM = pL/s`, vanishing at `c_r = 0`), and enforces `MAX_ABS_VOLTAGE_OVER_RT = 1600.0` without the parity law's `|a| <= 80` cap.
- **`src/cells/models/inner_laws.py`**: registers `nak_atp_mass_action_nonnegative.LAW` in `PUMP_LAWS` and `NAK_PUMP_LAWS`, adds `EMPTY_ROW_ROUTE_LAWS` (only `constant_field@1` for membranes), adds `cycle_empty_row_reason(law, role, end)` implementing §3.1's static rule (`CycleForm`, `kinetics == "factored"`, `H_r + nu_r >= 0`), and adds `InnerStructure.initially_empty: tuple = ()`.
- **`src/cells/registry/model_table.py`**: adds `nak_atp_mass_action_nonnegative` to `@3`'s `law_homes`; `@1`, `@2`, `water@1`, `water@2`, and `cell_replacement@1` refuse both `initially_empty` and `nak_atp_mass_action_nonnegative@1`.

### 17.2 Declaration, static absence and scope refusals

- **Model key `initially_empty`** (`surface_pump_v3_spec.py`, `surface_tissue_spec.py`, `kinetic_pump_spec.py`): optional `{node_id: [species_id, ...]}` parsed to sorted distinct `(node_id, species_id)` pairs; omitted in `to_dict` when empty (D148). Requires `initial_amount_fmol == 0.0` at listed rows and strictly positive elsewhere; refuses empty dict/list, duplicates, unknown nodes/species, and mixing positive and nonnegative Na/K pump laws in one world.
- **Static switches (D148)**: when `initially_empty` is absent, `InnerStructure.initially_empty == ()`, `kind_types(structure) is TODAYS_TYPES`, `EMPTY_LAYOUT_FIELDS = ("empty_cell_rows", "empty_outside_rows")` are omitted, and `surface_transport.transport` / `surface_field.solve` / `surface_tissue.domain_valid` / `balances` / `energy_check.stored_terms_abs` / `surface_pump.imex_step` & `ledger_magnitudes` run their untouched paths.
- **Explicit named refusals (`surface_pump_v3._check_initially_empty`, `pump_composite`, `projective_spec`, `batch`)**: held zero bath (naming §7's physics: infinite heat rate, infinite work, required physical sink mechanism), neutral species, node lacking a positive cation or positive anion, positive-domain pumps (`nak_atp_mass_action_positive@1`, `ca_atp_mass_action_positive@1`), movers of an empty row lacking `cells.heat.exact_free_energy_heat@1`, junctions or faces at nodes of patches touching an empty row, channel `ReversalShift`/`PhShift` reading an empty row, declared kinds, forms faces, RK4, N2, composite operators (`operators: []` admitted), fixed-field families (`water@1`, `water@2`, `cell_replacement@1`), projective mode, batch/vector windows, structureless calls, and `dt * L > 1` at definition and `StepChecks`.

### 17.3 Closed-domain step, ledgers and readouts

- **Step rule (`empty_row_material_rates` in `surface_pump_v3.py`)**: sums constant-field `A P m B(+-x) / V` (membranes and channels) and `|nu_r dJ/dc_r| / V` (closed-domain Na/K cycle) at listed rows into `material_rate`, checked against `EXPLICIT_STEP_BOUND` at definition, `StepChecks`, and every stage; negative trials refuse the step without clamping.
- **Exact heat at empty rows (`exact_patch_heat`)**: keeps `divided_potential_RT` (`ln(n_1/V) - 1` at `n_0 = 0`, `F(0) = 0`) and refuses any reversing mover touching an empty row at the start or end of a step (`_reverses_sign` and `swap` forbidden at empty rows, while allowing idle `availability == 0` movers).
- **Ledgers & readouts**: `F(n) = n (ln(n/V) - 1)` for `anchor == 0` rows (`0` at `n = 0`) in host `balances`, device `tissue_balances`, and `energy_check.stored_terms_abs`; reservoir work and magnitudes mask `co` to `outside_active & reservoir`. `observe_history` writes `NaN` for `pump_affinity_J_mol` (at empty pump patches) and `energy_balance_pJ_s` while any listed row is `0`, finite on all other columns and on `K_o > 0` rows; `summarize` records `pump_law`, `initially_empty`, and `undefined_at_empty_rows` (JSON-safe with `allow_nan=False`), and `view_declarations` attaches `EMPTY_ROW_NOTES` to `RECORD_NOTES`.

### 17.4 Tests and independent heat/work references

- `tests/unit/test_law_modules.py` & `tests/unit/test_law_registry.py`: law module inertness, `PUMP_LAWS` registration, and `provenance="cited"` metadata.
- `tests/unit/test_kinetic_pump.py`: 70-digit `Decimal` oracle on all single/pair empty rows, trace limits, planted `K_K^2` and 1 M standard-state controls, parity identity on 40 random positive states, `material_slopes` vs finite differences, and static `cycle_empty_row_reason` checks.
- `tests/unit/test_surface_pump_v3_definitions.py`: `initially_empty` default omission, canonical sorting/round-trip, and parse-time refusals (including `@1`/`@2` and mixed pump laws).
- `tests/unit/test_heat_bookings.py`: named scope refusals (§3.1, §7, §8), composite with `operators: []` admission + 2 host steps, structureless fail-closed checks, and `StepChecks` `dt * L <= 1` enforcement.
- `tests/unit/test_heat_bookings_formula.py`: Arm 1 (pump only, exact `K_o = 0`, 8 s) vs independent 60-digit `Decimal` Romberg quadrature & First Law state functions (rounding bound on `J_0`/`I_0`, ARS order `[3.6, 4.4]`, Euler order `[1.8, 2.2]`, `|exact_energy| <= B_K`, row-0 `NaN`s & JSON-safe summary); Arm 2 (pump + Na/K/Cl leaks crossing reversal) vs independent RK4 + 60-digit `Decimal` state-function reference; trace ladder convergence (`1e-6..1e-15 mM` -> `0`); held-bath `+20 mV` & unmoved empty row; six planted-bug negative controls (masked zero rate, dropped `-1` in `F(n)`, floored `1e-6 mM` logs, start voltage `V_0` vs `V_bar`, wrong capacitor sign, reversing mover at `K_o = 0`).
- **New** `tests/unit/test_initially_empty_rows.py` (tier 2, ~43 s estimated): compiled scalar windows (host & device checks bitwise, restarts cut at row 0, row 1, and step 8, `|exact_energy| <= B_K`, row 0 `NaN`s & summary, and independent 60-digit `Decimal` First Law check on the compiled bath endpoint).

