# A rotary load, and ion transfer coupled to a rotary step (FR-61, FR-62): design note

**Status: a design, written 25 November 2026 at main 0767867f on branch `fr61-62-design`. Nothing is built.**
Integration grants no acceptance (D143). **S** marks this note's own derivation, reading or estimate. Paths and IDs
are those before the rename (D345, D346); §9 gives the ones it would mint.

**The requests:** FR-61 and FR-62 in [FEATURE_REQUESTS.md](FEATURE_REQUESTS.md), normal priority (the user, D365), in
one note, as the index asks.

**Engine models it would run:** `resolved_pump_tissue@3`, alone and under `resolved_pump_composite@1`, with
`cells.transporter@1` (the cycle kind). The discrete check runs `cells.assembly_lineages@2` as it stands.

**The numbers** come from read-only probes on an idle CPU 7, in `/mnt/workspaces/Cells/fr61-62-design-20261125/`:
`probe_numbers` and `probe_loop` (50 digits, no engine code), `probe_registry` (the registered laws and kinds), and
`probe_register` and `probe_register2` (§7, the exact-event family). They are development evidence that this author has
seen, not a registered run. No @3 world was run. Example machines use invented numbers. The physics is standard, written
from memory and derived here; no paper was read.

## 0. Summary

| | |
| --- | --- |
| **The premise, corrected** | Rule (a) no longer bars a kind from its own ledger: the hook landed in November. No built-in kind uses it yet. No torque or momentum ledger is needed: an overdamped rotor conserves energy only (§1) |
| **What is missing** | Nothing holds an angle, a torque or load work. A cycle mode moves species rows only, so it cannot turn anything, and no free energy in x is mechanical (§1) |
| **Recommended** | **One entity, the rotor, on its own axis of the cycle kind,** with zero or one population turning it. The kind owns the angle whether the torque is external or chemical, so there is one ledger (§2) |
| **The step** | A mode may turn its rotor by a declared angle. The load work per cycle joins the mode's affinity, as an ion row does. Detailed balance, heat ≥ 0, one-way counts and labels then follow from the code that is there (§3, §4) |
| **Drag on a chemical rotor** | The speed sets the torque and the torque sets the speed: one scalar equation with one root, solved at every stage (§3.3) |
| **Discrete or continuous** | Continuous in @3: the mean flux of a population of rotors. The discrete check is exact events on existing reactions: a three-state register, which parses and runs today (§7) |
| **The ledgers** | `rotor_energy` (the works equal the dissipation) and `rotor_turns` (the angle equals the signed steps), both to rounding. The shared energy ledger cannot see one rotor: its floor is 20 pN·nm (§4.3) |
| **Registered comparison** | One small protocol for both requests, with code-blind references (D187, rule 6) (§9) |
| **Price** | 5 to 7 agent-days; 4.25 to 6 without the drag on a chemical rotor (§10). Six questions (§12) |

## 1. What exists, and what is missing

**Cycles** (`src/cells/kinds/transporter.py`, `laws/cycles/forms.py`). A mode of a population runs at
J = k a S (1 − e^x) with x = ΔG/RT, from the registry's potentials, the stage's free concentrations and the field.
- It books heat −RT J x ≥ 0, held rows' work, and its ions and charge into the shared inventory.
- FR-50 keeps both one-way counts, J⁺ and J⁻ = J⁺e^x, at zero net current. FR-34 reads the current, and FR-42's
  labels cross with the one-way flows.
- The kind hosts 13 laws: the mitochondrion's chain, synthesis, exchange and phosphate laws,
  `potassium_proton_exchange@1`, FR-4's proton pump for closed compartments, and others. A rotor would sit beside
  them on the same membrane.
- **Nothing in x or in the books is mechanical.** A mode's counts are on species rows, and a mode that changes no row
  is refused. None of the 13 moves one ion alone. `proton_coupled_atp_synthesis_cycle@1` fixes three protons per ATP
  and names no rotor.

**Mechanical energy today,** in three places, none with an angle or a torque:
- `apical_vertex_mechanics@1`: overdamped vertices with a friction, a dissipation ledger and control work
  (E + D − W = E₀), in reduced units, coupled to no chemistry;
- the water operator's elastic energy and bath water work;
- `cells.tension_hold@1` (exact events): an external agent's work, in its own column with a named payer.

**Rule (a), corrected.** MODULE_SYSTEM_DESIGN §7 says a kind's ledger terms fold into today's ten by role, and prices
a new conserved quantity as "moderate". Since then the ledger lists are read from the structure
(INNER_MODEL_V4_DESIGN §7.4 (p)), and a kind may declare ledgers of its own with `ledgers` and `ledger_bounds`
(CORE_SEAMS_DESIGN §7.3; `tests/unit/test_kind_ledgers.py`, with a planted error). None of the five built-in kinds
does.

So the decision left is narrower (Q1): the first built-in own ledger, and load work's role in the energy ledger. Heat
and external work still fold in by role. **No momentum ledger is proposed:** inertia is neglected, and the drag
passes torque to the bath and the mount. Torque balance is an equation each stage meets, not something that
accumulates.

**Generality (D144).** The rotor and the form's rotation serve consumers beyond this request: a synthase written per
turn (c protons and three ATP), which the synthesis law's docstring leaves to another law; and FR-13's deferred rotary
motor, whose blocker was the missing ledger. The note takes over MOLECULAR_MACHINES_DESIGN's "torque or momentum
ledger [none]" (its §1.2, §4 and §7), as it corrects MODULE_SYSTEM's row.

## 2. Where a rotor lives

| Option | Who owns the angle | For | Against |
| --- | --- | --- | --- |
| **A. A rotor axis in the cycle kind (recommended).** `transporters` may be `{"populations": [...], "rotors": [...]}`; a list keeps today's meaning | The kind, always | One entity and one ledger. The load enters x at the stage. Signed schedules, own ledgers and worlds without the composite all work | The kind's name is narrower than its job, as CORE_SEAMS §3.5 already foresaw |
| B. A load block on the population; FR-61's rotor as a second, small kind | Two owners | Least change for FR-62 | The same concept, state and ledger twice |
| C. A new rotor kind and a new door to the cycle kind | The new kind | The cleanest entity | No kind reads another's fields, and the routing door carries factors in [0, 1], never a signed torque or a rate. A core seam with one consumer |
| D. A composite operator, as it may own ledgers and signed schedules | The operator | No change to the kind | Its split parts run around the inner step, and it may not factor a kind's control, so no load reaches x at a stage. Its in-step process (one per composition) would need the cycle's kinetics written again. Worlds without the composite get nothing |
| E. No engine change: the load as a held neutral pair among a law's rows | None | Works today in form: x gains RT ln of the pair's ratio, and the held rows' maintenance books the work | No angle, torque, drag or schedule, and no registered law has such rows. Kept as a reference device (§7) |

- **The discriminator:** the load is part of x, and whoever evaluates x must hold it. With drag, the speed and the rate
  are one equation, so the piece that owns the rate owns the solve.
- **A free rotor** (external torque, no population) is the same entity with no population. It cannot be a population: a
  mode that changes no row is refused, and a tightly coupled population at zero capacity would hold it still.
- **Shared code (D142).** One law-side module, `laws/mechanics/overdamped_rotor.py`, holds the torque balance, the
  loop's root, the work terms and **the only unit conversions**: Hz and rad/s, and per rotor and per fmol
  (602,214,076 rotors per fmol; 1 pN·nm is 10⁻⁹ pJ).

## 3. State and equations

### 3.1 The rotor

    γ ω = τ_u + τ_x,   dθ/dt = ω

- θ is the unwrapped angle (rad), the mean over the entity's declared `count` N_r of identical rotors. γ is the drag
  (pN·nm·s/rad). τ_x is the external torque, signed and scheduled. τ_u is the torque of the population that turns the
  rotor, 0 for a free one. The positive sense is the forward sense of the population's turning mode.
- **A free rotor** needs γ > 0 and has ω = τ_x/γ. The torque is constant within a step (a schedule's breakpoints are
  step boundaries), so every step is exact to rounding.
- **Locked** (a schedule, 0 or 1): ω = 0, and no work is done. On a turned rotor the turning mode is switched off:
  J⁺ = J⁻ = 0, with no one-way counts and no label crossing. A stall is not a lock: there J⁺ = J⁻ ≠ 0. The clamp's
  torque on a turned rotor is not claimed.
- **A torque change at a fixed angle books no work.** The torque is an agent's, not a state's energy; FR-60 is the other
  case.

### 3.2 The step

A law's form gains an optional `rotation` (None on every law that exists): one signed step count per mode, the steps per
turn c, and the load share λ of each turning mode. With Θ = 2πs/c for s steps per cycle and j the cycles per second of
one rotor (S):

    ω = Θ j,   w = Θ (γω − τ_x) / k_BT,   X = x + w
    J⁺ = k a S e^(−λw),   J⁻ = J⁺ e^X,   J = J⁺ (1 − e^X),   j = J × 602,214,076 / N_r

- **w is the load work per forward cycle,** in k_BT. It joins x exactly where a held row's part does, so thermodynamics
  stay in the kind and kinetics in the law. For any λ, J⁺/J⁻ = e^(−X). The drive is A = −x.
- **λ in [0, 1] is kinetics:** how the load divides between the two rates. Detailed balance does not fix it, so a
  population declares it and there is no default.
- **Stoichiometry:** one turn is c steps, and each step moves n ions, all integers (n = 1 in the first law). A backward
  step moves n ions back. A measured non-integer ratio is another law's declaration.
- **Slip is a mode of its own** with zero steps. It reads no load. Tight coupling is a law with no such mode, never an
  assumption of the books.
- **The first law** is an ion's rotary step: one ion from P to N per step, as FR-62 asks, with S = a_P e^(ζψ) and ζ
  declared, a `monomial` form. It is named for the mechanism, never a protein. Its provenance is cited (the builder
  reads a source for local detailed balance under a load, and takes no number), and its template's `test` is the
  table's row. Any law can gain a rotating version later; none is edited.

### 3.3 Drag on a chemical rotor

With γ > 0, w depends on j. Writing w₀ = −Θτ_x/k_BT, y = x + w₀, r = Θ²γ/k_BT (s) and b for the rotor's forward rate
at w = 0, the stage solves (S)

    f(j) = j − b e^(−λ(w₀ + rj)) + b e^(x + (1−λ)(w₀ + rj)) = 0.

- **One root:** f′ = 1 + r(λj⁺ + (1−λ)j⁻) ≥ 1, and f changes sign between 0 and the drag-free rate. So j has the sign
  of −y and lies below the drag-free rate. It is solved by a bracketed iteration of fixed length. A stage is refused,
  never repaired, where |f| is above the bound below.
- **The bound on |f| (S):** the bracket's last width times f′, plus u times (|j| + c₁ j⁺ + c₂ j⁻), where c₁ and c₂ add
  the exponentials' ulps to their exponents' rounding. The build fixes the two constants from the kind's own measured
  ulps (its M2 check) and the bracket's length, before the protocol's tag. Nothing is fitted.
- **Slopes:** each derivative of J divides by f′, so the stage rule stays exact and drag only relaxes it.
- **At λ = 0** there is a closed form, j = b − W(rb e^(rb + y))/r with Lambert's W. It was checked by substitution at 50
  digits, to 1.0e-41 over 40 cases.
- **Its domain.** The torque on the step is that at the mean speed: the smooth-torque limit, where one step changes the
  linkage's torque by much less than k_BT/Θ. The sum of the kinetic and drag heat is fixed by thermodynamics; **their
  split is this model's.** With drag the one-way counts are the chemical step's at the loaded X.

### 3.4 Limits

| Limit | Declared torque only (γ = 0) | Drag in the loop |
| --- | --- | --- |
| Zero load | Today's cycle: the host evaluation agrees bit for bit | r → 0 gives it: j ≈ j₀/(1 + r(λj⁺ + (1−λ)j⁻)) |
| Stall | −τ_x = A k_BT/Θ: X = 0, J = 0; no current, turn or heat, and J⁺ = J⁻ ≠ 0 | No stall without τ_x: as γ grows, ω → (A k_BT/Θ + τ_x)/γ and the torque tends to the stall torque |
| Past stall | J < 0: the load drives the ions back, one reverse transfer per backward step | The same, where τ_x outweighs the drive |
| Off (a = 0) or locked | J⁺ = J⁻ = 0 on the turning mode: the rotor is held. Slip modes run | The same |
| Slip at stall | The slip mode still moves ions, and the heat is not zero | The same |

- The stall torque's slope has no free parameter: e/Θ per volt and charge, 255 pN·nm/V at ten steps per turn (S).
  Against the log activity ratio it is k_BT/Θ per ion.
- **A worked ladder** (A = 6 k_BT, c = 10, b = 300/s, λ = 0): at γ = 0.001, 0.1 and 10 pN·nm·s/rad, ω = 188.0, 181.1 and
  3.92 rad/s, and the drag takes 0.5%, 46% and 99.7% of the drive. Stall is 39.3 pN·nm.

### 3.5 Options for the dynamics

| Option | Verdict |
| --- | --- |
| **Mean flux, rigid rotor, drag in the loop (recommended)** | Serves FR-61's chemical source and FR-62's viscous check. With a declared torque it is exact in expectation where concentrations and V are given; with drag, in the smooth-torque limit. One solve |
| Declared torque only | Cheaper by 0.75 to 1 day. FR-62's table and entropy identity hold, but no chemical rotor meets a drag |
| An elastic linkage (a load angle beside the step angle) | Adds a stored energy and a stiffness. It resolves the drag within a step. A later addition, for a load that needs it |
| A torque against angle, τ(θ) = −U′(θ) | Adds a stored energy U(θ) and its role, a torque that moves within a step (no step is exact), and a population's rotors no longer share one angle: the mean needs their distribution. FR-62's positions are energetically identical, so version 1 refuses it |
| Thermal noise in θ | A stochastic rotor. Not asked for; refused |
| Exact events of single rotors in an ionic cell | A charged exact-event operator. `integer_unit_population@1` refuses charged moves. Q4 |

## 4. Bookings and thermodynamics

### 4.1 What is booked

| Quantity | Rate | Field, and role |
| --- | --- | --- |
| Kinetic heat | −RT J X, at the loaded X | `cycle_dissipated_energy_pJ` (exists): heat |
| Drag heat | N_r γω² | `rotor_dissipated_energy_pJ`: heat, never decreasing |
| External work | N_r τ_x ω | `rotor_external_work_pJ`: work, signed; the declaration names its supplier |
| The population's work on its rotor | RT J w | `rotor_population_energy_pJ`: none, handed on inside the world |
| Free energy drawn | −RT J x: kinetic heat plus the population's work | read, not stored |

The angle is `rotor_angle_rad`. The speed and the population's torque are readouts. FR-61's "work the torque's source
supplies" is the external work, or the population's work for a chemical source. The load work delivered against a
constant opposing torque is minus the external work.

### 4.2 The identities

- **Per rotor:** population's work + external work = drag heat.
- **Per population:** free energy drawn = kinetic heat + its work.
- **Together, FR-62's entropy identity:** free energy drawn + external work = kinetic heat + drag heat = T × the entropy
  production. In the mean flux it holds at every state, not only on average. In exact events it holds on average in the
  entropy production, and per trajectory in the booked heat (§7).
- **Nothing runs for free.** −J X ≥ 0 for each mode and γω² ≥ 0. Every mode's X is linear in one set of potentials (the
  registry's μ°, the read ln c, ψ and the rotor's torque), so any combination of modes whose ions and steps both cancel
  has ΣX = 0 identically: Wegscheider's condition, slip included. One whose ions cancel but whose steps do not has ΣX
  equal to the torque's work alone. So the work delivered to an opposing agent never exceeds the free energy drawn.
  The angle has no energy, so a full turn returns the rotor and stores nothing.
- **Charge.** The step moves q charges across the patch's capacitor, as any charged cycle does. Each mode's charges sum
  to zero over its two ends (checked at parse), so the world's charge is conserved and the global-charge ledger holds
  it. Neutrality is not imposed on the two sides: the capacitor holds the difference, and V enters x.

### 4.3 The ledgers

- **`rotor_energy`** [rotor] (pJ): population's work + external work − drag heat. Rounding class. Its bound is
  2.5 ε k M, with M a running sum of the absolute increments, kept as state (a signed work can cancel), plus the
  solve's share, k_BT r|j| times §3.3's bound on |f| per rotor, summed over the steps (S). The angle and the works come
  from the solved speed, and the population's work from the solved load, so a wrong solve shows here.
- **`rotor_turns`** [turned rotor] (rad): θ − Θ × the booked cycles of the turning mode × 602,214,076/N_r. Rounding
  class. It holds the angle to the signed steps, so a slip mode cannot leak into it.
- **The shared energy ledger** gains the two heats and the external work by role, with no change to its class
  (truncation) or bound. It cannot guard one rotor:
  - its floor is 2e-8 pJ, which is 20 pN·nm, and it adds 2e-3 of the flows;
  - alone in a world, FR-61's 24 pN·nm is 1.2 times the floor, the mean-speed error (12 pN·nm) is 0.6 of it, and one
    step against 2 k_BT is 0.4 of it;
  - beside 1e-5 pJ of ionic flow, the flow term alone is as large as the floor.

  `species_reactions`' ENERGY_GUARD_STATEMENT is the precedent for stating this.
- **One ion is 1.66e-9 fmol.** A one-rotor world declares a material tolerance below that, or a missed ion transfer can
  hide in the material ledger. `rotor_turns` ties angle to cycles, and FR-50's closure ties cycles to one-way counts.

## 5. The declaration and its refusals

In the model, then in the experiment (invented values; −13.1 pN·nm at ten steps per turn is w = 2 at 298 K):

```json
"transporters": {
  "populations": [{"id": "motor", "host": "wall_0", "law": "ion_rotary_step@1", "orientation": {"N": "a"},
                   "capacity_fmol_s": 5e-6, "roles": {"ion": "Na"}, "held_rows": [], "one_way": true,
                   "parameters": {"steps_per_turn": 10, "load_share": 0.5, "voltage_share": 0.5}}],
  "rotors": [{"id": "shaft", "host": "wall_0", "count": 1, "turned_by": "motor",
              "external_source": "tweezer", "drag": {"value": 20.0, "per": "Hz"}}]}
```
```json
"rotor_controls": [{"rotor_id": "shaft", "torque": [{"time": 0.0, "torque_pN_nm": -13.1}]}]
```

- **Who supplies the torque.** `turned_by` names a population, whose law's moved rows are the ion or fuel current that
  closes its energy balance; `external_source` names an agent. At least one is given, and a torque schedule needs the
  second.
- **The drag's convention is required,** `per: "Hz"` (torque per revolution per second) or `per: "rad_per_s"`. The
  conversion by 2π is made once, at parse.
- **Schedules** are the kind's, with the signed-value parser that exists. `control_domain` admits a signed torque, and
  keeps availability in [0, 1] and lock in {0, 1}. Breakpoints lie on the clock's grid. The registered judge checks
  their count, order, time, kind and value (D339).
- **Every new field declares its axes, host and partition role** (angle and energies: history).

**Refused, each with its reason:**
- a drag that is negative, not finite, or zero on a free rotor; no convention; a rotor with no supplier of torque;
- a rotor turned by two populations, a population turning two rotors, one with two turning modes or none, or a law
  whose form declares no rotation;
- `diagram` and `net_flow` forms, and a monomial affinity share above 1 (their load would need a per-edge split);
- a load share outside [0, 1] or not declared; steps per turn that is not a positive integer; a count that is not
  positive;
- rotors beside an operator that opens, closes or retires slots, as FR-50's records are, until their lifecycle is
  covered;
- an entry in version 1's keys turning a rotor, and any torque that depends on the angle (no key exists);
- |X| above 80 at a stage, as today, at the loaded X.

## 6. Beside the rest of the engine

| Beside | What happens |
| --- | --- |
| Membrane, other cycles, pumps, channels | The population is one more charged route on its patch: field, current and stage rule as today. A rotor adds no read of them |
| Volume (water, lumens) | x reads the stage's concentrations at the current volume, as every population. A rotor reads no volume |
| Binding closures, proton buffers | As its law's form declares, unchanged |
| Labels (FR-42) | A crossing ion is carried by J⁺ and J⁻ at the loaded X, one reverse transfer per backward step. At stall the net is zero and the label still crosses at J⁺ |
| One-way records (FR-50), current (FR-34) | Unchanged. They read the same evaluation |
| Restart | Angle, works and the ledger's scale are state, so a restart is bitwise |
| Heat bookings | The kind already admits `trapezoid_nonnegative@1`, which keeps the drag heat non-negative where a speed falls fast |
| RK4 | Kinds are refused under RK4 already |
| Worlds without a rotor | Their structure entry, fields, programs and fingerprints are unchanged (the pattern of FR-50's records) |

## 7. The discrete check, and the first reading's three questions

**Does the existing-reactions benchmark parse today? Yes, and it runs** (`cells.assembly_lineages@2`,
`cells.stochastic_mass_action@1`, `probe_register`). The register's three states are finite pool species sharing one
molecule, started in each state in turn. Each step is state_i + I_hi + L_lo → state_i+1 + I_lo + L_hi, the three
reactants and three products that the family allows. I is the held ion pair, with a 3 k_BT difference. L is a held pair
standing in for the load, with a difference of w.
- **Counts:** the ion and load-pair supplies equal the net steps in every one of 64 lanes, exactly. The angle is
  2π/3 times the signed steps. Both one-way counts are kept per channel.
- **Books:** the reservoir work equals (3 − w) times the net steps exactly, and the heat equals it within 7.1e-15 k_BT.
- **Statistics** (512 lanes; at a constant rate the one-way counts are Poisson and the net count is their difference):
  net, forward and reverse counts pass `agreement.py`'s mean and spread tests at w = 2 and 3 (largest |z| 1.4), with
  ln(n⁺/n⁻) = 0.987 ± 0.010 and −0.011 ± 0.010, against 1 and 0.
- **Finite inventories also parse and run:** ions counted in the pool and the lumen, with the load pair held. One run of
  48,521 events ended at ln(pool/lumen) = 0.954, against the load of 1.0.
- **The capacitor is not expressible.** The family has no charge, valence or voltage (a species with a `valence` is
  refused at parse). `integer_unit_population@1`, the composite's exact-event operator, refuses a charged moved
  species. Q4 names both.

**Which side of the "no physics in validation" line is the host-side angle?** An unwrapped sum of signed engine counts
is a readout, so it may stay in `validation/`. Drag times ω² over residence times is physics, so it belongs in the
engine, with validation's copy as the independent check (FR-52's split). The load pair is a reference device: it has
no torque.

**Is there a host law for the force-table readout? No.** Nothing in `src` outside legacy reads a force or a table of
one (searched for force tables, catch bonds, engaged units and interpolated rates; only the observers interpolate).
The readout belongs with the first rate law that reads a measured table, so it is logged as waiting (Q6), not
designed here.

**Two representations, no switch.** The mean flux and the exact events are compared in `validation/`. No law declares
that it represents another: those fields are reserved (D175, B8), and this note does not open them. FR-13's tagged
individuals would give single-rotor dwell times from the same one-way rates. They are not designed here.

## 8. Acceptance, readout classes and plants

**Readout classes**

| Class | Readouts |
| --- | --- |
| **Exact** | A locked rotor's angle and works. A rotorless world's programs. The host evaluation's fluxes at zero torque and zero drag. A restart. The register's supplies against its net steps |
| **Rounding bound, derived** | A free rotor's angle, speed, work and dissipation. J⁺/J⁻ against e^(A−w). The loop's root. Both ledgers |
| **Order window (p = 2)** | Finite pools with the capacitor, and the drag heat and works over time (ARS(2,2,2)) |
| **Spread** (a fourth class; only exact events have it) | One-way and net counts. The entropy identity as an ensemble mean |

**Ensemble size (S).** For m lanes with mean one-way counts u and v, the standard error of ln(n⁺/n⁻) is
√(1/(mu) + 1/(mv)). For a load error of 0.05 k_BT to stand ten errors out, m uv/(u + v) ≥ 40,000: at w = 3, 2,048 lanes
of 40 events each way. The probe's 512 lanes see 0.1 k_BT at ten. The identity's ensemble mean has the error
|3 − w|√((u + v)/m) k_BT, and at stall both sides are exactly zero. `agreement.py` passes at |z| ≤ 4.5 and fails
above 6.

**FR-61, a free rotor** (exact or rounding): 12 pN·nm for 0.5 s at 3 pN·nm·s/rad gives 4 rad/s, 2 rad and 24 pN·nm;
twice the drag gives 2, 1 and 12; the reversed torque gives −4, −2 and +24; locked gives exact zeros; 0 then 12, 0.5 s
each, gives 2 rad, a mean speed of 2 rad/s and 24 pN·nm; 20 pN·nm/Hz at 5 Hz and 20/(2π) pN·nm·s/rad at 10π rad/s both
give 100 pN·nm and 200π per turn.

**FR-62:**
- the table: loads of 2, 3 and 4 k_BT at a drive of 3 give J⁺/J⁻ = e, 1 and e⁻¹, and forward, zero and reversed
  currents. It is run for a neutral ion, and for a charged one with the drive as voltage, as a log ratio, and as both,
  and at λ = 0, ½ and 1;
- the stall torque's slope against V and against ln of the ratio; the loop against the closed form (λ = 0) and a
  50-digit root (λ = ½ and 1) over the ladder of §3.4;
- reversing the voltage and the log ratio reverses the rotation, and the drag heat stays positive. The sizes are not
  equal unless the law's kinetics are symmetric;
- a torque switching between two levels at the register's saved event times (moved to the grid): the engine's drag
  heat equals the host's sum of τ²t/γ over the residences, and the mean-speed shortcut fails;
- the labelled ion at stall crosses at J⁺ each way, with no net (the hook, host side);
- the same load as a torque and as a held neutral pair (option E, a test-only law): the fluxes agree to rounding;
- one compiled composite world: a rotary population beside a K⁺ leak, a finite pool, a drag, and a torque and lock
  schedule. Every ledger closes, and a restart at a breakpoint is bitwise.

In the mean flux J⁺/J⁻ = e^(−X) holds by construction, so the table's teeth are its plants. The independent evidence is
the register, and the code-blind references.

**Plants, and the check that sees each** (unit: pN·nm where energy; M = 48 pN·nm and 512 steps give a `rotor_energy`
bound of 1.4e-11)

| Plant | Caught by | Size |
| --- | --- | --- |
| Load work not booked | `rotor_energy` | 24 against 1.4e-11. The shared energy ledger: 1.2 of its floor alone, unseen beside ions |
| Load's sign flipped in x | The table: J⁺/J⁻ = 148, 403 and 1097, not e, 1, e⁻¹. `rotor_energy`: 2W | Factors of 55 to 3000 |
| Uncoupled slip not counted (angle read from the ions) | `rotor_turns` and the stall row, with a planted test law that has a 5% slip mode (the first law is tightly coupled) | 0.048 steps/s at stall, where the truth is 0; 7.5% too far at w = 2 |
| Broken affinity (no load in the reverse rate) | The table: 20.1 at every load. At w = 3 a current of 0.95b where it is 0. At w = 4, J X = +0.95b: the kind's guard refuses the stage | – |
| Mean-speed shortcut | FR-61's variable-torque row and `rotor_energy` | 12 against 24; 0.6 of the shared floor, so unseen there |
| 2π missed | FR-61's units row | 628.3 for 100; 5 for 31.4 rad/s |
| Reverse ion not counted | The register: an exact integer mismatch. In @3 the stall row, and the local material ledger | Every lane with a backward step; a current of J⁺ where it is 0 |
| Per-rotor and per-fmol confused | `rotor_turns`, and any closed-form row | 6.0e8 |
| Drag torque lagged one stage | The loop's residual and the order window | First order |

## 9. Registered comparison, IDs

**One small registered protocol for both requests** (D187, rule 6: a claim keeps its independent reference, its planted
control and one registered judged run). Its purpose is one concrete risk: the signs, the 2π and the per-rotor unit are
conventions that an author's own tests would share.
- **Code-blind references** from §3 to §5 alone, at 50 digits: the closed forms, and the ODEs of finite pools,
  capacitor, drag and schedules.
- **Arms:** the free rotor; the table; the drag ladder; a composite world with finite pools; the register.
- FR-61's closed-form rows ride along, at no extra cost.

**IDs after the rename:** one law, `cells.cycle.ion_rotary_step@1`, on the interface `cells.cycle_law@1` and in the
existing family `cycle`. No new interface and no new family word. `cells.kind.transporter@1` keeps its ID: a rotor is a
declaration with no ID, as FR-64's shift is. No registered law is edited. The cycle form's optional `rotation` shows
as null in the manifest's `fields` of every form that has none.

## 10. Cost and order (S)

| | Agent-days |
| --- | --- |
| The law-side module, the form's rotation, the law | 0.5–0.75 |
| The rotor axis: parse, layout, state, schedule, readouts, view, refusals | 1–1.25 |
| Bookings and the two ledgers | 0.5–0.75 |
| Drag in the loop (the solve and the slopes) | 0.75–1 |
| Rows, plants, one compiled world, restart | 0.75–1 |
| The protocol, code-blind references, judge and the register's arm | 1.25–1.75 |
| Documents (the law's page, the kind's page, MODULE_SYSTEM's row, the index) and the gate | 0.25–0.5 |
| **In all** | **5–7** |

Without the drag in the loop: 4.25–6. FR-61's free rotor alone: about 1.75–2.25.

- **D224:** one new tier-2 file of about 45 s: about 15 s of host rows (parse and bind) and one compiled world, about
  30 s (FR-50's transporter row takes 28.9 s). Its reason: the first rotor axis and the first built-in ledger run
  compiled. The register's ensembles run in the protocol only: at 512 lanes the first arm took 55 s with its compile
  and the second 6 s. One world joins G1's and crossrev's sets (D187, rule 2). The alternative to a new file is rows in
  `test_cycle_kind_runs.py` (25.5 s, about 70 s with them, under the 90 s cap): the lead chooses.
- **Order:** after the rename, and after the high items, as D365 says. If FR-53's ledger sum lands first, both ledgers
  take its classes.
- **The build's first step** is the empty-population case: a declaration with rotors and no population must run every
  hook on zero-length arrays. If it cannot, Q2 (b) is the fallback for the free rotor.

## 11. What is not claimed

- **Single-molecule mechanics:** no thermal motion of θ, no step-resolved drag or linkage, no dwell-time or step
  statistics in @3, and no torque against angle.
- **Any machine's parameters, torque-speed curve, efficiency, stoichiometry or copy number.** The worked numbers are
  invented. No biological source was read.
- **The split of heat between the step and the drag,** and one-way counts under drag, beyond this model's terms (§3.3).
- **A finite low-count closure:** the mean flux of finite pools is the large-number limit (feedback errors of order
  1/N, S).
- **Momentum or reaction torque:** the mount and the cell do not turn. No inertia, and no hydrodynamics between rotors.
- **Several units on one rotor, a measured force table, or a linear motor.** The same form would serve a displacement
  and a force, but nothing here declares one.

## 12. Questions for the user

**Q1. The mechanical ledger** (rule (a), §1).
- (a) The cycle kind declares two own ledgers through the hook that exists; heat and external work also fold into the
  energy ledger by role. No momentum ledger. MODULE_SYSTEM's row is corrected.
- (b) Only the shared energy ledger. It cannot see one rotor (§4.3).
- (c) A torque or momentum ledger beside the ten. Nothing it would check is conserved here.
- **Recommended: (a).**

**Q2. Where a rotor lives** (§2).
- (a) A rotor axis in the cycle kind, one owner and one ledger.
- (b) A block on the population, and a second small kind for FR-61's free rotor.
- (c) A new kind with a new door in the core.
- **Recommended: (a).** The load is part of the affinity, and the affinity is the cycle kind's.

**Q3. Drag on a chemical rotor in the first build** (§3.3).
- (a) Yes: the scalar solve, in the smooth-torque limit (+0.75–1 day).
- (b) Declared torque only for chemical rotors; drag on free rotors only.
- (c) An elastic linkage instead. It adds a state and a stiffness; about 2 days more (S).
- **Recommended: (a).** Without it FR-61's chemical source meets no drag, and FR-62's viscous check has no chemical
  drive.

**Q4. How discrete.**
- (a) The mean flux in the engine, with the exact-event register as the discrete check, no engine change. The
  capacitor-at-each-event form of FR-62 is logged as waiting.
- (b) Also a capacitor in the exact-event family: one `cells.free_energy_term@1` law (charge and voltage in F), so
  finite inventories and the capacitor's charge change at each event. About 1.5 to 2.5 days with its references (S).
- (c) Exact events of charged single rotors in an ionic cell. A new operator with a field solve at each event, its own
  note, about 6 to 9 days (S).
- **Recommended: (a) now,** and (b) if the user wants FR-62's finite-reservoir form on its own terms.

**Q5. A registered comparison.**
- (a) One small protocol covering both requests (§9).
- (b) Tests only. D187's rule 6 asks for one registered judged run per claim.
- **Recommended: (a).**

**Q6. The force-table readout** (FR-62's calibration range).
- (a) Log it as waiting for the first rate law that reads a measured table, with that law's request.
- (b) Design it now. No host law exists to carry it (§7).
- **Recommended: (a).**

**For the lead:** λ is declared with no default; `count` is one per entity and one unit turns each rotor; rotors are
refused beside slot changers in version 1.
