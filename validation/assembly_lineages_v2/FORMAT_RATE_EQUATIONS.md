# The deterministic representation's records (`cells.assembly_representation.rate_equations@1`)

OL6 (D304); the design is docs/OL6_DETERMINISTIC_REPRESENTATION_DESIGN.md (tag
`ol6-design-note-2026-11-22`). A definition chooses this representation with
`execution.representation`; the world, its id and its laws are the same as for exact events.

## The definition

```json
"execution": {
  "backend": "cpu", "precision": "float64", "mode": "single_lineage",
  "stream": {"seed": 1, "environment": 0, "lineage": 0, "branch": 0},
  "representation": {
    "id": "cells.assembly_representation.rate_equations@1",
    "envelope": {"min_count": 1000, "provenance": "..."},
    "integrator": {"id": "cells.solver.rosenbrock_rodas4_dense@1", "rtol": 1e-8, "atol_count": 1e-3,
                   "step_limit": 1000000}
  }
}
```

- `molecule_capacity`, `chunk_events` and `unroll` do not apply, and are refused.
- `mode` is `single_lineage` or `population` (a world with a `cells.population.shared_pool@1` block of at most
  64 slots), as the world's population block says.
- The experiment block is the exact run's. `event_limit` and `row_every_events` are stated as not
  applicable in the record; `trace`, `uniforms` and `diagnostic` are refused when true.
- Slices S1 to S3 run OL1's laws, the bilayer geometry, the osmotic lumen, lysis, the shared
  pool, shear fission, serial transfer, the pore law's clock (`cells.assembly_hazard.pore_nucleation@1`) and held
  tensions (`cells.operator.tension_hold@1`).
- **FR-47 (D323)** runs FR-21's prescribed shell (`cells.assembly_geometry.prescribed_shell@1`, its
  `cells.reaction.shell_permeation@1` and its `cells.rate_factor.gate_factor@1`), with FR-48's lumen potential, and in a
  shell's world FR-20's replacement and FR-35's withdrawal (its mean) and E2. Refused by name in
  version 1, each until a qualification covers it: a replacement, a withdrawal or the gate factor
  outside a shell's world, site binding in a shell's world, a gate driven by anything but its own
  forms (bound states included) and FR-46's inner face.
- **Their status:** qualified: FR-47's independent check passed at its registered tag (D373) (the registered
  protocol, tag `fr47-shell-exchange-registered-2026-11-24`). A run whose world uses one of them
  records it in `representation.qualification`.
- **E2, true zeros at first-order places** (a shell's world). A finite dilute place that every step
  reading it reads at first order (at most one finite molecule a side, by no excess term), and that
  some founder holds below `min_count` or a declared wash acts on, is outside the envelope: each
  step reading it takes the difference form, J = a⁺ − a⁻, each direction its law's at the place's
  count 1 times that count. A step that starts with an E2 place at or below 0 books its heat by
  the closure identity, Q1 = Q0 + (W1 − W0) − (F_cont(y1) − F_cont(y0)), and its heat leaves that
  step's error control. A step result with an E2 place below −10·atol_count is rejected and
  retried at h/4, or the run stops `stalled`. The rows may hold such a place slightly below 0, at
  least −10·atol_count.
- **A known limit (24 November 2026).** A small E2 world at a loose atol_count can fail its own
  ledger: after a zero start Q is integrated to atol_count, but the ledger's tolerance, 100·rtol·max(1,
  |Q| + |W| + events) + 64 eps, has no atol term (shell_interior's lumen shell in (d), 12 tracers,
  rtol 1e-10, atol_count 1e-6: residual 1.12e-7 kT against 4.87e-8; FR-47's registered worlds
  close); an atol term from atol_count is a logged follow-up after Protocol D's re-registration.
- **The pore law's tension** is a hold's (the experiment's `tension_holds`, with tension_hold's
  cross-checks as for exact events) or, with no hold, the osmotic lumen's (σ from F, which needs
  σ_max ≤ σ_β/4). Under a hold, a step that changes a membrane place's count is refused (T2); with
  σ from F such steps are admitted, which exact events refuse until the clock moves onto the
  device (OL6 S4).
- **The clock's bound** (D309, which replaced the absolute 1e-10 of the note's §3.5). Each
  accepted step's embedded estimate U^H of a vesicle's clock error is at most 1e-10 + 2e-3 |ΔH|,
  ΔH that step's own increment of the vesicle's clock H, or the run is refused. The absolute part
  governs the steps before the clock is live (ΔH near 0). By the estimate, the relative part
  bounds a crossing time's relative error by about 2e-3 while the clock's rate rises (D309; S3
  measured the estimate overstating the actual error about 200-fold). H is out of step
  selection, so a world whose rate is very sensitive to its state (σ from F near the lumen's
  kink) still needs tight tolerances: rtol 1e-12 with atol_count 1e-9 in the slice's own test
  world and in Protocol D's vesicle worlds.

## The permeating lumen (FR-39 Phase B, landing 1)

docs/VESICLE_PORES_PHASE_B_LAWS.md (tag `fr39-phase-b-laws-2026-11-28`; D430, D432). A world with a
bilayer geometry declares `lumen_volume: permeating` and its `mechanics`, a list of two laws of
`cells.assembly_mechanics@1`, in this order:

```json
"mechanics": [
  {"law": "cells.assembly_mechanics.permeating_lumen@1",
   "outside_osmolarity_mM": {"value": 151.0, "provenance": "..."},
   "hydraulic_permeability_m_per_Pa_s": {"value": 2.551e-13, "provenance": "..."},
   "founder_reduced_volume": {"value": 1.0, "provenance": "..."}},
  {"law": "cells.assembly_mechanics.area_elasticity@1",
   "area_modulus_N_per_m": {"value": 0.140, "provenance": "..."}}
]
```

- **The state.** Each slot's lumen volume V is a coordinate, carried as x = ρ0·V (ρ0 = N_A·c0 per
  m³), starting at V₀ = v₀·V_sph(A_ref) for every founder vesicle. The lumen declares no `volume_L`,
  the geometry declares `sigma_max_N_per_m`, and `cells.free_energy.osmotic_lumen@1` is refused (c_ext
  is the permeating lumen's). A founder may declare counts up to 2⁵³ in such a world (every
  integer to 2⁵³ is exact in float64, the representation's real counts), against 2³¹ − 1 elsewhere:
  R1's 10 µm vesicle holds about 3.7·10⁹ lipids and 5·10¹¹ lumen molecules.
- **The laws.** F_cont adds each living vesicle's F_lumen = −N_L ln x + (c_ext/c0)·x and F_el =
  ½·K·A_ref·max(0, α)²/k_BT, α = A_proj/A_ref − 1, A_proj = 4πR² of the sphere of V. Water flows by
  the water operator's flux law in its one home (`numerics/osmotic_water.hydraulic_flow`), J_w =
  A_proj·L_p·(Δπ − 2σ/R), and its heat J_w·(Δπ − 2σ/R)/k_BT joins Q. σ = K·max(0, α) is the pore
  law's tension (FORMAT_PORES.md) and σ_max's.
- **The crossings:** α = 0 (either way, a restart: σ's slope jumps), σ = σ_max (lysis, cause
  `threshold`), and the laws' domains, α = α_max = 0.05 (`strain`) and Σ c_in = 0.25 M (`dilute`),
  each a stop with status `outside_domain` (its `stop_reason` the guard). A step result with
  V ≤ 0 is retried at h/4.
- **The operators.** A lysis releases V to the bath with the molecules. A shear's admission reads
  v = V/V_sph(A_ref) (v ≤ k^(−1/2)), and its mean split gives each daughter V/k, the last the
  complement; a single lineage's other daughters take their V to the sink.
- **Refused by name in version 1:** exact events (D287), a hold, a serial transfer (it would
  change the bath under the held c_ext), a prescribed shell, FR-56's thermal rows, a lumen step
  with two lumen reactants or a membrane-locus step with one (the lumen's kinetics read X = 1, as
  under the osmotic lumen), a founder beyond σ_max, α_max or 0.25 M, an empty lumen, and the
  mechanics under any other lumen token. FR-60's schedule kind, a size division, FR-47's washes and
  E2, and the event-level readouts stay refused by their own names.
- **Each vesicle's opening** (pore worlds; the lead's note of 29 November 2026).
  `representation.statistics.pores.vesicles` lists, in draw order, each vesicle's `key`,
  `counter` (0 in landing 1), `threshold_E`, `drawn_s`, `fate` (`opened` at its pore's opening,
  `lysed` at σ_max, `split` at a shear, or `alive` at the run's end), `time_s` and `clock_H` then.
  A σ_max lysis records `threshold_E` and `clock_H` too, and a split its parent's
  `parent_threshold_E` and `parent_clock_H`. The opening times are the located crossings H = E,
  not the observation grid.
- **The pore clock's margin.** H stays out of step selection (S3), so a pore world takes exactly
  its pore-free twin's steps until its opening. Water's own time scale sets long steps while k_v
  e-folds within a fraction of a second near an opening, so R1's swelling with the pore law needs
  rtol 1e-13, the floor of the representation's range: at 1e-12 D309's bound refused a development
  run at 3.27 s, at 1e-13 its largest fraction of the bound was 0.18. The floor leaves no finer
  rtol: D309's bound is what guards it, and a world that would need more margin is refused by it,
  naming its cause (`largest_clock_error_fraction` records the margin used).

## The pore's episode (FR-39 Phase B, landing 2)

docs/VESICLE_PORES_PHASE_B_LAWS.md §5.3 and §6-§10 with its amendments 1-5 (tags
`fr39-phase-b-laws-amendment-{1..5}-2026-11-29`). A permeating pore world may add a third
mechanics law, after the other two:

```json
{"law": "cells.assembly_mechanics.pore_episode@1",
 "aqueous_friction_C": {"value": 8.085, "provenance": "..."},
 "solvent_viscosity_Pa_s": {"value": 1.069e-3, "provenance": "..."},
 "membrane_thickness_m": {"value": 3e-9, "provenance": "..."},
 "reseal_radius_m": {"value": 5e-9, "provenance": "..."},
 "liquid_density_kg_per_m3": {"value": 1024.0, "provenance": "..."},
 "reynolds_max": {"value": 1.0, "provenance": "..."},
 "diffusivity_m2_per_s": {"S": {"value": 5.04e-10, "provenance": "..."}, "...": "..."}}
```

- **What it needs** (refused by name otherwise): the pore law (its Γ and η_m(T) are the episode's
  line tension and membrane friction), every lumen place finite with its species' bath place held
  at c_out > 0, one D_s for each lumen species and none other, every value positive, and r_min
  below each founder's R/2. c_ext ≥ Σ_s c_s,out follows from §0.2c rule 6.
- **No refusal reads the free-energy terms** (the lead's ruling of 29 November 2026). The
  convective heat's form is the ideal lumen's, and no term of the family can read the lumen beside
  the permeating lumen: regular mixing reads the membrane, the osmotic lumen's term is refused
  under `permeating`, and a lumen potential is refused outside a prescribed shell. So a refusal of
  excess terms, as first designed, would reach no world but would bar membrane mixing. The world's
  own check (`episode`, below) guards the ideal form instead: a term that made the lumen nonideal
  fails its heat identity, as a test-only planted lumen term shows.
- **The state.** Each slot adds an episode block (`rate_equations.EPISODE`): r/r_min, the pore's
  radius over the reseal radius (0 while closed; controlled at absolute tolerance rtol, so r at
  rtol·r_min, amendment 2's scale), then the slot's quadratures, cumulative and out of step control:
  ρ0·∫Q, ρ0·∫J_w, the heat of the water, the friction, the convection and the diffusion, and each
  lumen place's leaked count by convection, then by diffusion. Whether a slot's pore is open is a
  flag of the compiled step, as `alive` is.
- **While a pore is open:** A_proj = 4πR² − πr², with α, σ, the water and the potentials read there;
  F_cont adds the edge 2πrΓ/k_BT; (2η_m + Cη_s·r)·dr/dt = σr − Γ; dV/dt = J_w − Q, Q =
  r³·(2σ/R)/(3η_s); each lumen species leaves by Q·c_in and G_D(r)·D_s·(c_in − c_out) to its held
  bath place, with that place's reservoir work, −μ_bath per molecule; the friction's, convection's
  (amendment 2's general form, its c_ext − Σ c_out term included) and diffusion's heats join Q.
  H is frozen at E_k exactly, and the step control's error estimate of an open pore's clock is not
  read.
- **The crossings,** besides landing 1's: `opening` (H − E_k of a closed vesicle, upward), the event
  that starts the episode in place of the rupture; `reseal` (r/r_min − 1, downward, searched only
  after the pore has been above r_min: armed by the upward crossing, or at the start if r_0 ≥
  r_min); `turnback` (r/r_0 − 1, downward, before arming: `outside_domain`); `terminal` (r/(R/2) −
  1, upward: the burst); `reynolds` (Re/Re_max − 1, upward: `outside_domain`). Openings and reseals
  restart the integration with a fresh first step. Ties among the events (opening, reseal, burst,
  σ_max, rupture) and an event at a stop are refused.
- **The extrema** (G20): the radius's maximum (σr/Γ − 1, the sign of dr/dt), the largest Re and the
  largest r/R (their time derivatives along the flow, `slopes`), each located as the root from + to
  − on the dense output by the crossing method (the 10 samples, the Illinois method, one re-step
  for the state there); none stops or restarts the integration. An extremum at an episode's start
  or end is recorded there.
- **The bookings,** each at its own event: at the opening q_open = −ΔF_open = ln(A_ref·n_s) −
  σ_β/σ_open and q_settle = −(F_cont(r_0) − [F_cont(closed) + ΔF_open]), in its exact local form
  πσ(r_0 − r_c)²/k_BT − ln(A_ref·n_s) − Kπ²r_0⁴/(2A_ref·k_BT) (F_cont is about 4 × 10¹¹ k_BT in
  R1, so a difference of it would round far above F6's 64 ε band); at the reseal q_reseal =
  −(F_cont(closed) − F_cont(r)) at the engine's own located r, its elastic part in the local form
  ½Kπr²(α_closed + α_r)/k_BT; a burst or a σ_max lysis releases the vesicle from its state, open
  or closed. The closure checks every booking against F_cont at every row.
- **A σ_max lysis while a pore is open** releases the vesicle from its open state, its edge
  included: the builder's reading, accepted by the lead (29 November 2026), of a case the sheet's
  §A1.7 does not cover ("the closed state for a σ_max lysis" is the case where the pore is closed).
- **The draws.** At each reseal the counter c ← c + 1, E_c+1 = −ln u(7, key, c + 1) and H ← 0.
- **Event rows** (amendment 3): `opening` (the state after the start, its bookings in), `peak` (the
  re-stepped state at the radius's maximum), `reseal`, and the episode's other end (`lysis` for a
  burst or a σ_max lysis, `outside_domain`), each at its own time.
- **The records.** `statistics.pores.episodes` holds one entry per episode: its `slot`, `key`,
  `counter` and `threshold_E`; `opening` (`time_s`, `clock_H` at the located crossing,
  `sigma_N_per_m`, `rate_per_s`, `area_m2` (A_ref), `log_site_density_per_m2` (ln n_s),
  `critical_radius_m`, `start_radius_m`, `opening_heat_kT`, `settle_heat_kT`, `delta_F_kT`,
  `volume_m3` and `counts`, every place's at full precision); `peak_radius_m` and `peak_time_s`,
  `largest_reynolds` and `largest_r_over_R` with their times, and `extrema` (each located one);
  `end` (`time_s`, `fate` of `resealed`, `ruptured`, `threshold`, `outside_domain`, `open at
  horizon` or the run's own stop, `radius_m`, `volume_m3`, `counts`); `duration_s`,
  `water_in_m3` and `pore_out_m3` over the episode; `leaked`, by lumen place, `convective`,
  `diffusive`, `count_change` and `other` (the change less both channels: any other law's part,
  0 to rounding in R1); `heat_kT` by channel (water, friction, convection, diffusion); and
  `reseal_heat_kT`. The events list adds each `opening` (as its record's) and each `reseal`
  (`radius_m`, `reseal_heat_kT`, `next_threshold_E`, `volume_m3`, `counts`); a lysis adds its
  `counter` and whether its pore was `open`. `statistics.pores.vesicles` holds one entry per
  threshold drawn, (key, counter) in draw order, with its fate (`opened`, `lysed` while pending,
  `split`, `alive` pending at the end, the horizon's included).
- **The books.** The volume book adds ∫Q: Σ V(t) + V released + ∫Q − Σ V(0) = ∫J_w at every row;
  the dissipation's margin adds each open pore's three channels. In an episode world both linear
  books hold to the sheet's amendment 5, §A5.1: at every row each book's relative residual is at
  most max(1e-12, ε·(4N + 2n_c)·S) (`rate_equations.rounding_tolerance`), ε = 2⁻⁵², N the run's
  accepted steps (`statistics.accepted`), S the book's components' largest total over its scale at
  the rows, n_c the terms of its total as the records give them. Each accepted step adds the
  method's six stage terms onto every component one at a time, each addition rounding by at most
  half an ulp of its partial sum; an episode takes about 5·10⁴ steps at rtol 1e-13, whose rounding
  passes a fixed 1e-12 within a few episodes (development runs: 3e-13 per episode in the volume,
  1.6e-13 in the moieties; R1-episode reached 1.01e-12 in the moieties at 300 s). The volume book's
  n_c, at the row with the most terms, is the living vesicles' count + 3 (each living vesicle's V,
  the volume released, ∫Q summed over the slots, ∫J_w), and its record adds `magnitude` (S), `terms`
  and `accepted_steps`; the moieties' record adds `by_moiety`, each moiety's
  `largest_relative_drift`, `magnitude`, `terms` (every pool place and every living vesicle's
  places, a single lineage's every place, each held place's supply and the sinks' loss) and
  `tolerance`, its bound; `closes` is each moiety's own verdict, and `smallest_bound` (in place of
  the fixed `tolerance`), the smallest of the moieties' bounds, is informational only. A2's judge
  forms every bound, for both books, from the records itself and never reads an engine tolerance
  field. Every other world keeps the fixed 1e-12 for both books (static dispatch), its records
  unchanged.
- **The world's own check** adds `episode`: at drawn open states about the founder, the radius law
  against −k_BT ∂F_cont/∂r, and the three channels' heats against the pore's flows' release of
  F_cont (Σ_s (μ_s − μ_bath,s)·J_s + ρ0·Q·∂F_cont/∂x − ∂F_cont/∂r·dr/dt) by differentiation, each to
  1e-9 of its terms' scale, and each channel ≥ 0.
- **Rows** in an episode world add `pore_radius_m` [K] (NaN while closed), `pore_counter` [K], and
  `accepted_steps` and `crossings`, the run's accepted steps and located crossings when the row is
  written (amendment 5, §A5.6's n and n_x, as differences between rows), both monotone: an event
  row's include its own crossing step, and a peak row's are the run's before its step (its side
  step's six roundings lie well inside §A5.6's per-step allowance); and `moiety_out` [by moiety,
  in `moieties.names`' order], each moiety's net loss to the sinks (§A5.1's out_m),
  and, cumulative over the slots, `pore_out_m3`, `friction_heat_kT`, `convection_heat_kT`,
  `diffusion_heat_kT` (inside `heat_kT` and `continuous_heat_kT`), `leaked_convective` and
  `leaked_diffusive` [by lumen place]. `pore_clock_H` holds E_k while a slot's pore is open.
- **A shear on a vesicle whose pore is open** is refused, outcome `refused_open_pore`.
- **The cost.** At rtol 1e-13, where R1's pore clock needs the representation's floor before an
  opening (landing 1's margin, above), an episode takes about 5·10⁴ steps (the escape near r_c,
  the growth, the closure and its fast end, each resolved at that rtol); at 1e-8 about 1.6·10³.

## run.json (`cells.rate_equations_run@1`)

| Key | Contents |
| --- | --- |
| `world`, `model`, `definition_sha256` | As for exact events: the world's id, `cells.model.assembly_lineages@2`, and the definition's fingerprint |
| `engine_models` | The world's laws and operators, and `representation: cells.assembly_representation.rate_equations@1` |
| `representation` | The declared envelope and integrator; `formulas`; `statuses`; `not_applicable`; and `statistics`: steps accepted and rejected, `restarts` (the lumen's kink), `crossings` (located roots), rtol, atol, the end time, `stop_reason` (`envelope` or `floor` for `outside_envelope`) and `schedule_draws` (Poisson gaps on domain 6, as exact). A run whose world uses FR-47's paths adds `qualification`: `status` ("qualified: FR-47's independent check passed at its registered tag (D373)"), `protocol` (the registered tag) and `paths` (of `shell`, `washes`, `e2` and `gate`) |
| `conventions` | The world's tokens, echoed |
| `laws` | Each law as an exact run states it (id, interface, formulas, provenance, test), plus its `limit_formulas`; a law with no limit kernel (the bilayer geometry) states the representation's rule for it |
| `status` | One of `complete`, `lysed`, `outside_envelope`, `stalled`, `step_limit`, `slots_full`; a permeating world adds `outside_domain`, and its `representation.statuses` lists it (the registered `STATUSES` are unchanged) |
| `events` | The vesicle-level events in order: each lysis (time, slot, key, cause, `at_birth`, σ and σ_max, what returned to each pool place, its heat and reservoir work; a pore's rupture, cause `pore`, also records the hold or null, σ, the area, k_v, `threshold_E`, `counter` 0, `clock_H` at the located crossing, `work_kT` (the hold's, 0 with σ from F), `opening_heat_kT` = −ΔF_open + w and `delta_F_kT`, and books its release from the open state, `release_heat_kT` = −(F_cont(after) − [F_cont(before) + ΔF_open]) + w_r with w_r as `release_reservoir_work_kT`: the two-part booking, whose ΔF_open cancels in the event's total (the laws sheet's amendment 2, §A2.3)); each fission attempt (time, schedule, k, slot, parent key and counts, outcome; for a split its daughters' keys and counts, the followed daughter or −1 in a population, their slots, the shear work, the sink, and each daughter's lysis at birth); each transfer (time, schedule, its domain-6 draws, kept and removed slots, sink and work); FR-47's washes: each replacement (time, schedule, `removed` and `supplied` by finite pool place, real, `sink_kT` and `work_kT`) and each withdrawal (time, schedule, `fraction`, `before`, `removed`, `remaining` and `supplied` by finite pool place, real; `pool_loss_kT` (the sink), `buffer_F_kT` (the schedule's work) and `mixing_heat_kT` (the event heat)) |
| `ledger` | At every row: `free_energy_kT` (F_cont with each living vesicle's closure cost), `residual_kT` (F_cont(n_t) − F_cont(n_0) − (W − Q − S)), `tolerance_kT`, and `closes`; a run whose ledger does not close is refused |
| `moieties` | The moiety names, the largest relative drift of Σ_finite m·n − Σ_held m·supplied plus what left with the sinks (net of a transfer's fresh pool), its tolerance (`1e-12`; in an episode world, `smallest_bound`, `accepted_steps`, and per-moiety `by_moiety` rounding bounds per amendment 5 §A5.1) and `closes` |
| `dissipation` | The smallest per-step margin of −J_r ΔF_r at the accepted states, its tolerance and `holds` |
| `check` | The limit's check: the generic verdict (six probes, items 1 to 3 and parity's fitted orders) and the world's own items 1 to 3; in a shell's world also `parity` with the exact kernel's rates, and in an E2 world `e2_linearity` (each direction's linear form against its law's direction, ln units) |
| `rows` | The row count, their kinds and the world's place names |
| `pores` | Pore worlds only: the exact run's block (pore_clock.block: the law, its parameters, units and derived constants, the ruptures and the lyses counted by cause), with `reads` stating this representation's event fields |
| `tension_hold` | Worlds with a hold only: each hold with its interval and payer, as for exact events |
| `mechanics` | Permeating worlds only (FR-39 Phase B): each mechanics law's declared values, their units, the derived constants (ρ0, c_ext/c0, k_BT, σ_max, v₀), the domains (α_max, the dilute bound) and `volume`, the volume book: Σ V(t) + V released − Σ V(0) = ∫J_w dt at every row, its largest gap relative to max(1, Σ x(0)) against 1e-12 (in an episode world its rounding tolerance, below) and `closes` (a run whose volume book does not close is refused); the book also holds `founder_volume_m3`, each founder's V₀ = v₀·A_ref^(3/2)/(6√π) in founder order, exactly (the start row's V is x₀/ρ0, within two roundings of it). `representation.formulas` adds `permeating`; each lysis records `volume_released_m3`, V at the event, and `counts`, every place's count at the event before the release, in the world's place order, at full precision (a rupture's opening state, amendment 2's §A2.1); each split records `parent_volume_m3` and `daughter_volumes_m3`; the world's own check adds `drive`, `drive_difference` and `water_margin` (the drive against −k_BT ∂F_cont/∂V by differentiation and by differences, and J_w·drive ≥ 0, at states on both sides of α = 0) |

In `representation.statistics`, a pore world adds `pores`: each threshold draw (key, counter, u, E,
the time drawn: a founder at 0, a daughter at its birth), the largest embedded estimate of the
clock's error (`largest_clock_error`), the largest fraction of its bound used
(`largest_clock_error_fraction`, |U^H|/(1e-10 + 2e-3 |ΔH|), at most 1 in a run that was not
refused), and the bound's two parts (`clock_error_bound`, 1e-10, and `clock_error_relative`,
2e-3). The world's own check adds `pore`: the traced rate against the law's
host form at the founders' areas and tensions. An E2 world adds `e2`: its places, the steps that
started at a zero (`zero_starts`, their heat booked by closure), the step results rejected below
zero (`below_zero_rejections`) and that bound (`below_zero_bound`, −10·atol_count). FR-47's
formulas (`shell`, `washes`, `e2`) join `representation.formulas` only in the runs whose world
uses them.

## rows.npz

| Array | Shape | Contents |
| --- | --- | --- |
| `row_kind` | [K] | `start`, `observed`, `end`, `outside_envelope`, `lysis`, `shear`, `transfer`, `replacement`, `withdrawal`, `slots_full`, in a permeating world `outside_domain`, and in an episode world `opening`, `peak`, `reseal` |
| `row_time_s` | [K] | The row's time (s) |
| `counts` | [K, P] | Single lineage: every place's count, real, in place order (held places 0) |
| `pool_counts`, `slot_counts` | [K, P], [K, S, P] | Population: the pool's places, and each slot's vesicle places (0 elsewhere and in an empty slot) |
| `alive`, `keys` | [K, S] | Each slot's living vesicle and its carrier key (−1 when empty); S = 1 in a single lineage |
| `supplied` | [K, P] | Each held place's net supply, real |
| `heat_kT` | [K] | Q, cumulative: the continuous heat plus the events' (k_BT) |
| `work_kT` | [K] | W summed over payers: the reservoir's (continuous and at releases), the shear's, the transfers' and washes' (their schedules' work) and the holds' |
| `continuous_heat_kT`, `reservoir_work_kT`, `shear_work_kT`, `transfer_work_kT`, `sink_kT` | [K] | The parts, cumulative; `transfer_work_kT` holds the washes' work too, and `heat_kT` the withdrawals' mixing heat |
| `pore_clock_H` | [K, S] | Pore worlds only: each slot's clock H (0 in an empty slot and after rupture; held at E_k while an episode pore is open, reset to 0 at reseal) |
| `tension_hold_work_kT` | [K, holds] | Worlds with a hold only: each hold's work, cumulative (paid by `source:tension_hold/<index>`); `work_kT` includes it |
| `volume_m3`, `radius_m`, `projected_area_m2`, `dilation`, `tension_N_per_m` | [K, S] | Permeating worlds only: each slot's V, R = (3V/(4π))^(1/3), A_proj = 4πR² (− πr² while a pore is open), α = A_proj/A_ref − 1 and σ = K·max(0, α) (0 in an empty slot) |
| `water_heat_kT`, `water_in_m3`, `volume_released_m3` | [K] | Permeating worlds only, cumulative: the water channel's heat (inside `heat_kT` and `continuous_heat_kT`), ∫J_w dt from the bath, and the volume released at lyses and with a single lineage's sunk daughters |
