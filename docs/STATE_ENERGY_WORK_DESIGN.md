# Work at a scheduled change of a state's energy (FR-60): design note

**Status: a design, written 25 November 2026 at main 0767867f on branch `fr60-design`; answered 28 November 2026 (D430,
§13) and built on branch `fr60-build`.** Integration would grant no acceptance (D143). **S** marks this note's own
reading or derivation. Paths and IDs are today's, except the new piece's, which takes the rename's form (D345, D346,
D371): the build comes after the rename.

**The request** (FR-60 in [FEATURE_REQUESTS.md](FEATURE_REQUESTS.md); normal priority, the user, D365). An outside
controller changes a molecular state's energy at a declared time while every molecule stays in place. The work it
supplies is the new state free energy less the old, at the same counts. It stays apart from chemical exchange, and from
the heat of the relaxation that follows.

**Engine models it would run:** `cells.assembly_lineages@2` in exact events, with `cells.stochastic_mass_action@1`,
`cells.ideal_mixing@1`, `cells.shell_permeation@1`, `cells.prescribed_shell@1`, `cells.shared_pool@1` and
`cells.pool_withdrawal@1`, and one new operator, `cells.operator.potential_change@1`.

**The numbers** come from probes 1 to 8 (§12): closed forms, main's kernel on the host, and two small compiled worlds in
scratch drivers. None is a registered result.

**Words.** A *place* is a species in a phase (`B@pool`): the request's state. A *change* is one scheduled change, and a
*segment* the time between two. No new name says "level", which the records use for a kind of array and D304 for detail.
§0.2d and §2.1, where cited alone, are ORIGIN_OF_LIFE_ENGINE_DESIGN.md's.

## 0. Summary

| | |
| --- | --- |
| **Today** | No schedule can move a place's potential, so no level change exists to be booked. The one booking of this kind is mechanical: the vertex model's `control_work` (§1) |
| **The form** | An external potential u, in k_BT per molecule, at each finite place. The experiment's schedule declares it, it starts at 0 and is constant between changes, and it is added to the place's μ° where the family forms it (§2) |
| **The work** | W = Σ n (u′ − u) over the places, at the counts held at the declared time. Formed from integers and declared values, never as a remainder (D246). F after less F before is its check |
| **Heat** | None at the change. The relaxation's heat stays each event's own |
| **Detailed balance** | The one builder remakes every copy of a potential at the change, the crossing draw is discarded, and the pair rule is checked before the run at every declared value (§4) |
| **Scope of version 1** | Exact events, in a single lineage and in a population, in a world without a geometry or in a prescribed shell. Restart where checkpoints exist: populations |
| **What the request's example cannot see** | Its mean works are the same if the change acts on the wrong state, and its net work equals its heat. So the acceptance adds an unequal pair, the counts and a per-lane check (§7) |
| **One carrier** | The request's heat, 0.27465, holds for one carrier, or one per assembly. With N in one pool, F's ln n! enters the heat (§3). A reading FR-60's first reading does not state |
| **The spread class** | `agreement.py`'s spread z is degenerate for one carrier at p = ½. The counts take an exact binomial band instead (§6): a departure from FR-60's first reading |
| **Cost** | About 55 s of tier 2 (S). No registered comparison recommended. 2.5 to 3 agent-days. Five questions (§11) |

## 1. What the request asks, and what is booked today

**In the engine's terms** (S). A place's energy is its standard potential μ° (`standard_mu_RT`, k_BT per molecule). The
state free energy is the family's F(n), a function of the counts alone (a run's F holds no ensemble term). A change at a
place adds n Δu to F and alters nothing else, so the books, F(n_t) − F(n_0) = W − Q, must gain that n Δu as work from a
named payer.

**What is booked at a declared time today:**

| Where | What changes | What is booked |
| --- | --- | --- |
| Assembly family: transfer, replacement, withdrawal | The pool's counts | The sink takes F of what leaves and the schedule's work column F of what comes. A withdrawal's mixing heat is formed from its own terms |
| The same: shear, size division | How the counts are split | Σ F_v(daughters) − F_v(parent), as work |
| The same: `cells.tension_hold@1` | σ, which the pore law reads. It is not in F | σπr_c² at each opening, and nothing at the hold's edges |
| The rate equations | The same operators | F_cont(n_t) − F_cont(n_0) = W − Q − S, to the integrator's tolerance |
| FR-48's lumen potential, and a held species' concentration | Nothing: one value per world | The difference per crossing, through F; reservoir work per event |
| Composite: bath schedule, wash, current injection, insertion | A bath's composition, a node's liquid, a charge, a capacitance at fixed charge | The dose's free energy, as a record. The sample's and the buffer's F, with the mixing heat. The source's work. The capacitor's fall as heat, with the baths' plate work |
| Composite: availabilities and multipliers, and the pH condition (a factor on a route that has no state) | Rates only; a passive one's two directions alike | Nothing, and nothing is owed: no equilibrium moves |
| `apical_vertex_mechanics@1` | Line tension, contractility, elasticity, preferred area | **W += E(x; new) − E(x; old) at the held positions** |

**Why no level change books its work:**
- **Nothing can change a level.** `experiment.schedules` has four kinds and refuses any other by name (probe 2). A
  restart may change only the horizon, the event guard and the recording (`checkpoints.MAY_DIFFER`).
- **A potential is bound once.** `model.place_arrays` forms it. `log_ratio`, `entry_mu0` and `tables.mu0` copy it, and
  the ledger reads F from that one table at every row. Moved in place, it would leave a residual of n Δu.
- **In the composite,** μ°, K_d and ΔG° are constants of the definition: D152's network, the sites' `site_standard_RT`,
  the transporter's `drive0_J_mol` and the cycle laws' constants, all bound from the species registry or the operator.
  @3's F has no μ° term, and D152's network owns Σ μ°′n. The energy ledger and X2 read those bound values at every row.
  The registry fixes potentials only up to one reference per conserved group, the gauge that returns in §2.

So the request extends to molecular states what the vertex model does for mechanical parameters.

## 2. The representation

| | What | For | Against |
| --- | --- | --- | --- |
| 1 | The standard potential itself is rescheduled | The request's words. A world declared at the new level is a bitwise twin | μ° is the species' own property, and the world's table its one authority (D174, R7). The world's ID, the places table and FR-48's Δ would hold the first value only |
| **2** | **An external potential per place, declared by the experiment's schedule and added where the place's potential is formed (recommended)** | μ° keeps its authority, and the controller is the experiment's, as a held tension is. One builder makes every copy, so a segment has, leaf by leaf, the arrays of a world declared at that level, and u = 0 those of the world without it (probe 7). No law, no kernel line and no new program: the compile key holds no value | A schedule enters F, which none does today. Linear in the counts only |
| 3 | A new free-energy term with named parameters | A registered law with its own limit hook. The kernel needs no change here either: the pair rule holds to 2.4e-14 (probe 2) | One law, one term and one program more, for the same physics. Its twin is equal to rounding only |
| 4 | A chemostat: A + F(held) ⇌ B | It exists | It is the chemical exchange the request sets apart: each conversion moves F and books reservoir work |
| 5 | A restart with another world | — | Refused today, and it would book nothing |

**The declaration** (form 2):

```json
{"index": 0, "kind": "potential_change", "times_s": [10.0, 20.0],
 "external_kT": [{"B@pool": 1.0986122886681098}, {}]}
```

- **Absolute.** Each entry is the whole set in force from its time on. A place not listed is at 0, as every place is at
  the start. So restoring the levels is `{}`, which gives back the start's arrays bit for bit.
- **Per molecule,** in k_BT at the world's temperature. The same number is μ/RT per mole, and `kT_J` gives joules.
- **Finite places only.** Several places in one entry are one change (a field that several states feel).
- **Entities** (D142): the schedule, frozen and the experiment's; the registered operator; and the segment, the world's
  arrays at one set. The kernel stays a function of arrays.
- **The work,** W = Σ_p n_p (u′_p − u_p), is formed place by place from integer counts and summed by `math.fsum`; at
  empty places it is +0.0. A difference of two full F's is off it by 1.0e-9 k_BT at 1.8 million molecules, 0.4 ulp of F
  (probe 2). So the direct form is the record, and F after less F before is its check.
- **How it splits.** Every molecule at a place takes the same Δu. By place it is n_p Δu_p, and by assembly the same sum
  over that slot's counts. These are products of saved integers and declared values, so only the totals are stored. The
  payer is `source:potential_change/<index>`.
- **Power.** Between changes it is zero. At a change the work is finite and the power is not a number, so none is
  recorded. A ramp is refused; a staircase of changes is exact as itself.
- **One booking per controller.** F holds u, so the work is n du. The tension hold's σ is not in F, and it books force
  times displacement at events. The two forms differ by the boundary term n u, so one controller takes one form (S).
- **The gauge** (S). Only differences of u between states that interconvert move rates. Raising B by ln 3 and lowering A
  by ln 3 give the same counts, times and heats, but mean works of +0.549 and −0.275 against −0.549 and +0.824. The net
  over a closed cycle agrees only if the group's amount is unchanged between the changes. So the work at one change says
  which state the controller moves, and the tests read it from the declaration.
- **Later, if asked:** a term that is not linear (χ, c_ext, the closure cost) books F(n; new) − F(n; old) the same way.

## 3. At the instant of the change

**The order.** The change acts at its declared time t on the state held then: after every event at or before t, and
before any later one. The draw that crosses t is discarded and counted, the clock moves to t, and the wait is drawn
again at the next counter, as at every stop (§0.2d item 6). The exponential's memorylessness makes this exact. Then W is
booked, the segment's arrays are rebuilt, the cached rates are recomputed, and a row is written.

**What is exact there:** every count, key and slot; the reservoirs' supply; the heat and the reservoir work; the time,
which is the declared double; and that nothing is drawn.

**Heat against work.** The bath receives nothing at the change. Each later event books q = ln a − ln a′ from the new
rates, so q = −ΔF + w with the new u in F. At every row F(n_t; u_t) − F(n_0; 0) = W − Q − S, with W over the reservoirs
and the schedules and S the sinks.

**Constant amount against transport.** dF = Σ n du + Σ μ dn.
- A change is the first term: work from the schedule, no molecule moved, no heat.
- An event is the second: heat and reservoir work by its own rule. The external work is zero, even when a molecule
  enters a raised place. The bath or the reservoir pays its u, and the event's q shows it.
- The two do not commute. A change taken after Δn molecules have moved books Δn Δu more. So a change shares its time
  with no other stop, and its counts are checked against the trace (§7).

**The heat the engine books holds F's multiplicity.** F(n) includes ln n!. With N identical carriers in one pool, the
heat between the request's two changes is, per carrier, u (p₁ − p₂) + E[Δ ln C(N, n_B)]/N. By enumeration (probe 4) that
is 0.2747 at N = 1, 0.2313 at 2, 0.1461 at 64 and 0.1438 at large N. The rest is released after the second change, and
the sum is 0.274653 at every N. **So the request's bath heat is read on one carrier,** or on carriers in separate
assemblies. The works do not depend on this: they are functions of n_B alone.

## 4. How it composes

**Reactions and loops.**
- Every reverse rate is made from `log_ratio` = Σ ν (μ° + u) and the excess terms. So ln a⁺ − ln a⁻ = −ΔF + w at every
  instant, with the u of that instant.
- u is a function of places, so it sums to zero round any closed loop of steps. A passive loop stays passive at every
  value (checked on a three-state loop, probe 7), and a loop driven by held species keeps its affinity. So it is not a
  force on a cycle: FR-62's load is a work w per step, the pair rule's other slot.
- **The rate convention is FR-48's:** all of the change sits on the reverse of the declared step. The occupancies, works
  and heats at equilibrium do not depend on it. The relaxation time does, and is not claimed.
- **Every copy is remade.** `place_arrays` alone forms a place's potential; `log_ratio`, `entry_mu0`, `tables.mu0` and
  the cached rates derive from it. At a change the existing builders remake the first three, and the existing programs
  (`initial`, a population's `refresh`) the rates, at the held counts. With stale rates the ledger is off by ln 3
  (probe 3).
- **The pair rule is checked before the run at every declared set.** `balance.world_report` is cached by the world's ID
  and capacities, and would serve one segment's report for another (probe 7). The set joins its key.
- Rate factors and gates read no potential. u adds to FR-48's lumen potential, and `lumen_offset_RT` stays the
  declared Δ.

**The composite's cycle laws** are not reached. Each reader of a standard energy there binds it at the start, and a
scheduled level would have to reach every one of them at every stage. That is a separate request.

**Labels.** This family has no label owner. A label is a twin species, so a change lists both twins' places; the parse
cannot know twins. The composite's label owners read moves, and a change moves nothing.

**Washes.** The sink takes F(old pool) and the wash's source pays F(fresh pool), both with the u in force. So a buffer
molecule that enters a raised place is paid for by the wash's source. u is linear, so it cancels from the mixing heat.

**Restart.** Checkpoints exist for populations only; a single lineage's (rung S) wait for a consumer, so its restart
stays refused (Q2).
- "A cut immediately before the change" is a cut at the last event before it: the resumed run's first act is the change.
- The set in force is derived from the definition and the applied stops, as FR-35's draw counter is, and never stored.
- A restored lane keeps its rates verbatim while its arrays are rebuilt. So the rebuilt arrays must be that segment's.

**The deterministic representation** refuses the kind by name in version 1: one carrier is below its envelope, and its
program closes over the arrays' values. Its linear work would be exact at the change, and its heat to its tolerance.

**One table of schedule kinds** (D142). Six modules name the kinds one by one. The three places that apply a stop end in
the shear, where a new kind would crash instead of being refused: `population._shear_stop`,
`rate_equations.stop_events`, and the single lineage's `_shear`, where every stop is one. The build puts the kinds in
one table (parse, to_dict, apply, stands alone), and today's four move without a change of value.

## 5. Refusals and domains

| Refused | Where and why |
| --- | --- |
| A held or unknown place; a value that is not a finite number; a number of sets other than the number of times | Parse. A held place has no count, and moving it would change its reservoir's work |
| A step whose Σ ν u leaves ±80 k_BT at any declared set | Parse. The family's event domain (§2.1), applied to the change's own part |
| Times not positive, not strictly increasing, or beyond the horizon | Parse. A change beyond the horizon would silently never happen (D339's count) |
| A second schedule of the kind | Parse. One schedule holds the whole set, so two could disagree about a place |
| A time that another stop shares | Parse, or the run's start for a drawn time, as for a replacement |
| `cells.rate_equations@1`; a bilayer geometry, a hazard, a tension hold, shear or size division, or a serial transfer beside it | Parse, by name, until a row or a qualification covers it (Q4). Lysis, division and the pore clock read F, and need the segment's arrays |
| A ramp, a rate of change, or a set that follows the state | No such key. Times and values are declared, so there is no feedback |

**Admitted:** a replacement or a withdrawal at another time; a change of size zero (it books +0.0 and only redraws the
crossing wait, which makes a paired control); a change at the horizon, as every stop's (§0.2d item 10.1); `trace`,
`uniforms` and `diagnostic`.

**Unchanged** (D148): a world without the kind keeps its programs, arrays, records and fingerprint. A world with it runs
the same compiled program, since only values change. The refusal of an unknown kind gains this one; no test or record
pins that text (a search of the tree).

## 6. Readouts and their classes

**New, written only where the kind is declared:**
- `external_potential_kT` [row, place], and `schedule_work_kT` [row, schedule], which populations already have;
- a row of kind `potential_change` after each change;
- run.json's `potential_changes`: each change's time, schedule, event index, two sets, counts by place, W, and F before
  and after. In a single lineage, run.json's draw text becomes the scheduled one. In a population, `cells.relations@2`
  gains the event and its payer.

An observation at a change's time sees the state after it. Below, η = 2⁻⁵³.

| Class | Readouts | Rule |
| --- | --- | --- |
| Exact, by bits | Counts, keys, supply, heat and reservoir work across a change. The changes' number, order, kind, times and sets against the definition (D339). In a frozen segment, two opposite works that sum to 0.0, with Q = 0.0. A segment's arrays against the world declared at it. A resumed run against the uninterrupted one | Equal |
| Derived | W against Σ n Δu from the saved counts | Within 3η Σ\|n Δu\|: a difference, a product and a sum. Equal bits at one place with one end at 0 |
| Derived | F after less F before, against W | Within 2(P + 3)η Σ\|terms\| over F's terms at P places (S). Probe 2 read 1.0e-9 against 4.6e-8 |
| Derived | The closure at each row | The engine's check stays the ledger's declared 1e-10. The rows' own claim is E events, each within 2(c + 2 + \|ln a\|)η, with c η the rounding of the log sum, which the build derives. Probe 3's largest was 0.77 E η |
| Spread | How many lanes hold their carrier in B at a change | An exact binomial band |
| Order window | None | Nothing is stepped. A staircase that stands for a ramp would carry one, and is not claimed |

**Why not the spread z.** For one carrier, s² is a function of the mean. At p = ½, where the fourth moment is σ⁴, its z
is not near normal: over 200,000 honest ensembles of 128 it passes 6 in 0.19% and 4.5 in 0.58%, against 0 and 0.005% at
8 carriers or more (probe 1). The works are u n_B, so the request's ensemble means are the counts'. The band gets a
small module of its own: `agreement.py` is byte-identical to FR-47's registered tag, and that frozen judge imports it.

**The size and the bands.** The weakest plant the lanes must catch is the kept draw in T (§7): 0.479 of the lanes in B,
against 0.342. Each band is the largest central one with at most half its level in either tail. A row asserts the pass
band, level 1e-5, and a plant must land outside the fail band, level 1e-9. With 1,536 lanes T's plant escapes with
probability 7e-7 (probe 4). R and U need far fewer: at 512 lanes each plant of §7 that they must see escapes with at
most 1e-13. The seeds are fixed in the tests, so a level is a prior over their choice, as in FR-35's note.

| Lanes in B (pass; outside this, a plant) | t₁ | t₂ |
| --- | --- | --- |
| R, 512 | 206–306; 187–325 | 86–173; 72–190 |
| U, 512 | 125–219; 108–237 | 41–110; 30–125 |
| T, 1,536 | 682–854; 649–887 | 444–608; 414–641 |

## 7. Acceptance

**The closed form** (a two-state chain, independent of the engine). B lies d above A, a change adds u to B, and A → B
runs at k. Then p∞ = 1/(1 + e^(d+u)), the relaxation rate is k(1 + e^(d+u)), and after τ
p₂ = p∞ + (p₁ − p∞) e^(−k(1+e^(d+u))τ). The works are W₁ = u n_B(t₁) and W₂ = −u n_B(t₂). One carrier's heat between the
changes is (d + u)(n_B(t₁) − n_B(t₂)). With u = ln 3, means in k_BT:

| World | p₁, p₂ | W₁ | W₂ | Net | Heat, t₁ to t₂ |
| --- | --- | --- | --- | --- | --- |
| **R,** the request's (d = 0, kτ = 10) | 1/2, 1/4 | +0.549306 | −0.274653 | 0.274653 | 0.274653 |
| **T,** finite time (d = 0, 4kτ = 1) | 1/2, 0.341970 | +0.549306 | −0.375692 | 0.173614 | 0.173614 |
| **U,** an unequal pair (d = ln 2, relaxed) | 1/3, 1/7 | +0.366204 | −0.156945 | 0.209259 | 0.341288 |

- **R cannot tell** a change on the wrong state by its works, nor a net work that copies the heat. U can: its net work
  less its heat is the state's ΔF, −0.132028.
- **T's p₂** rests on the rate convention (§4); the claim is W₂ = −u n_B(t₂) at the actual occupancy.
- R and T have one W₁ law, so they take different seeds, or count as one piece of evidence.
- **It is feasible as designed** (probe 8: form 2 emulated, main's compiled kernel unchanged, 2,560 lanes at development
  seeds). In B at t₁ and t₂: 270 and 142 of 512 in R, 184 and 76 of 512 in U, 761 and 525 of 1,536 in T, all inside
  their pass bands. At each change |ΔF − W| ≤ 2.2e-16. In R and T net − Q is 0.0 in every lane; in U it reaches ln 2,
  the state's ΔF. The change compiled no program; only a new lane count did.

**The rows:**

| Row | What it checks |
| --- | --- |
| H1. Parse (host) | §5's refusals by name, the round trip, the stand-alone and horizon rules |
| H2. Twins (host) | Each segment's layout, tables and Structure against the world declared at it, leaf by leaf; u = 0 against none |
| H3. Rates (host) | The pair rule and the three-state loop at every set; the stationary law from the kernel's own rates, 1/4 and 1/7 |
| H4. The schedule check (host) | A reader in `validation/` compares a saved run's changes with its definition: count, order, kind, time and set. Controls: one relabelled, both late, one extra at the end, one missing, two swapped |
| C1. One carrier (lanes) | R, T and U, with half the founders in each state (U relaxes before t₁). In every lane: both changes keep every count; the works are Σ n Δu at the counts replayed from the trace to the declared time; F after less F before; the closure; net = Q in R and T. Over the lanes: the bands at t₁ and t₂ |
| C2. Frozen | The conversion needs a catalyst that is absent, so both its rates are exactly 0.0. Several carriers, two changes: the works sum to 0.0, Q is 0.0, and no event fires |
| K1. A shell population | Two slots and several carriers. A pool place that the wash replaces and a lumen place are raised by different amounts, with entries going on; the wash comes while they are raised; W by slot; the books close |
| K2. Restart | FR-20's cut body: a cut at the last event before each change and at the first after it, resumed bit for bit. The seed has events between the two changes, and the row asserts it |

**The plants:**

| Plant | The ledger | Caught by |
| --- | --- | --- |
| Work taken as the remainder, ΔF + Q | Closes, always | A second fault, planted in the heat (each event's 1% high). The honest run is refused and its recorded work is unchanged; the remainder run passes and its work moves. Alone, the remainder gives the same numbers |
| Wrong sign | Refused, by 2 u n | The ledger. The row needs a founder in B: with the carrier in A the work is 0 |
| The change acts on A instead of B, throughout | Closes | Not by R's or T's works, which are the same. By the counts (3/4 in B at t₂ in R) and by U: 0.7324 and −0.4394 |
| A is lowered instead of B raised | Closes, on the same trajectory | C1's per-lane work, against the declared place |
| Only the work is wrong: the founder's counts, or all N | Refused, where the counts differ | The ledger |
| Taken after the next event ("after the transport") | Closes | C1's replayed counts, in every lane; and W₂ in R, −0.8240. W₁ is blind at p = ½ |
| Stale cached rates | Refused, by ln 3 | The ledger (probe 3) |
| One copy not remade | Refused, or a wrong law | H2 |
| The crossing draw kept | Closes | T only: 0.479 in B at t₂, against 0.342 |
| Late, extra, missing, relabelled or swapped changes | Closes | H4 |
| Restart: the change redone, skipped, or the set reset to 0 | — | K2. The reset bites only with a cut between the two changes |
| A wash booked at u = 0 | Refused | The ledger, in K1, whose raised pool place the wash empties or fills |

## 8. Cost (D224), and a registered comparison

- **Host rows** in `test_assembly_lineages_v2_spec.py` (tier 1, 2.3 s): about 2 s.
- **C rows** in `test_assembly_lineages_v2_ledger.py` (tier 2, 39.4 s): about 27 s (probes 5, 6 and 8). All 2,560 lanes
  run in one call, so there is one lane count and one compile of 5.3 s. The host takes 2.4 ms a lane and the parsing,
  and the pair rule about a second for each founder and set.
- **K rows** in `test_assembly_lineages_v2_shell_interior.py` (22.2 s): one program of about 6 s and a dozen short runs,
  about 28 s. Both files stay under the 90 s cap. The reason: the claims are the runs' own stops and books.
- Every figure is an estimate from probes on a light CPU. The build measures them on the timed lane.
- **A registered comparison: not recommended.** Every claim is exact per run or a two-state closed form, each with a
  plant, as FR-48's landing was. A registration would recompute the same closed form. If one is wanted, another author
  writes its references, since this note's author has run the probes, and it carries D339's checks from the start.

## 9. What is not claimed

- The relaxation time, or how the barrier moves: only that the two rates keep the pair rule.
- Any physical source of u (a field, light, a ligand), its efficiency or its own dissipation.
- A continuous protocol, a power, feedback, a temperature step, or a potential on one assembly only.
- A force on a cycle (FR-62), or a mechanical ledger (FR-61). This family keeps its own ledger, so MODULE_SYSTEM §7's
  rule (a) is not touched.
- The composite, bilayer vesicles, the rate equations, held species, or any measured system.

## 10. Price

| | Agent-days |
| --- | --- |
| The operator (parse, booking, contract, registration) and the segment's arrays | 0.5 |
| The table of schedule kinds | 0.25 |
| The single-lineage stop, its rows and F by segment | 0.4 |
| The population stop, and the checkpoint's derived set | 0.4 |
| Records, relations, a FORMAT page and the library page | 0.3 |
| Rows, plants and the schedule check | 0.6 |
| Gate and landing | 0.25 |
| **In all** | **2.5 to 3** |

FR-35's operator, one mode only, was priced at 1.5 to 2 with gates excluded. The build follows the rename, so the
operator's ID is minted once. No law ID, kind or family is added.

## 11. Questions for the user

Q2 decides the scope. The lead may rule on the rest.

**Q1. The form.**
- (a) An external potential per place, declared by the schedule and added to μ° (form 2).
- (b) The standard potential itself rescheduled (form 1).
- (c) A new free-energy term with named parameters (form 3): +0.5 agent-day.
- **Recommended: (a).** It leaves μ° its one authority, and adds no law and no program.

**Q2. Where it runs, and restart.** The request's example is a single lineage, and only populations have checkpoints.
- (a) Both modes now. Restart is checked where it exists, in a shell population, and stays refused for a single lineage.
- (b) Populations only, as FR-20 and FR-35: −0.4 agent-day. The request's example then needs a shell round its carrier.
- (c) Both, and FR-60 becomes rung S's first consumer (checkpoints of a single lineage): +1 to 1.5 agent-days.
- **Recommended: (a).**

**Q3. The frozen interval.**
- (a) A world whose conversion needs an absent catalyst. It runs today, and needs no new feature.
- (b) A scheduled multiplier on a step's two directions, as D152's `reaction_controls`, which would freeze an interval
  inside a running world: a request of its own, about 0.75 agent-day.
- **Recommended: (a).**

**Q4. The worlds of version 1.**
- (a) No geometry, and prescribed shells.
- (b) Also bilayer vesicles: +0.75 to 1 agent-day, since lysis, division and the pore clock read F.
- (c) Also the rate equations: +0.75 to 1, and a qualification like FR-47's.
- **Recommended: (a),** the scope FR-48 took.

**Q5. A registered comparison.**
- (a) None: the rows, the plants and the closed form.
- (b) A small protocol over R, T, U, C2 and K1, with code-blind references by another author: +1 to 1.25 agent-days.
- **Recommended: (a).**

## 12. Evidence and disclosures

**Probes,** in `/mnt/workspaces/Cells/fr60-design-20261125/` (scripts and logs), from this worktree at 0767867f:
1. `probe_closed_form`: the closed forms of §7, the plants' readings, the spread z's false alarms. Desk.
2. `probe_host`: main's kernel with a planted linear term, host only: the rates, the pair rule, u = 0, the frozen rates,
   today's refusals, the difference of two F's.
3. `probe_switch`: the same term through the compiled kernel, in a scratch driver that stops, books and refreshes as §3
   says: one program, the frozen world, the stale-rates plant.
4. `probe_counts`, `probe_bands`: the N-carrier heat by enumeration, and the binomial bands. Desk.
5. `probe_cost`, 6. `probe_lanes`: seconds on main, with no change scheduled.
7. `probe_twin`: form 2 emulated by a patch of `place_arrays` in the probe's process, host only: the twins, the loop,
   the report cache.
8. `probe_form2`: form 2 emulated the same way, through the compiled kernel in a scratch driver: R, T and U.

**Disclosures.**
- Probe 3 ran on CPU 23 while another job was using it (0.97 busy): its command printed the check and did not act on it.
  Later probes refuse a busy CPU. Its seconds are not used. No lock was touched.
- Probe 3's 64-carrier worlds start from a sharp founder in one pool, so their heat is not the request's (§3). They are
  cited for their counts and residuals only.
- The first try of probe 5 was killed by its own 110 s limit, with no outcome read.
- Stream seeds 1 to 1,024, 5,000 to 7,047, 10,001 to 10,512, 20,001 to 20,512, 30,001 to 31,536 and 77 are spent.

## 13. Answers (28 November 2026, D430)

The user answered 2a, with the rest as this note recommends (D430, item 2).

1. **Q1, the form: (a).** An external potential per place, declared by the experiment's schedule and added to μ° where
   the place's potential is formed (form 2). No law and no program are added.
2. **Q2, where it runs: (a).** Both modes now. Restart is checked where it exists, in a shell population, and stays
   refused for a single lineage.
3. **Q3, the frozen interval: (a).** A world whose conversion needs an absent catalyst.
4. **Q4, the worlds of version 1: (a).** No geometry, and prescribed shells.
5. **Q5, a registered comparison: (a),** none. D430's general rule takes its place. An agent who is not the builder
   evaluates the work's closed form (§7) as an independent acceptance, and each check has a plant that shows it can
   fail. FR-60's price includes that acceptance (D430).

## 14. The build's departures from §5 to §8 (28 November 2026)

The build is on `fr60-build`; its format is `validation/assembly_lineages_v2/FORMAT_POTENTIAL_CHANGE.md`. It departs
from this note in these places, each for a reader of the acceptance.
- **The table of schedule kinds** (§4) is `division.SCHEDULE_KINDS`. It holds each kind's operator, its home's
  `parse` and `to_dict`, whether it stands alone, and its modes. The three places that apply a stop refuse a kind
  they do not apply.
- **The population's work** at a change goes to its schedule's column and to E_TRANSFER, which now holds every
  non-shear schedule's work. Its `extra` keeps its length.
- **H2 and H3** have five worlds:
  - the request's carrier;
  - OL1's world (regular mixing and the transition-state factor);
  - FR-48's lumen potential;
  - FR-21's sites with the gate factor;
  - FR-46's inner face.
  Each is checked against the world declared at its segment, with the pair rule at every set.
- **H4's reader** is `validation/assembly_lineages_v2/potential_changes.py`. It runs on a saved C1 bundle.
- **C1's plants** are judged on their own checks.
  - The engine plants run on 128 lanes of R with their own seeds: the change on A, A lowered, the founder's counts
    and stale rates. The change on A lands outside its 128-lane fail band, which it escapes with probability 1e-9.
  - "After the next event" is judged on the lanes' replayed counts. It is not an engine run.
  - "The crossing draw kept" is an engine plant on 128 lanes, its counter left uncounted so the next wait reuses
    it. C1's exact check catches it in every lane: each first event after a change sits at −ln(u₁)/a₀ from the
    change's time, with u₁ the stream's draw at the next counter. T's band at t₂ would also see it: the band
    holds 0.479 with probability 7e-7.
  - The remainder and the wrong sign are judged on a lane's rows.
- **The seeds** are fresh, unused by the design's probes.
  - The bands' seeds were fixed before any run, and every band held: R 100,001–100,512, U 200,001–200,512 and T
    300,001–301,536.
  - C2's 400,001–400,008 and K2's 500,002 were first run in their tests.
  - Two exact rows' seeds were run in the builder's scratch checks before their commits: K1's 500,001
    (`smoke_pop.py`) and the lane-limits row's 800,001–800,128 (`probe_limits.py`). Both rows are exact, so no
    band depends on them.
  - The plants' ranges were first run at 512 lanes, then cut to their first 128: 600,001–600,128 and
    700,001–700,128.
- **The pair rule at each set** is checked in a run as well as on the host. C1 asserts that one lane's
  `potential_changes.check` report for the raised set is the twin world's own report. The acceptance's plant
  `report_key_world_only` removes the set from `balance.world_report`'s cache key, which serves the start's report
  for the set, and the assertion catches it; H2 carries the same plant.
