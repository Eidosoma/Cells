# A rotor in a viscous load, and an ion step that turns it: the registered comparison for FR-61 and FR-62

**Status: written 29 November 2026 for the lead's tags, before the build** (D430, D432). Docs and spec only, with no
`src/` change and no code. Its author does not write references, build, judge, review plants or check. Branch
`fr61-62-protocol`, from main 836d0ccb. **Changed the same day, twice:** after the lead's answers and a reading of the
design note's §13 and §14 at faa0bb6b, and then in one dated round after the builder's answers and the spec auditor's
findings on 609af8ef, under the lead's ten rulings (`spec/CHANGES-2026-11-29.md` lists every change of both).

**What it registers.** This document and `validation/rotary_load/spec/`: `README.md`, `SPEC.md`, `LAWS.md`,
`READOUTS.md`, `CRITERIA.md`, `TABLE.md` and `inputs.json`. With the code-blind references, the engine constants note,
the strings note and the judge's reader, it makes up the registration (§5).

**The protocol is `rotary-load-v1`.** It carries one verdict per request, over the arms it registers (§6).

**Where the lead's relay of 29 November and the design note differ, the relay governs.** That covers the arms (the
note's free rotor and table go to an independent acceptance), version 1's refusals (the relay refuses the trapezoid heat
booking beside a rotor, which the note's §6 had admitted), and X2's plant rule.

## 1. What is judged

Each arm is a set of runs with its own reference. **R** within a derived rounding bound, **S** step-halving with an
order window, **E** equal, **Z** an ensemble's z within agreement.py's bands, **D** completes, **M** a stop's message.
`spec/CRITERIA.md` states every formula.

| Arm | Requests | What runs | What is judged, and its class |
| --- | --- | --- | --- |
| 3 | FR-61, FR-62 | Nineteen worlds at a held drive: a turned rotor across a ladder of three drags at load shares 0, ½ and 1, each at two steps; and, each at one step, an opposing torque with a thousand rotors, zero drag, stall, past stall, a reversed drive and a drag declared per Hz | Every series (angle, speed, drag heat, external and population work, kinetic heat, both one-way records) against a closed form (Lambert's W at λ = 0 and 1, and at zero drag) or a 50-digit root (λ = ½), class R; structural zeros, E; D |
| 4 | FR-61, FR-62 | Two worlds of finite pools with a capacitor, each at three halved steps: one relaxes forward, is pushed past stall by a torque so that its flow reverses, and is locked for a second, with a restart at the torque's breakpoint; the other relaxes the other way with the other shares | Every series and the pools and voltage, at every output, against a solution correct to 10⁻³⁰ of its scale, S in [1.5, 2.5]; the run's own books at rounding (material, angle against the ions moved, the rotor's energy) and its starts, R; the lock and the restart, E; D |
| 5 | FR-61, FR-62 | Three worlds, each at two steps, with a torque switching between two levels at 18 times: a free rotor per Hz with a zero level, a free rotor with a reversing torque, and a turned rotor | Every series against the exact sums over the residences, R; zero-torque segments and zeros, E; D |
| 6 | FR-62 | The register on the exact-event family: forward, stall and reversed worlds of 2,048 lanes, with about 100 events in the smaller direction | Per lane, the holds against the signed steps and the final state, E, and the books against (A − w) times the net steps, R; the one-way and net counts' means and spreads and the ratio against A − w, Z; D |

**Arm 6's size departs from the relay's sizing** of about 40 events each way: it takes about 100 in the smaller
direction, so that its stall world is less likely to repeat the note's probes (§8), and the ratio's power rises (a load
error of 0.05 k_BT stands about 16 standard errors out at `G6b` and about 21 at `G6a` and `G6c`, against the note's
ten).

**Arms 1 and 2 are not registered.** FR-61's free-rotor rows and FR-62's detailed-balance table (λ = 0, ½ and 1, for a
neutral and a charged ion) are identities and closed forms. D430's general rule sends them to an independent acceptance,
by an agent who is not the builder, with plants (the lead's relay).

**The targets each request named, and where they stand:**
- **FR-61.** Its constant-torque rows, the doubled drag, the reversed torque, the locked rotor and the units row are arm
  1's. Here: the mean-speed shortcut, over many residences (arm 5, P5); the per-Hz convention (arms 3 and 5, P6); a
  lock (arm 4); a reversing torque (arm 5); a chemical source, whose current closes its energy balance (arms 3 and 4).
- **FR-62.** The table of rate ratios by load is arm 2's. Here: one reverse ion for every backward step (arm 6's holds,
  P18, and P7 in arm 4); both one-way counts at zero mean current (the stall worlds of arms 3 and 6); the identity of free
  energy, load work and heat, lane by lane and on average (arm 6), and in the books (arms 3 to 5); the register (arm 6);
  the viscous-load check: the drag's conventions (arms 3 and 5), torque balance and work over time (arms 3 and 4), a
  fluctuating torque over its residences (arm 5), a reversed drive (arms 3 and 4); and the finite reservoir, in the mean
  flux (arm 4).
- **Deferred by D430** (Q4 (a) and Q6 (a)): the capacitor's charge at each event of the register, and the force-table
  readout.

**The claim.** A pass says that the engine's overdamped rotor, turned by an ion's rotary step or by an applied torque,
gives angles, speeds, works, heats and one-way counts that agree with independent closed forms, 50-digit roots and
high-precision solutions within derived bounds at the registered inputs: at a held drive across drags, torques, load shares, counts and units, to
rounding; with finite pools and a capacitor under a torque and a lock, at the scheme's order; under a torque that
switches many times, to rounding. It also says that the exact-event register's counts, books and statistics agree with
their exact laws.

**It does not claim** single-molecule mechanics, any machine's parameters, the split between the kinetic and the drag
heat as physics, a finite low-count closure, momentum, or a torque against angle (§10). Nothing here qualifies by
integration (D143): only the verdict does.

## 2. The engine models it runs

- `cells.model.resolved_pump_tissue@3`, alone or under `cells.model.resolved_pump_composite@1` with no operator (the
  strings note records which, run by run), solved by `cells.solver.imex_ars222_face_electromigration@1` (arms 3 to 5);
- the cycle kind, `cells.kind.transporter@1`, with its rotor axis, and the law `cells.cycle.ion_rotary_step@1`, on the
  interface `cells.cycle_law@1` in the family `cycle` (the turned rotors). A free rotor runs on a population axis of
  length zero (the design note's §13 and §14.1, item 11);
- **no composite operator.** A registered run uses @3 alone, or the composite with an empty operator list, and the
  strings note records which (the builder's answer to §12, item 2). `cells.operator.cell_owned_compartments@1`, the one
  composite operator admitted beside a rotor in version 1 (the note's §14.3), and `cells.kind.passive_routes@1`, the
  leak of the builder's tier world B (§14.7), belong to tier rows only. Arm 4's two pools are one cell and one finite
  outside node, whose capacitor component the compartments operator would refuse;
- `cells.execution.step_doubled_energy@1`, X2, on every honest run of arms 3 to 5 (§7);
- for the register (arm 6), `cells.model.assembly_lineages@2` with `cells.reaction.stochastic_mass_action@1`.

The IDs are in the new form (D345, D346). The law and the rotor axis do not exist yet. The strings note (`spec/TABLE.md`
§6) holds the exact IDs of every registered run at the registration tag, and the judge compares them exactly.

## 3. The roles

Each is a different agent, and its work goes through the lead.

| Role | Writes | Reads | May not read |
| --- | --- | --- | --- |
| Author (this document's) | This document, the spec folder and its dated changes, the engine constants note | – (as §13 discloses) | engine source, tests, run output, the builder's plan folder |
| References agent | `validation/rotary_load/references/`, the invented files among them | the spec folder only | this document, the design note, engine source, tests, any run output |
| Spec auditor | A reader skeleton, fabricated honest tables, its report | the spec folder only | everything else. Its tables are read by no one who references, builds, judges or checks |
| Judge | Its reader, its synthetic checks, `retry_owed.json`, the verdict | this document, the spec folder, the references (from C0 on), the tables, the format sample, the strings note, the engine constants note | engine source, tests, the builder's code, the design note |
| Builder | The engine's pieces, `validation/rotary_load/`'s worlds, exporter (from `TABLE.md` alone) and format sample, the nine plant patches, the step smoke, the rehearsal's runs, the engine constants' derivation | the design note, the spec folder, its own code, and `references/out/inputs_invented.json` alone of that folder | the rest of `references/out/`, the judge's code |
| Plant reviewer (not the builder) | Its review of the nine patches, and of the engine constants against `src/` | the spec folder, the patches, engine source | the references' values, the judge's code, any run of a registered world |
| Checker | Its own recomputation | the hashed tables, the references, the judge's record, the record files, the runs' `definition` against their `inputs`, the patches, the snapshot's source for the constants | the judge's code until its own is written |
| Lead | Tags, freezes, launches, hashes, the strings notes, the format sample's notes, the decision entry | everything | – |

- **The first-run rule** (§8) binds every role.
- The judge's reader is written from the spec folder alone, and the builder's exporter from `TABLE.md` alone. Neither
  reads the other's code.
- **The checker also confirms** that each run's `inputs` is what its `definition` says, that each plant's patch was on
  and is the reviewed one (by its sha256), that a refused or stopped run is the engine's own, the exporter's mapping of
  refusal kinds, the restart's checkpoint from its record and its registered path (loaded in a second process, on its
  twin's machine and snapshot, with one thread in each: `TABLE.md` §3), arm 4's charge anchors and counter-ion amounts
  under `definition` (the anchors ±C·V₀, signed so that V_PN(0) = V₀, and the amounts written at full precision:
  `SPEC.md` §1), and that the engine constants note matches the snapshot's source.

## 4. Power, before any run (D366)

Every plant's distance is compared with the honest tolerance it must exceed, by `CRITERIA.md` §6.2, from the references
alone, at the engine constants' ceilings. The margin rule is 10. A plant below it is enlarged or replaced in the spec
folder, by a dated change, before the registration tag and never after a run.

**The plants.**
- **P1 to P9 are the design note's nine,** as in-process patches, each reviewed by a reviewer who is not the builder
  before the judge's tag. Several were caught in the note only by arms 1 and 2's rows (the table, the units row, the
  variable-torque row), so each is re-aimed at an arm registered here: the units at a drag declared per Hz (arms 3 and
  5), the mean-speed shortcut at arm 5's many residences, the sign of the load and the broken affinity at arm 3's
  closed forms, the slip at arm 3's stall, the reverse ion at arm 4's pools. They take 11 runs.
- **`LAWS.md` §11 governs the patches.** The builder reads both the note and the spec folder, and where the note's words
  and §11 differ, §11's law is the one to patch. Several plants are sharpened beyond the note's words, so that the
  references can size them: P9 is lagged one **step**, where the note says one stage (ruled to stand: the stage's form has
  no kind-local form and is ill-defined, the builder's answer to §12, item 11); P2 reverses the load's sign in the rates
  and the kinetic heat both; P5 books the drag heat from the mean speed since t = 0; P7 moves the ion rows by J⁺ and
  leaves the rotor, the records and the books on J; P8 advances the angle per fmol of cycles; and P3's slip mode has a
  twentieth of the capacity and no load.
- **No stop catches a plant on its message's form alone:** every stop path takes M1 and M2, P2's and P7's included, with
  their planted residuals (`LAWS.md` §11).
- **P10 to P21 are added,** as record and mapping plants that the judge forms from honest rows (P14's series are the
  references'), so that every criterion has a plant. They take no run. **Every other sub-rule** has a judge self-test on a
  fabricated set, T1 to T18 (`CRITERIA.md` §6.4), where no plant can reach it.
- **P21 reads the ratio** at all three places: `G6b`'s and `G6c`'s forward means both lie near 100 by design, so a
  forward count's z would not catch it at `G6b` (the builder's answer to §12, item 10).
- The author's desk check on neighbouring inputs (§13) found every plant it sized clear of 10 by at least a factor of
  14.

## 5. The order of work and the tags

1. **This document and the spec folder.** The criteria tag: **`rotary-load-criteria-<date>`**. Bands, counts, classes,
   windows and ceilings are fixed from here, with one route to correct a bound (`CRITERIA.md` §10) and one for the engine
   constants (§11 there).
2. **The spec auditor** reads only the spec folder, and reports what is refused, what passes with nothing judged, and
   what an honest run would fail: before the references' tag if its findings change what they publish, and always
   before the judge's tag. It re-runs its reader on an amended head before that head is tagged.
3. **The references agent** writes the references, the invented files, its checks (`SPEC.md` §8) and the plant sizes. If
   a margin is below 10, the author changes the plant first. Tag: **`rotary-load-references-<date>`**. The build may
   begin at this tag, after liquid routing (D430, item 3).
4. **The judge's rules** are written from the spec, untagged, before any engine code exists (D308). The engine constants
   are symbols in them.
5. **The builder** builds the engine's pieces, then the worlds and the exporter from `TABLE.md`, the format sample and
   the nine patches. It smokes invented worlds at every registered step with X2 on (§8), so that a step the engine
   refuses is found and changed by a dated commit before the tag. It derives the engine constants and reports them to
   the lead.
6. **The author files the engine constants note** by a dated commit (`CRITERIA.md` §11). The plant reviewer reviews the
   nine patches (each changes exactly its declared thing and is applied in-process on a clean snapshot) and confirms the
   constants against `src/`. The lead records each patch's sha256.
7. **The judge's reader** parses `reference_invented.json`, then runs C0 on the references, reads the constants note,
   parses the format sample (`TABLE.md` §7) and a meaningless sample of the strings note's layout, and passes its
   self-tests T1 to T18, each with its stated outcome (`CRITERIA.md` §6.4). Tag: **`rotary-load-judge-<date>`**. A
   registration names a reader that exists (D308).
8. **The lead's C0 dry run:** the tagged judge's C0 on the tagged references, printing names and pass or fail only, so
   that a fault has a remedy. At judgement it is repeated.
9. **The rehearsal** (`CRITERIA.md` §10): the builder runs `inputs_invented.json`'s worlds through the registered
   exporter, as labelled development runs, honest and with the patches, X2 on the honest ones, with the lead's
   `registered_strings_rehearsal.json`. The judge scores the table end to end against `reference_invented.json`. Its
   worlds include a stall, so that filed constants too small for the engine are found there, and an arm 4 start whose
   cancellation factor (`SPEC.md` §7) is at least `W4a`'s, for the starts of the voltage and the speed. An honest miss
   is a defect to fix, or a bound to correct by §10's route, before any registered run. A plant caught by a path its
   row does not name is renamed there, by a dated change, and never after a run.
10. **The registration tag `rotary-load-registered-<date>`,** at the head that merges main, the spec, the references, the
    build, the patches and the judge, before any registered run. At that head the lead re-runs the builder's checks, the
    judge's tests and C0, regenerates the format sample and compares it, and makes a trial merge.
11. **The strings tag `rotary-load-strings-<date>`,** on the next commit, which holds only `registered_strings.json`: its
    `revision` is the registration tag's, and it names the constants note with its sha256. Before this tag the lead
    checks the note by parse against the builder's declared worlds, with no run. A typo is corrected by a dated second
    note with its own tag, before any table is hashed, and never after.
12. **The runs:** all four arms from a clean frozen snapshot of the registration tag
    (`scripts/gates/freeze_snapshot.py --scope full --require-clean`), detached, one thread each, cold (no compilation
    cache), on CPUs the lead allots, on one machine; X2 on the honest runs of arms 3 to 5, and none on the plants or arm
    6. The lead records the tables' hashes; the judge runs C0 on the references, then opens the tables. A retry runs only
    what the judge's `retry_owed.json` names, in `table-retry/`.
13. **The checker,** then the record and the decision entry.

## 6. The verdicts, and what they decide

`CRITERIA.md` §8 gives the rules.
- **FR-61 reads arms 3, 4 and 5,** on three lines (the loop with a chemical source; the pools, torque and lock; the
  fluctuating torque), and plants P5, P6, P8, P9, P13, P15, P16 and P17. A pass qualifies the rotor axis's free and
  turned rotors for the registered kinds of declaration: a drag in either convention, a scheduled torque, a lock, and a
  chemical source with the drag in its loop, at a held drive and with finite pools.
- **FR-62 reads arms 3 to 6,** on four lines (the loop, the finite pools, the fluctuating torque, the register), and
  plants P1 to P4, P7, P10 to P12, P14 and P18 to P21. A pass qualifies `cells.cycle.ion_rotary_step@1`'s rates, loads,
  shares and books in the mean flux, at a held drive and with finite pools and a capacitor, and the register as its
  discrete check.
- **The registered verdict is one part of each request's acceptance.** The other is arms 1 and 2's independent
  acceptance (D430). The lead's record states both, and a request is accepted only when both pass.
- **An inconclusive verdict is not a fail,** and the retry is the only answer to it (D271). A fail is final for this
  registration. Its diagnosis is non-blind and labelled, by someone other than the author, the judge and the checker,
  and any new run is a new registration.
- **A pass lifts nothing that version 1 refuses:** labels on a row that a turning population moves, general binding
  closures, the trapezoid heat booking beside a rotor, every composite operator but `cell_owned_compartments@1`
  (`cells.operator.liquid_routing@1` among them, the note's §14.4), a torque that depends on the angle, and rotors beside
  an operator that opens, closes or retires slots.

## 7. X2 (D412, D417)

- **Every honest run of arms 3 to 5,** judged, support and retry, carries X2 at the cap 2 × 10⁻³ (`CRITERIA.md` §12):
  these arms judge heats, works and an energy identity on ARS(2,2,2) worlds, so D412 selects X2. The cap is FR-8's, the
  value of D414's confirmation and of D424's fallback, fixed here before any run (D224 gives none by default).
- **Arm 6 is exempt:** X2 runs on ARS(2,2,2) alone, and the register is exact events.
- **The plant rule for X2:** plant runs carry no energy check (D417, reading 1), so that each plant is caught by its
  named check; no plant here is aimed at X2. `energy_check` is the one allowed difference between a plant's execution
  and its honest run's, and the judge checks both sides (D417, reading 3).
- **An honest run that X2 stops or refuses, by its per-row cap or its whole-run conditions, fails,** as any energy
  check's stop of an honest run does. **A refusal of a step at admission** by X2's step group is kind `domain`: refused,
  not failed, and the step smoke exists to prevent it.
- **Exact-step worlds** (arms 3 and 5): X2 counts no step there, its order condition is then skipped and its held-step
  cap not reached, but its per-row check still binds, with its floor alone (the builder's answer to §12, item 5). The step
  smoke must show it at every registered step.
- **A departing execution:** an honest run without X2, with another cap or with another material tolerance is refused,
  its readouts judged and a fail standing, since it is still the registered world (D414: X2 changes no honest value). A
  plant run that carries an energy check is unscorable.

## 8. The first-run rule, and the step smoke

- **A registered world first runs in the judged run itself** (FR-45's rule, recorded in D406). It binds every role: the
  builder, the plant reviewer, the judge, the checker, the spec auditor and the lead run no registered world on the
  engine before the registered run. Development, the patches' tests, the format sample, the smoke and the rehearsal run
  invented worlds only, by `TABLE.md` §7's definition. A parse-only pass of a registered declaration, with no step taken,
  is not a run: the lead's strings check and the builder's echo check may parse the registered worlds.
- **The registered worlds differ from the worked examples** printed in the design note and the requests, by a factor of
  at least 2 in a dimensionless group their outputs depend on, or by their schedule, so that the builder's own rows,
  which use those examples, run no registered world:
  - **arm 3's ladder** differs from the note's in its drag group r b⁺ (near 0.005, 1.3 and 20, against the note's 0.029,
    2.9 and 290), at A = ln 200 against 6. Its steps per turn (three against ten) only rescale the outputs, so they are
    not counted. Its other worlds differ by a torque, a load share other than 0, or the drive's sign;
  - **arm 5** has 18 switches and its own levels and drags: its free rotors' τ/γ differ from FR-61's example by a factor
    above 4;
  - **arm 6's** forward and reversed worlds differ from the note's register probes by a factor of 2 in A − w. Its stall
    world differs in its drive (4 against 3 k_BT), which no stall statistic reads, and in its mean counts, which the note
    does not print: the builder confirmed from the probes that it fits this rule (§12, item 10).
- **The builder's own rows are bound too.** Its host rows (the note's §14.4, the row at stall among them) and its tier
  worlds A and B (§14.7) each differ from every registered world by `TABLE.md` §7's rule before they run: world B's leak
  gives it another network than arm 4's, and world A's free rotors are checked against arm 5's.
- **A step's heat must not fall by half.** The engine combines a kind's rates by the explicit pair's weights, δ ≈ −0.707
  and 1 − δ, and its dissipation check refuses a step whose heat increment is negative (the note's §14.1, item 9); an
  honest run so stopped would fail. `SPEC.md` §8, check 12, has the references confirm that no heat's rate falls below
  half its start value within any registered step. The author's desk check found the smallest ratio 0.986 on
  neighbouring arm 4 worlds.
- **The step smoke.** Before the judge's tag, the builder runs invented worlds that keep the groups a refusal depends on
  (each registered step against its world's rates, X2's step group, and each exponential argument's absolute sum of
  parts against the declared bound, `LAWS.md` §9.4) at every registered step, with X2 on at the registered cap, so that
  a step or a stage that the engine or X2 refuses is found and changed by a dated commit before the tag. In
  the exact-step worlds of arms 3 and 5 it also shows that the energy ledger's residual stays within X2's floor at every
  row, and in arm 4 that the material ledger stays within 10⁻¹¹ fmol.
- **A registered step that the engine refuses in the registered run:** a refusal of kind `domain` leaves the run refused
  and its arm at best inconclusive, and a stop by a check, X2's included, fails it (`CRITERIA.md` §3.7). No run is
  repeated at another step.

## 9. The engine constants: a dated route

The root's tolerance names three constants of the engine's solve: the bracket's guaranteed halvings L_br and the two
terms' evaluation bounds c₊ and c₋ (`LAWS.md` §9). The judge holds them as symbols, because it is written before the
code.
- **Ceilings fixed now:** L_br ≥ 52, and c₊, c₋ ≤ 1024. Every plant margin is formed at the ceilings, so no margin rests
  on the filed values.
- **The builder derives the values** from its code, never from a registered world and never by a fit; the author files
  them in a dated note (`spec/ENGINE-CONSTANTS-<date>.json`, with its derivation) before the judge's tag; the plant
  reviewer confirms them against `src/`, and the checker against the registered snapshot; the strings note names the note
  and its sha256.
- **c± are derived over a declared domain:** each exponential argument's parts, as the engine sums them, have an
  absolute sum at most the note's `argument_bound`, since an argument's rounding grows with the absolute sum of its
  parts, not with its value. The filed value is the derivation's, never raised toward a ceiling. The build refuses a
  stage outside the domain (kind `domain`, named by the exporter's naming pass), and the step smoke looks for one.
- **A root defect is inconclusive, not failed** (the lead's ruling of 29 November on B12). The engine reports a stage's
  validity only as yes or no, so a stage whose root is non-finite, or whose arguments leave the domain, refuses its
  step with kind `domain`: the run is refused and its arm at best inconclusive, never a pass. A root error that the guard admits is
  seen only through the judged entries and the rotor's two ledgers at their bounds. A stop that names a stage's
  residual needs a core change (named stage residuals in the step's refusal), logged as a follow-up outside version 1.
- **A note missing or refused** leaves every entry formed at the ceilings, a fail standing, and arms 3 to 5 at best
  inconclusive.
- **A change** before the registration tag is a new dated note, re-derived and disclosed, with the criteria and the judge
  re-tagged. **After a registered run nothing changes.**

## 10. Not judged here, and why

- **Arms 1 and 2:** the independent acceptance (D430).
- **The register with finite inventories,** and with the capacitor's charge at each event: D430's Q4 (a) defers the
  capacitor; the finite-inventory register has no closed-form statistics, since its rates change with its inventories;
  FR-62's finite reservoir is judged in the mean flux (arm 4).
- **The force-table readout:** Q6 (a), logged as waiting for the first rate law that reads a measured table.
- **Version 1's refusals,** each refused by name in tier rows: labels on a row a turning population moves, general
  binding closures, the trapezoid heat booking beside a rotor, every composite operator but `cell_owned_compartments@1`
  (by the composite's allow-list, the note's §14.3), a torque schedule with no supplier, a torque that depends on
  the angle, rotors beside an operator that opens, closes or retires slots, and the declaration's own refusals (a drag
  that is negative, not finite, or zero on a free rotor; a missing convention; a rotor with no supplier of torque; two
  populations on one rotor; a load share outside [0, 1]; |X| above 80).
- **The same load as a torque and as a held neutral pair** (the note's test-only law): a tier row.
- **A rotary population beside a leak of another ion,** the note's composed world: a tier row (D187, rule 1). Arm 4's
  references have no leak, whose law this folder does not declare.
- **D148:** worlds that declare no rotor stay bit for bit, by the build's gates.
- **The shared energy ledger's sight of one rotor:** its floor lies above a single rotor's works in these worlds. The
  rotor's own two ledgers, and the judge's comparisons, carry that check.
- **X2's own correctness:** D224's qualification.

**What the registered comparison cannot show:**
- the split of heat between the kinetic step and the drag, or the one-way counts under drag, beyond the model's terms;
- that the engine's solve meets its own residual bound at a stage that no output shows;
- **a root defect, as a fail:** one that the root's guard catches leaves its run refused and its arm inconclusive, not
  failed, since the engine names no stage residual (§9); one that the guard admits, below the judged entries' and the
  rotor ledgers' bounds, is not seen;
- **how far the filed constants widen the bounds:** c± enter the R tolerances, through e_j, and K₄, so filed values
  above what an engine needs also widen class S's τ and its order threshold of 10 e_round, and can change which retry is
  owed; every plant is sized at the ceilings, so no plant's power rests on the filed values;
- **an understated `max`** in arm 4 above every value that C0 can form from the file: it narrows a bound and never
  widens one (an inflated `max` is refused, `CRITERIA.md` §4);
- any difference below a stated tolerance or τ;
- that a restart was a restart, and that a patch was the reviewed one: the checker's;
- a coarse run that a retry drops, below `CRITERIA.md` §3.3's bound for it: its claim is dropped, not passed;
- a load error in the register below the Z statistics' reach: a shift δ in one rate's exponent fails that count's z_mean
  only above about 6/√(μM), near 0.013 at `G6b`'s means, and z_L only above six of the ratio's standard errors, near
  0.019 at `G6b` and 0.014 at `G6a` and `G6c` (LAWS.md §8, at the registered means);
- the exporter's mapping of refusal kinds, beyond what a message's M1 form shows (`CRITERIA.md` §3.6): the checker's;
- the register's family with finite inventories or with charge;
- how a hold is realised: only that the drive stayed constant within the bounds.

## 11. What it costs

| Work | Agent-days |
| --- | --- |
| References: roots and closed forms, arm 4's trajectories by two methods, the register's moments, the plant sizes, the invented files | 1–1.5 |
| Builder, beyond the engine's build: worlds, exporter, format sample, the nine patches, the smoke, the constants' derivation | 1–1.5 |
| Judge: reader, C0, the sample's parse, scoring, self-tests | 1–1.25 |
| Spec auditor | 0.25–0.5 |
| Plant reviewer | 0.25–0.5 |
| The rehearsal: the invented runs (builder) and their scoring (judge) | 0.25–0.5 |
| Checker | 0.25–0.5 |
| The spec folder's later dated commits | 0.25–0.5 |
| **Total** | **4.5–6.75** |

The design note's line for the protocol, the references, the judge and the register's arm is 1.25 to 1.75 agent-days
(its §10). The difference is the spec audit, the plant review, the rehearsal, the constants' route, arm 4's two-method
references, and the checker.

The note's §14.6 prices the protocol's agents other than the builder at 2.25 to 3.0 agent-days, and the builder's part
at 0.75 to 1.0. This table is higher, by the same items.

**CPU:** 55 registered runs (arm 3: 35; arm 4: 8; arm 5: 9; arm 6: 3) and at most 5 retry runs. 41 of them are honest
runs of arms 3 to 5, which carry X2. By the note's §14.6, each such run costs about three times its step's work and a
second compiled program, and until `x2-cache-key` lands each run length takes its own compile, of 78 to 100 s on
MT-1b's world. Each register world is about 1.7 million events over 2,048 lanes. **About 2 to 3 CPU-hours,** one thread
each. Earlier versions of this line said 1 to 1.5, before X2's cost was read, and 2 to 4, before arm 3's ten worlds
outside the ladder went to one step.

## 12. Open questions, their answers, and the questions for the builder

**Answered on 29 November,** by the lead or by the builder from the code, and folded in (`spec/CHANGES-2026-11-29.md`):
1. **Holding the moved ion** (arms 3 and 5): yes, for a neutral ion, by declaring both of the law's ion rows held
   (the builder). `SPEC.md` §1.
2. **The two operators:** no registered run declares `cell_owned_compartments@1` or `passive_routes@1`; both are tier
   rows only (the builder). §2.
3. **Arm 5's switching times:** the stated rule's literals stand, with no second phase (the lead).
4. **The note's §13 and §14:** read and folded in, at the lead's direction.
5. **X2 on exact-step worlds:** accepted; its per-row check binds there with its floor alone, and the step smoke shows it
   (the builder). §7, §8.
6. **P3's test law:** the strings note names its ID (the lead).
7. **M1:** the engine's own form, from liquid routing's landing (the lead). `TABLE.md` §5.
8. **P18 as a record plant** stands (the lead).
9. **The material tolerance** of 10⁻¹¹ fmol is met (the builder); its reason is `SPEC.md` §2's formula.
10. **`G6b`** fits the first-run rule (the builder). P21 reads the ratio at every place (the lead's ruling).
11. **P9's step lag** stands (the lead, on the builder's reading that the stage's form has no kind-local form).
12. **Arm 3's ten worlds outside the ladder** run at one step, 1/16 s (the lead).

**The builder's questions B1 to B15,** engine facts on which the second round's strict readings rest, answered on
29 November from the code (no registered world run), with the lead's rulings, and folded in as parts 3 and 4 of
`spec/CHANGES-2026-11-29.md`:
- **B1, the drag heat:** booked as N_r γ ω² from the declared drag, never as W_p + W_x, and exactly zero at γ = 0. The
  `Z` worlds' `drag_heat` stays class E.
- **B2, the lock:** every series but `omega`, the voltage among them, is held bit for bit, since the voltage is solved
  from unchanged charges at every row and stage. C4.3's lock stays class E.
- **B3, the restart with X2:** bit for bit in one process, X2's run-level record included. Across two processes it
  rests on programs compiled again giving the same bits (one machine, one thread, one build), which the build shows by
  a tier row and the rehearsal's restart shows again. The registered restart loads in a second process
  (`TABLE.md` §3), and C4.3's restart stays bit for bit.
- **B4, the shared ledgers:** their names, units and forms are the engine's, all cumulative from t = 0. P7's stop is
  by `local` (the material role in the strings note) or by the energy ledger; no charge ledger sees it, since it moves
  the ion at both ends alike, so the charge path is dropped (the lead's ruling).
- **B5, the rotor's ledgers:** they compare what `LAWS.md` §4 says. A wrong root shows in both, so their bounds carry
  the solve's share.
- **B6, X2's block:** exactly `check` and `integration_error_cap`, with no defaults; the exporter writes them as `id`
  and `cap`. X2's rule constants are module constants.
- **B7:** the exact-event family takes no material tolerance; arm 6 echoes null.
- **B8:** a held ion reads back as amount over volume; a per-Hz drag is kept as declared and converted once at parse.
  P6's echo is bounded to its two forms (`TABLE.md` §4).
- **B9:** `omega` at a row is the engine's readout at the row's state, a schedule's new value in force at its own time.
- **B10, the argument domain:** no refusal bounds the exponentials' arguments today, so the build adds one, on the
  absolute sum of each argument's parts (the lead's ruling; `LAWS.md` §9.4, `CRITERIA.md` §11). A part that holds the
  voltage counts both node potentials (B15).
- **B11:** booleans are kept as booleans; the build gives the lock an integer-only parser (the lead's ruling).
- **B12, a root's stop:** the engine has no such event, since a stage's validity is a yes or no. The root's guard stays a
  `domain` refusal, and a root defect is inconclusive, not failed (the lead's ruling withdraws the second round's
  `check` form; §9, §10). Ledger and dissipation stops are in M1's form; X2's stops carry it by the registration tag.
- **B13, the end-of-run pairs:** an engine helper forms each ledger's pair from the engine's own functions, X2's pair
  alone standing for the energy ledger under X2 (the lead's ruling). `CRITERIA.md` §3.7's rule on `checks` can catch only
  an exporter's fault.
- **B14, the start voltage:** each node declares a charge anchor that its inventory must match within the parse's
  allowance, and arm 4's worlds name the outside node as the gauge (`closure.gauge_reference`), without which the
  engine refuses them (`SPEC.md` §1). How V(0) is formed is B15's.
- **B15, the voltage's parts, and the start:** at t = 0 the engine's field solve reads the declared anchors alone, so
  arm 4 declares each anchor as ±C V₀, signed so that V_PN(0) = V₀, and V(0) is never a sum of the pools' cancelling
  charges (`SPEC.md` §1). ω's start therefore takes no voltage term: the lead's ruling withdraws the voltage allowance
  that the auditor's second round had led to. A part of an argument that holds the voltage counts the two node
  potentials, |φ_P| + |φ_N| (`LAWS.md` §9.4).

## 13. Disclosures (29 November 2026)

**Read, by the brief:** the design note at 6fd4dd85, by `git show`, whole; the lead's relay; D187, D308, D327, D412,
D417, D430 and D432; and liquid routing's protocol and spec folder at `liquid-routing-amendment-7-2026-11-28` (the
protocol, README, SPEC, LAWS, READOUTS, CRITERIA, TABLE, the structure and some entries of `inputs.json`, amendments 1
to 7, and the reading note of 28 November).

**Read beyond the brief:**
- FR-61 and FR-62 in `docs/FEATURE_REQUESTS.md`, with their index rows.
- D224 (X2's adoption, with its amendment of that day), the lines of D424 that name X2, the passage of D406 that holds
  FR-45's first-run rule and its X2 question, and the lines of D426 that name its first-run rules.
- **D414, used:** it was printed by the range that holds D412 and D417, and its confirmation is cited for the cap's
  reason and for the rule that a departing execution leaves an honest run the registered world (§7).
- **Cited through liquid routing's text, not read:** D143, D148, D271, D345, D346, D366 and D370, as that protocol and
  its spec folder state them.
- **Printed in passing** by the ranges read: D188, D189 and the start of D190; D309, D310 and the start of D311; D328,
  D329 and the start of D330; D413, D414, D415, D416 and the start of D418; the starts of D225, D226 and D407; D431; and
  the heading lines of D143, D148, D175, D271, D339, D366, D370, D424 and D426.
- `validation/assembly_lineages_v2/agreement.py` at main, whole, whose spread rule `CRITERIA.md` §3.5 states.
- `/mnt/workspaces/Cells/lead-tools/privacy-scan.sh`.
- The subject lines of main's commits from 618efdb4 to 836d0ccb, among them those of the design note's later version
  (aa816fe2, 69685eec), whose §13 and §14 this author read later at the lead's direction (below), and git's worktree
  and branch listings.

**The design note's probe numbers, seen** (its author's development evidence of 25 November): the ladder's speeds 188.0,
181.1 and 3.92 rad/s and drag shares 0.5%, 46% and 99.7% (A = 6 k_BT, ten steps per turn, b = 300/s, drags 0.001, 0.1
and 10); the stall torque 39.3 pN·nm and the slope 255 pN·nm/V; the closed form's check to 1.0e-41 over 40 cases; the
register's 64 lanes exact, its heat within 7.1e-15 k_BT, its 512 lanes with |z| at most 1.4, ln(n⁺/n⁻) = 0.987 ± 0.010
and −0.011 ± 0.010, and one finite-inventory run of 48,521 events ending at 0.954; the timings 55 s and 6 s; the
plants' sizes (24 against 1.4e-11; 148, 403 and 1097; 0.048 steps/s and 7.5%; 20.1 and 0.95b; 12 against 24; 628.3 for
100 and 5 for 31.4; 6.0e8); the shared ledger's floor of 2e-8 pJ with its ratios 1.2, 0.6 and 0.4; one ion as 1.66e-9
fmol; and the tier file's 45, 28.9 and 25.5 s. **None sets a number here:** the registered worlds differ from those
examples (§8), and every tolerance is a formula.

**Read after the first draft, at the lead's direction (29 November):** the design note's §13 and §14 at faa0bb6b, whole,
and its section headings; nothing else of that version. The file was saved whole by `git show` to the author's scratch
folder, and only those sections were opened. The figures seen there, the builder's plan
step's development evidence:
- the register at 64 lanes on main 618efdb4: its net counts' z of −1.626, −0.936 and 0.244 at w = 2, 3 and 4, its
  one-way ratios 2.528, 0.974 and 0.371, its supplies equal to the net steps, and its heat within 7.1e-15 k_BT;
- the cycle laws' count (19, 17 on the kind) and the kinds' (six);
- the tableau's δ ≈ −0.707 and the ratio 0.41;
- X2's cost (three times a step's work, a second program, a compile of 78 to 100 s) and its probe of 55 to 60 s;
- the price (8.6 to 11.9 agent-days, the builder's 6.35 to 8.9, the other agents' 2.25 to 3.0, the builder's part of the
  protocol 0.75 to 1.0) and X2's 0.5 to 1.5 CPU-hours for 10 to 20 honest runs;
- the tests' seconds (53.8, 12 to 15, 55 to 70, 25.5, 82.5 and 83.9, and 85 to 95).

None sets a number here. §14.8 names the plan's probe folder, which this author did not open.

**Read for the dated round of 29 November, as text, whole:** the builder's answers, relayed by the lead
(`/mnt/workspaces/Cells/fr61-62-protocol-20261129/BUILDER-ANSWERS-RELAY.md`), and the spec auditor's findings on 609af8ef
with the lead's ten rulings (`AUDITOR-FINDINGS-RELAY.md` there). Not read: the auditor's folder or its `out/`, which
holds its reference values. The figures seen there:
- the builder's, from the code and from the registered inputs' expected means: X2 counting a step above 1000 ε M, its
  per-row floor of 2.5 ε k M, and P21 on the forward count's z at `G6b` near 3, with a margin near 0.5;
- the auditor's, from its float64 stand-in (an implementation of its own, not the engine), described here by kind only:
  the stall world's bounds failing at small evaluation constants and passing at larger ones; a root error above the
  stall's bound passing at a larger filed constant; a planted offset of a coarse run's voltage that a retry drops; and a
  small shift in a rate's exponent that passes every Z statistic. From the text: counts of arm 4's unjudged rows as
  written, the honest set's outcomes, and the ratio's standard errors.

None of the auditor's stand-in figures enters the spec or this document, which names them by kind. The figures this
round states (16 and 21 standard errors, and the Z statistics' reach near 0.013 to 0.019) are this author's own, from
the registered inputs and LAWS.md §8.

**Read for the follow-up round of 29 November, as text, whole:** the builder's answers to B1 to B14
(`/mnt/workspaces/Cells/fr61-62-protocol-20261129/BUILDER-ANSWERS-B1-B14.md`) and the lead's rulings on them
(`LEAD-RULINGS-B1-B14.md` there), with the engine's module and function names that the answers cite; and, in this
session's opening status, the subject lines of main's five latest commits, to 9708e408. The answers name the builder's
probe script and its output in the builder's plan folder, which this author did not open. The figures seen there:
- the probe's, on an invented world (one cell and one finite outside node, every permeability zero, no held bath):
  after 20 host steps the whole state and the voltage bit for bit their start's; an invented 25 mV start across 0.3 pF
  read back within about 5e-12 mV;
- the engine's, from the code: the cycle kind's refusal of |x| above 80 per mode, and the rotary step's of |X| above 80;
  the energy ledger's tolerance of 2e-8 pJ plus 2e-3 times the flows, for ARS(2,2,2); the dissipation check's tolerance
  of 1e-12 pJ; X2's allowance 2.5 ε k M + Σ|a|/16 and its module constants (the fraction 1/16, the band [3.5, 4.6], the
  counting factor 1000, the held cap max(8, ⌈0.02 × counted⌉) and the floor's 2.5); and c± within 1024;
- the revisions the builder read: main 618efdb4 and 9708e408, liquid routing's branch `lr-lift` at 24625b39, and the
  design note at faa0bb6b.

None sets a number here: the spec names the domain's bound and X2's constants without their values, and the 10⁻⁶ mV
tolerance and every other number stand as they were.

**Read for part 4 of 29 November, as text, whole:** the spec auditor's second round at 4d7c609f with the lead's rulings
(`/mnt/workspaces/Cells/fr61-62-protocol-20261129/AUDITOR-ROUND2-RELAY.md`), with its later update on the builder's
answer B15, which names `BUILDER-ANSWER-B15.md`; that file was not opened. The relay states that every figure computed
on a registered world was removed, and none is in it. Seen there: the builder's probe on an invented world, in which a
start voltage declared through anchors of ±C·V₀ came back exactly V₀; and the gauge at 0 V. The class enumeration
that this round re-ran (`enumerate_classes_v2.py` and its output, in the author's scratch folder) reads `inputs.json`
alone: under the old wording it found one entry, `T5f`'s `omega` at the horizon, a structural zero outside class E,
and under part 4's none.

**Read for part 5 of 29 November, as text, whole:** the spec auditor's third round at d2edd4d6 with the lead's rulings
(`AUDITOR-ROUND3-RELAY.md`, beside the others), which reports its battery of 170 cases and holds no figure of a
registered world. The author's desk check of part 5's rule for arm 4's `max` (`desk_c0_max_state.py` and its output,
in the author's scratch folder), on a neighbouring world with a forward relaxation, a torque reversal and a lock, found
that m moves monotonically on every segment; that each root term's maximum outside the lock lies at a state inside its
segment's range, where its recomputation agrees; that every unlocked output's |j*| and |w*| lies at or below `max`;
and that a lock output's |w| would exceed `max.w`, so the lower bound skips the lock's outputs.

**Not read:** engine source, tests, run output, the builder's plan folder and branch (its probe among them), the design
note's sections of faa0bb6b other than §13 and §14, any reference, the judge's or the builders' code, the auditor's
folder, and `lean/`.

**The author's desk check,** on neighbouring inputs only (other concentrations, capacities, capacitances, torques and
voltages than the registered ones), with this author's own decimal, NumPy and SciPy code and no engine, on 29 November,
in `/mnt/workspaces/Cells/fr61-62-protocol-20261129/author-scripts/` (its scripts and outputs):
- **It found:** the three rungs' drag shares near 0.1%, 25% and 95% at λ = 0; the lag plant's map contracting so fast on
  the middle rung that its speed is honest again by the first output while its angle keeps an offset of order 10⁻² rad
  (so P9 names the angle); the kinetic heat's sign kept under P4 at its places; arm 4's dynamics, a forward
  relaxation, a reversal past stall and a
  lock, with step-halving at order 2.00 to 2.01, the error at a third of 3 est, and differences hundreds of times
  10 e_round; every engine plant's distance at least 10⁵ times its tolerance at the ceilings, and the first-order map
  (P14) 140 to 250 times 3 est with its order near 1.0. The other record and mapping plants were sized by hand from their
  definitions, far above 10; the references compute every margin.
- **The criterion formulas, run:** a float64 honest stand-in of this author's own (a 60-halving bisection for the root,
  the two-stage pair's combination, the bookings), on five neighbouring arm 3 worlds (four at 1/256 s, one at 1/16 s;
  their middle rung at the drag group's earlier 2.6), used at most 0.20 of
  any R bound with c± = 4 and at most 0.009 at the ceilings; P4's planted series, through the same bounds, exceeded them
  by 10¹⁰ or more.
- **Check 12, after §14 was read:** on neighbouring arm 4 worlds at all four of arm 4's steps, the smallest ratio of a
  heat's rate at t_n + γ_a h to its rate at t_n was 0.986 (`check12_heat_ratio.py`).
- **What it changed:** arm 3's steps per turn, from 8 to 3, and then, at the advisor's check that steps per turn only
  rescale the outputs, its two lower rungs from 2⁻¹⁴ and 2⁻⁷ to 2⁻¹⁶ and 2⁻⁸ pN·nm·s/rad, since they lay within a
  factor of 2 of the note's two lower rungs in every group; P9's named series, from the speed and the angle to the angle
  alone; `W4b`, redrawn as `W4a`'s mirror, since its first form moved too little to resolve its differences; and arm
  4's horizon, steps, capacitance and count of rotors.
- **Computed on registered inputs, which are inputs only:** the stall torque, from the declared levels and T's double;
  the switching times by their stated rule; the output grids; and the groups r b⁺, for placement. No reference value of a
  registered world was computed.

**The advisor** reviewed this author's approach before the drafts, and the drafts before they went to the lead.
