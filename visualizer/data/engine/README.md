# The engine's own declarations, as the viewer reads them

`declarations.json` is the engine's declarations manifest (`cells.declarations@3`), written by
the engine's own command and copied here unchanged. Its format is the engine's page
`docs/library/DECLARATIONS_FORMAT.md`: that page and the file's `kind` are the contract. The
file states the revision it was written from (`revision`, `dirty`, `origin`) and holds no time
stamp: the same tree gives the same bytes.

It is the whole truth of what the engine declares: every registered law, kind and operator,
and every active model. The engine map
(`tools/extract_architecture.py`) takes from this file which operators, laws, kinds, family
operators and models the engine declares, and what each operator declares. What no active
registry declares is not shown as a piece. The build refuses a file of another major, one
written at another revision than the checkout it reads, and one written from a tree with changes.

Some things are still read from the engine's source, because this file does not hold them, or
does not hold them apart:
- the files, their sizes and imports, and the plan's shared-state table, which are not pieces
  (the table was out of the plan from the engine's docs reset of 30 November 2026 until main
  restored it on 4 December; the plan's gates are not read, since that reset, D454, replaced the
  working order they belonged to);
- five class attributes of each composite operator, read through the class this file names, and
  checked against the file where it holds them:
  - `RK4` and `ACCEPTS_WRITES`, which it does not hold;
  - `VIEW_FIELDS` and `CONTROL_FACTORS`, which split its `provides` (view fields, then readout
    columns) and its `controls` (control fields, then the availabilities it multiplies);
  - `VIEW_CHANGES`, which states whether a provider's change is scoped to configured slots;
- each model module's `MODEL_ID`, only to place a declared model on the part of the module that
  runs it, since a model's `module_path` here is the module that declares its structure;
- whether a model module defines `device_checks`;
- the protein atlas's check of each law record's identifier, whose laws are mostly the older
  families' and not in this file.

## How it is made

The viewer never imports or runs engine code in its own process. The manifest is made out of
process, in a checkout of the engine at one pushed revision of main, as a detached unit:

```bash
scripts/run_detached.sh viz-declarations-<revision> 3G --cpus 12-15,28-31 --oom-first \
  --runtime-max 900 --dir <a clean checkout of main at that revision> \
  --env PYTHONPATH=src --env JAX_ENABLE_X64=1 --env JAX_PLATFORMS=cpu \
  -- <the engine's Python> -m cells declarations --out <a folder under /mnt/workspaces/Cells>/declarations.json \
     --standing-out <the same folder>/standing.json --machines-out <the same folder>/machines.json
```

Then the three files are copied here byte for byte. Nothing edits them by hand. A reader checks `kind`
(or `format`) first and refuses another major. Since 16 December 2026 (D519) the second file,
`standing.json` (`cells.standing_manifest@1`), is the engine's standing record as the command
writes it at the same revision: for each piece and model the record states, its `status`, its
`status_source`, its one-line `scope` and, where there are several, its `records`; the six words
of `status_vocabulary` with the engine's own meanings. A piece it does not list is not stated.
The manifest's `status` and `status_source` are copied from the same record.

Since 22 December 2026 (D538) the third file, `machines.json` (`cells.machines_manifest@1`), lists the
molecular machines the engine declares: for each its ID, its form (`representation`), whether it runs,
the models it runs in, the pieces it binds with the role of each, what it models and what it omits, its
biological identity with its reference preparations, its builders, its sources and its `standing`, copied
from the same standing record. It is no part of `declarations.json`, whose pieces and models it only
names. One tool reads it: `tools/build_catalogue.py`, which copies a declared machine's form, models,
bound pieces and standing beside the overlay's record that names it, and refuses a line on a machine the
file does not list. No page reads the file itself. The map's part for declared machines is written by
hand (`data/architecture/overlay.json`, `models.declared_machines`), and a row of
`tests/machine_catalogue.test.mjs` holds its words, and the bench's, to this file.

In the same step the Laws library's files are made again from the checkout (`schema/LAWS_LIBRARY.md`):
`python3 tools/extract_laws.py` for its list (with the engine's companion file of standing,
`standing.json`, where it is here) and `python3 -I tools/extract_lean_claims.py` for the Lean
project's claims, from `lean/` as that checkout holds it. Between refreshes the claims stay of the
revision they were made at, and the page says which.

The Machines bench is made after the Laws library's list, never before it: `python3 -I
tools/build_catalogue.py` reads the standing file from `data/laws/pieces.json` (the copy the page's
one resolver reads) to refuse a level written by hand in a line on laws or in a machine's own
file, and stops where that list carries none. So the bench is made again whenever the standing
file or the machines file moves, even where nothing else of the bench has.

The V54 manifest was written on 22 November 2026 from a clean checkout of main
`cbe54031d0f3a98c1e846fe48259eab6c60b4d59`. It contains 51 laws, 5 kinds and 31 operators
across 11 active models, plus 127 legacy model IDs. The original export is in
`/mnt/workspaces/Cells/visualizer-analysis/declarations-cbe54031/declarations.json`.

The v59 manifest was exported from the clean main revision
`4fd3d0425a80c87eea55aa64c2a6cd365dcf5f95`. It lists 63 laws, six kinds and 35 operators,
with 14 active models. Piece identifiers follow `namespace.family.name@major`.

The 29 November refresh uses clean main revision `93df6f0501edf76eafdbfc1e3d71dd2370ded9ff`.
Its export lists 65 laws, six kinds, 37 operators and 14 active models.

The 3 December refresh uses clean main revision `0ee645318b60eaa7dc94cf4b86ecae9f72b729a4`.
Its export lists 69 laws, six kinds, 36 operators and 14 active models: four laws are new
(`cells.assembly_mechanics.pore_episode@1`, `cells.cycle.ion_rotary_step@1`,
`cells.cycle.nak_atp_mass_action_nonnegative@1` and
`cells.operator_representation.site_uptake_saturable_sink@1`), and the retired
`cells.operator.scheduled_compartment_wash@1` is no longer declared. Its rename map is the same
as the 29 November one.

The 4 December refresh uses clean main revision `1c75ec300d3115b9bcb77960029d859910c583fa`,
where the plan's shared-state table stands again. Its export lists the same 69 laws, six kinds,
36 operators and 14 active models as the 3 December one; only a declaration's line moved.

The 5 December refresh uses clean main revision `c2de9fc1f4c6ac7d49954145ea03118f96acc7c6`,
where the plan as it stood before the docs reset is archived
(`docs/history/CURRENT_PLAN_BEFORE_2026-11-30.md`). Its export lists the same 69 laws, six
kinds, 36 operators and 14 active models as the 4 December one.

The 6 December refresh uses clean main revision `b74e713dd6c96dcf09d6213586a61bd299394332`,
after FR-71 (D472) and FR-73 to FR-75 (D473). Its export lists the same 69 laws, six kinds,
36 operators and 14 active models as the 5 December one. Two declarations changed:
`cells.cycle.ion_rotary_step@1` now declares that it reads `cells.binding.rapid_binding@1` and
that its forms are `base`, and `cells.operator.size_threshold_division@1` admits a second
continuation, `both`, beside `first`. Its rename map is the same as the 5 December one.

The 7 December refresh uses clean main revision `850707327ed7050ce68f3d2e9e920027523b2c6e`,
after FR-72 (D475), the sparse Cholesky's 32-bit indices and level bands (D476) and the
compensated `total` ledger (D478). Its export lists the same 69 laws, six kinds, 36 operators
and 14 active models as the 6 December one. No declaration changed; ten pieces' declaration
lines moved. The kind contract's new `trapezoid_companion_fields` (D475) and the new ledger role
`produced_compensation` (D478) are not in it, since a kind's entry holds neither. Its rename map
is the same as the 6 December one.

A second refresh on 7 December uses clean main revision
`c7765550a0cbc0c60c930ea65ae5be353a00c2ea`, after FR-76 and FR-77 (D479), FR-78 (D481) and the
qualification of device row checks and vector windows on the L4 (D482). Its export lists 70 laws,
six kinds, 36 operators and 14 active models: one law is new, `cells.cycle.ion_rotary_serial@1`,
and `cells.kind.transporter@1` lists it among the 19 laws it hosts (18 before). Every cycle
law's general form gained a key, `serial_loaded`: it holds the new law's form, of the fifth
kinetics of that name, and is null on the 19 other cycle laws that carry a general form. Two
pieces' declaration lines moved. FR-78's couplings between rotors are a world's own declaration
and D482's admissions on a GPU are rules of the execution paths, so neither is in it; nor is
FR-77's wider range of bath steps, which an operator's entry does not hold. Its rename map is the
same as the first 7 December one.

The 8 December refresh uses clean main revision `386ba27aa96e9aaa2947b48cf47749ed01968fbe`, after
the spatial replay's revision 1.7 and recorder 0.3.0 (D484), FR-80 (D485), FR-81 (D486), and FR-79,
FR-82 and FR-68 (D488). Its export lists 74 laws, six kinds, 36 operators and 14 active models: four
laws are new (FR-82), `cells.cycle.proton_coupled_atp_synthase_stoichiometric@1`,
`cells.cycle.nadh_quinone_oxidoreductase_nonpumping@1`, `cells.cycle.quinol_oxygen_proton_cycle@1`
and `cells.cycle.pep_sugar_phosphotransferase@1`, and `cells.kind.transporter@1` lists them among
the 23 laws it hosts (19 before). A cycle law's count of a row may now be an exact integer affine
expression, written `{parameter, scale, offset}` (the format page, "Cycle laws"); the first is the
new synthase's count at `H@N`. Three pieces' declaration lines moved. FR-80's and FR-81's admissions
and refusals are checks made when a world is defined, FR-79 makes the same decisions faster, and
FR-68's provenance and audit are optional fields of a definition and a command, so none of them is in
it. Its rename map is the same as the second 7 December one.

A second refresh on 8 December uses clean main revision `be5d76b46e428594008256caee1eef17ea4f4a76`,
after FR-83 (D489). Its export lists the same 74 laws, six kinds, 36 operators and 14 active models
as the first 8 December one. No declaration changed; two pieces' declaration lines moved
(`cells.kind.rapid_proton_buffer@1` and `cells.operator.scheduled_bath_composition@1`). FR-83's
admission of a scheduled bath on a buffered held bath is a check made when a world is defined, and
the buffered variant it runs is the same operator's, under the same ID, so neither is in it. Its
rename map is the same as the first 8 December one.

The 9 December refresh uses clean main revision `4331d97c2d7e4c065327366ccecbca38a32fa42d`, after
FR-85 and the alignment of documents and of the spatial replay's validator (D490), and the first
phase of FR-84 (D491). Its export lists 74 laws, six kinds, 37 operators and 14 active models: one
operator is new, `cells.operator.continuum_field_exchange@1`, in the event map and with a split
part, and `cells.model.resolved_pump_composite@1` lists it among its rows (29, 28 before).
`cells.kind.transporter@1` gained FR-85's experiment key `rotor_coupling_controls` and one record,
`rotor_geared_turn_rad` (cumulative, in rad), kept by a world that schedules a rotor's direction;
the scheduled `direction` and `drag` are keys of an entry of `rotor_controls`, which a kind's entry
does not list. Two pieces' declaration lines moved (`cells.kind.transporter@1` and
`cells.operator.liquid_routing@1`). The new operator's quantity for other operators to read,
`port_concentration_mM`, is not in it: no operator's quantities are, and the format page names
none. Nor are its first phase's admissions and refusals, liquid routing's refusal of it by name, or
the composite's admission of it beside rotors: they are checks made when a world is defined. Its
rename map is the same as the second 8 December one.

A second refresh on 9 December uses clean main revision
`8cd57e352b263754abc5ebe2b27cf44c184d3263`, after D492, which changed no engine source: notes on
reading a coupled group's drag heat in two design notes, the landing gate's check of the spatial
replay's parity before its lock, and tests. Its export is the same as the first 9 December one but
for the revision it states: 74 laws, six kinds, 37 operators and 14 active models, no declaration
changed and no line moved. Its rename map is the same as the first 9 December one.

A third refresh on 9 December uses clean main revision `d7788d4c49531ba38e75a44a677da11012ef2531`,
after FR-86, FR-68's joint-feasibility certification, FR-84's hardening and two merges of the Lean
proofs (D493). Its export lists 75 laws, six kinds, 37 operators and 14 active models: one law is
new, `cells.cycle.proton_coupled_multi_atp_synthase@1`, and `cells.kind.transporter@1` lists it
among the 24 laws it hosts (23 before). A cycle law's count of a row may now also be an exact
integer linear combination of several parameters, written `{terms, offset}` with `terms` a list of
`[parameter, scale]` (forms.py's `Linear`; the format page still names the affine form only), and a
monomial rate's `share` may be a parameter's name; the new synthase's count at `H@N` is the first
such count and its share the first such share. One piece's declaration line moved
(`cells.operator.continuum_field_exchange@1`). FR-68's certification is a host audit's, and FR-84's
hardening changed no declaration, so neither is in it. Its rename map is the same as the second
9 December one.

A fourth refresh on 9 December uses clean main revision `4255323d73618aa2f6504c9ed8791661eb272329`,
after the first part of FR-84's second phase and three merges of the Lean proofs (D494). Its export
lists 75 laws, six kinds, 37 operators and 14 active models, as the third one did. Three signs of
`cells.operator.continuum_field_exchange@1` changed: `field_debited_fmol`,
`field_interval_uptake_fmol` and `field_last_interval_uptake_fmol` now end at the cell, positive for
uptake into it (the second from the staging node, the other two from the field), and agree with
their words. Three pieces' declaration lines moved (`cells.operator.cell_owned_compartments@1`,
`cells.operator.continuum_field_exchange@1` and `cells.operator.local_species_reactions@1`). The
exchange's second-phase variant, which a world selects by declaring the volume-partitioned overlap
mode, and its three added state fields are not in it: the export lists the operator's first-phase
declaration. Its rename map is the same as the third 9 December one.

A fifth refresh on 9 December uses clean main revision `ccd7edcf0deede10b47fc0160ba15d05709e1a85`,
after FR-87's live motor control (D495). Its export is the fourth one's but for the revision it
states and one line: `cells.kind.transporter@1`'s declaration moved, and no declaration changed. The
live motor control is an execution module, `src/cells/execution/live_session.py`, and not a declared
piece; the kind's helpers that it shares are host functions and declare nothing. Its rename map is the
same as the fourth one's.

The 10 December refresh uses clean main revision `d7c7821c8c7631b278904915ed08d16f2c764616`, the
merge of the Lean track's tip, which changed files under `lean/` only. Its export is the fifth 9 December
one's but for the revision it states: 75 laws, six kinds, 37 operators and 14 active models, no
declaration changed and no line moved. Its rename map is the same as the fifth one's.

A second 10 December refresh uses clean main revision `398e54c07e377d8870158b33714415760180dc28`,
after the second part of FR-84's second phase, buffered and charged voxels on the exchange's grid
(D496). Its export lists 75 laws, six kinds, 37 operators and 14 active models, as before, and no
declaration changed; two pieces' declaration lines moved (`cells.operator.continuum_field_exchange@1`
and `cells.operator.local_species_reactions@1`). The exchange's buffered variant, which a world
selects by declaring an electrolyte for the field, and the two state fields it adds to the
second-phase variant's are not in it, any more than that variant and its three: the export lists
the operator's first-phase declaration. Its rename map is the same as the first 10 December one's.

The 11 December refresh uses clean main revision `d88495f1a69da226233821a422b359c9ccb0cc96`, after
FR-89, FR-88 and the third part of FR-84's second phase (D497) and the merges that followed it. Its
export lists 75 laws, six kinds, 37 operators and 14 active models, as before, and no piece was added
or removed. Since 11 December an operator that runs variants of itself under one ID may name them
(`MANIFEST_VARIANTS`, docs/library/DECLARATIONS_FORMAT.md), and its one entry then merges their
declared state, reads, writes, readouts, controls, units, signs and record kinds with its own. The
continuum field exchange names four (the overlapping and buffered ones and two of the third part's),
so its entry now owns 34 state fields where it owned 21, provides `extracellular_volume`, writes
`field_counter_ion_restage_delta_fmol` beside `field_restage_delta_fmol`, and gives the signs of the
plane readouts and the slot debits; the shared-inventory reactions name FR-89's variant, so their
entry owns `reaction_route_heat_pJ` and provides `reaction_dissipation_rate_pJ_per_s`. These entries
are unions: no one world holds all of an entry's fields (a finite reservoir and a counter-ion never
share a field, for one). FR-89's law, `cells.species_reaction.reversible_saturable_detailed_balance@1`,
is a law that a reaction of the operator names and not a piece of the export, as the first passive
law is not. Three declaration lines moved (`cells.kind.transporter@1`,
`cells.operator.continuum_field_exchange@1` and `cells.operator.local_species_reactions@1`). Its
rename map is the same as the first 10 December one's.

The 12 December refresh uses clean main revision `7813b80b97baaff8c53555ad4c112ceb907eb836`, after
revision 2.0 of the spatial replay and the FR-89 float64 fix (D499), with D498's record of the merges
of 10 and 11 December. Its export is the 11 December one's but for the revision it states: 75 laws,
six kinds, 37 operators and 14 active models, no declaration changed and no line moved, although
fifteen files under `src/` changed (none added, removed or renamed): the host's speed-ups, the FR-89
fix and the replay's recorder, which is not a declared piece. Its rename map is the same as the
11 December one's.

The 14 December refresh uses clean main revision `6c43294ddd3bea7546c95227ff7fa4fbc21b6987`, after
D500 to D505. Its export lists 75 laws, six kinds, 38 operators and 14 active models: one operator
was added, `cells.operator.cell_growth@1` (D503), which the composite model now lists among its
rows. The continuum field exchange's entry owns two more state fields, the increment form's
`field_amount_increment_fmol` and `field_stage_in_increment_fmol` (FR-84's Phase 2d, D502); the
osmotic water operator reads `membrane_area` as it now stands rather than as fixed (D502); the
shared-inventory reactions read `active` as it now stands and at the step's end; and the
membrane insertion and trafficking operators' rates are given in m2/s where they were given in s.
Four declaration lines moved (the exchange, osmotic water, liquid routing and the reactions). Three
engine files are new: `src/cells/operators/cell_growth.py` (its operator's part),
`src/cells/numerics/buffered_volume_gauge.py` (the map's other numerics) and
`src/cells/records/continuum_replay.py` (the spatial replay recorder's part). Its rename map is the
same as the 12 December one's.

The 15 December refresh uses clean main revision `33a36e88a8ce844c006f250b9f78c36bf0fbb3c8`, after
D506 to D511. Its export lists 75 laws, six kinds, 39 operators and 14 active models: one operator
was added, `cells.operator.moving_slot_division@1` (FR-65 and FR-73's Phase B1, D509), which the
composite model now lists among its rows. The continuum field exchange's entry reads
`outside_active` as it now stands and at the step's end, and `extracellular_amount_reference` at its
reference as well. Six declaration lines moved (the proton buffer
kind, the transporter kind, cell growth, the exchange, liquid routing and the reactions). One engine
file is new, `src/cells/operators/moving_slot_division.py`, in its operator's part; and
`src/cells/numerics/buffered_volume_gauge.py`, which the 14 December refresh left among the map's
other numerics, now has a part of its own, which cell growth and osmotic water both use. Its rename
map is the same as the 14 December one's.

The 16 December refresh uses clean main revision `80b91d5ee0bc65f462185403ebbfb09f0ee59465`, after
D512 and D513. Its export is the 15 December one's but for the revision it states and one line:
`cells.operator.local_species_reactions@1`'s declaration moved, and no declaration changed. Three
engine files changed and none was added: the reactions (D512), the division into slots made ahead
and the live motor control (D513). Its rename map is the same as the 15 December one's.

A second refresh on 16 December uses clean main revision `7b27e564f916cf66fab2d41a3a36b0c21dcd21b8`,
after D514 to D519, and writes the standing record beside the manifest for the first time. Its
export lists 75 laws, six kinds, 39 operators and 14 active models, as before, and no piece was
added or removed; three declaration lines moved (the shared-inventory reactions, the division into
slots made ahead and the scheduled bath), and 15 pieces now carry the `status` and `status_source`
the record states. The standing file states those 15 pieces and 2 models (the pump tissue model @3
and the composite): 6 qualified, 4 established, 4 landed and 1 development among the pieces, 2
qualified models, and 10 of the 17 with several records, shown apart. Seven engine files changed and none
was added: the division into slots made ahead, the live motor control, the continuum recorder,
the schedule and the scheduled bath (D517), the reactions (D518), and the declarations (D519). The
Lean project's claims were not made again: `lean/` had not moved since their stamp. Its rename map
is the same as the 15 December one's.

The 17 December refresh uses clean main revision `fc66f4a233e190ab33b5074732ffe6c14d5c01d5`, after
D520 to D524. Its export lists 75 laws, six kinds, 39 operators and 14 active models, as before, and
no piece was added or removed; one declaration line moved (the shared-inventory reactions), and 22
pieces now carry the `status` and `status_source` the record states, 15 before. The standing file
states those 22 pieces and the same 2 models (D524): seven laws are new in it, the four cycle laws of
the mitochondria work (complexes I, III and IV and ATP synthesis), each `paused` with two records shown
apart, `landed` and `paused`, and FR-82's synthase and quinol:oxygen oxidase and FR-86's synthase, each
`landed`. Among the pieces that makes 7 landed, 6 qualified, 4 established, 4 paused and 1
development, with 2 qualified models, and 14 of the 24 with several records. One engine file changed
and none was added: the reactions (D523). The Lean project's claims were not made again: `lean/` has
not moved since their stamp, the commit of D520. Its rename map is the same as the second 16 December
one's.

A second refresh on 17 December uses clean main revision `7914b6608e9942d517eaaadc04f0c89da6368e1a`,
after D525 and D526. Its export lists 75 laws, six kinds, 39 operators and 15 active models: one model
is new, `cells.model.triangulated_membrane_mechanics@1` (D526), a model family with no rows, declared
in `src/cells/definitions/triangulated_membrane_spec.py` and run by
`src/cells/models/triangulated_membrane.py`. No piece was added or removed, no declaration changed and
no line moved. The standing file states the same 22 pieces and 3 models, where it stated 2: the new
model is `development`, its record the design note's section 6, with a scope that says what it holds
and what it leaves out. Among the models that makes 2 qualified and 1 development; 14 of the 25 stated
pieces and models have several records. Five engine files are new and four changed: the model's part,
its laws of the membrane's surface and its morphometrics each stand in a new part of their own, the
membrane's recorder of replay packages in the spatial replay recorder's part, and its definitions among
the definitions; the definitions, the schedule, the static model table and the registry of models
changed to wire it in. The Lean project's claims were not made again: `lean/` has not moved since
their stamp, the commit of D520. Its rename map is the same as the first 17 December one's.

The 18 December refresh uses clean main revision `39a77a84ee3d97096ff04d5bc53cb547af38d11e`, after
D527, the merge of this lane's fifteenth head, and D528. Its export is the second 17 December one's but
for the revision it states: 75 laws, six kinds, 39 operators and 15 active models, no declaration
changed and no line moved, and no engine file under `src/` changed. D528 changed one file of the
engine's, its standing record. It states the same 22 pieces and 3 models, each at the same word as
before (among the pieces 7 landed, 6 qualified, 4 established, 4 paused and 1 development; among the
models 2 qualified and 1 development), and rewords the four older cycle laws of the mitochondria work
(complexes I, III and IV and ATP synthesis): the first of each one's two records is `established` where
it was `landed`, its source the progress archive's "Runs"
(`docs/history/PROGRESS_2026-11-08_TO_2026-11-25.md`) where it was the core laws' roadmap, and its scope
says that the law passed a comparison at the level of components against the registered code-blind
references of the mitochondria work; the second, `paused` (D268), says that no whole-organelle
comparison protocol has been judged; and the scope of each law says both. Among the records that makes
10 landed where there were 14 and 5 established where there was 1; 14 of the 25 stated pieces and
models still have several records. The Lean project's claims were not made again: `lean/` has not moved
since their stamp, the commit of D520. Its rename map is the same as the second 17 December one's.

A second refresh on 18 December uses clean main revision `98439e4b9d119e2511019c5118b78816620b78bd`,
after D529. Its export lists 75 laws, six kinds, 40 operators and 15 active models: one operator is new,
`cells.operator.volume_surface_exchange@1` (FR-69), declared in
`src/cells/operators/volume_surface_exchange.py` with a split part, which the composite model now lists
among its rows (32, 31 before). No other declaration changed; one line moved
(`cells.operator.liquid_routing@1`, whose refusals now name the new operator). The standing file states
23 pieces and the same 3 models, 22 pieces before: the new operator is `development`, its record the
design note's standing record (`docs/FR69_VOLUME_SURFACE_EXCHANGE_DESIGN.md`), with a scope that says
what it holds and what it leaves out. Among the pieces that makes 7 landed, 6 qualified, 4 established,
4 paused and 2 development; among the models 2 qualified and 1 development; 14 of the 26 stated pieces
and models have several records. Two engine files are new and one changed: the operator's file stands
in its own part, as every operator of the composite does; its host-only bridge from a triangulated mesh
and exporter of replay packages (`src/cells/records/volume_surface_replay.py`) in the spatial replay
recorder's part; and liquid routing changed. The Lean project's claims were not made again: `lean/` has
not moved since their stamp, the commit of D520. Its rename map is the same as the first 18 December
one's.

The 21 December refresh uses clean main revision `0abc6e761e5c5a24054e8b60740b8eab1ac22fc3`, after
D530 to D534. Its export lists 75 laws, six kinds, 40 operators and 15 active models, as before, and no
piece was added or removed; no declaration changed, two lines moved (the division into slots made ahead
and the volume–surface exchange), and the exchange's `status_source` moved with the record. The standing
file states the same 23 pieces and 3 models, each at the same word as before (among the pieces 7 landed,
6 qualified, 4 established, 4 paused and 2 development; among the models 2 qualified and 1 development),
and D533 rewords two of them. The triangulated membrane model's scope now says that it completed a
review, benchmarks and the engine's full gate (D526) and on what it is held at development, and its
source is D526's heading where it was the design note's section 6. The volume–surface exchange's scope
says the same of D529 and D532, its source is D532's heading where it was the design note's standing
record, and it now has two records, D529's and D532's, both development, shown apart: 15 of the 26 stated
pieces and models have several records, where 14 had. Seven engine files under `src/` changed and none
was added or removed: the live motor control, the division into slots made ahead, the membrane's surface
mechanics, its model and its recorder, the exchange and its bridge and exporter (D532, D534). The
exchange's file no longer imports the composite's adapter, so the map draws 1,310 relations where it drew
1,311; the tests' tiers hold 317, 211 and 112 files (D530, D533). The Lean project's claims were not made
again: `lean/` has not moved since their stamp, the commit of D520. Its rename map is the same as the
second 18 December one's.

A second refresh on 21 December uses clean main revision `2409504c238c0dcc6e6c4cfdd5f1b155da246f1b`,
after D535, a landing of the Lean project's. It was made the same day because `lean/` had moved, so that
the claims shown, which now carry each claim's recorded result, are those of the newest record at that
revision. Between the two revisions only `lean/`, the decisions and the progress page changed, and nothing
under `src/`: the export and the standing file differ from the first's only in the revision they state, the
Machines bench came out byte for byte the same, and the Laws library's list and the cards differ only in the
revision. The Lean project's claims were made again from `lean/` at
`909069ecbecc51e6845523deb248e0d542d42232`, the newest commit that changed it: 189 claims where there were
183, all proved, with 184 numerical checks checked and 5 failed where 177 and 6 were; six claims are new, two
on the triangulated membrane model, which name no piece, and four on the volume–surface exchange, and the
check of `moving-slot-rotors` is no longer failed. The Lean inventory's own revision is now `0abc6e761`, the
first refresh's, with 75 laws and 40 operators where it held 39. Its rename map is the same as the first
21 December one's.

The 22 December refresh uses clean main revision `d2118347b9ffd88990c0be68a9ae148b63c7031e`, after D536
to D541. Its export lists 75 laws, six kinds, 40 operators and 15 active models, as before, and no piece
was added or removed. One operator's declaration changed: `cells.operator.continuum_field_exchange@1`
gained three fields of state (`field_substep_elapsed_s`, `field_restage_delta_comp_fmol` and
`field_counter_ion_restage_delta_comp_fmol`, D540), and its writes to the outside amounts are booked in
four fields where they were in two. Nine pieces' declaration lines moved. The standing file states the
same 23 pieces and 3 models and changed four of them (D541): the volume–surface exchange and the
triangulated membrane model are `landed` where they were `development`, each with its older development
records kept beside the landed one; the exchange with the continuum field has a fourth record, D540's;
and the division into slots made ahead has two more, D534's and D540's, four in all. Among the pieces
that makes 8 landed, 6 qualified, 4 established, 4 paused and 1 development; among the models 2 qualified
and 1 landed; 16 of the 26 stated pieces and models have several records, where 15 had. The export has a
third file for the first time, the machines manifest above: it lists one machine,
`cells.machine.atp_synthase@1`, landed. Three engine files under `src/` are new and 26 changed; the three,
the registry of machines and the machine's own two, stand in a part of the map of their own. The map has
283 parts and draws 1,324 relations, where it had 282 and drew 1,310; the tests' tiers hold 317, 212 and
112 files. The Lean project's claims were made again from `lean/` at
`15710639b79da518ed8c1eb48578b379b7933fbd`, the newest commit that changed it: the same 189 claims, all
proved, 184 checked and 5 failed; three of them changed, `atp-synthase-stall` (six more theorems and a
replay of the declared machine), and the biological part of `vesicle-pore-rate` and `kv15-ph-activation`.
The Lean inventory's own revision is still `0abc6e761`. Its rename map is the same as the second
21 December one's.

The 24 December refresh uses clean main revision `a50fe008606de940dd27d6e7720cee2426a789fb`, after D542
to D552. Its export lists the same 75 laws, six kinds and 40 operators, and 16 active models where it had
15: `cells.model.coupled_membrane_transport@1` is new (D549). No operator's, law's or kind's declaration
changed; three pieces' declaration lines moved, and one, `cells.operator.moving_slot_division@1`, cites
D540 for its level where it cited D534. The standing file states the same 23 pieces, with the same levels,
and 4 models where it had 3: the new one is `development`, on its design note, so that the models are 2
qualified, 1 landed and 1 development; 16 of the 27 stated pieces and models have several records. The
machines manifest lists two machines where it listed one: `cells.machine.bacterial_flagellar_motor@1` is
new (D547), landed as the first is. Eighteen engine files under `src/` are new and 14 changed. The new model,
the fused CUDA back end, the hybrid executor and the recording on a GPU have a part of the map each; the
other new files stand in parts there were. The map has 287 parts and draws 1,354 relations, where it had 283
and drew 1,324, and a kind of relation of its own for a model that runs two others' physics as one
(`couples`); the tests' tiers hold 319, 216 and 112 files. The Lean project's claims were made again from
`lean/` at `1ead1ea9a202a62d7d684b3dc897ddafd1e4d6b8`, the newest commit that changed it: the same 189
claims, all proved, 184 checked and 5 failed; two of them changed, `moving-port-inventory`, which has a new
title and ten more theorems, and `overlapping-field-exchange`, which has eleven more and whose check now tells
of six of eight compiled events that failed on D540, mended in the engine since (D546). The Lean
inventory's own revision is `2f2c701ac`, the commit that records D540, so its pages still say that it was
read at another engine than the one shown. Its rename map is the same as the 22 December one's.

The 25 December refresh uses clean main revision `3073b34e3543cb1ab23f0626b8557ebdef98e96e`, after D553 to
D561. Its export lists the same 75 laws, six kinds, 40 operators and 16 active models, and no declaration
changed what it declares: three pieces' declaration lines moved, three cite a newer decision for their level
(`cells.cycle.ion_rotary_serial@1` and `cells.operator.continuum_field_exchange@1` D550,
`cells.operator.moving_slot_division@1` D548), and `cells.operator.local_species_reactions@1` states a level
where it stated none (`landed`, D555). The standing file states 24 pieces where it stated 23, that one being
new, and the same 4 models, now 2 qualified and 2 landed: `cells.model.coupled_membrane_transport@1` is
`landed` where it was `development` (D559). 19 of the 28 stated pieces and models have several records,
where 16 of 27 had. The machines manifest lists three machines where it listed two:
`cells.machine.quinol_oxidase@1` is new (D561), landed as the others are, and the flagellar motor's standing
gives two records (D547, D550). Six engine files under `src/` are new and 20 changed; every new one stands
in a part there was. The map has 287 parts as before and draws 1,357 relations where it drew 1,354, and a
sixth operator's part, the shared-inventory reactions, is tied to the engine's standing for it; the tests'
tiers hold 319, 217 and 112 files. The Lean project's claims are the same file, made again from the same
commit (`1ead1ea9a202a62d7d684b3dc897ddafd1e4d6b8`), the newest that changed `lean/`; its rename map is the
same too.

`viewer-ids.json` carries the engine's exact ID moves for incoming links, the positions of
pieces in the v58 map and v58's historical model bookmarks. To refresh the ID map, pass
`--rename-map /path/to/engine/scripts/moves/id-rename-map.json` to `tools/extract_laws.py`.
Use the map from the same revision as the declarations export. Then regenerate the Engine
scene against that revision. A map refresh also needs the Experiments cards' gathering
(`python3 tools/build_cards.py --gather --evidence <the evidence folders> --repo <a checkout of
the engine>`, without `--revision`), because the cards cite the map at the revision its scene
states (`schema/EXPERIMENT_CARDS.md`).

**A refresh does not move the date in the top bar.** The overlay's top `as_of`
(`data/architecture/overlay.json`) is the day the curated statuses were last reviewed entry by
entry against the record; the page shows it as "As of …" beside the revision its scene was read
at, and the viewer's README says that statuses are as of that date. The steps above change the
revision, the manifest, the map's files and pieces, and the words a landing makes stale; they
never change that date. Where a refresh finds a status that is no longer level with the record,
it says so to the lane's lead, and the review that settles it, entry by entry, moves the date.
(A refresh's commit `1eee3617f` moved it, and `3516c3967` took that back for this reason.) Each
part's own `as_of` is the date of its evidence.
