# Spatial replay v2: what the engine's lead is asked

From the visualizer lane, 30 November 2026. The owner decided that the source contract of v2 is agreed jointly with
the engine's lead, and that nothing under `src/cells` is written for it before the lead has said who writes it and
where (`DECISIONS.md`, decision 2). This note asks. It changes nothing in the engine.

**Where the build stands.** On the owner's word of 30 November the visualizer lane started on its own side, ahead of
your answers (decision 8): fixtures with invented numbers, two validators, the packager, the reader and a first
view, all under `visualizer/`. Nothing is written under `src/cells` or `validation/`, no engine run is recorded, and
the contract is not frozen. Every name is in one table for each language, so that what you change is changed in one
place. `MILESTONE_0.md` says where each part stands.

**What v2 is, in short.** A run declares entities, coordinate frames, time streams and sampled tracks (a pose, an
unwrapped phase, a curve, a quantity), with its events, and saves them as a source package beside its own files. A
packager makes a play package of it, and the viewer replays it in three dimensions. The contract is
`SPECIFICATION.md`, revision 1.4, sections 5 to 11.

**What is asked.** Ten questions, each with a proposal. Questions 1 to 4 are needed before the recorder and
Milestone 0's real run can start.
An answer of "as proposed" is enough.

**Answered on 1 December 2026.** The lead answered the ten questions and the five gaps and corrected two of the
facts below. Each answer stands under its question, shortened and in the lead's sense. What the lane has to say
after an answer stands under it, and what is still to be settled is gathered at the end, as *Open 1* to *Open 8*.
The lead answered Open 1 to Open 7 the same day, each as proposed and with the two facts asked for; those answers
close the file. Open 8 was the owner's, and the owner said yes the same day.

## What the questions rest on

Read from main `f7e841628`. Correct anything that is wrong. Main stood at `6b82af179` when the lead answered, and
two facts are corrected below as the lead gave them.

- **Times are 64-bit; other saved numbers follow the run.** A run's times are always `float64`
  (`src/cells/execution/runner.py`), and `relations.py` writes `<f8` and `<i8`. `write_run` and its three siblings
  save every other array as the run computed it: `float64` by default and on every qualified run, `float32` where
  a run selects `precision: "float32"`. (Corrected by the lead: the lane had written that all were 64-bit.) For v2
  the recorder holds times and phase to `float64` and states the precision a run computed in.
- **The run view's writer** (`cells.run_view@1`, `src/cells/records/run_view.py`) accepts
  `cells.model.resolved_pump_composite@1` over `cells.model.resolved_pump_tissue@3`, and `@3` alone. It refuses
  every other family.
- **The rotor** (FR-61, FR-62) is hosted by `cells.model.resolved_pump_tissue@3` through `cells.kind.transporter@1`,
  on the axis `cycle_rotor` (`src/cells/kinds/transporter.py`, `src/cells/laws/mechanics/overdamped_rotor.py`).
  - Saved: `rotor_angle_rad` (unwrapped, from 0 at the start), `rotor_dissipated_energy_pJ`,
    `rotor_external_work_pJ`, `rotor_population_energy_pJ`. Two more are saved for the books' own scales,
    `rotor_energy_scale_pJ` and `rotor_angle_scale_rad`. (Added by the lead.)
  - The kind already declares units, record kinds and layers for all eight in its view set, and deliberately gives
    the rotor's fields no orientation, which is gap 2. (Added by the lead.)
  - Read out: `rotor_speed_rad_s`, and `rotor_population_torque_pN_nm`, the torque of the population that turns
    it (zero for a free rotor).
  - The external torque and the lock are controls (`rotor_torque_pN_nm`, `rotor_lock`), scheduled by
    `experiment.rotor_controls`: right-continuous, piecewise constant, with breakpoints at step boundaries.
- **The four shared writers** of a run's files are `write_run`, `write_windowed_run`, `write_batch_run` and
  `write_windowed_batch` (`src/cells/records`).
- **Only operators declare events for a view** (`view_events`).
- **`src/cells/records/relations.py`** is the nearest precedent for a recorder: a writer beside a run's files,
  importing the standard library and NumPy only.
- **`docs/RUN_VIEW_DESIGN.md` §6** already foresees changing geometry as a record with `role: geometry` in an array
  file the view names.
- **D346** gives pieces `cells.<family>.<name>@major` and lets schema IDs keep their names.

## Five gaps in the engine, each with a proposed fix

The review met five things the engine does not yet state or do, which v2's first run needs. Each is put here as a
general feature for you to accept, change or refuse. No feature request is filed for any of them: whether one
becomes a feature request is yours and the owner's. None is asked to be built now.

### Gap 1. What a control applied is not in what a run saves

- **Found.** The rotor's saved fields and readouts give its angle, its speed, its energies and the turning
  population's torque. None gives the external torque that was applied, or the lock. Both are in the experiment's
  schedule only. A scheduled change of a control is an event nowhere, since only operators declare `view_events`.
- **Why it matters.** A replay shows what a run saved. The reversal of the torque is the event the first replay is
  about, and today it can be shown only by reading the configuration.
- **Proposed fix, general.** A kind may state its scheduled controls for a view, as an operator states its events:
  each breakpoint of a control's schedule as an event, and the value applied in each saved step as a readout. Any
  controlled world then states what was applied to it.
- **Proposed for Milestone 0, with no change to the engine.** The recorder reads the schedule from the
  experiment's definition: each change is an exact event of origin "prescribed" at its step boundary, and the
  torque is a held value between changes (specification §17.4).
- **Answered under** questions 4c and 5.

### Gap 2. No field says which way the rotor turns

- **Found.** The law is γω = τ_u + τ_x with dθ/dt = ω, so a positive external torque raises the angle. Nothing
  states an axis in space or a handedness, and the model has no geometry.
- **Why it matters.** The direction of a shaft is the classic error of a replay. The viewer does not guess it.
- **Proposed fix, general.** The kind states the rotor's sign convention in words beside its fields, where a view's
  writer can read it: what a positive angle means in the model's own terms, and that the axis in space is not a
  state of the model. If you would rather the kind fixed a direction in the cell (a positive angle
  counter-clockwise as seen from outside the membrane, say), the package states that instead.
- **Proposed for Milestone 0.** The package declares the shaft's mount frame as illustration and says that the
  direction drawn is a convention of the picture (specification §7.4).
- **Answered under** question 4b.

### Gap 3. No rotor world has written a run folder or a view

- **Found.** `validation/rotary_load` writes its own JSON records and uses none of the four shared writers. No view
  of a rotor world has been written.
- **Why it matters.** The first replay needs a run folder with provenance, and the rotor's fields stated as
  quantities on an entity.
- **Proposed fix.** Milestone 0's driver is new and small. It saves through the ordinary run writer and calls the
  recorder, which states the rotor's fields from the kind's own declarations. `validation/rotary_load` and its
  registered round are not touched.
- **Answered under** question 4a.

### Gap 4. A producer outside the checkout has no built way in

- **Found.** The import surface for outside pieces is provisional (`src/cells/modules/__init__.py`, D195). The
  visualizer lane found no code that loads an outside module or records its identity at run time, though
  `AGENTS.md` has the rule for it (D185).
- **Why it matters.** The contract's producers include lanes whose models are not pieces of Cells. They cannot wait
  for the module system to record a run.
- **Proposed fix.** The recorder is a plain module that needs no registered piece: it is handed arrays and
  declarations (specification §3.2). Such a producer states its models' identities in the package's provenance in
  its own words until the module system records them.
- **Answered under** questions 2 and 6.

### Gap 5. The rule for IDs is silent on capabilities, event kinds and entity types

- **Found.** D346 names pieces and lets schema IDs keep their names. It says nothing of a capability
  (`rigid_pose@1`), an event kind or an entity type.
- **Why it matters.** Producers will mint all three. Two producers must not mint the same word for two things.
- **Proposed fix.** One rule, recorded by you as a decision: a capability is a schema word with a major, and an
  event kind or an entity type is `<namespace>.<word>`, with `cells.` kept for the engine's own.
- **Answered under** question 3b.

### The lead on the five gaps, 1 December 2026

- **Gap 1.** Milestone 0's way is accepted: the controls are read from `experiment.rotor_controls`. A general way
  for a kind to state its controls or events for a view waits until a second controlled kind needs it. No feature
  request is filed now.
- **Gap 2.** Accepted as proposed. The model turns in one dimension (γω = τ_u + τ_x) and has no geometry, so no
  handedness in space is invented in the kind. A short note beside the kind's fields ("positive rises under a
  positive τ_u + τ_x; no axis in space is modelled") may follow later and holds nothing up.
- **Gap 3.** Accepted as proposed. `validation/rotary_load/` stays untouched, and Milestone 0 gets a small driver
  of its own.
- **Gap 4.** Accepted as proposed. A recorder on the standard library and NumPy, apart from the registry, is the
  right boundary.
- **Gap 5.** Accepted, with the forms under question 3b. The lead records the rule in `docs/DECISIONS.md` when the
  contract is frozen.

## The questions

### 1. The source contract

Do you agree the source contract as `SPECIFICATION.md` §5 to §11 has it? Which parts would you change?

Ten of the review's fixes touch it (A1, A2, A4, A5, A7, A8, A9, A10, A11 and A12), and so do the small rules the
builds had to settle (revisions 1.2 to 1.4: the last three sections of `AMENDMENTS.md`). One of them is a question for you: the three detail declarations of §10.3 have no place in the view yet (§5.4). `AMENDMENTS.md` gives each in a
paragraph and says where it stands in the text.

*Proposed:* agreed as written. Its readable text is written under `visualizer/schema/` in Milestone 0, and you
read it before it is frozen, as you did the first contract on 20 November.

> Answer (the lead, 1 December 2026): Agreed as written, with A1, A2, A4, A5, A7, A8, A9, A10, A11 and A12 and revisions 1.2 to
> 1.4, once the open point of section 10.3 is settled and three small things are tidied before the freeze.
>
> - **Section 10.3.** A required top-level `detail` object in `cells.run_view@2`, beside `provenance` and
>   `unavailable`, with three lists: `physical_approximation`, `recording_reduction` and
>   `rendering_representation`. The producer writes the first, which is not empty for a run with anything
>   simulated or reconstructed, and the source's own reductions (how often it sampled, in what precision). The
>   packager adds its reductions to `recording_reduction` and overwrites none. `rendering_representation` holds
>   what is said of geometry, magnification and context shown for illustration. A list is empty where nothing
>   applies.
> - **Before the freeze.** (1) Section 5.4 makes `domains` always required, empty where a run has none, as
>   `relationships` and `unavailable` are. (2) Sections 5.7 and 14: show that the validator refuses a machine path
>   anywhere in a play package, as the first contract's adapter does. (3) Section 9.6: say that a failed run with
>   no valid sample has `valid_intervals: []`.
> - The lead reads the text under `visualizer/schema/` before it is frozen.
>
> The lane, after the answer:
>
> - `detail` is taken, and so is (1). The shape of one entry is **Open 1**.
> - (2) was tried, and a hole was found. Both validators read the manifest, the index and the view of a play
>   package for machine paths. Neither reads a run's events file or a document the view names: a path put into
>   either passes both. A source package whose view or manifest holds one passes the source check; the packager
>   then writes the play package, reports the path and leaves what it wrote behind. Nothing is changed yet. The
>   rule proposed for it is **Open 2**.
> - (3) was tried on a failed run with no stream and no track. Both validators, the packager and the reader take
>   it, and the timeline hatches the whole of it. It has not been opened in a browser. The sentence, a fixture and
>   its rows follow.

### 2. Who writes the engine side, and where

The specification asks for a small Python interface (§3.2): declare a run's entities, frames, streams, quantities
and capabilities; record samples and events as the run goes; record a reconstruction and what it depends on;
finalise the source package with its completion and validity.

*Proposed:* one new module under `src/cells/records/`, built as `relations.py` is.

- It imports the standard library and NumPy only.
- It is passive: it is handed arrays and writes them. It draws no random number, changes no state, and chooses no
  step.
- A driver that uses none of the shared writers can call it, and so can a producer whose models are not pieces of
  Cells (gap 4).
- It checks what it writes, and refuses to finalise a package that breaks the contract.

Who writes it?

- (a) An agent of yours.
- (b) The visualizer lane drafts it in a worktree, and you review and land it under the tier gate.

And does it stand alone, or is it reached through `write_run(view=…)` and its three siblings?

> Answer (the lead, 1 December 2026):
>
> - **Where.** As proposed: one passive module, `src/cells/records/spatial_replay.py`, on the standard library
>   and NumPy only. It imports nothing of `jax`, `cells.models`, `cells.registry` or `cells.operators`, and it
>   refuses to finalize a package that is not valid.
> - **Who.** (b): the visualizer lane drafts the module and its unit tests in a worktree. The lead reviews it,
>   checks that it is passive and what its tests cost (D224), and lands it under the landing gate.
> - **Wiring.** It stands alone for Milestones 0 and 1, as `src/cells/records/relations.py` does. `write_run`,
>   its three siblings and `run_view.py` are not changed until v2 gains `sheet_geometry@1`.
>
> The lane, after the answer: taken, once the owner has said that the lane may draft files under `src/cells`
> (decision 2 let nothing be written there before this answer, and the answer makes the lane the drafter). It is
> drafted after the freeze, in a worktree of its own from main.

### 3. Names

**a. The formats.** The specification names `cells.experiment_package@2`, `cells.run_view@2`,
`cells.source_arrays@2` and `cells.visualizer.replay@2`. The first replay path stays for sheets of cells until v2
can draw them (decision 1), so `cells.run_view@1` and `@2` are both written for a while, and `@2` does not hold
what `@1` holds (no sets, records or layers). `cells.source_arrays` has no `@1`.

*Proposed:* keep the specification's names. `@2` is where sheets end up, and one number for the family is easier to
say than four. If you would rather the spatial view had a name of its own until then, say which.

> Answer (the lead, 1 December 2026): As proposed. The text of `cells.run_view@2` says that `@1` and `@2` stand side by side
> until `sheet_geometry@1` lands.

**b. Capabilities, event kinds and entity types** (gap 5).

*Proposed:* a capability is a schema word with a major, such as `rigid_pose@1`. An event kind and an entity type
are `<namespace>.<word>`, with `cells.` kept for the engine's own, so that a producer's kinds cannot collide with
them. The specification is written so (§6.1, §9.3).

> Answer (the lead, 1 December 2026): As proposed, with the forms written out.
>
> - A capability is `<name>@<major>`, `^[a-z][a-z0-9_]*@[1-9][0-9]*$`, in one registry under `visualizer/schema/`.
> - An event kind and an entity type are `<namespace>.<word>`, `^[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*$`. `cells.` is
>   kept for the engine's own definitions, and a synthetic fixture uses `example.`.
> - The lead records the rule in `docs/DECISIONS.md` when the contract is frozen.
>
> The lane, after the answer: both forms are taken as written. The lane's own form is looser (several dots, a
> leading digit) and will give way in both name tables, which are unchanged as yet and hold no form for a
> capability. The fixtures use `example.` already. How "kept for the
> engine" is checked, and the two names Milestone 0 needs, are **Open 3**.

**c. Visibility and licence.** The first contract has `visibility` and `licence` at the manifest's top, the names
you settled on 20 November. Revision 1.0 of the specification wrote `access.visibility` and `access.license`.

*Proposed:* keep the names of 20 November. Revision 1.1 is written so (§5.3).

> Answer (the lead, 1 December 2026): As proposed: `visibility` and `licence` at the manifest's top.

**d. What v2 keeps of the first contract** (§5.3): `experiment.status`, `experiment.judgement` (`judged`,
`answer`, `summary`, `source`), `experiment.group` and `refused`. Are the names right?

> Answer (the lead, 1 December 2026): As proposed: `experiment.status`, `experiment.judgement` (`judged`, `answer`, `summary`
> of `count`, `day`, `tag`, and `source`), `experiment.group` and `refused`. One thing to settle: a run has a
> `run_id` and a `case_id`, and a case may have several replicates. Say whether an entry of `refused` is keyed by
> its `case_id`, or names a `run_id` too where one replicate was refused, and hold it to be there once.
>
> The lane, after the answer: `refused` is in the specification and in neither validator: it is not built. The
> rule proposed is **Open 4**.

### 4. Milestone 0's run

Every milestone names the engine models it runs. *Proposed:* one small development world of the rotor on
`cells.model.resolved_pump_tissue@3` with `cells.kind.transporter@1`: one free rotor (`count` 1) under an external
torque that is scheduled to reverse once and to stop once, and a second arm at twice the drag. It makes no claim
and is not `rotary-load-v1`.

- **a.** Is that the right model, and may its small driver live under `validation/`, run from a frozen snapshot and
  saving through the ordinary run writer (gap 3)? Or should it reuse a world of `validation/rotary_load`?
- **b.** Which way does a positive `rotor_angle_rad` turn (gap 2)? If the model fixes no direction in space, the
  package says that the direction drawn is a convention of the picture. Is that right, and should the kind say so
  itself?
- **c.** The torque is not saved (gap 1). The package would give each scheduled change as an exact event of origin
  "prescribed", read from `experiment.rotor_controls`. Is that the right source for Milestone 0?
- **d.** The closure fix that D453 rules had not landed at `f7e841628`. Does it change what a free rotor under an
  external torque saves? If it does, the fixture waits for it.
- **e.** The rotor model has no geometry: where a shaft sits and what it looks like are not states of the model.
  The package would declare the angle and the energies as simulated and the shapes as illustration. Agreed?

> Answer (the lead, 1 December 2026):
>
> - **a.** Agreed: one free overdamped rotor (`count: 1`, `external_source` declared, no `turned_by`) on
>   `cells.model.resolved_pump_tissue@3` with `cells.kind.transporter@1`, its torque reversed once and stopped
>   once, and a second arm at twice the drag. `judged: false`, and its status says it is for development only.
>   `validation/rotary_load/` is neither touched nor reused. The driver is small and new, at
>   `validation/spatial_replay/m0_rotor.py`; it runs from a frozen snapshot and saves through `write_run` and the
>   recorder.
> - **b.** Agreed: `rotor_angle_rad` rises under a positive τ_u + τ_x, and the model fixes no axis in space and no
>   handedness. The mount frame and `axis_in_mount` are declared as illustration, and the package says that the
>   direction drawn is a convention of the picture (section 7.4). A note to the same effect beside the kind's
>   fields may follow on its own and holds nothing up. The kind is never given an invented direction in space.
> - **c.** Agreed: the exact prescribed events and a held torque track are read from `experiment.rotor_controls`,
>   with the run's own float64 times (`result.times`), so that an event's time, a segment's boundary and the
>   timestamp arrays are the same numbers bit for bit (A4).
> - **d.** No. D453 changes only how one-way records are closed (`one_way_split.close_one_way`), which a free
>   rotor does not trace. Milestone 0 does not wait for it.
> - **e.** Agreed: `rotor_angle_rad`, `rotor_speed_rad_s`, `rotor_external_work_pJ` and
>   `rotor_dissipated_energy_pJ` are simulated; the torque's schedule and its events are prescribed; the mount
>   frame, the shaft's axis and the shapes are illustration.
>
> The lane, after the answer: taken. That a free rotor does not trace the closure is taken on the lead's word; the
> lane did not check it. Who writes the driver is **Open 5**. Which speed the saved row at a change of torque
> holds is **Open 6**.

### 5. Events of a kind

Should a kind state its scheduled controls for a view, as an operator states its events (gap 1's general fix)?
*Proposed for Milestone 0:* the recorder states them from the experiment's schedule, as in 4c, and the general fix
is yours to decide later.

> Answer (the lead, 1 December 2026): As proposed. For Milestone 0 the scheduled controls are read from the experiment's
> definition, as under 4c. A general way for a kind to state its controls or its events for a view waits until a
> second controlled kind asks for it.

### 6. Provenance

A source package points at the run's own provenance (the revision, the dirty diff, the frozen snapshot) and adds no
layer of its own. The digests in its array index are of data files only.

*Proposed:* a producer whose models are outside the checkout states their identities in the package's provenance
in its own words until the module system records them (gap 4); the validator holds only that the fields are there.

> Answer (the lead, 1 December 2026): As proposed: the run's Git revision, its dirty diff and its frozen snapshot, with no
> further layer. A producer from outside states its models' identities in its own words until D185's loader
> exists. The validator holds the fields to be there, and holds a play package to name no machine path.
>
> The lane, after the answer: taken. A run's record of its frozen snapshot is where a machine path would come in:
> see **Open 2**.

### 7. The manifest's writer

For the first contract you settled that a tool beside the run view's writer writes the manifest, called by each
driver at the end of its run. *Proposed:* the same for v2: the recorder's last step writes
`experiment_package.json` at the source level, from words the driver gives.

> Answer (the lead, 1 December 2026): As proposed: the recorder writes `experiment_package.json` at level `source` from what
> the driver hands it, for one run or for several in one package (Milestone 0's two arms).

### 8. Schema files and fixtures

The conformance fixtures are not files in the repository: `visualizer/tools/make_replay_fixtures.py` writes them, the
same bytes each time, and `visualizer/tools/check_replay_package.py` checks a package. Both are Python on the
standard library alone. The schema files will live under `visualizer/schema/`.

*Proposed:* the recorder checks what it writes with checks of its own, and one engine test holds it to the viewer's
validator: it records a small run and runs `check_replay_package.py` on the result (specification §16.1). May an
engine test run a tool under `visualizer/tools/`? If not, where should the validator live so that both sides hold to
one copy?

> Answer (the lead, 1 December 2026): No: a test under `tests/` cannot run a file under `visualizer/tools/`.
> `scripts/gates/freeze_snapshot.py` leaves `visualizer/` out of the snapshot a full gate runs from, and
> `tests/unit/test_gates_fr_landing_set.py` holds it to that. Such a test would fail in every landing gate and every
> nightly run.
>
> - The one Python validator, on the standard library only, goes to
>   `src/cells/records/spatial_replay_validate.py`. It is then in every frozen snapshot, and both the recorder and
>   the tests under `tests/unit/` import it.
> - `visualizer/tools/check_replay_package.py` stays as a thin command line over it.
> - The schema text under `visualizer/schema/` and `visualizer/tools/make_replay_fixtures.py` stay where they are.
>
> The lane, after the answer: the exclusion is there as the lead says, and the specification itself asks for it
> (the recorder refuses to finalize what breaks the contract, so a validator has to be where the recorder can
> import it). Taken. The part of the validator that only a play package needs is small and runs through the rest
> at about ten places, so it moves whole and is not split. When it moves, what moves with it and which tests hold
> it are **Open 7**.

### 9. The recorder's test

One test shows the recorder passive: Milestone 0's world run with and without it saves the same results. It runs a
world twice. Which tier, and is that cost acceptable? Its seconds are stated at landing.

> Answer (the lead, 1 December 2026): Agreed, in tier 1, under 10 seconds cold. The recorder works on the host, on arrays it
> is handed outside JAX, so the test runs Milestone 0's free rotor with `jit=False`, once with the recorder off and
> once with it on. It asserts that every saved array and diagnostic is the same bit for bit and that the validator
> passes. If recording is ever hooked into a compiled path, both arms run in one process, so that JAX compiles
> once, and the landing states the cold seconds.

### 10. Sheets, later

When v2 gains polygons and links (specification §4.2), the first replay path is retired. Would the engine's writer
then state a sheet in the v2 view from the declarations `cells.run_view@1` reads today? No answer is needed now.

> Answer (the lead, 1 December 2026): Agreed in principle; nothing to do now. When `sheet_geometry@1` lands, the engine's
> writer can state sheets in `cells.run_view@2` from what kinds and operators already declare (`view_sets`,
> `VIEW_LAYERS`, `view_events`), and `cells.run_view@1` is retired after that.

## Open after the answers

Eight things remained after the first answers. Seven were put to the lead, each with what the lane proposes, and
are answered below the list. The eighth was the owner's, and its answer is the last line of the file.

1. **Open 1. One entry of `detail`** (question 1). Each entry has an `id`, `applies_to` (the declared tracks,
   entities or representations it speaks of, or the whole run) and `says`, in words. The rest of section 10.3's
   table is given in named fields where a producer has it. The packager's own entries say `stage: "packaging"`,
   and the source's are carried over unchanged. The list `export.transformations` that the packager writes into a
   play view today gives way to it, so that a reduction is stated in one place.
2. **Open 2. No machine path at either level, in any document** (questions 1 and 6). The hole found is not
   closed yet. The lane will close it whatever the answer here: both validators are to read every JSON document of
   a play package for machine paths, the events file and the documents a view names among them, each with its row
   in the shared table; and the packager is to leave nothing behind when its own output fails the check. Proposed
   beyond that: a source package is held to the same rule, so that the recorder refuses one at finalization and
   the packager never has to refuse or strike out what a run wrote. A run then
   names its frozen snapshot by an identity and not by where it lies. *Asked:* which identity of a snapshot, other
   than its path, does a run's record give?
3. **Open 3. `cells.` kept for the engine, as a check** (question 3b). Proposed: the registry under
   `visualizer/schema/` lists the entity types and event kinds that begin with `cells.`, and a validator refuses
   one that is not listed; a package that carries `example` uses none. Milestone 0 needs one of each. Proposed:
   the entity type `cells.rotor` and the event kind `cells.control_set`. The names are the lead's to give.
4. **Open 4. `refused`** (question 3d). Proposed, after the first contract's rule that an arm stands once across
   its two lists: each entry is `{run_id, case_id, file}`. A `run_id` stands once across `runs` and `refused`
   together, so one refused replicate of a case is told from its siblings by its own id. `file` is a path inside
   the package, in that run's folder, and at play level it is among the documents held by length and digest.
5. **Open 5. Who writes the driver** `validation/spatial_replay/m0_rotor.py` (question 4a). Proposed: the lane
   drafts it with the recorder, in the same worktree, and the lead reviews and lands both.
6. **Open 6. The speed at a change of torque** (question 4c). The speed is τ/γ, so it jumps where the torque
   changes, and a run saves one row for that time. *Asked:* does that row hold the speed of the step that ended
   there, or of the step that starts there? The recorder must not guess. Each segment of a stream has a sample at
   both its ends (section 9.1), so the package has two rows at such a time and the run gives one. Proposed: the
   row the run did not save is masked and never filled in: the later segment's first row in the first case, the
   earlier segment's last in the second. No fixture masks a row at a boundary yet, so this is not tried; a fixture
   and its rows come with the answer.
7. **Open 7. The validator's move** (question 8). Three terms:
   - **When.** At the freeze, in the landing that brings the recorder. Until then it stays in the lane, so that
     the contract can still change without a landing gate.
   - **What moves.** The validator, the table of names and the reader of NPY headers, all on the standard library.
     The lane's tool becomes the command line over it. `import cells.records` was tried on the system's Python,
     which has no NumPy: it imports, and loads neither NumPy nor JAX. A change to a package's `__init__` could end
     that.
   - **Which tests hold it.** Its rows (the breaches of the shared table, and the test that holds the Python and
     the JavaScript tables of names equal) are in `visualizer/tests`, which no gate runs. Proposed: the viewer's
     suite is the test of record, and its result is stated in every landing that touches the module. One lean row
     in tier 1 is added: the module imports with NumPy not loaded, and it passes a package the recorder wrote.
     After the freeze a change to it is drafted by the lane and landed by the lead.
8. **Open 8. The owner's word** (question 2). The lead's answer has the lane draft files under `src/cells` and,
   if Open 5 is taken, under `validation/`. Decision 2 kept the lane out of both until the lead had answered. The
   lane writes nothing there until the owner has said so.

## The lead on the open points, 1 December 2026

All seven as proposed. The two facts asked for were given, and the lane read both in the code the lead names.

1. **Open 1.** As proposed. `export.transformations` is retired, so that every reduction is stated in `detail`.
2. **Open 2.** As proposed, in every JSON document of a package at both levels: the manifest, the view, the
   index, the events, the evidence and a refused pick's file. The recorder refuses a machine path at finalization,
   and the packager leaves nothing behind when it fails.
   - **The fact.** A frozen snapshot is known without its path by three things (`validation/source_snapshot.py`,
     `src/cells/records/run_view.py`): `git_revision`, the commit in 40 hex digits; `clean`, true or false, with
     `patch_sha256`, the SHA-256 of `checkout.patch` (of an empty file where the checkout was clean); and
     `snapshot_manifest_sha256`, the SHA-256 of `SNAPSHOT.json` itself, which is what `source_snapshot.verify`
     takes as the snapshot's identity, since that file holds the digest of every frozen file. A plain
     `snapshot_name` may be added: the folder's own name, with no `/`.
   - `SNAPSHOT.json` itself holds a `repository` path of its host. The recorder reads the fields above and never
     copies that one.
3. **Open 3.** As proposed. `cells.rotor` and `cells.control_set` are agreed. The second covers a torque, a lock
   and any scheduled control to come, with the control and its values in the event's `state_change`.
4. **Open 4.** As proposed. The file is read for machine paths, and at play level it is held by its `byte_length`
   and `sha256`.
5. **Open 5.** As proposed, if the owner agrees (Open 8): the lane drafts the driver beside the recorder in one
   worktree, and the lead reviews and lands both.
6. **Open 6.** As proposed.
   - **The fact.** The saved row at a change holds the speed of the step that starts there. Controls are taken at
     each observation's own time (`src/cells/models/surface_pump_v3.py`), and a schedule's values are
     right-continuous (`src/cells/registry/kind_registry.py`).
   - So the later segment's first row holds the saved speed, unmasked, and the earlier segment's last row, its
     limit from the left, is masked and never filled in. The totals that do not jump (the angle, the two works
     and the population's energy) hold the saved value in both rows, unmasked.
   - For Milestone 0 the last change, the stop, lies strictly inside the run, so that the run's last row lies in
     the stopped segment.
7. **Open 7.** All three terms as proposed. The tier 1 test checks two things: a fresh `python3 -I` process
   imports `cells.records.spatial_replay_validate` with neither NumPy nor JAX loaded, and the validator passes a
   Milestone 0 package the recorder wrote and refuses a planted breach.

8. **Open 8, the owner's word.** Given on 1 December 2026: yes. The lane drafts the recorder and the validator's
   move under `src/cells/records/`, and Milestone 0's driver under `validation/spatial_replay/`, in a worktree of
   its own, and the lead reviews and lands them.

What follows from these on the lane's side is written into the specification's next revision and recorded in
`AMENDMENTS.md`.

## The lead on revision 1.6, the recorder's test and the two proposals, 1 December 2026

From D456 in `docs/DECISIONS.md` on main, the lead's staging branch `spatial-replay-m0-land`, and the lead's answers
on `SHAPES.md`.

1. **Revision 1.6 is agreed as written, for freeze,** at `e1842a1e9:visualizer/schema/SPATIAL_REPLAY.md`.
2. **The recorder's test** (question 9): one compiled run. The answer to question 9 asked for the world run twice
   uncompiled in under 10 seconds, which this world cannot do (about 16 s for one uncompiled step). Of the forms the
   lane then put, the lead chose the single compiled run.
3. **The lead's cleanups.** The lead staged an earlier commit of the draft on its own branch and cleaned it: the
   moved modules' docstrings say where they live, and every `zip` states `strict`. The lane ported those onto
   revision 1.6 and wrote the one-run test: commit `2429ebdba` on `spatial-replay-recorder`. The lead refreshes its
   landing branch from that commit and puts it through the engine gate.
4. **More shapes** (`SHAPES.md`): all five questions agreed as built. The answers are in that file.
5. **Surfaces** (`SURFACES.md`): the lead answered questions 1 to 5, and the answers are in that file with what
   the lane builds on them: one capability for a sheet of cells and for one body's surface; a named axis of
   members for a record over every species; a junction as an entity whose two relationships say which end is
   which; after Milestone 1; and three things added to the table for the first path's retirement. Question 6 was
   put after the answers and is open.

Open on the lane's side then: how the freeze is marked in the contract's own text. The lead answered on 2 December
(the next section).

## The lead on the landing, the freeze line and the surfaces questions, 2 December 2026

From D458 in `docs/DECISIONS.md` on main.

1. **Milestone 0's engine files are on main:** commit `7f0d36400`, tag `spatial-replay-m0-landed-2026-12-02`. They
   are the seven files of the lane's draft at `2429ebdba`, with the norm of a unit vector summed one term at a time
   so that the two validators add in the same order, and no file under `visualizer/`. They passed the engine's full
   gate. The lead recorded a validated source package of the rotor's run with the landing.
2. **The freeze line.** The lead gave the status line for the head of `visualizer/schema/SPATIAL_REPLAY.md`, and
   it stands there in the lead's words: frozen at revision 1.6; a change to the frozen core needs a new dated
   decision and a new revision; the proposals of `SHAPES.md` and `SURFACES.md` stay outside until promoted.
3. **Surfaces, questions 6 to 11:** all answered, and the answers are in `SURFACES.md`. Questions 6 to 10 are
   agreed as built. On question 11 the cap on a view's JSON stays, and a large sheet's cells and junctions are to
   be declared compactly as typed arrays, after Milestone 1.

Put to the lead from the producer's guide (`PRODUCER_GUIDE.md`), and answered the same day:

- **a. A curve in Milestone 1.** The milestone names a curve among the cases to aim for. The recorder on main
  refuses a track on a curve's points. The lane's recorder writes curves, in the same branch as the proposals.
  Should the lane draft the curves alone, for landing ahead of the proposals?

  > Answer, 2 December 2026: yes. The lane drafts the curves alone, strictly within the frozen revision 1.6 and
  > with nothing of the two proposals, on a clean branch off main. With b and c it is one follow-up to the
  > recorder, which the lead lands ahead of the proposals.

- **b. `visibility` left out is `public`.** A producer who forgets the argument writes a public package. Should the
  recorder ask for it?

  > Answer, 2 December 2026: yes. `visibility` becomes an argument that `write()` requires, with no default, as
  > `licence` and `created_utc` are beside it. The rotor's driver and the tests state `public`. A producer can
  > then never publish a private run by leaving a word out.

- **c. A producer whose models are not the engine's.** `source` takes the engine's snapshot and nothing else.
  Without it the package says that the engine's source was not named by a snapshot and that the run is for
  development only, which is not what such a producer means. Its own revisions go in `provenance` and `evidence`
  in its own words, as section 14 has it. Should the recorder's words differ where no engine ran?

  > Answer, 2 December 2026: yes. `source=None` keeps its meaning and its words: a checkout of the engine with no
  > frozen snapshot, for development only, so that a run of the engine can never leave its snapshot out silently.
  > A producer that ran no engine states its own source through a descriptor of the recorder made for that, in
  > the terms of specification §14 and with no path of a machine.

The lead also confirmed two things about where the work lives. The viewer's side of v2 stays on the branch
`visualizer` until it is ready for integration. And the follow-up of a, b and c holds only files under
`src/cells/records/`, `validation/` and `tests/`.

> Integrated, 3 December 2026. The lead merged the branch `visualizer` into main (merge `49bd9e5a8`, D465), once the
> viewer's tests and its whole browser check passed at the head (1,001 tests with none failing; 120 of 120 scenarios).

The lead agreed, the same day, to the fix that lets a package play on a fresh checkout (the page offers its
Experiments tab wherever its server keeps packages), and to the landed rotor's package becoming part of the
browser check. `MILESTONE_0.md` says where each stands.

## The recorder's follow-up, drafted for the lead, 2 December 2026

> Landed, 2 December 2026. The lead landed the follow-up as drafted, through the engine gate: the three files on
> main are the branch's, with no change (merge `acad935e4`, tag `spatial-replay-recorder-0.2.0-landed-2026-12-02`;
> D461 in `docs/DECISIONS.md` on main). Main's recorder is version 0.2.0. What follows is the draft's own record, as
> it was handed over; the answers to its three questions are written under each.

The answers a, b and c are built as one follow-up on the local branch `spatial-replay-recorder-curves`: five
commits on main at `dc8316f1b`, head `81763aa23`. It is not pushed. The lead reviews it and lands it:
`git diff dc8316f1b spatial-replay-recorder-curves` shows all of it.

It changes three files: `src/cells/records/spatial_replay.py`, `tests/unit/test_spatial_replay_recorder.py` and
`validation/spatial_replay/m0_rotor.py`. The validator and the contract's module have no change.

| Commit | What it does |
| --- | --- |
| `49c6198ad` | **a.** The recorder writes a curve, its material frames and a quantity on its points, over topology epochs: `Domain(fields, ids=...)` and `Run(..., domains=...)`. At a change of epoch `at_boundary` has no default. What revision 1.6 does not have is refused by name before anything is written. The recorder's version is 0.2.0 |
| `3e15eb800` | **b.** `visibility` is an argument `write()` requires, with no default. The rotor's driver states `public` |
| `02a37d28f`, `a55272289` | **c.** `producer_source(name, revision, *, clean, patch_sha256=None, says=None)`, for a producer that ran no engine. `source=None` and `engine_source()` write what they wrote, byte for byte |
| `81763aa23` | The two kinds of relationship that the surfaces proposal names for a junction's ends are refused by name too |

Five commits and not three: the second of c mends a fault its review found (a producer's statement that left
out `engine` was answered with the snapshot's words), and the last is a refusal the lane added on review. That
last one stands alone and can be left out by itself. The other refusals by name are part of the first commit.

**The helper's name.** The lead's example was `external_source`. That name is already a field of the rotor's
own declaration in the driver, where it means something else, so the helper is `producer_source`.

**What a producer's source is written as:** `{"engine": false, "name", "revision", "clean"}`, with `patch_sha256` and
`says` where given, in the manifest's `provenance.source` and in each run's evidence. Its strings are short, on one
line, and never a path of a machine: one is refused before anything is written, by the validator's own pattern.

**Checked, by the builder and again by the lane at the branch's head:**

- Both test files pass, 24 tests, also from a copy of the tree with no `visualizer/` in it. No new test runs a
  world. The linter and the formatter pass at the repository's settings.
- The rotor's driver, run from the branch, writes every array, view, events file and index of the lead's archived
  package byte for byte. The manifest and the evidence differ in the recorder's version and in the source statement
  (a checkout here, a frozen snapshot there), and the evidence in the driver's digest of the engine's own run
  manifest, which holds the time and the machine of the run.
- The guide's examples: the two on entities are written as version 0.1.0 wrote them but for the version's word; the
  curve's is written as the lane's own recorder writes it but for that word, and main's validator passes it; the
  sheet's is refused by name with nothing left behind.

**What changes for a caller of version 0.1.0:**

- `visibility` must be given.
- A view no longer gives `domains` itself: a run's domains go in `Run(..., domains=...)`.
- Refused by name, where 0.1.0 wrote them and revision 1.6's validator passed over them: a shape's `see_through`,
  a quantity's `members` and `directed`, a domain's `flat`, and a relationship of the kind `junction_from` or
  `junction_to`. A domain of another kind than a curve, a quantity on anything but entities or a curve's points,
  and a view section the contract has not (camera presets) are refused too.
- Where a view gives no capabilities, `raw_binary@1` follows the run's arrays, not its tracks.

**The version's number.** 0.2.0 is main's next. The lane's local branch called its own recorder 0.2.0 and 0.3.0;
neither was on main, and the lane's recorder takes a later number when the two are merged.

> Done, 2 December 2026: on its local branch the lane's recorder is main's 0.2.0 with the proposals added, and
> calls itself `0.2.0+lane.1`: main's version with a part of the lane's own, so that the two numberings cannot meet
> again. A later merge of main's next version makes it that version with `+lane.N`.

**For the tier baseline,** all in `tests/unit/test_spatial_replay_recorder.py`: two new tests,
`test_a_curve_is_written_on_its_points_epoch_by_epoch` and
`test_a_producer_that_ran_no_engine_states_its_own_source`, and nine new rows of
`test_a_malformed_declaration_is_refused_with_nothing_written`, `plant4` to `plant12`. Rows `plant0` to `plant3`
keep their ids. The whole file takes 1.6 s, and its sentence on its seconds is left for the lead to fold.

**Questions for the lead,** each with what the lane recommends:

1. **Refusing the proposals' names.** The lead asked for no feature of the two proposals. The validator of
   revision 1.6 passes over a field it does not know, so the recorder refuses these itself, or a package of 1.6
   could carry what a later reader requires a capability for. The lane recommends keeping the refusals as built.
   One thing is not refused: a capability a producer states as optional may have any name, a proposal's too, as
   revision 1.6 allows and as version 0.1.0 wrote it. A required one that revision 1.6 does not define is refused
   by the validator.

   > Answer, by the landing (D461): kept as built. The recorder refuses what is not promoted by name, and a
   > capability stated as optional may have any name, as revision 1.6 allows.
2. **The shape of a producer's source,** and its limits: 200 characters for the name and the revision, 1,000 for
   its words. A run that was not clean may leave its patch's digest out. The lane recommends these as built.

   > Answer, by the landing (D461): as built.
3. **A producer that names the engine as its code.** The recorder does not check the name: the statement is the
   producer's, and a check of a word would stop no one. One option is to refuse `producer_source` where the
   engine's modules are loaded in the process. The lane recommends no check.

   > Answer, by the landing (D461): no check of the process or of its modules.

**After the landing, on the lane's side.** Done on 2 December 2026: main is merged into the branch `visualizer`,
and `PRODUCER_GUIDE.md` describes recorder 0.2.0 (its examples state their `visibility` and call
`producer_source`). The test that runs the guide's examples as printed passes on the merged tree: the turning part,
the moving body and the growing filament record, pack and open, and the joined cells are refused by name. The
lane's own recorder, on its local branch, has taken what the follow-up added: it is main's 0.2.0 plus the proposals
and nothing else (`0.2.0+lane.1`), a package on entities or curves is written byte for byte as main writes it but for
that word, and all four of the guide's examples record there.

## The lead on the next revision, 7 December 2026

On 7 December 2026 the lane put five proposals for the contract's next revision: `NEXT_REVISION.md`, the scope on
one page with 23 questions gathered, and `FIELDS.md`, `POPULATIONS.md`, `COMPARISONS.md` and `PRESENTATION.md`. The
lead answered all 23 the same day, on `NEXT_REVISION.md` at `dc8391c13`, and the owner relayed the answers.

- **Each answer stands here under its question, in full and in the lead's words.** The questions are in one line
  each, as `NEXT_REVISION.md` gathers them, and the answers are numbered by that list.
- **Each proposal carries its own answers too,** under its questions, with what they add written into its text
  ("What the answers add").
- **The answers are the contract's** (`DECISIONS.md`, decision 9). They enter the contract's text when their
  revision is promoted. Until the lead's dated decision promotes revision 1.7, the contract stays frozen at
  revision 1.6. (That decision is D484 of 8 December 2026: revision 1.7 is promoted and on main, as the section
  "Revision 1.7 and recorder 0.3.0" says at its head.)

### The numbering of the two revisions

> The lead, 7 December 2026:
>
> - **Step 1** (already built on `spatial-surfaces`, minus `camera_presets`): promote now as **revision 1.7**
>   (strictly additive over 1.6, zero rework of existing fixtures) with **recorder 0.3.0** on main.
> - **Steps 2 to 7** (and `BODY_MODELS.md` once answered): target **revision 2.0** (`schema_version` 2.0.0), taking
>   the clean breaking cut once per the owner's 7 December direction (no 1.6/1.7 backward compatibility owed once
>   2.0 cuts over).

The steps are those of the order in `NEXT_REVISION.md`. Step 1 is what is built: the forms and the see-through
shape, surfaces with their quantities, a quantity's members and junctions. Steps 2 to 7 are comparisons, a field
given by a rule, storage, populations, a field on a grid, and hints.

### Fields (`FIELDS.md`), questions 1 to 6

1. A field as a section of its own, given in each epoch by a rule or on a grid, in place of section 8.3's grid as a
   kind of domain with an association on a quantity?

   > Answer (the lead, 7 December 2026): As proposed. A top-level `fields[]` section whose epochs give `rule` or
   > `grid`, with grid samples on track kind `field`, retiring section 8.3's reserved "regular grids" domain and
   > granting `SURFACES.md` answer 6 its one exception (the `present` mask may use bricks). Require field tracks to
   > target a single medium entity (`entity_ids: [field.entity_id]`, never `population_id`).

2. Two capabilities under the one declaration, with a vector field and an exchange under names of their own?

   > Answer (the lead, 7 December 2026): As proposed. Separate capabilities `field_rule@1`, `field_grid@1`,
   > `array_bricks@1`, `field_vector@1` and `field_exchange@1`.

3. A rule's forms kept to those two readers compute to the same 64-bit number: `uniform`, `gradient`, `step`?

   > Answer (the lead, 7 December 2026): As proposed, with two IEEE-754 precision clarifications:
   >
   > - Specify strict left-associated scalar arithmetic with no FMA contraction for `gradient`
   >   (`(((value + gx*(px-ax)) + gy*(py-ay)) + gz*(pz-az))`) and `step` (`... >= 0.0`, so `-0.0` maps to above),
   >   plus `value.finite` on all rule and box coordinates and values.
   > - Defer exponential and transcendental forms until an explicit error bound is declared.

4. Bricks, levels and each chunk's least and most; and the least and most on every array of numbers?

   > Answer (the lead, 7 December 2026): As proposed on bricks, packager-only levels, and
   > `value_min`/`value_max`. Yes: require `value_min`/`value_max` on every chunk of every numeric scale array
   > (field values, scalar and member quantity values, and `exchange.amount`) so `range.js` works past 32 MiB
   > without reading resources; omit them on masks (`uint8`), integer id and index tables (`cell`, `numbers`,
   > `parent`, `from`/`to`), and non-scale geometric arrays (`rigid_pose`, etc.). Also:
   >
   > - Compare `chunk.range` numerically (`-0.0 == 0.0`), omit both keys when a chunk has zero read values, and
   >   document that on member quantities `value_min`/`value_max` is chunk-wide over read entries.
   > - State the packager's high-edge policy for `values_at: "cell"` coarsening when a grid dimension is not
   >   divisible by the factor (average the remaining fine cells, or mask the partial edge cell).

5. An exchange as a cell and an amount for each body and slot, counted since the row before?

   > Answer (the lead, 7 December 2026): As proposed. Keep the signed `amount` with explicit `positive`
   > (`from_field` | `to_field`). State explicitly whether multiple nonzero slots for one (sample, entity) targeting
   > the same cell sum cleanly on display, and under `field.exchange` refuse any unmasked nonzero amount indexing a
   > cell where `present == 0`.

6. A limit of 4 GiB for a run's fields until storage past plain binary resources is designed?

   > Answer (the lead, 7 December 2026): As proposed (a provisional 4 GiB cap across all levels of a run's fields
   > until compressed or typed-array chunk storage is designed and benchmarked).

### Populations (`POPULATIONS.md`), questions 7 to 12

7. A member as an entity whose declaration is a row, with its id derived as `<population>:<number>`?

   > Answer (the lead, 7 December 2026): As proposed. Members stay entities on the existing `entity` axis,
   > declared via `domains[]` kind `population`, derived id `<domain_id>:<number>` (canonical `uint32` decimal, no
   > leading zeros except `0`). Forbid `:` inside `domain_id` itself so that `<domain_id>:<number>` parses
   > unambiguously, and settle the separator against the viewer's address grammar. (JSON keys are unambiguous; in
   > prose you may write "population member" and "quantity member", or "individual".)

8. Membership by epochs, with one epoch for the run as the simple case?

   > Answer (the lead, 7 December 2026): As proposed. Membership by epochs, one epoch for the whole run as the
   > simple case. Under `population.table`, require strict `birth_s < death_s` when `born == 1` and
   > `retired == 1`, finite `birth_s`/`death_s` when their flag is 1, and `parent != own number` when
   > `has_parent == 1`.

9. A pose track and a shape of a population with no frame for each member?

   > Answer (the lead, 7 December 2026): As proposed. Rule 18's one exception: a population `rigid_pose` track
   > declares `parent_frame_id` and no `frame_ids` (driving no child frames), and a population shape follows
   > `position_track_id` / `pose_track_id` / `direction_track_id` directly.

10. A large sheet as two populations: the compact form answer 11 meant?

    > Answer (the lead, 7 December 2026): As proposed: this is exactly the compact form answer 11 on `SURFACES.md`
    > meant. Add two validator checks:
    >
    > - When a surface epoch names `face_population: {domain_id, epoch_id}`, require
    >   `face_count == population_epoch.member_count` and require the surface epoch's time span to lie inside the
    >   population epoch's span.
    > - Fix the exact field name for a constant declared entity end (for example `from_entity_id` /
    >   `to_entity_id`, mutually exclusive with the `from` / `to` array column), and when both ends join the same
    >   population, require `from != to`.

11. A recorded summary as a quantity that says `summary`, and the viewer's own always labelled?

    > Answer (the lead, 7 December 2026): As proposed. Recorded summaries carry `summary` on the population's
    > context entity (distribution bins via `quantity_members@1`, specifying the `[low, high)` half-open bin
    > convention with ordered non-overlapping edges); viewer-computed counts and histograms stay visibly labelled
    > as viewer-derived from saved rows only.

12. `index_maps.entity` removed for every track, and a limit of 2<sup>19</sup> members?

    > Answer (the lead, 7 December 2026): As proposed. Remove `index_maps.entity` globally across all tracks in
    > 2.0, and adopt the provisional 2^19 (524,288) members an epoch limit pending GPU draw and 5 to 12 MiB resource
    > fetch measurements.

### Comparisons (`COMPARISONS.md`), questions 13 to 18

13. A comparison names cases, and a case's runs and refused picks are its repeats?

    > Answer (the lead, 7 December 2026): As proposed. Cases group repeats across runs and refused picks (keeping
    > refused cases visible in lists and sweeps). Require `replicate` to be a non-negative integer (not a bool),
    > mandatory when a case has more than one run or pick and permitted (for example 0) on a single-run case too.

14. A run's `parameters` read, declared once in the manifest?

    > Answer (the lead, 7 December 2026): As proposed. Validate flat `run.parameters` against the manifest's
    > `parameters[]`. Specify clearly what `unit` holds for boolean and string parameters (`""` or `"1"`), require
    > finite numbers (`value.finite`), and reject booleans as numeric sweep values.

15. The three kinds, and a change as words with a parameter, events and tracks where it can be?

    > Answer (the lead, 7 December 2026): As proposed (`control`, `sweep`, `models`; `changes[]` with required
    > `says` and optional `parameter_id`, `event_ids`, `track_ids`). Edge case to specify: when a case consists
    > solely of a refused pick (no runs), validate `parameter_id` on `refused.parameters` and apply `event_ids`,
    > `track_ids` and `aligned_at` across non-refused runs only (so a refused sweep point or arm does not trigger a
    > false validation failure on missing events).

16. An overlay in one space only where a comparison says `same_world`?

    > Answer (the lead, 7 December 2026): As proposed. Overlay in one space only when `same_world: true`, side by
    > side otherwise; convert lengths for overlay only across known SI length units in the contract's table (fall
    > back to side by side otherwise).

17. No capability: fields of the manifest in the next revision?

    > Answer (the lead, 7 December 2026): As proposed. No capability: required (possibly empty) `parameters` and
    > `comparisons` fields in the 2.0 manifest.

18. Across two packages, words only for now?

    > Answer (the lead, 7 December 2026): As proposed. Cross-package comparisons stay words-only in 2.0 to preserve
    > single-package validation.

### Presentation (`PRESENTATION.md`), questions 19 to 22

19. Hints in one document of their own, never required, their breaches a note and the document dropped whole?

    > Answer (the lead, 7 December 2026): As proposed. The seven-rule separation, the drop-whole
    > `presentation.dropped` note for semantic breaches (while keeping file, digest, cap and machine-path checks
    > fatal), and a fail-closed recorder (`RecordingRefused`) are approved cleanly. Specify that if both `run_ids`
    > and `comparison_id` are absent, `opening.time_s` checks against the default opening run (and drops if no
    > non-refused run is open).

20. Camera presets moved there, which changes answer 4 on `SHAPES.md`?

    > Answer (the lead, 7 December 2026): Yes: I revise `SHAPES.md` answer 4 and agree to move `camera_presets`
    > into `presentation.json` (retiring `camera_presets@1` and `camera.preset`, keeping the geometric validity
    > checks and explicit tolerances as `RecordingRefused` in the recorder and `presentation.dropped` in validators
    > and readers, while keeping `see_through` on shapes under `shape_forms@1`).

21. The name `cells.presentation@2`, the file in place of `views/`, and the cap of 256 KiB?

    > Answer (the lead, 7 December 2026): As proposed. Format `cells.presentation@2`, top-level
    > `presentation.json` replacing `views/`, provisional 256 KiB cap.

22. One form for "what is charted", shared by a hint and an address?

    > Answer (the lead, 7 December 2026): As proposed. One shared chart-series specification across
    > `presentation.json` hints and viewer addresses, to be finalized with the charts proposal.

### The whole (`NEXT_REVISION.md`), question 23

23. The order above: is it the lead's order too, and are the built rows promoted before the new ones are built?

    > Answer (the lead, 7 December 2026): Yes: the eight-step order is approved, and step 1 promotes first (as
    > revision 1.7 / recorder 0.3.0, excluding `camera_presets`), followed by steps 2 to 7 landing in your exact
    > proposed sequence as revision 2.0, with `BODY_MODELS.md` reviewed on arrival and slotted after step 5 where
    > it binds to populations.

The lead closed with what comes next:

> Ready for `BODY_MODELS.md` whenever its builder hands back, and ready to review and land step 1 (1.7 with
> recorder 0.3.0) as soon as `spatial-surfaces` drops `camera_presets` and rebases/opens for promotion.

### The lane, after the answers

- **Taken, all 23.** Each is written into its proposal, so that the proposal reads as what is agreed: the fields'
  tables, the validators' rules and codes, and the worked examples where an answer reaches them. `NEXT_REVISION.md`
  carries the numbering, the approved order and each row's state.
- **Where an answer left a choice open,** the lane made the plainest one and marked it in its proposal as "the
  lane's choice, open to the lead", so that it can be confirmed or changed:
  - **the policy at a grid's high edge** when a level is coarsened and the factor does not divide an axis: the mean
    of the fine cells that remain (`FIELDS.md`, answer 4);
  - **several slots of one body on one cell** add, and the view shows their sum (`FIELDS.md`, answer 5);
  - **the arrays answer 4 does not name** (the other arrays of geometry, a vector's and a category's values, a
    phase, a segment's times, a population table's flags and lives) give no least and most (`FIELDS.md`, "Which
    arrays give them");
  - **the field of a junction's constant end:** `from_entity_id` and `to_entity_id`, the answer's own example
    (`POPULATIONS.md`, answer 10);
  - **the unit of a parameter whose values are words or `true` or `false`:** `"1"`, with the check that holds it
    (`COMPARISONS.md`, answer 14);
  - **what the default opening run is,** read from the manifest alone, and that a comparison which opens on no run
    drops a hinted time as the default opening does (`COMPARISONS.md`, "The opening, exactly"; `PRESENTATION.md`,
    answer 19);
  - **the code of each added check** for which an answer names none (each proposal lists its own).
- **Still to be settled, by an answer's own words:** the mark between the two parts of a member's id, against the
  viewer's address grammar (answer 7); the form of a chart's series, with the charts proposal (answer 22); and the
  three limits the answers keep provisional (answers 6, 12 and 21).
- **Two questions are put back to the lead,** in `NEXT_REVISION.md` ("Still open with the lead"): what revisions
  1.7 and 2.0 write as `schema_version`, since every package of revision 1.6 already writes `2.0.0` under formats
  already named `@2`; and whether a package is to be tied to the contract's revision at all, which today it is not.
- **Texts the answers revise that are not changed yet:**
  `SURFACES.md`, answer 6 (the exception for a grid's mask, answer 1) and answer 11 (settled by answer 10); section
  8.3 of the specification (answer 1); rule 18 (answer 9); and the contract's sentence for `value.finite`, which
  speaks of arrays (answers 3 and 14). `SHAPES.md`, answer 4 (camera presets, answer 20), stood first in this list
  and is revised since, with revision 1.7.

## The lead's second set of answers, 7 December 2026

After the 23 answers, four more things stood before the lead:

- **The six questions of `BODY_MODELS.md`,** a proposal of another builder of the lane: what a package would
  declare so that it names a body model of the viewer's and binds its tracks to it.
- **Eight items on the chart of a hint,** which finalize answer 22 on `PRESENTATION.md`. They were put from the
  build of the viewer's charts (`VIEWER_AND_PACKAGER.md`, section 8).
- **The two questions on versions** that `NEXT_REVISION.md` put back ("Still open with the lead").
- **The four questions of the hand-over of revision 1.7 and recorder 0.3.0.**

The lead answered all of them on 7 December 2026, late, on the lane's branch at `d4be55668`, and the owner relayed
the answers. Each stands here in full and in the lead's words.

- **Three sets of numbers now stand side by side:** the 23 of the section above, the six of `BODY_MODELS.md`, and
  the four of the hand-over. Outside its own list an answer is named with its document: "answer 3 on
  `BODY_MODELS.md`", "answer 22, item 4", "the hand-over's answer 2".
- **Each proposal carries its own answers too,** with what they add written into its text.
- **Nothing is merged or promoted by these answers.** The contract stays frozen at revision 1.6 until the lead's
  dated decision promotes revision 1.7.

### Body models (`BODY_MODELS.md`), its six questions

1. A model named by a kind and a taxon, never by a viewer's file: agreed?

   > Answer (the lead, 7 December 2026): **Model named by kind and optional NCBI taxon, never by a viewer file:**
   > Agreed. Keep taxon strictly `type(taxon) is int and taxon > 0` (reject bool; not looked up by validators). A
   > viewer lacking an asset for that kind/taxon says so and falls back to the declared shapes.

2. Is the declared shape still required for an entity that has a model?

   > Answer (the lead, 7 December 2026): **Declared shape still required for an entity with a model:** Yes,
   > required. Keeps fallback geometry honest and keeps the run's own dimensions authoritative.

3. `stands_for`: are `cell_membrane` and `outer_surface` the two a producer can tell apart?

   > Answer (the lead, 7 December 2026): **`stands_for` (`cell_membrane` and `outer_surface`):** Yes: those are the
   > right two for `rod_bacterium` (inner capacitive/osmotic membrane vs outer hydrodynamic/wall envelope). Keep
   > `stands_for` a per-kind registry enum so future body kinds declare their own valid surfaces cleanly.

4. Should a model's entry be allowed on a run whose shapes are all declared as recorded geometry?

   > Answer (the lead, 7 December 2026): **Model entry allowed on a run whose shapes are all recorded geometry:**
   > Yes. Enforce `origin.kind == "illustrative"` on every `body_models` entry, mark unrecorded anatomical parts as
   > illustration, state which dimensions come from the run vs the taxon file, and keep the run's declared shapes
   > one press away.

5. A `centreline` port for a recorded filament: wanted for the first revision, or later?

   > Answer (the lead, 7 December 2026): **`centreline` port for a recorded filament (`curve_geometry@1`):** Later
   > (keep `body_model@1` tight to `pose`, `shape`, `turning`, and `places`; add `centreline` when a curve-recorded
   > filament producer exists).

6. Should the registry of kinds live in the contract (`registry.json`), or beside it as capabilities' names do
   today?

   > Answer (the lead, 7 December 2026): **Where the registry of kinds lives:** In the contract's single
   > machine-readable name table / registry beside capabilities, shape kinds, and error codes, so Python
   > (`src/cells/records/spatial_replay_contract.py`) and viewer validators share one exact source of truth.
   > (Tightening note: for `places` display `beads`, require a signed/directed non-categorical quantity track; keep
   > `foot: "mount"` refused on illustrative frames.)

### The chart of a hint (`PRESENTATION.md`): answer 22, finalized in eight items

Answer 22 agreed one specification of a chart's series, shared by a package's hints and the viewer's addresses, "to
be finalized with the charts proposal". The charts were then built with one form for what is charted
(`src/charts/request.js`), and eight things of that form were put to the lead. Their wording as put is not in the
repository, so each stands under the lead's own title for it.

> Answer 22, the eight chart-hint items (the lead, 7 December 2026):
>
> 1. **`worked` (`rate`, `turns`):** Agreed, restricted to that closed enum, always visibly labelled as
>    viewer-derived, and never differentiating across gaps, `sample_only`, or categorical tracks.
> 2. **Kind words (`line`, `strip`, `rows`, `pair`):** Agreed (the recorder refuses an unknown kind via
>    `RecordingRefused`; the reader falls back cleanly on unknown future kinds).
> 3. **Series order kept (`pair`):** Agreed: fix `series[0]` = x-axis and `series[1]` = y-axis, and require exactly
>    2 series for `pair`.
> 4. **Absent `entity_id` means every entity of the track:** Agreed for explicit `entity_ids` tracks; for
>    `populations@1` (`population_id` tracks, step 5), require an explicit `entity_id` (or refuse/cap) so an
>    omitted `entity_id` cannot explode into 20,000+ series.
> 5. **Scale ranges stay address/visitor-only, never in a hint:** Agreed (hard rule).
> 6. **Time window and lineup omitted from hints for now:** Agreed.
> 7. **Carry `member_id` in the series schema ahead of viewer member-quantity support:** Agreed.
> 8. **Drop the 200,000-sample cap in `PRESENTATION.md`:** Agreed (the per-pixel-column min/max envelope is
>    mathematically honest; keep the provisional <= 8 auto-opened charts / <= 8 series per chart opening-latency
>    cap).

### The numbering of versions: the ruling

On the two questions of `NEXT_REVISION.md` ("Still open with the lead"), and on the hand-over's question 3:

> The version numbering ruling (the lead, 7 December 2026):
>
> - **Contract revision 1.7 (step 1, additive):** keeps the `@2` format names and `"schema_version": "2.0.0"` (as
>   already built on `spatial-replay-recorder-030`), using the five promoted required capabilities
>   (`sheet_geometry@1`, `surface_quantity@1`, `quantity_members@1`, `junctions@1`, `shape_forms@1`) to gate 1.7
>   features.
> - **Breaking contract revision 2.0 (steps 2 to 7 and `BODY_MODELS.md`):** per section 5.1 ("where it is
>   incompatible with existing semantics, a new major version") and D346, bump all five document formats to `@3`
>   and `"schema_version": "3.0.0"`:
>   - `cells.experiment_package@3`, `cells.run_view@3`, `cells.source_arrays@3`, `cells.visualizer.replay@3`, and
>     `cells.presentation@3` (updating `PRESENTATION.md` question 21 from `@2` to `@3`).
>   - That gives immediate, explicit, mutual fail-closed refusal by format major version (`manifest.format` /
>     `view.format` / `index.format`) instead of cryptic missing-field errors.
> - **Tying packages to the prose contract revision number:** No. Keep prose revision numbers (1.6, 1.7, 2.0) out
>   of package JSON; packages bind strictly by `format` (`@major`), `schema_version` (major.minor.patch), and
>   capabilities.

The lead's first numbering, in the section above, gave revision 2.0 as "`schema_version` 2.0.0". The ruling
replaces that one value: revision 2.0 writes `3.0.0`.

### The hand-over of revision 1.7 and recorder 0.3.0: four answers

The four answers stand once, in full and in the lead's words, each under its question: in the section below,
"Revision 1.7 and recorder 0.3.0, drafted for the lead, 7 December 2026", under "Questions for the lead", 1 to 4.

### The lane, after the second set

- **Taken, all of it,** and written into the proposals. `BODY_MODELS.md` carries its six answers and each
  tightening. `PRESENTATION.md` has the chart's form as finalized, with its example and its rules brought level,
  and the format `cells.presentation@3`. `NEXT_REVISION.md` carries the ruling, and the three other proposals say
  `@3` where the breaking revision's formats matter to them.
- **The hand-over's answer 2 is conditional.** The status line says revision 1.7 when both merges have landed, and
  not before. With the two views merged on the lane's side, the line is written at the head of the contract's
  text as the lead approved it, with the decision's number, the commit and the tag of the landing left for the lead
  to fill in. They are written in since the landing of 8 December 2026: D484, `076fda0bb` and the tag
  `spatial-replay-recorder-0.3.0-landed-2026-12-08`.
- **Where an answer left a choice open,** the lane again made the plainest one and marked it "the lane's choice,
  open to the lead":
  - **what a validator reads as "signed"** for the display `beads`: the quantity's `sign`, in words, since
    revision 1.7 holds `directed` to quantities of junctions and no revision reads `sign` yet (`BODY_MODELS.md`,
    answer 6 there);
  - **a population's track with no `entity_id`:** of the three ways answer 22, item 4 names, the recorder requires
    the `entity_id` and a reader refuses the series that lacks it (`PRESENTATION.md`; `POPULATIONS.md`);
  - **a track kept at its samples only,** for answer 22, item 1: one any of whose entries says `sample_only`
    (`PRESENTATION.md`);
  - **what is wrong in a hint's document, and what is wrong only against a run:** the first is the note
    `presentation.dropped` and the document dropped whole, a chart's `scale` among it; the second is left out for
    that run and said, and is no breach. The recorder refuses both (`PRESENTATION.md`).
- **One question is put back to the lead:** a taxon written with a fraction part, as `83333.0`. Answer 1 on
  `BODY_MODELS.md` tests it by its type and refuses it. The contract judges every other whole number by its value,
  and a reader written in JavaScript cannot tell the two spellings apart once the JSON is read (`BODY_MODELS.md`,
  "What the answers add").

  > Answer (the lead, 8 December 2026; D487 in `docs/DECISIONS.md` on main): Refuse float taxon literals such as
  > `83333.0` in the Python recorder while accepting whole-number values in JSON/JS reader validation.
- **Settled since the first set:** the form of a chart's series (answer 22, now final) and what a package writes
  as its version (the ruling). The address grammar that answer 7 named is written, and none of its marks is the
  colon; `POPULATIONS.md` still calls the mark of a member's id provisional.
- **Texts the second set revises that are not changed here:** the name table and the registry, which gain the
  kinds of body (answer 6 on `BODY_MODELS.md`) and, for revision 2.0, the `@3` formats and `3.0.0`;
  `VIEWER_AND_PACKAGER.md`, section 8, which still says that `worked`, `scale` and a pair's order are put to
  `PRESENTATION.md` and not written into it; and section 5.1 of the specification, which names the formats.
  (Section 8 was brought level with answer 22 on 8 December 2026, with the charts themselves.)

## Revision 1.7 and recorder 0.3.0, drafted for the lead, 7 December 2026

> Landed, 8 December 2026. The lead landed revision 1.7 and recorder 0.3.0 through the engine gate (merge
> `076fda0bb`, tag `spatial-replay-recorder-0.3.0-landed-2026-12-08`; D484 in `docs/DECISIONS.md` on main, "Spatial
> Replay v2 revision `1.7` contract, recorder `0.3.0`, and validator hardening landed"): the two commits of
> `spatial-replay-recorder-030` as drafted, `238f8b970` and `9c613d7e2`, and one of the lead's own on top,
> `ff89a21e0`. Main's recorder is version 0.3.0, and the contract is frozen at revision 1.7. What follows is the
> draft's own record, as it was handed over; the answers to its four questions are written under each, and what
> the lane did after the landing stands at the section's end.
>
> **The lead's commit hardens the validator.** An independent review of the draft, by a reviewer who was not its
> builder, found three malformed arrays on a domain's tracks on which the draft's validator stopped with an error
> where it must give a report. D484 names them B1 to B3, and says of the commit:
>
> > **Untrusted-input validator hardening (`ff89a21e0`, caught by Round 1 independent review):** fixes three
> > reproducible crashes in `spatial_replay_validate.py` (`check_unit_rows` `count == 0` guard preventing
> > `ZeroDivisionError` on `[T, 0, 4]` `material_frames`; `check_tracks` domain-track `places == 0` and
> > `validity.shape[1] != places` guard preventing `IndexError` & silent misalignment on categorical surface/curve
> > quantities; `len(ids) != 1` guard before `sampled.append` preventing `IndexError` in `check_lives` on
> > multi-entity domain tracks with `validity`).
>
> The three faults were in the validator as the lane handed it over. Two of them were older than the draft: the
> validator of revision 1.6, on main since Milestone 0, stops in the same way on a curve's material frames over no
> points and on a curve's track, with a mask, that names two entities.

On 7 December 2026 the lead answered the lane's 23 questions on the next revision and gave its numbering. The
answers are recorded in full above, under "The lead on the next revision, 7 December 2026".
What this section rests on:

> - **Step 1** (already built on `spatial-surfaces`, minus `camera_presets`): promote now as **revision 1.7**
>   (strictly additive over 1.6, zero rework of existing fixtures) with **recorder 0.3.0** on main.

Answer 20 moved camera presets into a document of hints, in a later revision, and retired `camera_presets@1` and
`camera.preset`, keeping the checks of a preset's geometry and `see_through` on shapes. Answer 23 said that step 1
is promoted first.

This is step 1, prepared as recorder 0.2.0 was: a clean branch off main that holds engine files only, for the lead
to review with one `git diff` and land, and the lane's own branch beside it. Neither is pushed, and no branch was
rebased.

| Branch | What it is |
| --- | --- |
| `spatial-replay-recorder-030` | Two commits on main at `eaec9b316`, head `9c613d7e2`. Four files: the three modules under `src/cells/records/` and `tests/unit/test_spatial_replay_recorder.py`. No file under `visualizer/` |
| `spatial-surfaces-17` | The lane's branch `spatial-surfaces` at `2574dc521` with main merged (`52d72446a`, no conflict), camera presets taken out (`fc8b46b2d`), the contract's text at revision 1.7 (`186657347`) and this section. Its four engine files are the first branch's, byte for byte |

`git diff origin/main spatial-replay-recorder-030` shows all of the first: 4 files, 1,540 lines added and 346
removed.

| Commit | What it does |
| --- | --- |
| `238f8b970` | The name table and the validator at revision 1.7: five capabilities defined and none reserved; a surface as a kind of domain, each kind a class; the six forms, `see_through`, a `segment`; a quantity's members; junctions and `directed`. The recorder stays 0.2.0 here, ported to the validator's classes and no further, and its test passes as it stands on main: 21 tests |
| `9c613d7e2` | Recorder 0.3.0 writes what revision 1.7 added, with its test: 26 tests |

Two commits and not one for each promoted row. The validator and the name table come first because the recorder
reads their tables for its refusals and its capabilities. A split by row would have needed validators that never
existed, each with a test file of its own.

**What changes for a caller of version 0.2.0.**

- Nothing in what 0.2.0 wrote. A run on entities or on a curve is written byte for byte as 0.2.0 wrote it, but for
  the version's word.
- What 0.2.0 refused by name is written: a domain of the kind `surface` (with each epoch's static arrays in
  `Domain.arrays`), a track of the kind `surface`, a quantity on faces or vertices, a quantity's `members` and
  `directed`, relationships of the kinds `junction_from` and `junction_to`, a shape's `see_through`, the six forms
  and a `segment`.
- Still refused by name, before anything is written: a domain of another kind, a quantity on anything else, a
  curve said to be flat, and a view section the contract has not. `camera_presets` is such a section, as it was
  for 0.2.0.

**Checked,** on the four files laid over a clean checkout of main at `eaec9b316`:

- The recorder's test: 26 passed in 2.6 s by pytest's own count, on a loaded machine. Milestone 0's test, which
  runs the rotor's world once, passes too (3 tests, 30 s): the driver records with 0.3.0 unchanged.
- The linter as the gate runs it passes on all four. At the repository's own settings the recorder and its test
  pass the linter and the formatter and have no line over 100 characters. The name table and the validator have
  such lines, 63 and 742, as they have on main (44 and 533): they were not reformatted.
- The gate's guard set, all seven files: 66 passed.
- No other file of the engine names anything that changed: the rotor's driver and its test call `Track`, `Stream`,
  `Run`, `write`, `engine_source` and `check`, and none pins the version.
- **The same but for the version's word.** Main's own recorder 0.2.0 and 0.3.0 each wrote seven packages of the
  test's toy and filament (cut once and twice, two runs in one package, a producer's source, a snapshot's): 44
  files, 29 the same bytes and 15, each manifest and each run's evidence, the same but for that word in one place.
  The guide's two examples on entities and its curve, run as printed with each recorder: 22 files, 15 the same and
  7 the same but for the word. The guide's fourth example, the joined cells, is refused by 0.2.0 by name and
  recorded by 0.3.0.

**For the tier record,** all in `tests/unit/test_spatial_replay_recorder.py`, and no new test file. None of the
new tests compiles or runs a world.

- Ten ids are new. Four tests, 0.02 to 0.04 s each: `test_a_declared_form_passes_through_with_its_capability`,
  `test_a_sheet_and_a_moving_surface_are_written_with_their_epochs_arrays`,
  `test_each_capability_is_worked_out_from_what_a_run_holds` and
  `test_members_and_junctions_are_written_and_their_capabilities_worked_out`. Six rows of
  `test_a_malformed_declaration_is_refused_with_nothing_written`, under 0.005 s each: `plant7` (a domain of the
  kind `volume`), `plant8` (a quantity on `edge`), `plant10` (a curve said to be flat), `plant11` (a quantity on
  faces in a domain the run has not), `plant12` (a surface's vertices fewer than its count) and `plant13` (a
  member count that does not fit).
- Five ids of main are gone, and the gate has to be told of them: rows `plant7`, `plant8`, `plant10`, `plant11` and
  `plant12` of the same test as main has them. They held 0.2.0's refusals of `surface`, `face`, `members`,
  `see_through` and `junction_from`, which revision 1.7 promotes. A row's id carries its words, so the two that
  only changed their plant are new ids too.
- Rows `plant0` to `plant6` and `plant9` keep their ids; `plant9` is main's row on `camera_presets`.
- The file's row in `tests/test_tiers.json` is left for the lead.

**Additive, and how that was shown.** Main's tools at `eaec9b316` and this branch's, each run from its own tree:

- Main's nine fixtures, 63 files, are written to the same bytes by both fixture tools; their nine play packages, 84
  files, are the same bytes from both packagers.
- On those 18 packages both Python validators give the same report, and so do both readers' validators on the nine
  play packages: every one sound, with nothing said.
- Milestone 0's committed package is the same 11 files, with the same reports and the same play package.
- Every 29th of the 115,680 ways of making one value of their documents wrong, 3,989 packages at both levels: one
  verdict and one set of codes from main's validators and this branch's, with no difference. In 301 of them the
  words of a sentence differ and its code does not.
- Main's validators refuse each of the five new fixtures, and this branch's read each.

**Answered on 7 December 2026.** The lead answered the four questions the same day, and the owner relayed the
answers late that evening. Each stands under its question, in the lead's words. The status line is written at the
head of the contract as the lead approved it, with the decision's number, the commit and the tag of the landing left
for the lead to fill in. They are written in since the landing of 8 December 2026 (D484).

**Questions for the lead,** each with what the lane recommends.

1. **Five things revision 1.7 holds that revision 1.6 passed over.** "Strictly additive" holds for every fixture
   and package there is. It does not hold to the letter for a package nobody has written: one that carries a name
   revision 1.6 passed over and revision 1.7 gives a meaning to. Planted in main's sound fixtures, each of these
   is read by main's validators and refused by this branch's:

   | Planted | Refused at revision 1.7 as |
   | --- | --- |
   | `see_through` on a shape, whatever it holds | `capability.undeclared`; and `representation.field` on a marker, or for a word |
   | `members` on a quantity | `capability.undeclared`, with `track.array` or `quantity.field` |
   | `directed` on a quantity | `capability.undeclared` and `quantity.field` |
   | A relationship of the kind `junction_from` or `junction_to` | `capability.undeclared`; and `junction.ends` for one alone |
   | A curve's material coordinates in two chunks, at either level | `track.array` |

   The first four are answer 10 on `SURFACES.md` and "As built" on `SHAPES.md`: the capability wherever the key
   stands, so that no reader passes over a sign, a member, a seam or a see-through shape. The fifth is answer 6: a
   static array is one chunk. Recorder 0.2.0 refuses each of the four names and writes every array in one chunk,
   so no package it wrote is touched. The contract's text names the five ("What revision 1.7 holds that revision
   1.6 passed over"). The lane recommends keeping all five as built and as answered. Nothing was changed for
   them. If the fifth is to give way, the rule can be kept for a surface's arrays and lifted from a curve's
   material coordinates in both validators.

   > Answer (the lead, 7 December 2026): **The five things 1.7 holds that 1.6 passed over** (`see_through`,
   > `members`, `directed`, `junction_from`/`junction_to` requiring their capability wherever the key stands; a
   > curve's material coordinates in one static chunk): Keep all five as built (documented in the contract's text;
   > zero existing/0.2.0 packages affected).

2. **The status line** at the head of `visualizer/schema/SPATIAL_REPLAY.md` is the lead's and still says revision
   1.6. The text under it says 1.7. A line is proposed in the hand-over.

   > Answer (the lead, 7 December 2026): **The status line of `visualizer/schema/SPATIAL_REPLAY.md`:** Approved to
   > update to revision 1.7 when `spatial-replay-recorder-030` and the viewer's `spatial-surfaces-17` merge land.

3. **`schema_version` stays `2.0.0`.** A package of revision 1.7 writes the value revision 1.6 wrote, and the
   validators read any `2.x.y`. The numbering gives revision 2.0 the same value, `2.0.0`, which packages already
   carry: the breaking revision will need another value if a reader is to tell it from this one.

   > Answer (the lead, 7 December 2026): **`schema_version` on 1.7 vs 2.0:** `"2.0.0"` (`@2`) on 1.7; `"3.0.0"`
   > (`@3`) on the breaking 2.0 (as ruled above).
   >
   > (The ruling it names stands in full above, under "The numbering of versions: the ruling".)

4. **Camera presets.** The checks and their tolerances are kept in `SHAPES.md` with the two tests written out,
   and the code with its tests stands at `2574dc521`. The lane recommends that the document of hints takes them
   from there.

   > Answer (the lead, 7 December 2026): **Camera presets' checks and tolerances kept in `SHAPES.md` / `2574dc521`
   > for `PRESENTATION.md`:** Agreed.

**After the landing, on the lane's side.** The viewer's side of `spatial-surfaces-17` goes to main through the
branch `visualizer`: the name table's copy, the reader and its validator, the packager, the fixtures, the schema
files, the view and the documents. `visualizer` has moved since the surfaces branch last took it in, and two
builders are at work on the view from it, so that merge is a piece of work of its own.

> Done, 8 December 2026. The lane merged `spatial-surfaces-17` with its branch and with what was built on it
> since, and then merged main with the landing. The validator and the recorder's test take main's version whole,
> so the lane's branch differs from main in nothing outside `visualizer/`. The status line names D484, the commit
> and the tag.
>
> **The reader's validator on B1 to B3.** It did not have the three faults. It reads the rows of an entry on a
> domain's elements only where its epoch and its elements are sound, so it refused each of the three already, and
> with the code main's validator gives since the hardening. Each is a problem: neither reads the package.
>
> | The array | Main's validator before `ff89a21e0` | Main's validator since | The reader's validator, before and since |
> | --- | --- | --- | --- |
> | B1. Material frames over no points, `[T, 0, 4]` | Stopped: a division by zero | `curve.material` | `curve.material` |
> | B2. A mask of fewer places than its category's values, or of none, on a surface's vertices | Stopped: an index out of range | `track.epoch` | `track.epoch` |
> | B2. The same on a curve's points | Stopped: an index out of range | `curve.material` | `curve.material` |
> | B3. A track on a surface's faces, or on a curve's points, with a mask, that names two entities | Stopped: an index out of range | `track.field` | `track.field` |
>
> Eight rows of the table of breaches that both validators read hold the three, on a curve and on a surface
> (`tests/spatial_replay.test.mjs`). The validator as it was before `ff89a21e0` stops on five of them; the other
> three it refused already (a quantity over no faces, a mask over fewer points than its frames, a mask of more
> places than its category).
>
> **The sweeps, run again,** main's validator against the reader's, both from the lane's tree:
>
> - Every third of the 156,608 ways of making one value of a play document wrong, on all sixteen fixtures:
>   52,208 packages. Neither stops, and no verdict and no set of codes differs.
> - 2,046 packages that the first sweep cannot make: each array of each fixture given another length along each
>   of its axes (none, one fewer, one more), its chunks made to fit; each entry with no mask given one of another
>   number of places; each track given no entity, its first twice, and a second one. Neither stops, and no verdict
>   differs. The codes differed in 90, of two kinds:
>   - **88, the reader's, and mended.** A segment's times of another length than its tracks' arrays. Such times
>     cannot be read, and rule 15 of the contract holds no track's rows to them; the reader said `track.array` of
>     the rows as well. The reader still refuses to play such a track, and its whole check now takes the problem
>     back where the times cannot be read. One more row of the table holds it. This was so at revision 1.6 too.
>   - **2, left as they are, and put to the lead** (question 5, below).
>
> **Question 5 for the lead, 8 December 2026: an array on a domain's elements of another count than its epoch's,
> with nothing else wrong.** Material frames over six points where the curve's epoch has five, their ids made to
> fit, and material coordinates the same. Both validators refuse the package for the count (`curve.material`,
> `track.epoch`). Main's validator also reads the longer array's rows, on into the bytes that follow it, and says
> one code more of them: `unit.norm` of the frames, and `curve.material` of coordinates that then do not increase.
> The reader reads no row of an entry that is not its epoch's. The guards of `ff89a21e0` cover an array over no
> elements and a mask of another number of places than its values, and not this. The lane recommends that the
> validator read no row of such an entry, as the commit's own comment has it ("element-count mismatches on domain
> tracks are reported by check_on_domains"). That is a change under `src/cells/records/`, so it is the lead's. The
> reader is left as it is, and the contract's text names the difference ("Where the two validators differ").
>
> **The lead's answers, 8 December 2026.** The lead merged the lane's branch at `d1be41e8b` into main (merge
> `65f08d4cf`; D487 in `docs/DECISIONS.md` on main) and recorded four rulings there. Three are on this document's
> matters:
>
> > 2. Agreed to align Python validator's oversized-curve-array check in
> >    `src/cells/records/spatial_replay_validate.py` (`FOR_THE_LEAD.md` 1.7 Q5) in the next `src/cells/records/`
> >    pass.
> > 3. Approved JS validator rule 15 omission of redundant `track.array` when segment times themselves cannot be
> >    read (package remains refused by its time error, matching Python validator).
> > 4. Refuse float taxon literals such as `83333.0` in the Python recorder while accepting whole-number values in
> >    JSON/JS reader validation.
>
> So question 5 is answered: main's validator is to be brought level on that array at the lead's next pass over
> `src/cells/records/`, and until then the difference stands as the contract's text names it. The reader's mend
> on rule 15 stands as built. The fourth answers the question on a taxon that the second set put back
> (`BODY_MODELS.md` holds it). The first ruling is on the viewer's Engine map and is not this document's.

## The lead on the building of revision 2.0, 9 December 2026

Revision 2.0 is built step by step on the lane's branch `spatial-replay-20`, ahead of main. On 9 December the lane
put to the lead how it should land, and the choices its building had made so far that the lead's earlier answers
do not cover. The lead answered the same day. Main then stood at `4331d97c2` (D490 and D491 in `docs/DECISIONS.md`).

**Since the answers of 8 December.** The lead brought main's validator level on the oversized array of a curve
(D490: a row of a domain's track is read only once its entry is held against its epoch) and made the recorder
refuse a taxon that is not a positive whole number written as one (`check_taxon`). Question 5 of the hand-over of
revision 1.7 is closed by it. The lane merges main into its branch and carries the same rule through revision 2.0's
own tracks: a population's, a field's, a level, a large sheet's tables.

**The gate.** The lead's gate is gaining a check, before its lock, that runs
`visualizer/tests/spatial_replay.test.mjs` with the engine's Python whenever a file of
`src/cells/records/spatial_replay*` or one of the viewer's files that the two validators share changes. In the
lead's words, that "reinforces landing 2.0's engine and viewer sides together in one stack when ready so main stays
green at every commit".

### How revision 2.0 lands

> Review step by step as built; land once at the end in a single combined stack (`src/cells/records/` +
> `visualizer/`) so `@3` names one format on main.

The lane sends the lead, for each finished step, the commits that hold the engine's files. They hold nothing else,
and they follow one another in one line of history. The landing is one, at the end.

### A field on a grid (`FIELDS.md`)

The engine has its own design of a run that would record such a field (`docs/MOVING_FIELD_EXCHANGE_DESIGN.md` on
main, section 3.3), so the lane put the choices such a recorder will meet.

| What the lane built | The lead |
| --- | --- |
| Both validators hold each coarser level against level 0, in one pass over level 0 for each level, where `FIELDS.md` had said neither would. A recorded summary of a population is not worked out again. | Agreed on both. A level is a reduction the packager makes, the same every time, and holding it "catches silent corruption". A summary is checked for its form, its domain and that its numbers are finite, and no more. "Watch runtime at the 4 GiB limit so the reader's check stays responsive." |
| Levels and bricks are the packager's: a source package that gives either is refused (`field.level`, `chunk.brick`). | Agreed. A source package writes level 0, unbricked. |
| `between` is required on a grid of nodes and refused on a grid of cells; one track for each field; a field with `components` is refused by the name `field_vector@1`. | Agreed. |
| The limits: a grid under 2<sup>32</sup> values, a brick of at most 4 MiB, a run's fields of at most 4 GiB counting values, masks, levels and `present` masks. | Agreed as provisional, until the case at the limit is measured. The lead notes that the engine's own grid holds at most 2<sup>24</sup> values, so 256 an axis is already the largest single field it writes. |
| The codes `field.grid` and `field.level`, and `field.exchange` for an exchange, the name the engine's design uses. | Agreed. |

### An exchange's slots (`field_exchange@1`)

The lane proposed: the number of slots is the track's own; a row names every cell the body exchanged with since the
row saved before it; slots that name one cell add, signed. The lead agreed: that serves a run saved at every
exchange (one stencil's cells to a row) and one saved less often. The lead asks one thing more, that the contract
state the rule of a slot that is not used:

> Please specify the unused-slot rule explicitly for fixed rectangular `[sample, entity, slot]` arrays when a
> moving cell touches fewer distinct cells in a row (e.g., `amount = 0` with an in-bounds cell index, or masked by
> `validity = 0`).

The lane states it in the round that builds the exchange.

### The smaller choices

| What the lane built | The lead |
| --- | --- |
| Milestone 0's package states its two arms as a sweep over the drag, and the torque schedule, a list, left the run's parameters (`validation/spatial_replay/m0_rotor.py`). | Agreed. |
| A number in JSON that is not finite, or too large: `value.finite`, built for a parameter's number only, every other such number keeping its field's own code. | Agreed, "and keep `value.finite` consistent wherever JSON numbers are checked for finiteness (including `FIELDS.md`'s rule numbers alongside parameters)". **This changes what was built:** the lane brings both validators level with the answer in the round that builds the exchange. |
| Each chunk gives one least and one most for the whole chunk; a member's own scale is read from the arrays, up to 32 MiB. | Agreed. |
| The limit of 2<sup>19</sup> members of an epoch, where one saved row is one resource of 30.9 MB. | Stays provisional. |
| A large sheet's `seam` column: no frame and no origin stated yet; the lane proposed the surface's frame. | Agreed: the surface's own frame. |
| Step 7 needs the opening worked out in Python as it is in the reader; the lane proposed the contract's module. | Agreed, in `spatial_replay_contract.py`, "provided it stays pure stdlib (zero NumPy/JAX imports)". |
| The lane records Milestone 0's package again with its development recorder (`0.3.0+lane.1`) whenever a required section changes; those recordings name no snapshot. | Agreed. The lead records it again from a clean frozen snapshot at promotion. |

### The lane, after these answers

- The choices answered here lose their mark "open to the lead" in the "Built" sections of `COMPARISONS.md`,
  `FIELDS.md` and `POPULATIONS.md`, and gain the answer and its date, in the round that builds the exchange.
- The choices of the building that the lane did not put on 9 December keep their mark in those sections. They go to
  the lead with the commits of each step.

### The merge of main, and the exchange read against the engine's design: the lead's second answers, 9 December 2026

The lane merged main at `4331d97c2` and then at `8cd57e352` (D492) into its branch, and sent the lead the merge
commit `60a94f92e` and the engine's commit after it, `afebf8391`, with the sweeps' counts: both validators on
every altered package, no verdict and no set of codes differing, over 2,799 packages of shapes, masks and
entities (the two differences on a curve's oversized array, listed since 8 December, gone), 84,793 of every third
value of all 21 fixtures, and 31,385 of every value of the grid fixture's documents. The lead read
`f4e496df6..afebf8391` over the engine's files and found it clean.

| What the lane built or read | The lead |
| --- | --- |
| No row of a population's or a field's entry is read once an array of it is unsound or its policy is wrong (`held_entry_rows`), so a 2 in such an entry's mask is not said. Tracks on entities keep main's behaviour. | Agreed: it "matches D490 cleanly". |
| An exchange of a field with members: `amount` gains a last axis `member`, in the field's member order, and `cell` has none. | Agreed: `[sample, entity, slot, member]`, and `cell` stays `[sample, entity, slot]`. |
| A body that exchanges at more than one place of its own: each place is an entity, a part of the body, and an exchange's entities are those. | Agreed. |
| A row holds what moved since the row saved before, so a run saved less often than it exchanges does not keep each interval's bounds. | Agreed: a run that wants them records its exchange on a stream at the exchange interval. |
| A quantity `sampled_from` a field is the run's own sample; no validator holds it equal to the field's value at the place. | Agreed. |

The engine's design cites `FIELDS.md` by line; those lines have moved, and the lead brings the references level at
the next edit of that document.

**A taxon, for step 8.** Neither validator reads a taxon today. The lead ruled: once `body_model@1` is built, both
validators hold it by its value, "finite positive whole number 1 <= taxon <= WHOLE_LIMIT, rejecting booleans,
strings, and fractional floats; accepting 83333.0 by value in the validators to keep Python/JS parity, while the
Python recorder keeps requiring an exact int".

### What models a part (`MODELLED_PARTS.md`): the lead's answers, 9 December 2026

At the owner's request the lane proposed that a physical approximation may name the pieces of code that compute a
part (`pieces`: an id and a role) and the part's numbers as it ran (`parameters`: a declared parameter, its value
and where the number comes from), so that a press on a part can open what models it. The lead reviewed the
proposal at `c5a1c3899` and approved it for revision 2.0, built with step 8, before `@3` lands: "Carrying IDs only
(no links, no copied text), no new capability, and no new failure code is the right design." The seven answers are
in the proposal's own table ("Questions for the lead, with the answers"). Two of them change what was proposed:

- **A piece's id:** the last word before `@` may hold capitals (`[a-z][A-Za-z0-9_]*`), as the engine's ids are
  formed; the words before it stay lower case, and the version is a whole number from 0 with no leading zero.
- **Equal values of one parameter:** where a run and an entry both give it, `true` never passes as 1 nor `false` as
  0; both validators judge the kind apart from the value.

And five confirm it: the recorder holds an id's form and rule 12 only, as the validators do, and imports no
registry of the engine; the roles are `model`, `kind`, `law` and `operator` and no other; a parameter's `source` is
free words, not empty; the validators read no field of `provenance`, and the reader reads `provenance.source` where
it has one of the recorder's three forms; the lane drafts the change to Milestone 0's driver on
`spatial-replay-20`, for the lead to review with revision 2.0; and a drawn part of a body model answers a press
with the entity its port binds, a part no port binds saying that it is the picture's own.

**Added after the answers:** a component with nothing to press (the proposal's section of that name): an optional
`label` on an entry, optional `reads` and `sets`, and entries of equal `id` corresponding across the cases of a
comparison of the kind `models` (questions 8 to 10). **The lead approved all three the same day,** for revision
2.0 with step 8: `label` is an optional string that is not empty; `reads` names `tracks` and `fields`, and `sets`
names `tracks` and `event_kinds`, "the right three", each with at least one key where present, an empty object and
an unknown key refused (`detail.field`), and rule 12 kept for a kind of event in `cells`; and matching by equal
`id` needs no entry in `pairs`.

### Several bodies on one field: the lead, 9 December 2026

The lane told the lead that a replay of many bodies sharing one field is the next the owner wants to see, and asked
whether an exchange track holds what such a run would save. The lead: "Nothing new is needed in
`spatial-replay-20`." Each entity still has its own cells and its own signed amount for each slot; "where two
cells overlap on the same voxel, each entity records its own signed share on that voxel and the total voxel
exchange is their sum". The contract's text says so with the building of the exchange, and no validator sums
across entities.

The lead asks for the name and the commit of the lane's test package of 32 bodies in one field, in invented
numbers, when step 8 lands, as the package a recorder of such a run would aim at.

### The exchange as built, and the limit of a run's fields: the lead, 9 December 2026

The lane sent the lead the exchange's engine commits (`afebf8391..d63ac6815`, four commits of engine files only),
the sweeps' counts, the choices its building made, and what the measurement near the limit showed. The lead read
the commits and found them clean.

| What the lane built | The lead |
| --- | --- |
| `population_epoch` on each entry of a population's exchange, beside its grid epoch. | Agreed. |
| `seam_origin`, required where a large sheet's seam columns are and only there. | Agreed. |
| On a grid of nodes, an exchange's `cell` names a node. | Agreed. |
| The reader's stretch of time `(from, to]`, with no answer across two grid epochs. | Agreed. |
| An exchange's least and most on each chunk, over every slot and member that is read. | Agreed. |

For a recorder of the engine's own run, the lead noted two things the contract asks of it: the species' axis goes
last on an exchange of several species, and each segment's first row is masked.

**The limit.** The lane measured that the reader's whole check of a field on a grid blocks the page (20 s at a
package of 384 MB, 52 s at 1.20 GB) and that the packager holds an entry whole, and could not make the case at
4 GiB. The lead:

> Keep 4 GiB marked provisional on `spatial-replay-20` for now while documenting the measured ~1 GiB current
> ceiling in `FIELDS.md`. Before promotion to `@3`, either complete and measure the post-step-8 streaming packager +
> off-thread per-row reader check up to 4 GiB, or set the promoted `@3` limit to the largest size that actually
> passes end-to-end without OOM or UI lockup (no unverified 4 GiB ceiling at promotion).

So the limit that is promoted is one that was measured, end to end. The lane builds the packager's and the reader's
rework in the data round after step 8, and measures it.

### Step 8 as built: the lead, 9 December 2026

The lane sent the lead step 8's engine commits (`d63ac6815..95bac11f1`, four commits of engine files only), the
choices its building made, and the name and commit of the package the lead had asked for: `bodies-in-medium`
(`075f9a71a`), one run of 32 bodies in one shared field on a grid, in invented numbers. The lead read the commits,
the registry, `BODY_MODELS.md` and the package, with main at `ccd7edcf0`, and approved step 8.

| What the lane built | The lead |
| --- | --- |
| Milestone 0's driver (`validation/spatial_replay/m0_rotor.py`, the lead's file, drafted by the lane): the rotor's physical approximation names `cells.model.resolved_pump_tissue@3` as its model and `cells.kind.transporter@1` as its kind, gives the drag as a parameter with its source, and names no law. | Approved as drafted: leaving out the route and solver laws, which are the tissue's, "is accurate and clean". |
| The mend of a crash the sweeps found (entity ids that are not a list; a model's kind that is a list). | Verified and approved. |
| The registry's first kind, `rod_bacterium`: `pose` and `shape` required; the shape a capsule that stands for `cell_membrane` or `outer_surface`; the role `flagellum`; the places and the display each takes (`envelope` a tint, `cytoplasm` a level, `filament` a tint, `motor` beads). | Approved as built. |
| What each display takes: `tint` a state or a category, `level` a state, `beads` a rate. | Approved as built. |
| "Signed", for `beads`, read from the quantity's `sign` in words, or `directed`. | Approved as built. |
| A taxon held by its whole-number value in both validators, on a body model, an entity and a subject, while the recorder keeps requiring an exact `int`. | Approved as built. |
| `label`, `pieces`, `parameters`, `reads` and `sets` refused by name on the other two lists of `detail`. | Approved as built: the four roles of a piece match the engine's declarations word for word. |
| `body_model@1` in the reader's supported list. | Approved, "staying out of the page's `DRAWS` until the view reads `run.bodyModel`". |

**On the last row.** On the lane's branch the capability stands in the view's list since the merge of step 8
(`6065e8575`), so that the branch's own checks play the fixtures that now require it. The lead's condition is the
lane's too: it is honest only once the view's binding reads each body's entry in place of its convention. That is
the view's round now building, with a row that fails where the binding guesses against an entry. Nothing is
promoted with the capability in the list and the convention behind it; if that round does not land, the lane takes
the capability out of the list again.

**One polish, not blocking:** the message for a display that needs a signed quantity names `beads` outright; the
lead asks that it name the display the entry gives. The lane mends it in both validators in the data round now
building.

The lead also noted that main had moved on (D495, FR-87; the logging of FR-88 and FR-89), and that the scale
round's table of what passes end to end is what the plan for promoting revision 2.0 waits for.

### Revision 2.0 read, and every open choice answered: the lead, 10 December 2026

The lane sent the lead one note of everything open: `spatial-replay-20` at `8654ae820` with its checks, the engine
commits with no reading on the lane's record, the four mends of the final pass for a second reading, the reader's
changes since, the two lines main's gate lacks, the four additions to an opening, the limit as measured, a cap on how
deep a document may nest, and the thirty choices of the building still marked open (O1 to O30, gathered in the final
pass). The lead answered all of it, with main at `398e54c07` (D496).

**Read, and clean.** The engine's commits `95bac11f1..02392d392` (the scale round `78b1359c1`, `f7eb891bc`,
`3723169ea`; the polish of `body_model_wrong`, `c750d5a8b`; the hints `323b70436`, `689e17928`; the final pass
`8237d4a13`, `17334696a`, `ef623d030`, `02392d392`). The final pass's four mends, read a second time and approved
(`8237d4a13`, `ef623d030`; the reader's `c96cc3284`, `eaeca7d4b`): a `directed` rate held to the contract's words of
direction, a member's id in `pairs.entities` held by an id's form, an absent `parent_frame_id` and an absent
population's `entity_id` read as `null`. The reader since the final pass (`0d5ed74ac..8654ae820` over the contract's
text, `arrays.js`, `grid_reader.js` and `package.js`), approved: the store's `pin` and `unpin`, `fieldRowsFirst`, a
grid checked a row at a time from one fetch with its problems in the same order, the pacer's `wait` and `account`,
and the plan of the frames a caller wants. **Not read line by line:** the 21 engine commits from the cut through the
first half of step 6 (`ccd7edcf0..f4e496df6` over the engine's paths). The lead will have a reviewer who built none of
it cover the engine's whole diff beside the promotion gate, before revision 2.0 lands.

**The gate and the promotion.** The lead adds `visualizer/tools/pack_fields.py` to the gate's two lists for the
landing. Milestone 0 is recorded again by the lead straight into `visualizer/tests/engine-packages/m0-free-rotor/` at
promotion, from a frozen snapshot, so that the lane's recording folder never lands on main; the lane's branch is not
gated before promotion with that folder added to the lists. The recorder's promoted version is `0.4.0`, agreed. The
lead renames the constant and writes the status line of the contract's text at promotion, as the lane's note for the
promotion lists them. The lane folds in main at `398e54c07`, the refreshed Engine map, and the rulings below, checks
the whole, and pushes one head as the viewer's branch; the lead then runs the independent review of the engine's side
and the combined promotion gate. One gate, not two: the viewer's branch as pushed before (`8c7597caf`) is not gated
alone.

**The rulings.**

| What the lane asked | The lead |
| --- | --- |
| The four additions to an opening (`PRESENTATION.md`, "Added on 9 December 2026") | **Approved as specified, all four:** a `fields` entry as a field's id or `{field_id, drawn}`, `drawn` over `slice`, `level` and `volume`, an unknown or unsupported way falling back to the viewer's default with a note, and the recorder refusing a word that is not one of the three; `opening.exchange` as `{track_id}` with an optional `entity_id`; `opening.trails_of`; `opening.select`. A stretch of time, a trail's length, a scale's range, an opacity, a level of detail and a slice's place stay out of the hints. Before promotion or straight after it, as the lane chooses, said before the promotion gate. **The lane's choice: before promotion.** |
| The limit of a run's fields, and the two holds of the page's thread near it | **Approved: 4 GiB is the promoted limit.** With 3.86 to 4.28 GB passing end to end under 8 GiB, the paced check's holds within a frame, and the two holds that happen once (opening a run, a whole `present` mask: 72 to 114 ms; in a browser no more than 74 ms at 256 cells an axis and 12 saved times, the first row drawn in 5 to 5.6 s), it meets the bar. Neither hold need go below a frame, and no worker is needed, before promotion. |
| A cap on how deep a document may nest (O28) | **64, the same in both validators, said as `json.invalid`:** eight times the deepest document the contract makes, and far below where either validator stopped. |
| O1 | Yes: `"1"`, any other refused. |
| O2 | Yes: the opening exactly as the contract's text has it. |
| O3 | Yes: `run.parameters`, `comparison.sweep`, `comparison.field`, `comparison.change`. |
| O4 to O7 | Confirmed as built. |
| O8 | Yes: `value.finite` alone takes the place of the field's own code, and nothing more is said of that place or above it. |
| O9 | Yes: those arrays give neither `value_min` nor `value_max`. |
| O10 | Confirmed as built. |
| O11 | Yes: a partial coarse cell at a grid's high edge is the mean of the fine cells that remain, and is not masked. |
| O12 | Yes: `track.field`, `population.track`. |
| O13 | Confirmed as built; the version becomes `0.4.0` at promotion. |
| O14 to O17 | Confirmed as built. |
| O18 | Yes: both are left as the run's own statement. |
| O19 | Yes: `from_entity_id`, `to_entity_id`. |
| O20 | Yes: `population.table`, `surface.entities`, `quantity.summary`, `entity.id`. |
| O21 to O24 | Yes. |
| O25 | Its choices 1 to 8 and 10 confirmed as built. Its ninth, yes: a JSON number too large for a 64-bit float inside the document of hints drops the document (`presentation.dropped`): a stated exception to `value.finite`, so that a bad hint never refuses a package that is otherwise sound. |
| O26 | Yes. |
| O27 | Keep the id's form (an id, or `<population>:<number>`), the same for `centre_on`, a series' `entity_id`, `pairs.entities`, `trails_of` and `select`. |
| O29 | **Refuse** a map of a `sample` axis, as `array.descriptor`, in both validators, so that the code holds rule 14 with no exception. |
| O30 | Keep main's behaviour for the promotion, as the contract's text says it; a later tidying is optional. |
| A third word of `worked` | `worked` stays closed to `rate` and `turns` for revision 2.0; answer 22 is not opened again before promotion. |

**The engine's documents the lane had listed as reading against the record** were corrected on main in D496 (D486
and `PROGRESS.md`, FR-81's status, the declarations' format, the second design note of the moving field exchange,
the pump composite's row); the exchange operator's own docstrings, the manifest's export of its later phases and a
library page for it are queued by the lead for a gated landing.

**The lane, after these answers:** the four additions are built as data and then by the view; the cap of 64 and the
refusal of a `sample` axis's map are built in both validators, each in its own commits; every mark "open to the
lead" is turned to its answer; main at `398e54c07` and the refreshed Engine map are merged; the whole is checked and
pushed as one head. The promotion's own steps (the version, Milestone 0's recording, the renames, the status line)
stay the lead's.

### The promotion prepared by the lane: the lead's second word, 10 December 2026

The lane answered that the four additions go in before promotion, that one combined head is pushed as the viewer's
branch, and that it holds the optional `entity_id` of `opening.exchange` to the same form of id as O27 names. It
offered to prepare the promotion's renames on its branch. The lead agreed to all of it, and said **yes** to the
offer: the lane prepares the renames to `visualizer/tests/engine-packages/m0-free-rotor/`, the recorder's version
`0.4.0` in every place, and the two assertions on a recording's source, so that the lead's promotion pass is three
things and no more: the two lines for `visualizer/tools/pack_fields.py` in the gate's lists
(`scripts/gates/freeze_snapshot.py`, `scripts/gates/gate_steps.py`), Milestone 0 recorded from a frozen snapshot
into `visualizer/tests/engine-packages/m0-free-rotor/`, and the status line of the contract's text. The lead's
independent review of `ccd7edcf0..f4e496df6`, by a reviewer who built none of it, is under way at `8654ae820`; when
the combined head is ready the lane sends its SHA, its checks and the engine's commits after `02392d392`, and the
lead finishes the review of what changed and runs the combined gate.

### The independent review, the search beyond it, and four limits: the lead, 10 December 2026

The lead's independent review of the engine's side (a reviewer who built none of it, on the tree of `8654ae820`)
asked for changes: five blocking faults (B1 to B5) and four smaller ones (NB1 to NB4), each a throw, a hang or a
false refusal on input that is malformed or hostile, none a change of what a sound package means. The lane reproduced
each with the reviewer's own inputs and mended each in an engine commit of its own with a row that fails before it,
and, as the lead asked, searched for the same class of fault where the review had not looked. That search found
fifteen more (F1 to F15). Twelve needed no ruling and are mended. Four needed a limit or a refusal, the same in both
validators, which the lane built as proposals and put to the lead. **The lead agreed to all four as built:**

| The fault | The lead |
| --- | --- |
| F2: nothing bounded the number of an array's axes | **Agreed:** `AXES_LIMIT` = 8, more is `array.descriptor`, said before any product of the shape is taken. |
| F3: an array's chunks could share the same bytes, and the `size.cap` of a run's fields was said only after its rows were read | **Agreed:** chunks whose bytes overlap within a resource are refused as `chunk.bounds` before any byte is read, and the fields' declared total is held to `size.cap` before a read. |
| F6: a place in a document was kept as a whole string for every problem said of it | **Agreed:** a place is carried as its parts and written only where it is said; at most `PLACES_LIMIT` = 16 places of `machine.path` are kept of one document, with a last line that says how many more; every place of a number that is not finite is still kept, so that its code stays exact. |
| F8: a `.npz` member was held only to its own descriptor's claim | **Agreed:** held to the least of its claim and `RESOURCE_LIMIT`, by the size the archive's directory states and while it is decompressed, and refused past it as `npz.member`. |

The lead will supply the gate's two parameters for the three test ids whose words were renamed (the rows `plant7`,
`plant8` and `plant10` of the refusals table) and expects the parity file's new count with the combined head. Main
moved on to `a890f2577` (D497) while the head was being made, changing nothing of the replay's files or of the viewer:
**the combined head is sent level with main at `398e54c07`, and the Engine map is brought level with D497 in a small
commit of the viewer's branch after revision 2.0 lands**, at the lead's word. The engine documents the map's refresh
had listed as reading against the record are logged by the lead for the engine's side.

### The combined head read: the lead's review of what changed, 11 December 2026

The lane pushed the combined head as the viewer's branch (`1188eae26`: revision 2.0 with the rulings and the review
built, the four additions to an opening as data and in the view, the promotion prepared, and the Engine map at main
`398e54c07`). The lead's reviewer read everything that had changed since the first review and verified it: the five
blocking faults and the four smaller ones mended, the nesting cap and the refusal of a `sample` axis's map, the four
additions, the faults of the search and F3 as ruled, the faster walks (held against the old ones on more than 13,000
random cases with no difference), the merge into main, the engine's tests, the parity file, and the privacy scan.

**The limit of an id, 256 characters, is agreed as built.** Two faults must be mended before promotion, and one
hardening is offered with them:

| The fault | The lead |
| --- | --- |
| D1: the limit of 256 holds an id of the id's form, and leaves an array's id and an entity's id of any length. Each is written whole into the place and the sentence of every problem said of its children, so a document of two to three megabytes with one such id of a megabyte and four thousand children still runs both validators out of memory | **Blocking.** The limit holds an array's id and an entity's id too, in both validators, the schemas and the contract's text, with rows. An entity's id keeps its looser set of characters. |
| D2: the schema of the hints builds a member's id by joining the id's pattern to the member's number, which left the limit's lookahead counting to the end of the whole, so the schema refuses a population's id of 256 characters with a member's number, which both validators take | **Blocking.** The lookahead counts to the member's mark, and the schemas are written again. |
| The reader cuts a problem's sentence only at the end of its check, and neither validator bounds the place a problem names | Not blocking, offered with the two: the sentence cut where it is said, as the tools' validator does; the place bounded; a namespaced word held to the id's limit; the schema's index maps closed to a `sample` axis and its shape and axes to the limit of axes. |

The lead then makes a short check of the two and goes straight on to the promotion pass.

### The updated head read: one more of the class, the lead, 11 December 2026

The lane pushed the updated head (`af190ff14`: the two faults of the lead's review of the combined head mended, every
problem bounded where it is made, and a sweep that makes every string of every document long in turn). The lead's
reviewer verified all of it (the array's id, the member's pattern in the schema of the hints, the bound at the root,
the three packages of two long places that share a key: a harmless difference of how many times a problem is said)
and found **one more fault of the same class, blocking** (D3):

- An entity whose id is past the limit is refused and enters neither the entities nor the lives, but both validators
  still take it into the set of declared entities that the tracks, and a comparison's pairs, are held against, since
  that set is made from the view's entities as they stand, before any is checked. A track of directions or of poses
  that names it is then read, and each of its rows that is wrong writes the whole id into its sentence before the
  sentence is cut: a megabyte of id and four thousand such rows run both validators past thirty seconds, and the
  refused id is said in the problems.
- **The lead's mend:** the declared set, and the comparison's own look-up, hold only entities whose id is within the
  limit, in both validators; the track is then said once to name no declared entity (`track.entity`) and its rows are
  not read. The two rows that held D1 for an entity expect `entity.id` and `track.entity`, and a row of such a track
  holds the fault.

Two notes that do not block: the reader cuts a frame's parent by UTF-16 units where the tools' validator keeps the
whole of it (the same code in both); and a number that is not finite under a resource's path of more than 1,024
characters keeps its own code in both validators, since a place is bounded before it is held against the places that
are not finite.

**What the lane takes from it.** The lane's sweep of long strings did not make this case: it gave each long string
children of its own place, and this needs a second thing elsewhere that names the long id and is wrong in a way of
its own. The lane mends the fault as the lead says, looks for the same shape at every other set of names made before
its items are checked, and widens the sweep to make such pairs.

The lead also said yes to the lane's request of the same day: the engine's coupled demonstration of its newest
features (two cells with coupled rotors in one shared field on a grid) is recorded with recorder 0.4.0 as a public
package, right after revision 2.0 lands on main; its public title and its kinds of entity and of event are agreed
then.

### Revision 2.0 landed: the lead, 11 and 12 December 2026 (D499)

The lane mended D3 as the lead said and pushed the head (`2d6b120ca`): the declared set a track is held against, and
a comparison's own look-up, hold only entities whose id is within the limit, in both validators; the sweep of long
strings makes pairs (a long id, and a second thing elsewhere that names it and is wrong in a way of its own).

**One row was answered before the push.** The lead's check of the two rows that hold D1 for an entity expected two
codes, `entity.id` and `track.entity`. Both validators give three: `entity.id`, `track.entity`, and one `track.array`
for each of the track's entries, each quoting its array and the track and never the entity. The third is the rule
that already stood for any track that names no declared entity (a track of a fixture given an entity declared nowhere
is said `track.entity` and `track.array` before D1, after it and at the head alike). The lead agreed, and the push
was not held: it "matches the existing undeclared-entity rule across both validators without adding a special case".
Making it two would have been a new rule (a track whose entities are refused has its entries passed over).

**The landing.** The lead merged the head, made the promotion pass and landed revision 2.0 on main (`da7a19d4f`, tag
`spatial-replay-v2-rev20-landed-2026-12-11`), recorded as D499 (`7813b80b9`):

| The promotion pass | As landed |
| --- | --- |
| The gate's two lists | `visualizer/tools/pack_fields.py` is in the parity files (`scripts/gates/freeze_snapshot.py`) and in the watched files (`scripts/gates/gate_steps.py`): a change to the fields' packager goes through the gate as the other tools of the contract do. |
| The contract's status | `visualizer/schema/SPATIAL_REPLAY.md` is frozen at revision 2.0: formats `@3`, `schema_version` `3.0.0`, recorder `0.4.0`. A package of revision 1.7 or earlier (`@2`) is refused by its format. |
| Milestone 0 | Recorded again by the lead from a clean frozen snapshot (`frozen_snapshot: true`, 11 files, 75,095 bytes); its binaries, views, indexes and events are bit for bit those of the checkout's build. The site's list packs the rotor from that folder at staging time, so the site carries the lead's recording. |
| The gate | Passed, with the engine's tests of the recorder (143), the cross-language parity (60 of 60) and the privacy scan at 0 for all four counts; D499 gives the whole of it. |

**What follows, in two hand-overs.** The lane's follow-up head holds no file the gate watches: the Engine map level
with main after the landing, the site's play packages, the unlisted links, and the view's first speed round. The
reader's speed round and the view's use of it change files under `visualizer/src/spatial/`, so they come after it as
a second head, through the gate, with the old-against-new sweeps and the values sweeps run on it.

### The second head: the reader's speed round and the view's use of it, for the gate, 12 December 2026

The lead is asked for a gate and a merge, and for no decision: nothing of a format, a schema, the contract's documents,
a validator's verdict, a tool, the fixtures' maker or the engine changes. What was built and what it gains, by counts
in the page, is in `VIEWER_AND_PACKAGER.md`, 18.23 to 18.25.

**The watched files that change: seven.** Six under `visualizer/src/spatial/`: `package.js`, `places.js`,
`exchange_reader.js`, `grid_reader.js`, `resolver.js` and `arrays.js`. And the parity test,
`visualizer/tests/spatial_replay.test.mjs`, at the lead's word of 12 December 2026 (its bounds by the clock, below).
`check.js`, `contract.js` and the schemas are as main has them.

| What changes | How |
| --- | --- |
| The reader's calls | Every call that stood keeps its name and its answers; `framesAt` is word for word as it was, since the parity file counts its calls. The new calls stand beside the old (`touchAll`, `framesAtOnce`, `lifeSpans` and `aliveIn`, `readPlacesMany`, `fieldRowView` and `fieldRowChanges`, the members' spans), each held against the call it stands beside, bit for bit, with a planted fault (`tests/spatial_reader_speed.test.mjs`). The exchange's sums are kept as they go, in the same order and so the same bits. `placeSource` no longer throws on a population's position track. |
| The evidence read later | `openRun(id, { evidence: "later" })`: a run is placed and its bodies drawn before the document its provenance names is read; the run's whole check reads it before it says anything. In the end the same problems are said in the same words. What a visitor sees differently: a run whose evidence alone is wrong was not drawn and is now drawn and then refused by its check; the page says the evidence is being read meanwhile, never that it is absent and never that the run is sound. A run that cannot be played is read again with its evidence and given as before. |
| A keep of a package's files | The resolver can keep a package's data files under their digests, in memory or in the browser's own store. It is built and **turned on nowhere**: no page passes a keep, the browser checks hold that on each kind of page (the public page, an unlisted page, the local page) with a planted fault, and it is the owner's to turn on, for the public page alone. |
| The browser check | The `spatial` scenario, alone at its limit of forty minutes, is ten scenarios that run side by side; a Node test holds that their rows are the rows the whole had, none twice and none lost. |

**How the lane held it.** Main's tree (the reader and the tools of the head the lead landed) against this head's, by
the sweeps of the promotion:

| Sweep | Result |
| --- | --- |
| Old against new: 23 fixtures, 37,678 variants | The tools' validator says the same on all 37,678; the reader says the same on all 37,016 it is given; no difference of any kind; the two validators agree on all 37,016 in the new tree. |
| The values, and the exchange's values: 364 and 3,900 variants | No difference. |
| The hostile set: 3,244 variants | Each as before, no failure. |

No reader file changed after the head the sweeps ran on. No time by the clock is claimed: the machine was loaded
throughout, so the gains are stated as counts and the clock's measures are owed.

**The parity test's bounds by the clock, at the lead's word.** The lane said that the test's 10-second bounds miss
under this machine's load (a load of 40 to 67 through 12 December; D499 records the same of the gate's own run), and
the lead answered: "prefer deterministic complexity/problem-count assertions plus a generous safety wall cap (e.g.
>= 30 s) so loaded cores don't false-fail", and that the stale comment on the rotor may be brought level while the file
is open. As built, in the one file, with the 60 tests keeping their names:

| What | Before | Now |
| --- | --- | --- |
| Every bound by the clock | The reader 10 s; the tools' validator 20 s or 30 s | A cap of 120 s for each, as a safety net. At a load of 45 the planted package `many` took 40 s by the clock and 7 s of the process's own time, so a cap of 30 s would still miss. |
| Counts, on each of the 17 planted packages | The codes equal in both validators | Also: both say as many problems; each report is at most 8 KiB a problem or note and 64 KiB more (a sentence or a place that quotes a megabyte breaks it, whatever the clock says); and at most 16 problems where the fault said one for each of thousands of entries (`longid`, `arrayid`). |
| The two tests' own timeouts | 120 s and 180 s | Thirty minutes flat and 8 minutes: whole, the first took 42 to 76 s at a load of 35 to 50 and 327 s at a load of 60. |
| The comment on the rotor | "the lane's development recording … from a checkout" | The lead's recording from a clean frozen snapshot since the promotion (D499); no row was false. |

**What it costs, said plainly.** Eight rows hold a fault of time alone, which no count the test can see holds without
a hook in the reader or the tools (none was added: the reader is as the sweeps ran on it): F5, F10, F11, F12, F13, B5,
B6 and the key of a stream's words. Their faults took 10 to 35 s on a quiet machine, which is under the new cap, so
the return of one of them is now caught only where it takes more than two minutes. The rows whose faults walked
billions of places (B2, B3) are still caught by the cap. And the new counts are argued from each fault's own account
in the file's comments: none was shown to fail with its fault planted, since the faults are mended in the reader and
no old reader was built for it.

**Offered, not built:** a bound on the process's own CPU time (`process.cpuUsage()`) around the reader's checks that
run in the test's process. `many` used 7.2 to 7.8 s of it while the clock ranged from 19 to 40 s, so such a bound
would give the eight rows their sensitivity back without the clock's misses. It would come through the gate, in the
same file, if the lead wants it.

**One proposal, built nowhere:** a thinned copy of every body's places, for the trails of a long run (a coarser level
of a pose or position array, as a grid has levels). It would be new data in a package and would change what is drawn,
so it is written down only.

### The third head: the parity test's processor time, the reader's order and the view's round, for the gate, 13 December 2026

One push on main's `7d0f1b340` (D500), as the lead offered on 13 December 2026 for all that the lane held: "a single
push on top of 7d0f1b340 so we gate once". The lead is asked for a gate and a merge, and for no decision: nothing of a
format, a schema, the contract's documents, a validator's verdict, the packagers or the engine changes. What is asked of
a later revision is written at the end and built nowhere.

**The watched files that change: three.** `visualizer/tests/spatial_replay.test.mjs`, and under
`visualizer/src/spatial/` the two files `grid_reader.js` and `package.js`. They change in two commits and in no other:
`c376a1231`, and on it `8c15de6a1`. The view's round (31 commits and their merges) was built beside them and touches no
watched file: at this head the three files are as `8c15de6a1` has them.

| What changes | How |
| --- | --- |
| The parity test's reader checks, held to their own processor time (`c376a1231`) | The bound offered in the second head's note, built at the lead's word. Every reader check that had a bound by the clock and runs in the test's process is held to `process.cpuUsage` (user and system) too, beside the cap of 120 s, which stays. Each bound is from a measure: at least three times the most the check took in four runs at a load of 45 to 61, and under half its fault's time where both can hold. The eight rows that hold a fault of time alone (F5, F10, F11, F12, F13, B5, B6 and the key of a stream's words) are held again. The measure is shown to fail: a walk of 0.3 s of processor time is past a bound of 0.1 s. The tools' validator and the child that reads the kept package run in processes of their own, whose processor time the test cannot read: those rows keep their caps alone. No test added or renamed. |
| The reader's whole check holds the rows a page asked for first before the tracks' rows (`8c15de6a1`) | `RunView.verify` took the rows of `fieldRowsFirst` only when it came to the fields, after the tables and every track. The fields' part of the check is now `gridCheck`: its `first()` reads the rows asked for as soon as it is called (once the data files that hold no field's rows are read, and again after each track's step), and its `all()` reads the rest after the tracks, as `verifyGrids` did (`verifyGrids` is `gridCheck(...).all()`). A check asked for nothing takes the same steps in the same order as before (`bodies-in-medium` 720 steps, `field-grid` 585). Nothing said moves: every problem, code and word is said where it was said, in the order of the rows. "Sound", `fieldRowsHeld`, `fieldRowsFirst`, `firstRowsNow`, `check.held`, the store's budget and the pins are as they were. Sections 18.2 and 18.15 of `VIEWER_AND_PACKAGER.md` are brought level. |

**The reader's order, by counts.** On a package of 32 bodies, 108 turning parts and a field of 241 saved rows, in Node
with a pacer giving the thread back at every step: the row at 0 s, asked for before the check, was held after 124 of
846 steps and 1,852,538 of 2,927,738 units of work, with all 115 tracks checked before it; it is now held after 8
steps and 4,480 units, with none. With the row asked for moved a saved row on at every pause, 0 of the 241 rows were
held before the last track's step, and 80 are now. The whole work is the same. In the parity test: a row asked for
first is held before any track's step; asked for anew after a track's step, it is held before the next; planted, the
old order put back is found; a bad row asked for first (a value not finite; a mask's value 2) is never held and the run
is refused in the words of the check asked for nothing; and every run of every package with a field on a grid, sound
and each planted breach of one, says the same words in the same order whether its field's rows are asked for first or
not.

**The view's round, no watched file.** What it holds, each with where it is said:

| What | Where it is said |
| --- | --- |
| Flagella that stop, start and reverse as the run's motors do: each thread's form and the bundle are a rule of the picture, following each motor's recorded turning and nothing the run does not record. E. coli's sizes and times are in the species' file, each from an open paper read in full. | `VIEWER_AND_PACKAGER.md`, 19.1 to 19.10; `BODY_MODELS.md`, point 8 |
| Many whole cells: every body large enough on the screen is drawn whole (64 of a form at most; four before), a far body reads as the same cell, the near level is drawn by each part's size on the screen, and at the whole level the envelope's shells, the ribosomes and the chromosome cost a few draws for all bodies. | `VIEWER_AND_PACKAGER.md`, 19.11 and 19.12 |
| A field seen as it changes: a volume's default opaqueness from the box's thinnest side, a slice drawn smoothly between the cells' middles (the cells' own values one choice away), and a field that follows the play while its run's check runs, saying so where it shows an earlier time. | `VIEWER_AND_PACKAGER.md`, 19.11 and 19.12 |
| A demonstration package of invented numbers, written whole by the viewer's own tool `tools/make_demo_swimmers.py` (with its test; it uses the fixtures' maker's helpers and the contract, and changes neither): 32 bodies drawn whole in a field that is used up as they move. Its manifest says that every number is invented. The package is not committed: the staging makes it. | `DEMO_SWIMMERS.md` |
| The site's packages: a package made by a maker of the checkout at staging, and a package carried and not listed, which plays by its address alone (`"listed": false` in `data/site/packages.json`; the demonstration is the one such). | `HOSTING_AND_API.md` |

**How the lane held it.**

| Check | Result |
| --- | --- |
| The whole browser check on the graphics card, at the head before the merge of main (`51860a71c`) | All 129 scenarios, 3,500 of 3,500 checks, 28 minutes; of the spatial rows none lost, none twice, none new without its entry in the rows' reference (`tools/references/spatial_rows.json`: 44 rows added and 20 renamed since its base, each with why, none removed). The merge of main changed no file under `visualizer/`: the tree checked is this head's. |
| The whole `npm test` at the merge of main (`135ed8863`) | 1,179 tests: 1,173 pass, none fails, 6 are skipped, as on every lane head (the five that need the map's build, below, and the one that needs a folder the engine's adapter wrote). |
| The site's own check on a staged copy of this tree | 183 of 183. |
| Frame cost, by the renderer's own counts, before and after in one sitting | The demonstration's opening: 7,764,975 triangles and 121 draws a frame before the near level was drawn by size, 1,008,505 and 105 after. The public example `bodies-in-medium`, still at its opening: main, where four bodies of a form at most are whole, 10 draws and a median frame of 15.8 to 17.6 ms; this head, 29 bodies whole, 128 draws and 17.6 to 20.2 ms. Pictures before and after the last change to the whole level: the same to 0.03 of a level in the mean. |
| The privacy scan against main | 0 for all four counts. |

**What is not level, said plainly.**

- **The Engine map stays at `7813b80b9`.** Main has since gained one engine file
  (`src/cells/records/continuum_replay.py`), which the map does not place yet. The five tests that need the map's
  build skip wherever the manifest is of another revision than the checkout, as on any lane head; they were run in a
  checkout with the manifest written at the head before the merge of main, and pass (`species_switch` 30 of 30,
  `protein_shelves` 51 of 51, none skipped), and the scene that build makes is the committed one but for the words of
  the revision and its dates. The refresh follows as a head of its own once the engine stack now at the gate and the
  folder `visualizer/tests/engine-packages/coupled-bioenergetic-swimmers/` are on main, with that folder's entry in
  `data/site/packages.json` in the same head.
- **The gate's advisory `ruff`** says one thing of the three changed Python files: `F841` in
  `tools/build_ecoli_atlas.py`, on a line that main has already. It is left as main has it.
- **No time by the clock is claimed** but the frame medians above, taken side by side in one sitting on a machine at a
  load of 2 to 14.

**Asked of a later revision, built nowhere.** Each is something the picture or the page had to do without. None is
needed for this head.

| Of what | What is asked | Why |
| --- | --- | --- |
| A turning part's state | A meaning a reader can use for a state's words: which value says the part turns in its swimming sense, which the other way, which stopped. | The model does not know which of a state's words means which way (19.2), so the sense is read from the angle alone and the state is only a tone. |
| A body's state | A state of the whole body (swimming straight, tumbling), where the run has one. | The bundle forms and comes apart by a rule of the picture from each motor's sense (19.4); a run that holds the body's own state could say it. |
| A thread's form | A recorded centreline of the bundle, or each thread's form by name over time, where the run models them. | The forms and the bundle are the picture's rule (19.3, 19.4) and are said to be; a run that models a filament could record it. |
| The angle | The producer's guide saying what resolution of the angle and what saving rate a reader of the sense needs. | A change made and undone between two saved rows is not seen (19.2), and a turn faster than the rows are saved cannot be followed, only its sense. |
| An opening (`cells.presentation@3`), five optional fields | `fields[].slice` (`across`, `at`, `turn`): where a field's slice stands. `fields[].opacity` and `fields[].between` (`cells` or `smooth`): how a volume or a slice is drawn. `exchange` with `track_id`, `from_s`, `to_s` and `whose`: the stretch the exchange's marks are drawn over, and whose. `trails` with `entity_ids`: the trails of named bodies only. `charts[].opened: false`: a chart offered and not opened. | Each is a choice the page offers and an opening cannot ask for today. The validators would hold that the ids exist, that a slice's `at` is within the grid's box, that an opacity is finite and above 0, and that a stretch lies in the run. |
| The reader's whole check | The rows a page asked for first taken before the run's other data files too, and those files read with more than one fetch in flight. | After `8c15de6a1`, on a cold open through a site with play pressed at once, the field first follows the play 1.5 to 2.1 s after the press (three opens). What is left of that wait is the run's other data files, which the check reads before any field's row and one at a time. |
| The check's progress | `onProgress`'s `total` counting the same work as its `done`. | On the package above `total` is 1,079,680 (the field's rows alone, 241 by 4,480) while `done` ends at 2,927,738. No page shows either number today (the card counts saved rows held), so nothing said is wrong; a page that drew a bar from them would be. |

### The fourth head: a field read in depth, the card's choices first, the Machines bench to scale and the checks' time, for the gate, 14 December 2026

One push on main's `b0a70fa56` (D504). The lead is asked for a gate and a merge, and for no decision: nothing of a
format, a schema, the contract's documents, a validator's verdict, the packagers or the engine changes, and nothing
outside `visualizer/`. What is asked of a later revision is written at the end and built nowhere.

**The watched files that change: one.** `visualizer/package.json`, in its `scripts` alone, in two commits and in no
other (`05e4cb2c5`, `a09382f46`): `test` gains the reporter that counts what was skipped, `test:release` and `select`
are new, `test:quick` is gone (what they do is under the checks' time, below). The parity test reads none of them.
Nothing under `visualizer/src/spatial/` changes, nor `visualizer/tests/spatial_replay.test.mjs`, nor anything under
`visualizer/tests/engine-packages/`. Of this folder's documents two change, both the view's own:
`VIEWER_AND_PACKAGER.md` (19.13, 20 and 21, all new) and `DEMO_SWIMMERS.md`.

**What it holds, each with where it is said.**

| What | Where it is said |
| --- | --- |
| A field read in depth. A volume is drawn as water that clears: amber where the level is high, paler with less, clear where it is used up; thinner near the eye, so that a view from inside the box still shows it; limited over a body, so that whole cells are seen in it. The picture strengthens what it shows so that it can be seen, and says so in one line of the legend; the direction is the run's, every number on the page stays the reader's, and nothing is moved in time. | `VIEWER_AND_PACKAGER.md`, 20.1 to 20.10 |
| Which way a field opens. Where at least three quarters of its first saved row is at least half that row's most it starts full and is drawn by the fourth power of the level; otherwise by the second, said "as a ramp" or "as a patch" in the legend and on the card. The power is a choice on the card and a word of the address. | `VIEWER_AND_PACKAGER.md`, 20.6 and 20.10 |
| Eaten, as recorded: a second way to draw the volume, from the exchange's own rows (the reader's sums by the grid's cells) over a stretch before the playhead, for every body or for the chosen one against the others. It holds eating alone, with no spreading in it. | `VIEWER_AND_PACKAGER.md`, 20.11 |
| A thread too fast to follow is judged by the run's recorded rate and the play's speed, not by the length of the frame drawn, its change eased over time, and it is drawn as a faint thread in a fainter shell. The model's words over the picture now say what is the picture's and what is the run's: "The body's form is the viewer's model of E. coli, an illustration; where it is and how it moves is the run's". | `VIEWER_AND_PACKAGER.md`, 19.13 |
| The experiments card. The visitor's choices stand first, each a select or a box, and the long words are in folds under them; the card and the legend are one column that scrolls as one; what is held at the column's foot (the colour bar, then a key that says an illustration, then a note) never covers a choice; an unlisted package says so in one line, its whole words a press away. A press and the pointer reach a body inside a see-through box. | `VIEWER_AND_PACKAGER.md`, 20.12 to 20.14 and 21; `docs/HOSTING_AND_API.md`, section 11 |
| Five more demonstration packages of invented numbers, each written whole by a tool of the viewer's (`tools/make_demo_patch.py`, `make_demo_full_tank.py`, `make_demo_long_box.py`, `make_demo_wide_tank.py`, `make_demo_gradient.py`), carried by the site and not listed. None is committed: the staging makes them. Each manifest says that every number is invented, and each stands in for no other run. | `DEMO_SWIMMERS.md`; `data/site/packages.json` |
| The engine's run `coupled-bioenergetic-swimmers` listed on the site: one entry in `data/site/packages.json`, packed at staging from the folder main holds since D503 (`visualizer/tests/engine-packages/coupled-bioenergetic-swimmers/`), which this head does not touch. | `data/site/packages.json`; `docs/HOSTING_AND_API.md` |
| The Machines bench to scale. Every machine of E. coli's bench is a shape at its measured size (24 of 24). Of the planarian's, 30 of 32 machines and 23 of 39 units are drawn at the size of the best-characterised relative's structure, each panel saying which organism and entry the size is from and that it is an approximation for this species (the owner's decision of 13 December 2026); the nuclear pore stays a card. The shapes are gathered at export into 46 files (`cells.visualizer.machine-shapes@1`), so that a published version holds 494 files of at most 511. The catalogue's folder is 18.99 MB, under the limit of about 20 MB for one committed set. | `schema/MACHINE_CATALOGUE.md`, `schema/MACHINE_SHAPES.md`; `docs/PLANARIAN_ATLAS.md` |
| The site's staging keeps what it made. A package is kept by every file its maker read (`tools/lib/traced_run.py`), a compressed copy by its file's content; a staging that took 27 minutes takes about 19, the site's own check included. | `docs/HOSTING_AND_API.md` |
| The checks' time. `npm run select` says which Node test files and which scenarios of the browser check a change can break, and a test holds that every file under `src/` and `tools/` has a rule. The browser check runs a routine set (116 of 129 scenarios) and, with `--release`, every scenario and every row; what the routine set leaves out is declared, each with why. A rebuild from saved downloads (12 test files) runs when its tool, what it reads or its outputs changed since its last pass on that machine, and says so where it is skipped. | `README.md`; `tools/lib/check_areas.mjs`, `tools/lib/check_tiers.mjs`, `tests/lib/test_cache.mjs` |

**What `npm test` now means, for whoever records it.** In a checkout with no record of an earlier pass (a fresh one,
a gate's snapshot) `npm test` runs every test, as before. Where records stand (`out/test-cache`, never committed), it
skips the 12 rebuilds whose inputs are unchanged and counts the skips in its last lines. `npm run test:release` runs
every test every time and reads no record: it is what `npm test` was, and it is what the lane ran for this head. The
lead's gate runs neither (it runs the parity test alone), so nothing of the gate changes.

**How the lane held it.**

| Check | Result |
| --- | --- |
| The whole browser check with `--release` on the graphics card, at `193cd933b` (this head but for six files changed after it, named below) | 125 of 129 scenarios and 3,536 of 3,545 rows, 63.8 minutes, at a load of about 27 (another job on every core of the machine). The four that did not pass are said below, each with what it was. |
| What `npm run select` names for those six files, at this head: 16 scenarios as the release set (the four among them) and 29 Node test files | All 16 scenarios, four at a time: 874 of 874 rows, 12.1 minutes, at a load of 18 falling to 7. The 29 files: 460 tests, 458 passed, none failed, 2 skipped (both need the map's build). |
| The three scenarios mended by rows, one at a time, three times each, before that | `spatial-many` 24 of 24 and `layers-closeup` 19 of 19 each time; `layers-switch` 14 of 14 twice and 10 of 14 once (its unsteady rows, said below). |
| `npm run test:release` at `193cd933b` | 1,191 tests: 1,185 passed, none failed, 6 skipped (the five that need the map's build, and one that reads a folder given by hand). All twelve rebuilds ran. |
| The site's own check on a staged copy of the view's tree at `763dc8695` (`193cd933b` but for the merge of main, which changes no file under `visualizer/`) | 238 of 238 on its first run, with the check as it stood at that revision. |
| The card's choices at 1440 by 813 on the lane's fixture `medium-compared-models` (two runs compared, each body drawn by the viewer's model with threads, walls drawn for context, opened as unlisted), while its runs are checked and after | Every choice in view: the last ends at 666 px and what is held at the column's foot begins at 683 while the runs are checked and at 721 after; no choice moves when the check ends. Before: three blocks held from 597, two choices under them, and while the runs were checked the held blocks lay one over another. |
| The privacy scan against main | 0 for all four counts. |

**What is not level, said plainly.**

- **The Engine map stays at `7813b80b9`.** Main has gained engine files since, which the map does not place yet. The
  five tests that need the map's build skip wherever the manifest is of another revision than the checkout, as on any
  lane head. The refresh follows as a head of its own, once, when the engine work now on its way to main has landed,
  as the lead offered.
- **The engine's run as it opens covers much of its own picture.** At a window 1440 wide its opening draws the
  exchange's marks (one cube for a cell of the grid) over a run 0.002 s long and opens its charts and a part's panel,
  so that little of the two cells and the field is seen until a visitor closes something. Nothing drawn is wrong; a
  lighter way to draw the exchange's marks is the lane's to build, and the opening's own choices are the package's
  (the fields asked for of an opening, in the third head's table, would let it say them).
- **One row of the site's own check still depends on the machine's speed; two more did, and what they hold has
  changed.** On one staged copy three rows failed at a load of about 23 and passed on the same files, byte for byte,
  at a load of about 14 (`tools/check_site.mjs`, `025c05355`).
  - *The cover's two rows hold an order where they held a time.* The first look was taken at a set 0.3 s and held
    to the first half second of the page's clock; on a slow machine it came before the cover's element stood. It is
    now taken on the first frame after the cover stands, or at the page's first paint where that comes first, and
    the row holds that the cover stands and that nothing of the page was painted before it. The bound of half a
    second is given up; the look at about one second keeps its window (0.9 to 1.6 s). In seven whole runs of the
    site's check at loads of 14 to 31 these rows passed every time, their planted fault caught every time.
  - *A package's row sets apart what the page left before it began, and is not mended.* It counted every file of
    another package answered while the package's page was open, and so a late fetch of the package opened in the
    tab just before. It now sets apart a request that no record shows this page beginning and that the check held
    only before this page's navigation began, and says so in its log; whatever it cannot so set apart still counts
    as the page's own. That is narrower than it was. A fault planted with it (the page under test itself fetching
    another package's file) was caught in seven runs of seven. The row still failed in three of those seven: the
    same file was held once more 293 ms after the navigation began, and counts. No page's own record shows that
    file asked for, and which page sends it is not settled. A mend that rests on no such judgement (every request
    held is answered before the next visit begins) follows in a later head.
- **The whole check found four scenarios not level, none of them run since the card and the column changed.** The
  lane's builders had run the scenarios of their own views; the whole release set was first run at `193cd933b`.
  What changed after it is six files: a bound, three tools of the check, the site's check and five lines of the
  field's view.
  - *A bound.* The address that opens a planarian unit fetches the species' bench in the catalogue, which the bench
    drawn to scale took from 362,970 bytes to 692,975. The address measured 1,761,563 bytes against a bound of
    1,575,000; the bound is set a tenth above the measure, with the reason beside it
    (`tools/references/fetches.json`).
  - *A table in a fold.* The row that holds the table of 256 bodies' values while a run plays read a table that now
    stands in a fold, closed as the card opens: the page rightly wrote no row of it. The row opens the fold by a
    press first. With it open the page writes 21 of the 23 rows on the screen and none off it.
  - *A row that read early, and a fault of the page found beside it by reading.* A row of the same scenario (the
    chrome built again at rest says what the page says) passed in the whole run and failed in a run by itself: the
    page said "shown as at 0.25 s, while the saved rows of the time shown are being read" where the chrome built
    again said the rows' own words, and the legend's height differed too. The row waited on a look of the page
    where it should wait on the read, and waits on the read now. Reading the code for it showed a fault no run was
    made to show: when a field's saved rows are read with the run at rest, the legend is drawn again but nothing
    writes the card's lines of the field again, so those words could stay on the card after the read had ended.
    They are now written again with the legend (`spatial_field.js`, five lines). Whether the words the row caught
    were the card's or the legend's is not known.
  - *The legend of the Layers view.* Two rows read the legend's box, which in the one column reaches up behind the
    card. They now read the legend as drawn: its top with the column at its head, its foot with the column scrolled
    to its end, and what is held at the column's foot. **One thing is worse for a visitor there and is not mended:**
    at 1400 by 900 the column is 1,079 px in a space of 779 and scrolls, so that of the legend's five rows of
    switches the fourth (the arrows) stands half under the window's foot and the fifth (how strongly the layers are
    drawn) wholly, where before the card above was cut to a box with a scroll bar of its own and the switches stood
    in the window. It is the owner's to weigh, and is asked of the owner with this head.
- **One scenario is unsteady and the cause is not found.** In two of its first six runs through the whole check's
  runner (the whole run, at a load of about 27, and a run by itself at about 10) a press on Voltage drops in the
  Layers view fetched the junctions' gate and the layer never came on within 30 s; the row and three that read the
  drops failed. In 46 runs after, it did not happen again: 28 of the scenario by itself (14 at this head and 14 at
  `62bbacd49`, the last head merged) and 18 through the runner. Whether it is older than this head is not known: at
  `62bbacd49` it has not been seen, in 14 runs. It is not set down to the load, since a press answered by a fetch and
  no layer would be a fault a visitor meets. Where the row fails it now says what the page held behind the layer
  (the layer's error, whether the run drawn is the one pressed on, each fetch of the gate), so that the next time
  shows the cause. Among those 18 runs one failed otherwise: the page was not drawn within six minutes of opening,
  its own font not arrived, straight after a scenario that passed in 16 s on the same machine.
- **Two rows were brittle and one view had a true fault, found earlier by scenarios of the release set run in
  part.** A row of the Scope view on a phone held by one free point of 52 and lost it to a change of a pixel or two
  (the bench's range); it now presses the body where a point is free and the part's own name where none is, and
  reads what the page chose. Two rows of the Cell view read the legend's box where it should read the legend as
  drawn. In the Origin view a note held at the column's foot stood 6 px past the column and was cut; the page is
  mended and its rows unchanged.
- **No time by the clock is claimed** but those said to be measured back to back on one machine: the Node suite 346 s
  with the rebuilds skipped against 528 s with all twelve, at a load of about 17. The browser check's sets are
  computed from one recorded run's seconds (about 22.5 minutes routine, 28 release, four browsers at once), not timed.

**Asked of a later revision, built nowhere.** One thing more than the third head's table, which stands. None is needed
for this head.

| Of what | What is asked | Why |
| --- | --- | --- |
| An opening (`cells.presentation@3`), two optional fields | `fields[].volume` (`water` or `eaten`) with `power` (1, 2 or 4) and, for `eaten`, the stretch (`last_s`, or the whole run so far): how a field's volume is drawn. | The picture chooses by a rule of its own from the field's first saved row (20.6), and the page's address can say otherwise; an opening cannot. A package whose field is a ramp or a patch by design could say so, where the rule reads it from a quarter and three quarters of one row. |

### The fifth head: the Engine map at `6c43294dd`, a comparison's words on the card and the site check's package row, for the gate, 14 December 2026

One push on main's `6c43294dd` (D505). It stands on the fourth head (`54fb4c5cc`), which is not merged as this is
written, and holds it whole and unchanged: the two may be gated as one, or the fourth first. The lead is asked for a
gate and a merge, and for no decision. Nothing outside `visualizer/` changes.

**The owner's answer to the fourth head's question.** The fourth head said that in the Layers view, at 1400 by 900,
the one column shows the card whole and leaves the last two rows of the legend's switches a scroll away, and that this
was the owner's to weigh. The owner answered on 14 December 2026: it stays as it is. Nothing was changed for it.

**The watched files that change: none more than the fourth head's one** (`visualizer/package.json`, as it stood
there). After the fourth head 14 files change, all the view's own: ten data files of the map, the Laws library and the
cards; `src/lenses/spatial.js` and `spatial_compare.js`; `tests/spatial_view.test.mjs`; and `tools/check_site.mjs`.

**What it holds, each with where it is said.**

| What | Where it is said |
| --- | --- |
| The Engine map, the Laws library and the cards at main `6c43294dd`, where they stood at `7813b80b9`: the refresh the fourth head said would follow. 354 of 354 engine files are placed, with no warning. The manifest has 119 pieces where it had 118 (75 laws, 6 kinds and 38 operators; and 14 models): the one new piece is `cells.operator.cell_growth@1` (D503), with its part, its file and its words, and the composite model lists it. FR-90 composes two operators the map had placed and adds no piece and no file; both entries now say so (D505). Each part's words follow D500 to D505, each from its decision. The page is 6,620,228 bytes (6,598,283 before), under its bound of 6,860,000. | `data/engine/README.md`, `data/engine/declarations.json`, `data/architecture/`, `data/laws/pieces.json`, `data/replays/` |
| A comparison's words on the card. A comparison of models says how many the package states: of three, "three models" (two are shown at a time, by the card's two choices of runs), where it said "two models" whatever the number. And opened by an address that names another comparison than the package's first, the card no longer says that it opened on the first, with that one's runs. | `src/lenses/spatial_compare.js` (`kindWords`), `src/lenses/spatial.js` (`openingWords`); rows in `tests/spatial_view.test.mjs` |
| The site check's package row, as wide as it was before the fourth head, with what the fourth head left open settled as far as the evidence goes (below). | `tools/check_site.mjs` |

**The site check's package row.** The fourth head said that this row was narrower than it had been and still failed
in three loaded runs of seven, and that which page sends the late file was not settled. Three commits since:

- *It is as wide as it was.* The setting-apart of the fourth head is taken out. Before each package's visit the check
  waits, on its own record, until every request its interception holds has been answered or has failed, then clears
  the server's list, then opens the page (`a4bf9cf5f`). The row again counts every file of another package answered
  while the page under test is open.
- *Who asks is on the record.* For every request held the check keeps the Referer, the frame, the resource type and
  the network's id (`6862e8133`). With that in place the late file came once in five whole runs: an XHR held 437 ms
  after the next page's navigation began, its Referer the address of the release's page, left just before, where
  the other package had been opened. The frame is the tab's and tells nothing; the Referer is written by the browser
  from the document that asked.
- *One rule on that evidence.* A file of another package is set apart only where every hold of it carries as its
  Referer exactly the address of a document the check itself opened earlier in the run, and that address is not one
  the page under test has had; it is then said in a note of the row, with its Referer and when it was held. A
  Referer that is the page's own, none at all, or one the check does not know, counts (`ca8defe45`). Two faults are
  planted and caught by the same watch: the page under test fetching another package's file, and the same with no
  Referer.
- *What is not shown yet.* In the four whole runs after the rule (240 of 240 each, at loads of 2 to 8) the late file
  did not come, so the rule has not yet set a real one apart; when it does, the row's note will say so. And the wait
  is not mended: it has a bound of two minutes, which three runs of twelve reached before the last commit (pictures
  of a landing left, held with no network id and ended by no event), none of the four after it, and the staging of
  this head once. There the three pictures were each let on and named by the network's own id, and still no event
  ended them: the check lost two minutes and no row failed. Nothing in the viewer's code names a Referer for a
  fetch, which a script could; the rule rests on that too.

**How the lane held it.**

| Check | Result |
| --- | --- |
| The whole browser check with `--release` on the graphics card, at `588efffbe` (this head but for this note) | All 129 scenarios, 3,545 of 3,545 rows, 29.6 minutes, on a quiet machine (a load of about 2). |
| `npm run test:release` at `588efffbe` | 1,191 tests: 1,185 passed, none failed, 6 skipped (the five that need the map's build, as on any lane head, and one that reads a folder given by hand). All twelve rebuilds ran. |
| The site's own check on a staged copy of the view's tree at `588efffbe`, with the check as it now stands | 240 of 240 on its first run (the new plant among them). No file was set apart. The wait reached its bound once, before one page's visit (said above). |
| The privacy scan against main | 0 for all four counts. |

**What is not level, said plainly.**

- **The unsteady scenario of the fourth head is still not explained.** `layers-switch` has not failed that way again:
  47 runs since the two that did, this whole run among them, of which one failed otherwise (the page not drawn, as
  the fourth head said). Its row says what the page held behind the layer where it fails.
- **One new engine file is placed but not grouped.** `src/cells/numerics/buffered_volume_gauge.py` stands in the
  map's catch-all part of the numerics, not beside osmotic water and cell growth, which use it. A part of its own,
  or a place in one of theirs, is the map's next round.
- **What the fourth head said of the engine's run as it opens stands**: its exchange's marks, its opened charts and a
  part's panel cover much of a run 0.002 s long. Nothing was built for it in this head.
- **Seen and not mended, in the view's own handling of an opening:** a package's camera preset keeps its own distance
  whatever the page's cards cover, so charts a package opens can stand over a part of the picture the preset frames;
  and where an address names a comparison, a hint's preset frames the first of the two runs alone. Each is a
  question of what a preset and a hint mean beside the page's cards (`PRESENTATION.md`), so nothing was changed; the
  lane will bring a proposal.

### The sixth head: a review's three findings in Eaten, as recorded, and an address that says the view, for the gate, 15 December 2026

One push on main's `3dec903ee` (D509). Main has held the fifth head since `22af73fce` (D508), where the review read
it and this head's work began. The lead is asked for a gate and a merge, and for no decision. Nothing outside
`visualizer/` changes, and no file the gate watches: nothing under `visualizer/src/spatial/`, no schema, no
packager, not the parity test, not `visualizer/package.json`.

**A review's three findings, each held on reading and mended** (the review of main at `22af73fce`, findings 16, 17
and 18; one commit, `7299a0ab3`; section 20.11 of `VIEWER_AND_PACKAGER.md` says each with its numbers). None touches a
package's bytes or the reader: the reader's sums were right and the view asked for them, or placed them, wrongly.

| Finding | What was wrong | The mend | The row that fails without it |
| --- | --- | --- | --- |
| 16. A body chosen with the run paused left the last body's Eaten picture standing. | Eaten took the body chosen only where the playhead was placed; at rest nothing places it after a choice, so its sums, the blue overlay's scale and the legend's words stood on the body chosen before until the camera or the clock moved. | The selection's own handler tells the field (`FieldChoice.chosenChanged`; one line in `spatial.js`, `setSelection`), which brings Eaten to the time last placed (`FieldGuest.takeEaten`, the one way a frame takes it too). The chosen body's scale, once read, is drawn with no other frame placed. | Node, in the exchange's test: a body chosen, another, and none, through the selection's handler with the run paused, nothing shown or sought again. Browser, the grids part: the same through the page's own choice. Planted in both: the choice not told to the field. |
| 17. Of a quantity with members, the member chosen was ignored. | The view asked the reader with no member (the reader's default is the first), in the sums, the chosen body's sums and the scales, and neither of its two keys held the member. Member m1 was drawn with m0's 16 amol, its most 1.25. | The member drawn is in every question to the reader, in both keys and both scales; the legend's lines and the colour bar's title name it. Member m1 is drawn with its own 32 amol, its most 2.5. The address carried the member already, so a link opens the same one. | Node: a package opened with m1 named in the address; every node m1's sum, the scale's end 2.5, the legend, the bar and the address m1's; m0's sums another's. Planted: the member left out of the questions. |
| 18. A grid of nodes was drawn half a spacing off. | Eaten's sampler took half a step off on every axis whatever the grid's `values_at`, so that a node's sum was drawn between nodes and blended with its neighbours': m0's node 28 at [20, -10, 0] nm, 1.25 amol, came to 0.25. | One rule for where a grid's values stand (`valueOffset`, by `values_at`: a cell's middle, or a node itself), used by the sampler's offset (a uniform, `uSpEatHalf`), by an exchange's marks and by the sampler's rule written for the processor (`eatenAt`). | Node: node 28 read through the volume's own uniforms gives the reader's sum; the middle of a cell on a grid of cells gives that cell's; the shader's text holds the same offset. Planted: the half step put on the grid of nodes. |

What was looked at beside each, by reading: every way a part is chosen (a press, the card, the keys, the choice
cleared) reaches the one handler; the exchange's marks have a "whose" of their own and do not follow the choice; the
water, the slice, the level surface, a press and the exchange's marks already placed values by `values_at`. Only
Eaten's sampler was off. **One limit, said plainly:** for finding 18 no pixel was read back from the graphics card on
a grid of nodes. The row holds the sampler's rule on the processor, the uniform the volume sets and the shader's
text, not the card's own number. The rows' package for 17 and 18 (`field-exchange-drawn`) is the fixture
`field-exchange` with one sphere drawn for context, made by a helper of the tests
(`tools/lib/spatial_test_packages.py`), since the fixture records no shape and the view draws no field where none
is.

**Found by the lane beside finding 16, and mended** (`e69353de7`). With finding 16 mended a body chosen at rest was
taken up at once, and the cloud then went away at every choice, and again where the choice was cleared, for as long
as the first read of Eaten's scales takes. Every scale was kept under a key that held the body chosen, so each choice
read the group's scale, every body's and the chosen body's anew (a question to the reader for each saved time and
each body), and no cloud was drawn while any was being read. The same wait had stood before at the first frame
placed after a choice. Now the group's scale and the bodies' middle are kept by the stretch and the member and read
once; a body's own scale is read the first time it is chosen and kept; and a choice never takes the cloud away:
every body's cloud stays on the scales held, and the chosen body's blue is drawn on one body's scale, said in the
legend, until its own is read. On the full tank (481 saved times, 28 bodies), opened paused: the first read is
13,951 questions to the reader, 3.9 s; a body chosen the first time now asks 483, 0.1 s; the same body again 2;
none 1. The rows count the reader's questions and hold no time; planted: the scales dropped at a choice.

**An address that says the view** (sections 18.26 and 18.27; `fa6b1a6ba`, `f2d4bc857`, `d3b6f3a36`, `07804cd59`,
`2e2ded6d5`). A link copied from the experiments page did not open what its sender saw. An audit of the card's
choices against the address found, not carried: the charts' bench closed over charts a hint opens, the part kept in
the middle, runs and repeats chosen by hand, the camera, the time where no part is chosen, and a colour chosen (it
reached the address only with the next choice). Now:

- *Words of the address, each read and written:* `charts=none` (the whole value; written only where a bench that a
  hint opens was closed), `centre=<entity id>` and `centre=origin` (the second only where a hint would keep a part in
  the middle), `runs=<id>[,<id>]` (only where the runs shown are not what the rest of the address opens on), and for
  the camera `target=x,y,z` and `up=x,y,z` beside the three it had. Each keeps its item of a hint from being applied,
  as the address's other words do; an id no run shown declares is said under the choices and not applied. A colour
  chosen on the card is written at once.
- *"Copy link", in the card's head.* It writes a link with `opening=viewer` and every choice stated outright, the
  time and the camera among them, so that nothing a hint set and the visitor let go of comes back. Opened cold it
  gives the same runs, comparison and space, time, body model, field, colour, exchange, trails, path, part kept in the
  middle, part chosen, charts and camera (where it stands, what it looks at, its up, each to the number): held by
  rows on three packages, with the camera's words left out as the planted fault.
- *Nothing of a hint's meaning changes.* How a hint's camera preset is applied, the distance a preset stands at
  whatever the cards cover, and that a comparison is drawn in one space only with the runs' own shapes are as they
  were; what the fifth head said of them stands.

**The site check's first look, mended a second time** (`d0969faf2`, `tools/check_site.mjs`). The fifth head's rule
for the cover's first look (the first frame after the cover's element stands) failed on one staged build of this
head: 236 of 240, the four rows of the first look, the cover seen with its ring and no status. The cover's lines were
those of the build before, byte for byte at the same place; a page's text arrives in pieces, and on that build the
first piece ended after the cover's element and before its status's words, on every load. The look now waits until
the cover is whole and records when its element stood and when it was whole (0 to 19 ms apart there); a first paint
ends the look only while no cover stands. The row still holds that nothing of the page is painted before the cover's
element stands, and its planted fault is caught. On the same staged files: 240 of 240.

**How the lane held it.**

| Check | Result |
| --- | --- |
| The whole browser check with `--release` on the graphics card, on this head's tree but for two paragraphs of prose in `VIEWER_AND_PACKAGER.md` reworded after, the merge of main and this note | All 129 scenarios, 3,571 of 3,571 rows, 33.8 minutes, at a load of 10 rising to 25 (another job on the machine). |
| `npm run test:release` on that tree | 1,191 tests: 1,185 passed, none failed, 6 skipped (the five that need the map's build, as on any lane head, and one that reads a folder given by hand). All twelve rebuilds ran. |
| The site's own check on a staged copy of that tree | 240 of 240 on its first run, at a load of about 25. The cover was whole within a millisecond of its element standing on every load of this build. The late file of the fifth head's note came once, and the rule set it apart, for the first time on a real one: held 113 ms after the next page's navigation began, its Referer the release's page left just before, said in the row's note. The wait did not reach its bound. |
| The same two, before the last two mends (the tree at `e6d852005`, but for one of those paragraphs) | All 129 scenarios, 3,570 of 3,570 rows; 1,191 tests, none failed. |
| `npm run test:release` again with main `3dec903ee` merged, which changes no file under `visualizer/` | 1,191 tests: 1,185 passed, none failed, 6 skipped. |
| The privacy scan against main | 0 for all four counts. |

**What is not level, said plainly.**

- **What a copied link cannot carry**, each said on the card under the link: how the runs are lined up; a camera
  preset by its name (the link carries where the camera stands, so a preset in a moving frame no longer follows it);
  a path's view brought to the body; the charts laid wide; what the steps stop at; the card's own chart; measuring
  from a part; and the charts a closed bench keeps. The page's own address, as against the copied link, still loses
  a field, a colour, an exchange, trails or a part that a hint set and the visitor let go of.
- **On a public package the subjects' line gives room to "Copy link"**: its words are held to one row and cut, their
  whole standing in the line's title and in the card's first fold. On a phone that line is 26 px taller there.
- **Eaten's first read of its scales grows with the run**: a question to the reader for every saved time and every
  body (13,951 on the full tank, 3.9 s; more on a longer run of more bodies), read a few hundred at a time between
  frames, the cloud waiting for it once, said. One pass along the saved rows for every body at once would be far
  cheaper; it needs each row's amounts body by body, which the reader gives only inside its own pass, so it is a new
  call of the reader's and is asked below, not built.
- **The unsteady scenario of the fourth head** (`layers-switch`) has not failed that way again: 49 runs
  since the two that did, this head's two whole runs among them, of which one failed otherwise, as the fourth head
  said. Its cause is still not found.
- **The Engine map stands at `6c43294dd`, and main has moved on.** Since then (D506 to D509) 15 engine files changed,
  one of them new: `src/cells/operators/moving_slot_division.py`, the operator `cells.operator.moving_slot_division@1`
  of D509, which the map does not place and the Laws library does not list. The map's Lean index reads 166 claims,
  fewer than main holds. The refresh follows as a head of its own.

**Asked of a later revision of the reader, built nowhere.** One call: for a track of an exchange and a stretch of
saved rows, each row's amounts body by body in one pass (or the sums over a window that slides along the rows), so
that a view can find the most any cell takes over any stretch for every body without a question for each stretch and
each body. Nothing of a package changes for it.


### The seventh head: the Engine map at `33a36e88a`, for the gate, 16 December 2026

One push on main's `8bc40cf37` (D512). The lead is asked for a gate and a merge, and for no decision. Ten data files
of the map, the Laws library and the cards change, and this note: nothing outside `visualizer/`, and no file the gate
watches.

**What it holds.**

- **The Engine map, the Laws library and the cards at main `33a36e88a`**, where they stood at `6c43294dd`. 355 of 355
  engine files are placed, with no warning. The manifest has 120 pieces where it had 119 (75 laws, 6 kinds and 39
  operators; and 14 models): the new piece is `cells.operator.moving_slot_division@1` (D509), in a part of its own
  with its file and its words (from D509, its library page and the design note), and the composite model lists it.
  The parts' words follow D509 and D510, each from its decision. The Lean index reads 171 claims, where it read 166.
  The page is 6,663,703 bytes (6,642,664 before), under its bound of 6,860,000.
- **The fifth head's open item is closed.** `src/cells/numerics/buffered_volume_gauge.py` has a part of its own in the
  numerics, of a kind the map already has, and osmotic water and cell growth are both drawn as using it. It is not
  inside either operator's part because a file belongs to one part, and the other operator's use of it would then
  be drawn as a use of that operator.

**How the lane held it.**

| Check | Result |
| --- | --- |
| The whole browser check with `--release` on the graphics card, at `eb8553bcb` (this head but for this note) | All 129 scenarios, 3,571 of 3,571 rows, 33.4 minutes. |
| `npm run test:release` at `eb8553bcb` | 1,191 tests: 1,185 passed, none failed, 6 skipped (the five that need the map's build, as on any lane head, and one that reads a folder given by hand). |
| The site's own check on a staged copy of the view's tree at `eb8553bcb` | 240 of 240 on its first run, at a load of about 26. No file was set apart, and the wait did not reach its bound. |
| The privacy scan against main | 0 for all four counts. |

**What is not level, and what follows.**

- **Main has moved since the map was written.** One engine file the map places changed (`species_reactions.py`,
  D512), and FR-65/FR-73 Phase B2 is still to land. The next refresh takes both.
- **The unsteady scenario of the fourth head** (`layers-switch`) passed again in this whole run: 50 runs since the two
  that failed, one of which failed otherwise. Its cause is still not found.
- **The proposal the fifth head promised is not needed.** A package's camera preset keeps its own distance whatever
  the page's cards cover, so a bench a hint opens can stand over part of what the preset frames. `PRESENTATION.md`
  says where a preset's camera stands, what it looks at and its up, and nothing of how large the page draws the
  picture. So the lane is building it on the view's side alone: the camera exactly where the preset says, the
  picture drawn smaller into the room the cards leave. It comes as a head of its own, with no change to the
  contract's documents.

### The eighth head: the Engine map at `80b91d5ee`, and the site check's first look, for the gate, 16 December 2026

One push on main's `f9eb97add` (D515); main holds the seventh head since `088e53f8e` (D514). The lead is asked for
a gate and a merge, and for no decision. Eleven files change, and this note: ten data files of the map, the Laws library and the cards, and
`tools/check_site.mjs`. Nothing outside `visualizer/`, and no file the gate watches.

**What it holds.**

- **The one refresh the lead asked for, at the revision where both engine heads have landed.** The seventh head's map
  was written at `33a36e88a`; this one is written at `80b91d5ee`, and no engine file has changed on main since.
  Between the two, main changed three engine files and added none (`species_reactions.py`, D512;
  `moving_slot_division.py` and `live_session.py`, D513). The manifest is as it was: 120 pieces (75 laws, 6 kinds
  and 39 operators; and 14 models), 355 of 355 engine files placed, no part added, no warning. Two uses are new: the
  live motor control uses the division operator and the relations' writer. The words follow D512 and D513, each
  from its decision: the division's part no longer says that its use in the live motor control is still to land,
  and the reactions' part says the review's last findings, mended. The Lean index reads 171 claims. The page is
  6,666,050 bytes, under its bound of 6,860,000.
- **Two commits that cancel: the map's date.** `1eee3617f` moved the overlay's top `as_of` (the page's "As of" beside
  the map's revision, which has stood at 22 November 2026 through every refresh of December) to the day of this
  refresh, and `3516c3967` took it back whole. The view's README says that the statuses are as of that date, and
  two reviews of the same day (below) found the curated statuses behind the record: a refresh of the map's files
  and pieces must not move it. This head's tree is, file for file, the tree before the first of the two.
- **The site check's first look of the cover, mended a third time, and this time by what it holds** (`ef811b2bf`). The
  sixth head made the look wait for the cover whole. On a staged build of this head it failed another way: the
  page's first piece ended in the text that stands before the cover, and the browser painted the page's own
  background, the text hidden, a few milliseconds before the cover's element stood. Nothing a visitor should not see
  was there. Three mends in three days went by which piece the cover came in, which is not the page's to say. The
  row now holds what a visitor must never see: the first look is the cover's, on the first frame it stands whole;
  where the page painted before that, no word of the text was seen, the page had not drawn, and the background was
  the page's own for the theme. A cover not whole by 0.9 s of the page's clock fails it, and the planted fault (the
  cover taken away as it stands) is caught so. **What the row gave up:** a first paint of the page's bare background
  before the cover stands now passes, where since the fifth head it failed; the look at about one second is as it
  was.

**How the lane held it.**

| Check | Result |
| --- | --- |
| The whole browser check with `--release` on the graphics card, at `1eee3617f`: this head's tree but for the map's date in five data files, which this head does not carry | All 129 scenarios, 3,571 of 3,571 rows, 38.4 minutes, at a load of about 17. |
| `npm run test:release` at `1eee3617f` | 1,191 tests: 1,185 passed, none failed, 6 skipped (the five that need the map's build, as on any lane head, and one that reads a folder given by hand). |
| At `3516c3967` (this head but for this note): `npm run test:release`, and the routine browser set, which is what the selection names for those five files | 1,191 tests: 1,185 passed, none failed, 6 skipped. All 116 scenarios of the routine set, 3,052 of 3,052 rows, 39.5 minutes (the graphics card shared with the lane's builders). |
| The site's own check, as mended in this head, on a staged copy of the view's tree at `3516c3967` | 240 of 240 on its first run. No file was set apart, and the wait did not reach its bound. The page reads "As of 22 Nov 2026 · main 80b91d5ee". |
| Before the site check's mend and the merge of main, at `209c0b946` | 128 of 129 scenarios and 3,570 of 3,571 rows (the one row is said below; its scenario run again by itself three times, 102 of 102 each time); 1,191 tests, none failed; the site's check as it stood failed two rows of the first look, and as mended passed 240 of 240 on the same staged files. |
| Main's `f9eb97add` (D515) merged after all of the above: eight files, none under `src/` or `visualizer/` (the nightly's cap, and one test file split in two, which the manifest does not name) | The lane's selection finds no test and no scenario of the view that reads them: nothing was run again. No engine file has changed since `80b91d5ee`. |
| The privacy scan against main | 0 for all four counts. |

**What is not level, said plainly.**

- **The curated layer's statuses are behind the record, and the page still says "As of 22 Nov 2026" beside this
  revision.** The refresh in this head brings the map's files, its pieces and the parts' words for D512 and D513
  level. It is not a review of the statuses. Two read-only reviews by the lane on 16 December 2026 read every
  statement the pages show of what the engine does and does not do: 36 of 162 are stale, and no feature of the
  Scope tab has had its status changed since 15 November (five that say "established" describe code that left with
  D390; growth, the division set off by size and the rotor's laws are unsaid there). The lead answered the lane's
  nine questions on the levels the same day. The mends are being written on those answers and come as a head of
  their own, which is the one that moves the date.
- **A planted fault of the grids part was not caught once, and why is not known.** In the whole run at `209c0b946`
  the row "the newest row the check holds at or before the playhead left out while the run plays" read that its
  fault was not found. Seven whole runs before caught it, three runs of the scenario by itself after, and the whole
  run at `1eee3617f`: one miss in twelve. This head changes no code of the view. The fault can show only while the
  run's check is behind the playhead, so the plant may lean on how the check and the play fall together; it is not
  the machine's quiet alone, since an earlier whole run at a lower load caught it. Not mended in this head.
- **The unsteady scenario of the fourth head** (`layers-switch`) passed again; its cause is still not found.

**What follows, each as a head of its own.** A review's finding 9 in Eaten, as recorded (the reader's answer not
looked at where a run is past the read budget: a false scale kept, and a refused stretch asked for again at every
draw): mended on the view's side alone, no watched file, and next after this head. The statuses and statements
brought level, on the lead's answers (it moves the map's date). A preset's picture drawn into the room the page's
cards leave (the seventh head's note): built and checked, waiting for the owner's look. Two features Scope lacks,
cell growth and rotors turned by ions, in the record's own scope words. The larger parts of the Machines bench.

### The ninth head: a review's finding 9 in Eaten, as recorded, for the gate, 16 December 2026

One push that stands on the eighth head (`8d2e1db92`), which is not merged as this is written: the two may be gated
as one, or the eighth first. The lead is asked for a gate and a merge, and for no decision. Four files change, and
this note: `src/lenses/spatial_eaten.js`, `src/lenses/spatial_field.js`, `tests/spatial_view.test.mjs` and
`docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md`. Nothing outside `visualizer/`, and no file the gate watches:
nothing under `visualizer/src/spatial/`, and the reader is as it was.

**The finding, held on reading and mended** (the review of main at `088e53f8e`, its finding 9; section 20.11, item 8;
`6daa1c27d`, `19d2550c6`). The reader answers a read with what it did: read, or past its budget with the bytes and
the budget, or why not. The view did not look at the answer.

| What was wrong | The mend | The row that fails without it |
| --- | --- | --- |
| Where the whole run needed more than the read budget, the scale's read summed nothing and kept a most of 1 as the run's; a later sum of 10 was then drawn against 1, with no word of it. | A scale is kept as the run's only where it was read whole. Otherwise it is kept as unread, with the reader's numbers, once, and not asked for again; the cloud is drawn against the most met in the pictures drawn so far, which rises and does not fall; the legend says so, and the key's own end reads "… so far". | The whole run asked for once and refused; nothing kept as the run's scale; the end the most met, risen with a larger picture and not fallen with a smaller; the words. Planted: a most of 1 kept as the run's, as it was. |
| Where the stretch at the playhead was past the budget, each refusal drew the page again, which asked again, on and on with the run paused. | A refusal stands until the stretch changes: said in the legend with the reader's numbers, and nothing redraws for it while the page rests. Only a refusal is final: rows read, drawn and later let go are read again, as before. | The stretch asked for once over twelve draws at rest, and the page not told to draw again. Planted: an unchanged stretch asked for again at each draw, as it was (the page then told to draw again each time). |

The rows are in the exchange's test, on a lens of its own (about 0.3 s), with the view's budget set between what one
of the package's two segments needs and what the whole run needs, so that the refusals are the reader's own.

**Found by the lane beside it, and mended in the same commits.**

- *Rows whose segment's times had been let go were waited for and never asked for.* They are asked for now.
- *On a run past the budget as a whole, what the reader kept for Eaten grew with every stretch the playhead came
  to*, since each read checks its own stretch against the budget and nothing was let go. The rows kept for the
  stretch before are now let go before the next are read. Held by a row; planted: never let go.
- *An unread scale was never said.* The view had a mark for it that no word read.

**Watched in a browser** on the public full tank, the budget forced to one byte from a probe: at rest early on, the
end was the picture's own most; over the run's 20 s it rose three times, never fell, nothing was drawn past it, and
it ended at the scale the run gives when read whole.

**How the lane held it.**

| Check | Result |
| --- | --- |
| The whole browser check with `--release` on the graphics card, at `19d2550c6` (this head but for this note) | All 129 scenarios, 3,571 of 3,571 rows, 59.2 minutes, at a load of about 32 (the card and the machine shared with the lane's builders and other work). The grids scenario, which holds Eaten's browser rows, 102 of 102. |
| `npm run test:release` at `19d2550c6` | 1,191 tests: 1,185 passed, none failed, 6 skipped (the five that need the map's build, as on any lane head, and one that reads a folder given by hand). |
| The site's own check on a staged copy of the view's tree at `19d2550c6` | 240 of 240 on its first run. One late file was set apart by the rule of the fifth head (held 841 ms after the next page's navigation began, its Referer the release's page left just before), said in the row's note. The wait did not reach its bound. |
| The privacy scan against main | 0 for all four counts. |

**What is not level, said plainly.**

- **The run's own scale for a run past the budget is not built.** Such a run is drawn against the most met so far,
  said. Its scale needs the rows a window at a time, each let go once summed.
- **The whole run so far is not drawn past the budget**: said in the legend, with the reader's numbers. The recent
  stretch is.
- **Read, not measured: the store has one budget for every reader.** A read sets it to the larger of what stands and
  what is asked, and lets go of what the asking reader does not keep. A field's rows and an exchange's rows that
  together pass it can each let go of the other's. No run in hand does this; the view now says so and stops asking
  where a stretch is read three times running with no picture to show for it. It is a matter for the reader's next
  revision, with the one pass along the saved rows that the sixth head asked for.
- **The budget for one stretch is the view's own**, 256 MiB as the exchange's marks have it. The owner has said it may
  be raised if a run needs it; none in hand does.

### The tenth head: a preset's picture drawn into the room the page's cards leave, for the gate, 16 December 2026

One push that stands on the ninth head (`ca6065c8c`). The lead is asked for a gate and a merge, and for no decision:
the owner saw it on a staged copy and approved it on 16 December 2026. Eighteen files change, and this note, all the
view's own. Nothing outside `visualizer/`, and no file the gate watches. `PRESENTATION.md` is not changed, and
nothing of what a preset or a hint means is.

**What it does** (section 18.28 of `VIEWER_AND_PACKAGER.md`; the proposal the fifth head promised and the seventh said
was not needed as one). A package's camera preset places the camera exactly, and the stage only moved the picture's
middle into the room the card, the legend and the charts leave. So a preset that frames a whole scene across the
window opened with its ends under the cards: with the charts' bench open, the full tank's front preset showed 43% of
the tank at 1440 by 813. Now, where a preset places the camera, the camera stands exactly where the preset says
(within 1e-14 of its place), and the page draws what the preset frames across the whole window smaller, into the
room the cards leave, by the projection alone.

| What | Where |
| --- | --- |
| The projection drawn into the room, and how large the picture is drawn | `src/core/stage.js` (`setDrawInto`, `applyInsets`) |
| Everything that measures by the picture reads the projection's focal length: the scale bar, a mark's size, a body's level of detail, a press, the pan | `src/core/focal.js`, and its readers in `src/ui/viewer.js`, `src/core/controls.js` and the replay view |
| When it is so drawn: from a preset's placing until the view is fitted again or left; never by the camera's bare words in an address, so that links given out before open as they did | `src/lenses/spatial_presets.js`, `spatial.js` |
| The copied link's word `picture=room` | `src/lenses/spatial_link.js` |
| The rows (the hints part, those that begin "drawn:"), each with a planted fault, and their package: the full tank opened from the front with two charts, invented numbers, made from the demonstration's own maker | `tools/lib/spatial_drawn_rows.mjs`, `tools/lib/spatial_tank_front.mjs` |

**What is off, and why.** On a phone's window (no card stands beside the picture there, and a part's sheet comes and
goes with every press). In the opening view with no preset, and in every other view, which draw the stage's own
picture (held by rows). And never below a fifth of the window's size: a room narrower than that draws the picture at
a fifth, its ends under the cards, said.

**Rows that moved, with every bound as it was.** With a preset's picture drawn into the room the hinted fixtures'
bodies stand smaller on the screen. Four rows that worked out pixels from the field of view now read the
projection. Five rows that read those bodies at a size are run in a larger window, where the room draws the picture
at least as large as the whole window of 1440 by 900 did: the bodies part's rows 9, 9b and 12 at 2560 by 1440, and
its row 0 and the grids part's row 7 at 3200 by 1440. The lane's lead accepted this; no bound was loosened.

**Found by this head's own whole check, and mended** (`50c117fd5`). The rows that go from a package to the landing and
on to another pressed the landing's button for a local package at once; the landing lists the server's packages a
moment after it opens, and under a heavy load there was nothing yet to press: the check stopped there and the 21
rows after it were lost. Each such press now waits for its control. A fault of the rows, not of the view.

**How the lane held it.**

| Check | Result |
| --- | --- |
| The whole browser check with `--release` on the graphics card, at `fed05374e` (this head but for the rows' mend and this note) | 128 of 129 scenarios, 3,578 of 3,579 rows, 54.3 minutes: the hints scenario stopped at the press said above (78 of its rows read, 21 lost). |
| The hints scenario by itself at `50c117fd5`, with the mend | Three runs, each 101 of 101 rows, at a load of about 14. |
| `npm run test:release` at `fed05374e` | 1,191 tests: 1,185 passed, none failed, 6 skipped (the five that need the map's build, as on any lane head, and one that reads a folder given by hand). |
| The site's own check on a staged copy of the view's tree at `fed05374e` | 240 of 240 on its first run. No file was set apart, and the wait did not reach its bound. |
| The same work on the seventh head, before the eighth and ninth (at `9cd3f469c`) | All 129 scenarios, 3,601 of 3,601 rows; the Node suite, none failed; the site's check 240 of 240. |
| The privacy scan against main | 0 for all four counts. |

**What is not level, said plainly.**

- **The whole check at this head's own tree has one scenario read apart from the rest**: the hints scenario at the
  mended rows, by itself; the other 128 at the tree before the mend, which changes one file of the check's rows.
- **Where an address names a comparison, a hint's preset still frames the first of the two runs** (the fifth head's
  note): the whole picture, both runs, is drawn into the room as one, but what the preset looks at is that run's.
  A question of what a hint means, left as it is.

### The eleventh head: the statuses and statements brought level with the record, and two features Scope lacked, for the gate, 16 December 2026

Pushed with the tenth head, on which it stands: one push, a fast-forward of the ninth (`ca6065c8c`), with main's
`7b27e564f` (D519) merged. The lead is asked for a gate and a merge of both, and for no decision. Forty-nine files
change beyond the tenth head, and this note, all the view's own. Nothing outside `visualizer/`, and no file the gate
watches.

**Why.** Two read-only reviews by the lane on 16 December 2026 read every statement the pages show of what the engine
does and does not do: 36 of 162 were stale, and no feature of the Scope tab had had its status changed since 15
November. The lead answered the lane's nine questions on the levels the same day; this head is written on those
answers, each status with the record's own line as its source.

**The statuses that moved** (`data/architecture/overlay.json`; the scene made strictly at a clean checkout of
`80b91d5ee`, the record read at main `088e53f8e`).

| Where | Was | Is, in the view's legend | The record |
| --- | --- | --- | --- |
| Scope: Calcium and the ER; the map's part for calcium | established | implemented and guarded, in the composite: a port check only, not judged | D387, D389, D390; `docs/STATUS.md` |
| Scope: Mitochondria | established | implemented and guarded; the lane paused | FR-13's row; D488, D493; D268 |
| Scope: Fuel (ATP) | established | implemented and guarded, for ATP as species rows in the cycle laws and reactions; a pump's finite fuel designed and refused | `docs/FINITE_ENERGY_POOLS.md`; `kinds/transporter.py`; D488, D493, D497 |
| Scope: Regulatory circuits | established | implemented and guarded: the lowest word among the mechanisms it now points at, said so; circuits of several genes retired and not rebuilt | `docs/STATUS.md`; D390 |
| Scope: Injury and repair | established | qualified, within FR-5's registered scope only | FR-5's row (51 of 51); D195 |
| Scope: Ion channels | established | qualified, in a narrow scope; Kir2.1's response to outside potassium for development only | D377; `docs/STATUS.md`; D391 |
| Scope: Cell sheets | established | judged, with E07-v1's negative result beside the word | `docs/STATUS.md`; D388 |

The frog's early cleavage keeps "planned" and says the work is paused (D452). Everything else is words: division
kept apart from the endogenous lifecycle and mitosis (the lead's answer 5), machines, chemistry, the space between
cells, pumps, water, the two "Runs together in" groups, and the map's parts the reviews named, two of which
contradicted themselves. About no longer says that everything Cells has run is on cards. The Protein atlas's two moved
laws and its 36 kept kernels are worded by the lead's answer 9.

**The date in the top bar now moves, and what it means is written down.** The view's README says that the statuses
are as of that date. It is now 16 December 2026, and both READMEs say that it is the day the curated statuses were
last reviewed, that a refresh of the map's files and pieces does not move it, and what this review covered: every
feature of Scope, the levels' notes, the two groups, every part that said "established" and every part a review
named were read against the record; the other parts' statuses were checked against every later decision that fails,
retires, removes, stops or pauses something, and their words were not all read again. So no status is known to stand
higher than the record allows at that date; a part's status may stand lower.

**A guard, as a row with planted faults:** the strict extraction refuses a feature that states a built status when
every engine part it stands on is left out of the scene. On the overlay as it stood it fired on the fuel feature
alone.

**Two features Scope lacked** (`src/lenses/parts/growth.js`, `rotor.js`; two entries appended to the overlay), each
with a drawing, a panel, a place in every species and rows with planted faults. The owner saw both and approved.

- *Cell growth*: implemented and guarded, prescribed. The panel says what is given to the engine (the rate, and the
  size rule that sets off a split) and what the engine computes from it, that no registered protocol has judged it,
  and that a split is one event and not mitosis (D503, D509, D513; ROADMAP item 7). D503's entry names no review by
  anyone but its builder, and the words claim none.
- *Ion-driven rotors*: qualified, and never without its scope: a line beside the status reads "In scope: one
  registered protocol, for the step law: a generic rotor, on CPU" (D463, the third registration after two that
  failed). The panel's first sentence says that the law has no real motor's numbers and that Cells has no model of
  any organism's flagellar motor, nor of the ATP synthase as a machine. It is drawn as a plain sign, on the
  mitochondria's folds or in a bacterium's cell membrane, never at a flagellum's foot, whose own panel stands.

The legend for the human cell reads qualified or judged 14, implemented and guarded 5, established 0, planned 8
(it read 10, 0, 7 and 8).

**How the lane held it.**

| Check | Result |
| --- | --- |
| The whole browser check with `--release` on the graphics card, at `6b22f3c5b` (this head but for the two notes and the merge of main) | All 129 scenarios, 3,627 of 3,627 rows, 43.1 minutes. It holds the tenth head's work whole too, the hints scenario among the 129. |
| `npm run test:release` at `6b22f3c5b` | 1,196 tests: 1,190 passed, none failed, 6 skipped (the five that need the map's build, as on any lane head, and one that reads a folder given by hand). |
| The site's own check on a staged copy of the view's tree at `6b22f3c5b` | 240 of 240 on its first run. No file was set apart, and the wait did not reach its bound. |
| Main's `7b27e564f` (D519) merged after all of the above | It changes nothing under `visualizer/` beyond the eighth and ninth heads, which it holds; the lane's selection finds no test and no scenario that reads what it changed. The five Node files that read the engine's tree and its record were run again at the merged head: 96 tests, none failed. |
| The privacy scan against main | 0 for all four counts. |

**What is not level, said plainly.**

- **For the three features this head calls qualified or judged (injury and repair, ion channels, cell sheets), the
  scope and E07-v1's negative result stand in the panel's first sentences, not in a line beside the status** as the
  rotors' scope does. A level read off the chip alone is barer than it should be; the three lines come in the lane's
  next head, before any public release of this one.
- **The legend's words are still the view's own**, not the six of the engine's standing record, on main since D519.
  "Implemented and guarded" here covers what that record calls "development" or "landed", and the view's
  "established" is not the record's. Read against the record's seeded entries, the view nowhere says more than the
  record does; in one place it says less (the record calls cell growth landed; the view claims no review of it). On
  the Laws card the lane's next head shows the record's own words with its own meanings; Scope and the map follow
  when they read the same resolver.
- **The Engine map is at `80b91d5ee`.** Seven engine files have changed on main since (the review's fixes and the
  standing record). The one refresh the lead asked to wait for comes with the standing file and the resolver, so
  that no level is shown without its scope.
- **Rows of the reviews left as they are**, because the record gives no line either way: whether the passive law of
  the membrane's voltage is qualified; three of the map's parts; the queue of FR-7's third item; two sentences of the
  test sheet; and the units the calcium store now serves. The Machines bench's panels are mended on a head of their
  own.
- **The cards do not cover every judgement of the record.** The lane listed twenty that have none; the owner's word
  is not to build them for now. About says so.

### The twelfth head: the Machines bench's larger parts, and its panels' engine laws, for the gate, 16 December 2026

Pushed with the thirteenth head, which stands on it; it stands on the eleventh (`310041b19`). The lead is asked for a
gate and a merge, and for no decision. Thirty-one files change, and this note, all the view's own: the Machines
bench's data, its two tools, its code and its tests. Nothing outside `visualizer/`, and no file the gate watches. The
owner saw the parts and approved them.

**The larger parts, drawn to scale** (`data/catalogue/`, `tools/measure_particle.py`, `tools/shape_particle.py`,
`src/lenses/machines*.js`; `schema/MACHINE_CATALOGUE.md`, `schema/MACHINE_SHAPES.md`, `docs/PLANARIAN_ATLAS.md`). Each
size is the viewer's own measure of a named structure entry; a size from another organism says so and is called an
approximation for the species.

| Part | Its form, a general one of the bench | What it is drawn from | What its card says |
| --- | --- | --- | --- |
| The nuclear pore | A ring with an opening | The human pore in cells (7R5J), one of three integrative models (7R5K, 7R5J, 5A9Q) | The range of the three (121.5 to 159.7 nm across), as an indication from models and not one number |
| The axonemal dynein | A measured machine laid along the tray by a part of it (a new option of both tools) | One outer arm with its docking complex on a strip of its doublet's wall (7KZM, Chlamydomonas reinhardtii) | A piece of a cilium's axoneme, not the whole; how many heavy chains the human's entry holds beside the alga's three; no source gives a planarian's |
| A microtubule and an actin filament | A repeat along an axis: one unit and the screw from it to the next, fitted from the entry | 7SJ7 (156 tubulin dimers drawn, 97.9 nm) and 8V2O (36 subunits, 99.2 nm), both human | A stretch of so many repeats of a filament that runs far longer |

The filaments stand on five benches by one rule: the species' own Protein atlas files proteins under the subunits'
families. On the planarian's bench they count among the candidates by family, as its other machines do. Left as
cards, each saying why: the axoneme's cross-section and the centriole (no deposited model holds either whole; the
atlas names the five entries that hold a part), the rhabdite (one paper gives a length for another planarian, as an
indication, and no width) and the shelf's endoplasmic reticulum, Golgi apparatus and mitochondrion (no size found).

**The panels' words on what the engine has** (rows C1 to C4 of the lane's review of 16 December). Six cards said that
the engine has no model of the machine, or that it is not on the plan, where the engine holds a law of the machine's
cycle or of its class. Each now names the law by its ID, with the line of the engine's own record that names the
machine or its class, read at main `088e53f8e`; the rows that read those lines skip, said, where a checkout has no
history. Nothing is inferred from a law's name: of the two NADH laws on main, complex I's card names the
mitochondria work's pumping law and not FR-82's enzyme of another type, by each law's own page. A law from a model of
mitochondria says that it claims nothing of any organism's own. FR-13's own machine stays "no machine model of its
own yet". The vacuolar ATPase and the chloroplast's synthase are left as they were.

**Corrected on 17 December 2026: this head is not to land without the thirteenth.** This note said here that "the
grades are the record's". They were not the standing record's. At this head (`82dadfcbe`) each of the six lines on
laws carries a status the lane wrote by hand ("Landed, development, not judged"; "Landed, independently reviewed";
"Landed; one passed for a generic rotor"), and the motor's line names the registered comparison that passed with
nothing of the two that failed before it. The engine's standing record states a level for two of those nine laws
and for no other. The thirteenth head takes every hand-written status away and reads each law's standing from the
record (its note says how). The lead is asked to gate the tip, and not this head by itself.

**Two limits that moved, each at the owner's word of 16 December 2026.** The bench's ceiling is 40 draws, as before,
and 120,000 triangles where it was 40,000: visitors are expected to have a graphics card. The heaviest bench, the
fruit fly's, stands at about 98,000 with its heaviest shape chosen, and every measured frame draws in under a
millisecond on the L4. And the catalogue's folder, 19.3 MB, may grow past the 20 MB that an earlier note of this
file gave as its limit; what is held now is the visitor's cost: nothing of a part is fetched before it is shown.

**How the lane held it.**

| Check | Result |
| --- | --- |
| The whole browser check with `--release` on the graphics card, at `bf29ad894` (this head but for this note) | All 129 scenarios, 3,631 of 3,631 rows, 41.1 minutes. |
| `npm run test:release` at `bf29ad894` | 1,200 tests: 1,194 passed, none failed, 6 skipped (the five that need the map's build, and one that reads a folder given by hand). |
| The site's own check on a staged copy of the view's tree at `bf29ad894` | 240 of 240. No file was set apart, and the wait did not reach its bound. |
| The privacy scan against main | 0 for all four counts. |

**What is not level, said plainly.**

- **A number the lane gave out and took back.** The microtubule's step along its protofilament was first measured as
  8.30 nm: the tool read the shift of the file's origin, not of the unit's centre. It is 8.16 nm, as the other
  protofilament and the entry's own record (8.15) confirm; the tool is mended, with a planted row.
- **Two rows of the browser check were mended, not loosened.** With a wider bench one unit stands in front of
  another from the row's own view (the sodium pump behind the exchanger; a unit before the vault on a phone). Each
  unit is now pressed where it is the nearest thing in sight.
- **Two papers were not read.** The service that holds their full texts answered with an error that day, and they
  were not asked for again. Both were wanted for a planarian mitochondrion's size, which stays a card.

### The thirteenth head: the viewer's half of the one standing record, the proofs piece by piece, and the refresh at `7b27e564f`, for the gate, 16 and 17 December 2026

Pushed with the twelfth head, on which it stands, with main's `9c8d70d2a` (D520) merged. The lead is asked for a gate
and a merge of the tip as one head, and for no decision: the twelfth head is not to land without this one (its note
says why). Fifty-two files change beyond the twelfth head, this note among them, all the view's own. Nothing outside
`visualizer/`, and no file the gate watches.

**What it is.** The three lanes agreed on 16 December 2026 that the code, the proofs and the view should go hand in
hand, each fact written once by the lane that owns it and joined by the piece's ID alone; the owner approved the
first step. The engine's half landed with D519 (`docs/library/standing.json`; the manifest's `status` and
`status_source` filled; the companion `cells.standing_manifest@1`), the Lean lane's with D520. This head is the
view's half, and the one refresh the lead asked the lane to hold until then.

| What | Where |
| --- | --- |
| **The refresh at main `7b27e564f`.** Both files written in one step from a clean checkout and copied byte for byte: the manifest (120 pieces and 14 models, as before; 15 pieces now state a level) and the standing record (15 pieces and 2 models stated; ten of the 17 with several records). The scene made strictly: 355 of 355 engine files placed, no warning. The map's words for D516 to D519, each from its decision. The Lean totals read 183 claims, 177 numerical checks passed and 6 failed. The top date does not move for a refresh. | `data/engine/`, `data/architecture/`, `data/laws/pieces.json`, `data/replays/` |
| **One resolver for how a piece stands.** Every place that shows a piece's or a model's standing asks it; no sentence of standing is written by hand there. The card gives the engine's word by itself, then "How it stands, in the engine's words": the scope as the engine's sentence, unaltered; the word's meaning from the file's own vocabulary; the record as a short link at the file's revision. Several records are shown apart, in the file's order, a failed registration in the same form as a pass, and no verdict is made of them. A level is never shown without its scope and its source; a piece the record does not state reads "not stated". The library's List shows a sign, never a bare level. | `src/lenses/laws_standing.js` (`standingOf`), `laws_card.js`, `tools/extract_laws.py` |
| **The Lean project's proofs, piece by piece.** A part of its own on each card, apart from the status and never a level: each claim that names the piece in `formal.about`, with its proof, its numerical check and its biology kept apart, the revisions it was tested at, and its page. A claim proved whose check failed is shown as both (the division into slots made ahead). A piece with none reads "No direct Lean claim listed". A list of all 183 claims, searchable, with those that name no piece of the manifest. A failed comparison of several pieces is laid on none. | `tools/extract_lean_claims.py`, `data/laws/claims.json`, `src/lenses/laws_claims.js` |
| **The engine's pages.** A piece whose page exists at the manifest's revision, by the path rule of the format's page, links it and gives the page's own "In one sentence"; 25 pieces have one, no model has. | `tools/extract_laws.py`, `laws_card.js` |
| **A scope line beside the status of every Scope feature that says "qualified or judged"** (fourteen; the eleventh head owed three), and a guard: the strict extraction refuses such a feature without one. Cell sheets' line carries E07-v1's negative result. | `data/architecture/overlay.json`, `tools/extract_architecture.py` |
| **The Machines panels' lines on laws read the same resolver** (17 December). The six lines lose their hand-written statuses. Each of their nine laws has a line of its own in the resolver's words, unaltered: for the two the record states, the engine's word with its scope and its record, and how many records the file gives (three for the rotor's step law, two of them failed registrations, each apart on its card); for the seven it does not, "not stated". Each law is a door to its card. A line's own words say dated facts, each with its decision (when a law came to main; a review as D488 and D493 record it), and no word of the record's vocabulary that the record does not state for one of its laws. The flagellar motor's own file names the two rotary laws and gives neither a level: its sentence also stands alone in the Cell view, with no scope beside it. The catalogue's tool refuses both faults, with planted rows. | `src/lenses/machines_card.js`, `data/catalogue/overlay.json`, `data/machines/`, `tools/build_catalogue.py` |

**Read against the engine's standing record, entry by entry.** No part of the map states a level higher than the
record for any piece or model it states. Where the view said more, it was by a bare "qualified" on three Scope
features (ion channels, read as covering the Kir2.1 law, which the record holds at development; cell sheets; injury
and repair): mended by the scope lines, no level changed. In four parts of the map the view says less, and is left.

**What the real file showed, and what was mended before this push.** The resolver was built on fixtures in the
file's final form, and its builder said that the real file would turn nothing red. It did: four rows of the Laws
library's test (a row that expected "not stated" on every piece; the models' line; a row that took a source's anchor
for part of a file's name; a row that tripped on the word "Lean" inside the engine's own scope), and three faults of
the card (the level said twice, since the engine's scope sentences begin with it; a heading's anchor of 150
characters as the source's words; a doubled full stop). All are mended, and the fixtures now hold a scope of the
real shape. And the first staging of this export was refused: the claims' file is published beside the page, and
the staging's list of what a release may hold did not name it. It does now, with rows.

**What the lane's own last read found on 17 December, and mended before this push.**

- **The Machines panels stated levels the record does not** (the twelfth head's lines on laws, above). Mended as the
  table says. One citation in a commit's message is superseded: `f863d4a17` says the mitochondria laws came to main
  by D235 and D236, which decide that they be written; `4ed9ace1b` cites FR-13's row and its commit (`64565faa`).
- **The scene lacked the planarian's rhabdites.** The Machines round added them to the species' file (their
  measure, their place on the shelf and their source) and did not make the scene again, and the refresh's scene was
  made from a tree without them. The bench showed the rhabdite's card from its own data; the scene's copy of the
  species did not hold it. No row held the committed scene's species to a fresh make of their files. One does now
  (`tests/species_switch.test.mjs`, in the build that test already runs), and fails with the stale scene planted.
  It holds only where that build reads the engine at the revision the scene states (the lane's runs, which name a
  checkout of it); at any other revision, the gate's own checkout among them, it holds nothing and says so in a line.
  The scene is made again, strictly, from a clean checkout of `7b27e564f`. (The message of `00c6e93d7` lays the
  fault on the lane's merge; this account is the right one.)
- **A law's door was wider than the panel.** The longest law ID gave the wide panel a sideways scroll. A door's
  words now break where they must, and the Machines check holds it.
- **A change to the Laws library's list alone did not select the Machines main check**, whose panels now read each
  law's standing from it. It does now. The refresh's steps say that the bench is made after that list.
- **A row of the Machines check was written twice, and three commits were made again for it.** The row's first form
  read the panel's width by a property whose name begins with a word the privacy scan lists, and the scan counts a
  line added in any commit, taken out later or not. So the three commits after the scene's were made again on a
  fresh branch without that line; the earlier three are kept aside by the lane and are not in this history. The row
  now asks the panel to scroll sideways and holds that it does not: with the wrap rule taken away it fails (the
  panel moves 45 pixels). The whole browser check and the first two runs of the suite were on the tree before that
  row was written again; what the row's tool runs ran again at this head (the table).

**How the lane held it.**

| Check | Result |
| --- | --- |
| The whole browser check with `--release` on the graphics card, at `0e0fb4ec6` (this head but for the staging's mend, the claims' file made again, the two notes and the merge of main) | All 129 scenarios, 3,641 of 3,641 rows, 33.2 minutes. It holds the twelfth head's work whole too. |
| `npm run test:release` at `0e0fb4ec6`, the engine named at a clean checkout of `7b27e564f` | 1,211 tests: 1,210 passed, none failed, 1 skipped (it reads a folder given by hand). |
| After the staging's mend (`8ed8501d2`): the Node files the selection names, and the site's own check on a staged copy of that tree | 123 tests, none failed. 240 of 240; the claims' file is in the release and answers at its address. The wait reached its two-minute bound once (stills of a landing left), as earlier heads' notes say. |
| After the claims' file was made again and main's `9c8d70d2a` merged: what the selection names | 27 Node files, 499 tests, none failed; 13 scenarios (the Laws library's, the landing's and the fetch budgets among them), 440 of 440 rows. The merge of main changes nothing under `visualizer/`, and no engine file differs between `7b27e564f` and `9c8d70d2a`. |
| **17 December, after the last read's mends.** The whole browser check with `--release` on the graphics card, on the tree of `8b3a2ab18` but for one row of the Machines check's tool (below) | All 129 scenarios, 3,649 of 3,649 rows, 33.7 minutes. |
| `npm run test:release` on that tree, the engine named at a clean checkout of `7b27e564f` | 1,211 tests: 1,209 passed, 1 failed, 1 skipped. The failure was the lane's own: a row of the Cell view's test still pinned the end of the motor's old sentence. The row now holds the new sentence, and that it gives no law a level (`b9ff7d000`). |
| `npm run test:release` on the tree of `b9ff7d000` but for that one row of the Machines check's tool, the engine named as above | 1,211 tests: 1,210 passed, none failed, 1 skipped (it reads a folder given by hand). |
| The site's own check on a staged copy of the view's tree as at `b9ff7d000` (a check tool's row is no part of a release) | 240 of 240. No file was set apart, and the wait did not reach its bound. |
| At `b9ff7d000` (this head but for this note): every scenario the Machines check's tool runs, and the Node files the selection names for its change with the three test files the mends touched | 19 scenarios, 355 of 355 rows; eight Node files, 126 tests, none failed. |
| The privacy scan against main | 0 for all four counts. |

**What is not level, said plainly.**

- **The legend of Scope and the map is still the view's own vocabulary**, and their statements of standing are still
  written by hand, now each with a scope line and read against the record once. The next step puts them on the same
  resolver, each feature tied to the pieces it stands on by a cited row; a drawn thing never gains a level by sharing
  a name with a piece.
- **Seven of the nine laws the Machines panels name have no entry in the standing record**, and read "not stated"
  there: `cells.cycle.proton_coupled_atp_synthesis_cycle@1`,
  `cells.cycle.proton_coupled_atp_synthase_stoichiometric@1`, `cells.cycle.proton_coupled_multi_atp_synthase@1`,
  `cells.cycle.nadh_ubiquinone_proton_cycle@1`, `cells.cycle.ubiquinol_cytochrome_c_proton_cycle@1`,
  `cells.cycle.cytochrome_c_oxygen_proton_cycle@1` and `cells.cycle.quinol_oxygen_proton_cycle@1`. Each line's own
  sentence says when its law came to main and, for the three of D488 and D493, the review those decisions record;
  it gives no level. Where the record comes to state one, the panel shows it with no change on the view's side.
- **The scope is shown whole on a Machines panel**, as on a card: the record gives no shorter form, and cutting the
  step law's would drop that it validates no real motor.
- **The manifest's `doc` is empty for all 120 pieces**, though 25 pages exist; the view finds a page by the format's
  own path rule. If the manifest stated it, the view would read it there.
- **The Lean registry says the engine revision it was read at (`5597ed22f`), which is older than the declarations
  shown (`7b27e564f`).** The list of claims says both, and says of neither that a result still holds.
- **The page is 6,826,711 bytes of a bound of 6,860,000, and the published version holds 496 of at most 511 files**
  (the claims' file is the new one). The next refresh may pass the page's bound; it is then re-set, with the reason.
- **The star atlas shows no sign of standing on its stars**; the List is the index.

### The fourteenth head: the refresh at `fc66f4a23`, with seven more laws in the standing record, for the gate, 17 December 2026

One push on main's `fc66f4a23` (D524). The lead is asked for a gate and a merge, and for no decision; two things
the engine's own record says two ways are set out at the end, for the engine to rule on when it likes. Fifteen
files change beyond main, all under `visualizer/`, and no file the gate watches: the engine's three files as the
viewer reads them, the Laws library's list, the map's overlay and its scene, the three files of the cards, one test
of the Machines bench, the resolver with its test and its schema page, the refresh's paragraph and this note.

**What it holds.**

- **The engine's declarations and its standing record at main `fc66f4a23`**, byte for byte as the engine's command
  writes them from a clean checkout. The manifest is as it was: 120 pieces (75 laws, 6 kinds, 39 operators) and 14
  models; no piece was added or removed, and one declaration's line number moved (the reactions, D523). The standing
  file states 22 pieces and 2 models where it stated 15 and 2: among the pieces 7 landed, 6 qualified, 4
  established, 4 paused and 1 development, and both models qualified; 14 of the 24 have several records. 355 of 355
  engine files are placed, with no warning. The Lean project's claims were not made again: `lean/` has not moved
  since their stamp, the commit of D520.
- **Every law the Machines panels name is now stated, and the panels show it with no change to the view's code.**
  The ATP synthase's line reads "Three laws; the engine states a level for each": its older law paused, with its two
  records, and FR-82's and FR-86's landed. Complexes I, III and IV each name one law, paused, with two records.
  Cytochrome bo3's law of its class is landed. The motor's two laws are as they were. Each law's line is the
  resolver's: the engine's word, its scope whole, its record, and how many records the file gives, each apart on the
  law's card. The dated sentences beside the lines are kept, as the lead said; read against the seven scopes, none
  contradicts one, and none holds a word of the vocabulary.
- **It is the first `paused` the page shows from the real file.** On a paused law's card the Status row gives the
  word, the engine's own summary stands under it with its scope and D268, and the two records follow apart in the
  file's order, landed and then paused, each with its scope, the word's meaning from the file and its link. No
  verdict is made of them.
- **The test that held "not stated" on these laws now holds what the record states**, and still proves "not
  stated": it takes a law's entry out of the standing and its level out of the declarations together, since the
  resolver falls back to the declarations' level and says so. The planted levels moved with the record (a "landed"
  written by hand on complex I's line is no longer a fault of vocabulary, since its record now states that word, so
  the plant is "qualified"; the tool's own refusal of a `status` on a line on laws is unchanged).
- **The map's words for what landed since `7b27e564f`**, each from its decision: the declarations' part and the
  library's (D524: seven more laws stated, 22 pieces and 2 models; D522: the Machines panels read the same
  resolver), the Lean part (D520: the registry states the engine revision it was read at, from a tree with no
  changes, and its check compares laws and operators by their contents), the reactions operator (D523: the guard
  makes no infinity in a branch it discards and tells a subnormal by its bits; 1,332 compared arrays equal to the
  bit). The top `as_of` stays at 16 December: a refresh does not move it, as the refresh's steps say.
- **Two statements of the map mended against the record.** The respiration laws' part said that all ten laws "fell
  within the registered reference bands"; it now gives both records' words (below) and says that the comparisons of
  a whole organelle, MT-1b and MT-2, have been paused with the mitochondria work since 21 November 2026 (D268),
  where it said MT-1b was "still in development". Scope's mitochondria feature said its laws landed on 22 November;
  heads 1 and 2 landed on 20 November, and only references on the 22nd.
- **Four of the overlay's anchors, broken by the sync of the roadmap and the feature requests (D521), point at
  their sentences again.** No word of the map changed for it.
- **A record's link says its heading's words whole.** The standing file's source for the four older laws' landed
  record is the core laws' roadmap at "2.2 The prerequisites, and their state on main". A link's words were the
  file and the anchor's first five words, and an anchor writes "2.2" as "22": the link read "CORE_LAWS_ROADMAP.md,
  22 the prerequisites and their". The words are now the heading's without a number at their head, whole up to
  nine ("CORE_LAWS_ROADMAP.md, the prerequisites and their state on main"). A decision is said by its number, as
  before, and the address is unchanged: the anchor whole, as the engine writes it.

**How the lane held it.**

| Check | Result |
| --- | --- |
| The whole browser check with `--release` on the graphics card, at `f77d53849` (this head but for this note) | All 129 scenarios, 3,649 of 3,649 rows, 45.5 minutes (the browser shared with another check of the lane's). |
| `npm run test:release` at `f77d53849`, the engine named at a clean checkout of `fc66f4a23` | 1,211 tests: 1,210 passed, none failed, 1 skipped (it reads a folder given by hand). |
| The site's own check on a staged copy of the view's tree at `f77d53849` | 240 of 240 on its first run. One fetch was set apart as the page's before it (a read-ahead of the package opened just before), as earlier heads' notes say. |
| The privacy scan against main | 0 for all four counts. |

**What the engine's record says two ways, shown as it stands.** The view makes no verdict of either; they are for
the engine to rule on.

- **The four older laws' review.** Their `landed` record's scope says "with mitochondria-lane review", and the
  vocabulary's meaning of `landed`, which the card shows beside it from the same file, says "with independent
  non-builder review". A reader of the card sees both.
- **Whether the component references were registered.** The record of progress at head 2's landing calls them
  "registered code-blind references"; the standing record calls the same checks "non-registered MT-1
  component-reference checks". The map's respiration part now gives both, each named, and that no pre-registered
  comparison of the four laws has been judged.

**What is not level, said plainly.**

- **Parts of the map and features of Scope that say less than the record.** The respiration laws' part and Scope's
  mitochondria feature keep the legend's "Implemented and guarded", where the record's summary for the four older
  laws is `paused`: the legend has no such word, and both say in their sentences that the work is paused (D268).
  Scope's machines and energy features and the map's part for the machines say of the synthases and the
  respiratory complexes that they are landed and not judged, and do not say that the mitochondria work is paused;
  the part for the mitochondria references does not say that MT-2 is paused. None says more than a record states.
- **The legend of Scope and the map is still the view's own vocabulary** in this head. The next head changes it as
  put to the lead on 17 December (the lead's answer: no objection, and the engine backs the form in which no word
  of the legend is one of the vocabulary's), and shows the engine's standing beside the four parts that are each
  exactly one stated piece.
- **The page is 6,839,499 bytes of a bound of 6,860,000.**
- **On a phone the open List stands partly under the Laws library's switcher**, which covers its search field. It
  did so at the thirteenth head too; it is on the lane's list.

### The fifteenth head: the map's legend holds no word of the engine's vocabulary, and four parts show the engine's standing beside the map's reading, for the gate, 17 December 2026

One push on the fourteenth head. The lead is asked for a gate and a merge, and for no decision: the words are those
put to the lead on 17 December, in the form the lead backed and the owner chose (no id and no label of the legend is
a word of `status_vocabulary`). Twenty-eight files change beyond the fourteenth head and this note, all under
`visualizer/`, and no file the gate watches.

**What it holds.**

- **The legend's words.** The map and Scope give each part a status in the map's own legend; three of its ids were
  words of the engine's vocabulary in another sense.

  | Was | Is | Its meaning, as the legend says it |
  | --- | --- | --- |
  | `established`, "Established" | `routine`, "In routine use" | Built earlier and in routine use: older model families and shared infrastructure. Scope and evidence are in each guide. (Unchanged.) |
  | `landed`, "Implemented and guarded" | `guarded`, "Implemented and guarded" | On main with its tests and guards: the plan's 'implemented' and 'guarded' levels. No registered protocol has passed it yet. |
  | `qualified`, "Qualified or judged" | `registered`, "Registered pass or judgement" | Passed its own registered qualification, within its stated scope; or used in a registered experiment and judged there, whatever that experiment's verdict (E07-v1 for one). A part that failed its own registered qualification is under Failed qualification. |

  "Failed qualification" says the same split from its side (a part used in a registered experiment whose verdict was
  negative is under "Registered pass or judgement", not there), as the lead asked. "Designed", "Planned" and
  "External reference" are as they were. No part changed its status: 56 parts are `registered`, 68 `guarded`, 49
  `routine` (38 of them drawn), as they were `qualified`, `landed` and `established`.
- **The legend says whose reading it is.** It opens, on the Engine map and on Scope: "Statuses: the map's reading of
  the project's documents. The engine's own record is in the Laws library."
- **The guard has no exception.** The strict extraction refuses a legend id or label that holds a word of
  `standing.status_vocabulary`'s keys, in any case, as a whole word, an id's underscore or hyphen read as a space (so
  "Judged negative" and `judged_negative` are both caught). The row in `tests/visualizer.test.mjs` holds that today's
  legend gives nothing, and ten planted faults give ten refusals. The Laws library's browser check reads the map's
  statuses from the page and no longer from a list of its own, with a planted row.
- **The engine's standing beside a part that is exactly one stated piece.** Four parts are, all operators: liquid
  routing, the continuum field exchange, cell growth and the division into slots made ahead. Each is tied by an
  explicit `engine_id` written by hand, which the strict extraction holds to an ID the manifest has; the test holds
  those four and no others. The part's panel shows, after its own words and apart from the map's reading, the
  engine's word, its scope whole, its record as a link and how many records the file gives, through the resolver
  the Laws cards and the Machines panels read, with one door to the piece's card. No verdict is made of the two.
  Read again at the fourteenth head's record of 22 pieces: no other part is exactly one stated piece (the seven
  laws D524 added stand in parts that hold nine and fourteen pieces), no model part is (each holds two or three
  model IDs), and no feature of Scope is (each names several parts).
- **Sentences beside the chips that used the engine's words in the map's sense, reworded.** Liquid routing's
  "Registered pass or judgement" had no scope beside it; it now has one from the record (one registered comparison,
  liquid-routing-v1, on CPU; FR-75's and FR-91's later widenings outside it), and its sentence on D486 says what
  D486 records and that it records no registered comparison of the composition. Three scope lines said "only
  landed" of a part the map calls implemented and guarded (the space between cells, water, division) and say that
  now; cell growth's sentence reads "Implemented and guarded; no registered protocol has passed or judged it".
  Scope's mitochondria feature said its laws were "independently reviewed"; it now says what the standing record
  says of each (the four older laws reviewed within the mitochondria work; FR-82's and FR-86's each by a reviewer
  who did not build them), with the record among its sources.
- **The legend's opening line stands a little closer**, so that Scope's left column fits a window 1440 by 900 as it
  did, with the first label now on two lines.

**How the lane held it.**

| Check | Result |
| --- | --- |
| The whole browser check with `--release` on the graphics card, at `eb0b61546` (this head but for this note) | All 129 scenarios, 3,650 of 3,650 rows, 34.4 minutes. |
| `npm run test:release` at `eb0b61546`, the engine named at a clean checkout of `fc66f4a23` | 1,211 tests: 1,210 passed, none failed, 1 skipped (it reads a folder given by hand). |
| The site's own check on a staged copy of the view's tree at `eb0b61546` | 240 of 240 on its first run. No file was set apart; the wait reached its two-minute bound once (stills of a landing left), as earlier heads' notes say. |
| The privacy scan against main | 0 for all four counts. |

**What is not level, said plainly.**

- **The guard holds the legend's ids and labels, not the parts' sentences.** The parts' own words still say
  "landed" 167 times and "qualified" 73 times, in 101 and 51 of the overlay's entries, most of them of a decision
  that says so; they were not read one by one in this head. Two parts that are not tied still say that D486 calls the rotor
  composition qualified.
- **The legend has no word for `paused`.** The respiration laws' part and Scope's mitochondria feature read
  "Implemented and guarded" and say in their sentences that the work is paused (D268).
- **An address written before this head with `isolate=qualified`, `landed` or `established` lights no part.** The
  page reads `isolate=` and never writes it; the README says the three ids were renamed on this day.
- **On a phone Scope's legend scrolls by 47 pixels to reach its last note**, where it fitted before the opening
  line.
- **The page is 6,842,287 bytes of a bound of 6,860,000.**

### The sixteenth head: the refresh at `7914b6608`, with the triangulated membrane model on the map beside the engine's standing, for the gate, 18 December 2026

One push on the fifteenth head. The lead is asked for a gate and a merge, and for no decision; four things the
engine's own record says two ways are set out at the end, for the engine to rule on when it likes. Fifteen files
change beyond the fifteenth head and this note, all under `visualizer/`, and no file the gate watches.

**What it holds.**

- **The engine's declarations and its standing record at main `7914b6608` (D526)**, byte for byte as the engine's
  command writes them from a clean checkout. The pieces are as they were: 120 (75 laws, 6 kinds, 39 operators),
  none added or removed, no declaration changed, no line moved. The active models are 15 where they were 14: the
  new one is `cells.model.triangulated_membrane_mechanics@1`, a family with no rows. The standing file states the
  same 22 pieces and 3 models where it stated 2: among the models 2 qualified and 1 development. 360 of 360 engine
  files are placed (355 and the five D526 added), with no warning. The Lean project's claims were not made again:
  `lean/` has not moved since their stamp.
- **Three new parts of the map, each "Implemented and guarded", and two files placed in parts that were there.**
  The model (`src/cells/models/triangulated_membrane.py`) is "Triangulated membrane model" among the models; its
  geometry and energy (`src/cells/laws/mechanics/membrane_surface.py`) are "Membrane surface mechanics" among the
  laws; its read-only observer (`src/cells/analysis/membrane_morphometrics.py`) is "Membrane morphometrics" among
  the numerics. The recorder (`src/cells/records/membrane_replay.py`) joins the spatial replay recorder's part, and
  the definitions (`triangulated_membrane_spec.py`) stand among the definitions. The surface's file and the
  observer were not put where their kind already stands, "Vertex mechanics" and "Mechanical analysis": both read
  "Registered pass or judgement" for MG1, and a file of D526 there would say more than the record. The surface's
  file declares no law in the manifest, and the observer is no piece (the manifest holds no
  `membrane_morphometrics`): the map places files there, and says so.
- **Their words are D526's and the design note's, and no other's**: what the model is and on which meshes, what it
  keeps ledgers of, what it refuses, what it leaves out as the standing's scope lists it, and the benchmarks
  against independent references with the numbers D526 records and no other. Nothing is said of what the model is
  for. The status is the map's reading by the legend's meanings: on main with its tests and its fail-closed
  checks, and no registered protocol has passed or judged it. It is no higher than the engine's own word.
- **The fifth tie, and the first to a model.** The model's part is exactly one stated model, so it carries its
  `engine_id`, and its panel shows, apart from the map's reading, the engine's word `development`, its scope
  whole, its record as a link (the design note's section 6) and a door to the model's card in the Laws library,
  where the Status row says the same. The panel says "the model this part is" where the resolver finds a model
  and "the piece" where it finds a piece; the resolver itself is unchanged. The test holds these five ties and no
  others, eleven planted refusals where it held ten, and the model's panel with three planted faults (its
  standing filed among the pieces; the model gone from the library's list; a page with no library).
- **The map's words level with D526** where they said less: the declarations' part (22 pieces and 3 models
  stated; 15 active models), the library's part, the list of families that stand apart, and the recorder's part:
  a recorder of the membrane model in Python with no JAX, which writes packages of revision 2.0 by capabilities
  the contract already has, the contract unchanged. It does not say that the viewer shows such a package, and
  nothing of the replay view changed.
- **A part uses another only where it imports the other's file.** The new model was drawn as using "Vertex
  mechanics", in green, because its laws' file is in the package whose own file that part holds: the rule that
  reads imports counted the package for every statement that takes a name out of it. It now leaves the package
  out where every name of the statement is a module (a name that is not a module, or a star, still counts it).
  The map was drawn so of a hundred relations: it has 1,291 where it had 1,391, 127 are lighter, and none is
  added. A row of the map's test holds the rule, with the old rule planted, and that the membrane model uses the
  laws of the membrane's surface and not the vertex mechanics. This is its own commit (`c08ff4655`).

**How the lane held it.**

| Check | Result |
| --- | --- |
| The whole browser check with `--release` on the graphics card, at `c08ff4655` (this head but for this note) | All 129 scenarios, 3,650 of 3,650 rows, 31.8 minutes. |
| `npm run test:release` at `c08ff4655`, the engine named at a clean checkout of `7914b6608` | 1,211 tests: 1,210 passed, none failed, 1 skipped (it reads a folder given by hand). |
| The same two at `98481f9c8` (the refresh before the rule of imports) | All 129 scenarios, 3,650 of 3,650 rows, 35.8 minutes; 1,211 tests: 1,210 passed, none failed, 1 skipped. |
| The site's own check on a staged copy of the view's tree at `c08ff4655` | 240 of 240 on its first run. No file was set apart; the wait reached its two-minute bound once (stills of a landing left), as earlier heads' notes say. |
| The staged copy opened in a browser through the address it is served at | Eleven pages, the membrane model's part and its door into the Laws library among them: no error, no failed load, and every word the lane looks for in its place (the new legend's, the model's standing, no "Vertex mechanics" among what the model uses). |
| The privacy scan against main | 0 for all four counts. |

**What the engine's record says two ways, shown as it stands.** The view makes no verdict of any; they are for the
engine to rule on.

- **Whether the model has been reviewed and gated.** The standing's scope ends "development scope awaiting
  independent review and gate", and the design note's section 6 says the same; D526 records an audit of three
  rounds by an independent non-builder that approved it with no blocker open, and a full gate of the engine's
  source that passed. The model's part gives both, each from its source.
- **Which formats the recorder writes.** The design note's section 4 names sheet geometry and quantities on
  surfaces; D526 names those and quantities of entities. The recorder's sentence says which source names which.
- **How the ledgers close.** D526 calls the closure exact; the design note's section 3.1 gives a bound. The part
  gives both.
- **"Qualified" in the design note.** Its section 1 calls `cells.model.assembly_lineages@2` and
  `cells.model.apical_vertex_mechanics@1` existing qualified models; the standing file states neither. The word
  was not carried into the view.

**What is not level, said plainly.**

- **The legend has no word for `development`**, as it has none for `paused`: the model's part reads "Implemented
  and guarded" and shows the engine's word beside it.
- **The benchmarks' file** (`validation/membrane/helfrich_benchmarks.py`) stands in the part of the other
  validation folders, "In routine use", with fifty others; it has no part of its own.
- **Scope has no feature for this model**, and the model's card in the Laws library has no link back to its part
  (the apical vertex model's has none either).
- **The rule of imports changes the look of the map a little**: a part's list of what it uses is shorter where a
  package's file was counted, and which labels stand at a distance follows the number of a part's relations.
- **The page is 6,844,461 bytes of a bound of 6,860,000.**
- **On a phone the open List stands partly under the Laws library's switcher**, as at earlier heads.

### The seventeenth head: the scene's words at a size to read, and the refresh at `39a77a84e` with four older laws as D528 states them, for the gate, 18 December 2026

One push on the sixteenth head, which goes up with it. The lead is asked for a gate and a merge, and for one
answer when it suits: how the map should read a part whose laws D528 now calls established at the level of
components (set out below). Three things the record says two ways follow it. Nineteen files change beyond the
sixteenth head and this note, all under `visualizer/`, and no file the gate watches. The head is `ff4d0ace5`; this
note is in the commit at the top of the stack, with the eighteenth's.

**What it holds.**

- **The names in the scene are larger.** In Scope, the Machines bench, the Engine map and the Laws library the
  scene's labels were 11.5 px at every window, too small to read at a desk. They are now the size of the page's
  own text: 14 px in a window 1440 wide, growing with the window to 17 px at 2560, and 13 px on a phone; a label
  that was smaller than a part's name grows in proportion, and none is under 12 px. One size on the label layer
  holds it (`src/ui/styles.js`), set by the four views (`src/ui/viewer.js`), and the labels are measured again
  when the window changes. The other views' labels are as they were. Scope's notes above the cell are stacked by
  their measured height, so that a longer note does not stand on the next.
- **The smallest words of the page's controls are 12 px**: the small capitals over a card, the names of the
  switches, the species' label, the rail's title, the captions under the counts, the legend's title, the tags and
  the Laws library's small captions. Left under 12 px, and said here plainly: the legend's rows (11 px) and the
  sentences under a view and on a card (11.5 px). The Laws card's table and its paragraphs in the engine's words
  are 12.5 px, as before. The subject of the commit that made the change (`5df6a2e8f`) says that no text under
  12 px stands beside the labels; that is more than is so, and this line is its correction. (What was left here is
  12 px since the thirtieth head.)
- **What the larger names cost.** The Engine map whole, at 1440 by 900, shows 26 of its 39 part names at once (the
  rule that keeps names apart hides the rest until there is room): the lane kept the roomier spacing (a tighter
  one shows 31 and reads cramped). With a part chosen at that size the layer's name "Experiments" is not shown:
  it would meet the legend's card, and the layers' names were not made larger.
- **The fault the larger names brought to Scope, and its mend (`ff4d0ace5`).** With the larger names and the
  refresh alone (`942ce66ee`) the lane's whole check failed one row of 3,650: in the thale cress cell drawn to
  scale, "the to-scale nucleus can be clicked" chose calcium and the ER, and did so three times of three when the
  scenario was run alone. The rule that stands Scope's names in a column beside the cell judged every card against
  the longest name's span, and then used only the tallest stretch left free. At 1280 by 800 the longest name on
  the right ("Gene regulation in tissue", 197 px at the new size) reached the Scale card by 2 px: the column stood
  in a bunch above the card, its names up to 288 px from their points, and the names it could not hold went into
  the picture, one of them over the nucleus. As mended (`src/core/labels.js`), a name keeps clear of a card at its
  own row and by its own width; a name too long for its side is placed in the picture while the shorter names keep
  the column; the column may come up to 14 px toward the cell where that alone clears a card; and a name that must
  leave a card's height goes to the nearer end. The cards on the left are kept clear of as far as the edge of the
  column they scroll in, whose scrollbar is drawn over names, and the look's switch from one height with either
  look (`src/ui/viewer.js`). One row was added to the cell part of `tools/check_input.mjs`, and no test file: the
  column's names stand within 180 px of their points (at most 100 px in the four scenarios that read it).
- **What Scope still loses at a laptop's window.** Names shown at once in Scope, summed over nine species and both
  size modes (18 views), at the sixteenth head and at the top of the stack: 338 and 338 at 1920 by 1080; 338 and
  328 at 1536 by 864; 308 and 291 at 1440 by 900; 298 and 291 at 1366 by 768; 291 and 273 at 1280 by 800; 235 and
  227 at 1024 by 768. A name not shown gives way where a side has no room for it at the new size; its part is
  drawn and chosen as before, and the List names it. At 1040 by 640, the window of the look's own check, the two
  looks show the same 12 names where the sixteenth head shows 15 with either: judged row by row, the plain look
  would have shown 14 and the rich look 12, since the look's switch stands higher on the rich look's notes, and the
  lane kept the two level (the row "the labels' columns hold as many names with either look" was not loosened) by
  keeping the names clear of the switch from one height. As measured on the staged copy, the two looks show the
  same names in the same places in the human schematic cell at each of eight windows from 1024 by 768 to 2560 by
  1440, and in the human cell to scale and the thale cress and E. coli cells in both modes at each of five from
  1024 by 768 to 1536 by 864.
- **The engine's declarations and its standing record at main `39a77a84e` (D528)**, byte for byte as the engine's
  command writes them from a clean checkout. The pieces are as they were: 120 (75 laws, 6 kinds, 39 operators),
  15 active models, 360 of 360 engine files placed with no warning. The standing states the same 22 pieces and 3
  models, each with the same word as before (pieces: 7 landed, 6 qualified, 4 established, 4 paused, 1
  development; models: 2 qualified, 1 development). Among its records, landed went from 14 to 10 and established
  from 1 to 5: the first record of `cells.cycle.cytochrome_c_oxygen_proton_cycle@1`,
  `cells.cycle.nadh_ubiquinone_proton_cycle@1`, `cells.cycle.proton_coupled_atp_synthesis_cycle@1` and
  `cells.cycle.ubiquinol_cytochrome_c_proton_cycle@1`. The Lean project's claims were not made again: `lean/` has
  not moved since their stamp.
- **The view's words level with D528**, each with its source, in five places of the map's own file
  (`data/architecture/overlay.json`): the part "Respiration and ATP synthesis"; Scope's feature "Mitochondria";
  the part "Molecular machines (FR-13)" and Scope's feature of the same; the declarations' part; the library's
  part. Where they said that the standing calls the component check non-registered and the laws landed and not
  judged, they now say what the record says: two records for each of the four laws, shown apart on its card. The
  first is established, the engine's word, at the level of components, against the registered component
  references (the tag `mito-components-registration-2026-11-20`); the second, and the word of each law, is
  paused, since no comparison of a whole organelle was completed before the work was paused, and none has been
  judged (D268). The Machines panels give FR-82's and FR-86's laws as landed with their record's limit (D524).
  A law's card shows the record's link as "PROGRESS_2026-11-08_TO_2026-11-25.md, runs", and it opens the
  history file at its heading "Runs" at the revision read.
- **Four test rows, one of them looser, and why.** The row that keeps an anchor out of a link's words could not
  hold a heading of one word: "runs" is the anchor and the word. It now refuses a "#" in the path or the words,
  and an anchor of several words written as the address writes it; two planted faults hold it. For an anchor of
  one word it no longer tells the address from the words, since they are the same. The row of the links' words
  holds the new source. The Machines bench's row that looks for a level the record does not state now reads the
  hand-written words without the engine's scope, which says "landed on main" of laws whose record is
  established; planted words before and after the scope are still caught, and the tool's refusal of "landed" in
  a machine's words is a row of its own.

**How the lane held it.**

| Check | Result |
| --- | --- |
| The whole browser check with `--release` on the graphics card, at `942ce66ee` (the larger names and the refresh, before the mend) | 128 of 129 scenarios, 3,649 of 3,650 rows, 43.6 minutes. The one row is the fault set out above (`cell-thalecress`); alone, the scenario failed three times of three. |
| `npm run test:release` at `942ce66ee`, the engine named at a clean checkout of `39a77a84e` | 1,211 tests: 1,210 passed, none failed, 1 skipped (it reads a folder given by hand). |
| The mend, on the tree before its commit | 32 scenarios that open Scope or stand names beside cards: 31 passed, 1,112 of 1,113 rows; the one row was the look's ("the labels' columns hold as many names with either look", 7 and 9), which led to the look's one height. After that, 12 scenarios of Scope and the look: 264 of 264, `cell-thalecress` among them. |
| The whole check at `ff4d0ace5` itself | Not run. It was run once, at the top of the stack (`bab17177e`, the eighteenth head's table), which holds this head whole. If the lead takes this head without the eighteenth, the lane runs it here first. |
| The page at `ff4d0ace5` | 6,855,009 bytes, within its bound of 6,860,000 (the fetch check, 31 of 31 rows). |
| The staged copy | One, of the top of the stack: the eighteenth head's table. |
| The privacy scan against main | 0 for all four counts. |

**A question on the map's reading.** "Respiration and ATP synthesis" and Scope's "Mitochondria" read "Implemented
and guarded", and the legend gives that as "No registered protocol has passed it yet". D528's record now says
that four of the part's ten laws passed a comparison at the level of components against registered references,
and that each of the four is paused as a whole. The lane has left the status where it was: "Registered pass or
judgement" would say of the part what the record says of four laws' components, and the legend has no word for
paused. If the engine counts the component comparison as a registered protocol that passed, the lane will move
both to "Registered pass or judgement" at its next head, with the level of components in the words; if it does
not, the words stand as they are.

**What the engine's record says two ways, shown as it stands.** The view makes no verdict of any.

- **Established, and "landed on main".** The first record of each of the four laws is `established`, and its
  scope, like the law's own scope, says the law "landed on main on CPU on 20 Nov 2026". No record of the four is
  `landed`. The view shows the word and the scope as they are.
- **What the record's link holds.** The first record's source is the history file's heading "Runs". At
  `39a77a84e` that section holds the line "every row in band" and the registration's tag. It does not hold the
  worst row of each law, "both plants caught" or the tag of the first head's landing: those are in the standing
  file and in D528 only.
- **Who reviewed.** The standing's vocabulary gives `established` as passing an independent acceptance by one who
  did not build it, or a blind benchmark against outside references, within the stated scope. The scope says
  "mitochondria-lane review" and does not say who reviewed. The view carries the scope's words and adds none.

**What is not level, said plainly.**

- **The legend has no word for `paused`, `development` or `established`**, as at earlier heads: a part shows the
  engine's word beside the map's reading.
- **A link's words for a heading of one word** read like part of the file's name ("…md, runs"). The rule that
  writes them is unchanged.
- **The layers' names on the Engine map** are at their old size; so are the labels of the views not named above.
- **A name placed in the picture can stand over the place a press would meet another part, and one such place is
  new at the top.** Measured at the places the checks press, over the same 18 views: none at 1280, 1366, 1440 and
  1920 wide. At 1536 by 864, in four schematic cells, "Calcium and the ER" stands over the cut-away's gel, where a
  press chooses calcium and the ER with or without the name (at the sixteenth head the same four at 1024 by 768,
  and at the top one there, the frog's). At 1024 by 768 in M. pneumoniae, in both size modes and at both heads,
  "Injury and repair" stands over the rotor's place. And at the top, in M. pneumoniae to scale at that window,
  "Ion-driven rotors" stands over the middle of the free chromosome, where it did not at the sixteenth head: a
  press there would choose the rotors and not the cytoplasm or the chromosome. It is of the kind of the thale
  cress fault, in a window and a cell no scenario reads, and it is left as it is: the names placed in the picture
  keep clear of one another and of the cards, and of no part's place.
- **On a phone the open List stands partly under the Laws library's switcher**, as at earlier heads.

### The eighteenth head: the refresh at `98439e4b9`, with the volume–surface exchange on the map beside the engine's standing, for the gate, 18 December 2026

One push on the seventeenth head, which goes up with it and with the sixteenth. The lead is asked for a gate and a
merge, and for no decision; two things the engine's own record says two ways are set out at the end. Thirteen
files change beyond the seventeenth head and the two notes, all under `visualizer/`, and no file the gate
watches. The stack's top before the notes is `bab17177e`, the merge of the refresh onto the seventeenth head; the
commit over it adds this note and the seventeenth's, and nothing else.

**What it holds.**

- **The engine's declarations and its standing record at main `98439e4b9` (D529)**, byte for byte as the engine's
  command writes them from a clean checkout. The pieces are 121 where they were 120 (75 laws, 6 kinds, 40
  operators where there were 39): the new one is `cells.operator.volume_surface_exchange@1`. The active models
  are 15 as before, and the composite model has 32 rows where it had 31. The standing file states 23 pieces where
  it stated 22, and the same 3 models: among the pieces 7 landed, 6 qualified, 4 established, 4 paused and 2
  development. 362 of 362 engine files are placed (360 and the two D529 added), with no warning. The Lean
  project's claims were not made again: `lean/` has not moved since their stamp.
- **One new part of the map, "Volume–surface exchange", among the operators, "Implemented and guarded".** Every
  operator of the composite has a part of its own, and so has this one. Its status is the map's reading by the
  legend's meanings, by the rule the membrane model's part followed at the sixteenth head: on main with its tests
  and its fail-closed checks, and no registered protocol has passed or judged it. It is no higher than the
  engine's own word.
- **The sixth tie.** The part is exactly one stated piece, so it carries its `engine_id`, and its panel shows,
  apart from the map's reading, the engine's word `development`, its scope whole, its record as a link (the
  design note's "Standing Record") and a door to the operator's card in the Laws library, where the Status row
  says the same. The row of the map's test that holds the ties holds these six and no others.
- **Its words are D529's, the design note's and the standing record's, and no other's**: what it exchanges and
  between what, on which surfaces, what is fixed in this first version, how it steps and on what, what it keeps
  ledgers of, what it refuses, that a world without it is unchanged, and the five benchmarks against independent
  references with the numbers D529 records and no other. Nothing is said of what the operator is for.
- **The bridge and exporter (`src/cells/records/volume_surface_replay.py`) joins the spatial replay recorder's
  part**, with the other files of `records/`, and that part says of it only what D529 says. Nothing was made with
  it: no package, no page, no card in the Experiments view, and nothing of the replay view changed.
- **The map's words level with D529** where they said less: the declarations' part (23 pieces and 3 models
  stated), the library's part (a new operator with no page, and the page tool's check found nothing to mend) and
  the composite model's part (it gained the operator with no edit to its own modules). The four lines D529 added
  to liquid routing are one refusal that names the new operator, and the composition matrix gained its row and
  column: the parts that cite either were read, and no sentence of theirs had become wrong.
- **The page's bound was set again, on purpose.** The page is 6,869,835 bytes at the top where it is 6,855,009 at
  the seventeenth head: 14,826 more, all of it the scene drawn into the page. The bound in
  `tools/references/fetches.json` is 7,550,000 where it was 6,860,000, about a tenth above the measure, with the
  measure and the reason written beside it. Nothing was thinned to stay under the old one. The words beside the
  bound give the measure as 6,866,700 and the head before it as `942ce66ee` (6,851,874), and the subject of the
  commit that set it (`019074f7a`) says 6,866,698, before the third commit's two spaces: those are the refresh's
  own branch, before the mend of Scope's names (3,135 bytes) stood under it. The difference is 14,826 either way.
- **Three commits, to be taken together.** The first (`6354d8ee0`) is the refresh; the second (`019074f7a`) the
  bound; the third (`3850c3a85`) mends two sources the first had broken, a space lost after "D522:" and after
  "D528:" in the headings that the declarations' and the library's parts cite.

**How the lane held it.**

| Check | Result |
| --- | --- |
| The whole browser check with `--release` on the graphics card, at `bab17177e` (this head but for the two notes) | 128 of 129 scenarios, 3,653 of 3,654 rows, 37.6 minutes; every renderer line on the graphics card. The one row: `input-cell`, "switch: Colour to Status recolours the cell", set out under the table. |
| That scenario alone at `bab17177e` | Four times after the whole run: 19 of 19 each time. |
| `npm run test:release` at `bab17177e`, the engine named at a clean checkout of `98439e4b9` | 1,211 tests: 1,210 passed, none failed, 1 skipped (it reads a folder given by hand). |
| The site's own check on a staged copy of the view's tree at `bab17177e` | 240 of 240 on its first run. The copy was staged before the notes' commit, which changes no file of the view. |
| The staged copy opened in a browser through the address it is served at | Twelve pages, the new operator's part and its door into the Laws library among them, and the four older laws as D528 states them: no error, no failed load, and every word the lane looks for in its place. The same probe on the copy staged before the two refreshes named the three pages it should and no other: the ATP synthase's panel, the paused law's card and the new part. |
| The privacy scan against main | 0 for all four counts. |

**The one row that did not pass, and why the lane offers the head with it.** In the whole run the cell check's
press on "Status" did not change the colours. Four scenarios read that row in each whole run, and of the 88
readings in the 22 whole runs the lane still holds this is the first to fail; the scenario also passed twice on
the mended tree before the whole run and four times after it. The lane measured the press and did not run the
whole check again. The view's card is built anew each time the view's chrome is, and a press whose down and up
fall either side of such a rebuild is lost: planted on the sixteenth head's staged copy and on this one's, the
press is lost on both. Over 30 rounds of the check's own steps the card was rebuilt 63 times on the sixteenth
head's copy and 62 on this one's, all at the presses themselves or at the page's opening but one, on the
sixteenth head's copy, which the look asked for as it changed its detail. In a run apart, over 160 presses, 80 on
each copy, none was lost, the button stood where it was measured, every event met it, and the colours changed in
the same time on both (a median of 135 and 147 ms on the one, 126 and 140 ms on the other); at one of the 80 on
this head's copy the button had been built anew since the press before it, a stray rebuild as on the other copy,
and the press held. So a stray rebuild was seen once on each copy, and a lost press on neither. Nothing that the
larger names, the mend or the refreshes changed asks for a rebuild. The lane reads it as a race that stood before
this stack and was met once on a loaded machine; it has left the row and the view as they are, and 128 of 129 is
this head's count. The whole run at `942ce66ee` was also 128 of 129, by another row, the one the mend answers.

**What the engine's record says two ways, shown as it stands.** The view makes no verdict of either.

- **Whether the operator has been reviewed and gated.** The standing's scope ends "development scope awaiting
  independent review and gate", and the design note's "Standing Record" says that it starts at development,
  awaiting a review by one who did not build it and the engine's full gate; D529 records an audit of two rounds
  by an independent non-builder that approved it with no blocker open, and a full gate of the engine's source
  that passed. The part gives both, each from its source.
- **The tier of its test.** D529 calls `tests/unit/test_volume_surface_exchange.py` a compact Tier-1 test;
  `tests/test_tiers.json` at `98439e4b9` lists the file in tier 2 (22.33 s, over the 20 s of the fast tier). The
  view says nothing of the tier.

**What is not level, said plainly.**

- **The legend has no word for `development`**, as at earlier heads: the part reads "Implemented and guarded" and
  shows the engine's word beside it.
- **The spatial replay recorder's part lost its one line of detail.** The tool that makes the scene drops a
  part's detail above six files, and the part now has seven. The rule was left as it is.
- **The benchmarks' file** (`validation/membrane/fr69_volume_surface_benchmarks.py`) stands in the part of the
  other validation folders, "In routine use", as the membrane model's does.
- **What the part uses includes the spatial replay recorder**: the operator's file imports the bridge. That is
  the code's, by the rule of imports, and not a word of D529.
- **At 1440 by 900 the whole map does not show the new part's name** until it is chosen or the map is drawn near,
  like most operators' names; and with one part more, a few of the names that stand at a distance changed places.
- **A press is lost when the view's card is rebuilt between its down and its up** (above), at this head as at the
  sixteenth. The mend, a card that keeps its buttons through a rebuild, is not in this stack.
- **For information: no test on main reads a package of this exporter with the viewer's reader.** The engine's
  own test writes one and checks it with the Python validator. The lane made none, as nothing asked for one.

### The nineteenth head: the refresh at `2409504c2`, and findings 9 and 10 of the review of 20 December, for the gate, 21 December 2026

One push, on main `2409504c2` (D535). The lead is asked for a gate and a merge, and for no decision. Twenty-two
files change beyond main and this note, all under `visualizer/`, and no file the gate watches: nothing under
`src/spatial/`, and not the contract's test. The stack's top is `fdf9113c3`, and the commit over it corrects this
note and changes nothing else. The head was first built at main `0abc6e761`; D535 then landed under it, with a
newer record of the Lean project's, and since finding 10 is about showing that record truly the head was brought
level once, at `2409504c2`, before it was sent. What has landed or is queued since belongs to the next refresh. The
reviewer's own file of checks was not given to this lane: each fault below was made to happen from the finding's
words, in a test, before anything was changed.

**What it holds.**

- **The engine's declarations and its standing record at main `2409504c2` (D530 to D535)**, byte for byte as the
  engine's command writes them from a clean checkout. D535 changed nothing in either but the revision they state. The pieces are 121 as before (75 laws, 6 kinds, 40
  operators) and the active models 15; no declaration changed, and two line numbers moved. The standing file
  states the same 23 pieces and 3 models (7 landed, 6 qualified, 4 established, 4 paused and 2 development among
  the pieces): D533 reworded the scopes of the triangulated membrane model and of the volume–surface exchange and
  gave each a decision's heading as its source (D526; D532), and the exchange has two records where it had one,
  D529's and D532's, both development. 362 of 362 engine files are placed, with no warning. The relations are
  1,310 where they were 1,311: the exchange's file no longer imports the composite's adapter, and no sentence had
  said that it did. The tiers' part reads 317, 211 and 112 files (D530, D533), as generated facts. The cards'
  files moved only in their revision, and the Machines bench, made again, is byte for byte the same.
- **The two parts' words level with the record as it now stands.** Each stays "Implemented and guarded", by the
  rule of the sixteenth and eighteenth heads: the engine's word is `development`, and no registered protocol has
  passed or judged either. The membrane model's part gives its record D526 with the scope D533 wrote, and then
  what D534 records of Review Finding 3. The exchange's part gives its two records apart, D529's and D532's, then
  the whole scope as D533 wrote it, and then what D534 records of Review Findings 4 to 8. Each closes by saying
  that both are shown as recorded and that no verdict is made of them in the viewer. The declarations' part and
  the library's part say what D533 did; the recorder's part now names the three formats D526 and the design note
  both name. Nothing is said of what the model or the operator is for.
- **The Lean project's part of the map, and its claims, level with D535**: 189 claims where there were 183, all
  proved, 184 checked numerically and 5 failed where 177 and 6 were; six claims are new, two on the membrane model
  and four on the exchange, and the check of `moving-slot-rotors` is no longer failed. The registry of the engine's
  laws and operators is read at `0abc6e761` with all 75 laws and 40 operators; the part says that between D529 and
  D535 the fortieth operator was not in it, and a sentence that had said "every operator the engine declares" of
  D516's 39 now says of when. The exchange's card in the Laws library shows its four claims. The membrane model's
  shows none: a model's card has no Lean part, and the two new claims on it name no ID in `formal.about`.
- **Finding 9: a return during a read no longer leaves a picture on "being read".** Made to happen first, on the
  real lens, reader and store, with each segment's rows given a simulated size of 150 MiB (300 MiB against the
  budget of 256 MiB) and the reads held back so that the test sets the order they end in. The fault was not in
  the reader, which answered rightly every time, and not in the exchange's marks, which never stuck: it was in
  Eaten and in a body's card. Shown at one time, taken to another with its read under way and returned at once,
  Eaten said "being read" on 12 of 12 further updates with the original sums held, and so did the card's total;
  with the two reads ending out of order the same. After the mend it is 0 of 12 in each case and the picture
  equals the original stretch's sums. Three mends, in two files of the view:
  - `src/lenses/spatial_eaten.js`: the state the textures were drawn with is kept apart from the state of a want
    being read, and a return to the stretch they hold says it again;
  - `src/lenses/spatial_exchange.js`, a card's total: the key of the total said is let go whenever the words say
    anything else, so that a stretch returned to says its total again;
  - `src/lenses/spatial_exchange.js`, the marks' one read at a time: a stopped read's own want, asked for again,
    is read again when the stopped read ends, and the want it was stopped for is not read. Before, the marks kept
    saying "being read" until that unwanted read had ended.
  The rows are in `tests/spatial_view.test.mjs` (about 0.7 s): the plain return, the out-of-order ending, the
  stopped read's want come back, and the card's total through the real card. Each fails with its mend taken out,
  and each has its planted fault in the file. No browser row was added: the check's packages are a few MB, so
  nothing is past the budget, and reaching the fault there would be the Node row again by another door.
- **The same look beside it, by tests.** The field's grid (`src/lenses/spatial_field_grid.js`) had the stopped
  read's fault that the marks had, as a delay and never a lasting "being read": a sample returned to was drawn one
  unwanted read late. It is mended by the same rule, with a row through the page's own frames that fails on
  main's code (the page told 0 times and the abandoned sample read first; mended, the page is told at once and
  the abandoned sample is never read). The whole-run sum and the chart's series were each taken through a return
  jump with a read under way and showed no fault, so they have no new row.
- **One row of the ninth head waits on the field's reads too.** "At rest, twelve draws ask the reader for nothing more
  and the page is not told to draw again" failed once for each of three builders on trees at main, on a machine
  under a load of about 40, and never when run alone. Its rest waited on Eaten alone; it now waits on the lens's
  own word that its fields' reads have ended, and its count is exactly as it was. Two rows beside it hold the wait:
  with a field's read held back past the old rest, the old wait tells the page 6 times and the new one 0, in 20 of
  20 runs each. One thing is not accounted for: a held-back read gives 6, and the misses seen were 1, 12 and 13,
  so a count of 1 comes by a path that was not found. The natural miss did not come back in 40 runs with either
  wait, at loads of 27 falling to 4, so what shows the mend is the read held back, and the row may yet miss by that
  other path on a machine under a heavier load.
- **Finding 10: a claim's recorded numerical result is carried whole and shown as the Lean project's own words.**
  The export (`tools/extract_lean_claims.py`) gives each claim a `result`: `numerical.result` exactly as
  `lean/claims.json` writes it, Markdown and all. All 189 claims have one and none is empty; the lane held each
  against the index character for character (189 of 189), and a row of the library's test does so at every run.
  A failed claim's result stands on its line in the list and on a piece's card; every claim's stands on its own
  card, never cut short, under "Its numerical result, in the Lean project's words", with a link to the full claim,
  `lean/claims/<id>.md`. The sentence that a comparison "does not say which of these pieces failed" is gone
  wherever a result stands, which is everywhere: it returns only for a failed claim with no recorded result. A
  piece that only took part in a failed comparison is not shown the claim at all, and no piece is said to have
  failed: the card gives the record's words and decides nothing from them. `ideal-flux-sensitivity` now reads, in
  the record's words, that on D512 and D513 both standalone mass-action helpers give a compiled derivative of zero
  at equilibrium while the passive operator gives one.
- **The revisions said apart, as the lead set them out**: the engine the library shows (main `2409504c` at this
  head, read from the manifest); the Lean inventory's, `lean/registry.json`'s own `revision` (`0abc6e76`, a tree
  with no changes), said to be the engine the Lean project took its inventory and its source lines from, "not the
  engine shown here, and not when a check ran"; and each numerical comparison by its ID with its own engine and
  record revisions, never two as one. A fourth is said beside them: the commit the viewer read `lean/` at. The
  claim's card and the library's Lean part both say that reading the index again runs no check.
- **Every link of the claims is pinned to a commit**: the full claim's page, the cards' and the list's sources,
  and the 15 relative links inside the results' words, each checked to exist there. They are pinned at
  `909069ec`, the newest commit that changed `lean/` in the checkout read, by the rule the file has had since
  16 December: `lean/` is the same tree there and at `2409504c2`. The nine addresses
  the record itself gives at a commit of its own, and its one DOI, are kept as written.
- **The claims' format stays `cells.visualizer.lean_claims@1`**, a member added, as with `pieces` on 16 December;
  the schema now says that a member changed or removed moves it to `@2`. The page's reader refuses a file with no
  `result` member, so a page of this head reads only a claims file of this head or later, which is what every
  release carries.
- **One bound was set again, on purpose.** With each claim's result in it `laws/claims.json` was 427,175 bytes where
  it was 357,097, past its bound of 393,000 in `tools/references/fetches.json`: the bound is 470,000, a tenth above
  that measure, with the measure and the reason beside it. With D535's six claims more the file is 436,539 bytes
  (93,509 with brotli), within it. No result was shortened for room. The page itself is 6,882,909 bytes, within its
  own bound of 7,550,000.

**How it was checked.**

- **The whole release check at the top, `fdf9113c3`.** The Node release set: 1,212 rows, 1,211 passed, none failed,
  1 not run (it needs a folder of a real run's output, as at every head); the at-rest row held. The browser's
  release set, every page drawn on the graphics card: 128 of 129 scenarios, 3,667 of 3,668 checks. The one missed
  was in `layers-example`: the page's request for one run file (`junction-transferred`) to the check's own local
  server failed, once, and the page said so on its panel and kept the layer it had, so the check waited out its 45 s
  for the other. Run again alone at the same head it passed 8 of 8, six times of six, as it did at the two whole
  runs before. Nothing in this head touches the layers, the run's loader, or that check. Why the one request failed
  was not found.
- **The whole release check at `742a38150`**, the head before finding 9's second round and before D535: all 129
  scenarios, 3,668 of 3,668 checks. In its Node set one row failed, the at-rest row above, told 13 for 0, while the
  suite itself loaded the lane's eight cores; with the row's mend in, at `2319f685e`, the set had none failed and
  `tests/spatial_view.test.mjs` passed ten times of ten alone, at loads of 22 falling to 5.
- **The claims held to the index by the lane itself** at the top: 189 of 189 results the same, character for
  character, and the export's own check says the file is the make of `lean/` at `909069ec`.
- **Each builder's own runs**, on its branch: for the two refreshes, 37 scenario runs (1,141 of 1,141 checks) and 42
  Node files each time, with pictures before and after; for finding 9, eleven scenario runs (964 of 964) and its Node
  files at each commit; for finding 10, the library's scenarios wide and on a phone (56 of 56 at its head) and its
  Node files. The privacy scan printed 0 for all four counts after every commit, and prints them at the top.
**Two entries of one day, shown apart.** D533 wrote, on 21 December, that the membrane model and the exchange are
held at `development` pending hardening; D534, the same day, records that hardening as landed (Review Findings 3 to
8), and `standing.json` has no record of D534. Each part shows the scope and D534 apart and makes no verdict of the
two. The lead has ruled on it, on 21 December: this head keeps them so, and is not held for it; the record itself is
the lead's to change, and a later refresh takes it as it then stands.

**What is not level, said plainly.**

- **The record says three things two ways**, each shown as written: the model's scope has "external
  biological/registered benchmarks" where the design note's section 6 has "registered benchmarks"; the
  exchange's whole scope has "registered comparison" where its D529 record and the design note have "registered
  benchmarks"; and D526 calls the ledger's closure exact where the design note gives a bound, as at the sixteenth
  head.
- **The parts' lists of refusals are D526's and D529's**, and D534 added refusals they do not hold (a vertex
  normal too short; a mesh pinched at a vertex; an unknown species key; values that 64-bit floats cannot hold).
  The sentence on D534 in each part says them; the lists were left as the earlier decisions wrote them.
- **The grid's return while a replay plays is as it was.** While playing, a read is not stopped but runs to
  its end (section 19.11), and a return to its own want there was not made to happen, so it was not changed.
- **Each comparison is listed on every claim's line**, so a claim of seven comparisons has a line of 529
  characters (the median is about 170). No failed claim has more than three.
- **On a machine with no font for it the minus in a power of ten shows as an empty box**: "10⁻⁹" on the card of
  `ideal-flux-sensitivity` in the lane's own test browser, and in the words of 129 of the 189 results, which hold
  that character. The data is right, and the site serves its own Inter, whose three files hold the character (read
  from the files). Which face drew the box was not established, and what a visitor sees on the served site was not
  looked at in this head: it is looked at on the next candidate staged.
- **The example in `schema/LAWS_LIBRARY.md` is of the index as it stood at `6d9511ac`** (183 claims,
  `moving-slot-rotors` failed), and says so.
- **The legend has no word for `development`**, the recorder's part has no line of detail, and a press is lost
  when the view's card is rebuilt between its down and its up, as at the eighteenth head.

**What comes next.** The twentieth head: the site's files at addresses made of their content (a shared store
under `/r/`, a page that is a small shell, and a browser's bounded keep of a public package's data), for the
owner's wish that what does not change between releases stays in a reader's cache. It touches no file the gate
watches.

### The twentieth head: the site's files at addresses made of their content, for the gate, 22 December 2026

One push on the nineteenth head. The lead is asked for a gate and a merge, and for no decision. Twenty files change
beyond the nineteenth head and this note, all under `visualizer/`, and no file the gate watches: nothing under
`src/spatial/`, and not the contract's test. Nothing of the engine's data, the map or the Laws library changes. The
viewer's tree before the note is that of `633c5d196`; over it stand a merge of main at `404083312` (D536), which changes
nothing under `visualizer/`, and the commit that adds this note.

The owner's wish, of 21 December: if code, a 3D asset or a replay does not change between releases, it stays in a
reader's cache. Until now every file a release served stood in the release's own folder, so that a reader who came back
after a release fetched everything again under new addresses, though nearly all of it was the same bytes.

**What it holds.**

- **A store the releases share, `/r/store/`** (`tools/stage_site.mjs`). A file stands at `/r/store/<hash>/<name>`, the
  hash made of its bytes; a play package, and the fonts, stand whole in a folder whose hash is made of its listing. An
  object is written once: an address that stands with other bytes is refused, and the staging then writes nothing. No
  step of the tool ever removes one. `release.json` lists each object a release names, and `--verify` holds them.
- **The page is a small shell.** Its script and its scene are files of the store, so that a page is 59 KB (15 KB as
  sent) where it was 6.9 MB. The page the artifact publishes is untouched: it is the same page, whole.
- **A files block in each page** (`cells.visualizer.files@1`, read by `src/core/files.js`): each path the page asks for,
  with its object's hash. A page with no block, or with one that cannot be read, asks as it always did. The unlisted
  page's block names no package.
- **A public package's data is kept in the browser** (`src/lenses/spatial_keep.js`), by the digest the package itself
  states, so that playing it again, or opening it on a later day or release, fetches none of it. At most 768 MiB, or
  half the room the browser gives if that is less; the package least lately used goes first, whole, and never the one
  open. The reader holds every kept copy to its digest as it holds a fetched one, and its whole check at open is as it
  was. Given only on the site's public page: never on an unlisted page, a local page, the artifact's page or a release
  with no block. `keeps` and `kept` were in the reader's contract already; the page had not handed them on.
- **About says so, and forgets it.** On the public page alone About has a part, "Kept in this browser": what is kept
  and at most how much, how much is kept now, and a button that forgets it. A replay open at that moment goes on.
- **One link mended on the way**: the vesicle view's link to the catalysis run was formed as a bare query, which on a
  page with a base address leads into the release's folder. It is formed from the page's own address, and a row sweeps
  the sources for any other such form (none).
- **The server needs no change.** `/r/` is served already with a year's cache and as immutable. The example server's
  file has a comment and nothing more.

**How it was checked.**

- **The whole release check at `633c5d196`.** The Node release set: 1,231 rows, 1,230 passed, none failed, 1 not run (it
  needs a folder of a real run's output). The browser's release set: 128 of 129 scenarios, 3,671 of 3,672 checks. The
  one missed, in `cell-mouse` ("Colour to Status recolours the cell"), came while other work had the machine under a load
  of about 100 and the page's own font had not arrived; run again alone at the same head it passed 19 of 19, five times
  of five, and nothing here touches that view.
- **The site's own check** on a release staged twice from the branch's last commit, in a real browser: 274 of 274. It
  holds, each with its planted fault: every key answers at its store address and nowhere else; two stagings of one commit
  share every object; no data file is fetched twice in a visit; a second visit to a package fetches no data file; About's
  part, its button, and their absence on the unlisted page.
- **The wish itself, measured through the public address and its cache.** Two candidates were staged beside each other, the
  first from this branch before the nineteenth head was merged into it, the second from `633c5d196`; the public page
  was not moved. The first added 837 MB to the empty store, the second 15 files, 10.7 MB with their compressed copies,
  and every file that stood was left as it was.
  - One browser opened a play package on the first candidate and played it, then the same on the second. The second
    visit fetched 1.27 MB where a visitor who comes fresh fetches 35.0 MB: the page, its script, its scene and the list
    of packages, which had changed, and six of the package's documents, which had not (31 KB; below). No chunk, font,
    picture or library was fetched again, and all 345 reads the reader offered to the keep were found there.
  - A fresh browser on the second candidate had all 246 chunks, the script, the fonts and three.js from the network's
    cache; 0.36 MB came from the server itself, nearly all of it the scene.
- **The site's own check on both candidates where they are served from**, each with the other standing beside it: 272 of
  272 each, and the store as it was after both. (The two rows over 272 in the 274 above compare two stagings of one
  commit, which these are not.)

**What is not level, said plainly.**

- **A package's documents are fetched at each opening**, though they have not changed: the reader asks for every file of a
  package past the browser's cache, and only the chunks go through the keep. They are small (31 KB in the package
  measured), and changing it is the reader's matter, not this head's.
- **JSON files come from the server until the network's cache is told to hold them**: it holds scripts, chunks, fonts and
  pictures by itself, and JSON by a rule the site's owner sets. The addresses are ready for it.
- **A release staged before this head is not checked by this head's site check**: it is refused in words, and is checked
  by the check of the commit it was staged at.
- **Each tab keeps its own count of what is kept.** A second tab can let go of a package open in the first, which then
  fetches again; the counts agree again when a page is next loaded.
- **What is left in the store by releases that are gone stays there** until someone removes it by hand; `--store` lists it.

### The twenty-first head: two faults of the drawing mended, and less work at each frame, for the gate, 22 December 2026

One push on the twentieth head. The lead is asked for a gate and a merge, and for no decision. Thirty-two files change
beyond the twentieth head and this note, all under `visualizer/`, and no file the gate watches. Nothing of the engine's
data, the map, the Laws library or the contract changes. The stack's top before the note is `e49a0338d`; the commit over
it adds this note and nothing else.

A review of the viewer's drawing on 21 December, which changed nothing, found two faults and several costs. This head
mends the two faults and the costs that were small to mend. The rule of it: nothing a visitor sees changes but the speed,
except the two things named below.

**What it holds.**

- **Fault: each replay package opened and left kept 12 MB on the graphics card** (`src/core/environment.js`). Every view
  made its own surroundings for reflections and disposed of them in a way that frees nothing. There is now one of each for
  a renderer, shared by every view, and drawn again after a lost context. Left on the card after four visits to one
  package: 63, 75, 87 and 99 MB before, 63 MB each time now.
- **Fault: the protein search added a listener at each change of species and removed none** (`src/ui/atlas_nav.js`). There
  is one, for whichever search is shown.
- **What lies under the pointer** (`src/core/stage.js`). A hidden form is no longer asked for its triangles. A pick takes
  25 ms where it took 39 in the E. coli view, and 0.3 ms where it took 6.6 in the human one. The answer was the same at 345
  places in each of six views.
- **The field's volume** (`src/lenses/spatial_field_grid.js`). Each step of the march blended eight cells by hand; the card's
  own filter now does it in one read, where the card filters 32-bit values, the grid is drawn blended and every cell drawn
  has a value. Everywhere else the shader is the one that was, pixel for pixel. The slice, the probe, the level surface and
  every number are read from the cells themselves, as before. The finished draw of the full tank takes 11 ms where it took 17.
- **A replay playing beside a part's panel** (`src/ui/styles.js`, `src/lenses/spatial_card.js`). The panel's words were laid
  out twice at each change of one of them, and each new text in the card had the browser look through the whole card again.
  The layout of a frame takes about 1 ms where it took 4 to 6, and its style 0.2 ms where it took 3, in a run of 256 bodies.
- **A body model's words are written once** and kept until what they are written from changes: 0.5 ms where a refresh of
  its panel took 3.8.
- **Forms there only to be pressed are left out of each frame.** The picture is the same to the last byte, and the draw was
  not measurably faster.
- **Removed**: `src/standalone/laws-options/`, 435 lines, a staged comparison of layouts that nothing named.

**What a visitor could see.** The field's volume differs from the old shader's by the card's own rounding: never more than
2 levels of 255, and by 2 at no more than 73 of 5.2 million pixels in any of 13 views. In a replay's panel shorter than its
window, on a wide page, the faint strip that covers the scroll shade stands at the panel's foot, where it stood at the end
of the words.

**How it was checked.**

- **The whole release check at `e49a0338d`.** The Node release set: 1,234 rows, 1,233 passed, none failed, 1 not run (it
  needs a folder of a real run's output). The browser's release set: all 129 scenarios, 3,681 of 3,681 checks.
- **Each mend has a row with a planted fault that fails it**: the sharing taken out, a second listener added, every hidden form
  asked, the words kept past a change, the press-only forms drawn, missing values not looked for, the filter's half-cell
  offset dropped, the panel's rule given the other way, and a line of the card put in anew.
- `tests/cell-build/numbers.json` is written again: twelve lines say `visible=false` of the form a press on the chromatin
  meets. No place, count or colour in it changed.

**What is not level, said plainly.**

- **The times are medians on a shared machine**, each taken in turn with the old way in one page. Under a higher load both
  ways take longer, and the order stood at every load tried.
- **A package still holds the page for one to two seconds when it opens.** Most of it is the whole-cell form of a body model
  built from nothing at each opening, and near half of that is the strings of ribosomes. Found here, not mended.
- **With the card's table of values open, a longer layout of about 80 ms comes now and then** while a replay plays. Its cause
  is not found.
- **Small things stay on the card after a visit** until the browser clears them: about 10 KB of textures.

### The twenty-second head: a replay opens without holding the page, for the gate, 22 December 2026

One push on main at `2f2c701ac`. The lead is asked for a gate and a merge, and for no decision. Fourteen files change beyond
main and this note, all under `visualizer/`, and no file the gate watches. Nothing of the engine's data, the map, the
Laws library or the contract changes: the refresh waits for the lead's word. The stack's top before the note is
`38761d031`; the commit over it adds this note and nothing else.

**What it holds.**

- **A replay of many bodies no longer holds the page as it opens** (`src/lenses/parts/geometry.js`, `src/bodies/`,
  `src/lenses/spatial_body.js`). The whole cell of every form was built in one task at each opening: 1.3 to 1.9 s for
  demo-swimmers. Near half of it was three.js's tubes, for the strings of ribosomes, which make the path's cubic anew for each
  point. The viewer now writes the same tubes itself, a form's copies share what they have in common, and the forms are built one
  a task, shown together when the last is done. The longest task at an opening is now 181 to 204 ms.
- **The card's table of values** (`src/lenses/spatial_card.js`). Whenever a run stood still, all its rows were written and the
  whole table, one grid, was laid out again. It is now blocks one under another: 23 ms where it was 40 to 61, for a seek in a run
  of 256 bodies.
- **A run's file that gets no answer is asked for again** (`src/replay/source.js`), after 0.4 and 1.5 s, before its view gives
  up. Twice in four release checks one request the network dropped left a whole view empty. The shapes and the shelves were
  asked for so already. An answer, a missing file included, is taken at its word.
- **All a body model puts on the graphics card is let go** as its view is left: the 80 small things a visit left for the
  browser to clear (named in the twenty-first head's note) are none.

**What a visitor could see.** Nothing but the speed. The canvas at rest is the same byte for byte at the opening view and
five distances, in both themes, for the packages compared by their picture (demo-swimmers, demo-patch,
coupled-bioenergetic-swimmers and bodies-in-medium). demo-full-tank and the Scope view's cells were compared by what is
drawn: 6,112 objects, each with the same numbers. Every frame until the last form is built shows the bodies as before.

**How it was checked.**

- **The whole release check at `38761d031`.** The Node release set: 1,236 rows, 1,235 passed, none failed, 1 not run (it needs a
  folder of a real run's output). The browser's release set: all 129 scenarios, 3,681 of 3,681 checks.
- **An earlier run at `ff0d4a659`**, before the third item: 128 of 129 scenarios, every check that ran passed, and
  `tissue-sheet` stopped where a request to the check's own server was dropped. That is what the third item mends. It
  passed three times of three alone at that head.
- **The tubes and the spaced points equal three.js's to the bit**, over 6,000 random paths, and in a row of the tests. Each item
  has a row with a planted fault that fails it: all forms in one task, matrices made for every copy, three.js's tubes put back, the
  level a body asked for not kept, the old grid, no second asking, and each thing let go left out.

**What is not level, said plainly.**

- **demo-swimmers' longest task is now the one after its motors are read**, and demo-full-tank's is partly the reader's own check
  of what it holds, about 180 ms, in a file the gate watches. Neither is touched.
- **The table still takes about 23 ms at a seek**, for some 1,280 values written at once. Leaving rows off the screen out of
  the layout would shorten it, but the browser would guess their heights and the scroll place could move.
- **The times are of a shared machine**, each taken in turn with the old way.

### The twenty-third head: the engine and laws refresh at `d2118347b`, for the gate, 23 December 2026

One push on main at `d2118347b` (D541), the lead's one target commit. The lead is asked for a gate and a merge, and for no
decision. Thirty-five files change beyond main and this note, all under `visualizer/`, and no file the gate watches. The
stack's top before the note is `b942ac6be`; the commit over it adds this note and nothing else.

**What it holds.**

- **The made files, at that commit** (`data/engine/`, `data/laws/`, the map, the bench, the cards): 75 laws, six kinds, 40
  operators and 15 models as before; 23 pieces and 3 models stated; 189 claims of the Lean project, all proved, 184 checked and 5
  failed, from `lean/` at `15710639b`. The machines manifest is a third file beside the two, byte for byte the engine's. No page
  fetches it: one tool reads it.
- **The engine's declared machine is said, and what it is not** (D538, D539). `cells.machine.atp_synthase@1` has a part of its own
  on the map, "Declared machines", and a line on the bench's ATP synthase with its standing in the engine's words. Both say that
  it is landed and not qualified, that five of its six pieces run and its builders refuse the sixth, that its four preparations
  give only how many protons go with each ATP, and that FR-13's own machine, in three layers, is not built. The bench says that
  its drawing is not the engine's machine. A row holds these words to the manifest, with fifteen planted faults.
- **D540's three changes** are said at live motor control, the continuum grid, the exchange with the field, the sums of species, the
  replay recorder and the division into slots, with the limits the record keeps.
- **D541's standing.** The triangulated membrane model and the volume–surface exchange read landed, each with its older development
  record beside the landed one.
- **Older gaps.** Two operators had one bare sentence and now say what their decisions record, with no level where the standing record
  states none. Nine model cards had no link to the map; every model is now reached both ways. The test tiers' old counts are dated.
  Four links name the file that holds their decision.

**How it was checked.**

- **The whole release check at `2f01c5821`.** The Node release set: 1,237 rows, 1,236 passed, none failed, 1 not run (it needs a
  folder of a real run's output). The browser's release set: 128 of 129 scenarios, 3,682 of 3,683 checks, on a machine at a load
  of 30 to 45 from other work.
- **The one row that missed**, in `spatial-shapes`, read a chart before its lines were drawn. The scenario passed whole three times
  of three alone at the same commit, and nothing in this head touches what it reads. The check now waits for the lines, up to 20 s
  (`b942ac6be`, a check's tool only); a chart that never draws still fails it. It passed whole at that commit too, 74 of 74.
- **The engine's three files** are byte for byte the command's output at `d2118347b`, clean; every Lean result is held to the index
  character for character; the strict map build places all 365 engine files.

**What is not level, said plainly.**

- **No card for the machine in the Laws library yet.** The map and the bench tell of it.
- **On a phone, a chosen part's own name can lie under the top bar**: 22 of 135 parts, where it was 21 of 134. Not mended here.
- **One size bound was raised**: a card's detail measured 383,578 bytes against 383,000, since three links now give whole headings.
  The bound is 422,000, with the measure beside it.

**In the engine's own documents, for the lead** (read at `d2118347b`; nothing of it is mended in our words):

- FR-13's section still says that there is no model of an ATP synthase, and its row does not name D538.
- `LIVE_MOTOR_CONTROL_DESIGN.md` (lines 50 and 164) still says that the exchange stops on the step lattice only.
- FR-69's row in the feature table still reads "Logged".
- `moving_slot_division@1` gives D534 as its source, though its newest record is D540's.
- The machines manifest tells which piece the builders refuse only by the name of its role. A key for it would let a reader say it
  without knowing the machine.

### The twenty-fourth head: the Machines bench draws what were cards, 23 December 2026

One push over the twenty-third head. It needs a gate and a merge, and no decision. Everything is under `visualizer/`; no file the
gate watches changes, nothing of `src/`, and no engine file is read anew: the engine's data stays that of the twenty-third head.

**What it holds.**

- **Shapes where there were cards**, drawn and cards now, of each bench: planarian 73 and 0 (57 and 16 before), human 76 and 0
  (56 and 20), mouse 76 and 0 (27 and 49), fruit fly 73 and 0 (25 and 48), thale cress 39 and 5 (6 and 38), *M. pneumoniae* 10 and 1
  (2 and 9), JCVI-syn3A 8 and 1 (1 and 8). E. coli's, Physarum's and Haloferax's benches keep what they draw.
- **Every one is measured from an experimental structure of the Protein Data Bank** by the viewer's own tool, except the shelf's
  general figures. The species' own is taken where one can be measured. Else a relative's stands there, and the panel says so first,
  before any number: the entry, the organism, and that it is an approximation for the species. Sixteen units of the law inventory
  have no structure of their own protein; for those the panel begins "This is not a structure of ...", then says what stands there and
  why (`schema/MACHINE_CATALOGUE.md`).
- **A borrowed shape adds no claim.** It joins none of its chains to the species' proteins, makes no candidate a part, and changes
  nothing said of what Cells models or of any status. The builder refuses a relative's size for a machine that no protein of the
  species is named with.
- **Seven cards stay, each with its reason.** On the thale cress's bench the TOM complex, dynactin, axonemal dynein and myosin II have no
  protein of its own named with them, and cytoplasmic dynein has only light chains. The RNA degradosome of the two small
  bacteria has only enolase as a candidate, and the one piece in hand is of RNase E.
- **The planarian's shelf** draws its last four organelles: three at general figures from reviews, each said to be general and no
  measurement of a planarian, and the rhabdite at another planarian's length, its width said to be the picture's choice.
- **Faults mended on the way.** Thirty machines and units of one kind of chain were drawn half pale when chosen. Channels whose
  like chains give a sure axis lay on their side and now stand. On a 390 px phone a name lay over the human's Golgi, so no press reached
  it. A rounding difference sent a tray's last shape to a row of its own. A tray's corner flickered. E. coli's FtsH note said that no
  entry holds the part that cuts proteins; 7WI4 does.

**Who decided what.** The owner asked for the shapes still missing. The rules by which they were chosen are the viewer lane's, and the
files say so.

**How it was checked.**

- **The whole release check at `714ac313f`**, the stack's top before this note. The browser's release set: all 129 scenarios, 3,685 of
  3,685 checks, on the graphics card. The Node release set: 1,238 rows, 1,237 passed, none failed, 1 not run (it needs a folder of a
  real run's output).
- **Every shape is made again from its download**, byte for byte, by the contract's own call. That row now works four at a time and
  takes 4 minutes where it took 13.
- **Rows with planted faults** hold which entries are a species' own, that a relative joins no protein, the stand-ins' words, the seven
  cards' reasons, the full colour of a chosen channel, and that like-chained channels stand.

**What is not level, said plainly.**

- **A channel or carrier without a sure axis can still lie over**: the sodium and calcium channels of one long chain, and the carriers.
- **A tray's name can still cover small shapes** in the tray behind it on a phone, and one name does on the mouse's wide bench.
- **Published files are close to one ceiling**: 506 of the 511 that an artifact's version may hold. The live site has no such ceiling.
  The next shapes need fewer or larger packs.

### The twenty-fifth head: the shelves hold shapes, and three findings of a review mended, 23 December 2026

One push over the twenty-fourth head, with main at `a50fe0086` (D552) merged in. It needs a gate and a merge, and no decision. Everything
is under `visualizer/`; no file the gate watches changes, nothing of `src/`, and no engine file is read anew: the engine's data stays that
of the twenty-third head. The refresh at the lead's target, `a50fe0086`, is the next head but not this one.

**The three findings of 23 December**, forwarded by the lead. Each was found to be so, and each is mended.

- **Finding 9, what a browser keeps of replays could pass its bound.** Found again in two real tabs of one profile, by the review's own
  numbers: 16,000 bytes of files under a bound of 10,000, with a record that said 8,000. Every change of what is kept is now made alone,
  under one Web Lock that all the site's pages take, and begins by reading the records again. A file is counted before it is put; a
  package leaves the count only once its cache is gone. Where a browser has no Web Locks, nothing is kept. The first form's caches are
  let go at the first use. Files that arrive together share one turn, so the first visit to the largest public replay (246 files, 44 MB)
  takes about 0.9 s for keeping them where it took 0.8 s.
- **Finding 10, a borrowed size given before its species.** Wider than the three cards named: the vault on the mouse's and the
  planarian's benches, the panels of single parts, and the order of the facts on Physarum's and Haloferax's benches had it too. One row
  now reads every machine and every part on all ten benches, and fails for a bench of which it read none. The shelves got the same rule
  and a row of their own, in all six places where a size is read.
- **Finding 11, an error that stayed after a retry had worked.** The first try's words are cleared when the shape is found. The row goes
  through the page's own loader: one read refused, the next answered.

**The shelves behind the benches.**

- **Sixteen of eighteen flat cards are shapes now**, on the mouse's, fruit fly's, thale cress's, Physarum's and Haloferax's shelves.
  Two stay cards and say why: Physarum's slime vesicle and Haloferax's possible storage granule.
- **E. coli, *M. pneumoniae* and JCVI-syn3A have a shelf of cell structures**: a nucleoid, a flagellum and the layers of the envelope for
  E. coli, and the one membrane of each of the other two. The mouse, the fruit fly and thale cress have six organelles more between them.
- **Where a size comes from** is one rule for every shelf now (`schema/MACHINE_CATALOGUE.md`): the species' own cells; the same from a
  paper under a non-commercial licence, whose own number the page does not show; a close relative's; a general figure. A size that is
  not of the species' own cells says whose it is before any number. Until now a general figure that names no species stood on the
  human's shelf and, since the twenty-fourth head, the planarian's alone.
- **Nothing is said anew of what Cells models**, of any organelle or any species, and no status changes.

**Who decided what.** The owner asked for the shapes still missing, as near to scale as can be, and for the three bacteria's shelves.
What stands on them, and the rule for sizes, are the viewer lane's.

**How it was checked.**

- **The whole release check at `24843dd14`**, before this note and before main was merged in twice (`238d5e548`, then `a50fe0086`), which
  changes nothing under `visualizer/`. The browser's release set: all 129 scenarios, 3,709 of 3,709 checks, on the graphics card. The
  Node release set, run in three parts: 1,241 rows in 90 files, 1,240 passed, none failed, 1 not run (it needs a folder of a real run's
  output).
- **The rows that read the engine, again after the last merge.** Against the revision the page's data was read at (`d2118347b`): 387 of 388
  passed. Against the merged tree's own engine: 382 passed, none failed, 6 not run; five of those are builds that wait for the refresh.
- **The Node release set in one run needs more than 8 GB of memory at times**: held to 8 GB it was ended twice on a busy machine, and
  passed in parts. Its largest file, `tests/machine_gather.test.mjs`, takes 3.6 GB alone.
- **Every new quotation and number was looked up again in its paper's text**, and every new source's licence in Europe PMC's record and in
  the article itself, apart from the builder's own reading. All agreed.
- **The site's check on a preview staged at `2d644e0c8`**, from which this head differs under `visualizer/` in this note alone, on the
  graphics card: 272 of 272 passed, and the release, the store and the site's root were as before it. A first try, on a machine with
  many other jobs, had 6 rows late and 2 where a replay had not begun to play; it was stopped and does not count.
- **Two tabs on that preview** opened the same public replay at once, then another beside it: every data file of both was kept (192, then
  204), and the records' bytes were the files' bytes each time.
- **Two tabs in a real browser** for finding 9, before and after: over the bound in some rounds before, within it in every round after.

**What is not level, said plainly.**

- **Some sizes are weaker than others**, and their panels say how: the fruit fly's mitochondrion joins two papers; its Golgi and the
  mouse's are drawn at a limit their papers give, not a mean; E. coli's flagellum is half-way between two papers' widths that disagree;
  Physarum's vacuole is worked out from an area measured in *Dictyostelium*; the membrane on each side of the human's and the mouse's
  reticulum is the viewer's own addition.
- **On a phone, some names on a crowded plank stand well above their things**, joined to them by a short line.

### The twenty-sixth head: the engine and laws refresh at `a50fe0086`, 24 December 2026

One push over the twenty-fifth head, at the lead's one target commit, `a50fe0086` (D552). It needs a gate and a merge, and no decision.
Everything is under `visualizer/`; no file the gate watches changes.

**What it holds.**

- **The made files, at that commit** (`data/engine/`, `data/laws/`, the map, the bench, the cards): 75 laws, six kinds and 40 operators as
  before, 16 models where there were 15; 23 pieces and 4 models stated; two declared machines where there was one. The three exported files
  are byte for byte the engine's. The Lean project's 189 claims are read from `lean/` at `1ead1ea9a`: all proved, 184 checked, 5 failed; two
  of them changed, `moving-port-inventory` and `overlapping-field-exchange`.
- **Four new parts on the map**: the coupled membrane and transport model (D549), the fused CUDA back end and the hybrid CPU and GPU executor
  (D551), and recording and replay on the GPU (D552). The strict build places every engine file.
- **The second declared machine**, `cells.machine.bacterial_flagellar_motor@1` (D547), beside the first on the map and on the bench's
  flagellar motor: its form, the five pieces it runs on, what it leaves out, and that its four preparations give only the driving ion and the
  steps in a turn. No bench species' own motor is said to be modelled, and the chimera is said not to be *E. coli*'s own. FR-13's machine in
  three layers is still said not to be built. The bench's card counts the declared machines from the manifest.
- **What came to run on a GPU** (D550) is said at live motor control, the exchange with the field, the reactions and the transporter, each with
  its condition: XLA's deterministic flag, and refused without it. The cap of sixteen molecules on a side, the six new factors, the mended box
  contact (D546, D547) and the history after a division by hand (D548) are said where they belong. No speed from D551 or D552 is shown.

**How it was checked.**

- **The Node release set at `ab4f57e3f`**, in three parts: 1,241 rows in 90 files, 1,240 passed, none failed, 1 not run (it needs a folder of
  a real run's output). Five of the rows read the runs of 17 November's gap-junction experiment, which were packed into an archive on
  23 December: they were run on a copy unpacked for them (`EVIDENCE` names it), and without one they are passed over.
- **The Node release set again at `a466fd9ec`**, with main at `a6a014da0` (D553) merged in, which changes nothing under `visualizer/`: 1,242 rows, one
  more than before (the runner's, below), 1,241 passed, none failed, the same 1 not run. This head differs from that one in this paragraph alone.
- **The whole browser release set at `ab4f57e3f`**: 129 scenarios, 3,709 of 3,709 checks, all on the graphics card, in two runs. The first went
  without the packed gap-junction runs and the package of 256 bodies, so that eight scenarios checked nothing, three checked a part, and the
  set's own account of the spatial rows failed (19 rows lost). Those, and two more of the junctions, were run again with both at hand:
  286 of 286, no row lost.
- **What that showed is mended** (`5ea5b7218`, tools and a row only): the runner had counted the eight as passed, "0 of 0". A scenario that checks
  nothing is counted apart now, and what one passed over is printed under it. Whoever runs the set needs that archive's `viewer` folders of
  `dense-01`, `sheet-01`, `dev-06` and `fixture-02` unpacked, named by `EVIDENCE` and `GAP_FIXTURE`, and `CELLS_MEDIUM_256` for the 256 bodies.
- **Fifteen scenarios that read what changed**, first, on the graphics card: 431 of 431 checks. The new parts were looked at wide and on a
  phone; no text is smaller than it was.

**For the lead, in the engine's own record and documents** (read at `a50fe0086`; none of it is mended in our words):

- **The coupled membrane model is said two ways.** `standing.json` has it at `development`, "pending independent non-builder review and full
  engine gate"; D549 records an audit that approved it and a gate that passed. The map gives both, each with its source, and makes no verdict.
- The library's pages of `local_species_reactions@1` (a cap of 12), `continuum_field_exchange@1` and `ion_rotary_serial@1` (a GPU refused) are
  behind D550. The reactions' design note still refuses a side above 12 (its row R4).
- The scopes of the flagellar motor and of the field's exchange say "on CPU", where D550 admits a GPU under the flag.
- `docs/CURRENT_PLAN.md` still lists the coupled membrane as the next milestone; `docs/FEATURE_REQUESTS.md` stands at D542; `AGENTS.md`
  gives the tiers as 318, 204 and 96 files, where `tests/test_tiers.json` has 319, 216 and 112.

### The twenty-seventh head: quality levels for the picture, 24 December 2026

One push over the twenty-sixth head. It needs a gate and a merge, and no decision. Everything is under `visualizer/`; no file the gate
watches changes, and no made file of data does.

**What it holds.**

- **Three quality levels** for the Machines and Cell views: Standard, High and Film. Standard is the picture as it was, to the last
  number. The page begins there, looks at the machine once it is idle, and goes to High on any graphics card that serves; it goes on to Film
  by itself only where the card's own timer shows a frame at High in under 3.5 ms. It stays at Standard on a phone, in a browser without a
  graphics card, and where a program drives the browser, so that every check that stood goes on reading the picture it read.
- **What a level may change is surfaces, light and shadow, never what is said**: places, sizes, numbers of things, how clear a clear part is
  and what a colour stands for are the same at all three. On the shelves: light from one side, soft shadows, richer surfaces, rounder
  shapes, planks of a darker slate. In the Cell view: a faint haze with distance, a look and no model of a liquid, there alone; it is off
  while any flux, status colour or saved run shows, and the page says that it is scenery.
- **A switch, "Graphics"**, beside the look's: Auto, Standard, High, Film. In a window under 1600 by 900, or beside a panel, it folds into one
  button under the bar. What is chosen by hand holds, with a note where the picture moves slowly.
- **Slow is told by the card's own time for a frame** where the browser gives it, not by the time between frames alone, which a busy processor
  spoils.
- **An error thrown in a frame no longer stops the page's frames for good.**
- `docs/FLUX_AND_LOOK.md`, section 13, holds all of it with what was measured; `schema/MACHINE_SHAPES.md`, "Drawn finer", a finer grid of the
  machines' shapes, which is code only: no release carries one.

**Who decided what.** The owner asked that the page find a good graphics card and draw richer on it, with a quiet feeling of being in a liquid,
and approved the shelves as they stand in the preview for this build. The levels' parts and thresholds, and when the page takes Film by
itself, are the viewer lane's.

**How it was checked.**

- **The Node release set at `29b038afd`**, with main at `a8168eafd` (D555) merged in, from which this head differs in this note alone: 1,263 rows in 91 files, 1,262 passed, none failed,
  1 not run (it needs a folder of a real run's output). Five of them ran on an unpacked copy of the packed November runs, as for the last head.
- **The files of rows that read the engine, against that main's own engine** (the fixes of D554 and D555 in it), beside the revision the
  page's data was read at: 449 rows, 442 passed, none failed, 7 not run; five of those are builds that wait for the next refresh.
- **The whole browser release set at `5abefdbc6`**, from which this head differs in documents alone: 130 scenarios (`look-quality`
  is new, 26 rows), 3,735 of 3,735 checks, all on the graphics card, in seven runs. The run before it, at `0df637e78`, passed 128 of 130: the switch was too wide at 1280 by 720, covered the loupe's name
  with the way out of it, and reached over the strip of stages. That is mended, and a row holds it.
- **The site's check on a preview** staged at `5abefdbc6`: 272 of 272 passed, on the graphics card; the store and the site's root were as before it.
- **Looked at** in light and dark, at five window sizes, for four species, on the live preview too.

**What is not level, said plainly.**

- **In the Cell view the three levels hardly differ.** High adds the haze and finer pixels, Film more pixels still; none of the shelves' light,
  shadows or surfaces reaches the cell yet. The owner saw it on *E. coli* and the planarian. It is being looked into, for a later head.
- **No ordinary laptop has been measured.** The thresholds of the card's own time rest on one strong server card that ran at a tenth of its clock.
- **Film is only subtly better than High**, at two to four times the card's time.
- **At Standard, contact shade misses most of the opened nucleus's envelope**, and Standard's own look rule still goes by the time between frames.
  Both were so before and are left, for Standard is not to change.
- **No switch stands beside a panel in windows 761 to 1099 pixels wide**; closing the panel brings it back. At 960 by 700 with the strip of
  stages one name gives way to it.

### The twenty-eighth head: the Cell view above Standard, and Syn3A filled with its own proteins, 25 December 2026

One push over the twenty-seventh head. It needs a gate and a merge, and no decision. Everything is under `visualizer/`; no file the gate
watches changes. One made file of data does: `data/architecture/architecture.scene.json`, which carries the species' files, for Syn3A's.

**What it holds.**

- **The Cell view's High and Film are now plainly other pictures than Standard**, for all nine species and in both Sizes. At High: light from one side, soft
  shadows inside the cell, wet surfaces, a deeper ground. At Film the cell's inside is a clear gel besides: what lies deeper is seen through more of it.
  The same parts stand at the same places and sizes in the legend's colours; Standard is the same picture to the last number. All of it is scenery and
  the page says so. It comes off whole with "Colour: Status", while a flux or a saved run shows, and in a machine's closer view. The faint haze of the last head is gone from this view.
- **Syn3A, drawn to scale, is filled with its own proteins**, in the slice 10 nm deep under the cut that held grey marks: 2,106 of 302 kinds, each
  kind as many as its estimated copies put there (Breuer and others 2019, CC BY 4.0), sized from its length, coloured by its job, with a key, and a name under
  the pointer or a tap. The 71 ribosomes that the slice touches stand among them. Any species whose file names its proteins by kind gets this picture; the
  form is `cell.parts.proteins.kinds` (`schema/SPECIES_SHAPES.md`), made by the species' build tool from the table that was there, and the reader refuses a bad row.
- **What the page says of it**: that the copies are estimates; that 27 of the 455 kinds have none and are left out; that a protein is drawn as a plain globule,
  alone and placed by chance; and that the estimates of the ribosome's proteins (about 280 at the median) and the ribosomes counted (503 or 684) do not agree. No status is claimed for any protein.
- **A change of level no longer holds the page still**: what the next picture needs is made a little in each frame, while the picture that stands moves and answers. The
  longest stand at the first change to High, in a browser that composes its page on the card, is 0.24 s on the planarian and 0.15 s on *E. coli*, where the last head's was
  0.70 and 0.28. The better picture stands later for it: 3.8 s after the press on the planarian, where it was 2.4. (One run each, on a busy machine.)
- On a phone the notes written in the picture wrap where they were cut at the edge.
- `docs/FLUX_AND_LOOK.md`, section 13, holds the look with what was measured; `docs/SYN3A.md`, the counted slice.

**Who decided what.** The owner found the last head's levels too alike in this view, looked at trials on the live site, took the light and the clear gel, and had
two things left out: a crowd inside the cell and the cell's shadow on the ground. The owner asked for something of more scientific interest, looked at two trials of the counted
cell, and left the choice between them to the viewer lane, which took the slice of 10 nm. The colours, the jobs' grouping and the light's numbers are the lane's.

**How it was checked.**

- **The Node release set at `5377ab3e6`**, from which this head differs in this note alone: 1,268 rows in 91 files, 1,267 passed, none failed, 1 not run (it needs a folder of a real run's
  output). Five of them ran on an unpacked copy of the packed November runs, as for the last head.
- **The files of rows that read the engine, against main's own engine at `732ab41eb`** (D558), the two merged on trial: 449 rows, 442 passed, none failed, 7 not run; five of those are
  builds that wait for the next refresh. The page's data stays as read at `a50fe0086`.
- **The whole browser release set at the same commit**: 131 scenarios (`cell-proteins` is new), 3,776 of 3,777 checks, all on the graphics card. The one miss, "Colour to Status recolours the
  cell" in `input-cell`, passed in four runs of that scenario after it; the same row missed once in a run for the eighteenth head, and its cause is not known.
- **The site's check on a preview** staged at the same commit: 272 of 272 passed, on the graphics card; the store and the site's root were as before it.
- **Looked at** in light and dark, for all nine species, and for three of them on the live preview, where no change of level, colours or Sizes that was tried held the page longer than 0.2 s.

**What is not level, said plainly.**

- **The look costs the card about half as much again as before in this view**: *E. coli* 1.5 ms a frame at High and 3.4 at Film, on one strong server card near its full clock. No ordinary
  laptop has been measured. When the page takes Film by itself is as it was.
- **Above Standard, a change of species, or of Sizes in a large cell, still dresses the cell in one go**: 0.5 to 1.3 s were measured on a busy machine. The page's first picture at
  opening holds it some 2 s, as before this head.
- **The six job colours pass the palette's own limits with little to spare**, as tokens and as drawn; a protein seen through the clear membrane takes its tint.
- **What stands in the slice is one draw by lot** from an average cell's estimates. It is no snapshot of a cell and the page does not call it one.

### The twenty-ninth head: the engine and laws refresh at `3073b34e3`, 25 December 2026

One push over the twenty-eighth head, at the lead's one target commit, `3073b34e3` (D561). It needs a gate and a merge, and no decision. Everything is
under `visualizer/`; no file the gate watches changes.

**What it holds.**

- **The made files, at that commit** (`data/engine/`, `data/laws/`, the map, the bench, the cards): 75 laws, six kinds, 40 operators and 16 models as before; 24
  pieces stated where there were 23, and 4 models; three declared machines where there were two. The three exported files are byte for byte the engine's. Nothing under `lean/`
  changed, and the claims come out the same file.
- **The third declared machine**, `cells.machine.quinol_oxidase@1` (D561), beside the other two on the map, and on the bench's one oxidase of its kind, *E. coli*'s cytochrome bo3: its
  form, the four pieces it runs on, what it leaves out, and its four preparations. One of them is *E. coli*'s own cytochrome bo3, which gives the count of protons for each O2, 8, and
  nothing of its rates: the card says that the enzyme itself is not modelled. Complex IV takes its electrons from cytochrome c and gets no such line. It took a record and a line, and no code.
- **The coupled membrane model is said one way now**, landed, in two records (D549, D554), since D559 made the record level with the decisions.
- **Cell growth and the division into slots on a GPU** (D561), each with its condition: XLA's deterministic flag, and refused without it.
- **The fused CUDA back end's four optional additions** (D560), and what the outside reviews of 24 December mended in it, the hybrid executor, the recording, the reactions and the coupled
  membrane (D554 to D558). No time and no error from the decisions is shown.
- **One more part is tied to the engine's standing**, the shared-inventory reactions, which D559 began to state.
- FR-13's line on cytochrome bo3 keeps that FR-13's own machine of this kind is not on the engine's plan, and says beside it that the declared one is not such a machine.

**How it was checked.**

- **The Node release set at `980cbd04f`**, from which this head differs in this note alone: 1,268 rows in 91 files, 1,267 passed, none failed, 1 not run (it needs a folder of a real run's
  output). Five of them ran on an unpacked copy of the packed November runs, as for the last heads.
- **The files of rows that read the engine, against main's own engine at `de48f7246`** (D562), the two merged on trial: 449 rows, 442 passed, none failed, 7 not run.
- **The whole browser release set at the same commit**: 131 scenarios, 3,777 of 3,777 checks, all on the graphics card.
- **Looked at** wide and on a phone: the declared machines, the fused back end, the coupled membrane, the oxidase on *E. coli*'s bench and its law's card.

**For the lead, in the engine's own record and documents** (read at `3073b34e3`; none of it is mended in our words):

- **`standing.json` was written before D561.** `cell_growth@1` is "Landed on CPU"; `moving_slot_division@1` leaves out every device but the CPU, and its library page lists the others as refused; the
  composite model and `continuum_field_exchange@1` keep growth and division beside rotors on the CPU, and `local_species_reactions@1` the reactions beside the division. The map gives D561 and the
  record apart, each with its source.
- **One status of the map is no longer level with the record.** The map has `local_species_reactions@1` at "Registered pass or judgement", from 15 November, for the scope that was judged; the record
  says `landed`, with no pre-registered biological comparison yet, of the operator with its later forms. The panel shows both. It waits for the next review of the statuses, entry by entry.
- The oxidase's standing cites its design note, whose status line says "implemented on CPU" where its section says landed. `doc` is null for all three machines, though their pages exist.
- `AGENTS.md` gives tier 2 as 216 files in one place, where `tests/test_tiers.json` has 217. `docs/CURRENT_PLAN.md` and `docs/FEATURE_REQUESTS.md` stand at D556.
- **D562 is not in it.** It landed after the target and changes the fused CUDA back end alone; its words wait for the next refresh.

### The thirtieth head: no word of the page is seen under 12 px, 26 December 2026

One push over the twenty-ninth head. It needs a gate and a merge, and no decision. Everything is under `visualizer/`. One file the gate watches changes by one number,
`docs/spatial_replay_v2/PRODUCER_GUIDE.md`: the picture its chart example saves is 687 pixels tall, where it was 663. No made data changes.

**What it holds.**

- **The rule: no word of the page is seen under 12 px, in any view and any window** (`docs/FLUX_AND_LOOK.md`, section 14), after the owner's "The fonts are too small labels tiny". It is
  about the letters on the screen, after every scale they are drawn under. 113 sizes in 14 files were written under 12; several charts were drawn wider than the place that shows them, and seen smaller
  than they were written. A chart is now drawn as wide as its place, and drawn again when the window changes.
- **Two guards.** `tests/quality.test.mjs` reads every size written in `src/` and fails on one under 12, with 17 planted sizes. `tools/lib/seen_text.mjs` measures the page itself, and each family of views has
  its row in the browser's check, with two planted faults.
- **What is left out, and said there**: what is painted in the 3D scene itself, in the page as it ships the signs of charge along the cell's membrane, about 5 px tall on a phone.
- **What it costs.** A few names give way to larger ones (the human protein map at 1440 shows 47 of the names where it showed 49); the strip of life stages names only the stage shown on a window between 761
  and about 920 px; a chart's note may take one line more; a run's card on a phone ends above the timeline and scrolls inside.
- **Two faults on a phone's window mended beside it.** The words over a replay's picture that say its bodies' form is an illustration stood partly behind the second row of controls, at 740 px before this
  head and at 360 with the larger words: they are held under it. With a part's panel open the charts' controls ran on over the timeline, since the charts' workbench was made: its card scrolls. The old row had compared the card's box
  and not what stands out of it; the new one reads what is on top at the timeline's own place.
- **The tissue line and the tissue sheet zoom out no further than their whole picture**, after the owner's report that the two graphs under the line blend into each other. Their words and charts keep
  their size in pixels while the tissues shrink, so from further away they slid over one another; it was so before this head, and its wider chart made it a little worse. Where a window is too low or too narrow
  for the layout, the view still goes out as far as it takes to see all of it. The layout case of the tissue check reads every state zoomed out as well, with a planted fault.

**How it was checked.**

- **The Node release set at `ca23ff862`**, from which this head differs in this note alone: 1,269 rows in 91 files, 1,268 passed, none failed, 1 not run (it needs a folder of a real run's
  output). Five of them ran on an unpacked copy of the packed November runs, as for the last heads.
- **The files of rows that read the engine, against main's own engine at `9881b8944`** (D564), the two merged on trial: 449 rows, 442 passed, none failed, 7 not run.
- **The whole browser release set at `c9d59a62b`**: 131 scenarios, 3,897 of 3,897 checks, all on the graphics card. After it came the zoom's change alone (`src/lenses/tissue_line.js`, its case in
  `tools/check_tissue.mjs`, a sentence of the README). The 12 scenarios that `npm run select` names for that change were run again with it: 540 of 540 checks, on the graphics card; so were 27 others of the
  set, all passed. The whole set was not run a second time, the machine being busy.
- **The size as seen.** Over 112 states of the page at four widths, 24,260 of 221,701 pieces of text were under 12 px before, and none of 221,740 at `9ad634624`, before the two mends on a phone. In
  nine views opened narrow and made wide and narrow again, and the other way about, none (the same commit). And on the site as it would be served, staged from `b106ff3ff`: 40 pages at three
  widths, its nine packages and a run of each experiment among them, 23,414 pieces, none.
- **The site's check on the release staged from `ca23ff862`**: 272 of 272.
- **Looked at** wide and on a phone, before and after, side by side: the tissue line, a sweep, the charts' workbench, the proteins, the cell, the life stages, a sheet's cell.

**Not mended, and there before**: on a phone a package's card, opened, covers the timeline; a long legend, opened, covers nearly all of the illustration's words, which its own first lines say too; and in the GARD view at 960 by 700 "List" and
"About" stand outside the window; on a phone about 670 pixels tall or less the tissue sheet's cells are too small to see, its layout not fitting; and, tilted, the tissue sheet's names lie over one another.

### The thirty-first head: the Proteins tab drawn anew, 27 December 2026

One push over the thirtieth head. It needs a gate and a merge, and no decision. Everything is under `visualizer/`. No engine file, no law, no status and no count changes. Two sentences of made data
do (`data/proteins/overlay.json`, `data/site/about.json`): they said that every shape is schematic, and some no longer are.

**What it holds** (`docs/ATLAS_LOOK.md`, "The next level").

- **Cells' units stand in a cut membrane in published structures.** Each of the 28 units assigned in source wears a surface worked out from a Protein Data Bank entry, 16 of their own protein and 12 of its
  nearest relative; its panel names the entry, the organism and what of the sequence the entry lacks. The 4 candidates are clear schematics and the 16 generic laws grey ones, as their status says.
  `tools/shape_units.py` makes the surfaces, one file of 1.09 MB (393 kB as served), fetched only when a picture that wears them is opened.
- **Every protein of a species is a body of its own**, with the volume its length gives, on curved shelves that are pieces of the cell. A body's form is not the protein's own, and the page says so.
- **On those shelves a protein that would make a unit wears its unit's published shape** (the user, 26 December 2026), and the page says whose it is and that every protein listed with that unit is drawn the
  same. How it stands there is this lane's choice: in a blue ring, in an opening cut through its membrane, since most of a potassium channel lies below the outer face. From so far off that a shape is not
  drawn, its ring is filled.
- **What is chosen comes forward** in a piece of its own membrane, with a bar in nanometres and its family beside it. An address opens on any protein.
- **A shelf pressed in the strip at the right stands in the middle** (the user, 26 December 2026), **and level**, which is this lane's addition. It stood up to 222 pixels to one side, tilted by up to 15 degrees;
  now 0 and 0 for each of the human's shelves at four window sizes. The camera leans with the shelves' curve, and stands upright again in every other picture.
- **One shared file changes: `src/core/labels.js`**, which every view uses. Names are measured all at once, when the first size is needed, and no longer one by one as they are added: a view of some hundred names took half a second at it. The sizes
  are the same, and so is the rule by which a name gets its place.

**What it costs.** At Standard, 1440 by 900, the bound is 150 draws and 1.5 million triangles, and nothing is drawn while nothing moves. The whole stack: 39 draws and 270,000 triangles for the human, 37 and
446,000 for the frog. The open group with the most units in it: 124 and 771,000 for the human, 72 and 1,292,000 for the frog. The page's script grew by 122 kB (39 kB as
served). No shape is fetched for the shelves themselves.

**How it was checked.**

- **The Node release set at `810bbf60a`**, from which this head differs in two files of the browser's check, `tools/check_input.mjs` and `tools/check_look.mjs`, and in this note: 1,277 rows in 91 files, 1,276 passed, none failed, 1 not run (it needs a folder of a real run's
  output). Five of them ran on an unpacked copy of the packed November runs, as for the last heads. The five files of rows that read those two were run again at `ef27cb971`: 56 of 56.
- **The files of rows that read the engine, against main's own engine at `8329d73cd`** (D567), the two merged on trial: 454 rows, 447 passed, none failed, 7 not run.
- **The whole browser release set at `810bbf60a`**: 135 scenarios, 4,018 of 4,020 checks, 133 of the scenarios in one run on the graphics card. The two misses were the check's own. One row took the Proteins tab for a view
  without quality levels, which it has now. The other pressed a block of the Engine view where a neighbour's name can lie over it, and a name pressed selects what it names; it missed now and then on the public page
  too. Both rows are mended in `ef27cb971`, and the 15 scenarios that `npm run select` names for that change were run again there: 285 of 285, on the graphics card.
- **A shelf pressed, measured** before and after for each row of the strip at 1440 by 900, 1920 by 1080, 1024 by 768 and 390 by 844, also after the view was turned by hand; the check has a row for it, with a
  planted tilt.
- **Looked at**, light and dark, wide and on a phone: six species' shelves, open families and groups, close-ups of proteins in the membrane, inside, and of a side not known; a shelf dragged, zoomed and paged
  by keys; and the shapes' file refused, when the plain bodies stand and the page says so.

**Not mended, and there before**: what the thirtieth head's note lists; on a phone 390 pixels wide the ends of "A membrane, not told which" run slightly past the window's edge; in the Engine view a neighbour's name
can lie over a block, so that a press on the block's top chooses the neighbour (at 1280 by 800 "Checkpoints and files" over the energy check, in 30 of 30 openings); and the blue ball over a group that holds
proteins of Cells' units among others is explained by the legend's count alone, not in words.

### The thirty-second head: the sheet, an organ and a whole body at every level, 28 December 2026

One push over the thirty-first head. It needs a gate and a merge, and no decision. Everything is under `visualizer/`. No engine file, no law, no status and no count changes. Sentences of made data do: where the
page called what is drawn of an organ and a body an outline, it says shape, true of the figure and of its outline (the six species' files, their shapes, `data/species/overlay` and four builders).

**What it holds** (`docs/FLUX_AND_LOOK.md`, section 13), for the six species that have these levels: human, mouse, frog, planarian, fruit fly, thale cress.

- **The sheet of cells** has irregular cells among plain ones that fade out, and wears the cell's own light, shadows and surfaces at High and Film.
- **An organ and a body stand in clear glass**, the organ solid in it, at every level (the user, 27 December 2026). They are placeholders, as the outlines were, and the page says so. Their shapes are made from forms
  written in this lane (`data/species/bodies/`); no scan and no outside mesh is in them. The outline stands instead with "Colour: Status", a flux, a saved run, and where no file is carried.
- **A thin bar at the top right** says that something is waited for, after a quarter of a second. What a stop needs is fetched and made ahead.
- **A stop stands whole between the page's cards**, also with a panel open, where a body's head lay under a card before.
- **The wheel, a pinch and the keys lead to the cells**, and back out to the body's middle (the user, 28 December 2026: zooming in from the whole human ended in the middle of the body). They changed the distance alone, on main too, and the cells do not
  lie in the middle of an organ or a body. The flights between these stops keep the cells in the window as well. Other views, and species with no sheet, zoom as they did.
- **A graphics card that is lost and comes back** leaves no body, words or bar waiting.
- The single cell, the molecules and the bacteria are as they were at Standard.

**For your own tests.** `tests/lineage_engine.test.mjs` and `tests/adapt_assembly_run.test.mjs` fail on main on this machine since 27 December: the saved run's folder has become a link to another disk, and both compared its
path with the link's. Mended here (`tools/lib/saved_runs.mjs`).

**What it costs.** See the tables of section 13. From the cell to its sheet the picture stands still for less long than before; from the sheet to the organ a little longer at Standard and High. The page's own bound is set from 7.55 to 7.85 MB (it is 7.67).
Twelve files of shapes, 0.19 to 0.87 MB each as served, are the site's alone; a visit fetches one, when it is needed or the page is idle.

**Shared files it changes**, which other views use: `src/core/stage.js`, `controls.js` (the camera: the same for every other view), `making.js`, `busy.js`, `labels.js`, `quality.js` (and the new `waits.js`), `src/ui/viewer.js`, `styles.js`, `about.js`; in the tools `serve.mjs`, `stage_site.mjs`.
In the browser's check, `tools/check_look.mjs` reads the ground anew (deep under the sheet and the figures, pale under an outline), and the page's bound is raised.

**How it was checked.** The head is `841c5b543`; one paragraph of `docs/FLUX_AND_LOOK.md` and this note come after it.

- **The Node release set at `841c5b543`**: 1,286 rows in 93 files, 1,280 passed, none failed, 6 not run; five of those ran on an unpacked copy of the packed November runs and passed, and one needs a folder of a real run's output.
- **The files of rows that read the engine, against main's own engine at `e8cdce158`** (D579), merged on trial with this head: 454 rows, 447 passed, none failed, 7 not run.
- **The whole browser release set at `841c5b543`**: all 135 scenarios pass, 4,027 of 4,027 checks, drawn on the graphics card. 127 passed at their first run. The other eight missed rows that wait for time or a file to come, while browsers this lane had
  left running by mistake loaded the machine: three passed when run again, and the other five (the shelves' three window sizes, the units' picture, the Laws atlas on a phone) once those browsers were stopped. The flight up to the shelf then took 1.32 to 1.47 s, of 1.30 to 1.43 s planned.
- **The site's check on the release staged from `841c5b543`**: 272 of 272.
- **Looked at**: all six species at the three stops and three levels, light and some dark; an organ and a body with a panel open at 1100, 1280 and 1440 pixels at Standard, at 1280 at Film, and with "Colour: Status".

**Not mended**: at 1100 pixels with a panel open some words lie over an organ; on a phone a few of these words are left out where there is no room; two fields of the species' files (`note_at_um`, and `lift` at these stops) are no longer read.
