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

### Heads 2 to 31, 12 to 27 December 2026: landed

All are on main. Their notes are kept, word for word, in
[`history/FOR_THE_LEAD_heads_02_to_31.md`](history/FOR_THE_LEAD_heads_02_to_31.md).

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

### The thirty-third head: the same pictures with less work, 29 December 2026

One push over the thirty-second head. It needs a gate and a merge, and no decision. Everything is under `visualizer/`. No engine file, no law, no status, no count and no made data changes: the scene is the same file, byte for byte. The user asked for shorter
waits "with no drop in quality", so nothing here makes a picture simpler, and every picture was held against the one before it.

**What it holds** (`docs/FLUX_AND_LOOK.md`, section 13; `docs/HOSTING_AND_API.md`):

- **A surface is set up once, not in every picture.** The extra pictures behind the contact shade and the glow were drawn in a way that made three.js set every lit surface up anew each time (`src/core/passes.js`).
- **The Cell view builds the species asked for, and at first only the size shown.** The other of its two Sizes follows in the first second, a little in each frame. A press on Sizes before that no longer has to wait for a build that stops the page: the size shown stands and moves
  until the other is whole (`src/lenses/cell_sizes.js`, `cell.js`).
- **A change of species keeps the old picture until the new one is whole**, with its richer surfaces on, made a few milliseconds at a time (`src/lenses/cell_hold.js`). A touch ends the wait.
- **The site's page names its three large files at its start**, and its script is shortened. Licence words stay in it. The site's check and the browser's checks below read the script as visitors get it (`CELLS_PAGE_SCRIPT=served` gives a local page the same).
- **Two faults**: a page whose graphics card was lost as it opened stayed at Standard for that visit; the buffers of copied shapes were not let go when a view was left.
- **Tidy**: the check tools start their browser in one place (`tools/lib/browser_page.mjs`), some 670 lines fewer; the notes of heads 2 to 31 are moved word for word to `history/`; about 150 lines of code that nothing used are out.

**Shared files it changes**: `src/core/stage.js`, `passes.js`, `making.js`, `host.js`, `src/ui/viewer.js`; in the tools `lib/build_page.mjs`, `stage_site.mjs`, `lib/browser_page.mjs` and eighteen tools that use it. No file on the gate's watched list.

**How it was checked.** The head is `5eed5d103`; this note comes after it.

- **Pictures, against main at each of the three levels**: 112 views, 336 pictures, taken with the page held still. The 3D picture is the same in every pixel of all 336. The page's words around it differ in four, in ways in which main differs from itself. Presses on Sizes in the
  first moments, with what may follow them, 23 views at Film on this head (at Standard and High on the part's own branch): the 3D picture is the same; after a press and a turn at once one name stands over the cell, where main puts it beside the cell unless the turn comes first. The nine public replays at two moments each, staged release against staged release: the same.
- **The Node release set**: 1,292 rows in 93 files, 1,286 passed, none failed, 6 not run; five of those ran on an unpacked copy of the packed November runs and passed, and one needs a folder of a real run's output.
- **The files of rows that read the engine, against main's own engine at `97eba0c05`** (D583), merged on trial with this head: 455 rows, 448 passed, none failed, 7 not run.
- **The whole browser release set at `5eed5d103`**, on the script as visitors get it: all 135 scenarios pass at their first run, 4,027 of 4,027 checks, drawn on the graphics card.
- **The site's check on the release staged from `5eed5d103`**: 272 of 272.
- **Times**, the live version (v72) and the staged release in turn, on one graphics card with nothing else on it, middles, at a window of 1440 by 900. The first three rows are at Standard, where a page driven by a program stays. The slowest of the new was below the fastest of the old in every row but those marked = and the press counted from the press, which is longer.

| | Before | After |
| --- | --- | --- |
| First picture, the front page (7 openings each) | 2.36 s | 1.98 s |
| First picture, the human's cell (7) | 2.72 s | 1.96 s |
| The same on a line of 10 Mbit/s (5) | 4.83 s | 3.10 s |
| High stands whole on Auto, in a browser that does not say it is driven (7) | 8.78 s | 8.57 s |
| Sent for a first visit to the human's cell | 1,946 kB | 1,666 kB |
| Longest standstill at a change of species, High (four changes, 3 each) | 0.41 to 0.65 s | 0.11 to 0.22 s |
| The same at Film | 0.47 to 0.66 s | 0.13 to 0.23 s |
| A press on Sizes at rest, Standard and Film (4 each) = | 0.12 and 0.18 s | 0.12 and 0.18 s |
| A press on Sizes 1 s after the first picture, Standard and Film (8 each) = | 0.13 and 0.14 s | 0.13 and 0.13 s |
| A press on Sizes at the first picture, from the press (8 each) | 0.21 and 0.22 s | 0.67 and 0.67 s |
| The same, from the page's opening | 3.03 and 3.05 s | 2.74 and 2.73 s |

Two things are longer than before: the press at the very moment of the first picture, from the press (the page goes on moving meanwhile, and the new size is still there sooner from the page's opening, in every round); and the page's first words, by 0.07 s.

**Not gained**: a page opened at a tissue, an organ or a whole body, or on *E. coli* to scale, still builds both Sizes at once; two-sided glass is still set up twice in a picture, by three.js itself; one standstill of about 0.8 s on the way to High on Auto is as it was.

**Seen, and not of this head**: the page asks for its list of packages once, so a visitor whose one request is lost reads that the package cannot be read and has to load the page again. A Chrome that has just started drops what is under way about 4.3 s after its start, also on a blank page, which is
how it was seen. It is so on main too, and is for a later head.

### The thirty-fourth head: a replay's link opens though the list was lost, 29 December 2026

One small push over the thirty-third head. It needs a gate and a merge, and no decision. Everything is under `visualizer/`. No engine file, no law, no status, no count and no made data changes.

**The fault.** A site's page reads a package only once its release's list (`packages/index.json`) names it, and asked for that list once. Where that one request was lost, a replay's link ended in "The package cannot be read", and the visitor had to load the page again; the Experiments landing said that the list could not be read, for the page's life.

**What it holds.** The list is asked for through the waits a package's own files have had since 10 December (`src/lenses/spatial_fetch.js`; `VIEWER_AND_PACKAGER.md`, section 18.10): again after 1, 2 and 4 s, then at “Try again” or once the browser is online again. The card says so meanwhile, and so does the landing, which has waits of its own. A list that is not there, or is no list, still refuses at once; a package the list does not name is still refused unread. Unlisted pages read no list and are as they were.

**Files**: `src/ui/viewer.js` (`stagedOnly`, `pagePackagesRead`), `src/ui/landing.js` (`stagedSection`), `src/lenses/spatial_fetch.js` (a wait may name what it waits for); rows in `tests/spatial_keep.test.mjs`, `tests/spatial_fetch.test.mjs` and `tools/check_site.mjs`. No file on the gate's watched list.

**How it was checked.** The code head is `b8bda6995`; the commits after it change one row of the site's check, one row of the shelves' check and this note.

- **In a browser that drops the list's request on purpose**, staged releases side by side: with the request lost once, head 33 ends in "The package cannot be read" and this head asks again and opens; lost at every try, the card and the landing each offer “Try again”, which brings it. An ordinary opening asks for the list once, as before.
- **The Node release set**: 1,296 rows in 93 files (four new, with their planted faults), 1,290 passed, none failed, 6 not run, the same six as at head 33.
- **The site's check on the release staged from the code head**: 276 of 276, four rows more than at head 33: the list lost once, lost at every try on the card and on the landing, and the planted fault.
- **The files of rows that read the engine, against main's own engine at `8a1c1eb21`**, merged on trial with this head: 455 rows, 448 passed, none failed, 7 not run.
- **The whole browser release set at the code head**, on the script as visitors get it, drawn on the graphics card on a loaded machine: 132 of 135 scenarios at the first run, 4,023 of 4,026 checks. The other three:
  - The crowded protein shelves of two species: a Chrome that has just started drops what it is loading, the page asks again and gets it, and the shelves' check took the lost request's 0 bytes for the file's size. Head 33 failed the same row once in the runs beside this one. The row now takes the size of the request that arrived, and still counts every request by its name. Both passed after it.
  - The gathering of a family's machine: the page had not started within 20 seconds, with no error reported. It passed all four times it was run again. The cause is not established. What fits is the same drop by Chrome, of three.js or the page's script: with that one request lost on purpose the page stays empty and says nothing, in the check's own page and on the site. That is older than this head, and not mended here.
  - Found on the way, also older and not mended here: on the site the page's data file (`scene.json`) is asked for once, and when that request is lost the page says "The map's data could not be read" and stays so. Both are listed for the next head.

### The thirty-fifth head: a living cell, the frog's life, more machines and three.js 0.188, 30 December 2026

One push over the thirty-fourth head. It needs a gate and a merge, and no decision. Everything is under `visualizer/`. No engine file, no law, no status and no saved run changes; what the page says of the engine is as it was.

**The gate needs `npm ci` in `visualizer/`**: `package.json` and its lock now name three.js 0.188.0 (it was 0.170.0). `package.json` is on the watched list. With the old package in place the page refuses to be built, on purpose.

**What it holds**

- **three.js 0.188, in the light of its 0.170** (`docs/FLUX_AND_LOOK.md`, "Whose light it is"; `src/core/settled/`, with three.js's own licence beside it). The parts of 0.170 that decide the pictures are kept as they were, so that no view changed with the library.
- **Machines and shelves at High and Film ask far less of the card** (`src/core/fine_shade.js`, `shadow_patches.js`). A machine near by at Film, in a picture of 3,024 by 1,720, takes 3.7 ms of a server's card where it took 9.1; at High 1.6 where it took 3.1.
- **Machines**: 28 more shapes measured from Protein Data Bank entries, on eight benches (`data/catalogue/`). A machine that is pressed now stands in the middle of the room its card leaves.
- ***E. coli* to scale is filled with its own proteins by kind** (`docs/ECOLI.md`, "Its proteins, counted"): some 64,500 in the slab under the cut, from one paper's openly licensed copies per cell, set beside two others on the page. An address that opens it shows the cell first and its proteins after it.
- **The frog's life as one changing form** (`docs/XENOPUS.md`), from a Play on the frog's strip of stages. It is an illustration and says so on the picture; nothing of it is fetched or made before the press.
- **A living cell, only by `living=1` in the address** (`docs/FLUX_AND_LOOK.md`, "A living cell, by its address"): what is loose walks as heat drives it, at measured paces. It says on the page that it is an illustration and no run of Cells. Without the word the page is as it was.
- **Phones**: cards, panels, strips and the List keep clear of one another, of a phone's camera and of its foot line.

**Shared files it changes**: `src/three.js`, sixteen files of `src/core/` (`stage.js`, `passes.js`, `making.js` among them), `src/ui/viewer.js`, `styles.js`, `timeline.js`; in the tools `lib/build_page.mjs`, `lib/species.py`, `stage_site.mjs`, `serve.mjs` and most of the browser's checks.

**For the gate to know**

- `tools/check_look.mjs` reads the new contact shade's steps, and its rows on that shade changed with it. `tools/check_shelves.mjs` plants its late frame in another way: with 0.188 a frame that draws a shadow no longer uses up the count of the next one, so that the old plant changed nothing.
- `stage.settled` is false while anything is still waited for (it was true while proteins were on their way). Only the checks read it.
- The page's own bound in `tools/references/fetches.json` went from 7.85 to 9.17 MB, a tenth above the 8.34 MB measured, on purpose. A staged release holds 510 of at most 511 files.
- Three of its commits carry the name of a public human cell line, which the scan's "any commit" row counts (4): `1fb92738e`, in a cited paper's title, and `1bb7a221a` and `4a28e203f`, in a sentence on a cited paper's count. It stands in no line that the merge would add.

**How it was checked.** The code head is `5db049cca`; what comes after it is this note.

- **The whole browser release set at `33ed18f3b`**, on the script as visitors get it, all of it drawn on the graphics card of a loaded machine: 132 of 135 scenarios at the first run, 4,191 of 4,193 checks. The other three pass now:
  - The crowded shelves of two species: the row's planted fault no longer made a fault, since three.js 0.188 mended its cause (above). The real picture had passed. With the new plant both pass, 40 of 40.
  - The flux loop's page had not started within six minutes, with no error reported. It passed three times of three when run again. It waits for the view alone, before anything of this head could hold it. What fits is the drop by a Chrome that has just started, told of under the thirty-fourth head; it is not established, and not mended here.
- **After that head** five files changed: the frog's film (`life_play.js`: pressed before the page's own step up to High, it waits on its whole egg for it), two checks, and the words on the living cell in a comment and a document. The two scenarios of life stages ran again at the code head, 157 of 157, with two new rows; each was seen to fail on the code that had its fault.
- **The Node release set at `e336eb178`**: 1,322 rows in 94 files, 1,316 passed, none failed, 6 not run, the same six as at head 34. The 30 files that the change after it calls for, again at the code head: 599 rows, 593 passed, none failed, the same six not run.
- **The files of rows that read the engine, against main's own engine at `0e0912284`**, merged on trial with this head at `54a41df2e` (the frog's film, one check and words came after): 456 rows, 449 passed, none failed, 7 not run.
- **The site's check on the release staged from the code head**: 278 of 278, two rows more than at head 34.
- **Pictures against head 34, at Standard and at Film**, 87 views at each (50 of those at Standard at `e9b44acc2`, the others at the code head). Cells in both Sizes, their molecules, tissues, organs, whole bodies, Engine, Laws and Experiments have the same 3D picture to the pixel, but for one pixel off by 1 of 255 at Film, and one close-up of a machine off by at most 2 of 255 at Standard. What differs: *E. coli* to scale; the Machines tab; at Film the Proteins shelves, by the faster shade; the frog's strip of stages, which has its Play; and the buttons on the Laws page, which no longer lie over its line on how to zoom.
- **Presses against head 34 at Standard**: 960 places in each of 54 views of the cells, their molecules and the ways between them. Another thing is picked at 132 of 51,840, all of them in *E. coli* to scale. Against the lane's own state with the same proteins and three.js 0.170 none of 6,720 differs there.
- **Times**, head 34 and the code head in turn on one card of a busy machine, middles of 14 openings at a window of 1440 by 900: the page as it opens 3.28 and 3.08 s, *E. coli*'s cell 3.06 and 2.83 s: no slower, within what the rounds differ by.

**Not checked**: Safari and Firefox, a real phone, a slow line; and in a browser, the centring of a machine that is under the magnifier (a Node row holds it).

**For a later head**: `written()` in `src/lenses/shelves_view.js` moves three.js's count of frames on, which 0.188 no longer needs.

### The thirty-sixth head: the living cell travels, 31 December 2026

One push over the thirty-fifth head. It needs a gate and a merge, and no decision. Everything is under `visualizer/`. No engine file, no law, no status and no saved run changes; what the page says of the engine is as it was. `package.json` and its lock are as at head 35.

**What it holds**, all of it only by `living=1` in the address (`docs/FLUX_AND_LOOK.md`, "A living cell, by its address"); without the word the page is as it was.

- **Fuel and ions go through all of their rooms** in the schematic picture. Edges that were the picture's own choice had held the ions: a faster clock took them no farther.
- **A speed to choose**, in five steps from 20,000 to 40 times slowed, beside the motion's switch in the Scale card. The address keeps the one chosen. Each is the same walk at the same measured paces, on another clock; none faster is offered than the steps and walls were tried for.
- **One molecule can be followed.** A press on a loose one marks that very one: a ring, its way as a line that fades with age, and in its part's card how far it has gone and how much time went by in the cell. "Go with it" lets the eye follow it. The switch and the speed stand in that card too.

It is an illustration, no run of Cells, and says so on the page as before.

**Shared files it changes**: `src/ui/viewer.js` (a view is asked what a press meets, may keep Escape, and hears of the browser's back; the Scale card keeps the keyboard's place) and `src/ui/panel.js` (three lines: what a part's card says first). The rest is `src/lenses/cell*.js`, four files of rows and the document. One row's list of 2D canvases names a new one (`tests/painted_textures.test.mjs`).

**Two commits of code**: `ed44ecd94` (the ways, the speed, the one that is followed) and `61395cbe5` (five speeds in place of four, the fastest at 40 and not at 500, and the longer steps that takes). What comes after the second is this note and a sentence in the document.

**How it was checked.** "The step before" is `ed44ecd94`, "the head" is `61395cbe5`.

- **The Node release set at the head**: 1,326 rows in 94 files, 1,320 passed, none failed, 6 not run, the same six as at head 35. The new rows were each seen to fail with their fault planted.
- **The files of rows that read the engine, against main's own engine at `898e394fd`**, merged on trial with the head: 456 rows, 449 passed, none failed, 7 not run.
- **The browser scenarios the second commit calls for, at the head**: 35 of 35, 1,112 of 1,112 checks at the first run, on the script as visitors get it, drawn on the graphics card.
- **The whole browser release set** ran at a state before `ed44ecd94` that is not pushed (no speed in the molecule's card, a larger canvas for the line), on the script as visitors get it, drawn on the graphics card of a loaded machine: 134 of 135 scenarios at the first run. The other, the replay's fields, passed when run again, 87 of 87: its page had not started, as told of under the two heads before this one. It did not run whole again since: what changed after it is the lens's own files.
- **The site's check on the release staged from the head**: 278 of 278, as many rows as at head 35.
- **Without the word**: Of 174 pictures at Standard and Film at the head, 87 views at each, against head 35, none differs in its 3D picture; 144 are the same altogether, and in 30 the page's cards differ by the browser's rounding. At the state before `ed44ecd94` 960 places pressed in each of 54 views at Standard, against head 35: none of 51,840 picks another thing. What a press meets has not changed since.
- **With it and `still=1`**: no pixel of the 3D picture differs from the step before in 23 views.
- **How true the speeds are**, against finer steps at 15 to 60 pictures a second. In the human cell all kinds go as far at the stops to within some 3 % at all five speeds, also while the eye is on its way to one. Two do not: proteins close by the membrane at the normal speed, 5 % too far over four seconds; and the same proteins where the eye rests well outside the Molecules' stop, 0.6 to 0.7 of their way at the fastest. In the planarian and the fruit fly fuel and proteins to scale were tried at the fastest: within 3 %; the mouse's cell is drawn as the human's. **In thale cress, whose cytoplasm is a thin layer round its vacuole, fuel to scale goes some 10 % less far at the speed 200 and 10 to 13 % at 40** (2 % at 1,000); its proteins within 4 %.
- **Walls**: of some 98,000 steps of fuel and proteins looked at in the human cell and 700,000 in the other four species none leads through a sheet of the ER or the Golgi. One or two in a thousand of the fuel's to scale cut across the tip of an organelle.
- **What it costs the page**, in milliseconds of its own work a picture, One cell to scale, 500 at the step before against 40 now: 2.3 to 3.0 at 60 pictures a second and 3.5 to 5.7 at 30. The lane's own bar was one and a half times as much; at 30 a second the fastest is over it (1.63 times), and 200 is not. At Mitochondria 2.6 to 2.2. Normal costs less than it did (1.6 to 1.0). Opening takes no longer.
- **What following costs**: a marked molecule adds some 2 ms or less to the page's work and to the card's for a picture of Film, also with its longest line.

**Not checked**: Safari and Firefox, a real phone, a real dense screen; frame times in a browser that composes on the graphics card, for this machine's composes in software; and Auto's own step up to Film at the fastest speed, which this machine's card is too slow to take.

### The thirty-seventh head: a living cell's picture is drawn only where something moved, 1 January 2027

One push over the thirty-sixth head. It needs a gate and a merge, and no decision. Everything is under `visualizer/`. No engine file, no law, no status and no saved run changes. `package.json` and its lock are as at head 35.

**What it holds**, only by `living=1` in the address (`docs/FLUX_AND_LOOK.md`, "Only what moved is drawn anew"); without the word the page is as it was. While the eye rests, a picture is drawn into the one before it, in rectangles round the old and the new places of what moved. Everywhere else the canvas keeps what it holds. The picture is the same to the pixel; the graphics card draws less of it.

- **Whole is the rule.** All of it is drawn as soon as anything else is not as it was, where that cannot be told, and for the membranes' shimmer, at the latest every 80 to 250 ms by level and view. A computer that needs as long as that for one picture gains nothing.
- **Standard is always drawn whole.** Its membranes gleam, and no step of their shimmer is small enough to stand out.
- `partly=0` in the address draws every picture whole.

**Shared files it changes**: `src/core/stage.js`, `src/core/passes.js` and `src/ui/viewer.js` (one line: whether the canvas keeps its picture). New: `src/core/partly.js`. The rest is `src/lenses/cell*.js`, the document and two files of rows.

**The code is at `64f642b5c`**; what comes after it is this note.

**How it was checked**, at `64f642b5c` unless said otherwise.

- **The Node release set**: 1,327 rows in 94 files, 1,321 passed, none failed, 6 not run, the same six as at head 36.
- **The files of rows that read the engine, against main's own engine at `1e8646121`**, merged on trial with the head: 456 rows, 449 passed, none failed, 7 not run.
- **The whole browser release set**: 135 of 135 scenarios at the first run, 4,215 of 4,215 checks, on the script as visitors get it, drawn on the graphics card. None of them opens a living cell: that is held by the comparisons below.
- **The site's check on the release staged from it**: 278 of 278.
- **Without the word**: of 174 pictures at Standard and Film, against head 36, none differs in its 3D picture. 17 had to be taken again: 16 for saved runs that were not in the folder they were taken from; the other, a machine under the magnifier in *E. coli*, comes to rest in one of two pictures, at most 2 of 255 apart, and both heads give the same two.
- **With it, a partly drawn picture against the same moment drawn whole**: no pixel differs in 24 rows of 600 pictures (the three stops, both sizes, High and Film, one and two pixels of the screen to one of the page), at 43 other views (low, near, far, between the stops, inside the cell), and in the planarian, the fruit fly, thale cress and the mouse. These ran before the last commits of code, which change only when a whole picture comes.
- **Right after each thing a visitor can change** (size, colours, speed, motion, look, level, stop, another tab and back, a part chosen, a drag, the wheel): no pixel differs either, at the state before the last commit of code, which asks for a depth of 24 bits.
- **Faults planted in it** are caught, but for two: the tails of the lipids, whose heads lie over every pixel they open, and the contact shade's reach at Mitochondria to scale.
- **The shimmer's largest step** between two whole pictures: 4 of 255 in the views measured, 5 in a few values where a picture comes late.
- **The page's own time** for a picture, High, to scale: 0.5 ms more at most, by the middle of 250 pairs.

**What it gains is not shown yet.** The card's time for a partly drawn picture is between about a quarter and four fifths of a whole one's. But this machine's browser shows as many pictures a second with it as without, for it puts its page together in software. So no gain in pictures a second is claimed.

**Not checked**: Safari and Firefox, a real phone, a page the browser freezes, and frame times in a browser that puts its page together on the graphics card. After a lost graphics context the level falls to Standard, as it does at head 35.

### The thirty-eighth head: lighter pictures, replays that keep up, and one command for a release, 2 January 2027

One push over the thirty-seventh head. It needs a gate that reads the watched files below, and a merge; there is no decision to take. Everything is under `visualizer/`. No engine file, no law, no status and no saved run changes. `package.json` and its lock are as at head 35.

**Watched files**: `schema/SPATIAL_REPLAY.md` (one passage), `src/spatial/package.js`, `grid_reader.js`, `arrays.js`, `resolver.js` and `exchange_reader.js` (there a word in a comment alone); and `tests/spatial_replay.test.mjs`, whose rows now hold the order and the words of the check with four files on their way, in any order of arrival and with files changed, missing, short and long; the store's budget where a check ends, is stopped or fails with files still coming; and that a row read for the check is not read again for the picture. What they change:

- **Several files at once.** The whole check may have up to four data files on their way (`verify`'s `atOnce`; 1 unless the page asks). It takes them in the order it always did, so the codes, the words and their order are the same whichever file comes first: old and new reader were held against each other over five plans of faults in two packages, the answers coming in random order.
- **A kept file is hashed once.** A file the browser had kept was held to its digest by the resolver and then by the store again. The store now takes the resolver's word for those very bytes, once (`holdTo` in `arrays.js`). Their length is still checked, and a file that is fetched is hashed by the store as before.
- **Rows stay while there is room.** A field's rows that no row left to check needs were let go at once; they now stay while the store is within its budget, so that a page that comes to them finds them read.
- **The page has the thread between a track's arrays too**, and an array's chunks are joined once.
- **The contract's passage**, in "The reader's whole check": the store holds beyond its budget "only the run's other data files and the files of the rows it is reading" before; now "only the run's other data files, the files of the rows it is reading and, where the page lets it ask for several files at once, at most 16 MiB of those it reads next". And a row's files, before "letting go of them", now "stay while the store is within its budget, and past it they are let go".
- Gone, with no user left: `verifyGrids`, `gridRangesWrong` and `rowBytesOf` in `grid_reader.js`; `gridCheck` does the work.

**What else it holds.**

- **Replays.** A field's next saved rows are read before the playhead gets there. The whole cells are built in turns of 8 ms, and a run's check waits for them, ten seconds at most (`VIEWER_AND_PACKAGER.md`, section 18.29). Where the site says that there were too many requests, its word on how long to wait is kept, and the page goes on by itself.
- **Scope.** Less is kept on the graphics card; the view is come back to without the page standing still; `still=1` rests. In a cell drawn to scale the free ribosomes, until now cut away by a threshold, are seen (their ink 0.7, where it was 0.4), and other parts' dots step back where one is chosen and no longer vanish.
- **A slowness mended**: a thing lent as a prototype, to have a shader made ahead of time, made each later picture cost the page's script more (`likeness` in `src/core/making.js`). It is in the public page today.
- **One border** between the phone's page and the wide window's, 760 px, in `src/core/border.js`.
- **One command for a release**, `tools/release.mjs` (`check`, `stage`, `publish`, `back`; `HOSTING_AND_API.md`, section 10). A browser check makes the page's script once for a run. A release that is its candidate staged again is checked only in what is new. `artifacts.json` holds the public releases since v58.

**Shared files it changes**: in `src/core/`, `making.js`, `shadow.js`, `shadow_patches.js`, `key_shade.js`, `passes.js`, `uneven.js`, `look_trial.js`, `labels.js`, `settled/contact.js`; new, `border.js`. In `src/ui/`, for the border alone, `viewer.js`, `styles.js`, `about.js`, `atlas_nav.js`, `landing.js`, `protein_key.js`, `origin_styles.js` and `tissue_styles.js`.

**How it was checked.**

- **The Node release set**: 1,334 rows in 95 files, 1,328 passed, none failed, 6 not run, the same six as at head 37.
- **The files of rows that read the engine, against main's own engine at `97dbe70e0`**, merged on trial with the head: 458 rows, 451 passed, none failed, 7 not run, the same seven as at head 37.
- **The browser's release set and the site's check** run on this very commit, so their results cannot stand in it: they are in the message that hands the head over.
- **Pictures of Scope and Machines against the saved ones of the heads before**: of 174 at Standard and Film, 15 differ in the 3D picture. 14 are large cells drawn to scale, whose faint dots are now seen. The other is the machine under the magnifier in *E. coli*, which comes to rest in one of two pictures at most 2 of 255 apart; taken twice more from head 37 and from this head, all four are the same.
- **Replays against head 37**, nine views: the 3D scene is the same to the pixel in all nine. On the page as photographed, five of them differ in up to 383 pixels at the rounded corners of cards and buttons, by at most 5 of 255. What makes them differ was not found; painted afresh they are the same.
- **A package of 976 data files under the site's limit** of 600 requests a minute: one pause, two files refused, and the check done by itself after about 80 s.
- **Faults were planted** for each new row, and found.

**Times**, on this machine with other work on it, so only old beside new: the whole cells and the field of the two demonstrations are there no later than before, and the whole check ends sooner (7 s where it was 10 to 11 for the tank, 8 where it was 15 for the swimmers). A living human cell to scale at High costs the page's script and the card about a third less a picture.

**Not met**: the check and the building are to hold the page for 50 ms at most at a time. The longest stretch of the check is now 34 to 112 ms (130 to 488 before), of the building 58 to 112, once 184.

**Not checked**: a Mac, Safari and Firefox, a real phone. While a run's check waits out the site's count of requests, up to a minute, the card does not say so; only a package of more than some 600 files meets that.
