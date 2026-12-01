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

## What the questions rest on

Read from main `f7e841628`. Correct anything that is wrong.

- **Saved numbers are 64-bit.** Times and observations are `float64` throughout `src/cells/records`.
- **The run view's writer** (`cells.run_view@1`, `src/cells/records/run_view.py`) accepts
  `cells.model.resolved_pump_composite@1` over `cells.model.resolved_pump_tissue@3`, and `@3` alone. It refuses
  every other family.
- **The rotor** (FR-61, FR-62) is hosted by `cells.model.resolved_pump_tissue@3` through `cells.kind.transporter@1`,
  on the axis `cycle_rotor` (`src/cells/kinds/transporter.py`, `src/cells/laws/mechanics/overdamped_rotor.py`).
  - Saved: `rotor_angle_rad` (unwrapped, from 0 at the start), `rotor_dissipated_energy_pJ`,
    `rotor_external_work_pJ`, `rotor_population_energy_pJ`.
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

## The questions

### 1. The source contract

Do you agree the source contract as `SPECIFICATION.md` §5 to §11 has it? Which parts would you change?

Ten of the review's fixes touch it (A1, A2, A4, A5, A7, A8, A9, A10, A11 and A12), and so do the small rules the
builds had to settle (revisions 1.2 to 1.4: the last three sections of `AMENDMENTS.md`). One of them is a question for you: the three detail declarations of §10.3 have no place in the view yet (§5.4). `AMENDMENTS.md` gives each in a
paragraph and says where it stands in the text.

*Proposed:* agreed as written. Its readable text is written under `visualizer/schema/` in Milestone 0, and you
read it before it is frozen, as you did the first contract on 20 November.

> Answer:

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

> Answer:

### 3. Names

**a. The formats.** The specification names `cells.experiment_package@2`, `cells.run_view@2`,
`cells.source_arrays@2` and `cells.visualizer.replay@2`. The first replay path stays for sheets of cells until v2
can draw them (decision 1), so `cells.run_view@1` and `@2` are both written for a while, and `@2` does not hold
what `@1` holds (no sets, records or layers). `cells.source_arrays` has no `@1`.

*Proposed:* keep the specification's names. `@2` is where sheets end up, and one number for the family is easier to
say than four. If you would rather the spatial view had a name of its own until then, say which.

> Answer:

**b. Capabilities, event kinds and entity types** (gap 5).

*Proposed:* a capability is a schema word with a major, such as `rigid_pose@1`. An event kind and an entity type
are `<namespace>.<word>`, with `cells.` kept for the engine's own, so that a producer's kinds cannot collide with
them. The specification is written so (§6.1, §9.3).

> Answer:

**c. Visibility and licence.** The first contract has `visibility` and `licence` at the manifest's top, the names
you settled on 20 November. Revision 1.0 of the specification wrote `access.visibility` and `access.license`.

*Proposed:* keep the names of 20 November. Revision 1.1 is written so (§5.3).

> Answer:

**d. What v2 keeps of the first contract** (§5.3): `experiment.status`, `experiment.judgement` (`judged`,
`answer`, `summary`, `source`), `experiment.group` and `refused`. Are the names right?

> Answer:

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

> Answer:

### 5. Events of a kind

Should a kind state its scheduled controls for a view, as an operator states its events (gap 1's general fix)?
*Proposed for Milestone 0:* the recorder states them from the experiment's schedule, as in 4c, and the general fix
is yours to decide later.

> Answer:

### 6. Provenance

A source package points at the run's own provenance (the revision, the dirty diff, the frozen snapshot) and adds no
layer of its own. The digests in its array index are of data files only.

*Proposed:* a producer whose models are outside the checkout states their identities in the package's provenance
in its own words until the module system records them (gap 4); the validator holds only that the fields are there.

> Answer:

### 7. The manifest's writer

For the first contract you settled that a tool beside the run view's writer writes the manifest, called by each
driver at the end of its run. *Proposed:* the same for v2: the recorder's last step writes
`experiment_package.json` at the source level, from words the driver gives.

> Answer:

### 8. Schema files and fixtures

The conformance fixtures are not files in the repository: `visualizer/tools/make_replay_fixtures.py` writes them, the
same bytes each time, and `visualizer/tools/check_replay_package.py` checks a package. Both are Python on the
standard library alone. The schema files will live under `visualizer/schema/`.

*Proposed:* the recorder checks what it writes with checks of its own, and one engine test holds it to the viewer's
validator: it records a small run and runs `check_replay_package.py` on the result (specification §16.1). May an
engine test run a tool under `visualizer/tools/`? If not, where should the validator live so that both sides hold to
one copy?

> Answer:

### 9. The recorder's test

One test shows the recorder passive: Milestone 0's world run with and without it saves the same results. It runs a
world twice. Which tier, and is that cost acceptable? Its seconds are stated at landing.

> Answer:

### 10. Sheets, later

When v2 gains polygons and links (specification §4.2), the first replay path is retired. Would the engine's writer
then state a sheet in the v2 view from the declarations `cells.run_view@1` reads today? No answer is needed now.

> Answer:
