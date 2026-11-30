# Spatial replay v2: what the engine's lead is asked

From the visualizer lane, 30 November 2026. The owner decided that the source contract of v2 is agreed jointly with
the engine's lead, and that nothing under `src/cells` is written for it before the lead has said who writes it and
where (`DECISIONS.md`, decision 2). This note asks. It changes nothing in the engine.

**What v2 is, in short.** A run declares entities, coordinate frames, time streams and sampled tracks (a pose, an
unwrapped phase, a curve, a quantity), with its events, and saves them as a source package beside its own files. A
packager makes a play package of it, and the viewer replays it in three dimensions. The contract is
`SPECIFICATION.md` (§5 to §11) with the changes proposed in `AMENDMENTS.md`.

## What the questions rest on

Read from main `f7e841628`. Correct anything that is wrong.

- **Saved numbers are 64-bit.** Times and observations are `float64` throughout `src/cells/records`.
- **The run view's writer** (`cells.run_view@1`, `src/cells/records/run_view.py`) accepts
  `cells.model.resolved_pump_composite@1` over `cells.model.resolved_pump_tissue@3`, and `@3` alone. It refuses
  every other family.
- **The rotor** (FR-61, FR-62) is hosted by `cells.model.resolved_pump_tissue@3` through `cells.kind.transporter@1`,
  on the axis `cycle_rotor` (`src/cells/kinds/transporter.py`, `src/cells/laws/mechanics/overdamped_rotor.py`).
  - Saved: `rotor_angle_rad` (unwrapped, from 0 at the start, the mean over the entity's identical rotors),
    `rotor_dissipated_energy_pJ`, `rotor_external_work_pJ`, `rotor_population_energy_pJ`; read out:
    `rotor_speed_rad_s`, `rotor_population_torque_pN_nm`.
  - No rotor field declares an orientation, so nothing says which way a positive angle turns.
  - The external torque and the lock are controls. Controls are not saved: the schedule is in
    `experiment.rotor_controls` of `resolved_config.json`. Its breakpoints are step boundaries.
- **`validation/rotary_load`** writes its own JSON records and uses none of the four shared output paths. No view
  of a rotor world has been written.
- **Only operators declare events for a view** (`view_events`). A kind has no place for them, and a scheduled
  change of a control is an event nowhere.
- **`src/cells/records/relations.py`** is the nearest precedent: a writer beside a run's files, importing the
  standard library and NumPy only.
- **Pieces from outside the checkout** (D185) are designed and not built (`src/cells/modules/__init__.py`).
- **`docs/RUN_VIEW_DESIGN.md` §6** already foresees changing geometry as a record with `role: geometry` in an array
  file the view names.
- **D346** gives pieces `cells.<family>.<name>@major` and lets schema IDs keep their names. It does not speak of
  capability names or event kinds.

## The questions

Each has what the visualizer lane proposes. An answer of "as proposed" is enough.

### 1. The source contract

Do you agree the source contract as `SPECIFICATION.md` §5 to §11 has it, with amendments A1, A2, A4, A5, A7, A8,
A9, A10, A11 and A12? Which would you change?

*Proposed:* agreed as amended. Its readable text is written under `visualizer/schema/` in Milestone 0, and you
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
- A driver that uses none of the shared output paths can call it, and so can a producer whose models are not
  pieces of Cells.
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

**b. Capabilities, event kinds and entity types.** The specification writes capabilities as `rigid_pose@1`, an
event kind as `motor_direction_control`, and asks for a "namespaced" entity type.

*Proposed:* a capability is a schema word with a major, as written. An event kind and an entity type are
`<namespace>.<word>`, with `cells.` kept for the engine's own, so that a producer's kinds cannot collide with them.

> Answer:

**c. Visibility and licence.** The first contract has `visibility` and `licence` at the manifest's top, the names
you settled on 20 November. The specification writes `access.visibility` and `access.license`.

*Proposed:* keep the names of 20 November.

> Answer:

**d. What v2 keeps of the first contract** (amendment A11): `experiment.status`, `experiment.judgement`
(`judged`, `answer`, `summary`, `source`), `experiment.group` and `refused`. Are the names right?

> Answer:

### 4. Milestone 0's run

Every milestone names the engine models it runs. *Proposed:* one small development world of the rotor on
`cells.model.resolved_pump_tissue@3` with `cells.kind.transporter@1`: one free rotor (`count` 1) under an external
torque that is scheduled to reverse once and to stop once, and a second arm at twice the drag. It makes no claim
and is not `rotary-load-v1`.

- **a.** Is that the right model, and may its small driver live under `validation/`, run from a frozen snapshot?
  Or should it reuse a world of `validation/rotary_load`?
- **b.** Which way does a positive `rotor_angle_rad` turn: about which axis, seen from where? The package must
  state it (amendment A5) and the viewer does not guess. If the model fixes no direction, the package says the
  direction drawn is a convention of the picture.
- **c.** The torque is not saved. The package would give each scheduled change as an exact event of origin
  "prescribed", read from `experiment.rotor_controls`. Is that the right source for it?
- **d.** The closure fix that D453 rules had not landed at `f7e841628`. Does it change what a free rotor under an
  external torque saves? If it does, the fixture waits for it.
- **e.** The rotor model has no geometry: where a shaft sits and what it looks like are not states of the model.
  The package would declare the angle and the energies as simulated and the shapes as illustration. Agreed?

> Answer:

### 5. Events of a kind

A scheduled change of a control is stated by nothing today. *Proposed for Milestone 0:* the recorder states it from
the experiment's schedule, as in 4c. Whether a kind should declare its own events, as an operator does, is yours
to decide later.

> Answer:

### 6. Provenance

A source package points at the run's own provenance (the revision, the dirty diff, the frozen snapshot) and adds no
layer of its own. The digests in its array index are of data files only.

*Proposed:* a producer whose models are outside the checkout states their identities in the package's provenance
in its own words until the module system records them (D185); the validator holds only that the fields are there.

> Answer:

### 7. The manifest's writer

For the first contract you settled that a tool beside the run view's writer writes the manifest, called by each
driver at the end of its run. *Proposed:* the same for v2: the recorder's last step writes
`experiment_package.json` at the source level, from words the driver gives.

> Answer:

### 8. Schema files and fixtures

*Proposed:* the schema files and the conformance fixtures live under `visualizer/schema/` and `visualizer/tests/`.
The recorder checks what it writes with checks of its own, and one engine test holds it to the same fixtures
(amendment A10). May an engine test read fixtures under `visualizer/`?

> Answer:

### 9. The recorder's test

One test shows the recorder passive: Milestone 0's world run with and without it saves the same results. It runs a
world twice. Which tier, and is that cost acceptable? Its seconds are stated at landing.

> Answer:

### 10. Sheets, later

When v2 gains polygons and links (amendment A12), the first replay path is retired. Would the engine's writer then
state a sheet in the v2 view from the declarations `cells.run_view@1` reads today? No answer is needed now.

> Answer:
