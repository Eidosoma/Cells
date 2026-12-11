# Cells Spatial Replay v2
## Implementation specification for future biological experiments

**Document revision:** 2.0  
**Date:** 2026-12-10  
**Audience:** Cells visualization agent, Cells engine lead, and experiment-lane producers  
**Decision:** Extend the existing Cells experiment, run-view, and browser-replay architecture (Option A).  
**Scope:** Runs with a physical clock, from future experiments only. The new pipeline has no v1 compatibility, migration, or historical replay requirement. The first replay path stays in the viewer, unchanged, for sheets of cells until v2 can draw them (section 4.2).  
**Status:** Implementation specification reflecting the owner's decisions (`DECISIONS.md`). Revision 1.1 has the review's fixes written into the text, revisions 1.2 to 1.4 what building it settled, revision 1.5 the Cells engine lead's answers of 1 December 2026, and revision 1.6 what writing the contract's text against the two validators found; `AMENDMENTS.md` lists each one and where it now stands. The lead agreed sections 5 to 11, the source contract, and the names of the formats, capabilities, event kinds, and manifest fields, at revision 1.5 (`FOR_THE_LEAD.md`). The lead agreed revision 1.6 as written, for freeze, on 1 December 2026, naming the contract's text at `e1842a1e9:visualizer/schema/SPATIAL_REPLAY.md` (D456 in `docs/DECISIONS.md` on main). The contract was frozen at that revision, and Milestone 0's engine files landed on main on 2 December 2026 (D458 there). `MILESTONE_0.md` says where the build stands. Revision 1.7, of 7 December 2026, is revision 1.6 with what the lead promoted that day written in: surfaces of polygons with quantities on their faces and vertices, six more forms of a shape and a shape seen through, a quantity's members, and junctions (`SURFACES.md`, `SHAPES.md`; sections 4.2, 5.6, 5.7, 6.3, 8.1, 8.3 to 8.5, 10.1, 11.2, 12.6 and 13). It adds to revision 1.6 and takes nothing from it; `AMENDMENTS.md` lists what it settled, and what it holds that revision 1.6 passed over. The lead landed it on main on 8 December 2026, with recorder 0.3.0 (D484 there: merge `076fda0bb`, tag `spatial-replay-recorder-0.3.0-landed-2026-12-08`). The version identifiers and field names below are the v2 contract to implement and keep consistent across producers and the viewer. Revision 2.0 takes the new major version once (section 5.1: the formats `@3` and `schema_version` `3.0.0`). It adds comparisons and parameters (sections 5.3 and 13.1); fields given by a rule or on a grid, and an exchange between bodies and a field (section 8.4); each chunk's least and most, no map of an entity axis, and bricks (section 11.2); populations, a large sheet and summaries (sections 6.1, 6.2 and 8.3); body models and what models a part (sections 8.1 and 10.3); and a document of hints on how a package is first shown (sections 5.3 and 13.1). It was drafted on the viewer lane's branch and is promoted over revision 1.7, with every choice of its building that had been open answered by the lead on 10 December 2026 (`FOR_THE_LEAD.md`). `AMENDMENTS.md` lists what each step changed and where it stands.

## 1. Goal and delivery boundary

A researcher must be able to open a saved Cells experiment, play and scrub its computed behavior in the existing 3D visualizer, inspect physical quantities, and compare experiment arms. Every scientifically meaningful motion or change must come from recorded simulation state, a declared reconstruction of that state, a declared experimental input, or a clearly identified empirical component.

The first release covers rigid bodies, rotating parts, curves, and the quantities recorded on them (section 4.1). The architecture must also accommodate, without replacing its basic contract:

- Populations of cells moving, dividing, and interacting within an anatomical context.
- Membranes, vesicles, filaments, and biological transport networks.
- Much later, a whole organ represented through deforming tissue, electrical activity, mechanical quantities, and fluid domains.

These are architecture targets. This specification does not request a simulator of any of them, or new biological physics, from the visualization agent. A visible anatomical structure does not imply it was simulated. Placing two models in the same scene does not imply physical coupling between them.

The first delivery is saved playback. A physical parameter change creates a new simulation result; camera movement, playback speed, colors, and drawing detail change only the presentation. Live simulation control, restart-from-viewer, and continuous streaming are later work.

v2 is for runs with a physical clock: every time in it is in seconds. A run that counts steps or events and has no physical time keeps its own contract (`visualizer/schema/ASSEMBLY_RUN.md`) until a capability for a counted time base is asked for.

### 1.1 Owner decisions that govern this work

1. Reuse and evolve the existing Cells visualizer and experiment infrastructure.
2. Define one general scientific spatial contract; do not create an animation format for one organism.
3. Add recording to newly designed experiments before they run.
4. Do not convert previous reports, regenerate old experiments, write v1-to-v2 adapters, or require the new viewer to load v1 packages.
5. Preserve scientific state independently of presentation.
6. Provide a source package and a portable play package, with one shared semantic model.
7. Make the source contract jointly agreed with the Cells engine lead; the visualization agent owns its implementation in the viewer and packager.
8. Keep the first implementation small enough to exercise with fresh physical runs. Reserve later capabilities explicitly.
9. The first replay path (`cells.run_view@1`, `cells.visualizer.replay@1`) stays in the viewer, unchanged, and goes on playing sheets of cells. The v2 reader, packager, and view are new modules beside it. v2 gains sheet geometry as its first capability after Milestone 1; the first path is retired when v2 draws sheets.
10. Nothing under `src/cells` is written for v2 before the engine lead has said who writes it and where it lives. The lead has said (1 December 2026): the visualizer lane drafts one passive module, `src/cells/records/spatial_replay.py`, and the lead reviews and lands it. The owner agreed to that the same day.
11. Milestone 0's real run is the engine's overdamped rotor, as a development run with no claim. Poses, headings, positions, curves, and material frames are implemented in the first release and proven by synthetic fixtures until a producer supplies real runs of them.
12. A package marked private is played through the local server only. Staging refuses a package that is private or states no licence.

Existing frozen evidence is outside the implementation's mutation scope. No historical data deletion is requested.

### 1.2 Normative language

**MUST** is required for conformance. **SHOULD** is the default unless the implementation documents a concrete reason. **MAY** is optional. A reserved capability is not implemented merely because its name appears here.

### 1.3 Definition of a successful first useful release

A newly designed experiment produces a v2 source package during its normal run. A shared packager builds a portable play package. The existing Cells visualizer opens it without the producer's own code or checkout, displays supported spatial behavior, and exposes its physical quantities and model limitations.

At a given physical time, pause, seek, step, and playback must produce the same scene state within the declared representation tolerance.

## 2. Starting point and implementation seams

The reviewed baseline is Cells `bfea75661e0abcb3e5ebcd73da1dfa6eb5b6a0fb`, reviewed on 30 November 2026; revision 1.1 was checked against `f7e841628`. It identifies the inspected architecture; future runs record the versions they actually use.

The current project already has scientific recording, `cells.run_view@1`, `cells.experiment_package@1`, `cells.visualizer.replay@1`, a Three.js viewer, a common player, and quantity/source inspection. Its general experiment path is centered on 2D cell-sheet geometry and selected fields. The new spatial path must not carry those assumptions. The first path keeps them, for sheets of cells, until the sheet capability of section 4.2 replaces it.

The first path's files are not rewritten (decision 9 of section 1.1). Each v2 part is a new module beside the file that does the same work today.

| Existing location | It stays for | The v2 part beside it |
| --- | --- | --- |
| `src/cells/records/run_view.py` and model/operator declarations | The first path's run view | A recorder for semantic view declarations and samples (section 3.2), for arbitrary declared entities instead of a tissue-family assumption. It is `src/cells/records/spatial_replay.py`, drafted by the visualizer lane and landed by the lead (section 1.1, item 10) |
| `visualizer/tools/adapt_run.py` | The first path's runs | A new packager: generic source-to-play packaging from declared tracks; no experiment-name switches or biological simulation |
| `visualizer/schema/` | The first path's contracts | v2 JSON Schemas, readable contracts, capability registry, and small conformance fixtures |
| `visualizer/src/replay/run.js` | The first path's runs | A new reader: typed records, per-stream sampling, validity, segments, and float64 time |
| `visualizer/src/replay/source.js` | The first path's loading | In the new reader: resource resolution, binary loading, time-chunk indexing, cancellation, and bounded cache |
| `visualizer/src/replay/player.js` | Both paths | One physical playhead; playback speed, pause, seek, and stepping |
| `visualizer/src/lenses/replay.js` | Sheets of cells | A new spatial view that shares the experiment UI |
| `visualizer/src/layers/machine_motion.js` | The illustrated machines | Reuse fast-rotation drawing policy; drive experiment geometry from recorded phase |
| Existing machine geometry modules | The illustrated machines | Reusable appearance where dimensions and provenance match the run |

The current illustrative motor path integrates a literature-based rate against wall time. A v2 replay MUST evaluate recorded motion from physical replay time. It MUST NOT use that illustrative integration as the experiment's motion.

The current field whitelist, 2D fallback layout, float32 time, and fixed 0.5 ms lookup tolerance are not part of v2. Unsupported required spatial data must be reported explicitly.

## 3. Architecture and ownership

### 3.1 The three layers

| Layer | Owner | Content |
| --- | --- | --- |
| Scientific source | Engine/lane producer | Recorded state, diagnostics, model inputs, identities, events, provenance, numerical/scientific results |
| Portable play package | Shared Cells packager | The same semantic data in browser-readable resources, declared reconstructions, optional rendering assets, and recorded export reductions |
| Presentation | Cells visualizer | Cameras, colors, overlays, picking, display magnification, trails, annotations, and rendering LOD |

The producer computes physics. A producer-side reconstruction can recover geometry from reduced physical state. The packager validates and repacks declared data. The viewer samples and draws supported representations.

A replay package MUST NOT contain executable Python/JavaScript/WASM for an arbitrary lane. A new reconstruction must be implemented as reviewed producer code or a named, versioned supported adapter. For the first release, producers SHOULD export evaluated geometry so the viewer needs no lane-specific physical reconstruction.

Examples:

- Recovering a body pose from the same solution the solver used is a physical reconstruction.
- Constructing a tube mesh around an exported centerline is rendering.
- Integrating a torque law in the browser to manufacture missing shaft phase is new simulation and is outside playback.
- Giving a heading-only cell an asymmetric texture that appears to measure its roll is unsupported presentation.

### 3.2 Producer interface

Provide a small Python-facing API for:

1. Declaring run metadata, capabilities, entities, frames, domains, quantities, and streams.
2. Recording samples and events during execution.
3. Recording source-specific reconstructions and their dependencies.
4. Finalizing the source package, including completion and validity status.

The first recorder is handed a run's arrays whole, on the host, after the run. Recording while a run executes is reserved for runs too long to hold whole.

The producer interface MUST support a producer's own providers without importing that producer's code into the browser. A provider can map its own state into the shared contract. It need not belong to the current tissue model family.

The interface is handed arrays and declarations and depends on no model registry. A driver that writes its own outputs can call it, and so can a producer whose models are not pieces of Cells. It checks what it writes and refuses to finalize a package that breaks the contract. The check is the contract's one Python validator, a module on the standard library alone. It is `src/cells/records/spatial_replay_validate.py`, with its name table `src/cells/records/spatial_replay_contract.py`. The recorder and the engine's tests import it, and the viewer's tool `visualizer/tools/check_replay_package.py` is a command line over it.

The recorder MUST be passive: it must not consume the simulation's random stream, modify state, alter event ordering, change tolerances, or select a different physics path. Any extra diagnostic that affects solver state belongs in the model, not the recorder.

### 3.3 Source-to-play transformation

The packager MUST:

- Validate the source's semantics and references before packaging.
- Preserve run/entity/quantity/event IDs and meanings.
- Resolve declared unit conversions and coordinate normalization once.
- Record any sampling reduction, numeric conversion, filtering, or geometric simplification, as an entry of the play view's `detail.recording_reduction` with `stage: "packaging"` (section 10.3). It changes no entry of the source.
- Produce independently seekable resources.
- Preserve scientific validity and experiment status.
- Emit a machine-readable packaging report with omissions and errors.
- Leave nothing behind when it fails. It builds beside its destination and puts the package in place only when its own check of it passes.

It MUST NOT fit a new motion law, invent coordinates, fill unrecorded chemistry, or choose a more convincing trajectory.

A source and play package may contain different amounts of data. Every delivered channel must identify its source channel and the transformation used. Original scientific evidence remains authoritative.

## 4. Scope and capability plan

### 4.1 Implement in the first release

The first release MUST define, validate, and support:

- Stable entity IDs, semantic entity groups, and lifetimes.
- A static-parent hierarchy of rigid coordinate frames.
- Static capsules, spheres, markers, axes, and polylines/tubes.
- Recorded rigid poses, position tracks, and explicitly heading-only glyphs.
- Recorded unwrapped phase and a rotor/phase attachment.
- Recorded fixed-connectivity curves; optional material-frame orientations when supplied.
- Scalar, categorical, and vector quantities on entities or curve samples.
- Multiple physical time streams.
- Exact and interval-timed event records.
- Missing/invalid data and explicit incomplete-run handling.
- Local-folder and static-HTTP play-package loading.
- Typed binary arrays, indexed time chunks, and bounded loading.
- Shared timeline, selection, quantitative inspection, linked plots, and two-arm comparison.
- Scientific origin, model approximation, export reduction, and rendering-detail metadata.

An individual producer implements only the capabilities its experiment needs. An experiment of a rotating part alone does not need a body trajectory. A scalar-only experiment can open as a trace view with an honest static context, without claiming a spatial trajectory.

### 4.2 Define extension seams now; implement when a fresh experiment needs them

| Capability family | Required semantic preparation | Later implementation |
| --- | --- | --- |
| Sheets of cells | Static polygons for a set of entities, and links between pairs of entities, as `cells.run_view@1` states them today | Specified and built at revision 1.7: a surface whose faces are entities (`sheet_geometry@1`, sections 8.3 to 8.5), and junctions between pairs of entities (`junctions@1`, section 6.3). A large sheet is stated through populations: a surface's faces as the members of one, and its junctions as a population that joins it (section 8.3). The first replay path is retired after v2 draws sheets, by a decision of its own |
| Deforming surfaces | Domain, reference geometry, current geometry, vertex association, topology epoch | In part at revision 1.7: a surface whose vertices move within a topology epoch, with quantities on its faces and vertices (`sheet_geometry@1`, `surface_quantity@1`). A reference geometry and a mapping from it are later |
| Regular-grid fields | Shape, spacing/origin or explicit coordinates, field basis, association, units | Specified and built at revision 2.0: a field given by a rule (`field_rule@1`) or on a regular grid of cells or of nodes (`field_grid@1`), its samples on one track, with the packager's coarser levels and bricks (sections 8.4 and 11.2); drawn as a slice, a see-through volume and a level surface. A vector field (`field_vector@1`) and streamlines are later |
| Unstructured fields | Mesh type, connectivity, node/element association, reference/current configuration | Tissue/organ finite-element and fluid rendering |
| Biological population changes | Stable IDs, lifetimes, lineage and event vocabulary | Specified and built at revision 2.0: a population (`populations@1`, section 8.3), its members in a typed table for each epoch with their births, retirements and parents, and summaries recorded over it. Sparse updates are later |
| Networks | Stable nodes/edges, connectivity epoch, properties | Vessel/network-specific visual controls |
| Remeshing or changing connectivity | Topology epochs, explicit correspondences | Transfer maps and compatible interpolation |
| Multiscale delivery | Semantic hierarchy, representation level, physical extent | In part at revision 2.0: a field on a grid cut into bricks, with the packager's coarser levels (`array_bricks@1`, sections 8.4 and 11.2). Aggregates and remote detail loading are later |
| Observation layers | Independent provenance, registration, physical time mapping | Microscopy/image/video and measurement operators |
| Alternate storage | Storage adapter boundary and required capabilities | Zarr, selected compression codecs, cloud optimizations |
| External exports | Stable semantic mapping | Simularium, glTF/GLB animation, VTK, OpenUSD |
| Live runs | Completion/availability model and immutable resource identity | Append protocols and live simulation control |

Unknown required capabilities MUST block affected playback with a useful reason. Optional unsupported layers MAY be omitted, but the omission must remain visible in the package/experiment information.

A parser accepting a reserved descriptor is not evidence that the viewer supports that capability.

## 5. Format family and package organization

### 5.1 Format identifiers

Use:

- `cells.experiment_package@3` for the experiment container, at either `source` or `play` level.
- `cells.run_view@3` for the semantic description of one run.
- `cells.visualizer.replay@3` for one run's browser resource/array index.
- `cells.source_arrays@3` for every source run's array index, including native files such as NPZ or raw binary. A fully static run may have an empty array index.
- `cells.presentation@3` for the document of hints on how a package is first shown (section 5.3), where the manifest names one.

`cells.run_view@1` and this contract's view (`cells.run_view@3`; `@2` before revision 2.0) stand side by side, each read by its own path, until v2 draws sheets of cells (`sheet_geometry@1`); the first is retired after that. Revision 1.7 specifies `sheet_geometry@1`; when the first path is retired is decided on its own.

A play index (`cells.visualizer.replay@3`) names its run's view in `view`, by the view's path from the index's own folder, and that is the view the manifest gives the run.

Each document also carries `schema_version: "3.0.0"`. The format identifies the family and major version; the schema version identifies a compatible minor/patch revision. Major-version mismatches are rejected. Extensions that alter interpretation require an explicit capability and, if incompatible with existing semantics, a new major version.

Revision 2.0 takes that new major version once, for all its breaking changes (the lead's ruling of 7 December 2026, by this section and D346; `NEXT_REVISION.md` has it in full). Revisions 1.6 and 1.7 wrote the four formats as `@2` and `schema_version` as `2.0.0`; revision 2.0 writes them as `@3` and `3.0.0`, as above. A reader of one major version refuses a document of the other by its format, in words, under the code a wrong format already has (`manifest.format`, `view.format`, `index.format`), and never comes to a field the other revision lacks. No backward compatibility is owed (the owner, 7 December 2026): nothing of revision 2.0 reads `@2`. No revision number of the contract stands in a package: a package binds by its format, its `schema_version` and its capabilities.

The new loading path accepts v2 only. Do not infer schemas from filenames, array names, or familiar-looking v1 fields.

### 5.2 Canonical layout

The canonical package is a directory. Relative paths are resolved from the JSON file containing the reference.

| Path | Source level | Play level |
| --- | --- | --- |
| `experiment_package.json` | Required | Required |
| `runs/<run-id>/view.json` | Semantic run view | Semantic run view, retaining shared IDs and declaring export transformations |
| `runs/<run-id>/source_arrays.json` | Required native array index; may contain no arrays for a static run | Absent |
| `runs/<run-id>/replay.json` | Absent | Required resource/array index |
| `runs/<run-id>/data/` | Native recorded arrays | Binary chunks |
| `runs/<run-id>/events.json` | Event records, if any: `{run_id, events}`. A view gives its events as a list of its own or names this file | The same |
| `runs/<run-id>/evidence.json` | Source and validation references | Portable subset or references |
| `assets/` | Optional geometry/context assets | Optional supported assets |
| `presentation.json` | Optional: how the package is first shown, `cells.presentation@3`, where the manifest names it (section 5.3) | The same, its length and digest in the manifest |
| `packaging_report.json` | Absent | What the packager did: each array's source and size, what it converted, and what it left out |

The metadata may be split into referenced JSON documents when large. References MUST have the same defined semantics as inline values.

A future `.cellsplay` ZIP is a transport wrapper around this directory, with `experiment_package.json` at its root. ZIP import/export is a convenience milestone after the directory/HTTP path works; it is not a separate scientific format. Do not require a remote reader to download one complete archive to seek a run.

No path of a machine may appear in a package, at either level, in any of its JSON documents (section 5.7). Every needed play resource must be inside the package or an explicitly declared external dependency. The first release SHOULD create self-contained packages.

### 5.3 Experiment container

Required fields:

| Field | Meaning |
| --- | --- |
| `format`, `schema_version`, `level` | Format identity and `source` or `play` |
| `experiment.id`, `title`, `question`, `description` | Experiment identity and plain-language explanation |
| `subjects` | Organism/model-system labels and optional strain, preparation, stage, specimen, anatomical region, ontology references |
| `runs` | Run/case entries with semantic view and source-array or replay index references |
| `parameters`, `comparisons` | The parameters a run may give, each declared once, and how the runs relate: two lists, each possibly empty (below) |
| `provenance` | Experiment/provider/engine/export identities or references to their complete records |
| `visibility`, `licence` | The first contract's two fields, kept with their names, their meaning, and their place at the manifest's top: `public` or `private`, and the licence by its SPDX identifier where it has one |
| `required_capabilities`, `optional_capabilities` | Capability identifiers with versions |
| `created_utc` | The time the producer finalized the source package, written once |

The manifest also keeps what the first contract carries and the viewer shows:

| Field | Meaning |
| --- | --- |
| `experiment.status` | Required. The owner's own words for the experiment's standing |
| `experiment.judgement` | Required. `judged` (true or false) and, where it is true, `answer`, `summary` (`count`, `day`, `tag`), and `source`, a reference to the evidence. Whether an experiment was judged and what the answer was are two facts: a viewer shows both, never merges them into one word, and computes no verdict of its own. `judged: false` has no answer |
| `experiment.group` | Optional. Gathers the packages of one experiment's sweeps under one ID |
| `refused` | Optional. Picks an engine check refused, each `{run_id, case_id, file}`. A refused pick is no run and has no view. A `run_id` stands once across `runs` and `refused` together, so that a refused replicate of a case is told from its siblings. `file` is a path inside the package, outside every run's own folder (the folder of its view, at any depth), and no two picks name one file. It is a JSON object with the pick's `run_id`, `status: "refused"`, and its `reason` in words. At play level the entry has `documents` for it, as a run's entry has (section 5.7) |
| `example` | Optional. `{says, made_by}`: the package's numbers are invented and no engine ran. The viewer keeps its words on the picture and in the legend (`visualizer/schema/QUANTITY_LAYERS.md`, rule 6). Every synthetic fixture carries it |

A `subjects` entry can describe an organism, a cell preparation, or a synthetic model. It MUST NOT force every experiment to name a complete organism.

A subject, an entity and a body model (section 8.1) may give `taxon` (`BODY_MODELS.md`, answer 1, and the lead's ruling on a taxon), the organism it is of as an identifier of the NCBI Taxonomy: a whole number from 1, judged by its value as every whole number of a document is (`83333.0` is 83333), never `true` or `false`. No validator looks it up. A producer's recorder takes an exact integer alone.

Each run has `run_id`, `case_id`, `label`, `view`, `parameters`, and exactly one of `source_arrays` or `replay`, according to package level, and `replicate` where its case has more than one run or refused pick. Case parameters and replicate/seed identity must be discoverable. At play level a run entry also has `documents`, the lengths and digests of its JSON documents (section 5.7).

The manifest may name a document of hints on how the package is first shown (`PRESENTATION.md`, with the lead's answers 19 to 22), `presentation`: `{file}`, its path, and at the play level `documents`, its exact bytes' length and digest, as a refused pick's entry gives its file's. The document, `cells.presentation@3` (at most 256 KiB), only points at what the package declares: what is wrong with its file is a problem, and what is wrong in its meaning is the note `presentation.dropped`, the document dropped whole and the package sound (the contract's text, "How a package is first shown").

The manifest also has `parameters` (`COMPARISONS.md`, with the lead's answers 13 to 18), the parameters a run may give, each `{parameter_id, label, unit}` once, and `comparisons`, how its runs relate: both required, and empty where there are none, with no capability (answer 17). A run's entry, and a refused pick's, gives `parameters`, flat and keyed by declared parameters (a number, which is finite, words, or `true` or `false`; a parameter given words, or `true` or `false`, has the unit `"1"`), the same for every run and pick of one case, and `replicate`, a whole number from 0, where its case has more than one: so case parameters and replicate identity are discoverable and held. A comparison names cases, of a kind from a table (`control`, `sweep`, `models`), and is the producer's statement; a case that is a refused pick alone keeps its place in it. The view opens on the first comparison (section 13.1). The contract's text has every field and rule (`visualizer/schema/SPATIAL_REPLAY.md`, "Parameters and comparisons").

The play package copies `created_utc` from its source package and adds no time of its own. What made the play package is the packager's revision, in `provenance`. Packaging one source package with one packager revision MUST give the same bytes.

The experiment's words belong in this package. Adding a conforming experiment must not require edits to a viewer overlay file.

### 5.4 Semantic run view

Required top-level sections are:

- Identity and physical time range.
- Completion and validity.
- Coordinate system and frame declarations.
- Entity registry and typed relationships.
- Spatial domains and topology epochs.
- Geometry/representation declarations.
- Streams, tracks, quantities, and array references.
- Events or event-file reference.
- Scientific origin and model-detail declarations.
- Provenance, evidence, and unavailable capabilities.
- Required and optional capabilities.

Empty collections are allowed where meaningful. Missing required metadata is a validation error.

A view's sections are `time`, `completion`, `coordinates`, `frames`, `entities`, `relationships`, `domains`, `representations`, `fields` (section 8.4), `streams`, `tracks`, `events` (its own list, or the name of its events file), `detail` (section 10.3), `provenance`, `unavailable`, and the two lists of capabilities. Each is required even where it is empty. A view may also list `body_models` (section 8.1). Origin is stated on each track, frame, shape, and event.

A run view MAY also carry `laws`, `constants`, and `unstated`, each optional, with the meaning `visualizer/schema/RUN_VIEW.md` gives them. A v2 reader shows them in the inspector and draws nothing from them.

The semantic run view points to array IDs. The source-array or replay index determines where the bytes live. Storage offsets do not define biological meaning.

### 5.5 Source and play array indexes

Both indexes require `format`, `schema_version`, `run_id`, `arrays`, and `resources`. The `run_id` MUST agree with the run entry and semantic view. `arrays` is an object keyed by array ID; each descriptor's `array_id` must equal its key. `resources` is an object keyed by the same relative path used by a chunk's resource reference. A resource entry contains `byte_length` and `sha256` for the exact file bytes. Paths are relative to the index file.

A source index uses `format: "cells.source_arrays@3"`. It declares dtype, C-order logical shape, axes, and index maps as in section 11. Source chunk locators are an explicitly tagged union:

- `source: {kind: "npz_member", resource: "data/native-0000.npz", member: "body_position"}` selects one named NPY member through an NPZ reader. `member` is the exact logical array key used by the producer, without inferring it from a quantity label. Native object/pickle arrays are refused. The member's dtype and shape MUST match the descriptor and chunk row count; no implicit squeeze, transpose, or unit conversion is allowed.
- `source: {kind: "raw", resource: "data/native-0000.bin", byte_offset: 0, byte_length: 72}` uses the declared little-endian typed encoding. Native data in another byte order must be explicitly converted before this locator is emitted.

Each source chunk also has `row_start` and `row_count`. An array's segment and topology epoch come from the track entry or stream segment that names it (section 9.1), not from its chunks. For a sampled array its decoded shape is `[row_count, ...global_non_time_shape]`. A time-varying array is segment-local as specified in section 11. A static array may use one full-array chunk. Source resources and array members must be inside the source package; external research paths may remain in provenance, but are not storage locators. The first shared source reader supports these two locator kinds only. Other native formats need a producer-side conversion or a future storage capability.

A play index uses `format: "cells.visualizer.replay@3"` and additionally requires `view`, a relative reference to its `cells.run_view@3` document. Play chunks use the direct `resource`, `byte_offset`, and `byte_length` fields shown in section 12.4. They do not contain source `npz_member` locators. The browser never needs to open NPZ files.

Minimal play-index envelope:

```json
{
  "format": "cells.visualizer.replay@3",
  "schema_version": "3.0.0",
  "run_id": "static-fixture",
  "view": "view.json",
  "arrays": {},
  "resources": {}
}
```

This empty envelope is valid only for a complete semantic view whose supported static representations reference no arrays. Nonempty indexes populate `arrays` with the section 11 descriptors and `resources` with real lengths and digests.

### 5.6 Capability scope

Experiment-level `required_capabilities` gate the whole package's playback. Run-level `required_capabilities` gate only that run. A manifest must not promote the union of run-specific requirements to experiment-level requirements unless every run depends on them. A validator holds that: a capability the manifest requires is required by every one of its runs.

A run requires what it holds. Besides the capability of each kind of track (section 12.6): a run with at least one event requires `events@1`, and a run whose index holds at least one array requires `raw_binary@1`, at both levels: the play view is the source view carried over, but for what the packager adds to a field given on a grid (its `levels`, their recording reductions, and `array_bricks@1` where it cuts bricks). Since revision 1.7: a run with a domain of the kind `surface` requires `sheet_geometry@1`; one with a shape of the six forms, or a shape that says `see_through`, requires `shape_forms@1`; one with a quantity that lists `members` requires `quantity_members@1`; and one with a relationship of a junction's two kinds, a quantity that says `directed`, or a `segment` requires `junctions@1`. Since revision 2.0: a run with a field one of whose epochs gives `rule` requires `field_rule@1`, and one with a field one of whose epochs gives `grid`, or a track of kind `field`, requires `field_grid@1` (section 8.4); one with a track of kind `exchange` requires `field_exchange@1`; one whose index has an array that gives `bricks` requires `array_bricks@1` (section 11.2); one with a domain of the kind `population`, or a track or a shape that names a population, requires `populations@1`, one with a population that joins another requires `junctions@1`, and one with a member of a population born or retired within it requires `lifetimes@1` (section 8.3); and one whose view lists a body model requires `body_model@1` (section 8.1). Where a field needs a capability, its presence decides, whatever it holds.

Each optional representation/layer may declare `requires_capabilities`, which is reserved: no validator or reader reads it yet. If those are unavailable, that representation is disabled with its reason while other supported representations remain usable. A capability necessary to understand the run's authoritative spatial behavior belongs in that run's required list, not solely in an optional representation.

Unknown required metadata semantics, geometry, or interpolation rules are never silently accepted. Experiment descriptions and status remain readable even when playback is blocked. The reader reports capability failures at their package, run, or representation scope.

### 5.7 A package is untrusted input

A reader, a validator, and the packager treat every package as input they do not trust.

- **Paths** are relative, with forward slashes, and have no `..` part, no empty part, and no drive letter. This is the first contract's rule, kept.
- **Links are not followed.** A symbolic link in a package, on the way to a file a document names, or in an archive, is refused.
- **Sizes.** The manifest is at most 1 MiB, as in the first contract, and the document of hints at most 256 KiB. Every other JSON document is at most 8 MiB until real packages give a better number. A data file is at most 1 GiB, as its index gives its length (section 11.3). A document's size is checked before it is parsed. A JSON document nests at most 64 deep, an object or a list one deep and each inside another one deeper, measured on its text before it is parsed (the lead, 10 December 2026; the deepest document the contract makes is 8 deep).
- **Text** from a package is shown as text and never read as markup. A link is offered only where it is an `https:` or `http:` address, or a DOI.
- **Documents are covered by digests too.** At play level each run entry of the manifest has `documents`: an object keyed by the path of each JSON document of that run (its `view`, its `replay`, and every JSON document the view names, such as its events file and its evidence), each with `byte_length` and `sha256` of the exact file bytes, as the replay index gives for binary resources (section 11.3). A reader reads no JSON document of a run that is not listed. Valid array bytes can then not be read under a description that was swapped. A refused pick's entry gives `documents` for its file in the same form, and so does the manifest's `presentation` for the document of hints.
- **No path of a machine.** No JSON document of a package holds a path of a machine, at either level: the manifest, a run's view, its array index, its events file, the document its provenance names, a refused pick's file, the document of hints, and a play package's packaging report where it has one. A document that a view names is there, at both levels, and is JSON. A validator reads every string of each for one, an object's keys as well as its values: a path from a file system's root in a known place, such as `/home/` or `/mnt/`, or one with a drive letter. A run is known by identities and never by where its files lay (section 14). The recorder refuses one at finalization, so the packager meets none.
- **Numbers and words are read one way by every reader.** A whole number is a JSON number whose value is an integer no larger in size than 2^53 - 1, however it is written: `1` and `1.0` are one number, since a reader in a browser cannot tell them apart. `true` and `false` are never numbers. Every number is finite and fits a 64-bit float. An integer too large to be a whole number is read exactly by one reader and rounded by another, so a producer does not rely on its last digits. Words are a string with at least one character that is not a space, a tab, or a line end. The digits of a version and of a time are the ten ASCII digits. A document does not begin with a byte order mark.
- **A field this contract does not name is passed over,** except where it says that an object holds nothing else. In the document of hints a field it does not name drops the document (section 5.3; the lane's choice, confirmed by the lead on 10 December 2026). A reader draws nothing from one. A later revision may name such a field and ask a capability for it, so that no reader passes its meaning over in silence. Revision 1.7 did so for a shape's `see_through`, a quantity's `members` and `directed`, and a relationship of the kinds `junction_from` and `junction_to`: a view that gives one requires its capability (section 5.6), and one that carried the name unread under revision 1.6 is refused until it does.

## 6. Identity, relationships, and lifetimes

### 6.1 Stable identity

Entity IDs are nonempty UTF-8 strings scoped to the run. They MUST remain stable across samples, chunks, scene representations, and numerical remeshing. They MUST NOT be reused after an entity dies or is removed.

Array positions, GPU instance numbers, and mesh vertex numbers are storage/numerical indices. They are not biological IDs. Dense binary storage uses explicit index-to-ID tables.

Entity metadata includes:

- `id`, `label`, and a namespaced `type`, written `<namespace>.<word>`: two parts of lower-case letters, digits, and underscores, each beginning with a letter, with one dot between them (`^[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*$`). The namespace `cells` is the engine's own, so that a producer's types cannot collide with it: a type that begins with `cells.` is one the registry lists (section 12.6), and a package that carries `example` uses none.
- Optional semantic scale, such as molecule, complex, organelle, cell, tissue, organ, organism, or environment.
- `instance_kind`: `individual`, `aggregate`, or `context`.
- `lifetime`.
- Optional `taxon`, the organism the entity is of (section 5.3).
- Applicable frames, geometry, quantities, and evidence references.
- For aggregates, population size/weight and aggregation or sampling method when known.

A representation of many cells must not claim to be individually simulated cells. A context organ outline must remain identifiable as context.

Many like entities may be declared once, as a population (`POPULATIONS.md`, with the lead's answers 7 to 9 and 12): a domain of the kind `population` (section 8.3) whose epochs each give a table of its members, in typed arrays. A member is an entity and is not declared one by one. Its id is derived: `<domain_id>:<number>`, the population's id, a colon, and the member's number in the table, the decimal digits of a `uint32` with no sign and no leading zero but the number zero's own. A number stands for one member for the whole run. A member's id is taken wherever an entity's is, and no declared entity has an id of that form for a declared population. The colon cannot be misread in any of the viewer's addresses (`POPULATIONS.md`, "Built"). Every member is of the instance kind `individual`; the population's own entity, the bodies as a whole, is a declared entity of the instance kind `context`.

### 6.2 Lifetimes

Use `[birth_s, death_s)`. A null birth means present at the run's start; a null death means present through the run's final displayed time. A finite death excludes the entity at that exact physical time.

The run's final time is displayable when a supported sample exists. Do not manufacture state beyond it.

A run in which any entity is born or retired requires `lifetimes@1`. No state is given outside a life: an unmasked sample of a track for an entity at a time outside that entity's lifetime is refused, so a population keeps one table of all its entities with a mask that leaves out what is not alive (section 11.2). A segment's left-limit sample is the state just before its time, and is judged so: an entity is still alive just before its own death, and not yet just before its own birth. Outside the run's own time nothing is alive.

A member of a population has the life its population's tables give it (`birth_s` with `born`, `death_s` with `retired`), the same in every epoch it stands in, and is listed in the table of every epoch it is alive at some time in. Its samples, on the population's tracks and on its own, are held to that life once every table of the population is read and sound.

Division retires the parent and creates new daughter IDs when that is the model's identity convention. The producer MUST state the convention if its biology uses another explicitly supported lifecycle. Lineage records parent/daughter relationships independently of geometry.

### 6.3 Relationships are typed

Keep these separate:

| Relationship | Example |
| --- | --- |
| `part_of` | A motor belongs to a cell |
| `located_in` | A cell is in an anatomical region |
| `attached_to` | A filament attaches to a rotor |
| `descends_from` | A daughter cell derives from a parent |
| `connected_to` | Two network nodes or compartments are physically coupled |
| `measured_from` | A measured object is associated with a specimen |
| Frame parent | A motor's local coordinates move with the body's coordinates |

Biological relationships may be graphs. The coordinate-frame hierarchy is a separate acyclic tree rooted at world. Crossing a tissue boundary does not automatically change a cell's transform parent.

A relationship's kind is words, and a validator holds it to no list, but for two (`junctions@1`, revision 1.7). **A junction** is an entity of its own that joins two others, such as two cells of a sheet, or a cell and a bath. It has two relationships: one of the kind `junction_from`, from the junction to its first end, and one of the kind `junction_to`, to its second. So which end is which is never in doubt, and a signed quantity of the junction keeps its sign (section 10.1). A junction has exactly one of each, over the same intervals, to two different entities, neither of them itself. A view with a relationship of either kind requires `junctions@1`. A population of junctions (section 8.3) gives each junction's two ends in its tables, or names one declared entity for an end, in place of these relationships, and its seam where the two ends share no edge. A junction's values are an entity's quantities, and it is drawn on the edge its two ends share on a surface, or, where they share none, as the straight line the run gives for it (section 8.1).

Relationships that change MUST have indexed validity intervals in the play package. Each interval uses `[start_s, end_s)`, with a null end extending through the run's final time. Events may also describe the change, but are annotations rather than the only source of relationship state. A producer that records relationship changes as events must materialize the intervals during finalization. Their timing follows section 9. A seek can therefore determine relationships directly without applying their earlier event history.

## 7. Coordinate systems, poses, and phase

### 7.1 Coordinate convention

The canonical spatial convention is:

- Right-handed Cartesian coordinates.
- Physical time in seconds.
- A declared length unit for all spatial coordinates within one run.
- Quaternion order `[x, y, z, w]`, Hamilton convention.
- A quaternion is an active rotation from local coordinates into the parent frame.
- Translation is expressed in the parent frame.
- No hidden scale in a rigid pose.

The transform is:

`x_parent = R(q_local_to_parent) x_local + p_parent`

Child-to-world transforms compose along the frame tree. If both local and world transforms are exported, one is authoritative and the other is explicitly derived and checked.

Supported initial length units are `m`, `mm`, `um`, and `nm`. The packager converts mixed source units to the run's chosen unit and records the conversion. Camera-up is presentation, not gravity. Meaningful directions such as the body axis, pole, membrane normal, or gravity vector must be stated separately.

The first release uses static frame parenting. A change of parent requires a declared future frame/topology epoch capability; it must not silently change the interpretation of local coordinates.

### 7.2 Frames and poses

Each spatial frame declares exactly one of:

- A static local translation and unit quaternion.
- A `pose_track_id` giving time-varying translation and orientation relative to its parent.
- A supported phase-attachment transform as defined below.

World is the identity root. A frame cannot have multiple authoritative transforms.

The source records full poses where the model resolves them. Source positions/orientations SHOULD preserve their scientific precision; v2 timestamp and unwrapped-phase arrays MUST use float64. Converting a lower-precision solver output to float64 records the original precision, in a recording reduction (section 10.3), and does not claim to recover information already lost. A play package may use float32 coordinates only with an explicit, checked error budget. The viewer SHOULD compose in double precision on the CPU and use a local rendering origin for GPU coordinates.

A pose track names its entities, the frame each one's pose drives (`frame_ids`, in the same order), and the one `parent_frame_id` the poses are expressed in. A frame driven by a pose names that track as its `pose_track_id`; the two name each other, under the same parent, or the package is refused. Its arrays are `position` over `[sample, entity, xyz]` and `orientation` over `[sample, entity, xyzw]`, each component axis mapped to exactly `x, y, z` or `x, y, z, w`, with one mask for both. They are float64: a float32 pose is not accepted until a packager's reduction, with its checked error, is specified. Each array has its own policy (`linear`, `hold` or `sample_only` for the position; `slerp`, `hold` or `sample_only` for the orientation), and a pose between two samples is given only where every one of its arrays' policies gives a value there. A stored quaternion is a unit quaternion even where it is masked.

The one exception (`POPULATIONS.md`, answer 9): a pose track of a population gives its `parent_frame_id` and no `frame_ids`, and drives no frame; nothing is parented to a member's pose. A shape of the population follows the track directly. A member that others stand on is named by its id, with a pose track of its own that drives a frame.

Quaternion norm, finite values, sign-equivalent comparison, and frame composition must be validated. A unit quaternion or a unit vector is held to a bound on how far its norm may lie from 1: 1e-9 where it is stored as float64 or written in JSON, and 1e-5 where it is stored as float32. The capability registry states the bound. Producers should maintain sign continuity where interpolation is allowed; `q` and `-q` denote the same orientation.

### 7.3 Heading-only models

If the model determines only a direction, export a directional quantity with its physical frame. Do not advertise a full pose capability.

The viewer may orient an axially symmetric capsule to a heading, with roll explicitly unavailable. It must not display asymmetric body markings or material features as if their roll had been computed. The representation is classified as a heading glyph.

A position track and a direction track each name the frame they are expressed in (`frame_id`, a declared frame or `world`) and hold `value` over `[sample, entity, xyz]`, float64. A direction is a unit vector unless it is masked. Between two samples a position may be `linear`; a direction may follow the great arc between the two (`slerp`), and where the two are opposite no arc joins them and no value is given.

A heading glyph declares a `position_track_id` where position is modeled and a `direction_track_id`, both expressed in a named parent physical frame. These tracks use kinds `position` and `direction`, respectively, with three components and stable entity mappings. A unit direction must be normalized or masked invalid. If position is prescribed/static rather than modeled, declare that origin. The glyph's chosen axial orientation is presentation only and does not create an authoritative physical body frame. A position-only track may drive a point or symmetric marker without claiming orientation. This route lets a future model of moving cells show actual translation without fabricating full orientation.

### 7.4 Unwrapped phase

Rotating-shaft playback MUST preserve signed unwrapped phase, in radians, with:

- Shaft/entity ID.
- Axis and anchor in a named frame.
- Optional words for the two directions. They are a label; the convention itself is fixed below.
- Zero-phase definition.
- Phase stream and time support.
- Relevant direction/control events.
- Origin and reconstruction metadata.

Phase is not reduced modulo 2π in storage. A producer may additionally retain source turn counts. The packager records any conversion from turns to radians.

A standard `phase_attachment@1` applies a declared fixed attachment transform and an axis-angle rotation of the recorded phase, in a stated order. The schema must specify this composition explicitly. The initial convention is:

`T_parent_child(t) = T_mount * Rot(axis_in_mount, phase_rad(t)) * T_rest`

`T_mount` and `T_rest` are static rigid transforms. A full-pose track and phase attachment cannot both independently drive the same frame. A phase track may still be retained as a quantitative diagnostic alongside a separately authoritative full pose.

The direction of a positive phase is fixed, not declared:

- A positive phase is always a right-handed turn about `axis_in_mount`: counter-clockwise to an eye on the positive side of the axis that looks back toward the mount's origin. A producer whose model counts the other way reverses the axis, or negates the phase and says so in the track's reconstruction metadata.
- `axis_in_mount` is a unit vector, held to the bound of section 7.2.
- A phase track MAY give `direction_words: {positive, negative, seen_from}`. The viewer shows the words as given and derives nothing from them.
- `zero_definition` stays a sentence.
- Where the model has an angle and no geometry, so that no axis in space is a state of the model, the mount frame and its axis are declared with origin `illustrative`, and the package says that the direction drawn is a convention of the picture.

If high-speed orientation between samples is not uniquely determined, sparse quaternion interpolation cannot restore missing turns. The producer must record sufficient phase information or export a resolved reconstruction.

## 8. Geometry, material state, and spatial fields

### 8.1 Geometry is separate from motion

A geometry descriptor defines the shape in its local frame. A pose track moves that shape. A shape-changing track changes the geometry inside the frame.

Initial supported geometry:

- Sphere.
- Capsule with explicit length/radius convention and local axis.
- Point/marker.
- Ordered polyline or tube.
- Frame axes and measurement markers.

The dimensions of the initial shapes, in the run's length unit and in the frame the shape names:

- A shape sits at its frame's origin unless it gives a `position` in that frame.
- A sphere has a `radius`.
- A capsule has a unit `axis`, a `radius`, and a `length`, which is the length of its straight part: it reaches `length / 2 + radius` each way along the axis from its centre.
- A marker is a point, and always says where it is. It has no size in the run, and a viewer draws it at a size of its own choosing, which it says is not a measurement. In place of a `position` it may name a `position_track_id`, and then follows that track's place for its entity.
- A heading glyph has a `length` and a `radius`, a `direction_track_id`, and a `position` or a `position_track_id` (one of the two, never both). It is centred on its place, lies along its direction, and is the same all the way round that line.
- A shape that follows a track names a track of the right kind, which records the shape's entity and is expressed in the shape's frame.
- Frame axes have a `length`.

Revision 1.7 adds six forms, each given by its dimensions in its shape's frame and centred on the shape's position as a capsule is (`shape_forms@1`), so that a package can say what its picture is of where a model has no geometry of its own:

- An ellipsoid has three `radii`, and a box three sizes (`size`), along the frame's x, y, and z.
- A cylinder has a unit `axis`, a `length`, and a `radius`; its ends are flat, and a disc is a short one. A cone has the same three: its axis runs from its base to its tip, and its radius is its base's.
- A ring has a unit `axis`, a `radius` to the middle of its tube, and a `tube_radius` less than that radius.
- A helix has a unit `axis`, a `radius`, a `pitch`, a `length`, a `tube_radius` less than its radius, a `hand` (`right` or `left`), and a unit `start`: the way from its axis to the helix at its low end, at a right angle to the axis, so that every reader draws it the same way round. The dot product of `start` and `axis` is at most 1e-9 in size, the bound of section 7.2 on a unit vector's norm. A helix is a declared form and never a recorded curve: no quantity lies along it.

A shape that has an inside (a sphere, a capsule, a tube, a surface, and the six forms) may say `see_through`, `true` or `false`: it is then drawn so that what lies inside it can be seen. That is the one word of appearance a package may say. It changes the drawing only: what is inside what is said by a relationship, never by the picture. Colours, finishes, lights, and shaders stay the viewer's.

A shape of the kind `surface` draws a surface (section 8.3): it names the surface's domain, of its own entity, in its own frame. A shape of the kind `segment` is a straight line between two places in its frame that are not one place, with no position of its own: the seam of a junction whose two ends share no edge (`junctions@1`, section 6.3).

Detailed existing meshes may be reused through a supported asset adapter. External mesh formats are optional capabilities; GLB support is not a prerequisite for the first physical replay.

Every representation states the source of its dimensions and whether it is physical geometry, a reconstruction, or illustrative context. An artistic enlargement is a presentation transform with a visible scale indication; it must not alter coordinates, quantities, picking measurements, or scientific geometry.

A view may list `body_models` (`body_model@1`; `BODY_MODELS.md`, with the lead's answers 1 to 6; decision 15): each says that one entity of the run may be drawn with a viewer's model of a kind of body the contract's registry names (the first, `rod_bacterium`), and binds the run's own frames and tracks to that kind's ports: `pose`, the entity's frame that a rigid pose moves; `shape`, the declared shape the model stands in place of and the surface of the body that shape is; `turning`, each turning part's frame and entity, its role, which way it leaves the body, whether it stands at its declared mount or is placed by the kind's rule, and its recorded state; and `places`, which quantity is shown at which place of the body or of its parts, and how. A model is an illustration, always (`origin.kind` is `illustrative`), and is never recorded geometry: the entity's declared shape stays required, and a viewer without the model, or without a file for the taxon, says so and draws the declared shapes. Where a viewer draws the model it says which sizes are the run's and which are its own file's, marks each part the run did not record as an illustration, keeps the declared shapes one press away, and answers a press on a part it draws with the entity that part's port binds; what it draws that no port binds is the picture's own, and says so (`MODELLED_PARTS.md`, answer 7). The contract's text has every field and rule (`visualizer/schema/SPATIAL_REPLAY.md`, "Body models").

### 8.2 Curves and material identity

A curve declares:

- Stable curve/entity ID.
- Frame.
- Topology epoch.
- Ordered material sample IDs or monotonic material coordinates `s`.
- Whether `s` is reference arc length, normalized material coordinate, or another defined parameter.
- Current centerline coordinates.
- Radius/thickness when available, with its physical or visual status.
- Optional local material frames.
- Origin and reconstruction metadata.

The first implementation uses fixed point count and connectivity within each topology epoch. It MUST support recorded centerlines with shape `[sample, point, xyz]`.

As a track, a curve names its one entity, its domain (section 8.3), and its material coordinate: `reference_arc_length` with a length unit, `normalized` in the range 0 to 1, or `index`, which gives no coordinates. Each of its segments names the topology epoch it lies in and gives `points` over `[sample, point, xyz]` with the ordered ids of its material points; a static `material` array over `[point]`, strictly increasing, for the same points (none where the coordinate is `index`); and an optional mask over `[sample, point]`. A masked point is no point: nothing is drawn or measured to it, and between two samples a point is given only where it is valid in both.

A track of material frames names its curve track, lies on that track's stream, and gives a unit quaternion at each point over `[sample, point, xyzw]`, from the point's own frame into the frame of the curve's domain. A quantity on a curve's points says `association: "material_point"` and names its curve track; its values are over `[sample, point]`, and it needs `curve_quantity@1`. Both name the same entity, the same epoch in each segment, and the same points in the same order as the curve.

A curve is drawn by a `polyline`, or by a `tube` with a `radius`, each naming the curve track of its own entity, in the frame of the curve's domain.

If material spin/twist is visualized, local material-frame orientation or an equivalent supported reconstruction is required. A tangent determines direction but not rotation about that direction. Material markers must follow material coordinates, not whichever point index happens to be nearest on the rendered curve.

The scientific centerline is the recorded polyline. Smoother tube tessellation may be used for display only if it does not create a new claimed centerline. Quantitative picking and measurements use scientific geometry.

A reduced rod producer SHOULD save its native reduced state in source evidence and export evaluated centerlines/material frames for playback. Initial/final reduced state alone does not define the intervening movie.

### 8.3 Spatial domains

A domain identifies where geometry and quantities live. Its descriptor includes:

- `domain_id`, frame, and supported domain kind.
- Topology epoch IDs and their validity intervals.
- Stable numerical sample/index mapping within each epoch.
- Reference geometry where applicable.
- Current geometry track or reference-to-current mapping where applicable.
- Physical extent and boundary description where relevant.

Domain kinds are entity sets, material curves, surfaces (since revision 1.7) and populations (`populations@1`). Reserved kinds include unstructured volumes and networks. A view's `domains` lists material curves, surfaces and populations: an entity set needs no domain of its own, since a track's entities and their ids say where its values live. A field's values on a regular grid are an epoch of a field (section 8.4), not a domain (`FIELDS.md`, answer 1). A population (`POPULATIONS.md`) is many like bodies, each epoch a table of its members: static arrays over `[entity]` (`numbers`, strictly increasing, and as needed `birth_s` with `born`, `death_s` with `retired`, `parent` with `has_parent`), at most 524,288 members an epoch, a limit that is provisional (answer 12). It names the population's own entity and what each member is (`of`), and has no frame of its own. A track of a population names it in place of its entities, each entry the epoch it lies in, its arrays one place for each of the epoch's members in the table's order; a shape of a population is drawn once for each member alive, placed by a track of the population. A large sheet is stated through populations: a surface's epoch may name the population its faces are the members of (`face_population`), and a population of junctions joins another (`joins`), each end of its junctions given by a column of members' numbers or by one declared entity on the domain, with a seam where it has one, in the frame of the surface whose faces are the members joined, carrying the origin its population states (`seam_origin`). A quantity of such junctions lies on their rows, and may say `directed` as a quantity of declared junctions may. Summaries may be recorded over a population (`summary` on a quantity of its own entity, with a distribution's half-open bins), and no validator works their numbers out again. The contract's text (`schema/SPATIAL_REPLAY.md`, "Populations", "A large sheet" and "Summaries") has the rules.

A material curve's domain names its entity, its frame, and its topology epochs in time order. An epoch is `[start_s, end_s)` with its number of points, at least two. Each epoch starts exactly where the one before it ends, as the same float64 number; only the last may have no end, which means the run's end; and all lie inside the run's time. A track segment's support lies inside the epoch it names, and may end exactly at the epoch's end where the segment excludes its own end. A change of epoch needs no event.

A surface's domain (`sheet_geometry@1`) is polygons that share vertices: a sheet of cells, or the surface of one body. It names its frame, the one entity it belongs to, and its topology epochs, as a curve's does. An epoch gives its numbers of vertices (at least three) and of faces (at least one), and, as static arrays, what joins what: each face's vertices by their places among the epoch's, as one array of offsets and one of vertex places, since polygons differ in size. What joins what is data a reader indexes with, so it is held as any untrusted input: every place is a vertex of the epoch, every face has at least three vertices and none twice, and every vertex is on a face, so that no count stands that the data read does not back. Which way round a face's vertices go is not held, and a reader draws both sides. An epoch may list the ids of its vertices and of its faces; where its faces are entities, as the cells of a sheet are, it names one entity for each face, each alive throughout the epoch. Its vertices are positions in the surface's frame, given exactly one way in each epoch: once, as a static array, where the surface does not move, or on a stream, as a track of the kind `surface`, where it does. A surface whose every vertex has one height may say that it is flat, and is then held to it.

### 8.4 Fields and association

Every quantity with spatial extent declares:

| Field | Meaning |
| --- | --- |
| `quantity` | Physical meaning, not only a short display name |
| `unit` | Explicit physical unit or dimensionless/state designation |
| `domain_id`, `topology_epoch` | Spatial support and valid indexing |
| `association` | Entity, material point, vertex, element, voxel, edge, face, or integration point |
| `components`, `basis` | Scalar/vector/tensor component meanings and reference frame |
| `attachment` | `fixed_space` or `material`: whether values belong to spatial locations or persistent material samples |
| `geometry_configuration` | `reference` or `current`: which geometry places the samples when displayed |
| `stream_id`, `interpolation` | Physical timing and evaluation policy |
| `validity` | Missing/invalid values and support |
| `origin` | Simulated, reconstructed, prescribed, empirical, observed, or illustrative |

For a later tissue example, a voltage attached to tissue nodes uses material attachment and current geometry to follow those material nodes as the tissue deforms. Its attachment, displayed geometry configuration, and component basis are independent declarations: a material-node velocity may still use a world-coordinate basis. A pressure on fluid elements or a velocity on a fixed grid uses a different association. A nonrigid deformation is not an ordinary rigid frame transform. Future tensor fields must identify the actual physical tensor measure, including symmetry and reference/current meaning where applicable; a label such as stress plus nine components and pressure units is insufficient.

For the first release, validate the common descriptor and implement entity/material-curve associations. Revision 1.7 implements two more: a quantity on the faces or on the vertices of a surface (`association` of `face` or `vertex`, `surface_quantity@1`), which names its surface and, in each segment, its epoch, and is masked as a quantity on a curve's points is. A value of a sheet's cell is an entity's quantity, and needs neither. An unsupported grid or mesh field must be capability-gated.

A view also has `fields`, required and possibly empty (`FIELDS.md`, with the lead's answers 1 to 3): a quantity in space, known at every place of its region and not only where an entity is. Each field names its entity (the medium it is a level of), its frame, and a `quantity` held as a quantity track's is: one number at a place in its unit, or, where every epoch is given on a grid, one for each of its `members`; and its epochs, in time order as a domain's (section 8.3), each giving its values exactly one way: by a `rule` or on a `grid`. A `rule` (`field_rule@1`) gives a form of the name table (`uniform`, a `value`; `gradient`, a `value` at a place `at` and a `gradient`; `step`, `below` and `above` either side of the plane through `at` across a unit `normal`), a `region` (`everywhere`, or a closed `box` from `low` to `high`), and an `origin`; every number finite. Each form is worked out in scalar 64-bit arithmetic, one operation at a time, strictly from the left as its brackets show, with nothing fused, and a step's sum is compared with `>= 0.0`, so a sum of `-0.0` is above: two readers give the same 64 bits (answer 3). Outside its region, and outside its epochs, a field has no value. A quantity of an entity may say `sampled_from` a declared field of the same unit: the field's value at the entity's place, as the run had it.

An epoch may give its field's values on a `grid` in place of a rule (`field_grid@1`; `FIELDS.md`, with the lead's answers 1, 4 and 6): its shape along x, y and z, its low corner, its spacing, whether a value is a cell's or a node's, how a grid of nodes goes between them (`sample_only`, or `linear` with its basis), and an optional static `present` mask of where the medium is. Its samples are one track of kind `field`, of the field's one entity, each entry naming the grid epoch it lies in, its values over `[sample, z, y, x]` (members last where the field lists them) with its mask; at the play level each entry may give the packager's coarser `levels`, each made from level 0 and held to it by both validators. The value at a place is the cell's that holds it, or a node's own, or the blend `a + f * (b - a)` along x, then y, then z between nodes; between saved times the track's policy holds. A vector field (`components`) is `field_vector@1`'s, not designed, and refused by that name. Each limit is provisional but the 4 GiB of a run's fields, which the lead promoted as measured on 10 December 2026: a grid has fewer than 2^32 values; a run's fields over all levels, with their `present` masks, are at most 4 GiB, and the packager writes no more; a reader holds at most 256 MiB of a run's resources while a field is shown. The contract's text (`schema/SPATIAL_REPLAY.md`, "Fields given on a grid") has the rules.

A track of kind `exchange` (`field_exchange@1`; `FIELDS.md`, with the lead's answer 5 and his further answers on an exchange) records what moved between each of its bodies and the cells of a field's grid: for each body and each saved row, the cells it exchanged with since the row saved before, `cell` (`uint32`, the cell's number in C order) and `amount` (signed, which way `positive` says: `from_field` or `to_field`) over `[sample, entity, slot]`, the field's members last on `amount` where it lists them, with a mask over `[sample, entity]` that is the body's row's. The number of slots is the track's own; slots on one cell add; a slot not used gives the amount exactly 0 and names a cell of the grid; a row whose mask is 0 says nothing of that body; a segment's first row covers no time and is masked; no amount is read on a cell where the medium is not. Its bodies are entities, a body's several places its parts, or a population's members. A run that wants each exchange interval's bounds saves its exchange on a stream at that interval. The contract's text (`schema/SPATIAL_REPLAY.md`, "An exchange between bodies and a field") has the rules.

### 8.5 Topology epochs

A topology epoch is an interval over which connectivity and index meaning stay fixed. A geometry's positions may change continuously within it.

On remeshing, reordering, splitting, or another change of numerical correspondence, emit a new epoch. Matching array length is not evidence of matching material identity.

Interpolation across epochs is forbidden unless a later supported correspondence capability explicitly permits it. The first release supports a constant epoch per geometry and explicit switches between independently described epochs where the renderer supports both; it does not implement remeshing transfer.

Biological division/death and numerical remeshing are different event types.

A surface (revision 1.7) follows these rules as a curve does. Movement and growth with the same faces are sampled vertices within one epoch. A division, a death, an exchange of neighbours, or a new mesh is a new epoch, with new arrays and new ids for what is new, and nothing is interpolated across the change. Within one surface a face's id keeps its meaning from one epoch to the next: where two epochs both list their faces' ids and their faces' entities, an id that stands in both names the same entity in both.

## 9. Physical time, sampling, events, and validity

### 9.1 Run and stream clocks

Every run declares:

- Physical time origin and its meaning.
- `start_s` and `end_s`.
- Integration/update policies as provenance.
- Available recorded intervals and completion status.

The run view has a `streams` list. A stream is one shared sampling schedule, and it owns its segments:

- A stream declares one or more segments, once, in time order and without overlap. Each has a `segment_id` unique within the stream, its `support`, and `time`, the ID of its own float64, strictly increasing timestamp array in seconds.
- A segment's `support.start_s` is the first number of its timestamp array and its `support.end_s` is the last.
- A track names its `stream_id` and gives, in `segments`, a list that is always there, one entry for each segment of that stream in which it has data: the `segment_id`, the track's value arrays, its optional validity mask (section 9.5), and its interpolation. A track's entry has no support and no timestamp array of its own, so two tracks of one stream cannot state two supports for one segment.
- Where a track has no entry for a segment of its stream, it is unavailable there.
- Every track on a stream is split where the stream is split. A track that is continuous across the boundary holds the same value in the earlier segment's last sample and the later segment's first. A track that should not be split there belongs on a stream of its own.
- A track that jumps at the boundary holds its value just before it in the earlier segment's last sample and its value from then on in the later segment's first. Where a producer saved one of the two, the other is masked (section 9.5) and never filled in (section 17.4).
- A segment's support lies inside the run's time, and inside one of the intervals in which the run has state (section 9.6). A run gives no sample where it says it has no state.

Different streams may have different sampling rates. The first release uses explicit timestamps; compact regular-time encodings can be added later. Section 12.2 shows a stream and a track of it.

The viewer has one float64 physical playhead. It evaluates each enabled track at that physical time using that track's declared policy. It must not force every record onto the first stream's time grid.

Use exact ordering of stored times. Do not add a global time slack. Times are compared exactly, as float64 numbers:

- A source records its times in seconds as float64. No tool converts a time's unit.
- One boundary is one float64 number wherever it is written: an exact event's `time_s`, a segment's `support.start_s` or `support.end_s`, the first or last number of that segment's timestamp array, a chunk's `time_min_s` or `time_max_s`, and the end of a lifetime or of a relationship interval that lies on that boundary.
- A JSON number is written as the shortest decimal text that reads back as the same float64, as Python's `json` and JavaScript's `JSON.stringify` both write it. No document contains `NaN` or `Infinity`.
- A validator compares these values exactly, as float64 numbers and not within a tolerance, and names both places where two differ. +0 and -0 are one time.

Any source-to-stream synchronization tolerance belongs in the producer's recorded transformation and its validation.

### 9.2 Supported temporal policies

| Policy | Semantics |
| --- | --- |
| `sample_only` | Values exist only at saved samples; inspection can snap to a sample |
| `hold` | Right-continuous previous sample inside declared support |
| `linear` | Componentwise interpolation between valid bracketing samples in one continuous segment |
| `slerp` | Shortest-arc quaternion interpolation where sampling/continuity makes that path valid |
| `phase_linear` | Interpolation of unwrapped scalar phase, followed by the standard phase attachment |
| `static` | Reserved. No track of the first release uses it: a value that does not change is a static array or a field of the view |

`hold` is valid only where the producer establishes that the value applies throughout the interval, such as a prescribed piecewise-constant control or a modeled state backed by complete transition capture. Matching sampled categorical endpoints do not establish persistence between them. Otherwise use `sample_only` or explicitly unavailable/uncertain intervals. `hold` does not reach past a segment's last sample, where its support ends (section 9.1): a value that holds until a later time is stated by a sample at that time.

No extrapolation beyond support. No automatically selected cubic splines or smoothing. Categorical, boolean, and identifier-valued tracks permit only `hold` or `sample_only`; numeric encodings of categories never permit numeric interpolation. Each interpolated track declares `max_gap_s` and a producer-supported reconstruction/error basis. If absent or violated, the value is unavailable between samples.

For `slerp`, the producer must establish that the interval resolves the intended rotation; endpoints alone cannot establish this. `phase_linear` also needs an adequate phase/time sampling policy around acceleration or reversal.

A temporal segment is a maximal interval in which that track's declared interpolation is allowed. Interpolation must not cross a discontinuity, invalid sample, unsupported topology change, or unrecorded gap.

### 9.3 Exact events and state convention

Each exact event has:

- Stable `event_id`.
- `kind`, written `<namespace>.<word>` as an entity's type is (section 6.1). The namespace `cells` is the engine's own, under the same rule.
- `timing: {kind: "exact", time_s: ..., sequence: ...}`.
- Affected entity/track IDs.
- Origin and source resolution.
- Relevant state transition and intervention data.
- Whether it changes continuity of specific tracks.

Exact events are ordered by `(time_s, sequence)`, with sequence an integer unique at that time within the run.

The state at an exact event time is **post-event/right-continuous**. If multiple events have the same time, the displayed physical state is after the last sequence at that time. The event panel can list all intermediate event records; ordinary playhead time does not fabricate durations between them.

A discontinuity splits the stream into separate segments with nonoverlapping support (section 9.1). `support.start_s` is inclusive; `support.end_inclusive` declares whether the right endpoint belongs to the segment. The earlier segment may end with a left-limit terminal sample at the boundary, which the stream's segment declares with `terminal_sample_role: "left_limit"` and `support.end_inclusive: false`. That terminal sample can bracket interpolation strictly before the boundary, but is not the displayed state at the boundary. The next segment begins at the boundary with the post-event value. Timestamp arrays within each segment remain strictly increasing. These equal-time boundary samples belong to different segments' arrays, not one timestamp array. At the boundary, evaluate the segment whose support contains that time. A track of that stream that stays continuous across the boundary holds equal values in the two boundary samples; a channel that should not be split uses a separate, unsplit stream.

The playhead is one float64 physical time with a side, `at` or `before`:

- Playing and scrubbing always give `at`: the state after every event at that time.
- Stepping to a saved sample, or choosing a sample or an event in the inspector, may give `before` where the time is a segment boundary. Every track is then evaluated as its limit from the left: a track that is continuous there shows the same value, and a track that jumps there shows its left-limit sample.
- While the side is `before`, the picture says so in words, with the event's label.
- A held value on one of its own samples has the sample before it as its limit from the left: on the side `before`, a control that changes there shows what it was.
- A segment's left-limit sample is itself the limit from the left at its time, and is read as it is, whether its track is held or not. Where it is masked, the track has no value on the side `before`: a run that did not save the state just before a change is not given one (section 17.4).
- States between two events at one time are still not shown; the event list gives each record.

A track that an exact event says it breaks (`continuous: false`) MUST be broken at the event's time, as the same float64 number: by a segment of its stream that starts there, or, for a `hold` or `sample_only` track, by a sample there. A track of several arrays, such as a pose, is such a track where every one of its arrays is `hold` or `sample_only` there. A validator names the event, the track, and the nearest boundary where there is none.

An event does not automatically make every quantity discontinuous. A reversal can change angular velocity while phase remains continuous; a resolved turn of a body can have continuous orientation. Continuity is declared per affected track.

### 9.4 Interval-timed events

If the model or observation only locates an event within an interval, use:

`timing: {kind: "interval", earliest_s: ..., latest_s: ...}`

Do not replace that interval with a fabricated exact timestamp. Such an event is an annotation of temporal uncertainty. It cannot drive an exact state switch. Sampled states retain their own support and uncertainty, and the viewer must expose the unresolved interval.

A fixed-step model may legitimately apply a transition at a step boundary. Record that boundary as the model's exact time and separately state its timestep/update resolution.

### 9.5 Missing, unavailable, and invalid data

Zero is a value. Missing state is not zero.

Use:

- Omitted optional capability plus an `unavailable` reason for quantities not modeled or recorded.
- A validity mask for missing/invalid values in an otherwise present array.
- A status/reason for unsupported reconstruction.
- Explicit invalid intervals for numerical failure or loss of validity.

Numeric payloads use finite values with validity masks; JSON uses null only where the schema permits absence. A masked payload value has no scientific meaning and must not be plotted or used in interpolation.

A track's segment entry binds its optional mask through `arrays.validity`, and that is the one place: an array descriptor carries no mask reference. A mask belongs to the one entry that names it, as every array does (section 11.2): two tracks that miss the same samples each carry a mask of their own. Masks are `uint8`, contain exactly 0 or 1, and have one value per sampled semantic element, applying atomically to all its components. An entity scalar/vector, a rigid pose, a track of a population and an exchange use `[sample, entity]`; a material-point/curve quantity uses `[sample, point]`; a quantity on a surface's faces or vertices `[sample, face]` or `[sample, vertex]`; and a field given on a grid `[sample, z, y, x]`, beside its grid's static `present` mask over `[z, y, x]`. An exchange always gives its mask. Mask axes and dense index maps must match the record exactly; implicit broadcasting is prohibited. A rigid pose's position and orientation share one combined validity mask, and a quaternion cannot be partially valid. If a parent frame is unavailable, dependent world geometry is unavailable even when its local values are valid; local values may still be inspected as such.

Separate centerline and material-frame tracks may have different masks. A curve must not be drawn across a missing material point as if that segment were known. An invalid sample interrupts interpolation; for `hold`, it makes the value unavailable until a later valid sample instead of extending an earlier valid value through the gap.

An unknown/missing field must not be inferred from a related aggregate. No body roll from heading, no molecular positions from a compartment's inventory, and no flow field from an integrated resistance coefficient.

### 9.6 Completion and numerical failure

Run completion is one of `complete`, `partial`, or `failed`. It is separate from biological validation. The run's `time` is the range it was to cover; `completion.valid_intervals` says where it has state, and `completion.reason` says in words why a partial or failed run has no more, and is required of both. A complete run has the one interval of its whole time. A partial run has at least one. A failed run that saved no valid state has `valid_intervals: []` and may hold no stream, no track, and an empty array index with no data file; it requires no capability. A reader opens it and shows that it failed, with its reason.

A source interrupted during recording may finalize a partial package with explicit valid time intervals. The packager must never mark it complete by inspecting only the last available chunk. Invalid numerical state must not be concealed by smoothing or holding the last good frame indefinitely.

## 10. Quantities, evidence, and model detail

### 10.1 Quantity definitions

Every displayed quantity identifies:

- Physical meaning, unit, entity/domain association, and frame/basis.
- Whether it is a state, instantaneous rate, cumulative integral, categorical state, or diagnostic.
- Sign convention.
- Source track and origin.
- Sampling/reconstruction policy.
- Validation status and evidence where available.

Distinguish amount from concentration, rate from cumulative total, signed work from nonnegative dissipation, and body-relative angular velocity from world-frame angular velocity.

A quantity of three components says so (`components` of `x`, `y`, `z`) with the frame they are expressed in (`basis_frame_id`), and holds its values over `[sample, entity, xyz]`. A category names each of its whole numbers in `categories`, written without leading zeros; a stored number with no name is refused unless it is masked, and a category is shown by its word, never as a number.

A quantity of numbers may hold several named kinds of one thing (`quantity_members@1`, revision 1.7). It lists its `members`, each with an id and a label, and its values then have one more axis, last, named `member`: `[sample, entity, member]`, or over a curve's points or a surface's faces or vertices in the entity's place. The track lists its members once, and no array lists them again. Unit, role, origin, and policy are one for all members, and a mask has one place for each entity: an entity's members are given or missing together. A quantity of one number stays as it is.

A quantity every one of whose entities is a junction (section 6.3) may say how it is signed (`directed`, `junctions@1`, revision 1.7): `from_to` for a flow counted positive from the junction's first end to its second, `to_minus_from` or `from_minus_to` for a difference between the two ends. A quantity that does not say has no direction. A category and a vector never say it.

For `kBT` quantities, retain the temperature and definition used, or a temperature track when necessary. Unit display conversions must be reversible and documented. Unknown units can be shown literally but cannot be silently converted.

The plot/inspector must distinguish saved samples from interpolated values. Any displayed derivative from a cumulative quantity is a declared derived readout with its method and support.

### 10.2 Scientific origin

Origin is declared per track, geometry, or quantity, with inheritance only when explicit:

- `simulated`: native model state/diagnostic.
- `reconstructed`: a specified mathematical mapping of saved state.
- `prescribed`: experiment input, boundary, constraint, or assigned geometry.
- `empirical`: behavior supplied by an empirical model component.
- `observed`: external measured data.
- `illustrative`: presentation context with no corresponding simulated state.

A measured parameter inside a physical law does not make the entire law empirical. Origin describes the displayed relationship/data, and parameter provenance is recorded separately.

Separately means, on the physical approximation that states the law (section 10.3; `MODELLED_PARTS.md`): each number a piece ran with, as `parameters`, its value and its `source` in words, the parameter declared by the manifest and, where the run gives it too, equal to the run's. The component a trajectory depends on is referenced there by the ids of its pieces, each with its role (`model`, `kind`, `law` or `operator`), never by a link or a copy of its text.

Native execution or reconstruction does not erase the status of contributing components. A trajectory that depends on an empirical rule or prescribed motion MUST reference that component and expose its status. `simulated` identifies native output; it is not a claim that every contributing behavior was derived mechanistically. Preserve dependency references through packaging and reconstruction so an empirical behavior cannot acquire an unqualified physical-model label merely by passing through the engine.

Reconstruction metadata names its input track IDs, implementation revision, equations/reference, parameters, assumptions, operating range, and agreement check. The same source state must yield the same exported reconstruction.

### 10.3 Three independent detail declarations

| Declaration | Required content |
| --- | --- |
| Physical approximation | Model/component, parent equations where applicable, resolved/eliminated variables, assumptions, applicable outputs and validity limits, verification/biological evidence; the pieces that compute it by id and role, the numbers they ran with and their source, a short name, and what it reads and what it sets |
| Recording reduction | Sampling policy, selected entities, numeric precision, quantization/filtering, interpolation allowance, and checked error |
| Rendering representation | Primitive/mesh/curve, tessellation, aggregation, visual magnification, and any context-only anatomy |

Zooming may change rendering detail. It cannot silently change physical resolution or claim individually simulated filaments/cells absent from the recording.

A view states the three in its `detail` section: an object with the lists `physical_approximation`, `recording_reduction`, and `rendering_representation`, and nothing else. Each list is required and may be empty.

- An entry has an `id`, unique among the three lists of its view; `applies_to`, which is `"run"` or an object with one or more of `tracks`, `entities`, and `representations`, each a list of ids the view declares; and `says`, the declaration in words.
- The rest of the table is given in named fields where a producer has it. A physical approximation: `model`, `equations`, `validity`, and `evidence` in words, and `resolved`, `eliminated`, and `assumptions` as lists of words. A recording reduction: `stage` (`source`, which is meant where none is given, or `packaging`), `sampling`, `selection`, `precision`, `filtering`, `interpolation`, and `checked_error`, in words. No other list's entry has a `stage`. A rendering representation: `primitive`, `tessellation`, `aggregation`, `magnification`, and `context_only`, true or false.
- A physical approximation may also give five fields (`MODELLED_PARTS.md`): `label`, a short name for the list of what a run models; `pieces`, the pieces of code that compute what it applies to, each `{id, role}` (an id of the form `<namespace>.<word>...@<version>`, never looked up by a validator; in a package that carries `example`, none in `cells`); `parameters`, the numbers they ran with, each `{parameter_id, value, source}`; `reads`, the tracks and fields a component takes in; and `sets`, the tracks it determines and the kinds of event it says. No other list's entry gives any of the five. In two runs of a comparison of the kind `models`, entries of one `id` correspond, as entities and tracks of one id do. How a thing is modelled never changes with the zoom.
- A view with a track of origin `simulated` or `reconstructed` has at least one physical approximation. A synthetic fixture says there that its numbers are invented and that no model was solved.
- The producer writes the physical approximations, its own recording reductions (how often it sampled, in what precision), and what it knows of the rendering. The packager adds its reductions to `recording_reduction`, each with `stage: "packaging"`, and changes no entry of the source. A source package holds no entry of that stage. A reduction is stated here and nowhere else in a view.

Section 12.7 shows the three.

### 10.4 Validation and observations

Numerical validity, physical-model verification, and biological comparison have separate statuses and scopes. A numerical pass does not validate every visible biological process.

Evidence records identify the relevant observable, case/preparation, source, criterion, result, and uncertainty/limitations. Use source references already maintained by the experiment rather than inventing a second scoring system.

Observed data and synthetic observations retain separate identities and origins. Future observation layers need a spatial registration, a physical time mapping, and the basis/uncertainty of those mappings. A freely orbiting user camera is not an experimental camera.

## 11. Binary storage and random access

### 11.1 Initial encoding

The v2 play baseline is JSON metadata plus raw, little-endian typed binary arrays. Compression and Zarr are optional later backends. No base64 payload is required by v2.

Initial dtypes:

- `float64`: time; phase; scientific coordinates or quantities when precision requires it.
- `float32`: permitted for values with a declared error budget.
- `uint8`: masks and small categorical states.
- `uint32`, `int32`: dense indices and integers within their checked ranges.

Stable IDs are strings in metadata. Do not store arbitrary 64-bit entity IDs as floating-point values.

All arrays are C-order. Component order is explicit. Dtype, byte order, shape, offsets, and length must suffice to decode without guessing.

### 11.2 Array descriptors

An array descriptor includes:

- `array_id`.
- `dtype`, `byte_order: "little"`, `order: "C"`.
- Global shape and named axes.
- Dense index maps for component and material axes: a component axis to its components, a curve's points to their ids. An entity axis is not mapped (below).
- Time-stream or static-domain association through its track.
- Chunk descriptors.

A chunk descriptor includes:

- Relative resource path.
- `row_start`, `row_count`.
- `byte_offset`, `byte_length`.
- Time bounds for time-indexed chunks.
- On an array a scale is read from, its least and its most (below).
- Resource identity/checksum through the resource table.

For initial dense time tracks, axis zero is sample. Each array ID belongs to one semantic segment/topology epoch and has an immutable non-time shape, component order, and index mapping. It belongs to that segment through the one track entry, or the one stream segment, that names it: an array named by two is refused, and a chunk descriptor carries no `segment_id`. Chunks partition its sample axis without overlapping global rows. Every array participating in a sampled record has compatible sample/entity/component dimensions. Ordered track `entity_ids` and `frame_ids` MUST agree in identity and order, not merely length, and a curve's arrays' `index_maps` of its points with one another. The ids an index map lists are words, each of them once. A new epoch, entity membership mapping, or point ordering that changes these meanings MUST use new array IDs referenced by the applicable track segment. Do not reinterpret one global array's columns through per-chunk entity maps. A population may instead keep an immutable all-entities table and use lifetimes/masks to represent its active subset.

A static array is one chunk: a curve's material coordinates, the arrays of a surface's epoch, and a population's table. A grid's static `present` mask is one chunk, or, at the play level, cut into bricks (below). A surface's vertex and face axes are not mapped to ids, since its epoch lists them, and neither is a quantity's member axis, since the quantity lists its members.

Three more things hold of every index (`FIELDS.md`, "Storage", with answers 1, 4 and 6; `POPULATIONS.md`, answer 12):

- **An entity axis is not mapped.** A track names its entities once, in `entity_ids`, and a place along an entity axis of its arrays is that list's, in order. No array gives `index_maps.entity`: an index that gives it is refused (`array.descriptor`). A component axis and a curve's points are mapped: a curve's points have no list but its arrays' maps. No other axis is mapped: a map of a `sample` axis is refused too (`array.descriptor`; the lead, 10 December 2026).
- **Each chunk's least and most.** Each chunk of an array a scale is read from gives `value_min` and `value_max`, the least and the most of its values that are read, both or neither, compared as numbers so that `-0.0` and `0.0` are equal (`chunk.range`). These arrays are: a quantity's values that are numbers, with or without members, a value being read where its mask is 1, and with members over the whole chunk; a field's values on a grid, and each of its levels', over the values read where its mask and its grid's `present` are both 1; and an exchange's amounts, over every slot and member of the bodies whose rows are read. No other chunk gives either. The recorder writes them at the source level and the packager at the play level. The colour scale of a quantity of one number is read from them and from no resource, however large the run; one member's own scale is read from the arrays, at most 32 MiB of resources, since the pair is the whole chunk's, and past that it is its quantity's pair, which the legend says.
- **Bricks,** for a field on a grid: `bricks` on an array's descriptor and `brick` on each chunk, a chunk's rows and bricks covering each brick of each row once, nothing padded at the grid's high edge, required by `array_bricks@1`. Large static spatial tiling is taken up so. A field track's values and mask, each level's and a grid's `present` mask may give them, at the play level only; every other array refuses them (`chunk.brick`). Of an array cut into bricks, `chunk.rows` holds that its runs of rows follow on and every chunk of a run gives its rows, and `chunk.length` that a chunk's bytes are its rows times its brick's cells; one brick of one row is at most 4 MiB. The contract's text (`schema/SPATIAL_REPLAY.md`, "The array indexes") has the rules.

### 11.3 Resource identity and integrity

Each play resource is immutable within a finalized package and identified in the resource table by path, byte length, and SHA-256. Every data file an index lists is held to its length and its digest, whether an array names it or not, and none is read further than the length the index gives. A data file is at most 1 GiB, as its index gives its length, and one over that is not read. The recorder writes a source whose arrays pass 1 GiB in more than one data file, each array whole in one, and refuses an array over 1 GiB: its producer cuts that array's stream into shorter segments. A run's JSON documents are identified the same way in the manifest (section 5.7). These are data-integrity checks, not a new source-code attestation system.

The baseline `raw_binary@1` reader fetches each complete, bounded resource, validates its length/digest, and then exposes the arrays within it. The packager groups time chunks into resources small enough for useful random access and declares their sizes. HTTP range reads are reserved for a future capability with explicit subresource integrity. A range response must not be called verified against a whole-file digest unless all required bytes have actually been checked. A reader that plays a run before its whole check has ended holds each chunk it draws to its resource's digest, draws a field's saved row only once its check has held that row, and never says a run sound before its check has ended.

Reuse existing engine provenance for source revisions, dirty diffs, and snapshots. Do not embed hashes of unrelated source files into executable code.

Validate lengths, offsets, bounds, shapes, and declared resource budgets before allocation or GPU upload. A reader must not silently truncate malformed arrays.

### 11.4 Seeking and chunk boundaries

The time index must locate the applicable segment, topology, entity membership, and sample chunk without replaying events from the start.

Each seek loads the required state directly from indexed arrays and metadata. Event records annotate state; the first release does not depend on applying a delta-event history to reconstruct the scene.

Interpolation across a storage chunk boundary is allowed within one continuous semantic segment. Load the adjacent bracketing sample when needed. Do not duplicate global sample rows in the baseline encoding.

The final sample of a run or segment is visible when its support includes that endpoint. A discontinuity uses section 9's left-limit/post-event convention.

### 11.5 Storage adapter boundary

The player asks for a typed track over a physical interval, optionally narrowed to entities. A storage adapter maps that request to resources.

Implement:

- Local directory/file-set resolver.
- Static HTTP resolver using the same package paths.

Use asynchronous loading, cancellation on obsolete seeks, prefetch of nearby intervals, and a configurable cache budget. Eviction must release corresponding CPU and GPU resources. An old asynchronous response must not replace the state from a more recent seek.

Support one consolidated index for large tables when needed; do not require loading every trajectory before the first frame.

## 12. Concrete contract examples

These are synthetic encoding examples, not biological results. They establish names, component order, and references. The implementation must provide equivalent machine-readable fixtures and validate them. Unshown optional sections are not implied.

### 12.1 Experiment manifest example

```json
{
  "format": "cells.experiment_package@3",
  "schema_version": "3.0.0",
  "level": "play",
  "experiment": {
    "id": "future-rotor-example",
    "title": "A recorded motor and body",
    "question": "How does the modeled load change rotation?",
    "description": "Synthetic format fixture; no biological claim.",
    "status": "Synthetic format fixture, not a run of any experiment",
    "judgement": {"judged": false}
  },
  "subjects": [{"id": "subject-0", "label": "Synthetic motor/body model"}],
  "parameters": [],
  "runs": [{
    "run_id": "control-0",
    "case_id": "control",
    "label": "Control",
    "view": "runs/control-0/view.json",
    "parameters": {},
    "replay": "runs/control-0/replay.json",
    "documents": {
      "runs/control-0/view.json": {
        "byte_length": 2874,
        "sha256": "5f1c0d2b7a9e4c36810fd2e3b4a5968778695a4b3c2d1e0f9a8b7c6d5e4f3a2b"
      },
      "runs/control-0/replay.json": {
        "byte_length": 1203,
        "sha256": "0a1b2c3d4e5f60718293a4b5c6d7e8f90112233445566778899aabbccddeeff0"
      },
      "runs/control-0/evidence.json": {
        "byte_length": 512,
        "sha256": "9e8d7c6b5a4f3e2d1c0b9a8f7e6d5c4b3a291807f6e5d4c3b2a1908f7e6d5c4b"
      }
    }
  }],
  "comparisons": [],
  "provenance": {"reference": "runs/control-0/evidence.json"},
  "visibility": "public",
  "licence": "CC-BY-4.0",
  "required_capabilities": [
    "rigid_pose@1",
    "phase_attachment@1",
    "entity_quantity@1",
    "raw_binary@1"
  ],
  "optional_capabilities": [],
  "created_utc": "2026-11-30T00:00:00Z"
}
```

The lengths and digests are placeholders. This example is judged by nobody, so its `judgement` has no answer. It declares no parameter and states no comparison, so both lists are empty, and its one run gives no parameter.

### 12.2 Stream and rigid-pose track example

A fragment of a run view: one stream with one segment, and a track on it.

```json
{
  "streams": [{
    "stream_id": "mechanics",
    "label": "Mechanics, every saved step",
    "segments": [{
      "segment_id": "continuous-0",
      "support": {
        "start_s": 0.0,
        "end_s": 0.02,
        "end_inclusive": true
      },
      "time": "mechanics-time"
    }]
  }],
  "tracks": [{
    "track_id": "body-pose",
    "kind": "rigid_pose",
    "entity_ids": ["cell-0"],
    "frame_ids": ["cell-frame"],
    "parent_frame_id": "world",
    "stream_id": "mechanics",
    "segments": [{
      "segment_id": "continuous-0",
      "arrays": {
        "position": "body-position",
        "orientation": "body-orientation"
      },
      "interpolation": {
        "position": "linear",
        "orientation": "slerp",
        "max_gap_s": 0.01,
        "basis": "Synthetic small-angle fixture"
      }
    }],
    "origin": {"kind": "simulated", "provider_ref": "fixture-provider"},
    "unavailable": []
  }]
}
```

For this example the arrays `mechanics-time`, `body-position`, and `body-orientation` have shapes `[3]`, `[3,1,3]`, and `[3,1,4]`. The sample times are `0`, `0.01`, and `0.02` seconds, so the segment's support runs from the first to the last of them. Orientation components are `x,y,z,w`. A mask, where there is one, is named beside the value arrays as `"validity"`. A production run must supply its actual sampling justification.

A stream split by an event at `0.01` would declare two segments, the earlier one ending in a left-limit sample:

```json
{
  "stream_id": "mechanics",
  "segments": [
    {
      "segment_id": "s0",
      "support": {"start_s": 0.0, "end_s": 0.01, "end_inclusive": false},
      "time": "mechanics-time-s0",
      "terminal_sample_role": "left_limit"
    },
    {
      "segment_id": "s1",
      "support": {"start_s": 0.01, "end_s": 0.02, "end_inclusive": true},
      "time": "mechanics-time-s1"
    }
  ]
}
```

Each track on that stream then gives one entry for `s0` and one for `s1`, each with its own arrays.

### 12.3 Phase and attachment example

```json
{
  "stream": {
    "stream_id": "shaft",
    "label": "Shaft, every saved step",
    "segments": [{
      "segment_id": "phase-0",
      "support": {"start_s": 0.0, "end_s": 0.02, "end_inclusive": true},
      "time": "shaft-time"
    }]
  },
  "track": {
    "track_id": "shaft-phase",
    "kind": "phase",
    "entity_ids": ["shaft-0"],
    "unit": "rad",
    "unwrapped": true,
    "stream_id": "shaft",
    "direction_words": {
      "positive": "counter-clockwise",
      "negative": "clockwise",
      "seen_from": "the positive end of the mount axis"
    },
    "zero_definition": "Recorded initial shaft reference",
    "segments": [{
      "segment_id": "phase-0",
      "arrays": {"value": "shaft-phase-values"},
      "interpolation": {
        "value": "phase_linear",
        "max_gap_s": 0.001,
        "basis": "Constant-rate synthetic fixture"
      }
    }],
    "origin": {"kind": "simulated", "provider_ref": "fixture-provider"}
  },
  "frame": {
    "frame_id": "shaft-frame",
    "parent_frame_id": "cell-frame",
    "phase_attachment": {
      "track_id": "shaft-phase",
      "axis_in_mount": [0.0, 0.0, 1.0],
      "mount": {"position": [0.0, 0.0, -1.0], "orientation": [0.0, 0.0, 0.0, 1.0]},
      "rest": {"position": [0.0, 0.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0]}
    }
  }
}
```

The positive phase turns the shaft frame right-handed about `axis_in_mount` (section 7.4). The words of `direction_words` only label that.

### 12.4 Array descriptor example

```json
{
  "array_id": "body-position",
  "dtype": "float64",
  "byte_order": "little",
  "order": "C",
  "shape": [3, 1, 3],
  "axes": ["sample", "entity", "xyz"],
  "index_maps": {"xyz": ["x", "y", "z"]},
  "chunks": [{
    "resource": "data/mechanics-0000.bin",
    "row_start": 0,
    "row_count": 3,
    "byte_offset": 0,
    "byte_length": 72,
    "time_min_s": 0.0,
    "time_max_s": 0.02
  }]
}
```

The chunk names no segment: `body-position` belongs to segment `continuous-0` because the track entry of section 12.2 names it there. Its entity axis is not mapped: its one place is the track's one entity, `cell-0`. A position gives no least and most: no scale is read from it. Units are declared by the pose/run coordinate convention, not guessed from `body-position`. The referenced resource table supplies its actual length and digest. Other arrays can share a resource at aligned offsets.

### 12.5 Event example

```json
{
  "event_id": "reverse-0",
  "kind": "example.motor_direction_control",
  "timing": {"kind": "exact", "time_s": 0.01, "sequence": 0},
  "entity_ids": ["shaft-0"],
  "origin": {"kind": "prescribed", "provider_ref": "fixture-protocol"},
  "state_change": {"from": "forward", "to": "reverse"},
  "continuity": [
    {"track_id": "shaft-phase", "continuous": true},
    {"track_id": "shaft-angular-velocity", "continuous": false}
  ],
  "source_resolution_s": 0.001
}
```

An event reference requires the referenced track to exist in the complete fixture/package. In the complete fixture the stream that carries `shaft-angular-velocity` has a segment boundary at exactly this `time_s`, the same float64 number (section 9.1). This fragment illustrates the convention; it is not a substitute for the post-event samples.

### 12.6 Capability naming

Capabilities use `name@major` identifiers, a name of lower-case letters, digits, and underscores that begins with a letter and a whole number from 1 (`^[a-z][a-z0-9_]*@[1-9][0-9]*$`). The first schema release must publish one registry containing exact names and meanings. The first release implements these eleven:

| Capability | A package that requires it holds |
| --- | --- |
| `raw_binary@1` | Arrays as little-endian binary resources with an index, each resource read whole and checked |
| `entity_quantity@1` | Scalar, categorical, or vector quantities on entities, on a stream |
| `events@1` | Exact events, and events located only within an interval |
| `phase_attachment@1` | An unwrapped phase track and a frame turned by it about a mounted axis |
| `rigid_pose@1` | Position and full orientation of a frame over time |
| `position@1` | Position of an entity over time, with no orientation |
| `direction@1` | A unit direction over time, drawn as a heading with no roll |
| `curve_geometry@1` | A centerline of fixed point count within a topology epoch |
| `material_frames@1` | An orientation at each point of a curve |
| `curve_quantity@1` | Quantities at the points of a curve |
| `lifetimes@1` | Entities that are born or retired within the run |

Revision 1.7 adds five:

| Capability | A package that requires it holds |
| --- | --- |
| `sheet_geometry@1` | A surface of polygons with topology epochs, its vertices static or sampled |
| `surface_quantity@1` | Quantities on the faces or the vertices of a surface |
| `shape_forms@1` | Six more forms of a shape (an ellipsoid, a cylinder, a ring, a cone, a box and a helix), and a shape drawn so that what lies inside it can be seen |
| `quantity_members@1` | Quantities of numbers over a named axis of members, each member with an id and a label, given or missing together |
| `junctions@1` | Junctions: entities that join two others, each end named by a relationship of its own kind, with how a quantity of them is signed, and a straight seam where the two ends share no edge |

Revision 2.0 adds six (`FIELDS.md`, answer 2; `POPULATIONS.md`; `BODY_MODELS.md`). Section 5.6 says what requires each, by its presence: an epoch of a field that gives `rule` or `grid`, a track of kind `field` or `exchange`, an array that gives `bricks`, a population and what names one, and a view's body models.

| Capability | A package that requires it holds |
| --- | --- |
| `field_rule@1` | A quantity in space, a field, given in an epoch by a rule of the contract's table (a uniform value, a gradient or a step), everywhere or in a box |
| `array_bricks@1` | Arrays cut into bricks along the axes of a grid, each chunk one brick of a run of rows, a brick at the grid's high edge holding only the cells there are |
| `field_grid@1` | A quantity in space, a field, given in an epoch on a regular grid of cells or of nodes, its samples on a track of kind field, with a static mask of where the medium is and coarser levels the packager makes |
| `field_exchange@1` | An exchange between bodies and a field given on a grid: for each body and each row, the cells it met since the row saved before and the amount that moved with each, signed |
| `populations@1` | Many like bodies as a population: a domain whose epochs each give a table of members in typed arrays, each member an entity whose id is the population's and its number, and tracks and shapes that name the population in place of its members |
| `body_model@1` | A view's body models: an entity that may be drawn with a viewer's model of a kind of body the registry names, its frames and tracks bound to the kind's ports, an illustration |

The registry of kinds of body, with each kind's ports, the forms its shape may take, the surfaces it may stand for, its parts' roles, and its places with the displays each takes, is in the same registry (`body_kinds`). What models a part (section 10.3) needs no capability.

Reserved, with no reader: the other families of section 4.2. No name is reserved: revision 1.6 reserved `sheet_geometry@1`, which revision 1.7 defines. `field_vector@1` is named and not defined: a field whose quantity gives `components` is refused by that name. A package that requires a capability the contract does not define is refused with its name.

The same registry lists the engine's own entity types and event kinds, the names that begin with `cells.` (sections 6.1 and 9.3). A validator refuses one it does not list. The first two:

| Name | Meaning |
| --- | --- |
| `cells.rotor` | An entity type: a rotor of the engine's transporter kind |
| `cells.control_set` | An event kind: a scheduled control takes a new value, such as a torque or a lock, with the control and its values in the event's `state_change` |

Optional external asset or field capabilities require their own names and versions. A reader must not accept an unknown required interpolation or topology rule under a familiar capability.

### 12.7 Detail declarations example

```json
{
  "detail": {
    "physical_approximation": [
      {
        "id": "overdamped-shaft",
        "applies_to": {"tracks": ["shaft-angle", "shaft-angular-velocity"]},
        "says": "The shaft turns with no inertia: its speed is the torque on it over its drag.",
        "model": "example.overdamped_shaft",
        "eliminated": ["angular momentum"],
        "validity": "Speeds at which drag dominates inertia."
      }
    ],
    "recording_reduction": [
      {
        "id": "every-step",
        "applies_to": "run",
        "says": "Every accepted step is saved, as 64-bit numbers.",
        "sampling": "every accepted step",
        "precision": "computed and stored as float64"
      }
    ],
    "rendering_representation": [
      {
        "id": "shaft-shape",
        "applies_to": {"representations": ["shaft-capsule"]},
        "says": "The shaft is drawn as a plain capsule. Its size is chosen for the picture.",
        "primitive": "capsule",
        "context_only": false
      }
    ]
  }
}
```

## 13. Viewer behavior

### 13.1 Opening an experiment

Where a package may be opened depends on the page:

- The page served by the local server provides an Open experiment action for a local package directory and for a package address on that server. It loads no analytics script.
- The public page provides neither. It plays the packages staged with it, and writes a run's ID in its address only for those. A reader on a public page refuses a manifest marked private, whatever else is true of it.

An unlisted page, a third kind beside these two (the owner's decision of 11 December 2026), plays exactly one package: the one at its own address, `/experiments/<UUID>/package/`, its UUID of version 4 in lower case read from the page's own path. It may play a manifest marked private, where the owner has put the package's files in the folder of unlisted experiments on the server. It takes no package from a word of its address, offers no open action, lists nothing, loads no analytics script, and asks not to be indexed. It is an unlisted link, not a login: whoever has the address can open the experiment.

Load the manifest and capability requirements first. Show the experiment question, cases, completion/validation status, and available views before fetching large arrays.

If required capabilities are missing, identify them by name and explain which view is unavailable. Optional omissions remain inspectable. Do not replace unsupported spatial motion with an invented sheet layout.

The package supplies the experiment description, case names, units, quantity labels, and citations. The viewer supplies interaction and generic rendering, and its opening view is its own unless the package's document of hints says otherwise. A run's view declares no camera preset: presets are how a package is first shown and not what a run recorded (`SHAPES.md`, "Camera presets: where they went"), and the document of hints gives them. It shows a package's text as text and offers only the links section 5.7 allows.

The runs a package opens on are read from its manifest alone. A package that states comparisons opens on its first: a control's control and the first other case, or the first two cases of a sweep or of two models; a case's run is the first of its runs in the manifest, and a case that is a refused pick alone opens as refused and shows no run. A package that states none opens on its first two runs. The opening and the default opening run are stated exactly in the contract's text (`visualizer/schema/SPATIAL_REPLAY.md`, "Parameters and comparisons"; the lane's choice, confirmed by the lead on 10 December 2026).

A package may say how it is best first shown, in its document of hints (`PRESENTATION.md`, with the lead's answers 19 to 22): the runs or the comparison it opens on, the time and its side, a camera preset, what is kept in the middle, what is coloured by, the fields shown, and the charts shown first, in the one form the viewer's charts are asked for in. Each points at what the package declares; a run that does not declare what a hint names shows nothing for it, and says why. The view opens as hinted once and says so, with one press to its own opening; an address that states the view comes first; and nothing hinted hides, moves or rewords an honest mark (`PRESENTATION.md`, "How the line is kept"). A document whose meaning is wrong is dropped whole with a note, and the package opens as the viewer opens any. The camera presets a package declares are that document's (section 13.2).

### 13.2 Shared controls

Support:

- Play/pause and physical-time scrubber.
- Playback speed, including slow motion.
- Step to the previous/next saved sample of the selected stream. A left-limit sample at a segment boundary is reached with the playhead's side `before` (section 9.3).
- Jump to event and start/end of a valid interval.
- Camera orbit and follow-selected-entity.
- Physical scale bar.
- Quantity selection, legend, picking, and linked plot cursor.
- Recorded-sample inspection.
- Reset to the opening view, and the camera presets the package's document of hints declares.

The displayed physical time must remain visible during slow motion. Camera movement and display magnification must not alter simulation coordinates.

### 13.3 Rendering modes

Initial modes:

1. World view: trajectories and current geometry in the declared physical frame.
2. Follow-object view: same state with a moving camera.
3. Mechanism/quantity view: selected physical quantities and attachment frames.
4. Two-arm comparison: separate run states sampled on one comparison playhead.
5. Trace view: for quantities or experiments that have no supported spatial trajectory.

Comparison defaults to equal physical time relative to each run's declared origin. Event alignment is optional and must state its offset/basis. Missing time support in one arm remains missing; do not stretch time to make curves line up.

The renderer may use instancing and shared meshes. It must not require one scene-graph object per biological entity.

### 13.4 Fast rotation

Reuse the existing swept-form/blur strategy when display sampling would make marks appear stationary or reverse direction. The strategy uses recorded phase/rate and physical playback speed. It does not integrate a replacement motor.

The swept form is chosen from the angle swept during the display frame: the sum of the absolute changes of the recorded phase over the stretch of physical time the frame covers, within one segment. It is not the net change, which a reversal inside the frame would hide. A jump of the playhead is no motion: the frame after a seek, and every frame while paused, draws the marks sharp at the recorded phase. The thresholds and the fade are the existing module's, unchanged.

At low enough displayed speed, material markers follow the recorded/reconstructed phase. At high speed, a swept representation may replace unresolved marks while quantitative rates remain available.

Frame-rate differences, dropped display frames, pausing, and reverse seeking must not change the physical result.

### 13.5 Scientific inspection

A selected object/quantity exposes:

- What it represents.
- Origin of shape and dynamics.
- Physical model/LOD and known omissions.
- Unit, reference frame, and sign convention.
- Source sample time or interpolation method.
- Relevant experiment/scientific status and source references.
- Any visual magnification or aggregation.

Keep the normal playback UI readable. Detailed provenance belongs in an inspector, with concise status cues in the main view.

## 14. Provenance, access, and publication

Each source run must identify:

- Experiment/case/replicate and applicable random-seed policy.
- Experiment repository revision.
- Cells engine revision.
- Model/provider IDs and revisions, including private providers.
- Existing immutable specification/input identity and source snapshot/dirty-diff references. A run of the Cells engine names its frozen source snapshot by identity and never by its path: `git_revision`, the commit; `clean`, with `patch_sha256`, the SHA-256 of the checkout's patch (of an empty file where it was clean); and `snapshot_manifest_sha256`, the SHA-256 of the snapshot's own manifest, which holds the digest of every frozen file. A plain `snapshot_name` may be added.
- Parameters and initialization.
- Solver/update policy, precision, and backend.
- Reconstruction and recorder versions.
- Numerical and biological evidence/status.

A play package adds packager version, source-package identity, and its own reductions, stated in the play view's `detail` (section 10.3). Camera presets and color choices do not become model parameters.

Private provider code need not be distributed for a recorded replay to play. Its identity and the scope of evidence must still be available to the intended audience. Missing source access must not be represented as independently verified code. A producer whose models are not pieces of Cells states their identities in the package's provenance in its own words; a validator holds only that the fields are present.

Follow the existing `visibility`/`licence` convention: local/private playback may use private packages; public staging must not publish a package marked private or lacking publishable terms, and the staging tools refuse both. That refusal is built in Milestone 0, before any such package exists. The viewer does not infer sharing authorization from the existence of a URL.

The size a public v2 package may have on the site is capped at 256 MiB, and the packages of one release at 1 GiB together (`visualizer/tools/lib/site_packages.mjs`; `visualizer/docs/HOSTING_AND_API.md`, section 11); the cap is to be measured again against the first real package. Fixtures kept in the repository stay small.

This specification authorizes no publication or messaging action. It defines the behavior of tools the agents will implement.

## 15. Future examples

These examples are requirements on extensibility, not implementation requests for the first release.

### 15.1 A single cell with moving parts

Use entities for cell body, motors, shafts, and filaments; frames for world/body/mounts; pose and phase tracks; curves/material frames; chemical and energetic quantities; and events for direction changes or interventions.

An experiment that supplies only some of these advertises that scope. An experiment with an empirical component keeps that component's origin visible.

### 15.2 A population of cells in an anatomical context

The same contract must be able to describe:

- A specimen and anatomical context, possibly measured or illustrative.
- Individual or explicitly aggregated cell entities.
- Cell trajectories and lifetimes.
- Division/death/state transitions with lineage.
- Anatomical-region membership independently of world motion.
- Environmental or tissue-associated fields.
- Observed microscopy/reference layers with stated spatial/time registration.
- A changing surface as an optional representation of an underlying entity collection or field.

Cell identity is independent of render index. Moving into a new tissue does not imply birth, death, or frame reparenting. A changing surface must identify whether it is computed geometry, a segmentation, or a visual envelope.

### 15.3 A whole organ, later

The contract must permit:

- Organ/tissue/domain identity distinct from mesh vertices.
- Reference anatomy and current deforming geometry.
- Electrical quantities attached to tissue material.
- Mechanical displacement, stress/strain, and orientation/fiber fields with explicit bases and units.
- Fluid quantities on their own domains.
- Contacts, boundary conditions, and interventions where supplied by the model.
- Topology epochs or remeshing when necessary.
- Independent recording cadences across coupled physical subsystems.
- Spatial LOD and local origins for scalable viewing.

These capabilities require additional implementations and validation. The viewer must not create a motion, a flow, or an electrical wave when the model did not supply it.

## 16. Implementation sequence and acceptance

### Milestone 0 — Freeze the v2 contract and make a small end-to-end slice

Deliver:

- Readable schema documents and machine-readable JSON Schemas.
- Exact capability registry.
- Small producer API and source/array examples.
- Packager, raw binary reader, and minimal spatial view.
- One newly created small Cells physical fixture: a development run of the engine's overdamped rotor (`MILESTONE_0.md`).
- Explicitly synthetic conformance fixtures for edge cases, and for the capabilities no engine model yet supplies.
- The staging tools' refusal of a private or unlicensed package.

The real fixture establishes the actual physics-to-replay path for a recorded phase, quantities on an entity, accounting readouts, and exact events. Synthetic fixtures test poses, headings, positions, curves, and material frames, and encoding, event ordering, and invalid-input handling; label them accordingly. Nothing the viewer shows of a synthetic fixture is a result.

### Milestone 1 — A fresh experiment from a producer

Choose, with the first producer to use the contract, its next suitable experiment; do not convert an earlier result.

The producer emits only physically supported capabilities. Aim for a case with rigid motion, a rotating part, or a curve, with quantitative state and a control/perturbation comparison, without making every capability mandatory.

Deliver a portable package playable without the producer's checkout, with model scope, actual source versions, and linked physical quantities.

### Milestone 2 — Deformation and broader biological identity

M0/M1 implement and test the required fixed-connectivity curve/material-frame contract using small conformance fixtures. M2 qualifies those capabilities against a future experiment of a deforming curve and its scientific source. Add meaningful lifecycle and field/domain fixtures so that subsequent tissue work has a tested contract.

Implement package archive convenience if useful. Add the first additional biological lane when it has suitable new outputs.

### Milestone 3 — Fields and tissues as demanded

Add selected mesh/grid/network and population capabilities for a real future experiment. Implement the renderer, schema validation, producer mapping, and conformance data for each capability together.

Choose alternate storage and spatial streaming using measured package sizes/access patterns. Do not make Zarr, OpenUSD, or a volume renderer prerequisites for Milestone 1.

### 16.1 Required acceptance tests

Tests should resolve these concrete risks. Reuse existing test infrastructure and keep fixtures small.

The rows below are held by one table of conformance fixtures, a few test files, and one browser check, not by a test file for each row (`MILESTONE_0.md` maps every row):

- **The fixtures are the contract between the two validators.** One folder of small packages: valid ones, and others with one breach each. The packager's validator (Python, standard library only) and the reader's (JavaScript) read the same folder and must agree on every package, breach by breach.
- **The schema files are documentation that is held true.** A test holds each JSON Schema file to what the validators enforce.
- **Producer neutrality is shown once,** on Milestone 0's run, by a test under the engine's tiers.

| Test | Required result |
| --- | --- |
| Producer neutrality | Recording on/off preserves the physical trajectory, RNG/event behavior, and scientific outputs under the experiment's existing numerical contract |
| Source agreement | Decoded values at saved times match source state/reconstruction within declared export tolerances |
| Coordinate convention | Nontrivial parent/child rotations and translations compose correctly; handedness, shaft direction, and scale are correct |
| Full orientation | Body roll survives export; heading-only input is not accepted as full pose |
| Phase preservation | Multiple complete revolutions and reversal survive encoding, seeking, and slow/fast playback |
| Multirate sampling | Different streams are evaluated on physical time with their own interpolation and validity |
| Exact event boundary | The exact event time is post-event; left-limit and subsequent samples remain distinct |
| Interval event | An uncertain event remains an interval and cannot drive an invented exact switch |
| Lifetimes and identity | IDs remain stable across chunks; dead entities disappear at the declared boundary; lineage does not reuse IDs |
| Geometry/material identity | Curve points/material frames preserve correspondence; a topology switch never blends unrelated indices |
| Random seek | Opening at a middle time equals sequential playback to that time without replaying the entire history |
| Async seek | A slow response for an old seek cannot overwrite a later seek |
| Missing data | Masked/absent data remains unavailable; no zero-fill or invented continuation |
| Accounting readouts | Work, stored energy, dissipation, and material totals match the experiment's source diagnostics |
| Capabilities/version | Unsupported required features and v1 input are rejected clearly |
| Partial/failed run | Valid intervals and completion status remain accurate |
| Storage integrity | Corrupt sizes, offsets, shapes, resource digests, or indexes are detected |
| Standalone playback | A finalized play package loads with no engine or provider checkout |
| Bounded resources | Memory/cache usage plateaus during repeated seeks; obsolete arrays/GPU objects are released |
| Portability | The same package works through local and HTTP resource adapters |

Record measured load/seek/render performance on the actual test environment and dataset size. Establish budgets from that baseline. Do not claim performance at a larger scale from a small fixture.

### 16.2 Definition of done

The implementation is complete for its declared milestone when:

1. A future experiment produces the supported source data in its normal run.
2. The schema and validator accept it and reject the meaningful invalid fixtures.
3. The packager produces a self-describing portable result.
4. The viewer plays, seeks, inspects, and compares supported tracks correctly.
5. Numerical/scientific status and missing information remain visible.
6. New experiments using the implemented primitives require data/producers, not custom viewer scenes.
7. Documentation and examples use the implemented v2 names exactly.
8. No legacy conversion work is part of acceptance.

## 17. Producer requirements for future experiments

This is the producer-side agreement to coordinate with the visualization agent.

### 17.1 Design-time declaration

Before a future experiment runs, declare which replay capabilities it will supply and choose recording cadence for those observables. An experiment may supply any subset of the capabilities below.

| Supplied capability | Required capture |
| --- | --- |
| Scalar/chemical state | Defined quantity, units, entity association, physical timestamps, state/rate/integral meaning |
| Shaft rotation | Signed unwrapped phase, axis/mount/reference frame, time support, direction convention and modeled switching |
| Full rigid motion | Position and full orientation, frame, geometry, entity IDs |
| Position/heading motion | Recorded position where modeled, heading as a separate directional quantity where modeled, named physical frame, stable identity; unresolved roll remains unavailable |
| Curve deformation | Time-resolved native geometry/state appropriate to the model and an evaluated centerline for playback; stable material coordinates and applicable local material frames. Where reduced state reconstructs geometry, retain that state and its dependencies in source evidence |
| Material spin/twist | Material-frame state or supported reconstruction; centerline tangent alone is insufficient |
| Environment | The modeled field/domain or an explicitly supported declared input; local concentration traces are not a complete field |
| Discrete changes | Actual modeled time/order/resolution, affected entities/tracks, transition and continuity |
| Constraints/interventions | What is held or imposed, timing/frame, and modeled work/force contribution if available |
| Population | Individual IDs and actual trajectories, or explicitly declared statistics/aggregation |

### 17.2 Capture in the ordinary execution path

Add a passive observer/writer to the future run. Preserve full time-dependent states needed by its declared capabilities when they exist. Do not reduce them to selected landmarks, a body axis, mean speed, or initial/final modes if those summaries lose the advertised motion.

Use the shared v2 APIs and IDs. Do not invent a lane-only animation schema. Keep source quantities at their scientific precision, with float64 physical times and phase.

Recording must not change the solver or consume its RNG stream. A later exporter must not need to rerun the experiment to recover information that should have been recorded.

### 17.3 Reconstruction and missing state

Physical reconstruction is permitted. Examples are recovering a body's pose from eliminated mechanical velocities or evaluating a reduced rod into a centerline. Record dependencies, equations/implementation revision, parameters, approximation, and agreement checks.

For the first release, export evaluated geometry into generic tracks. The browser must not execute a producer's code.

Do not infer:

- Roll from a body axis.
- Material spin from a curve tangent.
- Full revolutions from sparse wrapped orientation.
- Individual particle positions from compartment stocks.
- Surrounding flow from only aggregate resistance.
- Individual trajectories from population averages.
- A mechanism from an empirical rule.

Mark absent capabilities as unavailable. Keep prescribed geometry, empirical components, observed references, and illustrative anatomy distinct from simulated/reconstructed motion.

### 17.4 Time, switches, and interventions

Record the simulator's actual event timing or its actual temporal interval/resolution. Distinguish integration steps, slower component updates, observation samples, and display frames.

A prescribed control that changes on a schedule, such as an applied torque, a lock, or a held value, is recorded from the experiment's own schedule. Each change is an exact event of origin `prescribed` at its step boundary. The control's value is a `hold` track with a sample at each change and one at the end of its support.

A quantity that jumps where a control changes, such as a speed that follows a torque, has two rows at that time in the package (section 9.1) and one in what a run saved. The producer says which of the two the saved row is, and masks the other. The Cells engine saves the value of the step that starts there: that row is the later segment's first sample, and the earlier segment's last sample, its limit from the left, is masked and never filled in. A quantity that is constant between changes is a `hold` track, and only its segments that end in such a limit need a mask. A total that does not jump holds the saved value in both rows. The last change of a run lies strictly inside it, so that the run's last sample lies in its last segment.

Capture enough samples or a declared reconstruction to preserve rapid motion and reversals. Include appropriate pre/post state at discontinuities. Matching sampled states of a switch do not establish that no switch occurred between them.

Retain energetic bookkeeping for interventions. Show model diagnostics from the same run; do not recompute a competing visualizer ledger.

### 17.5 Provenance and checks

Preserve the producer's actual revision, the Cells revision, provider versions, input/spec identity, parameters, seed policy, solver/backend/precision, reconstruction/export versions, and numerical/biological status.

For each capability a producer supplies, it adds one small reference fixture to the shared conformance table of section 16.1, covering observer independence, source agreement, units/frames, phase/event fidelity, reconstruction accuracy, ledger consistency, missing-data behavior, and completion status. A test suite for each capability is not asked for.

Only future experiments are in scope. No historical conversion, rerun, or v1 compatibility is requested.

## 18. Sources and design basis

The normative design choices in this document are proposals implementing the owner's direction. Repository references below support the existing-architecture observations, rather than claiming v2 is already implemented.

### Cells baseline

- [Run-view writer](https://github.com/Eidosoma/Cells/blob/bfea75661e0abcb3e5ebcd73da1dfa6eb5b6a0fb/src/cells/records/run_view.py)
- [Existing run-view contract](https://github.com/Eidosoma/Cells/blob/bfea75661e0abcb3e5ebcd73da1dfa6eb5b6a0fb/visualizer/schema/RUN_VIEW.md)
- [Existing experiment-package contract](https://github.com/Eidosoma/Cells/blob/bfea75661e0abcb3e5ebcd73da1dfa6eb5b6a0fb/visualizer/schema/EXPERIMENT_PACKAGE.md)
- [Prior package decisions](https://github.com/Eidosoma/Cells/blob/bfea75661e0abcb3e5ebcd73da1dfa6eb5b6a0fb/visualizer/docs/EXPERIMENT_PACKAGE.md)
- [Current source adapter](https://github.com/Eidosoma/Cells/blob/bfea75661e0abcb3e5ebcd73da1dfa6eb5b6a0fb/visualizer/tools/adapt_run.py)
- [Browser run representation](https://github.com/Eidosoma/Cells/blob/bfea75661e0abcb3e5ebcd73da1dfa6eb5b6a0fb/visualizer/src/replay/run.js)
- [Shared player](https://github.com/Eidosoma/Cells/blob/bfea75661e0abcb3e5ebcd73da1dfa6eb5b6a0fb/visualizer/src/replay/player.js)
- [Current replay renderer](https://github.com/Eidosoma/Cells/blob/bfea75661e0abcb3e5ebcd73da1dfa6eb5b6a0fb/visualizer/src/lenses/replay.js)
- [Fast-rotation drawing policy](https://github.com/Eidosoma/Cells/blob/bfea75661e0abcb3e5ebcd73da1dfa6eb5b6a0fb/visualizer/src/layers/machine_motion.js)

### External formats considered

- [Simularium trajectory format](https://github.com/simularium/simulariumio/blob/main/file_format.md)
- [glTF 2.0 specification](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)
- [Zarr core specification](https://zarr-specs.readthedocs.io/en/latest/v3/core/)
- [OME-Zarr 0.6 specification](https://ngff.openmicroscopy.org/specifications/0.6/index.html)
- [OpenUSD time samples and clips](https://openusd.org/release/user_guides/time_and_animated_values.html)
- [VTK.js temporal dataset reader](https://kitware.github.io/vtk-js/api/IO_Core_HttpDataSetSeriesReader.html)

These remain interoperability/storage options. The first release is the shared Cells semantic contract with a simple binary play encoding.

