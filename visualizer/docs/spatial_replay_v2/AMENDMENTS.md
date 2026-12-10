# Spatial replay v2: what each revision changed in the specification

The review of 30 November 2026 found thirteen gaps in revision 1.0 of `SPECIFICATION.md`. The owner asked for
their fixes to be written into the specification's own text (`DECISIONS.md`, decision 6). Revision 1.1 has them.
This file is the record of what changed: for each fix, the gap, what the text now says, and where.

**The specification is the text that holds.** Where this record and it differ, the specification is right.

**The engine lead agreed the ten that touch the source contract** on 1 December 2026 (`FOR_THE_LEAD.md`,
question 1), with the changes of revision 1.5, listed below under "Revision 1.5". The other three are the viewer's
own and awaited nobody.

| | Fix | Now in the specification | Awaits |
| --- | --- | --- | --- |
| A1 | A stream owns its segments | §9.1, §9.2, §9.3, §5.5, §11.2, §12.2 to §12.4 | The lead agreed, 1 December 2026 |
| A2 | A mask is bound in one place | §9.5, §11.2 | The lead agreed, 1 December 2026 |
| A3 | A playhead that can rest just before an event | §9.3, §13.2 | Nobody |
| A4 | Times are equal as numbers, with no slack | §9.1, §12.5 | The lead agreed, 1 December 2026 |
| A5 | One convention for a positive turn | §7.2, §7.4, §12.3 | The lead agreed, 1 December 2026 |
| A6 | The swept form is chosen from the angle swept | §13.4 | Nobody |
| A7 | A package is made at one stated time | §5.3 | The lead agreed, 1 December 2026 |
| A8 | A package is read as untrusted input | §5.7, §5.3, §11.3, §13.1, §12.1 | The lead agreed, 1 December 2026 |
| A9 | A run with no physical clock is outside v2 | The scope line, §1 | The lead agreed, 1 December 2026 |
| A10 | One table of fixtures holds both validators | §16.1, §17.5 | The lead agreed, 1 December 2026 |
| A11 | What the manifest and the view keep of the first contract | §5.3, §5.4, §12.1 | The lead agreed, 1 December 2026 |
| A12 | Sheets of cells: the first capability after Milestone 1 | §1.1, §4.2, §12.6 | The lead agreed, 1 December 2026 |
| A13 | Where a package may be opened | §13.1, §14 | Nobody |

The commit that wrote revision 1.1 shows every changed line of the specification in its diff.

## A1. A stream owns its segments

**The gap.** §9.1 said a stream declares named segments, each with its own times. No stream was ever shown. The
examples put the support and the time array on each track, and the segment again on each chunk. Two tracks of one
stream could state two supports for one segment.

**Now.**

- The run view has a `streams` list. A stream states each segment once: its id, its support and its time array.
- A track names its stream and gives, for each segment, its value arrays, its mask and its interpolation. It has no
  support and no time array of its own.
- A segment's support starts at its first time and ends at its last. `hold` no longer reaches past the last
  sample: a value that holds until a later time is stated by a sample at that time (§9.2).
- Every track on a stream is split where the stream is split. A track that should not be split goes on a stream of
  its own.
- A chunk carries no `segment_id`. An array belongs to one segment through the one entry that names it.
- The examples of §12.2 to §12.4 follow, with a split stream shown.

## A2. A mask is bound in one place

**The gap.** §9.5 bound a mask through the track segment's `arrays.validity`, and §11.2 also listed a mask
reference on the array descriptor.

**Now.** The track's segment entry is the one place. An array descriptor carries no mask reference. One mask may
serve several tracks of one segment only where their sample and entity axes are the same.

## A3. A playhead that can rest just before an event

**The gap.** At an exact event the state shown is the state after it. The earlier segment's last sample, the left
limit, has the same time as the later segment's first, so "step to the previous saved sample" could not reach it
with a playhead that is one number.

**Now.** The playhead is one 64-bit time with a side, `at` or `before` (§9.3). Playing and scrubbing give `at`.
Stepping to a sample, or choosing one in the inspector, may give `before` at a segment boundary, and the picture
says so in words. The vesicle replay already lets two rows at one time be looked at one by one
(`visualizer/schema/ASSEMBLY_RUN.md`, "Vesicle replays in recorded seconds").

## A4. Times are equal as numbers, with no slack

**The gap.** §9.1 forbade a global time slack. Without one, a boundary written twice must be the same number both
times, and nothing said so. An event at 0.01 and a segment that starts at 0.010000000000000002 would leave a sliver
of time that belongs to neither.

**Now.** Times are recorded in seconds as 64-bit numbers and no tool converts their unit. One boundary is one
64-bit number wherever it is written. A JSON number is the shortest text that reads back as the same number, and no
document holds `NaN` or `Infinity`. The validator compares bit for bit and names both places where two differ.

## A5. One convention for a positive turn

**The gap.** §12.3 gave `positive_rotation` as a sentence. A reader cannot act on a sentence, and the direction of
a shaft is the classic error.

**Now.**

- A positive phase is always a right-handed turn about `axis_in_mount` (§7.4). `positive_rotation` is gone.
- Unit vectors and unit quaternions are held to a stated bound on the norm: 1e-9 in 64-bit arrays and in JSON,
  1e-5 in 32-bit arrays (§7.2).
- Words for the two directions are a label, `direction_words`, which the viewer shows as given.
- Where the model has an angle and no geometry, the mount frame is declared as illustration and the package says
  that the direction drawn is a convention of the picture. The engine's rotor is such a model
  (`FOR_THE_LEAD.md`, gap 2).

## A6. The swept form is chosen from the angle swept

**The gap.** §13.4 reused the swept form of `visualizer/src/layers/machine_motion.js` "using recorded phase/rate".
That module's test is the turn in one display frame at a constant rate. A recording can reverse inside a frame, and
a seek moves the playhead with no motion at all.

**Now.** The measure is the sum of the absolute changes of the recorded phase over the time the frame covers,
within one segment. A jump of the playhead is no motion. The thresholds and the fade are that module's, unchanged.

## A7. A package is made at one stated time

**The gap.** `created_utc` was "package creation timestamp". A packager that reads the clock gives different bytes
each time it runs, and the first path's adapters are tested by packaging to the same bytes.

**Now.** `created_utc` is the time the producer finalised the source package, written once. The play package copies
it and adds no time of its own. Packaging one source with one packager revision gives the same bytes.

## A8. A package is read as untrusted input

**The gap.** The specification kept resources inside the package and checked sizes before allocating. It had no
rule for links, for the size of a JSON document, or for how a package's text is shown. Its digests covered the
binary resources and not the documents that say how to read them.

**Now.** A new section, §5.7: paths stay inside the package, links are refused, documents have size limits, text is
shown as text, and the play manifest gives the length and digest of each run's JSON documents (`documents`, on the
run entry).

## A9. A run with no physical clock is outside v2

**The gap.** v2 counts time in seconds everywhere. Some runs have no physical clock and count steps or events: the
assembly lineages do, and the viewer's player keeps a counted time base for them
(`visualizer/src/replay/player.js`).

**Now.** The scope line and §1 say that v2 is for runs with a physical clock. A run counted in steps keeps its own
contract (`visualizer/schema/ASSEMBLY_RUN.md`) until a capability for a counted time base is asked for.

## A10. One table of fixtures holds both validators

**The gap.** §16.1 lists twenty tests and §17.5 asked for a set of checks for each capability. The project keeps
its test suite small (`AGENTS.md`). There are also two validators, in two languages: the packager's in Python,
standard library only, and the reader's in JavaScript. The engine's environment has no JSON Schema library.

**Now.** The fixtures are the contract: one folder of small packages, valid and breached, that both validators
read and must agree on. The schema files are held true by a test. §16.1's rows are rows of that table and of one
browser check (`MILESTONE_0.md` maps each). A producer adds one fixture for each capability it supplies. The
recorder is shown passive once, by an engine test.

## A11. What the manifest and the view keep of the first contract

**The gap.** Decision 4: the manifest and the run view had no named place for what the first contract carries and
the viewer shows.

**Now.** The manifest has `experiment.status`, `experiment.judgement` (`judged`, `answer`, `summary`, `source`),
`experiment.group` and `refused` (§5.3). A run view may carry `laws`, `constants` and `unstated` (§5.4). The
manifest also keeps `visibility` and `licence` under the first contract's names, where revision 1.0 wrote
`access.visibility` and `access.license`. The names are the lead's to settle (`FOR_THE_LEAD.md`, question 3).

## A12. Sheets of cells: the first capability after Milestone 1

**The gap.** Decision 1: release 1 has no geometry for a sheet of cells.

**Now.** §4.2's table of reserved capabilities starts with sheets: static polygons for a set of entities, and
links between pairs of entities, as `cells.run_view@1` states them today. Its working name is `sheet_geometry@1`.
It is specified when it is built. §1.1 says that the first replay path stays until then.

## A13. Where a package may be opened

**The gap.** Decision 5: §13.1 offered "Open experiment" for a folder and an address on every page, and nothing
refused a private package.

**Now.** The local server's page offers it and loads no analytics script. The public page plays only the packages
staged with it, and a reader there refuses a manifest marked private (§13.1). Staging refuses a package that is
private or states no licence (§14).

## Also written in

These follow the owner's decisions and the gaps found in the engine. They close no gap of the contract's own.

| Change | Where |
| --- | --- |
| The first replay path stays; each v2 part is a new module beside the file that does that work today (decision 1) | The scope line, §1.1, §2 |
| Nothing under `src/cells` before the lead says who and where (decision 2) | §1.1, §2 |
| The recording interface depends on no model registry, so a driver that writes its own outputs, or a producer whose models are not pieces of Cells, can call it (`FOR_THE_LEAD.md`, gaps 3 and 4) | §3.2 |
| Milestone 0's real run is the rotor; the other capabilities are proven by synthetic fixtures (decision 3) | §1.1, §16 |
| A scheduled change of a prescribed control is an exact event read from the experiment's schedule, and the control's value a `hold` track (`FOR_THE_LEAD.md`, gap 1) | §17.4 |
| An entity type and an event kind are written `<namespace>.<word>`, with `cells.` the engine's own (`FOR_THE_LEAD.md`, gap 5) | §6.1, §9.3, §12.5 |
| A producer outside the checkout states its models' identities in its own words | §14 |
| Private packages through the local server only; the public size budget from the first real package (decision 5) | §1.1, §14 |
| The capability registry's eleven names, each with what a package that requires it holds | §12.6 |

## Revision 1.2: settled while building the first slice

Small things the text left open, which the first fixture, validator, packager and reader had to settle. Each is in
the specification now, and each is the lead's to agree with the rest of the source contract.

| Settled | Where |
| --- | --- |
| A package whose numbers are invented says so in the manifest's `example`, as a run of the first path does, and the viewer keeps those words on the picture (rule 6) | §5.3 |
| The manifest's `documents` lists a run's view, its index and every JSON document the view names; a reader reads no other | §5.7 |
| Two times are the same as 64-bit numbers, with +0 and -0 one time; "bit for bit" would have told those two apart | §9.1 |
| The packager's report is `packaging_report.json` at the play package's top | §5.2 |
| A view gives its events as its own list or names `events.json`, which holds `{run_id, events}` | §5.2 |
| A track an exact event breaks is broken at the event's time: by a segment that starts there, or by a held sample there | §9.3 |
| On the side `before`, a held value on one of its own samples is the sample before it | §9.3 |
| A shape's dimensions: where it sits, a capsule's `length` as its straight part, a marker as a point with no size | §8.1 |
| A run's `time` is the range it was to cover; `completion.valid_intervals` says where it has state, and `completion.reason` why there is no more | §9.6 |

## Revision 1.3: settled while building poses, headings and lifetimes

| Settled | Where |
| --- | --- |
| A pose track and the frames it drives name each other, under one parent; a heading named as a frame's pose is refused | §7.2 |
| A pose's arrays, their component axes, one mask for both, and a policy for each; a value between samples only where every array's policy gives one | §7.2 |
| A stored quaternion is of norm 1 even where it is masked; a masked direction is exempt | §7.2, §7.3 |
| Poses, positions and directions are 64-bit until a packager's reduction with its checked error is specified | §7.2, §7.3 |
| A position or a direction track names the frame it is expressed in; a direction between two samples follows the great arc, and between two opposite directions there is no value | §7.3 |
| A heading glyph's and a marker's fields: one of a static place and a position track; the tracks a shape follows record its entity, in its frame | §8.1 |
| A run with a birth or a retirement requires `lifetimes@1`; no unmasked sample outside a life; a left-limit sample is judged as the state just before its time; outside the run's time nothing is alive | §6.2 |

## Revision 1.4: settled while building curves, a second clock, vectors and categories

| Settled | Where |
| --- | --- |
| A view's sections as built, with `domains` given where the run has a curve; the three detail declarations have no place in the view yet | §5.4 |
| A curve track: one entity, its domain, its material coordinate (arc length with a unit, normalized, or by index), and for each segment its epoch, its points with their ids, its static coordinates and its mask | §8.2 |
| Material frames and a quantity on a curve's points name the curve track, its entity, its stream, its epoch in each segment and its points in order; a quantity on points needs `curve_quantity@1` | §8.2 |
| A `polyline` and a `tube` name the curve track of their own entity, in the domain's frame | §8.2 |
| A material curve's domain: its epochs in time order, each starting exactly where the one before ends, at least two points, inside the run's time; a change of epoch needs no event | §8.3 |
| A quantity of three components names them and its basis frame; a category's numbers are written without leading zeros, and a stored number with no name is refused unless masked | §10.1 |

## Revision 1.5: the engine lead's answers, 1 December 2026

The lead agreed sections 5 to 11 and the names, answered the ten questions and then the seven points that stayed
open after them (`FOR_THE_LEAD.md` has every answer). What that changed in the text:

| Settled | Where |
| --- | --- |
| `domains` is always required, empty where a run has none | §5.4 |
| A view's `detail`: three lists of entries, each with an `id`, what it applies to and its words, and named fields beside them; a physical approximation wherever a track is simulated or reconstructed; the packager's reductions marked `stage: "packaging"`; a reduction stated nowhere else, so the play view's `export` is gone | §5.4, §10.3, §3.3, §12.7 |
| No path of a machine in any JSON document of a package, at either level; the recorder refuses one at finalization; the packager builds beside its destination and leaves nothing behind | §5.2, §5.7, §3.3 |
| A run names its frozen snapshot by identity: `git_revision`, `clean` with `patch_sha256`, `snapshot_manifest_sha256`, and a plain `snapshot_name` where wanted | §14 |
| The form of a capability's name and of a namespaced name; a `cells.` name only from the registry (`cells.rotor`, `cells.control_set`), and none in a package that carries `example` | §6.1, §9.3, §12.6 |
| `refused`: `{run_id, case_id, file}`; a run id once across `runs` and `refused`; the file a JSON object with the pick's id, `status: "refused"` and a reason, in a folder with no view; held by length and digest at play level | §5.3, §5.7 |
| A partial run has a valid interval; a failed run may have none, and may then hold no stream and no track | §9.6 |
| A quantity that jumps at a boundary: the row a run did not save is masked and never filled in. The engine saves the value of the step that starts there | §9.1, §17.4 |
| A run computed in a lower precision than it is stored in says so in a recording reduction | §7.2, §10.3 |
| The one Python validator, on the standard library, moves to `src/cells/records/spatial_replay_validate.py` at the freeze; the viewer's tool is then a command line over it | §3.2 |
| `cells.run_view@1` and `@2` stand side by side until v2 draws sheets | §5.1 |
| Who writes the engine's side: the visualizer lane drafts one passive module, the lead reviews and lands it; the owner agreed on 1 December 2026 | §1.1, item 10 |

Two holes were found on the way and are closed by the same revision: a path of a machine in a run's events file or
in a document its view names passed both validators, and `refused` was in the text and in neither validator.

## Revision 1.6: found while writing the contract's text, 1 December 2026

The readable contract under `visualizer/schema/` was written against the two validators, field by field. That
found three kinds of thing. The lead reads the contract with these in it.

**Faults, now mended.** Neither validator stops on a wrongly typed value any more, and the two give one verdict
and one set of codes on every package of a test that puts a wrong value into each field of sound packages in turn
(`tests/spatial_replay.test.mjs`).

**Rules the agreed text states, which no validator held until now.**

| Now held | Where |
| --- | --- |
| Every frame states its origin | §5.4 |
| A judged experiment gives its answer, its summary and its source | §5.3 |
| A partial or failed run gives its reason | §9.6 |
| A capability the manifest requires is required by every run; a run with an event requires `events@1`, and one with an array `raw_binary@1` | §5.6 |
| A segment's support lies inside the run's time and inside an interval in which the run has state | §9.1 |
| A track of several arrays is broken by a sample at an event's time where every one of them is `hold` or `sample_only` | §9.3 |
| A play index names its run's view | §5.5 |
| A track's `segments` is always there; an index map's ids are words, each once | §9.1, §11.2 |
| Every data file an index lists is held to its length and digest | §11.3 |
| A path of a machine in an object's key, as in a value | §5.7 |
| A shape's stated position is three numbers, on any kind of shape | §8.1 |

**Places where the text had to be made one thing.**

| Settled | Where |
| --- | --- |
| A whole number is judged by its value (`1` and `1.0` are one number), `true` and `false` are never numbers, words are not blank, digits are ASCII, and no document begins with a byte order mark: so that a reader in Python and one in a browser read a package alike | §5.7 |
| A field the contract does not name is passed over, except where an object holds nothing else | §5.7 |
| A mask belongs to the one entry that names it: §9.5 had allowed one mask for several tracks, against §11.2 | §9.5 |
| `static` is reserved and no track uses it; a category is `hold` or `sample_only` | §9.2 |
| A marker always says where it is | §8.1 |

Two codes are new: `segment.outside` and `capability.scope`. The contract's text says, in its own section, what a
validator still does not hold.

## Revision 1.7: surfaces, more shapes, members and junctions promoted, 7 December 2026

The lane built two proposals ahead of the contract, on a branch (`DECISIONS.md`, decisions 10 to 12): surfaces,
with a quantity's members and junctions (`SURFACES.md`), and more shapes (`SHAPES.md`). The lead answered every
question put on both, on 1 and 2 December. On 7 December 2026 the lead ruled that what was built is promoted as
revision 1.7, strictly additive over revision 1.6 and with no rework of its fixtures, with recorder 0.3.0, and
without camera presets (`FOR_THE_LEAD.md`). The lead landed it on main on 8 December 2026 as drafted, with a
hardening of the validator of his own (D484 in `docs/DECISIONS.md` on main: merge `076fda0bb`, tag `spatial-replay-recorder-0.3.0-landed-2026-12-08`). The two
files keep the record of each proposal and its answers. What revision 1.7 put into the text:

| Settled | Where |
| --- | --- |
| A surface of polygons is a kind of domain: its epochs with their numbers of vertices and faces; what joins what, as static arrays held by reading them; its vertices given one way, a static array or a track of the kind `surface`; its faces entities where it says so; a face's id that keeps its meaning; and a flat surface held to one height | §8.3, §8.5, §4.2 |
| A quantity on a surface's faces or vertices | §8.4 |
| A quantity's members: one more axis of its values, last, and one place in the mask for each entity | §10.1 |
| A junction: an entity with two relationships of kinds the contract holds, one to each end; how a quantity of junctions is signed; a `segment` for a seam on no edge | §6.3, §10.1, §8.1 |
| Six more forms of a shape, each with its dimensions; a shape seen through, on a shape that has an inside; the tolerance of a helix's `start`, 1e-9 on its dot product with the axis | §8.1 |
| A static array is one chunk; a surface's vertex and face axes and a quantity's member axis are not mapped to ids | §11.2 |
| What a run requires for each of these; where a field needs a capability, its presence decides | §5.6 |
| A field the contract did not name may be named by a later revision and given a capability | §5.7 |
| Five capabilities are defined, and none is reserved | §12.6 |
| A package declares no camera preset: presets come in a later revision, in a document of hints | §13.1, §13.2 |

Four codes are new: `surface.faces`, `surface.vertices`, `surface.entities` and `junction.ends`, 91 in all. Six
codes say more than they said and mean what they meant: `capability.undeclared`, `domain.field`, `quantity.field`,
`representation.field`, `track.array` and `track.epoch`. No code is gone, and none changed from a problem to a note
or back.

**Camera presets were built and agreed, and were not promoted in revision 1.7.** The lead revised the answer that
had agreed them (`SHAPES.md`, answer 4): they are how a package is first shown, not what a run recorded, and moved
into the document of hints of revision 2.0 (`PRESENTATION.md`). The capability `camera_presets@1`, the view's section
and the code `camera.preset` never entered the contract. `SHAPES.md` keeps the checks of a preset's geometry, with their tolerances, for that
document.

**What revision 1.7 holds that revision 1.6 passed over.** Five things, each agreed by the lead before it was
promoted (`SURFACES.md`, answers 6 and 10; `SHAPES.md`, "As built on the lane's branch"). Revision 1.6 passed over
a field it did not know and held a relationship's kind to no list. A view that gives `see_through` on a shape,
`members` or `directed` on a quantity, or a relationship of the kind `junction_from` or `junction_to`, now requires
its capability and is then held to the rules of that name. And a static array is one chunk, which binds a curve's
material coordinates. The contract's text has the table (`visualizer/schema/SPATIAL_REPLAY.md`, "What revision 1.7
holds that revision 1.6 passed over"). The recorder wrote none of the five unasked: version 0.2.0 refused each of
the four names, and it writes every array in one chunk.

## Revision 2.0, drafted on the lane's branch, 8 to 10 December 2026

**Drafted on the lane's branch, and promoted as one.** The lead numbered the next steps on 7 December 2026: revision
2.0 is steps 2 to 7 of the order in `NEXT_REVISION.md`, with body models, and takes its breaking changes in one cut.
Its steps land on main only when the whole revision is ready, so that `@3` names one format; until then they stood on
the lane's local branch `spatial-replay-20`, ahead of the contract, and this section grew with them, while main and
the branch `visualizer` stayed at revision 1.7.

**The cut** (8 December 2026). The lead's ruling on versions (7 December 2026, `NEXT_REVISION.md`) moves the four
formats and the schema version, and nothing else moves with them:

| Settled | Where |
| --- | --- |
| The formats are `cells.experiment_package@3`, `cells.run_view@3`, `cells.source_arrays@3` and `cells.visualizer.replay@3`, and `schema_version` is `3.0.0`, held as `3.x.y` | §5.1, §5.5, §12.1 |
| A document of revision 1.6 or 1.7 (the formats `@2`) is refused by its format, and named as one of an earlier revision of the spatial replay, which this reader no longer reads; a reader of revision 1.7 refuses one of revision 2.0 the same way | §5.1 |
| No revision number of the contract stands in a package | §5.1 |

No code is new, and none is gone: `manifest.format`, `view.format` and `index.format` say more than they said (a
document of an earlier revision is named as such) and mean what they meant, and `manifest.version` holds `3.x.y`. The
name table gains its list of the earlier formats (`earlier_formats`). No backward compatibility is owed (the owner,
7 December 2026): every fixture was written again by its maker, the same but for those two fields, and the engine's
Milestone 0 package was recorded again (`visualizer/tests/engine-packages/README.md`).

**Step 2, comparisons** (`COMPARISONS.md`, with the lead's answers 13 to 18), drafted on the same branch:

| Settled | Where |
| --- | --- |
| The manifest's `parameters` (each `{parameter_id, label, unit}` once) and `comparisons`, both required and possibly empty, with no capability | §5.3 |
| A run's and a refused pick's `parameters` are read: flat, keyed by declared parameters, a number (finite: `value.finite`), words, or `true` or `false`; the same for every run and pick of one case; a parameter given words, or `true` or `false`, has the unit `"1"` | §5.3 |
| `replicate`: a whole number from 0, never `true` or `false`, where a case has more than one run or pick, once in its case | §5.3 |
| A comparison names cases, of a kind from the table: `control` (with `control` and `changes`), `sweep` (one or two `parameter_ids`, a number for each, no two cases at one point) and `models` (`same`); `same_world`, `aligned_at` and `pairs` where it gives them | §5.3 |
| A case that is a refused pick alone gives its values in its pick's `parameters`, and is held to no events, tracks, alignment or pairs | §5.3 |
| The view opens on the first comparison, read from the manifest alone | §13.1 |

Six codes are new: `run.parameters`, `comparison.field`, `comparison.case`, `comparison.change`, `comparison.sweep`
and `comparison.pair`. `value.finite` says more than it said: a parameter's number of JSON that is not finite. Two
lines left "What a validator does not hold". The fixtures declare the parameters their runs give, and one more
fixture, `comparisons`, is the worked example. Milestone 0's package was recorded again, with its parameters and its
two arms as a sweep over the drag.

**Step 3, a field given by a rule** (`FIELDS.md`, with the lead's answers 1 to 3), drafted on the branch
`spatial-replay-20-field-rule`, 9 December 2026, now in `spatial-replay-20`:

| Settled | Where |
| --- | --- |
| A view's `fields`, required and possibly empty: each field's id, label, entity (its medium), frame and `quantity`, held by the code that holds a quantity track's, one number at a place (no components, members, sign, `sampled_from` or category; members since step 6's first half, where every epoch is a grid) | §5.4, §8.4 |
| A field's epochs, held as a domain's are (§8.3), each giving exactly one of `rule` and `grid`; a `grid` was a later step's, refused as not read yet until step 6's first half | §8.4 |
| A rule: `form` of the name table's three, `uniform`, `gradient` and `step`, with its fields and no other form's; `region`, `everywhere` or a closed `box` with `low` below `high`; `origin`; every number finite (`value.finite`), a step's `normal` a unit vector (`unit.norm`) | §8.4 |
| Each form's arithmetic: scalar 64-bit numbers, strictly from the left as the brackets show, nothing fused; a step's sum compared with `>= 0.0`. The engine's `field_value` and the reader's `valueAt` give the same 64 bits | §8.4 |
| `field_rule@1`, required where any epoch gives the key `rule` | §5.6, §12.6 |
| A quantity of an entity's `sampled_from`: a declared field of the same unit, word for word, on a quantity of one number for each entity; no capability | §8.4 |
| Section 8.3's reserved kind of domain "regular grids" is retired: a field on a grid will be a field's epoch (answer 1) | §8.3 |

Three codes are new: `field.field`, `field.epoch` and `field.rule`. `value.finite` says more than it said: a number of
a rule or of its box that is not finite. `capability.undeclared` names a field given by a rule. The name table gains
`field_rule@1`, the forms of a rule (`rule_forms`), the kinds of a region (`region_kinds`) and the ways an epoch gives
its values (`field_ways`). One more fixture, `field-rule`, is a medium whose level a rule gives, with bodies that met
it. Every view of every fixture writes `fields`, empty but for that one, and Milestone 0's package was recorded again,
its views with `fields` (`m0-free-rotor-lane-3`).

**Step 4, storage, once** (`FIELDS.md`, "Storage", with the lead's answers 1, 4 and 6; `POPULATIONS.md`, answer 12),
drafted on the branch `spatial-replay-20-storage`, 9 December 2026, now in `spatial-replay-20`:

| Settled | Where |
| --- | --- |
| Each chunk of an array a scale is read from (a quantity's values that are numbers, with or without members, on entities, a curve's points or a surface's faces or vertices) gives `value_min` and `value_max`, the least and the most of its values read (its entry's mask at 1); both or neither, neither where none is read; compared as numbers, `-0.0` and `0.0` equal; with members, over the whole chunk. No other chunk a place names gives either (step 6 adds a field's values and each level's, and an exchange's amounts). An array nothing names is not held | §11.2 |
| The recorder writes them at the source level and the packager at the play level (version 0.3.0), each from the values it writes; the recorder refuses a value that is not finite, masked or not | §11.2 |
| The colour scale of a quantity of one number is read from them and from no resource, however large the run (`src/spatial/range.js`). A member's scale stays its own, read from the arrays as at revision 1.7, at most 32 MiB of resources, since the pair is the whole chunk's; past that it is its quantity's pair, which holds the member's values, and the legend says so | §11.2 |
| `index_maps.entity` is removed for every track: a place along an entity axis is the track's own `entity_ids`, in order. An index that still gives it is refused, said where the array is declared, which is then not read on. The maps of a component axis and of a curve's points stay | §11.2, §12.4 |
| Bricks (`bricks` on a descriptor, `brick` on a chunk, `array_bricks@1` required by presence) are built as a layout, its check, its reading and the packager's cut, for step 6's grid; no array of step 4 may give them, and both validators refuse them by name as step 6's (wired in step 6's first half: below) | §11.2, §12.6 |

Two codes are new: `chunk.range` and `chunk.brick`. `array.descriptor` says more than it said (a map of an entity
axis), `track.entity` less (no array lists the track's entities any more), and `capability.undeclared` names an array
that gives bricks. The name table gains `array_bricks@1` (`bricks_capability`) and the two keys of a chunk's least and
most (`range_keys`). Every fixture was written again by its maker: its data files the same bytes, its indexes the same
but for the map of an entity axis, gone, and each chunk's least and most, added. Milestone 0's package was recorded
again, the same but for those (`m0-free-rotor-lane-4`; Milestone 0's folder is now `m0-free-rotor`).

**Step 5, populations, its first half** (`POPULATIONS.md`, with the lead's answers 7 to 9 and 12), drafted on the
branch `spatial-replay-20-populations`, 9 December 2026, now in `spatial-replay-20`:

| Settled | Where |
| --- | --- |
| A domain of the kind `population`: its own entity (a declared entity of the instance kind `context`), what each member is (`of`: a namespaced `type` and a `label`), no frame of its own, and epochs held as any domain's, each with a `member_count` from 1 to 524,288 (provisional, answer 12) | §8.3 |
| Each epoch's table: static arrays over `[entity]`, one chunk each, `numbers` (`uint32`, strictly increasing) and the pairs `birth_s`/`born`, `death_s`/`retired`, `parent`/`has_parent`; flags 0 and 1; a finite birth or death where its flag is 1 (`value.finite`); a birth strictly before its death; no member its own parent; every member alive at some time in its epoch (answer 8). Across the epochs: one life for a member in every table it stands in, every member listed in every epoch it is alive in, every parent a number of the population | §6.2, §8.3 |
| A member's id, `<domain_id>:<number>`, the number in canonical decimal, taken wherever an entity's id is; no declared entity has one; one whose number stands in no table of its population is refused (answer 7). The colon stands: no address of the viewer misreads it | §6.1 |
| A track of a population: `population_id` in place of `entity_ids`, of the kinds `position`, `direction`, `rigid_pose`, `phase` and `quantity` on entities; each entry an epoch of the population, its arrays the epoch's `member_count` places along `entity`; a member's samples held to its life | §6.2, §8.3 |
| Rule 18's one exception: a population's pose gives `parent_frame_id` and no `frame_ids`, and drives no frame (answer 9) | §7.2 |
| A shape of a population, drawn once for each member alive: a mark, a sphere, a capsule, a heading glyph or one of the six forms, placed by exactly one track of the population, a heading glyph turned by a direction track of it | §8.3 |
| `populations@1`, required by a domain of the kind, or a track or a shape that names one; `lifetimes@1` where a member is born or retired within the run | §5.6, §12.6 |
| A large sheet's cells and junctions as populations (`face_population`, `joins`, `from_entity_id`, `to_entity_id`, the columns `from`, `to`, `seam`, `has_seam`) and a summary over a population (`summary`) are a later round's, refused by name (built since: below) | §8.3 |

Three codes are new: `population.table`, `population.track` and `population.shape`. `entity.id` says more than it
said (a member's id), as do `domain.field` (a population's fields), `lifetime.sample` (a member's life, read from its
tables), `frame.track` (a frame driven by a population's pose), `surface.entities` (`face_population`, a later
round's), `quantity.field` (`summary`, a later round's), `value.finite` (a table's birth or death) and
`capability.undeclared` (`populations@1`). The name table gains `populations@1`, the mark of a member's id, the
limit, the table's columns and pairs, the kinds of track and of shape a population may have, and the names a later
round will read. One more fixture, `populations`, is the worked example: eight bodies over two epochs with a division,
two of them followed at a finer step. No other fixture changes, and Milestone 0's package is not recorded again: no
section it writes is new or required.

**Step 5, its second half: a large sheet and summaries** (`POPULATIONS.md`, with the lead's answers 10 and 11), drafted on
the branch `spatial-replay-20-sheet-summaries`, 9 December 2026, now in `spatial-replay-20`:

| Settled | Where |
| --- | --- |
| A surface's epoch may name the population its faces are the members of, `face_population: {domain_id, epoch_id}`, face f its row f, in place of `face_entity_ids` (one way at most); that epoch of as many members as the surface's epoch has faces, its time holding the surface epoch's (answer 10); each member alive throughout the surface's epoch, as a face's declared entity is | §8.3 |
| A population of junctions says `joins`, naming another population the view declares; each end of every junction given exactly one way, a `uint32` column (`from`, `to`) of members' numbers of that population or one declared entity on the domain (`from_entity_id`, `to_entity_id`, the names agreed by the lead on 10 December 2026); two ends in one population two members (answer 10); a seam, `float64` over `[entity, end, xyz]` with `has_seam`, its two places apart; one pair of ends for a junction in every epoch it stands in; `junctions@1` needed by a population that joins | §8.3 |
| A quantity of junctions lies on the junctions' rows, `directed` as built; a member of a population that joins is a junction | §8.3 |
| A summary recorded over a population: `summary: {population_id, statistic, of_track_id, q, where}` on a quantity of the population's own entity alone; the statistics of the name table; `where` a box of a frame or a category of a categorical quantity of the population; a distribution's bins its quantity's members, `[low, high)`, in order and not overlapping (answer 11). The numbers recorded are the run's: no validator works them out again | §8.3 |

One code is new: `quantity.summary`. `population.table`, `surface.entities`, `quantity.field` (a sign on a population of
junctions) and `capability.undeclared` (`junctions@1` for a population that joins) say more than they said, and
`field.field` refuses a summary on a field's quantity. The name table loses the names it refused as a later round's and
gains `junction_fields`, `junction_ends`, `junction_columns`, `seam_pair`, `seam_ends`, `population_column_axes`,
`face_population_keys`, `summary_keys`, `summary_statistics`, `summary_where` and `bin_keys`. One more fixture,
`junctions-compact`, states the sheet of the fixture `junctions` through populations; the fixture `populations` gains
three summaries, appended. No other fixture changes, and Milestone 0's package is not recorded again.

**Step 6, its first half: a field given on a grid, as data** (`FIELDS.md`, with the lead's answers 1, 4 and 6), drafted
on the branch `spatial-replay-20-field-grid`, 9 December 2026, merged into `spatial-replay-20` on 9 December 2026:

| Settled | Where |
| --- | --- |
| An epoch of a field may give `grid` in place of `rule`, exactly one: its `shape` along x, y and z (fewer than 2<sup>32</sup> values), `low`, `spacing` above 0, `values_at` (`cell` or `node`), `between` on nodes (`sample_only`, or `linear` with its `basis`), and `arrays.present`, a static `uint8` mask over `[z, y, x]` of 0 and 1 that may be cut into bricks (answer 1). `field_grid@1` by presence of a grid or of a track of kind `field` | §5.6, §8.4 |
| A track of kind `field`: its field, one track a field; its one entity the field's medium, never a population (answer 1); each entry names a grid epoch it lies in; its values `[sample, z, y, x]`, float64 or float32, members last where its field lists them; its mask over `[sample, z, y, x]`; a value read where the mask and `present` are both 1 | §8.4, §9.5 |
| A field's quantity may list members where every epoch is a grid; `components` is refused by the name `field_vector@1`, which is not designed (answer 2) | §8.4 |
| Bricks wired (answer 4): only a field track's values and mask, each level's and a grid's `present` give them, at the play level; `chunk.rows` holds that a bricked array's runs of rows follow on, every chunk of a run giving its rows, and `chunk.length` that a chunk's bytes are its rows times its brick's cells; one brick of one row at most 4 MiB (`chunk.brick`); the reader plays `array_bricks@1` | §11.2 |
| Levels are the packager's (answer 4): `levels` of an entry at the play level, `{factor, value, validity}` with the factors 2, 4, 8 and so on, a level's cells each axis's divided by the factor and rounded up; of cells the mean of the fine cells, given where all are read, the partial cell at the high edge the mean of those that remain, not masked (the lane's choice, agreed by the lead on 10 December 2026); of nodes every factor-th node; each stated in `detail.recording_reduction` with `stage: "packaging"`. Both validators make each level again from level 0 and hold it (`field.level`, new) | §5.6, §8.4, §10.3 |
| Each chunk's least and most on a field's values and each level's, over the values read where the mask and `present` are both 1 (answer 4) | §11.2 |
| The limits, provisional (answer 6), but for the 4 GiB of a run's fields, promoted as measured by the lead on 10 December 2026: fewer than 2<sup>32</sup> values a grid, 4 MiB a brick, 4 GiB a run's fields over all levels with their masks (`size.cap`), 256 MiB held by the reader while a field is shown | §8.4, §11.2 |
| The value at a place and a time: the cell that holds the place, a grid of cells closed at its high face; a node's own value, or the blend `a + f * (b - a)` along x, then y, then z between nodes; the track's policy between saved times; none where `present` or the mask is 0. The engine's `grid_value` and the reader's `gridValue` give the same 64 bits | §8.4 |

Two codes are new: `field.grid` and `field.level`. `field.field` (a vector field by its name; members beside a rule),
`field.epoch` (a grid is read, no longer refused), `track.field`, `track.epoch`, `track.array`, `chunk.rows`,
`chunk.length`, `chunk.brick`, `chunk.range` and `size.cap` say more than they said. The name table gains
`field_grid@1` among the capabilities, the track kind `field`, `field_grid_capability`, `field_vector_capability`,
`grid_keys`, `grid_values_at`, `grid_between`, `grid_axes`, `grid_statics`, `bricked_roles`, `level_factor` and
`grid_limits`, and the engine's evaluation of a grid (`grid_spots`, `grid_value`, `lerp`). One more fixture,
`field-grid`, packed by the suite with bricks of 4 cells; no other fixture changes, and Milestone 0's package is not
recorded again: nothing it writes is new or required.

**Step 6, its second half: an exchange between bodies and a field, as data** (`FIELDS.md`, with the lead's answer 5 and
the answers of 9 December 2026), drafted on the branch `spatial-replay-20-exchange`, 9 December 2026, merged into
`spatial-replay-20` on 9 December 2026:

| Settled | Where |
| --- | --- |
| A track of kind `exchange` (`field_exchange@1` by presence): its `field_id`, a declared field given on a grid in each epoch it has rows in, a rule having no cells; its `amount`, `{meaning, unit, positive}`, `positive` always given, `from_field` or `to_field`; its arrays `cell` (`uint32`) and `amount` (`float64` or `float32`) over `[sample, entity, slot]`, and a mask over `[sample, entity]`, always given; both `sample_only`; each entry's `topology_epoch` a grid epoch it lies in | §8.4, §9.5 |
| What a row's slots hold (agreed by the lead on 9 December 2026): the number of slots is the track's own, one or more; a row's slots name every cell the body exchanged with since the row saved before; slots on one cell add, signed; two bodies on one cell in one row each give their own share, the cell's total their sum; a slot not used gives the amount exactly 0 and names a cell of the grid, so that every cell of every slot is in range; the mask is the body's row's, and a row whose mask is 0 says nothing of that body; a segment's first row is masked; no amount read and not 0 on a cell where `present` is 0 | §8.4 |
| A field with members: the amount's last axis `member`, in the field's order, and none on `cell` (agreed by the lead on 9 December 2026) | §8.4 |
| A body that exchanges at more than one place gives each place as an entity, a part of it (agreed by the lead on 9 December 2026); a run that wants each interval's bounds saves its exchange on a stream at that interval | §8.4 |
| An exchange of a population's members: `population_id` in place of `entity_ids`, each entry naming its population's epoch in `population_epoch` (the lane's choice, agreed by the lead on 9 December 2026) | §8.4 |
| Each chunk's least and most of an exchange's amounts, over every slot and member of the bodies whose rows are read (agreed by the lead on 9 December 2026) | §11.2 |
| A large sheet's seams in the frame of the surface whose faces are the members joined (agreed by the lead on 9 December 2026), carrying the origin `seam_origin` their population states where its tables give `seam`, and only there | §8.3 |
| `value.finite` wherever a number of JSON is checked for being finite (agreed by the lead on 9 December 2026): a problem said of a place where such a number stands, or of a field that holds one, takes that code | §5.7 |

One code is new: `field.exchange`. `track.array`, `track.epoch`, `chunk.range`, `mask.values`, `lifetime.sample`,
`population.track`, `population.table` and `value.finite` say more than they said. The name table gains
`field_exchange@1` among the capabilities, the track kind `exchange`, `field_exchange_capability`,
`exchange_amount_keys`, `exchange_positive`, `slot_axis` and `seam_origin`; `population_tracks` gains `exchange`
and `junction_fields` `seam_origin`. One more fixture, `field-exchange`, and the
fixture `junctions-compact` states its seams' origin; no other fixture changes, and Milestone 0's package is not
recorded again: nothing it writes is new or required.

**The scale round: large fields end to end** (`FIELDS.md`, "Built", the scale round), on the branch
`spatial-replay-20-scale`, 9 December 2026, merged into `spatial-replay-20` on 10 December 2026:

| Settled | Where |
| --- | --- |
| A data file is at most 1 GiB, as its index gives its length (`size.cap`, as before); a source whose arrays pass that has more than one data file (`data/arrays.bin`, then `data/arrays-0001.bin` and so on), each array whole in one; the recorder refuses an array over 1 GiB, and its producer cuts that array's stream into shorter segments | §5.7, §11.3 |
| Both validators read a field's entry one saved row at a time, so that what they hold does not grow with its saved times, and say what they said before | None in the specification (the contract's text, "When a field's rows are held") |
| The reader's whole check is paced for a page; a reader that plays a run before its check has ended holds each chunk it draws to its resource's digest, draws a field's saved row only once its check has held that row (`RunView.fieldRowsHeld`), and never says a run sound before its check has ended | §11.3; the contract's text, "When a field's rows are held" |
| The packager streams a field's rows and writes the same bytes | None in the specification (`tools/pack_fields.py`) |

No code is new and none says more; no format or name moves; and no fixture or schema changes. The limit of 4 GiB on a
run's fields stayed provisional: measured end to end up to it, 3.98 GiB passes without running out of memory
(`FIELDS.md`, "Built"). The lead promoted it, approved as measured, on 10 December 2026.

**Step 8, body models and what models a part** (`BODY_MODELS.md`, with the lead's answers 1 to 6 and the ruling on a
taxon; `MODELLED_PARTS.md`, with the lead's answers 1 to 10), drafted on the branch `spatial-replay-20-body-models`,
9 December 2026, merged into `spatial-replay-20` on 9 December 2026:

| Settled | Where |
| --- | --- |
| A view's `body_models`, optional: each `{body_model_id, entity_id, kind, origin, ports}` and an optional `taxon`, an entity once, a kind of the registry, an origin of the kind `illustrative`, the ports `pose`, `shape`, `turning` and `places` held against the kind; `body_model@1` required by presence | §5.4, §5.6, §8.1, §12.6 |
| The registry of kinds of body (`body_kinds`, with `body_displays`) in the contract's one name table, read by the engine's table, the registry file and the reader's copy; the first kind `rod_bacterium` | §12.6 |
| A taxon, on a body model, an entity or a subject: a whole number from 1, judged by its value (`83333.0` is 83333), never `true` or `false`; looked up by no validator; the recorder takes an exact `int` alone | §5.3, §6.1, §8.1 |
| A press on a part a viewer draws by a body model answers with the entity its port binds; what no port binds is the picture's own, and says so | §8.1 |
| A physical approximation's `label`, `pieces` (`{id, role}`, the id of the name table's `piece_pattern`, the role one of `model`, `kind`, `law`, `operator`), `parameters` (`{parameter_id, value, source}`, declared, of a run's parameter's kinds, equal to the run's where it gives one, the kind judged first), `reads` and `sets`; each refused on the other two lists | §10.2, §10.3 |
| No piece is looked up, by a validator or by the recorder; in a package that carries `example`, no piece in `cells` (rule 12) | §10.3 |
| Two runs of a comparison of the kind `models`: entries of one id correspond, with no entry in `pairs` | §10.3 |

One code is new: `body.model`. `capability.undeclared` names a view that lists body models; `entity.field` and
`manifest.field` a taxon; `detail.field` the five fields of what models a part; `name.reserved` a piece of an example
in `cells` and a kind of event a physical approximation sets; `run.parameters` a parameter of an entry. The name table
gains `body_model@1`, the kinds of body and their displays, a body model's keys, its ports and their keys, the two
ways a part leaves and stands (`leaves`, `feet`), the keys and roles of a piece, its pattern, and the keys of a
parameter, of `reads` and of `sets`. One more fixture, `bodies-in-medium`, is the whole picture: 32 bodies in one run
that share one field on a grid, each with a model and five turning parts, what each met, held and exchanged, and four
physical approximations that apply to all of them. Milestone 0's package was recorded again, its rotor naming its
pieces and its drag (`m0-free-rotor-lane-5`; Milestone 0's folder is now `m0-free-rotor`).

**Step 7, how a package is first shown** (`PRESENTATION.md`, with the lead's answers 19 to 22), drafted on the branch
`spatial-replay-20-hints`, 10 December 2026, merged into `spatial-replay-20` on 10 December 2026:

| Settled | Where |
| --- | --- |
| The manifest's optional `presentation`, `{file}` and at the play level `documents`, naming one document of hints, `cells.presentation@3`, at most 256 KiB; the layout's folder `views/` gone | §5.1, §5.2, §5.3, §5.7 |
| What is wrong with its file a problem, fatal; what is wrong in its meaning the note `presentation.dropped`, the document dropped whole and the package sound | §5.3 |
| How a package is first shown, as its document says: the runs or the comparison, the time and its side, a camera preset, the centre, the colour, the fields and the charts, each pointing at what the package declares, applied once and marked | §13.1 |
| Camera presets are the document's, with the tests and the tolerances `SHAPES.md` built | §13.1, §13.2 |
| The run a hinted time is held against, found from the manifest alone, worked out in the engine's table as in the reader (`opening_of`, `opening_wrong`, `hinted_time_wrong`; `openingOf`, `openingWrong`, `hintedTimeWrong`) | §13.1 (the opening); the contract's text, "How a package is first shown" (the time held against it) |

One code is new, a note: `presentation.dropped` (111 codes, two of them notes). The name table gains the document's
names (`presentation`). One more schema, `presentation.schema.json`, for the fifth format, states the document. Two
fixtures gain a document: `bodies-in-medium` and `comparisons`. Milestone 0's package is not recorded again: it gives
no hint.

**The final pass** (10 December 2026, on the branch `spatial-replay-20-final-pass`):

| Settled | Where |
| --- | --- |
| Beads take a rate that is signed (its `sign` in words) or `directed` (one of its three words): both validators had read `directed` as `true`, which is never one of its words, and now read it as one of them | None in the specification (§8.1 names a body model's places; the contract's text, "Body models", has the rule) |
| A frame's parent, or a population's entity, that is absent is read as null by both validators, as the tools' validator always read it, so that one absent and one null say one thing | None in the specification (the contract's text) |
| A comparison's pair of entities takes a member's id by its form: both validators had held every value of `pairs` to the id form, which has no colon, and refused a member's id | §6.1 |
| The specification and the contract's text gathered to read as revision 2.0, the dated notes of each step moved to this record | All |
| The specification states what was built that it had left out: the fifth format; the manifest's `parameters` and `comparisons`, in its table and its example, and a run's `parameters` and `replicate`; a view's `fields` and `body_models`; what requires each capability of revision 2.0; the caps of the document of hints and of a data file; the limits of a field on a grid; which chunks give their least and most; the masks of revision 2.0; a population of junctions in place of a junction's two relationships; a case's run as the first of its runs in the manifest; and a representation's `requires_capabilities`, reserved and read by nothing yet | §4.2, §5.1, §5.3, §5.4, §5.6, §5.7, §6.3, §8.3, §8.4, §9.5, §11.2, §11.3, §12.1, §12.6, §13.1 |

**The lead's answers of 10 December 2026** (`FOR_THE_LEAD.md`, "Revision 2.0 read, and every open choice answered"):
every choice the building had marked open to the lead is answered, each where it stands; the four additions to an
opening are approved as specified and built (`PRESENTATION.md`); and these are settled:

- The limit of 4 GiB on a run's fields is promoted, approved as measured end to end (§8.4).
- A JSON document nests at most 64 deep, the same in both validators, measured on its text before it is parsed; one
  nested deeper is `json.invalid`, a document of hints so nested a problem of its file and not the note (§5.7).
- A map of a `sample` axis is refused (`array.descriptor`), so that no axis but a component axis and a curve's points
  is mapped (§11.2).
- A number of JSON too large for 64 bits in the document of hints drops the document (`presentation.dropped`), a
  stated exception to `value.finite` (none in the specification; the contract's text, "How a package is first
  shown").
