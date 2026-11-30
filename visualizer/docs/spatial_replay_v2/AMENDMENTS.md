# Spatial replay v2: amendments to the specification

Thirteen changes to `SPECIFICATION.md`, found by the review of 30 November 2026. A1 to A10 close gaps in the
contract that would otherwise be decided silently while the schema files are written. A11 to A13 give the owner's
decisions (`DECISIONS.md`) their place in the contract. The capability registry follows.

**Every amendment is proposed.** None holds until it is agreed: those marked *lead* touch the source contract and
need the engine lead's agreement (`FOR_THE_LEAD.md`); those marked *viewer* are the visualizer lane's own. Once
agreed, an amendment is marked so here and holds over the specification's text.

| | Amendment | Changes | Whose |
| --- | --- | --- | --- |
| A1 | A stream owns its segments | §9.1, §11.2, §12.2 to §12.4 | lead |
| A2 | A mask is bound in one place | §9.5, §11.2 | lead |
| A3 | A cursor that can rest just before an event | §9.3, §13.2 | viewer |
| A4 | Times are equal as numbers, with no slack | §9.1, §9.3 | lead |
| A5 | One convention for a positive turn | §7.4, §12.3 | lead |
| A6 | The swept form is chosen from the angle swept | §13.4 | viewer |
| A7 | A package is made at one stated time | §5.3 | lead |
| A8 | A package is read as untrusted input | §5.2, §11.3, §13.1 | lead |
| A9 | A run with no physical clock is outside v2 | §1, §9.1 | lead |
| A10 | One table of fixtures holds both validators | §16.1, §17.5 | lead |
| A11 | What the manifest and the view keep of the first contract | §5.3, §5.4 | lead |
| A12 | Sheets of cells: the first capability after Milestone 1 | §4.2 | lead |
| A13 | Where a package may be opened | §13.1, §14 | viewer |

## A1. A stream owns its segments

**The gap.** §9.1 says a stream declares named segments, each with its own times, and that a track's segment ids
name the segments of its stream. No stream is ever shown. The examples put the support and the time array on each
track (§12.2, §12.3), and the segment again on each chunk (§12.4). Two tracks of one stream could then state two
supports for one segment.

**Proposed.** The run view has a `streams` list. A stream states its segments once; a track names its stream and
gives its own arrays for each segment.

```json
{
  "streams": [{
    "stream_id": "mechanics",
    "label": "Mechanics, every saved step",
    "segments": [
      { "segment_id": "s0",
        "support": { "start_s": 0.0, "end_s": 0.01, "end_inclusive": false },
        "time": "mechanics-time-s0",
        "terminal_sample_role": "left_limit" },
      { "segment_id": "s1",
        "support": { "start_s": 0.01, "end_s": 0.02, "end_inclusive": true },
        "time": "mechanics-time-s1" }
    ]
  }],
  "tracks": [{
    "track_id": "body-pose",
    "kind": "rigid_pose",
    "stream_id": "mechanics",
    "segments": [
      { "segment_id": "s0",
        "arrays": { "position": "body-position-s0", "orientation": "body-orientation-s0" },
        "interpolation": { "position": "linear", "orientation": "slerp", "max_gap_s": 0.01, "basis": "…" } },
      { "segment_id": "s1",
        "arrays": { "position": "body-position-s1", "orientation": "body-orientation-s1" },
        "interpolation": { "position": "linear", "orientation": "slerp", "max_gap_s": 0.01, "basis": "…" } }
    ]
  }]
}
```

- A segment id is unique within its stream. Segments of a stream are listed in time order and do not overlap.
- A segment's support starts at its first time and ends at its last: `support.start_s` is the first number of its
  time array and `support.end_s` the last (A4).
- A track's segment entry has no support and no time array of its own. It gives the value arrays, the mask (A2) and
  the interpolation.
- A track gives an entry for each segment of its stream in which it has data. Where it has none, the track is
  unavailable there.
- Every track on a stream is split where the stream is split. A track that is continuous across the boundary holds
  the same value in the earlier segment's last sample and the later segment's first. A track that should not be
  split at all goes on a stream of its own.
- A chunk descriptor carries no `segment_id`. An array belongs to one segment through the one track entry, or the one
  stream segment, that names it; an array named by two is refused.

## A2. A mask is bound in one place

**The gap.** §9.5 binds a mask through the track segment's `arrays.validity`. §11.2 also lists an "optional
mask-array reference" on the array descriptor.

**Proposed.** The track's segment entry is the one place (`arrays.validity`). An array descriptor carries no mask
reference. One mask may serve several tracks of one segment only where their sample and entity axes are the same.

## A3. A cursor that can rest just before an event

**The gap.** At an exact event the state shown is the state after it (§9.3). The earlier segment's last sample, the
left limit, has the same time as the later segment's first. "Step to the previous saved sample" (§13.2) and
"recorded-sample inspection" cannot reach it with a playhead that is one number.

**Proposed.** The playhead stays one 64-bit time. It gains a side: `at` (the default) or `before`.

- Playing and scrubbing always give `at`: the state after every event at that time.
- Stepping to a saved sample, or choosing a sample or an event in the inspector, may give `before` where the time
  is a segment boundary. Every track is then evaluated as its limit from the left: a track continuous there shows
  the same value, and a track that jumps there shows its left-limit sample.
- The picture says so in words while the side is `before` ("just before" and the event's label).
- States between two events at one time are not shown; the event list gives each record (§9.3, unchanged).

The vesicle replay already lets two rows at one time be looked at one by one (`visualizer/schema/ASSEMBLY_RUN.md`,
"Vesicle replays in recorded seconds").

## A4. Times are equal as numbers, with no slack

**The gap.** §9.1 forbids a global time slack. Without one, a boundary written twice must be the same number both
times, and nothing says so. An event at 0.01 and a segment that starts at 0.010000000000000002 would leave a
sliver of time that belongs to neither.

**Proposed.**

- A source records its times in seconds as 64-bit numbers. No tool converts a time's unit.
- The same boundary is the same 64-bit number wherever it is written: an exact event's `time_s`, a segment's
  `support.start_s` and `support.end_s`, the first and last numbers of the segment's time array, a chunk's
  `time_min_s` and `time_max_s`, and a lifetime's or a relationship interval's end that lies on that boundary.
- A JSON number is written as the shortest text that reads back as the same 64-bit number (Python's `json` and
  JavaScript's `JSON.stringify` both do). No document holds `NaN` or `Infinity`.
- The validator compares these as bits, not within a tolerance, and names both places where two differ.

## A5. One convention for a positive turn

**The gap.** §12.3 gives `positive_rotation` as a sentence. A reader cannot act on a sentence, and the direction of
a shaft is the classic error.

**Proposed.**

- In `phase_attachment@1` a positive phase is always a right-handed turn about `axis_in_mount`: counter-clockwise to
  an eye that looks back along the axis towards the mount. There is no other choice to declare.
- `axis_in_mount` is a unit vector. The validator holds unit vectors and quaternions to a stated bound on the norm
  (1e-9 in 64-bit arrays and in JSON, 1e-5 in 32-bit arrays), and the registry states the bound.
- The words for a direction are a label, not a rule: a phase track may give
  `direction_words: { "positive": "…", "negative": "…", "seen_from": "…" }`, and the viewer shows them as given.
- `zero_definition` stays a sentence.

## A6. The swept form is chosen from the angle swept

**The gap.** §13.4 reuses the swept form of `visualizer/src/layers/machine_motion.js` "using recorded phase/rate".
That module's test is the turn in one display frame at a constant rate. A recording can reverse inside a frame, and
a seek moves the playhead with no motion at all.

**Proposed.**

- The measure is the angle swept during the frame: the sum of the absolute changes of the recorded phase over the
  stretch of the run's time that the frame covers, within one segment, in turns. It is not the net change, which a
  reversal inside the frame would hide.
- A jump of the playhead is no motion. The frame after a seek, and every frame while paused, draws the marks sharp
  at the recorded phase.
- The thresholds and the fade are `sharpness()` of that module, unchanged.

## A7. A package is made at one stated time

**The gap.** `created_utc` is "package creation timestamp" (§5.3). A packager that reads the clock gives different
bytes each time it runs, and the first path's adapters are tested by packaging to the same bytes.

**Proposed.** `created_utc` is the time the producer finalised the source package, written once. The play package
copies it and adds no time of its own. What made the play package is the packager's revision, in `provenance`.
Packaging one source with one packager gives the same bytes.

## A8. A package is read as untrusted input

**The gap.** The specification keeps resources inside the package (§5.2, §5.5) and checks sizes before allocating
(§11.3). It has no rule for links, for the size of a JSON document, or for how a package's text is shown. Its
digests cover the binary resources and not the documents that say how to read them.

**Proposed.**

- **Paths** are relative, with forward slashes, no `..` part, no empty part and no drive letter. The first
  contract's rule, kept.
- **Links** are not followed. A link in a source package, on the way to a file a document names, or in an archive,
  is refused.
- **Sizes.** The manifest is at most 1 MiB, as in the first contract. Every other JSON document is at most 8 MiB
  until real packages give a better number. A reader checks a document's size before parsing it.
- **Text** from a package is shown as text and never read as markup. A link is offered only where it is an
  `https:` or `http:` address, or a DOI.
- **Documents are covered too.** The play manifest gives, for each run, the length and SHA-256 of its `view.json`,
  `replay.json`, `events.json` and `evidence.json`, as the replay index does for the binary resources. Valid bytes
  can then not be read under a description that was swapped.

## A9. A run with no physical clock is outside v2

**The gap.** v2 counts time in seconds everywhere (§7.1, §9.1). Some runs have no physical clock and count steps or
events: the assembly lineages do. The viewer's player already keeps a time base other than seconds for them
(`visualizer/src/replay/player.js`, `countedBase`).

**Proposed.** §1 says so: v2 is for runs with a physical clock. A run counted in steps keeps its own contract
(`visualizer/schema/ASSEMBLY_RUN.md`) until a capability for a counted time base is asked for.

## A10. One table of fixtures holds both validators

**The gap.** §16.1 lists twenty tests and §17.5 asks for a set of checks for each capability. The project keeps its
test suite small (`AGENTS.md`: a fix adds a row to an existing parametrized test; a test that runs a world states
its seconds and its reason). There are also two validators, in two languages: the packager's in Python, standard
library only, and the reader's in JavaScript. The engine's environment has no JSON Schema library.

**Proposed.**

- **The fixtures are the contract.** One folder of small packages: valid ones, and others with one breach each.
  Both validators read the same folder and must agree on every package, breach by breach.
- **The schema files are documentation that is held true.** A test holds each JSON Schema file to what the
  validator enforces, as `visualizer/tests/check_package.test.mjs` does for the first contract.
- **§16.1's rows become rows of that table** and of one browser check, not twenty test files. `MILESTONE_0.md` maps
  each row.
- **§17.5 is met by one small fixture for each capability a producer supplies,** added to the table by that
  producer, not by a suite for each.
- **The recorder is shown passive once,** on Milestone 0's run: recording on and off give the same saved results.
  That test is the engine's, under its tiers.

## A11. What the manifest and the view keep of the first contract

Decision 4. The names are the lead's to settle; the shapes proposed are these.

```json
{
  "experiment": {
    "id": "…", "group": "…", "title": "…", "question": "…", "description": "…",
    "status": "development run of the engine, not judged",
    "judgement": {
      "judged": true,
      "answer": "…",
      "summary": { "count": "…", "day": "2026-11-13", "tag": "…" },
      "source": "runs/control-0/evidence.json"
    }
  },
  "refused": [{ "case_id": "…", "file": "runs/…/REFUSED.json" }]
}
```

- `experiment.status` is the owner's own words for the experiment's standing, as in the first contract.
- `experiment.judgement.judged` and `.answer` are two facts. A viewer shows both and never merges them into one
  word. `judged: false` has no answer. The viewer computes no verdict of its own.
- `experiment.group` gathers the packages of one experiment's sweeps, as in the first contract.
- `refused` names a pick an engine check refused. It is no run and has no view.
- A run view may carry `laws`, `constants` and `unstated`, each optional, with the meaning
  `visualizer/schema/RUN_VIEW.md` gives them. A v2 reader shows them in the inspector and draws nothing from them.

## A12. Sheets of cells: the first capability after Milestone 1

Decision 1. One row is added to §4.2's table of reserved capabilities, ahead of the others: static polygons for a
set of entities, and links between pairs of entities, as `cells.run_view@1` states them today. Its working name is
`sheet_geometry@1`. It is specified when it is built, not here.

## A13. Where a package may be opened

Decision 5.

- **The local server's page** offers "Open experiment" for a folder and for an address on that server. It loads no
  analytics script.
- **The public page** offers neither. It plays the packages staged with it.
- **Staging** refuses a package whose visibility is private, and one that states no licence. A reader on a public
  page refuses a manifest marked private, whatever else is true of it.
- **A run's id is written in the page's address** only for a package the page was staged with.

## The capability registry

Release 1 implements these eleven, with the names of §12.6. Whether the names take the engine's prefix is question 3
of `FOR_THE_LEAD.md`; they are written here as the specification writes them.

| Capability | A package that requires it holds | First real run |
| --- | --- | --- |
| `raw_binary@1` | Arrays as little-endian binary resources with an index, each resource read whole and checked | Milestone 0, the rotor |
| `entity_quantity@1` | Scalar, categorical or vector quantities on entities, on a stream | Milestone 0, the rotor |
| `events@1` | Exact events, and events located only within an interval | Milestone 0, the rotor (exact) |
| `phase_attachment@1` | An unwrapped phase track and a frame turned by it about a mounted axis | Milestone 0, the rotor |
| `rigid_pose@1` | Position and full orientation of a frame over time | A producer's run; synthetic until then |
| `position@1` | Position of an entity over time, with no orientation | A producer's run; synthetic until then |
| `direction@1` | A unit direction over time, drawn as a heading with no roll | A producer's run; synthetic until then |
| `curve_geometry@1` | A centreline of fixed point count within a topology epoch | A producer's run; synthetic until then |
| `material_frames@1` | An orientation at each point of a curve | A producer's run; synthetic until then |
| `curve_quantity@1` | Quantities at the points of a curve | A producer's run; synthetic until then |
| `lifetimes@1` | Entities that are born or retired within the run | A producer's run; synthetic until then |

Reserved, with no reader: sheets of cells (A12), then the families of §4.2 (deforming surfaces, fields on grids and
meshes, large populations, networks, changing connectivity, tiles, observation layers, other stores, exports, live
runs). A package that requires one is refused with its name.
