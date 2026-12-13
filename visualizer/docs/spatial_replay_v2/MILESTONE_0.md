# Spatial replay v2: Milestone 0

The first milestone of `SPECIFICATION.md` (§16): freeze the contract, and carry one small real run from the engine
to the picture. The owner started the build on 30 November 2026, ahead of the engine lead's answers, on the
visualizer lane's own files (`DECISIONS.md`, decision 8). The lead answered on 1 December; the
contract was frozen that day and the engine's files landed on 2 December.

## Where it stands

2 December 2026, at revision 1.6 of the specification, which the engine's lead agreed as written on 1 December (D456 in `docs/DECISIONS.md` on main) and which is now frozen. The engine's files are on main (D458), and so are the recorder's follow-up, version 0.2.0 (D461), and since 3 December the viewer's side (D465). The build went as one thin slice from end to end first, then one capability at a time, each with
its fixture, its breaches and its rows of sampling.

| Part | Stands |
| --- | --- |
| The names, in one table for each language | Built (`tools/lib/replay_contract.py`, `src/spatial/contract.js`); a test holds the two equal |
| Fixtures with invented numbers | Sixteen (`tools/make_replay_fixtures.py`), nine written for this milestone and seven after it, and with revision 2.0 a seventeenth, comparisons (the worked example of `COMPARISONS.md`): many turns of one recorded angle; a driven shaft in two arms, shaped as the rotor's run will be (a torque set, reversed and taken away, with the speed saved as the engine saves it: one row at a change, and the row just before it masked); gaps (masked samples, a run that stopped, a run that failed, a run that failed before it had any state, and a pick that a check refused); a body with a part (a pose with roll, a fixed part and a part turned by a phase); a heading (a position and a direction, no turn about it); lives (born, retired, and one that divides into two with new ids); a curve (its centerline, material frames and a value at each point, over two topology epochs, with a missing point); two clocks (two streams at different rates, an exact event on the fast one, a vector and a category on the slow one); an interval (an event known only within one); and, since decision 15, a moving rod (a body moved along a path by a recorded pose, with five turning parts that reverse at exact events, and quantities of the body on two streams, one of them with a masked sample, in two arms) and schematic mounts (the same rod in one run, its turning parts' mounts declared as illustrations, off the rod); and, since revision 1.7, a sheet (seven six-sided cells lying flat, one of which divides), a surface (a body's flat fan of triangles, at rest in one run and growing in another), forms (a body in the six declared forms, one of them see-through, with a wheel and a filament turned on it), junctions (four square cells joined by junctions, with a bath, a node and amounts of three members) and flat epochs (a flat body's surface over three epochs, a plate that is not flat, and members on a surface and on a curve). The charts have a package of their own (`tools/make_chart_fixture.py`) |
| The tools' validator | Built for the manifest and its refused picks, a view's time, its three declarations of detail, frames, entities and their lives, shapes, domains, streams, events, and every kind of track of the first release, with their masks; the array index and the data, raw or in an `.npz` (`tools/check_replay_package.py`, 87 codes) |
| The packager | Built: it builds beside its destination and leaves nothing behind when it fails; the same bytes each time, a 64-bit array as its own bytes, each segment cut into resources, static arrays apart (`tools/pack_replay.py`) |
| The reader | Built for all of the above: open, check, seek, sample; a frame composed along its parents from a pose or a phase; a curve's points, frames and values by their ids within an epoch; the state just before an event; whether an entity is alive (`src/spatial/`) |
| The two validators on one table of breaches | 155 breaches of a play package, each one code from both, and 9 of a source package, which only the tools' validator reads; and a test that puts a wrong value into every field of sound packages in turn, on which the two give one verdict and the same codes (`tests/spatial_replay.test.mjs`, 23 tests) |
| Not yet in any sound fixture | Two opposite directions; a pose whose arrays have different policies; the state just before a sample of a held pose; lifetimes of a curve's entity; a vector or a category on a curve's points; a curve's arrays cut across several resources; the normalized coordinate (a breach has it) |
| Not built on the lane's side | A 32-bit reduction with its checked error. Of the viewer's behaviour in specification §13: a camera preset that a package declares (the contract has no field for one: presets come in a later revision, in a document of hints, as `SHAPES.md` says under "Camera presets: where they went"), and a trace view that fills the page (the traces are on the card: the page gives a view no place of its own instead of the stage yet) |
| The view | In the Experiments tab's place (`src/lenses/spatial.js`, whose head says what lives where: the card, the chart, the inspector, the scene and the swept forms are each a class with one job in a file of its own; `src/spatial/playhead.js`; `src/spatial/lineup.js`): shapes placed by recorded frames (static, turned by a phase, or moved by a pose), a heading drawn the same all the way round, points that follow recorded places, nothing drawn outside a life, a curve drawn through its recorded points with a tick for each material frame and nothing drawn to a missing point, an event known only within an interval said as its stretch, a mark's swept form when a frame turns fast, two arms side by side under one playhead, the values at the playhead, a chart, the events with the state just before each, steps along saved samples, the inspector, a part kept in the middle. Run in a browser with real presses (`tools/check_spatial.mjs`, 86 checks, 14 of them on the engine's real run, run on the graphics card: opened from the landing's list and by its address, with and without the first path's run files, the values at a time, at an event and just before it, the drawn angle, a press on a part that opens its panel, a step, play and pause, a part kept in the middle, the way back, and a pose, a heading, lives and a curve each drawn where its fixture puts it, two clocks at one time, a vector, a category's word, an interval event, and a run that stopped and one that failed, each said so on the card with its own reason). The picture is fitted to where the shapes are over the whole of a small run. A package marked private is refused on any page but its own server's. The inspector says of a part how it is modelled, recorded and drawn, from the run's own three declarations of detail; a pick that a check refused is told on the card with its reason, and is offered as no run; a run that failed before it had any state is opened and says so. It draws in the stage's own look: studio light, soft shadows between the parts and nothing under them, forms tessellated to their size on screen, and one swept surface for a curve through its recorded points. An illustration has a matte, ringed finish that tells it from a recorded shape without hue. A quantity can colour the parts it is recorded on ("Colour by" on the card), on one scale that both runs share, with a missing value in neutral bands and a part the quantity does not cover as glass. A press on a curve picks one of its points, by its own id. A sphere, a capsule or frame axes on a frame that a recorded angle turns faster than can be followed is drawn as the form its turn sweeps out, in its own finish. A mark is drawn no wider than the part it marks. Two runs can be lined up at an exact event of a kind both have: each is read at its own time, the offset is said, and nothing is stretched. The distance between two parts' recorded places is measured at the playhead, and refused with its reason where a place is an illustration or a part is not there. A run that stopped or failed offers the start and the end of each stretch it has state for. Runs that record no shape are shown as traces on the card. A phone's narrow window and the dark theme are run in the browser check. Not run in a browser: the folder opener (a test without one reads a chosen folder), and a long run. Without a browser, `tests/spatial_view.test.mjs` holds where each shape is drawn, the playhead, the server's route and the store's budget |
| The local server's route and the opener | Built: `tools/serve.mjs --packages DIR` serves play packages to its own page, which lists them on the Experiments landing and opens a folder of this machine. A published page is told of none |
| The staging refusal | Built (`src/spatial/staging.js`, `tools/stage_site.mjs`): a package marked private, and one that states no licence, is refused by name and by reason. A public one is staged only where the site's tracked list names it (`data/site/packages.json`), as the packager made it, within the cap of 256 MiB a package, and sound by both validators (`tools/lib/site_packages.mjs`); on the site's public page, the reader refuses a private or unlicensed manifest too (`docs/HOSTING_AND_API.md`, section 11) |
| The contract under `visualizer/schema/` | Written: the readable contract (`schema/SPATIAL_REPLAY.md`), the name registry and a JSON Schema of each document (`schema/spatial_replay/`, written by `tools/replay_schema.py` and held to it by a test). Frozen at revision 1.6: the status line at the head of the readable contract is the lead's. Revision 1.7, which the lead ruled on 7 December 2026 and landed on main on 8 December (D484 there), has the rows promoted from `SURFACES.md` and `SHAPES.md` written in, and the status line says revision 1.7. Revision 2.0, promoted over it, has what `AMENDMENTS.md` lists written in, and the status line the lead writes for it at promotion |
| The recorder under `src/cells`, and the rotor's real run | Landed on main on 2 December 2026 through the engine gate (commit `7f0d36400`, tag `spatial-replay-m0-landed-2026-12-02`; D458 in `docs/DECISIONS.md` on main): the Python validator in `src/cells/records/`, the recorder (`src/cells/records/spatial_replay.py`), Milestone 0's driver (`validation/spatial_replay/m0_rotor.py`) and their tests. The lane drafted them and the lead cleaned, gated and landed them; the tools under `visualizer/tools/` now call the engine's validator. This world cannot be run uncompiled within any tier (about 16 s a step), so the lead chose one compiled run for the recorder's passivity test (D456): recording changes nothing the result holds or what `write_run` saves of it, before against after. The lead recorded a validated source package of the rotor's run with the landing (D458). The lane packed that package on 2 December: the reader's validator passes it and the view plays both its runs. The same day it was committed with the viewer's tests, byte for byte (`tests/engine-packages/m0-free-rotor`; `DECISIONS.md`, decision 14): a test holds it to numbers derived by hand from its own parameters, the browser check plays it, and the view is measured on it (the rows below). The recorder's follow-up landed on 2 December too, as the lane drafted it (D461): version 0.2.0 writes curves, asks for a stated `visibility`, and has a source statement for a producer that ran no engine |
| The producer's guide | Written (`PRODUCER_GUIDE.md`): how a finished run is recorded, checked, packed and played, with four examples. A test runs the examples as the guide prints them (`tests/spatial_replay.test.mjs`): the three that recorder 0.2.0 can write (a curve too), and all four with recorder 0.3.0, which writes what revision 1.7 added. Walked on a fresh checkout on 2 December: recording, checking and packing worked as printed, and playing did not, for the fault in the next row. Walked again with it fixed, on a checkout with no `out/runs`: both packages open, and the turning part reads -16 and -8 rad/s at 0.5 s, as its setting gives (-4 over a drag of 0.25 and of 0.5) |
| Playing a package on a fresh checkout | Works since 2 December. The page offers its Experiments tab wherever its server has packages, with or without the first path's run files (`out/runs`, made from the engine's saved experiments and never committed). Without them the tab's landing lists the packages and no card. Held by the browser check (`tools/check_spatial.mjs`) on a server with packages and no runs folder: the tab is offered; its landing lists the packages and no card, and never fetches the cards' file; a package opens by a press and by its address, and plays; the way back gives the landing again; an address of a first-path run opens the landing; and on a phone's window the landing lists them and a press opens one. A server with neither offers no tab, and one with both shows the cards as before |
| The browser check | Built on the fixtures and on the real run (`tools/check_spatial.mjs`, listed in `tools/check_all.mjs`): 86 checks on the graphics card on 2 December. Fourteen are on the real run's package, on a server with packages and no run files of the first path: it is listed by its own title with no word of invented numbers; a press opens its two arms; at 1 s the card reads 32 and 16 rad, 32 and 16 rad/s, 8 pN nm, and the work and the heat in pJ; each mark is drawn at its recorded angle at 1 s, at 2 s and when paused after playing; its two events are listed; just before 2 s the speed has no value and says the sample is missing, and at 2 s the values change as derived; it plays and pauses; nothing on the page marks its numbers as invented, while its shapes are still said to be an illustration and its standing says "for development only, not judged"; thirty seeks fetch nothing more and make no new graphics objects; and it opens by its address at 3.25 s. No row reads the swept form of its mark: at 32 rad/s how far a mark sweeps in a frame depends on the frame's length. A fault put into the reader on purpose (a masked sample read as the 0 it stores) fails the real run's test and its row just before 2 s. One older row needs the first path's run files (`out/runs`): on a checkout without them the check gives 85 of 86 |
| The measurements | Made on 3 December 2026 on the real run's package, with `tools/measure_spatial.mjs`, on processors that were idle when each run began (`VIEWER_AND_PACKAGER.md`, section 6, has every number, how it was taken and the budgets set from them). On the graphics card: the first picture 1.36 s after the navigation starts, a seek drawn in 18 ms, 16.7 ms between frames while playing (60 a second), and nothing held more after 200 seeks but 0.8 MB of the page's heap. In software, on one core, the first picture takes 28 s, and in the full look a frame came every 3.1 s, 3.0 s of it contact shade at full size and not the machine's load. Since 5 December the look gives contact shade up 10 to 15 s after the first moving frame in most openings, and the run plays, at 0.15 to 0.2 s a frame. No seek on this package needs a fetch, so that time is not measured. Earlier, one trial without a browser, on a million samples of invented numbers (24 MB in six resources): the run opens in about 60 ms, a seek that fetches a resource takes about 35 ms and one that does not under 0.1 ms, playing costs about 0.1 ms a frame to sample, and the reader holds no more than its budget and what one state needs. Until 7 December a long run had not been played in a browser, and the card did not chart more than 200,000 samples of one quantity. Since then a series of any length is charted, and a package of 2,000,001 samples a run was opened in the browser with six charts of both runs, and played (`VIEWER_AND_PACKAGER.md`, section 8, has what it cost) |

Seven rows of the tests below are held by the real run as well, one of them in part: the last column says which. The others are proven on invented numbers only.

## The engine models it runs

- **Model:** `cells.model.resolved_pump_tissue@3`.
- **Kind:** `cells.kind.transporter@1`, with a rotor on its axis `cycle_rotor`.
- **Law:** the overdamped rotor of FR-61 and FR-62 (`src/cells/laws/mechanics/overdamped_rotor.py`).

The lead confirmed the model on 1 December 2026 (`FOR_THE_LEAD.md`, question 4).

## The run

One small development world, in two arms.

- **The world:** one free rotor (`count` 1) under an external torque. The schedule drives it forward for several
  whole turns, reverses it for several more, and then stops it.
- **The second arm:** the same world at twice the drag. FR-61's own variation: the speed halves.
- **Saved** at every accepted step, as 64-bit numbers.
- **The driver** is new and small: `validation/spatial_replay/m0_rotor.py`. It runs from a frozen snapshot and
  saves through the ordinary run writer and the recorder. `validation/rotary_load/` is not touched. Its package
  says `judged: false`, and its status says that it is for development only.
- **The names.** The rotor is an entity of type `cells.rotor`, and each scheduled change of the torque is an
  event of kind `cells.control_set`.
- **The last change,** the stop, lies strictly inside the run, so that the run's last row lies in the stopped
  stretch.

What the run saves, and what the package states of it:

| From the run | In the package | Origin |
| --- | --- | --- |
| `rotor_angle_rad`, unwrapped | A phase track, and a frame turned by it (`phase_attachment@1`) | Simulated |
| `rotor_speed_rad_s` | A quantity on the rotor: a rate, held between changes of the torque. At a change the run saves the speed of the step that starts there, and the row just before it is masked, never filled in (specification §17.4) | Simulated |
| `rotor_external_work_pJ`, `rotor_dissipated_energy_pJ` | Quantities on the rotor: totals since the start | Simulated |
| Each scheduled change of the torque (`experiment.rotor_controls`) | An exact event at its step boundary (`events@1`) | Prescribed |
| The torque between its changes | A held quantity on the rotor, with a sample at each change and one at the run's end | Prescribed |
| The drag, the torque's values | The run's parameters. Since revision 2.0 a parameter's value is a number, words, or true or false, so the run's parameters are the drag, the step and the end, each declared in the package, and the torque's values are its held quantity and its events alone; the two arms are stated as a sweep over the drag | Prescribed |
| Where the shaft sits, which way it is drawn to turn, and what it and its cell look like | A static mount frame and plain shapes | Illustration: the model has no geometry |

The torque and its changes are read from the experiment's schedule, since a run does not save what a control
applied (`FOR_THE_LEAD.md`, gap 1). The direction drawn is a convention of the picture: the model fixes no axis
in space and no handedness (gap 2; specification §7.4).

**What the run does not give.** No pose of a body, no heading, no position, no curve. Those capabilities are built
in release 1 and are proven here by synthetic fixtures only (`DECISIONS.md`, decision 3).

| Capability | Proven in Milestone 0 by |
| --- | --- |
| `raw_binary@1`, `entity_quantity@1`, `phase_attachment@1` | The rotor's run |
| `events@1` | The rotor's run (exact events); a synthetic fixture (an event within an interval) |
| `rigid_pose@1`, `position@1`, `direction@1`, `curve_geometry@1`, `material_frames@1`, `curve_quantity@1`, `lifetimes@1` | Synthetic fixtures only, until a producer's run supplies them |

## The synthetic fixtures

Small packages written by a tool, with invented numbers. Each is marked as synthetic in its own words, and the
viewer shows the mark on the picture and in the legend (`visualizer/schema/QUANTITY_LAYERS.md`, rule 6). None is a
result.

| Fixture | What it holds |
| --- | --- |
| A body with a part | A pose with roll; a child frame with its own turn and offset, so that composition and handedness can be told |
| A heading | A position and a direction, with no orientation |
| A curve | A centreline with material frames over two topology epochs |
| Lives | Entities born and retired, one dividing into two with new ids |
| Two clocks | Two streams at different rates, one with an exact event and its left-limit sample |
| An interval | An event known only within an interval |
| Gaps | A mask with missing samples; a run that stopped early; a run that failed |
| Many turns | A phase over hundreds of turns with a reversal, sampled sparsely and densely |

Beside them, the breaches: one small package for each rule a validator holds, with one thing wrong.

## What is built, in this order

1. **The contract, frozen.** The readable contracts, the JSON Schema files and the capability registry, under
   `visualizer/schema/`, written to the lead's answers. The lead reads them before they are frozen.
2. **The fixtures and the two validators.** The Python one for the packager (`tools/check_replay_package.py`), the
   JavaScript one in the reader. Both are held to the same fixtures (specification §16.1).
3. **The recorder,** `src/cells/records/spatial_replay.py`, drafted by the visualizer lane and landed by the lead
   (`FOR_THE_LEAD.md`, question 2; the owner agreed on 1 December), with the Python validator moved beside it; then
   the driver and the run's source package. A run names its frozen snapshot by identity, never by its path.
4. **The packager** (`tools/pack_replay.py`), with its report.
5. **The reader** (`src/spatial/`), with its tests of sampling.
6. **The view:** an entry view in the Experiments tab, drawing plain shapes, a phase attachment with its swept
   form, the timeline, a chart, the inspector, a following camera and two arms.
7. **The local server's route and its opener; the staging refusal** of a private or unlicensed package.
8. **One browser check, and the measurements** (`VIEWER_AND_PACKAGER.md`, section 6).

Steps 5 to 7 follow what was chosen in `VIEWER_AND_PACKAGER.md` (`DECISIONS.md`, decision 7).

## The tests

Two test files in the viewer (`tests/spatial_replay.test.mjs`: the fixtures, the two validators, the packager and
the reader; `tests/spatial_view.test.mjs`: the scene, the playhead, the local server and the view's own rules), three
rows of the staging test, one browser check (`tools/check_spatial.mjs`), and one test file in the engine
(`tests/unit/test_spatial_replay_m0.py`, on main). Each row of the specification's §16.1 is held in one of them. The
last column says what holds today. Where it names the real run, the row is held on the engine's own numbers
(`tests/engine-packages/m0-free-rotor`, recorded at revision 2.0); everywhere else, on invented ones.

| §16.1 | Held by | Today |
| --- | --- | --- |
| Producer neutrality | The engine's test, once: this world with and without the recorder saves the same results | Yes, on main since the landing: `test_recording_changes_nothing_the_run_holds_or_saves`, one compiled run of this world, before against after |
| Source agreement | The packager's test: a 64-bit array is the same bytes in the play package; a 32-bit one is within its stated budget | A 64-bit array, yes, from a raw file and from an `.npz`; on the real run, each of a run's 19 arrays is its source's bytes in the play package. No 32-bit reduction is built |
| Coordinate convention | The reader's test, on the body with a part | Yes |
| Full orientation | The reader's test (the roll survives); the fixture table (a heading given as a pose is refused) | Yes |
| Phase preservation | The reader's test, on the run and on many turns; the browser check reads the drawn angle | Yes, on many turns and the driven shaft; on the real run, the angle on both sides of each change of the torque, the frame it turns at 1 s, and in the browser the mark drawn at its recorded angle at 1 s, at 2 s and paused after playing |
| Multirate sampling | The reader's test, on two clocks | Yes |
| Exact event boundary | The reader's test, at the event and just before it (specification §9.3); the fixture table | Yes; on the real run at 2 s and at 3 s, on both sides, in the test and (at 2 s) in the browser |
| Interval event | The fixture table (a segment boundary tied to an interval is refused); the reader's test | Yes: the refusal, and a fixture whose event is given with no time and breaks nothing |
| Lifetimes and identity | The fixture table (an id used twice is refused); the reader's test at a retirement | Yes |
| Geometry and material identity | The fixture table; the reader's test (nothing is blended across an epoch) | Yes, on the curve: its points keep their ids within an epoch, and nothing is joined across a change of epoch or a missing point |
| Random seek | The reader's test: the state at a time by a seek is the state by stepping to it | Yes: a seek through five resources gives what a seek through one gives |
| Async seek | The reader's test, with a resolver made slow | Yes |
| Missing data | The reader's test: what is masked stays unavailable, and is never zero | Yes; on the real run the speed just before each change is unavailable, never the 0 its masked row stores, in the test and in the browser |
| Accounting readouts | The packager's test, on the run: work and dissipation are the run's own arrays | Yes, on the real run: its work and its heat are the engine's own saved bytes, and read within 1e-13 of the totals derived by hand (768 and 384 pN nm from 3 s). On the driven shaft's invented numbers too |
| Capabilities and version | The fixture table: an unknown required capability, and a file of the first path, are refused by name | Yes; the view also names what it cannot draw |
| Partial and failed run | The fixture table; the reader's test | Yes: the reader gives nothing past where a run stopped, and the view says of each run that is not complete that it is not, with its reason |
| Storage integrity | The fixture table: one breach each of a size, an offset, a shape, a digest and an index | Yes |
| Standalone playback | The packager's test (nothing outside the folder is named); the browser check opens it from the local server alone | Yes: the browser check opens a package from a local server that has no run files of the first path ("Playing a package on a fresh checkout", above); the real run opens there by a press and by its address |
| Bounded resources | The reader's test (the store stays under its budget); the browser check (the counts of graphics objects after many seeks) | Yes: the store's budget over forty seeks, and in a browser thirty seeks leave the counts of graphics objects as they were. In part on the real run: thirty seeks fetch nothing more and leave the counts as they were, and after 200 the page holds 0.8 MB more of heap and nothing else; but with 18.7 KB of arrays it never nears the store's budget |
| Portability | The reader's test: the two resolvers give the same arrays | Yes: over HTTP, from a folder on disk, and from a folder a visitor chose |

Each new test that runs a world states its seconds and its reason at landing (`AGENTS.md`).

## The gates

- **The viewer's:** `npm test` and the browser check, on the visualizer branch.
- **The engine's:** tiers 1 and 2, at the lead's landing of the recorder.

## What it does not claim

- No biology. The run is a development run of one rotor and is not the registered experiment `rotary-load-v1`,
  whose fail stands (D442).
- Nothing of poses, headings or curves beyond "the reader reads them and the view draws them", from invented
  numbers.
- No speed or size beyond what is measured on this run.

## Not in Milestone 0

- Sheets of cells (specification §4.2).
- The drawn machine: release 1 draws plain shapes (`DECISIONS.md`, decision 7).
- A package archive, reading by range, and any store other than raw binary.
- A producer lane's own experiment: that is Milestone 1.
- Showing this run on the public site. That is the owner's choice at the milestone's end.
