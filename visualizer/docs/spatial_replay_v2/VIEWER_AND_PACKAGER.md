# Spatial replay v2: the reader, the view and the packager

How v2 could be built in the viewer beside the first replay path, which stays as it is (`DECISIONS.md`, decision 1).
This is a design put as options, each with a recommendation. The owner left its four choices to the visualizer
lane, and section 7 says what was chosen. It was written before the build: section 1 describes the code as it stood
then, and `MILESTONE_0.md` ("Where it stands") says what has been built since, which follows the choices of section 7.
Paths are under `visualizer/`.

## 1. What was there to build on

Read from the code at `fa622ed5e` (the visualizer branch with main `f7e841628` merged), before anything of v2.

**A view is a lens.** The viewer calls a fixed set of methods on it: `activate`, `deactivate`,
`update(dt, time, real)`, `setSelection`, `setHover`, `focus`, `entities`, `sections`, `applyPalette`, and reads its
`pickRoots`; `chrome()`, `describe`, `player`, `seek`, `scaleInfo` and `dispose` are optional
(`src/ui/viewer.js`, `src/ui/entry_views.js`). A lens is either listed in `LENSES` (`src/ui/viewer.js`) or
registered as an entry view with `registerEntryView(kind, …)`, as the vesicle's and the lineage's views are. An
entry view is the view of a model system: an entry of the scene, shown in the Cell view's place or, through a door of
the Experiments tab's list, in that tab's place. A third kind of view takes the Experiments tab's place with no entry
behind it: a part of an example (the tissue line, `showPart` in `src/ui/viewer.js`).

**Parts that any replay can share.**

| Part | Where | What it needs of a run |
| --- | --- | --- |
| The playhead | `Player`, `src/replay/player.js` | `start`, `end`, a way to step; it keeps one 64-bit time and a speed |
| The timeline | `<cells-timeline>`, `src/ui/timeline.js` | The player, the run's times and its events |
| The chart | `<cells-trace>`, `src/replay/trace.js` | One series: times, `indexAt`, `isValid`, a record with `at`, `range` and `unit` |
| The inspector | `<cells-panel>`, `src/ui/panel.js` | An entity with facts, sections, sources, a chart or any figure |
| The legend | `<cells-legend>`, `src/ui/legend.js` | What the lens's `chrome()` gives |
| The scale bar | `updateScaleBar`, `src/ui/viewer.js` | The lens's `scaleInfo()` |
| The swept form of a fast turn | `sharpness()`, `src/layers/machine_motion.js` | The turn in one frame |
| A drawn machine | `buildMachine`, `src/lenses/machine_parts.js` | An angle: `built.spin.rotation.y` can be set by any caller |

**Parts that are tied to sheets of cells,** and are left alone: `src/lenses/replay.js` (it opens only a run whose
cells are polygons), `Catalogue` (`src/replay/catalogue.js`), `src/replay/run.js` (32-bit times, one clock for
every record, base64 arrays) and `tools/adapt_run.py` (one adapter for each experiment, by its id).

**What was missing then** (each has been built since, but a chart of two series, which the view draws itself).

- No reader of binary files. `tools/serve.mjs` serves JSON under flat names and cannot serve a folder;
  `tools/stage_site.mjs` refuses any published data file that is not JSON (the stills are its one exception).
- No 64-bit arrays, and no array read in chunks.
- No camera that follows a moving thing.
- No view of two arms of one experiment side by side. The nearest thing is the lineage view, which draws two runs
  under one clock (`setPair`, `src/lenses/lineage.js`).

**Rules already in force that v2 keeps** (`schema/QUANTITY_LAYERS.md`).

- Rule 6: invented numbers carry "Invented numbers · no run of Cells' engine" on the picture and in the legend.
  Every synthetic fixture shown in the viewer carries it.
- Rule 11: illustration carries "Illustration: not a run". A shape drawn for context with no state behind it
  carries it.
- Rule 13: a machine's motion is illustration from papers until Cells models the machine; then its run's numbers
  replace the papers'. A recorded phase is such a run.
- A lens's code names no species and no model (`tests/species_levels.test.mjs`). The v2 view is generic by this
  rule as well as by the specification's.

## 2. The reader

The reader turns a play package into objects that answer one question: what is the state at this time? It has no
drawing in it and runs in Node as it does in a browser, so every rule of sampling is tested without a browser.

**Its objects.**

| Object | What it is |
| --- | --- |
| `Package` | The manifest: the experiment's words, its runs, its capabilities, its standing. Refuses what it cannot read, by name and scope (package, run or representation) |
| `RunView` | One run's semantic view: its entities, frames, streams, tracks, events and declarations |
| `Entity` | A stable id, a type, a lifetime, its relationships, its representations |
| `Frame` | A node of the frame tree: static, driven by a pose track, or turned by a phase attachment |
| `Stream`, `Segment` | A sampling schedule and its stretches of time (specification §9.1) |
| `Track` | Sampled values on a stream. One class for each kind: pose, position, direction, phase, curve, material frames, quantity. Each answers `sample(time, side)` with a value and how it was got: saved, interpolated, or unavailable with the reason |
| `ArrayStore` | The array index, the chunks in memory under a budget, and a resolver that fetches a resource |
| `SceneState` | The answer for one time: every frame's place in the world, composed in 64-bit numbers, and every enabled track's value |

**Resolvers.** One small interface, `fetch(path, { signal })`, gives a resource's bytes. Two are built: one over
HTTP on the page's own site, one over the files of a folder the visitor chose. A resource's length and digest are
checked before any array is read from it.

**Seeking.** Each seek has a number. A resource that arrives for an older seek is kept in the store and never
becomes the state shown. A seek that is no longer wanted cancels its fetches.

**Where it goes.**

| Option | For | Against |
| --- | --- | --- |
| **A. A new folder, `src/spatial/`** (recommended) | The first path is not touched; the two readers share only the player and the page's parts | Two readers to keep until sheets move to v2 |
| B. Grow `src/replay/run.js` and `source.js` | One reader | It rewrites the first path under its published runs, against decision 1 |
| C. A page of its own | The most separate | The Experiments tab, its cards and its addresses would not reach it |

## 3. The view

**Where it opens.**

| Option | For | Against |
| --- | --- | --- |
| **A. In the Experiments tab's place, as a view of its own** (chosen, and built so) | The way the tissue line is built in (`showPackage` beside `showPart`). It shares the player, the timeline, the panel, the legend and the scale bar, and a package opened from a folder needs no entry in the scene | One more thing the Experiments tab can show in its place |
| B. An entry view, `registerEntryView("spatial", …)` | The way the vesicle's view is built in | An entry view needs a model system's entry in the scene, and reads each run as one JSON file. A package opened from a folder has no entry. This was the first recommendation; reading the code showed it does not fit |
| C. A tab of its own in `LENSES` | Easy to find | The Experiments landing would need a second way in, and the tab would be empty on the public page until a public package exists |
| D. Inside `src/lenses/replay.js` | One Experiments lens | That lens is 1,583 lines about sheets |

**How it draws.** One object for each kind of representation, each a small module with the same three calls
(build, place at a state, release):

- capsules, spheres, markers and axes as instanced meshes, one mesh for each shape and material, however many
  entities there are;
- a polyline as a tube whose centreline is the recorded points and nothing smoother;
- a heading as an axially symmetric glyph with no mark that could show a roll;
- a phase attachment as marks on the turning frame, with the swept form above the threshold (specification §13.4).

World coordinates stay 64-bit on the processor. The scene is drawn about a local origin (the thing followed, or the
run's middle), so that a part a few tens of nanometres across, on a body that has travelled far, keeps its
precision on the graphics card.

**New parts.**

- **A following camera.** The rig's target takes a chosen frame's place each frame. Nothing follows anything today.
- **A package opener,** on the local page only (specification §13.1).
- **Two arms.** Two `SceneState`s under one player, at equal time from each run's own origin.

| Two arms drawn | For | Against |
| --- | --- | --- |
| **Side by side in one picture** (recommended) | The lineage view's way; one camera, one scale bar | Each arm has half the width |
| One over the other, one faint | A difference in a path shows at once | Hard to read once the paths part |
| Two pictures, cameras linked | The most room | Two render passes each frame |

**The chart.** `<cells-trace>` draws one series from a run-like object. Each quantity track is given to it through
a small adapter (its stream's times, its values, its validity), so the chart needs no change. A saved sample and an
interpolated value are told apart in the reading. Two arms are two charts, one above the other, until a chart of two
series is worth building.

**The inspector.** A chosen entity or quantity is a panel entity built from the package's own declarations: what it
is, where its shape and its motion come from, the model's approximation and what it leaves out, the unit, the frame,
the sign, the sample time or the interpolation, and any magnification of the drawing (specification §13.5).

**The detailed motor.** `buildMachine` can be turned by a recorded phase. Whether release 1 draws it, or draws
plain shapes only, is open:

| Option | For | Against |
| --- | --- | --- |
| **Plain shapes in release 1; the drawn machine as an optional representation after it** (recommended) | Nothing is drawn that the run does not state. The machine's dimensions come from papers and structures, and a package would have to say that they match its model | The first replay looks plainer than the Cell view's motor |
| The drawn machine in release 1 | The better picture at once | A capability for viewer assets, and its rule for when a shape matches a run, must be agreed first |

## 4. The packager

It reads a source package, checks it, and writes the play package. It computes no physics.

| Option | For | Against |
| --- | --- | --- |
| **A. Python, standard library only: `tools/pack_replay.py`** (recommended) | As the viewer's other tools are. `tools/lib/npy_reader.py` already reads NPZ members; a 64-bit array passes through as its own bytes | A length's unit conversion is written by hand |
| B. Python with NumPy | Shorter | The viewer's tools would need the engine's environment |
| C. Node | It would share its decoding with the reader | A producer would need Node to package a run |

- **`tools/check_replay_package.py`** checks a package of either level and says what is wrong in sentences, each
  with a code, as `tools/check_package.py` does for the first contract. The packager runs it first.
- **It writes a report** beside the package: what it left out, what it converted, each array's source and size.
- **The same source gives the same bytes** (specification §5.3).
- **Resources are cut to a size** that makes a seek cheap. It starts at about 4 MiB and is set from measurement.
- **It is not `tools/adapt_run.py`.** That tool holds one adapter for each experiment. The v2 packager has none: an
  experiment it cannot package from its declarations alone is refused.

## 5. Serving and staging

- **The local server** (`tools/serve.mjs`) gains one route that serves a package folder, binary files included.
  Its content policy is unchanged: the page fetches from its own server only.
- **The staging refusal** of a private or unlicensed package is built in Milestone 0 (decision 5).
- **The public site** (`tools/stage_site.mjs`) admits a binary resource only when the first public v2 package is
  staged, with its size budget.
- **Every file under `schema/` is listed in the site's `llms.txt`.** Whatever is written there is public reading.

## 6. What is measured

On Milestone 0's package, on this machine: the time to the first picture, the time of a seek that needs a fetch
and of one that does not, the frame time while playing, and the memory held after many seeks. The budgets are set
from those numbers. Nothing is said of larger scenes from them.

### Measured, 3 December 2026

With `tools/measure_spatial.mjs`, which holds no bound and is no check. It packs the committed package
(`tests/engine-packages/m0-free-rotor`), serves it as the browser check does, opens it in the browser the check
opens it in, and takes every time inside the page, on the page's own clock. A picture counts as drawn when the
page's graphics library reports it finished.

- **The package:** 11 files and 73,689 bytes as its source; 18 files and 86,712 bytes packed, 18,704 of them
  arrays, in 4 resources a run. An opening fetches 17 files, 74,594 bytes.
- **The page:** a window of 1440 by 900 at a pixel ratio of 1, one browser on one core (two processors), opened in
  the stage's full look.
- **The machine:** the lane's processors were idle when each run began (a load average of 4 over 32 processors). It
  rose to 12 during the software run, part of that the run's own drawing.
- **Samples, both runs:** 5 openings, 199 seeks in 5 rounds, 5 plays and 5 more with each frame's cost.

| | On the graphics card (an L4 through Vulkan) | In software (SwiftShader) |
| --- | --- | --- |
| First picture, from the navigation's start: median (least to most) | 1.36 s (1.32 to 2.14) | 28.3 s (23.1 to 30.5) |
| From the page holding the package's view to that picture, median | 0.38 s | 16.1 s |
| One resource's fetch while opening, median | 16 ms | 32 ms |
| A seek that needs no fetch: its state placed, median | 1.7 ms | 2.2 ms |
| The same seek, to the end of the frame that draws it: median (95 in 100 under) | 18 ms (20 ms) | 18 ms (123 ms; the longest 3.2 s) |
| A seek that needs a fetch | None on this package | None on this package |
| Between frames while playing: median (95 in 100 under) | 16.7 ms (24.5 ms) | 3.1 s (7.6 s) |
| The page's own work in a frame, and its draw alone, median | 5.1 ms and 1.1 ms | 7.3 ms and 1.7 ms |
| Plays that reached the run's end | 5 of 5, 3.5 s of the run in 3.53 s | 2 of 10; the others were cut at 30 s, about 1 s into the run |
| Held after the seeks | 0.78 MB more of the page's heap after 200 seeks (15.0 to 15.8 MB), in steps that shrink from 0.38 to 0.03 MB a round of 40 | 0.41 MB more after 160 seeks (9.1 to 9.5 MB), between the readings that compare: before them the browser let go of an earlier page's document |

What the numbers say, and what they do not:

- **On the card the run plays at the screen's rate:** 16.7 ms between frames is 60 a second, with the page's own
  work a third of a frame.
- **No seek on this package needs a fetch.** A run is four resources, and the view reads them all before its first
  picture, when it reads where the shapes are at five times across the run to fit the camera. So the time of a seek
  that fetches is not measured here. It waits for a package large enough to leave resources unread at opening.
- **Nothing else grew.** Over the seeks the page's own nodes (331), the graphics library's geometries (7) and
  textures (9), and the bytes the reader's stores hold (18,704) stayed as they were.
- **In software, on one core, the run does not play, and that is not the machine's load.** A frame comes every
  3.1 s while it plays (each play's median between 3.08 and 3.16 s). It was 3.3 s the day before on a machine that
  other work kept half busy, which points to the cost of drawing the full look at this window's size in software
  and not to the load. The page does not see that cost: its own work in a frame is 7.3 ms, and the draw it reports
  finished 1.7 ms, so the time passes outside the page's script. Where exactly was not measured. A seek's 18 ms in
  software may likewise be the time to hand its frame over and not the time until it is seen.
- **The look answers slow frames too slowly there.** It judges the middle frame of every 45 that move
  (`src/core/look.js`) and gave up one step, contact shade at half size, after about 90 frames of playing: at 3 s a
  frame that is more than two minutes for each step. Open, for the lane: to judge sooner where frames are this slow.
  Software drawing is quicker on more cores (`README.md`: the look check takes 162 s on one core and 49 s on four),
  and nothing was measured on more than one.
- **The day before, on a half-busy machine** (2 December, every processor about half taken by other work), the
  card gave 1.80 s to the first picture, a seek drawn in 20 ms and 22 ms between frames; the tool's builder, on a
  core that was quiet when it started, 1.63 s, 19 ms and 19 ms. The heap's growth over 200 seeks was 0.78 MB each time.
- **Nothing is said of larger scenes.** The package is one rotor in two arms, 225 saved times each.

**The budgets,** set by the lane from the run on the card, for this package on this machine's card with one core:
the first picture within 2.5 s of the navigation's start; a seek that needs no fetch drawn within 35 ms, two frames
of a 60 Hz screen; a median of 20 ms or less between frames while playing; and after 200 seeks nothing held more
but the page's heap, and that by less than 2 MB. No check holds them yet: the measuring tool holds no bound. Software
drawing has no budget, since the run does not play there.

### 5 December 2026: what the time in software is, and the look's answer

This closes the two open points above for this package; what is left of them is said at the end. Each number was
taken on this machine with its load average beside it (32 processors). "One core" is processors 12 and 28;
"four processors" is 12, 13, 28 and 29.

**What costs the time: contact shade at full size.** The view was played in software with the look held and one
thing switched at a time:

- an effect switched by hand, as the look's trial switches it;
- the sun's shadows;
- the resolution the picture is drawn at.

Each figure is the middle of ten gaps between frames drawn while the run played, at 1440 by 900. On one core the load
average was 35 to 38, with other work on most processors. On four processors it was 10, with the lane's other
processors idle.

| Drawn | One core | Four processors |
| --- | --- | --- |
| The whole look | 3.26 s | 1.65 s |
| Contact shade at half size | 0.99 s | 0.51 s |
| No contact shade | 0.22 s | 0.089 s |
| Studio reflections and filmic light only (the look's lowest step) | 0.17 s | 0.088 s |
| The plain look | 0.16 s | 0.11 s |
| The whole look without the sun's shadows | 3.19 s | |
| The whole look without any one of its six other effects | 3.16 to 3.29 s | |
| The lowest step without shadows | 0.13 s | 0.077 s |
| The lowest step at half the resolution | 0.13 s | |
| The plain look without shadows, at half the resolution | 0.10 s | |

- **Contact shade is 3.0 of the 3.26 s.** That is three.js's ground-truth occlusion pass and its smoothing, twelve
  samples each, over the page's 1440 by 900 pixels. At half size it covers a quarter of the pixels and costs about a
  quarter. Its pictures are sized by the page, not by the resolution the picture is drawn at, so a lower resolution
  does not touch it.
- **The rest of a frame is the view's own drawing, 0.16 s.** Shadows and resolution together take a third of that.
- **The page's script does not see the cost.** The browser lets the page hand over two or three frames before it has
  drawn the first. So the gaps between frames come as a few short ones and one long one that pays for them, and a draw
  timed in the page with `gl.finish()` ends when the frame is handed over (3 ms). The same draw waited for with a
  one-pixel read took 3.5 s (load 27).

**The look's answer** (`src/core/look.js`, which states the rule):

- The stage now tells the look the whole time between two frames.
- The frames let pass after a change, and the window judged, each end at their number of frames or at their time,
  whichever comes first, and never short of a least number:
  - let pass: 30 frames, or three seconds of them, at least two;
  - judged: 45 frames, or nine seconds of them, at least three.
- A slow window steps down to the first step that could bring a frame under 40 ms. Contact shade at half size can
  make a frame at best four times faster, so a device more than four times too slow passes it over.
- A device near 40 ms is judged as before, and the look still only steps down.

**Before and after, in software on one core** (`tools/measure_spatial.mjs --repeats 3 --seeks 20`; before at
`88d989e6e`, after at `1af7a7713`):

| | Before | After |
| --- | --- | --- |
| Load average, start to end | 10.6 to 22.1 | 20.6 to 18.1 |
| First picture, median | 28.4 s | 25.6 s |
| Between frames while playing, median | 3.15 s | 0.154 s |
| Plays that reached the run's end | 1 of 6 | 5 of 6 |
| The look after the plays | all seven effects | studio reflections and filmic light |

The first picture is the shaders' compiling, which the look does not touch. The memory held after the seeks is the
same in both.

**What a visitor without a graphics card now gets.** The package opened by its address alone plays as it opens.

- **Before, on one core:** in 90 s of play the look gave up nothing, and a frame came every 3.16 s (load 15).
- **After, on one core:** contact shade goes at the first judgement, 10 to 15 s after the first moving frame, in ten
  of eleven openings.
  - Its first frame without contact shade is drawn one to three frames later, because frames already handed over
    still come at the old cost.
  - The run then plays at its own speed, at about 0.2 s a frame, and its 3.5 s are over a few seconds later.
  - The lowest step needs about 12 s more of moving picture, and the look judges only while the picture moves. So it
    comes as the run is played again, three or four times. The probe started each play again at once, and there it
    came 12 to 13 s after contact shade went. The run then plays at about 155 ms a frame (6.5 a second).
- **Two of the eleven openings were played with the look free.**
  - One judged contact shade off at 15.3 s, drew it at 18.5 s and reached the lowest step at 28.2 s (load 4 to 15).
  - One tried half size first: judged at 10.3 s and drawn at about 20 s, with frames of about 1 s. Contact shade went
    at 31 s and the lowest step came at 45 s (load 5 to 15). That opening's own input was not recorded; most likely
    its first window's middle frame was one of the short gaps.
- **The other nine were recorded with the look held,** so that what the stage told it could be replayed through the
  rule. In all nine the first judgement takes contact shade off, 10.2 to 13.3 s after the first moving frame (loads
  between 5 and 19).
- **In none of the ten recorded openings was the look told a frame from before the picture was built.** For six the
  probe recorded it directly. In the other four every frame came while the run played, which begins once the picture
  is built.
- `tests/look.test.mjs` plays ten of these openings.
- **On four processors** (load 7 to 13): before, a frame came every 1.66 s and the look gave up nothing in 60 s.
  After, contact shade went at 24 s and the lowest step at 35 s, and the run then played at 89 ms a frame (11 a
  second). At 1.66 s a frame the run's 3.5 s are over after two or three frames, and the look judges only frames that
  follow a moving one. So there it took several plays, each started again at once.
- **`tools/measure_spatial.mjs` on four processors** gives the first picture in 14.2 s before and 14.7 s after. Its
  plays there are two or three frames long, too few for its frame interval to say anything.

**On the graphics card nothing changed** (`tools/measure_spatial.mjs` with its defaults through
`tools/chrome_gpu.sh`, the L4 through Vulkan, one core; before at `88d989e6e`, after at `6c24b099f`):

| | Before | After |
| --- | --- | --- |
| Load average, start to end | 3.9 to 2.8 | 2.8 to 2.3 |
| First picture, median | 1.30 s | 1.30 s |
| A seek drawn, median (95 in 100 under) | 18 ms (19 ms) | 15 ms (19 ms) |
| Between frames while playing, median (95 in 100 under) | 16.6 ms (24.6 ms) | 16.6 ms (25.0 ms) |
| The page's own work in a frame, and its draw | 4.5 ms and 1.0 ms | 4.5 ms and 1.0 ms |
| Plays that reached the run's end | 10 of 10 | 10 of 10 |
| The look, throughout | all seven effects | all seven effects |
| The heap's growth over 200 seeks | 0.79 MB | 0.79 MB |

**What is still open:**

- **In software the run plays, but not smoothly:** about 155 ms a frame at the look's lowest step on one core, and
  89 ms on four processors. What is left is the view's own drawing, which no step of the look reaches. Shadows off and
  half the resolution together would bring one core to about 0.10 s. Neither is a step of the look, and neither has
  been asked for.
- **A visitor who watches the run once** gets contact shade off and about 0.2 s a frame until it ends. The lowest step
  comes only if the run is played again.
- **One opening in eleven tried half size first,** and its visitor waited 31 s for a picture that plays.
- **The first picture still takes 25 to 28 s in software on one core,** and about 14 s on four processors.
- **A real device without a graphics card,** a phone or a laptop, has not been measured.

## 7. What was chosen

The owner left these four choices to the visualizer lane on 30 November 2026 (`DECISIONS.md`, decision 7). The lane
took the recommendation above for each. Any of them can be changed before the code for it is written.

1. **Where the view opens:** in the Experiments tab's place, as a view of its own. The first choice was an entry
   view in that tab; the code showed that an entry view needs an entry of the scene, which a package opened from a
   folder has not. For a visitor it is the same place.
2. **How two arms are drawn:** side by side in one picture.
3. **The motor in release 1:** plain shapes. The drawn machine comes after it, as an optional representation.
4. **The packager's language:** Python, standard library only.
