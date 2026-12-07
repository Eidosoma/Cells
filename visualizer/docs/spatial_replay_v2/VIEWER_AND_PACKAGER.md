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

## 8. The charts

Built on 7 December 2026, after the owner asked for charts on demand: any recorded quantities of a package, several
at once, charted when asked, in the viewer and outside it. Section 3's "The chart" was the plan before any of it;
this section says what stands. It changes nothing in the contract: a chart reads what revision 1.6 already holds.

### One core, two callers

| Part | Where | What it is |
| --- | --- | --- |
| A series | `src/spatial/series.js` | One entity of one track of one run read whole into arrays of 64-bit numbers, through the reader's own store and rules, and the kernels a chart draws with |
| A scene | `src/charts/scene.js` | Plain marks in pixels, with three ways out: a tree of SVG elements, the text of an SVG file, a canvas |
| The kinds | `src/charts/kinds.js` | One parent class and a table of four kinds |
| What is asked for | `src/charts/request.js` | The one form for a chart asked for, and its spelling in an address |
| The sheet | `src/charts/sheet.js` | From charts asked for and runs opened to charts drawn under one time axis, and their samples as CSV |
| The workbench | `src/lenses/spatial_workbench.js` | The page's own: its box, its controls, the cursor, the address |
| The command line | `tools/chart_replay.mjs` | The same sheet written to a file, with no browser |

The core has no page under it. It measures no text, since Node has none to measure with: a width is estimated from
the number of characters, on the wide side. Its colours are written into each chart, in the page's two themes, so
that a file needs no stylesheet. The page builds its charts from the same marks, and what it saves is the text the
command line writes for the same request: a test holds the two equal byte for byte, and the browser check holds a
file the page saved equal to the command line's.

### The kinds

| Kind | What it draws | It refuses |
| --- | --- | --- |
| `line` | Numbers over time on one axis. A held value as steps, any other as its saved samples joined. Several quantities of one unit share the axis: told apart by tone in one run, by dash in two, where tone is the run's | A category; quantities of different units; more than five on one axis in one run, or three in two |
| `strip` | A category over time: a strip of its states, each in a tone with the package's own word for it. Several are strips one above another | A number |
| `rows` | Several quantities as rows under one another, each on its own scale: a number as a small line, a category as a strip | Nothing |
| `pair` | One quantity against another: the first across, the second up, at the times both were saved | Fewer or more than two; a category |

- **A scale** is the range of the saved samples of everything on the axis, over the whole of the runs shown, or two
  numbers the visitor sets. The chart's head gives the range, and says where the scale was set by hand.
- **Two quantities share an axis only where their units are one.** Of different units they stand in charts of their
  own under the one time axis, or as rows. A chart never has two scales.
- **A chart with no kind,** or with a word the table does not have, is drawn as the default for what it charts: a
  strip for categories, a line for numbers that can share an axis, rows otherwise. The chart says which word it did
  not know.
- **Nothing is drawn across a gap.** A missing sample and a boundary between two segments break a line. A held value
  holds up to the next sample of its segment, also where that sample is missing, and no further. A sample with a
  gap on both its sides is a dot.
- **What cannot be drawn is said where the chart would stand,** never an empty box: a track no run shown has, a run
  that did not save it, a reading the reader refused.

### Where samples outnumber the pixels

A series of any length is charted. The card's chart refused more than 200,000 samples; that limit is gone.

Where the saved samples in the stretch of time shown are more than the plot's pixel columns, each column draws one
upright line from the least to the greatest saved value in it, entered at its first value and left at its last. So
no extreme is lost: a spike of one sample among two million is drawn at its own height. The chart says that it did
this, under itself, with how many samples went into how many columns.

A strip does the same for states. A stretch narrower than a column is a tick in its column, in its own tone where it
is the only short one there. A column that holds several states is drawn grey, and the chart says how many such
columns there are, since no one state is the column's.

One quantity against another has no columns of time. Up to four pairs a pixel of width, consecutive pairs are joined
where the two samples follow one another in both series; past that, every pixel that holds a pair is marked once,
nothing is joined, and the chart says so.

### What the viewer works out

Two things are offered, of two kinds of track, and each is a difference between saved samples and nothing more:

- **A rate of change** (`~rate`), of a cumulative quantity and of an unwrapped angle: between two saved samples that
  follow one another, the later value less the earlier, over the time between them.
- **Turns a second** (`~turns`), of an unwrapped angle: the same, over 2π.

Each is held from the earlier sample to the later, with no value where either sample is missing or a boundary lies
between them. Nothing is smoothed. The chart's head names it ("Shaft angle: turns a second"), a note under the chart
says "worked out by the viewer from saved samples" and how, and the CSV marks its lines `rate` or `turns`.

### Two runs

Both runs shown are in every chart, in the two tones the card gives them. Each is drawn at its own time. Where the
runs are lined up at an event (section 13.3 of the specification), the second run's samples are moved onto the first
run's clock by the fixed offset, the sheet says so in the card's own words, and the time axis is named "the
playhead's, the runs lined up". A run that did not save a quantity is named under the chart.

### One form for what is charted, and its spelling

A chart asked for is one object, whoever asks: the page's address, the command line, the workbench's own state, or a
package that would say which charts to show first (`PRESENTATION.md`, a proposal, whose names these are).

```json
{"chart_id": "speed-and-setting", "label": "Speed, and the setting that drives it", "kind": "line",
 "series": [{"track_id": "speed"}, {"track_id": "setting", "entity_id": "part"}], "scale": [0, 64]}
```

| Field | What it means |
| --- | --- |
| `chart_id` | An id, once among the charts. Without one, `chart-` and the chart's place, from one |
| `label` | A heading for the chart, optional. Never a quantity's name: each series keeps its track's own, under it |
| `kind` | A word of the table of kinds, optional |
| `series` | What is charted together, in order. Each names a `track_id`; an `entity_id` for one entity of a track of several (without it, every entity); a `member_id` for one member of a quantity with members; and `worked`, `rate` or `turns` |
| `scale` | The visitor's scale, `[least, greatest]`, optional |

`PRESENTATION.md` has the first four fields and the first three of a series. `worked` and `scale` are this
section's, and so are the order of a pair's two series and the stretch of time below: they are put to that
proposal in the builder's report, not written into it. This reader reads no quantity with members yet, so a
`member_id` is read, carried and answered with a sentence.

The address spells the same charts in its parameter `charts`:

```
charts  = part *( ";" part )
part    = chart / window
chart   = [ kind ] "(" series *( "," series ) ")" *( "!" option )
series  = track [ "@" entity ] [ "/" member ] [ "~" worked ]
worked  = "rate" / "turns"
option  = "id(" id ")" / "label(" words ")" / "y(" number "," number ")"
window  = "t(" number "," number ")"
```

```
?lens=experiments&package=driven-shaft&charts=line(shaft-speed);line(shaft-work,shaft-heat)!y(0,12288);(shaft-phase~turns)!id(turns);t(0.5,2.5)
```

- **Its own marks are eight:** `;` `(` `)` `,` `@` `/` `~` `!`. None is a mark an id holds (`.` `_` `-`), nor the
  colon, which `POPULATIONS.md` proposes for a member of a population (`<domain>:<number>`, an entity's id here),
  nor one of the address's own (`?` `&` `=` `#` `+` `%`).
- **`t(from,to)`** is the stretch of time shown on every chart, on the playhead's clock, in seconds. It is the
  address's, not a chart's.
- **A label's words** are written with every character but letters, digits, `.` `_` `-` as `%` and its code.
- **A number** is written as JavaScript writes a 64-bit number, so it reads back as the same number.
- **What cannot be read is left out and said,** in words, on the bench or by the command; the rest is read.
- **Which runs are shown is not part of it.** They are the page's own choice, and the command line's `--runs`.
- **A package opened from a folder has no address,** so no link can carry its charts, and the bench says so.

### The workbench on the page

- **It opens from the card** ("Open the charts' workbench"), with the chart the card charts, or by an address that
  has `charts`. A package opened with neither shows the card's one chart as before.
- **Where it stands.** On a wide window, at the picture's right, and the picture is fitted to the room it leaves;
  "Wide" lays it over the picture. On a phone it lies over the picture. It sets its own foot above the timeline's
  head, wherever the page has put the timeline, so it never covers it.
- **One cursor, the playhead,** on every chart with the time axis: one line moved at each move of the playhead, and
  nothing drawn again for it. On a chart of one quantity against another a ring marks, for each run, the pair saved
  last at or before the playhead.
- **A press goes to that time.** A drag across a chart shows that stretch of time alone on every chart; "Zoom in",
  "Zoom out" and "Whole run" do the same by a control. While the run plays past the stretch shown, the stretch
  follows it, a whole stretch at a time.
- **The run's events** are a line through every chart, numbered over the axis and named under it. An event known
  only within an interval is drawn as the stretch it lies in.
- **Each chart** can be drawn as another kind, given another quantity or lose one, given a scale by hand, saved, and
  taken away. "Add a chart" offers every quantity, what the viewer works out, every part of a track of several,
  everything saved of one part, and one quantity against another.
- **The keyboard.** Every chart and control can be tabbed to. With a chart in focus the arrows step the playhead as
  the timeline's do, `+` and `-` change the stretch of time, and `0` or Escape show the whole.
- **Saving.** A chart, or all of them, as SVG, as PNG (two pixels for each of the sheet's) and as CSV: the
  package's title, its standing as the card gives it, that its numbers are invented where they are, the runs' ids
  and names, then one line a saved sample with the track's id, the quantity's and the part's own names and the unit.
  The page's content policy rules what the page loads, and a download made of the page's own bytes loads nothing, so
  it does not forbid one. A frame can: a page shown inside another page's sandboxed frame is refused a download
  unless that frame allows it, and is told nothing. The page cannot read its frame's rules. So a page that is its
  own window saves and says what it saved; a page shown inside another tries, says that the file may not have
  come, and puts the file's own text beside the words to be copied, or the picture to be saved by hand.

### Steps to a change of state

The timeline's steps (its arrow keys, the card's two controls) go along the saved samples of a stream, as before, or,
where the visitor chooses so on the card ("The steps stop at"), from change to change of a state: a quantity of one
number that is a category, or is held from sample to sample. One state of one part can be chosen, or every state of
a part.

- **A change is at the time of the saved sample that is not the sample before it,** compared as 64-bit numbers with
  no slack, as the playhead compares an event's time.
- **A step rests just before a change, then at it.** Whether a change has a "before" to rest at is asked of the
  reader, which gives the state on both sides. A state kept at its samples only has no other state just before, and
  a step rests at it alone.
- **With two runs shown, the changes are those of both,** each run's own time put on the playhead's so that the run
  is read at its own recorded time exactly there (`src/spatial/lineup.js`).
- **A life's birth and death are not stops** unless a saved sample changes there.

### The command line

```sh
node tools/chart_replay.mjs out/packages/driven-shaft --list
node tools/chart_replay.mjs out/packages/driven-shaft --charts 'line(shaft-speed);(shaft-phase~turns)' --out out/charts/shaft.svg --csv out/charts/shaft.csv
```

It reads a play package through the reader, takes one run or two (`--runs`; the first two unless said), a lineup
(`--lineup`), a width and a plot's height (`--size`, 960x120 unless said) and a theme, and writes the sheet. It
refuses what the reader refuses, and what a kind refuses: it ends with 2 and the reasons where what is asked for
cannot be drawn, and with 1 where the package cannot be read. A sheet carries no cursor: where the playhead stands
is the page's. `PRODUCER_GUIDE.md` has an example that a test runs as printed.

### What it costs: measured, 7 December 2026

With `tools/measure_charts.mjs`, which holds no bound and is no check, and for the kernel alone with a count of
processor time. The machine was busy throughout with other work, on processors shared with other runs: a load
average of 17 to 26 over 32 processors for the run given here, the fifth of the day and the one made at the
finished code, and of 27 to 56 for the four before it. A plain loop that finds the least and the greatest of
2,000,000 numbers took 17.5 ms on it at a load of about 30. So these are costs on a loaded machine, and no budget
is set from them.

**Drawing a series,** on 1,000 pixel columns, with no page (the middle of seven, by the clock):

| | 200,000 samples | 2,000,000 samples |
| --- | --- | --- |
| The kernel: each column's first, least, greatest and last, as a path | 8 ms | 56 ms |
| A whole chart, to the text of its SVG | 12 ms | 60 ms |
| What is drawn, and the file | 4,000 points, 50 kB | 4,000 points, 50 kB |
| A stretch of a hundredth of the run | 1 ms | 1 ms |
| Its range, once | 3 ms | 35 ms |
| Its rate, once | 7 ms | 49 ms |
| A strip of a state that changes every third sample | 10 ms | 38 ms |
| Held while charted | 3.2 MB | 32 MB |

Counted in processor time at a load of about 30, the kernel took 7 ms and 62 ms.

- **The cost is one pass over the samples of the stretch shown,** about 30 billionths of a second a sample here.
  What is drawn does not grow with the series: four points a column at most.
- **A series is held whole while it is charted:** 8 bytes a sample for its values, 8 for its times (once for every
  track of one stream), and a byte where samples can be missing.
- **Nothing is kept between two drawings.** A change of the stretch of time passes over the samples again.

**The package the page was measured on:** the charts' own (`tools/make_chart_fixture.py --samples 2000001`), two
runs of 2,000,001 fast samples each, 132 MB in 38 resources; written in 7 s and packed in 16 s.

**Through the reader, with no page:** one series of 2,000,001 samples read whole from disk, every resource held to
its digest, in 0.53 s. A sheet of six charts of both runs, as the command line writes it, in 2.9 s; its SVG is 412 kB.

**On the page,** in a window of 1440 by 900 on the graphics card (an L4 through Vulkan), opened by an address with
six charts of both runs (three lines, one of them a rate and one turns a second; two strips; one quantity against
another):

| | Median (least to most) |
| --- | --- |
| The workbench drawn with all six, from the navigation's start | 6.5 s (6.4 to 8.2), 5 openings |
| The page at rest, from the navigation's start | 6.6 s |
| Held by the charts' series | 208 MB; each run's store keeps to its 64 MiB besides |
| The charts drawn again for another stretch of time | 0.55 s (0.36 to 0.59) |
| The workbench's own work at each move of the playhead | 0.10 ms, the mean of 96 moves, on a clock that steps by 0.1 ms |
| Between frames while playing, the workbench open | 33 ms (95 in 100 under 83 ms) |
| Between frames while playing, the workbench closed | 33 ms (95 in 100 under 50 ms) |

The run before it, at a load of 27 to 35, gave 6.5 s and 33 ms open and closed alike; the two before that, at a
load of 38 to 46, gave 8.0 and 8.5 s to the workbench drawn, and 50 ms between frames open and closed alike.

- **The cursor's own work is about as small as the page's clock can tell.** It is an element of the page laid over
  each chart, so moving it draws no chart again. The page's clock steps by a tenth of a millisecond; most moves read
  as one step, and the mean is the figure given.
- **In four runs the open workbench added nothing to the middle time between frames** that the measurement could
  tell: 50 ms open and closed, twice, and 33 ms open and closed, twice. The medians fall on steps of 16.7 ms, so a
  cost under a step would not show. In the last run the slowest twentieth of the frames were slower with the
  workbench open (83 ms against 50 ms), and in the run before they were alike (67 ms): one play each, which shows
  nothing either way.
- **An indication, not a finding, that a cursor inside the picture costs frames.** The first run of the day had the
  cursor as a line inside each chart's picture: 67 ms between frames with the workbench open against 50 ms closed.
  That is one play on each side, at a load of 40 to 56. It was reason enough to move the cursor out of the
  pictures; it does not show how much that gained.
- **The frames are not the idle machine's.** The view played at 16.7 ms a frame on an idle machine on 3 December
  (section 6), on a smaller package. Here the time between frames fell from 50 ms to 33 ms as the load fell from
  about 40 to about 30, and stayed at 33 ms at a load of about 20. That points to the load, and to this package
  too, and proves neither. The workbench has not been measured on a quiet machine.
- **Opening is the reading.** 132 MB are fetched, each resource held to its digest, and copied out. A series is
  read when a chart asks for it, and not before.
- **The card's one chart reads too, up to a length.** A package opened with no chart in its address still shows
  the card's chart, which reads its one track whole in each run shown as the card is built, as it always did. A
  track of more than 200,000 samples a run it used to refuse. Now it offers it ("Chart it: 2,000,001 saved samples
  to read") and reads it when asked: the card is built whenever the view changes, and a reading of 32 MB a run is
  not what building a card should cost. Once read, it stays charted. This was looked at by hand in the browser, on
  the charts' package at 200,001 samples; no row of the browser check holds it.
- **Open:** a second pass over two million samples at every change of the stretch of time is 0.6 s for six charts
  of two runs.
  Keeping each series' least and greatest by powers of two of samples would make it a matter of the columns alone.
  It is not built.
