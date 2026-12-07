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
  rule as well as by the specification's. Since decision 15 (7 December 2026) the view may draw a run's body with a
  body model, at its user's choice (section 8). The rule's first half still holds there: a model is a kind of body,
  and the code of the view and of the library names no species.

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

7 December 2026: decision 15 settles the rule the second row waited for. A model of the viewer's may be drawn for an
entity of a run at the user's choice, as an illustration, and a package names its own at the contract's next
revision (`BODY_MODELS.md`). The first model is a whole cell (section 8). The motor at a thread's foot is not drawn
yet; section 8 says what it needs.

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

### 7 December 2026: with a body model drawn (section 8), on a busy machine

With the same tool, which can now measure a fixture with a body model drawn
(`--fixture moving-rod [--runs 1] --body rod-bacterium.ecoli [--finest]`; the fixture and two of its tracks had
other names when these were taken, and the same numbers). Six runs in one session, one after
another, each on the graphics card (an L4 through Vulkan; the wrapper's log says so for each), in a window of
1440 by 900 with one browser on one core, with the samples of 3 December.

**These numbers are not held against the budgets.** Other work kept the machine busy throughout: a load average
of 38 to 47 over 32 processors. The committed rotor, measured first, took 2.62 s to its first picture and 32.6 ms
between frames, against 1.36 s and 16.7 ms on a quiet machine. What can be read is each column beside the others
of the same session. The comparison with the budgets waits for a quiet machine.

| | The committed rotor, two arms | The fixture, its own shapes, two runs | One model | Two models | One model, held at its finest level | Two, held at their finest |
| --- | --- | --- | --- | --- | --- | --- |
| First picture, from the navigation's start: median (least to most) | 2.62 s (2.51 to 3.37) | 3.38 s (3.26 to 5.55) | 3.15 s (2.57 to 4.65) | 3.38 s (3.35 to 4.20) | 3.03 s (2.97 to 5.15) | 3.14 s (2.95 to 4.45) |
| From the page holding the view to that picture, median | 0.65 s | 0.88 s | 0.76 s | 0.92 s | 0.75 s | 0.82 s |
| What a model shows in the first picture | | | the silhouette | the silhouette, twice | the silhouette | the silhouette, twice |
| The first frame with the whole cell, from the navigation's start: median (least to most) | | | 4.01 s (3.30 to 5.62) | 4.77 s (4.49 to 5.53) | 3.99 s (3.85 to 6.28) | 4.42 s (4.13 to 5.86) |
| A seek that needs no fetch: its state placed, median | 2.4 ms | 12.0 ms | 7.7 ms | 12.5 ms | 8.2 ms | 14.2 ms |
| The same seek, to the end of the frame that draws it: median (95 in 100 under) | 31 ms (41 ms) | 41 ms (74 ms) | 41 ms (69 ms) | 45 ms (65 ms) | 44 ms (91 ms) | 54 ms (98 ms) |
| Between frames while playing: median (95 in 100 under) | 32.6 ms (49.7 ms) | 58.7 ms (94.9 ms) | 43.8 ms (63.5 ms) | 60.0 ms (96.7 ms) | 50.3 ms (76.5 ms) | 61.7 ms (93.9 ms) |
| The page's own work in a frame, and its draw alone, median | 9.4 ms and 2.9 ms | 22.0 ms and 6.6 ms | 16.6 ms and 5.7 ms | 30.7 ms and 8.3 ms | 18.3 ms and 5.9 ms | 28.1 ms and 8.0 ms |
| Steps of the look given up by the end of the plays | none | 3 | 3 | 3 | 3 | 3 |
| Drawn in a frame, at rest | | | 33 calls, 1.17 million triangles | 63 calls, 2.35 million | 33 calls, 1.18 million | 63 calls, 2.36 million |
| More of the page's heap after 200 seeks | 0.78 MB | 0.77 MB | 0.80 MB | 0.77 MB | 0.75 MB | 0.67 MB |
| Geometries and textures held, the same after every round of seeks | 7 and 9 | 11 and 9 | 23 and 9 | 45 and 9 | 28 and 9 | 55 and 9 |

Every play reached its run's end (5 of 5 in each column), and no column had a script error.

What the numbers say, and what they do not:

- **A model does not hold the first picture back.** From the page holding the view to its first picture took
  0.76 s with one model and 0.92 s with two, beside 0.88 s for the fixture's own shapes. A level of detail is
  built after the frame that first wants it (section 8), so the first picture shows the silhouette. The whole cell
  stands 0.9 s later with one model and 1.4 s later with two. Built in the first frame, as it was earlier the same
  day on the same busy machine, the view's first picture took 1.54 s with one model and 2.00 s with two.
- **Between frames, a model is within what the load does to the fixture's own shapes:** 60.0 ms with two models
  beside 58.7 ms with two runs' shapes. One model, in one arm, has no column to stand beside.
- **The page's own work in a frame is larger with two models** (30.7 ms beside 22.0 ms). Section 8 gives what
  placing a model costs without a browser (about 0.3 ms a frame for a body with 96 turning parts); the rest was
  not taken apart here, and under this load it cannot be.
- **The look gave up steps in every play of the fixture,** with a model and without, so the frames between were
  drawn without contact shade, and at the end of the plays at its third step. The rotor's plays kept the rich
  look this time; in the earlier session of the same day they did not.
- **Nothing but the heap grew over the seeks,** and the heap by what it grows without a model.
- **A picture with one whole cell is 1.17 million triangles,** about 870,000 of them the cell's 6,800 ribosomes,
  each drawn as its two measured subunits. That is drawn on a graphics card, as decision 15 assumes; nothing was
  measured in software.
- **Held at its finest level in the opening view, a model costs about what it does at the level that view
  shows:** the threads as tubes add 5,520 triangles a model.

## 7. What was chosen

The owner left these four choices to the visualizer lane on 30 November 2026 (`DECISIONS.md`, decision 7). The lane
took the recommendation above for each. Any of them can be changed before the code for it is written.

1. **Where the view opens:** in the Experiments tab's place, as a view of its own. The first choice was an entry
   view in that tab; the code showed that an entry view needs an entry of the scene, which a package opened from a
   folder has not. For a visitor it is the same place.
2. **How two arms are drawn:** side by side in one picture.
3. **The motor in release 1:** plain shapes. The drawn machine comes after it, as an optional representation.
   (Decision 15 of 7 December 2026 makes a body model that optional representation: section 8.)
4. **The packager's language:** Python, standard library only.

## 8. Body models

7 December 2026, after decision 15 (`DECISIONS.md`): a replay's body may be drawn with one of the viewer's species
models. A package declares plain shapes, and every package still opens drawn with them. Under "Drawn as" on the
card, the view's user may choose a model that fits the runs shown. What a package would declare to name its own
model is a proposal (`BODY_MODELS.md`); the contract is unchanged.

**Where each thing lives.**

| What | Where |
| --- | --- |
| The parent class, the ports, the displays of a quantity | `src/bodies/body_model.js` |
| The convention that binds a run to a model's ports | `src/bodies/binding.js`, and nowhere else |
| The table of the models there are | `src/bodies/registry.js` |
| The first model | `src/bodies/rod_bacterium.js` |
| The view's side: the choice, one arm's model, the words | `src/lenses/spatial_body.js` |
| What the Scope view and a model both draw a cell with | `src/lenses/cell_dress.js`, `src/lenses/parts/shells.js`, `src/lenses/cell_scenery.js`, `src/lenses/cell_structures.js` |

**The parent class** (`BodyModel`). One parent and one level of inheritance. A new model is a class and one entry
of the table, and no branch anywhere else. A class says:

- its `id` and its `label` (a kind of body, in a few words; never a species);
- its `ports`, below;
- its `levels` of detail, below;
- `preset(species)`: its sizes for a species, read from that species' entry in the scene, or nothing where the
  entry does not hold what the model draws;
- `misfit(binding, sizes)`: why a run does not fit it, in words, or nothing.

Which species a model can draw comes from the scene. Every species whose entry the preset accepts is a choice,
named `<model>.<species>`. Today the one model is `rod-bacterium`, and the one species it accepts is E. coli.

**The ports:** what of a run can drive a model.

- **The pose:** the body's place and turn.
- **Turning parts:** a number of them, each with a phase and, where the run records one, a categorical state.
- **Places:** named places where a recorded quantity can be shown, each of the body or of the turning parts, each
  with the display it is shown by. The displays are one table (`PLACE_DISPLAYS`). `tint` is built: the place takes
  the colour of the value at the time shown, on the scale the view already makes. `beads` (a flow at a machine)
  and `level` (a level in a compartment) are entries that are declared and not built.

**The binding** says which entity and which track of a run feed which port. In this round it is made by a
convention, read from the run's own declarations:

- the body is the one entity whose frame a recorded rigid pose moves in the world;
- the capsule the run declares for that entity says how the body lies in its frame, and how long and wide it is;
- its turning parts are the entities whose frames hang from the body's frame by a phase attachment, each on the
  mount and about the axis the package gives;
- a turning part's mount is schematic where the run declares that part's frame an illustration (the frame's
  `origin.kind` is `illustrative`), and a stated place where the frame has any other origin (`simulated`,
  `reconstructed`, `prescribed`, `empirical` or `observed`);
- a part's state is the first quantity with categories that the run records for it;
- a quantity of one number recorded for the body can be shown at a place of the body, and one recorded for the
  turning parts at a place of theirs.

A run that does not fit is refused in words that say why. On the card the model is then listed, not offered,
with the reason: more than one entity moved by a recorded pose; lengths in a unit the viewer has no size for; no
capsule for the body; no turning part; a body more than twice away from the size the species' file draws; a
stated mount that stands off the body's surface by more than a tenth of its radius. The last two bounds are the
viewer's own, with no source, and say so. A run in which no entity is moved by a recorded pose has no body at all: its card
offers no model and lists none, and is as it was before there were models. Where the page's address asks for a
model all the same, the card says why the run's own shapes are drawn.

**A mount the run declares an illustration.** A run may record that a part turns, and by how much, and not where
the part stands on its body: it then hangs the part's frame on a schematic mount, off the body, and declares that
frame an illustration. The rule is decided by what the package says, for each part by itself:

- **The frame is declared an illustration.** The run has not recorded where the part stands. The model places
  that part's foot itself, at the point of the body's surface nearest the declared mount (for the rod, one
  function, `byRod` in `src/bodies/rod_bacterium.js`, answers both this and whether a stated mount is on the
  rod). The thread stands there as every thread does: along the axis its part turns about, on the side that faces
  away from the rod, turned by the recorded phase about the axis through that foot and no more. The foot is moved
  by a vector fixed in the body's frame and turned with the body at each frame; the part's own turn stays the
  reader's. The foot's drum, the form the thread sweeps and what a press finds the thread by stand at the same
  foot.
- **The frame has any other origin.** The mount is a place the run states. It is never moved: its foot stands on
  it exactly, the bound above holds, and a run whose stated mount stands off the rod is refused as before.
- **A schematic mount on the rod's own long axis** has no one nearest point of the surface. The run is refused in
  words; no foot is placed by a guess.

The legend then says "The run's mounts are schematic: the model puts each such thread's foot on the rod's surface,
at the point nearest its mount." A part's panel says, under "Where its foot stands", that the run declares the
part's mount an illustration, where the model put the foot and how far that is from the declared mount. Following
and measuring stay the run's: a part kept in the middle is centred on the mount the run declares, where nothing
is now drawn, and nothing is measured to a part whose place the run declares an illustration, as before there
were models. The fixture `schematic-mounts` is such a run: five mounts on a ring of the rod's own radius just
beyond its rear end, each turning about the rod's long axis, each 225 nm off the rod's surface.

**The levels of detail** are chosen by the body's size on the screen. A layer is built the first time it is
wanted, after the frame that first wants it and not in it, so that no picture waits for it: as a package opens
with a model, the silhouette is drawn first and the whole cell follows. For the first model:

| Level | From | What is drawn |
| --- | --- | --- |
| `far` | the start | A silhouette: the envelope's outside as one form in the membrane's tone, each thread a line one pixel wide |
| `whole` | the rod 36 pixels long | The whole cell as the Scope view draws it to scale, uncut; each thread still a line |
| `near` | the rod 125 pixels long, where a thread is about a pixel and a half wide | The whole cell, each thread a tube to scale |

A level holds its place until the size is clearly another's, by a tenth either way, so that a body at the edge of
one does not flicker between two. A level for a machine at a turning part's foot is the parent's to give
(`from: { machine }`); no model has one yet.

**The first model: a rod-shaped bacterium with flagella.** It is the Scope view's cell drawn whole, by the Scope
view's own builders, with no size of its own.

- **From the run:** the rod's length and width (its declared capsule, taken as the cell membrane, as the Scope
  view takes a species' own shape), and for each thread the mount and the axis of a turning part (the axis alone
  where the mount is schematic).
- **From the species' file,** each with its source: the wall and the outer membrane at their measured places, the
  chromosome's length, the count and the measured shape of its ribosomes, its hairs, and each thread's length and
  width (the middle of the ranges the file gives).
- **The Scope view's own choices,** read from where that view keeps them: how a thread waves, the drum at its
  foot, where the hairs and the ribosomes lie, how the chromosome winds.

**What is illustration, and how it is marked.** Everything of a model that the run did not record
(`schema/QUANTITY_LAYERS.md`, rule 11):

- **On the picture:** "Illustration: not a run · the body is the viewer's model of …, moved as the run recorded",
  for as long as a model is drawn. While one is, those words and the words that the numbers are invented keep one
  place on the screen, since the camera may come near. On a phone's window, which is narrower than the words are
  long, they wrap inside it and are held that much lower, clear of the page's controls.
- **In the legend:** its own key, whose model it is, what of it is the run's, where its sizes come from, and that
  the run's own shapes are a press away. The note that stays at the legend's foot keeps to the marks (that the
  numbers are invented, that the model is an illustration and whose, that the run's mounts are schematic where
  they are, that the run's shapes are a press away), with a colour chosen as without; the
  rest of the words stand above it and scroll with the keys (`note.more`, an optional field of the page's legend
  that other views do not give). So the model's own key is read whole without scrolling inside the legend, in
  both themes and on a phone's window.
- **In a part's panel:** what the part is drawn as, each size with its source and a link, and the choices below.
- **A package whose numbers are invented still says so** in all three places.

**The choices of the picture that no source settles,** each said in a part's panel:

1. A thread stands straight out along the axis its part turns about, on the side of its mount that faces away
   from the rod, as one rigid helix. It does not bend at a hook, trail behind the cell or join a bundle.
2. A thread whose part is recorded as turning the other way is the same helix turned the other way. Its form does
   not change.
3. The hand of a thread's helix, with how it waves, is the Scope view's. No source of the species' file states one.
4. Until a thread to scale would be about a pixel and a half wide, it is a line one pixel wide, which is wider
   than it is.
5. The run's capsule is taken as the cell membrane, not as the cell's outside.
6. Where the run's mount is schematic, the thread's foot is put at the point of the rod's surface nearest the
   declared mount. Mounts drawn close together then give threads that turn through one another's room (the five
   of the fixture `schematic-mounts` overlap by 25 nm), since each thread is a rigid helix of its own and no
   bundle is drawn. Each foot's drum stands along its thread's axis, not along the way out of the surface there.

**In the view.**

- **The choice and the address.** "Drawn as" on the card; `body=<model>.<species>` in the page's address, written
  with the package's own name when the choice is made, so that a link opens the same picture. Absent, the run's
  own shapes. A model the address names that is not there, or does not fit, says so on the card.
- **To scale, and in the middle.** A model is small on a path many times its length. Choosing one keeps its body
  in the middle, unless the visitor already keeps a part there. While a part the model draws is kept in the
  middle, the picture is fitted to the model and not to the whole path. Let go of, the picture is fitted to the
  whole path again.
- **A part turned by its recorded phase.** Each thread stands in its turning part's own frame, as the reader
  composes it from the pose, the mount and the phase. Nothing is turned in the view, and no clock of the model's
  turns anything.
- **Too fast to follow.** The rule is the view's own (`spatial_swept.js`, and `sharpness` in
  `src/layers/machine_motion.js`). The model says what its thread sweeps; the view draws that as a swept body,
  and fades the thread into it by the lens's sharpness for that part's frame.
- **A recorded state.** With nothing chosen under "Colour by", each thread takes the tone of its part's recorded
  state, and the legend's key gives each tone its word.
- **Colour by value.** A quantity of the body tints the envelope: its outside as one surface in the
  illustration's finish, with the look of no value where it has none. A quantity of the turning parts tints the
  threads. What records none is faint glass, as for any shape.
- **Following, a press, measuring, the chart.** A press on the rod chooses the run's own body, and a press on a
  thread its turning part, at every level of detail. Where a thread is a line one pixel wide the press is taken
  by the room the thread turns in, a form that draws nothing. Places are read from the reader, never from the
  picture, so measuring and following are unchanged, for a part whose foot the model placed too.

**What a frame costs.** For a body with n turning parts, placing it reads n + 1 frames from the reader and n
states (or the values of the quantity that colours a place), composes n + 1 matrices, turns one vector with the
body for each foot the model placed itself, and places a swept body for each part that turns fast. Nothing is
made at a frame, and the cost does not grow with what the layers hold. Without a browser
(`tests/body_models.test.mjs`): a body with 96 turning parts, 48 of them on schematic mounts, is placed in about
0.2 to 0.3 ms a frame, of which the model's own matrices take about 0.01 ms.

**Not built: the motor at a thread's foot.** The Machines side's flagellar motor can be turned by any angle
(`buildMachine`, `src/lenses/machine_parts.js`), and at a thread's foot it would be turned by the same recorded
phase. It did not come cleanly from what is there. It needs:

1. **The turn swept in a drawn frame, for each turning frame.** The lens keeps only how sharply one mark is
   drawn. A ring of like copies (34 blocks round a ring) has its own limit, a share of the copies' spacing, so it
   needs the turns themselves.
2. **A motion that is given its angle.** `MachineMotion` turns by a rate and its own clock. Here the angle and
   the step in a frame would be given from the run.
3. **One thread, not two.** The machine draws its own hook, which keeps its bend, and the start of its own
   filament, which leaves off the motor's axis. The model's thread stands on the turning axis. One of the two
   has to give, which is the first choice above made again at another zoom.
4. **One envelope, not two.** The machine draws its own patch of the membranes and the wall, opened by a wedge.
   The model has those shells already.
5. **The machine's materials.** What each role of a part wears is kept inside the Scope view's machine view
   (`src/lenses/machine_view.js`), and would move to where both can use it, as the cell's did.

