# Spatial replay v2: the reader, the view and the packager

How v2 could be built in the viewer beside the first replay path, which stays as it is (`DECISIONS.md`, decision 1).
This is a design put as options, each with a recommendation. The owner left its four choices to the visualizer
lane, and section 7 says what was chosen. It was written before the build: section 1 describes the code as it stood then, `MILESTONE_0.md` ("Where it stands") says what Milestone 0 built, which follows the choices of section 7, and sections 8 to 17 below say what has been built since.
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
  carries it. In the replay, since 13 December 2026, its sense is said as "An illustration, not recorded by the run"
  (and of a body drawn by the viewer's model, that its form is the model's and its places and motion the run's:
  section 9), so that no reader takes the replay itself to be no run.
- Rule 13: a machine's motion is illustration from papers until Cells models the machine; then its run's numbers
  replace the papers'. A recorded phase is such a run.
- A lens's code names no species and no model (`tests/species_levels.test.mjs`). The v2 view is generic by this
  rule as well as by the specification's. Since decision 15 (7 December 2026) the view may draw a run's body with a body model, at its user's choice or as the package's entries name it (sections 9 and 17.5). The rule's first half still holds there: a model is a kind of body,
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
revision (`BODY_MODELS.md`). The first model is a whole cell (section 9). The motor at a thread's foot is drawn since section 17.6, for a body drawn whole and near whose entry names its organism; section 9 says how each of its needs was met.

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

### 7 December 2026: with a body model drawn (section 9), on a busy machine

With the same tool, which can now measure a fixture with a body model drawn
(`--fixture moving-rod [--runs 1] --body rod-bacterium.ecoli [--finest]`; the fixture and two of its tracks had
other names when these were taken, and it has since gained a fourth quantity of the rod on a stream of its own,
section 10; what was measured had the same numbers). Six runs in one session, one after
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
  built after the frame that first wants it (section 9), so the first picture shows the silhouette. The whole cell
  stands 0.9 s later with one model and 1.4 s later with two. Built in the first frame, as it was earlier the same
  day on the same busy machine, the view's first picture took 1.54 s with one model and 2.00 s with two.
- **Between frames, a model is within what the load does to the fixture's own shapes:** 60.0 ms with two models
  beside 58.7 ms with two runs' shapes. One model, in one arm, has no column to stand beside.
- **The page's own work in a frame is larger with two models** (30.7 ms beside 22.0 ms). Section 9 gives what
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
   (Decision 15 of 7 December 2026 makes a body model that optional representation: section 9.)
4. **The packager's language:** Python, standard library only.

## 8. The charts

Built on 7 December 2026, after the owner asked for charts on demand: any recorded quantities of a package, several
at once, charted when asked, in the viewer and outside it. Section 3's "The chart" was the plan before any of it;
this section says what stands. It changes nothing in the contract: a chart reads what revision 1.6 already holds.

Brought level on 8 December 2026 with the lead's answer 22, as `PRESENTATION.md` now holds it: a pair of exactly
two series; nothing worked out of a track kept at its samples only; a scale that is never a hint's, with the one
reader told who asks; a series never spread over a population; and a quantity's members in the workbench's own
lists and in the steps. And, by the same honesty as the second of those, a track kept at its samples only is drawn
as its samples and never joined. Each is said in its place below.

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
| `line` | Numbers over time on one axis. A held value as steps, a value its policy joins as its saved samples joined, and a value kept at its saved samples only as a mark at each sample with nothing between. Several quantities of one unit share the axis: told apart by tone in one run, by dash in two, where tone is the run's | A category; quantities of different units; more than five on one axis in one run, or three in two; in two runs, two or more kept at their samples only, whose marks carry no dash |
| `strip` | A category over time: a strip of its states, each in a tone with the package's own word for it. Several are strips one above another | A number |
| `rows` | Several quantities as rows under one another, each on its own scale: a number as a small line, a category as a strip | Nothing |
| `pair` | One quantity against another: the first across, the second up, at the times both were saved | Other than exactly two series; a series that is every part of a track of several; a category |

- **A scale** is the range of the saved samples of everything on the axis, over the whole of the runs shown, or two
  numbers the visitor sets. The chart's head gives the range, and says where the scale was set by hand.
- **Two quantities share an axis only where their units are one.** Of different units they stand in charts of their
  own under the one time axis, or as rows. A chart never has two scales.
- **A pair takes exactly two series,** the first across and the second up (`PRESENTATION.md`, answer 22, item 3).
  The series asked for are counted, not the rows they give: a series that names no part is every part of its
  track, several rows, and one series still. A pair of one series, of three, or of two where one is every part of a
  track of several, stands refused in words where it would be drawn, and its table is then no table of pairs. On
  the workbench, whose controls list each part as a series of its own, a pair is judged of the chart as listed and
  written so when it is chosen.
- **A chart with no kind,** or with a word the table does not have, is drawn as the default for what it charts: a
  strip for categories, a line for numbers that can share an axis, rows otherwise. The chart says which word it did
  not know.
- **Nothing is drawn across a gap.** A missing sample and a boundary between two segments break a line. A held value
  holds up to the next sample of its segment, also where that sample is missing, and no further. A sample with a
  gap on both its sides is a dot.
- **A track kept at its saved samples only is drawn as its samples.** The package says that its values stand at the
  saved times and nowhere between (`sample_only`), so a line between two of them would be made up. Each saved
  sample is a mark at its time, joined to none, in the stretch of time shown or beyond it. It is one rule of the
  chart core (`trace`, `src/spatial/series.js`), so the card's chart, every chart of the workbench and the command
  line's file draw it alike, as a line, as a row among rows, and in both themes.
  - **The chart says so under itself,** naming the quantity, and the run where two are shown and only one keeps it
    so.
  - **A mark is small, and the first run's is the larger,** under the second's, so that where two runs' samples
    are at one place both are seen. Marks are drawn smaller where the samples stand close, a pixel left between
    two, and never finer than the run's own line. Where the room is less than that they touch, and the chart says
    that they run together to the eye and that a shorter stretch of time shows each.
  - **A track is kept so where any of its entries says so,** as for what is worked out. A track with one segment
    that joins its samples and another that does not is drawn as marks throughout, which draws less than the first
    segment declares and nothing it does not; the chart says that the track is kept so in part. *The lane's choice, as the same choice is for `worked`; approved by the
    lead on 10 December 2026* (`FOR_THE_LEAD.md`, "Revision 2.0 read, and every open choice answered", O22).
  - **Of one quantity against another,** where either is kept so, no pair is joined to the next: each is a mark of
    its own, and the chart says so.
  - **A mark carries no dash.** With two runs, where the tone is the run's, one quantity drawn as marks among
    lines is told by that; two are not, and a line refuses them, so that they are drawn as rows. A key of marks
    stands for such a quantity where the chart has a key.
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

A track kept at its saved samples only is not joined there either. Each column that holds samples draws one upright
mark from the least to the greatest saved value in it, or a dot where they are one value, and no column is joined
to the next. The chart says that this is what a column shows. At that many samples the marks of neighbouring columns
touch, and the picture reads as a band: the words under it are what tells it from a line.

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

Neither is worked out of a category, nor of a track kept at its saved samples only (`PRESENTATION.md`, answer 22,
item 1). A track is kept so where any of its entries says `sample_only`: it has no value between two samples, so a
difference over the time between them is of nothing.

- **The lists do not offer it,** on the workbench or from the command line, where every run shown keeps the track
  so.
- **Asked for, it is refused in words where the chart would stand,** where every run shown keeps the track so.
- **Runs differ.** Where one of two runs keeps the track so and the other joins its samples, whichever stands
  first, the lists offer it, the chart is of the other run, and the first is left out of it and named under it with
  why.
- **The kernel that takes the differences** (`rateOf`, `src/spatial/series.js`) gives no sample of such a series,
  whoever calls it.
- **Its own samples are drawn as marks, never joined,** by the same reason ("The kinds", above).

### Two runs

Both runs shown are in every chart, in the two tones the card gives them. Each is drawn at its own time. Where the
runs are lined up at an event (section 13.3 of the specification), the second run's samples are moved onto the first
run's clock by the fixed offset, the sheet says so in the card's own words, and the time axis is named "the
playhead's, the runs lined up". A run that did not save a quantity is named under the chart.

### One form for what is charted, and its spelling

A chart asked for is one object, whoever asks: the page's address, the command line, the workbench's own state, or a
package's hint of which charts to show first (`PRESENTATION.md`, "A chart", which is the form's text and whose
names these are). As an address may ask for it, of the fixture `driven-shaft`:

```json
{"chart_id": "work-and-heat", "label": "Work done, and heat given off", "kind": "line",
 "series": [{"track_id": "shaft-work"}, {"track_id": "shaft-heat", "entity_id": "shaft-0"}], "scale": [0, 12288]}
```

| Field | What it means |
| --- | --- |
| `chart_id` | An id, once among the charts. Without one, in an address, `chart-` and the chart's place, from one |
| `label` | A heading for the chart, optional. Never a quantity's name: each series keeps its track's own, under it |
| `kind` | A word of the table of kinds, optional |
| `series` | What is charted together, in order. Each names a `track_id`; an `entity_id` for one entity of a track of several (without it, every entity of a track that lists its entities); a `member_id` for one member of a quantity with members; and `worked`, `rate` or `turns` |
| `scale` | The visitor's scale, `[least, greatest]`, optional. Never a hint's |

`PRESENTATION.md` holds the form as a hint may use it: `chart_id`, `label`, `kind` and `series`, and a series' four
fields. What this section put to it from the build is answered there (answer 22, in eight items) and written into
it: `worked` and its two words, the four kind words, a pair's two series and their order, what an absent
`entity_id` means, and that a scale's range, a stretch of time and a lineup are the address's and the visitor's
and never a hint's.

**One reader, told who asks.** `readCharts` (`src/charts/request.js`) reads the form for an address and for a hint,
and is told which of the two asks, since they differ:

- **A scale's range is the address's and the visitor's alone.** An address's `scale` is read. A hint's chart that
  gives one, whatever it holds, is a breach.
- **What is wrong in an address is left out and said, and the rest is read.** What is wrong in a hint's chart is a
  breach of its document's meaning, for which the document is dropped whole (`PRESENTATION.md`, "Wrong in the
  document, or wrong against a run"). The reader names each breach and then gives no chart of the hint.
- **A hint's breaches, seen in the document itself:** a `scale`; a chart with no `chart_id` of its own, or an id
  used twice; a `pair` of other than two series; a `worked` that is not one of the two words; no series; a field
  of another type. A word that is no kind of the table is none: the chart is drawn as the viewer's default.
- **An address is held to less,** so that a chart under a visitor's hands is not lost while it is being changed: a
  chart with no id has its place's, and a pair of another number of series is read, to stand refused where it
  would be drawn.
- **What is wrong only against a run** (a rate of a category or of a track kept at its samples only, a series
  spread over a population) is said where the chart would stand, for an address as for a hint.

**A package's hints are read** (section 18.1). Where a package's document of hints names charts, the view opens those the
reader opens (the first 8, of at most 8 series each: `pkg.hint()`'s `opened`), in their order, on the workbench, each
in the one form read with a hint asking (`readCharts`): its id, its label, its kind where the table has it (a word it
has not is the viewer's default, and the card says which word), and its series as named. It never gives one a scale, a
stretch of time or a lineup. The rest are listed on the card and not opened, with the reader's words why. What a run
shown cannot give of a series is left out for that run and said, on the card in the reader's words (`seriesLeft`) and
under the chart as for any chart; a series on a population's track that names no member gives no row. An address's
`charts` wins over the hint's, whole. On a phone's window the hint's charts wait on the bench, a press away, and the
card says so: the bench would lie over the picture and the card the hint has just set. Beside the charts a hint now
opens the four additions of 9 December 2026 (a field's ways, what moved, the trails, a part's card: section 18.19),
each in the viewer's one form, as an address gives it; none of them gives a chart a scale or a stretch of time.

**A quantity that lists members** (`quantity_members@1`) is charted one member at a time, the one its `member_id`
names, in a row named with the member's label. Such a quantity asked for with no member, a member it does not list,
and a member asked of a quantity that lists none are each answered with a sentence.

**A population's track** (`POPULATIONS.md`) names its population in place of its entities, and a population may
have twenty thousand members and more. A series on such a track names one member (`entity_id`); one that names
none is refused in words, and is never spread over the population. Since step 5's view (section 13) a member's series
is read and charted. What section 8 left for that, and where each stands:

- the guard (`populationOf`, `src/charts/sheet.js`) asks the reader's own word for such a track, the population it
  holds, and still knows one made by hand by its declaration;
- a member's series is the reader's own (`series.read` with the member's id, `src/spatial/series.js`), read at the member's row of each epoch's table by `run.memberRows` and `run.lifeOf`, with no value where it is not alive or where no table lists it, in the form any series has; `src/charts/members.js` keeps what a member's chart reads at most (`memberFits`);
- whether a member is one of the population is asked of the member's id and of the population's tables, not of a list
  of the track's;
- a chart of a member is offered, and read, where reading its whole track fits 32 MiB of the run's resources (the bound
  of one member's own range, `RANGE_LIMIT`); past it the chart says so in words and reads nothing. Nothing measures
  yet how long a member's chart takes to read at that bound;
- the workbench's list has one line for each of a population's quantities, of the member chosen (found by its number on
  the card or in the list of parts), and the command line's `--list` one, with the way a member's id is written. The steps' choices offer the states of the member of a population chosen on the page, as an entity's: each quantity of its population of one number that is a category or is held, at the member's row, where one member's series of it fits what a member's chart reads (`memberStates`, `src/lenses/spatial_workbench_steps.js`; section 13.1).

The address spells the same charts in its parameter `charts`:

```
charts  = "none" / part *( ";" part )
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

- **Its own marks are eight:** `;` `(` `)` `,` `@` `/` `~` `!`. None is a mark an id holds (`.` `_` `-`), nor the colon, which a member of a population's id holds (`<population>:<number>`, the contract's form since revision 2.0's populations; written here where an entity's id is), nor one of the address's own (`?` `&` `=` `#` `+` `%`).
- **`none`**, the whole value and nothing beside it, says that the charts are closed: no chart is open, and a package's
  hint opens none, as any value of `charts` keeps the hint's from being opened (section 18.26). It has no brackets, so it
  is never a chart; among other parts it is a part not read, said in the words any such part has. The page writes it
  where the bench is closed over a hint that asks for charts, and only there.
- **`t(from,to)`** is the stretch of time shown on every chart, on the playhead's clock, in seconds. It is the
  address's, not a chart's.
- **A label's words** are written with every character but letters, digits, `.` `_` `-` as `%` and its code.
- **A number** is written as JavaScript writes a 64-bit number, so it reads back as the same number.
- **What cannot be read is left out and said,** in words, on the bench or by the command; the rest is read.
- **Which runs are shown is not part of it.** They are the page's own choice, and the command line's `--runs`.
- **A package opened from a folder has no address,** so no link can carry its charts, and the bench says so.

### The workbench on the page

- **It opens from the card** ("Open the charts' workbench"), with the chart the card charts; by an address that has
  `charts`; or with the charts a package's hints name, where the address names none (section 18.1; on a phone's window
  they wait on the bench, a press away). A package opened with none of these shows the card's one chart as before. An
  address's `charts=none` keeps it closed over a hint's charts (section 18.26).
- **Where it stands.** On a wide window, at the picture's right, and the picture is fitted to the room it leaves;
  "Wide" lays it over the picture. On a phone it lies over the picture. It sets its own foot above the timeline's
  head, wherever the page has put the timeline, so it never covers it. With a part's panel open on a phone the room
  left is less than the bench's own head: the whole card then scrolls (until 26 December 2026 its rows ran on over
  the timeline).
- **One cursor, the playhead,** on every chart with the time axis: one line moved at each move of the playhead, and
  nothing drawn again for it. On a chart of one quantity against another a ring marks, for each run, the pair saved
  last at or before the playhead.
- **A press goes to that time.** A drag across a chart shows that stretch of time alone on every chart; "Zoom in",
  "Zoom out" and "Whole run" do the same by a control. While the run plays past the stretch shown, the stretch
  follows it, a whole stretch at a time.
- **The run's events** are a line through every chart, numbered over the axis and named under it. An event known
  only within an interval is drawn as the stretch it lies in.
- **Each chart** can be drawn as another kind, given another quantity or lose one, given a scale by hand, saved, and
  taken away. "Add a chart" offers every quantity, one member of each quantity that lists members, what the viewer
  works out, every part of a track of several, everything saved of one part, and one quantity against another.
- **A quantity's members.** A quantity that lists members is offered once for each of its parts, however many
  members it has, by "Add a chart" and by a chart's "Add a quantity…": named with the member a new series starts
  with, and with how many members there are. That member is the one the view has chosen of the quantity (the card's
  choice, its first until one is chosen), or, in a chart that has it already, the first the chart has not. A chart
  so added stands with its own controls open ("Change"), where each series of such a quantity has a list of all the
  quantity's members beside it, by label, and another chosen there is charted in its place. So the lists of what
  can be charted are as long as the quantities are many, and never as the members are; the one list as long as a
  quantity's members is a plain list of that quantity's own, which the keyboard searches by a label's first
  letters. A quantity of thousands of members would want a field to search by, which is not built.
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

One member of a held quantity that lists members is a state too. Such a quantity is offered to the steps once for
each of its parts, with the member the view has chosen of it: the card's choice where it charts or colours by that
quantity, its first until one is chosen. The steps follow that choice where it changes, and the choice's name says
which member it is. A quantity's members are never each a choice of the list. A choice of the member made for the
steps alone, where the card neither charts nor colours by the quantity, is not built.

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

It reads a play package through the reader, takes one run or two (`--runs`; unless said, the runs the page opens on,
or a comparison's arms by `--compare`: section 11), a lineup
(`--lineup`), a width and a plot's height (`--size`, 960x120 unless said) and a theme, and writes the sheet. It
refuses what the reader refuses, and what a kind refuses: it ends with 2 and the reasons where what is asked for
cannot be drawn, and with 1 where the package cannot be read. A sheet carries no cursor: where the playhead stands
is the page's. `PRODUCER_GUIDE.md` has an example that a test runs as printed.

`--list` names each quantity of one number with what to write for it, and each quantity that lists members once for
each of its parts, with its first member to write and the names of its members (the first six, and how many more).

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

## 9. Body models

7 December 2026, after decision 15 (`DECISIONS.md`): a replay's body may be drawn with one of the viewer's species
models. A package declares plain shapes, and opens drawn with them unless its entries name a model of a kind the viewer has and an organism whose species file it holds, and the model fits every body (section 17.5). Under "Drawn as" on the
card, the view's user may choose a model that fits the runs shown. What a package declares to name its own model, `body_models` (`BODY_MODELS.md`), is in the contract's text since revision 2.0's step 8, on the lane's branch (section 17.1).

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
  with the display it is shown by. The displays are one table (`PLACE_DISPLAYS`). Each is built: `tint`, the place
  takes the colour of the value at the time shown, on the scale the view already makes; `beads`, a flow at a
  machine, and `level`, a level in a compartment (section 17.5).

**The binding** says which entity and which track of a run feed which port. Where a run lists `body_models`, the
binding is its entries' (section 17.1). A run that lists none is bound by a convention read from its own
declarations, and the page says it guessed:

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
stated mount that stands off the body's surface by more than a tenth of its radius, per body: a body that does not
fit is drawn with its own shapes, and the card says which. The last two bounds are the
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

**The levels of detail** are chosen by each body's own size on the screen (section 17.5). A layer is built the first time it is
wanted, after the frame that first wants it and not in it, so that no picture waits for it: as a package opens
with a model, the silhouette is drawn first and the whole cell follows. The whole cell is built a form at a time (the
bodies of one length and width are one form), since 1 January 2027 in turns of 8 ms, each in a task of its own so that the
page answers between them, and shown once, when all are built; the run's check waits until then (18.29). While it is
built, a body keeps the level it asked for by the same give as one drawn at it, so that the level at rest does not hang
on how long the building took. For the first model:

| Level | From | What is drawn |
| --- | --- | --- |
| `far` | the start | A silhouette: the envelope's outside as one form, lit as the cell is, in the colour found so that it comes to the tone a whole cell comes to on the screen just above the size where the level changes (measured, 19.12; in the membrane's teal before), each thread a line one pixel wide |
| `whole` | the rod 36 pixels long | The whole cell as the Scope view draws it to scale, uncut, its finest pieces lighter, its envelope's shells each in one pass and its ribosomes and chromosome one draw for every body (19.12); each thread still a line |
| `near` | the rod 125 pixels long, where a thread is about a pixel and a half wide | The whole cell, each part in the detail its size on the screen asks for (19.12: as at `whole` while small, the full cell from about 800 pixels), each thread a tube to scale |
| `motor` | the machine's widest part 24 pixels across, at the body's nearest foot, for a body drawn whole whose entry names its organism (section 17.6) | The whole cell, each thread a tube to scale beginning where the machine ends, and at each foot the machine its species' file names, drawn from the machine's own file in place of the drum |

A level holds its place until the size is clearly another's, by a tenth either way, so that a body at the edge of
one does not flicker between two. A level for a machine at a turning part's foot is the parent's to give
(`from: { machine }`): the first model's fourth, `motor`, judged at the body's foot nearest the camera (section 17.6).

**The first model: a rod-shaped bacterium with flagella.** It is the Scope view's cell drawn whole, by the Scope
view's own builders, with no size of its own.

- **From the run:** the rod's length and width (its declared capsule, standing for the surface its entry names: the
  cell membrane, or the outer surface, with the cell membrane drawn inside by the file's envelope; the convention
  takes the cell membrane), and for each thread the mount and the axis of a turning part (the axis alone where the
  mount is schematic).
- **From the species' file,** each with its source: the wall and the outer membrane at their measured places, the
  chromosome's length, the count and the measured shape of its ribosomes, its hairs, and each thread's length and
  width (the middle of the ranges the file gives).
- **The Scope view's own choices,** read from where that view keeps them: how a thread waves, the drum at its
  foot, where the hairs and the ribosomes lie, how the chromosome winds.

**What is illustration, and how it is marked.** Everything of a model that the run did not record
(`schema/QUANTITY_LAYERS.md`, rule 11):

- **On the picture:** "The body's form is the viewer's model of …, an illustration; where it is and how it moves is
  the run's" ("The bodies' form …; where they are and how they move …" for many), for as long as a model is drawn.
  (Until 13 December 2026 "Illustration: not a run · the body is the viewer's model of …, moved as the run recorded",
  which read as if the replay itself were no run; rule 11's sense is kept: the form is the model's, an illustration
  not recorded by the run, and its places and motion the run's. The legend's key now reads "The viewer's model of …:
  an illustration of the form, not recorded by the run", the first of its notes as the picture's words, and a part's
  panel "Its form is the viewer's model of …, an illustration not recorded by the run; where it is and how it moves is
  the run's". A shape a package draws for context keys as "An illustration, not recorded by the run".) While one is, those words and the words that the numbers are invented keep one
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

**The choices of the picture that no source settles,** each said in a part's panel. Since section 19, where the species'
file gives a flagellum's forms (as E. coli's does), choices 1 to 3 hold only for the rigid helix, the way back
("Threads" on the card, `;threads=rigid`): the standard picture draws each thread in the form its motor's recorded turning
calls for, bent at its hook and in a bundle by rule, with the forms' hands and sizes the file's (section 19).

1. A thread stands straight out along the axis its part turns about, the way its entry says it leaves (`leaves`);
   the convention takes the side of its mount that faces away from the rod; as one rigid helix. It does not bend at
   a hook, trail behind the cell or join a bundle.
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
  with the package's own name when the choice is made, so that a link opens the same picture. Absent, the package
  opens as its entries name (drawn by its model where they name an organism this viewer holds a file for, section
  17.5; else with the run's own shapes), and `body=shapes` asks for the run's own shapes. A model the address names
  that is not there, or does not fit, says so on the card.
- **To scale, and in the middle.** A model is small on a path many times its length. Choosing one, or opening by the model a package names, keeps its body in the middle where each run has one body, unless the visitor already keeps a part there; where a run has many bodies none is kept, and the picture stays fitted to them all. While a part the model draws is kept in the
  middle, the picture is fitted to the model and not to the whole path. Let go of, the picture is fitted to the
  whole path again.
- **A part turned by its recorded phase.** Each thread stands in its turning part's own frame, as the reader
  composes it from the pose, the mount and the phase. Nothing is turned in the view, and no clock of the model's
  turns anything.
- **Too fast to follow.** The rule is the view's own (`spatial_swept.js`, and `sharpness` in
  `src/layers/machine_motion.js`). The model says what its thread sweeps; the view draws that as a swept body,
  and fades the thread into it by the lens's sharpness for that part's frame.
- **A recorded state.** With nothing chosen under "Colour by", each thread takes the tone of its part's recorded
  state, and the legend's key gives each tone its word. A tone, never a repaint: half the state's colour over the
  thread's own grey, and the key's tones are those drawn (19.12).
- **Colour by value.** A quantity of the body tints the envelope: its outside as one surface in the
  illustration's finish, with the look of no value where it has none; a see-through tint over the cell, which stays
  drawn under it (19.12; the skin hid the cell before). A quantity of the turning parts tints the
  threads. What records none is faint glass, as for any shape.
- **Following, a press, measuring, the chart.** A press on the rod chooses the run's own body, and a press on a
  thread its turning part, each by its instance, at every level of detail; a press on a hair, a foot's drum or a
  part of a foot's machine that stands says it is the picture's own, and a press on a part of the machine that turns
  chooses its turning part (section 17.6). Where a thread is a line one pixel wide the press is taken
  by the room the thread turns in, a form that draws nothing. Places are read from the reader, never from the
  picture, so measuring and following are unchanged, for a part whose foot the model placed too.

**What a frame costs.** For b bodies with n turning parts in all, placing them reads b + n frames through the
scene's own slots and one row of each state track, and composes b + n matrices. Nothing is made at a frame. The model draws one object per kind of part, whatever b is, besides a whole cell's objects for each of the few bodies drawn whole (`WHOLE_SLOTS`, four a form at most: section 17.5). Without a browser
(`tests/body_models.test.mjs`): a body with 96 turning parts, 48 of them on schematic mounts, is placed in about
0.2 to 0.3 ms a frame, of which the model's own matrices take about 0.01 ms.

**Built: the motor at a thread's foot** (section 17.6). Of the five needs: (1) the turn swept is not needed, since the
machine draws no blur of its own: its marks show as much of themselves as their thread does, and where the thread is
wholly its swept form they are not drawn; (2) its parts that turn are given the run's angle by standing in the thread's
own frame, and `MachineMotion` is not used; (3) one thread: the hook is drawn straight along the turning axis and the
machine file's start of the filament is not drawn, the thread beginning where the file's junction ends; (4) one
envelope: the file's own patch of the membranes and the wall is not drawn, and how far its rings stand from the model's
shells is said, never fitted; (5) the materials: what each role wears (`ROLES`) is exported from
`src/lenses/machine_view.js` and worn by both.

## 10. The path a body has taken

7 December 2026: the owner asked to see where a body has been, and what it met there. "Path" on the card draws
the path of a part through its run's saved places (`src/lenses/spatial_path.js`, `src/spatial/places.js`). It
changes nothing in the contract and needs nothing new from a package: a path is read from the positions and the
poses that revision 1.6 already holds.

**Whose path.** An entity has a path where the run records where it is in the world, by the rule the view
already has for a recorded place (the inspector's), kept to places given in the world:

- a `position` track that records the entity, given in the world's frame; or
- the origin of the entity's own frame, where a `rigid_pose` moves that frame in the world.

An illustration is no recorded place. A place given in a frame that itself moves, or that hangs from another by
a phase, has no path: its places in the world would be composed at each time, not saved. The card says why in
words where a path is asked for and cannot be drawn.

**What it is.** The path's points are the run's saved places, each exactly where it was saved, joined straight
from one saved sample to the next. Nothing is smoothed and nothing is drawn between two saved places but that
line. Every saved place is drawn: none is thinned away.

**What breaks it.** Two saved places that follow one another are joined only where the run itself has the body
between them:

- both are places: a masked sample is none, and there is no place of an entity outside its lifetime;
- both lie in one segment of the track's stream: a boundary is where the run says its state may jump;
- where the track reads a straight line between samples, they are no further apart than the gap the track
  allows (`max_gap_s`): beyond it the reader gives the body no place between them.

**So far, and whole.** The card's choice is none (every package opens so), so far, or whole.

- **So far** draws the path up to the last saved place at or before the playhead, on the playhead's own side
  of an event. The segment is chosen as the reader chooses it, so just before a boundary the path ends on the
  earlier segment's last row and at it on the first row of the next; on an ordinary saved sample both sides
  end on that sample. Between two samples it ends on the earlier one: where the body is drawn between them is
  the reader's interpolation, which the run did not save, and the path does not reach to it.
- **Whole** draws all of it, the part still to come fainter.

Each arm has its own path, of its own run. With two arms side by side each path is drawn within its own arm's room in the picture, so that no run's path runs through the other's; in one space (section 11), where the package says the runs share their coordinates, both paths are drawn in that one space.

**Colour along it.** Where "Colour by" names a quantity the run records for the path's entity, the path takes
its colour on the scale the view already made:

- each stretch between two saved places takes the colour of the quantity's value at the saved place the stretch
  ends at;
- that value is the quantity's at the place's own time, read by the reader's `sample`: the saved sample where
  the quantity is saved at that time, and the track's own declared interpolation where it is saved at other
  times, on the side of that time the place is on;
- a stretch that ends where no value stands is drawn in the look of no value;
- no colour is blended from one place to the next.

A quantity the run records for other parts colours no path: the path then wears its own ink.

**Scale: the whole path, and back to the body.** A path is many times its body's length. With a path drawn the
picture is fitted to hold every saved place of it, not only where the shapes were at the few times looked at as
the package opened. The card has two presses:

- **See the whole path:** nothing kept in the middle, the whole path in the picture. A body model is then drawn
  at its far level, by its size on the screen (section 9).
- **Back to the body:** the path's part kept in the middle at the body's scale. That is the model's own where a
  body model is drawn; with the run's own shapes it is the scale at which the picture reaches two and a half
  times as far as the shapes do at one time (a choice of the view's, with no source).

The picture eases from the one to the other over 0.7 s, and the scale bar gives the scale in effect at each
frame. The arms keep their places beside one another while their contents change scale, so the camera alone
cannot do this: each arm's contents are drawn larger or smaller about one fixed point of the screen, and the
end is the ordinary state, with nothing of the ease left. A still picture arrives at once, as a flight of the
camera does.

**The address.** `path=sofar` or `path=whole`, with `@<entity>` where more than one part has a path (the mark
the charts use for a part), written with the package's own name when the choice is made. It stands beside
`body=` and `charts=`, each under its own key.

**The words.** The legend has the path's own key, "The path of …: its saved places, joined". The note that
stays in the legend's view says that the path is the run's saved places joined straight from each to the next
and, where a quantity colours it, that its colour is that recorded quantity where the body then was; the words
that scroll say where it breaks, how much of it is drawn, the rule of its colour in full, that each run's path is drawn within its own room (in one space, that both are drawn there, as the package says their places share one world), and that it is two pixels wide whatever its distance. What could not be read is
said on the card: a path whose places did not come draws nothing, and one whose colour's values did not all
come keeps its own ink, never the look of no value. With a path drawn, as with a
body model, the note that stays keeps to the marks, so that the keys are read whole.

**The choices of the picture.**

1. A path is two pixels wide whatever its distance (its line is drawn four times, a pixel apart): it has no
   width in the run.
2. A stretch takes the colour of the place it ends at, not of the place it leaves: the stretch that arrives at
   the playhead then shows the value there.
3. The part of a whole path still to come is fainter: each of the line's four copies is drawn at 0.28 of its
   strength, which is about half where two of them lie over one another.
4. Brought to the body with the run's own shapes, the picture reaches two and a half times as far as the
   shapes do at one time.
5. Kept in the middle, a part is centred where the reader puts it at the playhead; between two saved samples
   the path's end is then behind it by less than one sample's step.

**What it costs.** A frame costs one search for the playhead's row among the segments and the rows, two draw
ranges set, and one move of the path's group. The line's buffers are written when the places are read and when
the colour changes, never at a frame, and nothing is made at a frame.

Measured on 7 December 2026 for 20,000 and for 2,000,000 saved places, on places made for the purpose (a walk
of steps of 200 nm that turns a little at each), with other work keeping the machine busy (a load average of
20 to 35 over 32 processors): the view's own work without a browser on one core, and the drawing in the
checks' browser on the graphics card (an L4 through Vulkan, a window of 1440 by 900), each frame drawn and one
pixel of it read back, which waits for the card. No place is thinned away in either.

| | 20,000 places | 2,000,000 places |
| --- | --- | --- |
| Held: the places (their times 8 bytes each, the places 24) | 0.64 MB | 64 MB |
| Held: the line (its points 12 bytes a place, its colours 3, the pair that joins it to the next 8) | 0.46 MB | 46 MB |
| Held while a quantity colours it (a value and whether one stands, 9 bytes a place) | 0.18 MB | 18 MB |
| Making the line, once the places are read | 11 ms | 66 ms |
| Fitting the picture to hold all of it, once | 7 ms | 128 ms |
| At a frame: the playhead's row, the draw ranges, the move | under 1 µs | under 1 µs |
| Painting it by a quantity's values, at each change of colour or of theme | 15 ms | 120 ms |
| Reading those values by the reader's own rule: 6 µs a place where the quantity is on the path's stream, 13 µs where it is on another | 0.1 to 0.3 s | 12 to 26 s |
| The first frame that draws it (its buffers go to the card) | 21 ms | 0.29 s |
| A frame with all of it drawn: median (least to most) | 3.3 ms (2.9 to 4.5) | 11.2 ms (3.0 to 16.3) |
| Between frames of the page's own loop, a frame asked for at each | 27 ms under this load | 16.4 ms |

What the numbers say:

- **A path of two million places is drawn within a frame of a 60 Hz screen on the card,** each place where it
  was saved, and a frame of the fixture's own two short paths took 3.5 ms in the same session. So no place is
  thinned away, and "so far" always ends on the playhead's own saved sample. Thinning within a stated tolerance
  on the screen is left unbuilt until a path needs it.
- **Reading a colour's values is the slow part:** the reader's `sample` is asked at every saved place, so that
  the value is the track's own by its own rule. It runs off the frame, in slices of 4,000 places, while the
  path wears its own ink, and the view is not at rest until it ends. For two million places that is 12 to 26 s.
  A quantity saved at the path's own times could be read from its arrays whole (as a chart's series is), far
  faster; that is not built.
- **Nothing here was measured on a quiet machine,** and nothing in software.

## 11. A comparison's view

Built on 9 December 2026 on the lane's local branch of revision 2.0 (`spatial-replay-20`), and not promoted: how the
view shows the comparisons a package states (`COMPARISONS.md`, "How the view would draw it" and "What the view must
never draw"). It reads what step 2 of revision 2.0 holds (the manifest's `parameters` and `comparisons`, a run's
`parameters` and `replicate`), and changes nothing in the contract.

**Where each thing lives.**

| What | Where |
| --- | --- |
| A package's cases and their repeats, the arms of any comparison by the opening's one rule, the opening, the comparisons that can be read, the value a case gives a parameter, a run's model in its own view's words, the track that corresponds | `src/spatial/comparisons.js` (`casesOf`, `armsOf`, `openingOf`, `comparisonsOf`, `valueOf`, `modelWordsOf`, `pairedTrack`) |
| What is charted of a comparison, with no page: a value read by the reader's own rule without a seek of the run's own, the difference, a sweep's points and their places, its scene, the limits | `src/charts/compare.js` (`sampleAt`, `sampleNow`, `differenceOf`, `differenceScene`, `sweepModel`, `sweepPlace`, `sweepScene`, `LIMITS`) |
| The choice, held by the lens and read by the card and the legend; what each kind adds, one class each in a table; the card's section; the sweep's chart and the difference's | `src/lenses/spatial_compare.js` (`ComparisonChoice`; `KINDS`: `ControlShown`, `SweepShown`, `ModelsShown`; `SweepChart`, `DifferenceChart`) |
| The lens's side: a comparison chosen, a repeat in an arm's place, the space, no run open, one origin and one unit in one space | `src/lenses/spatial.js` (`setComparison`, `setRepeat`, `setSpace`, `rest`, `together`, `unitScale`) |
| The card: the section in its place, the lists of runs with each refused pick, the chart of every repeat | `src/lenses/spatial_card.js`, `src/lenses/spatial_chart.js` |
| The legend: each arm's tone in one space | `src/lenses/spatial_legend.js`, `src/lenses/spatial_path.js` |
| The timeline: a change's events marked (`marked`, `is-marked`), and the hatch where any arm shown has no state | `src/ui/timeline.js`, `src/spatial/playhead.js` (`timelineRun`) |
| The address | `src/ui/viewer.js` |
| The command line | `tools/chart_replay.mjs` (`--compare`, `armsAsked`) |
| The packages its checks read, made from the fixture `comparisons` | `tools/lib/spatial_compare_packages.mjs` |

**What the card shows.**

- **The comparisons,** under "Comparison", each by its label with its kind ("The setting held, and the setting
  changed · a control"). The package opens on its first, unless the address names another (`compare=`) or its document of hints names runs or a comparison to open on (section 18.1). One chosen sets the arms by the rule the opening is: of a
  control, the control and the first other case; of a sweep or two models, the first two cases; of a case, its first
  run in the manifest. Its runs are lined up at its `aligned_at` (the lineup the card already offers, its offset said),
  and a control's changed tracks are charted first. The visitor may still put any run beside any other under "Run" and
  "Beside it": the comparison stays chosen, and the card then says that the runs shown are not its arms, and draws
  nothing of what it states on them (no change marked, no difference, no pairs).
- **What it says,** in the package's words, quoted, and its arms, a refused pick named as one with its reason.
- **A control:** what was changed in the package's words; the parameter's label and its two values, the case's and the
  control's, with its unit ("no unit" for `1`); its events, which are marked on the timeline (their stop in the mark's
  tone, and the change's words in what the stop says, naming the arm whose run has them); its tracks, charted first;
  and "What was changed is the package's statement: the view repeats it, and concludes nothing from it."
- **Repeats:** where an arm's case has several runs, "Repeat 0", "Repeat 1", and so on, the one in space pressed. A
  press puts that repeat in the arm's place and keeps the lining up. On the card's chart every repeat is a line in its
  case's tone, the one in space the wider. Nothing is worked out across repeats.
- **The difference,** under the card's chart, where the comparison chosen is a control or two models and the arms are
  its arms: "Worked out by the viewer: <the later> less <the control>, <the track>". Its points are marks, never joined:
  filled where both runs saved a sample at one time on the playhead's clock, a ring where only one did and the other's
  value is its own track's policy's there, read by the reader's `sample` at that run's own time. A run with no value
  there (a gap, a masked sample, a track kept at its saved samples only, a partial run) gives no point. The words under
  it count both kinds, say that it is the viewer's and not recorded, which is taken from which, and, lined up, the
  fixed offset.
- **A sweep:** "Chart against the parameter" (each quantity of one number the sweep's runs record), and the chart: at
  the playhead's time, one mark for each run at its parameter's value across and its own value up, by its own track's
  policy at its own time (lined up, by its own event); the repeats of a case at one place; a run with no value then a
  ring, its title saying why; a refused pick a cross at its own place, its reason in its title and under the chart.
  With two parameters, a grid: across and up the two parameters, each mark's fill the value on a scale of tones of the
  viewer's own, repeats side by side at one place. The marks are made once for a choice and placed at each move of the
  playhead, with no element made then.
- **Two models:** each run's model in its own view's words (each physical approximation that applies to the whole run:
  its `model`, else its `says`), never the manifest's parameters; "What they were given alike", the package's `same`;
  and the pairs: a track charted, or differenced, against its partner in the other run.
- **Side by side, or in one space,** under the comparison: offered only where it says `same_world: true`, the arms
  shown are its arms, both runs give their lengths in units of the contract's table, and the runs' own shapes are drawn.
  Otherwise the card says why, as "The package does not say that these runs share their coordinates: they are drawn
  side by side."
- **Where no run is open:** where neither arm of a comparison is a run, or the first comparison cannot be read, the card
  says why (with the reader's problems where it cannot be read), lists the comparisons, and offers every run to show;
  nothing is drawn.
- **A refused pick** keeps its place, with its reason, in the card's words, in the comparison's words of its cases and
  on a sweep's axis. It is never offered among the runs to show, which are runs only (a row of the browser check held
  that before, and still does).

**In one space.** Both arms stand about one origin: the middle of what both runs' shapes pass through, in the first
arm's unit, the second's lengths brought to it by a power of ten between `m`, `mm`, `um` and `nm`; a part kept in the
middle is the first arm's, and the second is centred on the same place of the world. Each arm is drawn in its tone (the
first in the page's accent, the second in the card's orange; an illustration in a paler mix of it, a mark in a deeper
one), the legend names each ("<run>: its tone") and says that the package says the coordinates are shared. A press
picks from either. No name stands over the picture, the light falls as on one arm, and the paths of both are drawn in
one space. Colour by value is not offered there, since each run is told by its tone; chosen, one space lets it go.

**The address's words.** `compare=<comparison_id>`: the comparison shown, written with the package's own name when it
is chosen; a link opens on it, and one the package does not state is said so on the card, which then opens as it
always does. `space=one`: the arms drawn in one space, where that may be. Both stand beside `body=`, `path=` and
`charts=`, each under its own key, and a way back to the landing takes them away.

**The command line.** `tools/chart_replay.mjs` charts the runs the page opens on where `--runs` names none: the arms of
the first comparison, an arm that is a refused pick alone left out and said (exit 2 where neither is a run); `--compare
ID` the arms of that comparison by the same rule. `--list` names each comparison with its arms.

**What the view never draws, held by checks** (`tests/spatial_view.test.mjs`, and the browser check's rows that begin
"comparisons:"), each with a fault planted that the check must catch:

| Never drawn | Held by | The fault planted |
| --- | --- | --- |
| A refused case as an empty run | No arm, and no valued mark of a sweep, is a refused pick; on the page, the card's words where neither arm is a run and each refused pick in the list | An arm that is a refused pick; a refused point given a value |
| A partial arm as a whole one | No point of a difference where either run has no state; the timeline hatched where any arm has none | A point where the partial run has none |
| A difference across units, or between tracks that do not correspond | The difference's second track is the first's partner by the pairs, of one unit | Its partner swapped for another track; units that differ |
| Time stretched to line runs up | Each arm read at the playhead's time moved by one fixed offset | A lineup that scales time |
| Two runs in one space without `same_world` | Arms at one place only where the comparison says `same_world` and they are its arms | Two models forced into one space |
| A mean or a band of repeats as recorded | Every line of a chart is a recorded run; none is worked out across repeats | A mean among the lines |
| A cause | No word of cause in the card's own words, the package's quoted | A sentence that the change caused what followed |
| A verdict | No word of a verdict in them | A sentence that one case did better |

**The limits** (`COMPARISONS.md`, "What the reader keeps"; provisional): two arms in space; at most 32 runs on one
chart. The card's chart gives each arm 16 (its run in space and 15 of its other repeats) and says which, with "Chart
the next repeats"; a sweep charts 32 runs and says which, with "Chart the next runs"; a refused pick keeps its place
whichever runs are charted.

**The choices of the view,** each the lane's, confirmed as built by the lead on 10 December 2026 (`FOR_THE_LEAD.md`,
"Revision 2.0 read, and every open choice answered", O5): side by side is the default where `same_world` is true, and
one space the visitor's; of two models, the second arm less the first; in one space no colour by value and no body
model; the comparison chosen stays chosen when other runs are put in space; the grid's scale of tones.

### What it costs: measured, 9 December 2026

With `tools/measure_spatial.mjs` (section 6), which now takes `--compare ID` and `--space one`, on the fixture
`comparisons` (invented numbers: five runs of one shaft and a body, five saved times each, 32 files and 81,607 bytes
packed), opened by its address: its control side by side, the same in one space, and its sweep with the card's chart
of it. Each in a window of 1440 by 900 with one browser on one core (processors 12 and 28), on the graphics card (the
page reported an L4 through Vulkan each time), with the samples of section 6: 5 openings, 199 seeks in 5 rounds, 5
plays and 5 more with each frame's cost. Two sessions a few minutes apart, the machine shared with other work (a load
average of 3 to 10 over 32 processors). No budget is set from them.

| | Side by side, first | In one space, first | The sweep, its chart on the card | In one space, again | Side by side, again |
| --- | --- | --- | --- | --- | --- |
| Load average, start to end | 3.2 to 5.6 | 6.4 to 10.0 | 10.0 to 8.9 | 7.1 to 5.6 | 5.6 to 4.3 |
| First picture, from the navigation's start: median (least to most) | 1.83 s (1.45 to 1.89) | 2.56 s (2.54 to 3.69) | 1.79 s (1.57 to 2.05) | 1.52 s (1.46 to 2.10) | 1.70 s (1.50 to 2.03) |
| From the page holding the view to that picture, median | 0.45 s | 0.61 s | 0.42 s | 0.41 s | 0.43 s |
| Fetched while opening | 23 files, 68,024 bytes | 23 files, 68,024 bytes | 24 files, 68,078 bytes | the same as first | the same as first |
| A seek that needs no fetch, to the end of the frame that draws it: median (95 in 100 under) | 18.5 ms (28 ms) | 27.3 ms (42 ms) | 18.0 ms (19 ms) | 17.8 ms (26 ms) | 18.0 ms (19 ms) |
| Between frames while playing: median (95 in 100 under) | 33.2 ms (46 ms) | 20.7 ms (45 ms) | 16.7 ms (23 ms) | 16.7 ms (21 ms) | 16.7 ms (22 ms) |
| The page's own work in a frame, and its draw alone, median | 11.9 ms and 5.8 ms | 5.3 ms and 1.4 ms | 5.8 ms and 1.3 ms | 4.8 ms and 1.3 ms | 4.8 ms and 1.3 ms |
| The sweep's marks placed for one time of the playhead (3 runs charted, 1 refused point), median (95 in 100 under) | | | 0.2 ms (0.4 ms) | | |
| More of the page's heap after 200 seeks | 0.85 MB | 0.85 MB | 0.87 MB | 0.85 MB | 0.85 MB |
| Geometries and textures held, and the reader's stores' bytes, the same after every round | 9, 9, 363 B | 9, 9, 363 B | 9, 9, 390 B | 9, 9, 363 B | 9, 9, 363 B |

Every play reached its run's end (5 of 5 in each column), the look gave up no step, and no column had a script error.

- **Both arms in one scene cost what two side by side cost.** In the second session, with the machine at a load of 4 to
  7, one space and side by side both played at the screen's rate (16.7 ms between frames), with the same work in a frame
  (4.8 ms) and the same draw (1.3 ms). The first session's columns differ by more than that, and in no one direction
  (side by side the slower while playing, one space the slower to open), as the load rose from 3 to 10: one opening and
  one play of each is no finding.
- **The sweep's chart costs a fifth of a millisecond at a move of the playhead,** for three runs, a sample read of each
  by the reader's own rule and four marks placed: no element is made, each mark's place is worked out anew (a small
  list) and written only where it changed. Its range is read once, when the chart is made. Its
  opening fetched one file and 54 bytes more than the control's, whose arms and charted runs are others, and it added
  nothing to a frame that the measurement could tell.
- **Nothing but the heap grew over the seeks,** and the heap by what it grows for the rotor (section 6).
- **Not measured:** a package of 32 runs on one chart, which is the limit's own question ("What the reader keeps"); a
  real package's overlay; anything in software.

## 12. A field given by a rule, drawn

Built on 9 December 2026 on the branch `spatial-replay-20-field-view`, made from the lane's local integration branch
`spatial-replay-20`, and not promoted: how the view draws a field whose every epoch is a rule (`FIELDS.md`, "How the
view would draw it" and "What the view must never draw"; the data is step 3's, its "Built"). It reads what the reader
gives (`run.fields`, `run.field`), and changes nothing in the contract, the reader or the validators. The view now draws `field_rule@1` (it is in the lens's `DRAWS`): before, it refused a package that requires it, by name.
Its choices (`FIELDS.md`, "How the view would draw it") were confirmed as built by the lead on 10 December 2026 (O7).

**Where each thing lives.**

| What | Where |
| --- | --- |
| The choice, held by the lens and read by the card and the legend: the field shown, how it is drawn, the slice's place and turn, the level's value, the scale's ends and how they were found, whose field in one space, the timeline's marks, the address | `src/lenses/spatial_field.js` (`FieldChoice`) |
| Each way of drawing it, one class each in a table (`DRAWINGS`): build (made with the arm's guest), place at a state (`setEpoch`, `lay`) and release (`dispose`) | `src/lenses/spatial_field.js` (`FieldSlice`, `FieldLevel`) |
| One arm's field, lent to its scene as a path is, and placed with the shapes at each time: the epoch at the time, the group where the field's frame and the picture's origin put it | `src/lenses/spatial_field.js` (`FieldGuest`), `src/lenses/spatial_scene.js` (`setField`) |
| A plane cut by a box, a level surface of a rule, a rule's exact ends, the address's words read | `src/lenses/spatial_field.js` (`cutBox`, `levelOf`, `ruleEnds`, `parseField`) |
| The lens's side: the field chosen, the scale shared with a quantity sampled from the field, the scene in sight, the look while a field is shown | `src/lenses/spatial.js` (`setField`, `fieldChanged`, `shareScale`, `sightOf`, `lendFields`, `dress`) |
| The card's section, beside "Colour by", and its words at the playhead | `src/lenses/spatial_card.js` (`fieldControl`, `readout`) |
| The legend: the field's scale, keys and notes | `src/lenses/spatial_legend.js`, `fieldLegend` |
| A probe: its id and its panel | `src/lenses/spatial_ids.js` (`fieldId`), `src/lenses/spatial_inspector.js` (`PickedField`) |
| The scale's table and map for the graphics card | `src/lenses/spatial_colour.js` (`continuous`: `map`, `table`) |
| A quantity's name with its field's | `src/spatial/fields.js` (`sampledFrom`, `sampledName`), read by `src/charts/sheet.js` and the card |
| The timeline's marks of the epochs, and the address's `field` | `src/ui/timeline.js` (`marks`), `src/ui/viewer.js` |
| The packages its checks read, made from the fixture `field-rule`; its rows of the browser check; its bench package of 2,000 bodies | `tools/lib/spatial_field_packages.mjs`, `tools/lib/spatial_field_rows.mjs`, `tools/lib/spatial_test_packages.py` (`field-many`) |

**What the card shows.** Under "Field", beside "Colour by": "None", as a package opens unless the address or its hints name a field (section 18.1), and each field any run
shown states, by its label with its unit ("The level of the medium (no unit)"). Chosen:

- **Each run's epoch at the playhead,** its rule's form and numbers with their units, its region and its origin, in the
  run's own words where it has any ("Epoch “gradient”: a gradient: 2 at (0, 0, 0) nm, changing by (0.03125, 0, 0)
  1/nm, in the box from (-64, -64, -16) to (64, 64, 16) nm. Origin: prescribed (fixture): ..."); where no epoch holds
  the time, that it has no value anywhere.
- **Drawn as:** "Slice" and "Level surface", pressed or not, one at least. The slice: "Across" x, y or z, "Place" (a
  slider over where the field's boxes, or the scene in sight, reach along that axis, in the run's length unit) and
  "Turn" (up to 80 degrees toward the next axis). The level surface: "Level" (a slider over the scale), and, where an
  arm draws none, why: a uniform field and a gradient of zero have none; a step's plane is drawn as a jump; a value the
  field never has in its region.
- **The scale:** "From the rule's own numbers", or "Set by hand" with its least and greatest, as a chart's scale.
- **In one space,** "Field of": whose field is drawn.

**How it is drawn.**

- **A slice** is the plane cut to its epoch's box (or, for a rule that holds everywhere, to the scene in sight: what
  the run's shapes pass through at the times the opening view looks at, with a quarter of the fitted extent about it,
  never past the arm's room), worked out in 64 bits as a polygon of three to six places. Its colour is worked out by the
  graphics card at each fragment from the epoch's numbers in 32 bits, the place given about a base of the field's frame
  so that 32 bits hold it, and read from the scale's own table of linear colours: the same table, and the same map from
  a value to its place on it, as every shape coloured by value. Outside every epoch it has the look of no value. It is
  unlit and opaque, outside filmic light and contact shade, and its edge is drawn in the page's ink.
- **A level surface:** for a gradient, the plane where the rule gives the value, `at + ((value - v) / |g|²) g`, across
  `g`, cut to the box, in that value's colour; for a step, its plane through its point across its normal, cut to the
  box, each face in its own value's colour and hatched, as a jump; none for a uniform field or a gradient of zero.
- **Time.** The epoch at a time is the reader's own (`epochAt`, on the playhead's side): at an epoch's first instant
  the picture changes from one rule to the next, nothing blended; on the side `before`, the earlier rule. The timeline
  marks where the field's epochs change (`tl-extra`), dashed, beside the run's events, never counted as events.
- **One scale** (`FIELDS.md`, "Built", the scale's ends for a rule): the least and the most the rule gives over the
  region in sight, in every epoch of every run shown, read at the eight corners of each box by `run.field`; with a
  quantity sampled from the field that colours the bodies, its recorded range too, and the bodies and the slice drawn on
  the one scale object. While a field is shown, "Colour by" offers only such a quantity. The legend gives the field's
  label and unit, how the ends were found, and that the picture's colours are the graphics card's in 32 bits while
  every number shown is the reader's own in 64.
- **A probe:** a press on a slice or a level surface chooses `spatial-field:<run>:<field>:<x>,<y>,<z>`, the place
  pressed in the field's frame. Its panel gives `run.field` there at the playhead: the value with its unit and in full,
  the place and the frame, the epoch with its rule, its form, the origin, and how it was got; or "No value" with the
  reader's reason (`outside_region`, `outside_epochs`, `outside_run`).
- **In a comparison:** both arms draw their fields on one scale, each within its own room in the row; the card gives
  each arm's rule beside "What was changed", which say the same where the change names the rule's parameter (the
  fixture's `rise`: 0.03125 1/nm in the rising run, none in the control's uniform rule). In one space one run's field is
  drawn at a time, the first's unless chosen, and the legend says whose; the scale stays both runs'.
- **A quantity sampled from the field** is charted as recorded, by its own track's policy, and named with its field
  ("The level each body met, sampled from The level of the medium").

**The address's words.** `field=<field id>`, and after it, separated by `;`, each choice that is not the view's own:
`drawn=slice+level` (or `level`), `across=x` (or `y`; `z` is the view's), `at=<number>` (where the slice crosses its
axis, in the first run's length unit), `turn=<degrees>`, `value=<number>` (the level surface's), `ends=<least>:<most>`
(the scale set by hand), `of=<run id>` (whose field in one space). A word the view does not read is said on the card,
and the field is drawn as the view would draw it. It stands beside `body=`, `path=`, `charts=`, `compare=` and `space=`.

**For a builder who reads the field: `run.field`.** `run.field(fieldId, [x, y, z], time, side = "at")` answers `{
status: "stated", value, unit, epoch_id, form, origin }` or `{ status: "unavailable", why, reason }` (`no_field`,
`outside_run`, `outside_epochs`, `outside_region`, `malformed`), synchronously: a rule is JSON alone. The view calls it
for every number it shows: the scale's ends (at the corners of each box), a probe's value, and the checks' reading of
each pixel against the scale's colour for that value.

**What the view never draws, held by checks** (`tests/spatial_view.test.mjs`, "a field given by a rule", and the browser
check's rows that begin "fields:"), each with a fault planted that the check must catch:

| Never drawn | Held by | The fault planted |
| --- | --- | --- |
| Anything outside a region, a rule past its box | Each place of a slice of a box's epoch lies in the box; on the page, a place 6 nm past the box's face shows what stands there without the field | The slice laid as if the rule held everywhere |
| A colour of the scale where the field has no value | Outside every epoch the slice's colour is one of the two tones of no value (read off the picture), and its form is none | A field that keeps its last epoch's rule |
| Anything between two epochs | Just before the change the gradient's value at a place, at it the step's, each the reader's, read off the picture | A picture read on the side before at every time |
| A volume's fog as an amount | No volume is drawn, and every drawing of the field is opaque | A slice drawn half see-through |
| Anything between saved times but by the track's policy | Bodies coloured by the level they met, kept at its saved samples only once the level steps: at a saved time each mark is its recorded value's colour on the field's scale, between two each is painted in the look of no value | A scene that colours them between two saved samples from the one before |
| Ends read by sampling | No place of 400 in each box and each epoch gives a value past the ends | Ends read at the middle of each box |

### What it costs: measured, 9 December 2026

With `tools/measure_spatial.mjs` (section 6), which now takes `--field WORDS` (the address's `field=`) and `--own NAME`
(one of the view's own bench packages): the fixture `field-rule` (two runs of three bodies, 11 files and 27,768 bytes
packed) with no field, a slice and a level surface of 2 (`--field level`, `--field "level;drawn=level"`); and
`field-many`, the fixture's rising run with 2,000 bodies in a grid moving through the same field (invented numbers, 7
files and 1,808,360 bytes packed, made by the tool from `tools/lib/spatial_test_packages.py`), the same three ways, in
two sessions, the second in the other order. Each in a window of 1440 by 900 with one browser on processors 12 to 15
and 28 to 31, on the graphics card (the page reported the L4 through Vulkan in every run, and the card's log said so
for each browser), with the samples of section 6: 5 openings, 199 seeks in 5 rounds, 5 plays and 5 more with each
frame's cost. The machine was shared with other work, at a load average of 2.5 to 11.5 over 32 processors. Revision
`444fce44c`; the runs after the first were made while comments and these documents were being written in the
checkout, which the tool records as changes not committed. No budget is set from them.

| | Fixture: no field | Fixture: slice | Fixture: level surface | 2,000 bodies: no field | 2,000 bodies: slice | 2,000 bodies: level surface |
| --- | --- | --- | --- | --- | --- | --- |
| Load average, start to end (second session) | 3.3 to 3.8 | 3.6 to 3.1 | 3.1 to 3.4 | 3.4 to 2.5 (9.3 to 6.3) | 2.5 to 8.1 (11.5 to 9.4) | 8.1 to 11.1 (11.5 to 11.5) |
| First picture, from the navigation's start: median (least to most) | 1.40 s (1.37 to 2.09) | 1.69 s (1.39 to 1.86) | 1.42 s (1.33 to 2.22) | 1.76 s (1.64 to 2.20); 1.89 s | 2.12 s (1.99 to 3.48); 2.47 s | 2.74 s (2.06 to 3.46); 2.02 s |
| From the page holding the view to that picture, median | 0.27 s | 0.28 s | 0.29 s | 0.55 s; 0.60 s | 0.73 s; 0.67 s | 0.87 s; 0.66 s |
| A seek that needs no fetch, to the end of the frame that draws it: median (95 in 100 under) | 14.7 ms (18 ms) | 15.2 ms (19 ms) | 18.0 ms (19 ms) | 17.8 ms (19 ms); 17.7 ms (19 ms) | 20.5 ms (28 ms); 20.0 ms (29 ms) | 23.8 ms (40 ms); 19.1 ms (25 ms) |
| Between frames while playing: median (95 in 100 under) | 16.7 ms (19 ms) | 16.5 ms (20 ms) | 16.5 ms (19 ms) | 17.9 ms (22 ms); 18.9 ms (23 ms) | 21.1 ms (30 ms); 20.5 ms (27 ms) | 25.6 ms (36 ms); 20.2 ms (26 ms) |
| The page's own work in a frame, and its draw alone, median | 2.1 ms and 0.7 ms | 2.5 ms and 0.8 ms | 3.4 ms and 0.8 ms | 5.1 and 1.0 ms; 5.4 and 1.0 ms | 6.8 and 1.9 ms; 6.4 and 1.8 ms | 7.6 and 1.9 ms; 6.6 and 1.8 ms |
| More of the page's heap after 200 seeks | 0.73 MB | 0.80 MB | 0.82 MB | 0.59 MB; 0.59 MB | 0.65 MB; 0.66 MB | 0.67 MB; 0.68 MB |
| Geometries and textures held after the seeks | 3, 9 | 7, 11 | 5, 9 | 2, 9 | 4, 10 | 4, 9 |

Every play reached its run's end (5 of 5 in each), the look gave up no step, and no run had a script error.

- **A field costs a frame little,** and the same whichever way it is drawn. At the fixture's size, a fraction of a
  millisecond of the page's work and a tenth of a millisecond of its draw; with 2,000 bodies, about a millisecond of
  work and 0.8 ms of draw in both sessions, the slice and the level surface alike (a slice works the rule out at each
  fragment, a level surface draws one colour, so the rule's work at a fragment is not what costs: what does is not told
  apart by these numbers). With 2,000 bodies a field drawn played at 20 to 21 ms between frames where none played at 18
  to 19, in the second session at a load of 9 to 11.
- **The first picture** with a field is within the spread of the one without at the fixture's size, and some 0.1 to
  0.6 s later with 2,000 bodies, as the load rose; a field adds nothing that is read or fetched (a rule is JSON).
- **What it holds,** in each arm that draws it: a slice two geometries (its polygon and its edge over the same six
  places) and one texture (the scale's table, 3,073 entries of four 32-bit numbers, 48 KiB); a level surface two
  geometries, which the graphics library holds only once it has been drawn. Nothing grew over the
  seeks but the heap, and that by what it grows without a field.
- **Since measured:** the card's words of each run's rule, which it read at every frame, are now written once for each
  epoch and kept (`FieldChoice.nowWords`). Nothing else of the drawing changed after these runs.
- **Not measured:** anything in software; a field in one space or side by side with a comparison's two arms at 2,000
  bodies; the browser check's own pixel readings, which are checks, not measures.

### For a field given on a grid (step 6)

Built, section 14. What was ready stayed as it was: the choice and everything round it (the card's section, the
address's words, the one scale shared with a quantity sampled from the field and the visitor's ends, the legend's notes,
the timeline's marks of the epochs, one space and a comparison's arms, the probe's id and its panel), `FieldGuest`'s
placing by frame and epoch, `cutBox`, the packages' helper, and the checks' way of reading a pixel against the reader's
own value. What changed, as this subsection said it would:

- **The slice's colour,** in an epoch on a grid, is a texture of the grid's values at the level read, read by the grid's
  own `between` (nothing blended between `cell` values or `sample_only` nodes; `linear` nodes blended by hand), and
  blended in the shader between two saved times by the track's policy, within its `max_gap_s`: the picture now changes
  between epochs too.
- **The ends** of a grid are the chunks' least and most at level 0 (`run.fieldRange`), read and not worked out, joined by
  a rule's epochs' own (`ruleEnds`); the scale's words say which.
- **Reading:** a guest says what a time needs and asks for it (`FieldGuest.asks`, `GridSource.request`), and the page is
  not at rest meanwhile (`pending`); since 18.9 nothing waits for it: the bodies are placed at every frame, and the field
  shows the picture drawn last, said with its time, or the look of loading where its rows are not read, or
  not yet held by the run's whole check (section 18.2: then nothing is read and nothing waits for them).
- **The probe's words** give the cell or node, the saved time or the blend, and the level read (`PickedField.gridPanel`),
  and the coarser level's value while level 0 is read.
- **An epoch on a grid** is drawn from its values; `boxOf`, `levelOf`, `ruleEnds` and the legend (`gridLegend`) read a
  grid as well as a rule.
- **A volume** is drawn of a grid, with the legend's words that its opacity is the picture's own and no amount. The row
  "no fog" of this section stands for a rule, which is never drawn as a volume; the grid's rows hold the volume's words.

## 13. A population, drawn

Built on 9 December 2026 on the branch `spatial-replay-20-population-view`, made from the lane's local integration branch
`spatial-replay-20` at `34d229972`, and not promoted: how the view draws a population (`POPULATIONS.md`, "How the view
would draw it" and "What the view must never draw"; the data is step 5's first half, its "Built"), but a large sheet and
a recorded summary, which the second round drew (section 13.1, below). It reads what the reader gives (`run.entitiesAt`, `run.population`,
`run.member`, `run.sample` with a member's id), and changes nothing in the contract, the reader or the validators. The view
now draws `populations@1` (it is in the lens's `DRAWS`): before, it refused a package that requires it, in words.

**Where each thing lives.**

| What | Where |
| --- | --- |
| A population's shape as a kind of the scene's (`CrowdKind`, in `KINDS`' place for any shape that names a population): its form's pieces in the shape's frame (`recipe`), its reach, what colours it, and the shapes not drawn yet (`undrawnCrowd`) | `src/lenses/spatial_kinds.js` |
| Its drawing, one in each arm's scene, with the scene's three calls (build, place at a state, release): its two meshes, its two buffers, the kernel that writes them (`writeMembers`), each member's detail by its size on the screen, a press's ray, its colour; the picture's own lineage (`LineageDrawing`); the viewer's own count and histogram (`aliveCount`, `histogramOf`); what the visitor chose (`PopulationChoice`: lineage, the histogram's quantity, the address's `population`) | `src/lenses/spatial_population.js` (`CrowdDrawing`) |
| The scene's side: a crowd among its drawings (`crowds`), a followed member's own shape coloured by its population's quantity, read alone by its id | `src/lenses/spatial_scene.js` |
| A member's panel (`PickedMember`); the population's own entity's (its members alive, each a press away); the list's one line and a member found by its number (`sections`, `membersAsked`) | `src/lenses/spatial_inspector.js` |
| The card's section (`populationControl`, `crowdReadout`), a member in "Keep in the middle" | `src/lenses/spatial_card.js` |
| The legend's notes and the lineage key | `src/lenses/spatial_legend.js` |
| A member's path: its saved places on its population's position track, or its pose track's where it has none (17.5), or its own pose's, read by the reader's own rule (`sourceOf`; `readPlaces`, `src/spatial/places.js`) | `src/lenses/spatial_path.js` |
| What a member's chart reads at most (`memberFits`; its series is the reader's own, `series.read` with the member's id); a series on a population's track that names none, or a member of no table | `src/charts/members.js`, `src/charts/sheet.js` |
| The lens's side: the member chosen (`chosenMember`), kept in the middle (`memberPlace`), found by number (`findMember`), the address's `population` (`setPopulation`, `setLineage`, `setHistogram`) | `src/lenses/spatial.js` |
| The address's `population`, and the list asked again as words are typed in it | `src/ui/viewer.js` |
| The packages its checks read: variants of the fixture `populations` (every form, a gap past `max_gap_s`, `sample_only`, a run that saved only some, a see-through shape), and two runs of bodies in a medium (`bodies-in-medium`); the browser check's rows | `tools/lib/spatial_population_packages.mjs`, `tools/lib/spatial_test_packages.py`, `tools/lib/spatial_population_rows.mjs` |
| What a population's drawing costs (`--packed`, `--population`) | `tools/measure_spatial.mjs` |
| A population's quantity offered to the command line, one member by its id | `tools/chart_replay.mjs` (`--list`) |

**How it is drawn.**

- **One draw for each shape of a population, however many members, and a second for its flat marks.** The form's
  triangles are made once (the pieces its kind draws an entity with, in the shape's frame and the run's unit: a heading's
  rod, tail and head; a capsule's shaft and caps; a form's unit form turned and sized from its declaration), and for each member drawn eleven numbers of 32 bits stand in one buffer: its place about the picture's local origin (section 3), its heading in the picture, its value, and its own turn (for a shape placed by a pose track, the frame's turn after the member's recorded one; for any other, none: section 17.1). The graphics card turns each vertex by the frame's turn, sizes it to the
  picture, turns it by the shortest turn from the form's axis onto the member's heading, and moves it to the member's place. A member of a shape placed by a pose track is turned by the turn in its row in place of those two (section 17.1). The places are composed in 64 bits on the processor, each member's place in the world from its frame and less
  the origin, and narrowed only as they are written. Nothing is made at a frame and nothing for a member: the reader gives
  every member's state as one typed array (`run.entitiesAt`, its values and its `valid`), one kernel writes both buffers
  from it (`writeMembers`), and the drawing keeps nothing else of a member but each one's number beside the buffers, for a
  press. Both buffers are made once, for the population's largest epoch.
- **Every form a population's shape may have** (the contract's table, `NAMES.population_shapes`): a marker, a sphere, a
  capsule, a heading, an ellipsoid, a cylinder, a ring, a cone, a box and a helix. A heading turns to its direction
  track; a capsule, a cylinder, a ring, a cone and a helix turn to one where the shape names it (from their declared
  axis, by the shortest turn); a marker is a point, always a flat mark of the screen's six pixels.
- **One the view does not draw yet**, named with why, and the package is not played, as a kind it has no class for is: a see-through one (its glass would want an order among every member). A shape placed by a pose track of the population is drawn since section 17.1, each member turned by its recorded turn.
- **Detail by its size on the screen.** A member whose form reaches across fewer than three pixels from its place is
  drawn as a flat mark: a disc of two triangles of its own size on the screen, never under a pixel in radius, shaded as a
  bead and in its colour. Each member is judged by its own distance from the camera when it is written, and again where
  the camera alone moved (`resplit`, with no run read). The legend says that this is the picture's detail and not the
  recording's.
- **Only what is recorded.** A member is written where the reader gives its place (and its heading, for a shape that
  follows one) at the time, on the side: never outside its life, where its mask is 0, or between two saved samples
  further apart than its track's `max_gap_s` or kept at its samples only. A daughter is there from its first sample, at its
  parent's last place. Nothing splits, grows or fades: there is no per-member size or opacity at all.
- **The followed few** are drawn by their own shapes from their own tracks, at their own finer step, and the population's
  shape leaves them out (each one's number, read once from the run's shapes; a walk beside the table's numbers, both in
  order). A followed member's own shape takes its value on its population's quantity, read alone by its id.
- **Colour by a member's quantity:** one rule. The scale is made as any quantity's (`scaleOf`, `src/lenses/spatial_colour.js`,
  its range from the index over both runs shown); each member's value is written as its place on the scale's table by the
  scale's own map (`a value + b`), in 64 bits on the processor, and the graphics card reads the scale's own table there,
  as a field's slice does. A member with no value at the time is written -1 and drawn in the look of no value (its two
  greys in bands along the form, or a half each of a flat mark). A category is written as its place among its words, its
  tone the scale's own. With a field shown, a quantity sampled from it is drawn on the field's scale (`shareScale`), as for
  entities. Neither the form nor its flat marks take part in contact shade, whose stand-in materials would not place each
  member; the forms cast shadows through a depth material of their own that places each member as the picture does.
- **A press** meets the member nearest along its ray: a form along its line (its axis turned to its heading, half its
  length each way) and as round as it is, a flat mark as a ball of its size on the screen. Its id is the member's,
  `spatial:<run>:<population>:<number>`.

**What the card, the panel and the list say.**

- **A member's panel** (`PickedMember`): its id and its label ("Body 15"), what draws it, its life with the epoch whose
  table gives it and whether it is alive at the time shown, its parent and its daughters (each a press away; daughters
  found by a pass over each table's own parent column), and each of its values at the time with how it was got: its
  population's tracks at its row, and its own where it is one of the followed few. A member is taken by its id's form
  alone, before any table says whether it stands there, so that a member chosen stays chosen across a change of epoch and
  from an address.
- **The population's own entity's panel:** each member is "Body and its number", how many its table gives alive at the
  time (the viewer's count, said so), and the first sixty alive, each a press away.
- **The list of parts** has one line for a population, its own entity's, with its count at the playhead ("The bodies: 7
  alive at 0.75 s (the viewer's count)"), asked again where the count changes while the list is open. A member is found
  by its number as it is typed ("17", "body 17" or "bodies:17"), where a table read so far lists it.
- **The card's section,** under "Colour by": what the bodies are and how they are drawn; the viewer's count in each arm
  ("7 alive at 0.75 s, of the 8 its table (epoch p1) lists: worked out by the viewer from the run's saved lives only, of
  the bodies the run saved. Not the run's own count."); where the run says how it recorded them (its recording reduction
  that applies to the population's entity, its shape or the run), its words and that the count is of those saved; "Find a
  body by its number"; the member chosen, with "Keep it in the middle" and "Chart its …" for each of its population's
  quantities; "The viewer's own histogram of" a quantity, drawn apart from anything recorded (hatched bars in a dashed box,
  its words "Worked out by the viewer from the saved row at 0.75 s only, not recorded: …, least …, most …, over 7, in 12
  equal bins"); and "Lineage: the picture's own lines", off as every package opens.
- **The viewer's own working out** never reaches past what the reader has read: the count is a pass over the table in
  force, the histogram a pass over one saved row (between two samples, the saved row before, read alone; its time said).
- **Lineage:** a line from where a parent was last recorded (its place on the population's position track, or on its pose track where it has none (section 17.5), at its death, on the side before) to where each daughter is now, drawn over the bodies in the page's ink, and labelled in the legend
  and on the card as the picture's own. A parent's last place is read only where that row is read already: nothing is
  fetched for lineage, and the card says how many lines are not drawn for that; at most 64 times of death are read for an
  epoch, and past them the card says so.
- **A member's path** (section 10's rules): its saved places on its population's position track in the world (or on its pose track where it has none, section 17.5), read at its
  row of each segment's epoch's table, or, for one of the followed few, its own frame's origin at its own finer step;
  joined only where its policy joins them. "Path of" offers the member chosen and the member whose path is drawn, never
  every member.
- **Charts:** a chart of a member's quantity names the member (`track@bodies:17`), read at its row of each epoch's table (the reader's own `series.read` with the member's id), with no value outside its life or where no table lists it. A series on a population's track that names
  none is left out and said ("… names one member of the population, by the member's id after the track's (sizes@bodies:…).
  It is never spread over a population's members."). The workbench offers each of a population's quantities once, for
  the member chosen; the command line's `--list` gives each once, with the way its members' ids are written.
- **In a comparison:** two arms each with a population, side by side and in one space, each in its run's tone there; a
  field drawn under them, and a quantity sampled from it on its scale.

**The address's words.** `population=lineage;of=<quantity>`: lineage drawn, and the quantity of the viewer's own
histogram, each where chosen (a word the view does not read is said on the card). A member chosen is the page's own
`select=spatial:<run>:<population>:<number>`; its path `path=sofar@bodies:15` (a member is always named there); its chart
`charts=line(sizes@bodies:15)`. Each stands beside `body=`, `path=`, `field=`, `charts=`, `compare=` and `space=`.

**What the view never draws, held by checks** (`tests/spatial_view.test.mjs`, "a population drawn" and the tests after it,
and the browser check's rows that begin "populations:"), each with a fault planted that the check must catch:

| Never drawn | Held by | The fault planted |
| --- | --- | --- |
| A member outside its life, or where its mask is 0 | Who is written at each time and side is the fixture's by hand (10 from 0.25 s, 6 up to the division's left limit, 15 from 0.5 s, 2 until 0.75 s, 17 from 0.75 s); in a browser at 0.75 s | The reader's answers of who is given replaced by every member of the table |
| A member between two saved times past its policy and its `max_gap_s` | With places 1/8 s apart and a `max_gap_s` of 1/16 s, or kept at their samples only, no member is written between two samples, and each is at a saved one | Its saved place before held on across the gap |
| A birth, a death or a division as a process | Just before 0.5 s the parent at (4, 2, 0) and no daughter; at 0.5 s the daughter there and no parent; at 0.4375 s no daughter; one size throughout | The drawing read always on the side before, which keeps the parent on past its division |
| Lineage unlabelled | Wherever a line of lineage is drawn, the legend keys it and says it is the picture's own, and the card says so | The lens's choice of lineage let go while its lines stay drawn: the legend's key and words, and the card's line, go |
| Members merged for speed, counted as recorded | One form or one flat mark for each member given, at 2,000 bodies far and near | Every other flat mark dropped |
| The viewer's count as the run's | The card's count says it is the viewer's, from the saved lives, of the members saved, and not the run's own; a run that saved only some has its words repeated | A bare number in its line |
| A density as a field | The fields offered and drawn are those the runs record | A field of the viewer's own binning offered beside the recorded one |
| A smoothed path | A member's path is its saved places, each where it was saved | A place put in between two saved places |
| A roll | Where a member is placed by a position and turned to a heading, nothing can carry one: a member's heading is three numbers, and a heading, a capsule, a cylinder, a ring and a cone are each the same all the way round their axis. A helix turned to a heading shows a turn about it chosen by the picture (the shortest turn from its declared axis), and the legend says so. A population placed by a pose track carries each member's recorded turn, its roll among it (section 17.1) | None can be planted for a heading: no number of the buffer turns a member about its heading |

**A large sheet and a recorded summary** were left to a second round: until it, a large sheet was named and not played
(`undrawnSheet`, gone since). Section 13.1 says what it built. The reader's calls the view asked for, each since given, are at the end of section 13.1.

### What it costs: measured, 9 December 2026

With `tools/measure_spatial.mjs` (section 6), which now takes `--packed FOLDER` (a play package packed already, served as
it is), `--population` (what a population's drawing costs) and `--forms` (every member held drawn whole by the tool, as the
page never holds it), and which now also counts, in each play, the frames that showed a new state. On the fixture
`populations` (8 members) and on the same written by its maker's own `--members` at 2,000, 20,000, 65,536, 200,000 and
2<sup>19</sup> (524,288), each packed with the packager's default target (4 MiB) and not committed. The run is 1 s long
with nine saved times in two segments, played at its own speed, so a play is one second of the run and a few dozen
frames. Each in a window of 1440 by 900 with one browser on processors 12 to 15 and 28 to 31, on the graphics card (the
page reported the L4 through Vulkan in every run, the card's log said so for each browser, and no other process was on the
card as each run began); 3 openings, 3 rounds of 20 seeks (10 with `--forms`), 3 plays and 3 more with each frame's cost.
The machine was shared with other work, at a load average of 2.2 to 10.2 over 32 processors (8 to 10 during the two
largest). Revision `101ce3dbe`, no change uncommitted. Measured once; no budget is set from them. An earlier session of
the same day, on the code before its last changes, gave numbers of the same size.

| Members (an epoch's most) | 8 | 2,000 | 20,000 | 65,536 | 200,000 | 524,288 |
| --- | --- | --- | --- | --- | --- | --- |
| Drawn at the opening view: forms, flat marks | 4, 0 | 0, 1,996 | 0, 19,996 | 0, 65,532 | 0, 199,996 | 0, 524,284 |
| First picture, from the navigation's start: median (least to most) | 1.85 s (1.81 to 1.85) | 1.86 s (1.75 to 1.97) | 1.93 s (1.78 to 2.22) | 1.95 s (1.81 to 2.20) | 3.03 s (2.99 to 4.46) | 2.99 s (2.29 to 3.15) |
| Fetched while opening | 8 files, 35.7 kB | 8 files, 1.32 MB | 9 files, 10.6 MB | 7 files, 7.45 MB | 7 files, 22.6 MB | 7 files, 59.3 MB |
| Between frames while playing: median (95 in 100 under) | 16.6 ms (22.0) | 16.4 ms (20.4) | 18.7 ms (22.6) | 55.8 ms (81.0) | 39.0 ms (102) | 40.5 ms (81.9) |
| Frames a play drew, and of them those that showed a new state (medians) | 58, 58 | 60, 60 | 52, 52 | 18, 18 | 22, 4 | 18, 1 |
| Between two new states: median; the longest a play went without one | 16.6 ms; 33 ms | 16.4 ms; 27 ms | 18.7 ms; 32 ms | 55.8 ms; 81 ms | 132 ms; 552 ms | 690 ms; the play's one new state |
| The page's own work in a playing frame, and its draw (finished), medians | 3.5 and 0.9 ms | 3.7 and 0.8 ms | 9.5 and 1.8 ms | 39.9 and 3.1 ms | 7.3 and 0.9 ms | 9.3 and 0.9 ms |
| A still frame: each member's detail judged again, and the frame drawn and waited for (a pixel read back): medians (95 in 100 under, both) | 0.0 and 4.5 ms (7.5) | 0.1 and 3.9 ms (7.1) | 0.3 and 4.2 ms (8.2) | 0.9 and 5.3 ms (9.1) | 3.7 and 10.2 ms (18.6) | 7.1 and 14.2 ms (31.7) |
| A press's ray through the picture: median (most); of 40 rays, those on a member | 0.0 ms (0.8); 1 | 0.1 ms (5.9); 4 | 0.4 ms (7.5); 4 | 1.3 ms (7.7); 4 | 3.6 ms (22.5); 4 | 5.7 ms (14.8); 4 |
| A seek that needs no fetch, drawn: median (seeks) | 17.8 ms (59) | 17.7 ms (59) | 18.1 ms (58) | 44.5 ms (52) | 37.6 ms (2) | 87.7 ms (1) |
| A seek that needs a fetch, drawn: median (95 in 100 under) (seeks) | none | none | 77 ms (1) | 182 ms (336) (7) | 293 ms (423) (57) | 579 ms (875) (58) |
| Held on the processor: the drawing's buffers; the reader's stores at rest; the page's heap | 0.5 kB; 8.6 kB; 16.5 MB | 0.13 MB; 1.29 MB; 16.5 MB | 1.28 MB; 10.5 MB; 16.6 MB | 4.19 MB; 7.41 MB; 16.6 MB | 12.8 MB; 22.6 MB; 16.0 MB | 33.6 MB; 59.3 MB; 16.0 MB |
| Given to the graphics card | 0.13 MB | 0.18 MB | 1.19 MB | 3.74 MB | 11.3 MB | 29.4 MB |
| Draw calls and triangles in a frame (the whole stage) | 11; 9,859 | 10; 5,147 | 10; 41,147 | 10; 132,219 | 10; 401,147 | 10; 1,049,723 |

With every member held drawn whole (`--forms`: a heading of 144 triangles at its coarsest level, casting shadows), the same
session, at a load of 3.7 to 7.5:

| Members, every one a form | 20,000 | 200,000 | 524,288 |
| --- | --- | --- | --- |
| Triangles in a frame | 5.76 million | 57.6 million | 151 million |
| A still frame drawn and waited for: median (95 in 100 under) | 11.0 ms (25.7) | 31.3 ms (42.3) | 79.2 ms (90.9) |
| Between frames while playing: median (95 in 100 under); frames, and new states | 25.3 ms (30.0); 39, 39 | 70.5 ms (115); 13, 5 | 119 ms (256); 8, 2 |

Every play reached its run's end, the look gave up one step in two of the runs (65,536, and 200,000 with forms), and no
run had a script error. The heap after the seeks is 16.0 to 16.6 MB at every size, and grew by at most 0.4 MB over 60
seeks.

- **No object for a member.** The page's heap is the same at 8 members and at 2<sup>19</sup>: what grows is typed, the
  drawing's two buffers (64 bytes a member of the population's largest epoch: two buffers of seven 32-bit numbers, and a
  number beside each), what the card is given (the two buffers whole, 56 bytes a member), and the reader's stores.
- **The draw is not what limits playing.** Drawn as flat marks, as the opening view draws them, 2<sup>19</sup> members are
  a frame of 14 ms waited for on the card, and the scene's own work at a still frame 7 ms (each member's detail judged
  again). Held as forms, they are 79 ms, which is why a member of a few pixels is a flat mark: 20,000 forms fit a frame,
  200,000 do not.
- **Playing stops being smooth between 20,000 and 65,536 members.** Up to 20,000 every frame of a play shows a new state at
  the screen's rate (16 to 19 ms). At 65,536 every frame still shows one, but 56 ms apart (30 ms in the earlier session,
  at a lower load), and the page's own work in a playing frame is 40 ms: each new saved time is a resource of one row
  (from 35,546 members a row of the three tracks passes half the 4 MiB target), fetched and held to its digest while the
  run plays, and the reader blends two rows of places and headings between samples, beside the view's writing of its
  buffers. At 200,000 one frame in five shows a new state, and a play goes half a second without one; at 2<sup>19</sup> a
  play shows its first state and one more, while each 30.9 MB row arrives (a seek that fetches one takes 0.58 s).
- **Stepping and seeking work at every size:** a seek that needs no fetch is drawn in 18 to 88 ms, one that needs a fetch
  in 0.08 to 0.58 s, and each saved time is then shown as saved.
- **A press's ray** costs a pass over the members drawn: 5.7 ms at 2<sup>19</sup>, never more than 30 ms.
- **Not measured:** a laptop's card; a fetch over a network; a long run (here nine saved times); the 60 triangles a member
  that `POPULATIONS.md` names (the coarsest heading is 144); a member's chart at the bound of what it reads.

**The limit of members an epoch** (put to the lead; the lead's word of 9 December 2026 is that it stays provisional). On this machine a population plays smoothly while a resource of the
packager's 4 MiB holds more than one row of its tracks, about 2<sup>15</sup> = 32,768 members with a place and a heading at
64 bits and one quantity, and is drawn smoothly at any size up to 2<sup>19</sup> as flat marks. The finding is that 2<sup>19</sup>
can stay as the most that opens, steps and seeks (each saved time shown as saved, about half a second a step at the
limit), and that 2<sup>15</sup> is where playing at the run's own speed holds; between them a play skips states, which the
timeline shows and the picture does not hide. What would move it: rows cut along the entity axis (`POPULATIONS.md`,
"Past it"), places and headings at 32 bits with a stated error, the next rows fetched further ahead of the playhead, and
the blend between two rows done on the graphics card. It is measured once, on one card, on a busy machine.

### 13.1 A large sheet and a recorded summary, drawn

Built on 9 December 2026 on the branch `spatial-replay-20-sheet-view`, made from the lane's integration branch
`spatial-replay-20` at `5a206c60a` (the population's view merged with a large sheet and summaries as data), and not
promoted: a large sheet drawn as surfaces are, its cells and junctions found in their tables (`POPULATIONS.md`, "A large
sheet" and the data's "Built ... a large sheet and summaries"), and a summary a run records over a population said as
what it is ("Summaries"). The refusal of a large sheet (`undrawnSheet`) is gone. It reads what the reader gives
(`run.surface`'s `facePopulation` and `faceNumbers`, `run.population` of junctions, `run.member` of a junction,
`track.summary`), and changes nothing in the contract, the reader or the validators.

**Where each thing lives.**

| What | Where |
| --- | --- |
| A large sheet: whose its faces are (`facesNamed`), face *f*'s member (`faceIdOf`), a face's life (`faceTable`, `faceLives`), its junctions as the rows of the populations that join its cells (`joiningOf`, `joinTables`, `TableJoins`), their seams (`SeamRods`), a cell's junctions (`junctionsOf`, `shareEdge`) | `src/lenses/spatial_sheet.js` |
| One rule for a straight seam, a segment's and a row's (`seamTurn`, `seamSize`, `ROD`) | `src/lenses/spatial_segment.js` |
| The sheet's drawing: a slab where its faces are entities or members, its outlines, face *f* coloured by row *f* (`paintMembers`), a face not drawn while its member is not alive (`faceMask`, in `EpochMesh.write`), its bands and seams by the epochs in force of their tables (`joinedAt`, `seamsOf`), a press on a face picking its member | `src/lenses/spatial_surface.js` |
| The bands found from rows (`EdgeJunctions` given a `TableJoins`: `rows`, `idOf`, `holdsAt`) | `src/lenses/spatial_junctions.js` |
| What colours a large sheet (a quantity of its cells', or of its junctions', populations: `SurfaceKind.covers`, `colours`), and its seams' ends among its spots | `src/lenses/spatial_kinds.js` |
| The life rule, stated once (`livingAt`, `lifeOf`, `livesChange`); a member's name (`memberName`); the populations a sheet draws (`PopulationChoice.shown`, its `as`) and the summaries over one (`summaries`) | `src/lenses/spatial_population.js` |
| A cell's and a junction's panel (`PickedMember`: drawn as, its two ends, its seam, its junctions' quantities with their way, `junctionDrawn`); an entity of several populations; the list's line (`partWords`) | `src/lenses/spatial_inspector.js` |
| The card: a block for each population (`populationBlock`), a summary said as what it is (`summaryWords`), its value (`recordedWords`), a recorded distribution (`distributionReadout`, `binWords`) | `src/lenses/spatial_card.js` |
| The steps offer a member's states (`memberStates`) | `src/lenses/spatial_workbench_steps.js` |
| A chart's row names a member as the page does | `src/charts/sheet.js` |
| The packages its checks read (`junctions-recorded`, `sheet-renumbered`) and the browser check's rows | `tools/lib/spatial_test_packages.py`, `tools/lib/spatial_sheet_rows.mjs` |
| What a large sheet's drawing costs (`--sheet`) | `tools/measure_spatial.mjs` |

**How it is drawn.**

- **As a sheet stated entity by entity is.** A large sheet that says it is flat is a slab, its faces' outlines drawn, in
  its surface's finish. Face *f* is row *f* of the table of the population epoch the surface's epoch names: a quantity of
  that population colours it from place *f* of the reader's row (`run.entitiesAt`), where that row is of the named epoch,
  with nothing looked up for a face; a press on it picks `<population>:<number>`.
- **A face only while its member is alive.** The face's member's life is asked of the table by the life rule
  (`livingAt`), and a face whose member is not alive is folded to nothing, as a face with a vertex not given is. Both
  validators hold a face's member alive throughout its surface's epoch; the view holds it too, and where the table gives
  no member born or retired within the run, nothing is asked at a frame.
- **A junction on its cells' edge.** A row of a population that joins the sheet's cells, both of whose ends are columns,
  both faces of the epoch shown, sharing an edge, and that states no seam, is a band on that edge, its cells found by
  `from` and `to` among the faces' numbers (bisection), in two passes over typed columns: drawn as an explicit junction's
  band, coloured by a quantity of its population at its row, with its dart where the quantity is directed.
- **A seam where it is recorded.** A row that states a seam (`has_seam` 1) is drawn as a segment's seam is (one rule,
  `src/lenses/spatial_segment.js`): a rod from one place to the other, in the frame of the sheet whose cells it joins
  (the surface's own frame, which the lead agreed on 9 December 2026), one mesh for each
  population's seams. It is in the finish its population's `seam_origin` states (an illustration's where its kind is `illustrative`, as a shape's origin chooses, else what the run records: `seamsOf`); faint glass where another quantity colours the picture; coloured, with its dart, where a quantity of its population does.
- **A constant end as the part it is.** A junction with an end that is a declared entity (`from_entity_id`,
  `to_entity_id`) and no seam is drawn as an explicit junction whose end has no shape: not at all. It is listed and
  chosen, and its panel names that entity, a press away.
- **The same picture.** The fixture `junctions-compact` states the sheet of the fixture `junctions` through populations,
  and the two are drawn alike: pixel for pixel at five times (0, 0.25, 0.375, 0.5 and 1 s), uncoloured and coloured by the
  cells' amounts, against the check's own `junctions-recorded`, which is `junctions` with its one seam stated as recorded
  rather than as an illustration. The fixture `junctions` states that seam an illustration (drawn in the illustration's finish and tone), which the compact fixture does not (its population's `seam_origin` says `simulated`): against it, the two pictures differ within the seam's box on the screen alone.
  Both pictures are taken in the rich look held whole (`look=full`) and with contact shade off, whose noise three.js
  makes anew at random in each page (`GTAOPass`): one package opened twice is otherwise not one picture.

**Everything a population has, a sheet's cells have** (and its junctions, members of their own populations):

- **A press** on a face picks the cell: its panel says it is drawn as a face of the sheet, its life, its values, and each
  quantity of its junctions at each of them, with which way it counts positive ("Junction 0 (joins), with Cell 0: 0.5
  amol/s, counted positive from Cell 0 to Cell 1"); each junction a press away. A junction's panel says where it is drawn
  (a band, its seam, or not, and why), its two ends by name, each a press away, its seam's places, and the way each of its
  directed quantities counts.
- **The list of parts** has one line for an entity of several populations, each one's count by its id ("The sheet's
  junctions: 5 (joins), 1 (bath-joins), 1 (node-joins) alive at 0.25 s (the viewer's count)"), and finds a cell by its
  number. Where two populations of a run call their members alike, a member's name carries its population's id ("Junction
  0 (joins)"), in the panel, the list, the card and a chart.
- **The card** has a block for each population drawn, with its own count, its own finder, and what the run records over
  it. A chart of a member's quantity names it; the viewer's own histogram is of any population's quantity of one number;
  the steps offer a member's states as an entity's. A cell has no recorded place of its own (its face's corners are its
  sheet's): it is not kept in the middle, and has no path.

**A recorded summary, said as what it is.**

- **Under the population's name, on the card:** each summary's statistic, what it is a statistic of, and its `where` in
  words (a box with its frame, or those in a state by its category's word), with its origin: "Bodies in the box: recorded
  by the run, the count of the bodies in a box from (-16, -1, -1) to (0, 9, 1) nm in the frame “world” · simulated
  (Invented numbers, written as a model's output would be)."
- **Beside the viewer's own:** a recorded statistic of one number stands as its own line under the viewer's count, its
  value the reader's at the time shown, "Recorded by the run: ... The run's own number, not worked out by the viewer."; a
  recorded distribution stands beside the viewer's own histogram, as a figure of its own, its bins in the order the run
  records them, each said as the half-open bin it is ("[1, 2) nm: 3"), drawn solid where the viewer's histogram is hatched.
  Where the two disagree, both are shown and nothing more is said: no validator works a summary out again, and the view
  judges nothing.
- **A chart of a summary** needs no member: it is a quantity of the population's own entity (`line(count-in-box)`); a
  distribution is charted a bin at a time, as any quantity's member is.
- **Where its population is drawn by nothing,** a summary has no block on the card: it is said as what it is in its row's
  title in the card's table of values, as every summary also is there.
- **A quantity of junctions that colours nothing drawn** (of a population whose rows each have a declared part for an end
  and no seam) is not offered as a colour.

**What the view never draws, this round's checks** (`tests/spatial_view.test.mjs`, "a large sheet", and the browser
check's rows that begin "a large sheet:" and "summaries:"), each with its planted fault:

| Never drawn | Held by | The fault planted |
| --- | --- | --- |
| A large sheet otherwise than the same sheet stated entity by entity | Pixel for pixel, as above; in Node, the bands', the seam's and the darts' matrices and colours equal, uncoloured, by the cells' amounts and by the flow on one scale | The compact sheet's bands found by entity id, as an explicit sheet's are: none |
| A junction of the compact form drawn between the wrong two cells | The renumbered sheet (cells 10, 13, 17, 20) gives the same picture and the same bands, and its faces pick their own numbers | Each junction's second end the next junction's |
| A cell of a large sheet drawn outside its life | In Node: a stand-in table in which cell 2 is born at 0.25 s (no sound package can have one; both validators refuse it, and so does the packager): its face folded at 0.125 s, drawn at 0.25 and 0.5 s | The cells' lives taken to change nowhere (the life rule not asked) |
| A recorded count replaced by the viewer's | At 0.75 s the recorded count in the box is the reader's, and differs from the viewer's 7 | The recorded line given the viewer's count |
| The two merged into one number | Two lines, each labelled: the viewer's and the run's | The recorded count added into the viewer's line, its own line gone |
| A bin drawn closed at its high edge | Each bin said "[low, high)", in the run's order, its edges the run's | "]" for ")" |

**What it costs: measured, 9 December 2026.** With `tools/measure_spatial.mjs --packed FOLDER --sheet`, on the large
sheet the maker's `--cells` writes (`sheet-compact-<cells>`: a flat square of unit cells, its junctions across x and
across y two populations, an amount in each cell and a flow through each junction, three saved times in 1 s; never
committed), at 19,881 and 524,176 cells as the brief asks and at 65,536 and 200,704 between them, packed with the
packager's default target. Each in a window of 1440 by 900, one browser on processors 12 to 15 and 28 to 31, on the
graphics card (the page reported the L4 through Vulkan in every run, the card's log said so, and no other process was
on the card as each run began); 3 openings, 3 rounds of 10 seeks, 3 plays and 3 more with each frame's cost. The
machine was shared, at a load average of 2.4 to 4.6. Revision `4cb2316ca`, no change uncommitted. Measured once.

| Cells | 19,881 | 65,536 | 200,704 | 524,176 |
| --- | --- | --- | --- | --- |
| Junctions (bands), seams | 39,480, 0 | 130,560, 0 | 400,512, 0 | 1,046,904, 0 |
| First picture, from the navigation's start: median (least to most) | 2.15 s (1.79 to 2.60) | 2.64 s (2.22 to 3.01) | 3.18 s (2.83 to 3.43) | 4.67 s (4.57 to 5.74) |
| Fetched while opening | 2.87 MB | 9.45 MB | 19.3 MB | 50.3 MB |
| Between frames while playing: median (95 in 100 under); frames, and new states | 19.0 ms (23.8); 52, 52 | 20.4 ms (26.7); 49, 49 | 42.7 ms (45.7); 23, 23 | 121 ms (123); 8, 8 |
| A still frame, drawn and waited for (a pixel read back): median (95 in 100 under) | 11.7 ms (18.0) | 12.7 ms (42.2) | 59.3 ms (65.0) | 205 ms (209) |
| A press's ray: median (most) | 22 ms (65) | 65 ms (151) | 173 ms (379) | 411 ms (1,125) |
| Held on the processor: its own arrays; the reader's stores; the page's heap | 11.3 MB; 2.86 MB; 16.8 MB | 37.2 MB; 9.43 MB; 16.8 MB | 114 MB; 19.3 MB; 16.7 MB | 297 MB; 50.3 MB; 16.3 MB |
| Given to the graphics card | 10.3 MB | 33.7 MB | 103 MB | 269 MB |
| Draw calls; triangles in a frame (the whole stage, shadows and contact shade among them) | 16; 1.66 M | 16; 5.49 M | 16; 16.8 M | 16; 44.0 M |

Every play reached its end, with no script error; the look gave up one step at 200,704 cells. A seek that fetches nothing
is drawn in 15 to 18 ms as the page's own frame times it (`gl.finish`, which does not wait for the card here: the card's
own frame is the still frame's), one that fetches a resource in 69 ms at 200,704 and 0.40 s at 524,176 cells.

- **No object of the view's own for a cell or a junction,** but one thing three.js makes: where an epoch is first drawn,
  each face of four or more corners is cut into triangles by three.js's ear cutting (`cutFaces`), which makes
  short-lived arrays and nodes for each such face, once for the epoch; the view's own points for it are made once for the
  whole cut. A sheet of squares could be cut without it: the lead said yes on 10 December 2026 (O26); not built yet. The page's heap is 16.3 to 16.8 MB at every size: what grows is typed, the
  sheet's own arrays (about 570 bytes a cell at 524,176, two fifths of it its junctions' bands, the rest the slab's
  corners, outlines and walls) and the reader's stores.
- **Where a large sheet stops playing smoothly, and why.** Up to 65,536 cells every frame of a play shows a new state at
  the screen's rate (19 to 20 ms). At 200,704 every frame still shows one, but 43 ms apart, and at 524,176, 121 ms apart:
  the playhead moves on with the clock, so a play shows a seventh of the frames it would. What limits it is the graphics
  card's draw, not the reader: the sheet does not move, and its three saved times are one resource, read once. Each
  frame draws every face of the slab twice (its top and its bottom) and every junction's band, a box of 12 triangles, and
  draws them again for the shadows and for contact shade: 44 million triangles at 524,176 cells, a still frame of 205 ms.
  The page's own work in a frame is 13 ms there. So a sheet of 65,536 cells (2<sup>16</sup>) plays at the screen's rate on
  the L4 and one of 200,704 does not; where between them it stops is not measured. Past it the frame is the card's.
- **A press** costs a ray against every triangle of the slab and every band: 0.41 s at 524,176 cells, at most 1.1 s.
- **What would move it,** none built here: a band a few pixels across drawn as a flat mark, as a population's member is
  (section 13), and no shadow cast by a band; a press on a flat sheet found by the cell under it (the plane and a grid of
  its faces) rather than by every triangle. A coloured play, whose faces' colours change at each new state, is not measured.
- **Not measured:** a laptop's card; a fetch over a network; a sheet whose vertices move, or with seams; a run of many
  saved times.

**What the view asked of the reader** (the data's builder built each; the round of an exchange and every body's trail
turned the view to them, section 16):

- **A population's poses as one typed array:** `run.entitiesAt` on a population's pose track gives them. **Turned in section 17.1:** a population's shape placed by a pose track is drawn: each member's row carries its turn (four numbers) beside its heading, and the shader turns each member by it (`writePosed`, `src/lenses/spatial_population.js`).
- **A member's rows and life:** `run.memberRows` and `run.lifeOf`. A member's path is read by the reader's own rule
  (`src/spatial/places.js`, `readPlaces`) and its series by the reader's (`series.read` with its id): the view's own
  `readMemberPlaces` and `memberSeries` are gone. A member that no table lists keeps its chart's words ("No table of the
  population … lists …"), found by `memberRows`. The inspector reads an epoch's table by `run.population` at the epoch's
  start, not the reader's held tables.
- **`places.js` and `series.js` on a population's track:** both take a member's id.
- **A seam's frame.** The contract's row of `seam` now says it: the frame of the surface whose faces are the members joined (the surface's own frame, agreed by the lead on 9 December 2026), which the view takes; its places carry the origin `seam_origin` states, whose kind the view's finish follows (`seamsOf`).

## 14. A field given on a grid, drawn

Built on 9 December 2026 on the branch `spatial-replay-20-grid-view`, made from the lane's local integration branch
`spatial-replay-20` at `1be16510b` (the grid's data, step 6's first half, merged), and not promoted: how the view draws a
field whose epochs are given on a grid (`FIELDS.md`, "How the view would draw it" and "What the view must never draw";
the data is the first half's "Built"), but an exchange's marks (drawn since, section 16) and a vector field (only proposed). It reads what the reader gives (`run.field`, `run.fieldNeeds`, `run.prepareField`, `run.fieldRange`, `run.releaseField`, and since the reader gave them `run.fieldRows` and `run.fieldRow`, listed at the end of this section with the reader's grid they replaced); it changes nothing in the contract, the
reader or the validators. The view now draws `field_grid@1` and `array_bricks@1` (they are in the lens's `DRAWS`):
before, it refused a package that requires them, in words. No row of the checks held that refusal, so none was turned.

**Where each thing lives.**

| What | Where |
| --- | --- |
| One arm's grid at the playhead (`GridSource`): the epoch, the level read and why, the box of cells, the saved rows by the track's policy and the weight between them (`want`), what the reader holds (`held`, `keeps`), one read in flight and the latest want after it (`request`), the rows on the card as two 3D textures of 32-bit values keyed by what they hold (`draw`, `readRow`), no rows where there is no value (`forget`), a row its run's whole check has not held never drawn (`draw`, through `RunChecks.held`), the shader's rule on the processor (`valueAt`, `fetch`, `gridRule`) | `src/lenses/spatial_field_grid.js` |
| The shader's one rule for a value at a place (`GRID_COMMON`: `spGridAt`, `spGrid`), the march through the grid's box (`MARCH_COMMON`), the volume's and the level surface's fragments (`VOLUME_FRAGMENT`, `LEVEL_FRAGMENT`), the level surface's march for a probe (`marchLevel`), a level's words (`levelWords`, `levelNote`) | `src/lenses/spatial_field_grid.js` |
| The drawings: the slice's grid mode and its look while loading (`FieldSlice.setGrid`), the box a march is drawn in (`MarchedBox`), the volume (`FieldVolume`, a third entry of `DRAWINGS`), the level surface marched on a grid (`FieldLevel`) | `src/lenses/spatial_field.js` |
| The guest's side: what a time needs and the lens's wait (`waits`), the picture's size (`fit`), the slab or the whole box (`shape`), the level surface's probe (`probeLevel`), what is drawn for a check (`drawn`, with `grid` and `volume`) | `src/lenses/spatial_field.js` (`FieldGuest`) |
| The choice's side: a volume offered (`volumeOffered`), a grid shown (`gridded`), the opacity, the level read and the member (`opacity`, `factor`, `member`), the body whose path is charted (`along`), the scale's ends from level 0 (`ruleEnds`), the card's words of an epoch on a grid (`gridWords`), the legend (`gridLegend`) | `src/lenses/spatial_field.js` (`FieldChoice`) |
| The lens's side: `DRAWS`, the wait for a grid's rows (`show`, `pending`), `setFieldOpacity`, `setFieldFactor`, `setFieldMember`, `setFieldAlong` | `src/lenses/spatial.js` |
| The card: "Volume" where offered, "Member", "Opacity", "Level read", the field along a chosen body's path | `src/lenses/spatial_card.js` (`fieldControl`, `fieldAlong`) |
| The field along a body's path: the track that records it, or the viewer's own working out within the budget | `src/lenses/spatial_field_path.js` (`recordedAlong`, `workedAlong`) |
| A probe of a grid: what `run.field` answers at level 0, the coarser level's value while level 0 is read | `src/lenses/spatial_inspector.js` (`PickedField.gridPanel`) |
| The packages its checks read, made from the fixture `field-grid`; its rows of the browser check; its measures (`--grid`) | `tools/lib/spatial_grid_packages.mjs`, `tools/lib/spatial_grid_rows.mjs`, `tools/measure_spatial.mjs` |

**What the card shows.** Under "Field", each field's title says whether it is given by a rule, on a grid, or both. For a
field with an epoch on a grid, beside what a rule's has: the card's words of each arm's epoch at the playhead give the
grid (its cells or nodes, their size and corner, how values lie between them), the saved time or the blend between two,
or why there is no value, the level read and the origin ("Epoch “g0”: on a grid of 10 by 7 by 5 cells of 10 by 10 by 10
nm from (-50, -35, -25) nm, each cell's value its own, nothing blended between cells; blended between its saved times
0.25 s and 0.5 s by the track's policy; read at level 0, the values as saved. Origin: ..."). **Drawn as** offers
"Volume" beside "Slice" and "Level surface" wherever a grid's values lie on more than one layer along every axis.
**Member** chooses which of a field's members is drawn. **Opacity**, with a volume: a slider of the picture's own opacity
for each length unit of the line of sight, said to be the picture's own. **Level read:** "By the picture's size and the
reader's budget", or a level the visitor chooses ("Level 0: as saved", "Level 1: the packager's, factor 2", ...). **The
scale:** "From the saved values at level 0", or set by hand. With a body chosen in a run that draws the field: "Chart
<the quantity> for <the body>, as recorded" where the run records what the body met (a quantity `sampled_from` the field
that lists it), which adds that chart to the workbench; otherwise "The field along <the body>'s path: worked out by the
viewer", a chart of the card's own under the field.

**How it is drawn.**

- **The rows on the card.** For each arm, the reader's own rule (`run.fieldRows`) finds from the stream's times alone
  which saved rows the playhead needs and the weight between them: one row at a saved time or where the track holds,
  two and a weight where it is linear and the times are no further apart than `max_gap_s`, none past it, and for a
  `sample_only` field the saved row before, kept on the screen and said with its time. The view asks the reader what they need (`fieldNeeds`), reads it (`prepareField`, awaited: no seek cancels it in the reader, and the view cancels it by its `signal` when a newer want comes, reading that want once it has stopped), and the page is not at rest meanwhile (`pending`); since 18.9 nothing waits for it, and the bodies are placed at every frame. Each row is then written by the reader in 32 bits into the texture's own array for the box drawn, with a value no field has (-3e38) where `valid` is 0 (`run.fieldRow`, `GridSource.readRow`), and given to the card as a 3D texture; each of the two
  textures carries the key of the row it holds (the epoch, the level, the box, the member, the segment and the row), so
  that a new pair of saved times reads only the row the card lacks (as play moves on, the later row of the pair before
  is kept, now the earlier). A frame between the same two saved times changes one number, the weight. What is drawn
  carries the key of the pair; a key that is not the playhead's is never drawn as the playhead's: until the playhead's rows are
  read, the picture drawn last of that epoch stands, said with the time it is of on the card and in the legend (18.9), or,
  where none was drawn, the slice has the look of loading (fine bands across, in the two neutral tones of no value, never
  no value's own broad bands) and the volume and the level surface draw nothing; the legend keys "Being read". A saved row its run's whole check has not held is
  never drawn either (section 18.2): the picture drawn last of rows the check held, or the same look of loading, said
  "being checked" on the card and in the legend,
  nothing of the row read for the card and nothing waited for.
- **One rule for a value at a place** (`spGrid`), in the shader and on the processor (`gridRule`, for the probe's march
  and the checks): every value is read by its index (`texelFetch`), never through the card's filter, so that the
  texture's filter blends nothing whatever it is set to. A `cell` value is its cell's (the cell that holds the place);
  a `sample_only` node's value is the nearest node's, drawn about it; `linear` nodes are blended by hand between the
  eight about the place, and only where all eight have values. Between two saved times the two rows are blended by the
  weight, and only where both have a value. Where any value the rule reads is not given (not present, masked, outside
  the grid, or outside the box read), there is no value: the slice has the look of no value there, the volume passes
  through it, and the level surface crosses nothing.
- **A slice** is cut to the grid's box by `cutBox`, as a rule's is to its region. Square across an axis, only the slab of
  cells (or the two layers of linear nodes) it crosses is read; turned, the whole box. Its colour is the scale's own
  table, as a rule's slice's.
- **A see-through volume:** the grid's box drawn from its back faces, and along each line of sight a march of 1.5 times
  the box's diagonal in the level's cells (at most 2,048 steps), each step's opacity `1 - exp(-opacity · step)`, its
  colour the scale's, composed front to back and stopped at 98%. The opacity is the picture's own: two over the box's
  thinnest side unless the visitor sets it (a line across that side is then about 86% opaque, and any other line
  through the box more; two over its diagonal before section 19.11), the visitor's to change on
  the card, and the legend says it is no amount and no fog the run recorded. A field whose values lie on one layer
  along any axis is not offered as a volume. Nothing is probed in a volume: its box is not among what a press meets.
  The march blends between the grid's places by the graphics card's own filter where it can, one read of each saved row
  for eight (`GridSource.cardBlends`, `spGridMarch`): on a card that filters 32-bit values, for `linear` nodes and for
  cells drawn smoothly, and only where every cell of the rows drawn has a value; elsewhere the shader blends by hand. It is
  the same blend but for the filter's rounding of the weights, and whether a place has a value is found by its cell in both.
- **A level surface** is marched along the line of sight to the first crossing, in the fragment shader, through the
  same box: across cell faces for `cell` values and `sample_only` nodes (a walk from cell to cell, the crossing on the
  face between two cells whose values lie on either side of the level, its normal that face's), smooth only through
  `linear` nodes (steps of a quarter cell, the crossing found by ten halvings, its normal the difference of the field
  across half a cell each way), lit by that normal, and written at its own depth so that the bodies stand in front of it
  or behind it as they are. A press marches the same ray on the processor by the same rule from the same 32-bit rows
  (`marchLevel`) and probes the place it meets. **March, not mesh:** a march costs at each fragment up to the steps
  along the line of sight (one or eight values read a step) and builds nothing, so a new value of the slider or a new
  pair of saved times draws at once; a mesh would cost of the order of 2*n*² triangles for one sheet across *n*³ values
  (about 33,000 at 128) built on the processor for each saved time and each value chosen, and a blend between two saved
  times would need two meshes or one rebuilt at each frame. The march's cost is in the measures below.
- **The level read** is chosen by the picture's size and the reader's budget: the finest whose values along the grid's
  longest side are not more than twice the pixels the grid spans (a finer level shows nothing more), then coarser while
  what it needs is over the budget. The visitor may choose one. The legend and the card name the level read; a coarser
  one is "the packager's level of factor 2: each value the mean of the saved values of 2 by 2 by 2 cells, never the
  recording" (or "every 2nd saved node" for nodes), chosen by the picture's size, by the budget (and how much the finer
  would read), or by the visitor.
- **The scale's ends are level 0's,** the least and the most of the chunks' `value_min` and `value_max` at level 0
  (`fieldRange(id, {level: 0})`), read from the index and not worked out, whichever level is drawn, over every epoch of
  every run shown, joined by a rule's epochs' own ends and by the recorded range of a quantity sampled from the field
  that colours the bodies: one scale. The scale's words say so. For a field with members the pair is every member's
  together (the data's answer 4).
- **The reader's budget, 256 MiB,** is counted over what one arm's field needs at the time shown at the level read: the
  bricks of its saved row (or two) for the box drawn, their masks, and the `present` mask's, by the bytes the manifest
  gives each resource. Each run has its own store, so a page with two arms holds at most 256 MiB of field in each, and
  one field is shown at a time. Where a level would need more, a coarser level is read and the legend says so, with the
  bytes the finer would read; never part of the box as if whole. A read the reader refuses (`over_budget`, or failed) is
  drawn as no value with its reason, never as loading without end. The store keeps up to the budget while a field is
  shown and goes back to its own when none is. **Rows no longer needed are let go:** before the reader is asked for another want's rows, it is told to keep only what that want needs (`releaseField` with `keep`), and the store lets go of the least lately used past the budget, so that what is held stays flat over a long play (a row of the browser check plays the fixture three times and holds the reader's kept set to one want's).
- **A late read is never painted.** A read asked for one time and ended after the playhead moved on paints nothing: the
  read only says that it ended, and the view places the playhead's own time again, which draws its own rows where they are held and, where they are not, the picture drawn last said with its time, or
  the look of loading (18.9). A change of level, of member, of field or of run makes a new
  key or a new guest.
- **A probe** on a slice or a level surface gives what `run.field` answers at level 0, whichever level is drawn: the
  value with its unit and in full, the place in the field's frame, the cell (or the node, or the eight nodes blended),
  the saved time, the time it is held from or the two it is blended between, the level read, the origin; or no value
  and the reader's reason. While level 0's brick is on its way, the coarsest level the reader holds that has a value there is given, said to be the packager's mean, and the brick is asked for; the panel is said again once it is read. A row its run's whole check has not held gives no
  value at any level: the panel says "Being checked", and is said again as the check holds more.
- **An epoch on a grid among epochs by rules:** `boxOf`, `levelOf`, `ruleEnds` and the legend serve both; in the run that
  changes from a rule to a grid each is drawn in its time, the timeline marks the change, and the card and the legend
  say which is drawn.
- **With what was built before:** under a population and under entities, the bodies coloured by a quantity sampled from
  the field on the one scale; a comparison's arms side by side, each in its own room, and in one space one run's field
  at a time; a field in a frame of its own carried by its frame.
- **The field along a chosen body's path.** Where the run records what the body met, that is charted on the workbench,
  as recorded. Where it does not, the viewer works it out: at each of the field's saved times, the field's value at
  level 0 at the body's recorded place then (`run.field`), nothing between saved times; charted on the card under the
  field, apart from every recorded series, said to be "Worked out by the viewer, not recorded", and reading no more than
  the reader's budget: where the bricks its places need would pass it, it stops there and says from which time. It
  waits for the run's whole check to hold each saved time's row, and charts nothing of a run the check refused.

**The address's words** (after `field=<id>`, each only where it is not the view's own): `drawn=` takes `volume` beside
`slice` and `level` (`drawn=slice+volume`); `opacity=<number>` (with a volume: the picture's own opacity for each length
unit of the line of sight, above 0); `factor=<1|2|4|8|16|32|64>` (the level read, by its factor; none: chosen by size and
budget); `member=<member id>` (the member drawn of a field that lists members; none: its first); `along=<entity id>` (the
body whose path the field is charted along, worked out by the viewer). A rule's reading is as it was.

**What the view never draws, held by checks** (`tests/spatial_view.test.mjs`, "a field given on a grid", and the browser
check's rows that begin "grids:"), each with a fault planted that the check must catch:

| Never drawn | Held by | The fault planted |
| --- | --- | --- |
| `cell` values blended | Two places in one cell, 4 nm either side of its middle: one pixel, its value's; the view's rule gives the reader's value at every cell's middle and between | The shader's rule for linear nodes given to cells |
| `sample_only` nodes blended | 8 nm either side of a node, its value's colour, on a scale of 2 to 14 set by hand | The same rule given to nodes known at their node only |
| A texture's filter blending | The filter set to the card's linear changes no pixel: every value is read by its index | (none can be: the filter is not read; the rule that could blend is the row above's) |
| A value between saved times against the policy, or past `max_gap_s` | Between two saved times 0.25 s apart, linear: each pixel the reader's own blend; with a largest gap of 0.2 s, the look of no value and the reader's `gap`; kept at its saved samples, the earlier saved values, the legend saying their time | The earlier saved time held past the gap; the next saved time's values drawn for a field kept at its samples |
| A coarser level shown without its words | At level 1 each pixel the reader's value at level 1, and the legend and the card say the packager's mean | Level 1 drawn and said to be level 0 |
| A volume's opacity said as an amount | The legend's and the card's words of the opacity: the picture's own, no amount | The legend's words made an amount in uM |
| A value where `present` or the mask is 0, or outside the grid | The look of no value at every place the reader gives none (not present, masked); 6 nm past the grid's face, what stands there without the field | Every place given to the card as valid; the slice laid 20 nm past the grid's face |
| A late read painted | The playhead sent to a time whose rows are not held and at once back: once every read has ended, the picture is the playhead's, each pixel the reader's | A read painted when it ends, at the time it was asked for |
| The scale's ends taken from the level drawn | With level 1 drawn, the ends are level 0's least and most, which differ from level 1's | `fieldRange` read at the level drawn |
| Rows held that are no longer needed | Played three times through, the reader keeps one want's rows, and the store holds no more on the third time than the first | Nothing let go |
| A field's row drawn before its run's whole check has held it | The rows 15.1 to 15.5: the look of loading, said "being checked", until the check holds the row; the probe and the path likewise | The check's `held` said true |
| A run said sound while its check runs | The row 15.1: the card's line "being checked", never "no problem was said" | The card's words those of a check that ended |
| A late check painting | The row 15.6: a check let go stops without making the card or placing the picture again, and its rows count for nothing | Its rows drawn; every check taken as the arms' |

**What it costs: measured, 9 December 2026**

Taken by the lane's lead in a window when no builder was working, by the lane's scratch script (`measure-grid.sh`), at
revision `090400216` with nothing uncommitted: twelve runs, in none of which another's pinned process stood on the
measuring processors or another browser on the card at its start or its end (the machine's load was 15 to 30 from jobs
on other processors). With `tools/measure_spatial.mjs` (section 6) with `--grid` and `--field`, each run one browser on
processors 14 and 30 (`CELLS_BROWSER_CPU`), the tool on 14, 15, 30 and 31, a window of 1440 by 900, on the graphics card
(the page reported the L4 through Vulkan in every run). Four earlier chains were void (two other builders' work pinned
to the measuring processors, a load generator, a 256 package with no value between its saved times) and are not given.

The packages: the fixture `field-grid` (10 by 7 by 5 cells, five saved times 1/4 s apart, packed with bricks of 4
cells, three levels), three openings, 20 seeks and plays each; and the maker's `--grid` at 128 an axis with nine
saved times (1/8 s apart; two levels, the packager's bricks of 64) and at 256 with four (1/3 s apart; three levels),
three openings, 20 or 10 seeks and plays each. The maker's `--grid` writes no shape, and a run with no shape offers no
field (section 12), so each was measured with one sphere added for context; and it gives a largest gap of 0.25 s
whatever the saved times, so that at four saved times 1/3 s apart the 256 grid has no value between them; it was
measured with a largest gap of 0.5 s. Both changes are of the measuring copies alone, made in scratch, and change
nothing that is read of the field.

| | Level read: box on the card | What it needs at a saved time (resources, bytes) | On the card (and its copy on the processor), each saved row | First picture (fetched while opening) | Seek that fetches / that does not, median | Between frames while playing, median (95 in 100 under) | New states a play, longest stretch without one | A still frame, median | Held by the reader after the seeks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fixture, slice | 0: 10 by 7 by 1 | 2, 2.1 KiB | 280 B | 1.86 s (12 files, 83 KiB) | 29 ms / 18 ms | 19 ms (31) | 51, 32 ms | 4.8 ms | 10 KiB |
| Fixture, level surface | 0: 10 by 7 by 5 | 2, 2.1 KiB | 1.4 KiB | 2.14 s | 28 ms / 18 ms | 19 ms (23) | 51, 30 ms | 5.4 ms | 10 KiB |
| Fixture, volume | 0: 10 by 7 by 5 | 2, 2.1 KiB | 1.4 KiB | 1.80 s | 28 ms / 18 ms | 19 ms (22) | 53, 28 ms | 5.3 ms | 10 KiB |
| 128, slice | 0: 128 by 128 by 1 | 2, 6 MiB | 64 KiB | 2.33 s (7 files, 6 MiB) | 107 ms / 19 ms | 18 ms (26) | 54, 32 ms | 7.8 ms | 38 MiB |
| 128, level surface | 0: 128 cubed | 3, 10 MiB | 8 MiB | 2.50 s (10 MiB) | 306 ms / 148 ms | 108 ms (169) | 8, 159 ms | 7.6 ms | 74 MiB |
| 128, volume | 0: 128 cubed | 3, 10 MiB | 8 MiB | 2.41 s (10 MiB) | 310 ms / 138 ms | 143 ms (221) | 8, 149 ms | 8.3 ms | 74 MiB |
| 128, volume at level 1 | 1: 64 cubed | 1, 1.3 MiB | 1 MiB | 2.11 s (1.3 MiB) | 106 ms / 26 ms | 17 ms (31) | 51, 36 ms | 8.7 ms | 11 MiB |
| 256, slice | 0: 256 by 256 by 1 | 5, 32 MiB | 256 KiB | 2.80 s (10 files, 32 MiB) | 326 ms / 19 ms | 19 ms (43) | 38, 53 ms | 8.1 ms | 80 MiB |
| 256, level surface | 0: 256 cubed | 17, 80 MiB | 64 MiB | 4.94 s (22 files, 80 MiB) | 1.58 s / 15 ms | 55 ms (102) | 7, 729 ms | 8.0 ms | 252 MiB |
| 256, volume | 0: 256 cubed | 17, 80 MiB | 64 MiB | 3.94 s (80 MiB) | 1.47 s / 16 ms | 72 ms (129) | 4, 687 ms | 7.7 ms | 252 MiB |
| 256, volume at level 1 | 1: 128 cubed | 3, 10 MiB | 8 MiB | 2.45 s (10 MiB) | 373 ms / 22 ms | 18 ms (57) | 42, 81 ms | 8.1 ms | 40 MiB |
| 256, volume at level 2 | 2: 64 cubed | 1, 1.3 MiB | 1 MiB | 2.11 s (1.4 MiB) | 123 ms / 20 ms | 17 ms (23) | 54, 41 ms | 8.4 ms | 5 MiB |

Between two saved times the card holds two rows (twice the column "on the card"). The level read by the picture's size
was level 0 in each run that did not ask for one: a 1440 by 900 window draws every grid here at about one value a pixel
or more. No run went over the budget, and no page error was seen.

- **Where playing stops being smooth, and why.** A frame between the same two saved times costs the draw alone: 17 to 19
  ms between frames for every slice and for a box of 64 cubed (128 at level 1, 256 at level 2), with 51 to 54 new states
  in a play. What costs is each new pair of saved times: at 128 cubed at level 0 the view read the new row whole for the
  box and gave it to the card (8 MiB), and the level surface played at 108 ms between frames and the volume at 143 ms,
  8 states a play; at 256 cubed at level 0 (64 MiB a row, its bricks fetched, 80 MiB) 4 to 7 states a play, a new one
  every 690 to 730 ms, and a seek that fetches takes 1.5 s. So a box of 256 an axis plays at level 1 (128 cubed: 18 ms,
  42 states) or 2, and seeks at level 0; the view's own choice by size reads level 0 in this window, and the visitor's
  "Level read" plays it. These were taken before the view wrote each row into the card's own array (`fieldRow`, below):
  the 64-bit box and its copy to 32 bits these runs made at each new pair are gone since.
- **The next rows are read ahead of the playhead** (`src/lenses/spatial_field_ahead.js`, 1 January 2027): while the run
  plays, the saved times it reaches within 1.5 s of the screen's clock, and the next two at least, four files at a time
  (one while the run's check is under way), never more than 16 MiB on their way nor than is left of the page's budget;
  at rest, the two saved times either side. A seek makes the list anew. None is asked for while a file waits on the
  server's word (18.10).
- **What would move it further**, not built: the level chosen by size counting a play's cadence as well as the pixels.
- **A probe** on a slice or a level surface took a median of 0.1 to 2.0 ms where level 0's bricks were held (the reader's
  call, and for the level surface the march on the processor), in each run with presses that met the field; none was
  asked where they were not held. Nothing is probed in a volume: no press of the 40 met one.
- **Not measured:** a grid in a frame of its own; two arms each with a large grid; a field with members at 128 or more;
  anything in software; a laptop's card.

**What the view asked of the reader, now its own calls** (revision 2.0, the round of an exchange and every body's
trail; section 16 says what else changed with them). The data's builder built each, and the view's workarounds went:

- **The saved rows and the weight between them:** `run.fieldRows(fieldId, time, side)`, in place of the reader's own
  grid (`run.grids`, its `when`, its `entries` and `track`).
- **A saved row in 32 bits, into the view's buffer:** `run.fieldRow(fieldId, segment, row, { level, box, member, into,
  none })`, which writes each row into the texture's own `Float32Array` (`GridSource.readRow`), sized first from
  `fieldLevels` and the box; `fieldBox`'s 64-bit box and the copy to 32 bits are gone.
- **A read that a newer want cancels:** `prepareField`'s `signal`. The view keeps one read in flight; a newer want stops it
  (nothing it reads late is kept) and is read once it has stopped. A cancelled read is not kept as the last read, so
  that its time, asked for again, is read again and never said to have no value.
- **The levels, and what the budget counts:** `run.fieldLevels(fieldId)` (the factors and each level's shape) and
  `fieldNeeds`' `total`.
- **Keep one want:** `run.releaseField(fieldId, { keep })`, with the new want's resources, before its read, never while a
  read is in flight.
- **The field's saved times:** `run.fieldTimes(fieldId)`, for the field along a body's path; the origin of the field's
  samples is read from the package's declaration of its track.
- **What the reader keeps, for a check:** `run.fieldHeld(fieldId)`; and **a slow read:** `store.delay`, in place of
  patching the store's `read` in the page.

## 15. How a part is modelled, shown from what a package carries

Built on 9 December 2026 on the branch `spatial-replay-20-part-card`, made from the lane's integration branch
`spatial-replay-20` at `ab7c99d46`, and not promoted: the view's side of `MODELLED_PARTS.md` that needs no change to the
contract ("How the view would draw it", "What the view must never draw", "A component with nothing to press"). It reads
what a package carries today: each view's `detail.physical_approximation` and the manifest's `provenance.source`, as
the reader keeps them (`run.view`, `pkg.manifest`). It reads none of the fields the proposal adds (`pieces`,
`parameters`, `label`, `reads`, `sets`), and changes nothing in the contract, the reader or the validators. Section 17.3
reads them, on the reader's calls.

**Where each thing lives.**

| What | Where |
| --- | --- |
| A run's physical approximations, those that apply to a part and why, every field of an entry under its own name, what an entry marks, two arms' entries of one id, the list of what the runs model, the source of the run, the card's elements and the places kept for what comes | `src/lenses/spatial_modelled.js` |
| The outline of what can be pressed: a hull of its own shape for each mesh outlined, kept with the mesh | `src/lenses/spatial_outline.js` (`Outline`) |
| Each part's card led by how it is modelled (`modelledPart`), then how it was recorded and drawn, its state, and what is drawn for context; an entry's own card (`PickedEntry`); the list of parts with what each run models | `src/lenses/spatial_inspector.js` |
| The lens's side: what is under the pointer and what is chosen outlined (`setHover`, `outlined`), a body's charts and its neighbours (`partTools`), the next and the one before (`step`, the page's ] and [), the address's `select`, `time` and `side` | `src/lenses/spatial.js` |
| The list of what the runs model and the source of the run, on the run's card | `src/lenses/spatial_card.js` (`modelledControl`) |
| How the quantity that colours is modelled, a press in the legend's scale; and of a chart's series, on the workbench | `src/lenses/spatial_legend.js`, `src/lenses/spatial_workbench.js` |
| A lead the panel draws before its facts; a press at the end of a scale's words that chooses | `src/ui/panel.js`, `src/ui/legend.js` |
| The packages its checks read (five made from `driven-shaft`; 32 rods, `rods-many`), its rows of the browser check, the outline's measures (`--outline`) | `tools/lib/spatial_modelled_packages.mjs`, `tools/lib/spatial_test_packages.py`, `tools/lib/spatial_modelled_rows.mjs`, `tools/measure_spatial.mjs` |

**A part's card.** A press on a part (an entity, a member of a population, a face, a point of a curve) opens its card.
It leads with how the part is modelled, as the run says it:

- **An illustration first.** Where the part is drawn as one (a shape the run declares an illustration, a frame drawn
  for context, a model of the viewer's own), the card says so before anything else.
- **"How it is modelled":** each entry of the run's physical approximations that applies to the part (to the whole run,
  to the entity, to one of its tracks or to one of its shapes), by its id, with why it applies ("It speaks of the whole
  run", "It speaks of its tracks …"), and every field the entry gives, under its own name and as the run wrote it: What
  it says (`says`), The model (`model`), Its equations (`equations`), What is resolved, What is eliminated, Its
  assumptions (each a list, one line an item), What it holds for (`validity`) and Its evidence (`evidence`). Where no
  entry applies: "The package states nothing of how <part> is modelled." Where today's inspector put three of them in
  one sentence, every field now stands under its name.
- Then the facts as before, in this order: the run and its time; what the part is; how it was recorded and how it is
  drawn (the run's other two declarations, as today); how the view draws it; its state at the time shown, each value
  saved or interpolated, as today; its life; and what of it is drawn for context, last.
- **A body's charts and its neighbours.** An entity's card offers what a member's offers: "Chart its <quantity>" for
  each of its quantities, on the workbench; "Chart everything saved of it" where it has more than one; and, where a
  line chart on the workbench charts that quantity of other bodies, "Add <body> to the chart of <quantity>", each
  series named by its body. "The one before" and "The next" go to the bodies of the same type in its run, in the run's
  order and round its ends, and so do ] and [ (or Page Down and Page Up) on the picture; where the one chosen is kept in
  the middle, the next is. A run of 32 like bodies, each with its parts, is how these are held (`rods-many`). Its rods
  are drawn by their own recorded shapes: a model of the viewer's binds one posed body a run by its convention
  (`src/bodies/binding.js`), and refuses a run of 32 ("32 of its entities are each moved by a recorded pose …, and the
  convention binds one body and cannot tell which"). A body's card charts a quantity that lists members one member at a time: the member chosen, as the workbench starts a series of one (section 16, `memberFor`).

**An entry's card.** A press on an entry's id opens its own card: `spatial-entry:<run>:<entry>`, and `@<entity>` where it
was opened from a part, which the card names and is a press away. It says what the entry applies to in words and
counts, marks it in the scene (the outline of each part it names, records or draws), or says that it speaks of the whole
run and marks nothing; each part it applies to is a press away. **In two runs,** the card sets each run's own entry of
that id side by side, each under its run's name: what each says, resolves, eliminates, and every other field it gives.
An entry one run alone states is that run's: the other's column says that it states none of that id, and nothing of
the first stands in its place. Nothing says which is the better.

**Three ways to a component with no shape.** From the body it belongs to: its card lists every entry that applies to it.
From what it gives: where the quantity that colours is one an entry applies to, the words under the legend's scale end in "How
it is modelled", a press on which opens the first run's entry of it (its card sets the runs side by side), there so that
the legend takes no more room; a chart's series on the workbench says "How it is modelled" beside its name; and the list of parts has a section of what each run models, each entry a press away. From the list of what the
run models, on the run's card: each entry by its `label`, else its id, with what it applies to in words and counts
in each run shown. **A press on an event's mark on the timeline** goes to its time, as it does on every replay's timeline: a view that took that press over would turn the timeline into a strip of stages (its dots in place of ticks, `src/ui/timeline.js`). Built since (section 18): the event's own line on the run's card offers "How it is modelled" where an entry models what the event names, which changes nothing of the timeline.

**The source of the run,** on the run's card, where the manifest's `provenance.source` has one of the recorder's three
forms, and nothing for anything else: "Made from a frozen snapshot of revision <the first twelve of its forty>,
“<its name>”, with no change of its own" (or "with changes of its own, named by their digest"); "Made from a checkout,
with no frozen snapshot: the engine's source is not named. The package says: …"; "Made by <name> at revision
<revision>, which ran no Cells engine, with (no) changes of its own. It says: …". Each form is held to the keys and the
forms the recorder writes (`src/cells/records/spatial_replay.py`, `source_statement`).

**The outline.** What the pointer is over, what is chosen, and what a chosen entry applies to are outlined: a hull of
each mesh that draws it, made the first time that mesh is outlined and kept, its own geometry drawn by its back faces in
the page's ink, pushed out along its normals by 2.5 pixels on the screen. An entity's shapes are instances of the
scene's forms: the hull holds those instances' matrices, copied from the form's own after each placing. A member of a
population is drawn by its population's rows: its hull is its form placed by its own row, found by its number after
each placing (as a flat mark it is outlined at its place all the same). A body model's parts are meshes of their own.
Only a mesh the page's press would choose the part by is looked at, by its own press's answer, so that what cannot be
pressed never lights; a see-through volume, a field's slice and anything a press passes through are never outlined.
With touch, a press chooses, and what is chosen is outlined. Not outlined: a face of a sheet and a point of a curve,
whose press needs the face or the place pressed (they are chosen and their cards open as before; a sheet's or a curve's
own entity is outlined whole); and a population drawn only as flat marks, which has no form to outline.

**The places kept for what came are filled (section 17.3).**

- **The pieces resolved in the viewer's own library.** A piece's id (`pieces[].id`) looked up, as it is written, in the
  Laws library's index of laws, kinds, models and operators: one it holds shown by its label there, with what it
  declares, a press away from its card in the Laws library and its place on the Engine map; one it does not hold shown as
  its id, and said not to be held. Nothing is looked up from words (`model`, `says`).
- **Whose words are whose, and at which revision.** Beside anything taken from the library, that it is the library's, and the revision of the engine's declarations it was read from (its stamp, not the page's build: 17.3); beside the run's, what the run names as its source (the words above).
- **The way back to the same paused moment.** The address already holds the run, the time, its side and the part or the
  entry chosen (`package`, `time`, `side`, `select`); a visit to the library from a piece keeps that address, so that the
  browser's back returns to the same card at the same time.

**The address's words.** `select=<the part or the entry chosen>` (a part's id, or an entry's
`spatial-entry:<run>:<entry>[@<entity>]`) and `time=<seconds>`, with `side=before` where it was chosen just before an
event: the time is the one the part was chosen at. The page takes `side` up as it opens, as it takes `time`.

**What the view never draws, held by checks** (`tests/spatial_view.test.mjs`, "how a part is modelled", and the browser
check's rows that begin "modelled:"), each with a fault planted that the check must catch:

| Never drawn | Held by | The fault planted |
| --- | --- | --- |
| A link or a name made from words | The card has no anchor; each press opens the run's own entry, the next component the package states, or a piece the run names that the library holds (section 17.3); every field is the run's words as written | A model's words made a link on the card |
| A model said for a part no entry applies to | A part no entry applies to says the package states nothing of how it is modelled, and shows no entry | The run's first entry made to speak of the whole run |
| An illustration's shape opening a card that reads as a model of the run | A body drawn as an illustration says so before anything of how the run models it | The card's illustration words taken away |
| One arm's entry shown under the other arm's name | Each column of an entry's card is the run's own entry under the run's name, and the two differ where the runs do | The two runs' entries swapped under their names |
| What cannot be pressed lit | Each hull outlined is of a mesh whose own press chooses the part | Every mesh outlined |
| An outline left where its part was | Each hull's matrices are its instances' own after each placing | The outline not moved with the playhead |

**What it costs: measured, 9 December 2026.** Taken by the lane's lead by the lane's scratch script
(`part-card/measure-parts.sh`), at revision `11014720a` (this section's code, unchanged since `090400216`), with
`tools/measure_spatial.mjs --outline`, one browser on processors 14 and 30, the tool on 14, 15, 30 and 31, a window of
1440 by 900, on the graphics card (the L4 through Vulkan); the machine's load about 25 from other processors.

| | A still frame without / with the outline, median | Finding what to outline | Opening the part's card, median | First picture | Between frames while playing, with the outline, median (95 in 100 under) |
| --- | --- | --- | --- | --- | --- |
| 8 bodies (the fixture populations) | 5.10 / 4.75 ms | 1.50 ms | 26 ms | 1.70 s | 20 ms (36) |
| 2,000 members | 4.80 / 4.75 ms | 1.50 ms | 28 ms | 2.29 s | 21 ms (27) |
| 2<sup>19</sup> members | 27 / 25 ms | 8.70 ms | 26 ms | 3.60 s | 63 ms (110) |
| A large sheet of 65,536 cells | 16 / 15 ms | 24 ms | 53 ms | 2.65 s | 25 ms (57) |
| 32 rods, each with five turning parts: **void** | 21 / 31 ms | 16 ms | 532 ms | 9.89 s | 815 ms (1.18 s) |

The outline costs a still frame nothing that can be told from the spread of these runs. The run of 32 rods is void by
the script's own rule (two pinned processes of another builder stood on the measuring processors at its end, the load
rising from 25 to 41), and it is the one that mattered: a frame while playing 815 ms against 21 ms still. Its cause was found and mended in the view (section 16, "32 bodies with turning parts, played"); the lane's lead measured it again with section 16's script: 2.36 s to the first picture and 64 ms between frames while playing (section 16's table).

What it counts: a hull is made once for each mesh outlined (a form of the scene, a population's form,
a part of a body model) and kept while the view stands; a frame copies the matrices of the instances outlined (16
numbers each) or a member's row (11 numbers), and draws each hull once more, its fragments only where the hull stands out
past the shape. Finding what to outline asks each instance of each pickable form for its press's answer once, where the
pointer moves onto another part: at 2<sup>19</sup> members, a member is found by its population's rows, not by a press's
answer for each.

**What the view needed of the reader** (given by the reader with step 8 and read since section 17.3; the view's workarounds are gone):

- **The source of the run:** `pkg.source()` giving `{ form: "snapshot", git_revision, clean, patch_sha256,
  snapshot_manifest_sha256, snapshot_name }`, `{ form: "checkout", says }` or `{ form: "producer", name, revision, clean,
  patch_sha256, says }`, or null for anything else. The view reads it (`sourceWords`, `src/lenses/spatial_modelled.js`).
- **What applies to a part:** `run.modelledBy(entityId)` giving the entries of `detail.physical_approximation` that apply
  to it, to one of its tracks or to one of its shapes, each with which (`{ entry, run, entity, tracks, shapes }`), and `run.modelledEntry(id)`. The view reads them, with `run.physical()` (`entriesOf`, `applying`, `src/lenses/spatial_modelled.js`).
- **The parts of a type:** `run.entitiesOfType(type)` giving their ids in the run's order. The view reads it for the next body and a body's neighbours (`step`, `partTools`); every body's trail still walks `run.entities` for the bodies of a type (`bodiesLike`, `src/lenses/spatial_trails.js`).

## 16. Many bodies in a medium: what each took from a field, and every body's trail

Built on 9 December 2026 on the branch `spatial-replay-20-many-bodies-1`, made from the lane's integration branch
`spatial-replay-20` at `090400216` (an exchange between bodies and a field as data, and the reader's calls the view had
asked for, merged), and not promoted: an exchange drawn (`FIELDS.md`, "An exchange between bodies and a field", "How the
view would draw it", "What the view must never draw"), every body's trail at once, the view on the reader's own calls
(sections 13.1 and 14 say which), a body's card charting a quantity that lists members, and 32 bodies with turning parts
played at the run's speed. The view's capability list now holds `field_exchange@1` (in the lens's `DRAWS`): before, it
refused a package that requires it, in words. No row of the checks held that refusal (the browser check packed no
exchange, and no Node test opened one in the view), so none was turned.

**Where each thing lives.**

| What | Where |
| --- | --- |
| The exchanges a run declares that its reader reads; the stretch, whose, the member; the scale both arms share; a body's total and its rows; the card's and the legend's words (`ExchangeChoice`); one arm's marks (`ExchangeGuest`): the rows of the stretch, the reader's sums, one draw of the marks, its reads in one queue | `src/lenses/spatial_exchange.js` |
| Every body's trail (`TrailsChoice`, `CrowdTrails`): the bodies of the chosen body's kind, their places read by the reader's rule, one line buffer, the rows drawn by the shader | `src/lenses/spatial_trails.js` |
| The lens's side: `DRAWS`, the wait for an exchange's rows, `setExchange`, `setExchangeWay`, `setTrails`, the address's `exchange` and `trails`; a body's card's total, rows and member charts (`partTools`); a frame's sharpness read at saved samples (`sweptTurns`) | `src/lenses/spatial.js` |
| A guest lent to the scene by name (`setGuest`); every frame read at once, typed, into the scene's own buffers (`frameOf`, `readFrames`; section 18.3) | `src/lenses/spatial_scene.js` |
| "What moved", "Over", "Its length, s", "Whose", "Member" and what the marks show now; "Trails of its kind"; a table of many values written four times a second while playing, its rows on the screen alone | `src/lenses/spatial_card.js` |
| The marks' scale beside the field's (a second scale) | `src/lenses/spatial_legend.js`, `src/ui/legend.js` |
| Like swept forms made once, shared | `src/lenses/spatial_swept.js` |
| The address's `exchange=` and `trails=` | `src/ui/viewer.js` |
| The check's own 32 bodies side by side (`exchange-many`, and for measuring 256 and 2,000); the rows of the browser check; the measures (`--exchange`, `--trails`) | `tools/lib/spatial_test_packages.py`, `tools/lib/spatial_exchange_rows.mjs`, `tools/measure_spatial.mjs` |

**An exchange, drawn.** "What moved" on the run's card offers each exchange the runs declare and their reader reads.
Chosen, its marks stand on the cells (or the nodes) the reader names for the stretch: `run.exchangeCells(track, from,
to, { entity, member })`, the sums of the saved rows whose times lie in (from, to], signed as recorded. **Over** is "The
whole run so far" or "The last stretch before the playhead", of the length set on the card (a quarter of the run unless
set). **Whose** is every body together (the reader adds across bodies only then) or one body, "its own share" (each body
listed where there are 64 or fewer; else the one chosen). **Member** chooses a member of a field that lists members. The
card says what is drawn now ("what every body together took and gave over (0, 0.75] s, its saved rows from 0 s to 0.75
s: 506 cells marked") or why nothing is.

- **One draw however many cells.** The marks are one `InstancedMesh` of boxes, each a share of its cell (0.62; a third since 19.12), flat, in
  the colour of its sum; its two buffers are written only where the stretch's rows, whose, the member or the scale
  change. A frame between the same rows searches the saved times (about twenty steps) and asks the reader nothing. The
  exchange's saved times are read once, as the charts read a stream's (`exchangeTimes`, below).
- **Exactly the cells the reader names:** none added, none dropped; a cell whose sum is 0 has a mark in the scale's
  middle. A slot not used, whose amount is 0, is never named, and has none.
- **The scale:** two hues about a neutral middle at zero, in the amount's own unit, its ends' words "(taken)" and
  "(given)" as the track's `positive` says; as far each way as the largest sum of one cell over the whole run, for what
  is shown, in every arm, read once for each choice and kept as play goes on. A stretch's sum past it is drawn at its
  end's colour, and the legend says how many there are. With the field drawn under the marks (slice, volume or level
  surface), the legend holds the field's scale and the marks' own beneath it.
- **Read and awaited as a grid's rows are:** what the stretch needs is asked of the reader (`exchangeNeeds`, read by
  `prepareExchange` within the budget, its `signal` cancelling a read a newer want replaced), and the page is not at rest meanwhile; since 18.9 nothing waits for it, and the marks stand down, said "being read",
  while the bodies are placed. Every read of one exchange in one run goes through one queue (`serial`): the marks', the scale's and a
  body's rows', so that none lets go of what another is reading. A read that ends after the playhead moved on paints
  nothing: the playhead's own stretch is placed again. An exchange's rows are not held back for the run's whole check:
  the reader says which rows of a field its check holds (`fieldRowsHeld`) and nothing of an exchange's, whose rows are
  held to their digest and finiteness as they are read, as every array's; a run the check refuses takes its marks and
  its trails down with the rest of its picture (section 18.2).
- **A stretch over two of the field's grids** has no answer from the reader (`epochs`), and the card says so: "The
  stretch holds saved rows of two of the field's grids, whose cells are numbered apart: no mark is drawn over it."
- **In a comparison's arms** each arm's marks are drawn in its own room, the scale shared; in one space they share the
  picture as the runs' places share the world. A run that does not record the exchange has no marks, and its arm's words
  say nothing of it.
- **On a body's card** (an entity of the exchange, or a member of its population), under "What it took and gave": "Over
  the whole run so far: 0.12 amol taken from the field (its own share, the reader's total of 7 saved rows: 0.12 amol,
  positive taken from the field)", said again in place where the stretch's rows change; and a chart of each saved row's
  own amount at its saved time (the reader's total over the stretch from the row before), as marks, never joined and
  never spread between rows, none at a segment's first row or outside the body's life. A row that moved nothing is a mark at 0; a row the body's mask leaves out has no mark (the reader's `rows_read`,
  section 18.3).

**Every body's trail at once.** With a body chosen, "Trails of its kind" draws the paths of every body of its type (or
every member of its population) together, in one draw: "The last 0.25 s" (the exchange's stretch's length), "So far" or
"The whole run". Every rule of section 10 holds for each: its saved places only (the reader's `readPlaces`, a member's by
`memberRows` and `lifeOf`), joined straight only within its body's unbroken stretches (`stretchesOf`: never across a gap,
a masked place, a part not alive or a segment's edge), nothing smoothed. Each place carries its row: the card draws only
the pairs whose two rows lie in the trail, so a frame sets two numbers and writes no buffer. The chosen body's trail is
drawn again in full over the others' (at 0.42 of their opacity). Coloured by the quantity that colours the view where it
is one number of each body, each stretch in the colour of the value at the saved place it ends at, on the shared scale,
read row by row (`entitiesAt`, every body's at once). The card says how many bodies and places, and what they hold on
the card: about 27 bytes a place (12 for its point, 3 for its colour, 4 for its row, 8 for the pair that joins it): 32
bodies of 9 saved places 6.8 KiB; 256 bodies of 1,000 saved places 6.6 MiB; 2,000 bodies of 1,000 places 51 MiB, and
of 100 places 5.1 MiB. A body saved on another stream than the first's is not drawn among them, and the card says how
many.

**A body's card charts a quantity that lists members:** "Chart its <quantity>: <member>", the member chosen, as the
workbench starts a series of one (`memberFor`).

**32 bodies with turning parts, played.** The lane's measure of 32 rods, each with five turning parts (section 15): 815
ms between frames while playing against 21 ms still, the card 532 ms, the first picture 9.89 s (void by its load, the
cause the view's). Counted, not timed, in Node and in the page's own profile at 1, 8 and 32 rods:

- **Each part's frame composed from the world down again.** The reader's `frame` reads a frame's parent again for each
  frame it carries: a body's pose was read once for itself and once for each of its five parts, 192 poses and 544 frames
  a frame. The scene then composed a turning part's frame from its parent as the same placing found it (`composed`: the
  phase about its mount by the contract's own rule, `phaseAttachment`): 32 poses and 64 frames a frame. Since section 18 it reads every frame at once (`framesAt`), and since 18.16 the frames it places alone (the
  scene's list, made once): one read a frame, and no pose or frame asked alone.
- **Each turning frame's sharpness read at eight even steps** of every drawn frame's stretch (`sharpen`), 9 readings of
  each of 160 angles a frame: 1,440, and the part then read once more to be placed. Now its angle is read at the saved
  samples inside the stretch and its end (`sweptTurns`, the reader's `nextTime`; exact for a phase blended between its
  samples, and a reversal at a saved sample is never lost), the stretch's start kept from the frame before, and the part placed by that reading (since section 18 by the reader's one read of the frames placed, 18.16): at most 2 readings of each angle a frame (320 at 32 rods, 1,600 before; the reader's `valuesAt`
  352 a frame, 1,792 before). The readings of one frame are a fixed few (at most four), and the stretch's end is read
  at once once the angle swept reaches what draws the part as its swept form alone: else a slow frame, whose stretch
  holds many saved samples, read more, and made the next slower still.
- **Each turning part's swept form made in the frame it is first shown:** all 160 when play starts (a first frame of
  1.9 s in Node). Bodies of revolution of the same outlines now share one made once (`SHARED`), each with its own colour
  and look, and rings of one size one torus: one body of revolution for the 160 parts here, and a first playing frame
  of a quarter of a second.
- **The card's table of values written at every frame,** one value for each of the 160 parts' angles, each number by a
  formatter made anew (`toLocaleString` with options): in the 8 rods' profile, 0.24 s of 4 s in that formatter. Numbers
  are now written by one formatter (`number`), and a table of more than 16 values is written at most four times a second
  while the run plays, as its lists of members were, and then only its rows on the screen, a row that comes onto the
  screen as it comes (18.11); paused, every row at once.
- **The page's layout read after the card was written:** the labels keep clear of the page's panels (`blockedRects`),
  read after the view wrote its card at each frame, so that each read laid the whole page out again: 0.17 s of 4 s at 8
  rods, about 100 ms a frame at 32. The panels are now read at the frame's start, before anything is written
  (`src/ui/viewer.js`).

What a frame asks of the reader is held by a Node test (32 poses, 64 frames, at most 2 readings of each angle; like
swept forms made once), and a row of the browser check counts, over 30 playing frames of `rods-many`, the geometries
made (none), the card's writes and the layout's reads. The lane's lead took the frame's time on the card again (`many-bodies-1/measure.sh`, its run `rods-32`): 64 ms between frames while playing, in the table below.

**What is left, with void timings** (the machine shared with three other builders' browsers and the lane's whole check;
the shares stand, the milliseconds do not): a play of 32 rods, warmed by a play before it, in the page: the view's
`show` about a third of a frame (its phases' readings and its scene's placing, the reader's calls each making its own
objects), the draw about a third (866,307 triangles in a still frame: the rods' and their parts' own forms, two arms of
192 entities; and while playing 320 swept bodies and 320 rings more, each a draw of its own, see-through, sorted), and
the page's own style and layout the rest. Mended since (section 17.2): the swept forms, drawn in a few draws (`SweptBatch`). Not mended here: the reader's per-call objects (below).

**What the reader still makes at every call:** `RunView.sample`, `frame`, `pose` and `valuesAt` each make several
objects for one entity's value (an array of its numbers, the rows' objects, the answer); at 32 bodies of five parts a frame asked for 32 poses, 64 frames and up to 320 samples. The reader now gives every
frame of a run at a time, typed (`framesAt`, and every phase, `phasesAt`), and the scene reads the first (section 18.3): a frame of 32 bodies by their models asks for one read of every frame (since 18.16, of the frames the scene places)
and up to 320 samples, the lens's sharpness.

**The address's words.** `exchange=<track id>`, with `;last=<seconds>` (the last stretch before the playhead, of that
length; none: the whole run so far), `;whose=<entity or member id>` (one body's own share; none: every body together)
and `;member=<member id>` (none: its first). `trails=<last|sofar|whole>@<entity or member id>` (the body whose kind is
drawn).

**What the view never draws, held by checks** (`tests/spatial_view.test.mjs`, "an exchange drawn" and "32 bodies with
five turning parts", and the browser check's rows that begin "exchanges:", "trails:" and "rods:"), each with a fault
planted that the check must catch:

| Never drawn | Held by | The fault planted |
| --- | --- | --- |
| An amount drawn between two saved rows, or spread over the time between them | At 0.8 s, between the rows at 0.75 and 0.875 s, each mark the reader's sum of the rows saved so far, and nothing asked of the reader as the playhead moves between them | The marks scaled by the share of the interval elapsed |
| A mark on a cell from a slot not used | No mark at cell 128, which body-1's unused slots name with 0 | Cell 128 added to the reader's answer |
| One body's marks holding another body's share | Body-1's mark on cell 186 is its own share, which differs from every body's | Every body's sums drawn for one body |
| Every body's marks said to be one body's | The card says "every body together" | The words of one body's share given to every body's marks |
| The sign turned against `positive` | An exchange positive to the field: each node's mark on the side the legend calls given | Every amount's sign turned |
| A mark taken from the field's values | Drawing the marks reads nothing of the field | The marks' reading asking the field for its rows |
| A trail joined across a gap, a masked place or a segment's edge | Body-5's trail joined only within its stretches; body-7's from its birth | Every body's places joined as one stretch |
| A late read painted | Every read slowed by the store's hook; the playhead sent to another stretch and at once back: the marks are the playhead's own | A read's stretch drawn when it ends |

**What it costs: measured, 9 December 2026.** Taken by the lane's lead by the lane's scratch script
(`many-bodies-1/measure.sh`) at revision `1cfab0f4c`, the machine nearly idle (a load of about 2; the two processes the
script counted on the measuring processors are the lane's two local viewer servers, which stand idle there, so the runs
stand), with `tools/measure_spatial.mjs` (`--exchange`, `--trails`, `--outline`), one browser on processors 14 and 30,
a window of 1440 by 900, on the graphics card (the L4 through Vulkan). The marks were opened at the run's start, whose
stretch holds only masked first rows, so no cell is marked in the picture they were first drawn in; they are drawn as
play moves on.

| | Drawn at the opening | On the card | First picture, median | Between frames while playing, median (95 in 100 under) | A still frame, median | A change of the stretch, median |
| --- | --- | --- | --- | --- | --- | --- |
| Marks, 32 bodies, every body | none yet | 4.8 KiB | 1.86 s | 17 ms (19) | 4.2 ms | 47 ms |
| Marks, 32 bodies, one body | none yet | 4.8 KiB | 1.91 s | 17 ms (20) | 3.9 ms | 48 ms |
| Marks, 32 bodies, the field's slice under them | none yet | 4.8 KiB | 1.97 s | 17 ms (20) | 4.5 ms | 45 ms |
| Marks, 2<sup>15</sup> bodies, every body | none yet | 4.8 KiB | 2.97 s | 18 ms (240) | 2.7 ms | 48 ms |
| Marks, 2<sup>15</sup> bodies, one body | none yet | 4.8 KiB | 2.63 s | 17 ms (18) | 2.9 ms | 51 ms |
| Trails of the last stretch, 32 bodies | 288 places, 187 pairs | 6.8 KiB | 1.80 s | 17 ms (19) | 4.4 ms | - |
| Trails of the last stretch, 256 bodies | 2,304 places, 1,531 pairs | 55 KiB | 1.93 s | 17 ms (24) | 4.3 ms | - |
| Trails of the last stretch, 2,000 bodies | 18,000 places, 11,995 pairs | 428 KiB | 3.19 s | 66 ms (80) | 5.8 ms | - |
| Trails of the whole run, 2,000 bodies | 18,000 places, 11,995 pairs | 428 KiB | 3.88 s | 65 ms (78) | 5.5 ms | - |
| 32 rods, each with five turning parts | - | - | 2.36 s | 64 ms (80) | 7.4 ms | - |

The marks play at the card's own cadence at 32 bodies and at 2<sup>15</sup>, but for a new stretch every body's sums at
2<sup>15</sup> take a frame of about a quarter of a second (the 95 in 100); a change of the stretch is drawn in about 50
ms. Trails of 2,000 bodies cost about 65 ms a frame, the page's own reading of 2,000 bodies' places for the colour and
the trail rows. 32 rods with five turning parts each, from 815 ms between frames (void) before this section's mends to
64 ms, and the first picture from 9.9 s to 2.4 s: still twice a frame of the run's speed (section 17 goes on).

**What the view needs of the reader** (with the view's workarounds kept until then):

- **An exchange's saved times:** `run.exchangeTimes(trackId)` giving `{ times: Float64Array, segments: [{ segment, rows,
  leftLimit }] }`, as `fieldTimes` gives a field's. Now the view reads the stream's segments and the charts' times
  (`exchangeTimes` in `spatial_exchange.js`).
- **A body's own amount at each saved row, with its mask:** given as `exchangeTotals`' `read` and `rows_read`
  (`FIELDS.md`, the scale round's "Built"); the view still asks it over each row's own stretch, and a masked row is no
  mark and a row that moved nothing a mark at 0 (section 18.3). One call giving every row at once would read the
  stretch once.
- **Keep one stretch:** the reader gives `run.releaseExchange(trackId, { budget })`, which lets go of what an exchange's reads asked to keep, back to the store's own budget, with no `keep`; the view calls it before each read, never while one is in flight (`src/lenses/spatial_exchange.js`).
- **Every turning frame at a time, typed:** given (`framesAt`) and read by the scene (section 18.3).
- **`pkg.source()`, `run.modelledBy`, `run.modelledEntry`, `run.entitiesOfType`** (section 15): given by the reader and read by the view (section 17.3); every body's trail alone still walks `run.entities` for the bodies of a type (`bodiesLike`, `src/lenses/spatial_trails.js`).

## 17. Many bodies in a medium: each drawn by its model, at the run's speed, and a part's laws

Built on 9 December 2026 on the branch `spatial-replay-20-many-bodies-2`, made from the lane's integration branch
`spatial-replay-20` at `24a89781c` (step 8 as data merged: `body_models` in the contract, what models a part, the
reader's calls for both, and the fixture of the whole picture, `bodies-in-medium`), and not promoted: each body drawn by
the model its package names (17.1), 32 bodies with turning parts at the run's speed (17.2), a part's card with its
pieces resolved in the viewer's own library, its numbers as it ran and what a component reads and sets (17.3), and the
whole picture as one address (17.4). Nothing changes in the contract, the reader or the validators. Brought level on
10 December 2026 on the branch `spatial-replay-20-many-bodies-3`, made from `spatial-replay-20` at `0cdcb25b1`, and not
promoted: a package opens drawn by the model it names where the viewer holds its organism's file, each body at its own
level of detail, every display a place takes drawn, the picture's own parts outlined, and a member placed by its pose
track alone (17.5); the card follows the playhead whole, and a row of a model with no piece of its own is said as what
it is (17.3). Then, on the branch `spatial-replay-20-motor`, made from `spatial-replay-20` at `fb25a452f`, and not
promoted: the machine at a turning part's foot drawn from the viewer's own file and pressed (17.6), and the turning
part's card with what is drawn at its foot and the door to the Machines side (17.7): the owner's sentence whole.

### 17.1 Bodies drawn by the models their packages name; a population turned by its poses

**The binding is the run's.** Where a run's view lists `body_models`, `bindRun` (`src/bodies/binding.js`) reads each entry, and each field replaces one of the convention's guesses:
- which entity is the body;
- the frame its pose moves;
- the one declared shape the model stands in place of, and which surface of the body that shape is;
- each turning part: its frame, its role, which way along its axis it leaves the body, whether its foot stands on its mount or is placed by the kind's rule, and its state track;
- which quantity is shown at which place, and how;
- the taxon.

The convention binds only a run that lists none. The legend and a part's panel then say: "The run names no model of its body: the viewer bound it by its own convention, a guess."

What a viewer holds and a validator does not is said in words, and that body is drawn with its own declared shapes:
- no model of the kind, or no file for the taxon: listed under "Drawn as", not offered;
- a foot on its mount that stands off the named shape: that body is drawn with its own shapes, and the card says which body and why. The other bodies are still drawn by the model.

A taxon offers only that organism's file. The factor-of-two size bound applies only where the visitor chose the species.

A package whose entries name a model of a kind the viewer has and an organism (`taxon`) it holds a species file for opens drawn by its model (`BodyChoice.opening`, `src/lenses/spatial_body.js`). One whose entries name no organism, or one the viewer holds no file for, opens with its own recorded shapes, and the card says why ("The run names a model of the kind “rod_bacterium” for its bodies, and no organism whose sizes the picture could take: it opens with its own recorded shapes. “Drawn as” offers the model."). `body=` still chooses, and `body=shapes` asks for the run's own shapes where the package would open drawn by its model: the address keeps the word.

**Many bodies, one drawing per kind of part.** One model draws every body of an arm.
- Bodies of one form share one layout, built once for the arm. Each body takes its own level of detail by its own size on the screen (a body off the screen takes none); the levels its bodies want are built once for all of them.
- Each object the Scope view's builders make becomes a single draw for all bodies:
  - every instance is placed on the graphics card by its row in a texture of matrices (`Placings`, `placed`, `manyOf`);
  - an instanced form of n pieces (ribosomes, hairs) is drawn n × bodies times from its n matrices;
  - each frame writes one matrix per body and one per turning part.
- Every thread is one instance of one line (or of one tube), with its own colour and share of opacity. Each foot's drum is one instance of one form.
- At 32 bodies with five parts each, the model draws as many objects as for one body, besides a whole cell for each of the few bodies drawn whole (`WHOLE_SLOTS`, four a form at most).
- A frame reads the frames the scene places once, typed, into the scene's own buffers (`framesAt` with the scene's list made once; sections 18.3 and 18.16), each part's angle at most twice more for its sharpness (the lens's), none for a part of a body a few pixels on the screen or wholly off it (18.11), and the state and the colouring quantity once each for every entity at once. Nothing is made at a frame by the view.
- The forms the model's turning parts sweep are drawn in the scene's batches of swept forms (`SweptBatch`), as the run's own shapes' are: the bodies of revolution of one outline in two draws (solid and clear) for every body's parts.

**A press, by instance.**
- What a press finds is instanced on the processor, one matrix per instance: a body by the outside of its envelope, a thread by the room it turns in (from the top of its drum, or where the thread begins above a machine drawn, to its tip). The outline draws the instance pressed.
- A press on a part the model draws that no port binds (a body's hairs, the drum at a thread's foot, the parts that stand of the machine at a foot) is answered with `spatial-model:<run>:<what>:<entity>`. Its panel says it is the picture's own and that no port of the run binds it. It never opens a card of the run.

**What is the run's.**
- The legend says which sizes are the run's (each body's declared capsule, and the surface the entry says it stands for). The rest are the species file's.
- It lists what the run does not record, as illustrations.
- The declared shapes stay one press away under "Drawn as".

**A population placed by a pose track.**
- Each member's buffer row has eleven numbers: place, heading, value, and its own turn. For a shape placed by a pose track, that turn is the frame's turn after the member's recorded one, composed in 64 bits, all four numbers kept as written (a turn whose w is below naught is the same turn).
- The graphics card turns the member's form by it, in the one draw. Its heading, the form's axis turned, serves the press.
- The outline's hull of a member takes the same row.

**Held by checks:** `tests/spatial_body_models.test.mjs`, and the browser check's rows beginning "bodies:" (`tools/lib/spatial_bodies_rows.mjs`), on the variants made by `tools/lib/spatial_body_packages.mjs`.

### 17.2 32 bodies with turning parts, at the run's speed

**32 bodies with turning parts, at the run's speed** (what section 16 began). The lane's lead measured section 16's five
mends at 64 ms between frames while playing for 32 rods with five turning parts each (from 815 ms), a still frame 7.4
ms and the first picture 2.36 s (from 9.9 s). Counted in a playing frame (the graphics library's own count, every pass,
warmed by a play before it), what was left:

- **The swept forms, each a draw of its own:** 320 rings and 320 bodies of revolution in two arms. They are now drawn
  in a few draws (`SweptBatch`, `src/lenses/spatial_swept.js`): the rings of one size in one instanced draw, and the
  bodies of revolution of one outline in two (solid and clear), each instance with its own colour and, where it is
  clear, its own opacity; each form keeps its own object, which it places and shows as before, and the batch writes it
  into its instance after each placing; a press on an instance names its part. A body in the look of no value (its rings
  and tone are its own vertices') is drawn alone, as before. The instances of one draw are not ordered by distance among
  themselves: like clear bodies of one outline may blend in either order where they overlap (the picture's own, of forms
  already said to have no angle).
- **11.3 million triangles a playing frame,** the swept forms' most of them: a body of revolution of 64 segments was
  10,240 triangles and a ring 1,920, 160 of each an arm, drawn in each pass. A body of revolution is now of 32 segments
  and a ring of 48 by 6 (5,120 and 576).
- **What colours the picture has a word in the address** (`colour=<track id>[@<member id>]`): the page took it for its
  other views, and the spatial view did not.

Held by the Node test "32 bodies with five turning parts" (the swept forms in at most four draws an arm while playing,
besides its counts of section 16), and by the browser row of section 16. Not measured here: the lane's scratch holds
`many-bodies-2/measure.sh`.

### 17.3 The part's card, with what step 8 gives

Built on 9 December 2026 on the branch `spatial-replay-20-many-bodies-2`, made from the lane's integration branch `spatial-replay-20` with step 8 as data merged, and not promoted: the places section 15 kept on a part's card are filled (`MODELLED_PARTS.md`, "How the view would draw it", "A component with nothing to press", "What the view must never draw"). The view reads the reader's calls (`run.physical()`, `run.modelledEntry(id)` in its kept form, `run.modelledBy(entity)`, `pkg.source()`, `pkg.modelPairs(id, cases)`), and `run.entitiesOfType` (the bodies of a type, `step` and `partTools` in `spatial.js`); its own workarounds for them are gone. Brought level on the branch `spatial-replay-20-many-bodies-3`: the card follows the playhead whole, and a row of a model with no piece of its own is said as what it is.

**Where each thing lives.**

| What | Where |
| --- | --- |
| The run's entries on the reader's calls (`entriesOf`, `entryOf`, `applying`); the viewer's own Laws library and Engine map from the page's scene (`libraryOf`) and a piece resolved there (`pieceOf`); the numbers as it ran (`numbersOf`); what a component reads and sets (`readsSetsOf`); a card's words and what step 8 gives (`partOf`); two runs paired (`pairingOf`, `sidesOf`, `listOf`); the source in words (`sourceWords`); the card's elements (`leadOf`, `entryLead`); a turning part's state at the time shown (`turningStateOf`), what the picture draws at its foot (`motorOf`) and the door to the Machines side (`machineDoor`) | `src/lenses/spatial_modelled.js` |
| Each card's pieces, numbers and picture (`modelledPart`, `PickedEntry`); what follows the playhead on the card drawn now, its picture's values and its facts (`liveFor`, `drawnLead`, `readoutLive`, `followFacts`); the reader's pairing, asked once (`pairingFor`); the list of parts by label; a turning part's card's state and foot (`turningOf`) | `src/lenses/spatial_inspector.js` |
| The list of what the runs model by label, paired; the source by `pkg.source()`; the readout that says the card's values and facts again | `src/lenses/spatial_card.js` (`modelledControl`, `readoutRest`) |
| The page's scene handed to a package's view (`pageScene`); a visit kept as an entry of the browser's history (`select`'s `visit`, and its `entry` for a visit to a species' bench; `keepAddress`, with the entry of the switch shown, `entryShown`) and the way back (`followAddress`, on `popstate`, which sets that entry first, or the one the page opened on, `openingEntry`) | `src/ui/viewer.js` |
| The rows of the browser check and the packages they read | `tools/lib/spatial_modelled_rows.mjs`, `tools/lib/spatial_modelled_packages.mjs` |
| Its Node test | `tests/spatial_part_card.test.mjs` |

**The pieces.** Each piece of an entry is resolved only from `pieces`, by its id exactly as written, in the viewer's own Laws library (the page's `laws`): it is held where the id is a piece the engine's declarations list, a model, or a row of a model that has no piece of its own (a fuel kind); never through the library's table of moves (an old id the library would turn into a current one is not held), never a piece a design note alone names, never an id from `model`, `says` or `equations`. A piece held is shown under its role with the library's label and kind of piece ("A model · inner model", "Kinds · kind"), the library's words of it, and what it declares (what it reads, owns and writes, its units and signs, where its kind of piece states them; of a model, its type and its rows), as the Laws library's own card says them, with a press to its card in the Laws library and one to each of its places on the Engine map that the page draws. A row with no piece of its own is said as the library says it, "A row of <model> · <its role>", with its words ("a row with no entry of its own in the engine's declarations, so they say nothing more of it"), its model and its role, and a press to its card in the Laws library; it has no place on the Engine map. A piece not held is shown as its id: "This viewer's Laws library does not hold it: it is shown as the run wrote it.", with no press.

**Whose words are whose.** Under "How it is modelled": "The run's own words, as it wrote them." and what the run names as its source (the reader's `pkg.source()`, in section 15's words, or "The package names what made it in none of the recorder's three forms."). Beside each piece held: "The viewer's Laws library says this, read from the engine's declarations at revision <twelve of its forty>: its words, not the run's. The run names the piece; that it names it does not say that the run ran this text." The revision is that of the declarations the library was read from (its stamp), not the page's build.

**The part's numbers as it ran.** "Its numbers as it ran, as the run gives them": each parameter the entry gives, by the manifest's label, its value as the package holds it (a number as JavaScript writes it, not rounded), the manifest's unit, and "from:" its source. No number of the library's stands for one.

**What a component reads and sets.** For an entry that gives `reads` or `sets`: "At <t> s, the time shown:", then what it reads (each track and field, an arrow from each into the component), the component by its label, what it sets (each track and kind of event, an arrow to each), and under a track it sets, "read next by <entry>" for each other entry of the run that reads it, a press away. Each value is the reader's at the time shown, by its track's own policy, with how it was got ("a saved sample", "held from the sample before", "between two saved samples", with the time saved): the card's own part's (its place in the track's list, a member's row); with no part, a track of many parts says "One value for each of its N parts: open a part's card to read its own"; a field read, a field's saved samples and an exchange have no one value and say so; a kind of event says its last event at or before the time shown (of this part where its events name parts). Under the picture: "What the package states this component reads and sets, each with its recorded value at the time shown: no account of cause, and nothing of how much one moved the other." An arrow stands only for a `reads`, a `sets`, or a track one entry sets and another reads.

**The card follows the playhead whole.** Every fact of a part's card, and of an entry's own card, that is a value at the time shown follows the playhead, as the picture of what is read and set does: its run time, its values, its state, its life ("alive at the time shown" or not, and which of its population's tables holds it). At each readout of the card (each drawn frame while the run plays, each move of the playhead while it stands), at most four times a second while the run plays, the part is described again at the time shown and each fact's words are written in place where they changed, and nowhere else: the card is not drawn again, and the panel's scroll stays where the visitor left it. Where the facts themselves are others than those drawn (one came or went), the panel is drawn again and its scroll kept. A part's card was drawn at the time it was chosen, and said that time until it was chosen again.

**The list of what the run models**, on the run's card and in the list of parts, names each entry by its `label`, else its id; where two runs give one id different labels, each run's own is said in its words.

**Two runs of a comparison of the kind `models`.** Where the comparison chosen is of that kind and the arms shown are the two runs the reader pairs (`pkg.modelPairs`, which opens each case's first run), an entry's card sets the two runs' entries as the reader pairs them and says so ("as the reader pairs them for the comparison “two-models”"); an entry only one run has is that run's alone; the run's card's list follows the pairing. Where an arm shows another repeat of its case, and until the reader has answered, each run's entries stand by their ids.

**The way back.** A press on a piece's card in the Laws library, on one of its places on the Engine map, or on a turning part's door to the Machines side (17.7), keeps the page's address as an entry of the browser's history before anything is written, with the part chosen, the playhead's time and its side, and the entry of the switch shown (`keepAddress`); the browser's back returns to the same package, comparison, run, time and part, its card open, the switch on the species it showed, the view as it was (`followAddress`). The time kept is the playhead's own, which a run played before the visit has not written to the address. A package from a folder of this machine, which has no address, comes back the same way. The page follows an entry only once it has kept one: a change of the fragment alone is the hash's, as before.

**What the view never draws, held by checks** (`tests/spatial_part_card.test.mjs` and the browser check's rows that begin "modelled:"), each with a fault planted that its check must catch:

| Never drawn | Held by | The fault planted |
| --- | --- | --- |
| A link or a name made from words | No anchor; each press opens the run's own entry, the next component the package states, or a piece the run names in `pieces` that the library holds (and, on a turning part's card, the door to the viewer's Machines side, said to be the viewer's own illustration and not the run's: 17.7); a piece named in an entry's `model` alone, which the library holds, is no piece | An id read from an entry's `model` and added to its pieces |
| The library's text shown as the run's | Each field is the run's words as written; the library's words of each piece stand under the words that they are the library's, at its revision | A held piece's words put in "What it says"; the words that they are the library's taken away |
| A library number shown as the run's | Each number as it ran is the entry's own value, with the manifest's label and unit and the entry's source | The model's count of rows shown for the drag |
| A piece the library does not hold shown as if it did | A piece is drawn held exactly where the library holds its id as written (read from the page's own list) | The driven shaft's invented pieces drawn as held; in Node, ids the library's own lookup would hold |
| A row of a model with no piece of its own said as a piece not held | The first such row the library lists (the pump tissue's fuel kind today), named by the engine run's entry in the page, said as a row of its model in its role, its card a press away | That row drawn as not held |
| An arrow the package does not state | Each arrow is a `reads`, a `sets` or a track one entry sets and another reads, and each stated one is drawn | The rule's work, named in its equations' words, drawn as read |
| One run's entry under the other's name | Each column's fields, pieces and numbers are its run's own entry's, in two models as the reader pairs them | The two runs' entries swapped under their names |
| A value on the picture of reads and sets that is not the recorded one at the time shown | Each value is the reader's own call at the time shown, and the driven shaft's by hand (speed = torque / drag), at a saved sample, between two, just before an event and at it, as the playhead moves | The picture left as it was drawn as the playhead moves |
| A fact of the card left at the time the card was drawn | The driven shaft's card at 1.25, 2.5 and 3.25 s by hand (its speed 64, -64, 0 rad/s), each fact written in place and only those whose words changed, the panel's scroll kept; while playing, its run time written at most four times a second; an entry's card's run time; a member's life across its retirement | The facts left as the card was drawn |

Rows turned in the round that built the card: "2. the run's words are words: no anchor, and no press but each entry's own card" (it held that every press was an entry's own card or a body's tool) now holds each press to the run's entries, the stated next component and a held piece's card and places; "6. no row of pieces, of numbers as it ran, or of what is read and set, while the package gives none" (it held that the driven shaft's body's card had none) is now "6. pieces, numbers as it ran and what is read and set stand only where the package gives them, each as it gives them". Last round's plants each still bite. Bringing it level turned no row.

**Held to the library as it is, never to a copy of it.** The library's data moves at every refresh of the engine's declarations: main's merge gave the transporter kind a 33rd unit, and the Node test, which held its count of units as 32 written out, failed. The test and the browser rows now read from the library's own data, as the page reads it, every fact of the library they hold the card to: what a piece is, says and declares, and its places on the Engine map (each held equal to the Laws library's own card of it); which ids it holds; the row with no piece of its own (the first it lists, its model and its role); the doors of the way back (each held piece's card and first place); and that it holds the piece the check's own variant names in words. Only what the run's package states is written out: the pieces' ids and roles, the drag and its source, the run's words. The ids the library must not hold are found in it (an old id its table of moves turns into a declared piece's, a piece a design note alone names) or invented, and the test says that the library does not list the invented one. Where the library no longer holds what a check stands on (the piece the variant's words name), the check fails rather than passes holding nothing.

**What it costs.** Counted, not timed: while the run plays with a part's card open, the part is described again at most four times a second (its facts read by the reader's calls, its pieces looked up in the library already made), and only the words that changed are written; standing still, once for each move of the playhead.

**Not built:** a press on an event's mark of the card's own (a press on a mark on the timeline stays the time's, section 15; since section 18 an event's line on the run's card offers how it is modelled); a probe's card (a place of a field) says its value at the time it was pressed, and the lists a card opens (a population's members alive, a curve's points) are those of the time the card was drawn.

### 17.4 The whole picture, as one address

`bodies-in-medium` (the fixture, as the page lists it) opened with its field as a see-through volume, every body drawn
by its model and coloured by the level it met on the field's one scale, what moved marked over the last stretch, every
body's trail of the last stretch, and body-0 chosen with its card open on how it is modelled, at 1 s:

`?lens=experiments&package=bodies-in-medium&body=rod-bacterium.ecoli&field=level%3Bdrawn%3Dvolume&colour=level-met&exchange=uptake%3Blast%3D0.25&trails=last%40body-0&select=spatial%3Aswimming%3Abody-0&time=1`

`colour=<track id>[@<member id>]` is new: the page took the word for its other views, and the spatial view did not (its
choice of what colours the picture now enters the address, and is taken up as the card's choice is). A row of the
browser check ("whole: 6.") opens it and reads it against the reader: the model drawn and named, with no guess; the field
a volume; the colour the level met on the field's scale; the marks of (0.75, 1] the reader's cells, each pixel the
colour of the reader's sum; 32 trails; body-0 chosen, its card on how it is modelled; and the address keeps every word.

Since section 18 the fixture carries a document of hints, and every word of this address keeps the hint's own from
being applied, word by word: the time, the colour and the field are the address's. Where it names nothing, the hint
still gives the camera from above the medium, body-0 kept in the middle and the two charts of body-0 on the
workbench. `opening=viewer` asks for none of it. The row "whole: 6." holds what it held either way (section 18.5).

**What it costs.** Not measured here: the lane's scratch holds `many-bodies-2/measure.sh` (not run by its builder), which
packs `bodies-in-medium` as committed and at 256 bodies on a grid of 128 an axis (from the data builder's copy) and
measures, opened at 1 s, the bodies with their declared shapes, drawn by their models, by their models over the field's
volume, and the whole picture with a press and its card: the first picture, frames while playing and still, the seeks
and the memory on the processor and the card; and prints this section's table.
For this round's cases (17.5) the lane's scratch holds `many-bodies-3/measure.sh`, which replaces it.

### 17.5 Opened by its model, each body at its own size, every display drawn

Built on 9 and 10 December 2026 on the branch `spatial-replay-20-many-bodies-3`, made from `spatial-replay-20` at
`0cdcb25b1`, and not promoted. Nothing changes in the contract, the reader or the validators.

**The opening.** Where every entry of the runs shown names one kind and one taxon, the viewer has a model of that kind
and a species file for that taxon, and the model fits every body, the package opens drawn by it; the legend says, as it
did under "Drawn as", that each rod's length and width are the run's (its declared capsule) and its other sizes the
species file's. Otherwise it opens with the run's own shapes and the card says which of these failed. The fixtures name
no organism and stay so; the view's own tools make `medium-taxon`, `bodies-in-medium` with taxon 83333 in each entry
(`tools/lib/spatial_body_packages.mjs`).

**Each body at its own level of detail.** The level is judged for each body by its own size on the screen, with the same
give as before against flicker, and a body whose middle lies further outside the window than its whole span takes the
first level. Of each form, at most `WHOLE_SLOTS` (64; four before section 19.11) bodies are drawn whole: the nearest of those whose size asks for
it, a body keeping its place while it still does. Each such slot is a drawing of its own of every object of the whole
cell, placed by one row; every other body is drawn as its silhouette. A thread is a tube where its body is at the
nearest level and a line otherwise, the tubes and the drums at the feet packed first to last for the bodies near the
camera, each with its own colour and share. What a press finds of the picture's own (a body's hairs, the drum at a
foot) is found only on a body drawn whole, where it is drawn. A level built after the frame that wanted it draws each
body at the level it asked for in the frame after the build (`BodyChoice.build` assigns the levels again): nothing else
judges them while the camera and the time stand still, and before this mend the opening's still picture kept every
body at the first level, though the nearest asked to be drawn whole (the levels' Node test holds it).

**Its costs, by count** (counts, not times: they hold whatever the machine's load). A frame of the model's own objects,
as the graphics library counts them (instances times triangles, one pass), every level built (the Node test "a level of
detail for each body"):

| Bodies | Far from all (none whole) | Near one (it alone whole) |
| --- | --- | --- |
| 32 | 4 draws, 353,024 triangles | 15 draws, 1,379,252 triangles |
| 256 | 4 draws, 2,824,192 triangles | 15 draws, 3,850,420 triangles |

One body drawn whole adds 11 draws and 1,026,228 triangles whatever the number of bodies; each form's geometry is built
once, 16 geometries with 94,959 vertices for 32 bodies as for 256. Of the far frame, the silhouette's two shells are
5,476 triangles each a body: at 256 bodies they are the cost, and a coarser silhouette for bodies far off is the next
cut.

A playing frame of the whole page, by `renderer.info` (autoReset off, read inside `stage.draw` while playing, after a
warm play; the browser row "bodies: 9" prints it at 32 bodies, and the same reading was made in scratch at 256):

| Bodies | Far from all | Near body 9 |
| --- | --- | --- |
| 32 (`medium-taxon`, opened by its model) | 8 draws, 557,827 triangles, no body whole | 58 draws, 4,728,451 triangles, body 9 and three neighbours whole |
| 256 (the data builder's `bodies-in-medium-256-128`, packed in scratch, opened with `body=`) | 8 draws, 4,462,595 triangles, none whole | 22 draws, 5,505,251 triangles, body 9 alone whole (its neighbours stand further off on that grid) |

"Far" is the opening's view, four times as far; "near" keeps body 9 in the middle with the camera asked to 0.5 of the
picture from it, which the camera's rig then held at its least distance, 1.5 (a package opened drawn by its model kept the
least distance of one opened with its shapes; mended in section 17.6, where the camera comes to 0.5 and the machines at the
feet of the bodies drawn whole are drawn). A whole cell is about a million triangles, most
of them its ribosomes, so the near frame is the cost of `WHOLE_SLOTS`: one constant, which a lower number would bring
down by a million triangles a slot. The far frame at 256 is the silhouettes' cost, eight times 32's, as the Node count
says. Against section 16's playing frame (11.3 million triangles, 64 ms between frames for 32 rods on the card), the
far frame at 32 bodies is about a twentieth and the near one about two fifths; the lane's lead measured both by the
clock (below). The measuring tool's one run made to
see that its new options run (its times not taken), 32 bodies with beads near body 9, counted the same: 58 draws and
4,728,451 triangles a playing frame (the median of 185 frames), four bodies whole in each.

**The opening, profiled by what it builds.** Opened by its model, the page builds 5 geometries of 5,689 vertices (the
first level), and every level built 16 geometries of 94,959 vertices, for 256 bodies as for 32 (the Node test holds the
two equal): what is done for each body is a row of placings, done once. Its time (9.9 s before section 16's mends, 2.4 s
after, for 32 rods with their declared shapes) is measured below.

**Measured, 10 December 2026, by the lane's lead** (`many-bodies-3/measure.sh` at `fb25a452f`, on the graphics card,
ANGLE on Vulkan, NVIDIA L4; a quiet machine, load 3 to 6; the processes the script counted on the measuring processors
were the lane's idle local viewer servers and the other builder's, and the lead takes the runs as standing with that
said; the results in the lane's scratch, `lead-measures/many-3.out` and `many-3/`). Each time is a median of the tool's
own repeats, 95 in 100 under in brackets:

| | First picture | Every model at its level | Between frames while playing | A still frame | A press's card | Heap after the seeks | Geometries, textures on the card |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32 bodies, their own recorded shapes (`body=shapes`) | 2.00 s | 2.00 s | 17 ms (27 ms) | 4.35 ms | 59 ms | 18.6 MiB | 3, 9 |
| 32 bodies, opened drawn by their models, the opening's view | 2.11 s | 2.67 s | 28 ms (42 ms) | 15 ms | 72 ms | 22.5 MiB | 43, 13 |
| 32 bodies, by their models, four times as far | 2.06 s | 2.70 s | 20 ms (33 ms) | - | - | 20.7 MiB | 43, 13 |
| 32 bodies, by their models, near body 9 | 2.10 s | 2.71 s | 33 ms (47 ms) | - | - | 21.1 MiB | 44, 14 |
| 32 bodies, by their models with beads, the opening's view | 2.12 s | 2.68 s | 28 ms (46 ms) | - | - | 21.0 MiB | 43, 13 |
| 32 bodies, by their models with beads, near body 9 | 2.08 s | 2.65 s | 32 ms (47 ms) | - | - | 21.1 MiB | 44, 14 |
| 32 bodies, the whole picture, with beads | 2.60 s | 3.06 s | 33 ms (56 ms) | 15 ms | 95 ms | 23.6 MiB | 48, 16 |
| 256 bodies, their own recorded shapes (`body=shapes`) | 2.78 s | 2.78 s | 48 ms (131 ms) | 4.20 ms | 325 ms | 22.8 MiB | 3, 9 |
| 256 bodies, opened drawn by their models, the opening's view | 2.96 s | 2.96 s | 113 ms (191 ms) | 10 ms | 365 ms | 33.4 MiB | 5, 11 |
| 256 bodies, by their models, four times as far | 2.96 s | 2.96 s | 119 ms (296 ms) | - | - | 31.1 MiB | 5, 11 |
| 256 bodies, by their models, near body 9 | 2.95 s | 2.95 s | 125 ms (377 ms) | - | - | 33.2 MiB | 17, 14 |
| 256 bodies, by their models with beads, the opening's view | 3.00 s | 3.00 s | 122 ms (354 ms) | - | - | 31.3 MiB | 5, 11 |
| 256 bodies, by their models with beads, near body 9 | 2.90 s | 2.90 s | 116 ms (258 ms) | - | - | 26.9 MiB | 17, 14 |
| 256 bodies, the whole picture, with beads | 6.73 s | 6.73 s | 169 ms (292 ms) | 15 ms | 554 ms | 34.9 MiB | 10, 14 |

And its counts, a playing frame's as the renderer counts them (`--far 4` and `--near body-9`; "near" was still held at
the rig's least distance of 1.5, since a package opened drawn by its model kept the least distance of one opened with
its shapes):

| | Bodies drawn whole at rest | A playing frame's draw calls, median (most) | Its triangles, median (most) | Bodies drawn whole while playing |
| --- | --- | --- | --- | --- |
| 32 bodies, their own recorded shapes | - | 11 (11) | 86,915 | - |
| 32 bodies, by their models, the opening's view | 4 | 58 (59) | 4,711,847 | 4 |
| 32 bodies, four times as far | 0 | 9 (9) | 557,827 | 0 |
| 32 bodies, near body 9 | 4 | 58 (59) | 4,728,451 | 4 |
| 32 bodies, the whole picture, with beads | 4 | 63 (64) | 4,714,163 | 4 |
| 256 bodies, their own recorded shapes | - | 11 (11) | 147,651 | - |
| 256 bodies, by their models, the opening's view | 0 | 9 (10) | 4,468,071 | 0 |
| 256 bodies, four times as far | 0 | 8 (9) | 4,462,595 | 0 |
| 256 bodies, near body 9 | 1 | 22 (23) | 5,505,251 | 1 |
| 256 bodies, the whole picture, with beads | 0 | 10 (14) | 4,504,944 (4,541,811) | 0 |

So 32 bodies drawn by their models play within a frame at the median (28 ms from the opening's view, 20 ms four times
as far), and at the frame's edge near one body (33 ms) and in the whole picture (33 ms); the first picture is 2.1 s with
the models, and every body at its level 0.6 s after it. 256 bodies do not play within a frame, with their own shapes
either (48 ms): that part is the reader's, a typed call for every frame of a run at one time, which the other builder's
round brings and the view takes when it is merged. The four bodies drawn whole cost about a million triangles each
(4.7 million against 0.56 million four times as far), which `WHOLE_SLOTS` sets.

**Every display a place may take** (`PLACE_DISPLAYS`, `src/bodies/body_model.js`), drawn where the quantity is chosen
under "Colour by", on the scale the view makes for it:
- `level`: the cytoplasm filled along the cell's length to the value's share of the scale, in its colour, inside an
  envelope that stays glass (`makeFills`). A value past the scale's ends is drawn as no level, and the legend counts them.
- `beads`: beads crossing the envelope at each motor along the foot's way out, as many as the value's share of the
  scale's largest magnitude (eight at its end, `MOST_BEADS`), moving out where the value is positive and in where it is
  negative (the picture's own way of showing the sign, which the legend says), a lap of their path in a fortieth of the
  run, so they follow the playhead and stand still with it (`placeBeads`). The legend says what one bead stands for,
  that a bead is not a particle, and quotes the run's words for its sign. A quantity that states no sign (`sign` in
  words, or `directed`) is drawn with no beads, and the legend says why.
- The view's own variant `medium-displays` shows all three: the stock as a tint of each envelope, the level each body
  met as a level of its cytoplasm, and an invented signed rate of each motor as its beads.

**What the view never draws of them, held by checks**, each with a fault planted that its check must catch
(`tests/spatial_body_models.test.mjs`, "every display a place may take is drawn"; the browser rows "bodies: 10" plant
faults of their own: every level drawn empty, no bead drawn):

| Never drawn | Held by | The fault planted |
| --- | --- | --- |
| A level past its scale | On the scale's middle half, each body whose value lies past it has no level, every other a share between 0 and 1, and the legend counts those past | `fillFor` unbounded: the share as the value gives it, past either end |
| A rate drawn as a count | On a scale twice as wide the same values draw half the beads: a bead is a share of the scale, never a number of things | `beadsFor` counting the value |
| A direction the package does not state | The same quantity with no sign in words draws no beads, and the legend says why | `signOf` claiming a sign for any quantity |

**What the model draws that no port binds** (a body's hairs, the drum at a foot) is outlined as it is pressed or
hovered: the outline's hull is that part's own form, placed on the processor by the model (`ownHull`, `ownMatrices`),
and the outline's state says it is the picture's own. Planted: the model saying it draws no such part (no hull).

**A member placed by its pose track alone.** Where a population has no position track, a member's place is read from
its pose track's positions (`sourceOf`, `src/lenses/spatial_path.js`; `memberPlace`, `src/lenses/spatial.js`): its
path, every member's trail, the lineage and the picture kept on it are the same, place for place, as from a position
track. The view's own variant `populations-pose-only` holds it; planted in its browser row: a place between two saved
places put in.

**Held by checks:** `tests/spatial_body_models.test.mjs` (the opening; the levels and the counts at 32 and 256 bodies;
each display with its three never-draws; the picture's own parts outlined; a pose-placed member's path, trail and
lineage), and the browser rows "bodies: 1", "bodies: 4", "bodies: 7" and "bodies: 9" to "bodies: 11"
(`tools/lib/spatial_bodies_rows.mjs`).

**Rows and tests turned**, each with what it held before: the browser row "bodies: 1" held that a package naming its
bodies' models opens with its own recorded shapes and "Drawn as" offers the model; it now holds that a package whose
entries name no organism does so and the card says why, and two rows beside it hold the opening by the model and
`body=shapes`. "bodies: 2" held at most 16 objects for 32 bodies; it now allows a whole cell besides for each of the
four slots. The path's row "a link opens the same path; … and a path the viewer does not draw is refused on the card in
words" held the card's words of refusal to the path's alone; `moving-rod` names a model and no organism, so its card
now says first why it opens with its recorded shapes, and the row holds the two, that one read from the page
(`BodyChoice.opening`). In Node: "32 bodies with five turning parts" held the same count (one body's objects, at most 16) and now
counts the slots; the registry's ports held `beads` and `level` not built and one place each of the body and of the
turning parts, and now holds them built with the cytoplasm and the motor as places; the sizes' test counted five tubes
with no body placed, and now places its one body near; and the levels' test gives its scene a camera that sees the body
(a body off the screen asks for no level).

**Not built:** a place that shows a quantity that lists members (both validators refuse a display of a quantity of more
than one number, `src/spatial/check.js`, so no package can carry one; the view's paint already reads the member chosen).
The motor at a foot, not built here, is built in section 17.6.

### 17.6 The machine at a turning part's foot, drawn and pressed

Built on 10 December 2026 on the branch `spatial-replay-20-motor`, made from `spatial-replay-20` at `fb25a452f`, and not
promoted. Nothing changes in the contract, the reader or the validators. The owner's request began here: "I'd like to be
able to be looking at the replay in pause mode then click on different parts like the flagella motor and see how it's
modelled."

**What is drawn, and from what.** Where a body's entry names its organism (`taxon`) and that organism's species file names
a machine at a flagellum's foot (`machines[].at.base`, `RodBacterium.preset`'s `machine`), whose own file the viewer has
read beside the page and which holds by its own rules (`problemsOf`, `src/lenses/machine_parts.js`), a body drawn whole
and near enough has that machine at each thread's foot in place of the Scope view's plain drum. It is built once, when its
file is read, by the Machines side's own builder (`buildMachine`, unchanged) at its level "Parts", on a copy of the file
with no envelope, no start of the filament and no arrow, and its hook straight (`src/bodies/foot_machine.js`):

- every size is the machine file's, in nanometres, turned into the run's length unit and **unscaled**; none is the run's;
- **not drawn:** the file's own patch of the membranes and the wall (the model's shells are the envelope: one envelope,
  not two), the swept blurs and the arrow of the Machines side's motion (`MachineMotion` is not used; the arrow's
  "counter-clockwise" is a paper's direction, not the run's), and the file's start of the filament (the model's thread
  is the filament);
- **the hook is drawn straight** along the axis its part turns about, over the 48 nm its file gives it along the motor's
  axis (`z_nm`): its bend and its 50 nm along its own line are left out, since the model's thread stands on that axis
  (the picture's own, and the model says so);
- **its zero** (the middle of the inner membrane, the cell membrane) stands at the foot: on the mount, or where the model
  places a foot that is its to place. Before this round the thread's first point stood at the foot, so at the machine's
  zero for a body whose capsule stands for the cell membrane, and 27.345 nm out along the normal (the species file's outer
  membrane's middle) for one whose capsule stands for the outer surface. The machine's zero now stands where the part's
  axis crosses the cell membrane as the model draws it: set back along that axis from the foot by the cell membrane's
  depth inside the declared surface (`membraneOf`'s `inside_um`, never the declared surface) and the foot's own offset
  from that surface (a stated mount may stand within a tenth of the radius of it), over the cosine of the axis's lean
  from the surface's normal, its sign kept, since a thread may leave inwards (`motorShift`; an axis leaning past about
  84 degrees is taken at that, `LEAST_LEAN`, the picture's own bound). For a foot on a capsule that stands for the cell
  membrane, as on every fixture's, that is the foot itself; the Node test holds it on `rod-contrary`, whose envelope
  stands for the outer surface, whose feet stand 30 nm inside it and whose threads leave inwards. At the machine's level each thread's row
  begins where the file's junction ends (86 nm out along the axis at "Parts"), by a translation along the thread's own +y
  in its row: no new geometry;
- **the machine stands along the axis its part turns about**, as the thread does. The moving rod's side mounts (and so
  bodies-in-medium's) turn about an axis that leans an eighth of a turn back from the surface's normal: their machines
  lean in the envelope as their threads do, and the model says so.

**The envelope's mismatch, said and never fitted.** Along its axis the machine's file puts the P ring's middle 20.75 nm and
the L ring's 31 nm outside the inner membrane's middle (its envelope measured in hyperosmotic cells, which its own paper
says widened it); the species' file draws the wall's middle 15.395 nm and the outer membrane's 27.345 nm outside the cell
membrane. Where the machine stands square to the envelope its P ring stands 5.36 nm outside the drawn wall and its L ring
3.66 nm outside the drawn outer membrane: the legend and the model's "Its motor" size say so (`envelopeAgainst`), and no
part is moved or sized to meet a shell.

**One more level of detail** of a body drawn whole and near: `motor`, the fourth of `RodBacterium.levels`, its layers the
near level's and `motors`, `from: { machine: 24 }`: shown from where the machine's widest part (57.4 nm across, the stator
units' ring) is 24 pixels across on the screen (the picture's own threshold), judged at the body's foot nearest the camera
(`BodyScene.nearestFoot`; `levelFor` takes the machine's pixels apart from the body's). Only bodies in the whole-body slots
(`WHOLE_SLOTS`) reach it, and only a body whose entry names its organism: `assignLevels` holds any other at `near`. Its
parts are merged at build time by how they are drawn, into five forms: the parts that turn, their marks (a ridge on each
turning ring, a stripe on the rod, a row of dots on the hook), and the parts that stand by role (the stator units; the
export gate and its ATPase ring; the P and L rings). Each form is one geometry, however many machines, each machine an
instance placed by its row (`placed`, as the tubes are), packed first to last for the feet of the bodies at the level;
each wears its role's colour as the Machines side gives it (`ROLES`, now exported from `src/lenses/machine_view.js`, its
one change), faint as the threads are while the body's place carries a colour; none casts a shadow. Nothing is made at a
frame once the machine is first shown.

**Motion.** The parts the file names as the rotor (`motion.rotor.parts`, those drawn: the MS ring, the C ring, the rod,
the hook and the hook-associated proteins) are placed by each thread's own frame (`turnRow`): they turn rigidly with the
thread, by the turning part's recorded angle and by nothing else. Every other part (the stator units, the export gate,
the ATPase ring, the P and L rings) is placed by the foot's frame (`footRow`) and stands still. The marks show as much of
themselves as their thread does (`partShare`): where a thread is wholly its swept form, they are not drawn; the machine
has no blur of its own. The model says what stands is still and that which parts turn is its file's word.

**When it is drawn, and why not.** The machine's file is read once for the page, beside it (`loadBeside`, as the
Machines side reads it), after the frame that first shows a model that wants it and not in it (`BodyChoice.readMachine`),
so the first picture never waits; the lens is not at rest until it is read. `SpatialLens` takes a `machines` loader (a
check without a browser reads `data/machines/`). Otherwise the drum stays, and the legend ("At each thread's foot the
machine is drawn as a plain drum: …") and `model.machine.why` say why, in words: the run names no organism (the species
is the visitor's choice under "Drawn as"), and the viewer draws an organism's machine only where the run names it, in
words short enough that the legend opened on a phone stays below the model's own words on the picture; the species' file names no machine at a flagellum's foot; the
machine's file could not be read (its words); its file does not hold (its problems).

**The camera reaches it.** A package opened drawn by its model kept the least distance of one opened with its shapes
(1.5 of the picture): the opening's choice did not pass through `setBody`. `SpatialLens.build` now sets the rig's least
distance from `BodyChoice.closest()` after the opening (0.03), and the machine's level is reached at a distance the rig
holds (row "bodies: 12").

**A press, and the outline.**

| Pressed | Answered with | Its card |
| --- | --- | --- |
| A part that turns (MS ring, C ring, rod, hook, hook-associated proteins) | the turning part's own entity, `spatial:<run>:<part>`, as a press on its thread | the part's card |
| A part that stands (stator units, export gate, ATPase ring, P ring, L ring) | `spatial-model:<run>:motor:<part>`, the picture's own | "The motor's parts that stand: the picture's own": what they are, by the file's labels; that no port of the run binds them and the run records nothing of them; the turning part they stand at, a press away (`opens`) |
| The drum, where it stays | `spatial-model:<run>:foot:<part>`, as before | as before |

Each part is met on its own form, in its own frame (`FootMachine.raycast` on the template's parts, bounded first). The
envelope's form and the thread's room draw nothing and are wider than the machine: where the same ray meets a part of a
machine drawn of the same body, they give way to it (`pickFilter`, `motorAhead`), so that what is seen through the
envelope's glass is what a press chooses (and since 18.21 a thread's room gives way to a machine drawn at another body's
foot behind it too, unless its own thread as drawn lies before it: `roomGivesWay`); at the machine's level the room begins where the thread does. Hovering or
choosing the turning part outlines the machine's parts that turn (`ownHull("rotor")`) with its thread as it is drawn
there, a tube to scale (`ownHull("thread")`), in place of the room a press finds it by (`outlineSkip`), which at that
nearness would cover much of the screen; the parts that stand outline as their own part (`ownHull("motor")`), each one
merged form placed by its row (`src/lenses/spatial_outline.js` looks for the two forms of a turning part). For the part's card
(`src/lenses/spatial_inspector.js`): `model.machine` = `{ id, label, called, file, species: { id, label }, taxon, drawn,
why }` and `model.motorParts(entity)` = `{ turning, still }`, the file's labels drawn at that part's foot.

**Beads stand on the machine as drawn.** At a machine drawn, a flow's beads run along its axis over its drawn span (from
the C ring's bottom to the junction's top, 105.2 nm), beside it: on the foot's own +x, its widest part's half width and a
bead's radius off the axis. Each bead is a tenth of that span across (10.5 nm), as a drum's beads are a tenth of their
path, the rod's width. On the axis every bead would lie inside the machine's solid parts, or hide them: the picture's own
place, said in the model's words. A bead's size is in its own matrix: one form for every bead. Where the drum stays, as
before.

**What the view never draws of it, held by checks** (`tests/spatial_body_models.test.mjs`, "the machine at a turning
part's foot"; the browser rows "bodies: 12"), each with a fault planted:

| Never drawn | Held by | The fault planted |
| --- | --- | --- |
| A machine's part turning that the run did not record | Every machine drawn, by the fixture's own rule at two times: what stands at the foot with the mount's +x, what turns turned about the axis by the part's recorded angle, a nanometre of the file a nanometre of the run; in the page, what turns from what stands by the reader's own sample of the phase, and what stands still on its body | A part that stands placed by the thread's frame; the parts that turn turned 0.4 rad more |
| A size of the species file or the machine file said as the run's | The legend's and the model's words: "Every size is that file's, none the run's", no size said as the run's, the machine among what the run does not record | The legend's words saying the machine's sizes are the run's |
| A press on the machine opening the body's card, or a card of the Machines side as if it were the run's | A ray at a stator unit through the envelope's form answers the picture's own, one at the turning C ring the part; in the page a real press on each, the card and its door | The press answering with the body's entity; with a `machine:` id (which the page then opens on the Machines side) |
| A machine drawn where the viewer holds no machine for the taxon | A species file that names none; a file that cannot be read; a file whose rotor is not its turning parts: no machine at any zoom, the drum kept, the words said | The machine drawn all the same (handed to the model) |
| A machine drawn for a body whose entry names no taxon | `bodies-in-medium` with the model chosen under "Drawn as": the file not read, and handed to the model, no machine at any zoom | Drawn regardless of the taxon |

**What it costs, by count.** One machine at "Parts": 5 forms and 13,636 triangles (at the Machines side's level 1, 4 forms
and 7,348). The model's own frame of 32 bodies near body 9, body 9 alone whole (the Node test): 15 draws and 1,379,252
triangles at the level before, 19 draws and 1,447,152 triangles with its five machines (the machines' five forms in place
of the drums' one, and their 68,180 triangles in place of the five drums' 280). A playing frame of the whole page near
body 9 at 32 bodies, by `renderer.info` (autoReset off, read inside `stage.draw` while playing, after a warm play; the
browser row "bodies: 9", on the card): **63 draws in one run and 64 in another, and 4,932,151 triangles in both (the
median, and the most), with 15 machines drawn**; the same view with the machines withheld, 58 draws and 4,728,451
triangles, last round's reading to the triangle. So the machines add five or six draws and 203,700 triangles (15 machines' 204,540, less 15 drums' 840), about four in
a hundred of the frame. Last round's reading was taken with the camera held at 1.5 of the picture; the camera now comes
to the 0.5 asked, where the bodies drawn whole have their machines at the feet nearest it. The renderer holds as many
geometries, textures and programs after the play as before it (51, 16 and 21). The lane's lead took the times near body 9 again (below): 29 ms between frames, 45 ms at 95 in 100, against last round's 33 ms and 47 ms with the camera held at 1.5.

**Rows and tests turned**, each with what it held before: the Node levels test held three levels and no fourth, and now
holds the fourth, `motor`, which a run the convention binds never asks for however near; the browser row "bodies: 9"
held its near reading at the rig's least distance of 1.5 (no machine), and now reads it where the camera comes, at 0.5,
with the machines of the bodies drawn whole, and the same view with the machines withheld beside it; "bodies: 4" found
any part of the picture's own on the screen to press as a hair (any body's, anywhere below the window's top 20 pixels),
and now finds a hair of the body near the camera where a real press lands on the picture: at 0.5 the neighbours drawn
whole stand nearer, and the page's own bar covered the first hair found. In Node the "no species" check of `src/bodies/`
names `foot_machine.js` too. No row held a press on a drum.

**Not built:** the Machines side's level 3 ("Subunits") at a foot; the export apparatus' flow drawn through the machine's
own channel (the beads stand beside it); a machine for a part whose role is not a flagellum. While a part turns too fast to be followed, what its thread sweeps begins where the thread does, above the machine
where it is drawn, and a press on the machine's rings meets the machine (section 18.3; before, it began at the mount and
stood over the P and L rings).

**Measuring, by a script the lane's lead runs.** `tools/measure_spatial.mjs` takes `--motor BODY[:PART]`: once the
machine at a turning part's foot is drawn, the body kept in the middle and the camera brought to the machine at that
part's foot as the rows bring it (`bringToMotor`); and each play with its cost counts the machines drawn in each frame
beside its draws, triangles and bodies drawn whole. The lane's scratch holds `motor/measure.sh`: last round's cases at 32
bodies (`medium-taxon` and `medium-displays`: their own shapes, opened by their models from the opening's view, four
times as far, near body 9, at the machine at body 9's rear foot, with beads near and at the machine, and the whole
picture), and prints the tables. The tool's one run made to see that `--motor` runs (its times not taken), 32 bodies
with beads at the machine at body 9's rear foot, counted a playing frame of 62 draws and 5,000,051 triangles (the median
of 172 frames), four bodies whole and 20 machines drawn in each: against last round's 58 draws and 4,728,451 triangles
near body 9, the machines of the four bodies drawn whole add 4 draws and 271,600 triangles (20 machines' 272,720,
less 20 drums' 1,120).

**Measured, 10 December 2026, by the lane's lead** (`motor/measure.sh` at `6b8aa6a8b`, on the graphics card, ANGLE on
Vulkan, NVIDIA L4; a quiet machine, load 1 to 3; the two processes the script counted on the measuring processors were
the lane's idle local viewer servers; the results in the lane's scratch, `lead-measures/motor-1.out` and `motor-1/`).
`medium-taxon` and `medium-displays` at 32 bodies, each time a median of the tool's own repeats, 95 in 100 under in
brackets:

| | First picture | Every model at its level | Between frames while playing | A still frame | A press's card | Heap after the seeks | Geometries, textures on the card |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Their own recorded shapes (`body=shapes`) | 1.90 s | 1.90 s | 17 ms (28 ms) | 4.50 ms | 61 ms | 18.8 MiB | 3, 9 |
| Opened drawn by their models, the opening's view | 2.00 s | 2.79 s | 26 ms (45 ms) | 14 ms | 74 ms | 23.3 MiB | 43, 13 |
| By their models, four times as far | 2.02 s | 2.77 s | 18 ms (30 ms) | - | - | 21.5 MiB | 43, 13 |
| By their models, near body 9 (0.5) | 2.00 s | 2.77 s | 29 ms (45 ms) | - | - | 22.0 MiB | 49, 16 |
| By their models, at the machine at body 9's rear foot | 1.96 s | 2.84 s | 30 ms (45 ms) | - | - | 22.0 MiB | 49, 16 |
| With beads, the opening's view | 2.10 s | 3.01 s | 27 ms (38 ms) | - | - | 21.7 MiB | 43, 13 |
| With beads, near body 9 (0.5) | 1.98 s | 2.75 s | 30 ms (45 ms) | - | - | 22.0 MiB | 49, 16 |
| With beads, at the machine at body 9's rear foot | 1.98 s | 3.03 s | 31 ms (44 ms) | - | - | 15.4 MiB | 49, 16 |
| The whole picture, with beads | 3.15 s | 4.19 s | 29 ms (63 ms) | 15 ms | 98 ms | 24.3 MiB | 48, 16 |

And its counts, a playing frame's as the renderer counts them:

| | Bodies drawn whole at rest | A playing frame's draw calls, median (most) | Its triangles | Machines drawn at rest; while playing |
| --- | --- | --- | --- | --- |
| Their own recorded shapes | - | 11 (11) | 86,915 | -; - |
| Opened by their models, the opening's view | 4 | 58 (59) | 4,711,847 | 0; 0 |
| Four times as far | 0 | 9 (9) | 557,827 | 0; 0 |
| Near body 9 (0.5) | 4 | 63 (64) | 4,932,151 | 15; 15 |
| At the machine at body 9's rear foot | 4 | 62 (63) | 5,000,051 | 20; 20 |
| With beads, the opening's view | 4 | 57 (58) | 4,706,371 | 0; 0 |
| With beads, near body 9 (0.5) | 4 | 63 (64) | 4,932,151 | 15; 15 |
| With beads, at the machine | 4 | 62 (63) | 5,000,051 | 20; 20 |
| The whole picture, with beads | 4 | 63 (64) | 4,714,163 | 0; 0 |

So the machines keep 32 bodies within the frame: 29 ms near body 9 with 15 machines and 30 ms at a machine with 20,
against 33 ms near body 9 with none last round (17.5, when the camera was held at 1.5), and 26 ms from the opening's view.

### 17.7 The turning part's card, with the motor drawn, and the door to the Machines side

Built on 10 December 2026 on the branch `spatial-replay-20-motor`, made from `spatial-replay-20` at `fb25a452f`, and not
promoted: the card's side of the owner's sentence ("looking at the replay in pause mode then click on different parts like
the flagella motor and see how it's modelled"). Nothing changes in the contract, the reader or the validators.

**The owner's sentence, whole.** On `medium-taxon`, the run played and then paused, the camera brought to the machine at
a turning part's foot and a real pointer's press made where the part of it that turns is drawn (the models' hand's
`motorPress`, 17.6), the card that opens is the turning part's own, not its body's: held by the browser row "modelled:
motor: the owner's sentence", which reads the card against the reader's own calls in the page (`run.modelledBy`, each
entry as `run.physical()` keeps it, `pkg.source()`), the playhead's own time, and the part's state then.

**A turning part's card.** A part a body model's `turning` port binds (by its body's entry, or by the viewer's
convention), drawn by the model, opens on a press on its thread, on the part of its motor that turns, or from the
picture's own panel of a part of the motor that stands. Its card says, as any part's does, how it is modelled in the
run's own words, with each piece resolved in the viewer's Laws library and Engine map, its numbers as it ran and what it
reads and sets (17.3). On `bodies-in-medium`'s variants: the run-wide entry and `turning-parts`, whose piece the library
does not hold, which gives no numbers, reads the drive (a track of the 32 bodies, which on a part's card says "One value
for each of its 32 parts": the package states that the entry reads the track, not which body's row a part reads) and
sets this part's state at its own place. Under them, two blocks of its own (`turningStateOf`, `motorOf`, `machineDoor` in
`src/lenses/spatial_modelled.js`; `turningOf` in `src/lenses/spatial_inspector.js`):

- **"Its state at the time shown"**: "The run's own values, each read at the time shown, with how it was got from what
  was saved.", the time ("At <t> s, the time shown:"), and a line for each of: its angle (the phase track its frame hangs
  by), its state (the state track its entry binds, said by its category's word), and each quantity its body's entry
  places at `motor` that records this part ("At its motor, drawn as beads": `medium-displays`' `motor-rate`). Each is the
  reader's value at the time shown with how it was got ("between two saved samples, saved at 0.5 s", "held from the
  sample before, saved at 0.5 s"), and follows the playhead as the rest of the card does (`readoutLive`).
- **"What the picture draws at its foot"**: where the motor is drawn, "Where its body is drawn whole and near, the picture
  draws at this part's foot: the viewer's own illustration of <species>'s <machine>, from its own file: every size is the
  file's and none the run's; what turns turns by this part's recorded phase and by nothing else; the rest stands still.",
  then "What turns, by this part's recorded phase" and "What stands still", each part by the label its file gives it, as
  the model draws them there (`model.motorParts`). Where no motor is drawn: "No motor is drawn at its foot:" and why, in
  the model's own words (`model.machine.why`: the run names no organism, the species being the visitor's choice; the
  species' file names none; the file is being read, could not be read, or does not hold), or, where the model draws its
  machine at other bodies' feet and not at this one's, that it draws it only at the feet of bodies whose entries name the
  organism of its file. Not one number of the machine's file is said on the card. A card open while the machine's file is
  read is drawn again once it is (the models' hand's `readMachine` asks for the panel again).

**The door to the Machines side, and the way back.** Where the run's entries name the organism (`model.machine.taxon`)
and the page's own Machines catalogue (the scene's `catalogue`) has a kind with a machine file whose id is the machine's,
that lists the machine's species, and a bench of that species, the foot's block offers "Open <species>'s <machine> in
Machines: the viewer's own illustration, not the run's" (read from the page's scene, once for each catalogue; nothing of
it is written out). Where the species is the visitor's choice, its machine is no organism's of the run's, and no door is
offered. The press is a visit, as from the Laws library (`select(id, { visit, entry })` in `src/ui/viewer.js`): the
page's address is kept as an entry of the browser's history before anything is written, with the part chosen, the
playhead's own time and side, and now the entry of the switch shown (`keepAddress`, `entryShown`); the switch is set to
the machine's species, written into the visit's address as the switch writes it (`entry=`), and the Machines tab opens on
that species' bench with the machine chosen. Its address is the Machines side's own (`#machines`, `entry=<species>`,
`select=machine:<id>`), and opens the same cold. The browser's back returns to the same package, comparison, run, time
(the playhead's own) and part, its card open, the switch on the species it showed before the visit, and the address as
it was; forward goes to the Machines side again, its species with it, and back again returns to the run and its species.
`followAddress` sets the entry first: from what the history entry kept, else from the address's `entry=`, else the entry
the page opened on (`openingEntry`: an address of the page that names no entry was written before the switch was ever
chosen, since the switch writes one; the view shown again writes its own address over what was kept). Where the
catalogue has no such machine of that species, or no bench of it, there is no door, and nothing is said of one.

**What the view never draws, on the card's side, held by checks** (`tests/spatial_part_card.test.mjs`, "a turning part's
card", and the browser rows "modelled: motor:"), each with a fault planted that its check must catch:

| Never drawn | Held by | The fault planted |
| --- | --- | --- |
| A press on the motor opening the body's card | A real press on the part of the motor that turns opens its turning part's card: its heading the part's label, its state's lines that part's, its entries those `run.modelledBy` names for it; a press on a part that stands opens the picture's own panel, from which the turning part's card is a press away | The body's card shown for a press on its motor |
| A card of the Machines side shown as the run's | The door says the machine is the viewer's own illustration, not the run's; pressed, it opens the Machines tab, and the run's view has no card of the machine's id; no door where the run names no organism | The door labelled as the run's motor; the machine's id answered by a card in the run's panel |
| The machine file's sizes said as the run's | The numbers as it ran are exactly the run's entries' own; the foot's words say every size is the file's and none the run's | A part's size from the machine's file put among the turning parts' numbers as it ran |
| A turning part's state left at the time the card was drawn | Each line is the reader's sample at the time shown, with how it was got: just before its body's drive is set to reverse (the run's own event of it), at it, and later | The card's readout of what follows the playhead stopped |

**Rows turned:** "modelled: on a phone's window in the dark theme, an entry's card ... stand in the window" now holds
inside the window, beside the pieces, pictures, numbers and columns it held, a turning part's state and its foot's block
with its door (the two cards it opens have none of them: it holds what it held before). No other earlier "modelled:" row
is turned; the 59 earlier rows of `tools/lib/spatial_modelled_rows.mjs` pass beside the 18 new ones (77 in all, on the
card).

## 18. A package's hints, each run's whole check, and many bodies read typed: the view's last round of revision 2.0

Built on 10 December 2026 on the branch `spatial-replay-20-last-view`, from `spatial-replay-20` at `6b8aa6a8b`. It reads
what the reader gives this round: a package's hints (`pkg.hint()`; `PRESENTATION.md`, "Built, 10 December 2026"), each
run's whole check (`run.verify` with its `slice`, `pause`, `signal` and `onProgress`, `run.check`, `run.fieldRowsHeld`;
`FIELDS.md`, the scale round's "Built"), every frame of a run at once (`run.framesAt`) and an exchange's rows read
(`exchangeTotals`' `rows_read`). It changes nothing in the contract, the reader, the validators, the schema or the
fixtures. **The four additions of 9 December** (a `fields` entry's `drawn`, `opening.exchange`, `opening.trails_of`,
`opening.select`) were open with the engine's lead as this round was built, and none of their view's side was built here;
the lead approved them on 10 December 2026, and the view's side is built since (18.19).

### 18.1 A package's hints, read

The view opens a hinted package as its document asks, once, and says that it did. The page asks for a package's hints;
a lens made by other code (the Node tests of other parts of the view) asks for none and opens every package as the
viewer's own opening.

| What | Where |
| --- | --- |
| The hint read, the arms it asks for, what it applies once to the arms built, what it left and why, the address's word, the card's section | `src/lenses/spatial_hints.js` (`HintChoice`: `read`, `arms`, `settle`, `ask`, `ownOpening`, `words`, `section`; `chartForms`) |
| The camera's presets: what the card offers, where a preset puts the camera, the camera held there until the visitor moves it | `src/lenses/spatial_presets.js` (`presetsOf`, `presetPose`, `pictureOf`, `PresetCamera`) |
| The lens's side: the hint read before any arm is shown, its arms, the address's word, the address's camera taken up by the first fit | `src/lenses/spatial.js` (`open`, `setOpening`, `address`, `fit`, and the constructor's `hints`) |
| The card's section, in its place under the opening's words, and on the card of no run open | `src/lenses/spatial_card.js` (`own`) |
| The page: hints asked for, the address's word and the camera's words told before the package is read (at its start, and on the way back to another package), the word written and taken away | `src/ui/viewer.js` (`packageWords`, `followAddress`) |
| The packages its checks read, made from the fixtures; its rows; its Node test | `tools/lib/spatial_hints_packages.mjs`, `tools/lib/spatial_hints_rows.mjs`, `tests/spatial_hints.test.mjs` |

**What it opens.** The runs or the comparison (a comparison chosen as the view chooses one, lined up at its
`aligned_at` and its changed tracks charted first), the time and its side (paused there, as an address's time is), the
camera's preset, the part kept in the middle, what colours the picture, the field shown and the charts on the
workbench, each through the view's own choices, so that every run, track, chart and colour stays offered as it is and
no honest mark is touched; and since 18.19 the four additions of 9 December 2026 (the field's ways, what moved, the
trails, a part's card). The view shows one field at a time: of the fields a hint names (with a `colour_by` field
first) it shows the first a run shown gives, and lists the rest, offered under "Field". A field shown gives the
picture its one scale, so a hint's colour not sampled from it is not applied, and the card says why. The fixture
`comparisons`, whose hint is wrong against one of its runs, says so for that run.

**The seven rules, as the view holds them.**

- **A hint is the producer's wish and never the record.** Nothing of it is drawn as the run's. The producer's `says`
  stands on the card as the package's words, in quotes, under "The package's own words on its opening", never as a
  finding.
- **The address wins, word by word.** Each word the address gives keeps the hint's own from being applied: `compare` (the runs), `time` with `side`, the camera (`azimuth`, `polar`, `distance`), `colour`, `field` and `charts`; and since 18.19 the field's
  ways (in `field`), `exchange`, `trails` and `select`; and since 18.26 `runs` (the runs), the camera's `target` and
  `up`, `charts=none` (the charts closed) and `centre` (the part kept in the middle; `centre=origin`, none). Until 18.26 a
  part kept in the middle had no word of the address, and the hint's always applied where a run shown had it. The lens
  knows what the address gave from what the page asked of it as it was made, before the package was read (each
  setter parks what it asks), and the page tells it the camera's words and the opening's word. A time kept from a
  visit elsewhere (the browser's back) wins too. With a comparison named by the address, the hint's time is applied
  only where its run is the first shown; else it is left out and said. The card says which words the address chose
  itself ("The address chose the time and the colour itself: the package's are not applied."). The camera's words
  stand where the address gives them: the first fit of the opening view takes them up (`setOpening`, `fit`). Before
  this round that fit put the opening view in their place, for every package, hinted or not; a row now holds the
  address's azimuth. Where the browser's back or forward makes the view anew for another package, the page tells it
  that history entry's own words as at its start (`packageWords`, `followAddress`), so that they keep the hint's own
  from being applied there too (before, only its time and its part reached the new view, and the hint filled in the
  rest over the address's words); a row holds it, with a fault planted.
- **Applied once.** At the first build of the arms the package opens on, and never again: not after the arms change,
  a comparison chosen, a change of the visitor's, nor the way back from the Laws library or the Machines side, where
  the lens is kept (it is made anew only for another package) and its hint spent. Where the opening shows no run, the
  hint is spent with none settled, so runs the visitor chooses later are the visitor's alone.
- **What a run cannot give** is left out for that run and said where it would stand: "Left out for “Another model:
  with inertia”: the run records no track 'speed' to colour by; …", in the reader's own words (`openingLeft`,
  `seriesLeft`), asked of each run actually shown, which with an address's `compare` are not the hint's own.
- **A dropped document** is said with its note (`presentation.dropped` and the reader's words), and one that could
  not be read with its problem (its code and words), and the package opens as the viewer opens any.
- **Nothing is hidden.** Every choice the hint makes is the view's own, and a press undoes it.
- **One press to the viewer's own opening.** "The viewer's own opening", on the card: the runs the viewer opens any
  package on, from their start, the opening view, nothing kept in the middle or colouring the picture, no field, the
  card's one chart. The address's word for it is `opening=viewer` (as `body=shapes` is for the run's own shapes): a
  link asks for it, the press writes it, and a reload keeps it. A word of `opening` the view does not read is said on
  the card, and the package opens as it suggests.

**Camera presets.** The card offers each preset by its label under "Look from", in each run shown that declares its
frame (named by its run where two are shown). The hint's preset is placed at the first frame drawn; a press flies the
camera there over 0.7 s (at once where the page asks for reduced motion, or for still pictures). With a part kept in
the middle, the camera looks at the picture's middle, where that part is drawn, from the preset's own direction,
distance and up; with none, it stands at the preset's place and looks at its target. A preset in a frame that moves
goes with it. The rig's limits hold: past them, the camera stands at the limit on the preset's line, and the card says
so. Any move of the camera by the visitor leaves the preset; the card says which one was left and why, and the
camera's up turns back to the page's over 0.4 s. Leaving the view leaves it too, and gives the other views the page's
up at once. The camera is driven from a tick of the presets' own on the stage, not through the lens's frame.

**What the view never draws, held by checks** (`tests/spatial_hints.test.mjs`, and the browser check's rows that begin
"hints:"), each with a fault planted that the check must catch:

| Never drawn | Held by | The fault planted |
| --- | --- | --- |
| A hint applied over the visitor's address | Each word the address gave holds the address's own (`compare`, `time`, `colour`, `field`, `charts`, the camera); the browser's back to an entry of another package that asks for the viewer's own opening shows no field, colour, preset, part kept in the middle or chart | A hint that ignores what the address gave: its time, colour, charts and preset put over the address's; the entry's words not told to the view made anew on the way back |
| A hint's chart with a scale or a stretch of time | Every chart the hint put on the bench has no scale, and the bench no window; the form a hint's chart opens in has no place for one | A scale on a hinted chart; a stretch of time on the bench |
| A series spread over a population's members | Each hinted chart charts the hint's series as named and no more; a series on a population's track that names no member gives no row, and is said for the run | The series spread over the population's members; a row drawn of the series that names none |
| A dropped document applied | A package whose document is dropped, or could not be read, holds what a lens with no hints holds; on the page, its run from its start, nothing kept in the middle or colouring, no field, no chart, no preset | The dropped document's reading applied (Node); its centre and colour applied (on the page) |
| A hint applied twice | A settle asked again changes nothing; the visitor's change stands through a comparison chosen, a rebuild and the way back | Its once spent anew: the colour the visitor let go given back |
| The camera's up as the page's while a preset is held | The camera stands where the preset puts it, its up the preset's | The preset's up turned to the page's |

**The choices of the view,** each the lane's and open to the lead: a lens applies hints only where its maker asks (the
page does); with a part kept in the middle, a preset is a direction, a distance and an up about the middle; the rig's
limits hold over a preset's distance; one field at a time; a hinted time applied only where its run is the first
shown; on a phone's window the hint's charts wait on the bench; a field shown keeps a hint's colour not sampled from
it, and an address's colour keeps a hint's field not sampling it, off the picture; the address's word is
`opening=viewer`, and there is no press back to the package's opening (a link without the word opens it); a hinted
time opens paused there, as an address's time does; and the hint writes nothing into the address by itself, but once the visitor's first change writes the address, what the hint chose (its comparison, its colour, its field, its charts; since 18.19 the field's ways, what moved, the
trails and the part chosen) stands in it as the view holds it, so that a link opens the same picture with those words
the address's. (A part the hint chose writes no address at the time it is chosen at, as a part the visitor chooses
does: 18.19.)

### 18.2 Each run's whole check, paced on the page

It reads what the reader gives (`run.verify` with its `slice`, `pause`, `signal` and `onProgress`; `run.check`;
`run.fieldRowsHeld`; the contract's text, "When a field's rows are held") and changes nothing in the contract, the
reader or the validators.

| What | Where |
| --- | --- |
| The checks of the runs shown: each begun after the first picture, stopped where the arms change or the visitor leaves, never two on one run, a row held or not, pending, the store's budget held while a check runs, a refused run's picture kept down, the card's lines and a part's card's fact, what a measuring tool reads | `src/lenses/spatial_checks.js` (`RunChecks`: `start`, `begin`, `pause`, `look`, `refuse`, `ended`, `failed`, `stop`, `held`, `until`, `keepDown`, `said`, `cardLines`, `fact`, `measures`) |
| A saved row drawn only once held: the picture drawn last of rows the check held, said with its time (18.9), or the look of loading, said "being checked", nothing of the row read for the card and nothing waited for meanwhile; a refused run's field drawn not at all | `src/lenses/spatial_field_grid.js` (`GridSource.draw`), `src/lenses/spatial_field.js` (`FieldGuest.waits`, `place`; `FieldChoice.prepare`, `busy`, `gridWords`; `gridLegend`) |
| A probe given only of a held row, at every level; every part's card saying a check under way or a refusal | `src/lenses/spatial_inspector.js` (`PickedField.gridPanel`, `Picked.head`) |
| The field along a body's path, waiting for the check | `src/lenses/spatial_field_path.js` (`workedAlong`) |
| The card's lines | `src/lenses/spatial_card.js` (`own`, `CARD_STYLES`) |
| The lens's seam | `src/lenses/spatial.js` (`build`, `setArms`, `activate`, `deactivate`, `pending`, `dispose`) |
| The planted fault's package, and the rows | `tools/lib/spatial_grid_packages.mjs` (`level-wrong`, `WRONG_ROW`), `tools/lib/spatial_grid_rows.mjs` (rows 15.1 to 15.8) |

**When a check begins.** Once the runs are open and their arms built, the page begins each run's whole check after the
first picture is drawn (after that frame, in a task of its own), with a slice of 8 ms: the reader gives the thread back
between its steps, and stands while the whole cells are built (18.29). `start` is idempotent: a check under way for the
arms shown, or one that has ended, is left as it is, and a run whose check has ended (sound or refused) is not checked
again when it is shown again. A check is never begun on a run whose last check has not stopped yet (a stopped check stops
only at its next step). A lens with no stage (Node's tests and tools) draws on no screen: it begins no check and holds
nothing back.

**What the card says.** Under the experiment's standing, one line for each run shown (its label first where there are
two): while the check runs, "Being checked whole by the reader: 3 of the 10 saved rows of its fields held so far. It is
not said to be sound until the check ends, and a field's saved row is drawn only once the check has held it." (a run
with no field: "its data files and arrays are being read"), written again in place as the check holds more, at the
reader's `onProgress` and pauses and twice a second (18.12), never by making the card again; once it ends, "Checked whole by the reader: every data
file and array of the run was read and held to the contract, and no problem was said.", below the values (as what the
runs model is), so that the card's controls and the head of its values stay in sight above the legend; a run refused,
below. Every
part's card says, while the check runs or once it refused the run, "The run's check" with the same words. A run is never
said to be sound before its check has ended: the words come from the reader's own state, and "sound" only from a check
that ended.

**What stands where a row is not held.** A field's saved row is drawn, probed or charted along a path only where the
reader's `fieldRowsHeld` is true (the rows the time needs: one at a saved time, both about a blend). Meanwhile the
picture drawn last of rows the check holds stands, said with the time it is of (18.9), or, where none was drawn, the
slice has the look of loading (its fine bands in the two neutral tones, never the look of no value's broad bands), the
volume and the level surface draw nothing, the legend keys "Being checked: drawn once the run's check holds it" with a
note, and the card's words of the epoch say "being checked". Nothing of the row is read for the card and nothing waits
for it: the arms are placed, the shapes drawn; the check shows the playhead again as it holds more. A probe gives no
value at any level ("Being checked: the reader's whole check of this run has not yet held the saved row this time
needs..."), the coarser levels' neither, and is said again as the check holds more. The field along a body's path,
worked out by the viewer, waits for the check to hold each saved time's row before it reads it, and charts nothing of a
run the check refuses. Once a run's check ends sound, every row is held. What a field's row marks is the field's own
(its slice, volume, level surface, probe and path); an exchange's marks are not a field's rows, and the reader says
nothing of them held (section 16): they are drawn as read, each array held to its digest and finiteness as it is read,
and a run refused takes them down with the rest of its picture.

**A run refused.** From the moment its check finds a field's row failing or says a problem (at the reader's next pause,
before the reader has said its words), the run is refused: its picture is taken down (its arm's scene hidden, before
every frame the stage draws, so that a scene made again by a colour, a theme or a body model is never drawn, and nothing
hidden is pressed; a part of it chosen before is no longer outlined, the outline standing apart from the arms' scenes),
its field draws nothing, and the card says "Refused by the reader's whole check: a field's saved row
failed its own checks; what is wrong is said once that field's rows are all read. Its picture is taken down, and nothing
of it is drawn."; as the reader says its problems, "it says a problem so far, each below with its code", and once the
check ends the list in full (code and words, as the failed package's list). The other arm goes on, and is drawn. A
refusal is never taken back: a run refused is not checked again.

**Leaving, changing the arms, a late check.** A visitor who leaves the view stops each check under way (the reader's
`signal`); coming back begins it again, a new check of the reader's (so the rows drawn before go back to the look of
loading until the new check holds them). The arms changing stops the checks of the arms before. A late check never
paints: what a check of arms let go says as it goes, ends or stops changes nothing on the page (the card is not made
again, the picture not placed again), and the rows it held count for nothing until the check under way holds them. A
check that stops with an error is said so ("the reader's whole check stopped short (...): the run is not said to be
sound..."), never sound and never left pending.

**At rest.** A check under way is pending for the lens (`RunChecks.pending`, in the lens's `pending`), as a machine's
file being read is: the page is at rest once every run's check has ended, or waits for a data file of its run that waits
for the visitor (18.10: the card says so, with its press). So every row of the browser check that waits
for the page to rest after opening a package reads it checked; no earlier row of "grids:", "fields:" or "exchanges:"
was turned. A row holds a check part way with a gate it releases (`RunChecks.gate`, set by the browser check's rows
alone, with `RunChecks.slice` 0 so that the check gives the thread back at every step): a check waiting at the gate is
not pending, so that the page is read at rest meanwhile.

**The store's budget while a check runs** is the page's own. Since the reader's loose ends (`FIELDS.md`, "The reader's loose
ends, 10 December 2026") the check sets no limit: it holds beyond the budget only the run's data files that are not
fields' rows, the files of the rows it is reading and at most 16 MiB of those it reads next, each pinned
(`ArrayStore.pin`) so that the page's own reads never evict them, unpins them when it ends, is stopped or fails, and lets
go of what it alone fetched while the store holds more than its budget; a row's files stay once the row is held, where
the store is within its budget, so that the play finds them read (since 2 January 2027; before, each was let go at once,
and the play read the field a second time); a data file let go all the same is read again, by its digest, before the arrays in it are read on.
Before it, the check set the budget to no limit and took an array whose file was let go for one it could not read, and
the view held the budget at no limit itself while a check ran (`pin` in `spatial_checks.js`). That stand-in is gone
(18.15): it lifted the budget the reader now keeps.

**What a check reads.** Since the reader's loose ends, each data file once: those that hold no field's rows first, then
each file of fields' rows with its rows (its digest and every check of its rows at once), those the page asks for first
first (18.15); a row asked for first is read once for the check and the picture together. Since 12 December 2026 the rows
asked for first are held as soon as the check can take them: once the data files that hold no field's rows are read,
before the population tables and every track's rows, and asked for again after each track's step; the rest of the fields'
rows after the tracks, as before (18.15). The data builder's counts, by
the resolver's own calls after one read of the field's saved times: `field-grid`'s run `solved`, 28 data files, 27 fetches
in its check and none for the picture (before: 67, of which 15 files twice and 10 three or four times, and 1 for the
picture); the field of 128 cells an axis, 39 data files, 38 fetches of 118.5 MB and none for the picture (before: 98 of
335.5 MB, and 2 of 8.4 MB). The view reads a held row again only where the check let it go. Since 2 January 2027 up to four
files are on their way at once (18.29). A published page offers no package (section 5), so
`tools/check_fetches.mjs`, which loads the published page's addresses, is unchanged; the browser check's rows that hold
what a package fetches ("thirty seeks over the engine's run fetch nothing more once it is open"; the grid's "what the
reader keeps stays flat over a long play") read the page at rest, after the check, and hold as before.

**What the view never draws, held by checks** (the browser check's rows 15.1 to 15.8 that begin "grids: 15."), each with
a fault planted that the check must catch:

| Never drawn | Held by | The fault planted |
| --- | --- | --- |
| A run said sound while its check runs | With the check held at its first pause: the card's line says "being checked", with the reader's own count of rows held, and nothing of "no problem was said"; the reader's state "checking" | The card's words those of a check that ended while it runs |
| A field's row drawn before it is held | With the check held before any row (and again part way, the rows of 0 and 0.25 s held): the slice at 0.25 s in the look of loading, said "being checked", nothing on the card's textures (part way, at 0.375 and 0.5 s, the picture of 0.25 s, said with its time, nothing of 0.5 s's row on the card: 18.9); the probe gives no value; the field along a path charts nothing; a planted fault in the level of the saved row at 0.75 s (`level-wrong`): the rows before it drawn, that row never | The check's `held` said true |
| A late check painting | A check held part way when the arms change: as it stops, the card is not made again and the picture not placed again, and 0.25 s (drawn before) stands in the look of loading until the check under way holds it | The rows a check let go held, drawn; and every check taken as the arms' (its stop makes the card again) |
| A refused run's picture | At the first pause after the planted row fails, before the reader's words: the arm hidden, nothing of its field at its cells' middles (each pixel what stands there without it), the outline of its body chosen before taken down, the card's refusal; after a recolour (the scenes made anew) all still so | A refused run's picture put up again when its scene is made anew |

**For the lead.** The check's progress is the saved rows its check has held, not the reader's `onProgress`: `done` is the
check's own work, in its own units, not cells (the reader says so since its loose ends; on `field-grid`'s run `solved`,
22,850 against a `total` of 2,050 before them), so the card shows no number from it. A run shown again after the visitor left is
checked again from its start (the reader has no resume): the rows drawn before go back to the look of loading
meanwhile. Before the polish round, a data file the browser failed to fetch while a check ran was the
reader's `path.missing`, and the page refused the run for it and never took the refusal back, whatever made the fetch
fail: on the card, in two of the builder's runs of the measuring tool on a field of 128 an axis, served from the tool's
own server on the same machine, the last of three or four openings refused a sound run so
("runs/solved/data/field-0002-0019.bin could not be fetched (Failed to fetch)"); what made those fetches fail is not
known (the browser's own reason was not recorded then), and 21 later openings, with the reason recorded, did not fail.
The tool records each failed request with the browser's reason (`fetches_failed`), and its table marks such a case void.
Since the polish round the page's own fetch tries a fetch that did not arrive again and waits for it, saying so on the
card, and the run is refused only for a file the server says is not there or whose bytes are wrong (18.10). And before the polish round a field read
held the arms: while a field's row was read the lens placed no arm (`FieldGuest.waits`, as for shapes), so a play with
a field shown waited on each saved time's row (at 256 bodies with the hint's field, no arm was placed in 30 frames of
play); since then it never does (18.9).

### 18.3 Many bodies read typed; what a part sweeps; an exchange's rows

**Many bodies, read typed.** The scene places every body and every turning part of a run from one read of every frame
(since 18.16, of the frames it places: the reader's `frames`, a list made once), once a placing: `RunView.framesAt(time, side, { positions, orientations, valid })`, into the scene's own buffers, made
with it (`ArmScene.frameRead`), read the first time a placing asks for a frame (`readFrames`). A frame's slot
(`ArmScene.frameOf`) is made the first time it is asked for, and its place and turn are views of those buffers, written
anew at each placing: nothing is made at a frame. The reader reads each pose track and each phase track once for that
one read, and composes each frame once, along its parents, in the same 64 bits as its `frame()`. The scene's own
composing of a turning part's frame from its parent and the lens's reading of its phase (`composed`, section 16) is gone:
the scene reads no phase of its own. Held bit for bit: every buffer the scene and the model place into (each form's
instances, each shape's place, each body's and each part's place and turn, the model's matrices, the machine's rows, each
swept form's place and turn) is byte for byte what it was before the change, on bodies-in-medium at 32 and at 256 bodies,
as their own shapes and by their models, and on the 256 bodies naming the viewer's organism with the machine at the feet
of four of them, at twelve placings (nine times, three of them on both sides; 10,524 parts of buffers; the twelve that
differ are the swept forms of the 20 parts at a machine, moved on purpose, below). The scene reading every frame typed
for the shapes as well (before the choice below) left the same buffers byte for byte too.

*As this round built it (until 18.16):* the typed read read every phase track of the run, and was taken where the scene
placed a frame a recorded phase turns: a body model's turning parts, or a shape on such a frame or below one. A picture of
a run's own shapes on its bodies alone (bodies-in-medium as its own shapes) still read each body's frame alone (`frame()`),
once a placing: there the typed read
would read 1,280 phase rows a frame at 256 bodies for frames no shape stands on. Counted both ways, the evidence is mixed:
the typed read makes fewer of the reader's answers (a mean of 191 a frame against 256 at 32 bodies; 1,498 against 2,048
at 256) but asks more of the reader (one `framesAt`, with 160 and 1,280 `entitiesAt` and 256 and 2,048 `lives` inside
it, against 32 and 256 `frame`, each with its `pose`), and allocated more (about 0.44 MB a placing against 0.29 MB at 32
bodies; 2.8 MB against 1.6 to 2.0 MB at 256, the heap's sampling varying by about a quarter from run to run). The reader's `framesAt` for the frames a caller wants settled it (18.16): the scene now reads typed wherever the reader
has the call, the frames it places given as a list made once, so that a run's own shapes on its bodies alone read the
pose track and no phase track.

What one placing asks of the reader and makes, counted over 30 frames of play, the scene placed alone (bytes by the
heap's sampling profiler at an interval of 1 byte, within about a quarter from run to run):

| | Asked by the view, a frame | Asked by the reader of itself | The reader's answers made (mean) | Bytes allocated, one placing |
| --- | --- | --- | --- | --- |
| 32 by their models, before | 32 `frame`, 160 `sample`, 1 `entitiesAt`, 224 `alive` | 64 `frame`, 32 `pose`, 192 `evaluate` and `valuesAt`, 576 `lives` | 578 | 1.34 MB |
| 32 by their models, after | 1 `framesAt`, 1 `entitiesAt`, 224 `alive` | 1 `posesAt`, 160 `entitiesAt`, 163 `entityRows`, 608 `lives` | 193 | 0.43 MB |
| 256 by their models, before | 256 `frame`, 1,280 `sample`, 1 `entitiesAt`, 1,792 `alive` | 512 `frame`, 256 `pose`, 1,536 `evaluate` and `valuesAt`, 4,608 `lives` | 4,610 | 9.8 MB |
| 256 by their models, after | 1 `framesAt`, 1 `entitiesAt`, 1,792 `alive` | 1 `posesAt`, 1,280 `entitiesAt`, 1,283 `entityRows`, 4,864 `lives` | 1,500 | 2.8 MB |
| 32 and 256 as their own shapes, before and after | 32 and 256 `frame` | 32 and 256 `pose` | 256 and 2,048 | 0.29 MB and 1.6 to 2.0 MB |

Playing in the lens, the lens's sharpness of each turning part the scene draws still reads its angle at the saved sample
inside the drawn frame's stretch and at its end (`sweptTurns`, `spatial.js`): up to 320 samples a frame at 32 bodies and
2,560 at 256 (a mean of 197 and 1,579) where every part can be seen; none for a frame nothing drawn stands on, nor for a
part of a body a few pixels on the screen or wholly off it (18.11). `phasesAt` cannot take their place as it stands: the
sharpness needs each reading's segment and next saved time, which it does not give, so the view reads no `phasesAt`.
*For the lead:* `phasesAt` giving them (each track's, or its stream's once) would let the sharpness read every part once
a frame. And `alive` is still asked of each shape, each body and each part (224 at 32 bodies, 1,792 at 256): cheap,
nothing made, and not the frame's.

Held by the Node test "many bodies placed from one read of every frame" (`tests/spatial_body_models.test.mjs`): every
frame of bodies-in-medium the scene places, and every body and part the model is given, is the reader's `frame()` bit for
bit (`Object.is` on each of its numbers) at nine placings (seven times, two of them on both sides, the first and the
last time of the run among them); planted, the frames read one saved step (1/16 s) off, and every orientation's sign
turned (the same turn, other bits): each caught. Its counts at 32 bodies, and at 256 where a package of them is given
(`CELLS_MEDIUM_256`, a packed bodies-in-medium of 256 bodies; it says it is skipped where none is): by their models one
`framesAt`, no `frame`, `pose` or `sample`, one `entitiesAt` (the reader's own: 5 a body), the scene's buffers and slots
the same objects after 30 frames; as their own shapes each body's `frame` once (since 18.16, one `framesAt`
given the scene's list, and no `frame`). And by the browser check's row "bodies:
13" on the card: 30 frames played by their models at 32 bodies and, where the check serves a package of them, at 256,
after a short play in which each part's swept form is first made; each placing reads every frame once (since 18.16, the
frames the scene places) and, while it places, asks for no body's or part's frame, no pose and no phase alone; every frame placed is the reader's `frame()` bit
for bit; no geometry made; planted, the frames read one step off.

**What a part sweeps, begun where its thread begins.** While a part turns too fast to be followed, what its thread sweeps
now begins where its thread begins (`BodyModel.sweptFrom`; `RodBacterium.sweptFrom`): at a foot where the machine is
drawn, where the machine's turning line ends (`threadStart`, along the package's axis the way the thread leaves), and at
the foot where the drum stands, as before. The sweep's form is the same, made once; only where it stands changes, at each
placing, once each body's level is known (`BodyScene.place` places the swept forms after the model is fitted to the
screen). It no longer stands over the machine's P and L rings, and a press there meets the machine: the picture's own.
The swept forms' batches are tested by a press where their instances are now (`SweptBatch.update` lets each batch's
bounding sphere go, as the scene's forms do). Held by the Node test of the machine (every sweep at a machine where its
thread's tube begins, every other at its foot, within a hundredth of a nanometre; a press at the ring that stands in the
wall, across the axis, is the picture's own; planted, the sweep begun at the mount, where the press chooses the turning
part) and by the browser check's row "bodies: 12" on the card (each sweep at body 9's rear foot and the others at a
machine where the thread begins; a press by the page's own pick on each ring that stands outside the cell membrane, on
its face towards the camera, is the picture's own; planted, the sweep begun at the mount).

**An exchange's rows, a masked one told from one that moved nothing.** A body's chart of its rows of an exchange now reads
the reader's count of the rows it read of the body's own (`exchangeTotals`' `rows_read`): a row the body's mask leaves out
while it lives has no mark (no value, never a mark at 0), and a row that moved nothing is a mark at 0. The chart says so in
its words. Held by the Node test of an exchange drawn (`tests/spatial_view.test.mjs`: field-exchange's body-3, born at
0.375 s, whose row there is masked, has no mark there and a mark at each row the reader read; a row that moved nothing, the
reader's answer for body-0's row at 0.5 s given as one, is a mark at 0, no fixture having one; planted, a masked row drawn
as nought) and by the browser check's row "exchanges: 1" on the card, on a phone in the dark theme (exchange-many's body-5,
whose row at 0.375 s is masked: one mark for each row the reader read, none there, the words inside the window; planted,
a masked row drawn as nought).

**What the view never draws, held by checks:** a frame placed from `framesAt` that differs from the reader's `frame()`
(the Node test above and the row "bodies: 13", each at every frame placed; planted, the frames read one saved step off,
and every orientation's sign turned); a part's sweep standing over the machine at its foot (planted, the sweep begun at
the mount); a masked row of an exchange drawn as nought (planted, the reader's count of rows read not looked at).

### 18.4 A press on an event's mark, and how an event is modelled

**A press on an event's mark on the timeline stays the time's.** It goes to the event's time, as a press on any mark of
the timeline does on every replay's timeline, a stop's among them. The timeline is the page's one strip of times, every
view's: a press on its marks that opened a card would make it a strip of stages, and one mark at a time can stand for
several events (its title names them all). So nothing of the timeline changes.

**How an event is modelled is offered from the event's own line on the run's card.** Where an entry models what an event
names, the event's line offers "How it is modelled" by a press of its own beside the line: one for each entry that models
one of the event's entities (`entity_ids`: the entries `run.modelledBy` names for that entity) or the tracks the event
breaks or keeps (its continuity's tracks: the entries naming those tracks), and never an entry of the whole run, which
models everything and so says nothing of the event (`eventEntries`, `src/lenses/spatial_modelled.js`; `eventModelled`,
`src/lenses/spatial_card.js`). The press opens the entry's card, as a press on an entry does elsewhere; a press on the
line itself still goes to the event's time. With two arms, each arm's events offer that arm's own entries. Held by the
browser check's rows "modelled: an event's line on the run's card offers how it is modelled..." and "modelled: a press
on how an event is modelled opens that entry's card; a press on the event's line still goes to its time", on the
fixture driven-shaft's variant `apart` (two arms); planted, an entry of the whole run offered on every event's line;
and on a phone's window in the dark theme, by "modelled: on a phone's window in the dark theme, each event's press on
how it is modelled stands whole in the window, inside the run's card".

### 18.5 The whole picture by itself

`medium-taxon` (the fixture `bodies-in-medium` with each body's entry naming the organism of the viewer's own file)
opens with no word in the address as far as the hints reach: its run at 1 s, the camera above the medium, body-0 kept
in the middle (and so the picture fitted to its model), every body drawn by its model, coloured by the level it met,
the level shown, and two charts of body-0 on the workbench. *As this round built it (until 18.19):* while the four
additions of 9 December were open, the address had to add, for the whole picture of section 17.4: the volume (`field=level;drawn=volume`), what moved over
the last stretch (`exchange=uptake;last=0.25`), every body's trail (`trails=last@body-0`) and the body's card
(`select=spatial:swimming:body-0`):

`?lens=experiments&package=medium-taxon&field=level%3Bdrawn%3Dvolume&exchange=uptake%3Blast%3D0.25&trails=last%40body-0&select=spatial%3Aswimming%3Abody-0`

The field is then the address's (drawn as a volume), and the run, the time, the camera, the centre, the colour and the
charts the hint's. **Since 18.19 nothing is left for the address to add:** with no word in it, the fixture's hint names
the four, and `medium-taxon` opens on its whole picture by itself, its level seen through, what every body took, every
body's trail of body-0's kind and body-0's card, as the address that spells them out opens it (the rows of 18.19).

### 18.6 What earlier rounds flagged

- **The swept sheath over the machine** (17.6): mended, 18.3.
- **Two sentences** brought level with the lead's words of 9 December: the frame of a seam's places is the surface's
  own (13.1), and the limit of members an epoch stays provisional (13.1).
- **The checks that would pass holding less.** The fuel row of the part card's browser rows
  (`tools/lib/spatial_modelled_rows.mjs`) fails where the library lists no such row, where it passed holding nothing.
  The part card's Node test (`tests/spatial_part_card.test.mjs`) no longer skips its fuel row where it is missing (its
  `if (row)`) nor filters out the moved and design-note ids it does not find (its `.filter(Boolean)`): it holds that
  each is in the library, and its plant puts the moved id itself on the card.
- **A press on an event's mark:** decided, 18.4.
- **A large sheet's seams** (13.1) are drawn in the finish their population's `seam_origin` states, as a shape's origin
  chooses: illustrated where the seams are illustrative, recorded otherwise (`seamsOf`, `src/lenses/spatial_surface.js`),
  held by a row of the large sheet's Node test.

### 18.7 Rows turned

Each held, before this round, what it holds now; the hints made the package open otherwise, so each now asks for the
viewer's own opening.

- **"bodies:"** (`tools/lib/spatial_bodies_rows.mjs`): five opens begin `opening=viewer` (bodies 1, the organism named;
  bodies 2, 3 and 4 and their planted faults; the 12. rows after "...distance the rig holds."; the 12. legend on a
  phone; the 12. drum on a phone). They held the viewer's own opening; opened as hinted, 11 of their checks failed.
  The open of the row "bodies: 13" (new this round) asks for it too: the hint's field would make the play wait on its
  rows. The other 9 opens there are left as they were, and their rows pass hinted. One of them, before the sweep's row
  ("bodies: 12"), holds its press on body 9's rings by the hinted camera's framing: opened as the viewer's own, that
  press meets body 18's turning part in front, so the row holds only by where the camera stands (for the lead: its
  press could pick body 9's own rings wherever the camera is).
- **"comparisons:"** (`tools/check_spatial.mjs`, `openCompared`): the 28 rows open with `opening=viewer`. They held the
  opening on the first comparison, the `-neither` and `-unread` idle states and the rest; opened as hinted, the first 6
  failed.
- **The Node test** "a press on a part of the picture that no port binds ..." (`tests/spatial_body_models.test.mjs`):
  its count of 32 poses and 64 frames a frame is now one `framesAt`, no pose or frame asked by the scene (18.3).
- No row of "grids:", "fields:", "exchanges:", "modelled:" or "whole:" was turned. The row "while the picture is
  coloured, the card keeps its Colour by and the head of its values in sight above the legend" was not turned: the card
  was mended (a check ended sound is said below the values, 18.2).
- **A row's own wait.** The hair's planted row ("bodies: a planted fault is caught: a hair, which no port binds,
  answering a press with its body's own id") now waits for the page at rest before it looks for a hair: with nothing
  chosen, the page's first-look line (`src/ui/about.js`) takes its place under the bar a frame later, and a hair found
  where that line then stood was pressed through it, opening About. It failed to hold again in 4 of 9 runs of this
  round's bodies rows (never in an earlier round's logs) and in none of 4 after; it holds what it held.

### 18.8 What it costs: measured, 10 December 2026

Taken by the lane's lead at `0d5ed74ac`, in a window when no builder was working, by the lane's scratch script
`last-view/measure.sh` (its table by `last-view/measure-table.mjs`; the results in `lead-measures/last-1`), on the
graphics card (ANGLE over Vulkan, the NVIDIA L4), at a load of 1 to 3. Its table marks every case void for two
processes on the measuring processors: they were the lane's two idle local servers of the viewer, moved to other
processors since; the numbers stand with that said. Each time is a median of the tool's own repeats, the 95 in 100
under in brackets.

| | Frames read | First picture | Every model at its level | Between frames while playing | A playing frame's draw calls | Its triangles | Heap after the seeks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32 bodies, their own recorded shapes, the viewer's own opening | each body's `frame()` | 2.13 s | 2.13 s | 17 ms (27 ms) | 9 | 86,019 | 18.0 MiB |
| 32 bodies by their models, the viewer's own opening | `framesAt` | 2.04 s | 3.03 s | 29 ms (45 ms) | 57 | 4,706,371 | 22.6 MiB |
| 32 bodies by their models, opened as the package's hints ask | `framesAt` | 2.95 s | 3.44 s | 21 ms (33 ms) | 10 | 734,178 | 23.5 MiB |
| 256 bodies, their own recorded shapes | each body's `frame()` | 3.02 s | 3.02 s | 38 ms (115 ms) | 9 | 147,459 | 21.7 MiB |
| 256 bodies by their models | `framesAt` | 3.22 s | 4.45 s | 108 ms (341 ms) | 8 | 4,462,595 | 33.5 MiB |

A field's check, paced on the page (each a median of three openings; the holds their most; times after the first
picture):

| | First picture | Check began | First held row drawn | Check ended | The reader's longest hold | The page's longest task, while checking | Rows held | Between frames while playing, after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A field of 128 cells an axis, 12 saved times | 1.73 s | 12 ms | 3.76 s | 6.26 s | 17 ms | 57 ms | 12 of 12, each opening | 17 ms (29 ms) |
| A field of 256 cells an axis, 12 saved times | 1.79 s | 15 ms | 27.52 s | 51.26 s | 25 ms | 85 ms | 12 of 12, each opening | 17 ms (20 ms) |

What they say. The 32 bodies opened as their hints ask play at 21 ms, the camera above the medium drawing 10 draws; at
the viewer's own opening, near enough for bodies drawn whole, 29 ms. 256 bodies by their models play at 108 ms, against
113 to 125 ms before `framesAt` and 38 ms as their own shapes: a frame's triangles are not the cost (the 32 bodies at the
viewer's own opening draw more of them within the frame); what is, and its mend, is 18.11. The checks never held the
page past 85 ms while they ran, and the reader's own slices held it 25 ms at most; but a field of 256 cells an axis
showed its first held row 27.5 s after the first picture and ended its check at 51 s: what the page says meanwhile, and
the bodies that play meanwhile, are 18.9 and 18.12. The 128 field was opened from the fixture maker's run (one moving
body); the 256 one from the scale round's (no body), each with one sphere for context.

### 18.9 A field's read never holds the bodies

The parts 18.9 to 18.14 are the view's polish round, built on 10 December 2026 on the branch
`spatial-replay-20-polish-view`, from `spatial-replay-20` at `0d5ed74ac`: what the last round found and left, and what
the lead's measures of it (18.8) show. It changes nothing in the contract, the reader (its resolver included), the
validators, the schema or the fixtures. Another builder mends the reader beside it (a way to say which rows a check holds
first; `framesAt` for the frames a caller wants): neither is merged while this round is built, which reads the reader as
it stands and says, in 18.14, what it would change to use them. Three hands built it: the builder (18.9, 18.12), the
fetches' hand (18.10) and the bodies' hand (18.11).

**What held what.** The lens placed no arm while any of three things was being read: the run's own rows at the time
(its tracks and its domains' arrays: what places its bodies, its parts and a population's members), a field's bricks
(`FieldGuest.waits`) and an exchange's stretch (`ExchangeGuest.waits`). The second and the third are independent of the
bodies: at 256 bodies with the hint's field shown, no arm was placed in 30 frames of play while the field's rows were
read. Every other read was looked for: a body model's level of detail and a machine's file (`BodyChoice.owing`), every
body's trail, the workbench's charts and the paths are pending for the page and hold no placing; the run's own rows hold
the bodies, as they must (a body is never placed from a row that is not read). A population's rows are among the run's
own (its tracks): they still hold the bodies' placing, and the bodies theirs, so that the run's state is shown at one time
and two times never at once. That one was not taken apart this round (placing the bodies while a population's rows are
read would draw its members at another time, or not at all), and how its rows and the bodies' lie in the run's data files was not counted: for the lead. (A population's rows still
holding the bodies' placing stands as built, decided by the lane's lead on 10 December 2026.)

**What is built.** `show` (`src/lenses/spatial.js`) waits for the run's own rows only. A field's bricks and an exchange's
stretch are asked for by their guests (`FieldGuest.asks`, `ExchangeGuest.asks`: what the time needs is asked for and
kept in the store, never waited for); once a read ends, the playhead is shown again where nothing plays, and by the next
frame where the run plays (`SpatialLens.guestRead`: a placing between two frames of play would be read as no motion).
Meanwhile the field shows the picture it drew last, its textures and weight as they were, said with the time it is of,
or, where none of that epoch and member was drawn, the look of loading (`GridSource.stale`, `heldAt`, `heldSide`); never another time's picture as the playhead's. It stands only where it covers what is drawn now (`sameShape`: the same level, box and slab, and the whole grid where a volume or a level surface needs it): a slice moved or turned, a drawing added or a level chosen since needs places its textures do not hold, which the rule would draw as no value, and there the look of loading stands. The card's words of the epoch say "shown as at 0.25 s, while the saved rows of
the time shown are being read" (or "not yet held by the reader's whole check"), the legend keys "Shown as at an earlier
time, said below, until the time shown is held" with its sentence ("The field shown is as at 0.25 s: … The bodies are
placed at the time shown meanwhile."). Only a picture whose rows the run's check under way holds stands so: rows a check
let go held count for nothing (18.2). An exchange's marks stand down meanwhile, said "being read", as they did. Nothing
of the field's drawing, its probe (the time shown's value, or "being read") or its path changed otherwise.

**Held by** the browser check's rows "grids: 16." (on `field-grid`, its check ended, its field's own row files let go and
made slow by the store's hook, 1.5 s each, then 40 frames of play at a quarter of the run's speed): every frame places
the three bodies at the playhead from their own rows (the scene's placings counted, at least 30 of them at times apart;
each body's place at the time placed the reader's own, read), none held; while the field's rows are read it shows the
picture drawn last or the look of loading; the picture drawn last is said with its time on the card and in the legend; the slice moved (across z at 10 nm) while the rows are read stands in the look of loading, never the slice before's picture.
And "reads:" (bodies-in-medium by their models with the medium's level shown, its rows slowed the same way: 40 frames at
32 bodies, and 24 at 256 where the check serves a package of them; every body placed from rows read at each frame, by the
reader's `framesAt`'s own `valid`). Planted: the bodies held while the field's rows are read (the rule before this round); the picture drawn last said as the time shown's (its stale mark dropped); the picture drawn last standing for a slice moved since (its shape not compared).

| Never drawn | Held by | The fault planted |
| --- | --- | --- |
| A body placed from a row that is not read | The run's own rows still hold the placing; every body placed at each frame is placed from rows read (the scene's `valid`, the reader's place) | One body's frame not held by the read (its `valid` naught), the scene taking every frame as held (18.11) |
| A field's last row shown without the time it is of | While the field's rows are read, the picture drawn last is said "shown as at" its time on the card and in the legend, and its state is stale | The picture drawn last said as the time shown's |
| Bodies held while a field's rows are read | 40 frames of play place every body, at times apart | The rule before this round put back |
| The picture drawn last standing for places it does not hold (drawn as no value, said as a held picture) | The slice moved while the rows are read stands in the look of loading | Its shape not compared |

**Rows turned.** "grids: 15.2" and "grids: 15.5": a time whose saved rows the run's check has not held yet, once an
earlier time of the epoch was drawn, now shows that earlier picture, said with its time (each pixel the one it had then,
its textures unchanged, nothing of the time's own row on the card), where the look of loading stood before; each held
the look of loading there. Where nothing of the epoch was drawn ("grids: 15.1"), or the rows drawn were a let-go check's
("grids: 15.6", "15.7"), the look of loading still stands, as before.

### 18.10 A fetch that did not arrive

Built on 10 December 2026 (the view's polish round, point 2). It changes nothing in the contract, the reader (its
resolver included), the validators, the schema or the fixtures: the reader's `httpResolver(base, { fetch })` already
takes a `fetch`, and the page now gives it the view's own.

| What | Where |
| --- | --- |
| The page's fetch of a play package's files: a fetch that did not arrive tried again and waited for, every other answer handed on at once; the waits, their press and the browser online again; an abort; what the check's rows read (`made`, `ended`, `asked`); the faults the rows plant | `src/lenses/spatial_fetch.js` (`FetchWaits`: `get`, `retry`, `end`, `holds`, `held`, `busy`, `plant`; `PAUSES`, `NOT_ARRIVED`) |
| The card's line of the waits, written in place, with its press “Try again” | `src/lenses/spatial_fetch.js` (`FetchLine`, `fetchWords`, `FETCH_STYLES`), `src/lenses/spatial_card.js` (`own`: in the card of a package being read, and under the check's lines) |
| The lens's side: the waits told (`fetches`, as `hints` is), the line made, and on letting go of the package every wait ended with an abort | `src/lenses/spatial.js` (the constructor, `dispose`) |
| The page: one FetchWaits made for each package its server keeps, its fetch handed to the resolver, and to the lens | `src/ui/viewer.js` (`localPackage`, named `pagePackage` since 11 December 2026, the line that makes the `SpatialLens`) |
| Its Node test; its browser rows; the two packages they read | `tests/spatial_fetch.test.mjs`, `tools/lib/spatial_fetch_rows.mjs`, `tools/lib/spatial_fetch_packages.mjs` |

**What it tells apart.** Before this round the page's resolver turned every fetch that did not arrive into the reader's
`path.missing` ("… could not be fetched (Failed to fetch)"), exactly as a file the server says is not there: the reader
noted it, the store kept the failure for good (`ArrayStore.failed`), and the page refused the run and took its picture
down, never to take the refusal back. Now:

- **Handed on at once, as before, and the run refused as the contract says:** a 404 or a 410 (the file is not there:
  `path.missing`, "… is not there (the server answered 404)"); any other answer of the server that is not one of the
  three below (`path.missing` with its status, as before); a redirect (refused: a package's files are where its
  documents say they are; asked for by hand, `redirect: "manual"`, so that it is told apart from a fetch that did not
  arrive, and refused at once as the resolver's own `redirect: "error"` refused it: `path.missing`, "… could not be
  fetched (the server answered with a redirect (302), which is refused …)"); a file whose stated length is over the
  reader's cap (`size.cap`, before any of its body is read, as before); and wrong bytes (the reader's length and digest:
  `resource.length`, `resource.digest`).
- **A fetch that did not arrive** — `fetch` rejecting with a TypeError (the network, the server gone, a visitor offline;
  the browser's own words, "Failed to fetch"), a body that stops part way, or a server answering 5xx, 408 or 429 — is
  never handed to the resolver as a failure. It is tried again by itself after 1 s, 2 s and 4 s (`PAUSES`: four tries in
  about 7 s), and past those it waits: until “Try again” is pressed on the card (the waiting files tried one after
  another, the first at once), or the browser says it is online again (its `online` event). A failure after the visitor's
  press waits again at once.
- **Where the answer says how long to wait** (`Retry-After`, in seconds or as a date; a site's limit on requests says so
  with its 429), its word is kept instead (1 January 2027): the file is tried again by itself once the time is over, and
  none of the three pauses is used up. A date is read against the answer's own `Date`, so that a visitor's wrong clock
  does not matter. The page waits so for 5 min at most (`LONGEST`); past that the file waits for the visitor. While it
  stands, every other file that waits waits for it too, and nothing is asked for that is not needed yet: no rows or
  places ahead of the playhead, and the check asks for the one file it has come to. Files that wait are tried again one
  after another, 150 ms apart (`SPACE`: 400 a minute, where the site's limit is 600 in all). The word ends as the first
  requests leave the site's count, with room for a few files and no more. So after a 429 the check stands until a minute
  has passed since (`COUNTED`), but goes on, a file at a time, for the rows shown: what the site still lets through is the
  picture's.
- **A body that stops part way** is fetched again (waited for as above) and read on from where it stopped: the answer is
  handed to the resolver as soon as its head is in, with the head's length (so a file stated over the cap is refused
  unread, as before), and its bytes come through a stream of the view's own, read only as the resolver reads them. Where
  the fetch again says the file is not there by then, the body ends in the reader's own `path.missing` ("… is not there
  (the server answered 404)"), and the run is refused. The answer is a `Response` whose `arrayBuffer` reads that stream
  with a reader of the view's own (`Arriving`): on the card's Chrome, the browser's own reading of a body of the page's
  making rejects with a TypeError, "Failed to fetch", whatever the stream's error was (an abort, or the reader's
  problem), where a reader of the page's gets the error itself; measured on 10 December 2026, and held in Node by the
  test's rows of an abort.
- **An abort** (a seek the playhead left: the store's own signal; the view let go) ends a wait at once with the abort, as
  `fetch` does, in its pause, waiting for the visitor and in a body's wait alike; nothing is refused for it. Letting go
  of a package's view (`dispose`) ends every wait of it so.

**What the card says.** One line, under the check's lines (and in the card of a package being read, under "Reading the
experiment."), made with the card where a wait begins and written again in place as it goes (its countdown each second
in a pause), never by making the card again; the card is made again only where a line must stand where none stood, or
none where one stood. "A file of the package could not be fetched (runs/solved/data/…bin: Failed to fetch): tried 1
time; tried again in 1 s. Nothing is refused for it while it is waited for.", then "…: tried 1 time; being tried again
now. …", and past the pauses "…: tried 4 times; it waits to be tried again: press “Try again”, or it is tried again when
the browser is online again. …", with the press “Try again” beside the words. On the server's word: "The server has had
many requests and asks for a pause: the page goes on by itself in 22 s. A file of the package waits (runs/…bin). Nothing
is refused for it while it is waited for."; past 5 min "… asks for a pause of 60 min, and by itself the page waits 5 min at
most: press “Try again” to ask now. …". Several at once: "3 files of the package
could not be fetched (the first, …: …): …". The run's whole check is unchanged in what it judges: it reads every data
file, so it stays "being checked" while one of them waits, and is never said sound before it ends.

**The page's list of its packages** (29 December 2026). A site's page reads a package's files only once its release's list
(`packages/index.json`) names the package, and until this day it asked for that list once: a list that did not arrive
refused the package ("… could not be read, so “…” is not opened: load the page again"). It is now asked for through the
package's own waits (`stagedOnly` and `pagePackagesRead` in `src/ui/viewer.js`), as its files are, and the card's line
names it: "The page's list of replays could not be fetched (…): tried 1 time; …". The Experiments landing asks through
waits of its own, says "The list of replays did not arrive.", and offers “Try again”. A list that is not there, or is no
list, refuses the package at once, as before. A list that was read is kept for the page's life; one on its way is never
shared between askers, so that letting go of one package ends its asking alone. Held by `tests/spatial_keep.test.mjs`,
`tests/spatial_fetch.test.mjs` and the site's check, on a staged release (docs/HOSTING_AND_API.md, section 11).

**At rest: the view's choice, open to the lead.** A wait adds nothing to the lens's `pending`: what asked for the file
(the opening, a seek's state, a field's row, a run's check) is pending while it is on its way, as it was, and so while
it is tried again by itself. Past its pauses, a fetch waits for the visitor, and the page is then at rest, the card
saying the wait with its press, rather than "not at rest" for ever: `RunChecks.pending` lets go of a check whose run has a
data file waiting for the visitor (`FetchWaits.holds(run)`), as it lets go of one at a row's gate, and the lens's
`loading` and its seek's `waiting` (in `pending` and in `update`'s return) let go while a fetch waits for the visitor.
Held by the row "fetches: a fetch dropped at every try waits past its pauses…": while the file waits for the visitor, the lens is not pending. What is left over: while any fetch of the package waits for the visitor, a seek that waits on another file still on its way is not pending either (the waits know a file, not who waits on it).

**What the view never draws, held by checks** (`tests/spatial_fetch.test.mjs`, and the browser check's rows that begin
"fetches:"), each with a fault planted that the check must catch:

| Never drawn | Held by | The fault planted |
| --- | --- | --- |
| A run refused for a fetch that only failed to arrive | A field's row file of field-grid's run `solved` dropped once by the browser itself (the DevTools protocol's `Fetch.failRequest`, `ConnectionReset`): the card says it in its pause and as it is tried again (the try again held while the card is read), with the browser's reason; the run's check ends sound, the run plays, no problem is said. Dropped at every try until the press: past its pauses the card says it waits, with the reason and “Try again”, the check still under way and no problem said; the press brings it, and the check ends sound. In Node: dropped once, three times, until the press and until the browser is online again; a 503, 408, 429 and 500 tried again; a body cut off read on | The view's fetch handing a dropped fetch on at once, as before this round (`FetchWaits.plant = "hand on"`): the run refused, `path.missing` |
| A retry that hides a file that is not there | A package with that data file taken away (`field-grid-file-gone`): refused at once, `path.missing` for that file listed on the card, no wait made, the server asked once; one with its bytes changed (`field-grid-bytes-wrong`): refused, `resource.digest`, no wait. In Node: a 404 and a 410 handed on at once, one request; a redirect refused at once; a file stated over the cap refused before its body is read | A 404 tried again as a fetch that did not arrive (`FetchWaits.plant = "not there again"`): a wait made, the run not refused |

And on a phone's window (390 px) in the dark theme, the card's line of a waiting fetch and its press stand whole in the
window, inside the card, its words uncut; the press brings the file.

**Counts** (on the card, 10 December 2026; requests counted at the browser, by the protocol's Fetch domain, and by the
view's own `asked`). The row's file is `runs/solved/data/field-0002-0002.bin` (1,758 bytes: the run `solved`'s level
that is solved at its saved row of 0.25 s, its value and its mask). Dropped once: 5 requests of it (the one dropped, its
try again after 1 s, and the check's reads of it row by row), one wait made, of one try. Dropped until the press: 4 tries
(the first and three by itself, after 1, 2 and 4 s), then the press's, 8 requests of it in all; one wait, of 4 tries.
Taken away: 1 request, answered 404, no wait; bytes changed: 1 request, no wait; each refused as said. With the plant
"not there again", the 404 made a wait (paused, the run still "being checked", no problem said). The Node test: 12
tests in about 0.2 s. The browser rows: 7 checks in 42 to 54 s on the card, three runs running, all passing. Two probes of P's scratch (not
rows): the package's manifest dropped until the press stands in the card of a package being read ("Reading the
experiment.", then the line, 4 tries), and the press opens the package; 24 seeks while playing with field-grid's field
shown read every file through the view's fetch with no page error, no problem said and no wait. The view's fetch adds 14,972
bytes to the published page's code (the module alone, as the page's build makes it, not minified).

**At rest, measured.** While a check's file waited for the visitor, before the lines above, the page said it was busy with
"a run is on its way" (the run's check, `RunChecks.pending`); with the first of them it says nothing: at rest, the card
saying the wait (a probe of the fetches' hand's scratch, not a row).

**For the lead.** The pauses (1, 2, 4 s, then the visitor) and the rule that a failure after the visitor's press waits
again at once are the view's choice; the pauses of 1, 2 and 4 s and then the visitor stand as built, decided by the
lane's lead on 10 December 2026. The view's fetch asks for a redirect by hand (`redirect: "manual"`) so that a
refused redirect is told apart from a fetch that did not arrive; the resolver's words for it are its own. A body that
stops part way is read on by fetching the whole file again and passing over what was already given (no range request:
the contract reserves ranges); where the file changed between, the reader's length or digest refuses it. A published
page offers no package (section 5): nothing of this reaches it. A folder the visitor chose has no network, and is read as
before. The data builder's resolver still turns a fetch that rejects into `path.missing` ("could not be fetched");
on the page only a refused redirect now reaches it so.

### 18.11 256 bodies by their models

**Where a playing frame's time went.** A CPU profile of the page's main thread (the DevTools protocol's sampling
Profiler, 200 µs) over five seconds of play, on the graphics card (ANGLE on Vulkan, NVIDIA L4), each function named by
its module from the page's own bundle: shares of the time sampled, never the page's speed (`polish-view/B/profile.mjs`,
`remap.mjs`). At the opening's view of 256 bodies by their models (the lead's case, the many-bodies-3 round's packed
`medium-taxon` at 1 s; bodies-in-medium at 256 bodies with `opening=viewer` at 0.25 s gave the same within a per cent),
each body 3.5 to 5 pixels long on the screen, the share of the time not idle (the page was never idle):

| Part of a playing frame (with what it calls) | 256 by their models, before | after | 256 as their own shapes, before | after |
| --- | --- | --- | --- | --- |
| Native work no script is named for ("(program)") | 41 | 44 | 59 | 53 |
| The lens's sharpness: each turning part's angle read (`sharpen`, `sweptTurns`) | 10.4 | 0.35 | 8.8 | 0.6 |
| The bodies placed (`BodyScene.place`, all of it) | 21.1 | 5.7 | - | - |
| of which each sweep's tone written into its vertices (`SweptBody.tint`) | 16.6 | 0.3 | - | - |
| of which the sweeps shown, placed and batched | 1.3 | 0.2 | - | - |
| Every frame read at once (the reader's `framesAt`) | 8.1 | 21.4 | - | - |
| The touch of every track, in the placing and again in the prefetch (`show`, `prefetch`: the builder's) | 6.8 | 16.9 | 8.1 | 29.8 |
| The card's table of values (`SpatialCard.readout`) | 6.9 | 3.3 | 14.6 | 1.9 |
| The draw (`Stage.draw`) | 3.0 | 6.1 | 1.0 | 2.4 |
| The labels | 0.1 | 0.1 | 0.1 | 0.1 |

Each part is counted with what it calls. Where an after column's share is larger, the frame is shorter and the part's own
work the same: the reader's read and the placing's touches were not touched. The levels assigned, the levels judged, the
beads (none drawn without a display), the labels and the outline are each under a third of a per cent; the instance rows
written (`RodBacterium.placed`) about one. Native work stood at two fifths to three fifths in every case, 32 bodies'
included. With the card hidden it fell from 45 to 35 per cent of the busy time at 256 bodies by their models: about a
quarter of it is the card's table of 1,536 rows, laid out again after its values are written, and the rest the sampler
does not name (the browser's own work on the page's thread). With the draw finished on the card at each frame
(`gl.finish`), the draw is 6 per cent: the graphics card does not hold the frame back.

**A turning frame is read only where something drawn stands on it.** The lens read how sharply every turning frame of a
run is drawn at every playing frame, whatever stood on it (`sharpen`, `spatial.js`): as their own shapes, bodies-in-medium
draws nothing on its turning frames, and the lens read their angles all the same. It now reads a frame's angle only
where the arm's scene draws something on it (`ArmScene.wantsSharpness`): a shape of its own on that frame, or a body
model's turning part. Every other turning frame is left unread for the placing and drawn sharp
(`ArmScene.skipSharpness`), never as it was last read. Counted by the lens playing in Node (no screen): as their own
shapes, the angles read at a playing frame fall from a mean of 1,579 (2,560 at most) to none at 256 bodies, and from 197
(320) to none at 32, and the reader's answers made at a frame from a mean of 5,205 to 2,048 at 256 and from 651 to 256
at 32. By their models the counts are as before where there is no screen to judge on.

**A body a few pixels on the screen, or wholly off it.** Such a body is placed whole by the frames read (its body and each
turning part where the scene's one read of its frames puts them, bit for bit, as before) and drawn as itself at its level:
its silhouette and each thread a line one pixel wide at its recorded angle, at its whole share. But no turn of its parts
can be seen there, sharp or blurred, so the lens reads no angle of them for their sharpness, and what they sweep is
neither shown nor placed (`BodyScene.judge`, `UNSEEN_PIXELS`, `src/lenses/spatial_body.js`). The view judges it at each
placing, for each body, before its parts:
- **a few pixels**: the whole room a turning part sweeps (the model's `turnRoom`: a thread's helix across, the thread's
  own width with it, 0.43 µm for the rod's 0.2 µm wave and 30 nm thread) is no wider than `UNSEEN_PIXELS`, one pixel
  drawn (the width of the line a far thread is drawn as, which then covers all it sweeps; the stage draws as many pixels
  as the screen has to the page's, up to two, so on such a screen the bound is half a pixel of the page's), at the body's
  nearest reach to the camera (its middle's distance less the model's whole reach, its threads and all). For
  bodies-in-medium's rods, 2.5 µm long, that is a body under about 5.8 pixels drawn: well inside the model's first level
  ("far", under 36 pixels long), where a thread's helix is up to about 6 pixels across and its turn can still be seen, so
  the first level alone is not the bound. At the opening's view of 256 bodies (a screen of one drawn pixel to the page's)
  every body is 3.5 to 5 pixels long, its room 0.6 to 0.85 pixels;
- **wholly off the screen**: the sphere of the model's whole reach about the body's middle lies outside the camera's view,
  the camera taken where it stands at the placing (its matrices brought up to date first, not left as the last frame drawn
  left them).
A body drawn whole or near (the model's level above the first), and a body the visitor holds (chosen, under the pointer,
kept in the middle, or marked by an entry chosen; or any of its parts so: `SpatialLens.heldIn`, `BodyScene.hold`), is read
and swept as before at every size. The lens reads by the judgment of the placing before (`BodyScene.turnUnseen`, from
`sharpen`, which runs before the scene is placed); the body judges again at this placing, and a part whose body has grown
past the bound since reads its angle then, from the lens's same stretch, once (`ArmScene.sharpnessOf`), so that no part is
drawn sharp or swept from an angle not read at the frame drawn. Without a screen (a lens with no stage: the Node tests and
tools) nothing is judged, and every part is read and swept as before.

**What a placing writes no more.**
- What a part sweeps took its part's tone (its recorded state's) into every vertex of its own geometry at each change of
  tone (`SweptBody.tint`), though a batch draws it by its instance's colour: at 256 bodies, 1,280 forms of hundreds of
  vertices each at every change of the parts' states, the largest single share of the frame (16.6 per cent at the
  opening's view, 31 near one body). A form now writes its vertices only while it is shown, and the colour last asked as
  it is shown again (`show`); a hidden form keeps the colour asked.
- The swept forms' batches looked up each body of revolution's batch by a key written afresh at every placing
  (`SweptBatch.bodyBatch`, a string for each of up to 1,280 sweeps): each now keeps its two batches once found. The turn
  of a sweep's own axis onto the turn's axis was worked out at each placing (`SweptForm.place`): it is worked out once.
- The model's longest body and its whole reach were worked out at each ask (`RodBacterium.span`, `reach`: an array a body
  a frame for the levels): once, as the model is made.
- **The card's table of values** has a row for each track: at 256 bodies 1,536 and more (each body's pose, each part's
  angle). While the run plays it was written whole at most four times a second, and the page then laid the whole table out
  again. Now, while the run plays, only its rows on the screen are written (an IntersectionObserver over each row's first
  cell, one for each table made: `SpatialCard.rowsShown`), a row that comes onto the screen is written at once at the
  playhead, and every row is written as before once the run stands still; a cell's title is written only where it
  changed (`valueRow`). A row off the screen while the run plays keeps the value it was last written with until it comes
  onto the screen or the run stops (a reader of the page's text that walks off-screen rows meanwhile reads those values).
- **The read ahead** (`SpatialLens.prefetch`, the builder's) touched every track of the run at every frame of play, beside
  the placing's own touch (2,570 calls a frame at 256 bodies, 12 to 17 per cent of the frame after the mends above): it
  now asks again only once the time ahead has moved on a quarter of a second of play at the speed shown. Held by a row of
  the view's Node test of 32 bodies played (`tests/spatial_view.test.mjs`): over 30 frames a sixtieth of a second apart, at
  most three frames touch the tracks twice (each did before). The placing's own touch of every track at every frame
  stays: it is how the placing learns what the time needs; one call of the reader's over every track would take its place.

**Counted** (counts, not times). In Node (`tests/spatial_body_models.test.mjs`, the lens playing 30 frames a sixtieth of a
second apart, its screen a camera of the test's own): at 32 bodies, far (every body's room under half a pixel) no angle
read, no sweep shown or placed, every thread at its whole share; before (planted: the view judging every body seen, as it
did) 160 angles read, 320 samples, 160 sweeps shown and placed a frame; far with body 5 chosen its 5 parts read, swept and
placed; near body 9 (1.5 of its lengths off it) 140 read and swept. At 256 (where a package of them is given): far none;
before 1,280 angles read, 2,560 samples, 1,280 sweeps; body 5 chosen its 5; near body 9 its 5 (the rest off the screen).
On the card (`bodies: 14.`, 30 playing frames at 256 bodies): at the opening's view no angle read and no sweep, 7 draws
and 2,824,195 triangles a frame (the silhouettes alone; before, 8 draws and 4,462,595 with 1,280 sweeps drawn); far off the
same; far with body 5 chosen 5 read and swept, 10 draws and 2,836,071 triangles; near body 9, 25 parts read and swept
(the bodies near enough to be seen), 2 bodies whole, 35 draws and 4,941,507 triangles. The card's table of 256 bodies'
values, 1,285 rows, its first five on the screen: over a play of up to 30 frames (stopped before the run's end), 4 rows
written, each on the screen; paused, 1,280 written, 1,276 of them off the screen (at 32 bodies: 165 rows, 4 written while
playing, 160 paused). At 32 bodies the row holds the same at the opening's view (bodies about 47 pixels long, none under
the bound: 160 angles read and swept, as before), far off (32 under the bound, none read, 7 draws and 353,027 triangles)
and near body 9 (130 read and swept; the bodies whose whole reach lies off the screen not read).

**How many bodies drawn by their models play within a frame.** Reckoned, not measured (the lead measures): the parts of
the frame this round did not touch (the reader's read of every frame, the touch of every track, the prefetch) took about
2.6 times the share after that they took before, so the frame is about two fifths of what it was. In the lead's measure
before (108 ms between frames at 256 bodies) the reader's read of every frame was 8.8 ms and the touches with the
prefetch 7.3 ms; after, they are 21 to 24 and 17 per cent of the frame (two profiles of the opening's view, one with
another hand's browser processes beside it and one with none), which puts the frame at about 35 to 46 ms. Of that frame,
the parts that grow with the bodies (the read of every frame, the touches, the bodies placed, the card's rows, the lives
asked, the draw of the silhouettes) are about 55 per cent, about 0.08 to 0.1 ms a body, and the rest (16 to 20 ms) is the
page's whatever the bodies. So 256 bodies a few pixels across play at about 35 to 46 ms between frames, and about 130 to
200 play within a frame of 33 ms (the lead's mark for 32 bodies, which played in 28); within a frame of 17 ms, the page's
own part leaves none. The next cuts are not the
view's bodies': the reader's read of every frame (its 1,280 phase tracks of one entity each, each read as a row of its
own: `entityRows`, `locate`, `row`), and the touch of every track at every frame in the placing and again in the prefetch
(2,570 calls a frame at 256 bodies, each entity's id matched against a member's pattern: `memberParts`).

**Held by checks.** The Node test "a body a few pixels on the screen, or wholly off it, ..."
(`tests/spatial_body_models.test.mjs`) and the browser check's rows "bodies: 14." (`tools/lib/spatial_bodies_rows.mjs`,
`unseenRows`, run by `bodiesRows` after row 13, at 256 bodies where the check serves a package of them and at 32
otherwise), each with its faults planted:

| Never drawn | Held by | The fault planted |
| --- | --- | --- |
| A body placed from a row that is not read | At each of 30 playing frames, at the opening's view, far and near: every body shown exactly where the scene's one read of its frames holds its frame (`valid`), at the place that read gives, bit for bit; in Node, every body's and part's turn the reader's `frame()`, bit for bit | One body's frame not held by the read (its `valid` naught), and the scene taking every frame as held |
| A part's sweep, or its sharpness, from an angle not read at the frame drawn | Every sweep shown or placed is of a part whose phase track the lens read for that frame; each body under the bound (its room worked out by the check from the model's thread and the camera's own numbers), not whole and not held, has no angle read, nothing swept, and its threads at their whole share; each body over it and in view is read | A far body's sweep drawn from an unread phase (the lens leaving its angle unread, the model drawing its sweep as if swept to the full); in Node, the view judging every body seen, as before: every far body's parts read and swept again |
| A body held, near or whole left unread | Body 5 chosen, far: its parts read and swept at every frame, no other under the bound; near body 9: its parts read and swept | (each held at every frame) |
| A value on the screen not written while the run plays | The card's table at 256 bodies over 30 frames of play: only rows on the screen written, some of them; paused, every row written at the playhead, those off the screen among them | No row written while the run plays |

No row or test was turned: every earlier "bodies:" row passes as it was (60, and 68 with this part's 8), and so do the
rows of exchanges, trails, charts, rods and the whole picture (27, among them "rods:", which holds the card's table of
many values written in at most four frames a second and the layout read at most once a frame), and the Node tests of the
body models, the bodies' scene and the view (the view's test of a shaft's sweep reads its vertices' colour while it is
shown, which it still is). Row 13 at 256 bodies holds its bound on the angles read (at most two a part a placing) with
none read now at the opening's view: it still bites at 32 bodies and in Node.

**With the reader's `framesAt` for the frames a caller wants** (the other builder's, not merged while this was built): the
lines the view would change.
- `src/lenses/spatial_scene.js`, the constructor: `this.typedFrames = typeof run.framesAt === "function" && (Boolean(body)
  || this.shapes.some((shape) => turned(shape.frame_id)))` becomes `this.typedFrames = typeof run.framesAt === "function"`,
  and beside `this.frameRead` the frames the scene places are listed once (`this.frameWant`: each frame a shape the scene
  draws stands on, each body's frame and each turning part's frame of the body model; the reader adds their parents, or
  the list holds them), with the options made once: `this.frameAsk = { ...this.frameRead, frames: this.frameWant }` (by
  the name the reader gives the list).
- `readFrames`: `this.run.framesAt(time, side, this.frameRead)` becomes `this.run.framesAt(time, side, this.frameAsk)`.
- A run's own shapes on its bodies alone then read every frame typed too, the pose tracks alone (no phase track is
  wanted): the choice of 18.3 settles, and the Node test's count "as their own shapes" (`tests/spatial_body_models.test.mjs`,
  "many bodies placed from one read of every frame": `[0, n, 0, 0]` for framesAt, frame, pose, sample) turns to one
  `framesAt` and no `frame`.
- Bodies under the bound still need their turning parts' frames, to draw each thread at its recorded angle. Drawn instead
  as what it sweeps at that size (a line along the part's axis from its foot, which no angle turns: the room is under a
  pixel across, so the two are the same pixels), no phase track of such a body would be wanted: the list would then be
  written in place at each placing from the judgment of the placing before (`BodyScene.unseen`), and a body grown past the
  bound read its parts' frames alone that placing (`frame()`), as `sharpnessOf` reads a sharpness. A choice for the lead:
  it changes what is drawn of a far thread (its line straight rather than its helix at a pixel); at the opening's view of
  256 bodies it would take the reader's read of every frame from 1,537 frames composed and 1,280 phase rows to 257 frames
  and none.

**Choices, open to the lead.** `UNSEEN_PIXELS` is one pixel (the line's width); a pixel and a half (where the model draws a
thread as that line instead of a tube to scale: its "near" level from 125 pixels of a rod's length) would take bodies up
to about 8.7 pixels long. A body wholly off the screen is judged by the sphere of the model's whole reach, so that a thread
that reaches into the window from a body outside it is still read. A held body is read at every size. The card's rows off
the screen are not written while the run plays.

**Not built:** a coarser silhouette for bodies a few pixels long (17.5's next cut: at 256 bodies the silhouettes are all
the triangles now, 2.8 million); the matrices of the 1,280 hidden sweeps' own meshes are still kept by the scene graph at
each frame (three.js's `updateMatrixWorld`, about 2 to 3 per cent).

### 18.12 What the page says while a large field is checked

The reader's whole check reads every data file of the run first, each once, then each saved row of its fields; a field
is drawn at a time only once the check has held that time's rows (18.2). On a field of 256 cells an axis the first held
row was drawn 27.5 s after the first picture (18.8). Until the reader could be told which rows to hold first (the other builder's work, 18.14; told since
18.15), the card says how far the check is, in the reader's own counts, and the bodies play meanwhile
(18.9):

- While no row of its fields is held yet: "Being checked whole by the reader: 0 of the 12 saved rows of its fields held
  so far, those of the time shown first (the check reads the run's other data files before its fields' rows, and its
  store has fetched 37 of the run's 120 data files since the check began)." ("…, those of the time shown first" and the
  other data files read before the rows since 18.15; this round wrote "(the check reads each of the run's data files
  first, and its store has fetched 37 of the 120 since the check began)".) It is not said to be sound until the check ends. A field is drawn at a time once the check has held that
  time's saved rows: until then the field drawn last stands, said with the time it is of, or the look of loading, and
  the bodies play meanwhile." The count of data files is the run's store's own (`store.held().fetched`, since the check
  began; a file the page fetched to draw counts too, and none is counted past the run's data files), of the run's data
  files (the reader's index).
- Once a row is held: "3 of the 12 saved rows of its fields held so far", as before.
- The line is written again in place twice a second while the check runs (`RunChecks.begin`: the check reads its data
  files with no pause of its own between them, so that its pauses alone would leave the line still), never by making the
  card again; the reader's pauses and `onProgress` write it too, as before.

Where a field's rows are held as the check goes, the field shows each time's picture once held, and the picture drawn
last, with its time, at a time not yet held (18.9). Held by the browser check's row "grids: 15.9" (the run's check held
at its first pause, before any row: 30 frames of play place its bodies at the playhead, none held; the card's line says that the check reads the run's data files first, with the store's count of them since it began, of all of them (since
18.15: the rows of the time shown first, the run's other data files before its fields' rows), and that
a field is drawn once held, the bodies playing meanwhile; the field stands in the look of loading), and by "grids: 15.2"
as turned (18.9).

### 18.13 The polish round's rows, never-draws and choices

**Rows turned** (each with what it held before): "grids: 15.2" and "grids: 15.5" (18.9: the picture drawn last, said with
its time, where the look of loading stood); the row "fetches: a fetch dropped at every try…" (18.10, the fetches' hand's
own, new this round) holds the page at rest while the file waits for the visitor, added by the builder with the rule. None other: every earlier row of "grids:", "fields:", "exchanges:",
"bodies:", "modelled:", "comparisons:", "hints:" and "whole:" passes as it was. "bodies: 13." at 256 bodies holds its
bound on the angles read with none read at the opening's view (18.11); it still bites at 32 bodies and in Node.

**Rows and tests added:** "grids: 16." and "grids: 15.9" (18.9, 18.12), "reads:" (18.9), "fetches:" (18.10), "bodies:
14." (18.11); the Node test of the view's fetch (`tests/spatial_fetch.test.mjs`, 12 tests in about 0.2 s: the fetch is new
code), a row in the view's test of a field on a grid (18.9) and a test in `tests/spatial_body_models.test.mjs` (18.11,
about 1.1 s at 32 bodies and 10 s more where `CELLS_MEDIUM_256` is given).

**The brief's four "never draw"s**, each held by a check with its fault planted: a body placed from a row that is not read
(18.11: one body's frame not held by the read, the scene taking every frame as held; and the run's own rows still hold
the placing, 18.9); a field's last row shown without the time it is of (18.9: the picture drawn last said as the time
shown's); a run refused for a fetch that only failed to arrive (18.10: the view's fetch handing a dropped fetch on at
once); a retry that hides a file that is not there (18.10: a 404 tried again as a fetch that did not arrive).

**Choices, open to the lead:** the picture drawn last stands while a field's rows are read, said with its time, rather
than the look of loading (18.9: stands as built, decided by the lane's lead on 10 December 2026); the run's own rows (its
bodies, its parts, a population's members) still hold each other's placing, read together at one time (18.9: stands as
built, decided by the lane's lead on 10 December 2026); the card's count of a check's data files is the store's own count of fetches since the
check began (18.12); the fetch's pauses and its rest rule (18.10); `UNSEEN_PIXELS` and what a held body is (18.11).

### 18.14 With the reader's two new calls; what it costs: to be measured

**What the view would change to use the reader's two new calls** (the other builder's, not merged while this round was
built; both are used since the view's round that followed: 18.15, 18.16):

- *`framesAt` for the frames a caller wants*: the lines of 18.11, "With the reader's `framesAt` for the frames a caller
  wants" (the scene's `typedFrames`, a list of the frames it places made once, `readFrames` passing it).
- *A way to say which rows a check holds first* (by the name and form the reader gives; written here as `first`, a list
  of saved rows as `run.fieldRows` gives them):
  - `src/lenses/spatial_checks.js`, `RunChecks.begin`: `run.verify({ slice: RunChecks.slice, signal: entry.stop.signal,
    pause: () => this.pause(entry), onProgress: (step) => this.progress(entry, step) })` becomes the same with `first:
    this.firstRows(entry.run)`.
  - A new `RunChecks.firstRows(run)`: for the field the page shows (`this.view.fields.id`) where the run gives it, its
    saved rows at the playhead and at the saved times either side of it (`run.fieldRows(field, time, side)`), in that
    order; none where no field is shown.
  - `RunChecks.place` (or the lens's `seek`, where the visitor moves the playhead while a check runs): the rows of the new
    time told to the check under way (the reader's call for it, if it gives one), so that they are held next.
  - `RunChecks.said`, while no row is held: "the rows of the time shown are held first" in place of the count of data
    files fetched, where the reader holds rows before it has read every data file.
  - Nothing else: a row is still drawn only where `fieldRowsHeld` is true (18.2), and the picture drawn last still stands
    meanwhile (18.9).
- The view's fetch (18.10) changes for neither.

**What it costs: to be measured.** Not measured by the builder: the lane's scratch holds `polish-view/measure.sh`, for the
lead to run in a window when no builder is working, with `polish-view/measure-table.mjs` for its tables. Its cases, each
opening named in the address: 256 bodies at 1 s (the many-bodies-3 round's packed copy) by their models and as their own
shapes; the same by their models with the medium's level shown, its rows let go before each play so that each play reads
them as it goes (`--read-field`); and a field of 128 and of 256 cells an axis, each of 12 saved times with one moving body
(the fixture maker's `--grid N --saved 12`, packed by the packager, made by the script the first time), opened at 0 s with
its level shown and the page asked to play at once (`--play-open`), each run's check measured as the page runs it
(`--check`): the first picture, when the bodies first moved, when the check began, when its first held row was drawn and
when it ended, the reader's longest hold and the page's longest task. `tools/measure_spatial.mjs` takes `--opening`,
`--check`, `--play-open` and `--read-field`, records every failed request with the browser's reason and how each arm
reads its frames (`frames_read`); the table marks a case void where another's process or browser stood beside it, the
page logged an error, a request failed, or an opening's check did not end sound.

### 18.15 The rows a check holds first

The view's last round of revision 2.0, built on 10 December 2026 on the branch `spatial-replay-20-two-calls`, from
`spatial-replay-20` at `5cdd840a5`: the view on the reader's two new calls (`FIELDS.md`, "The reader's loose ends, 10
December 2026"). It changes nothing in the contract, the reader or the validators.

**What is built** (`src/lenses/spatial_checks.js`). Before a run's check begins, and again wherever the playhead moves or
the field shown changes while it runs (the lens's `show` calls `RunChecks.asks`), the check is asked to hold first the
saved rows of the field the page shows, where the run gives it: at the playhead (the arm's own time, on its side), then at
the field's saved time just after it and the one just before it (while the page plays, the rows ahead of the playhead
instead, since 19.12) (`RunChecks.shownAt`, `firstWants`, `ask`; the reader's
`run.fieldRowsFirst`). It is asked again only where what it asks changed: the field shown, or the playhead's saved rows
(the reader's `fieldRows`; its time and side while the field's saved times are not read yet), so that a play between two
saved times asks nothing. The check's own pauses (one after each row it holds, at least) and the card's line, written
again twice a second while the check runs, ask too, so that the times either side are added once the field's saved times
are read, though the page stands still. The card says it: "…saved rows of
its fields held so far, those of the time shown first…". A row is still drawn only where `fieldRowsHeld` is true (18.2),
and the picture drawn last stands meanwhile (18.9). **The view's budget wrapper is gone** (`pin` and its letting go): it held the store's budget
at no limit while a check ran, which lifted the budget the reader now keeps itself (18.2).

**Held by** the browser check's row "grids: 15.10" (on `field-grid`, its check held after each step, `solved-level`
shown at 0.75 s): asked before the check begins, the first row the check holds is 0.75 s's, and the card says the time
shown is held first; held there (one row of the field held), the playhead sent to 0.25 s, the next row the check holds is
0.25 s's; the check then ends sound. Planted, each caught and held again: the rows shown not asked for (the check's own
order: its first row another); the ask not moved with the playhead (the next row another than 0.25 s's).

**Before the tracks (the reader, 12 December 2026).** The check took the rows asked for first only when it came to the
fields, after the population tables and every track's rows, so on a run of many tracks a page that shows a field showed
the look of loading long after its first picture (the lead measured, on the demonstration package of 32 bodies and 108
turning parts with one field of 241 saved rows, the first picture at 5.0 s and the first row of the field held at
40.6 s, the tracks done at about 18 s). The reader's whole check (`RunView.verify`, `verifyHeld`; the fields' part in
`grid_reader.js`, `gridCheck`) now holds them as soon as it can take them: once
the run's data files that hold no field's rows are read, before the tables and the tracks' rows, and asked for again
after each track's step (a page changes what it asks as its playhead moves); then it goes on in its own order. A
segment's saved times the tracks' loop has not reached yet are read for them as that loop reads them, saying nothing.

What does not change: the verdict, every code and word, and their order (what the rows asked for first would say, a
present mask's words or a data file that cannot be read, is kept and said where the check has always said it, after the
tracks; the fields' words are said once every row is read, in the order of the rows, as before); "sound" still means
every row held; a row asked for first whose own checks fail is failed at once; `fieldRowsHeld`, `fieldRowsFirst`,
`firstRowsNow` and `check.held`, their meaning and shape; the store's budget and the pins. A check asked for nothing first
takes the same steps in the same order as before.

Counted by the check's own steps, in Node with a pacer that gives the thread back at every step, on the demonstration
package (the data builder's counts): asked for the row at 0 s before the check, that row was held after 124 of the
check's 846 steps and 1,852,538 of its 2,927,738 units of work, with every one of its 115 tracks' rows checked before;
now after 8 steps and 4,480 units, with none. Asked for a saved row further on at every pause (as a play at 1x asks):
before, none of the 241 rows was held before the last track's step; now 80. The check's whole work is the same in both:
846 steps, 2,927,738 units. Held by rows of `tests/spatial_replay.test.mjs` (the paced check's test: on `field-grid` and
`bodies-in-medium`, the row asked for first held before any track's step, a row asked for between the tracks' steps held
before the next, the steps asked for nothing as before; planted, the old order put back fails the first; a bad row asked
for first, not finite or of a mask's value 2, is never held and the run refused in the words of the check asked for
nothing; and the breaches' test: on every package with a field on a grid, sound and broken, each run's words and their
order the same asked for rows first or not).

The card's line in `src/lenses/spatial_checks.js` ("the check reads the run's other data files before its fields'
rows") is still true as it stands: those files are still read first.

**Rows turned:** "grids: 15.1" (the store's budget while the check runs: it held the budget at no limit, the view's
wrapper's; it holds now that the budget is the page's own, no limit set, and that the page letting the field go evicts
nothing the check reads on in, the reader keeping it pinned); "grids: 15.9" (the card's words: it held "the check reads
each of the run's data files first, and its store has fetched N of the M since the check began"; it holds "…held so far,
those of the time shown first (the check reads the run's other data files before its fields' rows, and its store has
fetched N of the run's M data files since the check began)"). And three rows' set-up, their claims unchanged: "grids:
15.2" (the rows of 0 and 0.25 s held and not 0.5 s's: the check now holds the time shown, 0.25 s, first, then 0.5 s, so
the time shown is 0 s while the check goes on to them, and 0.25 s again once it is held there); "grids: 15.5" (the rows
before the planted one held: its gate held the check once 0.5 s's row was held, which was its third; it holds it now once
0 s's is held too, the check taking 0.25, 0.5 and 0 s first, in that order); and "grids: 9." (the probe while level 0's brick is
on its way: the check now holds the time shown's rows first, at every level, and reads them with the picture, so level 0
was held before the press, and the coarsest level held was factor 4's; the row now lets go of every level's files of the
time shown but the drawn level's, factor 2's, before it presses, as the page alone left them).

### 18.16 The frames the scene places, read by `framesAt`

**What is built** (`src/lenses/spatial_scene.js`). The scene reads typed wherever the reader has the call
(`typedFrames`), a run's own shapes on its bodies alone among them: the frames it places, given as a list made once as the
scene is made (`frameWant`: each shape's frame, each body's frame and each turning part's frame of the body model, each
field's frame), and every frame they hang from (`frameWanted`), the options given to `framesAt` made once too (`frameAsk`,
so that the reader works out what the list needs once). The reader composes only those frames and reads only the pose and
phase tracks that place them: a run's own shapes on its bodies alone read the pose track, and no phase track. A frame
asked for that is not on the list (a guest's own) is read alone, once a placing (`frame()`), as every frame is where the
reader has no typed read.

**Counted** (the Node test "many bodies placed from one read of every frame", `tests/spatial_body_models.test.mjs`, 30
playing frames of the scene placed alone, the most a frame asks of the reader; "before" counted on the same code with
the old path taken, `typedFrames` false for the shapes and the list not given for the models, by a script in the lane's
scratch, `two-calls/me/count_frames.mjs`):

| A frame of | Before | After |
| --- | --- | --- |
| 32 bodies as their own shapes (192 frames in the run, 32 on the list) | 32 `frame`, with 32 `frame` and 32 `pose` inside them and 64 `lives` in all; 32 `alive` | 1 `framesAt`, with the pose track once (`posesAt`), no phase track, and 96 `lives` in all; 32 `alive` |
| 256 bodies as their own shapes (1,536 frames, 256 on the list) | 256 `frame`, with 256 `frame` and 256 `pose` inside them and 512 `lives`; 256 `alive` | 1 `framesAt`, the pose track once, no phase track, 768 `lives`; 256 `alive` |
| 32 bodies by their models (192 frames, all 192 on the list) | 1 `framesAt`: the pose track once, 160 phase tracks (`entitiesAt`), 608 `lives`; 1 `entitiesAt` and 224 `alive` | the same |
| 256 bodies by their models (1,536 frames, all on the list) | 1 `framesAt`: the pose track once, 1,280 phase tracks, 4,864 `lives`; 1 `entitiesAt` and 1,792 `alive` | the same |

As their own shapes a frame now asks one call of the reader in place of n, and no `frame`, `pose` or `sample`; the reader
answers from one read of the pose track, in which it asks `lives` twice a body where `frame()` asked it once. By their
models every frame of the run is on the list (each body's and each of its five turning parts'), so nothing changes there.
Each shape is placed where the reader's `frame()` puts it, bit for bit, at three times on both sides, and every body and
part by their models as before (at the test's nine times, on both sides). On the
card, the row "bodies: 13." as their own shapes (at 32 bodies, and at 256 where the check serves them): each of 20
placings reads the frames the scene places at once, asks for no frame alone and no phase track, and places each shape
where the reader's `frame()` puts it, bit for bit; planted, the scene's list given up (every frame and phase track read).

**Rows turned:** the Node test's count "as their own shapes" (it held each body's frame asked alone, n a placing, and no
read of every frame; it holds one `framesAt` with no phase track read, the pose track once).

### 18.17 What it costs: to be measured

Not measured by the builder: the lane's scratch holds `two-calls/measure.sh`, for the lead to run in a window when no
builder is working, with `two-calls/measure-table.mjs` for its tables. Its cases: a field of 128 and of 256 cells an axis
(the polish round's packages, 12 saved times from 0 to 1 s and one moving body) opened paused at 0.5 s, in the run's
middle (between its sixth and seventh saved times, which the check's own order takes sixth and seventh), with its level
shown, each run's check measured as the page runs it (when the first held row was drawn, whether the first row the check
held was the time shown's, as the measuring tool now records it: `checks.first_held_the_time_shown`, from
`RunChecks.measures`; when the check ended, the reader's longest hold and the page's longest task); and 256 bodies at
1 s, as their own shapes and by their models.

### 18.18 What it costs: measured, 10 December 2026, after the polish round and with the reader's two new calls

Taken by the lane's lead with the builders' two scratch scripts, on the graphics card (ANGLE over Vulkan, the NVIDIA
L4). Each time is a median of the tool's own repeats, the 95 in 100 under in brackets; a field's times are medians of
three openings, counted from the first picture, and its holds are their most. The scripts mark every case void for
processes of others seen on the measuring processors; what they were is said with each table, and the numbers stand
with that said.

**After the polish round** (`polish-view/measure.sh` at `5cdd840a5`, results in `lead-measures/polish-1`; load 1 to
2.4; the two processes seen were idle sessions at under one hundredth of a processor):

| | Frames read | First picture | Between frames while playing | A playing frame's draw calls | Its triangles | Heap after the seeks |
| --- | --- | --- | --- | --- | --- | --- |
| 256 bodies by their models | `framesAt` | 3.38 s | 36 ms (63 ms) | 7 | 2,824,195 | 34.0 MiB |
| 256 bodies, their own recorded shapes | each body's `frame()` | 2.97 s | 27 ms (50 ms) | 9 | 147,459 | 21.8 MiB |
| 256 bodies by their models, the medium's level shown, its rows read during each play | `framesAt` | 3.59 s | 62 ms (438 ms) | 9 | 2,824,197 | 34.6 MiB |

| | First picture | Bodies first moved | Check began | First held row drawn | Check ended | The reader's longest hold | The page's longest task, while checking | Between frames while playing, after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A field of 128 cells an axis, 12 saved times, played at once | 1.55 s | 41 ms | 15 ms | 3.63 s | 3.56 s | 32 ms | 73 ms | 17 ms (23 ms) |
| A field of 256 cells an axis, 12 saved times, played at once | 1.80 s | 39 ms | 14 ms | 26.63 s | 26.56 s | 24 ms | 63 ms | 17 ms (21 ms) |

What they say. 256 bodies by their models play at 36 ms where 18.8 measured 108 ms, and as their own shapes at 27 ms
where it measured 38 ms: 18.11's reckoning of 35 to 46 ms held. With the medium's level shown and its rows read during
the play the bodies move throughout, at 62 ms, the slowest frames in twenty at 438 ms. A field's check ends in half the
time (26.6 s where 18.8 measured 51.3 s at 256 cells an axis), the reader fetching each row's file once; the bodies
move 39 to 41 ms after the first picture, whatever the field; and the first held row was still drawn only as the check
ended, which 18.15 mends.

**With the reader's two new calls** (`two-calls/measure.sh` at `c0e370294`, run twice, results in
`lead-measures/two-calls-1` and `two-calls-2`, the first run's number before the second's; load 3 to 16 and 5 to 12,
the engine's tests running on the machine's other processors, two to five processes of others seen on the measuring
ones):

| | Frames read | First picture | Between frames while playing | A playing frame's draw calls | Its triangles | Heap after the seeks |
| --- | --- | --- | --- | --- | --- | --- |
| 256 bodies, their own recorded shapes | `framesAt`, the frames placed | 3.49 s, 3.25 s | 24 ms (47 ms), 26 ms (47 ms) | 9 | 147,459 | 22.2 MiB |
| 256 bodies by their models | `framesAt`, the frames placed | 3.42 s, 3.80 s | 37 ms (70 ms), 38 ms (66 ms) | 7 | 2,824,195 | 34.1 MiB |

| | First picture | Check began | First held row drawn | The first row held was the time shown's | Check ended | The reader's longest hold | The page's longest task, while checking | Between frames while playing, after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A field of 128 cells an axis, 12 saved times, opened paused at 0.5 s | 1.56 s, 1.53 s | 14 ms, 16 ms | 831 ms, 818 ms | 3 of 3, 3 of 3 | 3.06 s, 3.09 s | 29 ms, 22 ms | 60 ms, 59 ms | 17 ms (21 ms), 17 ms (21 ms) |
| A field of 256 cells an axis, 12 saved times, opened paused at 0.5 s | 1.74 s, 1.71 s | 13 ms, 13 ms | 5.62 s, 4.95 s | 3 of 3, 3 of 3 | 26.85 s, 26.48 s | 23 ms, 28 ms | 74 ms, 71 ms | 16 ms (21 ms), 17 ms (22 ms) |

What they say. The row a visitor looks at is the first the check holds, in every opening, and it is drawn 0.8 s after
the first picture at 128 cells an axis (3.6 s before) and 5 to 5.6 s after it at 256 (26.6 s before); the check's whole
length is as it was. The page was never held past 74 ms while a check ran. 256 bodies play as before by their models
(37 to 38 ms) and a little sooner as their own shapes (24 to 26 ms, one `framesAt` a placing), on a busier machine than
the table above was taken on. Not measured: a field read during play with the two new calls, and anything on a machine
without a graphics card.

### 18.19 The four additions to an opening, and the whole picture by a package's hint alone

Built on 10 December 2026 on the branch `spatial-replay-20-opening-view`, from `spatial-replay-20` at `fdc327cad` (the
lead's answers of 10 December 2026, and the data builder's round that built the four as data). It reads what the reader
gives (`pkg.hint()`'s `opening.fields_drawn`, `exchange`, `trails_of` and `select`, each `left` with it; and
`drawnLeft`, `exchangeLeft`, `trailsLeft` and `selectLeft` of `src/spatial/presentation.js`, asked of the runs actually
shown: `PRESENTATION.md`, "Built, the four additions") and changes nothing in the contract, the reader, the validators,
the schema or the fixtures.

| What | Where |
| --- | --- |
| The four applied once, each in the viewer's one form; the address's words that keep them; what each run shown cannot give, said; the card's head | `src/lenses/spatial_hints.js` (`HintChoice.settle`, `given`, `read`, `ask`; `TRAIL_MODE`) |
| What of a hint fell back or was left out, said where the field's, the exchange's and the trails' lines stand | `src/lenses/spatial_field.js`, `spatial_exchange.js`, `spatial_trails.js` (`hinted`, let go at the next choice), `src/lenses/spatial_card.js` (`hintNotes`) |
| The part's card opened as the page opens any; the address's `select` told to the lens before the package is read | `src/ui/viewer.js` (`onSelect`, `packageWords`), `src/lenses/spatial.js` (`setOpening`) |
| What the measuring tool records of what a hint opened | `tools/measure_spatial.mjs` (`hinted`) |
| The packages of a field shown first in ways it cannot take, and of two runs each giving alone what the document names; the rows; the Node test | `tools/lib/spatial_hints_packages.mjs` (`rule-drawn`, `exchange-pair`), `tools/lib/spatial_hints_rows.mjs` (the rows "four:" and "whole:"), `tests/spatial_hints.test.mjs` |

**What it opens, each in the viewer's one form** (the form the address and the card's controls give it, so that the
address the page then writes is the picture's own and a visitor can change every word of it):

- **A field's ways** (`fields_drawn`): the field shown (the first a run shown gives, as before) is chosen as
  `field=<id>;drawn=<ways>` would choose it, in the ways its entry names that the reader knows, or as the viewer's
  default (a slice) where it names none. A way no run shown can take falls back as the address's would: a volume of a
  field given by a rule, or on a grid of one layer along an axis, is not drawn, and where no way named is left the slice
  is. A word the reader does not know (its `said`), and a way a run shown cannot take (`drawnLeft`, asked of that run),
  are said where the field's line stands on the card, in the reader's words ("The package's opening: …"); the word is
  also listed in the card's section of the hints.
- **What moved** (`exchange`): chosen as `exchange=<track>;whose=<entity>` would choose it, for every body or the one
  named, over the viewer's own stretch (the whole run so far; a stretch's length is never a hint's), where a run shown
  records the track as an exchange of what it names; else nothing is chosen. What a run shown cannot give
  (`exchangeLeft`) is said where the exchange's line stands, and in the card's section.
- **The trails** (`trails_of`): every body's trail of the named one's kind, chosen as `trails=<mode>@<entity>` would
  choose it, in the viewer's own way (`TRAIL_MODE`, the last stretch before the playhead, as long as the exchange's
  stretch: a trail's length is never a hint's), where a run shown declares the entity with a recorded place in the
  world; what a run cannot give (`trailsLeft`) is said where the trails' line stands, and in the section.
- **The part's card** (`select`): the part, in the first run shown that declares it (`selectLeft`), chosen as the page
  chooses any part (`onSelect`: the page's own `select`, without a flight, so that the hint's camera and the part it
  keeps in the middle stand), and its card opens; a lens with no page chooses it itself. A part no run shown declares
  is never chosen, and the reader's words say why in the section.
- **Said.** The card's head names each: "Opened as the package suggests: the run “…”, at 1 s, the camera from “From
  above the medium”, “…” kept in the middle, coloured by “…”, the field “…” shown as a volume, what moved, “…”, of every
  body, the trails of every body of the kind of “…”, the card of “…” open, …" (each part by its label).

**How the line is kept, for the four as for the rest.** The address wins word by word: its `field` (with or without
ways), `exchange`, `trails` and `select` each keep the hint's own from being applied, and the card says so ("The address
chose the field, what moved, the trails and the part chosen itself: the package's are not applied."). The page tells the
lens, before the package is read, that the address chooses a part (`setOpening`'s `select`), since the page chooses it
only once the runs are read. What a run shown cannot give is left out for that run and said where it would stand. A
dropped document, or one that could not be read, applies none of the four. `opening=viewer` opens as the viewer would with
no hint, and the press for the viewer's own opening lets them go with the rest. `centre_on`, `select` and `trails_of` are
three things and may name three parts. Applied once: none of the four comes back after the visitor lets it go, through a
seek, the arms built anew, a second arm opened, or a comparison chosen. A stretch of time, a trail's length, a scale's
range, an opacity, a level of detail and a slice's place are never taken from a hint.

**Two runs shown** (`exchange-pair`, from the fixture `field-exchange`: what moved of body-1, an exchange of the second
run alone; the trails of the swarm's member 0 and the card of its member 1, of the first run alone): each is applied where
a run gives it, and left out for the other run, said where the exchange's and the trails' lines stand and, for the part,
in the card's section, in the reader's words.

**The whole picture opens by itself.** `bodies-in-medium` (and `medium-taxon`, its bodies naming the organism of the
viewer's own file, so drawn by their models) opens with no word in the address on its whole picture: its run at 1 s,
the camera from above, body-0 kept in the middle and coloured by the level it met, the level seen through, what every
body took, every body's trail of body-0's kind (body-0's own standing out), and body-0's card. Nothing is left for the
address to add (18.5): the picture the hint alone opens is the one the address that spells the four out opens
(`field=level;drawn=volume&exchange=uptake&trails=last@body-0&select=spatial:swimming:body-0`), the same field drawn the
same ways, the same marks (their count and their sum in each arm), the same trails and the same card, at 32 bodies and
at 256.

**What the view never draws, held by checks** (`tests/spatial_hints.test.mjs`, "the four additions to an opening", and
the browser check's rows that begin "four:" and "whole:"), each with a fault planted that its check must catch:

| Never drawn | Held by | The fault planted |
| --- | --- | --- |
| One of the four applied over the visitor's address | An address naming the field (no ways), what moved of body-1, the whole trails of body-2's kind and body-3's card keeps each; the card says the address chose them | The hint's once spent anew with nothing the address gave, the four laid over |
| Marks of a track the run does not declare as an exchange | `comparisons` (its hint's `speed` no exchange in one run, absent in the other): no exchange chosen, no marks, each run's reason said | The exchange chosen all the same |
| A trail of an entity with no recorded place | `comparisons` (its hint's trails of a body no run places): no trails, the reason said | The trails chosen all the same |
| A card opened on a part the run does not have | `comparisons` (its hint's part no run declares): no part chosen, the reason said | The part chosen on the page all the same |
| A way of drawing a field that the reader left out, drawn all the same | `rule-drawn` (a volume of a rule, and "glow"): the slice, both said at the field's line | The volume added to the field's ways |
| A dropped document's four applied | `medium-dropped`: no field, no exchange, no trails, no card (with the rest of a lens with no hints) | The document's four applied through the view's setters |
| Anything of the four applied twice | Let go by the visitor: none back after a seek, the run shown anew and a second arm opened | The hint's once spent anew as the arms change |

**Choices of the view, the lane's and open to the lead:** the trails a hint opens are drawn the last stretch before the
playhead (`TRAIL_MODE`; the card's other ways are so far and the whole run); the trail that stands out is the part
chosen where one is, as for a visitor's trails, else the one the hint names (with `select` and `trails_of` naming two
parts, the card's part stands out); of the ways a hint names, those a run can take are drawn and the rest fall back, as
the address's `drawn` does (a volume and a level surface of a rule: its level surface); the part is the first run's
shown that declares it; the hint's card opens without a flight; the words of what fell back are said at a line until the
visitor's next choice there; an unknown word is said at the field's line and also listed in the section; the press for
the viewer's own opening lets go of any part chosen, not only the hint's, as it lets go of any field or colour. *As this round left it (mended in 18.21):* with two arms of which one cannot take a way the hint names (a volume of one
run's field given on a grid, of the other's by a rule), the view's one choice of ways kept that way, and the second arm
drew none of the field while it was the only way chosen, though the reader's words said that run draws the viewer's
default (a slice). And the lead's yes to
a sheet of four-cornered faces cut without ear cutting (O26) is not built yet.

**The address the hint leaves.** A part a visitor chooses writes the address at each time the playhead settles at
(`onTime`), so a chosen part carries its time; the part the hint chose does not (`HintChoice.part`), so that the hint
writes nothing into the address by itself (18.1). The press for the viewer's own opening lets go of the part first,
then of the field, the exchange and the trails, so that no time is left behind in the address.

**Rows turned.** "hints: medium-models opens as its hint asks…" and "whole: medium-taxon opens by itself…" held the field
shown against the document's first entry, an id; the fixture's entry is now an object (`{field_id, drawn}`), and they
hold it against the reader's own `opening.fields`, the ids of either form (at `fdc327cad`, before this round, both
failed: 631 of 633 rows passed there, with the hinted package of 256 bodies served). "whole: the whole picture's address
adds only what the hints cannot name yet (the volume, the marks, the trails, the card)…" held that the address
`field=level;drawn=volume&exchange=uptake;last=0.25&trails=last@body-0&select=spatial:swimming:body-0` drew the four
with the rest the hint's; it is turned to "whole: nothing is left for the address to add…" (the hint alone draws the
four) and to the two rows of the same picture by the hint alone and by the address that spells it out, at 32 bodies and
at 256. The Node test "a dropped document is said with its note…": its planted fault (the fixture's reading put in place
of the dropped document) now applies the four too, and the list of what differs gains "the four". The row "bodies: a planted fault is caught: a part of the machine that stands answering with a card of
the Machines side" opened its package again with no word in the address, where the row began with the viewer's own
opening; the hint's four then drew over the press (in the first whole check of this round its fault was caught and the
row did not hold again). It opens again hinted, as before, with what the four add let go as a visitor would (its level
the address's slice, as the hint drew it before; no exchange, no trails, no part chosen), its claim unchanged: opened as
the viewer's own instead, the sweep's row after it lost the hinted camera's framing of body 9's rings (18.7) and did not
hold, in the second whole check. The rows that begin "modelled: motor:" (`tools/lib/spatial_modelled_rows.mjs`, the
owner's sentence and the machine at the foot, with their three planted faults) open `medium-taxon` hinted and press body
9's machine by the hint's framing; they now open it with the four let go in the same way, so that they press on the
picture they pressed on before this round, their claims unchanged. Their press met nothing (no place of 361 on the
machine answered) in the third and the fourth whole checks of this round, the fourth with that set-up, while the machine
was busy with others' work; it held in the first, the second and the fifth (on a quiet machine), and in the rows run
alone twice. What made the press find nothing on a busy machine was found in the round that followed (18.21): a fault of the page. The rows the data
builder expected to turn with the fixture's new hint (the card of `comparisons` with a line for each run, the
`says` of `bodies-in-medium`, the package of 256 bodies opening hinted) passed at `fdc327cad` as they stood.

### 18.20 What it costs: to be measured

Not measured by the builder: the lane's scratch holds `opening-view/measure.sh`, for the lead to run in a window when no
builder is working, with `opening-view/measure-table.mjs` for its table and `opening-view/make-packages.mjs`, which made
its packages at the branch's head (`opening-view/pk`). Its cases: `bodies-in-medium` opened by its hint alone (no word in
the address but the package), at 32 bodies and at 256, drawn by their models (`medium-taxon`) and as their own shapes:
the first picture; with the models, when every model stood at its level; and the plays with the volume, the marks and
the trails drawn and the card open, between frames and with each frame's cost. The measuring tool now records what the
hint opened (`hinted`: the card's head, the field and its ways, what moved, the trails, the part chosen, and what each
arm drew of them), and the table marks a case void where the hint did not open the whole picture.

### 18.21 A press on a machine behind another body's thread; an arm that cannot take a way chosen; Milestone 0's source

Built on 10 December 2026 on the branch `spatial-replay-20-motor-rows`, from `spatial-replay-20` at `92ac5d4c6`. It
changes nothing in the contract, the reader or the validators.

**The owner's press that found nothing: the cause.** Found by slowing the page and then sweeping what the slowing moved.
Under the protocol's CPU throttle (six times, and twenty times with the card kept busy by a second page playing 256 bodies
by their models) the press still met body 9's machine in seven tries out of seven, but at fewer places (17 to 154 of
361): what moved was the time the run paused at, since a slower page's play goes past 0.55 s further before the pause
(the failing whole checks had paused at 0.6688 and 0.6812 s). Paused by hand at each time from 0.55 s, the press met the
machine at 0.55, 0.58, 0.61, 0.70 and 0.73 s and nowhere at 0.64 and 0.67 s, every time. There the machine was drawn
(body 9 at the machine's level, 20 machines drawn) and in what a press is tested against (the model's own raycast met its
hook, part 45), and nothing covered the picture; but along every ray the first thing met was body 8's part 3's room, the
cylinder about a thread's axis by which a thread too thin to press is pressed, which draws nothing, between the camera and
body 9's machine. A room gave way to the machine at its own body's foot alone (`src/bodies/rod_bacterium.js`,
`rooms.userData.pickFilter = (hit) => !(… && this.motorAhead(hit, this.partBody[hit.instanceId]))`, whose `motorAhead`
returns false where `met.body !== b`), so the press chose body 8's thread, which is not drawn there. So a visitor on any
machine who paused there and pressed the motor drawn before them would have opened another body's thread's card: the
page's fault, not the row's. The row pressed at the right place; it held on a quiet machine because its pause landed
before 0.64 s.

**The mend** (`src/bodies/rod_bacterium.js`, `roomGivesWay`, `threadOnRay`, `onMetRay`): a thread's room gives way to the
machine at its own body's foot, as before, and to one drawn at another body's foot behind it on the same ray, unless its
own thread, as it is drawn (its middle line, a tube of its own radius, begun above a machine at its foot), lies on that
ray before the machine: what is drawn first along the ray is what the press chooses. The envelope's form is unchanged: it
is drawn (glass), and gives way to its own body's machine alone, as before.

**Held by** the browser check's row "modelled: motor: under a slowed page, paused where another body's thread's room
(which draws nothing) lies between the camera and body 9's machine, …" (`tools/lib/spatial_modelled_rows.mjs`): under the
CPU throttle (four times, or the run's own where it is slower), paused at 0.64 s, the press on the machine as drawn meets
what turns and what stands, and at every place of the machine's box whose ray meets the machine, a press that chooses
another body's thread does so only where that thread, as drawn, lies before the machine. Planted: the room giving way to
its own body's machine alone (the code as it was): no place of the machine answers. The modelled motor rows, the new one
among them, were run eight times on one page under the CPU throttle (four times), from 19:21:45 to 20:14:43 UTC: 160
of 160 checks held (20 a run). (The field's fallback of the next paragraph was written into the source while they ran;
those rows draw one arm, its field a slice, which it does not touch.)

**Two arms, and a way one cannot take** (`src/lenses/spatial_field.js`, `FieldChoice.drawnIn`, `fallbackOf`, `drawsAny`;
`src/lenses/spatial_card.js`, the field's line). The ways chosen are one choice for every arm; each arm draws those its
own field can take (the reader's `fieldWays`), and in place of each it cannot, the viewer's default for it, a slice; its
field's line says so in the reader's words (`drawnLeft`): "In “…”, the field 'level' cannot be drawn as volume in the
run: it is drawn as the viewer's default." The legend keys a slice where any arm draws one. A hint's note of the same is
said once: at the field's line where the choice keeps the way for another arm, in the hint's section where it is left out
for every arm (18.19). Held by a package made for it (`tools/lib/spatial_grid_packages.mjs`, `writeLevelPair`: field-rule's
two runs, which give `level` by a rule, with bodies-in-medium's `swimming`, which gives `level` on a grid, beside them;
both validators read it), by the Node test of the four (`tests/spatial_hints.test.mjs`) and by the browser rows "four:
two arms and a volume chosen that one alone can take…" and its planted fault (the arms given the choice as it is: the
second draws none of the field), and on a phone's window in the dark look.

**Milestone 0's source** (`tests/spatial_part_card.test.mjs`). The recording is a checkout's while the lane's stand-in
stands and a frozen snapshot's once the lead records it at promotion: the test holds either form in full, a checkout with
its words as now, a snapshot with the words `sourceWords` gives for one (its revision's first twelve figures, its name,
and whether it was clean), neither form's fields missing; planted sources that name neither, and each form with a field
taken away, fail.

**The card's run time while the run plays** (found by the round's second whole check). The row "modelled: while the run
plays, the card's run time follows it, written at most four times a second, …" read 230.2 ms between two writes in the
second whole check, run while the data builder's validator was on the lane's processors (the load about 7; the graphics
card held this check's browser alone). Probed with the page's own clock beside the row's, in 40 plays (8 quiet, 8 under
the CPU throttle at four times, 12 with the card kept busy by a second page playing 256 bodies, 12 with both): the page
never decided to write nearer than 250 ms apart, but its writes, timed where the words change, came as near as 243.3 ms
(the work before a write, the values read and the part described again, differs from frame to frame, and the quarter
second was timed from the start of the writing), and the row's observer, which hears of a write only after the rest of
the frame's work, as near as 226.6 ms (three plays of twelve under the throttle with the card busy). Two mends: the page
keeps its quarter second from the end of its writing (`src/lenses/spatial_inspector.js`, `readoutLive`), so that two
writes are never nearer than a quarter second where they are made; and the row times each write where it is made (the run
time's words given a setter of their own that notes the time and writes through), every write the observer hears having
gone through it, the writes taken before the pause (whose own write, made at once, the observer hears later), its bound
kept at 240 ms; planted, the quarter second not kept (written at every drawn frame). Still a row timed by the clock, as it
was. Held so by the round's last whole check (below), and by the
follow rows run eight times on one page under the throttle (four times) with the card kept busy, the machine's load
about 20: 71 of 72 checks, the one failure the row's own count of writes in a play (two, 1,730 ms apart, in a play timed at
1.5 s; its cause not examined), not its quarter second. The card's table of many values and its
lists (`src/lenses/spatial_card.js`, `readout`, `valueRow`) still keep their quarter second from the start of their
writing, and are not mended here; no row times a gap between two of their writes (the row of the table of many values,
in `tools/lib/spatial_exchange_rows.mjs`, counts the frames written against four a second over thirty frames).

**Rows turned:** the part card test's line of what made Milestone 0's package (it held the checkout's form alone); the
row "four: on a phone's window in the dark look, …" (it now holds an arm's line of the default it draws too); the comment
of the modelled motor rows' set-up (the four let go so that the press is on the picture it was on before them; the reason
given in 18.19 was not the cause); the row of the card's run time while the run plays (timed where each write is made,
not by the observer, with a planted fault of its own).

**Counts** (10 December 2026, UTC). `npm test`: 1,142 tests, 1,136 passed, 6 skipped, none failed, at `e56edbf39` and
again at `2c48f9965`. The whole spatial browser check, with a package of 256 bodies made at the head
(`bodies-in-medium-256-128`), its browser on the graphics card (Vulkan): at `e56edbf39`, 656 of 656 (20:15:58 to
20:38:36, the processors quiet), and 655 of 656 (20:38:52 to 21:09:46, the data builder's validator on the lane's
processors from 20:43:57, the load about 7; the card held this check's browser alone), its one failure the run time row
above; at `2c48f9965`, 657 of 657 (21:40:27 to 22:12:18, the machine's load between 14 and 29). The four rows with the
pair package: 19 of 19. The modelled motor rows eight times on one page under the throttle (four times): at `2c48f9965`,
160 of 160 (22:12:43 to 22:56:33), as in the first such run (160 of 160, begun at `6fa7449f0` with the next commit's
source written under it, as said above). `check_fetches`: 29 of 30, the page 6,218,876 bytes against the bound of
6,210,000 set at the last merge (8,876 over; this round adds 4,920 bytes net to the page's source, and the page's size at the round's base was not
measured; the bound is the merge's, and is left as it is).

### 18.22 What it costs: the whole picture by a package's hint alone, measured, 11 December 2026

Taken by the lane's lead at `679747678` with the scratch script of 18.20 (`opening-view/measure.sh`, results in
`lead-measures/opening-1`), on the graphics card (ANGLE over Vulkan, the NVIDIA L4), at a load of 2 to 4, after the
lane's whole check of that head and with no builder working. The script marks every case void for two processes seen
on the measuring processors; the load says how little they took, and the numbers stand with that said. Each time is a
median of the tool's own repeats, the 95 in 100 under in brackets. Each case is `bodies-in-medium` opened with no word
in the address: its level seen through as a volume, what every body took marked, every body's trail, and the first
body's card open. The page at this head is 6,236,694 bytes against its bound of 6,860,000, re-set at the merge.

| | First picture | Every model at its level | Between frames while playing | A playing frame's draw calls | Its triangles | Heap after the seeks |
| --- | --- | --- | --- | --- | --- | --- |
| 32 bodies by their models | 3.07 s | 4.28 s | 30 ms (43 ms) | 12 | 741,584 | 25.2 MiB |
| 32 bodies, their own recorded shapes | 3.01 s | | 22 ms (27 ms) | 10 | 60,172 | 21.2 MiB |
| 256 bodies by their models, on a grid of 128 cells an axis | 10.87 s | 15.39 s | 88 ms (114 ms) | 13 | 4,343,256 | 40.8 MiB |
| 256 bodies, their own recorded shapes, on that grid | 10.13 s | | 67 ms (83 ms) | 10 | 521,100 | 27.8 MiB |

What they say. The picture the owner asked for, 32 bodies in a medium opened by the package alone with everything
drawn, plays at 30 ms between frames by the bodies' models and 22 ms as their own shapes, three seconds after the page
is asked for. At 256 bodies on the larger grid the whole picture plays at 88 ms by their models and 67 ms as shapes,
where the bodies alone play at 37 to 38 ms and 24 to 26 ms (18.18): the volume, the marks and the trails of 256
bodies are what the difference is made of, and the first picture waits on the larger field (10 to 11 s). Not measured:
which of the three costs most at 256 bodies, and anything on a machine without a graphics card.

### 18.23 What a frame costs, and why: the view's first speed round, 11 December 2026

The owner chose a first round of four things, all the view's own, none of which changes what is drawn: the page's own
work off a playing frame's path, the bodies coloured by a quantity, the first picture waiting for nothing but the
bodies, and the volume's march. The reader, its contract and the packager are not changed in this round (revision 2.0
is with the engine's lead); what the rest would ask of the reader is written down at the end, call by call.

**Where the round began.** The lane's lead measured `bodies-in-medium` as its own shapes, the viewer's own opening with
one thing added at a time, on a busy machine (load 14 to 21: a difference under about 3 ms is noise), the median
between frames:

| | 256 bodies, a grid of 128 cells an axis | 32 bodies, a grid of 16 by 8 by 4 |
| --- | --- | --- |
| The bodies alone | 26.9 ms (first picture 1.3 s) | 17.8 ms (0.5 s) |
| With the field as a volume | 40.0 ms | 18.2 ms |
| With what moved marked | 36.1 ms (first picture 3.3 s) | 19.0 ms (1.4 s) |
| With the bodies coloured by a quantity | 48.7 ms | 17.9 ms |
| The whole, opened by the hint alone | 95.3 ms, the page's own work in a frame 57.5 ms; first picture 15.5 s (10.1 s on a quiet machine) | 24.1 ms; first picture 2.5 s |

He profiled the whole picture's playing frames: at 256 bodies by their models, the page's chrome built again while
playing (`renderChrome`, `lengthWords`, `width`, `addable`, `caveatInLegend`, `append`: about 19 % of the sampled
time) and the grid's reads (`boxOf`, `rowInto`, 8 %); at 256 as shapes, the reader's `touch` (2,570 calls a frame) and
the exchange's sums. The lead's script, with the whole by the bodies' models and the counts below beside it, is the
round's `measure.sh` (scratch, `agent-speed-1/`): run on the tree before the round and on the round's, its tables stand
side by side. Nothing in this section is a time taken for the record; the counts are counts.

**What a playing frame asked, counted** (60 playing frames of the whole picture by its hint, played from 0.25 s and
begun again where the run ends, on the tree before the round and on the round's head; the round's scratch tool
`counts.mjs`, which wraps the page's and the reader's calls and counts them; each a call a frame):

| A playing frame | 256 as shapes, before | after | 256 by their models, before | after | 32 by their models, before | after |
| --- | --- | --- | --- | --- | --- | --- |
| The reader's `touch` | 2,013 | 493 | 2,120 | 707 | 209 | 36 |
| The reader's `sample` | 390 | 283 | 536 | 473 | 323 | 326 |
| The reader's `alive` | 350 | 333 | 2,569 | 2,569 | 261 | 261 |
| The reader's `entitiesAt` (inside its `framesAt`) | 1.4 | 1.3 | 1,836 | 1,836 | 188 | 188 |
| The page's chrome built in the 60 frames | 10 | 0 | 10 | 0 | 6 | 0 |
| The page's layout read for what covers the picture | 9.7 | 9.6 | 9.9 | 9.9 | 9.3 | 9.3 |

Each chrome built before was the whole card, its workbench's lists and the layout they read, asked by the field's guest
where its words changed; after, the legend alone is drawn where they change (about one frame in fifteen). What covers
the picture is read at a frame where a label stands to be placed, as in all of these (the package's note of invented
numbers is one); where none stands it is no longer read. The `alive` and `entitiesAt` calls are the reader's own
(`framesAt` calls `entitiesAt` for each track; each body's life is asked of the reader): the asks below.

**What was built, each with its rule.**

1. *The chrome off the frame's path* (`src/ui/viewer.js`, `src/lenses/spatial.js`, `spatial_field.js`,
   `spatial_checks.js`, `spatial_presets.js`, `spatial_card.js`). A read that ends (a path's colours, an exchange's
   stretch, every body's trail, the colour's range, a check begun, a preset's camera clamped, the package's first
   picture drawn) asks for the chrome *soon* (`lens.onChromeSoon`, the viewer's `chromeSoon`): it is built once, after
   the next frame is drawn, however many such reads end before it, and a chrome built meanwhile takes its place. So the
   first picture waits for no card. The field's words (a row being read or checked, the time a picture drawn last is
   of, the level read) are the legend's: where they change, the legend alone is drawn again (`lens.onLegend`); the
   card's line of the field is written in place by the readout at each placing, as it was. What still builds the whole
   chrome at once is what the visitor does (a choice, a press, a seek; arms chosen after the first picture, so that no
   frame reads a card made for the arms before, and a card's row written for an arm it has no cell for is left alone)
   and a check's end.
2. *The reader's touch, asked again only where the rows a frame needs can have changed* (`SpatialLens.touched`,
   `rowsKey`). What a track's touch finds at a time is the chunks of the saved rows its stream's segment stands between
   (the reader's `locate`) and its entry's statics; a domain's, its epoch's. So the view keys a time by each stream's
   segment and the chunks of the rows before, at and after the time in each of the segment's arrays, each domain's
   epoch, and the side; where the key is the last touch's and every resource kept then is still read
   (`store.isRead`), the resources are kept again and nothing is asked. A resource let go meanwhile (by another read's
   eviction) asks the reader again: a frame is never placed from rows let go. A run of populations is asked every
   time. Held by a Node test (three packages packed into small chunks, swept through every saved time, the middle after
   it and just before the next, on each side, forwards and back: the view's needs and keeps are the whole touch's at
   every one; a key planted blind to whether the time is on a saved row or between two, as it was first written, is
   found by the sweep; a resource let go asks again; a touch planted to keep without looking is found by the never-draw
   rule "a frame placed from rows let go") and by the browser row `speed: frame`.
3. *The labels' layout* (`src/core/labels.js`, `viewer.js`): what covers the picture is read at a frame's start, and
   the labels placed, only where a label stands to be placed.
4. *The bodies coloured by a quantity* (`ArmScene.paint`, `spatial_scene.js`): a shape's colour is written only where
   it changed (each shape's last colour kept in 64 bits, as the scale gives it), and a form's instance colours are sent
   to the graphics card only where one of its parts changed. Between two saved rows of a quantity held as it was,
   nothing is written. Held by a Node test (placed twice at one time, nothing is sent the second time; placed at
   another, what is sent is what a whole repaint writes; planted, a colour kept from before is found).
5. *The volume's march* (`VOLUME_FRAGMENT`, `spatial_field_grid.js`). The rule: each pixel's ray takes
   `min(uSpSteps, max(1, ceil(1.5 x its chord through the box, in cells of the level drawn)))` steps, where `uSpSteps`
   is, as before, 1.5 times the box's diagonal in those cells (at most 2,048). A ray that crosses a corner of the box
   takes a few steps where it took the diagonal's count; the step along a ray is never longer than two thirds of a cell.
   Said plainly: the steps follow the ray's own length through the box, in cells of the level drawn; they reach the
   screen only through that level, which the box's size on the screen chooses (a box small on the screen is drawn at a
   coarser level, of fewer cells, and so of fewer steps). A step finer than a pixel's depth is not taken away by this
   rule. How opaque a length of the volume is stays the picture's own; only the sum along a ray moves with its step.
6. *The level's choice* (`FieldGuest.fit`, `spatial_field.js`). The case was built: the guest was told the scene's
   pixels to one of the picture's units, without the scene's scale, where the bodies' own code multiplies by it; a grid
   ten pixels to a picture's unit drawn at a thousandth of its size was read at its finest level where the rule asks for
   its coarsest. Mended: the pixels to one of the run's units are the scene's pixels to a picture's unit times its
   scale. Held by a row of the Node test of a field on a grid (planted, the scale left out reads level 0 again). The
   scene's scale in `bodies-in-medium` is about 0.0002 of a picture's unit to a nanometre, so the mend is not idle there:
   it reads a coarser level only where the box spans fewer pixels than half its cells (fewer than 64 at 128 cells), where
   a cell is under half a pixel. At the fixtures' openings, and with the camera four times further, the level read is the
   finest in both trees (the pictures below). It is the one mend of the round that can change what is drawn, built
   because the brief asked for it: the rule in the document is what it now follows.

**What is drawn: the pictures** (the round's scratch `pictures.mjs` and `picdiff.mjs`, beside `measure.sh`, run again
by anyone with two trees). Each case was pictured by the tree before the round (`702176cf1`) and by the round's,
the same address at the same time, reached by a seek from another time (so that what a frame reads, keeps and paints
after another frame is what is pictured), served by each tree's own server to one browser on the graphics card, and
compared pixel for pixel: the bodies, the slice, the volume, the marks, the trails, the card, the colour and the whole
picture by its hint, at 32 bodies and at 256. The tree before was pictured twice, so that its own noise between two
loads stands beside (the 32 bodies stacked in the middle of `bodies-in-medium` are drawn a little differently at each
load: a band six pixels about what differs between its two loads is left out). And two more trees were pictured to
part the causes: the round's with the march as before, and the round's with the march and the page's file
(`viewer.js`) as before. What they say:

- *The picture itself* (the bodies, the slice, the marks, the trails, the card, the colour, at 32 and at 256 bodies) is
  the same pixel for pixel outside the band, but for one to three pixels within a pixel or two of the band at 256
  bodies (at most 5 of 255).
- *The volume* differs by the march's step alone (the round's tree with the march as before draws the volume pixel for
  pixel as before): at most 6 of 255 in a channel at 32 bodies (fewer than 300 pixels by more than 4), 8 at 256 bodies
  (7 pixels by more than 4), 6 and 2 in the whole picture at 32 and at 256 bodies. The level read is the same in both
  trees (the finest, at every case), and so are the steps a ray may take at most (28 at 32 bodies, 333 at 256).
- *The page's own edges.* Where the chrome is built after the first frame, as it now is, the anti-aliased rounded edges
  of the button back to the experiments, of the banner and, at times, of the tab of experiments are drawn differently
  by the browser: on up to 104 pixels, at most 8 of 255 at 32 bodies and 18 of 255 at 256 (two pixels by more than 8),
  where the tree before agrees with itself. The words, the places and the sizes of the chrome's parts are the same, to
  a thousandth of a pixel, with the same classes and the same properties of the frame (read from the page at rest in
  both trees); the round's tree with the page's file (`viewer.js`) as before draws them pixel for pixel as before, and
  one that builds the chrome at the build's end at once (as before) leaves 17 pixels of the button's lower edge. So it
  follows when the page builds its chrome; why the browser then draws those edges otherwise is not traced. The lead may
  judge it: building the chrome at once at the build's end would take back most of it, and give the first picture one
  card's build to wait for again.

**The stated bounds: 8 of 255 in a channel where a volume is drawn; 18 of 255 on the anti-aliased edges of the page's
own buttons; elsewhere none beyond the tree before's own noise (a stray pixel or three within two pixels of its band, at
most 5 of 255, and 19 pixels of at most 2 of 255 once in the card's case).** A fault planted in the round's page (the camera a thousandth further, the volume's steps
halved) is found by the same comparison (54 of 255 in the volume, 46 at the bodies' edges).

**Where the colour's 22 ms went.** It was not found. In a run of the lead's own tool on a machine as loaded as his,
the bodies coloured played no slower than the bodies alone (both within the noise of that load); in a profile of the
coloured case the colour's own work (`ArmScene.paint`) is 1.3 % of the sampled time, with one typed read of every
entity's value (`entitiesAt`) and one upload of 256 colours a frame, and the reader's `touch` (14 %) is common to every
case. The lead's 22 ms is most likely the machine's load at the moment of that one case; his script, run again on a quiet
machine, says. The colour was mended all the same (point 4): where the quantity's saved row has not changed, nothing is
written.

**Where the first picture's 10 s went** (the whole picture by its hint at 256 bodies, profiled from the address to the
first frame drawn after the view is built; the profile's shares, never a measure). Before the round the chrome was built
17 times before the first frame was drawn, and those builds were most of the sampled time: the card (the workbench's
head and its list of what can be added, the events modelled, the paths' entities), then the chrome's own building and
the layout it read. After the round it is built 6 times before the first frame, none of them asked by a read of the
package: the page's own start (its lens set, the About part, the page's width seen twice, the list of experiments) and
the package opened (its words). Between the view built and its first frame drawn the profile shows the renderer's own
work and native time (shaders made for the first draw, most likely; not traced). The lead's script measures the first
picture before and after. The waits found, and what each is now:

- *The chrome before the first frame* (17 builds): after it, once, soon (point 1).
- *Every body's trail, read one body after another; the marks' whole-run sum; the charts' series*: none is waited for
  by the bodies; each is said as being read meanwhile ("Their places are being read", "Marks: being read").
- *The field's first row and the check before it*: the field waits for the run's check to hold its row, said "Being
  checked: drawn once the run's check holds it"; the bodies wait for neither.
- *A model's file*: the body models are the page's own code, read with it; nothing waits on a file of theirs.
- *The hint held against its runs*: the hint is read once every run is open and holds no read of its own; reading it
  beside the runs would save one round trip (not done: small).
- *The run's evidence*: the reader reads the document a run's provenance names as it opens the run, before the run can
  be placed, though nothing of it is drawn; the bodies wait for it (the reader's, below).
- *The fit of a small run*: a run of less than 16 MiB of arrays is read at five times to fit the picture to the whole
  run, before the first picture; at 256 bodies only its start is read. Not changed: it is the framing.

Held by the browser rows `speed: first`, at 32 bodies and at 256: the field's bricks held at the browser, and then every
data file but the opening's own rows (the marks' whole-run sum, the trails, the charts' series, the field, the check),
and the bodies drawn while they are held, each held thing said as being read, never as absent (planted: a field said
absent while its bricks are held); and the run's evidence held, the page saying it is reading while the bodies wait.
And by the row `speed: rest`: at rest after a play in which the field's words changed, the chrome built again at once
says, word for word, what the page says (nothing the whole chrome once wrote at a field's change is left unsaid).

**The two rows that failed now and then.** The card's follow row asked three writes of the run time in every play of
1.5 s; a page starved of frames under the throttle with the card busy (two frames 1,730 ms apart) cannot give them.
Reproduced with the page slowed twentyfold (the protocol's CPU throttle): the row as it was failed, two writes 1,565 ms
apart; turned, it holds. (At that pace a frame comes less than four times a second, so its planted fault, a write at
every frame, cannot be seen there: it is caught at the check's own pace.)
The page was right (it writes at most four times a second, at a frame drawn, the quarter second counted from the end of
its last writing); the row is now held to the frames the page drew: every frame that begins a third of a second or more
after the end of the page's last writing, and moves the time shown, writes. The Node test of two runs
lined up at an event waited a fixed 60 ms for the view to be built: under a slow reader (each read held back 40 ms) the
lineups were none, as they are before the view is built; it now waits for the view's own word that it is built.

**What was not done because it would be seen**, each with what it would gain: a volume marched at a step coarser than
two thirds of a cell (fewer steps a pixel at 128 cells; a grainier volume); the fit of a small run read at its start
alone (four reads fewer before the first picture; the picture framed on the start, which moving bodies may leave);
shadows drawn once and kept while nothing moves (a frame's shadow pass; while playing everything moves, so little);
trails of a long run thinned (fewer vertices drawn; a coarser trail).

**What the reader would have to give**, call by call, for the round that follows:

1. *One call over every track of a run* (`touch` given every track, or a call of its own), with a word of whether what
   it finds is what it found at the last call: the view's key (`rowsKey`) and its look at every kept resource would go.
2. *`framesAt` in one pass*: it calls `entitiesAt` for each track (1,836 calls a frame at 256 bodies by their models).
3. *Each entity's life as an interval* (its birth and death in the run's times), so that `alive` is a comparison the
   view makes once, not a call a body a frame (333 a frame at 256 bodies as shapes, 2,569 by their models).
4. *The exchange's sums kept as they go*: a mark is summed from the run's start at every saved row, and `readEnds` sums
   the whole run before a mark is drawn; a running sum, read once, would do for both.
5. *Every body's places in one read* for the trails (one array of every body's positions over the run, or a stride of
   it), in place of one read a body after another.
6. *The grid's box without a copy*: `boxOf` and `rowInto` copy every cell of the box at a row's change, and the view
   uploads it whole as 32-bit floats (8 MiB at 128 cells); a view of the chunk's own bytes, and which cells changed,
   would let the view send only those.
7. *The evidence read after the run opens* (or when it is asked for): it is read and parsed before the first picture,
   and nothing of it is drawn.
8. *The resolver's cache*: `src/spatial/resolver.js` fetches with `cache: "no-store"`, so a visitor fetches the whole
   package again on every visit; a package's data files are named with their digests in its index, so they could be
   kept.

### 18.24 The reader's calls for speed: the reader's round, 12 December 2026

The data builder's round (branch `visualizer-speed-2-reader`, head `a631b9fa0`; its write-up is the lane's scratch
`agent-speed-2/WRITE_UP.md`) answered the eight asks of 18.23 with calls beside the old ones. Every call the view made
before keeps its name and its answers; nothing of a format, the schema, the contract's documents, the packager or the
parity file changed. The new calls, each held against the call it stands beside, bit for bit, by
`tests/spatial_reader_speed.test.mjs`:

1. *`run.touchAll(time, side, needs, keep, slot = "frame")`*: every track's and domain's touch at once, into `needs` and
   `keep` as each touch would put them. It returns true where nothing about the time changed since the slot's last call
   (each stream in the segment, on a saved row or between two, as it stood; the rows before, at and after in the same
   cell of the segment's chunk cuts; each domain in the same epoch; the same side; every resource kept then still read):
   then nothing is touched and `keep` is given what was kept then. Its key is numbers written in place (`touchKey`). A
   run of populations is touched whole every time. A slot of its own (the prefetch's, `"ahead"`) keeps its own last call.
2. *`run.framesAtOnce(time, side, options)`*: `framesAt` in one pass (each phase track's stream found once, no
   `entitiesAt` for each), the same arguments, arrays, rows read, needs, keep, problems and bits. It stands beside
   `framesAt`, which is as it was: the parity file counts `framesAt`'s calls of `entitiesAt`. One call: `entitiesAt`
   160 and `locate` 162 at 32 bodies, 1,280 and 1,282 at 256, for `framesAt`; none and 3 for `framesAtOnce`.
3. *`run.lifeSpans()` and `aliveIn(spans, id, time, side)`*: every declared entity's birth and death, made once a run,
   and the comparison `alive` makes, with no call of the run; `null` for a member of a population (its life is its row of
   the table in force: `run.alive` reads it) and `false` for an id the run does not hold.
4. *The exchange's sums kept as they go* (`ExchangeReader.cells`, so the run's `exchangeCells`, changed in place, the
   same bits): rows summed while playing 1,036 before, 58 after. The view changes nothing for it.
5. *`readPlacesMany(run, sources)`* (`places.js`): every body's places in one call, the bodies one array holds read
   together, each chunk once; a member read by `readPlaces`, one after another. Chunk views asked: 65 and 513 before, 2
   after, at 32 and 256 bodies.
6. *`run.fieldRowView` and `run.fieldRowChanges`*: a field's saved row as views of its chunks' own numbers, and the cells
   that changed between two rows. Not taken by the view yet (the field's upload is a later round's).
7. *`pkg.openRun(runId, { evidence: "later" })`, `run.readEvidence()`, `run.evidenceState`*: the run given without the
   document its provenance names, read when asked or by the run's whole check (`verify`), which reads it before it says
   anything; `evidenceState` is "now", "later", "reading", "read" or "failed"; its problems are said at the end of the
   run's list.
8. *`httpResolver(base, { fetch, keep })`, `memoryKeep()`, `cacheKeep(name)`*: a package's data files kept under their
   digests, in memory or in the browser's Cache Storage. Built and turned on nowhere: no page passes a keep, and none
   may until the owner says so (never the local page or an unlisted page).

And `placeSource` mended: on a run with a population's position track it threw for the population's whole; it now says
the whole has no place of its own (`tests/spatial_path.test.mjs`).

*The reader's further round* (the same branch at `29f9f014c`, answering the view's asks of 18.25; only `package.js` and
`places.js` changed under `src/spatial/`), each held against the call it stands beside with a planted fault:

1. *`framesAtOnce` asks no life of the run*: each entity of each pose row and each phase track's first entity is
   compared with the run's spans at its place in them (`lifePlacesOf`, made once a list; a member still asks `lives`).
   `lives` asked by one call: 224 and 1,792 before at 32 and 256 bodies, none after.
2. *A run that cannot be played, opened with its evidence later*, is read again with its evidence and given as the
   opening as before gives it: every problem, in the same order, and the same words. A run that can be played is given
   as before, its evidence left for later.
3. *Populations*: `run.memberSpans(population, time, side, needs, keep)` gives the table in force as spans (one object
   for as long as it is in force; null outside the run or for a table that cannot be read, undefined while it is not
   read), `memberRow(spans, id)` a member's row of them, and `memberAliveIn(spans, row, time, side)` the comparison
   `alive` makes; `readPlacesMany` reads the members of a population on one track together; `touchAll` keys a run of
   populations as any other (touched whole every time before).

### 18.25 The view takes the reader's calls: the view's third speed round, 12 December 2026

The view asks the reader's new calls of 18.24 (but the field's, 6, and the keep, 8), and nothing it draws is to change:
the pictures are to be the first round's (`dcd728f08`) pixel for pixel, with no new bound. No file of `src/spatial/`
changed. And the browser check of the spatial replay, which alone had reached its scenario's limit of 40 minutes, is cut
into parts that run side by side.

**The check in parts** (`tools/lib/spatial_parts.mjs`, `tools/check_spatial.mjs`, `tools/check_all.mjs`). The check's
rows already fell into groups; each group is a section (`section(name)` in the check), and a part is a list of sections,
each its own scenario `spatial-<part>` with its own browser. The rows that need the package of 256 bodies are in a part
of their own (`many`), the row modules running at the sizes their part asks. `--only '^spatial'` runs them all. The
whole check now has 129 scenarios (120 before: the one `spatial` taken out, its ten parts put in).

| Part | Sections | Rows at `dcd728f08` | Seconds, four at a time |
| --- | --- | ---: | ---: |
| `spatial-pages` | the landing, the values, playing, the look, a press, seeks, the middle, the way back, the address, poses and lives, colour by value, measuring, two runs lined up, the engine's run | 81 | 120 |
| `spatial-models` | a body drawn by the viewer's model, a slow speed, following, mounts, a part's path, marks and the trace view on a phone | 73 | 156 |
| `spatial-charts` | the charts' workbench | 41 | 44 |
| `spatial-shapes` | surfaces, the forms, a slab, junctions and members, a member's chart, a model among every kind of shape, comparisons | 72 | 118 |
| `spatial-fields` | a field given by a rule; a population; a large sheet and a recorded summary | 86 | 310 |
| `spatial-grids` | a field given on a grid; a fetch that did not arrive | 74 | 333 |
| `spatial-modelled` | how a part is modelled; an exchange's marks, every body's trail, a body's card among many | 111 | 577 |
| `spatial-bodies` | each body drawn by its model at 32 bodies, the machines; reads that never hold the bodies at 32 | 63 | 186 (225 alone) |
| `spatial-hints` | a package's hints, the whole picture at 32; the whole picture's speed at 32 | 52 | 277 |
| `spatial-many` | the same rows at 256 bodies: the frames read at once, the bodies a few pixels on the screen, the reads, the whole by its hint, the speed | 20 | 257 (215 alone) |

And the closing rows (no script error, nothing fetched from outside), one in each part: 2 in the whole, 675 rows in
all. *Each part's start cost*: a browser, the check's servers and its warm-up of 6 s, and nothing made or packed again:
the 74 packages the check plays are made once, before every part, by `check_spatial.mjs --packages` (27 s, at a load
of 33), and each part reads them (`SPATIAL_PACKAGES`). The helpers two sections share are made before every section;
no section takes a name another section made (read off the check's source by scope). *The account*: when the parts have
run, the whole check holds their rows against `tools/references/spatial_rows.json` (the 675 rows at `dcd728f08`, each
with its part, and each change since said row by row with why: renamed, added or taken away): every row in exactly one
part, none twice and none lost; a row lost or said twice fails the whole check. Held by a Node row in
`tests/check_all_measures.test.mjs`: every section in exactly one part; the parts' rows the whole's, none twice and none
lost; planted, a section dropped, one in two parts and one unknown, a row dropped from every part, a row said by two
parts and a row the reference has not, each found; and a renamed row whose change is not said, found as lost.
The rows this round renamed or added: row 13's two kinds of reading at 32 and at 256 (`framesAt` to `framesAtOnce`);
the first picture's evidence case at 32 and 256 (the bodies now drawn while the evidence is held); a planted fault of
the speed rows (sound said while the evidence is read); and the local page's no-keep row and its plant.

*Run* at this round's head on the card, at a load of 33 to 36 from another session's runs, with the limit at 100
minutes (each part ended well inside 40): the ten parts in 13.0 minutes in all, four at a time on the lane's four
places, each in the seconds the table gives; the rows' account 0 lost, 0 twice, 0 new; `fetches` 30 of 30. One row
missed at the first run, not by time: row 13's plant "the scene's list of frames given up" was found by the reader's
`entitiesAt` inside `framesAt`, and `framesAtOnce` reads every phase track in one pass with none, so the plant no longer
showed. Its judge now counts each placing's read that carries the scene's own list (`frameWant`) and holds it to the
placings (20 of 20 at 32 and at 256), and the plant is found by the list it no longer carries; `spatial-bodies` and
`spatial-many` then passed alone, 65 of 65 and 22 of 22.

**What the view asks now, call by call** (what it asked at `dcd728f08`, and now):

| Where | Before | Now |
| --- | --- | --- |
| The touch of a frame (`SpatialLens.touched`, `spatial.js`) | The view's own key of each stream's segment and chunks (`rowsKey`, `streamArrays`), its look at every kept resource, and a touch of each track and domain where the key changed | `run.touchAll(at, side, needs, keep)`; `touchesSpared` counted from its true. The view's key and its look are gone |
| The prefetch (`SpatialLens.prefetch`) | A touch of each track and domain ahead | `run.touchAll(ahead, "at", needs, keep, "ahead")`, its own slot |
| The frames the scene places (`ArmScene.readFrames`, `spatial_scene.js`) | `run.framesAt(time, side, frameAsk)` | `run.framesAtOnce(time, side, frameAsk)`, where the reader has it |
| Each shape's, body's and turning part's life (`ArmScene.place`, `SpatialBody.place`) | `run.alive(entity, time, side)` for each, each frame | Each one's place in `run.lifeSpans()` found once (`lifeIndex`), and the comparison `aliveIn` makes done in the frame (`livesWith`) |
| A member's life (`ArmScene.memberLives`; the reader's further round) | `run.alive(member, time, side)` for each, each frame | Its population's spans once a placing (`run.memberSpans`; spans not read yet asked again, never kept), its row again only where the spans are another object (`memberRow`), and the comparison (`memberAliveIn`) |
| Every body's trail (`CrowdTrails.read`, `spatial_trails.js`) | `readPlaces(run, source)` for each body, one after another | `readPlacesMany(run, sources)`, in one call, each body's own source in the sources' order; members among them, read in one pass since the reader's further round (the view's code the same) |
| A run opened (`spatial.js`) | `pkg.openRun(id)`: the evidence read and parsed before the run can be placed | `pkg.openRun(id, { evidence: "later" })`: the bodies are drawn first, and the run's whole check reads the evidence before it says anything |

Counted in Node, a frame of 32 bodies by their models (`tests/spatial_body_models.test.mjs`): one `framesAtOnce`, no
`framesAt`, no `alive`, and none of the reader's `entitiesAt` inside it (160 before, inside `framesAt`); at *n* bodies,
5*n* before and none now. Thirty-two rods with five turning parts (`tests/spatial_view.test.mjs`): one `framesAtOnce`
a frame, no `framesAt`, `entitiesAt` or `alive`.

**Counted in the page** (the round's scratch `counts.mjs`, beside the lane's `measure.sh`, which is brought level to run
on this tree and on `dcd728f08`; counts, never times). The whole picture by its hint, 60 frames placed at fixed times
(0.25 s + *k*/60 s, each frame's rows made ready first, so that both trees place the very same times), each a call a
frame; the reader's calls the view asks, and in brackets those the reader makes of itself to answer them:

| A frame at fixed times | 32 as shapes, before | after | 32 by models, before | after | 256 as shapes, before | after | 256 by models, before | after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `touch` (the view's) | 24.75 | 0 | 24.75 | 0 | 192.75 | 0 | 192.75 | 0 |
| `touchAll` (its touches) | | 1.08 (24.75) | | 1.08 (24.75) | | 1.15 (192.75) | | 1.15 (192.75) |
| Placings spared, of 64, 64, 68 and 68 | 56 | 56 | 56 | 56 | 60 | 60 | 60 | 60 |
| `alive` | 34.13 | 0 | 238.93 | 0 | 290.13 | 0 | 2,030.93 | 0 |
| `framesAt` (its `entitiesAt`) | 1.07 (0) | 0 | 1.07 (170.67) | 0 | 1.13 (0) | 0 | 1.13 (1,450.67) | 0 |
| `framesAtOnce` (its `entitiesAt`) | | 1.07 (0) | | 1.07 (0) | | 1.13 (0) | | 1.13 (0) |
| `entitiesAt` (the view's own rows) | 1.07 | 1.07 | 1.07 | 1.07 | 1.13 | 1.13 | 1.13 | 1.13 |
| `sample` | 12.47 | 12.47 | 207.43 | 207.43 | 173.97 | 173.82 | 211.22 | 210.92 |

The touches made are the same in both trees, frame for frame: the reader's `touchAll` spares exactly the placings the
view's own key spared, and what goes is the view's key (worked out at every frame) and its look at every kept resource.
A play at the clock's pace counts otherwise from run to run (8 and 10 whole touches in 60 frames at 32 bodies, 28 and 34
at 256 by models, on two runs at a load of 34 to 44): each frame's time follows the clock, so the two trees did not
place the same times. *Every body's trail*, read once: 64 chunk views asked before, 2 after, at 32 bodies; 512 and 2 at
256. *The files asked before the first picture* (a play's own opening, the server's count): 10, 10, 10 and 11 before,
the run's evidence among them; 10, 9, 9 and 9 after, the evidence asked before the first picture only at 32 bodies as
shapes, and there not waited for (said "reading" at the first picture). The data files before it are 3 in both.

**What the page says of the evidence.** While a run's `evidenceState` is "later" or "reading", its check line says
"being checked whole by the reader: its evidence (the document its provenance names) is being read first, and nothing
else of the check is said before it is. It is not said to be sound until the check ends." It is never absent and never
sound before it is read. A read that fails is said as such: "the run's evidence (the document its provenance names)
could not be read (…): the reader's whole check stopped there, the run is not said to be sound". The words a wrong
evidence gives, before and after (a package whose one run's evidence has a byte changed after its digest was written;
one whose events are changed too; and one with a byte of a data file changed too), said again on the reader's further
round: the first and the third the same as at `9f6cb3edb`, the second now as at `dcd728f08` (the run cannot be read, and
is read again with its evidence: both problems, the events' then the evidence's, in the same words):

| Case | Before (`dcd728f08`) | Now (`9f6cb3edb` and after the reader's further round, but where said) |
| --- | --- | --- |
| The evidence wrong | The view not built: "Drag 1 pN nm s/rad: The run cannot be read.", with `document.digest: runs/drag-1/evidence.json is not the 465 bytes with the SHA-256 that experiment_package.json gives.` | The view built and the bodies drawn; then the check refuses the run: "Drag 1 pN nm s/rad: refused by the reader's whole check: it says a problem, each below with its code. Its picture is taken down, and nothing of it is drawn.", with the same problem |
| The evidence and the events wrong | "The run cannot be read.", with the events' `document.digest` and then the evidence's | The same, after the reader's further round (at `9f6cb3edb`: the events' `document.digest` alone, the evidence left for later never read) |
| The evidence and a data file wrong | "The run cannot be read.", with the evidence's `document.digest` alone (the data file is not read before) | The view built and the bodies drawn; then "refused by the reader's whole check: it says 4 problems, …", in this order: the data file's `resource.digest` (said as the run opened, its fit read), the evidence's `document.digest`, and two `event.boundary` the check said after it |

What still differs from `dcd728f08`, and why: a run whose evidence is wrong and which can be played otherwise is
drawn for as long as its check takes, then taken down as any run its check refuses (the lead's word: a run that opens
keeps its evidence for later); and where it says more than that one problem, the order: the reader puts the evidence's
problems at the end of the run's list as it reads the evidence, so what the run said before then (as it opened, a data
file read for the picture's fit) stands before them, and what the check says after reading it stands after them. Before
the round the evidence's problem was said as the run opened, and such a run was never drawn or checked. A run that
cannot be played says, since the reader's further round, what it said at `dcd728f08`, word for word.

**What the view must never draw** (each a rule of `tests/spatial_view.test.mjs`, each found with its fault planted):
a body drawn outside its life or not drawn inside it (`lifeWrong`, every saved time, birth and death and between, both
sides; planted, a death a step late); a trail drawn for another body (`trailOfAnother`, every body's trail against its
own source read alone; planted, two bodies' places swapped); the evidence said sound or absent while it is read
(`evidenceSaidWrong`; planted, "sound" said while it is read, and a failed read); a keep passed by a page (`keepPassed`,
on `src/ui/viewer.js`'s resolvers; planted, a keep put in); and a frame placed from rows let go (`placedFromLetGo`,
held as before; planted, `touchAll` giving back its last keep without looking, and a key that never changes). The rows
in the browser: on each of the three kinds of page (the local page in `spatial-pages`; the public listed page and the
unlisted page in `tools/check_site.mjs`), a package opened twice to the end of its checks fetches every data file again
at the second visit, and Cache Storage holds nothing of the page's; planted on each, a cache opened by the page, found.
(The browser's plant holds the Cache Storage half; the fetches' half is planted in Node: a keep put in the page's
resolver, found by `keepPassed`, and the reader's own test, where a resolver that keeps by default is found by its data
files not fetched again.) Lives through the body models' own path (`SpatialBody.place`, each binding's and turning
part's place in the spans found once) are held by a row of `tests/spatial_body_models.test.mjs`: a body dying at 0.5 s
and a turning part of another born at 1 s, given alike to the scene and to the test's judge (`run.alive`), each shown
only inside its life at nine times on both sides; planted, the scene's death a step late, found.

**The members** (the reader's further round). A member of a population that the scene draws as its own shape (the
fixture `populations`: `bodies:4`, there throughout, and `bodies:13`, in no table before 0.5 s and born there, the table
in force changing at 0.5 s) is alive by its population's spans (`memberLives`, above). Held by the reader's-calls test of
`tests/spatial_view.test.mjs`: at every saved time, each birth, death and epoch's edge and a step either side, on both
sides, each member drawn exactly where `run.alive` says (`lifeWrong`); while placing, no `run.alive` asked of a member and
`memberSpans` once a placing at most. Planted, each found: `bodies:13`'s birth a step late in the spans the scene reads
(not drawn inside its life); a member's row kept across a change of the table in force (its row of the second table
used in the first: drawn at 0.3 s, where no table lists it). The members' trails: every member's in one read, each its
own (`trailOfAnother`), with fewer chunk views than one read a member; planted, two members' places swapped, found.
Counted in Node, 60 placings at fixed times from a quarter of the run: `run.alive` asked of a member 120 before (two
member shapes a placing), none now, and `memberSpans` 60; one read of the members' trails (7 members) 39 chunk views at
`9f6cb3edb`, 9 now. The crowd run of `field-exchange` draws no shape of its own (its population has no position track):
there only `touchAll` changes, keyed now where it touched whole at every call.

*Counted in the page* (`counts.mjs --steps`, 60 frames at fixed times, on `9f6cb3edb` and after; each a call a frame,
and in brackets the reader's own touches inside `touchAll`): on `populations`, `run.alive` 2 before and none after,
`memberSpans` 1 after; `touchAll` 1 (7 touches) before and 1 (1.05) after, its placings spared 0 of 60 before and 51
after; `sample` 5, `entitiesAt` 3 and `framesAtOnce` 1 in both; one read of the members' trails 39 chunk views before
and 9 after. On `field-exchange`, both its runs side by side (`taken` and `crowd`): `touchAll` 2 in both, its touches
inside 60 in all before and 8 after, its placings spared 60 of 120 before and 112 after. The files asked before the first
picture are the same in both trees on both packages (8 and 9).

*What is drawn*, held against `9f6cb3edb` at the same address and time (the lane's scratch `pictures.mjs`, its cases
given in a file, and `picdiff.mjs`, the tree before pictured twice): `populations` at 0.25, 0.3, 0.5 and 0.75 s,
`field-exchange` at 0.25 and 0.75 s, and the whole picture by its hint at 32 and 256 bodies as shapes and by models, 12
pictures. Nine are the same pixel for pixel with no band at all, both 256 cases and both of `field-exchange` among
them. Three differ, outside the tree before's own noise, only at the page's own rounded edges, where the first round's
stated bound holds (at most 18 of 255 on at most 104 pixels): the button back to the experiments' rounded ends
(25 pixels, at most 8 of 255) in `populations` at 0.75 s and in the whole by models at 32 bodies at 0.25 s, and three
small rounded corners at the top of the page (24 pixels, at most 2 of 255) in the whole as shapes at 32 bodies at
0.25 s. The bodies, the members and the fields are the same pixel for pixel; no new bound. A fault planted in this
round's page after it stands (each body's colour moved) is found in every `populations` picture: 1,343 to 1,459 pixels,
up to 92 of 255.

**What is drawn: the pictures**, held against the first round's head (`dcd728f08`) at the same address and time,
reached by a seek, each tree served by its own server to one browser on the graphics card (the lane's scratch
`pictures.mjs` and `picdiff.mjs`, the first round's own, unchanged): the bodies, the slice, the volume, the marks, the
trails, the card and the colour at 32 bodies and at 256, and the whole picture by its hint at both, 20 pictures, the
tree before pictured twice for its own noise. Outside a band of six pixels about what differs between the tree
before's two loads, every picture is the same pixel for pixel, the volume and the colour among them, but for two
kinds of pixel the first round's stated bounds already hold: at 256 bodies a stray pixel or a few beside the band (1,
5 and 4 pixels in the bodies, the card and the trails, at most 5 of 255), and in the card's picture at 32 bodies the
rounded corners of the button back to the experiments (25 pixels, at most 8 of 255) and of the card (19 pixels, at most
2), the page's own edges as the first round found them, where the tree before agrees with itself. No new bound. A
fault planted in this round's page after it stands (each body's colour moved, the volume's steps halved) is found by
the same comparison: 611 pixels up to 122 of 255 in the bodies at 256, and 28,000 to 39,000 pixels up to 42 of 255 in
the volume at 32.

**What was asked of the reader, and answered** (its further round, 18.24): the evidence of a run that cannot be read
for another reason read all the same, so that the failure says every problem as before; `framesAtOnce`'s own lives by
its spans (it asked the reader's `lives` for each pose row and each phase track it read: 384 a frame at 32 bodies by
their models, 64 as shapes, counted in Node); a population's members' lives as spans, and their places in one read;
`touchAll` for a run of populations. Still to come: the field's upload by `fieldRowView` and `fieldRowChanges`.

### 18.26 The address says the view: the charts closed, the part kept in the middle, the runs, and a link to the view as it stands

Built on 15 December 2026 on the branch `visualizer-address-view`, from main at `22af73fce`. It changes nothing in the
contract, the reader, the format, the schemas, the packagers or the fixtures, nor how a hint's camera preset is applied.
Placed here, after the hints' rounds, since what it adds is words of the address and what each keeps of a hint (18.1).

**What the address carried before.** Each choice of the experiments card made on the page, `location.search` read, that
address opened cold, and what stands compared (1440 by 813; `medium-compared`, `medium-compared-models`, `comparisons`,
`driven-shaft`); where the page's trial made nothing or was not run, by the code alone, and said so:

| Choice | Word (read / written) | Opened cold |
| --- | --- | --- |
| Comparison; Side by side / In one space | `compare`; `space=one` | Held |
| Field and its settings; Drawn as, Threads; Trails; What moved and its settings; Path | `field=…`; `body=…[;threads=rigid]`; `trails`; `exchange=…`; `path` | Held |
| A population's choices | `population` | Held, by the code |
| The part chosen | `select`, with `time` and `side` | Held, by the code and the hints' rows |
| The bench open, and its stretch of time | `charts=…;t(…)` | Held while open |
| Colour by, and its member | `colour` (read; written only by the next choice that wrote the address) | Not carried alone (by the code: `setColour` wrote no address; the page's trial was confounded by a field let go before it) |
| Keep in the middle | none | The hint's part, or none |
| The bench closed over a hint's charts | none | The hint's charts, the bench open |
| Run and Beside it chosen by hand; a repeat chosen | none | The hint's or the opening's runs |
| The time, with no part chosen | `time`, `side` (read; written only with `select`) | The hint's time, or the start |
| The camera turned or moved aside | `azimuth`, `polar`, `distance` (read only); what it looks at, no word | The opening view, or the hint's preset |
| Field "None", Colour by "Nothing", What moved "Nothing", Trails "None", the part let go, over a hint's | none | The hint's, back |
| Look from by its name; the bench laid wide; the steps' stop; the card's own chart | none | Not carried |
| Line the runs up; the path's view brought to the body; measuring | none | Not carried, by the code (the page's trial made nothing) |

**Built.**

1. **The charts closed, by the address** (`charts=none`: section 8's spelling; `src/charts/request.js`, `CLOSED`): read, it
   opens no chart and keeps a hint's from being opened (the card says the address chose the charts itself); written
   where the bench is closed, by the visitor's press or by the word, over a hint that asks for charts
   (`spatial_workbench.js`, `shut`, `address`; `spatial_hints.js`, `asksCharts`), and taken away where it is opened again.
   Where no hint asks for charts a closed bench stays unsaid, as before. The reader's words for what is wrong in an
   address are as they were.
2. **The part kept in the middle, by the address** (`centre=<entity id>`, a member of a population as
   `<population>:<number>` as a chart's series names one; `centre=origin`, the card's "The run's own origin", for none:
   `src/lenses/spatial_link.js`, `centreFor`; `spatial.js`, `setCentre`, `settleCentre`). Read as the package opens, after a
   body model's own choice and before the hint, it keeps the hint's `centre_on` from being applied (`spatial_hints.js`, `settle`).
   An id no run shown declares, or one with no frame of its own, is said under the choices in words and not applied (nor
   the hint's in its place, as a refused field still keeps the hint's). Written where the visitor chooses one, and, as for
   every item of a hint, the hint's own once the visitor's first change writes the address; `origin` only where none is
   kept and a hint would keep one; none where a body model keeps the part by itself and no hint asks for another. A part
   whose id is `origin` is not named by the word. The page's own address is now also written where a part kept in the
   middle changes by the visitor's other presses: a preset in the world's frame that lets the part go, and the keys that
   step to the next body of its kind.
3. **The runs, by the address** (`runs=<run id>[,<run id>]`: `spatial_link.js`, `runsWord`, `openedRuns`; `spatial.js`,
   `setRuns`, `runsShown`): the runs shown, first and beside it, written only where they differ from those the rest of
   the address opens on (a comparison's arms, or the hint's, or the package's opening): a run or a repeat chosen by hand.
   Read before the package's arms are chosen, it keeps the hint's runs from being applied; a run the package has not is
   said under the choices.
4. **The colour written when it is chosen.** The card's "Colour by" and its member wrote nothing until the next choice
   that wrote the address. The card's choice now writes it at once (`spatial_card.js`); the lens's `setColour`, which a
   hint's colour also goes through, writes nothing by itself, so a hint still writes no address (18.1).
5. **The camera's target and up** (`target=<x>,<y>,<z>`, what the camera looks at, in the picture's own units; `up=<x>,
   <y>,<z>`, where it is not the page's: `spatial_link.js`, `cameraOf`, `cameraWords`), read by the same path as the three
   (`viewer.js`, `packageWords`; `spatial.js`, `setOpening`, `fit`); a word that is no number is not read, here and where
   the page gives every view the three (`viewer.js`, the address's last word, which set a camera of no number). An address's
   up is held until the visitor moves the camera, then turned back to the page's over 0.4 s, as at a preset left
   (`spatial_presets.js`, `holdUp`); leaving the view gives the page's up at once. The opening view is fitted again to a
   changed room only while the camera still stands where it was fitted, its target and up included (`watch`): a camera
   moved aside alone kept its azimuth, polar angle and distance, and was fitted back.
6. **"Copy a link to this view"** (`spatial_card.js`, `linkControl`; `spatial.js`, `link`; `viewer.js`, `linkAddress`): a
   control under the choices, by the camera's line, never inside or above `[data-choices]` (since 18.27, "Copy link" in the
   card's head, and what a press did under the choices). It writes the page's address
   with `opening=viewer` and every choice stated outright: the runs or the comparison and the space, the time and its
   side (the link opens paused there, as any address's time does), the body, the field, the colour, what moved, the
   trails, the path, the population's choices, the charts (open, with their stretch; absent where the bench is closed),
   the part kept in the middle (and `origin` where a body model would keep one by itself), the part chosen, and the
   camera's five words as it stands. `opening=viewer` lets no item of a hint be applied, so that what the visitor let go
   of stays let go and a word absent is none. It copies the link where the page may write to the clipboard, and stands
   its text under the control in any case, with what it cannot carry. It writes nothing into the page's own address,
   and the rows that hold the address after each choice did not change for it. A folder of this machine's has no address,
   and no control.
7. **What the link cannot carry** (`LINK_LEAVES`, said under the control): how the runs are lined up, a camera preset by
   its name (the link carries where the camera stands, so a preset in a moving frame no longer goes with it, and "Look
   from" opens on "As it stands"), the path's view brought to the body (its scale), the charts laid wide, what the steps
   stop at, the card's own chart, measuring from a part, and the charts a closed bench keeps. Under `opening=viewer` the
   card's head says that the address asks for the viewer's own opening, which is true of such a link, and offers no press
   to it; measured on the three packages of the rows below, nothing else of the picture differs (the runs, the comparison
   and its space, the lineup, the time and its side, paused, the scale, the body model, the field and its ways, the
   colour, what moved, the trails, the path, the part kept in the middle, the part chosen, the charts and their stretch,
   and the camera). Where a body model keeps a part in the middle by itself, the link leaves it to the model, and says
   `origin` where none is kept: by the code, with no row (no package of the rows has one body a model keeps).

**Rows.** Node (`tests/spatial_hints.test.mjs`, "the address wins word by word"): `charts=none` and `centre` kept over
the hint, said, and written back (the bench opened and closed again by the visitor); `centre=origin`; a centre no run
shown declares and one with no frame, each said and not applied; neither word written where no hint asks; `runs` over
the hint's comparison, and a run the package has not said; the link's words told to a new lens give the same view with
everything the hint set let go. Planted: the hint applied over `charts=none`, `centre` and `runs`; the link without
`opening=viewer`. (`tests/spatial_charts.test.mjs`): `none` read and written back, and among other parts a part not
read; the row that holds the lens's whole address brought level with its two new keys (`centre`, `runs`: null there).
Browser (the hints part, the rows that begin "link:"): `charts=none` over bodies-in-medium's two charts, planted: the
word not read (a script before the page's own that passes the word by); the bench closed by the visitor writes
`charts=none`, opened again its charts; `centre=body-3` over the hint's body-0, the picture's middle at its recorded
place, planted: the word not read; an unknown centre said under the choices, never among them; `centre=<id>` and
`centre=origin` written from the card; the copied link opened cold, on bodies-in-medium with everything its hint set let
go or changed, on comparisons with a run chosen by hand, the preset's own up held and the charts open over a stretch,
and on medium-taxon with what its hint set changed (the field drawn a second way, the trails over the whole run, one
body's share of what moved, a path, another part chosen with its card open): the same runs, comparison and space, lineup,
time and side, scale, body model, part kept in the middle, colour, field and ways, what moved, trails, path, part chosen,
charts and stretch, and the camera's place, target and up each to the number; planted: the camera's words left out; the
link's up turned to the page's at the visitor's move; a link to a camera moved aside alone keeps its target through a
change of the picture's room, planted: the fit's old test of the three numbers alone. The control stands under the
choices (on bodies-in-medium at 1440 by 813, from 597 to 620 pixels, the choices ending at 419). The pages part: a
colour chosen on the card is in the address at once, planted: a choice that writes no address. Sections 20.12 to
20.14's rows hold as they were.

**Left for a later round** (each listed above as not carried): lining the runs up, a preset by its name, the path's view
brought to the body, the bench laid wide, the steps' stop, the card's own chart, measuring.

### 18.27 "Copy link" in the card's head

Found on 15 December 2026: on a card with many choices, a hint and a long check line, "Copy a link to this view"
stood under the standing lines and the check's words, below what is held at the column's foot and a window's height
from where the card opens, so that a visitor who does not scroll the column never met it.

1. **In the card's head, in view as the card opens** (`spatial_card.js`, `linkHead`): "Copy link", its whole words ("Copy
   a link to this view") its title and its accessible name, at the right end of a line the head already has, adding no
   height above or among the choices:
   - **the unlisted line, where there is one** (`spatial.js`, `unlistedWords`): laid over the line's own room at its
     right end (`.sp-unlisted-line`), the line's words kept clear of it;
   - **else the subjects' line** (`viewer.js`, the card's `organismEnd`): the control at its right end, the subjects'
     words beside it held to one row, cut with an ellipsis where they would run under it, their whole the line's own
     title and a press away in the first fold ("The experiment and its question"), as the title's whole name is (section
     20.12, point 5). On the full tank, whose subjects' line took two rows, it now takes one, and its choices stand 18
     pixels higher;
   - **with neither** (a public package whose manifest names no subject, which the contract allows and no package of the
     lane's has): the control alone at the right of the subjects' line's place, one row.
2. **What a press did stands under the choices, as before** (`linkControl`): copied or not, the link's text to copy by
   hand, and what the link does not carry, folded under it (`LINK_LEAVES`). Where it stands out of the window (more than
   six tenths down it, or above it), the column is brought to it, its middle, clear of what is held at the column's foot,
   so that the press is seen to have done something.
3. **Measured** (1440 by 813, the column at its head): on `medium-compared` and `medium-compared-models`, opened as
   unlisted, the control at 192 to 208 pixels on the unlisted line (189 to 212), the choices from 233 to 668 and from 233
   to 666, as before; on bodies-in-medium, the full tank and comparisons (public), the control on the subjects' line (164 to
   180, 164 to 180, 143 to 159), the first choice at 189, 189 and 274. On a phone's window (390 by 844, the card opened) it
   stands at the right end of the same line, as large as a thumb (44 pixels, the page's rule for every press there), so
   that a public package's subjects' line takes 44 pixels where it took 18; the unlisted line is 44 pixels tall there
   already. A press at its middle reaches it on each.
4. **Rows** (the pages part): "Copy link" in the window at 813 pixels as the card opens, at the right end of the
   subjects' line on the full tank and of the unlisted line on `medium-compared` and `medium-compared-models`, above every
   choice, a press at its middle reaching it (planted: the control put back below the standing lines); on a phone's
   window as large as a thumb (the full tank and bodies-in-medium); a real press brings what it did into the column's view
   on `medium-compared-models`, the list of what the link does not carry folded (planted: no bringing). Sections 20.12 to
   20.14's rows hold as they were.

### 18.28 A camera preset's picture drawn into the room the page's cards leave

Built on 16 December 2026: the way chosen (B) among five pictured that day (the lane's example page). A preset
places the camera exactly, and before this the stage only moved the picture's middle to the middle of the room the card,
the legend and the charts leave and kept its size (`core/stage.js`, one view offset that shifts by half the insets): a
preset that frames a package's whole scene across the window opened with its ends under the cards, and with the bench
open the full tank's front preset showed 43% of the tank at 1440 by 813, 35% at 1280 by 720. The view's own fit (no
preset) took the room into account by its distance; a preset did not.

**The view's own rule, not the contract's.** `PRESENTATION.md` says what a preset is: a place to look from (`position`,
`target`, `up`, a frame), with the tests of their geometry, and nothing of how large the page draws the picture. So this
is the view's: where a preset places the camera, the camera stands exactly where the preset says, and the page draws what
the preset frames across the whole window smaller into the room the cards leave, by the projection alone (a view offset
whose whole is the window's picture made as much smaller as the room's tighter side asks, `min(room's width / window's
width, room's height / window's height)`, and the window a view about it), never smaller than a fifth of the window's size
(`LEAST_DRAWN`). Nothing the preset frames is under a card, the hint's charts stay open as it asks, and nothing is written
into the contract's documents.

| What | Where |
| --- | --- |
| The projection drawn into the room, and `drawn` (how large the picture is drawn) | `src/core/stage.js` (`setDrawInto`, `applyInsets`) |
| What measures by the picture reads the projection's focal length | `src/core/focal.js` (`focalOf`); the scale bar (`src/ui/viewer.js`, `updateScaleBar`), a unit of the picture on the screen (`spatial_scene.js`, `pixelsPerUnit`: a mark's size), a body's level of detail (`spatial_body.js`, `judge`), a population's marks (`spatial_population.js`), the pan (`src/core/controls.js`, `pan`) |
| When it is so drawn | `spatial_presets.js` (`aim`: on at the preset's placing; off where the view is left), `spatial.js` (`fit`: off; `deactivate`: off) |
| The address's word | `spatial_link.js` (`picture=room`, `linkWords`), `spatial.js` (`setOpening`, `fit`), `src/ui/viewer.js` (`packageWords`, `VIEW_WORDS`) |
| The rows; their package | `tools/lib/spatial_drawn_rows.mjs` (the hints part, rows that begin "drawn:"); `tools/lib/spatial_tank_front.mjs` (the full tank opened from the front with two charts: invented numbers, made from the demonstration's own maker) |

**When.**
1. From the preset's placing (by a package's hint, or the card's "Look from") until the view is fitted again (the
   viewer's own opening, or any fit) or left. The visitor's first move lets the preset go and leaves the picture as large
   as it was, so that nothing jumps; after it, the picture stays drawn into the room. Where the room changes (the bench
   opened or closed, a part's panel opened, the window resized) the picture follows the room and the camera does not
   move; with the preset still held, the camera stays exactly where the preset puts it.
2. Never by the camera's bare words. An address that gives `azimuth`, `polar`, `distance` (with `target` and `up` or not)
   and names no preset opens as it always did, so that links given out before this open as they did: two known points of
   the scene land where the stage's projection before this puts them, to a millionth of a pixel (row 5).
3. The copied link writes `picture=room` while the picture is so drawn, and an address with it beside the camera's words
   draws the picture into the room again at its first fit; without the camera's words it is not read. The word names the
   picture, not the camera (the camera's words say where it stands), and its absence is the picture at its size, as every
   link before it says. The link rows hold where two known points land on the screen in the picture copied from and in
   the one opened cold, not the rig's numbers alone (planted: the word left out).

**What is off, and why.**
- **A phone's window.** Only where cards stand at the picture's side (a wide window). On a phone no card stands beside
  the picture; a part's panel there is a sheet along the foot that comes and goes with every press, and drawing the
  picture smaller into the band above it would make it small and make it jump at each press. The picture is moved up by
  the sheet as before, with no part chosen and with one chosen (row 13); the hint's charts wait there already (section
  18.1).
- **The opening view with no preset, and the other views.** The fit takes the room into account by its distance and
  draws the picture at its size; every other view (the Laws library, the Engine map, the Scope view, the landing, another
  package) draws the stage's own picture (rows 11 and 12; planted: the projection left as it was).
- **Below a fifth.** A room narrower than a fifth of the window's size (a part's panel and the charts side by side on a
  laptop's window: 0.13 at 1280 by 720; none at all at 1024 by 720) would draw the picture too small to read, or shrink it
  to nothing. There the picture is drawn at a fifth, centred where the room is, its ends under the cards (row 15b; planted:
  no least share).

**The cases.**
- *Two runs side by side* (a comparison): a preset is given in one run's world and places the camera in that run's
  picture; the whole picture, both runs together, is drawn into the room as one: each run's middle and a point beside it
  land where the whole window's picture puts them, made as much smaller at the room's middle, so that the runs keep their
  places relative to each other (row 18; the comparison's own preset looks along the row of runs, whose middles land at
  one place).
- *A part's panel open at the right*: the bench stands beside the panel, narrower, and the picture is drawn into the room
  both leave, the camera unmoved and the preset held (row 15): at 1440 by 813 that is 0.21 of the window's size, at 1280 by
  720 the least share, a fifth (row 15b).
- *A part kept in the middle*: the preset is a direction and a distance about the middle, as before (section 19.11), and
  its picture is drawn into the room as any preset's (row 17).
- *The window resized with the preset held*: the camera stays where the preset puts it, to the number, and the picture
  follows the new room (row 14).
- *The dark page*: the same share, projection and camera as the light page's (row 16).

**Measured, on the full tank opened from the front with two charts** (the picture's size against the whole window's;
the tank whole and clear of every card in each): with the bench open, 0.386 at 1440 by 813, 0.540 at 1920 by 1080 and
0.309 at 1280 by 720; with it closed (the left column alone), 0.794, 0.846 and 0.769. The camera stands within 1e-14 of
the preset's place. The scale bar reads 7.90 pixels a micrometre at 1440 by 813 with the bench open, against 7.897 from two
projected points; worked out from the field of view it would have read 20.45, 2.6 times too long (row 7). A press at the
nearest swimmer's projected place names it (row 8); a unit of the picture on the screen is the projection's to a
millionth (row 9); the pan moves a point at the target's depth 60 by 30 pixels for a pan of as many, to a hundredth
(row 10). Each with a planted fault. The words that the water is drawn thinner near the eye follow by themselves: the
thinning is by the distance from the eye, and the camera has not moved.

**Rows that moved, brought back to their level without loosening.** With the preset's picture drawn into the room, the
hinted fixtures' bodies stood smaller on the screen (at 1440 by 900 about two fifths of the window's size beside the
charts, a fifth beside the charts and a part's panel). Every bound is as it was:
- the four rows that worked out pixels from the field of view read the projection (the bodies rows' machine width and
  threads' judgement, and the spatial check's two marks' sizes);
- the rows that read the hinted fixtures' bodies at a size run where the room draws the preset's picture at least as large
  on the screen as the whole window of 1440 by 900 did: bodies rows 9 and 9b (levels of detail) and the sweep's row 12 at
  2560 by 1440 beside the charts (0.65 of 1440 pixels high), bodies row 0 (the see-through box's outline) and grids row 7
  (bodies in a cloud) at 3200 by 1440 beside the charts and a part's panel (0.64). Row 12 reads the machines' rows against
  the tubes' rows in order, which holds where every body whose thread is a tube is drawn at the machine's level, as at the
  whole window's size; grids row 7's bound of a twentieth of a body's pixels dimmed past the limit is the share its edges
  take, which grows as the bodies shrink on the screen;
- bodies row 0 takes the outline's share of the picture as drawn (the window's pixels times the share drawn, squared).

### 18.29 The order of the page's work while a package opens

Since 2 January 2027 the page's own thread and its requests keep one order: what the picture needs now, then the
building of the whole cells, then the run's whole check. Before, the three took turns, and the cells were there a second
later than they had to be.

- **The picture.** The playhead's own files are asked for before any file ahead of it. While the picture waits for one,
  the check has one file on its way and not four.
- **The whole cells.** A level of the bodies is built in turns of 8 ms, as before, in a task of its own each, so that the
  page answers between them (`src/lenses/spatial_body.js`, `build`). A turn now begins by a message and not by a timer: a
  browser holds a timer set by a timer back by 4 ms at least, and on a loaded machine some 20 went by between two turns.
- **The check** stands from the first frame that wants a level until the frame that shows it (`src/lenses/spatial_checks.js`,
  `stands`): it is asked at each of its pauses, and each time a file it waited for has come. The files it asked for come
  meanwhile. A hidden page draws nothing, so there it does not stand; a check let go ends its standing at once. After ten
  seconds (`RunChecks.forms`) it goes on beside the building: where the drawing itself has failed no frame ever shows the
  cells, and the run is to be checked all the same.

*Cells before the field.* A field's row is drawn only once the check has held it, so the field's first row comes after
the cells. The other order was measured too: the field some 1.5 s sooner and the cells 1 s later.

*Several files at once.* The check asks for up to four files at once (`RunChecks.files`; the reader's `atOnce`, 1 unless
asked), and takes them in the order it always did: the same codes and the same words come in the same order, whichever
file arrives first. A run's own documents are asked for together. A file is handed to the picture before the browser has
kept it (at most 16 MiB on their way there), and a kept copy is hashed once and not twice.

*Measured* on the two demonstrations, from the page's navigation to the end of the frame that first shows each, the page
before (`ccb4aa0b5`) and this in turn in the same runs, a server with 26 ms a file, 1440 by 813 (the machine loaded by other work, so only
side by side): medians in seconds, the least and the most in brackets.

| | Openings | First picture | The field | The whole cells | The check's end | Longest hold | Holds over 50 ms, in all |
| --- | --- | --- | --- | --- | --- | --- | --- |
| The full tank, first visit, before | 7 | 2.5 (2.5 to 2.8) | 5.2 (4.8 to 6.2) | 5.1 (4.6 to 5.7) | 10.5 (10.1 to 11.1) | 0.56 | 2.7 |
| and now | 7 | 2.6 (2.5 to 3.1) | 4.8 (4.5 to 6.1) | 4.6 (4.4 to 5.9) | 6.9 (6.5 to 7.5) | 0.29 | 1.7 |
| The full tank, second visit, before | 5 | 2.6 (2.4 to 2.7) | 5.0 (4.6 to 5.3) | 5.1 (4.4 to 5.2) | 10.0 (9.4 to 10.7) | 0.30 | 2.2 |
| and now | 4 | 2.5 (2.3 to 2.5) | 4.6 (4.3 to 4.8) | 4.5 (4.2 to 4.7) | 6.1 (5.7 to 6.4) | 0.30 | 1.2 |
| The swimmers, first visit, before | 5 | 2.7 (2.5 to 2.8) | 5.3 (4.8 to 6.2) | 5.7 (4.8 to 5.9) | 14.8 (14.4 to 16.5) | 0.82 | 3.0 |
| and now | 4 | 2.6 (2.3 to 2.9) | 5.1 (4.6 to 5.7) | 4.7 (4.5 to 5.5) | 8.1 (7.6 to 8.5) | 0.47 | 1.8 |
| The swimmers, second visit, before | 5 | 2.8 (2.5 to 2.9) | 5.4 (4.6 to 5.6) | 5.2 (5.0 to 5.4) | 14.0 (13.7 to 14.7) | 0.41 | 2.3 |
| and now | 4 | 2.6 (2.5 to 2.9) | 5.0 (4.8 to 5.3) | 4.8 (4.6 to 5.1) | 7.5 (7.3 to 7.9) | 0.42 | 1.4 |

The page before stood on two servers; its own two medians of the whole cells lay up to 1 s apart, so the whole
cells and the field are to be read as no later, and not as sooner. One median is later: the full tank's first picture on
a first visit, by 0.06 s, well within its spread. What is gained is the check's end and the time the page is held. The longest hold in the table is the first frame that draws the
whole cells, which waits for their shaders. Having the shaders and shapes made beside the building was tried twice: that
frame went from 240 to 40 ms, and the cells came 0.5 s later on the full tank; with the shaders alone, and nothing waited
for, nothing was gained. Neither was kept.

## 19. Flagella that stop, start and reverse as the run's motors do

Designed on 12 December 2026 on the branch `visualizer-flagella-1`, made from the lane's `visualizer-speed-3` at
`59a126fbc`, before the code; built on the same branch (19.10). Nothing of the format changes: no field of a package, no
call of the reader, no validator, recorder, packager or fixture. The owner decided on 12 December 2026 that two things
are built together, as the standard picture of a rod with flagella for runs that record their motors and not their
filaments: (1) a filament's form follows its motor's recorded turning; (2) a bundle, and its coming apart, drawn by
rule. Until now each thread was one rigid helix along its part's axis (section 9, the picture's choices 1 and 2).

Everything this section adds to the picture is the picture's own: the forms, the hook's bend, the bundle and how long a
change takes. What is the run's is unchanged: each body's pose, each part's angle, and so whether and which way each
motor turns, read from that angle. The rule that holds it is written once (19.8): a form, a bundle or a change is drawn
only where the run records the turning it follows, and each thread is turned by its own recorded angle and by nothing
else.

### 19.1 What the species' file gives, and from where

A flagellum's entry in a species' file (`schema/SPECIES.md`, "Appendages are a general part") may give, beside its
count, length and width, the five things below. Each number has its source, cited as the file cites its others; the
model reads them from whichever species' entry holds a rod with flagella and names no species. A file that gives no
`forms` keeps the rigid helix (19.7). For E. coli (`data/species/ecoli.json`), from open papers read through official
interfaces (the National Library of Medicine's full-text interface for the open-access subset):

| Key | E. coli | From |
| --- | --- | --- |
| `hook_nm` | 50: the hook between the motor and the filament | `zhuang2025` ("a hook about 50 nm in length") |
| `forms` | normal: left-handed, helix radius 0.175 µm, pitch 2.3 µm; semi-coiled: right-handed, radius 0.25 µm, pitch 1.1 µm; curly I: right-handed, 0.29 µm across, pitch 1.11 µm | normal and semi-coiled: `dvoriashyna2021`, its Table 1, which gives them for E. coli from an earlier paper of real-time imaging that this viewer did not reach (19.9); the hands: `dvoriashyna2021` (normal left-handed, semi-coiled right-handed) and `zhuang2025` (left-handed normal, right-handed semi-coiled or curly); curly I: `htet2025`, its Table 1, an average over values measured for E. coli or Salmonella, or worked out in theory, that a third paper tabulates |
| `swims` | counter-clockwise, seen from the thread's far end, in the normal form, the threads in a bundle behind the body | `dvoriashyna2021` ("its filaments are gathered in a helical bundle behind the cell body, which rotates in a counter-clockwise (CCW) fashion when viewed from behind the cell"); `zhuang2025` ("approximately 4–8 left-handed flagellar filaments per cell, which form a bundle when the flagellar motor rotates counterclockwise") |
| `reversed` | the other way: semi-coiled, then curly I, the thread leaving the bundle | `dvoriashyna2021` (the motor turning clockwise, the filament changes "from the normal to the semi-coiled polymorphic form, which occurs gradually from the base of the filament to its distal end, during which the filament separates from the bundle"; "after spending a time ts in a semi-coiled form, the filament transforms to the curly 1 form, keeping its CW rotation"; back counter-clockwise, it "transforms back to the normal polymorph while returning into the bundle") |
| `changes` | leaving (normal to semi-coiled, from the foot to the tip) 0.04 s; semi-coiled before curly I 0.04 s; joining (back to normal, into the bundle) 0.04 s | `dvoriashyna2021`: its own assumption for its model ("We assume that a tumble lasts a total time of 0.12 s, comparable with the mean value reported in Ref. [37], and that each stage of it ... take a third of this time"), not a measurement, and the page says so |

How long the semi-coiled thread takes to become curly I is not stated: the picture runs that change at the leaving
time, and says it is its own. A filament's own turn about its axis is the motor's (`dvoriashyna2021`: the filament's
position in the body's frame turns with the motor's angular velocity, its equation 2).

### 19.2 How a motor's turning is read

- **From the angle, read whole once.** Each bound part's phase track is read whole by the charts' reader (`Series`,
  `src/spatial/series.js`, unchanged), after the first picture and never in a frame. Until it is read, the threads are
  drawn rigid, as before, and the legend says that the motors' turning is being read.
- **Its sense between two saved rows.** For each pair of saved rows that follow one another in one segment of the
  track's stream, both unmasked, with no exact event between them that says the track is not continuous, the change of
  the unwrapped angle Δ = φ[n+1] − φ[n] gives the sense: a positive phase is a right-handed turn about the part's axis
  (the contract, section 7.4), so seen from the far end of a thread that leaves along +axis it is counter-clockwise, and
  along −axis clockwise (`leaves`, or for the convention the side it takes). σ = sign(Δ × way) is +1 counter-clockwise
  seen from the far end, −1 clockwise, 0 standing still.
- **When it counts as standing still.** Where the two saved angles are the same number, or differ by no more than the
  rounding of numbers of their size (four units in the last place of the larger): the run records no turn. No speed
  below which a motor counts as still is set: that would be a size of the picture's own.
- **The swimming sense** is σ that matches the file's (`swims`); the other sense is reversed.
- **Between two saved rows** the sense is that of the interval the time lies in; on a saved row, that of the interval
  it begins (the last row: the one it ends). So a change of sense is placed on the saved row where the new interval
  begins. A change the run made and undid between two saved rows is not seen, and none is invented there.
- **A break.** Across a segment's boundary, a masked row, or an exact event whose `continuity` says the phase track is
  not continuous, the change of the angle is no turning: that interval says nothing of the sense, and the picture keeps
  what it had (no change is begun on it). The thread itself is drawn as the reader places it, as before.
- **A recorded state** (`state_track_id`) keeps its tone on the thread, as before, and is never read for the form: the
  model does not know which of its words means which way (point 9 of `BODY_MODELS.md`). What it could give is that the
  run set something at a time, never which way the motor turns. A part's panel says the state's word and the sense read
  from the angle side by side, each said as what it is.
- **What is kept.** For each part, only where its sense changes: a time and a sense for each change, worked out from the
  series once, and the series let go. A frame finds its place among them from where the last frame found it (a cursor,
  back or forth): nothing is made and nothing is asked of the reader.

### 19.3 The forms, and how a change is eased

- **Which form.** Turning in the swimming sense: the normal form. Reversed: semi-coiled, and curly I once the thread has
  been semi-coiled for the dwell the file gives (the passage the source states). Standing still: the thread stands as it
  is, its form and a change part way along it with it, and its angle does not change (it is the run's).
- **A change runs from the foot to the tip,** as the source says of both the leaving and the joining: a front moves
  along the thread over the file's time for that change, behind it the new form, beyond it the old. The front moves only
  while the motor turns: a motor that stops holds it where it is.
- **Changes that overlap.** A change begun before the last one has reached the tip runs behind it, so a thread may
  show three forms at once. The picture draws at most three (two fronts): where more are under way (changes of sense
  closer together than the leaving time), the outermost part is drawn in the form of the oldest change under way: the
  picture's own, said.
- **At a front** the helix's radius eases over a tenth of the outer form's pitch, and its angle runs on without a break.
  The thread's axis does not bend there (the real filament bends where two forms meet): the picture's own simplification,
  said.
- **The helix:** each form's radius, pitch and hand as the file gives them; it opens over its first half turn after
  the hook, as the Scope view's thread does (that is the Scope view's choice, kept). Its turn about its own axis is the
  part's recorded angle, read from the part's own frame as the reader composes it (its turn about the axis relative to
  its foot), taken modulo a whole turn in 64 bits before it is narrowed for the graphics card.
- **Before a part's first saved interval** its form is the settled form of its first sense: the run records no change
  there, and none is drawn.
- **The rule, in one line:** past the file's time for each change, a thread whose motor is recorded turning the other
  way is never in its normal form nor in the bundle, and one turning in the swimming sense is never in a reversed form.

### 19.4 The hook and the bundle, a rule of the picture

- **The hook.** The first `hook_nm` of each thread from its foot. Along it the thread turns from its part's axis to the
  way its filament runs; it is drawn at the thread's own width.
- **Where "behind" is.** From the body's pose track: its places, read whole once (`readPlacesMany`, as every body's
  trail is read), and its turn at the time drawn (the frame the reader composes). Over the last stretch of run time as
  long as the file's joining time, each saved interval of its places counts +1 where the body moved along its own long
  axis one way, −1 the other way (along the axis: where its motion along the axis is larger than across it), and 0 where
  it stood or moved across. D is the share of that stretch moving one way less the share moving the other, and for the
  rest of the stretch the side the body's parts' axes lean to on average (the run's own declared mounts; none where they
  lean to neither). The bundle stands behind on the side sign(D) gives, as strongly as |D|.
- **When the body does not move,** the bundle stands on the side its mounts lean to, and where they lean to neither
  there is no bundle: the threads stand out along their parts' axes.
- **No flicker.** D is a function of the run time alone, never of the frames drawn before, and it changes continuously
  with the time: where the body's motion along its axis turns round, D passes through naught, the threads relax and the
  bundle forms again at the other end, each within the joining time. A seek, a pause or a step back draws the same
  picture at the same time.
- **Which threads are in it.** Those whose motors turn in the swimming sense. A thread's place in the bundle eases in
  over the joining time from when its motor turns that way, and out over the leaving time from when it reverses; when its
  motor stops it relaxes out over the joining time ("when the motors stop the threads relax"). Its weight in the bundle
  is that, times the strength of the bundle.
- **Its centreline.** In the bundle: from its foot through the hook's bend, back along the body clear of the envelope (at
  the rod's radius, the widest form's helix radius and the thread's own), converging onto the line of the rod's own axis
  over one normal pitch beyond the rod's end, then along that line. Out of it: straight along its part's axis, as
  before. Between, the two paths blended point by point along the thread by its weight. The bundle's place is the rod's
  (the run's size) and its lengths are the file's; no other size is the picture's.
- **Each thread in the bundle is still turned by its own angle,** about its own centreline. The threads are not made to
  turn together, and nothing keeps them apart: two threads may pass through one another (the picture's own, said).
- **What is drawn when** one motor reverses: that thread leaves the bundle as its form changes, and the rest stay;
  some: each of those; all: no bundle, every thread out along its axis in a reversed form; all stop: the threads relax
  out of the bundle, each in the form it had, standing still. **A body with one thread:** that thread trails behind the
  body, a bundle of one.

### 19.5 Many bodies and the levels of detail

- **A deformation in the shader, by a few numbers a thread.** One line (for `far` and `whole`) and one tube (for `near`
  and `motor`), each made once, their points given by the length along the thread and, for the tube, the angle round
  it. Each thread's instance stands by its foot's frame (not by its part's turned frame) and reads its state from a
  texture of a row a part: its turn, its weight in the bundle, the bundle's side, and three forms' signed wavenumber and
  radius with two fronts (sixteen numbers), written each frame for the threads drawn. Its bundled centreline, for each
  side, is a second texture of 2 × 32 samples a part (place and normal along the thread), written once when the layer is
  built: in the foot's frame it never changes. Nothing is made at a frame.
- **What it costs.** A frame writes sixteen numbers a thread and works out its state from its own changes (a cursor);
  sent to the graphics card, 64 bytes a thread (82 KB at 1,280 threads). The centrelines, once: 2 KB a thread (2.6 MB at
  1,280). A thread of a body none of whose turns can be seen (section 18.11) has its state left as it was. Counted in
  19.10, before and after.
- **At each level:** far and whole, each thread a line in its form and its place in the bundle; near, a tube to scale;
  motor, the tube beginning where the machine's turning line ends (as before), the hook's bend just above the machine's
  junction and the machine's own hook straight (its file's).
- **Too fast to follow.** The view's form a part sweeps stands about the part's axis at its mount (section 9), which a
  thread in the bundle has left. Where the forms are drawn the model draws that in its place: the room the thread's
  helix turns in (its radius and the thread's own), about its own centreline, by the same shader with no helix, faded in
  by the lens's own sharpness for the part, as before.
- **A press and the outline.** A press finds a thread by the room its helix turns in about its own centreline, tested
  on the processor along its samples (at a press only); the outline draws the thread's own form by the same deformation.
  A press still answers with the turning part's own entity.

### 19.6 What the page says

- **The run's:** each motor's angle, and so whether it turns, which way, and when it stops, starts and reverses, read
  from the angle the run records between its saved rows.
- **The picture's own:** each thread's form, its hook's bend, the bundle and its coming apart, and how long a change
  takes, from the species' file and its sources, and the rules of 19.3 and 19.4.
- **In the legend:** a line that says both: "Each thread's form and the bundle follow its motor's recorded turning: the
  forms (normal; semi-coiled, then curly I, while it turns the other way), the hook and the bundle are the picture's own,
  from the species' file; the times of a change are a model's assumption from that file. The motor's turning is the
  run's." (As built, one shorter sentence beside the note's words that the run records each part's angle and that each
  thread is turned by it, so that a phone's opened legend still leaves the model's words in view: section 19.10.)
- **In a part's panel:** "Its motor, read from its recorded angle" (turning in the sense its species swims by, turning
  the other way, or standing still, with the saved rows it is read between) and "Its thread, the picture's own" (its form
  or the change under way, and whether it is in the bundle, with the sizes and their sources, and the choices).
- **The model's choices** (`says`, `ownSays`) say the forms, the hook and the bundle as the picture's own; the old
  choices 1 and 2 of section 9 are said only where the rigid helix is drawn.

### 19.7 The way back

"Threads" on the card, under "Drawn as", while a model is drawn: "As their motors turn: forms and a bundle, the
picture's own" (the standard where the species' file gives forms) or "Rigid, as the run turns them": each thread the one
rigid helix of before, turned by the same recorded angle, drawn exactly as before. The address keeps the choice in the
model's word: `body=rod-bacterium.ecoli;threads=rigid`. Where the species' file gives no forms, the card says "Threads:
rigid: the species' file of … gives no forms for its flagella", and so do the legend and the panel.

### 19.8 What the picture must never draw

| Never drawn | Held by |
| --- | --- |
| A reversal, stop or start the run does not record | Node: the sense read from a package's angle against the fixture's own rule, at every saved interval; a break read as no change; planted, a sense read from the composed frame (blind to a whole turn a row) and a change placed between rows |
| A thread in the bundle, or in its normal form, while its motor is recorded reversed (past the change) | Node and browser: at times past the leaving time after each recorded reversal; planted, the form taken from the state's words, and the leaving time doubled in the drawing |
| A thread turned by anything but its own phase | Node: each thread's turn equal to its part's frame's angle, at several times; planted, one part's angle given to another |
| A press on a thread answering with another part | Node and browser: a ray at a bundled thread's own centreline answers with its part; planted, the room left about the mount's axis |
| A size with no source | Node: every form's radius, pitch and hand, the hook and the times read from the file, each with a source key the file holds; planted, a form without sources refused by the species' reader |
| The new forms drawn for a species whose file gives none | Node and browser: a species file with no `forms` draws the rigid helix and says why; planted, forms drawn regardless |
| The picture's own said as the run's | Node: the model's words and the panel say the forms, the hook, the bundle and the times are the picture's own, and the legend the forms, the hook and the bundle (section 19.10: a phone's legend has no room for more); planted, the forms said as recorded |

### 19.9 What could not be read

Two papers the open sources lean on were not reached by any official interface (the publisher's pages and the archives'
article pages ask a browser to prove itself; their full text is not in the open-access subset): N. C. Darnton, L. Turner,
S. Rojevsky and H. C. Berg (2007), "On torque and tumbling in swimming Escherichia coli", J. Bacteriol. 189: 1756–1764;
and L. Turner, W. S. Ryu and H. C. Berg (2000), "Real-time imaging of fluorescent flagellar filaments", J. Bacteriol.
182: 2793–2801. Neither is cited and none of their numbers is used: the file's numbers are those the open papers state.

### 19.10 Built

Built on the same branch as designed above, with these choices made in the building and these places.

**Where each thing lives.**

| What | Where |
| --- | --- |
| A flagellum's forms from its species' entry (`filamentOf`); a motor's turning read from a series (`senseRuns`, `senseAt`); a thread's state at a time (`threadState`); the bundle's end from a body's places (`sideOf`) | `src/bodies/filament_forms.js` |
| The threads drawn in their forms on the graphics card: the two textures, the shader (`formed`, `hullVertex`), the line and the tube, the bundled centrelines (`writeSpine`), a thread's point as drawn on the processor (`pointAt`, `nearest`) | `src/bodies/thread_forms.js` |
| The model in its forms: its layers (`buildLines`, `buildTubes`, `buildSheaths`), each frame's turn and state (`placed`), a press (`formsRaycast`), the outline's form (`ownHull("thread")`), its words (`formsSays`) | `src/bodies/rod_bacterium.js` |
| The motors' turning and the bodies' places read once (`BodyScene.readMotors`), each frame's states (`formsAt`), the card's lines (`motorWordsAt`, `threadWordsAt`), "Threads" and the address's word (`BodyChoice.setThreads`, `threadsOf`, `address`) | `src/lenses/spatial_body.js`; the card's control `src/lenses/spatial_card.js` (`threadsControl`); `SpatialLens.setThreads`; the part's card lines `src/lenses/spatial_inspector.js` (`turningOf`) |
| A hull of the model's own shader | `src/lenses/spatial_outline.js` (`hullOf`, a model's `vertex` and `target`) |
| The species' data and its contract | `data/species/ecoli.json`, built by `tools/build_ecoli_atlas.py` (each number held to its paper's sentence, or its table's row: `paper_tables`); `tools/lib/species.py` (`turning_problems`); `schema/SPECIES.md`; the scene's E. coli entry brought level by the species reader alone |
| Two packages whose motors stop, reverse and start again, made in scratch | `tools/lib/spatial_body_packages.mjs` (`rod-motors`, `medium-motors`; `rodMotor`, `mediumMotor`) |
| Node tests | `tests/flagella_forms.test.mjs` (new); `tests/body_models.test.mjs`, `tests/spatial_body_models.test.mjs`, `tests/spatial_part_card.test.mjs` brought level |
| Browser rows | `tools/lib/spatial_forms_rows.mjs` (rows 15 to 17, run with the bodies' rows); `tools/check_spatial.mjs` serves the two packages |

**Choices made in the building.**

- **The bundle's end is read over the last joining time** of run time (the file's 0.04 s) from the body's saved places,
  with its turn at the time drawn: the window is the picture's own, the joining time taken for it so that the bundle follows
  a turn of the body's motion as fast as the file says a thread rejoins.
- **The bundled centreline** is made once a part, behind each end of its rod (in its foot's frame it never changes): its
  hook an arc of the hook's length from its part's axis towards the way back; then a smooth curve (centripetal
  Catmull-Rom) back along the rod at the clearance (the rod's radius, the widest form's helix radius and the thread's own),
  past the rod's end onto the line of its axis one swimming pitch beyond, and on along it; 32 samples by length (5 along
  the hook), each with a normal carried without twist (double reflection). Threads of one capsule, foot and way out share
  one (every body of `bodies-in-medium`'s five).
- **Between the part's axis and the bundle,** the centreline and its normal are blended point by point by the thread's
  weight: mid-way a thread is a little shorter than its length (about eight in a hundred at most where the two ways part
  by an eighth of a turn), the picture's own.
- **A press** finds, among the threads whose rooms the ray meets, the first along the ray that it passes through as drawn
  (within the thread's own width of its helix), else the one drawn nearest it as seen. In a bundle the threads share their
  room; their helices do not. The hit stands on the ray where it comes nearest the thread, as a hit on the room about a
  part's axis does, so that the room gives way to a machine drawn on the same ray by the rigid threads' rule
  (`roomGivesWay`, section 18.21), and a thread lies before that machine only by its own helix (`threadOnRay`), never by
  its room (held in `tests/flagella_forms.test.mjs`: a ray in the room beside the helix does not meet the thread).
- **What the card says follows the playhead:** the two lines of a turning part's card ("Its motor, read from its recorded
  angle: the run's"; "Its thread: the picture's own") are among "Its state at the time shown", said again as the playhead
  moves, as the run's own values there are.
- **Until the motors' turning is read** (after the first picture), and where it could not be read, the threads are the
  rigid helix, and the model's choices and the legend say the forms wait for it. Once it is read the picture is placed
  again where it stands (`BodyChoice.readMotors`), so that on a page opened paused every thread's form and bundle are
  worked out at the time shown, not left as they stood before (row 15 holds it, with nothing played or sought; planted,
  the view told only to draw again). And what is outlined is found again (`Outline.again`): a thread chosen before its
  forms were drawn (a link with `select=`) had been outlined by the view's swept form about its part's axis, which its
  thread in its forms has left, and stayed so; now by its own form alone (row 15; planted, the outline kept).
- **The view's swept forms about the parts' axes** are not shown, pressed or outlined while the threads are in their forms
  (the model's room about each thread stands in their place); with the threads rigid they are as before.
- **A body so small on the screen that no turn of its threads can be seen** (the view's rule, `BodyScene.judge`: its angles
  are left unread, and its room not drawn) still has each thread's form and its bundle placed at every frame: they are
  seen at sizes where a turn is not, and they ask for no read of the run. Row 17 holds it at 256 bodies, most of them
  that small; planted, those threads left in the forms of the time the fault is planted.
- **The Scope view's thread builder is unchanged** (`cell_scenery.js`: `threadSizes`, `threadPoints`): the forms are
  built beside it (`thread_forms.js`), so that the rigid way back is the helix of before exactly, and the Scope view's
  still cell, which has no motors, keeps its own helix as before (about 0.4 µm across, once in 2.3 µm: the picture's
  choice, said there). Drawing that still cell's threads in the file's normal form instead is left for later.
- **The legend's line is one sentence, shorter than 19.6 gives it,** so that on a phone's window the opened legend still
  leaves the picture's own words of the model in view (the models' row on a phone holds it; the line of 19.6 raised the
  opened legend's top from 174 to 120 pixels, over those words at 116 to 146; this one to 156): "Each thread's form, hook
  and bundle are the picture's own." The legend's note says already that the run records each turning part's angle and
  that each thread is turned by it, by the amount recorded and no more. The forms, their sizes, hands and sources and the
  times of a change (the picture's own), and when the motor stops or reverses (the run's), are said in a turning part's
  panel: the legend has no room for them on a phone (naming the times there, "Each thread's form, hook, bundle and timing
  are the picture's own", puts the legend's toggle at 145 pixels, over the words that end at 146). Until the motors'
  turning is read, and with the threads rigid by
  the visitor's choice, the legend is as it was before the forms (the card's "Threads" says the choice); where the
  species' file gives no forms, the legend's line says why.

**What it costs, counted** (`tests/flagella_forms.test.mjs`, the model's own objects with every level built, a frame
placed; nothing by the clock):

| A frame of the model's own objects | Rigid helix | In their forms |
| --- | --- | --- |
| 32 bodies, far | 4 draws, 353,024 triangles | 4 draws, 353,024 triangles |
| 32 bodies, near body 9 (it alone whole) | 15 draws, 1,379,252 triangles | 15 draws, 1,385,492 triangles |
| 256 bodies, far | 4 draws, 2,824,192 triangles | 4 draws, 2,824,192 triangles |
| 256 bodies, near body 9 | 15 draws, 3,850,420 triangles | 15 draws, 3,856,660 triangles |

The draws are the same: the forms' line and tube stand in place of the rigid ones, one each whatever the number of
bodies. A thread's tube in its forms is of the tightest form's 14 rings a turn (1,248 more triangles a thread near than the
rigid tube). Sent to the graphics card each frame: 64 bytes a thread (10,240 at 160 threads, 81,920 at 1,280); once, the
centrelines, 2,048 bytes a thread (327,680 at 160). Made at a frame: nothing (the arrays, the textures and the states
are those made with the model, 30 frames placed). Read of the run at a frame: nothing more (the turning and the places are
read once, after the first picture; the turn is the frame the reader already composes). The work of a frame on the
processor: each shown thread's state from its own changes (a search among them and at most a few changes walked back), and
each shown body's end from its places over the window (a search and a few intervals).

**In the page, counted** (the counting of sections 18.23 to 18.25, the renderer's own counts added: a builder's scratch
tool, not committed; nothing by the clock). The page at 1,440 by 900 on the graphics card, each body drawn by the model;
ten frames placed first and then 60 counted, each at a fixed time (0.25 s + k/60 s), its rows made ready first, so that
every tree places the very same times. *Before*: the lane's head this branch began from (`59a126fbc`); *rigid* and
*forms*: this branch with `;threads=rigid` and as it opens. 32 bodies: `medium-motors`; 256: `bodies-in-medium` at 256.

| A playing frame | 32, before | 32, rigid | 32, forms | 256, before | 256, rigid | 256, forms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Draw calls (least, middle, most) | 11, 13, 13 | 11, 13, 13 | 11, 13, 13 | 12, 14, 14 | 12, 14, 14 | 12, 14, 14 |
| Triangles (middle) | 690,384 | 690,384 | 1,289,424 | 4,330,968 | 4,330,968 | 4,493,208 |
| Made in the 60 frames (geometries, textures, programs) | 1, 0, 0 | 1, 0, 0 | 1, 0, 0 | 1, 0, 0 | 1, 0, 0 | 1, 0, 0 |
| The reader's `sample`, `touch`, `frame`, `pose`, `framesAtOnce` a frame | 206.27, 22.00, 5.13, 2.47, 1.07 | 206.42, 22.00, 5.13, 2.48, 1.07 | 206.27, 22.00, 5.13, 2.47, 1.07 | 214.02, 171.33, 5.27, 2.95, 1.13 | 211.77, 171.33, 5.27, 2.70, 1.13 | 211.47, 171.33, 5.33, 2.85, 1.17 |
| The forms' own: `formsAt`, a thread's state written, the state's upload | none | 1.07, 0, 0 | 1.07, 170.67, 1.07 | none | 1.13, 0, 0 | 1.17, 1,493.33, 1.17 |

The draws are the same in every column, and nothing more is made: one geometry is made in the 60 frames in every column,
the tree before and the threads rigid alike, so not by the forms (row 16 of the bodies, which plays ten frames before it
counts 30, finds none made with the forms or rigid). The triangles: at 32 bodies most bodies are drawn whole, and
a thread's tube in its forms has the tightest form's 14 rings a turn along its whole length (curly I, a pitch of
1.11 µm, against the rigid helix's 2.3 µm); at 256 most threads are far lines, and the tubes of the few bodies near add
less than a twentieth. The reader is asked the same at a frame (each row a placing's own: 1.07 to 1.17 placings a frame);
a first count of the forms at 256 gave 255.48 samples a frame; counted again with each sample's caller, 211.47, of which
170.67 are the field's words (`valueWords`) and 36.00 the parts' sharpness (`sweptTurns`): the forms ask the reader for
no sample (their states come from what was read once), and the first count's extra is not theirs. A thread's state is
written once for each shown part at each placing, and the states go to the graphics card in one upload. *Read once,
after the first picture*: the motors' turning and the bodies' places, one read of the run's store (one resource) at 32
bodies and at 256; the files asked of the server after the first picture are those asked before (10 data files at 32
bodies, 27 at 256: the field's), on every tree.

**Rows and tests turned,** each with what it held before. In Node: `tests/body_models.test.mjs`'s sizes, the turn of each
thread point by point, and the objects of the far level held the rigid helix as the only picture: they now build the
model with its threads rigid (the way back) and hold the same, and the sizes' test also holds a thread's reach in its forms
from the file (its hook and its widest form); the panel's list of sizes gains "Its threads' forms"; its check that the
model's code names no species names the two new files, and that none of the three names a form. In
`tests/spatial_body_models.test.mjs`, the bound on the objects of 32 bodies (16) allows the forms' three (a line, a tube
and the room they turn in), and the bodies a few pixels on the screen are counted with the threads rigid (their rule
spares the view's swept forms; the model's rooms are spared by the same rule, held in `tests/flagella_forms.test.mjs`). In
`tests/spatial_part_card.test.mjs`, a turning part's card holds the run's lines as before and, beside them, the two lines
of section 19.6 (the motor's sense read from its angle, forward before the drive's reversal at 0.875 s and back at it).
In the browser: the bodies' rows 2 and 3 (one drawing for each kind of part; a press on a thread by the room it turns in
about its part's axis), the sweep's row of 12 and the rows of 14 (a body a few pixels on the screen) now open their
packages with the threads rigid (`;threads=rigid`), as they were written for, their words unchanged; in the models' part,
the rows after the model is chosen on the card (to scale, each thread where its part's angle puts it, the recorded state's
tone, the slowed and swept threads) set "Threads" to rigid first, and the schematic mounts' rows open with the threads
rigid; in the modelled part, the turning part's card on `medium-taxon` (the motor's rows) holds the run's lines as before,
each the reader's value, and the two lines of section 19.6 after them where the model has the forms, and the press where
another body's thread's room stands before body 9's machine (section 18.21) opens with the threads rigid, as it was
written for (in their forms that thread has left its part's axis, and no room stands there); rows 15 to 17 hold the
threads in their forms (`tools/references/spatial_rows.json` adds them).

### 19.11 Many whole cells, made lifelike: the first part

What the first package of many whole cells showed (a demonstration of 32 swimmers drawn by the model of section 19, in a
glucose field they eat in tracks) and what stood between it and a lifelike picture, the view's side only: nothing of the
format, the reader (`src/spatial/`), the validators or the packager changes. The first part mends six points, in the
lane's order: a field seen draining (14, 10, 11, 12), the bundle at true speed (1) and every body large enough drawn whole
(2). Measured on the demonstration's packed package and the check's own `medium-motors` (32 bodies of one length), served
by the check's own server on the lane's machine, loaded by other work: counts, and times only side by side.

**A field stands still while played (14).** Two things, found by reading the page as a cold open plays:

- *While the run's check runs.* The reader's whole check holds a field's rows only after it has read every other data
  file and checked every track's rows (its own order; `fieldRowsFirst`, which the lens has asked since section 18.15,
  orders the field's rows among themselves). On the demonstration, from the open: the first picture at 6.6 to 9.9 s,
  every row held at 21 to 26 s, none before (four opens; section 18.29 has what it is since 2 January 2027). Meanwhile
  the field is in the look of loading, and the legend and the card say it is being checked, the card with the order ("the check reads the run's other data files before its
  fields"), as 18.2 and 18.9 have it. The view cannot change the reader's order: written for the reader's lead.
- *Once the check has ended, played at true speed* (the owner's case): the field stood at its first picture for five
  seconds of play (the time it is of, 0.0125 s, unchanged), said "shown as at" that time. The grid's source stopped the
  read in flight whenever the playhead reached a new saved time (every 0.125 s here) and began the newer one; a read takes
  longer than that, so none ever ended. Now, while the page plays, the read in flight runs to its end and the newest want
  waits for it (`GridSource.request`); the earlier saved row of what it read is drawn as saved, said with the time it was
  saved at, until the playhead's own rows are held (`catchUp`: never a time past the playhead, never rows the check has
  not held, never another level, box or slab). Paused or sought, the read in flight is stopped as before. Played after
  the check: the picture shown moved on from saved time to saved time, 0.18 to 0.45 s behind the playhead (twenty-two
  readings over seven seconds; 0.25 s, 0.5 s, …, 6.625 s). Held by the grids' row 16
  "a field keeps up with the play a read behind" (each row read 0.8 s, a saved time every 0.5 s of play); planted, the
  read stopped at each new saved time.

**The volume's own opacity (10)** is two over the thinnest side of the grid's box, so that a line across that side is
about 86% opaque and any other line through the box more: what is looked through decides it, not the diagonal. The
demonstration's chamber, 56 by 40 by 10 um: 2.0e-4 for each nm (2.9e-5 before: looked down through it, about a quarter
opaque, its range hardly seen). The field-grid fixture's solved level, 100 by 70 by 50 nm: 0.04 (0.0152 before: 53%
across its thinnest side, now 86%). The legend says it ("Unless the visitor sets it, it is two over the box's thinnest
side, …"), and the card's slider ranges about it where it is under a thousandth (a twentieth to fifty times, in
twentieths). Held by the Node test of a field on a grid (`tests/spatial_view.test.mjs`) on the fixture and on a chamber
of the demonstration's shape; planted, the diagonal's rule.

**A slice close up is a mosaic (11).** A grid of cells is drawn smoothly between the cells' middles, the view's own
(`MODES.smooth`: each place blended from the eight cells' middles about it, held at the box's edge, the cell's own value
where one of them has none), in the slice and the volume; the level surface stays along cell faces. It is the default:
every value it draws lies between the values of the cells it blends, never past them, at the level read, so it says no
more than the field holds there; the legend says it is the picture's own ("blended between the cells' middles", and a
note with what a press gives). Each cell its own value, as saved, is one choice away: "Between cells" on the card, and
the address's word `between=cells`. A press still gives the reader's own value of the cell. Held by the grids' rows 1b
(the face between two cells the colour of their values blended half and half, as the view's rule gives it; the choice
and the address); planted, the mosaic drawn while the legend says blended; and by the Node test, planted the same. The
grids' rows written for each cell's own value open the solved level with `between=cells`, as they were written for.

**A preset pressed while a part is kept in the middle (12).** A preset given in the world's frame, pressed on the card,
lets go of the part kept in the middle first and shows the place it was made to show; the card says so ("the part kept
in the middle was let go"). A preset in a frame of its own keeps the part, as it moves with it; a package's opening that
names both is opened as it asks. Held by the hints' row "a preset in the world's frame pressed while a part is kept in
the middle"; planted, the part kept.

**The bundle at true speed (1).** A thread in its forms too fast to be followed is drawn softly at its angle at that
instant, never under 0.4 of its own opacity, inside a faint shell where its helix turns, as a long exposure shows a
turning helix: a thin wall at the helix's radius (0.18 opaque where the line of sight grazes it, a fifth of that looked
straight through), faded in as the turning quickens. From "can be followed" to "too fast" nothing jumps: the thread's
opacity and the shell's change with the lens's sharpness by at most its step. The picture's own, said in the part's
choices and in the legend ("Each thread's form, hook, bundle, blur: the picture's own", no longer than its line before,
for a phone's opened legend). Held by the Node test of a thread too fast to follow; planted, the thread let fade to
nothing (a still at true speed then shows the shells alone).

**Every body large enough drawn whole (2).** `WHOLE_SLOTS`, the bound of bodies of one form drawn whole, is 64 (four
before, which left 28 of 32 bodies of one length silhouettes; the demonstration had worked round it with eight lengths).
Each slot is still a drawing of its own of every object of the whole cell, so that three.js orders each body's glass
among the others'; every slot's drawing is made with the model, none at a frame. On `medium-motors` near its middle, 32
bodies of one form, the same view and time, the tree before and after (one session each, the machine loaded):

| | Before (4 whole) | After (32 whole) |
| --- | ---: | ---: |
| Draw calls a frame | 56 | 391 |
| Triangles a frame | 4,501,571 | 33,366,147 |
| Geometries held | 47 | 297 |
| JS heap | 95.6 MB | 88.4 MB |
| A frame drawn, median (worst) | 43.5 ms (88.9) | 79.8 ms (131.5) |

About 11 draws and a million triangles a whole cell, most of them its ribosomes: bringing the whole level down is the
second part's (point 3). Held by the bodies' row 9 ("at the opening's view of 32 bodies of one form, every body whose
size on the screen asks to be drawn whole is drawn whole"); planted, the bound of four put back; the row of the far and
near views brought level (near body 9, every body large enough with it), and the Node tests of 32 bodies by their models
count the slots of a form.

**Rows and tests turned:** the grids' rows of each cell's own value open with `between=cells` (row 7's address then
carries it); the bodies' row 9 (renamed: every body large enough, not "at most three others"); the Node tests of 32
bodies (`tests/spatial_body_models.test.mjs`: a slot for each body of the form, 160 machines at the machine's level);
the legend's line of the forms (`tests/flagella_forms.test.mjs`, the bodies' row 15). `tools/references/spatial_rows.json`
says each change.

### 19.12 Many whole cells, made lifelike: the second part

The view's side only, as 19.11: nothing of the format, the reader, the validators or the packager changes. Built on the
reader's order of 12 December 2026 (18.2: the rows a page asks for first are held before the tracks' rows), merged in.

**A cold open, played at once.** The lead opened the staged demonstration cold through the site and played at once: the
field stood in the look of loading for the whole of the play, and nothing in view said why. Two causes: the reader held
a field's rows only after every track's (its own, now changed: 18.2); and the view asked for the playhead's rows and
those either side (18.15), which by the time the check held them the playhead had passed, so the picture drawn last
stood. Now, while the page plays:

- *The rows asked for are ahead of the playhead* (`RunChecks.firstWants`, `aheadOf`). After the playhead's own rows, the
  check is asked for every `stride`-th saved row from the first the playhead reaches only after the check, at its own
  pace, has held its own rows and that one, by half as much again; `stride` is as many saved rows as the playhead passes
  while the check holds one, with that room; as many rows as the check holds in two seconds (at least two, in powers of
  two). The check's pace is measured, not fixed: the seconds of the page each of its rows took over the last three
  seconds of its work, from its own record of the rows it holds (`perRowOf`, kept at every ask and every look of the
  check; a quarter second a row until it has held two). Then the rows of that lattice between the playhead and the first
  asked ahead, nearest first, so that a row the check is reading as the playhead nears it stays asked. All on one lattice,
  so that as the playhead moves on, the rows asked before stay asked. At rest the times either side, as 18.15 has it.
- *The newest row held at or before the playhead is drawn* (`GridSource.behind`, `RunChecks.heldBefore`). While the
  playhead's own rows are not held, the newest saved row at or before it that the check holds is drawn as saved, said
  with the time it was saved at and "being checked" (the legend, the card, the line below); never a row past the
  playhead, never one the check has not held, never another level, box or slab. Where the picture lacks its bricks they
  are read (one read at a time), the row read last drawn meanwhile where it is newer (`catchUp`); and once the row
  behind is drawn, the row the playhead reaches next among those the check holds is read before the playhead gets there
  (`readAhead`, `RunChecks.heldAfter`), so that it is drawn as the playhead passes it. The look of loading only where the
  check holds no row at or before the playhead.
- *The line in view* (`fieldStatus`, `src/lenses/spatial_legend.js`; `src/ui/legend.js`). While the field shown is not
  the playhead's, a line under the field's scale's title says what the picture is: "Shown as at 5.125 s: the time shown
  is being checked" (or "being read"), "Being checked: drawn once the run's check holds it", "Being read"; nothing once
  the field is level. On a phone, where the legend stands folded to its toggle, the same line stands on the toggle, under
  the field's name. In view without scrolling at 1440 by 813 and on the phone.
- *The card's line of the check's order*, level with the reader's: "…held so far, those of the time shown first (the
  check reads the run's other data files first, and the rows of the time shown before the tracks' rows; its store has
  fetched N of the run's M data files since the check began)", and "…until then the newest saved row it holds before
  that time is drawn, said with the time it was saved at, or the look of loading where it holds none…". The card's
  check also looks at the reader's record twice a second (its ticker), so that a row held between the reader's pauses
  shows the playhead again at rest: the reader pauses only where a slice of its work runs past its 8 ms, which a check
  that waits on its files' fetches seldom does.

**Measured** (the lead's probe, on this tree's own server, 1440 by 813, a new profile, played at 1x at once; the
demonstration package; the machine loaded by other work, so times only side by side; logs and pictures in the lane's
scratch). "Behind": the playhead's time less the time the picture shown is of, every 250 ms while the check runs, once
the field shows a saved time after 0.

| | Staged tree (`da633c7f4`) | Reader's order, view as before | Reader's order and this view |
| --- | ---: | ---: | ---: |
| First row held, after the play began | 7.1 s | 2.5 s | 2.9 s |
| Field first shows a time after 0, after the play began (playhead) | 19.8 s (19.7 s) | 4.2 s (4.1 s) | 4.0 s (3.2 s) |
| Behind the playhead: median, 90%, most | 2.1, 4.1, 5.0 s | 2.4, 6.3, 8.0 s | 0.08, 0.43, 0.54 s |
| The check ends, after the play began | 30.8 s | 30.2 s | 30.6 s |

The last two side by side within minutes of each other; the staged tree's an hour before, on a busier machine (its
page built in 14.5 s, against 5.4 and 5.8 s). An earlier run of the view as before on the reader's order, at the staged
tree's load, stood 6.3 s behind at the median and 15.3 s at most.

**The check's time, split** (cold, left at rest, from the check's start; the lead's question of 19.11). On the staged
tree: 4.5 s reading the run's data files that hold no field's rows, of which 4.0 s waiting on one (a 4 MB file of the
bodies' tracks, whose body took 4.0 s to arrive where files of its size took 50 ms before the first picture), then 2.1 s
of the tables and the tracks, then 3.4 s for the field's 241 rows: 9.9 s. With the reader's order: the same first
phase (4.3 s on that file), the rows asked first at 5.8 s, the tracks about a second, the rest of the rows 3.5 s: 11.1 s.
Played, the field's rows take ten times as long (about 7 a second, against 70 at rest): the play's frames share the
page's thread with the check's slices.

**Held by** the Node test of a field on a grid (`tests/spatial_view.test.mjs`: the row behind drawn as saved, each value
the reader's own at its time, said; the look of loading where none is held; the rows asked while playing and at rest,
each ahead row one the playhead reaches after the check holds it; planted, the row behind left out, and the rows at rest
asked while playing); the grids' row 15.11 (a run played while its check runs, paced by the row's gate: asked for its
own rows then only rows ahead; each frame the newest held row at or before the playhead, said; the line in view),
planted three ways (the rows at rest asked while it plays; the row behind left out; the line left out); row 15.8 (the
line on a phone's folded legend), planted (left off); row 16 (the line while a row is read), planted.

**Rows turned:** "grids: 15.5" (at 0.75 s, the row the check holds before it, 0.5 s's, is now drawn as saved, where the
picture of 0.25 s stood); "grids: 15.8" (the line on the toggle added to the claim); "grids: 15.9" (the card's words of
the check's order); "bodies: 2" (a whole cell is held at its two levels of detail and shown at one: point 3 below; the
bound of objects counts both, and the row now holds that a slot shows no more than one level's).
`tools/references/spatial_rows.json` says each.

**A whole cell drawn lighter at the whole level (point 3).** At the whole level (a body under 125 pixels long, so that a
pixel is at least a 125th of the cell), what is finer than a pixel is drawn lighter (`RodBacterium.detailOf`): each
ribosome four-faced at its own place (every one kept), as large as covers as much of the screen as the ribosome on the
mean over every way it is seen (its surface the ribosome's: a convex form's mean shadow is a quarter of its surface),
so that the cell reads in the same tone (four-faced at the ribosome's own reach it read paler); the chromosome's tube
with a quarter of its rings and three faces round; the messenger threads (a few nanometres across) not drawn. The near
level drew the full cell (now by size: below). A whole cell there is 80,498 faces, not 1,020,428 (the Node test of 32 bodies by their
models). Each lighter drawing is made with its slot, never at a frame, and chosen by its body's level; a slot holds the
cell at both levels and shows one (the bodies' row 2).

Counted in the browser (my picture tool with its count of a frame: the renderer's own draws and triangles, a frame's
median and worst of 30), `medium-motors` (32 bodies of one form) and the 256-body medium, 1440 by 900, the machine
loaded by other work (frame times only side by side). At 256 bodies the medium's spread never puts more than about ten
bodies at the whole level's size at once; the bound of 64 is counted by asking every body for the whole level
whatever its size (the slots fill to 64, the rest stay far).

| | Staged (`da633c7f4`) | With the lighter whole level |
| --- | ---: | ---: |
| 32 far | 7 draws, 353,027 triangles, 40.0 ms | 7, 353,027, 28.8 ms |
| 32 whole | 391 draws, 33,366,147 triangles, 57.5 ms (85) | 359, 3,288,387, 52.0 ms (102); asked whole: 42.4 ms (69) |
| 25 near, 7 far | 309 draws, 26,575,427 triangles, 52.2 ms | 309, 26,575,427, 52.9 ms |
| 4 at the machine, 28 far | 61 draws, 4,820,211 triangles, 28.9 ms | 61, 4,820,211, 30.1 ms |
| 64 whole of 256 | 776 draws, 69,200,899 triangles, 67.7 ms | 712, 9,045,379, 58.8 ms |

Before the bound of 64 (four bodies of a form whole, `c3cce1972`, 19.11): 56 draws, 4,501,571 triangles, 43.5 ms on a
busier machine. A frame with every body asked whole, the staged tree and this one alternated, three rounds each (a
frame's median of 30 in each): at 32 bodies 43.3, 43.3 and 41.0 ms before, 34.0, 33.8 and 33.3 ms after; at 64 whole
of 256, 36.8, 38.6 and 48.1 ms before, 42.7, 40.8 and 60.2 ms after, no faster (what holds that frame is not the
triangles). So: 32 whole bodies cost fewer triangles than four did, and their frame is about a fifth shorter; the
draws are not brought down (about eleven a whole cell: its eight drawings shown at the whole level, each glass seen
from both sides drawn in two passes, its back and its front), nor is the frame at 64 whole of 256. Each slot is a
drawing of its own so that three.js orders each body's glass among the others'. Drawing every body's pieces of one
kind in one instanced draw would bring the draws to a few, but three.js sorts a transparent object by its middle, once:
one draw of every body's membrane would be drawn in the instances' order, not from far to near, and where two bodies
overlap on the screen the nearer's glass would be drawn under the farther's. The opaque pieces (the ribosomes, the
chromosome) could be one draw for all without that; the glass would stay a draw a body. Not built: the lead's to choose.

**The near level by the size of each part on the screen (point 3, near).** A near body (from 125 pixels long) was the
full cell, the Scope view's, about 1.03 million triangles a body: its ribosomes 870,400 (6,800 of each subunit, 80
and 48 faces), its messenger threads 85,680, its chromosome's tube 45,000 (4,500 rings, five faces round), its
envelope's three shells 16,428, its hairs 2,400 (120 of 20 faces), its threads' tubes and drums about 4,400. On the
demonstration, whose camera opens following a swimmer, bodies go from `far` to `near` and seldom stand at `whole`:
the levels' sizes as set (`whole` from 36 to 125 pixels long), the whole level's size band a narrow band of depth
there. A body 150 pixels long cost what a body 2,000 pixels long does. Each part of a slot's cell now has its
drawings, lightest first, each from the length of the cell on the screen from which it is shown (`detailOf`,
`DETAIL`): a ribosome four-faced while it is under 2.5 pixels across, eight-faced under 5, twenty-faced under 8 (each
of the piece's own surface, so of the same mean shadow), the full piece above; the chromosome's light tube while it is
under 2 pixels wide; the messenger threads not drawn while their faces are under a pixel. The whole level shows the
lightest, the motor level and a body no screen judged the full one, and the near level the one its size asks for, kept
until the size is a tenth past the bound either way (`tierOf`, `showTiers`; at each frame `detail`, which touches a
body only where its drawing changes). Every ribosome is drawn at every size. On the demonstration's followed body the
ribosomes change at 232 and 259 pixels (four- to eight-faced, one subunit then the other), 458 and 544 (eight- to
twenty-faced), 752 and 831 (to the full piece), the chromosome at 544 and the threads at 607; the motor level begins
at 831. Through fourteen pictures from 184 to 831 pixels the middle of the body reads #597ea8 to #5b81aa, within two
levels, and nothing is seen to change at any of those sizes (three runs of crops through the changes, with the
hand-back of this part).

| The demonstration, 1440 by 900 | `8f763b69e` | `a99b6d756` | With the near level by size |
| --- | ---: | ---: | ---: |
| Opening (7 near, 1 whole) | 121 draws, 7,764,975 triangles, 27.1 to 27.8 ms | 121, 7,764,975, 26.8 to 27.7 ms | 105, 1,008,505 (13%), 20.7 to 21.7 ms |
| One zoom (`far` 0.5) | 62 draws, 3,486,857 triangles (3 near), 18.9 to 19.1 ms | 74, 4,535,753 (4 near), 20.3 to 21.7 ms | 61, 762,273 (17%), 17.9 to 19.1 ms |

Frames alternated tree by tree, three rounds, the load about 9 to 10, a frame's median of 30. The 28.6 against 19.5 ms
of the first round of measuring at the zoom, with the same draws and triangles, was the machine's load: alternated, the
two trees' frames at the same draws stand within a millisecond. At the zoom `a99b6d756` has one body more near than
`8f763b69e`: the camera's last turn after the move is now told to the lens (the words over the picture, point 9), and
the body's level is judged from where the camera stands. The middle of the followed body: #4f72a0 before, #4f739e
after at the opening; #4f759f and #50779f at the zoom. Held by the Node test of 32 bodies (a cell 150 pixels long as
the whole level draws it, 500 pixels twenty-faced, 1,500 the full cell; the motor level full whatever its size; a
drawing kept until the size is clearly another's; planted, the full cell at every size and level) and its count of a
frame (a near body 150 pixels long adds 86,298 triangles, full 1,026,228).

What a press finds a body and a thread's room by drew nothing, no colour and no depth, and was drawn every frame: 2
draws and 177,792 triangles at 32 bodies in one form (on the demonstration's eight forms, 8 draws and 175,232
triangles of the bodies' forms, and the rooms'). Its material is now not visible: the renderer leaves it out of every frame, and a press's ray still meets it
(the bodies' row 3, a press on a body; the Node count, planted drawn again).

How many bodies can be whole or near at once, and the public example (`bodies-in-medium`, its own opening, drawn by
the viewer's model, 1440 by 900):

| | origin/main `7813b80b9` | This tree |
| --- | ---: | ---: |
| At once whole or near: the demonstration (8 forms of 4) | 32 | 32 |
| At once whole or near: the 256-body medium (one form) | 4 | 64 |
| At once whole or near: `bodies-in-medium` (one form of 32) | 4 | 32 |
| `bodies-in-medium`'s opening | 4 whole, 28 far: 10 draws, 361,552 triangles, 16.6 ms | 29 whole, 3 far: 328 draws, 3,176,846 triangles, 35.7 ms |

The public example's opening asks 29 of its bodies for the whole level; on origin/main four of its one form could be,
the rest drawn far. Its cost now is the whole level's draws, about eleven a body (step 3: one draw per kind across
bodies).

**What a frame costs with many bodies whole (point C).** Measured first, at the same still camera, three rounds, with
one kind of thing at a time left out of the picture (moved to a layer the camera does not draw), the renderer's own
time on the processor timed in the page round its draw (no observer). Frames come at the display's refresh: origin/main's
16.6 ms is its floor. On the public example's opening (29 whole) the frame was 31 to 36 ms in 328 draws: left out,
the envelope's glass brought it to 19 to 20 ms and 125 draws (the renderer's time from 14 to 18 ms to 3.2 to 3.7), the
ribosomes to 24 to 28, the hairs to 27 to 28, every other kind (the chromosome, the messenger threads, the threads, the
far forms, the field, the outline, the words over the picture, the finishing passes) within the frame's own spread;
the script outside the renderer 0.02 to 0.1 ms. On the demonstration's "box" (32 whole) the same: 36 to 39 ms, 22 to 23
without the glass, 25 to 28 without the ribosomes. The glass was seven draws a body: the membrane and two shells,
each seen through from both sides and so drawn twice by three.js, its back and then its front, sorted far to near
with every other body's, so that its material changed at nearly every draw (about 55 microseconds a draw on the
processor), and a form a press finds the chromatin by in the Scope view, drawn with no colour and no depth.

What changed, at the whole level only (near, every body is drawn as before):
- each shell of the envelope is drawn from both sides in one pass (`envelopeOf`, its own material, `forceSinglePass`),
  three draws a body, not six, each body still its own draw so that the glass is drawn far to near where bodies
  overlap;
- each form's ribosomes at their lightest (four-faced) are one draw for every body drawn so, one a subunit
  (`crowdOf`): every piece's tetrahedron set once at its place in the cell, in its colour, flat as it was, and that
  form drawn once for each body by its row of the whole cells' placings (`aSpRow`, an instance each, written where the
  bodies drawn so change: `crowdRows`); the chromosome's light tube likewise (`crowdOne`). What is seen through stays a
  draw a body;
- a form that draws nothing, no colour and no depth, is not drawn (the chromatin's press form: nothing presses it in
  the model).

Alternated, three rounds each, a frame's median of 30, 1440 by 900, the load 3 to 5:

| | origin/main `7813b80b9` | `92b0db32f` | Now |
| --- | ---: | ---: | ---: |
| Public example's opening, still | 10 draws, 15.8 to 17.6 ms | 328 draws, 31.9 to 36.3 ms | 128 draws, 17.6 to 20.2 ms |
| The demonstration's "box", still | 401 draws, 36.5 to 50.2 ms (6 near) | 360 draws, 35.0 to 39.7 ms | 160 draws, 21.0 to 23.3 ms |
| Public example's opening, playing | 16.5 to 18.6 ms | | 17.7 to 18.9 ms |
| The demonstration's "box", playing | 52.8 to 58.5 ms | | 35.2 to 38.3 ms |

The box played is still two refreshes: the lens's own step there is about 6 ms (the bodies placed, 3.4 ms of it,
1.8 ms the model's; the field's and the rest's, 2.8 ms) and the renderer's about 11 ms. Not brought down here.

Nothing visible moved: the whole cells' middles on the "box" (eight bodies, 7 by 7 pixels each) #5578a3 before and
after in the light theme, #5d7ca5 and #5d7ca4 in the dark, #5a7ca4 without the field; the followed body at the
demonstration's opening #5780a5 both; over the whole picture a mean of 0.01 to 0.03 levels apart, at most 22 at a few
edges (1,092 of 1,170,720 pixels past 8 on the "box"), and two bodies that overlap drawn in the same order (a pair of
crops). Held by the Node test of 32 bodies (the three shells each in one pass at the whole level and in two near,
planted two passes; the ribosomes and the chromosome of every body whole in three draws and none by a slot, every
piece kept, planted the crowds' rows not written; no slot draws a form that draws nothing).

**A far body, and a body seen from a preset (point 4).** A far body was one solid form in the membrane's teal beside
glassy whole cells, and a body changed colour as it crossed the size where the level changes. It is still one form (the
far level costs what it did: 7 draws and 353,027 triangles at 32 bodies), now in the tone a whole cell comes to on the
screen just above that size, the picture's own; nothing recorded. Measured on the demonstration, from the preset "The
whole chamber, from above" (bodies about 45 pixels long), at eight bodies' middles, each over the field and over the
page's ground with the bodies drawn and hidden: a whole cell's middle lets through 3% of what lies behind it and shows
#5678a2 (light theme) and #5e7ca3 (dark). An unlit form in that tone matched there and not on the 256-body medium, seen
from the side, where whole cells read #76a1ca against it: a whole cell's tone follows the light. The far form is
therefore lit as the cell is, in the colour (`FAR_TONE`, #6d92ba light, #7fa2cc dark) that two rounds of measuring
found to make it come to the whole cells' tone beside it: on the demonstration from 1.4 times that preset's distance
(17 bodies far, 15 whole) far #5479a3 against whole #5579a3 (light) and #5b7ba3 against #5b7ba3 (dark); on the 256-body
medium (244 far, 11 whole) #78a3d4 against #76a1ca. Held by the Node test of the levels (`tests/body_models.test.mjs`:
the colour in each theme, lit; planted, the membrane's teal). And a large body seen from a
package's preset was drawn far: a preset placed without a flight puts the camera in its own step of a frame, after the
lens's own step (`watch`) has told each arm where the camera stood, and no frame follows, so every body kept the
level the camera before had asked for. The preset now tells the lens where it put the camera (`PresetCamera.aim`,
`view.watch`). Measured on the demonstration from its preset "The whole chamber, from above": every one of the 32
bodies, each 40 to 49 pixels long there, at the whole level (before: 26 far, the six near swimmer 1 near, from the
opening's camera). Held by the bodies' row 9b (the package's preset chosen at once, from a camera four times as far:
every body at the level its size from the preset's camera asks, some whole); planted, the placing not told to the lens.

**Hairs (point 5).** The model's hairs are the Scope view's own (`cell_scenery.js`, `pilus`), at the species' file's
width (7 to 10 nm), as thin as they are: about a pixel wide on a whole or near cell, all edge, where the glass's darker
rim drew them as dense dark lines. They keep their width; their glass is drawn without that rim and lit a little from
within (`HAIR_LIFT`), in its pale tone. The Scope view "To scale", a cell some 300 pixels long, draws them as thin
grey lines too, no paler. Held by the Node test of 32 bodies (the hairs' glass pale and without its rim; planted, the
rim put back).

A hair is a fraction of a pixel wide on a body 45 to 150 pixels long, and drawn at a whole pixel's strength there each
one gathered with the others into a white halo stronger than the cell. Each slot's hairs therefore have a material of
their own (`hairOf`), synced with the form's hairs, at an opacity of the hair's width on the screen, a whole one at
most (`hairStrength`, set at each frame where it changed): a hair a third of a pixel wide is drawn at a third of its
strength, so that the hairs fade with distance; their width stays the species' file's. Close up they are no brighter
than the envelope's rim (a body 544 pixels long: the brightest hundredth of the hairs' pixels 153 to 159 in luminance,
of the rim's 166 to 171). Held by the Node test of 32 bodies (a third of a pixel at a third of the strength, two pixels
at the whole, a tenth at a tenth; planted, a whole pixel's strength at every width).

The threads at `far` and `whole` are lines a pixel wide at 0.85, wider than a thread there is (0.35 to 0.48 pixels in
the bodies rows): kept so, so that the bundle behind a swimmer is seen from the box view. A part's panel says so among
the picture's own choices ("Until a thread to scale would be about a pixel and a half wide on the screen, it is drawn
as a line one pixel wide, which is wider than it is"), and the legend says nothing otherwise. A clause in the
legend's line of the threads' forms was tried and is not kept: on a phone's opened legend its note runs to one line
more with as few as seven letters more ("..., width: ..."; "...; never under a pixel wide"), and the legend then stands
over the picture's words at the window's top (the models' phone row, and its planted fault, found it: the legend's top
at 138.7 pixels, not 156.1, over words that end at 146).

**A tint and a tone (point 6).** A quantity of the body colours its envelope as a see-through tint over the cell
(`SEE.tint`, 0.45 opaque, drawn after the cell's own glass), the cell drawn under it; the skin was opaque, and the cell
hidden. A recorded state on the threads is a tone over each thread's grey, half and half (`STATE_TONE`), never a
repaint; the key's tones are those drawn (`stateKey`). Held by the models' rows (the envelope's colour, a tint over the
cell, and the legend saying so: "On a body drawn by the viewer's model the colour is a see-through tint over its cell,
which stays drawn under it: the cell's own tones show through the colour"; the state's tones the key's, not the
states' full colours), each with its fault planted (the opaque skin over a hidden cell; the legend silent of the tint;
the full colour), and the Node tests of the model (the same, planted the same).

**Exchange marks (point 7).** A mark was a box near two thirds of each side of its cell, which walled the bodies in;
on the demonstration, whose cells are 1 by 1 by 5 um, a third of each side still drew columns. A mark is now a cube,
each side a third of its cell's smallest side (`MARK`), at its cell's middle, the same for every mark whatever the
cell's shape, opaque in its colour, so that the bodies among the cells are seen between the marks; the legend says so
("A mark's size is the picture's own: a cube a third of its cell's smallest side, the same for every mark, so that the
bodies are seen among them; it is no amount"). Held by the Node test of an exchange (a cube on its grid and on one
made five times as deep; planted, a column); the exchanges' rows read each mark's colour at its cell's middle, as before.

**A chosen motor (point 8).** A press on a motor chooses its turning part, outlined by the outline's band, 2.5 pixels
each side of the part's form. A thread is a pixel or two wide: the band was all that showed of it, a dark band along
the whole thread. Where a thread is thinner on the screen than the band (its diameter by its body's size there,
`threadPixels`), it is now lit in the outline's ink itself, and neither its form nor the room it turns in is banded
(`Outline.find`, `BodyScene.light`); a wider one is outlined as any other part, and what a part sweeps where it turns
too fast to follow is outlined as before. Held by the Node test of 32 bodies (a thin thread lit, not banded; a wide one
outlined, not lit; found again as the camera moves the width across the band; planted, the thread's width not known,
so a thin thread banded) and by the bodies rows 3 and 15 (a thread pressed, 0.48 pixels wide, and one chosen before
its motor's turning is read, 0.35 pixels wide, each lit in the ink with nothing of it outlined; planted, a thin thread
banded).

Lit alone, the chosen thread was so close to the others that it had to be looked for. The mark of a choice is the
picture's own, and may be drawn stronger than the part: a thin thread chosen is also marked by its own form pushed out
a pixel each side (`LIT_PIXELS`) in the outline's ink, so at least two pixels wide and never the band (its form where
the model outlines one: in its forms, or at the machine's level; else its line as a tube to scale, the model's "mark").
The rows say what is drawn: bodies row 3 ("lit in the outline's ink and marked in it two pixels wide at least, its
room not outlined") and row 15 ("lit in the outline's ink and marked by its own form"); the Node test reads the mark,
pushed out a pixel each side.

**Small things (point 9).** The card's "Its numbers as it ran" keeps its value column at least nine letters wide
beside a long name (a name's column at most 45%). The words over the picture (that the numbers are invented, that a
body is the viewer's model) stand in the middle of the room the cards leave, the cards on the left counted (the stage's
`cardsLeft`, set by the page), and wrap within it: they stood behind the left cards. They keep that place after a
camera that turned where it stood: a picture of the opening view taken 2.2 times farther off showed them mid-picture,
over a swimmer, where the camera before its last turn would have put them (the up of the opening's own camera eased
back to the page's after the camera was moved, its last step after the lens's own step and with no frame after it, and
the frame's step looking only at where the camera stood). The frame's step now looks at the camera's turn and
projection and the screen's width too (`viewKey`), the ease's step tells the lens of the turn as a preset's placing
does, and the pin takes the camera's matrices as it stands (`tests/body_models.test.mjs`: the words at the picture's
top after a move with no frame drawn, and after a turn alone; planted, each step put back). A chart's event numbers over its
time axis never overlap: a number too close to the one before stands a row higher, over its own time (three rows at
most), and a run too close even for that is numbered once, as a range ("7–17") at its middle; every event is still
marked and named below (`tests/spatial_charts.test.mjs`, planted: every number on one row). The bar's stamp over an
example's picture (a replay's "Demonstration with invented numbers: ...") stands on the plate the page's other words
over the picture have, so that it reads over a dark field.

### 19.13 A thread too fast to follow: judged by the run's rate, faded over time, and drawn as a whisper

Found on 13 December 2026: at a speed of 0.01 the threads flipped, frame by frame, between their own forms and the
picture of a thread too fast to follow (at 0.001 they were steadily the first, at 0.1 steadily the second).

1. **The cause.** How sharply a turning part is drawn was the turns its recorded phase made over one drawn frame's
   stretch of the run (13.4). That stretch is the frame's own length times the play's speed, and a frame with a cloud
   drawn takes two to six times as long as one without and varies from frame to frame (on the full tank with its water:
   37 ms at the middle, 64 ms at nine in ten, 183 ms at the most): at 0.01 a drawn frame covered 0.3 ms of the run at
   the middle and up to 2 ms, and a thread turning on the order of a hundred times a second crossed the line between
   "followed" and "too fast" (a sixteenth to an eighth of a turn a frame) and back: in 300 frames playing at 0.01 on the full tank with its water, 92 of its 95 threads
   changed side 1,186 times; without the water, none.
2. **The mend** (`spatial.js`, SHARP, `sharpOf`). The judgement is the turns at the run's recorded rate over the drawn
   frame's stretch, in a frame of the page's nominal length (a sixtieth of a second) at the play's speed: by the run's
   speed and the thread's recorded turning rate, never by one frame's own length. And what is drawn moves toward that
   judgement over the visitor's time, by 1 - exp(-dt / 0.12 s) of the way at a frame of dt seconds (and at it once within
   0.005 of it), never switched in one frame, about half a second from one picture to the other: from sharp at a pause (a pause and a jump draw sharp at once, as before), so that the threads fade into their
   swept forms as play begins; a part seen again after it was left unread starts at its judgement. After: in 300 frames
   at 0.01 with the water, no thread changed side (each steadily in its own forms, as at 0.001); at 0.1 each thread
   faded into the picture of a thread too fast to follow (102 changes of side among the 95 threads in the 300 frames,
   measured again on the tree as committed, with the fade of 0.12 s).
3. **The whisper** (`rod_bacterium.js`, FAST). At true speed the bundle read as a solid shape behind a swimmer: each
   thread drawn at its angle at that instant at least 0.4 of its own opacity, inside a shell 0.18 opaque where the line
   of sight grazes it. It is now a whisper of motion: the thread at least a tenth of its opacity, the shell 0.06; the
   strength of before and a lighter one (0.22 and 0.11) are kept for a picture beside it (`setFast`). What a thread too
   fast to follow is drawn as is unchanged otherwise: nothing says a turning the run does not record, the change from
   followed to too fast does not jump (its share and its shell's change with the sharpness), a press meets the thread by
   the room its helix turns in, and a thread the outline lights in its ink (chosen, under the pointer or marked by an
   entry, where it is thinner on the screen than the outline's band) is drawn no fainter than 0.4, so that it is still
   found; a wider one keeps the others' share and is outlined by its hull. A part kept in the middle and not chosen is
   drawn as the others are: measured on the full tank at 15 s, the first thread of `swimmer-5` chosen drew at 0.4 from
   the whole box and near it, and kept in the middle alone at 0.1.
4. **Rows.** The browser check's frames stated at a speed (the models and pages parts) are now a second of frames, each a
   sixtieth of a second played at that speed, past the fade (planted, as before: a frame stated at true speed read as
   followed); the bodies part's count of a playing frame's draws plays forty frames before it counts, past the fade, and
   the modelled part's 32 rods played count their frames once every part stands wholly at its judgement (sixty at most).
   Node: the played shaft's sharpness at frames of 1/64 and 1/128 s by the rate and the fade; 32 frames of
   1/64 and 1/16 s in turn cross no line and back, no frame's change past what the fade allows in its time (planted: the
   judgement on each drawn frame's own length, 20 crossings and more, found); the whisper held, the strength of before set
   and written at once, the thread never fading to nothing (planted), a thread lit no fainter than 0.4 (planted: the lit
   mark lost).

## 20. A field read in three dimensions: a cloud with whole cells in it

Designed on 13 December 2026 on the branch `visualizer-field-3d`, made from the lane's head `62bbacd49`, before the
code. Nothing of the format changes: no field of a package, no call of the reader, no validator; a package that plays
today plays the same. The owner chose on 13 December 2026 three ways to draw a field in depth (Wakes, Food cloud,
Eaten as recorded) and how they look: "lush 3D, impressive and also directionally scientifically accurate even some
things are estimated and modified for a 'better understanding' effect". For a field's picture the rule is eased
accordingly: the picture may strengthen, smooth and estimate so that what happens is understood, as long as its
direction is the run's (more is drawn where the run has more, a loss where and when the run lost); nothing is moved in
time, no change is drawn where the run has none, no body or event is made up, and what was strengthened or estimated
is said in one plain line of the legend. Every number the page gives (a probe, a readout, a chart, the ends of a colour
bar) stays the reader's, or is said to be worked out. The bodies, their places and their turning stay as recorded.

### 20.1 What part 0 found

Looked at on the demonstration (its glucose on 56 by 40 by 2 cells), on the fixture `bodies-in-medium` made with 32
bodies on 128 cells an axis (one field, 1.986 to 2.0 uM: much the same everywhere, a small loss in a high level), on
`field-grid` at 128 cells an axis, and on the first demonstration package with a deep field (a patch of glucose in a box
of 48 by 32 by 24 cells, and a product that starts at nothing).

- **The volume** (section 14) is its box drawn by its far faces, see-through, in the order 5, tested against the depth
  and writing none, marched from where the ray enters the box to where it leaves it, whatever lies between. Where an
  opaque piece of a body (the ribosomes, the chromosome, a drum) lies in front of the box's far face, the whole pixel
  fails the depth test: no fog is drawn there, not even the fog between the camera and the body. A body inside the
  cloud is drawn over it whole, never dimmed. The envelope's glass (the orders 6 and 7) is drawn after the volume and
  over it, never dimmed: a body behind the cloud has its inside dimmed and its glass bright on top of the fog.
- **The level surface** is opaque and writes its own depth at its crossing: it sorts rightly with the bodies' opaque
  parts and their glass.
- **The slice** is an opaque plane writing depth: at the floor it is right; through the middle it hides every body
  below it.
- **Cost** (a frame's median of 30, the cores shared with another's jobs at the time, so as differences only): at pixel
  ratio 1 the volume's march is lost in the noise; at pixel ratio 2 it adds about 15 to 25 ms over the slice on a field
  of 128 cells an axis. The march's cost follows the pixels.

### 20.2 The third row: the reader gives it

The epoch's first saved row, held beside the playhead's one or two, needs nothing under `src/spatial/`: `fieldTimes`
gives the saved times and the segments (the epoch's first saved time, and its segment and row); `fieldNeeds` and
`prepareField` at that time read its resources (a saved time needs one row); `fieldRow(id, segment, row, { level, box,
into })` writes it into an array the lens keeps; before each read for the playhead, `releaseField(id, { keep })` is
given the union of both wants' resources, and the store never lets go of what a field holds (`grid_reader.js`, `prepare`
and `keepOnly`). The lens counts the three rows against the budget itself (`prepareField` checks only its own call's
bytes), so the level read is chosen by their sum; a row the run's whole check has not held is never drawn, the first
row too, and the first row is put among the rows the lens asks the check for first (18.15's `fieldRowsFirst`), so that
Wakes does not wait for the check's end; at a change of epoch the first row is the new epoch's, said. The reader gives
no field's least and most by row (only the run's, `fieldRange`); where a way needs the first row's most, it is the most
of that row's own saved values, read from the row (a small head for the reader: `fieldRange(id, { level, segment,
row })`, from the chunks' `value_min` and `value_max`, which carry `row_start` and `row_count`).

### 20.3 Cells in a cloud (A): the bodies seen, the cloud in front of them, and no more

1. **A depth of what the cloud stops at** (`src/lenses/spatial_cloud.js`, `CloudDepth`). At each frame a volume is
   drawn, just before the picture (the stage's `beforeDraw`, `src/core/stage.js`: from the camera as it stands once
   every tick has moved it; drawn in the lens's own step it lagged a preset's aim, which ticks after it, by a frame, and
   each body's held patch of cloud sat beside the body when seen close), one pass draws the depth of what stops the
   cloud into a texture of the drawing buffer's size: each body's envelope (the forms a press finds the bodies by: one instanced draw a form for every body, placed
   at every frame already, otherwise drawn in no pass), which stands for every piece of the body, since they all lie
   inside it, and every other opaque thing under the lens (an opaque slice, a level surface marched on a grid, the
   exchange's marks, a body no model draws). The body models' own groups are left out of the pass: their envelopes stand
   for them, so the pass costs one draw a form, not the crowds again. The scene's lights are drawn with the pass, so
   that no lit material is set up again for a pass without them. Its layer is 28, which no other pass uses (the finish's
   are 29 and 30).
2. **The cloud drawn after every body and its glass** (order 9.5, after the shells at 6 and 7 and their tint at 8),
   not tested against the picture's depth but marching from where the ray enters the box to the nearer of where it
   leaves and that depth: the fog in front of a body is composited over it, so the body is dimmed by what lies
   between; behind a body the march stops at its envelope (a whole cell lets 3% of what lies behind it through, 19.12,
   so the envelope is taken as opaque, and the legend says so). While a cloud is drawn the envelopes also write their
   depth into the picture itself, after the glass and before the cloud (order 9, drawing no colour), so that what is
   drawn over the cloud stays behind a body where it lies behind it.
3. **What lies in the cloud wins.** A swimmer takes from the cell at its own middle, so the strongest change sits on it
   and its bundle: a cloud composited rightly would wrap every swimmer in its own glow and bury one in a patch's core.
   How much cloud may lie over whatever stops the march (a body, a slice, a level surface) is limited (`OVER_BODY`, 35%
   for now, to be chosen by eye on the candidates of 20.9): the same colour, held lighter. The legend's line says so:
   "What lies in the volume is seen in it: the cloud in front of a body, a slice or a level surface is held light, at
   most 35% of it, each body's envelope taken as opaque, and the threads and hairs are drawn over the cloud." Where the
   march ends on the box's far face (nothing stops it), it is drawn whole.
4. **What the march does at each thing drawn:**

| Drawn | In the depth the cloud stops at | Drawn before or after the cloud |
| --- | --- | --- |
| A body's opaque pieces (ribosomes, chromosome, drums, a machine) | by its envelope | before: dimmed by the cloud in front, at most `OVER_BODY` |
| A body's envelope (its three shells of glass) | yes, by the press forms | before: as its pieces |
| A far body (one form) | by its envelope | before |
| The threads (lines and tubes) and the hairs | no (a pixel or less, see-through) | after, over the cloud, tested against the envelopes' depth, so that a thread behind a body stays behind it; never dimmed, said in the legend's line |
| The trails, a body's path | no | after, over the cloud, as the threads |
| The exchange's marks | yes (opaque) | before |
| The outline of what is chosen or pointed at | no | after, over the cloud: a choice is always seen |
| An opaque slice of the same field or another | yes | before: seen through the cloud in front of it, at most `OVER_BODY` |
| A level surface marched on a grid (section 14) | yes, at its crossing | before, as a slice |
| The cloud's own level surfaces (Food cloud) | no: they are crossings within the same march | in the cloud |
| A body drawn as its recorded shape (no model), opaque | yes | before: dimmed, at most `OVER_BODY` (seen on the full tank) |
| What is drawn see-through and by no model (a sheet's glass, a skin or a fill) | no | before: under the cloud's whole column, as before A |
| The box's edges | no | after, over the cloud |
| The box's floor (a faint see-through plane) | no: it lies on the box's own face, where the march ends | before, under the cloud |

   What is thin (a line, dots, or a mesh marked `thin`) has its order raised past the cloud's only while a cloud is
   drawn, and an opaque thin thing (a trail at full strength, the outline) is drawn as see-through meanwhile at its own
   opacity, since what is opaque is drawn before everything see-through whatever its order; all of it is put back once
   no cloud is drawn, so that nothing else changes.
5. **The water before anything is gone.** Wakes at 0 s would be an empty page. The box reads as water from the first
   frame: its twelve edges drawn as thin lines and its floor a faint plane, in the page's ink (30% and 5%, the picture's
   own), drawn with every volume; and, in Wakes, the water a faint even body (the picture's own, said), so that a wake
   reads as a change in it (built with Wakes, 20.4).
6. **What was measured, and what is left.** A row of the grids part reads it on the whole picture's medium (32 bodies,
   each drawn by its model, in a level on a grid four cells deep), its pixels drawn with the cloud, without it, and with
   neither: most of the bodies' pixels are dimmed, and no more than a twentieth are dimmed past the limit (on 13 December
   2026, 90% dimmed and 0.4% to 0.7% past it in the blue scale, 2.6% in the water's amber of 20.10; those are bodies
   behind the box, rightly seen through its whole column, and bodies' edges). Planted, the march not stopping at the bodies (as before: nothing dimmed) and no limit to the cloud over a body
   (14% past it) are each caught. Node rows hold the orders, the envelopes' depth and the box's edges and floor. The
   canvas smooths its edges and the depth does not: at a body's edge the cloud of a pixel is the one its middle finds, so
   an edge may carry a pixel's fringe of the cloud's whole column or of the held one, to be looked for on the close
   candidate at the screen's ratio 2.
7. **What it costs, in counts** (13 December 2026; the times wait for cores no other job holds). The full tank (28
   bodies, the box's preset): a frame with the volume was 142 draws and 2,244,719 triangles before, and is 153 draws and
   2,398,051 with the depth's pass of 8 draws and 153,328 triangles more (the envelopes, drawn twice); the programs stay
   18 frame after frame (no material is set up again for the pass's lights). At 256 bodies drawn by their model the
   volume adds 3 draws and 1,401,870 triangles to the picture and 2 draws and 1,463,296 triangles in its pass: the
   envelope solids (the press's forms, about 5,700 triangles a body) drawn twice. Two things to cut next: a lighter
   solid of the envelope for the cloud alone, and the walk for what is thin made only where the lens's objects change,
   not at every frame (the lens's cloud step was 2 ms of the processor's frame at 256, under load).

### 20.4 The three ways: one march, an amount for each

Each step of the march reads an amount from textures the lens writes when a saved row is read, once a row and never at
a frame; the amount is turned into how opaque the step is by a curve, and into a colour by the way's own ramp, then lit
(20.7). Between saved times the two rows' amounts are blended by the reader's weight, so nothing is moved in time.

| Way | The amount | Recorded | Worked out |
| --- | --- | --- | --- |
| **Wakes** | where the level has fallen since the epoch's first saved row, by how much; where it has risen, by how much, in a colour of its own (a rise is never hidden) | the first row and the playhead's rows | the difference, on the processor in 32 bits from the reader's rows |
| **Food cloud** | the level itself, clear where it is near nothing, and two or three see-through level surfaces one inside another at set parts of the first saved row's most (where that row is nothing everywhere, at parts of the run's most, said) | the playhead's rows, the first row's most | how opaque, by a curve; the surfaces' places |
| **Eaten, as recorded** | the exchange's rows summed by grid cell over the run so far; for every body, or the chosen body's in one colour and all the others' in another. An exchange that gives to the field is drawn as **Given off, as recorded** | the exchange's rows (the reader's sums, `exchangeCells`, as the marks read them, section 16) | nothing but the sums' look; no spreading in it |

Wakes mixes what the bodies took with what spread, and its legend says so; Eaten is eating (or giving) alone.

### 20.5 The scales: locked for the whole run

A scale that grows with the amount would cancel the growth (a cloud as strong at 5 s as at 30 s), and pictures at
different times could not be compared: every way's scale is locked for the run, as the level's is.

- **Wakes.** Its end is the first saved row's most less the run's least: the run's least is the index's
  (`fieldRange`), the first row's most is read from the row. Where the start is much the same everywhere and nothing
  rises above it, that is the run's largest loss (the cell that started at the most and ends at the least); where the
  start is not even, it bounds the largest loss from above, by no more than the first row's own spread, and the legend
  says it is a bound. A rise's end is the run's most less the first row's least, the same way.
- **Food cloud.** The run's range, as today (`fieldRange` at level 0).
- **Eaten.** The whole run's sums by cell, read once after the first picture and never in a frame (`exchangeCells` over
  the run); their most is the end. Until it is read, the cloud waits, said.
- **By the logarithm**, one choice away for every way (for Wakes by default): it needs a lower end chosen on purpose,
  below which the water is clear, or the least spreading turns the whole tank to haze. It is chosen by eye on the full
  tank at 30 s, away from every track, and said; until that package is here, a thousandth of the end is the proposal.
- **What never changes in a run normalises the textures.** The amounts written are normalised by the run's own range
  (for Wakes the end above, for Food cloud the run's range, for Eaten the whole run's most), and the scale's ends are
  given to the card as numbers, so that a scale set by hand rewrites nothing. The ends of every colour bar are the
  reader's numbers, or are said to be worked out.

### 20.6 Which way a field opens as

Least against most does not tell a full tank from a patch (a field that starts at nothing everywhere would open as
Wakes and a loss floored at 0 would draw nothing; a box high over most of its length would open as a patch, and its
cloud would be fog). How much of the box starts high does: from the first saved row (at the coarsest level the reader
has, a rule of the picture, said on the card), the share of its cells with a value that are at least half that row's
most.

- The first row is nothing everywhere (its most is 0): **Wakes**, whose rises carry it (the product that is given off).
- At least half the box starts high: **Wakes** (a full tank, a long box high over most of its length).
- Less than half: **Food cloud** (a patch, a plume).

| Field | Its first saved row | Share starting high | Opens as |
| --- | --- | ---: | --- |
| The demonstration's glucose (56 by 40 by 2) | 1,000 to 1,199.5 uM | 1.00 | Wakes |
| `bodies-in-medium`, 128 cells an axis, `level` | 2 uM everywhere | 1.00 | Wakes |
| `field-grid`, 128 cells an axis, `solved-level` | 1.06 to 14.66 | 0.53 | Wakes (a slope; Food cloud one choice away) |
| The patch's glucose (48 by 32 by 24) | 5 to 988.5 uM, mean 61 | 0.04 | Food cloud |
| The patch's product | 0 everywhere | (nothing) | Wakes (its rises) |
| The full tank | (to be read when packed) | about 1, as described | Wakes |
| The long box | (to be read when packed) | over half, as described | Wakes |

All three ways and today's slice, level surface and plain volume stay one choice away; an opening's `drawn: volume`
takes this rule; the page's address may name a way (`way=wakes`, `food`, `eaten`).

**The bounds, as built** (13 December 2026, with the water of 20.10, whose power this rule now gives): at least three
quarters of the first saved row at least half that row's most starts full (the 4th power); any other field's water
follows the 2nd power, and the legend says it starts as a ramp where at least a quarter is so high and as a patch below
(`WATER.opening`). A level rising evenly across the box has about half of it high and, at the 4th power, its low end
was all but clear. Read by the view's own rule from the demonstration packages: the full tank 1.00 (full), the long
box 0.92 (full, read at level 2), the wide tank 1.00 (full, at level 2), the gradient 0.50 (a ramp, at level 1), the
patch 0.04 (a patch); `field-grid` at 128 cells an axis, 0.53, now a ramp.

### 20.7 The look

Chosen by eye, on candidates shown to the lead before the rest is built (20.9): a cloud with depth to the eye, lit by
the amount's own gradient or softly from one side, a glow where it is strongest, smooth between the cells' middles and
between saved times, colours that read on the dark and the light page and beside the cells' own tones; the level
surfaces with a rim that shows their curve.

- **Still when still.** The march's start is jittered by the pixel alone (a hash of its place, the same at every
  frame), so that no band shows and a paused page draws one picture; nothing is hashed by the frame.
- **The level surfaces' crossings refined,** as section 14's level surface refines its own (found between two steps,
  then halved), never left at a step.
- **Smooth, and no hole blended in.** The amounts are written as two numbers a cell, the amount times whether there is
  a value and whether there is one, so that the card's linear filter blends both and the march divides: a cell with no
  value (masked, not present, a brick not read) never lends its stand-in number to its neighbours, and where too little
  of a step's neighbourhood has a value the step is no value. Cells' middles lie at the texture's texel centres and
  nodes at theirs, so the filter blends between them as 19.11's slice does. A row of the checks with a planted hole
  holds it.

### 20.8 Smooth on a lighter card: what the march costs

- **How fine the march:** steps a cell (a half, one, one and a half, two), a choice and in the address (`march=`).
- **The cloud marched at the page's own pixels or fewer,** whatever the screen's ratio, into a picture of its own, and
  composited at the screen's pixels against the bodies' depth, choosing for each pixel the cloud's sample whose depth is
  nearest its own, so that no edge of a body bleeds.
- **A gradient stored or read at each step:** the gradient written with the amount when a row is written (three numbers
  more a cell) against one worked out at each step (six reads more a step), both measured.
- The defaults by counts at pixel ratio 1 and 2 with 32 whole cells in the box while playing, measured on cores no other
  job holds; until then, one step a cell, the page's own pixels, and the gradient stored.

### 20.9 Order

This section first; then A (20.3); then two or three candidates of the look (20.7), the first one swimmer close with its
bundle seen inside its own wake, then the patch and the full tank, shown to the lead before the rest of 20.4 to 20.8 is
built. The planes that follow a body, the readouts, coloured trails, charts and presets wait for the lead's word.

### 20.10 Water that clears: how a field's volume is drawn

Chosen on 13 December 2026 from rounds of examples on the four demonstration packages (a full tank, a patch, a long box
and a wide tank that spreads as fast as glucose in water). It replaces the even fog as the way a field's volume is drawn;
the even fog stays one choice away (the power 0, below). Wakes and Eaten (20.4) come after it as further ways.

1. **The water.** Amber, from pale where there is little to orange where it is full (`WATER.stops`: #ffe0a0, #ffb45c,
   #ff8c1a), the same on the dark page, luminous there (`WATER.glow`, 0.4 on the light page and 0.7 on the dark, by the
   page's theme, nothing to remember). Drawn as a volume, the field's scale is the water's (its slice and its level
   surface with it); the colour bar's ends are the reader's least and most, as before.
2. **How opaque, by the level.** Each step of the march is as opaque as the volume's opacity (the visitor's, or two over
   the box's thinnest side, 19.11) times its level to a power, times the thinness near the eye (item 5). The level is a
   value's share of the scale's most (of the larger end for a field of both signs): where a quarter of what was there is
   used, the water at the 4th power is 32% as opaque, so that what is eaten clears.
3. **The power, by how the field starts** (the opening rule of 20.6, which now gives the power). From the epoch's first
   saved row, read once at the reader's coarsest level (a rule of the picture, said in the legend): a field whose most is
   nothing, or with at least three quarters of its cells at least half that row's most, starts full and its water
   follows the 4th power; any other follows the 2nd (`WATER.powers`), said to start as a ramp where at least a quarter
   of its cells are so high and as a patch below that (`WATER.opening`; until 13 December 2026 the line was at a half,
   and a level rising evenly across the box, half of it high, opened at the 4th power, its low end all but clear). That row is asked of the
   run's whole check right after the playhead's own rows, and read once the check holds it; until then the volume draws
   the look of loading, said. A row that cannot be read leaves the 4th power, said. The visitor may set the power on the
   card ("Water": by how the field starts, the 4th, 2nd or 1st power, or even) and in the address (`power=0` to `8`).
4. **Lit, keeping the hue.** Each step is lit by how its level falls toward one side (`WATER.light`, strength
   `WATER.lit` 0.6): the lit side moves a little toward white, the shaded side toward its own colour's deeper tone (its
   square), never toward black; and a step is deeper where more water lies toward the light. A warm colour so stays warm.
5. **Thin water near the eye, and less of it close up.** Each step's opaqueness is multiplied by its distance from the
   eye, smoothly, from a tenth at the eye to all of it at half the box's thinnest side (`WATER.near.floor`,
   `WATER.near.length`): the cells just in front of the eye are a soft haze, and the water further off keeps its whole
   opaqueness, so that from inside the box its structure is still seen. The picture's span (the camera's distance from
   the box's middle against the distance at which the box's bounding sphere just fills the picture across its wider side,
   1 or more from the whole box) to the 3rd power, no less than a tenth, is its closeness (`thinWater`): it thins no water,
   but no line of sight takes more than 0.6 + 0.38 times it of water (0.98 from the whole box, about 64% at the closest),
   and the cloud over a body is at most `OVER_BODY` times (0.4 + 0.6 times it). At the box's preset nothing changes;
   close up among the cells the water is a soft amber haze in which they keep their own blue-grey. An earlier rule thinned
   all the water by the span alone; measured from the box's middle, it drove the water to a tenth from inside the box,
   where the gradient then seemed to vanish. The legend says it: "Near the eye the water is drawn thinner, from 10% of its
   opaqueness at the eye to all of it … µm away (half the box's thinnest side); close up, a line of sight takes less
   water, at the closest no more than 64%, and less of it lies over a body, so that the cells near the eye keep their own
   colours and the water further off its own: the picture's own."
6. **Still when still.** The march's start within its first step is jittered by the pixel alone, the same at every
   frame: no band shows, and a paused page draws one picture.
7. **The legend's lines.** "The water is drawn as opaque as its level to the power 4, its level a value's share of the
   scale's most, so that where it is used it clears: where a quarter is gone it is 32% as opaque. The power is the view's
   own for a field that starts full: 100% of its first saved row is at least half that row's most (read at level 0, a
   rule of the picture); the picture's own, no amount." (or the visitor's, or a ramp's: "… for a field that starts as a
   ramp: 50% of its first saved row …", or a patch's), and the line of item 5.
8. **No hole blended in.** The march reads the slice's own smooth rule (19.11), which never lends a cell's stand-in to
   its neighbours: where a cell has no value the place takes the cell's own, or none. The two-number textures of 20.7
   (amount times validity and validity, blended by the card's filter and divided) are a measure of cost, and come with
   the march's costs (20.8).
9. **Rows.** Node: the opening rule (full, a ramp of a third, an even ramp, a patch of a tenth, nothing, a row of no
   value, cells with no value not counted; planted: the full bound put back at a half, which opens the even ramp at the
   4th power), the legend's "as a ramp" and "as a patch", thin water's ends, the volume waiting for the rule, the scale's amber, the power from
   the card and the address and back, the legend's words, and the first saved row asked right after the playhead's.
   Browser (the grids part, on the whole picture's medium): the first saved row asked, read, and the power drawn by; two
   pictures at rest the same (planted: a picture changing at each draw); close up thinner and less over a body (planted:
   as thick close up as from the whole box); from inside the box, the eye at its middle, the water further off still
   plainly seen, the mean change the cloud makes to a pixel over 40 of 255 (planted: the water thinned everywhere).

### 20.11 Eaten, as recorded: a second way to draw the volume

Where a run records an exchange of the field (section 16), the card offers the volume drawn as what the bodies took from
the field, or gave to it: "Volume: Eaten, as recorded: the bodies' uptake". On a field that spreads as fast as glucose in
water a body's own track is gone from the field within a second (the wide tank of 20.10's examples), and only the
exchange's rows still hold it; on a field that spreads slowly it is the same track the water's tunnels show, told apart
from what spread.

1. **What is summed** (`src/lenses/spatial_eaten.js`, EatenCells). Each cell's sum of the exchange's saved rows over a
   stretch (from, to], the reader's own (`exchangeCells`), at the reader's cell number on the field's own grid (level 0):
   nothing worked out and nothing spread; between two saved rows the picture holds. The stretch is the last seconds before
   the playhead (the view's own, 2 s, `EATEN.length`; the visitor sets the length on the card and in the address,
   `last=`), or the whole run so far (`stretch=all`): a busy tank fills with the whole run's tracks, the last seconds
   never do. Of a field that lists members, the sums are those of the member drawn (the card's "Member", the address's
   `member=`), every one of the reader's questions and both scales asked of it, and the legend's lines and the colour
   bar's title name it (", of “Second”"). Until 15 December 2026 the member was left out of the questions and of what
   the textures and scales were kept by, so that every member was drawn with the first member's sums (finding 2 of a
   review of main at 22af73fce: on `field-exchange`'s node grid, member m1 drawn with m0's 16 amol, its most 1.25, in
   place of its own 32 amol, its most 2.5).
   **Where a sum stands.** On a grid of cells a sum stands at its cell's middle; on a grid of nodes, at its node, as an
   exchange's mark does and as the field's own values do (`valueOffset`, by the grid's `values_at`): the sampler on the
   graphics card (spEatAt) blends between those places (`uSpEatHalf`: half a step on a grid of cells, none on one of
   nodes), and the same rule on the processor (`eatenAt`) is what the rows read. Until 15 December 2026 the sampler took
   half a step off on a grid of nodes too, a node's sum drawn half a spacing off and blended with its neighbours'
   (finding 3: node 28 of `field-exchange`'s m0 at [20, -10, 0] nm, 1.25 amol, drawn as 0.25). The water, the slice, the
   level surface, a press and the marks already placed a value by `values_at`.
2. **The scales**, read once in the background after the first picture, the cloud waiting meanwhile, said: the most any
   cell takes over any such stretch ending at a saved time, every body together (or over the whole run); and the most one
   body takes, each body's own most so and their middle. The cloud is drawn against every body's scale, and against one
   body's where a body is chosen or the picture is close (its closeness under a half, 20.10 item 5), so that one body's
   track is seen and not drowned in the group's. A population's members, never named one by one, have no body scale; the
   group's stands for it. Neither depends on the body chosen: each is read once for the stretch's kind and length and the
   member, and kept (`EatenCells.scales`); a body's own most is read the first time it is chosen, and kept (`owns`).
3. **The body chosen** stands apart: its own sums in blue (`EATEN.chosen`) on its own scale (its own most), every other
   body's lighter (half the opacity) in the warm scale, and the legend names it ("The body chosen, Body 1, is drawn in
   blue …"). A choice is taken up at once, however it is made (a press, the card, ] and [) and when none is chosen, at
   rest as while the run plays: the selection's own handler tells the field (`FieldChoice.chosenChanged`), which brings
   Eaten to the time last placed (`FieldGuest.takeEaten`), and once the chosen body's scale is read the picture takes it
   with no other frame placed. Until 15 December 2026 Eaten took the body chosen only at a frame placed, so that with the
   run paused a choice left the last body's sums and scale standing until the camera or the clock moved (finding 1 of a
   review of main at 22af73fce, on the 32 bodies' exchange at 0.75 s).
   **A choice never takes the cloud away.** Every body's cloud stays drawn on the scales already read; the chosen body's
   blue is drawn at once, on its own scale where it has been read, else on one body's scale (the bodies' middle, the scale
   one body's track is seen on) while its own is being read, and the legend says so ("… is drawn in blue on one body's
   scale (…) while its own is being read"). A body chosen again, or the choice cleared, reads nothing. Until 15 December
   2026 every scale was kept by the body chosen as well, so that each choice read the group's and every body's scales
   again, and the cloud was not drawn while they were read: each choice with the run paused cost what the first read
   of the scales costs (item 6), and more on a run of more saved times and bodies.
4. **The look.** A warm scale from pale to deep rose (`EATEN.stops`: #ffe7b0, #ff9a2e, #d4145a) on clear water; each step
   as opaque as its sum's share of the end, to the power 0.5, with the water's opacity, its thinness near the eye and its
   cap on a line of sight close up (20.10 item 5), and the page's glow; no light from one side (the sums are no surface). The colour bar is Eaten's own: from nothing to the end
   drawn against now, in the exchange's unit, the reader's sums.
5. **The legend's lines.** "Eaten, as recorded: what every body took from the field, the exchange “…”, summed by cell
   over the last 2 s before the playhead, from the run's own rows: nothing worked out and nothing spread; between two
   saved rows the picture holds." Then the scale's two ends and when each is used, and, with a body chosen, its colour;
   and that near the eye the cloud is drawn thinner and close up capped, as the water is ("Near the eye the cloud is
   drawn thinner, as the water is, from 10% of its opaqueness at the eye to all of it … away; close up, a line of sight
   takes less of it, at the closest no more than 64%: the picture's own.").
6. **What a frame costs.** A search among the exchange's saved times for the stretch's first and last row; where they are
   the rows the textures hold, nothing more. Where they changed, the reader sums the rows and the two textures are written
   once. The scales cost a question to the reader for each stretch (each stretch ending at a saved time, or one for the
   whole run) and each body, and as many for every body together: S × (B + 1) questions, each summing the rows of its
   stretch, a few hundred at a time between frames; a body's own, S more, the first time it is chosen. Measured on the
   full tank (481 saved times, 28 bodies, the last 2 s: about 31 rows to a stretch), opened paused at 15 s in Node: the
   first read 13,951 questions summing 432,048 rows, 3.1 s in the reader (3.9 s in all); a body chosen the first time
   483 questions, 0.1 s; again, 2; none, 1. A quicker first read would take every body's sums in one pass along the saved
   rows, a window sliding over them (each row added once and taken away once, for every body at once), in place of a
   pass for each body: it needs each row's amounts by body, which the reader gives only through a pass of its own
   (`each`), and sums added and taken away round differently from sums made afresh. Left for a round of its own.
7. **Rows.** Node, on the many bodies' exchange: each cell the reader's own sum from the run's start and over the last
   half second; the scales (every body's the most any cell takes over the whole run; one body's the middle of 32); the
   body chosen apart on its own scale; one body's scale close up and every body's from afar; the address, the legend, and
   water again (planted: sums written a cell off). A body chosen, another, the first again and none through the
   selection's handler at rest, nothing placed again, each with its sums, its scale and the legend's words; the state
   drawn and every body's sums and scales held from the moment of each choice, the blue at once on the bodies' middle
   scale until its own is read, and the reader asked S + 2, S + 2, 2 and 1 times (planted: the choice not told to the
   field; the scales dropped at a choice, as they were: about 34 S questions). On `field-exchange-drawn` (the fixture with a sphere drawn, `tools/lib/spatial_test_packages.py`), opened as
   a link names member m1: every node m1's sum, its scale m1's, the legend and the address m1's, m0's another's (planted:
   the member left out of the reader's questions); node 28's value by the volume's own uniforms through `eatenAt`, the
   reader's 2.5, and a cell's middle on the cell grid its cell's sum (planted: the cells' half step on the node grid,
   0.5). Browser (the grids part, on the whole picture's medium): offered on the
   card, each cell the reader's own sum over the last seconds, the cloud drawn, the address carrying it (planted: the sums
   left at nothing, every body's and the chosen body's both: the medium opens with a body chosen, and its own sums,
   drawn apart, alone still draw its track, so a plant that empties every body's sums alone is not caught). A body
   chosen with the run paused through the page's own choice, two in turn, the first again and none: the cloud drawn and
   every body's scales held at once, each body's own scale read the first time only, the questions counted (planted: the
   choice not told to the field; the scales dropped at a choice).
8. **A run past the read budget (a review of main at `088e53f8e`, its finding 9).** The reader answers a read with
   what it did: read, or past its budget with the bytes and the budget, or why not. The view did not look at the
   answer. Where the whole run needed more than the budget, the scale's read summed nothing and kept a most of 1 as if
   it were the run's (a later sum of 10 was then drawn against 1, with no word of it); and where the stretch at the
   playhead was past the budget, each refusal drew the page again, which asked again, on and on with the run paused.
   Now the answer is looked at before anything is kept or asked again:
   - *A refused stretch is asked for once.* A refusal stands until the stretch changes: it is said in the legend with
     the reader's numbers ("Not drawn at this time. The reader could not read it: this stretch needs … MiB, past the
     … MiB the page holds of an exchange at a time."), and nothing redraws for it while the page rests. Rows that were
     read and drawn and are later let go (another view's read took their place) are read again, as before; rows read
     three times running with no picture to show for it are left, said.
   - *A scale is the run's only where it was read whole.* Where the whole run is past the budget, or a stretch's rows
     were let go before they were summed, the scale is kept as unread, with why, once, and not asked for again. The
     cloud is then drawn against the most met in the pictures drawn so far, every body's and the chosen body's, and
     the legend and the key say so (the key's own end reads "… so far"): the end rises as larger sums are met and
     does not fall, so that no picture is drawn past its end and the end does not move with every frame. Watched on
     the full tank with the budget forced to one byte: at rest early on the end was the picture's own most; over the
     run's 20 s it rose three times, never fell, and ended at the scale the run gives when read whole. A stretch the reader cannot sum as one (rows of
     two grid epochs) is no part of a scale, as before.
   - *What is kept stays within the budget.* On a run past the budget as a whole, the rows kept for the stretch before
     are let go before the next stretch's are read; otherwise what the reader keeps would grow to the whole run as
     the playhead goes on.
   - *Rows whose segment's times were let go* are asked for too (they were waited for and never asked).

   The budget for one stretch is the view's own (`EatenCells.budget`, the exchange's marks' 256 MiB), given to the
   reader with each read. Not built: the run's own scale for a run past the budget (its rows read a window at a time,
   each let go once summed).
   Rows, in Node on the many bodies' exchange, a lens of its own with the budget set between what one of the
   package's two segments needs and what the whole run needs (the refusals are the reader's own): a recent stretch
   drawn, the whole run asked for once and refused, nothing kept as the run's scale, the end the most met so far (risen
   with a larger picture, not fallen with a smaller), the legend's and the key's words; each segment's stretch read as
   it is come to and the one before let go; rows let go after their picture read again for a body chosen at rest; the
   whole run so far not drawn, said, asked for once over twelve draws at rest, and the page not told to draw again.
   Planted: the rows before never let go; a most of 1 kept as the run's, as it was; an unchanged stretch asked for
   again at each draw, as it was.

### 20.12 The experiments card: the visitor's choices first, the long words folded

Found on 13 December 2026: the experiments page's card held everything about the experiment in one run of words and
controls, and its choices could not be found in it. Measured at 1440 by 813 at the opening, with the card's whole
height (its scroll height): the full tank 11,987 pixels (15,738 on a phone), the patch 9,734 (12,372) and the fixture
`bodies-in-medium` 10,530 (13,842). What made it long: on the tank the values at the time shown (3,892 pixels, a row for
each motor's angle), the events (5,219), what the run models (836), the package's words on its opening (336) and the
field's lines at the time shown (162); on the patch the events (4,732) and the values (2,020); on `bodies-in-medium` the
values (6,179) and the events (1,536). Its choices stood from 645 pixels down ("Drawn as") to 11,915 ("Keep in the
middle", under the events and what the run models) on the tank, inside a box of 150 pixels that scrolled.

1. **The choices stand first, together** (`spatial_card.js`: `own`, `choices`), in the order the visitor reaches for
   them: the runs (a comparison, its arms, lining them up), "Look from" (the package's camera presets, once buttons in
   the hints' section, now a select whose first entry, while none is chosen, is "Where the camera stands"), the field
   and how it is drawn with its settings, "Colour by", "Drawn as" with "Threads", the trails, what moved with its
   stretch, whose and its member, the path, "Keep in the middle", and a population's own choices (its histogram, and
   lineage, a checkbox). Each is a select with its words, on one line where its words and its longest value fit there
   (28 letters together), else its value under its words at the card's full width, so that the value taken reads whole;
   on a phone every value stands under its words, and the card takes the phone's width (at most 380 pixels). The words
   of a few values were made short for that, the whole words kept as the option's title: "The viewer's model of E.
   coli" (its whole name in the legend's note), "As their motors turn" and "Rigid", "Water that clears" and "Eaten, as
   recorded", "The view's own" (with how the field starts once its first row is read, by section 20.10's opening
   rule: "The view's own, full", ", as a ramp" or ", as a patch") and "Level to the power 2", "Smooth: the picture's own" and "Each cell as saved",
   "Saved values at level 0", "By size and budget", "The last stretch", "The last seconds". What every choice does,
   and the word each keeps in the page's address, are as they were.
2. **How the field is drawn** stays three checkboxes, "Slice", "Level surface" and "Volume", since the ways combine
   (`drawn=slice+level`); the last way drawn is not offered to be cleared, since the field is drawn one way at least.
   The volume's way ("Water that clears" or "Eaten, as recorded") is a select shown while the volume is drawn. The
   field's finer settings (its opacity, the water's power, between cells, the level read and the scale) stand in a
   small fold, "The field's settings", under the volume's way, and Eaten's stretch in one of its own under Eaten: each
   closed at first and opened by itself where the address (or the visitor, before) set one of what it holds, so that a
   link that says `power=2` shows what it set, until the visitor opens or closes it.
3. **The long words are folded below the choices**, each fold the browser's own `details`, closed at first, its state
   kept across the card's builds (`fold`): the experiment's whole name and its question; how the package opened (the
   package's own words on it, what was applied, kept and left, and the press to the viewer's own opening); a
   comparison's own words and its lines; the values at the time shown (the table, the chart, the workbench's door and
   the steps); the field at the time shown (each arm's epoch and the field along a path); a population's words (its
   count, what the run records over it, the member chosen and finding one by its number); the events; the run's check
   ended sound; what the runs model and what made the package. Nothing is removed. Opened, a fold's values are written
   at once.
4. **What stays in view, never folded.** A pick a check refused, a run that stopped or failed with its stretches, a
   check under way or one that refused (section 18.2), a fetch waited for (18.10), the opening's words, and the hints'
   section itself where its document could not be read or was dropped or the address names an opening this viewer does
   not read: above the choices, and there only when something is wrong or under way. Under its control: what of a
   package's opening fell back for a choice, a field's way that fell back for an arm, a choice's own refusal, a slice's
   place, a level surface's value and why none is drawn, the line that a body model is an illustration (section 9),
   the trails' and the exchange's words. Under the choices: the camera's line (section 19.11: a part let go for a
   preset is said there), "Shown just before the event", measuring from a part chosen, the traces where nothing is drawn
   (they are the view), and the experiment's standing, where a demonstration says its numbers are invented. The line
   that an experiment is unlisted stays first on the card (`spatial.js`, `unlistedWords`). The line in view of what a
   field's picture is of while its rows are checked or read is the legend's (section 19.12), not the card's folded lines.
5. **The card's head** holds the experiment's name to two lines at most (the whole name in the first fold, and as the
   title's own title for a pointer's rest: `viewer.js`, `card`), with the subjects' line under it.
6. **The column's foot.** The legend's blocks held at a wide column's foot (section 21) covered the card's lower
   choices: at 813 pixels the colour bar, the model's key (then "Illustration: not a run", now "an illustration of the
   form, not recorded by the run": section 9) and an example's note took the window from 572 pixels down. The note now leaves the foot where it says only what stands in view elsewhere: that the numbers are
   invented (the page's stamp and the picture's own words), that the model is an illustration and whose (the key held in
   view, and the picture), and that the run's own shapes are a press away (the card's "Drawn as"); it lies in its place
   at the legend's end. A note that says a mark standing nowhere else in view stays held (`held`, `spatial_legend.js`;
   `is-held`, `legend.js`; `liftCards`, `viewer.js`): a guess where the convention bound the run, the schematic mounts
   and where the model put the feet (section 9), a level or beads shown, and a path (section 10). The colour bar's block
   stays held (section 19.12: what the picture is now, under the scale's title), and so does the model's key, that its
   form is an illustration, not recorded by the run (section 9: the model's key read whole without scrolling, in both
   themes and on a phone). With section 21's bound, one rule: the colour bar's block always held; the keys held in view;
   a note only where it is held; together at most six tenths of the column, given in that order (`liftCards`). Its rows
   (section 21's) hold a note marked as an example's and held for the row.
7. **Measured after** (every fold closed, 1440 by 813, the column at its head): the card's whole height on the full tank
   931 pixels (11,987 before), its choices from 215 pixels ("Look from") to 625 (the foot of "Keep in the middle"), every
   one in the window above the blocks held at the column's foot (from 669); the patch 931 (9,734), its choices to 625;
   `bodies-in-medium` 1,213 (10,530), its choices to 885, a refusal of the model and the trails' words among them, so
   that "What moved" and those after it are a scroll of the column away. On a phone (390 by 844, the card opened) the
   full tank and the patch 1,330 pixels (15,738 and 12,372 before), `bodies-in-medium` 1,619 (13,842). Every value taken
   reads whole in its select on each, wide and on the phone. The values' fold opened, the full tank's card is 5,006
   pixels, the patch's 3,160 and `bodies-in-medium`'s 7,439.
8. **Rows.** Browser (the pages part, `tools/lib/spatial_card_rows.mjs`, on the full tank packed by the check and on
   `bodies-in-medium`): every choice in the window of 813 pixels on the full tank without scrolling the column, above
   the blocks held at its foot, among the choices and above the long words, each fold closed (planted: the choices
   pushed down 400 pixels); a choice put back below the long words is caught (planted: "Path" after the last fold); each
   fold closed at first, opened by a press on its heading with its words shown, kept open when the card is built again,
   closed by a second press (planted: a card that forgets its folds); the address carries every choice made on the card
   and a link opens the card on them (planted: an address that lost its colour); every value taken reads whole in its
   select on a wide window and on a phone's (planted: a select of 60 pixels). Rows brought level: the hints' presets are
   read and chosen from "Look from" and the camera's line from the card; the models part's "Drawn as" offers the model
   by its short name; the pages part's head of the values is the heading of their fold, the engine's run's standing is
   read by its own class (it stands under the choices now), and the server's list of packages holds the full tank; a
   check's press on a control in
   a fold opens the fold first, as a visitor does; the phone's rows of the field's, the grid's, the population's, the
   sheet's, the hints' and the comparison's sections open the fold that holds what they look for; the models part's
   plant that makes the note at the legend's foot tall enough to cover the model's key holds that note at the foot first
   (a note of an example's words alone is no longer held there).


### 20.13 Every choice in view on a comparison opened by an unlisted link

Found on 14 December 2026, on a two-run comparison with one field, whole cells, trails and an exchange opened by an
unlisted link at 1440 by 813: the column shows 692 pixels (105 to 797), the colour bar and the held keys take its foot
from about 597, and the card's head (the title, the subjects' line, the unlisted notice of 122 pixels) and, while the
reader checks the runs, two lines of a check under way (92 pixels each) stood above the choices: they began at 543,
almost none in view, and jumped up about 200 pixels when the check ended; after it six of fifteen stood under the foot.
Measured on the lane's own fixture of the same kind, `medium-compared` (`tools/lib/spatial_card_packages.mjs`: the whole
picture's medium in two runs, the second the first copied, under a comparison it opens on), opened as an unlisted
experiment's: before, while checked, its 16 controls stood from 523 to 1,359 pixels, 13 under the foot (683, the colour
bar taller by its line that the run is being checked); after the check from 322 to 1,159, 6 under the foot (721).

1. **Under the choices, never above them:** each run's check under way, or one that refused, under the experiment's
   standing (section 18.2 holds: the card's controls stay in sight, and the check's line stands under the standing); and
   what the choices say (a refusal, the line that a model is an illustration, what the trails and the exchange hold, a
   fallback, why no level surface is drawn), just under the choices (`choices`, `.sp-choice-words`). Nothing of these
   is folded, and none moves a choice when it comes or goes. Above the choices stay only a run that stopped or failed, a
   fetch waited for, a pick refused and the opening's words, there when something is wrong.
2. **The unlisted notice in one line:** "Unlisted, opened by its link", first on the card, its whole words ("An unlisted
   experiment, opened by its link: it is not part of the public site, and nothing on the site leads to it", with the
   package's visibility and licence) a press away under it (`spatial.js`, `unlistedWords`; HOSTING_AND_API.md, section
   11, says so).
3. **The model's key is held at the column's foot only above a note held there:** where the note says a mark standing
   nowhere else in view (a guess, the schematic mounts, a level or beads, a path: `noteHeld`, `spatial_legend.js`), the
   key stays held and the note reads under it, as section 9 has it. Elsewhere the picture's own words say it in view for
   as long as a model is drawn ("The bodies' form is the viewer's model of …, an illustration; …": section 9, "On the
   picture"), so its key lies in its place in the legend and scrolls with it, as an example's note that says only what
   stands in view elsewhere does (section 20.12, point 6). Section 9 then holds: the model is said to be an illustration
   in view, on the picture always and in the legend's held key where a held note reads under it; the key read whole in
   its place otherwise. The key that a shape drawn for context is an illustration (no words of the picture say it) stays
   held, with the colour bar.
4. **The choices closer:** a value under its words, or beside them where both fit (30 letters together); rows 3 pixels
   apart; the card's empty line of numbers not drawn; "Look from" beside another run grouped by run, each place shown by
   its own label (the run's name in the group and the option's words); "Trails (Body 1)"; what moved's stretch, whose and
   member in a small fold under it, "Its stretch and whose", opened by itself where the address set one, as the field's
   settings are.
5. **Measured after,** on `medium-compared` opened as unlisted at 1440 by 813: every choice from 233 to 668 pixels while
   the runs are checked (the foot at 683) and in the same places after (the foot at 721); nothing moves when the check
   ends.
6. **Rows** (the pages part): every choice in view while checked, the unlisted line in view (planted: the lines of a
   check under way put back above the choices); once the checks ended, every choice where it stood (planted: the choices
   moved down 120 pixels); the full tank's row of what an example's note said now holds the model's key in its place too.


### 20.14 Nothing held at the column's foot covers a choice

Found on 14 December 2026, on a real two-run comparison opened by an unlisted link at 1440 by 813, its bodies drawn by
the viewer's model with turning threads and a shape drawn for context: its choices ended at 645 pixels, and held at the
column's foot stood the colour bar (597 to 673), the model's key (674 to 745) and the key that a shape drawn for context
is an illustration (746 to 797), so that "Path" was half covered and "Keep in the middle" under the foot. Why the model's
key was held: section 20.13 held it "only above a note held", and that was decided from the legend's words alone
(`noteHeld`: a guess, schematic mounts, a display or a path), whether or not a note was in fact pinned under it; a run
with no example's mark pins no note. Measured on the lane's own `medium-compared-models` (`tools/lib/spatial_card_packages.mjs`:
`medium-compared` with each body drawn by the viewer's model of E. coli with its threads, its level met drawn as a level
of the cytoplasm, and the medium's walls drawn for context, an illustration), opened as unlisted: before, once checked,
the same three blocks from 597 and "Path" and "Keep in the middle" covered; while checked, the legend drawn again
(its status line) without the column's foot placed again, so that its blocks lay over each other and the example's note
(1,404 pixels) over the whole card.

1. **One rule for the foot, in this precedence** (`viewer.js`, `liftCards`): the colour bar's block (section 19.12:
   what the picture is now, in view); the keys whose words stand nowhere else in view (that a shape drawn for context is
   an illustration); the keys whose words the picture's own label says in view (the viewer's model: `held: "said"`,
   `.is-said`); a note held. Each is held only while together they take at most six tenths of the column and, where the
   card marks its choices (`[data-choices]`), leave every choice in view above them with the column at its head (a gap of
   8 pixels); the first that would not ends what is held, and it and those after it stay in their places in the legend
   and scroll with it, so that nothing is held in the place of one before it and a note reads under every key above it.
   The kept ones are stacked from the foot in the legend's order. The foot is placed again at every draw of the legend
   (`renderLegend`), not only at a fit of the cards.
2. **What gives way, and what section 9 then holds.** The bar gives way last, and only where the choices leave it no
   room: at 1440 by 813 it is held on every package the rows hold, so section 19.12's line stands in view there; in a
   window of 600 pixels the full tank's choices end at 517 and the bar, 77 pixels, would cover the last of them, so it
   scrolls with the legend there. The model's key gives way before the key of a shape drawn for context, since the picture's own words say it in view
   for as long as a model is drawn. The key of a shape drawn for context gives way too where it would cover a choice:
   the picture still marks those shapes as an illustration by their finish (matte, with fine rings) in view, and its
   words are read in their place in the legend. A label of the picture's own for them would keep the words in view as
   well; it would stand over the picture of every package with a shape drawn for context, the engine's rotor among them,
   and is left for a decision of its own. Section 9 then holds: the model is an illustration, said in view on the
   picture always, and its key read whole at the foot where it leaves every choice in view, else in its place; a note
   that reads under the key is held only with the key above it.
3. **Measured after,** on `medium-compared-models` opened as unlisted at 1440 by 813: every choice from 233 to 666
   pixels while checked and after; held at the foot the colour bar alone, from 683 while checked and from 721 after,
   the keys and the note in their places in the legend.
4. **Rows** (the pages part): the 813 rows of section 20.13 on `medium-compared-models` too, while checked and after,
   with their plants; every row of the card's 813 rows now holds each choice against each block held at the foot by
   their boxes, and the held blocks against each other (none laid over another); planted: a key forced held at the foot
   over the last choice, caught.

## 21. A box about the whole medium, and the cards at the left

Found on 13 December 2026 on a package whose medium has a see-through box as its own recorded shape, about its whole
field and every swimmer, and on the cards at the left of every view.

1. **A press meets the bodies inside the box.** A press on a see-through shape takes what lies inside it, the shape
   only where nothing there can be chosen (SHAPES.md, "As built"; `takesShell`). But while the picture is coloured by a quantity a
   shape does not record (a package's opening colours its bodies by the level each met), that shape is drawn as faint
   glass, in one form with the others and its two sides not apart, and as such it took every press it met: the box,
   met first, swallowed every press and hover on the swimmers inside it (all 23 bodies' middles on the screen gave the
   box). A see-through shape drawn as faint glass now lets a press through as its near side would (`spatial_scene.js`,
   `fadedExit`, its parts' far sides found from inside): the 23 give their bodies or their parts, and the box is chosen
   where nothing else lies under the pointer (6 of 20 places across the picture). Seen from inside the box, a press
   meets what lies in front of the eye first, as before.
2. **The box under the pointer is outlined by its rim.** An outline is a hull of the shape drawn by its far side a
   few pixels wider behind it (section 15); an opaque shape hides all of it but the rim. A see-through shape writes no
   depth, so its hull showed through the whole of it: hovered, a box about the medium laid the ink over everything it
   holds, the whole of it blue. A see-through shape's hull is now drawn after everything else, after a
   mask of the shape's own near side that writes the depth alone (`spatial_outline.js`, GLASS_VERTEX, GLASS_ORDER):
   inside the shape's outline the hull lies behind the mask, so only the rim shows, as an opaque shape's does. Seen
   from inside the shape (the eye within its box), neither is drawn: a shape has no outline to show from within. The
   mask and the hull stop no cloud's march, and the mask's depth, written last, hides nothing drawn.
3. **The cards at the left are one column.** In a wide window the view's card and the legend stand in one column
   that scrolls as one (`viewer.js`, fitCard; `styles.js`, `.cards-left`): each card is drawn whole at its own height,
   the legend under the card and at the column's foot where there is room, and where the two are taller than the
   window the column scrolls, never a box inside it. Before, the card was held to a least height of its own above a
   long legend and stood as a small box with scroll bars both ways, its title, question and runs' choice cut. The
   column lets the pointer through between its cards, to the picture. On a phone each card keeps its own place, as
   before (the column is no box there). Every view's cards are the same two, so the Machines view, Scope, Proteins,
   the Engine and Laws take the column with the experiments page. Measured at 1440 by 813, the card's height in the box
   it scrolled in, before, against its content's: the experiments page 150 of 12,007 pixels (the full tank), the
   Machines view 150 of 536 (the planarian) and 179 of 295 (E. coli), Proteins 423 of 668 (the planarian); after, every
   card and legend whole, none scrolling inside itself, nothing past an edge sideways. A window of 761 pixels or more is
   wide; at 760 and under the page takes the phone's layout. **The colour bar stays in view** (section 19.12 holds as it
   is): the legend's colour bar block (its title, the line of what the picture is now, the bar, its ends and words;
   `legend.js`, `.legend-scale-block`) sticks to the column's foot while the legend lies below the window, and an
   example's note sticks under it as before (since section 20.12, point 6, the spatial replay's note does so only where
   it says a mark standing nowhere else in view); the rest of the legend scrolls with the card. For that the legend's box
   reaches up behind the card (`--cards-lift`, the card's height and the gap, set by the viewer as the card's height
   changes), its look drawn from its own first line down; scrolled to the column's end, the block stands in its place
   under the card and covers none of it. What is pinned at the foot is together at most six tenths of the column's
   height (`PINNED_MOST`), given to the colour bar first, then to the keys held in view, then to the example's note; a
   block that would pass it stays in its place in the legend and scrolls with it. A note held ends at the column's foot itself (its
   own 6 pixels past its box's foot, from the legend that scrolled inside itself, cut the box's foot in the column; the
   origin view's rows found it, 14 December 2026); the Scope view's rows read the legend as drawn, its look beginning
   under the card, where its box reaches up behind it. Measured at 1440 by 813 (a column of
   605 pixels), the five demonstration packages pin all three, 268 pixels; at 1440 by 600 (392), the bar and the key,
   147, the note scrolling with the legend; `medium-boxed`'s note of 1,304 pixels scrolls at both. (Until 13
   December 2026 nothing bounded it: on `medium-boxed`, opened as its package suggests at 1440 by 813, the note of an
   example's words, all its field's words in one, was 1,304 pixels tall in a column of 605, and pinned at the foot it
   covered the card at every scroll.) On a phone the legend folds to its toggle with the line on it, as before.
4. **The replay's bar clears the column.** The view's card (268 pixels) may now stand at the column's foot beside the
   bar, which began at 268 pixels; in a wide window the bar now begins at 300, past the column and its scroll bar, in
   every layout: as opened, with the charts open, with a part's panel open, and with both, down to 761 pixels.
5. **Rows.** Node: faint glass under a colour lets a press through as glass does (the kernel, the inner, the outer;
   planted: faint glass taking every press); a see-through shape's outline its mask before its hull, after everything
   else, stopping no cloud (planted: no mask). Browser: the bodies part on `medium-boxed` (the medium with its box,
   opened as a visitor opens it, its field drawn as a volume): every body's middle on the screen gives its body, the box
   only where nothing else lies (planted: the box taking every press it meets); the box hovered changes a rim's few
   pixels (planted: no mask). The pages part: the card and the legend one column, nothing scrolling inside it, the colour bar
   in view at the column's head and in its place at its end (planted: the card held to a height of its own), a note of
   0.55 of the column in its place with the colour bar pinned in view, and one taller than the column likewise with the
   card's head met at the column's head (the legend's last note marked as an example's for the row, since that
   package's holds none there; planted: the long note pinned at the foot as before, and the note pinned before the bar,
   the bar let go); the grids
   part's rows of the line under the field's scale, in view, unchanged; the bar's play button wholly seen and pressable in the four layouts, wide and
   at 761 pixels, with the column at its head and at its foot (planted: the bar at 268 pixels).
