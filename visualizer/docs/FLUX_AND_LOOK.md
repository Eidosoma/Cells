# Flux in the Cell view, and a better look at rest: ideas, before anything is built

15 November 2026. Written for the user to choose from. Nothing in this note is built into
the viewer. The page with the live sketches is `docs/ideas/flux-and-look.html`.

The user's words: "add one more research agent, how can we vizualize flux in the 3D cell
view? give me ideas, I want this to look cool, we will only use browsers on computers or
phones with good GPUs - we'd not want to show the flux iself by default, and maybe you
could slow it down, give me options - but also not in flux mode then maybe there could be
some nicer effects and textures in the cell scenes".

## The short answer

- **How flux is drawn.** Six styles were tried in one sketch: beads, trails, ribbons,
  pulses, a swarm, travelling light. **I would take beads**, since a bead can be counted
  and so can be given a meaning ("1 bead = 2 million ions"). Trails with bloom are the
  same beads at the bold strength. The swarm is the truest picture and belongs to a
  close-up of one channel.
- **Time.** Real fluxes are millions of ions a second through one kind of channel. Two
  honest knobs exist: what one bead stands for, and how much time is slowed. **I would
  open at true speed with a token, with a slow-down slider beside it**, and let the rate
  set how many beads pass, never how fast they go.
- **Off by default.** At rest nothing moves. **Selecting a part shows that part's flux;
  a Flux switch on the card shows all of it.**
- **Where the numbers come from.** First, **the looping run the engine makes of each
  species' cell**, which the user has asked the engine for (the lead's word to the
  coordinator on 15 November; logged as feature request FR-11; not yet in main's record
  when this was written). The Cell view of a species then shows a named run of that cell.
  For a species or a part with no loop yet, two forms of illustration remain, both marked
  and never on by default: typical values from a cited source, or direction only.
- **The contract** (`schema/QUANTITY_LAYERS.md`) needs its rule 7 replaced and three
  short additions. The exact words are in section 6.
- **The resting look.** Ten effects were tried in one sketch. **Five first: studio
  reflections, filmic light, soft translucency, contact shade, a drifting crowd.** They
  keep the approved look, add depth and life, and cost little. Bloom is kept for flux, so
  that switching flux on makes the cell light up. Glass that bends light is the one I
  would leave out.
- **Devices.** Everything proposed runs on WebGL 2, which the viewer uses today. WebGPU
  now runs in the current Chrome, Edge, Safari and (on Windows and Apple-silicon Macs)
  Firefox, and would add computing on the graphics card for very large swarms. Nothing
  in the first picks needs it. Whether a published page may use it could not be checked
  from here: the page tests it on the reader's device and says what it finds.

## 1. What could flow, and what the engine has of it

Read in the main checkout on 15 November 2026 (at `bd8f1e9f`), with the note to the lead
(`docs/ENGINE_NEEDS_FOR_QUANTITY_LAYERS.md`) and the inventory in
`docs/INVISIBLE_QUANTITIES.md`. Every flow below is a running total the engine keeps: the
amount moved since the start. The rate between two saved times is their difference
divided by the time between, which the viewer's contract allows as the derivation `rate`.

| What flows | The engine's record | Lives on | Where it is declared |
| --- | --- | --- | --- |
| Ions through each kind of channel | `channel_transferred`, by species | channel population | `src/cells/models/surface_pump_v3.py` (`STATE_AXES`) |
| Ions through the membrane as a whole | `membrane_transferred`, by species | membrane | `src/cells/models/surface_tissue.py` |
| What the pumps carry | `pump_cycles`, `calcium_pump_cycles`: cycles, with what one cycle moves in the layout | membrane | `src/cells/models/surface_pump_v3.py` |
| Exchange with neighbours | `junction_transferred`, by species | junction | `src/cells/models/surface_tissue.py` |
| Exchange between outside spaces | `face_transferred`, by species | face | `src/cells/models/surface_tissue.py` |
| Water | `water_transferred_pL` ("Cell to outside positive"), with `volume_increment_pL` | membrane; cell | `src/cells/models/operators/osmotic_water.py` |
| Secreted signals leaving and arriving | `exchange_moved_fmol` ("Export positive") | exchange route | `src/cells/models/operators/species_exchange.py` |
| Signals made and cleared | `turnover_produced_fmol`, `turnover_cleared_fmol`, `turnover_outside_cleared_fmol` | cell; outside node | `src/cells/models/operators/species_turnover.py` |
| Chemistry inside the cell | `reaction_produced_fmol`, `reaction_consumed_fmol` | cell | `src/cells/models/operators/species_reactions.py` |
| Fuel being spent | `metabolic_work_pJ`; pump cycles times what a cycle costs | membrane | `src/cells/models/surface_pump_v3.py`; fuel as shared species is in the rework, not on main |
| Energy lost as heat | `membrane_`, `channel_`, `junction_`, `face_`, `pump_dissipated_energy_pJ` | each element | as above |

Three things follow.

- **The engine has no speed of an ion and no single channel.** A channel on the map is a
  population with one flux. So a token can only stand for a number of ions per second
  through a kind of channel. Where each token is drawn, and how fast it travels, is the
  picture's choice and must be said to be.
- **Which way is positive is not declared for most of these.** Two of the operators above
  state it in a comment; the tissue family does not. The note to the lead asks for it
  (its request 2), and the contract already says that a signed record is drawn with a
  direction only where its sign is declared.
- **No saved run the viewer has carries these totals for a whole cell.** The judged runs
  kept slim records. That is why the first honest source is the engine's looping run
  (section 5).

## 2. Six ways to draw a flux

All six are in the first sketch of the page, on one piece of membrane with a sodium
channel, a potassium channel, a chloride channel in balance and a pump.

| Style | What it is | Reads well | Fails | With many fluxes at once | Cost |
| --- | --- | --- | --- | --- | --- |
| **Beads** | A token passes through the channel form. One bead stands for a stated number of ions | Countable, so the legend can give it a meaning. Direction is plain. Works in a still picture | A stream per channel turns into hail | One stream for each kind of channel, not each channel | Light: a few hundred instanced spheres |
| **Trails** | The same beads, each with a tail | Direction at a glance; the most striking with bloom | A tail's length reads as speed. Every tail must be one length | As beads, and brighter where streams cross, which could be read as more flux | Light to moderate: about six times the instances, plus bloom |
| **Ribbons** | A tube as wide as the rate, with stripes that move its way | Width is the rate, as in a flow chart; calm, exact at a distance | Looks like a pipe of fluid. The stripes' speed means nothing and may be read as if it did | Good: widths compare well | Light: one tube per stream |
| **Pulses** | Rings pass through a channel, more often for more flux | No clutter: each channel blinks at its own rate | Two blink rates are hard to compare; blinking tires | The best of the six | Light |
| **Swarm** | Ions jostle at random on both sides; most never cross; a few drift through | The truest: random motion with a small net drift. Looks alive | The net rate is hard to read off; needs a counter beside it | Thousands of dots everywhere would swamp the cell | Moderate: thousands of points moved on the graphics card |
| **Light** | The channel carries a travelling band of light, brighter for more | No tokens at all; beautiful on glass | Brightness is a weak measure. It takes the `glow` channel, which the energy layer needs | Good, but the two cannot show together | Light, plus bloom |

Why the swarm is the truest, and why it is still not my first pick. The open paper on
principles for molecular animation (Jantzen, McGill and Jenkinson 2024) puts it in three
of its twelve principles: molecules move through random collisions; they are in constant
motion and do not start and stop; and not every molecule crosses a barrier. A stream of
beads marching through a pore breaks all three: it shows purpose where there is chance.
The token keeps beads honest: a bead is said to be a count of a net rate, not an ion. The
swarm needs no such excuse, but it cannot be counted, so it suits a close-up of one
channel with the rate written beside it.

**Recommendation.** Beads as the `quiet` strength of the mark; trails with bloom as the
`bold` strength (the contract's rule 9 already makes strength a setting); the swarm for
the close-up of one selected channel; pulses when the whole cell is in view and for a
visitor who asks for reduced motion (then as a still row of chevrons).

Two rules for every style:

- **One stream for each kind of channel, spread over the forms drawn.** The engine gives
  one flux per population. Dividing it over the channel forms in the picture is
  illustration, and the legend says so.
- **A stream in balance shows nothing.** No net flux, no token. The swarm alone can show
  that ions are still there.

## 3. Time: "maybe you could slow it down"

A plausible small cell moves about ten to twenty million sodium ions a second through its
channels (the sketches use 18 million, invented). Nothing can show that one ion at a time
at true speed. The arithmetic has two knobs:

> beads a second on the screen = ions a second ÷ (ions in one bead × slow-down)

| Option | What the visitor sees | What the legend must say | Risk |
| --- | --- | --- | --- |
| **A token, true speed** | Each bead stands for many ions | "1 bead = 2 million ions" | None, if the number is always on the picture |
| **Slow motion the visitor sets** | A slider. Time stretches and a bead stands for fewer ions. Near a million times slower, one bead is one ion | "1 second here is 1 microsecond in the cell", beside the token | At strong slow-down the cell's own state hardly changes in the time shown. That is true, and worth saying on the picture |
| **A loop** | A short stretch of a run played again and again, with a bar that shows where in the loop one is | The loop's length in the cell's time, and how long it takes to play | The seam: the end must meet the start (section 5) |
| **On demand** | Nothing moves until asked; then a part shows its flux for a few seconds | The same token, on the pulse | A pulse may be taken for an event in the cell. It is the viewer showing a steady rate for a moment |
| **The rate sets how many** | More beads for more flux, all at one speed | "Speed stands for nothing" | When rates differ a thousandfold, one token cannot serve both: the token then needs steps, or a stream gets its own |
| **The rate sets how fast** | Evenly spaced beads that run faster for more flux | "Faster means more ions a second" | Speeds are hard to compare, and a fast bead looks like a fast ion. The engine has no speed of an ion |

**Recommendation.** Open at true speed with a token; a slow-down slider beside it, with
the token changing as it moves; the rate sets how many beads pass. The token is chosen so
that the busiest stream shows about ten beads a second, and is rounded to 1, 2 or 5 times
a power of ten so that it can be read. The loop becomes the clock as soon as the engine's
looping runs exist: then "1 second here is …" is the loop's own slow-down.

## 4. Off by default: how flux is switched on

| Way in | Before | After | Good and bad |
| --- | --- | --- | --- |
| **On selection** | The resting cell; nothing moves | Selecting a part (by its label or by clicking it, as today) shows that part's flux, and the panel gives the numbers | Calm; found by doing what a visitor already does; one part at a time |
| **Flux mode** | A switch on the card, off when the page opens | Every part the run has a rate for shows its flux, under one legend | The full picture and the busiest. The token must be chosen for the whole cell |
| **A burst on click** | The resting cell | A few seconds of flux at the clicked part, then rest | Playful and quiet; may be read as something the cell did |
| **On hover** | The resting cell | Flux under the pointer | No hover on a phone; movement under a passing pointer distracts. I would not |

**Recommendation.** Both of the first two: selection shows one part's flux; the switch
shows all. Decorative motion (section 7) stops while any flux shows, so that only data
moves. For a visitor who asks for reduced motion, flux opens as a still picture (pulses
drawn as chevrons, with the numbers), and plays only when asked.

## 5. Where the numbers come from

The contract says that something moves only where a rate stands behind it (rule 3), that
examples with invented numbers are marked and kept apart (rule 6), and that a layer fed
by a run is drawn where the run is shown, not on a species' cell in the Cell view, "which
is not a run" (rule 7). The user now asks for flux in the Cell view itself. Three honest
ways, in the order I would take them.

### First: the cell's own looping run

The lead told the coordinator on 15 November that the user has asked the engine for
looping replay packages of each species' cell (feature request FR-11): the full thing
after the engine's rework, with an interim loop of the planarian's cell first. The lead
has also accepted, for the run output's design, that a run to be shown keeps the standard
history (the amounts transferred and the energy dissipated per channel, pump, junction
and face) and declares each record's direction, kind and owner. This is the lead's word
to the coordinator; it was not yet in main's record when this note was written.

With such a run, the Cell view of a species is the picture of a named run of that cell.
What the picture says, always:

> Planarian cell · the engine's looping run *(its name)* · a loop of 2.0 s of the cell's
> time · slowed 3 times · 1 bead = 2 million ions

**What a loop must carry for each style.**

| Style | Records | How often |
| --- | --- | --- |
| Beads, trails, pulses | For each kind of channel and for the membrane, the amount of each ion moved in each interval; pump cycles in each interval, with what one cycle moves; which way is positive | Enough intervals to follow how the rates change: a few dozen in a loop |
| Ribbons, light | The same. They draw the rate itself, so a jump between two intervals shows as a step | As above; more where the rates change fast |
| Swarm | The same, with the amount of each ion on each side of the membrane, so each side's crowd is as dense as the run says | As above |
| Any | The loop's length in the cell's time; that its end equals its start, and how closely; the run's name, model and revision, and which cell it is | Once |

**How the end meets the start.** A running total never loops: at the seam it would fall
back from its last value to its first. Two things keep the picture whole:

1. The viewer never takes a difference across the seam. Every rate is the amount moved
   between two records that both lie inside the loop. So the package gives either the
   amount moved in each interval (which repeats cleanly), or its running totals with the
   closing record, one more record than intervals.
2. The state at the end equals the state at the start, within a tolerance the package
   states. Otherwise levels (a voltage, a concentration) jump at the seam as well. Making
   a run that closes is the engine's work; the viewer only refuses to loop one that says
   it does not.

### Second: typical values, as illustration

For a species or a part with no loop yet: numbers from a cited source, not from a run.
This is the user's earlier allowance: the viewer may draw illustrative machinery driven by
aggregate values, and must mark it as illustration. On the picture:

> Illustration: not a run · typical values for an animal cell *(source)* · 1 bead = 2
> million ions

It needs a source for each number, under terms that allow the number to be kept in the
repository, and a new rule in the contract. It is never on when the page opens, and it is
not offered for a part the species' file says the species lacks.

### Third: direction only

Which way each ion goes, and more or less of it in three steps, with no number: sodium
in, potassium out, the pump three for two. On the picture:

> Illustration: direction only · the number of beads stands for no rate

The weakest of the three and the easiest to mistake for data. I would use it only where
the second has no source.

**For a species the page calls proposed** (Syn3A, M. pneumoniae: "nothing of it is in the
engine"), only illustration is possible until the engine has a run of it, and the label
must keep saying so.

## 6. The change the contract would need

In `schema/QUANTITY_LAYERS.md`. The coordinator owns that file; these are the words I
propose.

**Rule 7, replaced:**

> **Drawn where the run is shown; in the Cell view only from that cell's own run.** A
> layer fed by a run is drawn in that run's replay: on the sheet, or on a close-up of one
> chosen cell's membrane, named with the run, the cell and the time. In the Cell view of
> a species it is drawn only from that species' own looping run, a run the engine made of
> that one cell and packaged to loop. The picture then names the run, says that it loops,
> and gives the loop's length in the cell's time and how much it is slowed. A species
> with no such run shows no run-fed layer in its Cell view.

**Rule 3, one sentence more:**

> A layer on the `motion` channel states its time on the picture: true speed, how much it
> is slowed, or the loop it plays; and what one token stands for.

**A new rule, only if the user allows illustration in the Cell view:**

> **Illustration in the Cell view is a class of its own, off when the page opens.** Where
> a species has no looping run, flux may be shown in its Cell view only as illustration,
> in one of two declared forms: `typical values`, from a cited source and not from a run;
> or `direction only`, where the count of tokens stands for no number. It carries
> "Illustration: not a run" on the picture and in the legend for as long as it is shown,
> never shares a picture with a run-fed layer, and is not offered for a part the species'
> file says it lacks.

**A new rule for decoration (section 7):**

> **Decoration never moves with a direction.** Motion that is not a layer (a drifting
> crowd, a shimmering membrane) has no net direction, stops while any layer on the
> `motion` channel shows, and stops for a visitor who asks for reduced motion.

One more thing the contract may want to say, from section 2: a stream is drawn once for
each kind of channel, and spreading it over the forms in the picture is illustration.

## 7. A better look when nothing flows

### The viewer as it is

Read in `src/core/stage.js`, `src/core/environment.js`, `src/core/materials.js`,
`src/lenses/cell.js` and `src/lenses/cell_parts.js`:

- One WebGL renderer with built-in edge smoothing, the screen's pixel ratio capped at 2,
  no tone mapping, and no finishing pass of any kind.
- Light from a sky and one sun; shadows are switched off in the Cell view.
- Glass is a standard material made transparent (the membrane at its own opacity, with a
  rim of light and more opacity toward the edges, added by a small shader hook).
- One set of surroundings to reflect: a pale dome with two bright panels, prepared once.
- The cytosol's crowd is thousands of still points; channels and pumps are instanced.

So the look is clean and cheap, and nearly everything below is new to it.

### Ten options

| Effect | What it adds | Cost on the graphics card | How it could mislead | On a weaker device | What the build needs |
| --- | --- | --- | --- | --- | --- |
| **Studio reflections** | Glass and wet surfaces catch large soft lights, with a little warm and cool, instead of a pale dome | None per frame: prepared once | A bright reflection can look like a mark: keep the lights soft and large | Unchanged | Nothing new |
| **Filmic light** | Highlights roll off instead of clipping; colours gain depth | Close to none | It shifts colours. Data marks and status colours stay out of it | Unchanged | One renderer setting; the natural colours checked again after it |
| **Soft translucency** | Organelles glow faintly at thin edges, as soft matter does | A few lines in the surface shader | Little | Unchanged | An addition to the existing shader hook |
| **Contact shade** | Soft darkening where parts meet and beneath them: the inside gains depth | One or two extra passes over the screen, at half size. Glass cannot take part: only solid parts | Darkness could be read as density: keep it gentle | Half size, or off | An add-on pass of three.js, or a small library, bundled; a depth texture |
| **Surface texture** | Folds of a mitochondrion, grain on the ER's sheets, pores on the nucleus | Noise in the shader, or small generated textures | Detail no data stands behind. It stays scenery, as the page already says | Unchanged | Nothing new |
| **Glass with depth** | The membrane bends what lies behind it and tints with its thickness | The scene is drawn a second time for the glass. Glass does not see other glass | Bending moves things from where they are, which hurts a labelled picture. At the scale of molecules light does not do this at all | Fall back to today's glass | The physical material of three.js; care with shells inside shells |
| **Depth haze** | Far parts fade toward the page's colour | None | Faded could be read as planned or absent: status stays in the dot beside the name | Unchanged | Nothing new |
| **Crowd drift** | The cytosol's crowd jostles slowly at random: the cell looks alive | None to speak of: points move in the shader | Motion could be read as flux. It has no net direction and stops while flux shows | Unchanged | The points' shader |
| **Membrane shimmer** | The membrane reads as a fluid sheet, not a hard shell | A few lines in the shader | A travelling ripple would look like a voltage wave. No waves: a slow flicker in place | Unchanged | The existing hook |
| **Bloom** | Bright edges and marks glow | Several blur passes at reduced size | Glow is a channel for data (the energy layer; the flux styles). At rest I would leave it off | Off | An add-on pass, bundled; a float or half-float target |

**Recommendation: five first.** Studio reflections, filmic light, soft translucency,
contact shade and a drifting crowd. Then surface texture, which costs little but adds
detail that is not data. Depth haze and shimmer are matters of taste. Bloom is kept for
flux mode. Glass that bends light I would leave out: the paper cited above lists
refraction, caustics and light rays among the effects that do not exist at the molecular
scale, and at the scale of a cell the bending still moves labelled things away from where
they are. A cheaper and safer way to give glass depth is to tint it by how much glass the
eye looks through, with no bending; the sketch does not show that variant.

**Two limits of the sketch.** Contact shade is faked there with soft shadows and a shader
term; the real pass costs more. Glass with depth uses the physical material directly; in
the real cell, with shells inside shells and a transparent crowd, it would need more
care than the sketch shows.

## 8. Devices, and what a published page can load

The user: computers and phones with good graphics cards.

- **WebGL 2 is the floor.** Everything above runs on it. Particles moved on the graphics
  card need float textures, which WebGL 2 on a good card has (the page reports it).
- **Where WebGPU runs** (web.dev, 25 November 2025): Chrome and Edge on Windows, macOS
  and ChromeOS since version 113; Chrome on Android 12 and later, with Qualcomm or ARM
  graphics, since 121; Safari on macOS, iOS, iPadOS and visionOS 26; Firefox on Windows
  since 141 and on Apple-silicon Macs since 145. Linux in Chrome, and Linux, Android and
  Intel Macs in Firefox, were in progress. I could not confirm what has shipped since.
- **What three.js offers.** Its documentation says the WebGPU renderer "tries to use a
  WebGPU backend if the browser supports WebGPU. If not, WebGPURenderer falls backs to a
  WebGL 2 backend." At the viewer's version of then, 0.170.0, the source has that fallback, and
  the renderer is a file of its own (`three.webgpu.min.js`) on cdnjs, the script host the
  page already uses (checked through the host's own list of files). Later versions are
  described by several blogs as ready for production; I did not verify that claim.
- **What it would add.** Computing on the graphics card as a first-class step (hundreds
  of thousands of particles without the detour through textures), and one shader
  language for both renderers.
- **What it would cost.** The viewer's materials are standard three.js materials with a
  small shader hook (`soften` in `src/core/materials.js`, through `onBeforeCompile`).
  The documentation of three.js says of that hook's companion method that it "can only
  be used when rendering with WebGLRenderer"
  (<https://threejs.org/docs/pages/Material.html>). Under the WebGPU renderer materials
  are written differently, so every such hook would be rewritten. Nothing in the first
  picks needs it. I would stay on WebGL 2, and write the particle step so that it can
  move later.
- **Inside a published page.** Not verified from here: the page runs in a locked frame,
  and I could not test that frame. The line at the top of the ideas page asks the
  reader's browser, inside that frame, whether WebGPU is offered and whether an adapter
  answers, and shows the result. In the server's headless browser it was offered and no
  adapter answered, which says nothing about a real device.
- **What the build needs.** The finishing passes (bloom, contact shade) are add-on
  modules of three.js under the same MIT licence. The page is built into one file with
  three.js loaded from cdnjs, so the add-ons would be bundled into the page. No new
  script host, and no second library unless the half-size contact shade is taken from
  one.
- **Frame rates.** The ideas page shows the reader's own frame rate beside each sketch.
  The pictures I checked were drawn in software on a server, which says nothing about a
  graphics card: I report no cost in numbers.
- **Reduced motion.** A visitor who asks for it gets every sketch paused on a still
  frame, and the same should hold in the viewer: flux as a still picture with numbers,
  and no decoration that moves.

## 9. What flux mode would ask of the engine, beyond the note to the lead

The note to the lead already asks for the standard history, a declared direction, a kind,
the owner down to the law, what a pump cycle moves, one identity per species, and two
small runs. Flux in the Cell view adds these. They are requests; the lead decides.

1. **A loop that closes.** Its last record equals its first, with the tolerance stated;
   and the amounts moved in each interval, or running totals with the closing record, so
   that nothing is differenced across the seam.
2. **Enough intervals in a loop** to follow how the rates change, and more of them around
   a fast event.
3. **For each kind of channel, how many channels it stands for and how open they are**
   (the engine has the abundance and the gate), so that a stream can be spread over the
   forms drawn and the panel can say what one channel passes on average.
4. **Water, secreted signals and fuel as amounts moved**, if they are to flow too: the
   records exist (section 1) but the note to the lead's table lists only ions, energy and
   one secreted species' amounts.
5. **The run's own name for the label:** which model, which revision, which species and
   which cell, and the loop's length in the cell's time.

Not asked: where on the cell each kind of channel sits. The engine has one membrane per
cell, so placement stays the picture's choice, and the page says so.

## 10. What others do, and what was taken from each

Every page below was opened on 15 November 2026. No figure is copied.

- **Truth in molecular motion.** Jantzen, McGill and Jenkinson, "Design principles for
  molecular animation", *Frontiers in Bioinformatics* 2024 (CC BY):
  <https://pmc.ncbi.nlm.nih.gov/articles/PMC11371733/>. Twelve principles, among them:
  molecules move through random collisions; they are in constant motion; attraction is
  local, and "distant molecules flooding toward a target invokes agency"; not every
  molecule crosses a barrier; "light-based effects are not observed at a molecular
  scale" (caustics, refraction, distortion, light rays); the cell is crowded. Taken: the
  swarm as the truest style; the token as what keeps beads honest; no net direction for
  decoration; no bent light in glass.
- **How viewers take in animation and still pictures.** Pokojná and others, *PLoS One*
  2023 (CC BY): <https://pmc.ncbi.nlm.nih.gov/articles/PMC10627439/>. Non-experts
  preferred a detailed still picture and found a fast video hard to follow; slowing down
  was among their suggestions. Taken: a still form for every moving mark, and slow motion
  as a control in the visitor's hand.
- **Animation that made cells look alive.** WEHI.TV, the biomedical animation team led by
  Drew Berry: <https://www.wehi.edu.au/wehi-tv/>. Taken as the bar for "looks cool":
  crowded, jostling, softly lit.
- **Whole cells of molecules in real time.** cellVIEW (TU Wien), in a games engine:
  <https://www.cg.tuwien.ac.at/cellview>; in the browser, the Mol* Mesoscale Explorer:
  <https://molstar.org/me/>. Taken: instancing and levels of detail carry very large
  scenes; an illustrative style helps shape be read.
- **A readable look without photorealism.** Goodsell's Illustrate: "cartoony colors and
  outlines, and soft ambient shadows": <https://ccsb.scripps.edu/illustrate/>. Taken:
  contact shade first; outlines as a later option.
- **Particles moved on the graphics card.** Wellons, "A GPU Approach to Particle
  Physics", 2014: <https://nullprogram.com/blog/2014/06/29/> (state kept in pairs of
  textures; positions read in the vertex shader). The wind map built on it, "up to 1
  million wind particles at 60fps": <https://github.com/mapbox/webgl-wind>. The same
  idea in three.js: its `GPUComputationRenderer` add-on (MIT),
  <https://github.com/mrdoob/three.js/blob/r170/examples/jsm/misc/GPUComputationRenderer.js>.
  Taken: how a large swarm would be built on WebGL 2. The sketch's swarm is simpler: its
  points are moved by a formula in the vertex shader and keep no state.
- **Glass in real time.** The physical material of three.js (transmission, thickness,
  attenuation; "a higher performance cost, per pixel"):
  <https://github.com/mrdoob/three.js/blob/r170/docs/api/en/materials/MeshPhysicalMaterial.html>.
  drei's transmission material, which lets glass see other glass at the price of "an
  additional render pass of the scene":
  <https://github.com/pmndrs/drei/blob/master/docs/shaders/mesh-transmission-material.mdx>.
- **Cheap translucency.** Barré-Brisebois and Bouchard, GDC 2011, as used by the
  subsurface example of three.js:
  <https://colinbarrebrisebois.com/2011/03/07/gdc-2011-approximating-translucency-for-a-fast-cheap-and-convincing-subsurface-scattering-look/>.
- **Contact shade at half size.** N8AO, whose half-resolution mode is "a great way to get
  a performance boost (generally 2x-4x) at the cost of some quality":
  <https://github.com/N8python/n8ao>.
- **WebGPU.** Where it runs: <https://web.dev/blog/webgpu-supported-major-browsers>. Its
  renderer in three.js: <https://threejs.org/docs/pages/WebGPURenderer.html>.
- **Reduced motion.** <https://developer.mozilla.org/en-US/docs/Web/CSS/@media/prefers-reduced-motion>.

One source could not be opened: the Mapbox article on the wind map answered with a
refusal. Its repository's own description was read instead.

## 11. What was checked on the page, and what was not

- **Checked:** the page was opened in the server's headless browser, wrapped as a
  published page is. No script error and no shader error was reported with every style
  and every look option switched on. Pictures were looked at for all four sketches in
  light and dark at wide size, for all four at phone width in dark, and for the top of
  the page and the section on numbers; the page has no sideways scroll at 1440 or 500.
- **Seen only as stills.** Every sketch was looked at as a still frame, never moving: the
  pictures are single frames, and the server draws in software far too slowly to judge
  motion. That beads, trails, pulses, the swarm and the light bands move as described is
  what the code does, not what I watched. The reader is the first to see them move.
- **Not measured:** any frame rate. Software drawing says nothing about a graphics card.
- **Not checked:** the page inside the published frame (fonts, WebGPU, the script host's
  answer there); a real phone; pointer and keyboard turning of the sketches; reduced
  motion, beyond reading the code path.
- **Two things in the sketches are stand-ins,** as the page says beside them: contact
  shade (soft shadows and a shader term, not a screen pass) and the swarm (points moved
  by a formula, with no state kept on the graphics card).

## 12. Open questions for the user

1. **Which style?** Beads, with trails as the bold strength, and the swarm for a
   close-up: or another?
2. **How should time be shown when flux opens?** True speed with a token and a slider
   beside it: or slowed from the start?
3. **How does flux come in?** On selection, with a Flux switch for all: or a switch only?
4. **May the Cell view show illustration** where a species has no looping run yet, marked
   as such? If not, flux in the Cell view waits for each species' loop.
5. **Which resting effects first?** The five named above: or others from the ten?
6. **May anything move at rest?** The drifting crowd and the shimmer are decoration. They
   stop for reduced motion and while flux shows. Or should the resting cell be still?
7. **Should water, signals and fuel flow too,** or ions only at first?

## 13. Quality levels

Added on 23 December 2026; the look of the shelves above Standard, and what "slow" rests on, were gone over on 24 December, with pictures
looked at and frames timed ("What a frame takes", below).

- **Standard** is the picture the page has always drawn, to the last number. A view that lists no levels has it alone.
- **A level above it changes surfaces, light and shadow, never what is said**: what stands where, how large it is, how
  many there are, how clear a clear part is and what a colour stands for are the same at every level. At Film the cell's
  inside is a clear gel: what lies deeper is seen through more of it.
- The levels are the Rich look's. With the look at Plain a view is drawn at Standard.
- **The switch has two forms** (`graphicsPlace`, `src/ui/viewer.js`). In a window of 1600 by 900 or more with no panel open, its four words
  stand side by side over the scale bar. In a smaller window, or beside a panel, it is one button under the bar in the Scale's own style
  ("Graphics, Auto · High"), beside the Scale's where that one is folded too: four words at the picture's foot stood over names there, and a name that
  must keep clear of a card is let go. Under 1240 pixels of width it says the choice alone, and from 960 to there it stands beside the look's
  switch in the Cell view with no panel. Its list holds the four words and the page's note on the level; a dot on the button marks a note
  that says more than the level's name. Neither is shown on a phone, nor beside a panel in a window under 1100 pixels.
- `src/core/quality.js` holds what every view shares (the picture's pixels, the shadow map's size, contact shade's
  samples), the rules by which a level is found, and every threshold in one table, `RULES`; each view's own part
  stands in a table beside it (`src/lenses/machines_levels.js`, `cell_levels.js`).

### How the level is found

- The first picture is Standard, whatever the machine or the choice, and waits for nothing.
- Once the page is idle, it looks at the machine. It stays at Standard by itself where the browser draws without a
  graphics card, lacks what a level needs, asks to save data or is a phone's, and where a program drives the browser.
  Everything else goes to **High**.
- **Film** draws the most that three.js gives without a pass of our own: more pixels, a sun made of eight lamps with a
  shadow map each, 24 samples of contact shade, the smoothest shapes. The page goes there by itself once at most, and only where the
  graphics card's own timer shows room to spare: the time between frames cannot show it. Where the browser has no such
  timer the page stays at High, and Film is chosen by hand.
- Where frames are slow while the picture moves **and the graphics card is what they wait for**, the page goes down a level at
  once, for good, and this browser remembers it for 30 days. Below High, the look's own steps (section 8) go on as before.
- **What "slow" rests on.** Two things, over the same window of frames: the time between frames, and the card's own time for
  a frame, read from its timer. The time between frames alone cannot tell a card that is full from a processor that is busy with something else:
  until 24 December 2026 it was all there was, and the note stood on a card that was idle most of the time. Now the card's own time must be over
  a 60 Hz screen's 16.7 ms, and at least half of the time between frames: a card asked for little runs slowly to save
  power, and its frame then takes longer than it need. Where the browser has no such timer, or it answers nothing over three windows, the time
  between frames decides alone, and there a busy processor can still bring the note up.
- A level chosen by hand holds whatever the frames take, with a note where they are slow, also on a browser without a
  graphics card; it is kept for the next visit where the browser keeps anything.
- **A card lost as the page opens** is asked once it is back (`facts`, `src/core/stage.js`). Until 28 December 2026 it was asked while it was away,
  answered nothing, and the page stayed at Standard for that visit, saying that this browser cannot draw the higher levels. A card lost above Standard still
  brings the page to Standard, as before.
- A better picture comes while the camera is still: the old picture is laid over the new one and fades in 0.3 s. A touch ends the fade; a
  flight the page itself flies goes on under it. With less motion asked for, the
  new one simply stands. What a level adds goes and comes by the same fade where a colour's meaning takes it off (`fadeOver`, `src/core/stage.js`).
- **What the next picture needs is made before the change**, a little of it in each frame, while the one that stands moves and answers
  (`changeWhenMade` and `make`, `src/core/stage.js`; the pieces, `src/core/making.js`; the Cell view's own, `making` in `cell_levels.js`): its
  shapes, its surfaces, the light's pictures, and above all its shaders, a few at a time, each asked after only when the card says that it is done.
  Until 24 December 2026 all of it was made in the change itself, and the page stood still for up to 2 s. If the cell, the Sizes, the colours or the level
  change meanwhile the list is begun anew, and what is made already is not made again; called off, it is let go. What was made for High and Film is kept
  while the view stands above Standard.
- **The Cell view keeps its dress while another tab is shown** (2 January 2027; `leave`, `src/lenses/cell_levels.js`, `sheet_levels.js`, `body_stops.js`): the rounder shapes, the surfaces and their shaders. Until then all of it was let go
  with the tab and made again on the way back, in which the page stood still: two pieces of 0.16 to 0.22 s each at High, and now of 0.03 to 0.05 (one server's processor and card, four rounds each, in turn). Leaving takes half of what it took.
  Only its large pictures go, the lamps' and the gel's. Those of what is seen first are drawn with the first picture; those of the sheet and of the body, which nobody has come to yet, ahead, one lamp after another (`unlit`, `relit`). All the rest goes
  once the page is not to be drawn above Standard any more: Standard or the plain look is chosen, or the card was lost, whichever tab is shown (`undress`, `src/lenses/cell.js`).
- **The Cell view builds only the species asked for, and at first only the size shown** (28 December 2026; `src/lenses/cell_sizes.js`). The other of its two Sizes is
  made in the first second after the first picture, a little in each frame and between frames, before a level that is on its way. A press on Sizes
  that comes sooner does not stop the page: the switch says at once what was chosen, the size shown stands and moves on, the rest is made first and with
  more of each frame (`ASKED_MS`, `src/lenses/cell.js`), and then the picture changes. Pressed back before that, nothing changes. Another cell chosen
  meanwhile is drawn in the size chosen; a flight to a level or a part of the cell has the rest made at once, since it goes by where things stand in it.
- **An address that opens a crowded cell to scale shows it before its proteins** (E. coli, 30 December 2026; `crowdOf`, `src/lenses/cell.js`). The first picture has the
  membranes, the ribosomes, the chromosome and the key; the tens of thousands of proteins are then put in their places, a little in each frame and between frames, while the
  cell stands still, and grow to their size in 0.45 s, each where it stands (`grow`, `src/lenses/parts/proteins_crowd.js`; at once with less motion). The page is not at rest
  before that: its bar says so, and what waits by `tools/lib/page_waits.mjs` waits for them. A cell chosen from inside the page comes whole, as before.
- **Three thresholds rest on measurements**, those of the card's own time; the others are arithmetic and judgement, and no ordinary
  laptop has been measured. `RULES.measured` says so, and is to be changed with the numbers, their date and place.
- **What more antialiasing means here.** How many samples the browser's own antialiasing takes is fixed when the drawing
  surface is made and cannot be asked for without a pass of our own, so Film smooths edges by drawing more pixels.
- **Checks stay at Standard.** Every tool that starts a browser starts it so that the browser says it is driven
  (`navigator.webdriver`), and such a page is at Standard unless its address says otherwise, whoever holds the graphics card.
  `tests/quality.test.mjs` holds each tool to that way of starting.

### Whose light it is

**The page runs on three.js 0.188 and is drawn in the light of its 0.170** (29 December 2026; `src/core/settled`). The pictures were made and
liked with 0.170. Later versions changed how a rough or coated surface shines, how the sky lights it, how a shadow's edge is drawn, how the
surroundings are stored and how the glow is spread, and dropped the pass the contact shade is made with. None of that is wrong, but it would have changed
every picture at once, and a look here is changed on purpose. So the texts and passes that decide the picture are kept as they were, with three.js's own
licence beside them, and `src/three.js` puts them in place before anything is drawn; the rest is the new library's. To follow three.js's
own light again, leave `light.js` and `surroundings.js` out, give the shadows a soft kind of its own and read the surroundings' light in `body_finish.js`
by its present name; then look at every view.

Kept beside the light, though no picture shows it: how near a press must come to a line or a point (`reach.js`). Later versions measure that in the
world, 0.170 in the thing's own units; a cell drawn to scale stands in a group of another size, and in *E. coli* nearly every press found the membrane.

They stand for one version: another one is refused when the page is built and when it opens, until its shader texts have been read against ours.
`tests/look.test.mjs` holds that whatever a surface of ours changes in a text of three.js's is still there to be changed.

### What a frame takes

**A surface is set up once, not in every picture** (28 December 2026; `bare` and `tellChanged`, `src/core/passes.js`). The contact shade and the glow draw the
scene once more without its lamps. three.js keeps a scene's lamps by the scene it is handed, so it took this for lamps put out and lit again, and set up every lit
surface anew in every picture. The extra pictures are now drawn under another name of the same scene. A view may go on changing a surface without
telling three.js: the stage looks for it once a picture, and `tests/look.test.mjs` holds its list against three.js's own text. The human's cell sets up 30
surfaces in a picture where it was 77, the sheet 8 for 43, *E. coli* 8 for 34, and with flux on 34 for 81; what is left is the two-sided glass, which
three.js sets up twice itself. No change of the 3D picture was found (29 December 2026): 112 views at each of the three levels, held still, have every
pixel of it as before, but for the last step of one fade, which ends in one of two ways before and after. The tables below are from before it.

**What stands on the card** (1 January 2027; `slim`, `src/core/shadow.js`; `src/core/settled/contact.js`). three.js gives a lamp's shadow a colour picture of four
bytes a pixel beside its depth, which nobody reads: it now has one byte, as the Cell view's own lamps have (`src/core/key_shade.js`). The contact shade was kept as four
numbers and is one, and the depth nobody asked of it is gone. No picture is changed by either. Pictures on the card in a window of 1440 by 900, in MB, before and after:

| | Standard | High | Film |
|---|---|---|---|
| Machines, the shelf | 115 and 89 | 268 and 192 | 447 and 320 |
| Proteins | 146 and 108 | | 327 and 238 |
| Scope, the human's cell | 66 and 40 | 228 and 170 | 330 and 227 |

Standard's numbers are those of a page that came down from High (Machines) or from Film (Proteins). What Machines had sent for the levels above Standard is now let go whole as well: a
shape that is drawn only as part of another was never told to the card itself, so its lists stayed behind, 7.6 MB for each time Film was chosen (`letGo`, `src/core/uneven.js`).

**Contact shade on the benches and shelves above Standard, and their lamps' shadows, ask far less of the card** (30 December 2026;
`src/core/fine_shade.js`, `src/core/shadow_patches.js`). On a bench at Film contact shade took three quarters of a frame. Every pixel looked at 48 places
round it, and those lay up to 90 pixels off, where a card finds few of them in its texture memory: the same reads took 1.9 ms from a small picture and 4.5
from the whole one. Now places 32 pixels off and farther are read from smaller sizes of the depth; each pixel looks along two lines for three, but sixteen
neighbours look along lines of their own; and the mean of those on one surface, by depth and by facing, is taken while the shade is laid on, with no pass of
its own. Where the solid parts' picture is coarser than the page's canvas (High on a screen of two pixels for one) the shade is laid on in a picture of that
size and stretched softly, for laid on at once it gave every rim steps and light specks. The formula, the reach, the strength and the steps along a line are
the same. A machine near by, one of the dearest views, took 9.1 ms of a server's card in a picture of 3,024 by 1,720 and now takes 3.7; at High 3.0 and 1.6.
Measured against the shade looked at in 60 ways, a still picture is nearer than before, on the open bench as near: it has less grain.

- It is so where a level's row has lamps that cast shadows (`shadow` in the view's table: the benches, the shelves, Proteins). There solid things fill the
  picture. In the cells, the tissue and the body the shade costs far less, and would gain little; it stays as it was there; so does Standard, to the pixel, and a page with flux on. A view
  has one or the other whatever the zoom and the window, so nothing changes over while it moves.
- The shade is worked out for every pixel. One point for four pixels cost a third less again, and still pictures were not to be told apart; but folds one
  pixel wide went dark and light while the camera moved (`fine_shade.js` says why). Such a thing shows only in pictures slid by a part of a pixel.
- A lit surface looked 17 times into the shadow of each lamp, 136 times at Film. It now looks once at the nearest and farthest depth round the place, and 17
  times only along a shadow's edge. No pixel of any picture is changed by that.

Measured on 24 December 2026, before that, on one strong card of a server, in a browser with no window, while the view turned: the middle of 45 to 90
frames, in milliseconds of the card's own timer. The machine's processors were busy with other work (a load of 30 to 40 on 32), and the card
ran at a tenth of its full clock, 210 of 2,040 MHz, for it was asked for little: these are times of a dozing card. In brackets, the
time between frames in the same window.

| Level, and the picture's pixels | Shelf | Small organelles | Bench | Cell |
| --- | --- | --- | --- | --- |
| Standard, window of 1600 × 913 | 1.9 (27) | 2.9 (26) | 2.1 (26) | 3.7 (47) |
| High, the same window, 2400 × 1369 | 6.4 (61) | 9.4 (58) | 5.1 (59) | 8.3 (67) |
| Film, the same window, 3200 × 1826 | 24 (94)¹ | 20 (87)¹ | 19 (90) | 15 (90) |
| Standard, window of 2560 × 1440 | 2.4 (57)² | 1.2 (47)² | 1.2 (55)² | 5.2 (62)² |
| High, the same window, 3840 × 2160 | 13 (108) | 18 (111) | 11 (111) | 17 (114) |
| Film, the same window, 5120 × 2880 | 51 (200) | 44 (200)¹ | 37 (194) | 29 (181) |

¹ The clock had begun to rise (255 to 375 MHz). ² Without contact shade, or on the shelf with half of it: at Standard the look's own rule
(section 8) still goes by the time between frames alone, and this busy machine had brought it down while the card had next to nothing to do.

With more pictures drawn in each frame, so that the clock rose to 840 to 1,275 MHz, Film took 4.9 to 5.8 ms on the shelves in the smaller window.

What follows from it: the time between frames says nothing of the card here (at Standard the card is idle nine tenths of the time and frames are 26 ms
apart), and a dozing card's own time says little alone. Hence the two conditions of "slow" above. By the old rule the note stood in every
row at High and Film on this machine; by the new one in none.

The Cell view's column is from before its look at High and Film, which came later the same day. That was timed with the card near its full
clock (1,430 to 2,030 MHz), in a window of 1600 × 1000 while the view turned; the middle of the frames, in milliseconds, in both Sizes (Schematic, To scale):

| The Cell view | Standard | High | Film |
| --- | --- | --- | --- |
| *E. coli*, before the look | 0.5, 0.6 | 1.0, 1.0 | 2.2, 1.9 |
| *E. coli*, with it | 0.5, 0.6 | 1.5, 1.4 | 3.4, 3.2 |
| Planarian, before the look | 0.4, 0.6 | 1.2, 1.2 | 2.5, 2.1 |
| Planarian, with it | 0.5, 0.6 | 1.8, 1.9 | 3.7, 3.4 |

A picture for which the shadows are drawn anew, when a part is chosen or the Sizes change, takes some 10 ms more, once.

Syn3A drawn to scale, a slice of it filled with 2,106 proteins and 71 ribosomes, draws 5.1 to 5.4 million triangles at High and Film with their finer shape, where
the plain one gave 1.1 to 1.4. The card near its full clock (1,440 to 2,040 MHz but in two runs, kept there by
other work between the frames), a window of 1600 × 900, the middle of 80 frames, twice, in milliseconds:

| To scale | High | Film | One redrawing of the shadows, more |
| --- | --- | --- | --- |
| Syn3A at its cell's stop, plain shape, then finer | 0.8, 1.2 | 1.5, 2.0 | 0.5 to 1.3, then 1.0 to 2.3 |
| Syn3A in the close-up, plain shape, then finer | 1.3, 1.5 | 2.9, 3.1 | 0.2 to 0.8, then 0.9 to 1.3 |
| *E. coli* at its cell's stop, for comparison | 1.5 to 2.1 | 2.9 | 0 to 0.5 |

***E. coli* drawn to scale has a budget of its own: 105 draws, where it was 100** (29 December 2026; the count of what its builders make for the cell's stop,
held by `tests/cell_small_scale.test.mjs`). It draws 101 of them, where it was 99, since a slice of it is filled with some 64,500 proteins and 720 ribosomes. One
draw is new, for all the proteins together, one triangle each. The ribosomes take four for two: the 15 near the close-up's place keep all their faces, the others
have few. One is gone, the thread that strung some ribosomes in fives. The other four of the 105 are room, as the other cells have it. Its triangles went from 666,000
to 433,000. On the page, a picture of the cell at rest has 184 draws for 182 at Standard, 183 for 181 at High and 185 for 183
at Film. In a window of 1440 × 900, old and new in turn, it took as long as before, within what two rounds differ by, on a card that dozed at 210 to 645 MHz.

### The Machines shelves above Standard

- **Planks and floor a tone darker**, slate by day and by night, so that the things on them and their shadows stand out. They are the
  room and stand for nothing. A tray's colour is the legend's and stays; so does a card's.
- **Light from one side.** What faces up and what faces the visitor takes as much light from the sun and the sky
  together as at Standard (worked out, not chosen: `oneSided`), so a tray's colour outside a shadow stays the
  legend's. All that is added falls from the left. A weak level light from behind brightens the far rims of round things; it
  meets nothing that faces up or faces the visitor.
- **Soft shadows**, at half strength at most, on the bench, the trays, the planks, the organelles and the machines. Cards,
  the scale's line and the blue of a choice take none. A part seen through more than it is seen throws none, and a cut
  part's shadow is cut with it. At Film the sun is a disc of eight lamps whose light adds up to the one sun's: a shadow is sharp
  at the foot of a thing and wider the farther it falls.
- **Contact shade that follows the camera.** At the bench's stop it reaches 5 nm, as at Standard; toward the shelf it
  grows with the camera's distance, where 5 nm was a quarter of a pixel, and is darker there. A part opened by a corner (the nucleus) is
  opened by that corner in the contact picture too: at Standard, which is not to change, most of its envelope is missing from
  that picture and the strands within are shaded onto it.
- **Richer surfaces for the organelles**, by what each part is: a membrane, what lies inside, small bodies, a thread, a
  protein body, a droplet of fat (`SURFACES`), and the face of a cut, which is matt. A membrane is wet: a thin clear coat mirrors
  a darker studio with smaller, brighter lamps (`makeWetStudio`). The gloss is the picture's: no source is read for it, and the legend's note
  says that light, shadow and gloss stand for nothing.
- **A surface that is not quite even**, on the organelles: which way each point faces wavers a little, by a few slow waves worked out in
  code (`src/core/uneven.js`), finer at Film. No point moves, so no size, place or outline changes. It is the picture's own, and the legend's
  note says so; a droplet of fat is left smooth.
- **Smoother round shapes**: spheres, rods, rings and turned profiles made again from the same numbers with two to four times
  the segments, as many as the level lets one mesh have (`src/core/finer.js`). A shape turned or stretched after it was
  made is left as it is. An organelle joined of several parts cannot be made again so: its own points stay, and a new one is
  put on each edge between two of them, lifted as the ways they face say the surface curves (`rounder`).
- **Finer machine shapes**, where the page has them: a chosen machine drawn at Shape takes a copy of the same surfaces
  on a finer grid once it has come (`schema/MACHINE_SHAPES.md`, "Drawn finer"). Only a release of the site can carry them,
  and none does yet.
- **The nucleus's pores stay dots.** Benches do hold a pore's size with its source, but the dots' places are drawn by
  chance with nothing to keep them apart: as rings of that size, 37% of them would overlap another in the human's
  nucleus on the shelf, 68% in the mouse's and 73% in the thale cress's. Rings need places of their own first.
- **Three grounds** to choose from, each darker than the last, in both themes.

### The Cell view above Standard

Added on 24 December 2026 (`CELL_LEVELS` and `CellFinery`, `src/lenses/cell_levels.js`): the cell in another light, laid over the parts as they
are built and taken off whole.

**At High:**

- **Light from one side**, the left, from above and a little behind the cell as its stop sees it, so that shadows fall toward the
  eye; a weak light from behind and the right sets off the edges that leaves dark.
- **Soft shadows inside the cell**, thrown by its solid parts onto its own parts. The key light is one large lamp, taken as seven small ones side by side: a
  shadow is sharp at the foot of a thing and wider the farther it falls. The seven are one light to every surface, and what
  differs between them, which of them a place can see, is read from one picture that holds the casters as each lamp sees them
  (`src/core/key_shade.js`). It is drawn anew only when something that throws a shadow has changed: a part steps back while another is chosen, the
  Sizes or the species change; never for a turn, a flight or a name pointed at. Nothing outside the cell throws or takes one, so the cell throws none on the ground or its
  neighbours. Nor do the crowd that jostles, the drops and signals that move, scenery, or what is seen through.
- **Wet surfaces**, by what each part is (`WEAR`), under the studio the shelves' organelles mirror. The gloss is the picture's: no source is read for it.
  The inner face of the cell's own wall has none: the lamps mirrored in it showed as white streaks on the cell's far side.
- **Smoother round shapes**, made as the shelves' are; a small one has fewer segments than a large one, as many as it needs to look round, and what stands in the close-up as many as it needs there.
- **A cell filled with its own proteins** (Syn3A, drawn to scale) has finer shapes that their builder makes (`src/lenses/parts/proteins.js`): 980 triangles
  for a protein's 180 and 2,880 for a ribosome's subunit's 720, with the same lumps, volume and reach, at the same places. Their colours say a job, so how bright
  they are made follows the light the cell wears and how near one is (`LIFT`, `src/lenses/cell_dress.js`): as drawn (the middle of many proteins of each job), at Standard, High and Film,
  at the cell's stop, as near as the camera comes within the cell and in the close-up at its edge, every two jobs stand as far apart as the palette asks, by any sight; one seen through the clear membrane takes its tint. A change of these lights asks for those numbers anew; `tools/check_look.mjs` "quality" reads the colours from the picture.
- **A deeper ground** (`--ground-deep`, `page.css`), blue-green by day and nearly black by night, behind the cell, its sheet and the figures of its organ and body. It gives way to the
  liquid's pale one only where an outline stands, whose thin lines are read on that. Every word that stands on it without a card has a plate.
- **From one species to the next** the old picture stands, names and all, until all that the new cell wears is made (`src/lenses/cell_hold.js`); then the new one comes whole. A press, a
  key or a turn of the wheel brings it at once.

**At Film, besides:**

- **The cell's inside is a clear gel** (`src/lenses/cell_gel.js`), from its membrane up to the cut. What lies deeper is seen through more of
  it, takes its tint and lies in less light. A part keeps four fifths of its own hue in it, so that a mitochondrion under the cut is still told by the
  legend's colour. Before each picture the gel's near and far side are drawn as the camera sees them, and each surface reads from that how much gel lies before it.
- **Light through what is thin**, and a membrane that shows a trace of the heads of its lipids, as large as those along its cut edge, and is less clear where it is seen aslant.
- Where a browser cannot hold the gel's two sides (no floating-point pictures), the cell is drawn without the gel, in Film's light.

**It is worn only while every colour in the picture says the kind of part and nothing else.** With "Colour: Status", while any flux shows, while a saved run plays on
the strip and in a machine's closer view it is off, whole, and the level keeps its pixels, its contact shade and the liquid's pale ground.

No crowd, fluid, concentration or optical property is modelled by any of it, and nothing in it moves. The page says beside the look's switch
that the light, its shadows and the gel are scenery.

### A living cell, by its address

Added on 30 December 2026 (`src/lenses/cell_living.js`, `cell_walk.js`, `cell_rooms.js`, `cell_near.js`, `cell_field.js`), behind `living=1`; without that word the page is as it was. In the human, mouse, planarian, fruit
fly and thale cress cells what is loose goes about as heat drives it: proteins, fuel, ions, signals, vesicles, free ribosomes and the membrane's lipids each take independent random steps, at the pace measured for their kind,
in the rooms that the membrane, the organelles and the cut leave them. It holds at every level, Standard too, and in both Sizes.

- **It is an illustration at measured paces, not a run of Cells**, and the page says so beside how much time goes by. The walkers do not push one another and bind nothing. Organelles, channels, pumps and machines stand: at
  this clock they would move less than a pixel in a second.
- **Its clock** is slowed 5,000 times at One cell, the slower of two the owner was shown, and further with the square of how much nearer the eye comes. Under the motion's switch in the Scale card stand five speeds: slow (20,000 times),
  normal, fast (1,000), faster (200) and fastest (40). A way grows with the square root of the time, so each goes a little over twice as far as the one before, and the fastest eleven times as far as normal. The one chosen is written into
  the address (`living=200`), where any number from 40 up may stand. At all five, at 15 to 60 pictures a second, every kind goes as far at the stops as in finer steps, to within some 3 %, also while the eye is on its way to one, and nothing goes through a
  sheet or into another cell (31 December 2026, the human cell). Only the proteins close by the membrane go less far where the eye rests well outside the Molecules' stop: at six times its distance 0.6 to 0.7 of the way at the fastest speed. A long step of the fuel to scale may cut across the tip of an organelle: one or two in a thousand do. In thale cress, whose cytoplasm is a thin layer round its vacuole, fuel to scale goes some tenth less far at the two fastest speeds. No faster speed was tried, and none is offered.
- **Its steps** are long, and of one length for all of a kind in one kind of room, however near a wall they are: so a crowd stays even by itself. What a step could lead through is asked for at any length: every membrane, and whether an organelle stands in
  its way. Where walls are curved gently they turn an ion back as a mirror does. At the faster speeds what is shown is smoothed over a shorter time (a quarter of a second down to a tenth), and is kept out of the walls that a thing went round.
- **Its walls** are the membranes, the organelles and the cut. In the schematic picture the fuel goes through all the cytoplasm and the ions all round the cell, past channels and pumps on their outside. How deep under the cut each is
  drawn is the picture's choice, and so are three stretches kept clear of ions: the wound, the junction and the close-up's.
- **How warm each cell is** is the picture's choice where it is not a warm-blooded one (`kept`, `schema/SPECIES_SHAPES.md`), and the paces follow from it. *E. coli* and the frog say none, and their cells stand as before.
- **The paces** and their papers are in the comments of `cell_living.js`. Each rests on one study or a few and is an indication. The page shows a value only where its paper is openly licensed.
- **One of them can be followed.** A press on a loose thing marks that very one (`Marked`, `cell_living.js`): a ring round it, its way drawn as a line over the picture, and at the head of its part's card how far it is from where it was
  pressed and how much time has gone by in the cell. That is this one's own way, not its kind's. It walks by itself from then on, in every picture, also out of the window, with only the cell's walls to turn it back: the edges that are the picture's
  choice hold for the crowd, not for it. An ion that comes to where the picture of the gaps ends has left, and the card says so. The line is where it was seen, evenly in time and bounded in memory, in the thing's own hue in a white edge. It lies
  over the picture, and is drawn in dots where the cell, its cut edge, an organelle or much of the gel is before it (`Cytoplasm.hides`), so that no way seems to lead through what it goes behind; loose things are not asked for. The channel's ions in the schematic close-up are drawn too large, so their card gives the true way and time and says that; any other's is told there by the cell's measure, and says so. Water, lipids and the vesicles that are scenery are not marked. While one is marked the rest of the cell does
  not step back, as it does for a part chosen by its name: it is what the one goes through.
- **What a press meets**: a thing drawn at least 2 px in radius (less in a phone's narrow window, where all is smaller), where it is seen, also through what is clear (the gel's face, a membrane's side) and beside the cut's fine line, which a press meets from far off; by a finger also up to 10 px beside it, where the press would else meet the open cytoplasm or nothing (5 px beside the cell while a card is open, for there a press
  closes the card); and among a part's own small things the nearest, whose card is the one that opened before. For a marked signal or channel ion the part's flux waits until it is asked for: a flux sends the living cell home.
- **The motion's switch and its speed stand in that card too**, under its words, for the Scale card is away while a card is open and closing it ends the way. They are the Scale card's own (`Pace`, `cell_road.js`): one setting, and both are told of every change.
- **The line's canvas is no larger than the way**, in steps of 128 px. On the machine it was measured on, where the browser puts its pictures together by software, one as large as the window took 14 in 100 of Film's frames, and this one 3 to 6 (31 December 2026,
  two screen pixels to a page's, frame limit off; more where the way has grown to 640 by 512 px, after 45 seconds at the fastest speed). That is that machine's figure, not what a visitor loses: a browser that composes on the graphics card was not
  measured. In the page's own time and in the card's a marked thing adds some 2 ms or less each to a picture of Film, also with that larger canvas.
- **"Go with it"** lets the eye follow softly. It stands still while a level or a picture asked for is on its way, which comes only to a camera at rest. A drag, the wheel, a pinch, a flight, Escape, another press or a closed card ends it, and the eye
  stays. A level keeps the mark; another size, species or view, a status, a flux, a saved run, a still picture or less motion ends it. With the motion's switch off it stands with the rest, its line and words kept.
- **Only what moved is drawn anew** (31 December 2026, `src/core/partly.js`). While the eye rests, a picture is drawn into the one before it: in a rectangle round the old and the new place of each loose thing, and as far round it as its contact
  shade reaches. Everywhere else the canvas keeps what it holds. The outcome is the whole picture, to the pixel. Whole is the rule, though: all of it is drawn as soon as anything else is not as it was (the eye, the window, the light, the level, a
  colour, a thing more or less, one picture giving way to another), and where that cannot be told: a kind of loose thing that does not say where it is, or a surface that asks for depth in another way than the rest. All of it is drawn for the membranes'
  shimmer too, which stands in between: for a tenth of a second at High, a quarter by the molecules to scale, and 80 ms at Film (100 by the molecules), so that its next step changes no colour by more than some 4 of 255 (`SHIMMER`,
  `cell_living.js`). At Standard the membranes gleam and one step already changes more, so every picture is whole there; and so it is where one picture alone takes that long. `partly=0` in the address draws every picture whole.
- `tests/cell_walk.test.mjs` holds the steps as physics: a mean square way of 2 D t on each axis, no drift, nothing through a wall, the same at every frame rate.

### Dots, in a cell drawn to scale

What is too small for a shape of its own is a dot there, one to four of the picture's pixels wide (`cutDots`, `src/lenses/cell_dress.js`; 2 January 2027). A dot's soft edge is cut where little of its ink is left. The cut went by its shape and its
faintness together, so a faint dot was not faint but gone: 6,000 free ribosomes were never seen, and with one part chosen no other's dots were.

- **Ribosomes are there on every screen**, cut by their shape alone, and less faint than they were set (0.7 for 0.4): at that they were hardly to be told from the gel. While the camera turns their grain is calmer than that of the
  other dots: between two pictures a pixel or two apart a quarter of its pixels are other ones, of the ions' and the pumps' a third, of the fuel's more than half.
- **While a part is chosen the others' dots step back** as their surfaces do: each keeps the pixels it had, and is fainter.
- **What the cut leaves nothing of is not drawn, and does not walk in a living cell.** It is asked of each cloud by how wide its dots are in this picture's pixels and how faint they are, never by its name: the cytoplasm's 7,000 come in where the
  picture has a little more than two pixels to one of the page's (2.02), the fuel's where it has more than 1.84. A press meets them all the same, and one that is followed is drawn by itself.
- The dots of a replay's own bodies are cut as before.

### The sheet of cells, at every level

Added on 27 December 2026 (`src/lenses/sheet_parts.js`, `sheet_shapes.js`). Its cells are irregular, as a living layer's are, and lie among plain ones that fade into the ground. The finished cell stands in the middle; the sheet comes
first and the cell gives way after it. Above Standard the tissue wears the cell's own look (`SheetFinery`, `src/lenses/sheet_levels.js`): the same light from one side, soft shadows over the whole sheet, wet surfaces and rounder shapes; at Film light also
comes through the cells. Places, sizes, colours and how clear a cell is are those of Standard. The finer shapes go on once the finished cell has left the picture. It is worn on the cell's terms: off with "Colour: Status", with any flux, a saved run
or a machine's closer view. The sheet, its dress and the shaders of the way out are made ahead in the page's own time, a few milliseconds of a frame; a visitor who is there first sees the finished cell stand, under the page's bar, until the sheet is
made. None of it is modelled, and nothing in it moves by itself.

### An organ and a body in clear glass

Added on 27 December 2026. At the two stops that nothing simulates stands a figure: what lies round the organ as of clear glass, and the organ solid in it, as of unglazed porcelain.
It is a placeholder, as the outline before it was, and the page says so beside it and by the bar of scale. One figure serves both stops, with one lamp, one ground behind it and one
ring round where the sheet lies (`src/lenses/body_stops.js`). The ring is drawn to scale as long as the sheet is ten pixels across or more, and says so; past that it is larger, and says that. It lies on
the plane that fits the skin round the sheet best, so that it is a ring on any skin. At the organ's stop the glass steps back the farther it lies from the organ: its edges would else cross the picture's own.

- **The shapes come ready-made.** They are meshed from a species' forms (`data/species/bodies/`) when a file is first asked for, by a process of its own, and kept under `out/bodies` by a name
  made of the forms and the code (`tools/lib/body_files.mjs`); a release carries them all. A page asks only for those its files block names, so a page exported to one file, which carries none, keeps
  its outlines. A species has two files: one for Standard and a finer one that High and Film share. What is flat in a skin is thinned out, so that the clear one, drawn three times, keeps within the levels' numbers.
- **How a form is made** (`tools/build_bodies.mjs`): soft bodies that flow into each other, thin blades, and round threads. What shows through clear glass decided it. A gap between two forms is either wider than the mesh's grid or filled, since a
  narrower one tears. Where two forms meet they blend over a wide radius, since a sharp meeting shows as a line inside the glass. A thread or pipe is closed and round where it begins. The human heart is drawn as an anatomy plate shows it, with four chambers, both
  ears, the great vessels cut open and its own arteries in their grooves, and it lies on the body's own left. Left and right are the animal's own in every species. Sizes with a source are the source's; the rest is the picture's choice, and each file's note says which.
- **What is made of them is made ahead** too, once they are here, in the page's own time (`Stage.meanwhile`): one thing after another with the sheet's, and only a few milliseconds of a frame while the camera moves.
- **They are fetched ahead**: once the first picture stands and nothing is waited for, the one for the level shown: at the page's next idle moment, or after a second and a half without one, since a view that moves by itself may leave none. Where the browser asks to save data or is a phone's, only when the camera
  leaves the cell outward. A visitor who is there first sees the outline, and the bar of what is waited for; then the figure comes over it.
- **What a level changes** is the light and the surfaces (`FINISH`, `src/lenses/body_finish.js`), never what stands where or how clear a clear part is at its middle. *Standard* has one light, no shadow, and a ground a
  little darker than the page's own, so that what is pale stands out. *High* has the key light's soft shadows, thrown by the organ on itself, gloss, and the deep ground. *Film* has a darker
  ground, a harder light with little from all round and a cool one from behind, light that comes warm through what is thin, the organ's shadow on the far wall of the glass, leaves that shade each other, the
  studio mirrored by the far wall too, and glass that is darker the farther the eye looks through it.
- **One lamp**, at the picture's upper left at both stops. While the figure is turned at a stop the lamp keeps its place. Where the two stops look from different sides, it goes round with the camera on the way
  between them; its shadows fade on the way and are drawn anew for the other stop.
- **The words stand off the drawing** (`src/lenses/body_words.js`): what the figure is, what the ring is and the line from it are given places for a stop as it is come to, clear of the figure and of the page's
  cards. The ring's words choose first, so that they stand near it, and nothing is written over their line. Where the ring lies on the organ itself, the line comes in over the organ's nearest edge. Where the visitor turns the figure or steps nearer, or opens a panel, they are given places again once the picture
  stands still. The outline's words are placed in the same way, off its lines, on every page and in every colour; a line of the drawing under them counts for more than a longer way to the ring.
  Words that the page has since covered (a flux says what it is over the picture, and the opening line moves down for it) are placed again too, and words for which there is no room, or on a phone none beside the drawing, are left out. Until the words stand and are fully there, a check that waits for the page to be at rest waits for them (`src/core/busy.js`).
- **It stands whole between the page's cards** (`Bodies.between`). Where a card would cover a body, as an open panel does in a window of 1440 pixels or less, its stop looks from as much farther back, and as much to the side, as it takes to see all of it. An organ steps back by a quarter at most, and
  never so far that it begins to give way to the body; a drawing that runs out of the window at its own stop, as a flatworm's nerve cords do, stays as it is. Where nothing is covered a stop has its own place. A panel opened or shut moves a camera that stands at the stop, not one the visitor has moved. Beside a panel the long words have two or three lines.
- **The outline stands instead** wherever a colour means something else ("Colour: Status", a flux, a saved run), at a stage of life with no forms of its own, and where a file cannot be read. Its lines are as broad at every level.
- Nothing in it moves by itself, is blurred or bends light. Its light, its shadows and its glass are scenery, and the page says that by the look's switch.

### The feeling of being in a liquid

A look, for the eye alone: no liquid, body or current is modelled, nothing in it moves by itself, and nothing in it has a
direction. In the **Cell view** it is the gel and the grounds above. (The faint haze that view had for a day gave way to them.) On the **Machines shelves** it is
one entry, `liquid`, in the view's table (`machines_levels.js`), off unless the address puts it on, and built from three.js's own
parts with no shader code of ours (`src/core/liquid.js`):

- **A faint haze with distance**, in the liquid's tint. It begins behind what the camera looks at, follows the camera, and at
  the farthest corner of the shelf is a fifth of the way to its tint and no more. It lies on the organelles alone: a tray's colour is the legend's.
- **A ground that is lighter above and darker below**, at rest.

### The way in and out by hand

Added on 28 December 2026. The cells lie where the ring is, which is seldom the middle of an organ or a body. The wheel, a pinch and the `+` and `-` keys used to change the camera's distance alone, so that the way in from a body ended in the middle of its glass
with the cells far outside the window. Now they lead (`OrbitRig.zoom`, `src/core/controls.js`; the lens says where to, `CellLens.wayIn`):

- **In, to the cells**: the farther in, the nearer the ring is to the middle of the picture, and from the sheet's own stop inward the finished cell is there. **Out, to the body's middle**, so that the whole of it stands in the picture again. The ring never leaves the window on the way.
- **What the visitor has done stays**: a view turned by hand stays turned. An aim moved by hand goes back to the cells step by step on the way in, never at once, and stays on the way out.
- **Between the organ and the sheet**, where only the ring is drawn, a step goes up to two and a half times as far. In a species whose two pictures meet there is no such stretch.
- **Flights** between the stops of the scale keep the ring in the window too. Before, the aim went by even steps while the distance fell by powers of ten, and the way led several windows past the cells.
- Nearer than the sheet's own stop, in a species with no sheet, and in every other view, only the distance changes, as before.

A graphics card that the page loses and gets back (a machine that slept, a driver that began anew) no longer leaves a body, its words or the page's bar waiting: what was being made for it is begun again (`Stage.meanwhile`, `gone`).

### What the way out from the cell takes

Measured on 28 December 2026 on one strong card, with nothing else computing on it, in a window of 1440 × 900 without a screen: six species at three levels, each flown once from the cell to its sheet, its organ and its body, beside the page as it
was then public. One flight each: read these as what to expect, not to the millisecond.

| The longest time between two pictures, in ms; before, in brackets | Standard | High | Film |
| --- | --- | --- | --- |
| Cell to sheet | 67 to 133 (150 to 200) | 117 to 133 (167 to 183)¹ | 150 to 200 (150 to 200) |
| Sheet to organ | 50 to 100 (33) | 100 to 150 (67)¹ | 100 to 233 (83 to 283) |
| Organ to body | 33 to 67 (33 to 83) | 50 to 67 (50)¹ | 67 to 83 (50 to 67) |

| Triangles | Standard | High | Film |
| --- | --- | --- | --- |
| The sheet, at rest | 180,000 to 232,000 | 378,000 to 487,000 | 1.01 to 1.31 million |
| The organ or the body, at rest | 64,000 to 164,000 | 200,000 to 468,000 | 200,000 to 468,000 |
| The most in one picture, in flight from cell to sheet | 774,000 | 787,000 | 1.31 million |
| The most in one picture, in flight from sheet to organ | 355,000 | 828,000 | 1.65 million |

¹ Before, of the human and thale cress alone.

A visitor who stops between the cell and its sheet can have more in one picture than a flight has: up to 794,000 triangles at Standard and 1.97 million at High and Film (thale cress).

The way from the cell to its sheet stands still for less than half as long as before at Standard in five of the six species, though more is drawn there. **From the sheet to the organ it now stands longer at Standard and High than it did**, by one to four pictures of a screen: two outlines of thin lines crossed there before, and now a sheet of cells and
a figure do, both drawn for about a quarter of a second. Nothing is left to be made in that time, no shader and no shape; the time goes to the drawing itself and to the page's own words, set anew as the stop changes. This crossing takes more
triangles than was aimed at before it was measured: 350,000 at Standard, 600,000 at High and 1.5 million at Film. No check holds these numbers; they are what was measured at `4767ff7fb`.

The frog's life (`life=1`, 30 December 2026) draws at most 143,000 triangles in one picture at Standard, 521,000 at High and 717,000 at Film. High's were to be 500,000: they pass it from second 38 to 52, the stop Legs among them, and are kept for the shape of the feet.

Since then the flights between the sheet, an organ and a body keep the ring in the window (above). Flown again for human and fruit fly at `841c5b543`: 67 to 83 ms from sheet to organ at Standard, 133 to 150 at High and 100 to 117 at Film, and 33 to 83 from organ to body,
all within the table. From the cell to its sheet, whose flight is as it was, 67 to 83 at Standard and 150 to 217 above it, somewhat longer than in the table; other work came and went on the machine that hour.

### What the visitor waits for

Added on 27 December 2026 (`src/core/waits.js`). A file on its way, a run, or a picture the visitor asked for that is still being made shows as one thin bar at the page's
top right, once the wait has lasted a quarter of a second. It only grows, and is full when all is there; where nothing says how far a thing is, it creeps, and does not
claim to know. A change of species above Standard tells the bar only once its old picture has been held for three quarters of a second: most are over sooner. A level the page goes to by itself is no wait, nor is a file fetched ahead (`job.wanted()` makes it one, where the visitor gets there first). A machine drawn
above Standard, in a browser that does not ask to save data, fetches and makes things ahead (`Quality.ahead`); any other fetches a thing when it is needed.

### Words in the address

| Word | What it does |
| --- | --- |
| `quality=standard`, `high` or `film` | draws the views that have the level at it, whatever this browser kept, and keeps nothing |
| `quality=auto` | leaves it to the page, also in a browser that a program drives |
| `liquid=on` or `off` | the feeling of a liquid, on a view drawn above Standard: the haze on the shelves; in the Cell view `off` leaves out the gel and the ground, and keeps the light |
| `still=1` | a picture that stands, for one that is taken of the page: a flight arrives at once, and in the Cell view nothing moves by itself and the page draws no more once it has settled. A living cell stands too, with what it shows near the eye |
| `ground=mist`, `slate`, `dusk` or `plain` | the ground above Standard; where none is named, `slate` on the shelves and the deep one in the Cell view; `plain` the page's own |

## 14. How large the words are seen

**The rule** (25 December 2026, after the owner's "The fonts are too small labels tiny"): **no word of the page is seen under 12 px,
in any view and any window.** It is about what is seen, not what is written: the height of the letters on the screen, in the page's
pixels, after every scale they are drawn under. A chart drawn 270 px wide and shown 192 px wide shows its 12 px words at 8.5. The rule is
a floor and not a scale of sizes: what is 12 px or more is left as it is.

- **A lesser word is told by its weight or by the quieter ink, never by its size**: a unit's name beside its family's, a heading in a
  list under the heading above it, a tick beside its axis.
- **A chart is drawn as wide as the narrowest place that shows it**, so that its words are seen as they are written or larger: the
  sweep's chart and the ladder's by the card's width (`sweepChart`, `src/ui/viewer.js`; `cardWidth`, `src/lenses/tissue_line.js`), a cell's
  curve by a phone's sheet (`src/replay/trace.js`), the workbench's by the room it stands in (`src/charts/`). Where words would meet, the
  chart writes fewer ticks (`wordedTicks`, `src/replay/sweep.js`), or gives an axis's words a line of their own.
- **What is measured**: every piece of text that is shown, through the page's shadow roots, by its computed size times the scale of
  what it stands in (`tools/lib/seen_text.mjs`). `seenText()` reads it in the page. `seenRow()` is the row the browser's checks say of a
  page as it stands, with two faults planted: a word written at 11.5 px, and the whole page drawn at 95 % with every size as it is
  written. Each family of views has the row in its own scenario.
- **What is written**: `tests/quality.test.mjs` reads every size in `src/` that is written for words, and fails on one under 12. A size
  that is a number put in as the page runs is let by with its reason. There are two, both in `src/charts/scene.js`, which writes a text
  at the size its chart gave it (and those sizes are read).
- **What is left out**: what is painted on a surface of the 3D scene itself, which grows as one comes near: the signs of charge, + and −,
  that stand along the cell's membrane (`glyphSprite`, `src/core/materials.js`; 12 to 16 px tall as a wide window opens, about 5 on a
  phone; no words of the page name them), and the names on the wall of the Laws library's earlier room (`src/lenses/laws_marks.js`,
  by `lawLayout=shelves` only). And words kept for a screen reader alone.
