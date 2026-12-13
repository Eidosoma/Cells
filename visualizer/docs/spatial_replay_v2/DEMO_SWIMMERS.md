# A demonstration package: 32 swimmers in a glucose field, invented numbers

Designed on 12 December 2026 on the branch `visualizer-demo-swimmers`, made from `visualizer-flagella-1` at `2eede85cc`,
before the code. The owner asked that day for "a simulated 32 e. Coli swimmer demo" "that shows the glucose field and
it's depletion as well, simulated made up numbers", to see the viewer's whole picture working once the flagella of
section 19 of `VIEWER_AND_PACKAGER.md` were built, and then for every swimmer to be drawn as the Scope view's full cell,
"as realistic as possible".

## What it is, and what it is not

One replay package, written by a tool of the viewer's (`tools/make_demo_swimmers.py`), of 32 rod-shaped swimmers that
run and tumble in a shallow chamber of medium, 56 by 40 µm and 10 µm deep (as under a microscope; invented), whose
glucose they take up. Each swimmer has one to five motors that turn, stop, start and reverse one by one. Each swimmer is
drawn with the viewer's model of a rod-shaped bacterium at the sizes of its file for E. coli (taxon 83333), so the
Scope view's whole cell is drawn, with each thread's form and the bundle following its motor's recorded turning
(section 19).

It is an illustration for the viewer and nothing else.

- **Every number is invented** by the tool, from the toy rules below. No number is taken from a paper or a measurement.
- **It is not a run of Cells' engine and not a result.** The tool steps a toy of invented rules forward. Nothing is
  checked against anything.
- **It stands in for no other run or study.**

The manifest says this in its `example`, its experiment's `status` and its `description`. The view's run-wide entry of
`detail` says it too, and so does each physical approximation, whose pieces are all in the namespace `example`. The page
shows "Invented numbers · no run of Cells' engine. Nothing here is a finding." of it, and says that the viewer's Laws
library does not hold any of its pieces.

## The make

    python3 -I tools/make_demo_swimmers.py FOLDER            # FOLDER/demo-swimmers: 32 swimmers, 30 s
    python3 -I tools/make_demo_swimmers.py FOLDER --small    # FOLDER/demo-swimmers-small: 4 swimmers, 6 s, for the test

Each call writes one source package (`cells.experiment_package@3`, level `source`) into a folder of its own under
`FOLDER`, and nothing else. The packager (`tools/pack_replay.py`) packs it as it packs any other. The tool uses only
the standard library, imports the fixtures' maker's helpers and the contract, and changes neither. The toy draws
its chance from one seed through `random.Random.random` alone, so every make writes the same bytes. One caveat: the
sines, cosines and logarithms are the platform's, so another machine's library could round a last digit differently.

## The toy, and the one rule the motion follows

The toy steps every 1/128 s, and each step is a saved row of the swimmers and their motors.

- **Each motor**, in each step, turns one way at its own rate, turns the other way, or stands still.
  - **The swimming sense** is counter-clockwise, seen from the far end of its thread. The thread leaves along its
    part's +axis, so this is an increasing angle: the sign `senseRuns` reads, with the species' file's `swims`.
  - **A stopped motor's** angle is the same number, row after row.
- **The motion rule.** The pose, the angles, the recorded states and the events all come out of the motors' states in
  the step.
  - **Running:** while every motor of a swimmer turns in the swimming sense, it runs along its own long axis (+x of its
    frame) at its own speed.
  - **Tumbling:** while any of its motors turns the other way, it tumbles. It turns about the chamber's upright, one
    way or the other as the tumble begins, faster the more of its motors are reversed, so its heading's rise is kept. It
    does not advance.
  - **Slowed:** while none of its motors is reversed and some stand still, it runs at its speed times the share of its
    motors turning.
  - **Standing:** while all its motors stand still, it does not move.
  - **Roll:** it rolls about its long axis against its motors' net turning, at most a fortieth of a turn a row.
  - **Wander:** while it moves and does not tumble, its heading wanders a little along the chamber (about its upright).
  - Every swimmer's mounts lean back (towards −x), so a swimmer that does not move (tumbling or standing) keeps its
    bundle behind it (19.4).
- **Where they swim, and the walls.** The swimmers swim in the chamber's upper half, between its middle plane and the
  lid (invented), so that the slice the view draws across the middle plane lies under them as a coloured floor and cuts
  none of them. They stay there by an invented rule: within 5 µm of a side wall, a swimmer that is moving and does not
  head away from the wall by at least 10° is turned along the chamber, about its upright, towards the way out (a
  corner's two walls together); within 1.5 µm of the lid or the middle plane it is tilted away the same way. Each turn
  is 2 turns a second at the reach's edge, times the square of the reach over the gap nearer, at most 0.8 rad a step.
  The tool refuses a make in which a swimmer's middle comes within 1 µm of a wall or of the middle plane. There is no
  periodic wrap.
- **When motors reverse.**
  - **Episodes:** while no motor of a swimmer is reversed, an episode begins at an invented rate. A share of the
    episodes reverse one motor; the rest reverse from two to all of the motors that are turning.
  - **Stagger:** the first motor reverses at once and the others within 0.05 s.
  - **Spells:** each stays reversed for a spell of its own, mostly longer than 0.12 s (so that the whole passage of
    19.3 is seen) and in a share of cases from 0.05 to 0.11 s (so that changes overlap).
  - **Pauses:** separately, a motor that turns in the swimming sense stops now and then, and starts again.
- **The response.**
  - **Rising level:** a swimmer tumbles less while the level it meets is rising, against a memory of what it met
    over about the last second.
  - **Falling level:** a falling level does not make it tumble more.
  - It reads the toy's own level about its middle in each step (the cells it takes from, by their shares).
- **Swimmer 1's schedule.** Swimmer 1's motors follow a written schedule for 5 s (from 10 s, or from 0.5 s in the
  small make), so that the run shows each kind of change for certain:
  - one motor reversed;
  - two reversed;
  - all four reversed, staggered;
  - one motor stopped and started again;
  - a reversal shorter than the change of form takes.

  For 0.75 s before the schedule, no episode or pause of swimmer 1's own begins, so that each one under way has
  ended when it starts. Before that and after the schedule, swimmer 1 follows the same rules as every other swimmer.
- **Glucose.** A grid of cells 1 µm along the chamber and 5 µm through its depth (two layers). The level is the same
  through the depth: it evens out across 10 µm far faster than along the chamber, and the toy keeps it so. It starts
  dark: an even 1,000 µM with a gentle richer region (1,200 µM at its middle), so that the whole chamber stands in the
  top fifth of the legend's ramp. At each step, each swimmer takes glucose from the column of cells that holds its
  middle (1 µm by 1 µm, its own footprint), split evenly over the column's two cells, at a rate that saturates with the
  level, and never more than a cell holds. A swimmer crosses a column in about 0.04 s and takes about a third of it on
  the way: each pass leaves a paler track behind it. What it takes is what the cells lose, and the swimmer holds it. The
  level spreads between neighbouring cells by a closed explicit rule (no flux through the walls), far slower than
  glucose spreads in water, so that a track blurs by under 1 µm in 5 s. At glucose's real rate of spreading, a chamber
  this size would even out in seconds and nothing would show: the rates here are chosen so that what was eaten stays
  eaten and plain. Nothing enters or leaves: the medium's glucose plus what the swimmers hold is constant to rounding.
- **What one sees.** In the first seconds a paler track behind every swimmer, on a dark floor; by 5 s a network of
  tracks; by 15 s a mottled, emptying middle; by 30 s the middle eaten clear (75% of the glucose taken), and a dark
  margin left along the walls, where the wall rule keeps the swimmers' middles out. 32 swimmers each eating a 1 µm
  track at 20 to 30 µm a second cross about 800 µm² of a 2,240 µm² floor a second, so a track is crossed again within
  a few seconds: the tracks give way to the mottled middle, as said.

## Every invented number

| What | Value |
| --- | --- |
| Swimmers | 32 (4 in the small make) |
| The run | 30 s (6 s in the small make) |
| Saved rows of the swimmers and motors | every 1/128 s (each toy step) |
| Saved rows of the uptake, what each holds, the level each met, the glucose left | every 1/16 s |
| Saved rows of the glucose field | every 1/8 s (241 rows of 4,480 cells, 8.6 MB) |
| The chamber (the grid) | 56 by 40 by 10 µm, from (−28, −20, −5) µm; cells 1 by 1 by 5 µm: 56 by 40 by 2 |
| Where the swimmers swim | the upper half, between the middle plane and the lid |
| A swimmer's width | 1 µm |
| A swimmer's length | 1.9 to 2.6 µm, in eight lengths 0.1 µm apart, four swimmers of each (below) |
| Motors on a swimmer | 1 to 5, in the repeated pattern 4, 3, 5, 2, 4, 1, 3, 5, 2, 4, 3, 5, 4, 2, 3, 4 |
| Where a motor stands | on the rod's side, spread round it, along its middle eight tenths |
| How a motor's axis leans | 50° back from the rod's surface towards −x |
| A motor's rate | 90 to 130 turns a second, its own, either way |
| A swimmer's run speed | 20 to 30 µm a second, its own |
| Advance while tumbling | none |
| Turning while tumbling | about the upright, either way: 1.5 turns/s × the share reversed × 0.6 to 1.4 a tumble |
| Roll | 2.5 turns a second times its motors' net share turning the swimming way |
| Walls | within 5 µm (1.5 µm of lid and middle plane), until heading 10° away: 2 turns/s × (reach ÷ gap)², ≤ 0.8 rad |
| Wander of the heading | 0.35 rad over the square root of a second, along the chamber |
| Episodes of reversal | 1.1 a second while none is under way, before the response |
| Episodes that reverse one motor | 35 in 100 |
| Stagger of the motors reversed together | within 0.05 s |
| Spells reversed | 15 in 100 short, 0.05 to 0.11 s; the rest 0.13 s and more, 0.15 s more on average, at most 0.6 s |
| Pauses of a turning motor | 1 in 16 s; each 0.25 to 0.7 s |
| The response | memory 1 s; gain 10; episodes at least 0.2 of their own rate; the ratio's offset 200 µM |
| Glucose at the start | 1,000 µM, and a gentle richer region of 200 µM more at (12, 4) µm, falling off over 10 µm |
| Uptake | from its own 1 µm column; at most 450 amol a second, half that at 5,000 µM |
| Spreading | 0.1 µm² a second |
| Swimmer 1's schedule | 5 s from 10 s (0.5 s in the small make); none of its own episodes or pauses for 0.75 s before |
| Where the swimmers start | at least 7 µm from the side walls, 1.5 to 3.5 µm above the middle plane; rise ≤ 0.15 |
| How the motors stand round a rod | from a start of its own, motor k of m at (k + 0.15 to 0.85) / m of a turn |
| The spreading's step | every 1/16 s |
| A make is refused | where a swimmer's middle comes within 1 µm of a wall |
| The seed | 20261212 |

A µM is 0.001 amol in a µm³, so a cell of 1 by 1 by 5 µm holds 0.005 amol for each µM of its level.

**Why eight lengths.** The model draws at most four bodies of one form (one length and width) whole at once
(`WHOLE_SLOTS`, `src/bodies/rod_bacterium.js`); every other body of that form is drawn as its silhouette. With one
length, 28 of the 32 swimmers could never be drawn whole. Eight lengths of four swimmers each let every swimmer be drawn
whole where the screen asks for it, at the cost of eight layouts of the cell. The lengths are invented like everything
else; their number is chosen for the view.

## What it records

One run, `swimming`, from 0 to 30 s, three streams: `bodies` (every 1/128 s), `uptake` (every 1/16 s) and `medium`
(every 1/8 s), each of one segment. No row is masked but an exchange's first row, as the contract asks.

- **Entities.** `medium`; `swimmer-0` to `swimmer-31` ("Swimmer 1" to "Swimmer 32", type `example.swimmer`), each with
  its frame, moved by the pose track, and its declared capsule; and each swimmer's motors, `swimmer-b-motor-k` (type
  `example.motor`, `part_of` its swimmer), each with its frame, hung from its swimmer's frame by a phase on its mount.
- **Tracks.**
  - `swimmer-pose`: every swimmer's place and turn, linear and slerp.
  - One phase track for each motor, unwrapped, `phase_linear`, its `direction_words` counter-clockwise for a
    positive angle, seen from the far end of the motor's thread.
  - `motor-state`: each motor's state in the step that a row begins, held. Its words are counter-clockwise,
    clockwise, stopped.
  - `swimmer-state`: each swimmer's state, held. Its words are running, tumbling, slowed, standing.
  - `tumbling`: how many swimmers tumble, on the medium.
  - `level-met`: the level each swimmer met, `sampled_from` the field: the reader's own value at its place, every
    1/16 s.
  - `stock`: what each swimmer holds.
  - `glucose-left`: the glucose left in the whole medium.
- **The field and the exchange.**
  - `glucose`, a level on the grid, of 64-bit values, saved every 1/8 s and linear between saved times.
  - `uptake`, an exchange from it to each swimmer, positive `from_field`, every 1/16 s. Its row names each
    cell the swimmer took from since the row before, with the sum: 12 slots, since a swimmer moves at most 1.9 µm in
    1/16 s, so its column changes at most twice along x and twice along y (5 columns of 2 cells); a make that needs
    more is refused.
- **Events** (`events.json`) of swimmer 1 and its motors alone, each exact, on a saved row, and none breaking any
  track. Every swimmer's changes stand in its tracks: about a thousand events of all 32 would hide one another on a
  30 s timeline. A recording reduction (`events-of-one`) says so. The kinds:
  - `example.tumble_began`: a swimmer begins to tumble. It names the swimmer and the motors reversed then.
  - `example.motor_stopped` and `example.motor_started`.

  Events at one time are told apart by their `sequence`.
- **Body models.** One for each swimmer: kind `rod_bacterium`, taxon 83333, the capsule standing for the cell membrane.
  Each motor is a flagellum that leaves along +axis and stands on its mount. No state track is bound to the threads, so
  they wear the Scope view's own dress (a state's tone would colour them); `motor-state` stays in the run, on each
  motor's card and for charts. Three places show a recorded quantity where the visitor colours the picture by it:
  - the level met as the envelope's tint;
  - what the swimmer holds as the cytoplasm's level;
  - the motor's state as the thread's tint.

  The opening colours nothing, so each swimmer is drawn as the Scope view draws the cell.
- **Physical approximations**, each in the namespace `example`, each said to be invented, with its numbers as it ran:
  - the run-wide entry;
  - the motion (`example.law.runAndTumble@1`);
  - the walls (`example.law.turnFromWalls@1`);
  - the motors' switching (`example.kind.flagellarMotor@1`, `example.law.motorSwitching@1`);
  - the response (`example.law.levelResponse@1`);
  - swimmer 1's schedule (`example.law.writtenSchedule@1`);
  - the uptake (`example.operator.glucoseUptake@1`);
  - the spreading (`example.operator.slowSpreading@1`).

  Each says what it reads and sets. Two recording reductions say how often each stream is saved and whose events are
  saved.

## How it opens

The document of hints (`cells.presentation@3`) opens the run paused at its start, 0 s, with the chamber full and dark:
a visitor who presses play watches the tracks appear and the floor drain from the beginning, with nothing to scrub back
for. Swimmer 1's written schedule begins at 10 s; a visitor finds it by its events on the timeline. It opens on the
picture: the swimmers are what one sees first, over the glucose drawn as a floor.

- **What it sets:** `run_ids`, `time_s`, `camera_preset_id` ("Among the swimmers"), `centre_on` (swimmer 1, kept in
  the middle) and `fields` (the glucose, `drawn: ["volume", "slice"]`). It names no chart (below).
- **The slice** stands across z at the middle of the field's box (the view's rule; a hint cannot place it): the
  chamber's middle plane, under the swimmers, who swim in the upper half. The volume over it is faint at the view's
  default opacity (2 over the grid's diagonal, about 2.9e-5 per nm: about 25% opaque through the 10 µm depth).
- **What it leaves out:**
  - `select`: no part's card is opened; a press on any swimmer or motor opens its card;
  - `trails_of`: the hints can ask only for the trails of every body of a type (each swimmer's own standing out), and
    32 swimmers' trails cover the chamber with lines; the trails are one choice away;
  - `exchange`: its marks are cells drawn solid, and a hint cannot ask for a stretch of time, so over the viewer's
    default stretch (the whole run so far), and even over the last quarter second, the marks of 32 swimmers stand in
    front of the swimmers; "What moved" on the card offers it;
  - `colour_by`: colouring by the level met makes each envelope opaque and hides the cell inside.
- **What the hints cannot say:** that a chart is offered but not opened. A chart named is opened on the workbench (on a
  phone's window it waits there), and the workbench with even one chart covers a third of a 1440 by 900 window, so the
  document names none. These are one choice away in the workbench's "Add a chart…": the glucose left in the chamber,
  swimmer 1's motors as turns a second (`worked: turns`: a reversal negative, a stop naught), swimmer 1's level met
  and what it holds, and how many swimmers tumble.

**Camera presets**, all in the world's frame:

- "Among the swimmers": the opening, 16 µm from swimmer 1 (so that it is drawn at the level `near`), above it and
  leaning out to the side away from the chamber's middle, looking down on it with the coloured floor under and around
  it;
- "The whole chamber, from above";
- "Close on a swimmer", where its interior and its threads show;
- "At a motor", close enough for the machine at a thread's foot.

With swimmer 1 kept in the middle, each preset is a direction and a distance about it (section 18.1), so the camera
follows it as it swims. A preset in a swimmer's own frame would follow it too, but would roll and tumble with it.

## What its test holds

`tests/demo_swimmers.test.mjs`, on the small make:

- two makes give the same bytes;
- the packager, the tools' validator and the reader's whole check all find it sound;
- the site's staging would take it: marked public, a licence, level play, and only files the whole check reads;
- conservation:
  - the medium's glucose plus what the swimmers hold is constant to rounding;
  - each row of the exchange is what the stocks gained;
  - the glucose left is the saved field's sum;
- it starts dark and is eaten: every cell at the start in the top fifth of the run's range, and the most-fed cell has
  lost more than half by the end of the small make;
- every stopped interval holds identical angles;
- the sense read by the flagella's own reader (`senseRuns`, `senseAt`, through the view's `BodyScene.readMotors`)
  agrees with the toy's recorded state at every saved interval of every motor; planted, every angle written the other
  way round (every motor read as reversed) is caught;
- the motion follows the one rule at every interval:
  - runs along the axis only with every motor turning the swimming way;
  - tumbles in place with any reversed;
  - slowed by the share turning;
  - still with all stopped;
- the bundle's end (`sideOf`) is behind each running swimmer;
- the schedule's cases are there: one reversed, some, all, a stop and a start, spells longer and shorter than 0.12 s;
- the manifest's words say invented, not a result, not the engine's, and name no piece of the engine's namespace.

## Fields with depth

Five more packages, made by the same tool for another world each. They are demonstrations of the viewer's ways to
read a field in three dimensions: drawn as a volume with whole cells in it, as a slice, or as a level surface. The
chamber above has two layers through its depth, so a field's depth cannot be judged on it. Each package below has a
box at least 16 cells deep along every axis, in cells of 1 µm (2 µm in the wide tank and the gradient). The rules of
the swimmers' chamber hold for each, by the same words: every number invented and said to be (in the wide tank and the
gradient, all but the rate their glucose spreads at, a textbook figure, said to be so), not a run of Cells' engine and
not a result, and standing in for no other run or study.

    python3 -I tools/make_demo_patch.py FOLDER       [--small]   # FOLDER/demo-patch:     two fields, 12 swimmers
    python3 -I tools/make_demo_full_tank.py FOLDER   [--small]   # FOLDER/demo-full-tank: a tank that starts full, 28
    python3 -I tools/make_demo_long_box.py FOLDER    [--small]   # FOLDER/demo-long-box:  a long box, 32
    python3 -I tools/make_demo_wide_tank.py FOLDER   [--small]   # FOLDER/demo-wide-tank: spreading as in water, 32
    python3 -I tools/make_demo_gradient.py FOLDER    [--small]   # FOLDER/demo-gradient:  climbing a held ramp, 32

Each of these small makers sets the one tool (`tools/make_demo_swimmers.py`) for its world (`use`, from `WORLDS`) and
makes one package, as the site's list asks of a maker. There is no second copy of the tool's code. With `--small`,
each writes 4 swimmers for 6 s, for the test. The swimmers' chamber is made as before, byte for byte.

### What they share

They share every rule of the swimmers' chamber: the motors, the episodes, the spells, the pauses, the response, swimmer
1's schedule, the bodies and their models, the events of swimmer 1 alone, and the exchange. These are changed:

- **Motion in a box.** A tumble turns the swimmer about an axis across its length, chosen as the tumble begins, and
  not about an upright. The heading's wander turns it about an axis across its length that is new at each step. So the
  swimmers go any way, up and down as well as along.
- **The walls.** Within the walls' reach, a swimmer that does not head away from a wall by 10° is turned towards the
  way out of every wall in reach (a corner's walls together), about the line across both. The turn follows the
  chamber's law (a rate at the reach's edge, times the square of the reach over the gap), at each world's own numbers.
- **The uptake's cells.** A swimmer takes from the eight cells whose middles are nearest its own middle, each by its
  share as a level is interpolated between them. It takes at a rate that saturates with the level at its middle, and
  never more than a cell holds. The tracks' width, about 2 µm, is this rule's. In the first make of the patch, a track
  one cell wide filled back in within seconds and barely showed.
- **The response** reads the same interpolated level at its middle.
- **Saved fields.** The fields' values are saved in 32 bits. Each is the toy's 64-bit level rounded once. A saved
  field's sum therefore keeps its books to that rounding, a few parts in a hundred million. The toy's own sums (the
  glucose left, what each swimmer holds) keep them to the rounding of 64 bits. The level each swimmer met is read from
  the saved values.
- **The exchange** has 32 slots in the patch and the tank, 24 in the long box (the most its make needs) and 27 in the
  wide tank and the gradient, since in 1/16 s a swimmer's eight cells can move on along every axis. A make that needs
  more is refused.
- **The opening.** Each opens paused at 0 s on the whole box, its glucose drawn as a volume (`drawn: ["volume"]`), and
  nothing kept in the middle. The presets are "The whole box", "From the side" and "From above".
- **What is saved.** The swimmers and their motors every 1/128 s; the uptake, what each swimmer holds and the level it
  met every 1/16 s; the fields every 1/4 s (1/2 s in the long box and the gradient, 1 s in the wide tank).

### The patch: two fields

A box 48 by 32 by 24 µm in cells of 1 µm. The glucose starts as one rounded patch, high within 7 µm of a point away
from the walls and near nothing elsewhere. Twelve swimmers run and tumble through it.

- Four start 11 µm from the patch's middle, heading straight for it, so the first seconds already show tracks across
  it. The other eight start anywhere outside it.
- What they take hollows it in tracks. By 30 s it is plainly smaller and hollowed but not gone: 43% of the box's
  glucose is taken, and the cells above half the patch's peak fall from 1,472 to about 430.
- **A second field, the product.** Of what a swimmer takes from a cell, it gives off three tenths into the same cell,
  and holds the rest.
- **The product's breakdown.** The product spreads more slowly than the glucose. It also breaks down in the medium,
  each cell's level of it falling by e in 8 s.
  - **Why:** slower spreading alone left it one haze over the patch by 30 s, because the wakes lie over one another.
    With the breakdown, the recent wakes stand out and the old ones fade.
  - **The books:** what breaks down is counted in its own track ("Product broken down"). So what the swimmers gave
    off is what the medium holds and what broke down.
- Each field has its own unit (µM), title and range, its own level met by each swimmer (`level-met`, `product-met`,
  each `sampled_from` its field), and its own exchange. `uptake` is positive `from_field`; `release` is positive
  `to_field`.

### The full tank

The same box, its glucose 1,200 µM everywhere at the start, so that drawn as a cloud it hides the bodies. Only what the
swimmers eat tells one place from another.

- **The swimmers.** Twenty-eight start about the middle and spread through the whole depth within seconds.
  - **Uptake** is gentler than in the patch: a single pass takes about three tenths of a cell's start. Measured on
    stretches only one swimmer passed by 2 s, the median is 0.29 (from 0.17 to 0.40 between the tenth and ninetieth
    centiles).
  - **The largest loss** anywhere at 30 s is the whole cell, 3.4 times that. So on a scale locked for the whole run, a
    single early track stands at about three tenths of it and is seen.
- **The walls.** Their reach is 3 µm and they turn hard (30 turns a second at the reach's edge), and episodes come
  twice a second. With the 5 µm reach of the chamber, the swimmers spent their time in a shell under the walls, which
  drawn from outside reads as a box-shaped haze about a quieter middle. Here they spend it through the whole depth.
- **By 30 s:** tracks cross from about 5 s, and 24% of the glucose is eaten.
  - The mean loss is about 0.4 everywhere from 4 µm inside the walls to the middle, and the busiest 6 µm block has
    lost 57%.
  - The corners are left nearly as they were: each corner's 4 µm cube has lost 3% or less on average, though a track
    clips the edge of one or two of them (the most any of their cells lost is three quarters).

### The long box

A box 240 by 24 by 24 µm, in cells of 1 µm (138,240 cells). At the start the glucose falls steeply 20 µm from the
−x end: 1,000 µM above it and 5 µM below. Thirty-two swimmers start in the 25 µm just past the fall and use the
glucose up as they go. The edge of what they have eaten, where the level rises steeply to the full part, moves along
the box as the run plays.

- **Where the edge stands.** The mean over each cross-section first passes 850 µM at about −90 µm at the start, −60
  µm at 10 s, −40 µm at 20 s and 0 µm at 30 s: about 90 µm in 30 s.
- **Behind the edge** the glucose is eaten in crossing tracks, to about half its start on average. It is not cleared,
  so the edge is a mottled part meeting a full one.
- **Why its own rules.** With the rules of the patch, the swimmers spread along the whole box within seconds and ate
  all of it a little, so the steep part softened where it stood. Four rules of this world alone keep them together
  where they eat, so that few run far ahead into the full part:
  - a falling level makes a swimmer reverse more often, up to 5 times its own rate;
  - its memory is 0.5 s;
  - its heading wanders more (1 rad over the square root of a second);
  - episodes come twice a second.
- **Weight.** The field is saved every 1/2 s, since every 1/4 s would add 34 MB. The packed package weighs about 55 MB
  in all:
  - the glucose field, 39.7 MB: level 0 is 33.7 MB, and the packager's coarser levels 4.7 MB (with 1.2 MB of their
    masks), since the box is longer than one brick of 64 cells;
  - the swimmers and their motors, about 10 MB;
  - the exchange, 4.4 MB.

### The wide tank: spreading as in water

In the three above, the glucose spreads thousands of times more slowly than a sugar does in water, which is what leaves
tracks standing. Here it spreads as glucose does in water, 600 µm² a second, a textbook figure: the only number of
these demonstrations not invented, and said to be so in its parameter's source, the run-wide words and the
description.

- **The box.** 384 by 96 by 48 µm, in cells of 2 µm (192 by 48 by 24: 221,184 cells), sealed. At this rate the loss
  reaches about 270 µm (√(4Dt)) in 30 s.
  - A box of 256 by 128 by 64 µm, tried first, let the far end lose 7% while the group lost 16%.
  - This one is long enough for its far end to lose little, and narrow enough to be saved every second within about
    60 MB.
- **The swimmers.** Thirty-two start in a ball of 16 µm radius about x = −150 µm, near the −x end. Short runs, a
  wandering heading and a weak response (gain 1) keep them a loose group: by 30 s they stand from x = −186 to −46 µm.
  They eat strongly: at most 400 amol a second each, half that at 300 µM.
- **By 30 s:**
  - The largest loss anywhere is 0.32 of the start, and the cells that hold a swimmer have lost 0.28 on average.
  - The last 16 µm at the −x end lost 0.30, and the far end 0.022.
  - The fall along the box is above half its depth over 84 µm at 5 s, 110 µm at 15 s and 148 µm at 30 s. Across the
    box (96 µm) it evens out within seconds.
- **No track is left.** No cell differs from the mean of its six neighbours by more than 0.4 µM (0.08 µM at 30 s), in
  a fall 316 µM deep. A single swimmer's eating is seen only in the exchange's rows.
- **How it is stepped.** An explicit step at 2 µm would have to be under 1.1 ms. Instead, the field is kept in the
  grid's own modes of its spreading law (between neighbouring cells, closed at the walls): a cosine along each axis,
  each mode decaying exactly at its own rate.
  - Every 1/16 s, what the swimmers took since is added to the modes, and each mode decays over that time.
  - A mode that decays faster than 30 times a second is dropped as it arises. It would fall by e within 1/30 s and be
    gone long before the next saved row. 472 modes of 221,184 are kept: up to the 27th cosine along the box, the 6th
    across it and the 3rd through its depth, about 14 µm of detail along the box.
  - On a small grid with every mode kept, this matches the explicit spreading to 1e-4 µM (a check done once, outside
    the test).
- **The books.** The first mode is the whole box's glucose, and only what is taken changes it.
  - What the medium holds plus what the swimmers hold is the start to 3 parts in 10¹⁴.
  - The saved 32-bit field's sum is the toy's to 1 part in 10¹⁰.
- **Saved rows.** The field is saved every 1 s, since it changes smoothly, and is blended linearly between saved rows.
- **Weight.** 48.3 MB of arrays in all:
  - the glucose at level 0, 27.4 MB;
  - the packager's coarser levels, 3.9 MB, with 1 MB of their masks;
  - the swimmers and their motors, about 10.6 MB;
  - the exchange, 5 MB.

| What | The wide tank |
| --- | --- |
| Swimmers | 32 (4 in the small make) |
| The run | 30 s (6 s in the small make) |
| The box (the grid) | 384 by 96 by 48 µm from (−192, −48, −24) µm; cells 2 µm along every axis: 192 by 48 by 24 |
| Glucose at the start | 1,000 µM everywhere |
| Spreading | 600 µm² a second: a textbook figure for glucose in water, **the one number not invented** |
| Modes kept | those that decay at most 30 times a second (472); the faster ones, which fall by e within 1/30 s, are dropped as they arise |
| Folds of what is taken into the modes | every 1/16 s |
| Uptake | at most 400 amol a second; half that at 300 µM; from the eight nearest cells by their shares |
| Where the swimmers start | within 16 µm of (−150, 0, 0) µm |
| Heading at the start | any way |
| Episodes of reversal | 3 a second while none is under way, before the response |
| Wander of the heading | 2 rad over the square root of a second, about an axis across the swimmer |
| The response | memory 1 s; gain 1; at least 0.2 of their own rate; the ratio's offset 50 µM |
| Walls | within 5 µm, until heading 10° away: 2 turns/s × (reach ÷ gap)², ≤ 0.8 rad a step |
| Saved rows of the field | every 1 s (31 rows of 221,184 cells in 32 bits, 27.4 MB at level 0) |
| The exchange's slots | 27 |
| The seed | 20261212 |

### The gradient: climbing a ramp the ends hold

The textbook setting of bacterial chemotaxis: a level that rises smoothly from one end of a box to the other, and
swimmers that climb it and gather at the high end.

- **The box.** 192 by 64 by 64 µm, in cells of 2 µm (96 by 32 by 32: 98,304 cells), closed at its four side walls.
- **The ramp.** At the start the glucose rises in a straight ramp, on the grid's own cells, from nothing at the −x face
  to 1,000 µM at the +x face. So the low end of the box is truly empty, and the level a swimmer meets rises in
  proportion to how far along the box it is.
  - The first saved row runs from 5.2 µM to 994.8 µM (the cells' middles next to the two faces), and half the box is
    at least half its most.
- **The ends held.** The two end faces are held at those levels: a sink at nothing at −x, and a source at the most at
  +x, as the ends of such a chamber are held on a bench. Left to itself the ramp stays as it is. Spreading as glucose
  does in water, an unheld ramp would flatten within the run.
- **The swimmers.**
  - Thirty-two start spread through the low half (x from −92 to 0 µm, at least 4 µm from the side walls).
  - A swimmer's runs are longer while the level it meets is rising, as the textbook has it. Its episodes come at as
    little as 0.2 of their own rate then, and at up to 5 times their rate while the level falls, against a memory of
    the last half second.
  - A swimmer reads the level as it stood at the last fold (below), before what it took since. Read otherwise, its own
    last takings, held cell by cell until the fold, would seem a falling level and stop it climbing; at this rate of
    spreading they are gone within milliseconds.
  - A swimmer where there is next to nothing takes next to nothing: at the low end it takes little until it has
    climbed.
- **By 20 s most are in the high third**, where they stay as a loose crowd.

  | Time | In the high third (x > 32 µm) | Middle swimmer's x |
  | --- | --- | --- |
  | 10 s | 0.59 | 55 µm |
  | 20 s | 0.88 | 66 µm |
  | 30 s | 0.81 | 71 µm |

- **What their eating does.** It lowers the level in one broad sag rather than a pocket, since at this rate the loss
  reaches the whole box within seconds, and the source face holds the level beside the crowd.
  - The cross-section's mean falls most at about x = 37 µm, just below the crowd: by 139 µM, 0.20 of the ramp there.
    The largest single cell in the high third has fallen 0.22.
  - Where the crowd sits (x 60 to 90 µm), the fall is 0.06 to 0.15 of the ramp, on the steepened approach to the
    source.
  - No cell differs from the mean of its six neighbours by more than 0.53 µM, so no single swimmer's track can be
    told; one swimmer's eating is seen in the exchange's rows.
- **How it is stepped.** The field is the ramp plus the grid's own modes about it: a sine along the box, naught at the
  two held faces, and a cosine across it. Each mode decays exactly at its own rate.
  - Every 1/64 s what the swimmers took since is added to the modes, and each mode decays over that time. Then what a
    swimmer takes between two folds is a small share of what its cells hold.
  - Every mode along the box alone is kept (96), since only these hold glucose in all and pass it through the faces.
    Of the others, those that decay faster than 30 times a second are dropped as they arise: 276 modes of 98,304 are
    kept.
  - On a small grid with every mode kept, this matches an explicit stepping of the same law, with the faces held, to
    3e-3 µM, and what passes each face to 1e-6 (a check done once, outside the test).
- **The books.** What passes each face is counted from each mode's exact decay, in two tracks on the medium: "Glucose
  in through the high end" and "Glucose out through the low end".
  - At 30 s: 682,823 amol came in, 294,753 went out, and the swimmers took 455,690, of a start of 393,216 and 325,595
    left.
  - What is left plus what was taken, less what came in and plus what went out, is the start to 4 parts in 10¹⁵.
  - The saved 32-bit field's sum is the toy's to 3 parts in 10¹⁰.
- **Saved rows.** The field is saved every 1/2 s and blended linearly between saved rows.
- **Weight.** 43.8 MB of arrays in all:
  - the glucose at level 0, 24.0 MB;
  - the packager's level 2 (48 by 16 by 16), 3.0 MB, with 0.75 MB of its mask, and a smaller level 4;
  - the swimmers and their motors, about 10.6 MB;
  - the exchange, 5.0 MB.

| What | The gradient |
| --- | --- |
| Swimmers | 32 (4 in the small make) |
| The run | 30 s (6 s in the small make) |
| The box (the grid) | 192 by 64 by 64 µm from (−96, −32, −32) µm; cells 2 µm along every axis: 96 by 32 by 32 |
| Glucose at the start | a straight ramp on the cells, from 0 at the −x face to 1,000 µM at the +x face |
| The ends | the −x face held at 0 (a sink), the +x face at 1,000 µM (a source), as on a bench; the side walls closed |
| Spreading | 600 µm² a second: a textbook figure for glucose in water, **the one number not invented** |
| Modes kept | every mode along the box (96), and of the others those that decay at most 30 times a second (276 in all); the faster ones, which fall by e within 1/30 s, are dropped as they arise |
| Folds of what is taken into the modes | every 1/64 s |
| What a swimmer reads | the level as spread at the last fold, before what it took since |
| Uptake | at most 800 amol a second; half that at 300 µM; from the eight nearest cells by their shares; next to nothing where there is next to nothing |
| Where the swimmers start | x from −92 to 0 µm (the low half), at least 4 µm from the side walls |
| Heading at the start | any way |
| The response | memory 0.5 s; gain 10; at least 0.2 of their own rate while rising; up to 5 times it while falling; the ratio's offset 50 µM |
| Episodes of reversal | 1.1 a second while none is under way, before the response |
| Wander of the heading | 0.35 rad over the square root of a second, about an axis across the swimmer |
| Walls | within 5 µm, until heading 10° away: 2 turns/s × (reach ÷ gap)², ≤ 0.8 rad a step |
| Saved rows of the field | every 1/2 s (61 rows of 98,304 cells in 32 bits, 24.0 MB at level 0) |
| The exchange's slots | 27 |
| The seed | 20261212 |

### Every invented number of the patch, the full tank and the long box

(The wide tank's and the gradient's are in their own tables, above.)

Each is invented. Where a row gives one value, it is each world's; otherwise the patch, the tank and the long box, in
that order. Every number not here is the swimmers' chamber's (above).

| What | The patch · the tank · the long box |
| --- | --- |
| Swimmers | 12 · 28 · 32 (4 in each small make) |
| The run | 30 s (6 s in each small make) |
| The box (the grid) | 48 by 32 by 24 µm from (−24, −16, −12) µm · the same · 240 by 24 by 24 µm from (−120, −12, −12) µm |
| Cells | 1 µm along every axis: 36,864 · 36,864 · 138,240 |
| Fields | glucose and the product · glucose · glucose, each in µM |
| Glucose at the start | 5 µM, and 1,000 µM more within 7 µm of (6, 2, 0) µm, the edge 1.5 µm wide (a logistic in the distance) · 1,200 µM everywhere · 5 µM, and 1,000 µM more past x = −100 µm, rising over 4 µm (a logistic in x) |
| The product | nothing at the start; 3 tenths of what a swimmer takes from a cell, given off into it; spreads at 0.01 µm² a second; breaks down by e in 8 s · none · none |
| Uptake | at most 50 · 20 · 200 amol a second; half that at 300 µM; from the eight nearest cells by their shares |
| A single pass | about three tenths of a cell's start (the tank's: median 0.29) |
| Spreading of the glucose | 0.02 µm² a second, every 1/8 s |
| Where the swimmers start | 4 at 11 µm from the patch's middle heading for it, the others anywhere at least 4 µm from every wall and farther than 10 µm from it · anywhere at least 8 µm from every wall · x from −100 to −75 µm, at least 2.5 µm from the other walls |
| Heading at the start | any way |
| Walls | within 5 · 3 · 5 µm, until heading 10° away: 2 · 30 · 2 turns/s × (reach ÷ gap)², ≤ 0.8 rad a step |
| Episodes of reversal | 1.1 · 2 · 2 a second while none is under way, before the response |
| The response | memory 1 · 1 · 0.5 s; gain 10; at least 0.2 of their own rate; the ratio's offset 50 · 50 · 20 µM; a falling level does not raise it · the same · raises it up to 5 times |
| Wander of the heading | 0.35 · 0.35 · 1 rad over the square root of a second, about an axis across the swimmer |
| Saved rows of each field | every 1/4 s (121 rows, 17.8 MB each) · the same (one field) · every 1/2 s (61 rows, 33.7 MB at level 0) |
| The exchange's slots | 32 · 32 · 24 |
| The seed | 20261212 |

### What their test holds

Rows of `tests/demo_swimmers.test.mjs`, one for each world, on its small make:

- the maker writes one package into a folder of its own;
- the packager, the tools' validator and the reader's whole check find it sound with no problem and no note, and the
  site's staging would take it;
- it opens at 0 s on the glucose drawn as a volume, with nothing kept in the middle;
- each field has its unit, its title and its own range;
- the level each swimmer met of each field is the saved field's value in the cell that holds its middle, at every
  saved time of the field;
- the books:
  - the glucose the medium has plus what the swimmers hold is the start, to the rounding of 64 bits;
  - each saved field's sum is the toy's own to the rounding of 32 bits;
  - each row of each exchange is what the swimmers' totals gained;
  - in the patch, what the swimmers gave off is what the medium holds and what broke down, and the product starts at
    nothing;
- the words say invented, every piece is in the namespace `example`, and every parameter's source says invented but
  the wide tank's and the gradient's rate of spreading, whose source says it is a textbook figure, not invented;
- in the gradient, the box's glucose plus what the swimmers hold, less what came in through the high end and plus what
  went out through the low, is the start, to the rounding of 64 bits, and glucose both came in and went out.
