# A demonstration package: 32 swimmers in a glucose field, invented numbers

Designed on 12 December 2026 on the branch `visualizer-demo-swimmers`, made from `visualizer-flagella-1` at `2eede85cc`,
before the code. The owner asked that day for "a simulated 32 e. Coli swimmer demo" "that shows the glucose field and
it's depletion as well, simulated made up numbers", to see the viewer's whole picture working once the flagella of
section 19 of `VIEWER_AND_PACKAGER.md` were built, and then for every swimmer to be drawn as the Scope view's full cell,
"as realistic as possible".

## What it is, and what it is not

One replay package, written by a tool of the viewer's (`tools/make_demo_swimmers.py`), of 32 rod-shaped swimmers that
run and tumble in a box of medium whose glucose they take up. Each swimmer has one to five motors that turn, stop, start
and reverse one by one. Each swimmer is drawn with the viewer's model of a rod-shaped bacterium at the sizes of its file
for E. coli (taxon 83333), so the Scope view's whole cell is drawn, with each thread's form and the bundle following
its motor's recorded turning (section 19).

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
  - **Tumbling:** while any of its motors turns the other way, it tumbles. It turns about an axis across its length,
    chosen at the tumble's start, faster the more of its motors are reversed. It does not advance.
  - **Slowed:** while none of its motors is reversed and some stand still, it runs at its speed times the share of its
    motors turning.
  - **Standing:** while all its motors stand still, it does not move.
  - **Roll:** it rolls about its long axis against its motors' net turning, at most a fortieth of a turn a row.
  - **Wander:** while it moves and does not tumble, its heading wanders a little.
  - Every swimmer's mounts lean back (towards −x), so a swimmer that does not move (tumbling or standing) keeps its
    bundle behind it (19.4).
- **Walls.** The swimmers stay inside the grid by an invented rule. Within 7 µm of a wall, a swimmer that is moving
  and heads into the wall is turned away from it: 1.2 turns a second at 7 µm, more in proportion nearer, at most
  0.5 rad a step. The tool refuses a make in which a swimmer's middle comes within 1 µm of a wall. There is no periodic
  wrap.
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
  - It reads the toy's own level about its middle in each step (the 2 by 2 by 2 cells nearest it, by their shares).
- **Swimmer 1's schedule.** Swimmer 1's motors follow a written schedule for 5 s (from 10 s, or from 0.5 s in the
  small make), so that the opening shows each kind of change for certain:
  - one motor reversed;
  - two reversed;
  - all four reversed, staggered;
  - one motor stopped and started again;
  - a reversal shorter than the change of form takes.

  For 0.75 s before the schedule, no episode or pause of swimmer 1's own begins, so that each one under way has
  ended when it starts. Before that and after the schedule, swimmer 1 follows the same rules as every other swimmer.
- **Glucose.** A grid of cells of 2 µm. At each step, each swimmer takes glucose from the 2 by 2 by 2 cells nearest
  its middle, each by its share (straight between the cells' middles along each axis), at a rate that saturates with
  the level, and never more than a cell holds. What it takes is what the cells lose, and the swimmer holds it. The
  level spreads between neighbouring cells by a closed explicit rule (no flux through the walls), far slower than
  glucose spreads in water. At glucose's real rate of spreading, a box this size would even out
  in seconds and no hollow would show: the rate here is chosen so that hollows stay where swimmers have been, and the
  uptake is exaggerated so that they are plain within the run. Nothing enters or leaves: the medium's glucose plus
  what the swimmers hold is constant to rounding.

## Every invented number

| What | Value |
| --- | --- |
| Swimmers | 32 (4 in the small make) |
| The run | 30 s (6 s in the small make) |
| Saved rows of the swimmers and motors | every 1/128 s (each toy step) |
| Saved rows of the uptake, what each holds, the level each met, the glucose left | every 1/16 s |
| Saved rows of the glucose field | every 1/4 s |
| The box (the grid) | 56 by 40 by 28 µm, from (−28, −20, −14) µm; cells of 2 µm: 28 by 20 by 14 |
| A swimmer's width | 1 µm |
| A swimmer's length | 1.9 to 2.6 µm, in eight lengths 0.1 µm apart, four swimmers of each (below) |
| Motors on a swimmer | 1 to 5, in the repeated pattern 4, 3, 5, 2, 4, 1, 3, 5, 2, 4, 3, 5, 4, 2, 3, 4 |
| Where a motor stands | on the rod's side, spread round it, along its middle eight tenths |
| How a motor's axis leans | 50° back from the rod's surface towards −x |
| A motor's rate | 90 to 130 turns a second, its own, either way |
| A swimmer's run speed | 20 to 30 µm a second, its own |
| Advance while tumbling | none |
| Turning while tumbling | 1.5 turns a second times the share of its motors reversed, times 0.6 to 1.4 for each tumble |
| Roll | 2.5 turns a second times its motors' net share turning the swimming way |
| Walls | turned away within 7 µm: 1.2 turns a second there, times 7 µm over the gap nearer, at most 0.5 rad a step |
| Wander of the heading | 0.35 rad over the square root of a second |
| Episodes of reversal | 1.1 a second while none is under way, before the response |
| Episodes that reverse one motor | 35 in 100 |
| Stagger of the motors reversed together | within 0.05 s |
| Spells reversed | 15 in 100 short, 0.05 to 0.11 s; the rest 0.13 s and more, 0.15 s more on average, at most 0.6 s |
| Pauses of a turning motor | 1 in 16 s; each 0.25 to 0.7 s |
| The response | memory 1 s; gain 5; episodes at least 0.2 of their own rate; the ratio's offset 200 µM |
| Glucose at the start | 1,000 µM, and a rich region of 700 µM more at (12, 6, 0) µm, falling off over 8 µm |
| Uptake | at most 90 amol a second, half that at 2,000 µM |
| Spreading | 0.8 µm² a second |
| Swimmer 1's schedule | 5 s from 10 s (0.5 s in the small make); none of its own episodes or pauses for 0.75 s before |
| Where the swimmers start | anywhere at least 9 µm inside the walls, each heading anywhere, rolled anyhow |
| How the motors stand round a rod | from a start of its own, motor k of m at (k + 0.15 to 0.85) / m of a turn |
| The spreading's step | every 1/16 s |
| A make is refused | where a swimmer's middle comes within 1 µm of a wall |
| The seed | 20261212 |

A µM is 0.001 amol in a µm³, so a cell of 2 µm holds 0.008 amol for each µM of its level.

**Why eight lengths.** The model draws at most four bodies of one form (one length and width) whole at once
(`WHOLE_SLOTS`, `src/bodies/rod_bacterium.js`); every other body of that form is drawn as its silhouette. With one
length, 28 of the 32 swimmers could never be drawn whole. Eight lengths of four swimmers each let every swimmer be drawn
whole where the screen asks for it, at the cost of eight layouts of the cell. The lengths are invented like everything
else; their number is chosen for the view.

## What it records

One run, `swimming`, from 0 to 30 s, three streams: `bodies` (every 1/128 s), `uptake` (every 1/16 s) and `medium`
(every 1/4 s), each of one segment. No row is masked but an exchange's first row, as the contract asks.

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
  - `glucose`, a level on the grid, of 64-bit values, saved every 1/4 s and linear between saved times.
  - `uptake`, an exchange from it to each swimmer, positive `from_field`, every 1/16 s. Its row names each
    cell the swimmer took from since the row before, with the sum: 27 slots, since a swimmer moves less than a cell in
    1/16 s, so its 2 by 2 by 2 cells move by at most one along each axis.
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

The document of hints (`cells.presentation@3`) opens the run paused 0.47 s into swimmer 1's schedule. Its first motor
reversal is due a few rows later. The opening shows:

- the glucose seen through as a volume;
- every swimmer's trail, swimmer 1's standing out;
- swimmer 1 kept in the middle and its card open.

What each swimmer took is not opened, and is one choice away on the card ("What moved"). Its marks are cells of
2 µm, drawn solid, and a hint cannot ask for a stretch of time: over the viewer's default stretch (the whole run so
far), and even over the last quarter second, the marks of 32 swimmers stand in front of the swimmers they are of.

**Charts:**

- swimmer 1's motors, as turns a second (the viewer works them out, `worked: turns`): a reversal is negative, a stop
  is naught;
- swimmer 1, the level it met and what it holds (`rows`);
- the medium, the glucose left and how many swimmers tumble (`rows`).

**Camera presets**, all in the world's frame:

- "Among the swimmers": the opening, 16 µm from swimmer 1 (so that it is drawn at the level `near`), on the side
  away from the box's middle, so that the box lies behind it;
- "The whole box";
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
