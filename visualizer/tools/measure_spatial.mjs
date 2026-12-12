#!/usr/bin/env node
// Measures the spatial replay's view on Milestone 0's package, the engine's real run (tests/engine-packages/m0-free-rotor),
// on this machine, as docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md (section 6) asks: the time to the first picture,
// the time of a seek that needs a fetch and of one that does not, the frame time while playing, and the memory held
// after many seeks, each repeated to give a median and a spread. It is not a check: it holds no bound, passes and fails
// nothing, and tools/check_all.mjs does not run it. It prints one JSON object, and writes it to FILE where --out names one.
//
//   node tools/measure_spatial.mjs [--out FILE] [--repeats N] [--seeks N] [--fixture NAME [--runs N]] [--body ID [--finest]]
//                                  [--compare ID [--space one]] [--own NAME] [--field WORDS [--grid]] [--outline]
//
// --repeats: openings, rounds of seeks and plays of each kind (5 unless given, at least 3); --seeks: seeks a round (40).
// --fixture: measure a conformance fixture, whose numbers are invented (tools/make_replay_fixtures.py), in place of the
// committed run: it is written and packed here; --runs keeps the first N of its runs, so that one arm is drawn in
// place of two. --body: the body model its runs' bodies are drawn with (`body=` in the address; decision 15), so that
// the first picture, the seeks and the plays are measured with the model drawn, at the level of detail the opening
// view shows (`--body shapes`: the runs' own recorded shapes, where the package would open drawn by its model);
// --finest holds every arm's model at its finest level for the seeks and the plays, in that same view, so
// that the most a model costs is measured with every arm's in the picture (the page itself shows that level only
// from nearer). --near ENTITY: after the openings, ENTITY (a body a model draws) kept in the middle and the camera
// brought as near it as the camera's rig lets (half a unit of the picture asked, as the check's row 9 of the bodies
// asks; the rig holds it at its least distance, which the result's camera_distance says), so that the seeks and the
// plays are measured near one body, each body at the level of detail its own size asks for; --far FACTOR: after the
// openings, the camera FACTOR times as far from where the opening put it (the check's row 9 of the bodies takes 4), so
// that they are measured far from every body; --motor BODY[:PART]: after the openings, once the machine at a turning
// part's foot is drawn (src/bodies/rod_bacterium.js, the level `motor`), the camera brought to the machine at that part's
// foot of that body (by their numbers in the model; part 0 unless given) as the check's own rows bring it
// (tools/lib/spatial_bodies_rows.mjs, bringToMotor), so that they are measured with the camera at a machine. Wherever a model is
// drawn (asked for, or as the package opens), what it draws is read at the opening and near; and each play with its
// cost also counts each frame's draw calls and triangles as the renderer counts them, and the bodies drawn whole. --compare: the comparison the package states that is shown (`compare=` in the address; revision 2.0,
// step 2, docs/spatial_replay_v2/COMPARISONS.md), and --space one its two arms drawn in one space (`space=one`), so
// that an overlay is measured with both arms in one scene; where the comparison is a sweep, the card's chart of the
// sweep is measured too: its marks placed for a time of the playhead (`move`), with nothing left to read. --own: one of
// the view's own bench packages in place of a fixture (tools/lib/spatial_test_packages.py: field-many, 2,000 bodies in
// a field given by a rule; invented numbers). --field: a field the runs give by a rule, shown as the address's `field=`
// words say (revision 2.0, step 3: "level" a slice of the field "level", "level;drawn=level" its level surface alone),
// so that the first picture, the seeks and the plays are measured with it drawn. --packed: a play package already packed,
// served as it is from its folder (whose name is the package's), with nothing written or packed here: the fixture
// `populations` at a size its maker's option --members writes (2,000 to 2^19 members), packed once beside it.
// --population: what a population's drawing costs (revision 2.0, step 5; src/lenses/spatial_population.js): at the
// opening's time, each arm's members drawn whole and as flat marks, the stage's draw calls and triangles; a still
// frame's cost, the camera turned a little at each of 60 frames, so that each member's detail is judged again and no
// run is read; a press's time, at 40 places across the picture; and the bytes its buffers hold on the processor, with
// what the graphics card is given of them (each buffer whole, as the card holds it, and the form's triangles). --forms:
// with --population, every member drawn whole for the frames, seeks and plays that follow the openings (each drawing's
// detail held by this tool, as the page never holds it), so that the most a population's forms cost is measured.
// Each play also says which of its frames showed a new state (`new_states`), and the longest stretch without one.
//
// --sheet: what a large sheet's drawing costs (revision 2.0, step 5; src/lenses/spatial_sheet.js): at the opening's time,
// each arm's faces, its junctions' bands and seams, the stage's draw calls and triangles; a still frame's cost, the camera
// turned a little at each of 60 frames; a press's time, at 40 places across the picture, and what each picked; and the
// bytes its arrays hold on the processor, with what the graphics card is given of them. The package is one a maker's
// --cells writes (tools/make_replay_fixtures.py), packed once beside it and given with --packed.
//
// --population, --forms, --packed and --sheet were added for step 5 of revision 2.0
// (docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md, section 13).
//
// --outline: what the outline of the part under the pointer costs (MODELLED_PARTS.md; src/lenses/spatial_outline.js;
// section 15): the first part a press would choose (an entity's shape, or a population's first member) outlined as the
// pointer over it would; 60 still frames with the camera turned a little at each, without the outline and with it; the
// time to find what to outline; the time a press takes to open the part's card (the page's select, which makes the
// panel: its words and its lead), 20 times; and then the seeks and the plays with the outline on.
//
// --exchange WORDS and --trails WORDS: what an exchange's marks and every body's trails cost (revision 2.0;
// src/lenses/spatial_exchange.js, spatial_trails.js; section 16), shown as the address's `exchange=` and `trails=` say:
// at the opening's time each arm's marks (their state, how many cells, the instances the card holds and their bytes,
// the reader's answer's bytes on the processor) and trails (bodies, places, pairs and their bytes on the card); 60 still
// frames, the camera turned a little at each; and, with --exchange, the time a change of the stretch takes to be drawn
// (the whole run so far and the last stretch, in turn, 10 times), the reads it needs among it. The package is one the
// maker's --bodies writes (tools/make_replay_fixtures.py) or the check's own exchange-many
// (tools/lib/spatial_test_packages.py), packed once beside it and given with --packed.
//
// --grid: with --field, what a field given on a grid costs (revision 2.0, step 6; src/lenses/spatial_field_grid.js;
// section 14): at the opening's time, each arm's grid drawn (its level, its box, the rows on the card), the bytes its two
// textures hold on the card and their copies on the processor, what the reader's stores hold, and what the level drawn
// needs of the reader; a still frame's cost, the camera turned a little at each of 60 frames, nothing read; and a
// probe's time at 40 places across the picture: the stage's own ray over the view's pick roots, the field's pick (a
// slice's place, or the level surface's march on the processor) and the reader's value there at level 0, read where
// its bricks are not held. A volume is never probed: its picks are counted, none. The package is one a maker's --grid
// writes (tools/make_replay_fixtures.py), packed once beside it and given with --packed.
//
// It packs the committed package into a scratch folder of its own under out/, serves it as tools/check_spatial.mjs does
// (a local server with that package and no runs of the first path, as on a fresh checkout), and opens it in the browser
// that check opens it in: the same launcher (tools/lib/browser_page.mjs), in a place of the same lock
// (tools/lib/browser_lock.mjs), with what CHROME names (tools/chrome_gpu.sh puts it on the graphics card where it may;
// the renderer the page reports says which drew). Every time is taken inside the page, on its own clock and its
// animation frames; a picture counts as drawn once the graphics library has finished it (gl.finish). The machine's
// load average is taken as it starts and as it ends: the numbers say as much of the machine then as of the page.

import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { acquireBrowser, places } from "./lib/browser_lock.mjs";
import { launchPage } from "./lib/browser_page.mjs";
import { changedLines } from "./lib/git_state.mjs";
import { VIEWER, pageWaits, sleep } from "./lib/page_waits.mjs";
import { bringToMotor } from "./lib/spatial_bodies_rows.mjs";
import { MOTOR_LEVEL } from "../src/bodies/rod_bacterium.js";
import { createServer } from "./serve.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const option = (name, fallback = null) => (args.includes(name) ? args[args.indexOf(name) + 1] : fallback);
const outFile = option("--out") ? path.resolve(option("--out")) : null;
const REPEATS = Math.max(3, Math.round(Number(option("--repeats", 5))) || 5);
// Each seek waits for the frame that draws it, which in software on a loaded machine can take seconds: --seeks fewer there.
const SEEKS_A_ROUND = Math.max(10, Math.round(Number(option("--seeks", 40))) || 40);
const PLAY_CUT_S = 30; // a play not at its end by then is cut there
const WIDTH = Number(process.env.WIDTH || 1440), HEIGHT = Number(process.env.HEIGHT || 900);
// --own: one of the view's own bench packages (tools/lib/spatial_test_packages.py, such as field-many), written here as a fixture is.
const OWN = option("--own");
const FIXTURE = option("--fixture") ?? OWN, RUNS_KEPT = option("--runs") ? Math.max(1, Math.round(Number(option("--runs")))) : null;
const BODY = option("--body"), FINEST = args.includes("--finest"), NEAR = option("--near"), FAR = option("--far") ? Number(option("--far")) : null;
if (FAR !== null && !(FAR > 0)) throw new Error(`--far takes a factor above naught, not ${option("--far")}`);
// --motor BODY[:PART]: the camera at the machine at that part's foot of that body (their numbers in the model).
const MOTOR = option("--motor") ? (([body, part = "0"]) => ({ body: Number(body), part: Number(part) }))(option("--motor").split(":")) : null;
if (MOTOR && !(Number.isInteger(MOTOR.body) && Number.isInteger(MOTOR.part) && MOTOR.body >= 0 && MOTOR.part >= 0)) throw new Error(`--motor takes a body's number and a part's (BODY[:PART]), not ${option("--motor")}`);
// --opening WORD: the address's word for how the package opens (`opening=viewer`, the viewer's own, where the package's
// hints would steer it: spatial_hints.js); absent, it opens as a visitor's address with no such word opens it. --check:
// each run's whole check measured as the page runs it (spatial_checks.js), at each opening (below).
const OPENING = option("--opening"), CHECK = args.includes("--check");
// --play-open: the run is played as soon as its arms are built, so that with --check the time the bodies first moved is
// read (while the check runs). --read-field: before each play the shown field's rows are let go,
// so that the play reads them as it goes (the bodies' frames measured while a field's rows are read).
const PLAY_OPEN = args.includes("--play-open"), READ_FIELD = args.includes("--read-field");
if ([FAR !== null, Boolean(NEAR), Boolean(MOTOR)].filter(Boolean).length > 1) throw new Error("--far, --near and --motor: one view at a time");
// The model the page should show once it opens: the one asked for, none for the word for the runs' own shapes.
const BODY_SHOWN = BODY === "shapes" ? null : BODY;
const COMPARE = option("--compare"), SPACE = option("--space") === "one" ? "one" : null;
// --field: a field the runs give by a rule, shown as the address's `field=` words say (src/lenses/spatial_field.js).
const FIELD = option("--field");
// --packed: a play package packed already, served from its own folder; --population: a population's own costs; --forms:
// every member drawn whole, never as a flat mark (each drawing's detail held so by this tool, from the opening's end on).
const PACKED = option("--packed") ? path.resolve(option("--packed")) : null, POPULATION = args.includes("--population"), FORMS = args.includes("--forms");
// --sheet: a large sheet's own costs (its faces, its junctions' bands and seams).
const SHEET = args.includes("--sheet");
// --grid: a field given on a grid's own costs (with --field).
const GRID = args.includes("--grid");
// --outline: the outline's own costs, and opening a part's card.
const OUTLINE = args.includes("--outline");
// --exchange, --trails: an exchange's marks and every body's trails, as the address's words say.
const EXCHANGE = option("--exchange"), TRAILS = option("--trails");
// --time: the time the package is opened at (`time=` in the address), so that what a stretch draws stands there; --colour:
// what colours the picture (`colour=`); --select: the part chosen, its card open (`select=`).
const AT = option("--time"), COLOUR = option("--colour"), SELECT = option("--select");
const NAME = PACKED ? path.basename(PACKED) : (FIXTURE ?? "m0-free-rotor");
// The committed recording of Milestone 0 (tests/engine-packages/README.md says which is the latest), served as NAME.
const ROTOR_SOURCE = "m0-free-rotor";
/** What it is doing, on the standard error: the standard output is the one JSON object. */
const say = (words) => process.stderr.write(`${new Date().toISOString().slice(11, 19)}  ${words}\n`);
const loadAtStart = os.loadavg();
const startedUtc = new Date().toISOString();

// ---------------------------------------------------------------- what is measured, and its sizes
const git = (...words) => spawnSync("git", ["-C", ROOT, ...words], { encoding: "utf8" }).stdout?.trim() ?? null;
const revision = git("rev-parse", "--short=9", "HEAD") || null, changes = changedLines(git("status", "--porcelain", "--", "."));
const walk = (folder, under = "") => readdirSync(path.join(folder, under), { withFileTypes: true }).flatMap((item) => (item.isDirectory() ? walk(folder, path.join(under, item.name)) : [path.join(under, item.name)]));
const sizes = (folder) => {
  const files = walk(folder), bytes = (list) => list.reduce((sum, file) => sum + statSync(path.join(folder, file)).size, 0);
  const arrays = files.filter((file) => file.endsWith(".bin"));
  return { files: files.length, bytes: bytes(files), array_files: arrays.length, array_bytes: bytes(arrays) };
};
mkdirSync(path.join(ROOT, "out"), { recursive: true });
const scratch = mkdtempSync(path.join(ROOT, "out", "measure-spatial-")); // on disk, never under the machine's memory
const packages = PACKED ? path.dirname(PACKED) : path.join(scratch, "packages");
// What is packed: the committed run, or a fixture written here, with only its first runs kept where that is asked; or
// nothing, where a package packed already is served as it is (its source is not here: it was let go once packed).
const SOURCE = PACKED ? PACKED : FIXTURE ? path.join(scratch, "fixtures", FIXTURE) : path.join(ROOT, "tests", "engine-packages", ROTOR_SOURCE);
if (FIXTURE && !PACKED) {
  const writer = OWN ? [path.join(ROOT, "tools", "lib", "spatial_test_packages.py"), path.join(scratch, "fixtures"), OWN] : [path.join(ROOT, "tools", "make_replay_fixtures.py"), path.join(scratch, "fixtures"), "--only", FIXTURE];
  const made = spawnSync("python3", ["-I", ...writer], { encoding: "utf8" });
  if (made.status !== 0) {
    rmSync(scratch, { recursive: true, force: true });
    throw new Error(`the fixture ${FIXTURE} could not be written: ${made.stdout}${made.stderr}`);
  }
  if (RUNS_KEPT) {
    const file = path.join(SOURCE, "experiment_package.json"), manifest = JSON.parse(readFileSync(file, "utf8"));
    for (const run of manifest.runs.slice(RUNS_KEPT)) rmSync(path.join(SOURCE, "runs", run.run_id), { recursive: true, force: true });
    manifest.runs = manifest.runs.slice(0, RUNS_KEPT);
    writeFileSync(file, `${JSON.stringify(manifest, null, 1)}\n`);
  }
}
const packed = PACKED ? { status: 0 } : spawnSync("python3", ["-I", path.join(ROOT, "tools", "pack_replay.py"), SOURCE, path.join(packages, NAME)], { encoding: "utf8" });
if (packed.status !== 0) {
  rmSync(scratch, { recursive: true, force: true });
  throw new Error(`the package could not be packed: ${packed.stdout}${packed.stderr}`);
}

/** The median and the spread of some numbers, in the unit they are in, rounded to a thousandth. */
function spread(values) {
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (!sorted.length) return null;
  const at = (p) => {
    const k = p * (sorted.length - 1), low = Math.floor(k), high = Math.ceil(k);
    return sorted[low] + (sorted[high] - sorted[low]) * (k - low);
  };
  const round = (value) => Math.round(value * 1000) / 1000;
  return { n: sorted.length, median: round(at(0.5)), p25: round(at(0.25)), p75: round(at(0.75)), p95: round(at(0.95)), min: round(sorted[0]), max: round(sorted.at(-1)) };
}

// ---------------------------------------------------------------- the page's own clock, for each measure
// The first picture: from the navigation's start (the page's clock reads 0 there) to the end of the first frame drawn
// with the package's state in place. Watched from before the page's own scripts run, through the stage's afterRender.
// A body model builds a level of detail after the frame that first wants it, so the first picture may show a coarser
// level: `levels` is what each arm's model showed in it, and `built` the end of the first frame drawn with every
// model at the level it wanted (`levels_built`); with no model drawn that is the first picture itself.
const WATCH = `(() => {
  // Every task of 50 ms or more the page ran (the browser's own long tasks), from before its scripts run: [start, duration].
  window.__longTasks = [];
  try {
    new PerformanceObserver((list) => { for (const entry of list.getEntries()) window.__longTasks.push([entry.startTime, entry.duration]); }).observe({ type: "longtask", buffered: true });
  } catch {}
  const marks = (window.__firstPicture = { lens: null, picture: null, levels: null, built: null, levels_built: null, shownFirst: null, moved: null });
  const look = () => {
    const v = ${VIEWER}, stage = v?.stage;
    if (marks.lens === null && v?.current?.id === "spatial") marks.lens = performance.now();
    if (stage?.afterRender && !stage.__measured) {
      stage.__measured = true;
      stage.afterRender.add(() => {
        const lens = v.current;
        // --play-open: played as soon as its arms are built (an address's time is taken up paused at the build).
        if (${PLAY_OPEN} && marks.played == null && lens?.id === "spatial" && lens.built && lens.shown?.time != null) (marks.played = performance.now()), lens.player.play();
        // When the bodies first moved: the first frame drawn with the view placed at another time than the first it showed.
        if (lens?.id === "spatial" && lens.built && lens.shown?.time != null) {
          if (marks.shownFirst === null) marks.shownFirst = lens.shown.time;
          else if (marks.moved === null && lens.shown.time !== marks.shownFirst) marks.moved = performance.now();
        }
        if (marks.built !== null || lens?.id !== "spatial" || !lens.built || lens.shown?.time === null || lens.waiting) return;
        const levels = () => lens.arms.map((arm) => arm.scene?.body?.model.levelId ?? null);
        if (marks.picture === null) {
          stage.renderer.getContext().finish();
          marks.picture = performance.now();
          marks.levels = levels();
        }
        if (lens.bodies?.owing) return;
        stage.renderer.getContext().finish();
        marks.built = performance.now();
        marks.levels_built = levels();
      });
    }
    if (marks.picture === null) requestAnimationFrame(look);
  };
  requestAnimationFrame(look);
})()`;

// Seeks, one after another, each started between two frames as a press is: the time until the state is placed (the
// reader and the scene, which is at once where nothing is fetched) and until the frame that draws it is finished, and
// how many resources each fetched.
const SEEK = (list) => `(async () => {
  const v = ${VIEWER}, lens = v.current, stage = v.stage, gl = stage.renderer.getContext();
  const frame = () => new Promise((resolve) => requestAnimationFrame(resolve));
  const fetched = () => lens.arms.reduce((sum, arm) => sum + arm.run.store.held().fetched, 0);
  const placed = (time, side) => lens.shown.time === time && lens.shown.side === side && !lens.waiting;
  let drawn = 0;
  const count = () => (drawn += 1);
  stage.afterRender.add(count);
  const out = [];
  try {
    for (const [time, side] of ${JSON.stringify(list)}) {
      if (time === lens.player.time && side === lens.player.side) continue; // no seek at all
      await frame();
      const before = fetched(), seen = drawn, began = performance.now(), most = began + 10000;
      lens.seek(time, side);
      let state = placed(time, side) ? performance.now() : null;
      while (state === null && performance.now() < most) {
        await new Promise((resolve) => setTimeout(resolve, 0));
        if (placed(time, side)) state = performance.now();
      }
      while (drawn === seen && performance.now() < most) await frame();
      gl.finish();
      out.push({ time, side, state: state === null ? null : state - began, picture: performance.now() - began, fetched: fetched() - before });
    }
  } finally {
    stage.afterRender.delete(count);
  }
  return out;
})()`;

// One play from the start to the run's end, where the player stops itself. Plain: when each frame was drawn, nothing
// else. With its cost: also the stage's whole frame (every tick and the draw) and its draw alone, finished.
const PLAY = (cost) => `(async () => {
  const v = ${VIEWER}, lens = v.current, stage = v.stage, gl = stage.renderer.getContext();
  const drawnAt = [], frameMs = [], drawMs = [], shownAt = [], calls = [], triangles = [], whole = [], machines = [], info = stage.renderer.info;
  lens.seek(0);
  // --read-field: the shown field's rows let go, so that this play reads them as it goes.
  // Only the field's own row files are let go, at every level (never a file the bodies' rows are in: those stay held).
  if (${READ_FIELD}) for (const arm of lens.arms) {
    const id = lens.fields?.id, run = arm.run;
    if (!id || !run.fields?.has(id)) continue;
    const files = new Set(), bodies = new Set(), levels = run.fieldLevels?.(id)?.length ?? 1;
    for (const time of run.fieldTimes?.(id)?.times ?? []) {
      for (let level = 0; level < levels; level += 1) { const need = run.fieldNeeds(id, time, { side: "at", level, box: null }); if (need.status === "grid") for (const name of need.resources) files.add(name); }
      for (const track of run.tracks.keys()) run.touch(track, time, "at", bodies, bodies);
    }
    for (const name of bodies) files.delete(name);
    for (const name of files) run.store.release(name);
  }
  await new Promise((resolve) => requestAnimationFrame(resolve));
  // Each frame drawn while it plays, and each that showed a new state (the view placed at another time): a frame drawn
  // while what a time needs is still read (the view waiting) shows the state before.
  let shown = null;
  const watch = () => {
    if (!lens.player.playing) return;
    const now = performance.now();
    drawnAt.push(now);
    if (lens.shown.time !== shown) (shown = lens.shown.time), shownAt.push(now);
  };
  stage.afterRender.add(watch);
  const frame0 = stage.frame, draw0 = stage.draw;
  if (${cost}) {
    // The frame's draw calls and triangles over every pass of its draw (the renderer's count, reset once a frame here),
    // and the bodies a model draws whole in it.
    info.autoReset = false;
    stage.draw = function () {
      info.reset();
      const t = performance.now();
      draw0.call(this);
      gl.finish();
      if (!lens.player.playing) return;
      drawMs.push(performance.now() - t);
      calls.push(info.render.calls);
      triangles.push(info.render.triangles);
      const models = lens.arms.map((arm) => arm.scene?.body?.model).filter(Boolean);
      if (models.length) whole.push(models.reduce((sum, model) => sum + model.bodyLevel.reduce((n, level) => n + (level > 0 ? 1 : 0), 0), 0));
      if (models.length) machines.push(models.reduce((sum, model) => sum + (model.motorsDrawn ?? 0), 0));
    };
    stage.frame = function (time) { const playing = lens.player.playing, t = performance.now(); frame0.call(this, time); if (playing) frameMs.push(performance.now() - t); };
  }
  const ended = new Promise((resolve) => {
    const on = () => !lens.player.playing && (lens.player.removeEventListener("state", on), resolve(true));
    lens.player.addEventListener("state", on);
  });
  const began = performance.now();
  lens.player.play();
  const done = await Promise.race([ended, new Promise((resolve) => setTimeout(() => resolve(false), ${PLAY_CUT_S * 1000}))]);
  const seconds = (performance.now() - began) / 1000, reached = lens.player.time;
  if (!done) lens.player.pause();
  stage.afterRender.delete(watch);
  if (${cost}) (delete stage.draw, delete stage.frame, (info.autoReset = true));
  return { done, seconds, reached, speed: lens.player.speed, intervals: drawnAt.slice(1).map((at, k) => at - drawnAt[k]), frames: drawnAt.length, states: shownAt.length, stateIntervals: shownAt.slice(1).map((at, k) => at - shownAt[k]), frameMs, drawMs, calls, triangles, whole, machines };
})()`;
// The stage's look as it stands: it gives up some of its effects, for good, where frames are slow while the picture
// moves (src/core/look.js), so the picture measured can change during a measurement; each reading says when it did.
const LOOK = `(() => { const look = ${VIEWER}.stage.look; return { step: look.step, drawn: look.drawn(), says: look.says() }; })()`;

// ---------------------------------------------------------------- the server, the browser
// The address the package is opened by: with the body model its runs' bodies are drawn with, where one is asked for.
const ADDRESS = `?lens=experiments&package=${NAME}${OPENING ? `&opening=${encodeURIComponent(OPENING)}` : ""}${BODY ? `&body=${BODY}` : ""}${COMPARE ? `&compare=${COMPARE}` : ""}${SPACE ? `&space=${SPACE}` : ""}${FIELD ? `&field=${encodeURIComponent(FIELD)}` : ""}${EXCHANGE ? `&exchange=${encodeURIComponent(EXCHANGE)}` : ""}${TRAILS ? `&trails=${encodeURIComponent(TRAILS)}` : ""}${AT ? `&time=${encodeURIComponent(AT)}` : ""}${COLOUR ? `&colour=${encodeURIComponent(COLOUR)}` : ""}${SELECT ? `&select=${encodeURIComponent(SELECT)}` : ""}&still=1`;
const pageLog = [], requested = new Map(), fetchesFailed = [];
const server = createServer({ offline: true, packages, runs: path.join(scratch, "no-runs"), log: (line) => pageLog.push(line) });
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const base = `http://127.0.0.1:${server.address().port}/`;
const release = await acquireBrowser();
let browser = null, result = null;
try {
  say(`a browser place on processors ${places()[release.slot] ?? "any"}; Chrome: ${path.basename(process.env.CHROME || "google-chrome")}`);
  // Every request of the package's the browser let fail, and why (the protocol's own words: a fetch the page is told
  // only "Failed to fetch" of); a request the page let go on purpose (a navigation, a read no longer wanted) is "canceled".
  browser = await launchPage({
    profile: release.profile,
    width: WIDTH,
    height: HEIGHT,
    onMessage: (message) => {
      if (message.method === "Network.requestWillBeSent") requested.set(message.params.requestId, message.params.request.url);
      if (message.method === "Network.loadingFailed" && String(requested.get(message.params.requestId) ?? "").includes(`/packages/${NAME}/`))
        fetchesFailed.push({ file: decodeURIComponent(new URL(requested.get(message.params.requestId)).pathname).split(`/packages/${NAME}/`)[1], error: message.params.errorText, canceled: Boolean(message.params.canceled), blocked: message.params.blockedReason ?? null });
    },
  });
  const { page, evaluate } = browser;
  await page("Network.enable");
  // Every opening reads the package anew, as a visitor's first does: nothing comes from the browser's cache.
  await page("Network.setCacheDisabled", { cacheDisabled: true });
  await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
  await page("HeapProfiler.enable");
  const { until, settled } = pageWaits({ evaluate });
  const LENS = `${VIEWER}.current`;
  // A fresh browser's first page is loaded and never measured: its first graphics context is lost and made again.
  await page("Page.navigate", { url: `${base}?lens=engine&still=1` });
  await until(`Boolean(${VIEWER} && ${VIEWER}.current)`, 60000);
  await sleep(6000);
  await page("Page.enable"); // a script given for every new document runs only with the page's domain on
  await page("Page.addScriptToEvaluateOnNewDocument", { source: WATCH });

  // ---- the time to the first picture: the package opened by its address, REPEATS times, each a new page
  const openings = [];
  for (let k = 0; k < REPEATS; k += 1) {
    await page("Page.navigate", { url: `${base}${ADDRESS}` });
    if (!(await until(`window.__firstPicture?.built != null`, 120000, 50))) throw new Error(`opening ${k + 1} drew no picture of the package within 120 s: ${JSON.stringify(await evaluate(`(() => { const v = ${VIEWER}, lens = v?.current; return { marks: window.__firstPicture ?? null, lens: lens?.id ?? null, built: lens?.built ?? null, shown: lens?.shown ?? null, waiting: lens?.waiting ?? null, watched: Boolean(v?.stage?.__measured) }; })()`).catch((error) => String(error)))}`);
    openings.push(
      await evaluate(`({ ...window.__firstPicture, fetches: performance.getEntriesByType("resource").filter((entry) => entry.name.includes("/packages/${NAME}/")).map((entry) => ({ file: decodeURIComponent(new URL(entry.name).pathname).split("/packages/${NAME}/")[1], start: entry.startTime, end: entry.responseEnd, bytes: entry.encodedBodySize })) })`)
    );
    say(`opening ${k + 1} of ${REPEATS}: the first picture at ${Math.round(openings.at(-1).picture)} ms`);
    if (CHECK) {
      // Each run's whole check as the page runs it (spatial_checks.js, measures()): waited for to its end (at most 30
      // minutes), then read with the page's long tasks: the first picture the checks begin after, when each began and
      // ended, when its first held row was drawn, the reader's longest hold between two yields, and the page's longest task.
      const ended = await until(`(() => { const checks = ${LENS}?.checks, found = checks?.measures?.(); return Boolean(found) && found.runs.length > 0 && !checks.pending && found.runs.every((run) => run.ended != null); })()`, 1800000, 200);
      const read = await evaluate(`(() => { const found = ${LENS}.checks.measures(), tasks = window.__longTasks ?? []; return { ended: ${ended}, pictured: found.pictured, moved: window.__firstPicture?.moved ?? null, runs: found.runs, problems: ${LENS}.arms.flatMap((arm) => (arm.run.problems ?? []).map((problem) => ({ run: arm.run.id, code: problem.code, says: problem.says }))), long_tasks: tasks.length, longest_task_ms: Math.max(0, ...tasks.map(([, d]) => d)), longest_task_while_checking_ms: Math.max(0, ...tasks.filter(([start]) => found.runs.some((run) => run.began != null && start >= run.began && (run.ended == null || start <= run.ended))).map(([, d]) => d)) }; })()`);
      read.fetches_failed_so_far = fetchesFailed.filter((item) => !item.canceled).map((item) => `${item.file}: ${item.error}`);
      openings.at(-1).check = read;
      say(`opening ${k + 1}: the checks ${ended ? "ended" : "did not end within 30 minutes"} (${read.runs.map((run) => `${run.run} ${run.state}`).join(", ")})`);
    }
  }
  // The page as it stands after the last opening, at rest: what drew it, its window, the player and the resources held.
  await until(`${LENS}.id === "spatial" && ${LENS}.built && !${LENS}.waiting`, 60000);
  await settled();
  const facts = await evaluate(`(() => {
    const v = ${VIEWER}, lens = v.current, gl = v.stage.renderer.getContext(), info = gl.getExtension("WEBGL_debug_renderer_info");
    return {
      renderer: String(info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER)),
      window: { width: innerWidth, height: innerHeight, device_pixel_ratio: devicePixelRatio, drawn: [v.stage.width, v.stage.height] },
      runs: lens.arms.map((arm) => ({ run: arm.run.id, resources: Object.keys(arm.run.store.index.resources).length, ...arm.run.store.held() })),
      speed: lens.player.speed,
    };
  })()`);
  const looks = { after_opening: await evaluate(LOOK) };
  // How each arm's scene reads its frames: all at once, typed (`framesAtOnce`, in one pass, since the view's third speed
  // round; `framesAt` before; the frames it places; spatial_scene.js), or
  // each frame alone (`frame()`, where the reader has no typed read).
  const framesRead = await evaluate(`${LENS}.arms.map((arm) => ({ run: arm.run.id, typed: Boolean(arm.scene?.typedFrames) }))`);
  // What the package's hint opened, as the view holds it at the last opening (spatial_hints.js: the four additions to an
  // opening among them): the head of its card's words, the field and its ways, what moved, the trails and the part chosen,
  // and what each arm draws of them (a volume shown, the marks' cells, the trails' bodies).
  const hinted = await evaluate(`(() => { const v = ${VIEWER}, lens = v.current, words = lens.hints?.words?.() ?? null; return { status: lens.hints?.found?.status ?? null, head: words?.head ?? null, field: lens.fields.id, drawn: lens.fields.id ? [...lens.fields.drawn] : null, exchange: lens.exchanges.id, trails: lens.trails.mode ? lens.trails.address() : null, selected: v.state.selected, arms: lens.arms.map((arm) => ({ run: arm.run.id, volume: lens.fields.of(arm)?.drawn?.()?.volume ?? null, marks: lens.exchanges.guests.get(arm.run)?.cells?.cells.length ?? 0, trails: lens.trails.held.get(arm.run)?.trails?.bodies.length ?? 0 })) }; })()`);
  // A field shown: what each arm draws of it at the opening's time, and what the stage draws in a frame then.
  const fieldShown = FIELD
    ? await evaluate(`(() => { const v = ${VIEWER}, lens = v.current, info = v.stage.renderer.info.render; return { asked: ${JSON.stringify(FIELD)}, shown: lens.fields.address(), arms: lens.arms.map((arm) => { const drawn = arm.scene.field?.drawn(); return { run: arm.run.id, bodies: arm.run.entities.size - 1, epoch: drawn?.epoch ?? null, slice_places: drawn?.slice?.length ?? null, level: drawn?.level?.kind ?? null }; }), scale: lens.fields.scale ? [lens.fields.scale.low, lens.fields.scale.high] : null, drawn: { calls: info.calls, triangles: info.triangles } }; })()`)
    : null;
  if (FIELD && !fieldShown.shown) throw new Error(`the field ${FIELD} is not shown: ${await evaluate(`${LENS}.fields.refusal`)}`);
  // Every member drawn whole (--forms): held so by this tool for what follows, the seeks and the plays among it.
  if (FORMS) {
    await evaluate(`(() => { const lens = ${LENS}; for (const arm of lens.arms) for (const drawing of arm.scene?.crowds ?? []) drawing.detailPixels = 0; lens.show(true); ${VIEWER}.stage.invalidate(); })()`);
    await settled();
  }
  // A population's drawing (--population): what it draws at the opening's time, its still frames, a press's ray, and its bytes.
  const populationShown = POPULATION
    ? await evaluate(`(async () => {
        const v = ${VIEWER}, lens = v.current, stage = v.stage, gl = stage.renderer.getContext(), info = stage.renderer.info.render;
        const crowds = lens.arms.flatMap((arm) => (arm.scene?.crowds ?? []).map((drawing) => ({ arm, drawing })));
        const frame = () => new Promise((resolve) => requestAnimationFrame(resolve));
        const bytesOf = (geometry) => Object.values(geometry.attributes).reduce((sum, attribute) => sum + (attribute.isInterleavedBufferAttribute ? 0 : attribute.array.byteLength), geometry.index ? geometry.index.array.byteLength : 0);
        stage.draw();
        gl.finish();
        const drawn = crowds.map(({ arm, drawing }) => ({ run: arm.run.id, shape: drawing.shape.representation_id, kind: drawing.shape.kind, most: drawing.most, forms: drawing.sets[0].count, marks: drawing.sets[1].count, level: drawing.level, triangles_a_form: drawing.mesh ? drawing.mesh.geometry.attributes.position.count / 3 : 0 }));
        const calls = info.calls, triangles = info.triangles;
        // On the processor: each drawing's two buffers and the numbers beside them (and lineage's, where drawn). On the
        // card: each buffer whole, as it is given once, every level of the form's triangles built, the marks' two
        // triangles, the scale's table.
        const processor = crowds.reduce((sum, { drawing }) => sum + drawing.sets.reduce((all, set) => all + set.array.byteLength + set.numbers.byteLength, 0) + (drawing.lineage ? drawing.lineage.points.byteLength + drawing.lineage.last.byteLength + drawing.lineage.state.byteLength + drawing.lineage.times.byteLength : 0), 0);
        const card = crowds.reduce((sum, { drawing }) => sum + drawing.sets.reduce((all, set) => all + set.array.byteLength, 0) + drawing.geometries.filter(Boolean).reduce((all, geometry) => all + bytesOf(geometry), 0) + (drawing.markMesh ? bytesOf(drawing.markMesh.geometry) : 0) + drawing.table.image.data.byteLength, 0);
        // Still frames: the camera turned a little at each of 60 frames, each member's detail judged again (watch: the
        // scenes told of the screen), then drawn and finished; no run is read.
        // Each drawn frame is waited for by reading one pixel of it back (gl.finish returns as the frame is handed over,
        // section 6), as section 10 timed a path's frames.
        const rig = stage.rig, from = { target: rig.target.clone(), distance: rig.distance, azimuth: rig.azimuth, polar: rig.polar }, pixel = new Uint8Array(4);
        const frameMs = [], drawMs = [], detailMs = [];
        for (let k = 0; k < 60; k += 1) {
          rig.setView({ ...from, target: from.target.clone(), azimuth: from.azimuth + (k + 1) * 0.0035 });
          const began = performance.now();
          lens.watch();
          const judged = performance.now();
          stage.draw();
          stage.renderer.setRenderTarget(null);
          gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
          const done = performance.now();
          frameMs.push(done - began);
          drawMs.push(done - judged);
          detailMs.push(judged - began);
          await frame();
        }
        rig.setView({ ...from, target: from.target.clone() });
        lens.watch();
        // A press's ray at 40 places across the picture (the stage's own raycaster over the view's pick roots, as its pick casts it).
        const picks = [], ray = stage.raycaster;
        for (let k = 0; k < 40; k += 1) {
          const x = -0.6 + 1.2 * ((k % 8) / 7), y = -0.5 + (Math.floor(k / 8) / 4);
          ray.setFromCamera({ x, y }, stage.camera);
          const began = performance.now(), hits = ray.intersectObjects(lens.pickRoots, true), ms = performance.now() - began;
          const member = hits.find((hit) => hit.object.userData.pick && hit.object.parent?.userData.crowd !== undefined);
          picks.push({ ms, member: member ? member.object.userData.pick(member) : null });
        }
        return { drawn, calls, triangles, processor_bytes: processor, card_bytes: card, store_bytes: lens.arms.reduce((sum, arm) => sum + arm.run.store.held().bytes, 0), still_frame_ms: frameMs, still_draw_ms: drawMs, detail_ms: detailMs, picks };
      })()`)
    : null;
  if (POPULATION && !populationShown?.drawn.length) throw new Error("no population's shape is drawn in this package");
  // A large sheet's drawing (--sheet): what it draws at the opening's time (its faces, bands and seams), its still frames,
  // a press's ray, and its bytes on the processor and on the card.
  const sheetShown = SHEET
    ? await evaluate(`(async () => {
        const v = ${VIEWER}, lens = v.current, stage = v.stage, gl = stage.renderer.getContext(), info = stage.renderer.info.render;
        const sheets = lens.arms.flatMap((arm) => (arm.scene?.surfaces ?? []).map((drawing) => ({ arm, drawing })));
        const frame = () => new Promise((resolve) => requestAnimationFrame(resolve));
        const bytesOf = (geometry) => (geometry ? Object.values(geometry.attributes).reduce((sum, attribute) => sum + attribute.array.byteLength, geometry.index ? geometry.index.array.byteLength : 0) : 0);
        const typed = (object, names) => names.reduce((sum, name) => sum + (object?.[name]?.byteLength ?? 0), 0);
        stage.draw();
        gl.finish();
        const drawn = sheets.map(({ arm, drawing }) => ({ run: arm.run.id, shape: drawing.shape.representation_id, faces: drawing.current?.faceCount ?? 0, slab: drawing.slab, bands: drawing.edgesNow?.count ?? 0, seams: (drawing.rodsNow ?? []).reduce((sum, rods) => sum + rods.count, 0), junctions: drawing.joined?.junctions.count ?? drawing.joins.length }));
        const calls = info.calls, triangles = info.triangles;
        // On the processor: each epoch's mesh's own arrays (its places, normals, colours, looks, walls and seams' lines, and
        // each vertex's face), each epoch's bands' arrays and their instances' (written in place), and the junctions' rows.
        // On the card: each geometry whole as it is given (the mesh's, its walls', its outlines'), and the bands' instances.
        let processor = 0, card = 0;
        for (const { drawing } of sheets) {
          for (const mesh of drawing.meshes.values()) {
            processor += typed(mesh, ["position", "normal", "colour", "look", "lines", "faceOf", "wallPosition", "wallNormal", "wallColour", "wallLook", "wallFaceOf", "wallSource", "wallStart", "faceRGB", "faceBlank", "vertexRGB", "vertexBlank", "shownBlank", "alive"]);
            card += bytesOf(mesh.geometry) + bytesOf(mesh.walls) + bytesOf(mesh.seams);
          }
          for (const edges of drawing.edges.values()) {
            const instanced = [edges.bands, edges.arrows].filter(Boolean).reduce((sum, mesh) => sum + mesh.instanceMatrix.array.byteLength + (mesh.instanceColor?.array.byteLength ?? 0) + mesh.geometry.attributes.aSpLook.array.byteLength, 0);
            processor += instanced + typed(edges, ["joinOf", "from", "to", "fa", "fb", "always", "slots"]);
            card += instanced;
          }
          if (drawing.joined) processor += typed(drawing.joined.junctions, ["popOf", "rowAt", "always"]);
        }
        const rig = stage.rig, from = { target: rig.target.clone(), distance: rig.distance, azimuth: rig.azimuth, polar: rig.polar }, pixel = new Uint8Array(4);
        const frameMs = [];
        for (let k = 0; k < 60; k += 1) {
          rig.setView({ ...from, target: from.target.clone(), azimuth: from.azimuth + (k + 1) * 0.0035 });
          const began = performance.now();
          lens.watch();
          stage.draw();
          stage.renderer.setRenderTarget(null);
          gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
          frameMs.push(performance.now() - began);
          await frame();
        }
        rig.setView({ ...from, target: from.target.clone() });
        lens.watch();
        const picks = [], ray = stage.raycaster;
        for (let k = 0; k < 40; k += 1) {
          const x = -0.6 + 1.2 * ((k % 8) / 7), y = -0.5 + (Math.floor(k / 8) / 4);
          ray.setFromCamera({ x, y }, stage.camera);
          const began = performance.now(), hits = ray.intersectObjects(lens.pickRoots, true), ms = performance.now() - began;
          const hit = hits.find((item) => item.object.userData.pick), id = hit ? hit.object.userData.pick(hit) : null;
          picks.push({ ms, id });
        }
        return { drawn, calls, triangles, processor_bytes: processor, card_bytes: card, store_bytes: lens.arms.reduce((sum, arm) => sum + arm.run.store.held().bytes, 0), still_frame_ms: frameMs, picks };
      })()`)
    : null;
  if (SHEET && !sheetShown?.drawn.length) throw new Error("no sheet is drawn in this package");
  // A field given on a grid (--grid, with --field): what each arm draws of it at the opening's time and holds for it, its
  // still frames, and a probe's time.
  const gridShown = GRID && FIELD
    ? await evaluate(`(async () => {
        const v = ${VIEWER}, lens = v.current, stage = v.stage, gl = stage.renderer.getContext(), info = stage.renderer.info.render;
        const guests = lens.arms.map((arm) => ({ arm, guest: arm.scene?.field })).filter((item) => item.guest?.source?.reader);
        const frame = () => new Promise((resolve) => requestAnimationFrame(resolve));
        stage.draw();
        gl.finish();
        const drawn = guests.map(({ arm, guest }) => {
          const source = guest.source, state = source.state, wanted = source.wanted ?? guest.wanted, textures = source.textures.filter(Boolean);
          const need = wanted?.status === "grid" ? arm.run.fieldNeeds(guest.field.field_id, wanted.time, { side: wanted.side, level: wanted.level, box: wanted.box }) : null;
          return { run: arm.run.id, field: guest.field.field_id, drawings: [...guest.drawings.keys()], status: state.status, how: state.how ?? null, factor: source.factor, levels: source.levels, over: source.over, box: source.box ?? null, card_texture_bytes: textures.reduce((sum, held) => sum + held.data.byteLength, 0), processor_texture_copy_bytes: textures.reduce((sum, held) => sum + held.data.byteLength, 0), reader_needs: need ? { resources: need.resources.length, bytes_not_held: need.bytes, bytes_of_resources: need.resources.reduce((sum, name) => sum + (arm.run.store.index.resources[name]?.byte_length ?? 0), 0) } : null, reader_keeps: arm.run.grids.get(guest.field.field_id).held.size };
        });
        const calls = info.calls, triangles = info.triangles;
        const rig = stage.rig, from = { target: rig.target.clone(), distance: rig.distance, azimuth: rig.azimuth, polar: rig.polar }, pixel = new Uint8Array(4);
        const frameMs = [];
        for (let k = 0; k < 60; k += 1) {
          rig.setView({ ...from, target: from.target.clone(), azimuth: from.azimuth + (k + 1) * 0.0035 });
          const began = performance.now();
          lens.watch();
          stage.draw();
          stage.renderer.setRenderTarget(null);
          gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
          frameMs.push(performance.now() - began);
          await frame();
        }
        rig.setView({ ...from, target: from.target.clone() });
        lens.watch();
        // A probe at 40 places: the ray (as the stage's pick casts it), the field's pick, and the reader's value at level 0.
        const picks = [], ray = stage.raycaster;
        for (let k = 0; k < 40; k += 1) {
          const x = -0.6 + 1.2 * ((k % 8) / 7), y = -0.5 + (Math.floor(k / 8) / 4);
          ray.setFromCamera({ x, y }, stage.camera);
          const began = performance.now(), hits = ray.intersectObjects(lens.pickRoots, true), hit = hits.find((item) => item.object.userData.pick);
          const id = hit ? hit.object.userData.pick(hit) : null, picked = performance.now();
          const at = /^spatial-field:([^:]+):([^:]+):(.+)$/.exec(id ?? ""), arm = at ? lens.arms.find((one) => one.run.id === at[1]) : null;
          let found = null;
          if (arm) {
            found = arm.run.field(at[2], at[3].split(",").map(Number), lens.timeOf(arm), lens.player.side, { level: 0 });
            if (found.status === "loading") {
              await arm.run.prepareField(at[2], lens.timeOf(arm), { side: lens.player.side, level: 0 });
              found = arm.run.field(at[2], at[3].split(",").map(Number), lens.timeOf(arm), lens.player.side, { level: 0 });
              found.read = true;
            }
          }
          picks.push({ ms: performance.now() - began, pick_ms: picked - began, field: Boolean(at), status: found?.status ?? null, read: Boolean(found?.read) });
        }
        return { drawn, calls, triangles, store_bytes: lens.arms.reduce((sum, arm) => sum + arm.run.store.held().bytes, 0), still_frame_ms: frameMs, picks };
      })()`)
    : null;
  if (GRID && !gridShown?.drawn.length) throw new Error("no field on a grid is drawn in this package");
  // The outline (--outline): a part outlined as the pointer over it would be, its still frames without and with it, and
  // a press's card; the outline then stays on for the seeks and the plays.
  const outlineShown = OUTLINE
    ? await evaluate(`(async () => {
        const v = ${VIEWER}, lens = v.current, stage = v.stage, gl = stage.renderer.getContext();
        const frame = () => new Promise((resolve) => requestAnimationFrame(resolve));
        // The first part a press would choose: an entity's shape, or a population's first member.
        let id = null;
        for (const arm of lens.arms) arm.scene?.group.traverse((node) => {
          if (id || !node.isMesh || typeof node.userData.pick !== "function" || node.userData.unpickable) return;
          try { id = node.userData.pick({ object: node, instanceId: 0 }) || null; } catch { id = null; }
        });
        const rig = stage.rig, from = { target: rig.target.clone(), distance: rig.distance, azimuth: rig.azimuth, polar: rig.polar }, pixel = new Uint8Array(4);
        const still = async () => {
          const ms = [];
          for (let k = 0; k < 60; k += 1) {
            rig.setView({ ...from, target: from.target.clone(), azimuth: from.azimuth + (k + 1) * 0.0035 });
            const began = performance.now();
            lens.watch();
            stage.draw();
            stage.renderer.setRenderTarget(null);
            gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
            ms.push(performance.now() - began);
            await frame();
          }
          rig.setView({ ...from, target: from.target.clone() });
          lens.watch();
          return ms;
        };
        lens.setHover(null);
        const without = await still();
        const t0 = performance.now();
        lens.setHover(id);
        const found = performance.now() - t0;
        const withIt = await still();
        // A press's card: the page's select, which makes its words and its lead and draws the panel.
        const card = [];
        for (let k = 0; k < 20; k += 1) {
          const began = performance.now();
          v.select(id);
          card.push(performance.now() - began);
          v.select(null);
          await frame();
        }
        lens.setHover(id);
        return { id, found_ms: found, without_ms: without, with_ms: withIt, card_ms: card, state: lens.outline?.state() ?? null };
      })()`)
    : null;
  if (OUTLINE && !outlineShown?.id) throw new Error("nothing in this package can be pressed, so nothing is outlined");
  // An exchange's marks and every body's trails (--exchange, --trails): what each arm draws and holds, still frames, and
  // a change of the stretch.
  const exchangeShown = EXCHANGE || TRAILS
    ? await evaluate(`(async () => {
        const v = ${VIEWER}, lens = v.current, stage = v.stage, gl = stage.renderer.getContext();
        const frame = () => new Promise((resolve) => requestAnimationFrame(resolve));
        const rest = async () => { for (let k = 0; k < 6000 && (lens.pending || lens.arms.some((arm) => lens.exchanges.guests.get(arm.run)?.state.status === "loading")); k += 1) await new Promise((resolve) => setTimeout(resolve, 5)); };
        await rest();
        const drawn = () => lens.arms.map((arm) => {
          const guest = lens.exchanges.guests.get(arm.run), held = lens.trails.held.get(arm.run)?.trails;
          return {
            marks: guest ? { state: guest.state, cells: guest.cells?.cells.length ?? 0, instances: guest.capacity, card_bytes: guest.capacity * (64 + 12), processor_bytes: guest.cells ? guest.cells.cells.length * 12 : 0 } : null,
            trails: held ? { bodies: held.bodies.length, places: held.places, pairs: held.pairs, card_bytes: held.bytes } : null,
          };
        });
        const opened = drawn(), info = stage.renderer.info.render, pixel = new Uint8Array(4);
        const rig = stage.rig, from = { target: rig.target.clone(), distance: rig.distance, azimuth: rig.azimuth, polar: rig.polar }, still = [];
        for (let k = 0; k < 60; k += 1) {
          rig.setView({ ...from, target: from.target.clone(), azimuth: from.azimuth + (k + 1) * 0.0035 });
          const began = performance.now();
          lens.watch();
          stage.draw();
          stage.renderer.setRenderTarget(null);
          gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
          still.push(performance.now() - began);
          await frame();
        }
        rig.setView({ ...from, target: from.target.clone() });
        lens.watch();
        const calls = info.calls, triangles = info.triangles, change = [];
        if (${JSON.stringify(Boolean(EXCHANGE))}) {
          const before = { stretch: lens.exchanges.stretch, length: lens.exchanges.length };
          for (let k = 0; k < 10; k += 1) {
            const began = performance.now();
            lens.setExchangeWay({ stretch: k % 2 ? "sofar" : "last", length: lens.exchanges.lengthOf() });
            await rest();
            await frame();
            change.push(performance.now() - began);
          }
          lens.setExchangeWay(before);
          await rest();
        }
        return { opened, calls, triangles, still_frame_ms: still, stretch_change_ms: change };
      })()`)
    : null;
  // A body model drawn: which, at which level of detail, and how much the stage then draws. With --near the camera is
  // first brought to where the first arm's model shows its finest level, that arm's body in the middle of the picture.
  const MODELS = `(() => { const v = ${VIEWER}, lens = v.current, info = v.stage.renderer.info.render; return { body: lens.bodies.id, refusal: lens.bodies.refusal, address: lens.bodies.address(), kept_in_the_middle: lens.follow, picture_units_per_run_unit: lens.scale, camera_distance: v.stage.rig.distance, levels: lens.arms.map((arm) => arm.scene.body?.model.levelId ?? null), bodies: lens.arms.map((arm) => arm.scene.body?.model.bodies ?? null), bodies_drawn_whole: lens.arms.map((arm) => (arm.scene.body ? [...arm.scene.body.model.bodyLevel].filter((level) => level > 0).length : null)), machines_drawn: lens.arms.map((arm) => arm.scene.body?.model.motorsDrawn ?? null), machine: lens.arms[0]?.scene.body?.model.machine ?? null, turning_parts: lens.arms.map((arm) => arm.scene.body?.model.count ?? null), drawn: { calls: info.calls, triangles: info.triangles } }; })()`;
  const opening = await evaluate(MODELS);
  let models = BODY || opening.body ? { at_opening: opening } : null;
  if (BODY && opening.body !== BODY_SHOWN) throw new Error(BODY_SHOWN ? `the body model ${BODY} is not drawn: ${opening.refusal ?? "the page did not take it up"}` : `the runs' own shapes were asked for (body=shapes), and the page draws ${opening.body}`);
  if (NEAR) {
    // Near one body: kept in the middle, the camera half a unit of the picture from it (the check's bodies row 9).
    const near = await evaluate(`(() => {
      const lens = ${VIEWER}.current, arm = lens.arms.find((one) => one.scene.body?.model.bindings.some((binding) => binding.body.entity === ${JSON.stringify(NEAR)}));
      if (!arm) return false;
      const model = arm.scene.body.model, b = model.bindings.findIndex((binding) => binding.body.entity === ${JSON.stringify(NEAR)});
      lens.setFollow(${JSON.stringify(NEAR)});
      lens.show(true);
      const m = model.bodyMatrix(b).elements, at = new (lens.root.position.constructor)(m[12], m[13], m[14]).applyMatrix4(arm.scene.group.matrixWorld);
      lens.stage.rig.setView({ target: at, distance: 0.5, azimuth: 0.4, polar: 1.1 });
      lens.stage.invalidate();
      return true;
    })()`);
    if (!near) throw new Error(`--near ${NEAR}: no model draws a body of that entity`);
    await settled();
    models.near = await evaluate(MODELS);
  }
  if (FAR !== null) {
    // Far from every body: the camera FAR times as far from the opening's middle (the check's bodies row 9 takes 4).
    await evaluate(`(() => { const lens = ${VIEWER}.current, rig = lens.stage.rig; rig.setView({ target: rig.target.clone(), distance: rig.distance * ${FAR}, azimuth: rig.azimuth, polar: rig.polar }); lens.stage.invalidate(); return true; })()`);
    await settled();
    if (models) models.far = await evaluate(MODELS);
  }
  if (MOTOR) {
    // At a machine: once the model draws one (its file read), the camera brought to the machine at that part's foot as the
    // check's rows bring it (bringToMotor), and the model waited for until that body is at the machine's level.
    const MODEL_ = `${VIEWER}.current.arms[0]?.scene?.body?.model`;
    if (!(await until(`Boolean(${MODEL_}?.machine?.drawn)`, 60000))) throw new Error(`--motor: no machine is drawn at a turning part's foot: ${JSON.stringify(await evaluate(`${MODEL_}?.machine ?? null`))}`);
    // The body kept in the middle, so that the plays that follow keep it near (as --near does): the machine itself stays
    // in view only as far as the body's turn leaves its foot where it was; the counts of each frame say how many are drawn.
    await evaluate(`(() => { const lens = ${VIEWER}.current, model = ${MODEL_}; lens.setFollow(model.bindings[${MOTOR.body}].body.entity); lens.show(true); return true; })()`);
    await settled();
    const view = await bringToMotor({ evaluate, atRest: settled, VIEWER }, MOTOR);
    if (!view || !(await until(`${MODEL_}.bodyLevel[${MOTOR.body}] === ${MOTOR_LEVEL} && ${MODEL_}.motorsDrawn > 0`, 60000))) throw new Error(`--motor ${MOTOR.body}:${MOTOR.part}: the machine's level was not reached (${JSON.stringify(view)})`);
    await settled();
    models.motor = { ...(await evaluate(MODELS)), brought: view };
  }
  if (BODY && FINEST) {
    // Held there by this tool alone: the page itself would show a coarser level at this size. Each scene made later
    // (none is, while nothing is chosen) would be the page's own again.
    await evaluate(`(() => { const v = ${VIEWER}, lens = v.current; for (const arm of lens.arms) { const body = arm.scene.body; body.fit = () => false; body.model.setLevel(body.model.constructor.levels.length - 1); } lens.show(true); v.stage.invalidate(); })()`);
    await settled();
    models.finest = await evaluate(MODELS);
  }

  // ---- seeks, and the memory held after many: rounds of SEEKS_A_ROUND seeks over the whole run, at times that step
  // through it by a stride prime to the run's 225 saved times (so each round lands at other times), each event on both its sides
  // among them; after each round the page's garbage is collected and what it holds is read: the heap and the counts of
  // documents and their nodes of the page's whole process (Memory.getDOMCounters), and, counted in the page, the nodes
  // of this page's own document and shadow roots.
  const held = async () => {
    await page("HeapProfiler.collectGarbage");
    const heap = await page("Runtime.getHeapUsage"), dom = await page("Memory.getDOMCounters").catch(() => null);
    const inPage = await evaluate(`(() => {
      const lens = ${LENS}, memory = ${VIEWER}.stage.renderer.info.memory;
      const count = (root) => { let n = 0; const walk = document.createTreeWalker(root, NodeFilter.SHOW_ALL); for (let node = walk.currentNode; node; node = walk.nextNode()) { n += 1; if (node.shadowRoot) n += count(node.shadowRoot); } return n; };
      return { page_nodes: count(document), geometries: memory.geometries, textures: memory.textures, store_bytes: lens.arms.reduce((sum, arm) => sum + arm.run.store.held().bytes, 0), store_resources: lens.arms.reduce((sum, arm) => sum + arm.run.store.held().resources, 0) };
    })()`);
    return { heap_used_bytes: heap.usedSize, heap_total_bytes: heap.totalSize, process_documents: dom?.documents ?? null, process_nodes: dom?.nodes ?? null, process_event_listeners: dom?.jsEventListeners ?? null, ...inPage };
  };
  // The process may still hold a page left by an earlier opening (in software one was let go after the first reading):
  // round 0 is read once it holds one document, or after 20 s of waiting for that; each reading says how many it held.
  let first = await held();
  for (let k = 0; k < 40 && first.process_documents !== null && first.process_documents > 1; k += 1) {
    await sleep(500);
    first = await held();
  }
  const memory = [first];
  const seeks = [];
  // A fixture is sought through in the same way over its own stretch: 225 places across it, and its own first two exact events.
  const span = FIXTURE || PACKED ? await evaluate(`(() => { const player = ${LENS}.player; return { start: player.start, end: player.end, events: player.run.events.map((event) => event.time).slice(0, 2) }; })()`) : null;
  const stops = span ? (span.events.length === 2 ? span.events : [span.start + (span.end - span.start) / 3, span.start + (2 * (span.end - span.start)) / 3]) : [2, 3];
  for (let round = 0; round < REPEATS; round += 1) {
    const list = Array.from({ length: SEEKS_A_ROUND }, (_, k) => {
      const n = (round * SEEKS_A_ROUND + k) * 37;
      const step = n % 225; // a saved step's time, 0 to 3.5 s, of the committed run
      const time = span ? span.start + ((step + (n % 3 === 1 ? 0.25 : 0)) / 225) * (span.end - span.start) : step / 64 + (n % 3 === 1 ? 1 / 256 : 0);
      return k % 25 === 24 ? [stops[round % 2], "before"] : k % 25 === 12 ? [stops[(round + 1) % 2], "at"] : [time, "at"];
    });
    seeks.push(...(await evaluate(SEEK(list))));
    memory.push(await held());
    say(`seeks: round ${round + 1} of ${REPEATS}`);
  }
  looks.after_seeks = await evaluate(LOOK);

  // ---- the frame time while playing: REPEATS plays from the start to the end, then REPEATS with the cost of each frame
  const plain = [], costed = [];
  for (let k = 0; k < REPEATS; k += 1) plain.push(await evaluate(PLAY(false)));
  looks.after_plain_plays = await evaluate(LOOK);
  say(`${REPEATS} plays`);
  for (let k = 0; k < REPEATS; k += 1) costed.push(await evaluate(PLAY(true)));
  looks.after_plays_with_cost = await evaluate(LOOK);
  say(`${REPEATS} plays with each frame's cost`);
  const plays = (list) => ({ plays: list.length, ended: list.filter((item) => item.done).length, seconds: spread(list.map((item) => item.seconds)), reached_s: spread(list.map((item) => item.reached)), frames: spread(list.map((item) => item.frames)), interval_ms: spread(list.flatMap((item) => item.intervals)), interval_ms_median_of_each_play: list.map((item) => spread(item.intervals)?.median ?? null), new_states: spread(list.map((item) => item.states)), new_state_interval_ms: spread(list.flatMap((item) => item.stateIntervals)), longest_without_new_state_ms: spread(list.map((item) => Math.max(0, ...item.stateIntervals))) });

  // ---- a comparison shown: which, its arms, whether they stand in one space, and, of a sweep, the card's chart: the
  // time to place its marks for a time of the playhead (its `move`, at each move while it plays), once every run it
  // charts has read what each time needs (a first pass over the times reads them; the second is timed).
  const comparison = COMPARE
    ? await evaluate(`(async () => {
        const lens = ${LENS}, choice = lens.comparing, sweep = choice.sweep && !choice.sweep.disposed ? choice.sweep : null;
        const out = { asked: ${JSON.stringify(COMPARE)}, shown: choice.id, space: choice.space, overlaid: choice.overlaid, arms: lens.arms.map((arm) => arm.run.id), offsets: lens.arms.map((arm) => arm.scene.group.position.x), sweep: null };
        if (!sweep) return out;
        const start = lens.player.start, end = lens.player.end, times = Array.from({ length: 200 }, (_, k) => start + ((end - start) * k) / 199);
        for (const time of times) sweep.move(time);
        for (let k = 0; k < 50 && sweep.pending.size; k += 1) await new Promise((resolve) => setTimeout(resolve, 20));
        const ms = [];
        for (const time of times) { const began = performance.now(); sweep.move(time); ms.push(performance.now() - began); }
        return { ...out, sweep: { runs_charted: sweep.runs.length, points: sweep.model.points.length, refused: sweep.model.points.filter((point) => point.refused).length, track: sweep.track, move_ms: ms } };
      })()`)
    : null;
  if (comparison?.sweep) comparison.sweep.move_ms = spread(comparison.sweep.move_ms);

  // ---------------------------------------------------------------- the one JSON object
  const fetchSeeks = seeks.filter((item) => item.fetched > 0), quickSeeks = seeks.filter((item) => item.fetched === 0);
  const opened = openings.map((item) => {
    const bins = item.fetches.filter((entry) => entry.file.endsWith(".bin"));
    return { picture: item.picture, lens: item.lens, built: item.built, levels: item.levels, levels_built: item.levels_built, files: item.fetches.length, bytes: item.fetches.reduce((sum, entry) => sum + entry.bytes, 0), bins: bins.map((entry) => entry.end - entry.start), span: item.fetches.length ? Math.max(...item.fetches.map((entry) => entry.end)) - Math.min(...item.fetches.map((entry) => entry.start)) : null };
  });
  const errors = pageLog.filter((line) => /error|rejection|blocked/i.test(line));
  const alike = memory.map((item, round) => ({ round, ...item })).filter((item) => item.process_documents === memory.at(-1).process_documents);
  result = {
    tool: "visualizer/tools/measure_spatial.mjs",
    measured: PACKED ? `docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md, section 6: the play package ${NAME}, packed already and served as it is, on this machine` : OWN ? `docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md, section 6: the view's own bench package ${OWN} (tools/lib/spatial_test_packages.py), whose numbers are invented, on this machine` : FIXTURE ? `docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md, section 6: the conformance fixture ${FIXTURE}, whose numbers are invented, on this machine` : "docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md, section 6: Milestone 0's package on this machine",
    package: NAME,
    fixture: FIXTURE ? { name: FIXTURE, runs_kept: RUNS_KEPT ?? "all" } : null,
    body_model: models ? { how: "The runs' bodies drawn with a body model (`body=` in the address, or as the package opens): which, the address's word for it, the level of detail each arm's model shows, its bodies and how many of them it draws whole, and what the stage draws in a frame, as the package opens; with --finest, with every model held at its finest level by this tool for the seeks and the plays; with --near, near that body (near), and with --far, that many times as far as the opening's view (far), and with --motor, at the machine at that part's foot (motor, with how the camera was brought), for the seeks and the plays; machines_drawn, the machines drawn at turning parts' feet.", held_at_finest: FINEST, near_entity: NEAR, far_factor: FAR, motor: MOTOR, ...models } : null,
    field: fieldShown ? { how: "The field shown (`field=` in the address, revision 2.0, step 3): what each arm draws of it at the opening's time (its epoch, the places of its slice's polygon, the kind of its level surface), the scale's ends, and what the stage drew in a frame then.", ...fieldShown } : null,
    population: populationShown
      ? {
          forms_held: FORMS,
          how: "A population's drawing (--population; src/lenses/spatial_population.js), at the opening's time: each arm's shape of a population, its members drawn whole (forms) and as flat marks, the tessellation level of its form and that form's triangles; the stage's draw calls and triangles in one frame then; processor_bytes, what its buffers hold (two of eleven 32-bit numbers a member, for the population's largest epoch, and a number a member beside each), card_bytes, what the graphics card is given (each buffer whole, every level of the form's triangles built, the marks' two triangles, the scale's table), store_bytes, what the reader's stores hold. still: 60 frames with the camera turned a little at each, each member's detail judged again with no run read (detail_ms), then drawn and waited for by reading one pixel of it back (draw_ms; frame_ms the two). picks: a press's ray at 40 places across the picture, cast as the stage's pick casts it, and the member each met.",
          ...populationShown,
          still_frame_ms: spread(populationShown.still_frame_ms),
          still_draw_ms: spread(populationShown.still_draw_ms),
          detail_ms: spread(populationShown.detail_ms),
          pick_ms: spread(populationShown.picks.map((item) => item.ms)),
          picks_on_a_member: populationShown.picks.filter((item) => item.member).length,
          picks: undefined,
        }
      : null,
    sheet: sheetShown
      ? {
          how: "A large sheet's drawing (--sheet; src/lenses/spatial_surface.js, spatial_junctions.js, spatial_sheet.js), at the opening's time: each arm's surface, its faces, whether a slab, its junctions' bands and seams; the stage's draw calls and triangles in one frame then; processor_bytes, what its own arrays hold (each epoch's mesh, walls and outlines, its bands' instances and arrays, its junctions' rows), card_bytes, what the graphics card is given (each geometry whole, the bands' instances), store_bytes, what the reader's stores hold. still: 60 frames with the camera turned a little at each, no run read, each drawn and waited for by reading one pixel of it back. picks: a press's ray at 40 places across the picture, and what each picked (a cell, a junction, or a face).",
          ...sheetShown,
          still_frame_ms: spread(sheetShown.still_frame_ms),
          pick_ms: spread(sheetShown.picks.map((item) => item.ms)),
          picks_on_a_cell: sheetShown.picks.filter((item) => /:cells:\d+$/.test(item.id ?? "")).length,
          picks_on_a_junction: sheetShown.picks.filter((item) => /:across-[xy]:\d+$|:joins:\d+$/.test(item.id ?? "")).length,
          picks: undefined,
        }
      : null,
    exchange: exchangeShown
      ? {
          how: "An exchange's marks and every body's trails (--exchange, --trails; src/lenses/spatial_exchange.js, spatial_trails.js), at the opening's time: each arm's marks (state, cells, the instances the card holds and their bytes, 64 of a matrix and 12 of a colour each; the reader's answer's bytes, 4 of a cell and 8 of its sum) and trails (bodies, places, pairs, bytes on the card); a still frame's cost, the camera turned a little at each of 60 frames; and stretch_change_ms, a change of the stretch (the last stretch and the whole run so far in turn) until it is drawn, reads among it.",
          ...exchangeShown,
          still_frame_ms: spread(exchangeShown.still_frame_ms),
          stretch_change_ms: exchangeShown.stretch_change_ms.length ? spread(exchangeShown.stretch_change_ms) : null,
        }
      : null,
    outline: outlineShown
      ? {
          how: "The outline (--outline; src/lenses/spatial_outline.js): id, the first part a press would choose, outlined as the pointer over it would be, and found_ms the time to find what draws it and set its hulls; still: 60 frames with the camera turned a little at each, nothing read, each drawn and waited for by reading one pixel of it back, without the outline (without_ms) and with it (with_ms); card_ms, the time a press takes to open the part's card (the page's select: its words, its lead and the panel drawn), 20 times; state, what the outline draws. The outline stays on for the seeks and the plays that follow.",
          ...outlineShown,
          without_ms: spread(outlineShown.without_ms),
          with_ms: spread(outlineShown.with_ms),
          card_ms: spread(outlineShown.card_ms),
        }
      : null,
    grid: gridShown
      ? {
          how: "A field given on a grid (--grid; src/lenses/spatial_field_grid.js), at the opening's time: each arm's grid drawn (its drawings, its status, the level by its factor, the levels the packager made, where the reader's budget made it coarser, the box of cells on the card), card_texture_bytes what its two 3D textures of 32-bit values hold on the graphics card, processor_texture_copy_bytes the same values kept on the processor for the probe's march, reader_needs what the level drawn needs of the reader at that time (its resources, the bytes not held then, and theirs in all), reader_keeps the resources the reader keeps for the field; store_bytes, what the reader's stores hold; the stage's draw calls and triangles in one frame. still: 60 frames with the camera turned a little at each, nothing read, each drawn and waited for by reading one pixel of it back. picks: a probe at 40 places across the picture: the stage's ray over the view's pick roots and the field's own pick (pick_ms), then the reader's value at level 0 there, its bricks read first where they are not held (read); ms the whole.",
          ...gridShown,
          still_frame_ms: spread(gridShown.still_frame_ms),
          pick_ms: spread(gridShown.picks.filter((item) => item.field).map((item) => item.pick_ms)),
          probe_ms: spread(gridShown.picks.filter((item) => item.field).map((item) => item.ms)),
          probe_ms_reading_level_0: spread(gridShown.picks.filter((item) => item.read).map((item) => item.ms)),
          picks_on_the_field: gridShown.picks.filter((item) => item.field).length,
          picks_reading_level_0: gridShown.picks.filter((item) => item.read).length,
          picks: undefined,
        }
      : null,
    comparison: comparison ? { how: "The comparison shown (`compare=` in the address) and its arms; overlaid: both drawn in one space (`space=one`), their offsets in the picture 0. sweep: the card's chart of a sweep: the runs it charts, and move_ms, the time to place its marks for one time of the playhead, 200 times across the run, after a first pass that read what each time needs.", ...comparison } : null,
    started_utc: startedUtc,
    ended_utc: new Date().toISOString(),
    revision,
    uncommitted_changes: changes === null ? null : changes.length > 0,
    machine: {
      load_average_at_start: loadAtStart.map((value) => Math.round(value * 100) / 100),
      load_average_at_end: os.loadavg().map((value) => Math.round(value * 100) / 100),
      browser_place_cpus: places()[release.slot] ?? null,
      processors: os.cpus().length,
    },
    browser: { chrome: path.basename(process.env.CHROME || "google-chrome"), gpu_way: process.env.CELLS_GPU_WAY || null, renderer: facts.renderer, window: facts.window },
    sizes: { source: sizes(SOURCE), play: sizes(path.join(packages, NAME)), runs: facts.runs.map((run) => ({ run: run.run, resources: run.resources })) },
    checks: CHECK
      ? (() => {
          const all = openings.map((item) => item.check).filter(Boolean), runs = all.flatMap((item) => item.runs);
          const of = (pick) => spread(runs.map(pick).filter((value) => typeof value === "number"));
          return {
            how: "Each run's whole check as the page runs it (--check; src/lenses/spatial_checks.js, measures()), at each opening, waited for to its end: pictured, when the first picture was drawn (the frame the checks begin after), in ms from the navigation's start; for each run, when its check began and ended, when its first saved row held by the check was put on the card (first_row), each in ms after the first picture; the reader's own longest hold of the page's thread between two yields (its Pacer, the run's check.longest); and the page's own long tasks (50 ms or more, the browser's PerformanceObserver), the longest of all and the longest while a check ran.",
            openings: all.length,
            ended: all.every((item) => item.ended),
            states: runs.map((run) => `${run.run}: ${run.state}`),
            pictured_ms: spread(all.map((item) => item.pictured)),
            // With --play-open: when the bodies first moved (the first frame placed at another time than the first), after the first picture.
            bodies_moved_after_picture_ms: spread(all.filter((item) => item.moved != null && item.pictured != null).map((item) => item.moved - item.pictured)),
            began_after_picture_ms: of((run) => (run.began != null ? run.began - all.find((item) => item.runs.includes(run)).pictured : null)),
            first_row_after_picture_ms: of((run) => (run.firstRow != null ? run.firstRow - all.find((item) => item.runs.includes(run)).pictured : null)),
            ended_after_picture_ms: of((run) => (run.ended != null ? run.ended - all.find((item) => item.runs.includes(run)).pictured : null)),
            reader_longest_hold_ms: of((run) => run.longest),
            page_longest_task_ms: spread(all.map((item) => item.longest_task_ms)),
            page_longest_task_while_checking_ms: spread(all.map((item) => item.longest_task_while_checking_ms)),
            rows_held: runs.map((run) => `${run.run}: ${run.held} of ${run.rows}`),
            // Whether the first row each run's check held was the playhead's own, asked for first (run.fieldRowsFirst: the
            // view's RunChecks.ask); "none asked" where no field's row was asked for.
            first_held_the_time_shown: runs.map((run) => `${run.run}: ${run.firstAsked == null ? "none asked" : run.firstHeld === run.firstAsked ? "yes" : `no (${String(run.firstHeld).replaceAll("\n", " ")} held first)`}`),
            problems: all.map((item, k) => ({ opening: k + 1, problems: item.problems ?? [] })).filter((item) => item.problems.length),
            // Each opening as its checks ended, with the requests the browser had let fail by then: an opening whose run was
            // not checked sound measured something else (a refusal takes the picture down), and voids the case's times.
            each_opening: all.map((item, k) => ({ opening: k + 1, states: item.runs.map((run) => `${run.run}: ${run.state}`), fetches_failed_so_far: item.fetches_failed_so_far ?? [] })),
            all_sound: all.length > 0 && all.every((item) => item.ended && item.runs.every((run) => run.state === "sound")),
          };
        })()
      : null,
    frames_read: { how: "Whether each arm's scene reads the frames it places at once, typed (framesAtOnce with its list, in one pass; framesAt before the view's third speed round), or each frame alone (frame()).", arms: framesRead },
    hinted: { how: "What the package's hint opened, as the view held it after the last opening (spatial_hints.js): the card's head, the field and its ways, what moved, the trails (their address), the part chosen, and what each arm drew of them (a volume shown, the marks' cells, the trails' bodies).", ...hinted },
    first_picture: {
      how: `The package opened by its address (${ADDRESS}) in a new page each time, the browser's cache off. from_navigation_ms:` + " from the navigation's start to the end of the first frame drawn with the package's state in place (gl.finish). from_view_ms: from when the page first holds the package's view to that picture, good to one frame (that moment is read at each animation frame). The page's clock is coarsened to a tenth of a millisecond.",
      openings: REPEATS,
      from_navigation_ms: spread(opened.map((item) => item.picture)),
      from_view_ms: spread(opened.map((item) => item.picture - item.lens)),
      from_navigation_ms_each: opened.map((item) => Math.round(item.picture * 10) / 10),
      // With a body model drawn: what each arm's model showed in the first picture, and the first frame with every model at the level it wanted.
      ...(models
        ? {
            body_model_levels: { how: "A body model builds a level of detail after the frame that first wants it. in_first_picture: the level each arm's model showed in the first picture, at each opening. every_level_built_from_navigation_ms and _from_view_ms: to the end of the first frame drawn with every model at the level it wanted (levels_then).", in_first_picture: opened.map((item) => item.levels), levels_then: opened.map((item) => item.levels_built), every_level_built_from_navigation_ms: spread(opened.map((item) => item.built)), every_level_built_from_view_ms: spread(opened.map((item) => item.built - item.lens)) },
          }
        : {}),
      fetched_while_opening: { files: spread(opened.map((item) => item.files)), bytes: spread(opened.map((item) => item.bytes)), resource_fetch_ms: spread(opened.flatMap((item) => item.bins)), first_to_last_fetch_ms: spread(opened.map((item) => item.span)) },
    },
    seek: {
      how: `${seeks.length} seeks in ${REPEATS} rounds of ${SEEKS_A_ROUND}, over the whole run and at both sides of each event, each started between two frames. state_ms: from the seek to its state placed; picture_ms: to the end of the frame that draws it (gl.finish), which waits for the next frame.`,
      without_fetch: { seeks: quickSeeks.length, state_ms: spread(quickSeeks.map((item) => item.state)), picture_ms: spread(quickSeeks.map((item) => item.picture)) },
      with_fetch: fetchSeeks.length
        ? { seeks: fetchSeeks.length, state_ms: spread(fetchSeeks.map((item) => item.state)), picture_ms: spread(fetchSeeks.map((item) => item.picture)) }
        : {
            seeks: 0,
            measured: false,
            why: `No seek after opening needs a fetch on this package: each run is ${facts.runs.map((run) => run.resources).join(" and ")} resources (${sizes(path.join(packages, NAME)).array_bytes.toLocaleString("en-US")} bytes of arrays in all), and the view reads them all before its first picture, when it reads where the shapes are at five times across the run (resources fetched by the time it was at rest: ${facts.runs.map((run) => `${run.run} ${run.fetched}`).join(", ")}; by the ${seeks.length} seeks after it: 0). A fetch's own time is in first_picture.fetched_while_opening.resource_fetch_ms.`,
          },
    },
    frame_while_playing: {
      how: `The run played from 0 s at the player's speed (${facts.speed} s of the run a second), ${REPEATS} times plain, then ${REPEATS} times with each frame's cost read; only frames drawn while it played count. A play not at its end after ${PLAY_CUT_S} s is cut there (ended, reached_s): a frame longer than 2 s moves the playhead 0.1 s only. plain: when each frame was drawn. with_cost: the same, and the stage's whole frame (every view's tick and the draw, finished with gl.finish), frame_ms, and the draw alone, finished, draw_ms; draw_calls and triangles, each such frame's as the renderer counts them over every pass of its draw; bodies_drawn_whole, the bodies a model drew whole in it; machines_drawn, the machines it drew at turning parts' feet. The two kinds can draw two pictures: the stage gives up effects of its look where frames are slow while the picture moves, so look says what it drew after each kind.`,
      plain: plays(plain),
      with_cost: { ...plays(costed), frame_ms: spread(costed.flatMap((item) => item.frameMs)), draw_ms: spread(costed.flatMap((item) => item.drawMs)), draw_calls: spread(costed.flatMap((item) => item.calls)), triangles: spread(costed.flatMap((item) => item.triangles)), bodies_drawn_whole: spread(costed.flatMap((item) => item.whole)), machines_drawn: spread(costed.flatMap((item) => item.machines)) },
    },
    look: { how: "The stage's look (src/core/look.js): its step down from the rich look (0: none), the effects it draws, and what the page says of it.", ...looks },
    memory_after_seeks: {
      how: `What the page holds once its garbage is collected: after opening (round 0, read with ${first.process_documents} document${first.process_documents === 1 ? "" : "s"} held by the page's process), then after each round of ${SEEKS_A_ROUND} seeks. The JavaScript heap and the documents, nodes and listeners of the page's whole process, which may hold a page left before this one; page_nodes, this page's own document and shadow roots, counted in it; the graphics library's geometries and textures; and the bytes and resources the reader's stores hold. The heap is summed up like for like: over the readings (alike) whose process held as many documents as at the last.`,
      rounds: memory.map((item, round) => ({ round, seeks: round * SEEKS_A_ROUND, ...item })),
      // Like for like: the readings whose process held as many documents as at the last one (a page let go between two
      // readings frees its heap, which is no change of this page's).
      alike: alike.length,
      heap_used_bytes_alike: spread(alike.map((item) => item.heap_used_bytes)),
      heap_growth_bytes_alike: alike.at(-1).heap_used_bytes - alike[0].heap_used_bytes,
      seeks_between_alike: (alike.at(-1).round - alike[0].round) * SEEKS_A_ROUND,
    },
    page_errors: errors.slice(0, 5),
    fetches_failed: { canceled: fetchesFailed.filter((item) => item.canceled).length, failed: fetchesFailed.filter((item) => !item.canceled).slice(0, 20) },
  };
} finally {
  browser?.close();
  server.close();
  rmSync(scratch, { recursive: true, force: true });
  await release();
}
const text = `${JSON.stringify(result, null, 1)}\n`;
if (outFile) {
  mkdirSync(path.dirname(outFile), { recursive: true });
  writeFileSync(outFile, text);
}
process.stdout.write(text);
