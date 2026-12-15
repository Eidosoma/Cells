// A package's hints, read and applied by the view (src/lenses/spatial_hints.js, src/lenses/spatial_presets.js;
// docs/spatial_replay_v2/PRESENTATION.md, "How the line is kept", "How the view would draw it" and "What the view must
// never draw"), without a browser: the hint the view reads is the reader's own `pkg.hint()`; a hinted package opens as
// its hint asks, once, and says so; the address wins word by word; what a run shown cannot give is left out for that run
// and said, in the reader's own words for the runs actually shown; a dropped document, and one that could not be read,
// open the package as the viewer opens any; the viewer's own opening is one press away, and the address's word for it
// (`opening=viewer`) gives the same picture. Each "never draw" of the hints is planted a fault that its check must catch.
// The four additions to an opening (a field's ways, what moved, the trails, the part chosen: VIEWER_AND_PACKAGER.md, section
// 18.19) are held here too: applied once in the viewer's one form, the address winning, what a run cannot give left out
// and said where it would stand, and their "never draw" checks with their faults planted.
// What the view must hold is read from the reader and the fixtures' own documents here, never written out.
//
// Its seconds: about 5 (four fixtures, a body variant and five hinted variants made and packed, some forty lenses
// opened with nothing drawn, one building the viewer's body model of 32 bodies). Its reason: the hints are the view's own reading of a document
// no other Node test opens a lens with (a lens made with no `hints` opens every package as the viewer's own opening);
// the browser check's rows (tools/lib/spatial_hints_rows.mjs) read the page, the camera and the card.
//
//   node --test tests/spatial_hints.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as T from "../src/three.js";
import { SpatialLens } from "../src/lenses/spatial.js";
import { OWN_OPENING, TRAIL_MODE, chartForms } from "../src/lenses/spatial_hints.js";
import { pictureOf, presetPose, presetsOf } from "../src/lenses/spatial_presets.js";
import { openPackage } from "../src/spatial/package.js";
import { drawnLeft, exchangeLeft, openingLeft, selectLeft, seriesLeft, trailsLeft } from "../src/spatial/presentation.js";
import { parseCharts, readCharts } from "../src/charts/request.js";
import { populationOf, specOf } from "../src/charts/sheet.js";
import { folderResolver } from "../tools/lib/package_folder.mjs";
import { writeBodyPackages } from "../tools/lib/spatial_body_packages.mjs";
import { writeHintPackages } from "../tools/lib/spatial_hints_packages.mjs";
import { writeLevelPair } from "../tools/lib/spatial_grid_packages.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
mkdirSync(path.join(ROOT, "out"), { recursive: true });
const scratch = mkdtempSync(path.join(ROOT, "out", "spatial-hints-"));
test.after(() => rmSync(scratch, { recursive: true, force: true }));
const python = (...args) => spawnSync("python3", ["-I", ...args], { encoding: "utf8" });
const fixtures = path.join(scratch, "fixtures"), packages = path.join(scratch, "packages");
const FIXTURES = ["bodies-in-medium", "comparisons", "populations", "field-rule", "field-exchange"];
assert.equal(python(path.join(ROOT, "tools", "make_replay_fixtures.py"), fixtures, "--only", ...FIXTURES).status, 0);
for (const name of FIXTURES) assert.equal(python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, name), path.join(packages, name)).status, 0, name);
writeBodyPackages(ROOT, fixtures, path.join(scratch, "work"), packages, ["medium-taxon"]);
const HINTED = writeHintPackages(packages, path.join(scratch, "hinted"));

const SCENE = JSON.parse(readFileSync(path.join(ROOT, "data", "architecture", "architecture.scene.json"), "utf8"));
const MACHINES = (file) => JSON.parse(readFileSync(path.join(ROOT, "data", file), "utf8"));
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const folderOf = (name) => HINTED[name] ?? path.join(packages, name);

/**
 * A lens on a package, with no page: `hints` as the page asks for them; `before` is what the page's address asks of the
 * lens as it is made (each setter, before the package is read: src/ui/viewer.js). Resolves once its arms are built.
 */
async function lensOf(name, { hints = true, before = () => {}, species = [] } = {}) {
  const lens = new SpatialLens(null, null, { resolver: folderResolver(folderOf(name)), local: true, document: null, autoplay: false, hints, species, machines: MACHINES });
  before(lens);
  await lens.ready;
  for (let k = 0; k < 600 && !lens.built && !lens.failed && !lens.idle; k += 1) await pause(5);
  await rest(lens);
  return lens;
}
/** The lens at rest: its colour's range read, a model's machine read, its arms built. */
async function rest(lens) {
  for (let k = 0; k < 600 && (lens.reading || lens.bodies.owing || (lens.arms.length && !lens.built)); k += 1) await pause(5);
}
/** The reader's own hint of a package, read afresh. */
const readerHint = async (name) => (await openPackage(folderResolver(folderOf(name)))).hint();

/** What the view holds that a hint may set: the state the "never draw" checks compare. */
const stateOf = (lens) => ({
  arms: lens.arms.map((arm) => arm.run.id),
  comparison: lens.comparing.id,
  time: lens.player.time,
  side: lens.player.side,
  follow: lens.follow,
  colour: lens.colourChoice,
  field: lens.fields.id,
  charts: lens.workbench.charts.map((chart) => chart.chart_id),
  open: lens.workbench.open,
  window: lens.workbench.window,
  preset: lens.hints.camera.chosen?.preset.preset_id ?? null,
});

/** "What the view must never draw" of the hints, each returning what it finds that must not be (empty where nothing is). */
const NEVER = {
  /**
   * A hint applied over the visitor's address: each word the address gave (`asked`: compare, time, colour, field,
   * charts, camera) holds the address's own, never the hint's.
   */
  overAddress(lens, asked) {
    const found = [];
    if (asked.compare !== undefined && lens.comparing.id !== asked.compare) found.push("compare");
    if (asked.time !== undefined && lens.player.time !== asked.time) found.push("time");
    if (asked.colour !== undefined && lens.colourChoice !== asked.colour) found.push("colour");
    if (asked.field !== undefined && lens.fields.id !== asked.field) found.push("field");
    if (asked.charts !== undefined && (JSON.stringify(lens.workbench.charts.map((chart) => chart.chart_id)) !== JSON.stringify(parseCharts(asked.charts).charts.map((chart) => chart.chart_id)) || (parseCharts(asked.charts).closed && lens.workbench.open))) found.push("charts");
    if (asked.camera && lens.hints.camera.chosen) found.push("camera");
    if (asked.centre !== undefined && lens.follow !== (asked.centre === "origin" ? null : asked.centre)) found.push("centre");
    if (asked.runs !== undefined && JSON.stringify(lens.arms.map((arm) => arm.run.id)) !== JSON.stringify(asked.runs.split(","))) found.push("runs");
    return found;
  },
  /** A hint's chart with a scale, or with a stretch of time: every chart the hint put on the bench has none, and the bench no window. */
  scaleOrWindow(lens, hint) {
    const ids = new Set(hint.charts.map((chart) => chart.chart_id)), found = [];
    for (const chart of lens.workbench.charts) if (ids.has(chart.chart_id) && chart.scale !== null) found.push(`${chart.chart_id}: a scale`);
    if (lens.hints.applied?.charts && lens.workbench.window !== null) found.push("a stretch of time");
    return found;
  },
  /**
   * A series spread over a population's members: each hinted chart on the bench charts the hint's series as named, no
   * more, and a series on a population's track that names no member gives no row (`specs`: the sheet's, by chart id).
   */
  spreadOverMembers(lens, hint, specs) {
    const found = [], named = new Map(hint.charts.map((chart) => [chart.chart_id, chart]));
    for (const chart of lens.workbench.charts) {
      const own = named.get(chart.chart_id);
      if (!own) continue;
      const key = (one) => `${one.track_id}@${one.entity_id ?? ""}/${one.member_id ?? ""}~${one.worked ?? ""}`;
      if (chart.series.map(key).join("|") !== own.series.map(key).join("|")) found.push(`${chart.chart_id}: other series than the hint's`);
      for (const row of specs.get(chart.chart_id)?.rows ?? []) {
        const asked = chart.series[row.of], track = lens.arms.map((arm) => arm.run.tracks.get(asked.track_id)).find(Boolean);
        if (track && populationOf(track) && !asked.entity_id) found.push(`${chart.chart_id}: a row of ${row.entity_id} of a series that names no member`);
      }
    }
    return found;
  },
  /**
   * The four additions to an opening (section 18.19), each against what the reader says a run shown can give: a way of
   * drawing the field shown that a run shown cannot take; marks of a track no run shown records as an exchange; trails of
   * an entity no run shown records a place of; a card open on a part no run shown declares.
   */
  fourHonest(lens) {
    const found = [];
    const entry = { field_id: lens.fields.id, drawn: [...lens.fields.drawn] };
    if (lens.fields.id && lens.arms.some((arm) => arm.run.fields?.has(lens.fields.id) && drawnLeft(entry, arm.run.view))) found.push("a way the field cannot take");
    if (lens.exchanges.id && !lens.arms.some((arm) => exchangeLeft({ track_id: lens.exchanges.id }, arm.run.view) === null)) found.push("marks of a track that is no exchange");
    if (lens.trails.mode && !lens.arms.some((arm) => trailsLeft(lens.trails.entity, arm.run.view) === null)) found.push("a trail with no place");
    const chosen = lens.selected ? /^spatial:([^:]+):(.+)$/.exec(lens.selected) : null;
    if (chosen && !lens.arms.some((arm) => arm.run.id === chosen[1] && selectLeft(chosen[2], arm.run.view) === null)) found.push("a card of a part not declared");
    return found;
  },
  /** A dropped document applied (or one that could not be read): the view holds what a lens with no hints holds. */
  droppedApplied(lens, bare) {
    const a = stateOf(lens), b = stateOf(bare);
    const four = (one) => ({ drawn: one.fields.id ? [...one.fields.drawn] : null, exchange: one.exchanges.id, trails: one.trails.mode, selected: one.selected });
    return [...Object.keys(a).filter((key) => JSON.stringify(a[key]) !== JSON.stringify(b[key])), ...(JSON.stringify(four(lens)) === JSON.stringify(four(bare)) ? [] : ["the four"])];
  },
};

test("the hint the view reads is the reader's own, and a lens whose maker asks for none opens every package as the viewer's own opening", async () => {
  for (const name of ["bodies-in-medium", "comparisons", "medium-dropped", "medium-unread", "populations"]) {
    const lens = await lensOf(name), bare = await lensOf(name, { hints: false });
    assert.deepEqual(lens.hints.found, await readerHint(name), name);
    assert.equal(bare.hints.found, null, `${name}: read by a lens that asks for no hints`);
    assert.equal(bare.hints.words(), null, name);
    // A lens that asks for none opens as the reader's own opening says, at the run's start, with nothing chosen.
    assert.deepEqual(stateOf(bare).arms, bare.pkg.opening.arms.map((arm) => arm.run_id).filter(Boolean), name);
    assert.deepEqual([bare.player.time, bare.follow, bare.colourChoice, bare.fields.id, bare.workbench.charts.length, bare.hints.camera.chosen], [bare.player.start, null, null, null, 0, null], name);
  }
  // A package with no document: none, and nothing said.
  const none = await lensOf("populations");
  assert.equal(none.hints.found.status, "none");
  assert.equal(none.hints.words(), null);
});

test("a hinted package opens as its hint asks, once, and says so: the runs or the comparison, the time and its side, the camera, the centre, the colour, the field and the charts", async () => {
  for (const name of ["bodies-in-medium", "comparisons"]) {
    const lens = await lensOf(name), hint = await readerHint(name), opening = hint.opening;
    const document = lens.pkg.presentation.document;
    // The runs: a comparison's arms as the view opens one, or the runs named; the view's record of its opening is the hint's.
    assert.deepEqual(stateOf(lens).arms, opening.arms.map((arm) => arm.run_id).filter(Boolean), name);
    assert.equal(lens.comparing.id, opening.comparison_id, name);
    assert.equal(lens.opening.hinted, true, name);
    assert.deepEqual(lens.openingWords(), [], `${name}: no word that it opened on the package's first comparison`);
    // The time, on its side, held against the first run shown; the playhead paused there, as an address's time is.
    assert.deepEqual([lens.player.time, lens.player.side, lens.player.playing], [opening.time_s, opening.side, false], name);
    // The camera's preset (placed by the page at its first frame), the part kept in the middle, the colour, the field.
    assert.equal(lens.hints.camera.chosen?.preset.preset_id, opening.camera_preset_id, name);
    assert.equal(lens.follow, opening.centre_on, name);
    assert.equal(lens.colourChoice, opening.colour_by.track_id, name);
    assert.equal(lens.colouring?.trackId, opening.colour_by.track_id, `${name}: its range read, as a visitor's colour is`);
    assert.equal(lens.fields.id, opening.fields[0] ?? null, name);
    // The charts, in their order on the bench, in the viewer's one form: what readCharts reads of them for a hint asking.
    assert.deepEqual(lens.workbench.charts, readCharts(chartForms(hint.charts), { asks: "hint" }).charts, name);
    assert.deepEqual(lens.workbench.charts.map((chart) => chart.chart_id), hint.charts.filter((chart) => chart.opened).map((chart) => chart.chart_id), name);
    assert.equal(lens.workbench.open, true, name);
    // Said: "Opened as the package suggests", the producer's sentence as the package's words, and the press offered.
    const words = lens.hints.words();
    assert.match(words.head, /^Opened as the package suggests: /, name);
    assert.equal(words.says, `“${hint.says}”`, name);
    assert.equal(words.own, true, name);
    // What a run shown cannot give is left out for that run and said: the reader's own words, of each run actually shown.
    const left = lens.arms.flatMap((arm) => [...openingLeft(document, arm.run.view), ...hint.charts.flatMap((chart) => chart.series.map((series) => seriesLeft(series, arm.run.view, chart.kind)).filter(Boolean))]);
    assert.equal(lens.hints.left.length, left.length, name);
    for (const says of left) assert.ok(words.left.some((line) => line.includes(says)), `${name}: ${says}`);
  }
  // comparisons is wrong against one of its runs (with-inertia records no speed): said for that run, by its label.
  const compared = await lensOf("comparisons"), other = compared.arms.find((arm) => !arm.run.tracks.has("speed"));
  assert.ok(other && compared.hints.words().left.some((line) => line.startsWith(`Left out for “${other.label}”: `)));
});

test("the address wins word by word: what it names stands, and the hint gives the rest", async () => {
  const hint = await readerHint("bodies-in-medium");
  // A time, and the hint's camera, centre, colour, field and charts.
  const timed = await lensOf("bodies-in-medium", { before: (lens) => lens.seek(0.25) });
  assert.deepEqual(NEVER.overAddress(timed, { time: 0.25 }), []);
  assert.deepEqual([timed.follow, timed.colourChoice, timed.fields.id, timed.hints.camera.chosen?.preset.preset_id], [hint.opening.centre_on, hint.opening.colour_by.track_id, hint.opening.fields[0], hint.opening.camera_preset_id]);
  assert.deepEqual(timed.hints.kept, ["time"]);
  assert.match(timed.hints.words().kept, /^The address chose the time itself: the package's is not applied\.$/);
  // A colour, a field, the charts, and the camera's words: each the address's.
  const asked = { colour: "stock", charts: "line(stock@body-3)", camera: true };
  const chosen = await lensOf("bodies-in-medium", { before: (lens) => (lens.setColourBy(asked.colour), lens.setCharts(asked.charts), lens.setOpening(null, { camera: true })) });
  assert.deepEqual(NEVER.overAddress(chosen, asked), []);
  assert.deepEqual(chosen.hints.kept.sort(), ["charts", "colour", "preset"]);
  // The address's colour is not sampled from the hint's field: the field is not shown over it, and that is said.
  assert.equal(chosen.fields.id, null);
  assert.ok(chosen.hints.left.some((item) => item.says.includes("the address's colour")));
  const fielded = await lensOf("bodies-in-medium", { before: (lens) => lens.setField("level;across=x") });
  assert.deepEqual(NEVER.overAddress(fielded, { field: "level" }), []);
  assert.equal(fielded.fields.axis, 0, "the address's own way of drawing it");
  // A comparison: its arms; the hint's time is held against another run, which is not the first shown, so it is left out and said.
  const compareHint = await readerHint("comparisons"), other = compareHint.opening.comparison_id === "held-against-changed" ? "across-drag" : "held-against-changed";
  const compared = await lensOf("comparisons", { before: (lens) => lens.setComparison(other) });
  assert.deepEqual(NEVER.overAddress(compared, { compare: other }), []);
  const first = compared.arms[0].run.id;
  if (first !== compareHint.opening.run_id) {
    assert.equal(compared.player.time, compared.player.start);
    assert.ok(compared.hints.words().left.some((line) => line.startsWith("Not applied: its time") && line.includes(compareHint.opening.run_id)));
  }
  // What each of these runs cannot give is the reader's word for these runs, not for the hint's own.
  const document = compared.pkg.presentation.document;
  for (const arm of compared.arms) for (const says of openingLeft(document, arm.run.view)) assert.ok(compared.hints.left.some((item) => item.run === arm.label && item.says === says), says);
  // The planted fault: a view that applies the hint over the address is caught, word by word.
  const blind = () => ({ runs: false, time: false, preset: false, colour: false, field: false, charts: false });
  const over = await lensOf("bodies-in-medium", { before: (lens) => (lens.seek(0.25), lens.setColourBy(asked.colour), lens.setCharts(asked.charts), lens.setOpening(null, { camera: true }), (lens.hints.given = blind)) });
  assert.deepEqual(NEVER.overAddress(over, { time: 0.25, ...asked }).sort(), ["camera", "charts", "colour", "time"]);
  // The charts closed (`charts=none`), the part kept in the middle (`centre`; `origin` for none) and the runs shown
  // (`runs`), each the address's (VIEWER_AND_PACKAGER.md, section 18.26), the hint's own kept and said; and written back.
  const closed = { charts: "none", centre: "body-1" };
  const shut = await lensOf("bodies-in-medium", { before: (lens) => (lens.setCharts(closed.charts), lens.setCentre(closed.centre)) });
  assert.deepEqual([NEVER.overAddress(shut, closed), shut.workbench.open, shut.workbench.charts.length, shut.follow, shut.centreRefusal], [[], false, 0, "body-1", null]);
  assert.deepEqual(shut.hints.kept, ["centre", "charts"]);
  assert.match(shut.hints.words().kept, /^The address chose the part kept in the middle and the charts itself: the package's are not applied\.$/);
  assert.deepEqual([shut.address().charts, shut.address().centre], ["none", "body-1"]);
  shut.workbench.toggle(true); // the visitor opens the bench: the closed word goes, the charts are written
  assert.match(shut.address().charts, /^line\(/);
  shut.workbench.toggle(false);
  assert.equal(shut.address().charts, "none", "closed again by the visitor, over a hint that asks for charts");
  const origin = await lensOf("bodies-in-medium", { before: (lens) => lens.setCentre("origin") });
  assert.deepEqual([NEVER.overAddress(origin, { centre: "origin" }), origin.follow, origin.centreRefusal, origin.address().centre], [[], null, null, "origin"]);
  // An id no run shown declares is said, and not applied (nor the hint's in its place); one with no frame of its own likewise.
  const unknown = await lensOf("bodies-in-medium", { before: (lens) => lens.setCentre("no-such-body") });
  assert.deepEqual([unknown.follow, /“no-such-body” in the middle, which no run shown declares: it is not applied\.$/.test(unknown.centreRefusal ?? "")], [null, true]);
  const frameless = await lensOf("bodies-in-medium", { before: (lens) => lens.setCentre("medium") });
  assert.deepEqual([frameless.follow, /which has no frame of its own to keep there: it is not applied\.$/.test(frameless.centreRefusal ?? "")], [null, true]);
  // Where no hint asks for charts or a centre, a closed bench and nothing kept in the middle stay unsaid, as before.
  const bare = await lensOf("bodies-in-medium", { hints: false, before: (lens) => lens.setCharts("none") });
  assert.deepEqual([bare.address().charts, bare.address().centre], [null, null]);
  // The runs: those the address names, the hint's comparison kept; one the package has not is said.
  const ran = await lensOf("comparisons", { before: (lens) => lens.setRuns("drag-doubled,with-inertia") });
  assert.deepEqual([NEVER.overAddress(ran, { runs: "drag-doubled,with-inertia" }), ran.hints.kept.includes("runs"), ran.address().runs], [[], true, "drag-doubled,with-inertia"]);
  const strange = await lensOf("comparisons", { before: (lens) => lens.setRuns("no-such-run,with-inertia") });
  assert.deepEqual([strange.arms.map((arm) => arm.run.id), /“no-such-run”/.test(strange.runsRefusal ?? "")], [["with-inertia"], true]);
  // The planted fault: the hint applied over these words (each ignored).
  const blinder = () => ({ runs: false, time: false, preset: false, colour: false, field: false, charts: false, centre: false });
  const overShut = await lensOf("bodies-in-medium", { before: (lens) => (lens.setCharts(closed.charts), lens.setCentre(closed.centre), (lens.hints.given = blinder)) });
  assert.deepEqual(NEVER.overAddress(overShut, closed).sort(), ["centre", "charts"]);
  const overRan = await lensOf("comparisons", { before: (lens) => (lens.setRuns("drag-doubled,with-inertia"), (lens.runsShown = (ids) => ids)) });
  assert.deepEqual(NEVER.overAddress(overRan, { runs: "drag-doubled,with-inertia" }), ["runs"]);
  // The link to the view as it stands opens the same view cold, with nothing of the hint coming back. The visitor lets go of what the hint set (the field, the colour, what moved, the trails, the charts), keeps another
  // part in the middle and moves the playhead; the link's words (spatial_link.js, linkWords) are told to a new lens as the
  // page tells an address's (src/ui/viewer.js, packageWords).
  const sender = await lensOf("bodies-in-medium");
  sender.setField(null);
  await sender.setColour(null);
  sender.setExchange(null);
  sender.setTrails(null);
  sender.workbench.toggle(false);
  sender.setFollow("body-2");
  sender.seek(0.75, "at");
  await rest(sender);
  // With no page there is no camera: the camera's words are the browser check's (the rows that begin "link:"), and so is
  // the preset, which a lens with no stage holds chosen. The charts a closed bench keeps are not the link's to carry.
  const held = (lens) => ({ ...stateOf(lens), preset: undefined, charts: lens.workbench.open ? stateOf(lens).charts : [], exchange: lens.exchanges.id, trails: lens.trails.mode, path: lens.paths.mode, body: lens.bodies.address() });
  const words = sender.link();
  assert.deepEqual([words.opening, words.field, words.colour, words.exchange, words.trails, words.charts, words.centre, words.time], ["viewer", null, null, null, null, null, "body-2", "0.75"]);
  const told = (link) => (lens) => {
    for (const [name, value] of Object.entries({ body: "setBody", path: "setPath", field: "setField", exchange: "setExchange", trails: "setTrails", population: "setPopulation", charts: "setCharts", compare: "setComparison", space: "setSpace", runs: "setRuns", centre: "setCentre" })) if (link[name]) lens[value](link[name]);
    if (link.colour) lens.setColourBy(link.colour);
    if (link.time) lens.seek(Number(link.time), link.side === "before" ? "before" : "at");
    lens.setOpening(link.opening ?? null, { camera: null, select: Boolean(link.select) });
  };
  const receiver = await lensOf("bodies-in-medium", { before: told(words) });
  assert.deepEqual(held(receiver), held(sender));
  assert.equal(receiver.hints.words().status, "read");
  assert.equal(receiver.hints.declined, "address");
  // The planted fault: the link without the viewer's own opening; the hint gives back what the visitor let go.
  const { opening: _opening, ...lacking } = words;
  assert.notDeepEqual(held(await lensOf("bodies-in-medium", { before: told(lacking) })), held(sender), "planted: the link without opening=viewer");
});

test("applied once: never again after the visitor's change, a rebuild, a comparison chosen, or a settle asked again", async () => {
  const lens = await lensOf("comparisons"), hint = await readerHint("comparisons");
  assert.equal(lens.hints.spent, true);
  // The visitor lets the colour go and moves the playhead: a rebuild of the same runs gives neither back.
  await lens.setColour(null);
  lens.seek(0.25);
  lens.setArms(lens.arms.map((arm) => arm.run.id));
  await rest(lens);
  assert.deepEqual([lens.colourChoice, lens.player.time], [null, 0.25]);
  // A comparison chosen: its arms, and nothing of the hint's.
  lens.setComparison("held-against-changed");
  await rest(lens);
  assert.equal(lens.comparing.id, "held-against-changed");
  assert.deepEqual([lens.colourChoice, lens.player.time], [null, 0.25]);
  // A settle asked again changes nothing; with its once spent anew (the planted fault) it would give the colour back.
  lens.hints.settle();
  assert.equal(lens.colourChoice, null);
  lens.hints.spent = false;
  lens.hints.settle();
  assert.equal(lens.colourChoice, hint.opening.colour_by.track_id, "the planted fault: applied twice");
  // Where no arm of the opening is a run, the hint is spent with none settled: runs chosen later are the visitor's alone.
  const idle = await lensOf("comparisons-no-run"), idleHint = await readerHint("comparisons-no-run");
  assert.equal(idleHint.status, "read");
  assert.deepEqual([idle.arms.length, Boolean(idle.idle), idle.hints.spent], [0, true, true]);
  assert.match(idle.hints.words().head, /^The package suggests an opening in which no arm is a run/);
  idle.setArms([idle.runs.find((run) => run.tracks.has(idleHint.opening.colour_by.track_id)).id]);
  await rest(idle);
  assert.deepEqual([idle.built, idle.follow, idle.colourChoice], [true, null, null], "runs the visitor chose get nothing of the hint");
});

test("the viewer's own opening: the address's word and the card's press give the same picture, and the address keeps the word", async () => {
  for (const name of ["bodies-in-medium", "comparisons"]) {
    const asked = await lensOf(name, { before: (lens) => lens.setOpening(OWN_OPENING) }), bare = await lensOf(name, { hints: false });
    assert.deepEqual(stateOf(asked), stateOf(bare), `${name}: the word`);
    assert.equal(asked.address().opening, OWN_OPENING);
    assert.match(asked.hints.words().head, /The address asks for the viewer's own opening \(opening=viewer\)/);
    const pressed = await lensOf(name);
    assert.notDeepEqual(stateOf(pressed), stateOf(bare), `${name}: hinted before the press`);
    pressed.setOpening(OWN_OPENING);
    await rest(pressed);
    assert.deepEqual(stateOf(pressed), stateOf(bare), `${name}: the press`);
    assert.equal(pressed.address().opening, OWN_OPENING);
    assert.equal(pressed.opening, pressed.pkg.opening);
    assert.match(pressed.hints.words().head, /^Opened as the viewer opens any package, as asked/);
    // A hinted opening carries no word of its own: the address names the opening only where the viewer's own was asked for.
    assert.equal(Object.hasOwn((await lensOf(name)).address(), "opening"), false);
  }
  // A word of the opening this viewer does not read is said, and the package opens as it suggests.
  const unknown = await lensOf("bodies-in-medium", { before: (lens) => lens.setOpening("package") });
  assert.match(unknown.hints.words().unknown, /opening=package is no word this viewer reads/);
  assert.equal(unknown.hints.applied !== null, true);
});

test("a dropped document is said with its note, and one that could not be read with its problem: each opens as the viewer opens any package", async () => {
  for (const name of ["medium-dropped", "medium-unread"]) {
    const lens = await lensOf(name), bare = await lensOf(name, { hints: false }), words = lens.hints.words();
    assert.deepEqual(NEVER.droppedApplied(lens, bare), [], name);
    assert.equal(words.own, false, name);
    if (name === "medium-dropped") {
      assert.equal(words.note.code, "presentation.dropped");
      assert.equal(words.note.says, lens.pkg.notes.find((note) => note.code === "presentation.dropped").says);
    } else assert.deepEqual(words.problems.map((item) => item.code), ["document.digest"]);
  }
  // The planted fault: the dropped document applied as if it were read (the fixture's own reading put in its place).
  const whole = await readerHint("bodies-in-medium");
  const applied = await lensOf("medium-dropped", { before: (lens) => { const read = lens.hints.read.bind(lens.hints); lens.hints.read = async () => { await read(); lens.hints.found = whole; }; } });
  const bare = await lensOf("medium-dropped", { hints: false });
  // (Turned on 10 December 2026, the view's round on the four additions: the fixture's reading now names the four, and the
  // check sees them applied too, "the four"; before, the list ended at "time".)
  assert.deepEqual(NEVER.droppedApplied(applied, bare).sort(), ["charts", "colour", "field", "follow", "open", "preset", "the four", "time"]);
});

test("never a hint's chart with a scale or a stretch of time, and never a series spread over a population's members", async () => {
  const lens = await lensOf("bodies-in-medium"), hint = await readerHint("bodies-in-medium");
  assert.deepEqual(NEVER.scaleOrWindow(lens, hint), []);
  // The one form a hint's chart is opened in holds no scale, whatever the chart carries.
  assert.ok(chartForms(hint.charts.map((chart) => ({ ...chart, scale: [0, 1] }))).every((form) => !Object.hasOwn(form, "scale")));
  // Planted: a scale on a hinted chart, and a stretch of time on the bench.
  lens.workbench.charts = lens.workbench.charts.map((chart, k) => (k ? chart : { ...chart, scale: [0, 1] }));
  assert.deepEqual(NEVER.scaleOrWindow(lens, hint), [`${hint.charts[0].chart_id}: a scale`]);
  lens.workbench.charts = lens.workbench.charts.map((chart) => ({ ...chart, scale: null }));
  lens.workbench.window = [0, 0.5];
  assert.deepEqual(NEVER.scaleOrWindow(lens, hint), ["a stretch of time"]);
  // A population's quantity charted with no member: left out for the run and said, no row; the member named is charted.
  const crowd = await lensOf("populations-hinted"), crowdHint = await readerHint("populations-hinted");
  const specs = new Map();
  for (const chart of crowd.workbench.charts) specs.set(chart.chart_id, await specOf(chart, crowd.workbench.context()));
  assert.deepEqual(NEVER.spreadOverMembers(crowd, crowdHint, specs), []);
  const spread = crowdHint.charts.find((chart) => chart.series.some((series) => series.entity_id === null)), one = crowdHint.charts.find((chart) => chart !== spread);
  assert.equal(specs.get(spread.chart_id).rows.length, 0);
  assert.ok(specs.get(one.chart_id).rows.length > 0);
  assert.ok(crowd.hints.words().left.some((line) => line.includes(seriesLeft(spread.series[0], crowd.arms[0].run.view, null))));
  // Planted: the series spread over the members the run's first table lists, and a row drawn of the series that names none.
  const members = (await crowd.arms[0].run.population("bodies", crowd.player.time)).numbers;
  crowd.workbench.charts = crowd.workbench.charts.map((chart) => (chart.chart_id === spread.chart_id ? { ...chart, series: [...members].slice(0, 3).map((n) => ({ ...chart.series[0], entity_id: `bodies:${n}` })) } : chart));
  assert.deepEqual(NEVER.spreadOverMembers(crowd, crowdHint, specs), [`${spread.chart_id}: other series than the hint's`]);
  crowd.workbench.charts = crowd.workbench.charts.map((chart) => (chart.chart_id === spread.chart_id ? { ...chart, series: spread.series.map((series) => ({ ...series })) } : chart));
  specs.set(spread.chart_id, { rows: [{ of: 0, entity_id: "bodies:0" }] });
  assert.equal(NEVER.spreadOverMembers(crowd, crowdHint, specs).length, 1);
  // Past the first 8 charts, or of a kind no table has: listed and said, never opened over the limit.
  const listed = await lensOf("medium-listed"), listedHint = await readerHint("medium-listed");
  assert.equal(listed.workbench.charts.length, listedHint.charts.filter((chart) => chart.opened).length);
  for (const chart of listedHint.charts) for (const said of chart.said) assert.ok(listed.hints.words().listed.some((line) => line.endsWith(said)), said);
});

test("camera presets: offered in each run shown that declares the preset's frame, and placed by hand where the preset puts the camera", async () => {
  const hint = await readerHint("comparisons"), lens = await lensOf("comparisons");
  const offered = lens.hints.camera.offered();
  assert.deepEqual(offered.map((item) => item.id), lens.arms.flatMap((arm) => hint.presets.map((preset) => `${arm.run.id}/${preset.preset_id}`)));
  assert.ok(offered.every((item) => item.label === `${item.preset.label} · ${item.arm.label}`), "named by its run beside another");
  // A frame a run does not declare: not offered for it.
  const stranger = { ...hint.presets[0], preset_id: "far", frame_id: "no-such-frame" };
  assert.deepEqual(presetsOf(lens.arms, [stranger]), []);
  // Where a world preset puts the camera, by hand: uncentred at (place - origin) x scale beside the arm; centred, about the middle.
  const [preset] = hint.presets, pose = presetPose(lens.arms[0].run, preset, 0.25);
  assert.deepEqual([pose.position, pose.target, pose.up], [preset.position, preset.target, preset.up]);
  const out = { position: new T.Vector3(), target: new T.Vector3(), up: new T.Vector3() }, origin = [1, 2, 3];
  pictureOf(pose, { origin, scale: 0.5, offset: -4, centred: false }, out);
  assert.deepEqual(out.position.toArray(), [-4 + (preset.position[0] - 1) * 0.5, (preset.position[1] - 2) * 0.5, (preset.position[2] - 3) * 0.5]);
  assert.deepEqual(out.target.toArray(), [-4 + (preset.target[0] - 1) * 0.5, (preset.target[1] - 2) * 0.5, (preset.target[2] - 3) * 0.5]);
  pictureOf(pose, { origin, scale: 0.5, offset: -4, centred: true }, out);
  assert.deepEqual(out.target.toArray(), [-4, 0, 0]);
  assert.deepEqual(out.position.toArray(), [-4 + (preset.position[0] - preset.target[0]) * 0.5, (preset.position[1] - preset.target[1]) * 0.5, (preset.position[2] - preset.target[2]) * 0.5]);
  // With no page, nothing waits on a camera; the preset chosen is the hint's, in the first run shown that declares its frame.
  assert.equal(lens.hints.pending, false);
  assert.equal(lens.hints.camera.chosen.arm, lens.arms[0]);
  assert.match(lens.hints.camera.words(), new RegExp(`^The camera looks from “${preset.label}”, a place the package suggests\\.`));
  lens.hints.camera.leave("the camera was moved");
  assert.equal(lens.hints.camera.words(), `The camera no longer looks from “${preset.label}”: the camera was moved.`);
});

test("the whole picture by itself: medium-taxon opens with no word as far as the hints reach, drawn by its models", async () => {
  const lens = await lensOf("medium-taxon", { species: SCENE.species }), hint = await readerHint("medium-taxon");
  assert.ok(lens.bodies.id, "drawn by the model its entries name");
  assert.deepEqual([stateOf(lens).arms, lens.player.time, lens.follow, lens.colourChoice, lens.fields.id, lens.hints.camera.chosen?.preset.preset_id], [hint.opening.arms.map((arm) => arm.run_id), hint.opening.time_s, hint.opening.centre_on, hint.opening.colour_by.track_id, hint.opening.fields[0], hint.opening.camera_preset_id]);
  // The part kept in the middle is drawn by the model: the picture is fitted to the model, as the view fits one kept so.
  assert.ok(lens.scale > lens.whole);
  assert.deepEqual(lens.hints.left, []);
});

test("the four additions to an opening: each applied once in the viewer's one form, the address winning word by word, what a run cannot give left out and said where it would stand, never drawn otherwise (VIEWER_AND_PACKAGER.md, section 18.19)", async () => {
  // bodies-in-medium names all four: its level seen through, what every body took, every body's trail of its first body's
  // kind, and that body's card open; each in the form the address gives it, so that the address then shows the picture.
  const hint = await readerHint("bodies-in-medium"), opening = hint.opening, entry = opening.fields_drawn[0], lens = await lensOf("bodies-in-medium");
  assert.deepEqual([lens.fields.id, [...lens.fields.drawn], lens.fields.address()], [entry.field_id, entry.drawn, `${entry.field_id};drawn=${entry.drawn.join("+")}`]);
  // What moved, for every body (no entity named), over the viewer's own stretch: a stretch of time is never a hint's.
  assert.deepEqual([lens.exchanges.id, lens.exchanges.whose, lens.exchanges.stretch, lens.exchanges.length, lens.exchanges.address()], [opening.exchange.track_id, opening.exchange.entity_id, "sofar", null, opening.exchange.track_id]);
  // The trails, in the viewer's own way (a trail's length is never a hint's), of the named body's kind.
  assert.deepEqual([lens.trails.mode, lens.trails.entity, lens.trails.address()], [TRAIL_MODE, opening.trails_of.entity_id, `${TRAIL_MODE}@${opening.trails_of.entity_id}`]);
  // The part's card: chosen as the page chooses one (a lens with no page chooses it itself).
  assert.equal(lens.selected, `spatial:${opening.run_id}:${opening.select.entity_id}`);
  assert.deepEqual(NEVER.fourHonest(lens), []);
  const words = lens.hints.words();
  for (const said of [`the field “`, "shown as a volume", "what moved, “", "of every body", "the trails of every body of the kind of “", "the card of “"]) assert.ok(words.head.includes(said), said);
  assert.deepEqual([lens.fields.hinted, lens.exchanges.hinted, lens.trails.hinted], [null, null, null], "nothing left out, nothing said at the lines");

  // The address wins word by word: its field (no ways: the viewer's default), what moved of another body, the trails of
  // another body's kind in another way, and a part chosen; the card says it chose them itself.
  const chosen = await lensOf("bodies-in-medium", { before: (one) => (one.setField(entry.field_id), one.setExchange(`${opening.exchange.track_id};whose=body-1`), one.setTrails("whole@body-2"), one.setOpening(null, { select: true })) });
  assert.deepEqual([[...chosen.fields.drawn], chosen.exchanges.whose, chosen.trails.mode, chosen.trails.entity, chosen.selected], [["slice"], "body-1", "whole", "body-2", null]);
  assert.deepEqual(chosen.hints.kept, ["field", "exchange", "trails", "select"]);
  assert.match(chosen.hints.words().kept, /^The address chose the field, what moved, the trails and the part chosen itself: the package's are not applied\.$/);
  // Planted: the four applied over the address (the hint's once spent anew, with nothing the address gave): caught.
  chosen.hints.spent = false;
  chosen.hints.given = () => ({ runs: true, time: true, preset: true, colour: true, field: false, exchange: false, trails: false, select: false, charts: true });
  chosen.hints.settle();
  assert.notDeepEqual([[...chosen.fields.drawn], chosen.exchanges.whose, chosen.trails.mode, chosen.trails.entity, chosen.selected], [["slice"], "body-1", "whole", "body-2", null], "planted: the four applied over the address");

  // comparisons: wrong against its runs in three of the four. None applied; each run's reason said by its name.
  const compared = await lensOf("comparisons"), cHint = await readerHint("comparisons"), cOpening = cHint.opening;
  assert.deepEqual([compared.exchanges.id, compared.trails.mode, compared.selected], [null, null, null]);
  for (const arm of compared.arms) {
    for (const says of [exchangeLeft(cOpening.exchange, arm.run.view), trailsLeft(cOpening.trails_of.entity_id, arm.run.view), selectLeft(cOpening.select.entity_id, arm.run.view)].filter(Boolean)) assert.ok(compared.hints.words().left.some((line) => line.startsWith(`Left out for “${arm.label}”: `) && line.includes(says)), says);
  }
  assert.deepEqual(NEVER.fourHonest(compared), []);
  // Planted, each caught by its check: marks of a track no run records as an exchange; a trail of an entity with no place;
  // a card open on a part no run declares.
  compared.exchanges.id = cOpening.exchange.track_id;
  assert.deepEqual(NEVER.fourHonest(compared), ["marks of a track that is no exchange"]);
  compared.exchanges.id = null;
  [compared.trails.mode, compared.trails.entity] = [TRAIL_MODE, cOpening.trails_of.entity_id];
  assert.deepEqual(NEVER.fourHonest(compared), ["a trail with no place"]);
  [compared.trails.mode, compared.trails.entity] = [null, null];
  compared.selected = `spatial:${compared.arms[0].run.id}:${cOpening.select.entity_id}`;
  assert.deepEqual(NEVER.fourHonest(compared), ["a card of a part not declared"]);
  compared.selected = null;

  // rule-drawn: its level shown first as a volume (a rule takes none) and as "glow" (a word no reader knows): drawn as the
  // viewer's default, each said where the field's line stands in the reader's words, and the word in the card's list.
  const rule = await lensOf("rule-drawn"), rHint = await readerHint("rule-drawn"), rEntry = rHint.opening.fields_drawn[0];
  assert.deepEqual([rule.fields.id, [...rule.fields.drawn], rEntry.drawn, rEntry.said.length, rEntry.left.length], [rEntry.field_id, ["slice"], ["volume"], 1, 1]);
  assert.deepEqual(rule.fields.hinted, { id: rEntry.field_id, notes: [...rEntry.said, ...rule.arms.map((arm) => `Left out for “${arm.label}”: ${drawnLeft(rEntry, arm.run.view).says}.`)] });
  assert.ok(rule.hints.words().listed.some((line) => line.endsWith(rEntry.said[0])));
  assert.deepEqual(NEVER.fourHonest(rule), []);
  rule.fields.drawn.add("volume"); // planted: a way the reader left out, drawn all the same
  assert.deepEqual(NEVER.fourHonest(rule), ["a way the field cannot take"]);
  rule.fields.drawn.delete("volume");
  // The visitor's next choice of the field lets the hint's words go: they were of the opening.
  rule.setField(rEntry.field_id);
  assert.equal(rule.fields.hinted, null);

  // exchange-pair: two runs shown, each of three of the four given by one alone. Each is applied where a run gives it, and
  // left out for the other run, said where its line stands (the exchange's, the trails') in the reader's words.
  const pair = await lensOf("exchange-pair"), pOpening = (await readerHint("exchange-pair")).opening;
  const [crowd, taken] = pair.arms;
  assert.deepEqual([pair.arms.length, pair.exchanges.id, pair.exchanges.whose, pair.trails.mode, pair.trails.entity, pair.selected], [2, pOpening.exchange.track_id, pOpening.exchange.entity_id, TRAIL_MODE, pOpening.trails_of.entity_id, `spatial:${crowd.run.id}:${pOpening.select.entity_id}`]);
  assert.deepEqual(pair.exchanges.hinted, { id: pOpening.exchange.track_id, notes: [`Left out for “${crowd.label}”: ${exchangeLeft(pOpening.exchange, crowd.run.view)}.`] });
  assert.deepEqual(pair.trails.hinted, { entity: pOpening.trails_of.entity_id, notes: [`Left out for “${taken.label}”: ${trailsLeft(pOpening.trails_of.entity_id, taken.run.view)}.`] });
  assert.ok(pair.hints.words().left.some((line) => line.startsWith(`Left out for “${taken.label}”: `) && line.includes(selectLeft(pOpening.select.entity_id, taken.run.view))));
  assert.deepEqual(NEVER.fourHonest(pair), []);

  // Two arms and a volume that one alone can take (level-pair: bodies-in-medium's swimming, its level on a grid, beside
  // field-rule's level, given by a rule; section 18.21): that arm draws the volume, the other its slice, the viewer's
  // default for a way its field cannot take, and its field's line says so in the reader's words (fallbackOf).
  const pairFolder = writeLevelPair(path.join(packages, "field-rule"), path.join(packages, "bodies-in-medium"), path.join(scratch, "level-pair"));
  const two = new SpatialLens(null, null, { resolver: folderResolver(pairFolder), local: true, document: null, autoplay: false, machines: MACHINES });
  await two.ready;
  two.setArms(["swimming", "level"]);
  for (let k = 0; k < 600 && !two.built; k += 1) await pause(5);
  two.setField("level;drawn=volume");
  await rest(two);
  const [gridArm, ruleArm] = two.arms, waysOf = (arm) => [...(two.fields.of(arm)?.drawings.keys() ?? [])];
  assert.deepEqual([[...two.fields.drawn], [...two.fields.drawnIn(gridArm)], [...two.fields.drawnIn(ruleArm)], waysOf(gridArm), waysOf(ruleArm)], [["volume"], ["volume"], ["slice"], ["volume"], ["slice"]]);
  assert.deepEqual([two.fields.fallbackOf(gridArm), two.fields.fallbackOf(ruleArm)], [null, drawnLeft({ field_id: "level", drawn: ["volume"] }, ruleArm.run.view).says]);
  // Planted: the arms given the choice as it is (as before this round): the arm that cannot take a volume draws nothing.
  two.fields.drawnIn = () => new Set(two.fields.drawn);
  two.fields.prepare();
  assert.deepEqual(waysOf(ruleArm), ["volume"], "planted: the rule's arm given a volume, which it draws nothing of");
  two.dispose();

  // The viewer's own opening: by the address's word none of the four is applied, and the card's press lets go of all four.
  const asked = await lensOf("bodies-in-medium", { before: (one) => one.setOpening("viewer") }), pressed = await lensOf("bodies-in-medium");
  pressed.hints.ownOpening();
  await rest(pressed);
  for (const one of [asked, pressed]) assert.deepEqual([one.fields.id, one.exchanges.id, one.trails.mode, one.selected], [null, null, null, null]);

  // A dropped document: none of its four applied (with the rest of what a lens with no hints holds).
  const dropped = await lensOf("medium-dropped"), bare = await lensOf("medium-dropped", { hints: false });
  assert.deepEqual(NEVER.droppedApplied(dropped, bare), []);
  dropped.setField(`${entry.field_id};drawn=volume`); // planted: its field applied, seen through
  assert.ok(NEVER.droppedApplied(dropped, bare).length > 0);

  // Applied once: let go by the visitor, none of the four comes back after a seek, the run shown anew, or a second arm.
  const once = await lensOf("bodies-in-medium");
  once.setField(null);
  once.setExchange(null);
  once.setTrails(null);
  once.setSelection(null);
  const none = () => [once.fields.id, once.exchanges.id, once.trails.mode, once.selected];
  once.seek(0.5);
  assert.deepEqual(none(), [null, null, null, null]);
  for (const ids of [[opening.run_id], [opening.run_id, opening.run_id]]) {
    once.setArms(ids);
    await rest(once);
    assert.deepEqual(none(), [null, null, null, null], ids.join(", "));
  }
  once.hints.spent = false; // planted: its once spent anew as the arms change
  once.setArms([opening.run_id]);
  await rest(once);
  assert.notDeepEqual(none(), [null, null, null, null], "planted: the four applied twice");
});
