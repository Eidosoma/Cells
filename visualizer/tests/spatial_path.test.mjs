// The path a body has taken, without a browser (docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md, section 10): an
// entity's saved places read whole (src/spatial/places.js), the line the view draws through them and its colour
// (src/lenses/spatial_path.js), and the view's side (the choice, the address, the legend's words). What a path must
// be is written here by hand from the fixtures' own rules (tools/make_replay_fixtures.py): never from the view's own
// answer. The packages are the conformance fixtures, whose numbers are invented. About five seconds: it writes and
// packs six fixtures and runs no world.

import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { SpatialLens } from "../src/lenses/spatial.js";
import { sequenceStops } from "../src/lenses/spatial_colour.js";
import { PathTrail } from "../src/lenses/spatial_path.js";
import { openPackage } from "../src/spatial/package.js";
import { pathEntities, placeSource, readPlaces, rowAt, stretchesOf } from "../src/spatial/places.js";
import { folderResolver } from "../tools/lib/package_folder.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
mkdirSync(path.join(ROOT, "out"), { recursive: true });
const scratch = mkdtempSync(path.join(ROOT, "out", "spatial-path-"));
test.after(() => rmSync(scratch, { recursive: true, force: true }));
const python = (...args) => spawnSync("python3", ["-I", ...args], { encoding: "utf8" });
const fixtures = path.join(scratch, "fixtures"), packages = path.join(scratch, "packages");
const PACKED = ["moving-rod", "lives", "heading", "body-with-part", "populations", "field-exchange"];
assert.equal(python(path.join(ROOT, "tools", "make_replay_fixtures.py"), fixtures, "--only", ...PACKED).status, 0);
for (const name of PACKED) assert.equal(python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, name), path.join(packages, name)).status, 0, name);
const open = async (name, run) => (await openPackage(folderResolver(path.join(packages, name)))).openRun(run);
/** Until a lens has made its picture: its package read and its scenes built. Its own state is waited on, never a fixed time. */
async function built(lens) {
  await lens.ready;
  for (let n = 0; n < 1500 && !lens.built && !lens.failed; n += 1) await new Promise((resolve) => setTimeout(resolve, 10));
  assert.ok(lens.built, lens.failed?.words ?? "the lens did not build");
  return lens;
}
const near = (found, wanted, bound = 1e-9) => assert.ok(found.length === wanted.length && found.every((value, k) => Math.abs(value - wanted[k]) <= bound), `${JSON.stringify([...found])} is not ${JSON.stringify(wanted)}`);

// The moving rod's own rule, by hand (the first run): every 1/128 s; it starts at (40,000, -20,000, 5,000) nm and
// moves 200 nm a step along its own +x for 96 steps, stands and turns a quarter turn about the world's +z over 32
// steps, moves on for 64 steps (now along the world's +y), turns another quarter turn over 32 steps, and moves on for
// 32 steps (now along the world's -x).
const DT = 1 / 128;
function rodAt(n) {
  if (n <= 96) return [40000 + 200 * n, -20000, 5000];
  if (n <= 128) return [59200, -20000, 5000];
  if (n <= 192) return [59200, -20000 + 200 * (n - 128), 5000];
  if (n <= 224) return [59200, -7200, 5000];
  return [59200 - 200 * (n - 224), -7200, 5000];
}

test("the kernels on places written by hand: what a straight line may join, and the last saved place at a time on each side of it", () => {
  // Two segments of one stream: the first from 0 to 3 with its last row the state just before 3 (a left-limit sample),
  // the second from 3 to 6.5. Row 2 is masked. In the second segment places are joined across no more than 2 s.
  const places = { n: 7, t: Float64Array.from([0, 1, 2, 3, 3, 4, 6.5]), ok: Uint8Array.from([1, 1, 0, 1, 1, 1, 1]), segs: Int32Array.from([0, 4, 7]), spans: [{ start: 0, end: 3, endInclusive: false }, { start: 3, end: 6.5, endInclusive: true }], limits: Uint8Array.from([1, 0]), joins: Float64Array.from([Infinity, 2]) };
  // Rows 0 and 1 are joined; the masked row breaks; row 3 has no neighbour in its segment; the boundary breaks; rows 4
  // and 5 are joined; rows 5 and 6 are 2.5 s apart, more than the 2 s the track allows.
  assert.deepEqual([...stretchesOf(places)], [0, 2, 3, 4, 4, 6, 6, 7]);
  assert.deepEqual([...stretchesOf({ ...places, ok: null, joins: Float64Array.from([Infinity, Infinity]) })], [0, 4, 4, 7], "with no mask and no bound, only the boundary breaks");
  assert.deepEqual([...stretchesOf({ ...places, n: 0, t: new Float64Array(0), ok: null, segs: Int32Array.from([0]), joins: new Float64Array(0) })], []);
  // The last saved place at or before a time. At the boundary, 3 s: just before it, the earlier segment's last row, the
  // state just before 3; at it, the first row of the segment that begins there. On an ordinary sample both sides agree.
  const rows = (time) => [rowAt(places, time, "before"), rowAt(places, time, "at")];
  assert.deepEqual(rows(3), [3, 4]);
  assert.deepEqual(rows(1), [1, 1]);
  assert.deepEqual(rows(2.5), [2, 2]);
  assert.deepEqual(rows(3.5), [4, 4]);
  assert.deepEqual(rows(5), [5, 5]);
  assert.deepEqual(rows(6.5), [6, 6]);
  assert.deepEqual(rows(0), [-1, 0], "just before the first sample there is none");
  assert.deepEqual(rows(-1), [-1, -1]);
  assert.deepEqual(rows(9), [6, 6], "after the last, all of them");
  // A gap between two segments: a time in it ends on the last row before it.
  const apart = { ...places, t: Float64Array.from([0, 1, 2, 3, 5, 6, 6.5]), spans: [{ start: 0, end: 3, endInclusive: true }, { start: 5, end: 6.5, endInclusive: true }] };
  assert.deepEqual([rowAt(apart, 4, "before"), rowAt(apart, 4, "at"), rowAt(apart, 5, "before"), rowAt(apart, 5, "at")], [3, 3, 3, 4]);
});

test("whose path: a body a recorded pose moves in the world, or a part with a recorded position there; and its saved places, each as the fixture's rule gives it", async () => {
  const rod = await open("moving-rod", "rates-1");
  // The rod has a path; a turning part has none of its own: its frame hangs from the rod's by a phase.
  const source = placeSource(rod, "rod-0");
  assert.deepEqual([source.track.id, source.role, source.place], ["rod-pose", "position", 0]);
  assert.equal(placeSource(rod, "part-2").none, "the run records no place of its own for “Turning part 3”: no position, and no pose that moves its frame");
  assert.deepEqual(pathEntities(rod), [{ id: "rod-0", label: "Rod" }]);
  const places = await readPlaces(rod, source);
  assert.deepEqual([places.n, places.note, places.ok, [...places.segs], [...places.limits], places.joins[0]], [257, null, null, [0, 257], [0], DT]);
  for (let n = 0; n <= 256; n += 1) {
    assert.equal(places.t[n], n * DT);
    near([...places.xyz.subarray(3 * n, 3 * n + 3)], rodAt(n), 1e-9);
  }
  // One unbroken stretch: no mask, one segment, and every step no longer than the track allows.
  assert.deepEqual([...places.stretches], [0, 257]);
  assert.deepEqual([places.low, places.high], [[40000, -20000, 5000], [59200, -7200, 5000]]);
  // The last saved place at the playhead: on a sample, that sample, on both sides of an event that is on it (part 1
  // reverses at 0.75 s, step 96, and the pose's stream has an ordinary sample there); between two samples, the earlier.
  assert.deepEqual([rowAt(places, 96 * DT, "before"), rowAt(places, 96 * DT, "at"), rowAt(places, 96.5 * DT, "at"), rowAt(places, 0, "at"), rowAt(places, 2, "at")], [96, 96, 96, 0, 256]);
  // Pinned against the reader's own answer for the pose at those times, on both sides: its segment and its row.
  for (const [time, side] of [[96 * DT, "before"], [96 * DT, "at"], [96.5 * DT, "at"], [10.25 * DT, "before"], [2, "before"]]) {
    await rod.prepare(time, { side });
    const read = rod.pose("rod-pose", time, side, { entity: 0 });
    assert.equal(rowAt(places, time, side), read.row, `${time} ${side}`);
  }

  // A part with a recorded position in the world (the fixture `heading`), and parts with lives (`lives`): no place
  // outside a life, so a part born later has no path before its birth, and one retired early none after.
  const heading = await open("heading", "heading-a"), headed = pathEntities(heading);
  assert.equal(headed.length, 1);
  const where = placeSource(heading, headed[0].id);
  assert.deepEqual([where.track.kind, where.role], ["position", "value"]);
  const lives = await open("lives", "lives-a");
  for (const { id } of pathEntities(lives)) {
    const found = await readPlaces(lives, placeSource(lives, id)), life = lives.read.lives.get(id);
    // No place before a birth or after a death. A place at the very time of a death is the state just before it (a
    // segment's left-limit sample), and is the last of the path.
    for (let row = 0; row < found.n; row += 1) if ((life.birth_s !== null && found.t[row] < life.birth_s) || (life.death_s !== null && found.t[row] > life.death_s)) assert.equal(found.ok?.[row], 0, `${id} at ${found.t[row]}: no place outside its life`);
    if (!found.stretches.length) continue;
    const first = found.stretches[0], last = found.stretches.at(-1) - 1;
    if (life.birth_s !== null) assert.ok(found.t[first] >= life.birth_s, `${id}: its path begins at its birth`);
    if (life.death_s !== null) {
      assert.ok(found.t[last] <= life.death_s, `${id}: its path ends at its death`);
      const g = [...found.segs].findIndex((start, k) => k + 1 < found.segs.length && last >= start && last < found.segs[k + 1]);
      if (found.t[last] === life.death_s) assert.ok(found.limits[g] === 1 && last === found.segs[g + 1] - 1, `${id}: a place at its death's own time is the state just before it`);
    }
  }
  assert.ok(pathEntities(lives).some(({ id }) => lives.read.lives.get(id).birth_s !== null) && pathEntities(lives).some(({ id }) => lives.read.lives.get(id).death_s !== null), "the fixture has a part born later and one retired early");
  // A body with a part fixed on it and a part turned on it: the body has a path, its parts have none of their own.
  const body = await open("body-with-part", "body-a");
  assert.deepEqual(pathEntities(body).map((entity) => entity.id), ["body-0"]);
  // A population's position track (revision 2.0, step 6) holds each member's place, at its row of each epoch's table, and
  // lists no entity: it is passed by for every entity (it was read as a list of entities, and threw). The population's
  // whole (`all-bodies`) has no place of its own; each member has its own, reached by the member's id.
  const crowd = await open("populations", "bodies-a");
  assert.equal(placeSource(crowd, "all-bodies").none, "the run records no place of its own for “The bodies”: no position, and no pose that moves its frame");
  const member = placeSource(crowd, "bodies:0");
  assert.deepEqual([member.track.id, member.role, member.member, member.place], ["places", "value", 0, -1]);
  assert.deepEqual(pathEntities(crowd), []);
  // A population with no position track at all (field-exchange's crowd): neither its whole nor a member has a path.
  const swarm = await open("field-exchange", "crowd");
  assert.deepEqual(pathEntities(swarm), []);
  assert.equal(placeSource(swarm, "swarm:0").none, 'the run records no place of the member "swarm:0": no position track of its population');
});

test("the line through the saved places: every place where it was saved, joined to the next; so far ends on the playhead's sample; whole draws the rest; kept in the middle it is only moved", async () => {
  const rod = await open("moving-rod", "rates-1"), places = await readPlaces(rod, placeSource(rod, "rod-0"));
  const trail = new PathTrail(rod, places, { mode: "sofar" });
  // Its points are the saved places, given from the middle of their bounds: equal to the fixture's rule within what a
  // 32-bit number holds of a place up to 9,600 nm from that middle (under a thousandth of a nanometre).
  const points = trail.past.attributes.position.array;
  assert.deepEqual([trail.base, points.length], [[49600, -13600, 5000], 3 * 257]);
  for (let n = 0; n <= 256; n += 1) near([0, 1, 2].map((axis) => points[3 * n + axis] + trail.base[axis]), rodAt(n), 1e-3);
  // Each place is joined to the next, and to no other: 256 pairs of rows.
  assert.equal(trail.pairs, 256);
  assert.deepEqual([...trail.past.index.array.subarray(0, 6)], [0, 1, 1, 2, 2, 3]);
  const scene = { scale: 0.001, view: null }, upTo = (row) => [Array.from({ length: row + 1 }, (_, n) => n)];
  // So far: up to the playhead's own sample, on both sides of the event at 0.75 s (step 96), and no further between two samples.
  for (const [time, side, row] of [[96 * DT, "before", 96], [96 * DT, "at", 96], [96.5 * DT, "at", 96], [97 * DT, "at", 97], [2, "at", 256]]) {
    trail.place(time, side, [0, 0, 0], scene);
    assert.deepEqual([trail.row, trail.drawn("past")], [row, upTo(row)], `${time} ${side}`);
  }
  // At the first sample one place is drawn through, which joins nothing.
  trail.place(0, "at", [0, 0, 0], scene);
  assert.deepEqual([trail.row, trail.drawn("past")], [0, []]);
  // The rest, from the playhead's sample on, is the part still to come: drawn only for a whole path, and fainter.
  trail.place(96 * DT, "at", [0, 0, 0], scene);
  assert.deepEqual(trail.drawn("ahead"), [Array.from({ length: 161 }, (_, n) => 96 + n)]);
  assert.deepEqual([trail.drawnPast.every((line) => line.visible), trail.drawnAhead.some((line) => line.visible)], [true, false]);
  trail.setMode("whole");
  assert.deepEqual([trail.drawnAhead.every((line) => line.visible), trail.drawnAhead[0].material.opacity < 0.5, trail.drawnPast[0].material.opacity], [true, true, 1]);
  // Where the picture is centred and at what scale moves and scales the line's group: no point of it is written again.
  const before = points.slice();
  trail.place(96 * DT, "at", [59200, -20000, 5000], { scale: 0.002, view: null });
  near(trail.group.position.toArray(), [(49600 - 59200) * 0.002, (-13600 + 20000) * 0.002, 0], 1e-12);
  assert.equal(trail.group.scale.x, 0.002);
  assert.deepEqual(points, before);
  // The line is two pixels wide: four copies of it, each a whole pixel from the others on a screen 1,000 by 500.
  trail.fit({ view: { camera: { aspect: 2 }, height: 500 } });
  assert.deepEqual(trail.drawnPast.map((line) => line.material.userData.nudge.value.toArray()), [[0, 0], [2 / 1000, 0], [0, 2 / 500], [2 / 1000, 2 / 500]]);
  trail.dispose();

  // A path with breaks, on places written by hand: rows 0 and 1 joined, row 2 masked, row 3 alone, a boundary, rows 4
  // and 5 joined, rows 5 and 6 too far apart. Two pairs in all, and so far never draws across a break.
  const broken = { n: 7, t: Float64Array.from([0, 1, 2, 3, 3, 4, 6.5]), xyz: Float64Array.from([0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0, 3, 1, 0, 4, 1, 0, 9, 1, 0]), ok: Uint8Array.from([1, 1, 0, 1, 1, 1, 1]), segs: Int32Array.from([0, 4, 7]), spans: [{ start: 0, end: 3, endInclusive: false }, { start: 3, end: 6.5, endInclusive: true }], limits: Uint8Array.from([1, 0]), joins: Float64Array.from([Infinity, 2]), low: [0, 0, 0], high: [9, 1, 0] };
  broken.stretches = stretchesOf(broken);
  const gapped = new PathTrail(rod, broken, { mode: "whole" });
  assert.deepEqual([gapped.pairs, [...gapped.past.index.array]], [2, [0, 1, 4, 5]]);
  assert.deepEqual([-1, 0, 1, 2, 3, 4, 5, 6].map((row) => gapped.pairsUpTo(row)), [0, 0, 1, 1, 1, 1, 2, 2]);
  gapped.place(3, "before", [0, 0, 0], scene);
  assert.deepEqual([gapped.row, gapped.drawn("past"), gapped.drawn("ahead")], [3, [[0, 1]], [[4, 5]]]);
  gapped.place(6.5, "at", [0, 0, 0], scene);
  assert.deepEqual([gapped.row, gapped.drawn("past"), gapped.drawn("ahead")], [6, [[0, 1], [4, 5]], []]);
  gapped.dispose();
});

test("in the view: “Path” draws a part's path in each arm; its colour is the recorded value where the body then was; the legend and the address say so", async () => {
  const lens = await built(new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "moving-rod")), document: null }));
  const rest = async () => {
    for (let n = 0; n < 1500 && lens.pending; n += 1) await new Promise((resolve) => setTimeout(resolve, 10));
    assert.ok(!lens.pending, "the lens came to rest");
  };
  // Every package opens with no path; the rod is the one part with a recorded place in the world.
  assert.deepEqual([lens.paths.mode, lens.paths.entities(), lens.address().path, lens.arms.map((arm) => arm.scene.path)], [null, [{ id: "rod-0", label: "Rod" }], null, [null, null]]);
  const plain = JSON.stringify(lens.chrome().legend);
  let addressed = 0;
  lens.onAddress = () => (addressed += 1);
  lens.setPath("sofar");
  await rest();
  assert.deepEqual([lens.paths.mode, lens.paths.entity, lens.address().path, addressed], ["sofar", "rod-0", "sofar", 1]);
  const [first, second] = lens.arms.map((arm) => arm.scene.path);
  assert.ok(first && second && first !== second, "each arm has its own");
  // Each arm's is its own run's saved places: the second run moves 150 nm a step.
  near([...first.places.xyz.subarray(3 * 96, 3 * 96 + 3)], rodAt(96), 1e-9);
  near([...second.places.xyz.subarray(3 * 96, 3 * 96 + 3)], [40000 + 150 * 96, -20000, 5000], 1e-9);
  // With two arms each path keeps to its own arm's room in the picture: half the arms' gap to either side of its arm.
  const gap = lens.arms[1].offset - lens.arms[0].offset;
  near([...first.room, ...second.room], [lens.arms[0].offset - gap / 2, lens.arms[0].offset + gap / 2, lens.arms[1].offset - gap / 2, lens.arms[1].offset + gap / 2], 1e-12);
  // At the playhead: so far, up to its sample, on both sides of the event at 0.75 s.
  for (const side of ["before", "at"]) {
    lens.seek(96 * DT, side);
    await rest();
    lens.show(true);
    assert.deepEqual([first.row, first.drawn("past").length, first.drawn("past")[0].at(-1), second.row], [96, 1, 96, 96], side);
  }
  // Kept in the middle, the path is moved with the picture's centre: its place under the rod is the rod's own.
  lens.setFollow("rod-0");
  await rest();
  lens.show(true);
  near(first.group.position.toArray(), [0, 1, 2].map((axis) => (first.base[axis] - rodAt(96)[axis]) * lens.scale), 1e-9);
  lens.setFollow(null);
  // A scene made again (another scale, another colour) keeps the trail it had: no place is read twice.
  lens.recolour();
  assert.deepEqual(lens.arms.map((arm) => arm.scene.path), [first, second]);
  // Whole: the same trails, with the part still to come shown.
  lens.setPath("whole");
  await rest();
  assert.deepEqual([lens.arms[0].scene.path === first, first.mode, first.drawnAhead[0].visible, lens.address().path], [true, "whole", true, "whole"]);

  // The legend: the path's own key, that it is the saved places joined, where it breaks, and how wide it is drawn.
  const legend = lens.chrome().legend;
  assert.ok(legend.items.some((item) => item.label === "The path of Rod: its saved places, joined" && item.swatch === "sp-path"));
  assert.equal(legend.note.text, "Invented numbers · no run of Cells' engine. The path is the run's saved places of Rod, joined straight from each to the next.");
  assert.match(legend.note.more, /Nothing is drawn between two saved places but the straight line that joins them, and the line breaks where the run has no place between two: a missing place, a part not alive, or a boundary where its state may jump\. All of the path is drawn: the part still to come is fainter\. Each run's path is drawn within its own run's room in the picture\. A path is two pixels wide whatever its distance: it has no width in the run\./);
  assert.ok(!/colour is the recorded/.test(JSON.stringify(legend)), "nothing colours it yet");

  // Colour by a quantity of the rod on the path's own stream: its level is -80 + 40 n / 256 mV at step n (and
  // -80 + 20 n / 256 in the second run), so the scale runs from -80 to -40 and the ramp's five stops stand at steps
  // 0, 64, 128, 192 and 256 of the first run. Each saved place takes the colour of its own value.
  const stops = sequenceStops(null, false);
  await lens.setColour("rod-level");
  await rest();
  assert.deepEqual([0, 64, 128, 192, 256].map((n) => first.colourAt(n)), stops);
  assert.deepEqual([0, 128, 256].map((n) => second.colourAt(n)), [stops[0], stops[1], stops[2]], "the second run's level, on the scale both share");
  near([...first.valued.values].filter((_, n) => n % 64 === 0), [-80, -70, -60, -50, -40], 1e-9);
  // What its colour is stays in the legend's view, with the words that the path is the saved places joined; the rule in full scrolls.
  assert.equal(lens.chrome().legend.note.text, "Invented numbers · no run of Cells' engine. The path is the run's saved places of Rod, joined straight from each to the next. Its colour is the recorded Level where the body then was.");
  assert.match(lens.chrome().legend.note.more, /Each stretch of the path takes the colour of the value at the saved place it ends at, read at that place's time by the quantity's own rule, and is grey where no value stands there\./);
  // A quantity saved at other times (the reading, every eighth step, read as a straight line across no more than
  // eight steps, its sample at step 40 masked): at step n it reads n / 8 by the track's own rule, so the stops stand
  // at the same steps; from step 33 to step 47 no value stands, and the path is grey there.
  await lens.setColour("rod-reading");
  await rest();
  assert.deepEqual([0, 64, 128, 192, 256].map((n) => first.colourAt(n)), stops);
  near([4, 96, 112, 250].map((n) => first.valued.values[n]), [0.5, 12, 14, 31.25], 1e-9);
  assert.deepEqual([...first.valued.has].map((has, n) => (has ? null : n)).filter((n) => n !== null), Array.from({ length: 15 }, (_, k) => 33 + k));
  assert.deepEqual([33, 40, 47].map((n) => first.colourAt(n)), ["#5f666d", "#5f666d", "#5f666d"]);
  assert.ok(first.colourAt(32) !== "#5f666d" && first.colourAt(48) !== "#5f666d", "the places on either side of them have a value, and its colour");
  // A value that could not be read is not "no value": a path with any keeps its own ink, and the card is given the
  // words. Here the reader is made to say "being read" for one place's value, as it does of a resource that has not come.
  const sample = lens.arms[0].run.sample;
  lens.arms[0].run.sample = function (id, time, ...rest) {
    return id === "rod-level" && time === 64 * DT ? { status: "loading" } : sample.call(this, id, time, ...rest);
  };
  first.valued = null;
  await lens.setColour("rod-level");
  await rest();
  assert.deepEqual([first.valued, first.colourAt(0), second.colourAt(0) === stops[0]], [null, "#27313b", true], "the first arm's path keeps its ink; the second's, whose values were read, is coloured");
  assert.deepEqual(lens.paths.notes(), ["The path is not coloured by Level: its value at 1 of the path's 257 saved places could not be read."]);
  lens.arms[0].run.sample = sample;
  await lens.setColour(null);
  await rest();
  assert.deepEqual(lens.paths.notes(), []);
  // A quantity the run records for other parts (the turning parts' state) colours no path of the rod: it wears its own ink.
  await lens.setColour("part-state");
  await rest();
  assert.deepEqual([first.valued, first.colourAt(64)], [null, "#27313b"]);
  await lens.setColour(null);
  await rest();
  // The dark theme: the path's own ink is the light one.
  lens.paths.setTheme(true);
  assert.equal(first.colourAt(64), "#dfe6ec");
  lens.paths.setTheme(false);

  // No path again: the scenes hold none, the address says none, and the legend is the one the package opened with.
  lens.setPath(null);
  await rest();
  assert.deepEqual([lens.paths.mode, lens.address().path, lens.arms.map((arm) => arm.scene.path), lens.paths.trails.size], [null, null, [null, null], 0]);
  assert.equal(JSON.stringify(lens.chrome().legend), plain);
  // What an address may say: a mode, a mode and a part, a part with no path, a mode there is none of.
  lens.setPath("whole@rod-0");
  assert.deepEqual([lens.paths.mode, lens.paths.entity, lens.paths.refusal], ["whole", "rod-0", null]);
  lens.setPath("sofar@part-2");
  assert.deepEqual([lens.paths.mode, lens.paths.refusal], [null, "No path is drawn of Turning part 3: the run records no place of its own for “Turning part 3”: no position, and no pose that moves its frame."]);
  lens.setPath("backwards");
  assert.deepEqual([lens.paths.mode, lens.paths.refusal], [null, "No path is drawn: this viewer draws a path “so far” or “whole”, not “backwards”."]);
  lens.dispose();
  // Asked for before the runs are read, as an address asks: taken up once they are.
  const early = new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "moving-rod")), document: null });
  early.setPath("whole");
  assert.equal(early.paths.mode, null);
  await built(early);
  assert.deepEqual([early.paths.mode, early.paths.entity], ["whole", "rod-0"]);
  early.dispose();
});

test("the card's two presses on a path: the whole path in the picture, and back to the body; the picture eases from the one to the other, and ends in the ordinary state", async () => {
  const lens = await built(new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "moving-rod")), document: null }));
  const rest = async () => {
    for (let n = 0; n < 1500 && lens.pending; n += 1) await new Promise((resolve) => setTimeout(resolve, 10));
  };
  const opened = { whole: lens.whole, centres: lens.arms.map((arm) => [...arm.centre]) };
  lens.setPath("whole");
  await rest();
  lens.seek(64 * DT);
  await rest();
  lens.show(true);
  // The picture holds the whole path: every saved place of each arm lies within the picture's reach of its arm's
  // middle, with room for the shapes about it; and the scale is no larger than the one the package opened at.
  const reach = 3.2 / lens.whole;
  assert.ok(lens.whole <= opened.whole * (1 + 1e-12) && lens.moment > 1250 && lens.moment < 2500, `the shapes reach ${lens.moment} nm at one time: the rod's 1,250 and its parts`);
  for (const arm of lens.arms) {
    const places = arm.scene.path.places;
    let far = 0;
    for (let n = 0; n < places.n; n += 1) far = Math.max(far, Math.hypot(...[0, 1, 2].map((axis) => places.xyz[3 * n + axis] - arm.centre[axis])));
    assert.ok(far + lens.moment <= reach * (1 + 1e-12), `${arm.label}: its path is in the picture`);
  }
  assert.deepEqual([lens.pathView(), lens.follow, lens.scale === lens.whole], ["whole", null, true]);
  // Back to the body: the path's part kept in the middle, at the scale at which the picture reaches two and a half
  // times as far as the shapes do at one time.
  lens.seePath("body");
  await rest();
  assert.deepEqual([lens.pathView(), lens.follow, lens.close], ["body", "rod-0", true]);
  near([lens.scale], [3.2 / (2.5 * lens.moment)], 1e-15);
  assert.ok(lens.scale > 3 * lens.whole, "the body is drawn more than three times larger than at the scale of this path, fifteen of its lengths long");
  assert.equal(lens.scaleInfo().note, "centred on the part kept in the middle");
  // The ease, as it stands at its start, on the way and at its end. At its start each arm's group shows the picture as
  // it was before the press: a point of the run (here the rod's own place at step 64) stands where it stood, at the
  // scale it had. With no stage the lens eases nothing by itself, so the ease is set here as the press sets it.
  const before = { scale: lens.whole, follow: null }, arm = lens.arms[0], rod = rodAt(64);
  const inPicture = (point) => {
    const group = arm.scene.group, origin = lens.originOf(arm, 64 * DT, "at");
    return [0, 1, 2].map((axis) => group.position.getComponent(axis) + group.scale.x * (point[axis] - origin[axis]) * lens.scale);
  };
  const was = [0, 1, 2].map((axis) => (axis === 0 ? arm.offset : 0) + (rod[axis] - arm.centre[axis]) * before.scale);
  lens.ease = { from: before, elapsed: 0 };
  lens.zoomArms();
  near(inPicture(rod), was, 1e-9);
  near([arm.scene.group.scale.x, arm.scene.zoom, lens.zoomNow()], [before.scale / lens.scale, before.scale / lens.scale, before.scale / lens.scale], 1e-12);
  // The scale bar gives the scale in effect: at the start, the scale before the press.
  near([lens.scaleInfo().micronsPerUnit], [0.001 / before.scale], 1e-9);
  // Half way through its time the picture is drawn at the scale half way between the two, by their ratio.
  lens.ease.elapsed = 350;
  lens.zoomArms();
  near([arm.scene.group.scale.x], [Math.sqrt(before.scale / lens.scale)], 1e-12);
  near([lens.scaleInfo().micronsPerUnit], [0.001 / Math.sqrt(before.scale * lens.scale)], 1e-9);
  // The rod, which the picture ends centred on, moves steadily towards its arm's middle: it is nearer than it was.
  assert.ok(Math.abs(inPicture(rod)[0] - arm.offset) < Math.abs(was[0] - arm.offset) && Math.abs(inPicture(rod)[0] - arm.offset) > 0);
  // At its end, and after it, nothing of the ease is left: each group at its arm's own place, at its own size.
  lens.ease.elapsed = 700;
  lens.zoomArms();
  near([...arm.scene.group.position.toArray(), arm.scene.group.scale.x, arm.scene.zoom], [arm.offset, 0, 0, 1, 1], 1e-12);
  near(inPicture(rod), [arm.offset, 0, 0], 1e-9);
  lens.ease = null;
  lens.zoomArms();
  near([...arm.scene.group.position.toArray(), arm.scene.group.scale.x, lens.zoomNow()], [arm.offset, 0, 0, 1, 1], 1e-12);
  // And the whole path again.
  lens.seePath("whole");
  await rest();
  assert.deepEqual([lens.pathView(), lens.follow, lens.close, lens.scale === lens.whole], ["whole", null, false, true]);
  // With no path there is no such press, and the picture is fitted as the package opened.
  lens.seePath("body");
  lens.setPath(null);
  await rest();
  lens.seePath("body");
  assert.deepEqual([lens.close, lens.scale === lens.whole], [false, true]);
  near([lens.whole, ...lens.arms.flatMap((found) => found.centre)], [opened.whole, ...opened.centres.flat()], 1e-9);
  lens.dispose();
});
