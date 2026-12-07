// The path a body has taken, without a browser (docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md, section 10): an
// entity's saved places read whole (src/spatial/places.js), the line the view draws through them and its colour
// (src/lenses/spatial_path.js), and the view's side (the choice, the address, the legend's words). What a path must
// be is written here by hand from the fixtures' own rules (tools/make_replay_fixtures.py): never from the view's own
// answer. The packages are the conformance fixtures, whose numbers are invented. About three seconds: it writes and
// packs four fixtures and runs no world.

import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { openPackage } from "../src/spatial/package.js";
import { pathEntities, placeSource, readPlaces, rowAt, stretchesOf } from "../src/spatial/places.js";
import { folderResolver } from "../tools/lib/package_folder.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
mkdirSync(path.join(ROOT, "out"), { recursive: true });
const scratch = mkdtempSync(path.join(ROOT, "out", "spatial-path-"));
test.after(() => rmSync(scratch, { recursive: true, force: true }));
const python = (...args) => spawnSync("python3", ["-I", ...args], { encoding: "utf8" });
const fixtures = path.join(scratch, "fixtures"), packages = path.join(scratch, "packages");
const PACKED = ["moving-rod", "lives", "heading", "body-with-part"];
assert.equal(python(path.join(ROOT, "tools", "make_replay_fixtures.py"), fixtures, "--only", ...PACKED).status, 0);
for (const name of PACKED) assert.equal(python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, name), path.join(packages, name)).status, 0, name);
const open = async (name, run) => (await openPackage(folderResolver(path.join(packages, name)))).openRun(run);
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
});
