// The reader's speed round (the second speed round, its reader's side): each new call held against the call it stands
// beside, on every fixture at many times, the same answers bit for bit, each with a fault planted that the comparison
// finds. What a call costs is held by a count (calls, rows summed, chunks read, cells copied), never by the clock.
//
//   1. touchAll: every track's touch and every domain's at once, and whether the rows about the time are those of the
//      last call, against the union of each track's and domain's own touch.
//   2. framesAtOnce, framesAt in one pass, against framesAt (as it is: a call of entitiesAt for each phase track).
//   3. lifeSpans and aliveIn, against alive.
//   4. The exchange's sums from the run's start kept as they go (ExchangeReader.cellsSoFar, under `cells`), against
//      cellsAll (every row of the stretch summed, as `cells` did).
//   5. readPlacesMany, every body's places in one pass, against readPlaces of each.
//   6. fieldRowView (a grid's row as views of its chunks) and fieldRowChanges (the cells that changed between two rows),
//      against fieldRow (each cell copied into the view's array).
//   7. A run opened with its evidence read later (openRun's `evidence: "later"`, readEvidence), against one opened as
//      before: the same problems in the end, and the whole check (verify) says nothing before the evidence is read; an
//      evidence not there said word for word as before, and one whose read fails rejects, its state "failed".
//   8. The HTTP resolver's keep: nothing kept unless the page gives one; with one, data files kept by their digests and
//      every document fetched, a changed package's changed files fetched, a kept copy that is not its digest's let go.
//   9. What the reader must never do, each planted and found: an answer that differs from the old call's (a key blind to
//      the chunks or to between, a phase, a death, a place a step off, changes compared as numbers); a row let go that a
//      frame needs (touchAll keeping without looking); a kept sum or interval left standing from another run (another
//      run's sums, another run's spans) or a kept mark a step off; a kept file served after the package changed (a keep
//      by path); anything kept when the page did not ask (a default keep); and a check that says sound before the
//      evidence is read.
//
// Then the further round, three asks of the view builder:
//   1. framesAtOnce's own lives by the run's spans, against framesAt, at every birth and death a step either side
//      (planted: a death a step later in the spans).
//   2. A run that cannot be played, opened with its evidence later, against the opening as before: the same problems in
//      the same order, in the view builder's three cases and a run needing what the page does not play (planted: the
//      run as the first read made it).
//   3. Populations: memberSpans and memberAliveIn against alive; readPlacesMany of members against readPlaces; touchAll
//      on a run of populations against every touch (planted: a member's death a step later, a member's place a step
//      off, a key blind to a population's stream).
//
// The packages are the conformance fixtures (tools/make_replay_fixtures.py), each packed as the parity file packs it, and
// four packed into small chunks (so that rows about a time lie in other chunks often). About a minute and a half on two
// loaded processors: it writes and packs the fixtures once.
import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { cpSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { RunView, aliveIn, memberAliveIn, memberRow, openPackage } from "../src/spatial/package.js";
import { memberId } from "../src/spatial/contract.js";
import { pathEntities, placeSource, readPlaces, readPlacesMany } from "../src/spatial/places.js";
import { cacheKeep, httpResolver, memoryKeep } from "../src/spatial/resolver.js";
import { checkPackage } from "../src/spatial/package.js";
import { folderResolver } from "../tools/lib/package_folder.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
mkdirSync(path.join(ROOT, "out"), { recursive: true });
const scratch = mkdtempSync(path.join(ROOT, "out", "spatial-reader-speed-"));
test.after(() => rmSync(scratch, { recursive: true, force: true }));
const python = (...args) => spawnSync("python3", ["-I", ...args], { encoding: "utf8" });
const fixtures = path.join(scratch, "fixtures"), packages = path.join(scratch, "packages");
const listed = python(path.join(ROOT, "tools", "make_replay_fixtures.py"), "--list", "x");
const NAMES = listed.stdout.split("\n").map((line) => line.split(/\s+/)[0]).filter(Boolean);
const PACKED_WITH = { "field-grid": ["--brick", "4"], "bodies-in-medium": ["--brick", "4"] };
const SMALL = { "many-turns": ["--target", "4096"], "driven-shaft": ["--target", "4096"], "bodies-in-medium": ["--brick", "4", "--target", "4096"], populations: ["--target", "1024"] };
assert.equal(python(path.join(ROOT, "tools", "make_replay_fixtures.py"), fixtures).status, 0);
for (const name of NAMES) assert.equal(python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, name), path.join(packages, name), ...(PACKED_WITH[name] ?? [])).status, 0, name);
for (const [name, flags] of Object.entries(SMALL)) assert.equal(python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, name), path.join(packages, `${name}-small`), ...flags).status, 0, name);
const PACKAGES = [...NAMES, ...Object.keys(SMALL).map((name) => `${name}-small`)];

/** Every run of a package, opened. */
async function runsOf(name) {
  const pkg = await openPackage(folderResolver(path.join(packages, name)));
  const runs = [];
  for (const entry of pkg.runs) runs.push(await pkg.openRun(entry.run_id));
  return runs;
}

const bits = (a) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
const sameBits = (a, b) => a.length === b.length && bits(a).every((byte, n) => byte === bits(b)[n]);
const sorted = (set) => [...set].sort().join("\n");
const after = (x) => (x === 0 ? Number.MIN_VALUE : x + Math.abs(x) * Number.EPSILON);
const before = (x) => (x === 0 ? -Number.MIN_VALUE : x - Math.abs(x) * Number.EPSILON);

/**
 * The times a run is swept at: every saved time of every stream, the middle of each two, just before each, the run's
 * start and end and just outside them; in increasing order. `saved` and `middles` are the saved times alone and the
 * middles alone, each in increasing order (a player stepping by rows: consecutive times on other rows, on the same side
 * of a row).
 */
async function timesOf(run) {
  const out = new Set([run.start, run.end, before(run.start), after(run.end)]), saves = new Set(), middles = new Set();
  for (const stream of run.streams.values()) {
    for (const segment of stream.segments) {
      const d = run.store.descriptor(segment.timeId), saved = [];
      for (const [k, chunk] of d.chunks.entries()) {
        await run.store.read(chunk.resource);
        saved.push(...run.store.chunk(segment.timeId, k));
      }
      for (const [n, time] of saved.entries()) {
        out.add(time);
        saves.add(time);
        out.add(before(time));
        if (n + 1 < saved.length) out.add((time + saved[n + 1]) / 2), middles.add((time + saved[n + 1]) / 2);
      }
    }
  }
  const order = (set) => [...set].filter(Number.isFinite).sort((a, b) => a - b);
  return Object.assign(order(out), { saved: order(saves), middles: order(middles) });
}

/** Every track's touch and every domain's at a time, as each would put them, in fresh sets. */
function union(run, time, side) {
  const needs = new Set(), keep = new Set();
  for (const id of run.tracks.keys()) run.touch(id, time, side, needs, keep);
  for (const domain of run.domains.values()) domain.touch(time, side, needs, keep);
  return { needs, keep };
}

/** Sweep a run with touchAll, forwards then back, on each side, each time's rows read first: where touchAll's needs and
 *  keep are not the union of every touch, say so. Returns { wrong, same }. */
async function sweepTouch(run, times) {
  let wrong = null, same = 0;
  for (const side of ["at", "before"]) {
    for (const order of [times, [...times].reverse(), times.saved, times.middles]) {
      run.touchedLast = null;
      for (const time of order) {
        await run.prepare(time, { side });
        const needs = new Set(), keep = new Set(), said = run.touchAll(time, side, needs, keep), whole = union(run, time, side);
        if (said) same += 1;
        if (sorted(needs) !== sorted(whole.needs) || sorted(keep) !== sorted(whole.keep)) wrong ??= `${run.id} at ${time} (${side}, ${said ? "same" : "touched"})`;
      }
    }
  }
  return { wrong, same };
}

test("touchAll gives what every track's and domain's touch gives, at every time, and touches none where the rows about the time are those of the last call (point 1)", async () => {
  let same = 0, calls = 0;
  for (const name of PACKAGES) {
    for (const run of await runsOf(name)) {
      if (!run.store) continue;
      const times = await timesOf(run), found = await sweepTouch(run, times);
      assert.equal(found.wrong, null, `${name}: ${found.wrong}`);
      same += found.same;
      calls += 2 * (2 * times.length + times.saved.length + times.middles.length);
    }
  }
  assert.ok(same > calls / 4, `touchAll said the same at ${same} of ${calls} calls`);
  // A caller asking ahead of the playhead in a slot of its own (the view's prefetch) leaves the frame's last call as it
  // was: at a playing pace (200 frames over the run), the frame's calls say the same as without it, each call the union of every touch.
  {
    const [run] = await runsOf("bodies-in-medium-small"), alone = [], beside = [], ahead = [], play = Array.from({ length: 200 }, (_, k) => run.start + ((run.end - run.start) * k) / 200);
    for (const asks of [alone, beside]) {
      run.touchedLast = null;
      for (const time of play) {
        await run.prepare(time);
        asks.push(run.touchAll(time, "at", new Set(), new Set()));
        if (asks !== beside) continue;
        const asked = ahead, at = Math.min(run.end, time + 0.5), needs = new Set(), keep = new Set();
        await run.prepare(at);
        asked.push(run.touchAll(at, "at", needs, keep, "ahead"));
        const whole = union(run, at, "at");
        assert.ok(sorted(needs) === sorted(whole.needs) && sorted(keep) === sorted(whole.keep), `ahead at ${at}`);
      }
    }
    assert.deepEqual(beside, alone, "the frame's calls say the same with calls ahead beside them as without");
    assert.ok(alone.some(Boolean));
    assert.ok(ahead.some(Boolean) && !ahead.every(Boolean), "the calls ahead say the same in their own slot, and not always");
  }
  // A kept resource let go meanwhile is touched again, and needed: a frame is never placed from rows let go. A curve's
  // static array (its material coordinates, read whole) lies apart from every stream's times, so that the rows about the
  // time are still found the same, and only the look at what was kept finds it gone.
  const [run] = await runsOf("curve"), apart = await keptApart(run, 0.37);
  assert.equal(run.touchAll(0.37, "at", new Set(), new Set()), true);
  const gone = apart;
  run.store.release(gone);
  const needs = new Set(), keep = new Set();
  assert.equal(run.touchAll(0.37, "at", needs, keep), false);
  assert.ok(needs.has(gone) && !keep.has(gone), "a resource let go is asked for again");
});

/** A run made to touch at a time, its rows read: a resource it keeps that holds no stream's times. */
async function keptApart(run, time) {
  await run.prepare(time);
  run.touchedLast = null;
  run.touchAll(time, "at", new Set(), new Set());
  const times = new Set();
  for (const stream of run.streams.values()) for (const segment of stream.segments) for (const chunk of run.store.descriptor(segment.timeId).chunks) times.add(chunk.resource);
  const apart = [...run.touchedLast.keep].find((name) => !times.has(name));
  assert.ok(apart, `${run.id} keeps nothing apart from its times at ${time}`);
  return apart;
}

test("touchAll's planted faults are found by the sweep: a key blind to the chunks, one blind to whether the time lies between two rows, and one that keeps without looking (point 9)", async () => {
  const found = [];
  // Blind to the chunks: every segment one cell.
  for (const run of await runsOf("bodies-in-medium-small")) {
    const times = await timesOf(run);
    run.touchPlan = { streams: (run.touchPlan ?? (run.touchKey(times[0], "at", null), run.touchPlan)).streams.map(({ stream, cuts }) => ({ stream, cuts: new Map([...cuts.keys()].map((id) => [id, Int32Array.of(0)])) })), length: run.touchPlan.length };
    run.touchKeys = null;
    found.push((await sweepTouch(run, times)).wrong);
  }
  // Blind to between: the flag of each stream written 0.
  for (const run of await runsOf("many-turns-small")) {
    const times = await timesOf(run);
    run.touchKey = (time, side, last) => {
      const key = RunView.prototype.touchKey.call(run, time, side, null);
      if (!key) return null;
      const fresh = Float64Array.from(key);
      for (let at = 0; at + 5 <= 5 * run.touchPlan.streams.length; at += 5) fresh[at + 1] = 0;
      return last && last.length === fresh.length && last.every((n, k) => n === fresh[k]) ? last : fresh;
    };
    found.push((await sweepTouch(run, times)).wrong);
  }
  // Keeps without looking whether what it kept is still read.
  {
    const [run] = await runsOf("curve");
    run.store.release(await keptApart(run, 0.37));
    // touchAll without its look at what it kept then.
    run.touchAll = function (time, side, needs, keep) {
      const last = this.touchedLast, key = this.touchKey(time, side, last?.key ?? null);
      if (key !== null && last && key === last.key) {
        for (const name of last.keep) keep.add(name);
        return true;
      }
      return RunView.prototype.touchAll.call(this, time, side, needs, keep);
    };
    const needs = new Set(), keep = new Set();
    run.touchAll(0.37, "at", needs, keep);
    const whole = union(run, 0.37, "at");
    found.push(sorted(needs) === sorted(whole.needs) && sorted(keep) === sorted(whole.keep) ? null : "kept without looking");
  }
  assert.ok(found.every(Boolean), `a planted fault was not found: ${JSON.stringify(found)}`);
});

/** framesAtOnce and framesAt at a time, each into arrays of its own, with what each put in needs and keep. */
function bothFrames(run, time, side, frames = null) {
  const out = [];
  for (const call of ["framesAtOnce", "framesAt"]) {
    const count = run.frames.size, needs = new Set(), keep = new Set(), notes = run.problems.length;
    const found = run[call](time, side, { positions: new Float64Array(3 * count), orientations: new Float64Array(4 * count), valid: new Uint8Array(count), needs, keep, frames });
    out.push({ found, needs: sorted(needs), keep: sorted(keep), notes: run.problems.length - notes });
  }
  return out;
}

const framesDiffer = ([a, b]) => a.found.status !== b.found.status || !sameBits(a.found.positions, b.found.positions) || !sameBits(a.found.orientations, b.found.orientations) || !sameBits(a.found.valid, b.found.valid) || a.needs !== b.needs || a.keep !== b.keep;

test("framesAtOnce, framesAt in one pass, gives bit for bit what framesAt gives with a call of entitiesAt for each track, at every time, with and without a list of frames (point 2)", async () => {
  let compared = 0;
  for (const name of PACKAGES) {
    for (const run of await runsOf(name)) {
      if (!run.store || !run.frames.size) continue;
      const times = await timesOf(run), ids = [...run.frames.keys()], some = ids.filter((_, k) => k % 2 === 1);
      for (const side of ["at", "before"]) {
        for (const time of times) {
          // Before its rows are read too: both say loading, and need the same.
          for (const frames of [null, some]) {
            const both = bothFrames(run, time, side, frames);
            assert.ok(!framesDiffer(both), `${name} ${run.id} at ${time} (${side}${frames ? ", some frames" : ""}): ${JSON.stringify(both.map((one) => ({ status: one.found.status, needs: one.needs.split("\n").length, keep: one.keep.split("\n").length })))}`);
            compared += 1;
          }
          await run.prepare(time, { side });
          const both = bothFrames(run, time, side);
          assert.ok(!framesDiffer(both), `${name} ${run.id} at ${time} (${side}, read)`);
          assert.equal(both[0].notes, both[1].notes, `${name} ${run.id} at ${time}: the problems noted`);
          compared += 1;
        }
      }
    }
  }
  assert.ok(compared > 1000, `${compared} comparisons`);
  // Planted: a phase's value one step of a 64-bit number off is found.
  const [run] = await runsOf("bodies-in-medium");
  const real = run.phasesOnce.bind(run);
  run.phasesOnce = (layout, ...rest) => {
    const loading = real(layout, ...rest), t = layout.phaseValid.indexOf(1);
    if (t >= 0) layout.phaseValue[t] = after(layout.phaseValue[t]);
    return loading;
  };
  await run.prepare(0.3);
  assert.ok(framesDiffer(bothFrames(run, 0.3, "at")), "a phase planted one step off is found");
});

/** The entities framesAt asks `lives` of: each pose track's, and each phase track's first, in the run's order. */
function framedOf(run) {
  run.framesAt(run.start); // its layout made, and nothing asked of the run's spans yet
  const layout = run.frameLayout, out = new Set();
  for (const track of layout.poseTracks) for (const id of track.entities ?? []) out.add(id);
  for (const id of layout.phaseTracks) if (run.tracks.get(id)?.entities?.length) out.add(run.tracks.get(id).entities[0]);
  return [...out];
}

test("framesAtOnce compares each entity's life with the run's spans, with no call of lives, and gives what framesAt gives, bit for bit, at every birth and death and a step either side (the speed round, again: point 1)", async () => {
  // No fixture gives a frame's entity a birth or a death: the moving rod's are given some here, in the run's own record
  // of lives as it was read, before anything is asked of it (both calls read that record: framesAt by `lives`,
  // framesAtOnce by the spans made of it). One entity is left with no life recorded, and lives at no time.
  let compared = 0, plantedFound = 0;
  for (const run of await runsOf("moving-rod")) {
    const times = await timesOf(run), framed = framedOf(run), marks = [];
    assert.ok(framed.length >= 3, run.id);
    framed.forEach((id, k) => {
      const a = times[Math.floor((times.length * (k + 1)) / (framed.length + 2))], b = times[Math.floor((times.length * (k + 2)) / (framed.length + 2))];
      run.read.lives.set(id, k % 3 === 0 ? { birth_s: a, death_s: b } : k % 3 === 1 ? { birth_s: null, death_s: b } : { birth_s: a, death_s: null });
      marks.push(a, b);
    });
    run.read.lives.delete(framed.at(-1));
    // framesAtOnce asks `lives` of no entity (none is a member); framesAt asks it of each, each call.
    const calls = { framesAt: 0, framesAtOnce: 0 }, lives = run.lives.bind(run);
    let counting = null;
    run.lives = (...args) => ((counting && (calls[counting] += 1)), lives(...args));
    const ids = [...run.frames.keys()], some = ids.filter((_, k) => k % 2 === 0);
    const sweep = [...new Set([...times, ...marks.flatMap((time) => [before(time), time, after(time)])])].sort((x, y) => x - y);
    for (const side of ["at", "before"]) {
      for (const time of [...sweep, NaN]) {
        if (Number.isFinite(time)) await run.prepare(time, { side });
        for (const frames of [null, some]) {
          const count = run.frames.size, out = [];
          for (const call of ["framesAtOnce", "framesAt"]) {
            const needs = new Set(), keep = new Set();
            counting = call;
            const found = run[call](time, side, { positions: new Float64Array(3 * count), orientations: new Float64Array(4 * count), valid: new Uint8Array(count), needs, keep, frames });
            counting = null;
            out.push({ found, needs: sorted(needs), keep: sorted(keep) });
          }
          assert.ok(!framesDiffer(out), `${run.id} at ${time} (${side}${frames ? ", some frames" : ""})`);
          compared += 1;
        }
      }
    }
    assert.equal(calls.framesAtOnce, 0, `${run.id}: framesAtOnce asked lives`);
    assert.ok(calls.framesAt > 0);
    // Planted: an entity's death a step later in the spans framesAtOnce compares with; found at that death, by a frame it
    // places (each entity with a death tried until one's frame is placed there).
    const spans = run.lifeSpans();
    for (const [k, id] of framed.entries()) {
      const place = spans.index.get(id);
      if (place === undefined || spans.death[place] === Infinity) continue;
      const death = spans.death[place];
      spans.death[place] = after(death);
      await run.prepare(death);
      if (framesDiffer(bothFrames(run, death, "at"))) plantedFound += 1;
      spans.death[place] = death;
      if (plantedFound) break;
      assert.ok(k < framed.length);
    }
  }
  assert.ok(compared > 500, `${compared} comparisons`);
  assert.ok(plantedFound > 0, "a death planted a step later in the spans is found");
});

test("lifeSpans and aliveIn say what alive says, for every entity at every time, at its birth and death and one step either side, on both sides (point 3)", async () => {
  let compared = 0, members = 0;
  for (const name of PACKAGES) {
    for (const run of await runsOf(name)) {
      const spans = run.lifeSpans(), times = run.store ? await timesOf(run) : [run.start, run.end];
      const ids = [...run.entities.keys(), ...[...run.populations.keys()].flatMap((id) => [`${id}:0`, `${id}:1`])];
      for (const id of ids) {
        const life = run.read?.lives?.get(id), edges = [run.start, run.end, ...(life ? [life.birth_s, life.death_s].filter((x) => x !== null) : [])];
        const at = [...times, ...edges.flatMap((x) => [before(x), x, after(x)])];
        for (const side of ["at", "before"]) {
          for (const time of at) {
            const said = aliveIn(spans, id, time, side);
            if (said === null) {
              members += 1;
              continue;
            }
            assert.equal(said, run.alive(id, time, side), `${name} ${run.id}: ${id} at ${time} (${side})`);
            compared += 1;
          }
        }
      }
    }
  }
  assert.ok(compared > 10000 && members > 0, `${compared} compared, ${members} members left to alive`);
  // Planted: a death one step later is found at the death.
  const [run] = await runsOf("lives");
  const spans = run.lifeSpans(), k = [...spans.death].findIndex(Number.isFinite), id = spans.ids[k], death = spans.death[k];
  const planted = { ...spans, death: Float64Array.from(spans.death, (x, n) => (n === k ? after(x) : x)) };
  assert.notEqual(aliveIn(planted, id, death, "at"), run.alive(id, death, "at"));
  // Planted: another run's spans left standing (a run's spans are its own, kept by it): heading's entities asked of the
  // spans of lives' run are said otherwise somewhere.
  const [a] = await runsOf("lives"), [b] = await runsOf("heading"), other = a.lifeSpans(), times = await timesOf(b);
  assert.ok([...b.entities.keys()].some((entity) => times.some((time) => aliveIn(other, entity, time, "at") !== b.alive(entity, time, "at"))), "another run's spans are found");
  assert.notEqual(a.lifeSpans(), b.lifeSpans(), "each run keeps its own spans");
});

/** Two answers of `cells` alike, their arrays bit for bit. */
function sameCells(a, b) {
  if (a.status !== b.status) return false;
  if (a.status !== "summed") return JSON.stringify(a) === JSON.stringify(b);
  return sameBits(a.cells, b.cells) && sameBits(a.amounts, b.amounts) && a.rows === b.rows && a.epoch_id === b.epoch_id && a.positive === b.positive && a.unit === b.unit;
}

/** An exchange's stretches from the run's start at every time of its stream, in the orders a player asks them (forwards,
 *  back, forwards again, and leaping), for every body, one body, and each member: where `cells` and `cellsAll` differ,
 *  say so. Returns { wrong, kept }: how many answers came from kept sums. */
async function sweepCells(run, reader) {
  const from = run.start - 1, stream = run.streams.get(reader.track.stream_id), times = new Set([run.start, run.end]);
  for (const segment of stream?.segments ?? []) {
    const d = run.store.descriptor(segment.timeId);
    for (const [k, chunk] of d.chunks.entries()) {
      await run.store.read(chunk.resource);
      for (const time of run.store.chunk(segment.timeId, k)) [time, before(time), after(time)].forEach((x) => times.add(x));
    }
  }
  const order = [...times].sort((a, b) => a - b), leaps = order.filter((_, k) => k % 7 === 3).concat(order.filter((_, k) => k % 5 === 1).reverse());
  const whose = [null, ...(reader.track.entity_ids ?? []).slice(0, 2)], members = [0, 1];
  let wrong = null, kept = 0;
  for (const entity of whose) {
    for (const member of members) {
      for (const time of [...order, ...[...order].reverse(), ...order, ...leaps]) {
        const options = { entity, member }, fast = reader.cellsSoFar(from, time, options) !== null;
        const said = reader.cells(from, time, options), whole = reader.cellsAll(from, time, options);
        if (fast) kept += 1;
        if (!sameCells(said, whole)) wrong ??= `${reader.track.track_id} to ${time}, ${entity}, member ${member}`;
        // A stretch of the last part of the run is summed whole, as before.
        const last = reader.cells(time - 0.25, time, options);
        if (!sameCells(last, reader.cellsAll(time - 0.25, time, options))) wrong ??= `${reader.track.track_id} the last quarter second to ${time}`;
      }
    }
  }
  return { wrong, kept };
}

test("the exchange's sums from the run's start, kept as they go, are those of every row summed, bit for bit, at every time in every order (point 4)", async () => {
  let kept = 0;
  for (const name of PACKAGES) {
    for (const run of await runsOf(name)) {
      for (const [id, reader] of run.exchanges) {
        await run.prepareExchange(id, run.start - 1, run.end);
        const found = await sweepCells(run, reader);
        assert.equal(found.wrong, null, `${name} ${run.id}: ${found.wrong}`);
        kept += found.kept;
      }
    }
  }
  assert.ok(kept > 500, `${kept} answers from kept sums`);
  // A row let go: the kept sums do not answer, and cells says what cellsAll says (loading, and what it needs).
  const [run] = await runsOf("bodies-in-medium-small"), [id, reader] = [...run.exchanges][0];
  await run.prepareExchange(id, run.start - 1, run.end);
  assert.equal(run.exchangeCells(id, run.start - 1, run.end).status, "summed");
  const { entry, first } = reader.rowsIn(run.start - 1, run.end, null)[0];
  run.store.release(run.store.resourceOf(entry.arrays.amount, reader.chunksOf(entry.arrays.amount, first, first)[0]));
  const said = run.exchangeCells(id, run.start - 1, run.end);
  assert.equal(said.status, "loading");
  assert.ok(sameCells(said, reader.cellsAll(run.start - 1, run.end)));
});

test("a kept sum left standing from another run, or one a step off at a mark, is found (point 9)", async () => {
  const [one] = await runsOf("bodies-in-medium"), [other] = await runsOf("field-exchange");
  const [idOne, readerOne] = [...one.exchanges][0], [idOther, readerOther] = [...other.exchanges][0];
  await one.prepareExchange(idOne, one.start - 1, one.end);
  await other.prepareExchange(idOther, other.start - 1, other.end);
  one.exchangeCells(idOne, one.start - 1, one.end);
  // Another run's reader given this one's kept sums at the place of its own (as a cache kept apart from the run would
  // give them): its answers are this run's, not its own rows summed; and a mark a step off.
  readerOther.soFar = readerOne.soFar;
  const swapped = (await sweepCells(other, readerOther)).wrong;
  const [run] = await runsOf("bodies-in-medium"), [id, reader] = [...run.exchanges][0];
  await run.prepareExchange(id, run.start - 1, run.end);
  run.exchangeCells(id, run.start - 1, run.end);
  for (const state of reader.soFar.values()) for (const mark of state.marks.values()) if (mark.sums.length) mark.sums[0] = after(mark.sums[0]);
  const stepped = (await sweepCells(run, reader)).wrong;
  assert.ok(swapped && stepped, `a planted fault was not found: ${JSON.stringify([swapped, stepped])}`);
});

/** Two objects of saved places alike: every field, each typed array bit for bit. */
function samePlaces(a, b) {
  const keys = Object.keys(a);
  if (keys.join() !== Object.keys(b).join()) return false;
  return keys.every((key) => {
    const x = a[key], y = b[key];
    if (ArrayBuffer.isView(x)) return ArrayBuffer.isView(y) && x.constructor === y.constructor && sameBits(x, y);
    if (x === null || typeof x !== "object") return Object.is(x, y);
    return JSON.stringify(x) === JSON.stringify(y) && (!Array.isArray(x) || x.every((value, n) => typeof value !== "number" || Object.is(value, y[n])));
  });
}

test("readPlacesMany gives each body the places readPlaces gives it, bit for bit, every chunk read once (point 5)", async () => {
  let compared = 0;
  for (const name of PACKAGES) {
    for (const run of await runsOf(name)) {
      if (!run.store) continue;
      // Each entity's source, and a member's of each population (every one asked: a population's whole among them).
      const sourceOf = (id) => placeSource(run, id);
      const sources = [...[...run.entities.keys()].map(sourceOf), ...[...run.populations.keys()].map((id) => sourceOf(`${id}:0`))].filter((source) => !source.none);
      const many = await readPlacesMany(run, sources);
      for (const [k, source] of sources.entries()) {
        const one = await readPlaces(run, source);
        assert.ok(samePlaces(many[k], one), `${name} ${run.id}: ${source.entity}`);
        compared += 1;
      }
    }
  }
  assert.ok(compared > 80, `${compared} compared`);
  // Planted: one place a step off is found.
  const [run] = await runsOf("bodies-in-medium"), sources = pathEntities(run).map((one) => placeSource(run, one.id));
  const many = await readPlacesMany(run, sources);
  many[3].xyz[7] = after(many[3].xyz[7]);
  assert.ok(!samePlaces(many[3], await readPlaces(run, sources[3])), "a place planted a step off is found");
});

/** What a view makes of fieldRowView's answer over a box (or the whole grid), as fieldRow writes it: each cell's number in
 *  32 bits, `none` where a mask says it is not given. The view's own work, written here to hold the reader's answer. */
function fromView(found, box, none) {
  const [nx, ny, nz] = found.size, [[z0, z1], [y0, y1], [x0, x1]] = box ? [2, 1, 0].map((a, k) => [Math.max(0, box.low[a]), Math.min([nz, ny, nx][k], box.high[a])]) : [[0, nz], [0, ny], [0, nx]];
  const out = new Float32Array(Math.max(0, (z1 - z0) * (y1 - y0) * (x1 - x0)));
  const at = (parts, z, y, x) => {
    for (const part of parts) {
      const [lz, ly, lx] = part.low, [ez, ey, ex] = part.extent;
      if (z >= lz && z < lz + ez && y >= ly && y < ly + ey && x >= lx && x < lx + ex) return part.values[((z - lz) * ey + (y - ly)) * ex + (x - lx)];
      if (part === parts[parts.length - 1]) break;
    }
    return undefined;
  };
  let n = 0;
  for (let z = z0; z < z1; z += 1) {
    for (let y = y0; y < y1; y += 1) {
      for (let x = x0; x < x1; x += 1, n += 1) {
        let value;
        for (const part of found.values) {
          const [lz, ly, lx] = part.low, [ez, ey, ex] = part.extent;
          if (z >= lz && z < lz + ez && y >= ly && y < ly + ey && x >= lx && x < lx + ex) value = part.values[(((z - lz) * ey + (y - ly)) * ex + (x - lx)) * found.per + found.member];
        }
        const masked = (found.present && !at(found.present, z, y, x)) || (found.validity && !at(found.validity, z, y, x));
        out[n] = masked ? none : value;
      }
    }
  }
  return out;
}

/** The cells of two of fieldRow's arrays whose 32 bits differ: { count, changed, low, high } as fieldRowChanges says them. */
function changesOf(a, b, [nx, ny, nz]) {
  const x = new Uint32Array(a.buffer, a.byteOffset, a.length), y = new Uint32Array(b.buffer, b.byteOffset, b.length), changed = new Uint8Array(a.length), low = [nx, ny, nz], high = [0, 0, 0];
  let count = 0;
  for (let n = 0; n < a.length; n += 1) {
    if (x[n] === y[n]) continue;
    changed[n] = 1;
    count += 1;
    const cx = n % nx, cy = Math.floor(n / nx) % ny, cz = Math.floor(n / (nx * ny));
    [cx, cy, cz].forEach((c, k) => ((low[k] = Math.min(low[k], c)), (high[k] = Math.max(high[k], c + 1))));
  }
  return { count, changed, low: count ? low : [0, 0, 0], high: count ? high : [0, 0, 0] };
}

/** Each grid field's row read by fieldRow and by fieldRowView at every segment, row, level and member, and the changes of
 *  each row from the one before and from the first: where they differ, say so. Returns { wrong, rows }. */
async function sweepGrids(run, { changes = (fieldId, ...rest) => run.fieldRowChanges(fieldId, ...rest) } = {}) {
  run.store.budget = Infinity;
  await Promise.all(Object.keys(run.store.index.resources).map((name) => run.store.read(name).catch(() => {})));
  let wrong = null, rows = 0;
  for (const [fieldId, grid] of run.grids) {
    for (const [segment, entry] of grid.entries) {
      const count = run.store.descriptor(entry.arrays.value).shape[0], per = run.store.descriptor(entry.arrays.value).shape.length > 4 ? run.store.descriptor(entry.arrays.value).shape.at(-1) : 1;
      for (let level = 0; level <= (entry.levels?.length ?? 0); level += 1) {
        for (let member = 0; member < per; member += 1) {
          for (const none of [NaN, -1]) {
            const outs = [];
            for (let row = 0; row < count; row += 1) {
              const found = run.fieldRowView(fieldId, segment, row, { level, member });
              if (found.status !== "read") continue;
              const [nx, ny, nz] = found.size, box = { low: [1, 0, 1], high: [nx - 1, ny, nz - 1] };
              for (const asked of [null, box]) {
                const cells = asked ? (nx - 2) * ny * (nz - 2) : nx * ny * nz, into = new Float32Array(Math.max(0, cells));
                const written = run.fieldRow(fieldId, segment, row, { level, member, into, none, box: asked });
                if (written.status !== "read" || !sameBits(into, fromView(found, asked, none))) wrong ??= `${fieldId} ${segment} row ${row} level ${level} member ${member}${asked ? ", a box" : ""}`;
                if (!asked) outs.push(into);
              }
              rows += 1;
              for (const other of [row - 1, 0]) {
                if (other < 0 || other >= outs.length - 1) continue;
                const said = changes(fieldId, segment, other, row, { level, member, none }), whole = changesOf(outs[other], outs[row], found.size);
                if (said.status !== "read" || said.count !== whole.count || !sameBits(said.changed, whole.changed) || said.low.join() !== whole.low.join() || said.high.join() !== whole.high.join()) wrong ??= `${fieldId} ${segment} changes ${other} to ${row} level ${level}`;
              }
            }
          }
        }
      }
    }
  }
  return { wrong, rows };
}

test("a grid's row as views of its chunks, and the cells that changed between two rows, are what fieldRow writes, bit for bit, at every row, level, member and box (point 6)", async () => {
  let rows = 0;
  for (const name of PACKAGES) {
    for (const run of await runsOf(name)) {
      if (!run.grids?.size) continue;
      const found = await sweepGrids(run);
      assert.equal(found.wrong, null, `${name} ${run.id}: ${found.wrong}`);
      rows += found.rows;
    }
  }
  assert.ok(rows > 50, `${rows} rows`);
  // Planted: changes compared as numbers, not as their bits (a cell not given at both rows, NaN, said changed; -0 and +0
  // said the same), are found.
  const [run] = await runsOf("field-grid");
  const planted = (fieldId, segment, a, b, options) => {
    const one = run.fieldRowView(fieldId, segment, a, options), two = run.fieldRowView(fieldId, segment, b, options);
    if (one.status !== "read" || two.status !== "read") return one;
    const x = fromView(one, null, options.none), y = fromView(two, null, options.none), changed = new Uint8Array(x.length);
    let count = 0;
    for (let n = 0; n < x.length; n += 1) if (x[n] !== y[n]) (changed[n] = 1), (count += 1);
    return { status: "read", count, changed, low: [0, 0, 0], high: [0, 0, 0] };
  };
  assert.notEqual((await sweepGrids(run, { changes: planted })).wrong, null, "changes compared as numbers are found");
});

/** A run's problems and notes, each as its words, in order of their words (the same in the end, in any order). */
const saidOf = (run) => [...run.problems, ...run.notes].map((item) => JSON.stringify([item.code, item.file, item.field, item.says])).sort().join("\n");

/**
 * A package's runs opened, as before or with the evidence later, with the files its resolver read while they opened. `fail`,
 * given a path, may answer a read of its own (a file missing, or a read that does not end well).
 */
async function opened(folder, evidence, fail = () => null) {
  const resolver = folderResolver(folder), read = resolver.read.bind(resolver), files = [];
  resolver.read = (name, options) => (files.push(name), fail(name, read, options) ?? read(name, options));
  const pkg = await openPackage(resolver), runs = [];
  for (const entry of pkg.runs) runs.push(await pkg.openRun(entry.run_id, { evidence }));
  return { runs, files };
}

test("a run whose evidence is read later says, once it is read, what a run opened as before says, and its whole check waits for it (point 7)", async () => {
  let deferred = 0;
  for (const name of PACKAGES) {
    const folder = path.join(packages, name), now = await opened(folder, "now"), later = await opened(folder, "later"), files = later.files.length;
    for (const [k, run] of later.runs.entries()) {
      const before = now.runs[k], reference = run.view?.provenance?.reference;
      if (typeof reference === "string") {
        assert.equal(run.evidenceState, "later", `${name} ${run.id}`);
        deferred += 1;
      }
      await run.readEvidence();
      assert.equal(saidOf(run), saidOf(before), `${name} ${run.id}: what is said once the evidence is read`);
    }
    // The files read as the runs opened (before any evidence was asked for): one fewer for each run whose evidence is left for later.
    assert.equal(now.files.length - files, later.runs.filter((run) => typeof run.view?.provenance?.reference === "string" && run.view.provenance.reference !== run.view.events).length, name);
  }
  assert.ok(deferred > 20, `${deferred} runs' evidence read later`);
  // A wrong evidence (not its digest: a field added to it, in words that are no path): said by the whole check of a run
  // whose evidence was left for later and never asked for, as by one opened as before; the check is refused in both.
  const wrong = path.join(scratch, "wrong-evidence");
  cpSync(path.join(packages, "heading"), wrong, { recursive: true });
  const manifest = JSON.parse(readFileSync(path.join(wrong, "experiment_package.json"), "utf8")), view = JSON.parse(readFileSync(path.join(wrong, manifest.runs[0].view), "utf8"));
  const evidenceFile = path.join(wrong, path.dirname(manifest.runs[0].view), view.provenance.reference), evidence = JSON.parse(readFileSync(evidenceFile, "utf8"));
  writeFileSync(evidenceFile, JSON.stringify({ ...evidence, kept_at: "another place" }));
  const now = (await opened(wrong, "now")).runs[0], later = (await opened(wrong, "later")).runs[0];
  assert.equal(later.evidenceState, "later");
  await now.verify();
  await later.verify();
  assert.equal(later.evidenceState, "read");
  assert.equal(saidOf(later), saidOf(now));
  assert.equal(later.check.state, "refused");
  assert.ok(later.problems.some((item) => item.code === "document.digest"));
  // Planted: a whole check that does not read the evidence first says sound.
  const planted = (await opened(wrong, "later")).runs[0];
  planted.readEvidence = () => Promise.resolve({ status: "read" });
  await planted.verify();
  assert.equal(planted.check.state, "sound", "the planted check, which never reads the evidence, says sound: the fault the real one does not have");
  // An evidence that is not there (the resolver's own path.missing): said by the whole check of a run whose evidence was
  // left for later, word for word as by one opened as before.
  const heading = path.join(packages, "heading"), named = (await opened(heading, "later")).runs[0];
  const headingView = JSON.parse(readFileSync(path.join(heading, "experiment_package.json"), "utf8")).runs[0].view;
  const evidencePath = path.posix.join(path.posix.dirname(headingView), named.view.provenance.reference);
  const missing = (name, read, options) => (name === evidencePath ? read(`${name}.absent`, options) : null);
  const gone = (await opened(heading, "now", missing)).runs[0], goneLater = (await opened(heading, "later", missing)).runs[0];
  await gone.verify();
  await goneLater.verify();
  assert.equal(goneLater.evidenceState, "read");
  assert.equal(saidOf(goneLater), saidOf(gone));
  assert.ok(goneLater.problems.some((item) => item.code === "path.missing") && goneLater.check.state === gone.check.state);
  // A read that does not end well (no answer of the package's: a network's error): a run opened as before is not given;
  // one whose evidence is left for later is given, and its readEvidence and whole check reject with that error, its state
  // "failed", never "read".
  const broken = (name) => (name === evidencePath ? Promise.reject(new TypeError("network error")) : null);
  await assert.rejects(opened(heading, "now", broken), TypeError);
  const brokenLater = (await opened(heading, "later", broken)).runs[0];
  assert.equal(brokenLater.evidenceState, "later");
  await assert.rejects(brokenLater.readEvidence(), TypeError);
  assert.equal(brokenLater.evidenceState, "failed");
  await assert.rejects(brokenLater.verify(), TypeError);
});

/** A run's problems and notes in the order it says them: each as its words. */
const inOrder = (run) => [...run.problems, ...run.notes].map((item) => JSON.stringify([item.code, item.file, item.field, item.says]));

test("a run that cannot be read, opened with its evidence later, says every problem the opening as before says, in its order; one that can is given with its evidence left for later (the speed round, again: point 2)", async () => {
  // The view builder's three cases, on bodies-in-medium (its events and its evidence each a file of their own): the
  // evidence alone wrong; the evidence and the events; the evidence and a data file. Each wrong by its digest.
  const source = path.join(packages, "bodies-in-medium"), run = "swimming";
  const edit = (file, change) => writeFileSync(file, JSON.stringify(change(JSON.parse(readFileSync(file, "utf8")))));
  const wrongs = {
    evidence: (at) => edit(path.join(at, "runs", run, "evidence.json"), (data) => ({ ...data, kept_at: "another place" })),
    events: (at) => edit(path.join(at, "runs", run, "events.json"), (data) => ({ ...data, noted: "another word" })),
    data: (at) => {
      const index = JSON.parse(readFileSync(path.join(at, "runs", run, "replay.json"), "utf8"));
      const file = path.join(at, "runs", run, Object.keys(index.resources).find((name) => name.endsWith(".bin"))), bytes = readFileSync(file);
      bytes[bytes.length - 1] ^= 1;
      writeFileSync(file, bytes);
    },
  };
  const made = {};
  for (const [name, which] of Object.entries({ alone: ["evidence"], events: ["evidence", "events"], data: ["evidence", "data"] })) {
    const at = path.join(scratch, `evidence-${name}`);
    cpSync(source, at, { recursive: true });
    for (const one of which) wrongs[one](at);
    made[name] = at;
  }
  // The evidence alone: the opening as before fails on it; with the evidence later the run is given, its evidence not
  // read, and its whole check says what the check of the run opened as before says, in the same order, refused.
  {
    const now = await opened(made.alone, "now"), later = await opened(made.alone, "later"), [a, b] = [now.runs[0], later.runs[0]];
    assert.deepEqual([a.readable, b.readable, b.evidenceState], [false, true, "later"]);
    assert.deepEqual(later.files, now.files.filter((name) => !name.endsWith("evidence.json")), "the evidence is not read as the run opens");
    await a.verify();
    await b.verify();
    assert.deepEqual(inOrder(b), inOrder(a));
    assert.deepEqual([a.check.state, b.check.state], ["refused", "refused"]);
  }
  // The evidence and the events: the opening fails both ways, and says the same problems in the same order, the
  // evidence's among them; it is given with its evidence read ("now"). Each document is read once, in the same order.
  {
    const now = await opened(made.events, "now"), later = await opened(made.events, "later"), [a, b] = [now.runs[0], later.runs[0]];
    assert.deepEqual([a.readable, b.readable, b.evidenceState], [false, false, "now"]);
    assert.deepEqual(inOrder(b), inOrder(a));
    assert.ok(b.problems.some((item) => item.file.endsWith("evidence.json")) && b.problems.some((item) => item.file.endsWith("events.json")));
    assert.deepEqual(later.files, now.files, "each document read once, as the opening as before reads them");
    // Planted: the run as the first read made it (its evidence left for later, not read again) is found: it says the
    // events' problem alone.
    const pkg = await openPackage(folderResolver(made.events)), entry = pkg.runs.find((one) => one.run_id === run);
    const planted = await pkg.buildRun(entry, run, "later", pkg.resolver);
    assert.notDeepEqual(inOrder(planted), inOrder(a), "the run given without its evidence read is found");
  }
  // The evidence and a data file: nothing read as the run opens is wrong but its evidence, so with the evidence later the
  // run is given; the data file is found wrong when it is read, and the whole check says both, the evidence first, as the
  // check of the run opened as before says them.
  {
    const now = await opened(made.data, "now"), later = await opened(made.data, "later"), [a, b] = [now.runs[0], later.runs[0]];
    assert.deepEqual([a.readable, b.readable, b.evidenceState], [false, true, "later"]);
    await a.verify();
    await b.verify();
    assert.deepEqual(inOrder(b), inOrder(a));
    assert.deepEqual(b.problems.map((item) => item.code), ["document.digest", "resource.digest"]);
    // Played before its check (a page reads the rows it draws first): the data file's problem is said as it is read, and
    // the evidence's after it, when the evidence is read; the run, given as it opened, is unchanged by this round.
    const played = (await opened(made.data, "later")).runs[0];
    await played.prepare(played.start);
    assert.deepEqual(played.problems.map((item) => item.code), ["resource.digest"]);
    await played.readEvidence();
    assert.deepEqual(played.problems.map((item) => item.code), ["resource.digest", "document.digest"]);
  }
  // A run that can be read but needs what the page does not play, its evidence wrong: the opening as before says it cannot
  // be read, with the evidence's problem; so does the opening with the evidence later (the run is blocked, so its
  // evidence is read before it is given). Planted: the first read alone says it does not play a capability, and no problem.
  {
    const narrow = async (evidence) => {
      const pkg = await openPackage(folderResolver(made.alone), { supports: [] });
      return pkg.openRun(run, { evidence });
    };
    const [a, b] = [await narrow("now"), await narrow("later")];
    assert.deepEqual([a.blocked, b.blocked, b.evidenceState], ["The run cannot be read.", "The run cannot be read.", "now"]);
    assert.deepEqual(inOrder(b), inOrder(a));
    const pkg = await openPackage(folderResolver(made.alone), { supports: [] }), planted = await pkg.buildRun(pkg.runs.find((one) => one.run_id === run), run, "later", pkg.resolver);
    assert.ok(planted.blocked !== a.blocked && planted.problems.length === 0, "the run blocked by a capability, its evidence not read, is found");
  }
});

/** Every member number a run's population's tables list, each table read; and one number none lists. */
async function numbersOf(run, population) {
  const numbers = new Set(), marks = [];
  for (const epoch of population.epochs) {
    const table = await run.tableAt(population, epoch.epoch_id);
    if (!table) continue;
    for (let k = 0; k < table.count; k += 1) {
      numbers.add(table.numbers[k]);
      if (table.born?.[k]) marks.push(table.birth_s[k]);
      if (table.retired?.[k]) marks.push(table.death_s[k]);
    }
  }
  return { numbers: [...numbers, Math.max(-1, ...numbers) + 1], marks };
}

test("a population's members: each life as a span of the table in force, their places in one read, and touchAll on a run of populations, each as the call it stands beside says, bit for bit (the speed round, again: point 3)", async () => {
  // Lives: memberSpans, memberRow and memberAliveIn against alive, for every member every table lists and a number none
  // lists, at every time, every birth and death and a step either side, on both sides: before any table is read (both
  // say not alive) and after.
  let compared = 0, populations = 0, plantedFound = false;
  for (const name of PACKAGES) {
    for (const run of await runsOf(name)) {
      if (!run.populations.size || !run.store) continue;
      const ask = (id, time, side, ids) => {
        for (const member of ids) {
          const spans = run.memberSpans(id, time, side);
          assert.equal(memberAliveIn(spans, memberRow(spans, member), time, side), run.alive(member, time, side), `${name} ${run.id} ${member} at ${time} (${side})`);
          compared += 1;
        }
      };
      // Nothing of the run read yet (its opening reads no data file): no table, undefined, and both say not alive.
      for (const id of run.populations.keys()) {
        for (const side of ["at", "before"]) {
          const middle = (run.start + run.end) / 2;
          assert.equal(run.memberSpans(id, middle, side), undefined, `${name} ${run.id}: no table read yet`);
          ask(id, middle, side, [memberId(id, 0), memberId(id, 1)]);
        }
      }
      const times = await timesOf(run);
      for (const [id, population] of run.populations) {
        populations += 1;
        const { numbers, marks } = await numbersOf(run, population), ids = [...numbers.map((n) => memberId(id, n)), `${id}:01`, "another"];
        const sweep = [...new Set([...times, ...marks.flatMap((time) => [before(time), time, after(time)])])].sort((x, y) => x - y);
        for (const side of ["at", "before"]) for (const time of [...sweep, NaN]) ask(id, time, side, ids);
        // Planted: a member's death a step later in the spans in force at it is found there.
        for (const time of marks) {
          const spans = run.memberSpans(id, time, "at");
          if (!spans || plantedFound) continue;
          for (let row = 0; row < spans.count && !plantedFound; row += 1) {
            if (spans.death[row] !== time) continue;
            const member = memberId(id, spans.numbers[row]);
            spans.death[row] = after(time);
            plantedFound = memberAliveIn(spans, row, time, "at") !== run.alive(member, time, "at");
            spans.death[row] = time;
          }
        }
      }
    }
  }
  assert.ok(populations >= 2 && compared > 2000, `${populations} populations, ${compared} comparisons`);
  assert.ok(plantedFound, "a member's death planted a step later in the spans is found");

  // Places: readPlacesMany against readPlaces for every member of the population on a position track, and one no table
  // lists, every field bit for bit; each chunk read once for all of them.
  for (const name of ["populations", "populations-small"]) {
    const [run] = await runsOf(name), population = [...run.populations.values()][0];
    const { numbers } = await numbersOf(run, population), sources = numbers.map((n) => placeSource(run, memberId(population.id, n)));
    assert.ok(sources.every((source) => !source.none && source.member !== undefined), name);
    const views = { count: 0 }, chunk = run.store.chunk.bind(run.store);
    run.store.chunk = (...args) => ((views.count += 1), chunk(...args));
    const many = await readPlacesMany(run, sources), together = views.count;
    views.count = 0;
    const one = [];
    for (const source of sources) one.push(await readPlaces(run, source));
    for (const [k, source] of sources.entries()) assert.ok(samePlaces(many[k], one[k]), `${name}: ${source.entity}`);
    assert.ok(together < views.count, `${name}: ${together} chunk views together, ${views.count} one by one`);
    // Planted: one member's place a step off is found.
    const k = many.findIndex((places) => places.ok === null || places.ok.some(Boolean)), row = many[k].ok ? many[k].ok.indexOf(1) : 0;
    many[k].xyz[3 * row] = after(many[k].xyz[3 * row]);
    assert.ok(!samePlaces(many[k], one[k]), `${name}: a member's place planted a step off is found`);
  }

  // touchAll on a run of populations: keyed as any other (the sweep of every package, populations among them, holds it
  // to every touch); here it says the same at some calls, and a key blind to a population's stream is found.
  {
    const [run] = await runsOf("populations-small"), times = await timesOf(run), found = await sweepTouch(run, times);
    assert.equal(found.wrong, null);
    assert.ok(found.same > 0, "touchAll says the same on a run of populations");
    const [blind] = await runsOf("populations-small"), streams = new Set([...blind.tracks.values()].filter((track) => track.population).map((track) => track.stream));
    blind.touchKey(times[0], "at", null);
    blind.touchPlan = { streams: blind.touchPlan.streams.filter(({ stream }) => !streams.has(stream)), length: blind.touchPlan.length - 5 * streams.size };
    blind.touchKeys = null;
    assert.notEqual((await sweepTouch(blind, times)).wrong, null, "a key blind to a population's stream is found");
  }
});

/** An HTTP resolver over a package's folder, its fetch answered from the files: { resolver, fetched } (each path fetched). */
function served(folder, options = {}, make = httpResolver) {
  const fetched = [], base = "https://example.invalid/package";
  const fetch = async (url, init) => {
    assert.equal(init.cache, "no-store");
    const name = url.slice(base.length + 1);
    fetched.push(name);
    const bytes = readFileSync(path.join(folder, name));
    return new Response(bytes, { status: 200, headers: { "content-length": String(bytes.length) } });
  };
  return { resolver: make(base, { fetch, ...options }), fetched };
}

/**
 * What a resolver made by `make` keeps over two visits of a package where the page asked for nothing kept: { keeps, opened,
 * fetchedAgain } (whether it says it keeps, how often the browser's Cache Storage was opened, and whether the second visit
 * fetched the data files again). The default's answer is { keeps: false, opened: 0, fetchedAgain: true }.
 */
async function unasked(folder, make = httpResolver) {
  const opened = [], store = new Map();
  const caches = { open: async (name) => (opened.push(name), { match: async (url) => store.get(url)?.clone(), put: async (url, response) => void store.set(url, new Response(await response.arrayBuffer())), delete: async (url) => store.delete(url) }) };
  const realCaches = globalThis.caches;
  globalThis.caches = caches;
  try {
    let keeps = false, fetchedAgain = false;
    for (let visit = 0; visit < 2; visit += 1) {
      const { resolver, fetched } = served(folder, {}, make);
      keeps ||= Boolean(resolver.keeps);
      await everyResource(resolver);
      if (visit === 1) fetchedAgain = fetched.some((name) => name.endsWith(".bin"));
    }
    return { keeps, opened: opened.length, fetchedAgain };
  } finally {
    globalThis.caches = realCaches;
  }
}

/** Every resource of every run read through a package's store: each one's bytes, by its path. */
async function everyResource(resolver) {
  const pkg = await openPackage(resolver), out = new Map();
  for (const entry of pkg.runs) {
    const run = await pkg.openRun(entry.run_id);
    if (!run.store) continue;
    run.store.budget = Infinity;
    for (const name of Object.keys(run.store.index.resources)) {
      await run.store.read(name).catch(() => {});
      const held = run.store.resources.get(name);
      out.set(`${run.id}/${name}`, held ? new Uint8Array(held.buffer) : null);
    }
  }
  return out;
}

const documentsOf = (fetched) => fetched.filter((name) => name.endsWith(".json"));

test("the HTTP resolver keeps nothing unless the page gives it a keep; with one, a data file is kept by its digest and served only as its digest's bytes, and every document is fetched (point 8)", async () => {
  const folder = path.join(packages, "bodies-in-medium-small");
  // No keep: nothing kept anywhere, every file fetched at each visit; the browser's Cache Storage is never opened.
  assert.deepEqual(await unasked(folder), { keeps: false, opened: 0, fetchedAgain: true }, "nothing kept where the page did not ask");
  // A keep: the first visit fetches every file and keeps the data files (only), by their digests; the second fetches
  // every document and no data file; every file's bytes are the same.
  const keep = memoryKeep(), first = served(folder, { keep }), whole = await everyResource(first.resolver);
  const digests = new Set(Object.values(JSON.parse(readFileSync(path.join(folder, "runs", "swimming", "replay.json"), "utf8")).resources).map((entry) => entry.sha256));
  assert.ok(keep.files.size > 0 && [...keep.files.keys()].every((digest) => digests.has(digest)), "only data files, by their digests");
  // (Each kept file's digest worked out once: the resolver holds it to it, and the store, which takes those very bytes, does not again.)
  const { subtle } = globalThis.crypto, { digest: worked } = subtle;
  let workedOut = 0;
  subtle.digest = (...args) => ((workedOut += 1), worked.apply(subtle, args));
  const second = served(folder, { keep }), again = await everyResource(second.resolver).finally(() => delete subtle.digest);
  assert.equal(workedOut, whole.size + documentsOf(second.fetched).filter((name) => name !== "experiment_package.json").length, "a digest for each data file and each document the manifest gives one for");
  assert.deepEqual(second.fetched, documentsOf(first.fetched), "the second visit fetches the documents, and no data file");
  for (const [name, bytes] of whole) assert.ok(sameBits(bytes, again.get(name)), name);
  // A changed package (one data file's bytes and its index's digest, and the index's own in the manifest): its changed file
  // is fetched, the others served from the keep, and what is read is the package as it now stands.
  const changed = path.join(scratch, "changed-package");
  cpSync(folder, changed, { recursive: true });
  const indexFile = path.join(changed, "runs", "swimming", "replay.json"), index = JSON.parse(readFileSync(indexFile, "utf8"));
  const [dataName, dataEntry] = Object.entries(index.resources).find(([name]) => name.endsWith(".bin"));
  const bytes = readFileSync(path.join(changed, "runs", "swimming", dataName));
  // One bit of its last byte turned: the file's digest is what changes.
  bytes[bytes.length - 1] ^= 1;
  writeFileSync(path.join(changed, "runs", "swimming", dataName), bytes);
  const digest = await crypto.subtle.digest("SHA-256", bytes).then((buffer) => [...new Uint8Array(buffer)].map((b) => b.toString(16).padStart(2, "0")).join(""));
  index.resources[dataName] = { ...dataEntry, sha256: digest };
  const indexBytes = Buffer.from(JSON.stringify(index));
  writeFileSync(indexFile, indexBytes);
  const manifestFile = path.join(changed, "experiment_package.json"), manifest = JSON.parse(readFileSync(manifestFile, "utf8"));
  const indexDigest = await crypto.subtle.digest("SHA-256", indexBytes).then((buffer) => [...new Uint8Array(buffer)].map((b) => b.toString(16).padStart(2, "0")).join(""));
  manifest.runs[0].documents["runs/swimming/replay.json"] = { byte_length: indexBytes.length, sha256: indexDigest };
  writeFileSync(manifestFile, JSON.stringify(manifest));
  const third = served(changed, { keep }), now = await everyResource(third.resolver);
  assert.deepEqual(third.fetched.filter((name) => name.endsWith(".bin")), [`runs/swimming/${dataName}`], "the changed file alone is fetched");
  assert.ok(sameBits(now.get(`swimming/${dataName}`), new Uint8Array(bytes)), "the changed file is read as it now stands");
  // A kept copy that is not its digest's bytes is let go and the file fetched: never said as resource.digest.
  const [someDigest] = keep.files.keys();
  new Uint8Array(keep.files.get(someDigest)).fill(0); // the very bytes it gave before, held to the digest then: held again
  const fourth = served(folder, { keep }), report = await checkPackage(fourth.resolver);
  assert.equal(report.problems.length, 0, JSON.stringify(report.problems.slice(0, 2)));
  // The one thing a keep changes, said plainly: a data file changed while its index did not is refused when fetched and
  // played from the copy kept under the digest the index still gives.
  const stale = path.join(scratch, "stale-package");
  cpSync(folder, stale, { recursive: true });
  const staleBytes = readFileSync(path.join(stale, "runs", "swimming", dataName));
  staleBytes[staleBytes.length - 1] ^= 1;
  writeFileSync(path.join(stale, "runs", "swimming", dataName), staleBytes);
  assert.ok((await checkPackage(served(stale).resolver)).problems.some((item) => item.code === "resource.digest"), "fetched: refused");
  assert.equal((await checkPackage(served(stale, { keep: memoryKeep() }).resolver)).problems.some((item) => item.code === "resource.digest"), true, "a keep that holds nothing yet: refused too");
  const warm = memoryKeep();
  await everyResource(served(folder, { keep: warm }).resolver);
  assert.equal((await checkPackage(served(stale, { keep: warm }).resolver)).problems.length, 0, "kept: played from the copy kept under the digest");
  // Cache Storage across visits, over a store of the test's own: kept, found by its digest, let go.
  const store = new Map(), fake = { open: async () => ({ match: async (url) => store.get(url), put: async (url, response) => void store.set(url, new Response(await response.arrayBuffer())), delete: async (url) => store.delete(url) }) };
  const cache = cacheKeep("cells-packages", { caches: fake });
  await cache.put("ab", new Uint8Array([1, 2, 3]).buffer);
  assert.deepEqual([...new Uint8Array(await cache.get("ab"))], [1, 2, 3]);
  await cache.delete("ab");
  assert.equal(await cache.get("ab"), undefined);
});

test("a resolver's planted faults are found: a keep by path that serves a changed package's old file, and a file kept where the page did not ask (point 9)", async () => {
  const folder = path.join(packages, "bodies-in-medium-small"), changed = path.join(scratch, "changed-package");
  // A keep by path, served unchecked (what this resolver never does): the changed package's file is played as it was, and
  // the store refuses it.
  const byPath = new Map(), plain = served(folder);
  const planted = { ...plain.resolver, keeps: true, async read(name, options) {
    if (name.endsWith(".bin") && byPath.has(name)) return byPath.get(name);
    return plain.resolver.read(name, options);
  }, async kept() {} };
  const pkg = await openPackage(planted), [run] = await Promise.all((await pkg).runs.map((entry) => pkg.openRun(entry.run_id)));
  for (const name of Object.keys(run.store.index.resources)) {
    await run.store.read(name);
    byPath.set(`runs/swimming/${name}`, run.store.resources.get(name).buffer);
  }
  const report = await checkPackage({ ...served(changed).resolver, keeps: true, read: (name, options) => (name.endsWith(".bin") && byPath.has(name) ? Promise.resolve(byPath.get(name)) : served(changed).resolver.read(name, options)), kept: async () => {} });
  assert.ok(report.problems.some((item) => item.code === "resource.digest"), "the planted keep by path is found: the changed package refused as it was");
  // A file kept where the page did not ask: a resolver whose default is a keep in Cache Storage fails the check the real
  // default passes (it says it keeps, opens Cache Storage, and the second visit fetches no data file).
  const keepsUnasked = (base, options) => httpResolver(base, { keep: cacheKeep("planted"), ...options });
  const found = await unasked(folder, keepsUnasked);
  assert.notDeepEqual(found, { keeps: false, opened: 0, fetchedAgain: true }, "the planted default keep is found");
  assert.ok(found.keeps && found.opened > 0 && !found.fetchedAgain, JSON.stringify(found));
});
