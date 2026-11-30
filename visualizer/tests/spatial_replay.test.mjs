// The spatial replay, v2, from a source package to a state at a time (docs/spatial_replay_v2/SPECIFICATION.md):
// the fixtures (tools/make_replay_fixtures.py), the tools' validator (tools/check_replay_package.py), the packager
// (tools/pack_replay.py) and the reader (src/spatial/).
//
// What holds the pieces to more than each other:
//   - the two validators are written apart, one in Python and one in JavaScript, and must give the same codes for
//     every breach of the table below, and none for the sound packages;
//   - what the reader answers is held to numbers written down by hand from the contract's own formulas (a quarter
//     turn about +z takes +x to +y), never to a round trip through this code.
//
// Every number is invented and every package says so. No world is compiled, no engine is run and no browser is
// started. The packages are written under out/, in this test's own scratch folder.
//
//   node --test tests/spatial_replay.test.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { cpSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { NAMES } from "../src/spatial/contract.js";
import { apply } from "../src/spatial/math.js";
import { checkPackage, openPackage } from "../src/spatial/package.js";
import { folderResolver } from "../tools/lib/package_folder.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const TOOLS = path.join(ROOT, "tools");
mkdirSync(path.join(ROOT, "out"), { recursive: true });
const scratch = mkdtempSync(path.join(ROOT, "out", "spatial-replay-"));
test.after(() => rmSync(scratch, { recursive: true, force: true }));

const python = (args, options = {}) => spawnSync("python3", ["-I", ...args], { encoding: "utf8", maxBuffer: 64 << 20, ...options });
const readJson = (file) => JSON.parse(readFileSync(file, "utf8"));
const writeJson = (file, data) => writeFileSync(file, `${JSON.stringify(data, null, 1)}\n`);
const digest = (raw) => createHash("sha256").update(raw).digest("hex");
const files = (folder, under = "") => readdirSync(path.join(folder, under), { withFileTypes: true }).flatMap((item) => (item.isDirectory() ? files(folder, path.join(under, item.name)) : [path.join(under, item.name)])).sort();
const sameFolders = (a, b) => assert.deepEqual(files(a).map((file) => [file, digest(readFileSync(path.join(a, file)))]), files(b).map((file) => [file, digest(readFileSync(path.join(b, file)))]));
const codesOf = (report) => [...new Set(report.problems.map((item) => item.code))].sort();

// ---------------------------------------------------------------- the packages: written once, here

const fixtures = path.join(scratch, "fixtures"), play = path.join(scratch, "play");
const made = python([path.join(TOOLS, "make_replay_fixtures.py"), fixtures]);
assert.equal(made.status, 0, made.stderr);
const packed = python([path.join(TOOLS, "pack_replay.py"), path.join(fixtures, "many-turns"), path.join(play, "many-turns")]);
assert.equal(packed.status, 0, packed.stdout + packed.stderr);
// The same run cut into resources of at most 4096 bytes: five of them, so that a seek can land between two.
const small = python([path.join(TOOLS, "pack_replay.py"), path.join(fixtures, "many-turns"), path.join(play, "many-turns-small"), "--target", "4096"]);
assert.equal(small.status, 0, small.stdout + small.stderr);

const QUARTER = Math.PI / 2, DT = 1 / 1024; // the fixture's own numbers: a quarter turn each sample, 1/1024 s apart
const RUN = "turns-a", RUN_FOLDER = path.join("runs", RUN);

test("the tools and the reader hold one table of names", () => {
  const said = python(["-c", `import json, sys\nsys.path.insert(0, ${JSON.stringify(TOOLS)})\nfrom lib import replay_contract as C\nprint(json.dumps(C.names()))`]);
  assert.equal(said.status, 0, said.stderr);
  assert.deepEqual(JSON.parse(JSON.stringify(NAMES)), JSON.parse(said.stdout));
});

test("a fixture and its play package are the same bytes each time they are written, and a 64-bit array passes through as its own bytes", () => {
  const again = path.join(scratch, "again");
  assert.equal(python([path.join(TOOLS, "make_replay_fixtures.py"), path.join(again, "fixtures")]).status, 0);
  sameFolders(fixtures, path.join(again, "fixtures"));
  assert.equal(python([path.join(TOOLS, "pack_replay.py"), path.join(again, "fixtures", "many-turns"), path.join(again, "play")]).status, 0);
  sameFolders(path.join(play, "many-turns"), path.join(again, "play"));
  // The phase array's bytes in the play package are its bytes in the source package.
  const source = readJson(path.join(fixtures, "many-turns", RUN_FOLDER, "source_arrays.json")).arrays["shaft-phase-values"].chunks[0].source;
  const chunk = readJson(path.join(play, "many-turns", RUN_FOLDER, "replay.json")).arrays["shaft-phase-values"].chunks[0];
  const before = readFileSync(path.join(fixtures, "many-turns", RUN_FOLDER, source.resource)).subarray(source.byte_offset, source.byte_offset + source.byte_length);
  const after = readFileSync(path.join(play, "many-turns", RUN_FOLDER, chunk.resource)).subarray(chunk.byte_offset, chunk.byte_offset + chunk.byte_length);
  assert.equal(before.length, 1201 * 8);
  assert.ok(before.equals(after));
  // Nothing is written over, and a play package is not packed again.
  assert.equal(python([path.join(TOOLS, "pack_replay.py"), path.join(fixtures, "many-turns"), path.join(play, "many-turns")]).status, 2);
  const twice = python([path.join(TOOLS, "pack_replay.py"), path.join(play, "many-turns"), path.join(again, "twice"), "--json"]);
  assert.equal(twice.status, 1);
  assert.deepEqual(codesOf(JSON.parse(twice.stdout)), ["manifest.level"]);
});

// ---------------------------------------------------------------- the two validators, on one table of breaches

/** Give each run's documents their own lengths and digests again, after a breach edited one of them. */
function restamp(folder) {
  const file = path.join(folder, NAMES.manifest_file), manifest = readJson(file);
  for (const run of manifest.runs) for (const name of Object.keys(run.documents)) run.documents[name] = { byte_length: statSync(path.join(folder, name)).size, sha256: digest(readFileSync(path.join(folder, name))) };
  writeJson(file, manifest);
}
const edit = (file, change) => {
  const data = readJson(file);
  change(data);
  writeJson(file, data);
};
/** Change the values of one array of the run (64-bit), and give its resource its new digest in the index. */
function editArray(folder, id, change) {
  const indexFile = path.join(folder, RUN_FOLDER, "replay.json"), index = readJson(indexFile);
  for (const chunk of index.arrays[id].chunks) {
    const file = path.join(folder, RUN_FOLDER, chunk.resource), raw = readFileSync(file);
    change(new Float64Array(raw.buffer, raw.byteOffset + chunk.byte_offset, chunk.byte_length / 8), chunk);
    writeFileSync(file, raw);
    index.resources[chunk.resource].sha256 = digest(raw);
  }
  writeJson(indexFile, index);
}
const manifestOf = (folder, change) => edit(path.join(folder, NAMES.manifest_file), change);
const viewOf = (folder, change) => edit(path.join(folder, RUN_FOLDER, "view.json"), change);
const indexOf = (folder, change) => edit(path.join(folder, RUN_FOLDER, "replay.json"), change);
const data = (folder) => path.join(folder, RUN_FOLDER, "data", "segment-0000-0000.bin");

// Each breach breaks one thing of a copy of the sound play package, and must give its own code from both validators.
// `stamp: false` leaves the manifest's digests as they were: the breach is that a document changed under them.
const BREACHES = [
  { name: "a manifest of the first replay path", code: "manifest.format", make: (f) => manifestOf(f, (m) => (m.format = "cells.experiment_package@1")) },
  { name: "a schema version of another major", code: "manifest.version", make: (f) => manifestOf(f, (m) => (m.schema_version = "3.0.0")) },
  { name: "a required capability the contract does not define", code: "capability.unknown", make: (f) => manifestOf(f, (m) => m.required_capabilities.push("made_up@1")) },
  { name: "a required capability that is reserved", code: "capability.unknown", make: (f) => manifestOf(f, (m) => m.required_capabilities.push("sheet_geometry@1")) },
  { name: "a judgement with an answer and no judging", code: "manifest.judgement", make: (f) => manifestOf(f, (m) => (m.experiment.judgement.answer = "yes")) },
  { name: "no licence", code: "manifest.licence", make: (f) => manifestOf(f, (m) => delete m.licence) },
  { name: "a path of a machine in a play package", code: "machine.path", make: (f) => manifestOf(f, (m) => (m.provenance.says = "written at /home/someone/run")) },
  { name: "a view changed under the manifest's digest", code: "document.digest", stamp: false, make: (f) => viewOf(f, (v) => (v.tracks[0].label = "Another label")) },
  { name: "a document the view names that the manifest does not list", code: "document.missing", stamp: false, make: (f) => manifestOf(f, (m) => delete m.runs[0].documents[`runs/${RUN}/evidence.json`]) },
  { name: "one byte of a data file changed", code: "resource.digest", make: (f) => writeFileSync(data(f), Buffer.from(readFileSync(data(f)).map((byte, k) => (k === 12345 ? byte ^ 1 : byte)))) },
  { name: "a data file cut short", code: "resource.length", make: (f) => writeFileSync(data(f), readFileSync(data(f)).subarray(0, 1000)) },
  { name: "a chunk whose bytes are not its rows", code: "chunk.length", make: (f) => indexOf(f, (i) => (i.arrays["shaft-phase-values"].chunks[0].byte_length -= 8)) },
  { name: "a chunk that reaches past its resource", code: "chunk.bounds", make: (f) => indexOf(f, (i) => (i.arrays["shaft-phase-values"].chunks[0].byte_offset += 8)) },
  { name: "chunks that leave a row out", code: "chunk.rows", make: (f) => indexOf(f, (i) => Object.assign(i.arrays["shaft-time"].chunks[0], { row_count: 1200, byte_length: 9600 })) },
  { name: "a resource that leaves the package", code: "path.form", make: (f) => indexOf(f, (i) => (i.arrays["shaft-time"].chunks[0].resource = "../segment.bin")) },
  { name: "a chunk with a source locator in a play package", code: "chunk.source", make: (f) => indexOf(f, (i) => (i.arrays["shaft-time"].chunks[0].source = { kind: "raw" })) },
  // One boundary is one 64-bit number: the next number after 0 is another time.
  { name: "a support that starts one step of a 64-bit number late", code: "segment.support", make: (f) => viewOf(f, (v) => (v.streams[0].segments[0].support.start_s = Number.MIN_VALUE)) },
  { name: "a chunk whose time bound is not its last row's time", code: "chunk.time", make: (f) => indexOf(f, (i) => (i.arrays["shaft-phase-values"].chunks[0].time_max_s = 1.171875 + 2 ** -40)) },
  { name: "times that do not increase", code: "time.increasing", make: (f) => editArray(f, "shaft-time", (t) => (t[600] = t[599])) },
  { name: "a value that is not a number", code: "value.finite", make: (f) => editArray(f, "shaft-phase-values", (p) => (p[7] = Number.NaN)) },
  { name: "a phase in turns", code: "track.field", make: (f) => viewOf(f, (v) => (v.tracks[0].unit = "turn")) },
  { name: "a track with a support of its own", code: "track.field", make: (f) => viewOf(f, (v) => (v.tracks[0].segments[0].support = { start_s: 0, end_s: 1, end_inclusive: true })) },
  { name: "a phase that asks for a spline", code: "track.interpolation", make: (f) => viewOf(f, (v) => (v.tracks[0].segments[0].interpolation.value = "cubic")) },
  { name: "an interpolated track with no largest gap", code: "track.interpolation", make: (f) => viewOf(f, (v) => delete v.tracks[0].segments[0].interpolation.max_gap_s) },
  { name: "a track on a stream that is not there", code: "track.stream", make: (f) => viewOf(f, (v) => (v.tracks[0].stream_id = "another")) },
  { name: "a track whose capability the run does not require", code: "capability.undeclared", make: (f) => viewOf(f, (v) => (v.required_capabilities = ["raw_binary@1"])) },
  { name: "an axis that is not a unit vector", code: "unit.norm", make: (f) => viewOf(f, (v) => (v.frames[1].phase_attachment.axis_in_mount = [0, 0, 1.001])) },
  { name: "a frame driven twice", code: "frame.transform", make: (f) => viewOf(f, (v) => (v.frames[1].static = { position: [0, 0, 0], orientation: [0, 0, 0, 1] })) },
  { name: "a frame whose parents form a ring", code: "frame.parent", make: (f) => viewOf(f, (v) => (v.frames[0].parent_frame_id = "shaft-frame")) },
  { name: "an entity type with no namespace", code: "entity.field", make: (f) => viewOf(f, (v) => (v.entities[1].type = "shaft")) },
  { name: "an origin that is not one of the six", code: "origin.kind", make: (f) => viewOf(f, (v) => (v.tracks[0].origin.kind = "measured")) },
  { name: "a view of another run", code: "view.run", make: (f) => viewOf(f, (v) => (v.run_id = "another")) },
];

test("the two validators pass the sound packages and give the same code for each breach", async () => {
  const sound = [path.join(play, "many-turns"), path.join(play, "many-turns-small")];
  const folders = BREACHES.map((breach, k) => {
    const folder = path.join(scratch, "breach", String(k).padStart(2, "0"));
    cpSync(sound[0], folder, { recursive: true });
    breach.make(folder);
    if (breach.stamp !== false) restamp(folder);
    return folder;
  });
  // The tools' validator, once over them all; a source package is its own to check, and passes too.
  const said = python([path.join(TOOLS, "check_replay_package.py"), "--json", path.join(fixtures, "many-turns"), ...sound, ...folders]);
  assert.equal(said.status, 1, said.stderr);
  const reports = JSON.parse(said.stdout);
  for (const report of reports.slice(0, 3)) assert.deepEqual(report.problems, [], report.folder);
  for (const folder of sound) assert.deepEqual(await checkPackage(folderResolver(folder)), { readable: true, problems: [], notes: [] });
  const known = new Set(Object.keys(JSON.parse(python([path.join(TOOLS, "check_replay_package.py"), "--codes", "--json"]).stdout)));
  for (const [k, breach] of BREACHES.entries()) {
    const theirs = codesOf(reports[3 + k]), ours = codesOf(await checkPackage(folderResolver(folders[k])));
    assert.deepEqual(theirs, [breach.code], `the tools' validator on ${breach.name}: ${JSON.stringify(reports[3 + k].problems.map((item) => item.says))}`);
    assert.deepEqual(ours, [breach.code], `the reader's validator on ${breach.name}`);
    assert.ok(known.has(breach.code));
  }
  // A problem names its file and its field, and both places of two times that differ.
  const support = reports[3 + BREACHES.findIndex((breach) => breach.code === "segment.support")].problems[0];
  assert.deepEqual([support.file, support.field], [`runs/${RUN}/view.json`, "streams[0].segments[0].support.start_s"]);
  assert.match(support.says, /support\.start_s as 5e-324, and its time array 'shaft-time' has 0\.0 there/);
  // A source package is not played: the reader names the packager.
  assert.deepEqual(codesOf(await checkPackage(folderResolver(path.join(fixtures, "many-turns")))), ["manifest.level"]);
});

// ---------------------------------------------------------------- the reader, against numbers written down by hand

const near = (found, wanted, bound = 1e-12) => assert.ok(found.length === wanted.length && found.every((value, k) => Math.abs(value - wanted[k]) <= bound), `${JSON.stringify(found)} is not ${JSON.stringify(wanted)}`);

test("a recorded phase turns its frame right-handed about the mount's axis, keeps its whole turns, and is never made up", async () => {
  const pkg = await openPackage(folderResolver(path.join(play, "many-turns")));
  assert.equal(pkg.blocked, null);
  assert.equal(pkg.example.says, "Invented numbers · no run of Cells' engine");
  const run = await pkg.openRun(RUN);
  assert.equal(run.blocked, null);
  assert.deepEqual([run.start, run.end], [0, 1200 * DT]);
  // Nothing is read until a time is asked for; until then a sample says it is being read, and is no value.
  assert.deepEqual(run.store.held(), { resources: 0, bytes: 0, views: 0, loading: 0, fetched: 0 });
  assert.deepEqual(run.sample("shaft-phase", DT), { status: "loading" });

  // On sample 1 the phase is a quarter turn. The frame is T_mount * Rot(+z, phase) * T_rest, with the mount at
  // (10, 0, 0) and the rest at (1, 0, 0): its origin goes (1,0,0) -> (0,1,0) -> (10,1,0), and its +x axis points
  // along the world's +y. A turn the other way would give (10,-1,0).
  assert.deepEqual(await run.prepare(DT), { seek: 1, current: true });
  const saved = run.sample("shaft-phase", DT);
  assert.deepEqual([saved.status, saved.value, saved.sampleTime, saved.row], ["saved", QUARTER, DT, 1]);
  const frame = run.frame("shaft-frame", DT);
  assert.ok(frame.available);
  near(apply(frame, [0, 0, 0]), [10, 1, 0]);
  near(apply(frame, [1, 0, 0]), [10, 2, 0]);
  near(apply(frame, [0, 0, 1]), [10, 1, 1]);
  near(frame.orientation, [0, 0, Math.SQRT1_2, Math.SQRT1_2]);
  // The body's frame is static, and the world is the root.
  assert.deepEqual(run.frame("body-frame", DT), { available: true, position: [0, 0, 0], orientation: [0, 0, 0, 1] });

  // Half way to sample 2 the track's own policy (phase_linear) gives one and a half quarter turns, and says it interpolated.
  await run.prepare(1.5 * DT);
  const between = run.sample("shaft-phase", 1.5 * DT);
  assert.deepEqual([between.status, between.policy, between.sampleTime, between.nextTime], ["interpolated", "phase_linear", DT, 2 * DT]);
  near([between.value], [1.5 * QUARTER]);

  // The reversal is on sample 800, at 200 whole turns; the run ends 100 turns back. No turn is lost to a wrap.
  await run.prepare(800 * DT);
  assert.equal(run.sample("shaft-phase", 800 * DT).value, 800 * QUARTER);
  await run.prepare(run.end);
  assert.equal(run.sample("shaft-phase", run.end).value, 400 * QUARTER);
  near(apply(run.frame("shaft-frame", run.end), [0, 0, 0]), [11, 0, 0], 1e-9); // whole turns: back where it began

  // Outside the recorded time there is no value: nothing is held on past the last sample.
  assert.equal(run.sample("shaft-phase", run.end + DT).status, "unavailable");
  assert.equal(run.frame("shaft-frame", -DT).available, false);
  assert.equal(run.sample("no-such-track", DT).status, "unavailable");
});

test("a seek to any time gives what a seek through every resource gives, and an old seek never becomes the state shown", async () => {
  const whole = await (await openPackage(folderResolver(path.join(play, "many-turns")))).openRun(RUN);
  const log = [];
  // The first resource answers late: a seek that waits for it is overtaken.
  const slow = folderResolver(path.join(play, "many-turns-small"), { log, delay: (file) => (file.endsWith("segment-0000-0000.bin") ? 60 : 0) });
  const run = await (await openPackage(slow)).openRun(RUN);
  assert.equal(Object.keys(run.store.index.resources).length, 5);

  const early = run.prepare(3 * DT); // needs the first resource
  const late = run.prepare(1000.5 * DT); // made before the first answers, and needs the last
  assert.deepEqual(await late, { seek: 2, current: true });
  assert.deepEqual(await early, { seek: 1, current: false }, "the older seek is told it is no longer the one shown");
  assert.equal(run.sample("shaft-phase", 3 * DT).status, "loading", "what the older seek waited for was let go");

  // The same answers from five resources as from one, on samples, between them, and across a resource's edge.
  await whole.prepare(0);
  const rows = run.store.descriptor("shaft-time").chunks.map((chunk) => chunk.row_start);
  assert.deepEqual(rows, [0, 256, 512, 768, 1024]);
  for (const time of [1000.5 * DT, 255 * DT, 255.5 * DT, 256 * DT, 767.25 * DT, 1200 * DT, 0]) {
    await run.prepare(time);
    const { segment: _, ...one } = whole.sample("shaft-phase", time), { segment: __, ...five } = run.sample("shaft-phase", time);
    assert.deepEqual(five, one, `at ${time}`);
    assert.notEqual(five.status, "unavailable");
  }
  near([run.sample("shaft-phase", 255.5 * DT).value], [255.5 * QUARTER]); // between the last row of one resource and the first of the next
  // Only what a time needs was fetched: no seek read the whole run.
  assert.ok(log.filter((file) => file.endsWith(".bin")).length <= 9, log.join(" "));
});
