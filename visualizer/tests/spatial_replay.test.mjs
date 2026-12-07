// The spatial replay, v2, from a source package to a state at a time (docs/spatial_replay_v2/SPECIFICATION.md):
// the fixtures (tools/make_replay_fixtures.py), the tools' validator (tools/check_replay_package.py), the packager
// (tools/pack_replay.py) and the reader (src/spatial/).
//
// What holds the pieces to more than each other:
//   - the two validators are written apart, one in Python and one in JavaScript, and must give the same codes for
//     every breach of the table below, and none for the sound packages;
//   - what the reader answers is held to numbers written down by hand from the contract's own formulas (a quarter
//     turn about +z takes +x to +y; a speed is a torque over a drag), never to a round trip through this code.
//
// Every number is invented and every package says so, but one: the engine's real run of Milestone 0, committed as the
// source package its recorder wrote (tests/engine-packages/m0-free-rotor), held to numbers derived by hand from its own
// parameters. No world is compiled, no engine is run and no browser is started. The packages are written under out/, in
// this test's own scratch folder.
//
//   node --test tests/spatial_replay.test.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { cpSync, existsSync, linkSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, unlinkSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { NAMES, TYPED } from "../src/spatial/contract.js";
import { apply } from "../src/spatial/math.js";
import { checkPackage, openPackage } from "../src/spatial/package.js";
import { folderResolver } from "../tools/lib/package_folder.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const TOOLS = path.join(ROOT, "tools");
mkdirSync(path.join(ROOT, "out"), { recursive: true });
const scratch = mkdtempSync(path.join(ROOT, "out", "spatial-replay-"));
test.after(() => rmSync(scratch, { recursive: true, force: true }));

const python = (args, options = {}) => spawnSync("python3", ["-I", ...args], { encoding: "utf8", maxBuffer: 64 << 20, ...options });
const tool = (name, ...args) => python([path.join(TOOLS, name), ...args]);
const readJson = (file) => JSON.parse(readFileSync(file, "utf8"));
const writeJson = (file, data) => writeFileSync(file, `${JSON.stringify(data, null, 1)}\n`);
const digest = (raw) => createHash("sha256").update(raw).digest("hex");
const files = (folder, under = "") => readdirSync(path.join(folder, under), { withFileTypes: true }).flatMap((item) => (item.isDirectory() ? files(folder, path.join(under, item.name)) : [path.join(under, item.name)])).sort();
const sameFolders = (a, b) => assert.deepEqual(files(a).map((file) => [file, digest(readFileSync(path.join(a, file)))]), files(b).map((file) => [file, digest(readFileSync(path.join(b, file)))]));
const codesOf = (report) => [...new Set(report.problems.map((item) => item.code))].sort();

// ---------------------------------------------------------------- the packages: written once, here

const FIXTURES = ["many-turns", "driven-shaft", "gaps", "body-with-part", "heading", "lives", "two-clocks", "interval", "curve", "moving-rod", "schematic-mounts"];
const fixtures = path.join(scratch, "fixtures"), play = path.join(scratch, "play");
const made = tool("make_replay_fixtures.py", fixtures);
assert.equal(made.status, 0, made.stderr);
for (const name of FIXTURES) {
  const packed = tool("pack_replay.py", path.join(fixtures, name), path.join(play, name));
  assert.equal(packed.status, 0, packed.stdout + packed.stderr);
}
// One run cut into resources of at most 4096 bytes, so that a seek can land between two of them.
const small = tool("pack_replay.py", path.join(fixtures, "many-turns"), path.join(play, "many-turns-small"), "--target", "4096");
assert.equal(small.status, 0, small.stdout + small.stderr);
const open = async (name, run, options) => (await openPackage(folderResolver(path.join(play, name), options))).openRun(run);

const QUARTER = Math.PI / 2, DT = 1 / 1024; // many turns: a quarter turn each sample, 1/1024 s apart

test("the tools and the reader hold one table of names", () => {
  const said = python(["-c", `import json, sys\nsys.path.insert(0, ${JSON.stringify(TOOLS)})\nfrom lib import replay_contract as C\nprint(json.dumps(C.names()))`]);
  assert.equal(said.status, 0, said.stderr);
  assert.deepEqual(JSON.parse(JSON.stringify(NAMES)), JSON.parse(said.stdout));
});

test("a fixture and its play package are the same bytes each time they are written, and a 64-bit array passes through as its own bytes", () => {
  const again = path.join(scratch, "again");
  assert.equal(tool("make_replay_fixtures.py", path.join(again, "fixtures")).status, 0);
  sameFolders(fixtures, path.join(again, "fixtures"));
  for (const name of FIXTURES) assert.equal(tool("pack_replay.py", path.join(again, "fixtures", name), path.join(again, "play", name)).status, 0);
  for (const name of FIXTURES) sameFolders(path.join(play, name), path.join(again, "play", name));
  // The phase array's bytes in the play package are its bytes in the source package.
  const at = (root, file) => path.join(root, "many-turns", "runs", "turns-a", file);
  const source = readJson(at(fixtures, "source_arrays.json")).arrays["shaft-phase-values"].chunks[0].source;
  const chunk = readJson(at(play, "replay.json")).arrays["shaft-phase-values"].chunks[0];
  const before = readFileSync(at(fixtures, source.resource)).subarray(source.byte_offset, source.byte_offset + source.byte_length);
  const after = readFileSync(at(play, chunk.resource)).subarray(chunk.byte_offset, chunk.byte_offset + chunk.byte_length);
  assert.equal(before.length, 1201 * 8);
  assert.ok(before.equals(after));
  // An arm saved as an .npz packs to the numbers its rule gives, written here by hand: the second segment of the arm
  // at twice the drag runs from 2 s to 3 s at -32 rad/s, from 64 rad, with 2048 pN nm of work each second.
  const index = readJson(path.join(play, "driven-shaft", "runs", "drag-2", "replay.json"));
  const column = (id) => {
    const part = index.arrays[id].chunks[0], raw = readFileSync(path.join(play, "driven-shaft", "runs", "drag-2", part.resource));
    return [...new Float64Array(raw.buffer.slice(raw.byteOffset + part.byte_offset, raw.byteOffset + part.byte_offset + part.byte_length))];
  };
  const times = Array.from({ length: 65 }, (_, n) => (128 + n) / 64);
  assert.deepEqual(column("mechanics-time-s1"), times);
  assert.deepEqual(column("phase-s1"), times.map((t) => 64 - 32 * (t - 2)));
  // The speed's last row, the left-limit sample at 3 s, holds no saved value (it stores 0) and is masked.
  assert.deepEqual(column("speed-s1"), times.map((_, n) => (n === 64 ? 0 : -32)));
  const valid = index.arrays["speed-valid-s1"].chunks[0], flags = readFileSync(path.join(play, "driven-shaft", "runs", "drag-2", valid.resource)).subarray(valid.byte_offset, valid.byte_offset + valid.byte_length);
  assert.deepEqual([...flags], times.map((_, n) => (n === 64 ? 0 : 1)));
  assert.deepEqual(column("work-s1"), times.map((t) => 2048 * t));
  // The packager says what it did, names every document the view names, and writes nothing of the machine.
  const report = readJson(path.join(play, "driven-shaft", "packaging_report.json"));
  assert.deepEqual([report.packager.tool, report.packager.version, report.omitted, report.converted, report.runs.map((run) => run.run_id)], ["visualizer/tools/pack_replay.py", "0.2.0", [], [], ["drag-1", "drag-2"]]);
  // It carries each view over as it is, with its three declarations of detail: it reduces nothing, so it adds no entry
  // of its own, and it writes no `export` (its identity is in the play manifest's provenance). The driven shaft's
  // entries, as its fixture writes them: physical `invented` and `speed-rule`, recording `every-step`,
  // `speed-at-changes` and `one-shaft`, rendering `body-drawn` and `shaft-drawn`.
  for (const run of ["drag-1", "drag-2"]) {
    const [sourceView, playView] = [fixtures, play].map((root) => readJson(path.join(root, "driven-shaft", "runs", run, "view.json")));
    assert.deepEqual(playView, sourceView);
    assert.deepEqual(Object.values(playView.detail).map((entries) => entries.map((entry) => entry.id)), [["invented", "speed-rule"], ["every-step", "speed-at-changes", "one-shaft"], ["body-drawn", "shaft-drawn"]]);
  }
  assert.deepEqual(readJson(path.join(play, "driven-shaft", NAMES.manifest_file)).provenance.packager, { tool: "visualizer/tools/pack_replay.py", version: "0.2.0" });
  assert.deepEqual(Object.keys(readJson(path.join(play, "driven-shaft", NAMES.manifest_file)).runs[0].documents).sort(), ["events.json", "evidence.json", "replay.json", "view.json"].map((name) => `runs/drag-1/${name}`));
  // Nothing is written over, and a play package is not packed again.
  assert.equal(tool("pack_replay.py", path.join(fixtures, "many-turns"), path.join(play, "many-turns")).status, 2);
  const twice = tool("pack_replay.py", path.join(play, "many-turns"), path.join(again, "twice"), "--json");
  assert.equal(twice.status, 1);
  assert.deepEqual(codesOf(JSON.parse(twice.stdout)), ["manifest.level"]);
});

test("the packager builds beside its folder, puts the package there once it is checked, and leaves nothing behind", () => {
  const here = path.join(scratch, "packing"), sources = path.join(scratch, "packing-sources");
  mkdirSync(here, { recursive: true });
  const beside = () => readdirSync(here).filter((item) => item.endsWith(".packing"));
  // A folder beside OUT from another pack is left as it is, and nothing is packed.
  mkdirSync(path.join(here, ".taken.packing"));
  writeFileSync(path.join(here, ".taken.packing", "theirs.txt"), "another pack's\n");
  assert.equal(tool("pack_replay.py", path.join(fixtures, "many-turns"), path.join(here, "taken")).status, 2);
  assert.deepEqual([existsSync(path.join(here, "taken")), readFileSync(path.join(here, ".taken.packing", "theirs.txt"), "utf8")], [false, "another pack's\n"]);
  rmSync(path.join(here, ".taken.packing"), { recursive: true });
  // OUT may be an empty folder: the package takes its place, the same bytes as any pack of the source, and the folder
  // it was built in is gone.
  mkdirSync(path.join(here, "empty"));
  assert.equal(tool("pack_replay.py", path.join(fixtures, "many-turns"), path.join(here, "empty")).status, 0);
  sameFolders(path.join(here, "empty"), path.join(play, "many-turns"));
  assert.deepEqual(beside(), []);
  // A source its check refuses (a path of a machine in its manifest) is refused before anything is written: no OUT, no
  // folder beside it, and not the folder above it that was not there.
  const machine = path.join(sources, "machine");
  cpSync(path.join(fixtures, "many-turns"), machine, { recursive: true });
  edit(path.join(machine, NAMES.manifest_file), (m) => (m.provenance.says = "written at /srv/runs/abc"));
  const refused = tool("pack_replay.py", machine, path.join(here, "above", "refused"), "--json");
  assert.deepEqual([refused.status, codesOf(JSON.parse(refused.stdout)), existsSync(path.join(here, "above"))], [1, ["machine.path"], false]);
  // A failure after writing: a source manifest 64 bytes within the manifest's cap, whose play manifest is over it (it
  // adds the run's documents and the packager's provenance, several hundred bytes). The play package is refused by its
  // own check where it was built; that folder, and the folder above OUT made for it, are removed.
  const full = path.join(sources, "full"), file = path.join(full, NAMES.manifest_file);
  cpSync(path.join(fixtures, "many-turns"), full, { recursive: true });
  edit(file, () => {});
  edit(file, (m) => (m.experiment.description += "x".repeat(NAMES.limits.manifest - 64 - statSync(file).size)));
  assert.equal(statSync(file).size, NAMES.limits.manifest - 64);
  assert.equal(tool("check_replay_package.py", full).status, 0, "the source is within its cap");
  const failed = tool("pack_replay.py", full, path.join(here, "made", "full"), "--json");
  assert.deepEqual([failed.status, codesOf(JSON.parse(failed.stdout)), JSON.parse(failed.stdout).folder, existsSync(path.join(here, "made")), beside()], [1, ["size.cap"], "full", false, []]);
});

// ---------------------------------------------------------------- the two validators, on one table of breaches

/** Give each run's documents, and each refused pick's, their own lengths and digests again, after a breach edited one. */
function restamp(folder) {
  const file = path.join(folder, NAMES.manifest_file), manifest = readJson(file);
  for (const entry of [...manifest.runs, ...(Array.isArray(manifest.refused) ? manifest.refused : [])]) {
    for (const name of Object.keys(entry?.documents ?? {})) entry.documents[name] = { byte_length: statSync(path.join(folder, name)).size, sha256: digest(readFileSync(path.join(folder, name))) };
  }
  writeJson(file, manifest);
}
const edit = (file, change) => {
  const data = readJson(file);
  change(data);
  writeJson(file, data);
};
/** The tools to break one run of a package's copy: its manifest, its view, its index, its events, an array's values. */
const breaker = (folder, run) => ({
  manifest: (change) => edit(path.join(folder, NAMES.manifest_file), change),
  view: (change) => edit(path.join(folder, "runs", run, "view.json"), change),
  index: (change) => edit(path.join(folder, "runs", run, "replay.json"), change),
  events: (change) => edit(path.join(folder, "runs", run, "events.json"), change),
  /** The document the run's provenance names (its evidence). */
  evidence: (change) => edit(path.join(folder, "runs", run, "evidence.json"), change),
  evidenceFile: () => path.join(folder, "runs", run, "evidence.json"),
  /** What the packager says it did. */
  report: (change) => edit(path.join(folder, NAMES.report_file), change),
  /** The file of the refused pick `run` (in the fixture gaps, the pick `refused`). */
  refusal: (change) => edit(path.join(folder, "runs", run, "REFUSED.json"), change),
  refusalFile: () => path.join(folder, "runs", run, "REFUSED.json"),
  data: (name = "segment-0000-0000.bin") => path.join(folder, "runs", run, "data", name),
  /** Change the values of one array, and give its resource its new digest in the index. */
  array(id, change) {
    const indexFile = path.join(folder, "runs", run, "replay.json"), index = readJson(indexFile), d = index.arrays[id];
    for (const chunk of d.chunks) {
      const file = path.join(folder, "runs", run, chunk.resource), raw = readFileSync(file);
      change(new TYPED[d.dtype](raw.buffer, raw.byteOffset + chunk.byte_offset, chunk.byte_length / NAMES.dtypes[d.dtype]));
      writeFileSync(file, raw);
      index.resources[chunk.resource].sha256 = digest(raw);
    }
    writeJson(indexFile, index);
  },
});

// The body with a part once more, with the quaternion of sample 1 stored as -q: the same orientation, so a sound
// package that must give the same answers (specification, section 7.2).
const flipped = path.join(play, "body-with-part-flipped");
cpSync(path.join(play, "body-with-part"), flipped, { recursive: true });
breaker(flipped, "body-a").array("body-orientation", (q) => q.subarray(4, 8).forEach((value, k) => (q[4 + k] = -value)));
restamp(flipped);
// The curve once more, its points counted by their index: no material coordinates, a sound package all the same.
const indexed = path.join(play, "curve-indexed");
cpSync(path.join(play, "curve"), indexed, { recursive: true });
edit(path.join(indexed, "runs", "curve-a", "view.json"), (v) => {
  const centerline = v.tracks.find((track) => track.track_id === "curve-0-centerline");
  centerline.material = { coordinate: "index" };
  for (const entry of centerline.segments) delete entry.arrays.material;
});
restamp(indexed);
// The body with a part once more, its pose held (both of its arrays) and broken by an exact event at its sample 1: a
// sample at an event's time breaks a track whose every array is held there, a sound package.
const held = path.join(play, "body-with-part-held");
cpSync(path.join(play, "body-with-part"), held, { recursive: true });
const HELD_EVENT = { event_id: "body-set", kind: "example.body_set", label: "The body is set anew", timing: { kind: "exact", time_s: 1 / 64, sequence: 0 }, entity_ids: ["body-0"], origin: { kind: "prescribed", says: "Invented." }, continuity: [{ track_id: "body-pose", continuous: false }] };
edit(path.join(held, NAMES.manifest_file), (m) => m.required_capabilities.push("events@1"));
edit(path.join(held, "runs", "body-a", "view.json"), (v) => {
  v.required_capabilities.push("events@1");
  v.tracks.find((track) => track.track_id === "body-pose").segments[0].interpolation = { position: "hold", orientation: "hold" };
  v.events = [HELD_EVENT];
});
restamp(held);
// The driven shaft once more as a package that is no example: no `example` in its manifest, its shaft of the engine's
// registered type cells.rotor and its changes of torque of the engine's registered kind cells.control_set. Its source
// is changed and packed here; the test below holds both levels, and breaches of the engine's names are made of it.
const engineSource = path.join(scratch, "engine-source", "driven-shaft");
cpSync(path.join(fixtures, "driven-shaft"), engineSource, { recursive: true });
// It is also a judged one: a judgement gives its answer, its summary and its source (the accepting path of that rule).
edit(path.join(engineSource, NAMES.manifest_file), (m) => {
  delete m.example;
  m.experiment.judgement = { judged: true, answer: "Invented: twice the drag halves the speed", summary: { count: 2, day: "2026-11-30", tag: "fixture" }, source: "Invented: no judgement was made of a run" };
});
for (const run of ["drag-1", "drag-2"]) {
  edit(path.join(engineSource, "runs", run, "view.json"), (v) => (v.entities.find((entity) => entity.id === "shaft-0").type = "cells.rotor"));
  edit(path.join(engineSource, "runs", run, "events.json"), (e) => e.events.forEach((event) => (event.kind = "cells.control_set")));
}
const enginePacked = tool("pack_replay.py", engineSource, path.join(play, "driven-shaft-engine"));

// Each breach breaks one thing of a copy of a sound play package (`of`, and the run `run` of it), and must give its
// own code from both validators. `stamp: false` leaves the manifest's digests as they were: the breach is that a
// document changed under them.
const TURNS = { of: "many-turns", run: "turns-a" }, SHAFT = { of: "driven-shaft", run: "drag-1" }, MASKED = { of: "gaps", run: "masked" };
const BODY = { of: "body-with-part", run: "body-a" }, HEADING = { of: "heading", run: "heading-a" }, LIVES = { of: "lives", run: "lives-a" };
const CURVE = { of: "curve", run: "curve-a" }, CLOCKS = { of: "two-clocks", run: "clocks-a" }, ENGINE = { of: "driven-shaft-engine", run: "drag-1" };
const REFUSED = { of: "gaps", run: "refused" }; // the refused pick of gaps: its file is runs/refused/REFUSED.json
const trackOf = (view, id) => view.tracks.find((track) => track.track_id === id);
const BREACHES = [
  { ...TURNS, name: "a manifest of the first replay path", code: "manifest.format", make: (b) => b.manifest((m) => (m.format = "cells.experiment_package@1")) },
  { ...TURNS, name: "a schema version of another major", code: "manifest.version", make: (b) => b.manifest((m) => (m.schema_version = "3.0.0")) },
  { ...TURNS, name: "a required capability the contract does not define", code: "capability.unknown", make: (b) => (b.manifest((m) => m.required_capabilities.push("made_up@1")), b.view((v) => v.required_capabilities.push("made_up@1"))) },
  { ...TURNS, name: "a required capability that is reserved", code: "capability.unknown", make: (b) => (b.manifest((m) => m.required_capabilities.push("sheet_geometry@1")), b.view((v) => v.required_capabilities.push("sheet_geometry@1"))) },
  // A capability is written <name>@<major>: its form is held before whether it is known, and is the one thing said.
  { ...TURNS, name: "a required capability with no major version", code: "capability.form", make: (b) => (b.manifest((m) => m.required_capabilities.push("raw_binary")), b.view((v) => v.required_capabilities.push("raw_binary"))) },
  { ...TURNS, name: "a required capability whose major version is 0", code: "capability.form", make: (b) => (b.manifest((m) => m.required_capabilities.push("raw_binary@0")), b.view((v) => v.required_capabilities.push("raw_binary@0"))) },
  { ...TURNS, name: "an optional capability of a view in capital letters", code: "capability.form", make: (b) => b.view((v) => v.optional_capabilities.push("Entity_Quantity@1")) },
  { ...TURNS, name: "a judgement with an answer and no judging", code: "manifest.judgement", make: (b) => b.manifest((m) => (m.experiment.judgement.answer = "yes")) },
  { ...TURNS, name: "no licence", code: "manifest.licence", make: (b) => b.manifest((m) => delete m.licence) },
  { ...TURNS, name: "a path of a machine in a play package", code: "machine.path", make: (b) => b.manifest((m) => (m.provenance.says = "written at /home/someone/run")) },
  // Every JSON document of a package is read for a path of a machine, and a document the view names is read as JSON.
  // A row that changes a run's document gives it its new length and digest in the manifest (restamp).
  { ...SHAFT, name: "a path of a machine in a run's events file", code: "machine.path", make: (b) => b.events((e) => (e.events[0].label = "The torque is reversed, as /srv/runs/abc says")) },
  { ...TURNS, name: "a path of a machine in the document the provenance names", code: "machine.path", make: (b) => b.evidence((d) => d.references.push("/mnt/somewhere/run")) },
  { ...TURNS, name: "a path of a machine in the packaging report", code: "machine.path", make: (b) => b.report((r) => (r.source.from = "/srv/runs/abc")) },
  { ...TURNS, name: "a document the provenance names that is not JSON", code: "json.invalid", make: (b) => writeFileSync(b.evidenceFile(), "{ not JSON\n") },
  { ...TURNS, name: "a view changed under the manifest's digest", code: "document.digest", stamp: false, make: (b) => b.view((v) => (v.tracks[0].label = "Another label")) },
  { ...TURNS, name: "a document the view names that the manifest does not list", code: "document.missing", stamp: false, make: (b) => b.manifest((m) => delete m.runs[0].documents["runs/turns-a/evidence.json"]) },
  { ...TURNS, name: "one byte of a data file changed", code: "resource.digest", make: (b) => writeFileSync(b.data(), Buffer.from(readFileSync(b.data()).map((byte, k) => (k === 12345 ? byte ^ 1 : byte)))) },
  { ...TURNS, name: "a data file cut short", code: "resource.length", make: (b) => writeFileSync(b.data(), readFileSync(b.data()).subarray(0, 1000)) },
  { ...TURNS, name: "a chunk whose bytes are not its rows", code: "chunk.length", make: (b) => b.index((i) => (i.arrays["shaft-phase-values"].chunks[0].byte_length -= 8)) },
  { ...TURNS, name: "a chunk that reaches past its resource", code: "chunk.bounds", make: (b) => b.index((i) => (i.arrays["sparse-angle-values"].chunks[0].byte_offset += 8)) },
  { ...TURNS, name: "chunks that leave a row out", code: "chunk.rows", make: (b) => b.index((i) => Object.assign(i.arrays["shaft-time"].chunks[0], { row_count: 1200, byte_length: 9600 })) },
  { ...TURNS, name: "a resource that leaves the package", code: "path.form", make: (b) => b.index((i) => (i.arrays["shaft-time"].chunks[0].resource = "../segment.bin")) },
  { ...TURNS, name: "a chunk with a source locator in a play package", code: "chunk.source", make: (b) => b.index((i) => (i.arrays["shaft-time"].chunks[0].source = { kind: "raw" })) },
  // One boundary is one 64-bit number: the next number after 0 is another time.
  { ...TURNS, name: "a support that starts one step of a 64-bit number late", code: "segment.support", make: (b) => b.view((v) => (v.streams[0].segments[0].support.start_s = Number.MIN_VALUE)) },
  { ...TURNS, name: "a chunk whose time bound is not its last row's time", code: "chunk.time", make: (b) => b.index((i) => (i.arrays["shaft-phase-values"].chunks[0].time_max_s = 1.171875 + 2 ** -40)) },
  { ...TURNS, name: "times that do not increase", code: "time.increasing", make: (b) => b.array("shaft-time", (t) => (t[600] = t[599])) },
  { ...TURNS, name: "a value that is not a number", code: "value.finite", make: (b) => b.array("shaft-phase-values", (p) => (p[7] = Number.NaN)) },
  { ...TURNS, name: "a phase in turns", code: "track.field", make: (b) => b.view((v) => (v.tracks[0].unit = "turn")) },
  { ...TURNS, name: "a track with a support of its own", code: "track.field", make: (b) => b.view((v) => (v.tracks[0].segments[0].support = { start_s: 0, end_s: 1, end_inclusive: true })) },
  { ...TURNS, name: "a phase that asks for a spline", code: "track.interpolation", make: (b) => b.view((v) => (v.tracks[0].segments[0].interpolation.value = "cubic")) },
  { ...TURNS, name: "an interpolated track with no largest gap", code: "track.interpolation", make: (b) => b.view((v) => delete v.tracks[0].segments[0].interpolation.max_gap_s) },
  { ...TURNS, name: "a track on a stream that is not there", code: "track.stream", make: (b) => b.view((v) => (v.tracks[0].stream_id = "another")) },
  { ...TURNS, name: "a track whose capability the run does not require", code: "capability.undeclared", make: (b) => (b.manifest((m) => (m.required_capabilities = ["raw_binary@1"])), b.view((v) => (v.required_capabilities = ["raw_binary@1"]))) },
  { ...TURNS, name: "one array named by two tracks", code: "array.shared", make: (b) => b.view((v) => (v.tracks[1].segments[0].arrays.value = "shaft-phase-values")) },
  { ...TURNS, name: "an axis that is not a unit vector", code: "unit.norm", make: (b) => b.view((v) => (v.frames[1].phase_attachment.axis_in_mount = [0, 0, 1.001])) },
  { ...TURNS, name: "a frame driven twice", code: "frame.transform", make: (b) => b.view((v) => (v.frames[1].static = { position: [0, 0, 0], orientation: [0, 0, 0, 1] })) },
  { ...TURNS, name: "a frame whose parents form a ring", code: "frame.parent", make: (b) => b.view((v) => (v.frames[0].parent_frame_id = "shaft-frame")) },
  { ...TURNS, name: "an entity type with no namespace", code: "entity.field", make: (b) => b.view((v) => (v.entities[1].type = "shaft")) },
  // A sphere may say where it stands in its frame; what it says is three numbers, as a marker's place is.
  { ...SHAFT, name: "a shape whose position is not three numbers", code: "representation.field", make: (b) => b.view((v) => (v.representations[0].position = "here")) },
  // An id that is not text is said as its own breach by both, and neither validator falls over it.
  { ...TURNS, name: "an entity whose id is a list", code: "entity.id", make: (b) => b.view((v) => v.entities.push({ ...v.entities[1], id: ["another"] })) },
  { ...TURNS, name: "a track whose id is an object", code: "track.id", make: (b) => b.view((v) => v.tracks.push({ ...v.tracks[0], track_id: { is: "another" } })) },
  { ...TURNS, name: "an origin that is not one of the six", code: "origin.kind", make: (b) => b.view((v) => (v.tracks[0].origin.kind = "measured")) },
  { ...TURNS, name: "a view of another run", code: "view.run", make: (b) => b.view((v) => (v.run_id = "another")) },
  // `domains` is required even where it is empty, as `relationships` is: here a run with no curve.
  { ...TURNS, name: "a view with no domains", code: "view.field", make: (b) => b.view((v) => delete v.domains) },
  { ...TURNS, name: "domains that are not a list", code: "view.field", make: (b) => b.view((v) => (v.domains = {})) },
  // A view's three declarations of detail (section 10.3). Many turns declares one physical entry, `invented`, of the run.
  { ...TURNS, name: "a view with no detail", code: "view.field", make: (b) => b.view((v) => delete v.detail) },
  { ...TURNS, name: "detail that is a list", code: "view.field", make: (b) => b.view((v) => (v.detail = [])) },
  { ...TURNS, name: "detail with no rendering representation", code: "detail.field", make: (b) => b.view((v) => delete v.detail.rendering_representation) },
  { ...TURNS, name: "a recording reduction that is not a list", code: "detail.field", make: (b) => b.view((v) => (v.detail.recording_reduction = {})) },
  { ...TURNS, name: "detail with a fourth list", code: "detail.field", make: (b) => b.view((v) => (v.detail.other = [])) },
  { ...TURNS, name: "an entry that applies to no track", code: "detail.field", make: (b) => b.view((v) => (v.detail.physical_approximation[0].applies_to = { tracks: [] })) },
  { ...TURNS, name: "an entry that applies to frames", code: "detail.field", make: (b) => b.view((v) => (v.detail.physical_approximation[0].applies_to = { frames: ["body-frame"] })) },
  { ...TURNS, name: "an entry that says nothing", code: "detail.field", make: (b) => b.view((v) => (v.detail.physical_approximation[0].says = " ")) },
  { ...TURNS, name: "an entry with no id", code: "detail.field", make: (b) => b.view((v) => delete v.detail.physical_approximation[0].id) },
  // An id that is not a string declares nothing that detail could apply to, and is said by its own check only.
  { ...TURNS, name: "a shape whose id is an object", code: "representation.field", make: (b) => b.view((v) => (v.representations[0].representation_id = {})) },
  // Its tracks are simulated (INVENTED): with no physical approximation, the view says nothing of what they approximate.
  { ...TURNS, name: "simulated tracks and no physical approximation", code: "detail.physical", make: (b) => b.view((v) => (v.detail.physical_approximation = [])) },
  { ...SHAFT, name: "a quantity with no unit", code: "quantity.field", make: (b) => b.view((v) => delete v.tracks[1].quantity.unit) },
  // The driven shaft fills all three lists of detail: physical `invented` and `speed-rule`, recording `every-step`,
  // `speed-at-changes` and `one-shaft`, rendering `body-drawn` and `shaft-drawn`.
  { ...SHAFT, name: "one id for two entries of detail, in two lists", code: "detail.field", make: (b) => b.view((v) => (v.detail.rendering_representation[1].id = "speed-rule")) },
  { ...SHAFT, name: "a context-only flag that is not true or false", code: "detail.field", make: (b) => b.view((v) => (v.detail.rendering_representation[0].context_only = "yes")) },
  { ...SHAFT, name: "assumptions that are not a list of words", code: "detail.field", make: (b) => b.view((v) => (v.detail.physical_approximation[1].assumptions = "The drag is the same")) },
  { ...SHAFT, name: "a model that is not words", code: "detail.field", make: (b) => b.view((v) => (v.detail.physical_approximation[1].model = 7)) },
  { ...SHAFT, name: "a stage given to a physical approximation", code: "detail.field", make: (b) => b.view((v) => (v.detail.physical_approximation[1].stage = "source")) },
  { ...SHAFT, name: "a recording reduction of a stage that is not known", code: "detail.field", make: (b) => b.view((v) => (v.detail.recording_reduction[0].stage = "export")) },
  { ...SHAFT, name: "an entry of detail that applies to a track that is not there", code: "detail.applies", make: (b) => b.view((v) => v.detail.recording_reduction[0].applies_to.tracks.push("another")) },
  { ...SHAFT, name: "an entry of detail that applies to an entity that is not there", code: "detail.applies", make: (b) => b.view((v) => (v.detail.recording_reduction[2].applies_to.entities = ["another"])) },
  { ...SHAFT, name: "an entry of detail that applies to a shape that is not there", code: "detail.applies", make: (b) => b.view((v) => (v.detail.rendering_representation[0].applies_to.representations = ["another"])) },
  { ...SHAFT, name: "a rate interpolated as a phase", code: "track.interpolation", make: (b) => b.view((v) => (v.tracks[1].segments[0].interpolation.value = "phase_linear")) },
  { ...SHAFT, name: "a stream's segments out of order", code: "segment.order", make: (b) => b.view((v) => v.streams[0].segments.unshift(v.streams[0].segments.splice(1, 1)[0])) },
  { ...SHAFT, name: "a terminal sample of a role that is not known", code: "segment.role", make: (b) => b.view((v) => (v.streams[0].segments[0].terminal_sample_role = "right_limit")) },
  // The next 64-bit number after 2 is another time: the event is then at no boundary and on no held sample.
  { ...SHAFT, name: "an event one step of a 64-bit number after the boundary it breaks", code: "event.boundary", make: (b) => b.events((e) => (e.events[0].timing.time_s = 2 + 2 ** -51)) },
  { ...SHAFT, name: "an event known within an interval that breaks a track", code: "event.interval", make: (b) => b.events((e) => (e.events[0].timing = { kind: "interval", earliest_s: 1.9, latest_s: 2.1 })) },
  { ...SHAFT, name: "two events with one time and one sequence", code: "event.timing", make: (b) => b.events((e) => (e.events[1].timing = { ...e.events[0].timing })) },
  { ...SHAFT, name: "an event after the run's end", code: "event.timing", make: (b) => b.events((e) => (e.events[1].timing.time_s = 4)) },
  { ...SHAFT, name: "an event kind with no namespace", code: "event.field", make: (b) => b.events((e) => (e.events[0].kind = "torque_set")) },
  { ...SHAFT, name: "an event that breaks a track that is not there", code: "event.field", make: (b) => b.events((e) => (e.events[0].continuity[0].track_id = "another")) },
  { ...SHAFT, name: "an events file of another run", code: "events.file", make: (b) => b.events((e) => (e.run_id = "another")) },
  // The engine's own names. An example never uses one, even one the engine has registered; a package that is no
  // example (the driven shaft with the engine's names) uses only the registered ones; and a name that is not
  // <namespace>.<word> keeps its own code, and is not said to be reserved as well.
  { ...SHAFT, name: "a registered name of the engine in a package whose numbers are invented", code: "name.reserved", make: (b) => b.view((v) => (v.entities[1].type = "cells.rotor")) },
  { ...ENGINE, name: "an entity type in the engine's namespace that the engine has not registered", code: "name.reserved", make: (b) => b.view((v) => (v.entities[1].type = "cells.shaft")) },
  { ...ENGINE, name: "an event kind in the engine's namespace that the engine has not registered", code: "name.reserved", make: (b) => b.events((e) => (e.events[0].kind = "cells.torque_set")) },
  { ...ENGINE, name: "an entity type with two dots", code: "entity.field", make: (b) => b.view((v) => (v.entities[1].type = "cells.rotor.part")) },
  { ...ENGINE, name: "an event kind whose word does not start with a letter", code: "event.field", make: (b) => b.events((e) => (e.events[0].kind = "cells.2nd_control_set")) },
  { ...MASKED, name: "a mask that holds a 2", code: "mask.values", make: (b) => b.array("ramp-valid", (m) => (m[5] = 2)) },
  { ...MASKED, name: "a mask that is not declared", code: "track.array", make: (b) => b.view((v) => (v.tracks[0].segments[0].arrays.validity = "another")) },
  { ...MASKED, name: "a complete run whose valid time is not the whole run", code: "view.completion", make: (b) => b.view((v) => (v.completion.valid_intervals[0].end_s = 0.5)) },
  // A pick an engine check refused: the manifest's `refused`, here one entry, `refused` of the case refused-by-check, its
  // file runs/refused/REFUSED.json. A run id stands once across runs and refused; an entry that is not sound is not read on.
  { ...REFUSED, name: "a run id shared by a run and a refused pick", code: "run.twice", make: (b) => b.manifest((m) => (m.refused[0].run_id = "masked")) },
  { ...REFUSED, name: "a refused pick with no file", code: "refused.field", make: (b) => b.manifest((m) => delete m.refused[0].file) },
  { ...REFUSED, name: "a refused pick with no case", code: "refused.field", make: (b) => b.manifest((m) => delete m.refused[0].case_id) },
  { ...REFUSED, name: "a refused pick whose file is in a run's folder", code: "refused.field", make: (b) => b.manifest((m) => (m.refused[0].file = "runs/masked/REFUSED.json")) },
  { ...REFUSED, name: "two refused picks that name one file", code: "refused.field", make: (b) => b.manifest((m) => m.refused.push({ ...m.refused[0], run_id: "refused-again" })) },
  { ...REFUSED, name: "refused that is not a list", code: "manifest.field", make: (b) => b.manifest((m) => (m.refused = {})) },
  { ...REFUSED, name: "a refused pick's document that names another run", code: "refused.file", make: (b) => b.refusal((d) => (d.run_id = "masked")) },
  { ...REFUSED, name: "a refused pick's document of another status", code: "refused.file", make: (b) => b.refusal((d) => (d.status = "failed")) },
  { ...REFUSED, name: "a refused pick's document that is not JSON", code: "refused.file", make: (b) => writeFileSync(b.refusalFile(), "{ not JSON\n") },
  { ...REFUSED, name: "a refused pick's document over the cap of a JSON document", code: "refused.file", make: (b) => writeFileSync(b.refusalFile(), Buffer.alloc(NAMES.limits.json + 1, 32)) },
  { ...REFUSED, name: "a refused pick's document changed under its digest", code: "document.digest", stamp: false, make: (b) => b.refusal((d) => (d.reason = "Another reason.")) },
  { ...REFUSED, name: "a refused pick with no documents", code: "document.missing", stamp: false, make: (b) => b.manifest((m) => delete m.refused[0].documents) },
  { ...REFUSED, name: "a refused pick whose file is not there", code: "path.missing", stamp: false, make: (b) => rmSync(b.refusalFile()) },
  { ...REFUSED, name: "a path of a machine in a refused pick's document", code: "machine.path", make: (b) => b.refusal((d) => (d.reason = "Refused at /srv/runs/abc.")) },
  // A partial run has state somewhere; only a failed run may have none (the run `no-state` of the same package).
  { of: "gaps", run: "stopped", name: "a partial run with no valid interval", code: "view.completion", make: (b) => b.view((v) => (v.completion.valid_intervals = [])) },
  // Poses, headings and lives.
  { ...BODY, name: "a stored quaternion that is not of norm 1", code: "unit.norm", make: (b) => b.array("body-orientation", (q) => (q[7] *= 1.001)) },
  { ...BODY, name: "a pose track whose frame has another parent", code: "frame.track", make: (b) => b.view((v) => (trackOf(v, "body-pose").parent_frame_id = "part-0-frame")) },
  { ...BODY, name: "a pose track that lists a frame it does not drive", code: "frame.track", make: (b) => b.view((v) => (trackOf(v, "body-pose").frame_ids = ["part-0-frame"])) },
  { ...BODY, name: "a pose track that does not list a frame for each of its entities", code: "track.field", make: (b) => b.view((v) => (trackOf(v, "body-pose").frame_ids = [])) },
  { ...BODY, name: "an orientation array whose component axis is not xyzw", code: "track.array", make: (b) => b.index((i) => Object.assign(i.arrays["body-orientation"], { axes: ["sample", "entity", "wxyz"], index_maps: { entity: ["body-0"], wxyz: ["w", "x", "y", "z"] } })) },
  { ...BODY, name: "a pose whose orientation is interpolated linearly", code: "track.interpolation", make: (b) => b.view((v) => (trackOf(v, "body-pose").segments[0].interpolation.orientation = "linear")) },
  { ...HEADING, name: "a stored direction that is not of norm 1", code: "unit.norm", make: (b) => b.array("direction-values", (d) => (d[4] = 1.001)) },
  { ...HEADING, name: "a heading given as a full pose", code: "frame.track", make: (b) => b.view((v) => v.frames.push({ frame_id: "entity-frame", parent_frame_id: "world", pose_track_id: "entity-direction", origin: { kind: "simulated" } })) },
  { ...HEADING, name: "a direction interpolated linearly", code: "track.interpolation", make: (b) => b.view((v) => (trackOf(v, "entity-direction").segments[0].interpolation.value = "linear")) },
  { ...HEADING, name: "a position expressed in a frame that is not declared", code: "track.field", make: (b) => b.view((v) => (trackOf(v, "entity-position").frame_id = "another")) },
  { ...HEADING, name: "a heading glyph whose direction track is not there", code: "representation.field", make: (b) => b.view((v) => (v.representations[0].direction_track_id = "another")) },
  { ...HEADING, name: "a heading glyph that follows a direction as its position", code: "representation.field", make: (b) => b.view((v) => (v.representations[0].position_track_id = "entity-direction")) },
  { ...LIVES, name: "a marker with both a static position and a position track", code: "representation.field", make: (b) => b.view((v) => (v.representations[0].position = [0, 0, 0])) },
  // entity-1 is born at 0.25 s: unmasked at 0 s it has a state before its life. Row 0, entity 1 of six.
  { ...LIVES, name: "an unmasked sample before an entity's birth", code: "lifetime.sample", make: (b) => b.array("positions-valid-s0", (m) => (m[1] = 1)) },
  // entity-2 is retired at 0.75 s, which its life excludes. Row 2 of the second segment, entity 2: 2 * 6 + 2.
  { ...LIVES, name: "an unmasked sample at an entity's retirement", code: "lifetime.sample", make: (b) => b.array("positions-valid-s1", (m) => (m[14] = 1)) },
  // The left-limit sample at 0.5 s is the state just before the division, when entity-4 is not yet born. Row 4, entity 4.
  { ...LIVES, name: "a left-limit sample of an entity at its own birth", code: "lifetime.sample", make: (b) => b.array("positions-valid-s0", (m) => (m[28] = 1)) },
  { ...LIVES, name: "an id used again for an entity born after the one that had it was retired", code: "entity.id", make: (b) => b.view((v) => v.entities.push({ id: "entity-3", label: "Another entity", type: "example.entity", instance_kind: "individual", lifetime: { birth_s: 0.75, death_s: null } })) },
  { ...LIVES, name: "a lifetime within the run, and no lifetimes@1", code: "capability.undeclared", make: (b) => [b.manifest, b.view].forEach((change) => change((d) => (d.required_capabilities = d.required_capabilities.filter((name) => name !== "lifetimes@1")))) },
  // Curves: the domain and its epochs, the material coordinates, the frames and the quantity on the points.
  { ...CURVE, name: "topology epochs that overlap", code: "domain.field", make: (b) => b.view((v) => (v.domains[0].epochs[1].start_s = 0.25)) },
  { ...CURVE, name: "a domain in a frame that is not declared", code: "domain.field", make: (b) => b.view((v) => (v.domains[0].frame_id = "another")) },
  { ...CURVE, name: "a curve's segment in no epoch of its domain", code: "track.epoch", make: (b) => b.view((v) => (trackOf(v, "curve-0-centerline").segments[0].topology_epoch = "e9")) },
  // The first segment runs to its left-limit sample at 0.5 s, past an epoch that ends at 0.375 s.
  { ...CURVE, name: "a curve's segment that runs past the end of its epoch", code: "track.epoch", make: (b) => b.view((v) => Object.assign(v.domains[0], { epochs: [{ ...v.domains[0].epochs[0], end_s: 0.375 }, { ...v.domains[0].epochs[1], start_s: 0.375 }] })) },
  { ...CURVE, name: "a point count that is not its epoch's", code: "track.epoch", make: (b) => b.view((v) => (v.domains[0].epochs[0].point_count = 6)) },
  { ...CURVE, name: "material frames that name another epoch than their curve there", code: "track.epoch", make: (b) => b.view((v) => (trackOf(v, "curve-0-frames").segments[1].topology_epoch = "e0")) },
  { ...CURVE, name: "material coordinates that do not increase", code: "curve.material", make: (b) => b.array("material-s0", (s) => (s[2] = s[1])) },
  { ...CURVE, name: "a curve array whose point ids are not the material array's", code: "curve.material", make: (b) => b.index((i) => (i.arrays["centerline-s0"].index_maps.point = ["p0", "p1", "p2", "p4", "p3"])) },
  { ...CURVE, name: "a quantity on points whose point ids are not its curve's", code: "curve.material", make: (b) => b.index((i) => (i.arrays["values-s1"].index_maps.point = ["q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q9"])) },
  { ...CURVE, name: "a curve with no material coordinates where its coordinate needs them", code: "curve.material", make: (b) => b.view((v) => delete trackOf(v, "curve-0-centerline").segments[0].arrays.material) },
  // The fixture's coordinates are reference arc lengths up to 12.57 nm: read as normalized they leave the range.
  { ...CURVE, name: "normalized material coordinates outside 0 to 1", code: "curve.material", make: (b) => b.view((v) => (trackOf(v, "curve-0-centerline").material = { coordinate: "normalized" })) },
  { ...CURVE, name: "an index coordinate that names material coordinates", code: "curve.material", make: (b) => b.view((v) => (trackOf(v, "curve-0-centerline").material = { coordinate: "index" })) },
  { ...CURVE, name: "a static array with time bounds", code: "chunk.time", make: (b) => b.index((i) => Object.assign(i.arrays["material-s0"].chunks[0], { time_min_s: 0, time_max_s: 0.5 })) },
  // Row 0, point p0: the identity, its w made 1.001.
  { ...CURVE, name: "a material frame that is not a unit quaternion", code: "unit.norm", make: (b) => b.array("frames-s0", (q) => (q[3] *= 1.001)) },
  { ...CURVE, name: "material frames of a curve that is not there", code: "track.field", make: (b) => b.view((v) => (trackOf(v, "curve-0-frames").curve_track_id = "another")) },
  { ...CURVE, name: "a reference arc length with no unit", code: "track.field", make: (b) => b.view((v) => delete trackOf(v, "curve-0-centerline").material.unit) },
  { ...CURVE, name: "a quantity on points and no curve_quantity@1", code: "capability.undeclared", make: (b) => [b.manifest, b.view].forEach((change) => change((d) => (d.required_capabilities = d.required_capabilities.filter((name) => name !== "curve_quantity@1")))) },
  { ...CURVE, name: "a tube whose curve track is another entity's", code: "representation.field", make: (b) => b.view((v) => (v.entities.push({ id: "curve-1", label: "Another curve", type: "example.curve", instance_kind: "individual", lifetime: { birth_s: null, death_s: null } }), (v.representations.find((shape) => shape.kind === "tube").entity_id = "curve-1"))) },
  // Vectors and categories.
  { ...CLOCKS, name: "a vector quantity with two components", code: "quantity.field", make: (b) => b.view((v) => (trackOf(v, "slow-vector").quantity.components = ["x", "y"])) },
  { ...CLOCKS, name: "a vector quantity in a frame that is not declared", code: "quantity.field", make: (b) => b.view((v) => (trackOf(v, "slow-vector").quantity.basis_frame_id = "another")) },
  { ...CLOCKS, name: "a stored category with no name", code: "quantity.category", make: (b) => b.array("slow-state-values", (c) => (c[2] = 7)) },
  // Rules the agreed text states, held since 2 December 2026, and the decisions on where the two validators differed.
  { ...TURNS, name: "a track whose segments are not a list", code: "track.field", make: (b) => b.view((v) => (trackOf(v, "sparse-angle").segments = "s0")) },
  { ...TURNS, name: "a frame that states no origin", code: "origin.kind", make: (b) => b.view((v) => delete v.frames[0].origin) },
  { of: "gaps", run: "stopped", name: "a segment outside the run's valid intervals", code: "segment.outside", make: (b) => b.view((v) => (v.completion.valid_intervals[0].end_s = 0.25)) },
  { ...TURNS, name: "a segment outside the run's time", code: "segment.outside", make: (b) => b.view((v) => Object.assign(v.time, { end_s: 1 }) && (v.completion.valid_intervals[0].end_s = 1)) },
  { ...TURNS, name: "a play index whose view is not its run's view", code: "index.field", make: (b) => b.index((i) => (i.view = "evidence.json")) },
  { ...CLOCKS, name: "a run with events that does not require events@1", code: "capability.undeclared", make: (b) => [b.manifest, b.view].forEach((change) => change((d) => (d.required_capabilities = d.required_capabilities.filter((name) => name !== "events@1")))) },
  { ...TURNS, name: "a run with arrays that does not require raw_binary@1", code: "capability.undeclared", make: (b) => [b.manifest, b.view].forEach((change) => change((d) => (d.required_capabilities = d.required_capabilities.filter((name) => name !== "raw_binary@1")))) },
  { ...TURNS, name: "a capability the manifest requires and a run does not", code: "capability.scope", make: (b) => b.manifest((m) => m.required_capabilities.push("events@1")) },
  { ...TURNS, name: "a judged experiment with no summary", code: "manifest.judgement", make: (b) => b.manifest((m) => (m.experiment.judgement = { judged: true, answer: "yes", source: "Invented." })) },
  { of: "gaps", run: "failed", name: "a failed run that gives no reason", code: "view.completion", make: (b) => b.view((v) => delete v.completion.reason) },
  // The pose of the body held in its position and not in its orientation: a sample at the event's time does not break it.
  { ...BODY, name: "an event at a sample of a pose not every array of which is held", code: "event.boundary", make: (b) => (b.manifest((m) => m.required_capabilities.push("events@1")), b.view((v) => (v.required_capabilities.push("events@1"), (trackOf(v, "body-pose").segments[0].interpolation.position = "hold"), (v.events = [HELD_EVENT])))) },
  { ...TURNS, name: "a data file that no chunk names and is not there", code: "path.missing", make: (b) => b.index((i) => (i.resources["data/extra.bin"] = { byte_length: 5, sha256: "0".repeat(64) })) },
  { ...TURNS, name: "a data file whose stated length is over the cap", code: "size.cap", make: (b) => b.index((i) => (i.resources["data/segment-0000-0000.bin"].byte_length = 2 ** 31)) },
  { ...SHAFT, name: "an event whose continuity is null", code: "event.field", make: (b) => b.events((e) => (e.events[0].continuity = null)) },
  { ...TURNS, name: "a path of a machine in a key", code: "machine.path", make: (b) => b.manifest((m) => (m.provenance["/srv/runs/abc"] = "written there")) },
  { ...TURNS, name: "a document that begins with a byte order mark", code: "json.invalid", make: (b) => writeFileSync(b.evidenceFile(), Buffer.concat([Buffer.from([0xef, 0xbb, 0xbf]), readFileSync(b.evidenceFile())])) },
  { ...TURNS, name: "a shape whose kind is a key of every JavaScript object", code: "representation.field", make: (b) => b.view((v) => (v.representations[0].kind = "constructor")) },
];
// Breaches of a source package, which only the tools' validator reads.
const SOURCE_BREACHES = [
  { of: "driven-shaft", name: "an .npz member that is not there", code: "npz.member", make: (folder) => edit(path.join(folder, "runs", "drag-2", "source_arrays.json"), (i) => (i.arrays["phase-s0"].chunks[0].source.member = "another")) },
  { of: "driven-shaft", name: "a source chunk located as a play chunk is", code: "chunk.source", make: (folder) => edit(path.join(folder, "runs", "drag-1", "source_arrays.json"), (i) => (i.arrays["phase-s0"].chunks[0] = { resource: "data/native-0000.bin", byte_offset: 0, byte_length: 1032, row_start: 0, row_count: 129, time_min_s: 0, time_max_s: 2 })) },
  { of: "gaps", name: "a run with both a source index and a play index", code: "run.entry", make: (folder) => edit(path.join(folder, NAMES.manifest_file), (m) => (m.runs[0].replay = "runs/masked/replay.json")) },
  { of: "gaps", name: "a refused pick whose source document gives no reason", code: "refused.file", make: (folder) => edit(path.join(folder, "runs", "refused", "REFUSED.json"), (d) => (d.reason = "")) },
  // A source package states no reduction of the packaging: no packager has made one yet.
  { of: "driven-shaft", name: "a recording reduction of the packaging in a source package", code: "detail.field", make: (folder) => edit(path.join(folder, "runs", "drag-1", "view.json"), (v) => (v.detail.recording_reduction[0].stage = "packaging")) },
  // A source package is read for a path of a machine as a play package is: every JSON document of it.
  { of: "many-turns", name: "a path of a machine in a source manifest", code: "machine.path", make: (folder) => edit(path.join(folder, NAMES.manifest_file), (m) => (m.provenance.says = "written at /srv/runs/abc")) },
  { of: "many-turns", name: "a path of a machine in a source view", code: "machine.path", make: (folder) => edit(path.join(folder, "runs", "turns-a", "view.json"), (v) => v.unavailable.push({ quantity: "heat", reason: "kept at /mnt/somewhere/run" })) },
  { of: "many-turns", name: "a path of a machine in the document a source view's provenance names", code: "machine.path", make: (folder) => edit(path.join(folder, "runs", "turns-a", "evidence.json"), (d) => d.references.push("/srv/runs/abc")) },
  { of: "many-turns", name: "a document a source view's provenance names that is not JSON", code: "json.invalid", make: (folder) => writeFileSync(path.join(folder, "runs", "turns-a", "evidence.json"), "{ not JSON\n") },
];

test("the two validators pass the sound packages and give the same code for each breach", async () => {
  const sound = [...FIXTURES, "many-turns-small", "body-with-part-flipped", "curve-indexed", "body-with-part-held"].map((name) => path.join(play, name));
  const sources = FIXTURES.map((name) => path.join(fixtures, name));
  const copy = (from, k, kind) => {
    const folder = path.join(scratch, kind, String(k).padStart(2, "0"));
    cpSync(from, folder, { recursive: true });
    return folder;
  };
  const folders = BREACHES.map((breach, k) => {
    const folder = copy(path.join(play, breach.of), k, "breach");
    breach.make(breaker(folder, breach.run));
    if (breach.stamp !== false) restamp(folder);
    return folder;
  });
  const broken = SOURCE_BREACHES.map((breach, k) => {
    const folder = copy(path.join(fixtures, breach.of), k, "source-breach");
    breach.make(folder);
    return folder;
  });
  // The tools' validator, once over them all.
  const said = tool("check_replay_package.py", "--json", ...sources, ...sound, ...folders, ...broken);
  assert.equal(said.status, 1, said.stderr);
  const reports = JSON.parse(said.stdout), clean = sources.length + sound.length;
  for (const report of reports.slice(0, clean)) assert.deepEqual(report.problems, [], report.folder);
  for (const folder of sound) assert.deepEqual(await checkPackage(folderResolver(folder)), { readable: true, problems: [], notes: [] }, folder);
  const known = new Set(Object.keys(JSON.parse(tool("check_replay_package.py", "--codes", "--json").stdout)));
  // Every row is held before the test says what is wrong, so that one run names every row that fails.
  const wrong = [];
  for (const [k, breach] of BREACHES.entries()) {
    const theirs = codesOf(reports[clean + k]), ours = codesOf(await checkPackage(folderResolver(folders[k])));
    if (JSON.stringify(theirs) !== JSON.stringify([breach.code])) wrong.push(`the tools' validator on ${breach.name}: ${JSON.stringify(theirs)}, ${JSON.stringify(reports[clean + k].problems.map((item) => item.says))}`);
    if (JSON.stringify(ours) !== JSON.stringify([breach.code])) wrong.push(`the reader's validator on ${breach.name}: ${JSON.stringify(ours)}`);
    assert.ok(known.has(breach.code));
  }
  for (const [k, breach] of SOURCE_BREACHES.entries()) {
    const theirs = codesOf(reports[clean + BREACHES.length + k]);
    if (JSON.stringify(theirs) !== JSON.stringify([breach.code])) wrong.push(`the tools' validator on ${breach.name}: ${JSON.stringify(theirs)}`);
  }
  assert.deepEqual(wrong, []);
  // A problem names its file and its field, and both places of two times that differ.
  const find = (code) => reports[clean + BREACHES.findIndex((breach) => breach.code === code)].problems[0];
  assert.deepEqual([find("segment.support").file, find("segment.support").field], ["runs/turns-a/view.json", "streams[0].segments[0].support.start_s"]);
  assert.match(find("segment.support").says, /support\.start_s as 5e-324, and its time array 'shaft-time' has 0\.0 there/);
  assert.match(find("event.boundary").says, /breaks the track 'shaft-speed' at 2\.0000000000000004, and its stream has no segment that starts there \(the nearest starts at 2\.0\)/);
  // A source package is not played: the reader names the packager.
  assert.deepEqual(codesOf(await checkPackage(folderResolver(sources[0]))), ["manifest.level"]);
});

test("a package that is no example may use the engine's registered names, at the source level and at the play level", async () => {
  // The driven shaft with no `example`, its shaft of the type cells.rotor and its changes of torque of the kind
  // cells.control_set (made above): the tools' validator passes its source, the packager packs it, and both validators
  // pass its play package.
  const source = tool("check_replay_package.py", "--json", engineSource);
  assert.equal(source.status, 0, source.stdout);
  assert.deepEqual([JSON.parse(source.stdout).problems, JSON.parse(source.stdout).example], [[], false]);
  assert.equal(enginePacked.status, 0, enginePacked.stdout + enginePacked.stderr);
  const packed = path.join(play, "driven-shaft-engine"), said = tool("check_replay_package.py", "--json", packed);
  assert.deepEqual([said.status, JSON.parse(said.stdout).problems], [0, []], said.stdout);
  assert.deepEqual(await checkPackage(folderResolver(packed)), { readable: true, problems: [], notes: [] });
  const run = await open("driven-shaft-engine", "drag-1");
  assert.deepEqual([run.package.example, run.entities.get("shaft-0").type, run.events.map((event) => event.kind)], [null, "cells.rotor", ["cells.control_set", "cells.control_set"]]);
});

// ---------------------------------------------------------------- the reader, against numbers written down by hand

const near = (found, wanted, bound = 1e-12) => assert.ok(found.length === wanted.length && found.every((value, k) => Math.abs(value - wanted[k]) <= bound), `${JSON.stringify(found)} is not ${JSON.stringify(wanted)}`);

test("a recorded phase turns its frame right-handed about the mount's axis, keeps its whole turns, and is never made up", async () => {
  const pkg = await openPackage(folderResolver(path.join(play, "many-turns")));
  assert.equal(pkg.blocked, null);
  assert.equal(pkg.example.says, "Invented numbers · no run of Cells' engine");
  const run = await pkg.openRun("turns-a");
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

  // The same angle kept at every 64th sample has a value on its samples and none between them: sixteen turns go by
  // between two of them, and nothing in the samples says so.
  await run.prepare(64 * DT);
  assert.deepEqual([run.sample("sparse-angle", 64 * DT).status, run.sample("sparse-angle", 64 * DT).value], ["saved", 64 * QUARTER]);
  await run.prepare(96 * DT);
  assert.deepEqual([run.sample("sparse-angle", 96 * DT).status, run.sample("sparse-angle", 96 * DT).reason], ["unavailable", "Values exist only at the saved samples."]);
  assert.equal(run.sample("shaft-phase", 96 * DT).value, 96 * QUARTER);

  // Outside the recorded time there is no value: nothing is held on past the last sample.
  assert.equal(run.sample("shaft-phase", run.end + DT).status, "unavailable");
  assert.equal(run.frame("shaft-frame", -DT).available, false);
  assert.equal(run.sample("no-such-track", DT).status, "unavailable");
});

test("at an exact event the state is the one after it, the one before it can still be read, and two arms keep their own numbers", async () => {
  // The fixture's rule, by hand: the torque is 64 pN nm until 2 s, -64 until 3 s, then 0; the speed is the torque over
  // the drag; the work and the heat are both torque times speed times time. Every number below is exact in 64 bits.
  //
  // The speed is shaped as the engine saves a rotor's speed: one row at a change of torque, holding the speed of the step
  // that starts there. It is held between samples (it is the torque over the drag, constant between two changes); the
  // last row of a segment that ends at a change (its left-limit sample) is masked; the next segment's first row holds the
  // speed after the change. So, with speed = 64 / drag:
  //   - inside the last step before a change, at 2 - 1/128 s, the speed is the old one, 64 / drag, held from 2 - 1/64 s;
  //   - exactly at a change on the side `at`, the speed is the new one: -64 / drag at 2 s, 0 / drag = 0 at 3 s;
  //   - exactly at a change on the side `before`, the speed has no value (its left-limit sample is masked), while the
  //     angle has its value there (2 x 64 / drag at 2 s; 2 x 64 / drag - 64 / drag at 3 s), and the torque, held on
  //     its own unbroken stream, shows what it was (64 at 2 s, -64 at 3 s).
  const TORQUE = 64;
  const told = (run, time, side) => Object.fromEntries(["shaft-phase", "shaft-speed", "shaft-torque", "shaft-work", "shaft-heat"].map((id) => [id.slice(6), run.sample(id, time, side).value]));
  const speedAt = (run, time, side) => {
    const found = run.sample("shaft-speed", time, side);
    return [found.status, found.value ?? null, found.reason ?? null];
  };
  for (const [id, drag] of [["drag-1", 1], ["drag-2", 2]]) {
    const run = await open("driven-shaft", id), speed = TORQUE / drag, power = TORQUE * speed;
    assert.equal(run.blocked, null);
    assert.deepEqual(run.events.map((event) => [event.event_id, event.time, event.label, event.origin.kind]), [["torque-reversed", 2, "The torque is reversed", "prescribed"], ["torque-stopped", 3, "The torque is taken away", "prescribed"]]);
    const MASKED_SAMPLE = [`unavailable`, null, "This sample is missing from the run."];
    const rows = [
      [1, "at", { phase: speed, speed, torque: TORQUE, work: power, heat: power }, ["saved", speed, null]],
      // Inside the last step before the reversal: the angle half way between 2 - 1/64 s and 2 s, the old speed held.
      [2 - 1 / 128, "at", { phase: (2 - 1 / 128) * speed, speed, torque: TORQUE, work: (2 - 1 / 128) * power, heat: (2 - 1 / 128) * power }, ["held", speed, null]],
      [2, "before", { phase: 2 * speed, speed: undefined, torque: TORQUE, work: 2 * power, heat: 2 * power }, MASKED_SAMPLE], // the left limit: the angle, and no saved speed
      [2, "at", { phase: 2 * speed, speed: -speed, torque: -TORQUE, work: 2 * power, heat: 2 * power }, ["saved", -speed, null]], // after the event: the angle and the energies go on unbroken
      [2.5, "at", { phase: 1.5 * speed, speed: -speed, torque: -TORQUE, work: 2.5 * power, heat: 2.5 * power }, ["saved", -speed, null]],
      // Inside the last step before the torque is taken away: the angle is 2 speed - (3 - 1/128 - 2) speed.
      [3 - 1 / 128, "at", { phase: (1 + 1 / 128) * speed, speed: -speed, torque: -TORQUE, work: (3 - 1 / 128) * power, heat: (3 - 1 / 128) * power }, ["held", -speed, null]],
      [3, "before", { phase: speed, speed: undefined, torque: -TORQUE, work: 3 * power, heat: 3 * power }, MASKED_SAMPLE],
      [3, "at", { phase: speed, speed: 0, torque: 0, work: 3 * power, heat: 3 * power }, ["saved", 0, null]],
      [3.5, "at", { phase: speed, speed: 0, torque: 0, work: 3 * power, heat: 3 * power }, ["saved", 0, null]],
    ];
    for (const [time, side, wanted, speedWanted] of rows) {
      await run.prepare(time, { side });
      assert.deepEqual(told(run, time, side), wanted, `${id} at ${time} (${side})`);
      assert.deepEqual(speedAt(run, time, side), speedWanted, `the speed of ${id} at ${time} (${side})`);
    }
    // Between two samples the torque is held and says so, and so is the speed.
    await run.prepare(1.25 + 1 / 128);
    assert.equal(run.sample("shaft-torque", 1.25 + 1 / 128).status, "held");
    assert.deepEqual(speedAt(run, 1.25 + 1 / 128), ["held", speed, null]);
    // The frame the phase turns: at 1 s the shaft has turned `speed` radians about +z from (1, 0, 0), on a mount at (10, 0, 0).
    await run.prepare(1);
    near(apply(run.frame("shaft-frame", 1), [0, 0, 0]), [10 + Math.cos(speed), Math.sin(speed), 0]);
  }
});

test("what is missing stays missing: a masked sample, a run that stopped, a run that failed", async () => {
  // The value is n at sample n, 1/8 s apart, kept on a track that interpolates (ramp) and on one that holds (step).
  const told = async (run, time) => {
    await run.prepare(time);
    return ["ramp", "step"].map((id) => (run.sample(id, time).status === "unavailable" ? null : run.sample(id, time).value));
  };
  const masked = await open("gaps", "masked"); // samples 3 and 4 are masked
  assert.deepEqual(await told(masked, 2 / 8), [2, 2]);
  assert.deepEqual(await told(masked, 2.5 / 8), [null, 2], "no value between a sample and a missing one; the value before is still held");
  assert.deepEqual(await told(masked, 3 / 8), [null, null], "a masked sample is no value, and never zero");
  assert.deepEqual(await told(masked, 3.5 / 8), [null, null], "an older value is not held on past a missing sample");
  assert.deepEqual(await told(masked, 4.5 / 8), [null, null]);
  assert.deepEqual(await told(masked, 5 / 8), [5, 5]);
  assert.equal(masked.sample("ramp", 3 / 8).reason, "This sample is missing from the run.");
  const stopped = await open("gaps", "stopped"), failed = await open("gaps", "failed");
  assert.deepEqual([stopped.view.completion.status, stopped.view.completion.valid_intervals, stopped.end], ["partial", [{ start_s: 0, end_s: 0.5 }], 1]);
  assert.deepEqual(await told(stopped, 0.5), [4, 4]);
  assert.deepEqual(await told(stopped, 0.5 + 1 / 64), [null, null], "nothing is held on past where the run stopped");
  assert.deepEqual([failed.view.completion.status, failed.view.completion.reason], ["failed", "An invented numerical failure: the state after 0.25 s is not valid."]);
  assert.deepEqual(await told(failed, 0.25), [2, 2]);
  assert.deepEqual(await told(failed, 0.375), [null, null]);
  // The pick a check refused is no run: the package names it with its case and its file, and its document gives the
  // check's reason, as the fixture writes it. It cannot be opened as a run.
  const pkg = await openPackage(folderResolver(path.join(play, "gaps")));
  assert.deepEqual([pkg.runs.map((run) => run.run_id), pkg.refused.map((entry) => [entry.run_id, entry.case_id, entry.file])], [["masked", "stopped", "failed", "no-state"], [["refused", "refused-by-check", "runs/refused/REFUSED.json"]]]);
  assert.deepEqual(await pkg.refusal("refused"), { run_id: "refused", case_id: "refused-by-check", reason: "An invented check refused this pick: its invented time step is longer than the check allows." });
  await assert.rejects(pkg.openRun("refused"), { code: "run.entry" });
  await assert.rejects(pkg.refusal("masked"), { code: "refused.field" });
  // A run that failed at its start opens, plays, and has nothing: no valid interval, no stream, no track, no shape.
  const none = await open("gaps", "no-state");
  assert.deepEqual([none.readable, none.blocked, none.view.completion, none.streams.size, none.tracks.size, none.shapes.size, [none.start, none.end]], [true, null, { status: "failed", valid_intervals: [], reason: "An invented failure at the start: the run stopped before its first state was saved." }, 0, 0, 0, [0, 1]]);
});

test("a recorded pose moves its frame and the parts on it in the right order and hand, keeps its roll, and takes the shorter arc", async () => {
  // The body, by hand (make_replay_fixtures.py, body-with-part): at sample n, n/64 s, it stands at (100, 8(n - 1), 0).
  // At sample 1 it is turned a quarter turn about +z, R_z(90): x -> y, y -> -x, z -> z. A point p of a frame is at
  // R(q) p + t in its parent (section 7.1), and a frame on the body is composed from the body outwards.
  const T = 1 / 64, H = Math.SQRT1_2;
  const run = await open("body-with-part", "body-a");
  assert.equal(run.blocked, null);
  await run.prepare(T);
  const pose = run.pose("body-pose", T);
  assert.deepEqual([pose.status, pose.position, pose.sampleTime], ["saved", [100, 0, 0], T]);
  // Composition and handedness. The first part is fixed at (0, 5, 0) in the body's frame and turned a quarter turn
  // about the body's +x, R_x(90): y -> z, z -> -y. A point p of the part is at R_z(90) (R_x(90) p + (0, 5, 0)) + (100, 0, 0):
  //   its origin: R_z(90) (0, 5, 0) = (-5, 0, 0), so (95, 0, 0);
  //   its +x: (1, 5, 0) -> (-5, 1, 0), so (95, 1, 0);
  //   its +y: R_x(90) y = z, (0, 5, 1) -> (-5, 0, 1), so (95, 0, 1);
  //   its +z: R_x(90) z = -y, (0, 4, 0) -> (-4, 0, 0), so (96, 0, 0).
  // With the two turns composed in the other order, R_x(90) R_z(90), its +z would be at (95, -1, 0); with the body
  // turned left-handed, its origin at (105, 0, 0).
  const part = run.frame("part-0-frame", T);
  assert.ok(part.available);
  near(apply(part, [0, 0, 0]), [95, 0, 0]);
  near(apply(part, [1, 0, 0]), [95, 1, 0]);
  near(apply(part, [0, 1, 0]), [95, 0, 1]);
  near(apply(part, [0, 0, 1]), [96, 0, 0]);
  // The second part, turned by its phase: a quarter turn at sample 1 about the body's +x takes its rest place (0, 1, 0)
  // to (0, 0, 1); on the mount at (-6, 0, 0) that is (-6, 0, 1) in the body, and R_z(90) gives (0, -6, 1): so
  // (100, -6, 1). Turned the other way it would be at (100, -6, -1).
  near(apply(run.frame("part-1-frame", T), [0, 0, 0]), [100, -6, 1]);

  // The roll survives. At sample 2 the body stands at (100, 8, 0), turned R_z(90) R_x(90): its long axis (1, 0, 0)
  // goes by R_x to (1, 0, 0) and by R_z to (0, 1, 0), so (100, 9, 0); the point (0, 1, 0) off that axis goes by R_x
  // to (0, 0, 1) and by R_z to (0, 0, 1), so (100, 8, 1). A heading alone, with no roll, would put it at (99, 8, 0).
  await run.prepare(2 * T);
  const rolled = run.frame("body-frame", 2 * T);
  near(apply(rolled, [1, 0, 0]), [100, 9, 0]);
  near(apply(rolled, [0, 1, 0]), [100, 8, 1]);

  // slerp: half way between no turn (sample 0) and R_z(90) (sample 1) is an eighth turn about +z, R_z(45), at the
  // position half way, (100, -4, 0): (1, 0, 0) goes to (H, H, 0) and (0, 1, 0) to (-H, H, 0), with H = cos 45 = sin 45.
  // Points are compared, not quaternions, since q and -q are one orientation.
  const middle = async (name) => {
    const opened = await open(name, "body-a");
    await opened.prepare(T / 2);
    const found = opened.pose("body-pose", T / 2), frame = opened.frame("body-frame", T / 2);
    assert.deepEqual([found.status, found.policy, found.sampleTime, found.nextTime], ["interpolated", { position: "linear", orientation: "slerp" }, 0, T], name);
    near(found.position, [100, -4, 0]);
    near(apply(frame, [1, 0, 0]), [100 + H, -4 + H, 0]);
    near(apply(frame, [0, 1, 0]), [100 - H, -4 + H, 0]);
    // The quaternion of an eighth turn about +z is (0, 0, sin 22.5, cos 22.5), up to its sign.
    near(found.orientation.map((value) => value * Math.sign(found.orientation[3])), [0, 0, Math.sin(Math.PI / 8), Math.cos(Math.PI / 8)]);
    await opened.prepare(T);
    return [apply(opened.frame("part-0-frame", T), [0, 0, 1]), apply(opened.frame("body-frame", T), [0, 1, 0])];
  };
  // The same answers where sample 1 is stored as -q (a copy of the package, which both validators pass).
  const [kept, turned] = [await middle("body-with-part"), await middle("body-with-part-flipped")];
  near(kept[0], [96, 0, 0]);
  near(turned[0], [96, 0, 0]);
  near(turned[1], [99, 0, 0]); // R_z(90) takes (0, 1, 0) to (-1, 0, 0)

  // The shorter arc. Sample 3 is R_z(90) R_x(180), stored as -q. Half way from sample 2 by the shorter arc is
  // R_z(90) R_x(135): (0, 1, 0) goes by R_x(135) to (0, cos 135, sin 135) = (0, -H, H) and by R_z(90) to (H, 0, H),
  // at the position (100, 12, 0). The longer arc, taking -q for another orientation, passes R_z(90) R_x(-45) there and
  // would put the point at (100 - H, 12, -H).
  await run.prepare(2.5 * T);
  near(apply(run.frame("body-frame", 2.5 * T), [0, 1, 0]), [100 + H, 12, H]);

  // A pose is read as a pose: a heading or a scalar reader gives none of it.
  assert.equal(run.sample("body-pose", T).status, "unavailable");
  assert.equal(run.vector("body-pose", T).status, "unavailable");
  assert.equal(run.frame("body-frame", 4 * T).available, false, "nothing past the last sample");
});

test("a heading is a position and a direction, and nothing gives it a turn about itself", async () => {
  // By hand (make_replay_fixtures.py, heading): at n/64 s the entity is at (0,0,0), (4,0,0), (4,4,0), (4,4,0), (4,4,4)
  // and heads along +x, +y, +z, nowhere (masked), +z. Positions are linear between samples; a direction follows the
  // great arc between two, so half way from +x to +y is (cos 45, sin 45, 0).
  const T = 1 / 64, H = Math.SQRT1_2;
  const run = await open("heading", "heading-a");
  assert.equal(run.blocked, null);
  const told = async (time) => {
    await run.prepare(time);
    const [where, heading] = [run.vector("entity-position", time, "at", { entity: "entity-0" }), run.vector("entity-direction", time)];
    return [where.status, where.value ?? null, heading.status, heading.value ?? null];
  };
  assert.deepEqual(await told(T), ["saved", [4, 0, 0], "saved", [0, 1, 0]]);
  const between = await told(T / 2);
  assert.deepEqual([between[0], between[1], between[2]], ["interpolated", [2, 0, 0], "interpolated"]);
  near(between[3], [H, H, 0]);
  const later = await told(1.5 * T); // half way from +y to +z
  near(later[3], [0, H, H]);
  near(later[1], [4, 2, 0]);
  assert.deepEqual(await told(3 * T), ["saved", [4, 4, 0], "unavailable", null], "at rest it has a place and no heading");
  assert.deepEqual(await told(2.5 * T), ["interpolated", [4, 4, 0], "unavailable", null], "no heading is made up beside a missing one");
  assert.deepEqual(await told(4 * T), ["saved", [4, 4, 4], "saved", [0, 0, 1]]);
  // There is no frame for it: no frame is declared, its entity names none, and a heading is not read as a pose.
  assert.equal(run.frames.size, 0);
  assert.equal("frame_id" in run.entities.get("entity-0"), false);
  assert.equal(run.frame("entity-0", T).available, false);
  assert.equal(run.pose("entity-direction", T).status, "unavailable");
  assert.equal(run.sample("entity-direction", T).status, "unavailable");
  assert.deepEqual([run.shapes.get("entity-heading").kind, run.tracks.get("entity-direction").frame], ["heading_glyph", "world"]);
});

test("an entity is alive from its birth to its retirement, a division gives new ids, and nothing is shown outside a life", async () => {
  // By hand (make_replay_fixtures.py, lives): samples n/8 s apart. entity-1 is born at 0.25 s and entity-2 retired at
  // 0.75 s; entity-3, at (n, 30, 0), divides at 0.5 s into entity-4 and entity-5, at (4, 30 + (n - 4), 0) and
  // (4, 30 - (n - 4), 0). A lifetime is [birth, death): on the side `before` the limit from the left, so an entity is
  // still alive at its own death time and not yet at its own birth time.
  const E = 1 / 64;
  const run = await open("lives", "lives-a");
  assert.equal(run.blocked, null);
  const alive = (id, time, side = "at") => run.alive(id, time, side);
  assert.deepEqual([alive("entity-1", 0.25 - E), alive("entity-1", 0.25, "before"), alive("entity-1", 0.25), alive("entity-1", 0.25 + E)], [false, false, true, true], "a birth");
  assert.deepEqual([alive("entity-2", 0.75 - E), alive("entity-2", 0.75, "before"), alive("entity-2", 0.75), alive("entity-2", 0.75 + E)], [true, true, false, false], "a retirement");
  assert.deepEqual([alive("entity-0", 0), alive("entity-0", 1), alive("entity-0", 1 + E), alive("entity-0", -E)], [true, true, false, false], "present through the run, not past it");
  // At the division the parent is gone and both new entities are there; just before it, the other way round.
  assert.deepEqual(["entity-3", "entity-4", "entity-5"].map((id) => [alive(id, 0.5, "before"), alive(id, 0.5)]), [[true, false], [false, true], [false, true]]);
  const told = async (time, side = "at") => {
    await run.prepare(time, { side });
    return Object.fromEntries(["entity-1", "entity-2", "entity-3", "entity-4", "entity-5"].map((id) => [id, run.vector("positions", time, side, { entity: id }).value ?? null]));
  };
  assert.deepEqual(await told(0.5, "before"), { "entity-1": [4, 10, 0], "entity-2": [4, 20, 0], "entity-3": [4, 30, 0], "entity-4": null, "entity-5": null });
  assert.deepEqual(await told(0.5), { "entity-1": [4, 10, 0], "entity-2": [4, 20, 0], "entity-3": null, "entity-4": [4, 30, 0], "entity-5": [4, 30, 0] });
  assert.deepEqual(await told(0.625), { "entity-1": [5, 10, 0], "entity-2": [5, 20, 0], "entity-3": null, "entity-4": [4, 31, 0], "entity-5": [4, 29, 0] });
  assert.deepEqual(await told(0.5625), { "entity-1": [4.5, 10, 0], "entity-2": [4.5, 20, 0], "entity-3": null, "entity-4": [4, 30.5, 0], "entity-5": [4, 29.5, 0] });
  // Before its birth an entity has no place, and none is made up beside its first sample; nor beside its retirement.
  await run.prepare(0.1875);
  assert.deepEqual([run.vector("positions", 0.1875, "at", { entity: "entity-1" }).reason, run.vector("positions", 0.1875, "at", { entity: "entity-3" }).value], ["The entity is not alive at this time.", [1.5, 30, 0]]);
  await run.prepare(0.6875);
  assert.equal(run.vector("positions", 0.6875, "at", { entity: "entity-2" }).status, "unavailable");
  // Ids are never used again (a package that declares one twice is refused: the table of breaches): the new entities
  // have ids of their own, descend from the one that divided, and the division is one exact event that names all three.
  const ids = run.view.entities.map((entity) => entity.id);
  assert.deepEqual(ids, ["entity-0", "entity-1", "entity-2", "entity-3", "entity-4", "entity-5"]);
  assert.deepEqual(run.view.relationships.map((link) => [link.kind, link.from, link.to, link.intervals[0].start_s]), [["descends_from", "entity-4", "entity-3", 0.5], ["descends_from", "entity-5", "entity-3", 0.5]]);
  assert.deepEqual(run.events.map((event) => [event.event_id, event.time, event.entity_ids]), [["entity-1-born", 0.25, ["entity-1"]], ["entity-3-divided", 0.5, ["entity-3", "entity-4", "entity-5"]], ["entity-2-retired", 0.75, ["entity-2"]]]);
});

test("a curve's points keep their ids within an epoch, nothing is blended across a change of epoch, and a masked point is no point", async () => {
  // By hand (make_replay_fixtures.py, curve): samples every 1/8 s, in the world. Until 0.5 s (epoch e0) the points p0 to
  // p4 are at (2i, 16 t i, 0), at reference arc lengths 2i nm; from 0.5 s (epoch e1) the points q0 to q8 are at
  // (8 cos(j pi/16), 8 sin(j pi/16), 8 (t - 0.5)), at reference arc lengths j pi/2 nm. The stream is cut at 0.5 s, its
  // first segment ending in a left-limit sample. q4 is masked at 0.75 s. Each point moves linearly between samples.
  const run = await open("curve", "curve-a");
  assert.equal(run.blocked, null);
  const P = ["p0", "p1", "p2", "p3", "p4"], Q = ["q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8"], C = (j) => 8 * Math.cos((j * Math.PI) / 16), S = (j) => 8 * Math.sin((j * Math.PI) / 16);
  const at = async (time, side = "at") => (await run.prepare(time, { side }), run.curve("curve-0-centerline", time, side));
  const points = (found, wanted) => wanted.forEach((point, k) => (point === null ? assert.equal(found.points[k], null) : near(found.points[k], point)));
  // On a sample, 1/8 s: 16 t i = 2i, so point i is at (2i, 2i, 0).
  const saved = await at(1 / 8);
  assert.deepEqual([saved.status, saved.sampleTime, saved.ids, saved.epoch, saved.s, saved.valid], ["saved", 1 / 8, P, "e0", [0, 2, 4, 6, 8], [true, true, true, true, true]]);
  assert.deepEqual(saved.points, [[0, 0, 0], [2, 2, 0], [4, 4, 0], [6, 6, 0], [8, 8, 0]]);
  // Half way to 2/8 s, 3/16 s: 16 (3/16) i = 3i.
  const between = await at(3 / 16);
  assert.deepEqual([between.status, between.sampleTime, between.nextTime, between.ids], ["interpolated", 1 / 8, 1 / 4, P]);
  points(between, [[0, 0, 0], [2, 3, 0], [4, 6, 0], [6, 9, 0], [8, 12, 0]]);
  // Just before the change, 31/64 s: still the five points of e0, between their samples at 3/8 s and at the left limit
  // 1/2 s, 16 (31/64) i = 7.75 i. Nothing of e1 is reached for.
  const late = await at(31 / 64);
  assert.deepEqual([late.status, late.sampleTime, late.nextTime, late.ids, late.epoch], ["interpolated", 3 / 8, 1 / 2, P, "e0"]);
  points(late, [[0, 0, 0], [2, 7.75, 0], [4, 15.5, 0], [6, 23.25, 0], [8, 31, 0]]);
  // At 0.5 s on the side `before`: the left-limit sample of e0, 16 (1/2) i = 8i. At 0.5 s: the nine new points of e1, at z = 0.
  const before = await at(0.5, "before");
  assert.deepEqual([before.status, before.ids, before.epoch, before.s], ["saved", P, "e0", [0, 2, 4, 6, 8]]);
  points(before, [[0, 0, 0], [2, 8, 0], [4, 16, 0], [6, 24, 0], [8, 32, 0]]);
  const after = await at(0.5);
  assert.deepEqual([after.status, after.ids, after.epoch, after.points.length], ["saved", Q, "e1", 9]);
  points(after, [[8, 0, 0], [C(1), S(1), 0], [C(2), S(2), 0], [C(3), S(3), 0], [4 * Math.SQRT2, 4 * Math.SQRT2, 0], [C(5), S(5), 0], [C(6), S(6), 0], [C(7), S(7), 0], [0, 8, 0]]);
  near(after.s, Q.map((_, j) => (j * Math.PI) / 2));
  assert.equal(P.filter((id) => Q.includes(id)).length, 0, "the two epochs' points have ids of their own");
  // At 0.75 s q4 is masked: no numbers for it, and its neighbours q3 and q5 are given, at z = 8 (0.75 - 0.5) = 2. The
  // ends are q0 = (8, 0, 2) and q8 = (0, 8, 2).
  const masked = await at(0.75);
  assert.deepEqual([masked.status, masked.valid], ["saved", [true, true, true, true, false, true, true, true, true]]);
  points(masked, Q.map((_, j) => (j === 4 ? null : [C(j), S(j), 2])));
  near(masked.points[0], [8, 0, 2]);
  near(masked.points[8], [0, 8, 2]);
  // Half way from 5/8 s to 6/8 s, q4 is masked in the second sample: no value between the two; q0 is at z = 1.5.
  const beside = await at(11 / 16);
  assert.deepEqual([beside.status, beside.valid[4], beside.points[4]], ["interpolated", false, null]);
  near(beside.points[0], [8, 0, 1.5]);
  // A curve is read by curve(); a scalar reader gives none of it. Its points are in the frame of its domain.
  assert.equal(run.sample("curve-0-centerline", 1 / 8).status, "unavailable");
  assert.deepEqual([run.tracks.get("curve-0-centerline").frame, [...run.shapes.values()].map((shape) => shape.kind)], ["world", ["polyline", "tube"]]);
  // Points counted by their index (a copy of the package with no material coordinates): the same points, and no s.
  const counted = await open("curve-indexed", "curve-a");
  await counted.prepare(1 / 8);
  const byIndex = counted.curve("curve-0-centerline", 1 / 8);
  assert.deepEqual([byIndex.status, byIndex.ids, byIndex.s, byIndex.points], ["saved", P, null, [[0, 0, 0], [2, 2, 0], [4, 4, 0], [6, 6, 0], [8, 8, 0]]]);
});

test("a material frame turns its point's own axes, and a quantity on a curve's points keeps the points' ids", async () => {
  // By hand (make_replay_fixtures.py, curve): in e0 the frame of point i is turned by i pi t about +x; in e1 the frame of
  // point j by j pi/16 about +z. A turn by a about +x takes (0, 1, 0) to (0, cos a, sin a); by b about +z, (1, 0, 0) to
  // (cos b, sin b, 0). The value at point i is i + 8t in e0, and j + 8 (t - 0.5) in e1.
  const run = await open("curve", "curve-a");
  const turn = (orientation, vector) => apply({ position: [0, 0, 0], orientation }, vector);
  // At 1/4 s point p2 is turned by pi/2 about +x: (0, 1, 0) goes to (0, 0, 1); p4 by pi: (0, 1, 0) goes to (0, -1, 0).
  await run.prepare(1 / 4);
  const frames = run.materialFrames("curve-0-frames", 1 / 4);
  assert.deepEqual([frames.status, frames.ids, frames.epoch], ["saved", ["p0", "p1", "p2", "p3", "p4"], "e0"]);
  near(turn(frames.orientations[2], [0, 1, 0]), [0, 0, 1]);
  near(turn(frames.orientations[4], [0, 1, 0]), [0, -1, 0]);
  // Half way from 1/8 s to 2/8 s, p2 has turned by 2 pi (3/16) = 3 pi/8, along the shorter arc.
  await run.prepare(3 / 16);
  near(turn(run.materialFrames("curve-0-frames", 3 / 16).orientations[2], [0, 1, 0]), [0, Math.cos((3 * Math.PI) / 8), Math.sin((3 * Math.PI) / 8)]);
  // At 0.75 s q8 is turned by pi/2 about +z: (1, 0, 0) goes to (0, 1, 0), along the radius at q8. q4 is masked.
  await run.prepare(0.75);
  const later = run.materialFrames("curve-0-frames", 0.75);
  near(turn(later.orientations[8], [1, 0, 0]), [0, 1, 0]);
  assert.deepEqual([later.ids, later.valid[4], later.orientations[4]], [["q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8"], false, null]);
  // The value along the curve: i + 1 at 1/8 s; half way to 2/8 s, i + 1.5; at the left limit 0.5 s, i + 4; from 0.5 s,
  // j; at 0.75 s, j + 2 at every point (the value has no mask of its own).
  const along = async (time, side = "at") => (await run.prepare(time, { side }), run.along("curve-0-value", time, side));
  const first = await along(1 / 8);
  assert.deepEqual([first.status, first.ids, first.values], ["saved", ["p0", "p1", "p2", "p3", "p4"], [1, 2, 3, 4, 5]]);
  assert.deepEqual((await along(3 / 16)).values, [1.5, 2.5, 3.5, 4.5, 5.5]);
  assert.deepEqual((await along(0.5, "before")).values, [4, 5, 6, 7, 8]);
  const switched = await along(0.5);
  assert.deepEqual([switched.epoch, switched.values], ["e1", [0, 1, 2, 3, 4, 5, 6, 7, 8]]);
  assert.deepEqual((await along(0.75)).values, [2, 3, 4, 5, 6, 7, 8, 9, 10]);
  assert.equal(run.sample("curve-0-value", 1 / 8).status, "unavailable", "a value on a curve's points is read along the curve");
});

test("two streams at one playhead: each track on its own samples, a vector, and a category's word", async () => {
  // By hand (make_replay_fixtures.py, two-clocks): the fast value is n at n/64 s until the exact event at 20/64 s =
  // 0.3125 s, and n + 100 from it on; the fast stream is cut there. The slow stream, every 1/8 s, is not: it carries the
  // vector (k, 2k, -k) at k/8 s, linear between samples, and a category held from each sample, 0 (free) until 0.625 s
  // and 1 (held) from then on.
  const run = await open("two-clocks", "clocks-a");
  assert.equal(run.blocked, null);
  assert.deepEqual([run.streams.get("fast").segments.length, run.streams.get("slow").segments.length], [2, 1], "the fast event does not cut the slow stream");
  const told = async (time, side = "at") => {
    await run.prepare(time, { side });
    const [fast, vector, state] = [run.sample("fast-value", time, side), run.vector("slow-vector", time, side), run.sample("slow-state", time, side)];
    return { fast: [fast.status, fast.value, fast.sampleTime, fast.nextTime], vector: [vector.status, vector.value, vector.sampleTime, vector.nextTime], state: [state.status, state.value, state.label] };
  };
  // At 41/128 s: the fast value between its samples 20/64 and 21/64 (the second segment's first two), 120.5; the slow
  // vector between 1/4 s and 3/8 s at u = (41/128 - 32/128) / (16/128) = 9/16, so k = 2 + 9/16 = 2.5625; the
  // category held from 1/4 s.
  assert.deepEqual(await told(41 / 128), { fast: ["interpolated", 120.5, 0.3125, 0.328125], vector: ["interpolated", [2.5625, 5.125, -2.5625], 0.25, 0.375], state: ["held", 0, "free"] });
  // At the event, on the side `before` and at it: the fast value's left limit 20, then 120; the slow vector the same on
  // both sides, half way between its samples 2 and 3: (2.5, 5, -2.5).
  assert.deepEqual(await told(0.3125, "before"), { fast: ["saved", 20, 0.3125, undefined], vector: ["interpolated", [2.5, 5, -2.5], 0.25, 0.375], state: ["held", 0, "free"] });
  assert.deepEqual(await told(0.3125), { fast: ["saved", 120, 0.3125, undefined], vector: ["interpolated", [2.5, 5, -2.5], 0.25, 0.375], state: ["held", 0, "free"] });
  // The category's word, before its change and at it: 0 (free) on the side `before` of 0.625 s, 1 (held) at it and after.
  assert.deepEqual((await told(0.625, "before")).state, ["held", 0, "free"]);
  assert.deepEqual((await told(0.625)).state, ["saved", 1, "held"]);
  assert.deepEqual((await told(0.6875)).state, ["held", 1, "held"]);
  // A vector is three numbers in its basis frame, read by vector(); a scalar reader gives none of it.
  assert.deepEqual([run.tracks.get("slow-vector").frame, run.sample("slow-vector", 0.25).status], ["world", "unavailable"]);
});

test("an event known only within an interval stays an interval, and breaks nothing", async () => {
  // By hand (make_replay_fixtures.py, interval): a value read every 1/8 s, 0 at samples 0 to 2 and 1 from 0.375 s, only at
  // its samples; the switch is known only to lie between 0.25 s and 0.375 s.
  const run = await open("interval", "interval-a");
  assert.equal(run.blocked, null);
  assert.deepEqual(run.events.map((event) => [event.event_id, event.time, event.interval, event.continuity]), [["part-switched", null, { earliest_s: 0.25, latest_s: 0.375 }, undefined]]);
  assert.equal(run.streams.get("steps").segments.length, 1, "no segment is cut at a time the event does not name");
  const told = async (time, side = "at") => (await run.prepare(time, { side }), run.sample("part-value", time, side));
  assert.deepEqual([(await told(0.25)).value, (await told(0.375)).value], [0, 1]);
  // Between the two samples nothing says when it switched: no value, neither 0 nor 1, and no switch at a made-up time.
  assert.deepEqual([(await told(0.3125)).status, (await told(0.3125)).reason], ["unavailable", "Values exist only at the saved samples."]);
});

test("a seek to any time gives what a seek through every resource gives, and an old seek never becomes the state shown", async () => {
  const whole = await open("many-turns", "turns-a");
  const log = [];
  // The first resource answers late: a seek that waits for it is overtaken.
  const run = await open("many-turns-small", "turns-a", { log, delay: (file) => (file.endsWith("segment-0000-0000.bin") ? 60 : 0) });
  const rows = run.store.descriptor("shaft-time").chunks.map((chunk) => chunk.row_start);
  assert.deepEqual(rows, [0, 256, 512, 768, 1024]);

  const early = run.prepare(3 * DT, { tracks: ["shaft-phase"] }); // needs the first resource
  const late = run.prepare(1000.5 * DT, { tracks: ["shaft-phase"] }); // made before the first answers, and needs the last
  assert.deepEqual(await late, { seek: 2, current: true });
  assert.deepEqual(await early, { seek: 1, current: false }, "the older seek is told it is no longer the one shown");
  assert.equal(run.sample("shaft-phase", 3 * DT).status, "loading", "what the older seek waited for was let go");

  // The same answers from five resources as from one, on samples, between them, and across a resource's edge.
  for (const time of [1000.5 * DT, 255 * DT, 255.5 * DT, 256 * DT, 767.25 * DT, 1200 * DT, 0]) {
    await whole.prepare(time);
    await run.prepare(time, { tracks: ["shaft-phase"] });
    assert.deepEqual(run.sample("shaft-phase", time), whole.sample("shaft-phase", time), `at ${time}`);
    assert.notEqual(run.sample("shaft-phase", time).status, "unavailable");
  }
  near([run.sample("shaft-phase", 255.5 * DT).value], [255.5 * QUARTER]); // between the last row of one resource and the first of the next
  // Only what a time needs was fetched: no seek read the whole run.
  assert.ok(log.filter((file) => file.endsWith(".bin")).length <= 9, log.join(" "));
});

// ---------------------------------------------------------------- the schema files and the registry (tools/replay_schema.py)
//
// schema/spatial_replay/ holds the name table as registry.json and one JSON Schema of each document. No JSON Schema
// library is installed, and none is added: the evaluator below implements exactly the keywords the schema files use,
// and refuses a schema that uses another. The schemas state structure only; the validators hold the rest.

const SCHEMAS = path.join(ROOT, "schema", "spatial_replay");
const SCHEMA_NAMES = ["experiment_package", "run_view", "source_arrays", "replay", "events", "refused"];
const schemaOf = (name) => readJson(path.join(SCHEMAS, `${name}.schema.json`));
const KEYWORDS = new Set(["$schema", "$comment", "$defs", "title", "description", "$ref", "type", "const", "enum", "pattern", "minLength", "minimum", "maximum", "exclusiveMinimum", "items", "minItems", "maxItems", "uniqueItems", "required", "properties", "additionalProperties", "propertyNames", "minProperties", "allOf", "anyOf", "oneOf", "not", "if", "then", "else"]);
const isPlain = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
const canonical = (value) => (Array.isArray(value) ? value.map(canonical) : isPlain(value) ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonical(value[key])])) : value);
const sameJson = (a, b) => JSON.stringify(canonical(a)) === JSON.stringify(canonical(b));
function isType(value, type) {
  switch (type) {
    case "null": return value === null;
    case "boolean": return typeof value === "boolean";
    case "string": return typeof value === "string";
    case "number": return typeof value === "number";
    case "integer": return Number.isInteger(value);
    case "array": return Array.isArray(value);
    case "object": return isPlain(value);
    default: throw new Error(`the evaluator knows no type ${type}`);
  }
}
/** Every keyword a schema uses, through its subschemas and its definitions (a `const` or an `enum` is data, not walked). */
function keywordsOf(schema, found = new Set()) {
  if (!isPlain(schema)) return found; // true or false
  for (const key of Object.keys(schema)) found.add(key);
  for (const key of ["items", "additionalProperties", "propertyNames", "not", "if", "then", "else"]) if (key in schema) keywordsOf(schema[key], found);
  for (const key of ["allOf", "anyOf", "oneOf"]) for (const part of schema[key] ?? []) keywordsOf(part, found);
  for (const key of ["properties", "$defs"]) for (const part of Object.values(schema[key] ?? {})) keywordsOf(part, found);
  return found;
}
/** What a value breaks of a schema (draft 2020-12, the keywords above and no other), each as `place: keyword`; [] where it fits. */
function schemaErrors(schema, value, root = schema, at = "$") {
  if (schema === true) return [];
  if (schema === false) return [`${at}: nothing may stand here`];
  for (const key of Object.keys(schema)) if (!KEYWORDS.has(key)) throw new Error(`${at}: the schema uses ${key}, which this evaluator does not implement`);
  const out = [], fail = (what) => out.push(`${at}: ${what}`), sub = (child, item, where = at) => schemaErrors(child, item, root, where);
  if ("$ref" in schema) {
    const name = /^#\/\$defs\/([^/]+)$/.exec(schema.$ref)?.[1];
    if (!name || !Object.hasOwn(root.$defs ?? {}, name)) throw new Error(`${at}: a $ref this evaluator cannot resolve: ${schema.$ref}`);
    out.push(...sub(root.$defs[name], value));
  }
  if ("type" in schema && ![schema.type].flat().some((type) => isType(value, type))) fail(`type ${schema.type}`);
  if ("const" in schema && !sameJson(schema.const, value)) fail(`const ${JSON.stringify(schema.const)}`);
  if ("enum" in schema && !schema.enum.some((item) => sameJson(item, value))) fail(`enum ${JSON.stringify(schema.enum)}`);
  if (typeof value === "string") {
    if ("pattern" in schema && !new RegExp(schema.pattern, "u").test(value)) fail(`pattern ${schema.pattern}`);
    if ("minLength" in schema && [...value].length < schema.minLength) fail(`minLength ${schema.minLength}`);
  }
  if (typeof value === "number") {
    if ("minimum" in schema && !(value >= schema.minimum)) fail(`minimum ${schema.minimum}`);
    if ("maximum" in schema && !(value <= schema.maximum)) fail(`maximum ${schema.maximum}`);
    if ("exclusiveMinimum" in schema && !(value > schema.exclusiveMinimum)) fail(`exclusiveMinimum ${schema.exclusiveMinimum}`);
  }
  if (Array.isArray(value)) {
    if ("items" in schema) value.forEach((item, k) => out.push(...sub(schema.items, item, `${at}[${k}]`)));
    if ("minItems" in schema && value.length < schema.minItems) fail(`minItems ${schema.minItems}`);
    if ("maxItems" in schema && value.length > schema.maxItems) fail(`maxItems ${schema.maxItems}`);
    if (schema.uniqueItems && new Set(value.map((item) => JSON.stringify(canonical(item)))).size !== value.length) fail("uniqueItems");
  }
  if (isPlain(value)) {
    for (const key of schema.required ?? []) if (!Object.hasOwn(value, key)) fail(`required ${key}`);
    for (const [key, item] of Object.entries(value)) {
      if (schema.properties && Object.hasOwn(schema.properties, key)) out.push(...sub(schema.properties[key], item, `${at}.${key}`));
      else if ("additionalProperties" in schema) out.push(...sub(schema.additionalProperties, item, `${at}.${key}`));
      if ("propertyNames" in schema) out.push(...sub(schema.propertyNames, key, `${at}{${key}}`));
    }
    if ("minProperties" in schema && Object.keys(value).length < schema.minProperties) fail(`minProperties ${schema.minProperties}`);
  }
  for (const part of schema.allOf ?? []) out.push(...sub(part, value));
  if ("anyOf" in schema && !schema.anyOf.some((part) => sub(part, value).length === 0)) fail("anyOf");
  if ("oneOf" in schema && schema.oneOf.filter((part) => sub(part, value).length === 0).length !== 1) fail("oneOf");
  if ("not" in schema && sub(schema.not, value).length === 0) fail("not");
  if ("if" in schema) {
    const branch = sub(schema.if, value).length === 0 ? schema.then : schema.else;
    if (branch !== undefined) out.push(...sub(branch, value));
  }
  return out;
}

/** Every JSON document of a package that has a schema, as [schema name, path in the package], found from its manifest. */
function schemaDocuments(folder) {
  const manifest = readJson(path.join(folder, NAMES.manifest_file)), found = [["experiment_package", NAMES.manifest_file]];
  for (const run of manifest.runs) {
    const view = readJson(path.join(folder, run.view)), base = path.posix.dirname(run.view);
    found.push(["run_view", run.view], manifest.level === "source" ? ["source_arrays", run.source_arrays] : ["replay", run.replay]);
    if (typeof view.events === "string") found.push(["events", path.posix.join(base, view.events)]);
  }
  for (const entry of manifest.refused ?? []) found.push(["refused", entry.file]);
  return { level: manifest.level, runs: manifest.runs.length, found };
}

test("the schema files are what tools/replay_schema.py writes, and the registry is the reader's table of names", () => {
  const checked = tool("replay_schema.py", "--check");
  assert.equal(checked.status, 0, checked.stderr);
  // The three copies of the name table are one: the tools' (replay_contract.names(), held equal to NAMES above), the
  // reader's (NAMES) and the published registry.
  assert.deepEqual(readJson(path.join(SCHEMAS, "registry.json")), JSON.parse(JSON.stringify(NAMES)));
  for (const name of SCHEMA_NAMES) {
    const schema = schemaOf(name);
    assert.equal(schema.$schema, "https://json-schema.org/draft/2020-12/schema", name);
    assert.deepEqual([...keywordsOf(schema)].filter((key) => !KEYWORDS.has(key)), [], `${name} uses a keyword the evaluator does not implement`);
  }
});

// Breaches of the table above whose broken document no schema of its kind can let pass: a field missing, of the wrong
// type, a name outside its list, a name that breaks its form. Each names the document it breaks.
const SCHEMA_BREACHES = {
  "a manifest of the first replay path": "manifest",
  "a schema version of another major": "manifest",
  "a required capability the contract does not define": "manifest",
  "a required capability that is reserved": "manifest",
  "a required capability with no major version": "manifest",
  "a required capability whose major version is 0": "manifest",
  "an optional capability of a view in capital letters": "view",
  "a judgement with an answer and no judging": "manifest",
  "no licence": "manifest",
  "a resource that leaves the package": "index",
  "a chunk with a source locator in a play package": "index",
  "a phase in turns": "view",
  "a track with a support of its own": "view",
  "a phase that asks for a spline": "view",
  "an interpolated track with no largest gap": "view",
  "a frame driven twice": "view",
  "an entity type with no namespace": "view",
  "an entity whose id is a list": "view",
  "a track whose id is an object": "view",
  "an origin that is not one of the six": "view",
  "a view with no domains": "view",
  "domains that are not a list": "view",
  "a view with no detail": "view",
  "detail that is a list": "view",
  "detail with no rendering representation": "view",
  "a recording reduction that is not a list": "view",
  "detail with a fourth list": "view",
  "an entry that applies to no track": "view",
  "an entry that applies to frames": "view",
  "an entry with no id": "view",
  "a shape whose id is an object": "view",
  "a quantity with no unit": "view",
  "a context-only flag that is not true or false": "view",
  "assumptions that are not a list of words": "view",
  "a model that is not words": "view",
  "a stage given to a physical approximation": "view",
  "a recording reduction of a stage that is not known": "view",
  "a rate interpolated as a phase": "view",
  "a terminal sample of a role that is not known": "view",
  "an event kind with no namespace": "events",
  "an entity type in the engine's namespace that the engine has not registered": "view",
  "an event kind in the engine's namespace that the engine has not registered": "events",
  "an entity type with two dots": "view",
  "an event kind whose word does not start with a letter": "events",
  "a refused pick with no file": "manifest",
  "a refused pick with no case": "manifest",
  "refused that is not a list": "manifest",
  "a refused pick's document of another status": "refused",
  "a refused pick with no documents": "manifest",
  "a pose track that does not list a frame for each of its entities": "view",
  "a pose whose orientation is interpolated linearly": "view",
  "a direction interpolated linearly": "view",
  "a marker with both a static position and a position track": "view",
  "a reference arc length with no unit": "view",
  "a vector quantity with two components": "view",
};
const SOURCE_SCHEMA_BREACHES = {
  "a source chunk located as a play chunk is": ["source_arrays", "runs/drag-1/source_arrays.json"],
  "a run with both a source index and a play index": ["experiment_package", NAMES.manifest_file],
  "a refused pick whose source document gives no reason": ["refused", "runs/refused/REFUSED.json"],
};

test("every document of every sound package fits its schema at both levels, and a structural breach does not", () => {
  // The sound packages: the fixtures at the source level, their play packages, and the sound variants made above.
  const sources = [...FIXTURES.map((name) => path.join(fixtures, name)), engineSource];
  const plays = [...FIXTURES, "many-turns-small", "body-with-part-flipped", "curve-indexed", "body-with-part-held", "driven-shaft-engine"].map((name) => path.join(play, name));
  const used = new Map(), schemas = Object.fromEntries(SCHEMA_NAMES.map((name) => [name, schemaOf(name)]));
  let runs = 0, views = 0;
  for (const folder of [...sources, ...plays]) {
    const { level, runs: count, found } = schemaDocuments(folder);
    runs += count;
    for (const [name, file] of found) {
      assert.deepEqual(schemaErrors(schemas[name], readJson(path.join(folder, file))), [], `${path.basename(folder)} (${level}): ${file} against ${name}.schema.json`);
      used.set(`${name} ${level}`, (used.get(`${name} ${level}`) ?? 0) + 1);
      views += name === "run_view" ? 1 : 0;
    }
  }
  // Nothing was passed over: every run's view was held, and each schema at each level where its document is.
  assert.equal(views, runs);
  assert.deepEqual([...used.keys()].sort(), ["events play", "events source", "experiment_package play", "experiment_package source", "refused play", "refused source", "replay play", "run_view play", "run_view source", "source_arrays source"]);

  // Each breach above, made again on a copy: its document no longer fits its schema.
  const targets = { manifest: () => NAMES.manifest_file, view: (run) => `runs/${run}/view.json`, index: (run) => `runs/${run}/replay.json`, events: (run) => `runs/${run}/events.json`, refused: (run) => `runs/${run}/REFUSED.json` };
  const kinds = { manifest: "experiment_package", view: "run_view", index: "replay", events: "events", refused: "refused" };
  for (const [k, [name, document]] of Object.entries(SCHEMA_BREACHES).entries()) {
    const breach = BREACHES.find((item) => item.name === name);
    assert.ok(breach, `no breach is named ${JSON.stringify(name)}`);
    const folder = path.join(scratch, "schema-breach", String(k).padStart(2, "0"));
    cpSync(path.join(play, breach.of), folder, { recursive: true });
    breach.make(breaker(folder, breach.run));
    if (breach.stamp !== false) restamp(folder);
    assert.notDeepEqual(schemaErrors(schemas[kinds[document]], readJson(path.join(folder, targets[document](breach.run)))), [], `${kinds[document]}.schema.json lets ${name} pass`);
  }
  for (const [k, [name, [schema, file]]] of Object.entries(SOURCE_SCHEMA_BREACHES).entries()) {
    const breach = SOURCE_BREACHES.find((item) => item.name === name);
    assert.ok(breach, `no source breach is named ${JSON.stringify(name)}`);
    const folder = path.join(scratch, "schema-source-breach", String(k).padStart(2, "0"));
    cpSync(path.join(fixtures, breach.of), folder, { recursive: true });
    breach.make(folder);
    assert.notDeepEqual(schemaErrors(schemas[schema], readJson(path.join(folder, file))), [], `${schema}.schema.json lets ${name} pass`);
  }
});

/** The rows of the first table after a heading of schema/SPATIAL_REPLAY.md, each as its cells' text (the header and its rule left out). */
function tableAfter(markdown, heading) {
  const lines = markdown.split("\n"), at = lines.indexOf(heading), rows = [];
  assert.ok(at >= 0, `schema/SPATIAL_REPLAY.md has no heading ${JSON.stringify(heading)}`);
  for (const line of lines.slice(at + 1)) {
    if (line.startsWith("#")) break;
    if (line.startsWith("|")) rows.push(line);
    else if (rows.length) break;
  }
  assert.ok(rows.length > 2, `no table under ${JSON.stringify(heading)}`);
  return rows.slice(2).map((row) => row.slice(1, -1).split(" | ").map((cell) => cell.trim().replace(/^`(.*)`$/, "$1")));
}

test("the readable contract's table of codes is the validator's, and its table of capabilities is the registry's", () => {
  const text = readFileSync(path.join(ROOT, "schema", "SPATIAL_REPLAY.md"), "utf8");
  const said = tool("check_replay_package.py", "--codes", "--json");
  assert.equal(said.status, 0, said.stderr);
  // In the order --codes prints them, with each code's kind and its words.
  assert.deepEqual(tableAfter(text, "## The codes"), Object.entries(JSON.parse(said.stdout)).map(([code, { kind, means }]) => [code, kind, means]));
  assert.deepEqual(tableAfter(text, "### Capabilities"), Object.entries(NAMES.capabilities));
  for (const name of NAMES.reserved_capabilities) assert.ok(text.includes(`\`${name}\``), `the reserved capability ${name} is named`);
  // Every example in it is JSON.
  const examples = [...text.matchAll(/^```json\n([\s\S]*?)^```$/gm)].map((match) => match[1]);
  assert.equal(examples.length, text.split("\n").filter((line) => line === "```json").length);
  assert.ok(examples.length > 0);
  for (const example of examples) assert.doesNotThrow(() => JSON.parse(example), example.slice(0, 120));
});

// ---------------------------------------------------------------- the two validators on every value made wrong
//
// Every node of the JSON documents below (every leaf, every container, and the document itself) is replaced in turn by
// each value of WRONG (and, where the node is a string, by a name every JavaScript object has). A play document's
// length and digest in its manifest are given again, so that one thing is wrong. Then, in this order: neither
// validator throws or stops without a report; both give the same verdict; both give the same codes (problems and
// notes). The tools' validator reads every mutated package, both levels, in one process; the reader's validator reads
// the play packages.
//
// The documents are those of four sound packages, at both levels, but for the ones that repeat another's form: the
// second arm of the driven shaft (its view, index, events and evidence are the first arm's in form), the gaps' runs
// stopped and failed (the run masked's, but for their completion), and at the source level the views, events and
// evidence (the play level's, byte for byte). Sampled deterministically: the (node, wrong value) pairs are listed in
// document order and every STRIDE-th is made; the stride is prime, so the wrong value turns over from node to node.
// That is 1,114 play and 559 source packages (of 32,300 and 16,214 pairs), and 23 to 46 seconds on four cores, by the machine's
// load (2 December 2026). Every pair, all 48,514 packages, was run once outside the suite (2 December 2026), with no difference.
const STRIDE = 29;
const BIG = "1" + "0".repeat(400); // an integer too large for a 64-bit number
const BIG_MARK = "\u0000big\u0000"; // stands for BIG in a document until it is written as text
const WRONG = [["x"], { x: 1 }, 7, "x", null, true, 1.5, BIG_MARK];
const PROTO = ["constructor", "toString"]; // for a node that is a string: a key of every JavaScript object
const MUTATED = {
  play: {
    "driven-shaft": [NAMES.manifest_file, NAMES.report_file, ...["view", "replay", "events", "evidence"].map((name) => `runs/drag-1/${name}.json`)],
    curve: [NAMES.manifest_file, NAMES.report_file, ...["view", "replay", "evidence"].map((name) => `runs/curve-a/${name}.json`)],
    gaps: [NAMES.manifest_file, NAMES.report_file, ...["view", "replay", "evidence"].flatMap((name) => [`runs/masked/${name}.json`, `runs/no-state/${name}.json`]), "runs/refused/REFUSED.json"],
    lives: [NAMES.manifest_file, NAMES.report_file, ...["view", "replay", "evidence"].map((name) => `runs/lives-a/${name}.json`)],
  },
  source: {
    "driven-shaft": [NAMES.manifest_file, "runs/drag-1/source_arrays.json", "runs/drag-2/source_arrays.json"],
    curve: [NAMES.manifest_file, "runs/curve-a/source_arrays.json"],
    gaps: [NAMES.manifest_file, "runs/masked/source_arrays.json", "runs/no-state/source_arrays.json", "runs/refused/REFUSED.json"],
    lives: [NAMES.manifest_file, "runs/lives-a/source_arrays.json"],
  },
};
// Where the two validators cannot give the same codes after honest work: each with its reason. None today.
const MUTATION_EXCEPTIONS = [];
// At least this share of the packages made wrong cannot be read, at each level (a wrong value in a field no validator
// reads, such as a report's, leaves its package readable).
const MUTATION_FLOOR = 0.5;

/** Every node of a JSON value as its path (a list of keys), the value itself first, in document order. */
const nodesOf = (value, at = []) => [at, ...(Array.isArray(value) ? value.flatMap((item, k) => nodesOf(item, [...at, k])) : isPlain(value) ? Object.entries(value).flatMap(([key, item]) => nodesOf(item, [...at, key])) : [])];
const valueAt = (value, at) => at.reduce((here, key) => here[key], value);
function replaced(value, at, wrong) {
  if (!at.length) return wrong;
  const copy = structuredClone(value);
  valueAt(copy, at.slice(0, -1))[at.at(-1)] = wrong;
  return copy;
}

test("every value of every document of four packages, made wrong in turn, gives one verdict and one set of codes from both validators", async (t) => {
  const out = path.join(scratch, "mutations"), made = { play: [], source: [] };
  let pair = 0;
  for (const [level, root] of [["play", play], ["source", fixtures]]) {
    for (const [name, documents] of Object.entries(MUTATED[level])) {
      const base = path.join(root, name), every = files(base);
      for (const document of documents) {
        const data = readJson(path.join(base, document));
        for (const at of nodesOf(data)) {
          const here = valueAt(data, at);
          for (const wrong of typeof here === "string" ? [...WRONG, ...PROTO] : WRONG) {
            if (sameJson(here, wrong) || pair++ % STRIDE !== 0) continue;
            const relative = path.join(level, String(made[level].length).padStart(5, "0")), folder = path.join(out, relative);
            for (const file of every) {
              mkdirSync(path.dirname(path.join(folder, file)), { recursive: true });
              linkSync(path.join(base, file), path.join(folder, file));
            }
            // A hard link shares its bytes with the sound package: the link is removed before its new bytes are written.
            const raw = `${JSON.stringify(replaced(data, at, wrong), null, 1).replaceAll(JSON.stringify(BIG_MARK), BIG)}\n`;
            unlinkSync(path.join(folder, document));
            writeFileSync(path.join(folder, document), raw);
            assert.ok(!readFileSync(path.join(folder, document)).equals(readFileSync(path.join(base, document))), `${relative}: ${document} is not made wrong`);
            if (level === "play" && document !== NAMES.manifest_file) {
              const file = path.join(folder, NAMES.manifest_file), manifest = readJson(file);
              for (const entry of [...manifest.runs, ...(manifest.refused ?? [])]) if (entry.documents?.[document]) entry.documents[document] = { byte_length: Buffer.byteLength(raw), sha256: digest(raw) };
              unlinkSync(file);
              writeJson(file, manifest);
            }
            made[level].push({ relative, folder, what: `${name} (${level}) ${document} ${JSON.stringify(at)} made ${wrong === BIG_MARK ? "a 400-digit integer" : JSON.stringify(wrong)}` });
          }
        }
      }
    }
  }
  assert.ok(made.play.length > 1000 && made.source.length > 500, `${made.play.length} play and ${made.source.length} source packages`);
  // (1) Neither stops: the tools' validator reads them all in one process, and gives a report of each.
  const all = [...made.play, ...made.source];
  const said = python([path.join(TOOLS, "check_replay_package.py"), "--json", ...all.map((item) => item.relative)], { cwd: out });
  assert.ok(said.status === 0 || said.status === 1, `the tools' validator stopped: ${said.stderr.split("\n").slice(-4).join(" ")}`);
  const reports = JSON.parse(said.stdout);
  assert.equal(reports.length, all.length);
  // The packages are made wrong: a test whose mutations missed their documents would pass on sound packages alone.
  const unreadable = { play: reports.slice(0, made.play.length).filter((report) => !report.readable).length, source: reports.slice(made.play.length).filter((report) => !report.readable).length };
  t.diagnostic(`${made.play.length} play and ${made.source.length} source packages; ${unreadable.play} and ${unreadable.source} of them cannot be read`);
  assert.ok(unreadable.play > MUTATION_FLOOR * made.play.length && unreadable.source > MUTATION_FLOOR * made.source.length, JSON.stringify(unreadable));
  const codes = (report, kind) => [...new Set(report[kind].map((item) => item.code))].sort();
  const wrong = [];
  for (const [k, item] of made.play.entries()) {
    let ours;
    try {
      ours = await checkPackage(folderResolver(item.folder));
    } catch (error) {
      wrong.push(`${item.what}: the reader's validator throws ${error?.name}: ${error?.message}`);
      continue;
    }
    const theirs = reports[k], exception = MUTATION_EXCEPTIONS.find((rule) => rule.matches(item.what));
    // (2) One verdict, and (3) one set of codes.
    if (theirs.readable !== ours.readable) wrong.push(`${item.what}: the tools' validator says ${theirs.readable ? "readable" : "unreadable"}, the reader's ${ours.readable ? "readable" : "unreadable"} (${JSON.stringify(codes(theirs, "problems"))} and ${JSON.stringify(codes(ours, "problems"))})`);
    else if (!exception && JSON.stringify([codes(theirs, "problems"), codes(theirs, "notes")]) !== JSON.stringify([codes(ours, "problems"), codes(ours, "notes")])) wrong.push(`${item.what}: ${JSON.stringify(codes(theirs, "problems"))} from the tools' validator, ${JSON.stringify(codes(ours, "problems"))} from the reader's`);
  }
  assert.deepEqual(wrong, []);
});

// ---------------------------------------------------------------- the engine's recorder, held from outside it

// A toy source package written by the engine's recorder alone (src/cells/records/spatial_replay.py: NumPy only, no
// run, no JAX), packed by the packager, and held here by the reader's own validator and by numbers written down by
// hand: the check of the recorder's cutting that does not go through the recorder's own table. It needs the engine's
// Python, the one with NumPy: CELLS_ENGINE_PYTHON names it, and without it the test is skipped with that reason.
const ENGINE_PYTHON = process.env.CELLS_ENGINE_PYTHON || "";
const engineSkip = ENGINE_PYTHON && existsSync(ENGINE_PYTHON) ? false : "set CELLS_ENGINE_PYTHON to the engine's Python (with NumPy) to write a package with the engine's recorder";
// The toy, by hand: 17 samples 1/8 s apart from 0 to 2 s, cut at 1 s (sample 8). The angle is 4 t up to 1 s and
// 4 - 2 (t - 1) after it, continuous there (`same`). The speed is 4 before 1 s and -2 from 1 s on, and the row saved
// at 1 s holds the speed after the cut (`after`), so the earlier segment's last row, its left limit, is masked.
const RECORD_TOY = `
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from cells.records import spatial_replay as rec
from cells.records import spatial_replay_contract as C
times = np.arange(17) / 8.0
angle = np.where(times <= 1.0, 4.0 * times, 4.0 - 2.0 * (times - 1.0))[:, None]
speed = np.where(times < 1.0, 4.0, -2.0)[:, None]
made = {"kind": "simulated", "says": "Invented numbers, as a model's output would be."}
identity = {"position": [0.0, 0.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0]}
view = {
    "time": {"origin": "The toy's first sample", "start_s": 0.0, "end_s": 2.0},
    "completion": {"status": "complete", "valid_intervals": [{"start_s": 0.0, "end_s": 2.0}]},
    "coordinates": {"handedness": "right", "length_unit": "nm", "quaternion_order": "xyzw"},
    "frames": [{"frame_id": "toy-frame", "parent_frame_id": "world", "phase_attachment": {"track_id": "toy-angle", "axis_in_mount": [0.0, 0.0, 1.0], "mount": identity, "rest": identity}, "origin": {"kind": "illustrative", "says": "Drawn for the test. No state of a model is behind where it stands."}}],
    "entities": [{"id": "toy", "label": "A toy", "type": "example.toy", "instance_kind": "individual", "lifetime": {"birth_s": None, "death_s": None}, "frame_id": "toy-frame"}],
    "relationships": [], "representations": [], "unavailable": [],
    "detail": {"physical_approximation": [{"id": "invented", "applies_to": "run", "says": "Invented numbers: no model was solved."}], "recording_reduction": [], "rendering_representation": []},
}
angle_track = rec.Track({"track_id": "toy-angle", "kind": "phase", "entity_ids": ["toy"], "unit": "rad", "unwrapped": True, "stream_id": "mech", "zero_definition": "The toy's angle at 0 s", "origin": made}, {"value": angle}, {"value": "phase_linear", "max_gap_s": 0.125, "basis": "Invented: a constant rate between samples"})
speed_track = rec.Track({"track_id": "toy-speed", "kind": "quantity", "entity_ids": ["toy"], "stream_id": "mech", "quantity": {"meaning": "The toy's speed", "unit": "rad/s", "role": "rate"}, "origin": made}, {"value": speed}, {"value": "hold", "basis": "Invented: constant between the cut and the ends"}, "after")
event = {"event_id": "cut", "kind": "example.speed_set", "label": "The speed is set", "timing": {"kind": "exact", "time_s": times[8], "sequence": 0}, "entity_ids": ["toy"], "origin": {"kind": "prescribed"}, "continuity": [{"track_id": "toy-angle", "continuous": True}, {"track_id": "toy-speed", "continuous": False}]}
run = rec.Run("toy", "toy", "A toy", view, (rec.Stream("mech", "The toy, every sample", times, (times[8],)),), (angle_track, speed_track), (event,))
words = {"id": "recorder-toy", "title": "A toy", "question": "Is a cut recorded right?", "description": "Invented numbers.", "status": "A test's toy with invented numbers", "judgement": {"judged": False}}
rec.write(sys.argv[2], experiment=words, subjects=[{"id": "toy", "label": "A toy"}], runs=[run], provenance={"says": "Written by a test of the viewer."}, created_utc="2026-12-01T00:00:00Z", licence="MIT", visibility="public", example={"says": C.EXAMPLE_SAYS, "made_by": "visualizer/tests/spatial_replay.test.mjs"})
print("jax" in sys.modules)
`;

test("a package the engine's recorder writes packs, passes the reader's validator, and reads by hand at its cut on both sides", { skip: engineSkip }, async () => {
  const source = path.join(scratch, "recorder", "toy"), packed = path.join(scratch, "recorder", "toy-play");
  const wrote = spawnSync(ENGINE_PYTHON, ["-I", "-B", "-c", RECORD_TOY, path.join(ROOT, "..", "src"), source], { encoding: "utf8" });
  assert.equal(wrote.status, 0, wrote.stderr);
  assert.equal(wrote.stdout.trim(), "False", "the recorder loads no JAX");
  const pack = tool("pack_replay.py", source, packed);
  assert.equal(pack.status, 0, pack.stdout + pack.stderr);
  assert.deepEqual(await checkPackage(folderResolver(packed)), { readable: true, problems: [], notes: [] });
  const run = await (await openPackage(folderResolver(packed))).openRun("toy");
  assert.equal(run.blocked, null);
  assert.deepEqual(run.events.map((event) => [event.event_id, event.time]), [["cut", 1]]);
  const told = (time, side) => ["toy-angle", "toy-speed"].map((id) => {
    const found = run.sample(id, time, side);
    return [found.status, found.value ?? null];
  });
  const MASKED = ["unavailable", null];
  for (const [time, side, wanted] of [
    [0.5, "at", [["saved", 2], ["saved", 4]]],
    [0.9375, "at", [["interpolated", 3.75], ["held", 4]]], // inside the last step before the cut
    [1, "before", [["saved", 4], MASKED]], // the left limit: the angle, and no saved speed
    [1, "at", [["saved", 4], ["saved", -2]]], // after the cut: the angle unbroken, the speed saved after it
    [1.5, "at", [["saved", 3], ["saved", -2]]],
    [2, "at", [["saved", 2], ["saved", -2]]],
  ]) {
    await run.prepare(time, { side });
    assert.deepEqual(told(time, side), wanted, `at ${time} (${side})`);
  }
  // The frame the angle turns, right-handed about +z: at 0.5 s, 2 rad from +x.
  await run.prepare(0.5);
  near(apply(run.frame("toy-frame", 0.5), [1, 0, 0]), [Math.cos(2), Math.sin(2), 0]);
});

// ---------------------------------------------------------------- the engine's real run: Milestone 0's package

// The engine's first real run for the spatial replay (docs/spatial_replay_v2/MILESTONE_0.md): one free overdamped rotor
// under an outside torque, in two arms, recorded by the engine's recorder from a frozen snapshot and committed byte for
// byte as its source package. Its numbers are the engine's. What it must read is derived here by hand from its
// manifest's parameters, never read back from this reader:
//   - a step of 1/64 s to 3.5 s; an outside torque of 8 pN nm from 0 s, -8 from 2 s and 0 from 3 s; a drag of 0.25
//     (drag-1x) and 0.5 (drag-2x) pN nm s/rad;
//   - with no inertia a free rotor turns at speed = torque / drag: drag-1x at 32 rad/s to 2 s, -32 to 3 s, then 0. Its
//     angle, from 0, is 32 t to 2 s (64 rad there), 64 - 32 (t - 2) to 3 s (32 rad there), and stays at 32 to 3.5 s;
//     drag-2x half of each. Every one of these is exact in binary, and so is each step of the angle (a speed / 64);
//   - the work of the torque is torque x speed a second: 8 x 32 = 256 pN nm a second to 2 s and (-8) x (-32) = 256 to
//     3 s, then nothing; so 512 pN nm at 2 s and 768 from 3 s; drag-2x half. With no inertia all of it goes to the drag,
//     whose heat is drag x speed^2 = torque x speed: the same. The run keeps both in pJ (1 pN nm = 1e-9 pJ), 7.68e-7 pJ
//     from 3 s for drag-1x, which is not exact in binary, and it adds one step's increment at a time (4e-9 pJ for
//     drag-1x, itself rounded): 192 additions of one sign by 3 s. A running sum of n terms of one sign is within
//     (n - 1) u of its total, u = 2^-53: 191 u, 2.1e-14 of it, here, and each increment's own rounding adds a few u. So
//     each total is held to 1e-13 of its value, about four times that bound, which assumes of how the engine forms an
//     increment only that it is rounded once or a few times;
//   - the two events are the two changes of the torque, of kind cells.control_set, at 2 s and 3 s; the schedule's entry
//     at 0 s is the torque the run starts with, and no event;
//   - at each change the run saved the speed of the step that starts there, so the earlier segment's last row (its
//     left-limit sample) is masked: just before a change the speed is unavailable, never the 0 that the masked row
//     stores, while the angle, the totals and the torque read on both sides.
// Confirmed against the engine's own arrays of these runs (their trajectory.npz, read with NumPy), by the test's builder
// and again at its merge: the package's angle, work and heat are those arrays' bytes, its times are their accepted
// steps, and its speed their observed speed, with the row at each change moved to the later segment
// (tests/engine-packages/README.md).
// Its seconds: under one (0.7 to 1 s here: two packs and three validations of 74 KB; no world, no browser). Its reason: the
// first package of a real run, where every other package of this file holds invented numbers.
const M0 = path.join(ROOT, "tests", "engine-packages", "m0-free-rotor");

test("the engine's real run of Milestone 0: both validators pass it, it packs to the same bytes twice and to its own bytes, and it reads by hand", async () => {
  // The engine's validator (through the tools' command: standard library only) passes the source as it is committed.
  const source = tool("check_replay_package.py", "--json", M0);
  assert.equal(source.status, 0, source.stdout);
  const said = JSON.parse(source.stdout);
  assert.deepEqual([said.level, said.example, said.visibility, said.licence, said.problems, said.runs.map((run) => [run.run, run.events])], ["source", false, "public", "MIT", [], [["drag-1x", 2], ["drag-2x", 2]]]);
  // The packager packs it, and again to the same bytes; the engine's validator and the reader's own pass the play package.
  const packed = path.join(play, "m0-free-rotor"), again = path.join(scratch, "again-m0", "m0-free-rotor");
  for (const out of [packed, again]) {
    const pack = tool("pack_replay.py", M0, out);
    assert.equal(pack.status, 0, pack.stdout + pack.stderr);
  }
  sameFolders(packed, again);
  const playSaid = tool("check_replay_package.py", "--json", packed);
  assert.deepEqual([playSaid.status, JSON.parse(playSaid.stdout).level, JSON.parse(playSaid.stdout).problems], [0, "play", []], playSaid.stdout);
  assert.deepEqual(await checkPackage(folderResolver(packed)), { readable: true, problems: [], notes: [] });

  // Source agreement: every array of the play package is the source's own bytes: its 64-bit numbers (the times, the
  // angle, the speed, the torque, and the work and the heat, the run's accounting read-outs) and its masks.
  const arraysOf = (folder, run, file) =>
    Object.fromEntries(
      Object.entries(readJson(path.join(folder, "runs", run, file)).arrays).map(([id, array]) => {
        const parts = array.chunks.map((chunk) => {
          const at = chunk.source ?? chunk; // a source chunk says where its raw bytes are; a play chunk is its resource
          assert.ok(!chunk.source || chunk.source.kind === "raw", `${run}: ${id} is raw in its source`);
          return readFileSync(path.join(folder, "runs", run, at.resource)).subarray(at.byte_offset, at.byte_offset + at.byte_length);
        });
        return [id, { dtype: array.dtype, shape: array.shape, bytes: Buffer.concat(parts) }];
      })
    );
  for (const run of ["drag-1x", "drag-2x"]) {
    const [before, after] = [arraysOf(M0, run, "source_arrays.json"), arraysOf(packed, run, "replay.json")];
    assert.deepEqual(Object.keys(after).sort(), Object.keys(before).sort());
    assert.equal(Object.values(before).filter((array) => array.dtype === "float64").length, 17);
    for (const kind of ["work", "heat"]) for (const k of [0, 1, 2]) assert.equal(before[`rotor-${kind}-value-s${k}`].dtype, "float64");
    for (const [id, array] of Object.entries(before)) assert.ok(after[id].dtype === array.dtype && JSON.stringify(after[id].shape) === JSON.stringify(array.shape) && after[id].bytes.equals(array.bytes), `${run}: ${id} is not its source's bytes`);
  }

  // The reader opens both runs: the engine's own numbers, with no word that they are invented, for development, not judged.
  const pkg = await openPackage(folderResolver(packed));
  assert.deepEqual([pkg.blocked, pkg.example, pkg.experiment.judgement.judged, pkg.experiment.status], [null, null, false, "Development run of spatial replay v2, Milestone 0: for development only, not judged"]);
  const TORQUE = 8, PJ = 1e-9; // pN nm; the pJ in a pN nm
  const within = (found, wanted) => Math.abs(found - wanted) <= 1e-13 * Math.abs(wanted);
  for (const [id, drag] of [["drag-1x", 0.25], ["drag-2x", 0.5]]) {
    const run = await pkg.openRun(id), speed = TORQUE / drag, power = TORQUE * speed; // 32 or 16 rad/s; 256 or 128 pN nm a second
    assert.equal(run.blocked, null);
    assert.deepEqual([run.start, run.end, run.entities.get("rotor").type], [0, 3.5, "cells.rotor"]);
    // Its shapes, and the frame they turn in, are drawn for the picture: the model has no geometry.
    assert.ok([...run.shapes.values()].every((shape) => shape.origin.kind === "illustrative") && run.view.frames.every((frame) => frame.origin.kind === "illustrative"));
    assert.deepEqual(run.events.map((event) => [event.event_id, event.kind, event.time, event.label, event.origin.kind]), [["torque-1", "cells.control_set", 2, "The torque is reversed", "prescribed"], ["torque-2", "cells.control_set", 3, "The torque is taken away", "prescribed"]]);
    const MASKED = ["unavailable", null, "This sample is missing from the run."];
    // Each row: a time, its side, the angle, the speed as [how it was got, its value, why there is none], the torque,
    // and the work (and the heat), in pN nm.
    const rows = [
      [1, "at", speed, ["saved", speed, null], TORQUE, power],
      // Inside the last step before the reversal: the angle half way between 2 - 1/64 s and 2 s, the old speed held.
      [2 - 1 / 128, "at", (2 - 1 / 128) * speed, ["held", speed, null], TORQUE, (2 - 1 / 128) * power],
      [2, "before", 2 * speed, MASKED, TORQUE, 2 * power], // the left limit: the angle and the first torque, and no saved speed
      [2, "at", 2 * speed, ["saved", -speed, null], -TORQUE, 2 * power], // after the change: the angle and the totals unbroken
      [2.5, "at", 1.5 * speed, ["saved", -speed, null], -TORQUE, 2.5 * power],
      [3, "before", speed, MASKED, -TORQUE, 3 * power],
      [3, "at", speed, ["saved", 0, null], 0, 3 * power],
      [3.25, "at", speed, ["saved", 0, null], 0, 3 * power],
      [3.5, "at", speed, ["saved", 0, null], 0, 3 * power],
    ];
    for (const [time, side, angle, speedWanted, torque, work] of rows) {
      await run.prepare(time, { side });
      const read = (track) => run.sample(track, time, side), found = read("rotor-speed");
      assert.deepEqual([read("rotor-angle").value, [found.status, found.value ?? null, found.reason ?? null], read("rotor-torque").value], [angle, speedWanted, torque], `${id} at ${time} (${side})`);
      for (const track of ["rotor-work", "rotor-heat"]) assert.ok(within(read(track).value, work * PJ), `${id}: ${track} at ${time} (${side}) reads ${read(track).value}, not ${work * PJ} pJ within 1e-13 of it`);
    }
    // The frame the angle turns, right-handed about the drawn axis +z: at 1 s the mark, 4 nm out along +x, has turned `speed` radians.
    await run.prepare(1);
    near(apply(run.frame("rotor-frame", 1), [4, 0, 0]), [4 * Math.cos(speed), 4 * Math.sin(speed), 0]);
  }
});

// ---------------------------------------------------------------- the producer's guide, run as it is printed

// The producer's guide (docs/spatial_replay_v2/PRODUCER_GUIDE.md) prints one shared part and an example for each kind
// of run. Each example is run here as the guide prints it: the guide's first Python block, then the example's own, as
// one file, with the engine's recorder. The package it writes is packed, passes the reader's own validator and opens.
// Each example needs one of three things of the recorder, read from its own text: nothing beyond tracks on entities;
// curves (it gives a domain); or the proposals for after Milestone 1 (it gives a surface). What this tree's recorder
// has is read from its source: curves where it has the class `Domain`, the proposals where the contract's module lists
// `surface` among its kinds of domain. An example that needs what the recorder has not is not run, and is named. Which
// ran is held, by name: the two on entities with the recorder of Milestone 0, the curve's too once it writes curves,
// all four where it writes the proposals. Two things the guide tells a producer to look at are read by hand:
//   - the turning part's cut at 0.5 s, as set up (drag 0.25): the speed is 8 / 0.25 = 32 rad/s before it and
//     -4 / 0.25 = -16 after, saved after the change (`after`), so there is no speed just before it; the angle,
//     32 x 0.5 = 16 rad, is continuous (`same`) and is read on both sides; with twice the drag the speed is 16;
//   - the particle's heading, (1, 0, 0) while it moves and missing at 1 s, where it rests.
// Its reason: a guide whose examples no longer run misleads every producer who copies one. Its seconds: 1.5 to 3 s
// with all four (the recorder four times, the packager four times, on packages of a few hundred bytes).
test("the producer's guide's examples run as printed: each records, packs, passes the reader's validator and opens", { skip: engineSkip }, async () => {
  const guide = readFileSync(path.join(ROOT, "docs", "spatial_replay_v2", "PRODUCER_GUIDE.md"), "utf8");
  const [shared, ...examples] = [...guide.matchAll(/^```python\n([\s\S]*?)^```$/gm)].map((found) => found[1]);
  assert.equal(examples.length, 4, "the guide prints a shared part and four examples");
  const records = path.join(ROOT, "..", "src", "cells", "records");
  const has = {
    entities: true,
    curves: /^class Domain\b/m.test(readFileSync(path.join(records, "spatial_replay.py"), "utf8")),
    proposals: /"surface"/.test(/^DOMAIN_KINDS = \(([^)]*)\)/m.exec(readFileSync(path.join(records, "spatial_replay_contract.py"), "utf8"))?.[1] ?? ""),
  };
  const needs = (example) => (/"kind": "surface"/.test(example) ? "proposals" : /\brec\.Domain\(/.test(example) ? "curves" : "entities");
  const folder = path.join(scratch, "guide"), opened = new Map(), left = [], needed = {};
  mkdirSync(folder, { recursive: true });
  for (const [k, example] of examples.entries()) {
    const name = /^package\(\s*sys\.argv\[1\],\s*"([a-z0-9-]+)"/m.exec(example)?.[1];
    assert.ok(name, `the guide's example ${k + 1} names its package`);
    needed[name] = needs(example);
    if (!has[needed[name]]) {
      left.push(name);
      continue;
    }
    const program = path.join(folder, `${name}.py`), source = path.join(folder, "source", name), packed = path.join(folder, "packages", name);
    writeFileSync(program, `${shared}\n\n${example}`);
    const wrote = spawnSync(ENGINE_PYTHON, ["-B", program, source], { encoding: "utf8", env: { ...process.env, PYTHONPATH: path.join(ROOT, "..", "src") } });
    assert.equal(wrote.status, 0, `${name}: ${wrote.stderr}`);
    assert.match(wrote.stdout, /passes: True · level source/, name);
    const pack = tool("pack_replay.py", source, packed);
    assert.equal(pack.status, 0, pack.stdout + pack.stderr);
    assert.deepEqual(await checkPackage(folderResolver(packed)), { readable: true, problems: [], notes: [] }, name);
    const pkg = await openPackage(folderResolver(packed)), runs = new Map();
    for (const entry of pkg.manifest.runs) {
      const run = await pkg.openRun(entry.run_id);
      assert.equal(run.blocked, null, `${name}: ${entry.run_id}`);
      runs.set(entry.run_id, run);
    }
    opened.set(name, runs);
  }
  const NEEDS = { "turning-part-example": "entities", "moving-body-example": "entities", "growing-filament-example": "curves", "joined-cells-example": "proposals" };
  assert.deepEqual(needed, NEEDS, "what each of the guide's examples needs of the recorder");
  const names = Object.keys(NEEDS);
  assert.deepEqual([[...opened.keys()], left], [names.filter((name) => has[NEEDS[name]]), names.filter((name) => !has[NEEDS[name]])]);
  // The turning part's cut, by hand.
  const told = async (run, id, time, side) => {
    await run.prepare(time, { side });
    const found = run.sample(id, time, side);
    return [found.status, found.value ?? null];
  };
  const set = opened.get("turning-part-example").get("as-set"), doubled = opened.get("turning-part-example").get("drag-doubled");
  assert.deepEqual([await told(set, "speed", 0.25, "at"), await told(set, "speed", 0.5, "before"), await told(set, "speed", 0.5, "at"), await told(doubled, "speed", 0.25, "at")], [["saved", 32], ["unavailable", null], ["saved", -16], ["saved", 16]]);
  assert.deepEqual([await told(set, "angle", 0.5, "before"), await told(set, "angle", 0.5, "at")], [["saved", 16], ["saved", 16]]);
  assert.deepEqual(set.events.map((event) => [event.event_id, event.time]), [["setting-changed", 0.5]]);
  // The particle's heading, by hand.
  const moving = opened.get("moving-body-example").get("moving");
  const heading = async (time) => {
    await moving.prepare(time);
    const found = moving.vector("particle-heading", time);
    return [found.status, found.value ? Array.from(found.value) : null];
  };
  assert.deepEqual([await heading(0.75), await heading(1)], [["saved", [1, 0, 0]], ["unavailable", null]]);
});
