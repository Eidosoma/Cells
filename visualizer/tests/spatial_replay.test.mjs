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
// This file imports nothing of the view (src/lenses/, src/bodies/, src/charts/, src/ui/, three): main's gate runs it in a
// tree that holds, of the viewer, only its parity lists (scripts/gates/freeze_snapshot.py), with no node_modules. What
// holds the reader to the view's own code is in tests/spatial_replay_view_parity.test.mjs, which npm test runs.
//
//   node --test tests/spatial_replay.test.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { chmodSync, cpSync, existsSync, linkSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, unlinkSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { NAMES, ReplayProblem, TYPED } from "../src/spatial/contract.js";
import { Pacer, levelMade } from "../src/spatial/grid_reader.js";
import { apply } from "../src/spatial/math.js";
import { DIMENSIONS, HANDS, SHAPES, bricksWrong } from "../src/spatial/check.js";
import { brickPlace } from "../src/spatial/arrays.js";
import { checkPackage, openPackage } from "../src/spatial/package.js";
import { openingOf } from "../src/spatial/comparisons.js";
import { addedLeft, chartWrong, fieldWays, hasPlace, isEntityId, openingWrong, presentationWrong } from "../src/spatial/presentation.js";
import { BOUNDED, hasEnds, rangeOf } from "../src/spatial/range.js";
import { placeSource, readPlaces } from "../src/spatial/places.js";
import { Series } from "../src/spatial/series.js";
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
// A planted array given bytes of its own: a copy of those its chunks name, in a data file of its own, so that no chunk
// shares bytes with another (F3, agreed by the lead on 10 December 2026) and the row says its own fault alone.
function ownBytes(b, i, id) {
  const run = path.dirname(b.viewFile()), parts = [], name = `data/own-${id}.bin`;
  let at = 0;
  for (const chunk of i.arrays[id].chunks) {
    const raw = readFileSync(path.join(run, chunk.resource)).subarray(chunk.byte_offset, chunk.byte_offset + chunk.byte_length);
    parts.push(raw);
    Object.assign(chunk, { resource: name, byte_offset: at });
    at += raw.length;
  }
  const data = Buffer.concat(parts);
  writeFileSync(path.join(run, name), data);
  i.resources[name] = { byte_length: data.length, sha256: digest(data) };
}
const files = (folder, under = "") => readdirSync(path.join(folder, under), { withFileTypes: true }).flatMap((item) => (item.isDirectory() ? files(folder, path.join(under, item.name)) : [path.join(under, item.name)])).sort();
const sameFolders = (a, b) => assert.deepEqual(files(a).map((file) => [file, digest(readFileSync(path.join(a, file)))]), files(b).map((file) => [file, digest(readFileSync(path.join(b, file)))]));
const codesOf = (report) => [...new Set(report.problems.map((item) => item.code))].sort();
// Bounds by the clock (the engine's lead, 12 December 2026). A machine at a load of 40 to 50, its processors shared with
// other work, ran the reader's checks of this file past 10 s where they take a few (the planted package "many": 40 s by
// the clock at a load near 45, 7 s of the process's own time; the tools' validator 22 s of its 30). So every bound by the
// clock here is a safety net: 120 s for the reader and for the tools' validator alike (none below 30 s), which such a
// machine does not reach and a walk that takes minutes still does. Where the test can see a count that the fault a row
// was written for would have pushed past its bound (the problems said, the report's length), the count holds the fault;
// where it cannot without a hook in the reader or in the tools' validator, the cap alone holds it, with a bound on the
// reader's own processor time where the reader runs in this process (CPU_BOUND, below). Each test's own timeout covers the
// sum of its caps, but for the bounded test's thirty minutes (its comment says why).
const READER_CAP = 120_000, TOOLS_CAP = 120_000;
// What a report may hold, as a count: every problem's words are bounded where it is made (its sentence cut at 2,000
// characters, its place at 448 from each end), so a report is at most 8 KiB a problem or note, and 64 KiB besides (the
// tools' report states its runs too). A sentence or a place that quoted an id, a key or a parent of a megabyte (B7, F6, D1,
// D3, the long ids) puts a megabyte in each problem and passes it whatever the clock says.
const wordsBound = (problems) => 8192 * problems + 65536;
/** The process's own processor time since `start` (process.cpuUsage), user and system, in seconds. */
const cpuSince = (start) => {
  const used = process.cpuUsage(start);
  return (used.user + used.system) / 1e6;
};
// Bounds on the process's own processor time (the engine's lead, 12 December 2026: a bound "around the in-process reader
// checks ... will restore full regression sensitivity without shared-load wall-clock flakes"). Load stretches a check's
// time by the clock, not the processor time it takes itself (the planted package "many": 10 to 40 s by the clock, 7.0 to
// 8.0 s of its own), so each reader check that runs in this process is held to its own processor time, beside the wall
// cap, which stays. Each bound is at least three times the most it took in four runs at a load of 45 to 61 on eight
// shared processors, and, where the row's comment gives its fault's time, under half of that where both can hold; where
// they cannot (F11, F10, and B5 read at its own 12,000), the bound is the three times, still under the fault's time.
// The tools' validator and the child that reads the kept package run in processes of their own, whose processor time
// spawnSync does not give (nor process.cpuUsage or process.resourceUsage, which are this process's alone): those rows
// keep their caps alone.
const CPU_BOUND = {
  bricks: 1, // B2 (the reader's stack): 0.23 to 0.29 s
  levels: 1, // B3 (4096 ** 3 offsets): under 0.01 s
  many: 24, // F4 (the reader's stack): 7.0 to 8.0 s
  wide: 1.5, // F12 (the axes times the maps): 0.30 to 0.37 s
  finite: 6, // F13 (the reader 35 s): 1.6 to 2.0 s
  noted: 14, // F11 (past 20 s): 4.0 to 4.4 s; half of 20 is under three times 4.4
  chain: 2.5, // F5 (past 10 s): 0.63 to 0.77 s
  places: 1, // F6: 0.24 to 0.25 s
  over: 1, // 0.11 to 0.16 s
  ties: 7.5, // B5 (12 s at 12,000 starts, so about 33 s at this row's 20,000): 2.3 to 2.4 s
  entries: 8.5, // B6 (each break walked every entry): 2.4 to 2.8 s
  times: 14, // A4 (a Set past 2 ** 24 threw): 4.3 to 4.4 s
  stop: 1.5, // B7: 0.27 to 0.46 s
  longid: 1, // the reader out of memory: 0.10 to 0.19 s
  arrayid: 1, // D1a: 0.08 to 0.10 s
  entityid: 4, // D3 (past 10 s at af190ff14): 1.0 to 1.3 s
  directionid: 4.5, // D3 (past 10 s at af190ff14): 1.2 to 1.4 s
  streamid: 1, // the stream's key (past 10 s at 69fb90eab): 0.21 to 0.26 s
  root: 1, // D1: 0.07 to 0.10 s
  events: 8.5, // F10 (the reader 12 s): 2.76 to 2.81 s; half of 12 is under three times 2.81
};
/** Hold a reader check to its own processor time since `start`: at most `bound` seconds. Returns the seconds it took. */
function withinCpu(start, bound, words) {
  const spent = cpuSince(start);
  assert.ok(spent < bound, `${words} took ${spent.toFixed(2)} s of the process's own processor time, past its ${bound} s`);
  return spent;
}

// ---------------------------------------------------------------- the packages: written once, here

const FIXTURES = ["many-turns", "driven-shaft", "gaps", "body-with-part", "heading", "lives", "two-clocks", "interval", "curve", "sheet", "surface", "forms", "junctions", "flat-epochs", "moving-rod", "schematic-mounts", "comparisons", "field-rule", "populations", "junctions-compact", "field-grid", "field-exchange", "bodies-in-medium"];
const fixtures = path.join(scratch, "fixtures"), play = path.join(scratch, "play");
const made = tool("make_replay_fixtures.py", fixtures);
assert.equal(made.status, 0, made.stderr);
// The field on a grid is packed with bricks of 4 cells along each axis, so that every axis of it ends in a partial brick
// and it has levels (revision 2.0, step 6: make_replay_fixtures.py, field_grid); so is the medium of bodies-in-medium, so
// that its bodies' paths cross from one brick into the next (step 8).
const PACKED_WITH = { "field-grid": ["--brick", "4"], "bodies-in-medium": ["--brick", "4"] };
for (const name of FIXTURES) {
  const packed = tool("pack_replay.py", path.join(fixtures, name), path.join(play, name), ...(PACKED_WITH[name] ?? []));
  assert.equal(packed.status, 0, packed.stdout + packed.stderr);
}
// One run cut into resources of at most 4096 bytes, so that a seek can land between two of them.
const small = tool("pack_replay.py", path.join(fixtures, "many-turns"), path.join(play, "many-turns-small"), "--target", "4096");
assert.equal(small.status, 0, small.stdout + small.stderr);
const open = async (name, run, options) => (await openPackage(folderResolver(path.join(play, name), options))).openRun(run);

const QUARTER = Math.PI / 2, DT = 1 / 1024; // many turns: a quarter turn each sample, 1/1024 s apart

test("the tools and the reader hold one table of names, and one table of the shapes' dimensions", () => {
  const said = python(["-c", `import json, sys\nsys.path.insert(0, ${JSON.stringify(TOOLS)})\nfrom lib import replay_contract as C\nprint(json.dumps(C.names()))`]);
  assert.equal(said.status, 0, said.stderr);
  assert.deepEqual(JSON.parse(JSON.stringify(NAMES)), JSON.parse(said.stdout));
  // The kinds of shape, their dimensions, each dimension's rule and a helix's hands, as each validator holds them.
  const shapes = python(["-c", `import json, sys\nsys.path.insert(0, ${JSON.stringify(TOOLS)})\nimport check_replay_package as V\nprint(json.dumps([V.SHAPES, V.DIMENSIONS, V.HANDS]))`]);
  assert.equal(shapes.status, 0, shapes.stderr);
  assert.deepEqual(JSON.parse(JSON.stringify([SHAPES, DIMENSIONS, HANDS])), JSON.parse(shapes.stdout));
});

test("a fixture and its play package are the same bytes each time they are written, and a 64-bit array passes through as its own bytes", () => {
  const again = path.join(scratch, "again");
  assert.equal(tool("make_replay_fixtures.py", path.join(again, "fixtures")).status, 0);
  sameFolders(fixtures, path.join(again, "fixtures"));
  for (const name of FIXTURES) assert.equal(tool("pack_replay.py", path.join(again, "fixtures", name), path.join(again, "play", name), ...(PACKED_WITH[name] ?? [])).status, 0);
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
  assert.deepEqual([report.packager.tool, report.packager.version, report.omitted, report.converted, report.runs.map((run) => run.run_id)], ["visualizer/tools/pack_replay.py", "0.3.0", [], [], ["drag-1", "drag-2"]]);
  // Each chunk of a quantity of numbers gives the least and the most of its values read (revision 2.0, step 4), by hand:
  // in that segment the speed is -32 but at its masked last row, and the work runs from 4096 to 6144. A phase, a time and
  // a mask give neither; and no array maps an entity axis.
  const scaleOf = (id) => NAMES.range_keys.map((name) => index.arrays[id].chunks[0][name]);
  assert.deepEqual([scaleOf("speed-s1"), scaleOf("work-s1"), scaleOf("phase-s1"), scaleOf("mechanics-time-s1"), scaleOf("speed-valid-s1")], [[-32, -32], [4096, 6144], [undefined, undefined], [undefined, undefined], [undefined, undefined]]);
  assert.ok(Object.values(index.arrays).every((d) => !Object.hasOwn(d.index_maps ?? {}, "entity")));
  // It carries each view over as it is, with its three declarations of detail: it reduces nothing, so it adds no entry
  // of its own, and it writes no `export` (its identity is in the play manifest's provenance). The driven shaft's
  // entries, as its fixture writes them: physical `invented` and `speed-rule`, recording `every-step`,
  // `speed-at-changes` and `one-shaft`, rendering `body-drawn` and `shaft-drawn`.
  for (const run of ["drag-1", "drag-2"]) {
    const [sourceView, playView] = [fixtures, play].map((root) => readJson(path.join(root, "driven-shaft", "runs", run, "view.json")));
    assert.deepEqual(playView, sourceView);
    assert.deepEqual(Object.values(playView.detail).map((entries) => entries.map((entry) => entry.id)), [["invented", "speed-rule"], ["every-step", "speed-at-changes", "one-shaft"], ["body-drawn", "shaft-drawn"]]);
  }
  assert.deepEqual(readJson(path.join(play, "driven-shaft", NAMES.manifest_file)).provenance.packager, { tool: "visualizer/tools/pack_replay.py", version: "0.3.0" });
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

/**
 * Give each run's documents, each refused pick's and the document of hints' (revision 2.0, step 7) their own lengths and
 * digests again, after a breach edited one.
 */
function restamp(folder) {
  const file = path.join(folder, NAMES.manifest_file), manifest = readJson(file);
  const hints = manifest.presentation !== null && typeof manifest.presentation === "object" && !Array.isArray(manifest.presentation) ? manifest.presentation : null;
  const stamp = (entry, name) => (entry.documents[name] = { byte_length: statSync(path.join(folder, name)).size, sha256: digest(readFileSync(path.join(folder, name))) });
  for (const entry of [...manifest.runs, ...(Array.isArray(manifest.refused) ? manifest.refused : [])]) {
    for (const name of Object.keys(entry?.documents ?? {})) stamp(entry, name);
  }
  // A row may move or empty the document of hints itself: its entry is stamped where its file is a file.
  for (const name of Object.keys(hints?.documents && typeof hints.documents === "object" ? hints.documents : {})) if (existsSync(path.join(folder, name)) && statSync(path.join(folder, name)).isFile()) stamp(hints, name);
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
  manifestFile: () => path.join(folder, NAMES.manifest_file),
  view: (change) => edit(path.join(folder, "runs", run, "view.json"), change),
  viewFile: () => path.join(folder, "runs", run, "view.json"),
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
  /** The document of hints (revision 2.0, step 7): changed, or, where the package has none, written and named. */
  hints(change) {
    const file = path.join(folder, NAMES.presentation.file);
    if (!existsSync(file)) {
      writeJson(file, { format: NAMES.presentation.format, schema_version: NAMES.schema_version });
      edit(path.join(folder, NAMES.manifest_file), (m) => (m.presentation = { file: NAMES.presentation.file, documents: { [NAMES.presentation.file]: {} } }));
    }
    edit(file, change);
  },
  hintsFile: () => path.join(folder, NAMES.presentation.file),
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
// The sheet once more, the counts of its first epoch written with a fraction part, 24.0 vertices and 7.0 faces: the same
// numbers, since a whole number is judged by its value (the JSON text is changed, not the data). A sound package.
const wholeCounts = path.join(play, "sheet-whole-counts");
cpSync(path.join(play, "sheet"), wholeCounts, { recursive: true });
{
  const file = path.join(wholeCounts, "runs", "sheet-a", "view.json"), text = readFileSync(file, "utf8");
  assert.ok(text.includes('"vertex_count": 24,') && text.includes('"face_count": 7,'));
  writeFileSync(file, text.replace('"vertex_count": 24,', '"vertex_count": 24.0,').replace('"face_count": 7,', '"face_count": 7.0,'));
}
restamp(wholeCounts);
// The sheet stated as tables once more, its domains listed the other way round: the junctions before the cells they join,
// and the surface after the cells its faces are. A sound package: neither validator reads a domain in the view's order.
const reordered = path.join(play, "junctions-compact-reordered");
cpSync(path.join(play, "junctions-compact"), reordered, { recursive: true });
edit(path.join(reordered, "runs", "junctions-a", "view.json"), (v) => v.domains.reverse());
restamp(reordered);
// And once more with a summary narrowed to a category (revision 2.0, step 5): the bath's level read as a count of the open
// junctions between two cells, a quantity of their population's own entity, junctions-0. A sound package (no validator
// works the count out again, so its numbers, the bath's, are not held).
const categorised = path.join(play, "junctions-compact-category");
cpSync(path.join(play, "junctions-compact"), categorised, { recursive: true });
edit(path.join(categorised, "runs", "junctions-a", "view.json"), (v) => {
  const bath = v.tracks.find((track) => track.track_id === "bath-level");
  bath.entity_ids = ["junctions-0"];
  bath.quantity = { meaning: "How many junctions between two cells are open", unit: "1", role: "state", summary: { population_id: "joins", statistic: "count", where: { kind: "category", track_id: "joins-state", value: 1 } } };
});
restamp(categorised);
// The exchange's two runs compared as two models (the final pass), a body of one paired with a population's member of
// the other by its id, `swarm:0`: a pair takes a member's id by its form, and its run declares the population. A sound
// package (both validators had held a pair's entity to the id form, which has no colon, and refused it).
const pairedMember = path.join(play, "field-exchange-paired");
cpSync(path.join(play, "field-exchange"), pairedMember, { recursive: true });
edit(path.join(pairedMember, "experiment_package.json"), (m) => m.comparisons.push({ comparison_id: "member-paired", kind: "models", label: "A body and a member", says: "The same uptake, by one body and by a member of a crowd.", cases: ["taken", "crowd"], same: "The same field.", pairs: { entities: [{ taken: "body-0", crowd: "swarm:0" }] } }));
restamp(pairedMember);
// The forms once more, with what else a package may say: the body seen through says false, the helix is left-handed,
// and the view carries `camera_presets`, a section the contract does not name (camera presets left the run's view on
// 7 December 2026: docs/spatial_replay_v2/SHAPES.md). It is passed over as any field the contract does not name is,
// whatever it holds: here a frame that is not declared, a position that is its target and an up of no length. A sound
// package.
const otherForms = path.join(play, "forms-other");
cpSync(path.join(play, "forms"), otherForms, { recursive: true });
edit(path.join(otherForms, "runs", "forms-a", "view.json"), (v) => {
  v.representations.find((shape) => shape.representation_id === "body-shape").see_through = false;
  v.representations.find((shape) => shape.representation_id === "filament-shape").hand = "left";
  v.camera_presets = [{ preset_id: "above", label: "From above", frame_id: "another", position: [0, 0, 9], target: [0, 0, 9], up: [0, 0, 0] }];
});
restamp(otherForms);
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
// The driven shaft once more, the least of its work's first chunk written -0.0 where its values' least is 0.0: a least and
// a most are compared as numbers (revision 2.0, step 4), so -0.0 and 0.0 are one, and the package is sound.
const negativeZero = path.join(play, "driven-shaft-negative-zero");
cpSync(path.join(play, "driven-shaft"), negativeZero, { recursive: true });
{
  const file = path.join(negativeZero, "runs", "drag-1", "replay.json"), data = readJson(file), MARK = "\u0000negative zero\u0000";
  assert.equal(data.arrays["work-s0"].chunks[0].value_min, 0);
  data.arrays["work-s0"].chunks[0].value_min = MARK;
  writeFileSync(file, `${JSON.stringify(data, null, 1).replace(JSON.stringify(MARK), "-0.0")}\n`);
}
restamp(negativeZero);
// The driven shaft once more, the work of its first segment kept as 32-bit numbers, each a tenth of the fixture's 64n (an
// invented change, made here: no fixture keeps a quantity in 32 bits): its chunk's least and most are those of the 32-bit
// numbers read, 0 and 819.2 rounded to 32 bits, 819.2000122070312, never the 64-bit 819.2. Both validators pass it.
const thirtyTwo = path.join(play, "driven-shaft-float32");
cpSync(path.join(play, "driven-shaft"), thirtyTwo, { recursive: true });
{
  const indexFile = path.join(thirtyTwo, "runs", "drag-1", "replay.json"), index = readJson(indexFile), d = index.arrays["work-s0"], [chunk] = d.chunks;
  const file = path.join(thirtyTwo, "runs", "drag-1", chunk.resource), raw = readFileSync(file);
  const work = new Float64Array(raw.buffer.slice(raw.byteOffset + chunk.byte_offset, raw.byteOffset + chunk.byte_offset + chunk.byte_length));
  const tenth = Float32Array.from(work, (value) => value / 10), pad = (8 - (raw.length % 8)) % 8, more = Buffer.concat([raw, Buffer.alloc(pad), Buffer.from(tenth.buffer)]);
  writeFileSync(file, more);
  index.resources[chunk.resource] = { byte_length: more.length, sha256: digest(more) };
  Object.assign(d, { dtype: "float32" });
  Object.assign(chunk, { byte_offset: raw.length + pad, byte_length: tenth.byteLength, value_min: 0, value_max: Math.fround(819.2) });
  assert.ok(Math.fround(819.2) === 819.2000122070312 && Math.fround(819.2) !== 819.2 && tenth[128] === Math.fround(819.2));
  writeJson(indexFile, index);
}
restamp(thirtyTwo);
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
const SHEET = { of: "sheet", run: "sheet-a" }, BODY_SURFACE = { of: "surface", run: "surface-a" }, GROWING = { of: "surface", run: "surface-b" };
const epochOf = (view, k = 0) => view.domains[0].epochs[k];
/** The growing body's view with no track of its vertices: the track, and the event's word on it, taken away. */
const withoutVertices = (view) => {
  view.tracks = view.tracks.filter((track) => track.kind !== "surface");
  for (const event of view.events) event.continuity = event.continuity.filter((item) => item.track_id !== "body-0-vertices");
};
const trackOf = (view, id) => view.tracks.find((track) => track.track_id === id);
// The forms (shape_forms@1, promoted at revision 1.7: docs/spatial_replay_v2/SHAPES.md). The body is an ellipsoid seen
// through, its core a box, its collar a cylinder, its tip a cone; the wheel a ring and the filament a helix on the frame
// the wheel's angle turns.
const FORMS = { of: "forms", run: "forms-a" };
const shapeOf = (view, id) => view.representations.find((shape) => shape.representation_id === id);
/** A capability taken from what the manifest and the view require (from both, so that capability.scope is not said). */
const dropped = (name) => (b) => [b.manifest, b.view].forEach((change) => change((d) => (d.required_capabilities = d.required_capabilities.filter((item) => item !== name))));
// Members and junctions (quantity_members@1 and junctions@1, promoted at revision 1.7: docs/spatial_replay_v2/SURFACES.md). The flat
// sheet of four cells at z = 0.5 (junctions-a): cell-amount lists three members on the cells; seven junctions, j-0-1 from
// cell-0 (junction_from) to cell-1 (junction_to) among them, each over [0, the run's end); junction-flow is directed
// from_to; the seam of j-0-3 is the segment j-0-3-seam. The flat body (members-b) grows in its plane at z = -1, and
// face-amount lists two members on its faces.
const JOINED = { of: "junctions", run: "junctions-a" }, FLAT_BODY = { of: "junctions", run: "members-b" };
const FLAT_EPOCHS = { of: "flat-epochs", run: "flat-a" };
const COMPARED = { of: "comparisons", run: "as-set-0" }, COMPARED_INERTIA = { of: "comparisons", run: "with-inertia" };
const RISING = { of: "field-rule", run: "rising" }, LEVEL_RUN = { of: "field-rule", run: "level" };
// A field given on a grid (revision 2.0, step 6): the fixture field-grid's two runs, the grid of a field's first epoch, and
// one change to the values of an array's first chunk alone (the breaker's array() changes every chunk).
const GRID = { of: "field-grid", run: "solved" }, SWITCH = { of: "field-grid", run: "switching" };
// An exchange between bodies and a field (revision 2.0, step 6): the fixture field-exchange's two runs.
const TAKEN = { of: "field-exchange", run: "taken" }, CROWD = { of: "field-exchange", run: "crowd" };
const gridOf = (view, k = 0) => view.fields[k].epochs[0].grid;
const firstChunk = (b, id, change) => {
  let done = false;
  b.array(id, (values) => {
    if (!done) change(values);
    done = true;
  });
};
// The population of the fixture `populations` (revision 2.0, step 5), by hand from its rule: p0's numbers 0, 2, 4, 6, 8, 10
// (10 born at 0.25 s; 2 retired at 0.75 s and 6 at 0.5 s), p1's 0, 2, 4, 8, 10, 13, 15, 17 (13 and 15 born at 0.5 s of
// the parent 6, 17 at 0.75 s).
const BODIES = { of: "populations", run: "bodies-a" };
const domainOf = (view, id) => view.domains.find((domain) => domain.domain_id === id);
const tableOf = (view, epoch) => domainOf(view, "bodies").epochs.find((item) => item.epoch_id === epoch).arrays;
// The sheet stated as tables (revision 2.0, step 5): its cells the population `cells`, its junctions `joins` (between two
// cells, the fifth with a seam), `bath-joins` (from the constant bath-0) and `node-joins` (to the constant node-0).
const COMPACT = { of: "junctions-compact", run: "junctions-a" };
const joinsOf = (view, id) => domainOf(view, id).epochs[0].arrays, facesOf = (view) => domainOf(view, "sheet-0-surface").epochs[0];
const withoutJunctions = (b) => {
  b.manifest((m) => (m.required_capabilities = m.required_capabilities.filter((name) => name !== "junctions@1")));
  b.view((v) => {
    v.required_capabilities = v.required_capabilities.filter((name) => name !== "junctions@1");
    for (const track of v.tracks) delete track.quantity?.directed;
  });
};
const POSE_OF_BODIES = { track_id: "bodies-poses", kind: "rigid_pose", population_id: "bodies", parent_frame_id: "world", stream_id: "steps", origin: { kind: "simulated", says: "Invented." }, segments: [] };
const membersOf = (view, id) => trackOf(view, id).quantity.members;
/** Another declared entity, for a track that is given two. */
const ANOTHER = { label: "Another", type: "example.body", instance_kind: "individual", lifetime: { birth_s: null, death_s: null } };
/**
 * A mask of ones for the first entry of a track on a domain's elements, of `places` places a row, in bytes added to the
 * end of its values' resource: declared as its values are (their rows, their element axis, their time bounds), and named
 * by the entry. With as many places as the values have, the package is sound.
 */
const maskAdded = (b, id, places) => {
  let named;
  b.view((v) => {
    const entry = trackOf(v, id).segments[0];
    named = entry.arrays.value;
    entry.arrays.validity = `${id}-valid`;
  });
  b.index((i) => {
    const d = i.arrays[named], [chunk] = d.chunks, file = b.data(path.basename(chunk.resource)), raw = readFileSync(file);
    const more = Buffer.concat([raw, Buffer.alloc(d.shape[0] * places, 1)]);
    writeFileSync(file, more);
    i.resources[chunk.resource] = { byte_length: more.length, sha256: digest(more) };
    // A mask gives no least and most (revision 2.0, step 4): the values' chunk's are not carried over to it.
    const { value_min: _min, value_max: _max, ...bounds } = chunk;
    i.arrays[`${id}-valid`] = { ...structuredClone(d), array_id: `${id}-valid`, dtype: "uint8", shape: [d.shape[0], places], axes: d.axes.slice(0, 2), index_maps: {}, chunks: [{ ...bounds, byte_offset: raw.length, byte_length: d.shape[0] * places }] };
  });
};
/** A junction's relationship of a kind (junction_from or junction_to). */
const endOf = (view, junction, kind) => view.relationships.find((relation) => relation.from === junction && relation.kind === kind);
/** A view that lists one member on its track `id`, and requires quantity_members@1 for it. */
const withMembers = (id) => (b) => b.view((v) => (v.required_capabilities.push("quantity_members@1"), (trackOf(v, id).quantity.members = [{ member_id: "m0", label: "First" }])));
/** The junctions' view with one only of what needs junctions@1 (`keep`: "relationships", "directed" or "segment"), and
 *  junctions@1 taken from what it requires. */
const onlyJunctions = (keep) => (b) => {
  dropped("junctions@1")(b);
  b.view((v) => {
    if (keep !== "relationships") v.relationships = v.relationships.filter((relation) => !NAMES.junction_kinds.includes(relation.kind));
    if (keep !== "directed") for (const track of v.tracks) delete track.quantity?.directed;
    if (keep !== "segment") {
      v.representations = v.representations.filter((shape) => shape.kind !== "segment");
      v.detail.rendering_representation = v.detail.rendering_representation.filter((entry) => entry.id !== "seam-drawn");
    }
  });
};
// Body models (revision 2.0, step 8; BODY_MODELS.md): the moving rod's model (foot mount) and the schematic mounts'
// (foot placed), each rod-0 drawn as a rod_bacterium, its five parts flagella, rod-level on the envelope and part-state
// on the filaments. What models a part (MODELLED_PARTS.md): the driven shaft's speed-rule and drive, and the comparisons'
// shaft-model in each run.
const ROD = { of: "moving-rod", run: "rates-1" }, PLACED = { of: "schematic-mounts", run: "rates-1" };
const modelOf = (view) => view.body_models[0];
const entryOf = (view, id) => view.detail.physical_approximation.find((entry) => entry.id === id);
/** A value written into a document as text where JSON.stringify cannot write it (a number too large for 64 bits). */
const asText = (file, text) => writeFileSync(file, readFileSync(file, "utf8").replace('"BIG"', text));
/** B1's rows: the exchange two-levels-exchange of the run taken, its entity_ids `ids` (undefined: left out), and its
 *  arrays over no places, each chunk of no bytes, so that they fit an exchange of no bodies. */
const unheldExchange = (ids) => (b) => {
  b.view((v) => {
    const track = v.tracks.find((item) => item.track_id === "two-levels-exchange");
    if (ids === undefined) delete track.entity_ids;
    else track.entity_ids = ids;
  });
  b.index((i) => {
    for (const [key, d] of Object.entries(i.arrays)) {
      if (!key.startsWith("two-levels-exchange-")) continue;
      d.shape[1] = 0;
      for (const chunk of d.chunks) Object.assign(chunk, { byte_offset: 0, byte_length: 0 }), delete chunk.value_min, delete chunk.value_max;
    }
  });
};
const BREACHES = [
  { ...TURNS, name: "a manifest of the first replay path", code: "manifest.format", make: (b) => b.manifest((m) => (m.format = "cells.experiment_package@1")) },
  // A package of revision 1.6 or 1.7 of this contract (its formats @2, its schema version 2.0.0), which a reader of
  // revision 2.0 no longer reads: refused by its format, in words (held below), and nothing more is read of it.
  { ...TURNS, name: "a manifest of an earlier revision of this contract", code: "manifest.format", make: (b) => b.manifest((m) => Object.assign(m, { format: "cells.experiment_package@2", schema_version: "2.0.0" })) },
  // The schema version of the major before (revision 2.0 writes 3.0.0, and reads 3.x.y).
  { ...TURNS, name: "a schema version of another major", code: "manifest.version", make: (b) => b.manifest((m) => (m.schema_version = "2.0.0")) },
  { ...TURNS, name: "a required capability the contract does not define", code: "capability.unknown", make: (b) => (b.manifest((m) => m.required_capabilities.push("made_up@1")), b.view((v) => v.required_capabilities.push("made_up@1"))) },
  // No capability is reserved since sheet_geometry@1 is defined: a defined name at a major the contract does not define is unknown.
  { ...TURNS, name: "a required capability at a major the contract does not define", code: "capability.unknown", make: (b) => (b.manifest((m) => m.required_capabilities.push("sheet_geometry@2")), b.view((v) => v.required_capabilities.push("sheet_geometry@2"))) },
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
  // The segment's times declared one row shorter (1,200 of the 1,201), their chunk made to fit: its last row's time is
  // then not the chunk's bound. That is all that is said: the track's 1,201 rows are not held to times that cannot be
  // read (rule 15), by either validator.
  { ...TURNS, name: "a segment's times one row shorter than its track's values", code: "chunk.time", make: (b) => b.index((i) => (Object.assign(i.arrays["shaft-time"], { shape: [1200] }), Object.assign(i.arrays["shaft-time"].chunks[0], { row_count: 1200, byte_length: 9600 }))) },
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
  { ...TURNS, name: "a frame that names no parent (the delta round's maker: the reader threw)", code: "frame.parent", make: (b) => b.view((v) => delete v.frames[0].parent_frame_id) },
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
  // A frame whose parent is null and the pose that drives it with none (the final pass): one parent missing, said as
  // such by both validators, and no second parent to differ from (the reader said frame.track too until it read an
  // absent parent as null, as the tools' validator does).
  { ...BODY, name: "a frame whose parent is null, driven by a pose that gives no parent", code: "frame.parent", also: ["track.field"], make: (b) => b.view((v) => ((v.frames.find((frame) => frame.pose_track_id === "body-pose").parent_frame_id = null), delete trackOf(v, "body-pose").parent_frame_id)) },
  { ...BODY, name: "a pose track that lists a frame it does not drive", code: "frame.track", make: (b) => b.view((v) => (trackOf(v, "body-pose").frame_ids = ["part-0-frame"])) },
  { ...BODY, name: "a pose track that does not list a frame for each of its entities", code: "track.field", make: (b) => b.view((v) => (trackOf(v, "body-pose").frame_ids = [])) },
  { ...BODY, name: "an orientation array whose component axis is not xyzw", code: "track.array", make: (b) => b.index((i) => Object.assign(i.arrays["body-orientation"], { axes: ["sample", "entity", "wxyz"], index_maps: { wxyz: ["w", "x", "y", "z"] } })) },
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
  // The curve's first material coordinates, 5 rows of 8 bytes, cut into chunks of 2 and 3 rows over the same bytes.
  { ...CURVE, name: "material coordinates in two chunks", code: "track.array", make: (b) => b.index((i) => { const [chunk] = i.arrays["material-s0"].chunks; i.arrays["material-s0"].chunks = [{ ...chunk, row_count: 2, byte_length: 16 }, { ...chunk, row_start: 2, row_count: 3, byte_offset: chunk.byte_offset + 16, byte_length: 24 }]; }) },
  { ...CURVE, name: "a static array with time bounds", code: "chunk.time", make: (b) => b.index((i) => Object.assign(i.arrays["material-s0"].chunks[0], { time_min_s: 0, time_max_s: 0.5 })) },
  // Row 0, point p0: the identity, its w made 1.001.
  { ...CURVE, name: "a material frame that is not a unit quaternion", code: "unit.norm", make: (b) => b.array("frames-s0", (q) => (q[3] *= 1.001)) },
  // Arrays on a domain's elements that the tools' validator once stopped on (main's D484, 8 December 2026: its B1, B2 and
  // B3). Each is refused by its one code, by both validators, and neither stops: an array over no elements; a mask of
  // another number of places than its values; a track on a domain's elements, with a mask, that names two entities. The
  // rows on a surface are further down.
  // B1. The frames of the first epoch over no points, [5, 0, 4], their point axis mapped to no ids: not the curve's five.
  { ...CURVE, name: "material frames over no points", code: "curve.material", make: (b) => b.index((i) => (Object.assign(i.arrays["frames-s0"], { shape: [5, 0, 4], index_maps: { ...i.arrays["frames-s0"].index_maps, point: [] } }), (i.arrays["frames-s0"].chunks[0].byte_length = 0))) },
  // B2. The mask of the second epoch's frames over its first four points, [5, 4] in 20 bytes, where the frames have nine.
  { ...CURVE, name: "a mask of material frames over fewer points than the frames", code: "curve.material", make: (b) => b.index((i) => (Object.assign(i.arrays["frames-valid-s1"], { shape: [5, 4], index_maps: { point: ["q0", "q1", "q2", "q3"] } }), (i.arrays["frames-valid-s1"].chunks[0].byte_length = 20))) },
  // B3. The frames, which have a mask in the second epoch, given a second declared entity: a track on a curve's points is of its curve's one.
  { ...CURVE, name: "material frames, with a mask, of two entities", code: "track.field", make: (b) => b.view((v) => (v.entities.push({ ...ANOTHER, id: "curve-1" }), (trackOf(v, "curve-0-frames").entity_ids = ["curve-0", "curve-1"]))) },
  { ...CURVE, name: "material frames of a curve that is not there", code: "track.field", make: (b) => b.view((v) => (trackOf(v, "curve-0-frames").curve_track_id = "another")) },
  { ...CURVE, name: "a reference arc length with no unit", code: "track.field", make: (b) => b.view((v) => delete trackOf(v, "curve-0-centerline").material.unit) },
  { ...CURVE, name: "a quantity on points and no curve_quantity@1", code: "capability.undeclared", make: (b) => [b.manifest, b.view].forEach((change) => change((d) => (d.required_capabilities = d.required_capabilities.filter((name) => name !== "curve_quantity@1")))) },
  { ...CURVE, name: "a tube whose curve track is another entity's", code: "representation.field", make: (b) => b.view((v) => (v.entities.push({ id: "curve-1", label: "Another curve", type: "example.curve", instance_kind: "individual", lifetime: { birth_s: null, death_s: null } }), (v.representations.find((shape) => shape.kind === "tube").entity_id = "curve-1"))) },
  // Surfaces (the sheet: seven six-sided cells, one epoch e0 of 24 vertices and 7 faces, offsets 0, 6, ..., 42). The rows
  // about what joins what change the arrays' bytes, and give the data file its new digest.
  { ...SHEET, name: "face offsets that do not start at 0", code: "surface.faces", make: (b) => b.array("e0-face-offsets", (o) => (o[0] = 1)) },
  { ...SHEET, name: "a face of two vertices", code: "surface.faces", make: (b) => b.array("e0-face-offsets", (o) => (o[1] = 2)) },
  { ...SHEET, name: "face offsets that end before the last face vertex", code: "surface.faces", make: (b) => b.array("e0-face-offsets", (o) => (o[7] = 41)) },
  { ...SHEET, name: "a face that names a vertex the epoch does not have", code: "surface.faces", make: (b) => b.array("e0-face-vertices", (f) => (f[0] = 24)) },
  { ...SHEET, name: "a face that names one vertex twice", code: "surface.faces", make: (b) => b.array("e0-face-vertices", (f) => (f[1] = f[0])) },
  // Cell 6's corner 5, (3, -2) + (1, -2) = (4, -4), is the last vertex named, v23, and no other cell has it: face 6's sixth
  // vertex (place 41 of face_vertices) made v1, which face 6 does not have, leaves v23 on no face.
  { ...SHEET, name: "a vertex that no face names", code: "surface.faces", make: (b) => b.array("e0-face-vertices", (f) => (f[41] = 1)) },
  // 10**12 vertices for 42 places of face_vertices: refused by a comparison, before anything is made of the number. Its
  // static vertices then have another number of rows than it, which the one fault cannot help breaking.
  { ...SHEET, name: "an epoch of a surface that declares 10**12 vertices and lists no ids", code: "surface.faces", also: ["surface.vertices"], make: (b) => b.view((v) => (Object.assign(epochOf(v), { vertex_count: 1e12 }), delete epochOf(v).vertex_ids)) },
  // The packager never cuts a static array (it writes each in one chunk, at any --target): a static array in two chunks
  // is refused. The face offsets' 8 rows of 4 bytes cut into two chunks of 4 rows each, over the same bytes.
  { ...SHEET, name: "a static array of a surface in two chunks", code: "surface.faces", make: (b) => b.index((i) => { const [chunk] = i.arrays["e0-face-offsets"].chunks; i.arrays["e0-face-offsets"].chunks = [{ ...chunk, row_count: 4, byte_length: 16 }, { ...chunk, row_start: 4, row_count: 4, byte_offset: chunk.byte_offset + 16, byte_length: 16 }]; }) },
  { ...SHEET, name: "face offsets that are not uint32", code: "surface.faces", make: (b) => b.index((i) => (i.arrays["e0-face-offsets"].dtype = "int32")) },
  { ...SHEET, name: "face vertices that are not declared", code: "surface.faces", make: (b) => b.view((v) => (epochOf(v).arrays.face_vertices = "another")) },
  { ...SHEET, name: "an epoch of a surface that gives no vertices", code: "surface.vertices", make: (b) => b.view((v) => delete epochOf(v).arrays.vertices) },
  { ...SHEET, name: "static vertices over another axis than the vertices", code: "surface.vertices", make: (b) => b.index((i) => (i.arrays["e0-vertices"].axes = ["point", "xyz"])) },
  { ...SHEET, name: "static vertices that are not numbers", code: "value.finite", make: (b) => b.array("e0-vertices", (x) => (x[4] = Number.NaN)) },
  { ...SHEET, name: "a face whose entity is not declared", code: "surface.entities", make: (b) => b.view((v) => (epochOf(v).face_entity_ids[3] = "cell-9")) },
  // The sheet's second epoch lists its faces as f0, f1, f2, f4, f5, f6, f7 and f8, each the number of its cell: f4 (cell 4)
  // given cell 3's id, f3, which the first epoch gave cell 3.
  { ...SHEET, name: "a later epoch that gives an earlier face's id to another entity", code: "surface.entities", make: (b) => b.view((v) => (epochOf(v, 1).face_ids[3] = "f3")) },
  { ...SHEET, name: "one entity for two faces", code: "surface.entities", make: (b) => b.view((v) => (epochOf(v).face_entity_ids[1] = "cell-0")) },
  { ...SHEET, name: "a surface's vertex ids with one twice", code: "domain.field", make: (b) => b.view((v) => (epochOf(v).vertex_ids[1] = "v0")) },
  { ...SHEET, name: "an epoch of a surface with no arrays", code: "domain.field", make: (b) => b.view((v) => delete epochOf(v).arrays) },
  { ...SHEET, name: "an epoch of a surface with no face", code: "domain.field", make: (b) => b.view((v) => Object.assign(epochOf(v), { face_count: 0, face_ids: [], face_entity_ids: [] })) },
  { ...SHEET, name: "an array named twice by one epoch", code: "array.shared", make: (b) => b.view((v) => (epochOf(v).arrays.face_vertices = "e0-face-offsets")) },
  { ...SHEET, name: "a static array of a surface with time bounds", code: "chunk.time", make: (b) => b.index((i) => Object.assign(i.arrays["e0-face-offsets"].chunks[0], { time_min_s: 0, time_max_s: 1 })) },
  { ...SHEET, name: "a surface and no sheet_geometry@1", code: "capability.undeclared", make: (b) => [b.manifest, b.view].forEach((change) => change((d) => (d.required_capabilities = d.required_capabilities.filter((name) => name !== "sheet_geometry@1")))) },
  { ...SHEET, name: "a surface's shape of another entity than its domain's", code: "representation.field", make: (b) => b.view((v) => (v.representations[0].entity_id = "cell-0")) },
  { ...SHEET, name: "a surface's shape whose domain is not declared", code: "representation.field", make: (b) => b.view((v) => (v.representations[0].domain_id = "another")) },
  // Values on a surface (the body's fan: one epoch e0 of 7 vertices and 6 faces; face-value on its faces, vertex-value on its vertices).
  { ...BODY_SURFACE, name: "a quantity on a surface's faces and no surface_quantity@1", code: "capability.undeclared", make: (b) => [b.manifest, b.view].forEach((change) => change((d) => (d.required_capabilities = d.required_capabilities.filter((name) => name !== "surface_quantity@1")))) },
  { ...BODY_SURFACE, name: "a quantity on a surface's faces in no epoch of its domain", code: "track.epoch", make: (b) => b.view((v) => (trackOf(v, "face-value").segments[0].topology_epoch = "e9")) },
  // The vertices' values read as a value on the faces: seven of them, where the epoch has six faces.
  { ...BODY_SURFACE, name: "a quantity on a surface's faces with another number of faces than its epoch", code: "track.epoch", make: (b) => (b.view((v) => (trackOf(v, "vertex-value").association = "face")), b.index((i) => (i.arrays["vertex-values"].axes = ["sample", "face"]))) },
  { ...BODY_SURFACE, name: "a quantity on a surface's faces whose face axis is mapped", code: "track.array", make: (b) => b.index((i) => (i.arrays["face-values"].index_maps = { face: ["a", "b", "c", "d", "e", "f"] })) },
  { ...BODY_SURFACE, name: "a quantity on a surface's faces over its vertices", code: "track.array", make: (b) => b.view((v) => (trackOf(v, "face-value").association = "vertex")) },
  { ...BODY_SURFACE, name: "a quantity on a surface's faces in a domain that is not declared", code: "track.field", make: (b) => b.view((v) => (trackOf(v, "face-value").domain_id = "another")) },
  { ...BODY_SURFACE, name: "a quantity on a surface's faces of another entity than its domain's", code: "track.field", make: (b) => b.view((v) => (v.entities.push({ id: "body-1", label: "Another body", type: "example.body", instance_kind: "individual", lifetime: { birth_s: null, death_s: null } }), (trackOf(v, "face-value").entity_ids = ["body-1"]))) },
  { ...BODY_SURFACE, name: "a quantity on a surface's faces that names no domain", code: "track.field", make: (b) => b.view((v) => delete trackOf(v, "face-value").domain_id) },
  { ...BODY_SURFACE, name: "a quantity on a surface's faces with no unit", code: "quantity.field", make: (b) => b.view((v) => delete trackOf(v, "face-value").quantity.unit) },
  // At 1/4 s (row 1) v2 is "rim", stored 0: stored 7 instead, which the categories do not name. Place 1 * 7 + 2.
  { ...BODY_SURFACE, name: "a stored category on a surface's vertices with no name", code: "quantity.category", make: (b) => b.array("vertex-state", (c) => (c[9] = 7)) },
  { ...BODY_SURFACE, name: "a mask of a quantity on a surface's faces that holds a 2", code: "mask.values", make: (b) => b.array("face-valid", (m) => (m[0] = 2)) },
  // The same three on a surface (main's D484, its B1 to B3; the rows on a curve are above).
  // B1. The value on the faces over no faces, [5, 0], its mask left over the epoch's six.
  { ...BODY_SURFACE, name: "a quantity on a surface's faces over no faces", code: "track.epoch", make: (b) => b.index((i) => (Object.assign(i.arrays["face-values"], { shape: [5, 0] }), (i.arrays["face-values"].chunks[0].byte_length = 0))) },
  // B2. The category on the epoch's seven vertices given a mask of ones of fewer places, of none and of more (with seven
  // the package is sound): no stored number is then lined up with a place of the mask that is not its own.
  ...[3, 0, 9].map((places) => ({ ...BODY_SURFACE, name: `a mask of ${places} places on a category of a surface's seven vertices`, code: "track.epoch", make: (b) => maskAdded(b, "vertex-state", places) })),
  // B3. The value on the faces, which has a mask, given a second declared entity: a track on a surface's faces is of its surface's one.
  { ...BODY_SURFACE, name: "a quantity on a surface's faces, with a mask, of two entities", code: "track.field", make: (b) => b.view((v) => (v.entities.push({ ...ANOTHER, id: "body-1" }), (trackOf(v, "face-value").entity_ids = ["body-0", "body-1"]))) },
  // A surface that moves (the growing body: its vertices on the track body-0-vertices, [sample, vertex, xyz], linear).
  // Both ways at once: the epoch's own static array as well, declared over the first sample's 7 vertices of the track's bytes.
  { ...GROWING, name: "an epoch of a surface with static vertices and a track of them", code: "surface.vertices", make: (b) => (b.index((i) => { const chunk = i.arrays["body-vertices-s0"].chunks[0]; i.arrays["e0-rest"] = { array_id: "e0-rest", dtype: "float64", byte_order: "little", order: "C", shape: [7, 3], axes: ["vertex", "xyz"], index_maps: { xyz: ["x", "y", "z"] }, chunks: [{ resource: chunk.resource, row_start: 0, row_count: 7, byte_offset: chunk.byte_offset, byte_length: 168 }] }; ownBytes(b, i, "e0-rest"); }), b.view((v) => (epochOf(v).arrays.vertices = "e0-rest"))) },
  { ...GROWING, name: "an epoch of a moving surface with no track of its vertices", code: "surface.vertices", make: (b) => b.view(withoutVertices) },
  // A second track of kind surface whose entry names e0 too, its vertices declared again over the first one's bytes (an
  // array of its own, so that nothing else is wrong): two ways of one epoch's vertices.
  { ...GROWING, name: "two tracks of kind surface whose entries name one epoch", code: "surface.vertices", make: (b) => (b.index((i) => { i.arrays["body-vertices-again"] = { ...structuredClone(i.arrays["body-vertices-s0"]), array_id: "body-vertices-again" }; ownBytes(b, i, "body-vertices-again"); }), b.view((v) => v.tracks.push({ ...structuredClone(trackOf(v, "body-0-vertices")), track_id: "body-0-vertices-again", segments: [{ ...structuredClone(trackOf(v, "body-0-vertices").segments[0]), arrays: { vertices: "body-vertices-again" } }] }))) },
  { ...GROWING, name: "a surface's vertices interpolated as quaternions", code: "track.interpolation", make: (b) => b.view((v) => (trackOf(v, "body-0-vertices").segments[0].interpolation.vertices = "slerp")) },
  { ...GROWING, name: "a surface's moving vertices whose vertex axis is mapped", code: "track.array", make: (b) => b.index((i) => (i.arrays["body-vertices-s0"].index_maps.vertex = ["v0", "v1", "v2", "v3", "v4", "v5", "v6"])) },
  // A new epoch. The sheet's epochs are e0 to 0.5 s and e1 from it; the growing body's too, its stream cut there.
  { ...SHEET, name: "an epoch that starts one step of a 64-bit number after the one before it ends", code: "domain.field", make: (b) => b.view((v) => (epochOf(v, 1).start_s = 0.5 + 2 ** -53)) },
  { ...SHEET, name: "a face whose entity is not alive throughout its epoch", code: "surface.entities", make: (b) => b.view((v) => (epochOf(v, 1).face_entity_ids[6] = "cell-3")) },
  // The growing body's first epoch made to end at 0.25 s: its first segment, 0 to 0.5 s, runs past it.
  { ...GROWING, name: "a surface's segment that crosses the end of its epoch", code: "track.epoch", make: (b) => b.view((v) => (Object.assign(epochOf(v, 0), { end_s: 0.25 }), Object.assign(epochOf(v, 1), { start_s: 0.25 }))) },
  { ...GROWING, name: "a quantity on a surface's faces whose later segment names the earlier epoch", code: "track.epoch", make: (b) => b.view((v) => (trackOf(v, "face-value").segments[1].topology_epoch = "e0")) },
  { ...GROWING, name: "a surface's moving vertices of another entity than its domain's", code: "track.field", make: (b) => b.view((v) => (v.entities.push({ id: "body-1", label: "Another body", type: "example.body", instance_kind: "individual", lifetime: { birth_s: null, death_s: null } }), (trackOf(v, "body-0-vertices").entity_ids = ["body-1"]))) },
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
  // Forms: for each, a dimension missing, one of 0 or below, and one of the wrong type.
  { ...FORMS, name: "an ellipsoid with no radii", code: "representation.field", make: (b) => b.view((v) => delete shapeOf(v, "body-shape").radii) },
  { ...FORMS, name: "an ellipsoid with a radius of 0", code: "representation.field", make: (b) => b.view((v) => (shapeOf(v, "body-shape").radii[1] = 0)) },
  { ...FORMS, name: "an ellipsoid whose radii are one number", code: "representation.field", make: (b) => b.view((v) => (shapeOf(v, "body-shape").radii = 6)) },
  { ...FORMS, name: "a box with no size", code: "representation.field", make: (b) => b.view((v) => delete shapeOf(v, "core-shape").size) },
  { ...FORMS, name: "a box with a size below 0", code: "representation.field", make: (b) => b.view((v) => (shapeOf(v, "core-shape").size[1] = -2)) },
  { ...FORMS, name: "a box whose size is an object", code: "representation.field", make: (b) => b.view((v) => (shapeOf(v, "core-shape").size = { x: 2, y: 2, z: 2 })) },
  { ...FORMS, name: "a cylinder with no radius", code: "representation.field", make: (b) => b.view((v) => delete shapeOf(v, "collar-shape").radius) },
  { ...FORMS, name: "a cylinder of length 0", code: "representation.field", make: (b) => b.view((v) => (shapeOf(v, "collar-shape").length = 0)) },
  { ...FORMS, name: "a cylinder whose axis is a word", code: "representation.field", make: (b) => b.view((v) => (shapeOf(v, "collar-shape").axis = "z")) },
  { ...FORMS, name: "a cone with no axis", code: "representation.field", make: (b) => b.view((v) => delete shapeOf(v, "tip-shape").axis) },
  { ...FORMS, name: "a cone of a length below 0", code: "representation.field", make: (b) => b.view((v) => (shapeOf(v, "tip-shape").length = -3)) },
  { ...FORMS, name: "a cone whose radius is a string", code: "representation.field", make: (b) => b.view((v) => (shapeOf(v, "tip-shape").radius = "1")) },
  { ...FORMS, name: "a ring with no tube radius", code: "representation.field", make: (b) => b.view((v) => delete shapeOf(v, "wheel-shape").tube_radius) },
  { ...FORMS, name: "a ring of a radius below 0", code: "representation.field", make: (b) => b.view((v) => (shapeOf(v, "wheel-shape").radius = -2)) },
  { ...FORMS, name: "a ring whose tube radius is true", code: "representation.field", make: (b) => b.view((v) => (shapeOf(v, "wheel-shape").tube_radius = true)) },
  { ...FORMS, name: "a helix with no start", code: "representation.field", make: (b) => b.view((v) => delete shapeOf(v, "filament-shape").start) },
  { ...FORMS, name: "a helix of pitch 0", code: "representation.field", make: (b) => b.view((v) => (shapeOf(v, "filament-shape").pitch = 0)) },
  { ...FORMS, name: "a helix whose length is a string", code: "representation.field", make: (b) => b.view((v) => (shapeOf(v, "filament-shape").length = "4")) },
  // The rules across a form's dimensions, and its words. The wheel's radius is 2; the filament's 0.5, along +z.
  { ...FORMS, name: "a ring whose tube is as thick as its radius", code: "representation.field", make: (b) => b.view((v) => (shapeOf(v, "wheel-shape").tube_radius = 2)) },
  { ...FORMS, name: "a helix whose tube is thicker than its radius", code: "representation.field", make: (b) => b.view((v) => (shapeOf(v, "filament-shape").tube_radius = 0.75)) },
  // A unit vector each time: the start along the axis, and the start 1e-8 off a right angle (its norm within 1e-9 of 1).
  { ...FORMS, name: "a helix whose start lies along its axis", code: "representation.field", make: (b) => b.view((v) => (shapeOf(v, "filament-shape").start = [0, 0, 1])) },
  { ...FORMS, name: "a helix whose start is 1e-8 off a right angle to its axis", code: "representation.field", make: (b) => b.view((v) => (shapeOf(v, "filament-shape").start = [1, 0, 1e-8])) },
  { ...FORMS, name: "a helix of another hand", code: "representation.field", make: (b) => b.view((v) => (shapeOf(v, "filament-shape").hand = "clockwise")) },
  // A unit vector's norm is rule 7's; a helix whose start is not a unit is not held to a right angle.
  { ...FORMS, name: "a cylinder whose axis is not a unit vector", code: "unit.norm", make: (b) => b.view((v) => (shapeOf(v, "collar-shape").axis = [0, 0, 1.001])) },
  { ...FORMS, name: "a helix whose start is not a unit vector", code: "unit.norm", make: (b) => b.view((v) => (shapeOf(v, "filament-shape").start = [2, 0, 0])) },
  // see_through: true or false, on a shape with an inside. Many turns' shaft-mark is a marker.
  { ...TURNS, name: "see_through on a marker", code: "representation.field", make: (b) => (b.manifest((m) => m.required_capabilities.push("shape_forms@1")), b.view((v) => (v.required_capabilities.push("shape_forms@1"), (v.representations[2].see_through = true)))) },
  { ...FORMS, name: "see_through as a number", code: "representation.field", make: (b) => b.view((v) => (shapeOf(v, "body-shape").see_through = 1)) },
  // The capabilities: a form alone (many turns' shaft drawn as a cylinder), and see_through alone (on its body's sphere).
  { ...TURNS, name: "a cylinder and no shape_forms@1", code: "capability.undeclared", make: (b) => b.view((v) => (v.representations[1].kind = "cylinder")) },
  { ...TURNS, name: "see_through on a sphere and no shape_forms@1", code: "capability.undeclared", make: (b) => b.view((v) => (v.representations[0].see_through = true)) },
  // The capability of camera presets is not the contract's (they left the run's view on 7 December 2026): a package and
  // a run that require it are refused by its name.
  { ...FORMS, name: "camera_presets@1 required", code: "capability.unknown", make: (b) => [b.manifest, b.view].forEach((change) => change((d) => d.required_capabilities.push("camera_presets@1"))) },
  // Members (quantity_members@1). Two-clocks' slow-vector is a vector and its slow-state a category.
  { ...JOINED, name: "a quantity whose list of members is empty", code: "quantity.field", make: (b) => b.view((v) => (trackOf(v, "cell-amount").quantity.members = [])) },
  { ...JOINED, name: "a quantity whose members give one id twice", code: "quantity.field", make: (b) => b.view((v) => (membersOf(v, "cell-amount")[2].member_id = "m0")) },
  { ...JOINED, name: "a member whose label is no words", code: "quantity.field", make: (b) => b.view((v) => (membersOf(v, "cell-amount")[1].label = " ")) },
  { ...CLOCKS, name: "members on a vector", code: "quantity.field", make: withMembers("slow-vector") },
  { ...CLOCKS, name: "members on a category", code: "quantity.field", make: withMembers("slow-state") },
  // The cells' amounts are [sample, entity, member] over three members, the body's [sample, face, member] over two: one
  // member less listed is another length.
  { ...JOINED, name: "a quantity's member axis of another length than its members", code: "track.array", make: (b) => b.view((v) => membersOf(v, "cell-amount").pop()) },
  { ...FLAT_BODY, name: "a quantity on a surface's faces whose member axis is of another length than its members", code: "track.array", make: (b) => b.view((v) => membersOf(v, "face-amount").pop()) },
  { ...JOINED, name: "a quantity's member axis mapped to ids", code: "track.array", make: (b) => b.index((i) => (i.arrays["cell-amount-values"].index_maps.member = ["m0", "m1", "m2"])) },
  { ...JOINED, name: "members and no quantity_members@1", code: "capability.undeclared", make: dropped("quantity_members@1") },
  { ...FLAT_BODY, name: "members on a surface's faces and no quantity_members@1", code: "capability.undeclared", make: dropped("quantity_members@1") },
  // Junctions (junctions@1).
  { ...JOINED, name: "a junction with one end only", code: "junction.ends", make: (b) => b.view((v) => (v.relationships = v.relationships.filter((relation) => relation !== endOf(v, "j-0-1", "junction_to")))) },
  { ...JOINED, name: "a junction with two relationships of the kind junction_from", code: "junction.ends", make: (b) => b.view((v) => (endOf(v, "j-0-1", "junction_to").kind = "junction_from")) },
  { ...JOINED, name: "a junction whose two relationships hold over other intervals", code: "junction.ends", make: (b) => b.view((v) => (endOf(v, "j-0-1", "junction_to").intervals = [{ start_s: 0.25, end_s: null }])) },
  { ...JOINED, name: "a junction whose two ends are one entity", code: "junction.ends", make: (b) => b.view((v) => (endOf(v, "j-0-1", "junction_to").to = "cell-0")) },
  { ...JOINED, name: "a junction one of whose ends is itself", code: "junction.ends", make: (b) => b.view((v) => (endOf(v, "j-0-1", "junction_to").to = "j-0-1")) },
  // An end that is not declared is said as any relationship's, and the junction is not held on.
  { ...JOINED, name: "a junction whose end is not declared", code: "relationship.field", make: (b) => b.view((v) => (endOf(v, "j-0-1", "junction_to").to = "cell-9")) },
  { ...JOINED, name: "a quantity signed in another way", code: "quantity.field", make: (b) => b.view((v) => (trackOf(v, "junction-flow").quantity.directed = "both_ways")) },
  { ...JOINED, name: "a quantity signed on a track whose entity is no junction", code: "quantity.field", make: (b) => b.view((v) => (trackOf(v, "node-content").quantity.directed = "from_to")) },
  { ...JOINED, name: "a segment whose two ends are one place", code: "representation.field", make: (b) => b.view((v) => (shapeOf(v, "j-0-3-seam").ends[1] = [...shapeOf(v, "j-0-3-seam").ends[0]])) },
  { ...JOINED, name: "a segment with a position", code: "representation.field", make: (b) => b.view((v) => (shapeOf(v, "j-0-3-seam").position = [2, 2, 0.5])) },
  // What a reader of revision 1.6 would pass over requires its capability wherever it is there: each alone (members
  // above). A quantity signed with no junction left is no junction's: said so too.
  { ...JOINED, name: "relationships of a junction's kinds and no junctions@1", code: "capability.undeclared", make: onlyJunctions("relationships") },
  { ...JOINED, name: "a quantity signed and no junctions@1", code: "capability.undeclared", also: ["quantity.field"], make: onlyJunctions("directed") },
  { ...JOINED, name: "a segment and no junctions@1", code: "capability.undeclared", make: onlyJunctions("segment") },
  // A flat surface: the cells' vertices lie at z = 0.5, static, and the body's at z = -1, sampled (its v3 at 1 s, masked,
  // is stored at z = 0 and holds nothing). One vertex one step of a 64-bit number off its height in each: the sheet's
  // v4 (row 4), the body's v2 at 1/4 s (row 1 of 7 vertices).
  { ...JOINED, name: "a flat sheet with one static vertex one step of a 64-bit number off its height", code: "surface.vertices", make: (b) => b.array("e0-vertices", (v) => (v[3 * 4 + 2] = 0.5 + 2 ** -53)) },
  { ...FLAT_BODY, name: "a flat body with one sampled vertex one step of a 64-bit number off its height", code: "surface.vertices", make: (b) => b.array("body-vertices", (v) => (v[(1 * 7 + 2) * 3 + 2] = -1 - 2 ** -52)) },
  { ...JOINED, name: "a surface that says whether it is flat in another word", code: "domain.field", make: (b) => b.view((v) => (v.domains[0].flat = "yes")) },
  // A sign has a meaning on numbers (a quantity of members' too: junction-member-flow is sound), none on a category or a
  // vector of junctions (junctions-a's junction-state and junction-heading).
  { ...JOINED, name: "a quantity signed on a vector of junctions", code: "quantity.field", make: (b) => b.view((v) => (trackOf(v, "junction-heading").quantity.directed = "to_minus_from")) },
  { ...JOINED, name: "a quantity signed on a category of junctions", code: "quantity.field", make: (b) => b.view((v) => (trackOf(v, "junction-state").quantity.directed = "from_to")) },
  // Flat over epochs (flat-epochs, flat-a): the body's square at z = 0.25 at rest in e0 and e1, moving in e2. The second
  // epoch at another height than the first, and the moving one at another than those at rest; and the plate, at two
  // heights, sound only because it says it is not flat.
  { ...FLAT_EPOCHS, name: "a flat surface whose second epoch lies at another height than its first", code: "surface.vertices", make: (b) => b.array("body-e1-vertices", (v) => [2, 5, 8, 11].forEach((k) => (v[k] = 0.75))) },
  { ...FLAT_EPOCHS, name: "a flat surface whose moving epoch lies at another height than its epochs at rest", code: "surface.vertices", make: (b) => b.array("body-vertices-s2", (v) => v.forEach((_, k) => k % 3 === 2 && (v[k] = 0.5))) },
  { ...FLAT_EPOCHS, name: "a surface at two heights that says it is flat", code: "surface.vertices", make: (b) => b.view((v) => (v.domains[1].flat = true)) },
  // Members on a surface's vertices and on a curve's points, two each: one less listed is another length.
  { ...FLAT_EPOCHS, name: "a quantity on a surface's vertices whose member axis is of another length than its members", code: "track.array", make: (b) => b.view((v) => membersOf(v, "vertex-amount").pop()) },
  { ...FLAT_EPOCHS, name: "a quantity on a curve's points whose member axis is of another length than its members", code: "track.array", make: (b) => b.view((v) => membersOf(v, "filament-amount").pop()) },
  // Parameters and comparisons (revision 2.0, step 2: docs/spatial_replay_v2/COMPARISONS.md). The comparisons fixture: runs
  // as-set-0 and as-set-1 (the case as-set, its two repeats), drag-doubled, setting-held and with-inertia; the refused pick
  // drag-quadrupled; the parameters drag, model (words) and setting_held (true or false); the comparisons
  // held-against-changed (a control), across-drag (a sweep over the drag, aligned at the setting's change) and two-models.
  // Both lists are required in the manifest, and with no list of parameters a run's are all undeclared.
  { ...TURNS, name: "a manifest with no comparisons", code: "manifest.field", make: (b) => b.manifest((m) => delete m.comparisons) },
  { ...TURNS, name: "a manifest whose parameters are not a list", code: "manifest.field", also: ["run.parameters"], make: (b) => b.manifest((m) => (m.parameters = {})) },
  { ...COMPARED, name: "a run's parameter that the manifest does not declare", code: "run.parameters", make: (b) => b.manifest((m) => (m.runs[2].parameters.mass = 2)) },
  { ...COMPARED, name: "a run with no parameters", code: "run.parameters", make: (b) => b.manifest((m) => delete m.runs[4].parameters) },
  { ...REFUSED, name: "a refused pick with no parameters", code: "run.parameters", make: (b) => b.manifest((m) => delete m.refused[0].parameters) },
  { ...COMPARED, name: "a parameter's value that is a list", code: "run.parameters", make: (b) => b.manifest((m) => (m.runs[4].parameters.model = ["no inertia"])) },
  { ...COMPARED, name: "a replicate that is true", code: "run.parameters", make: (b) => b.manifest((m) => (m.runs[0].replicate = true)) },
  { ...COMPARED, name: "a repeat that gives no replicate", code: "run.parameters", make: (b) => b.manifest((m) => delete m.runs[1].replicate) },
  { ...COMPARED, name: "one replicate twice in a case", code: "run.parameters", make: (b) => b.manifest((m) => (m.runs[1].replicate = 0)) },
  { ...COMPARED, name: "two repeats of a case that give other parameters", code: "run.parameters", make: (b) => b.manifest((m) => (m.runs[1].parameters.drag = 0.3)) },
  { ...COMPARED, name: "a parameter of words whose unit is not 1", code: "run.parameters", make: (b) => b.manifest((m) => (m.parameters[1].unit = "s")) },
  // A number of JSON too large for a 64-bit number, written as text (the manifest is in no run's documents): value.finite,
  // as answer 14 names it.
  { ...COMPARED, name: "a parameter's number that is not finite", code: "value.finite", stamp: false, make: (b) => (b.manifest((m) => (m.runs[3].parameters.drag = "BIG")), writeFileSync(b.manifestFile(), readFileSync(b.manifestFile(), "utf8").replace('"BIG"', "1e400"))) },
  { ...COMPARED, name: "a comparison of a kind that is not in the table", code: "comparison.field", make: (b) => b.manifest((m) => (m.comparisons[2].kind = "pairing")) },
  { ...COMPARED, name: "two comparisons with one id", code: "comparison.field", make: (b) => b.manifest((m) => (m.comparisons[2].comparison_id = "across-drag")) },
  { ...COMPARED, name: "a sweep that gives a control's field", code: "comparison.field", make: (b) => b.manifest((m) => (m.comparisons[1].control = "as-set")) },
  { ...COMPARED, name: "same_world in words", code: "comparison.field", make: (b) => b.manifest((m) => (m.comparisons[0].same_world = "yes")) },
  { ...COMPARED, name: "models that do not say what they were given alike", code: "comparison.field", make: (b) => b.manifest((m) => delete m.comparisons[2].same) },
  // Aligned at the second change of the setting: each run of as-set and drag-doubled has one; the refused pick, none, and is not held to it.
  { ...COMPARED, name: "an alignment at an event a run does not have", code: "comparison.field", make: (b) => b.manifest((m) => (m.comparisons[1].aligned_at.n = 1)) },
  { ...COMPARED, name: "a comparison of a case that no run and no pick has", code: "comparison.case", make: (b) => b.manifest((m) => m.comparisons[1].cases.push("nowhere")) },
  { ...COMPARED, name: "a comparison of one case", code: "comparison.case", make: (b) => b.manifest((m) => (m.comparisons[2].cases = ["as-set"], delete m.comparisons[2].pairs)) },
  { ...COMPARED, name: "a control that is not one of its cases", code: "comparison.case", make: (b) => b.manifest((m) => (m.comparisons[0].control = "drag-doubled")) },
  { ...COMPARED, name: "a case of a control with no change", code: "comparison.change", make: (b) => b.manifest((m) => (m.comparisons[0].changes = [])) },
  { ...COMPARED, name: "a change that names an event its case's runs do not have", code: "comparison.change", make: (b) => b.manifest((m) => (m.comparisons[0].changes[0].event_ids = ["another"])) },
  { ...COMPARED, name: "a change that names a track its case's runs do not have", code: "comparison.change", make: (b) => b.manifest((m) => (m.comparisons[0].changes[0].track_ids = ["another"])) },
  // Answer 15: a case that is a refused pick alone gives its value of a change's parameter in its pick's parameters; here
  // the same as its control's.
  { ...COMPARED, name: "a change of a case of a refused pick alone whose parameter its control gives alike", code: "comparison.change", make: (b) => b.manifest((m) => m.comparisons.push({ comparison_id: "quadrupled", kind: "control", label: "Four times the drag", says: "The same schedule at four times the drag.", cases: ["as-set", "drag-quadrupled"], control: "as-set", changes: [{ case_id: "drag-quadrupled", says: "Four times the drag.", parameter_id: "model" }] })) },
  { ...COMPARED, name: "two cases of a sweep at one point", code: "comparison.sweep", make: (b) => b.manifest((m) => (m.runs[2].parameters.drag = 0.25)) },
  // The sweep over setting_held, which drag-doubled is given as true and the other two cases as false: none is a number.
  { ...COMPARED, name: "true or false as a sweep's number", code: "comparison.sweep", make: (b) => b.manifest((m) => ((m.comparisons[1].parameter_ids = ["setting_held"]), (m.runs[2].parameters.setting_held = true))) },
  { ...COMPARED, name: "a sweep over a parameter that is not declared", code: "comparison.sweep", make: (b) => b.manifest((m) => (m.comparisons[1].parameter_ids = ["mass"])) },
  { ...COMPARED, name: "a pair of a track that a run of its case does not declare", code: "comparison.pair", make: (b) => b.manifest((m) => (m.comparisons[2].pairs.tracks[0]["with-inertia"] = "speed")) },
  { ...COMPARED_INERTIA, name: "paired quantities of two units", code: "comparison.pair", make: (b) => b.view((v) => (trackOf(v, "spin").quantity.unit = "rad/min")) },
  { ...COMPARED, name: "pairs of a kind that is neither tracks nor entities", code: "comparison.pair", make: (b) => b.manifest((m) => (m.comparisons[2].pairs = { shapes: [] })) },
  // A field given by a rule (revision 2.0, step 3: docs/spatial_replay_v2/FIELDS.md). The fixture field-rule: in the run
  // rising the field `level` of the entity `medium`, in the world, its quantity in "1", has the epoch `gradient` (0 to
  // 0.5 s: a gradient in a box) and the epoch `step` (from 0.5 s: a step everywhere); in the run level, the one epoch
  // `level` (a uniform level everywhere). The bodies' track level-met is sampled_from it, in "1". Every view has fields.
  { ...TURNS, name: "a view with no fields", code: "view.field", make: (b) => b.view((v) => delete v.fields) },
  { ...TURNS, name: "fields that are not a list", code: "view.field", make: (b) => b.view((v) => (v.fields = {})) },
  { ...RISING, name: "a field given by a rule and no field_rule@1", code: "capability.undeclared", make: dropped("field_rule@1") },
  { ...RISING, name: "two fields with one id", code: "field.field", make: (b) => b.view((v) => v.fields.push(structuredClone(v.fields[0]))) },
  { ...RISING, name: "a field whose entity is not declared", code: "field.field", make: (b) => b.view((v) => (v.fields[0].entity_id = "nowhere")) },
  { ...RISING, name: "a field in a frame that is not declared", code: "field.field", make: (b) => b.view((v) => (v.fields[0].frame_id = "nowhere")) },
  { ...RISING, name: "a field with no label", code: "field.field", make: (b) => b.view((v) => delete v.fields[0].label) },
  // The field's quantity is held by the code that holds a quantity track's: what is wrong with the object stays quantity.field.
  { ...RISING, name: "a field's quantity with no unit", code: "quantity.field", make: (b) => b.view((v) => delete v.fields[0].quantity.unit) },
  // What a field given by a rule does not give (the lane's choice): one number at a place, in its quantity's unit.
  { ...RISING, name: "a field's quantity that is a vector", code: "field.field", make: (b) => b.view((v) => Object.assign(v.fields[0].quantity, { components: ["x", "y", "z"], basis_frame_id: "world" })) },
  { ...RISING, name: "a field's quantity of a category", code: "field.field", make: (b) => b.view((v) => Object.assign(v.fields[0].quantity, { role: "categorical", categories: { 1: "low", 3: "high" } })) },
  { ...RISING, name: "a field's quantity with members", code: "field.field", make: (b) => b.view((v) => (v.fields[0].quantity.members = [{ member_id: "m0", label: "First" }])) },
  { ...RISING, name: "a field's quantity that is itself sampled_from a field", code: "field.field", make: (b) => b.view((v) => (v.fields[0].quantity.sampled_from = { field_id: "level" })) },
  // Epochs held as a domain's are, each giving exactly one of rule and grid (answers 1 and 3); a grid is a later step's.
  { ...RISING, name: "a field with no epochs", code: "field.epoch", make: (b) => b.view((v) => (v.fields[0].epochs = [])) },
  { ...RISING, name: "a field's epochs that do not meet", code: "field.epoch", make: (b) => b.view((v) => (v.fields[0].epochs[1].start_s = 0.625)) },
  { ...RISING, name: "a field's epoch that ends after the run", code: "field.epoch", make: (b) => b.view((v) => (v.fields[0].epochs[1].end_s = 2)) },
  { ...RISING, name: "two epochs of a field with one id", code: "field.epoch", make: (b) => b.view((v) => (v.fields[0].epochs[1].epoch_id = "gradient")) },
  // Since revision 2.0's step 6 a grid is read and needs field_grid@1: the run requires it here, so that the one fault is the epoch's.
  { ...RISING, name: "an epoch with both rule and grid", code: "field.epoch", make: (b) => b.view((v) => ((v.fields[0].epochs[1].grid = { shape: [2, 2, 2] }), v.required_capabilities.push("field_grid@1"))) },
  { ...RISING, name: "an epoch with neither rule nor grid", code: "field.epoch", make: (b) => b.view((v) => delete v.fields[0].epochs[1].rule) },
  // Refused by name until revision 2.0's step 6; now read: a sound grid whose run does not require field_grid@1.
  { ...RISING, name: "an epoch given on a grid", code: "capability.undeclared", make: (b) => b.view((v) => { const epoch = v.fields[0].epochs[1]; epoch.grid = { shape: [2, 2, 2], low: [0, 0, 0], spacing: [1, 1, 1], values_at: "cell" }; delete epoch.rule; }) },
  // A rule: a form of the table with its fields and no other form's; a region of a known kind; every number finite
  // (value.finite), a normal of unit norm (unit.norm), and its origin (origin.kind).
  { ...RISING, name: "a rule that is not an object", code: "field.rule", make: (b) => b.view((v) => (v.fields[0].epochs[1].rule = "step")) },
  { ...RISING, name: "a rule of a form not in the table", code: "field.rule", make: (b) => b.view((v) => (v.fields[0].epochs[0].rule.form = "exponential")) },
  { ...LEVEL_RUN, name: "a uniform rule that gives a field of another form", code: "field.rule", make: (b) => b.view((v) => (v.fields[0].epochs[0].rule.at = [0, 0, 0])) },
  { ...RISING, name: "a gradient of two numbers", code: "field.rule", make: (b) => b.view((v) => v.fields[0].epochs[0].rule.gradient.pop()) },
  { ...RISING, name: "a step with no value above", code: "field.rule", make: (b) => b.view((v) => delete v.fields[0].epochs[1].rule.above) },
  { ...RISING, name: "a step whose normal is not a unit vector", code: "unit.norm", make: (b) => b.view((v) => (v.fields[0].epochs[1].rule.normal = [0.6, 0.6, 0])) },
  // A number of JSON too large for a 64-bit number, written as text: value.finite, as answer 3 names it, and nothing more.
  { ...RISING, name: "a rule's number that is not finite", code: "value.finite", make: (b) => (b.view((v) => (v.fields[0].epochs[0].rule.value = "BIG")), writeFileSync(b.viewFile(), readFileSync(b.viewFile(), "utf8").replace('"BIG"', "1e400"))) },
  { ...RISING, name: "a box's corner of a number that is not finite", code: "value.finite", make: (b) => (b.view((v) => (v.fields[0].epochs[0].rule.region.low[0] = "BIG")), writeFileSync(b.viewFile(), readFileSync(b.viewFile(), "utf8").replace('"BIG"', "-1e400"))) },
  { ...RISING, name: "a box whose low is not below its high", code: "field.rule", make: (b) => b.view((v) => (v.fields[0].epochs[0].rule.region.low[2] = 16)) },
  { ...RISING, name: "a box with no high", code: "field.rule", make: (b) => b.view((v) => delete v.fields[0].epochs[0].rule.region.high) },
  { ...RISING, name: "a region of a kind not known", code: "field.rule", make: (b) => b.view((v) => (v.fields[0].epochs[1].rule.region.kind = "sphere")) },
  { ...RISING, name: "a region everywhere that gives a box's corner", code: "field.rule", make: (b) => b.view((v) => (v.fields[0].epochs[1].rule.region.low = [0, 0, 0])) },
  { ...RISING, name: "a rule whose origin is not one of the six", code: "origin.kind", make: (b) => b.view((v) => (v.fields[0].epochs[1].rule.origin.kind = "made_up")) },
  // A quantity's sampled_from names a declared field of the same unit, word for word, on one number for each entity.
  { ...RISING, name: "a quantity sampled_from a field the run does not declare", code: "field.field", make: (b) => b.view((v) => (trackOf(v, "level-met").quantity.sampled_from.field_id = "nowhere")) },
  { ...RISING, name: "a quantity sampled_from that is no object", code: "field.field", make: (b) => b.view((v) => (trackOf(v, "level-met").quantity.sampled_from = "level")) },
  { ...RISING, name: "a quantity sampled_from a field of another unit", code: "field.field", make: (b) => b.view((v) => (trackOf(v, "level-met").quantity.unit = "1/nm")) },
  { ...RISING, name: "a quantity with members sampled_from a field", code: "field.field", also: ["capability.undeclared", "track.array"], make: (b) => b.view((v) => (trackOf(v, "level-met").quantity.members = [{ member_id: "m0", label: "First" }])) },
  // Revision 2.0, step 4: storage (docs/spatial_replay_v2/FIELDS.md, "Storage"; POPULATIONS.md, answer 12).
  // Each chunk's least and most: on an array a scale is read from (a quantity's values that are numbers), both or neither,
  // the least and the most of the values read, compared as numbers; on any other array a place names, neither. The driven
  // shaft's work in its first segment runs from 0 to 8192; its speed there is 64, its last row masked and storing 0; the
  // gaps' ramp is read where its mask is 1; the junctions' amounts in each cell, three members, run from 0 to 13 together,
  // and the first member's alone from 0.625 to 4.
  { ...SHAFT, name: "a chunk whose least is above the least of its values read", code: "chunk.range", make: (b) => b.index((i) => (i.arrays["work-s0"].chunks[0].value_min = Number.MIN_VALUE)) },
  { ...SHAFT, name: "a chunk whose most is below the most of its values read", code: "chunk.range", make: (b) => b.index((i) => (i.arrays["work-s0"].chunks[0].value_max = 8191)) },
  { ...SHAFT, name: "a chunk that gives its least alone", code: "chunk.range", make: (b) => b.index((i) => delete i.arrays["work-s0"].chunks[0].value_max) },
  { ...SHAFT, name: "a chunk that gives its most alone", code: "chunk.range", make: (b) => b.index((i) => delete i.arrays["work-s0"].chunks[0].value_min) },
  { ...SHAFT, name: "a chunk whose least is words", code: "chunk.range", make: (b) => b.index((i) => (i.arrays["work-s0"].chunks[0].value_min = "0")) },
  { ...SHAFT, name: "a chunk with values read that gives no least and most", code: "chunk.range", make: (b) => b.index((i) => (delete i.arrays["speed-s0"].chunks[0].value_min, delete i.arrays["speed-s0"].chunks[0].value_max)) },
  { ...SHAFT, name: "a chunk whose least counts the 0 its masked row stores", code: "chunk.range", make: (b) => b.index((i) => (i.arrays["speed-s0"].chunks[0].value_min = 0)) },
  { ...MASKED, name: "a least and a most on a chunk none of whose values is read", code: "chunk.range", make: (b) => b.array("ramp-valid", (m) => m.fill(0)) },
  { ...JOINED, name: "a least and a most of one member, where a chunk's pair is over all its members", code: "chunk.range", make: (b) => b.index((i) => Object.assign(i.arrays["cell-amount-values"].chunks[0], { value_min: 0.625, value_max: 4 })) },
  // Of 32-bit values, the 32-bit numbers read: the 64-bit 819.2 is not the most of the work kept in 32 bits.
  { of: "driven-shaft-float32", run: "drag-1", name: "a 32-bit chunk whose most is the 64-bit number, not the 32-bit one read", code: "chunk.range", make: (b) => b.index((i) => (i.arrays["work-s0"].chunks[0].value_max = 819.2)) },
  // A value that is not a number, under a mask of 0 (the speed's left-limit row) or of 1, is value.finite alone: the array
  // is not read on, so no least or most is compared with it.
  { ...SHAFT, name: "a NaN under a mask of 0 in an array a scale is read from", code: "value.finite", make: (b) => b.array("speed-s0", (v) => (v[128] = Number.NaN)) },
  { ...SHAFT, name: "a NaN under a mask of 1 in an array a scale is read from", code: "value.finite", make: (b) => b.array("speed-s0", (v) => (v[5] = Number.NaN)) },
  // On every other kind of array a place names: no scale is read from it.
  ...[[TURNS, "shaft-time", "a segment's times"], [SHAFT, "speed-valid-s0", "a mask"], [TURNS, "shaft-phase-values", "a phase"], [CLOCKS, "slow-state-values", "a category"], [CLOCKS, "slow-vector-values", "a vector"], [BODY, "body-position", "a pose's position"], [BODY, "body-orientation", "a pose's orientation"], [HEADING, "direction-values", "a direction"], [CURVE, "centerline-s0", "a curve's points"], [CURVE, "material-s0", "a curve's material coordinates"], [JOINED, "e0-vertices", "a surface's static vertices"], [JOINED, "e0-face-offsets", "a surface's face offsets"]].map(([of, id, what]) => ({ ...of, name: `a least and a most on ${what}`, code: "chunk.range", make: (b) => b.index((i) => Object.assign(i.arrays[id].chunks[0], { value_min: 0, value_max: 1 })) })),
  // The map of an entity axis is gone: a track names its entities once. An index that still gives one is refused where the
  // array is declared, as a map that is not the contract's is, and the array is not read on.
  { ...TURNS, name: "an array that still maps its entity axis", code: "array.descriptor", make: (b) => b.index((i) => (i.arrays["shaft-phase-values"].index_maps.entity = ["shaft-0"])) },
  { ...JOINED, name: "an array of members that still maps its entity axis", code: "array.descriptor", make: (b) => b.index((i) => (i.arrays["cell-amount-values"].index_maps = { entity: ["cell-0", "cell-1", "cell-2", "cell-3"] })) },
  // O29 (the lead, 10 December 2026): a map of a sample axis, one id for each of its places, passed over before, is
  // refused as one of an entity axis is, so that rule 14 holds with no exception.
  { ...TURNS, name: "a segment's times that map their sample axis", code: "array.descriptor", make: (b) => b.index((i) => (i.arrays["shaft-time"].index_maps.sample = Array.from({ length: i.arrays["shaft-time"].shape[0] }, (_, k) => `t${k}`))) },
  { ...TURNS, name: "a phase's values that map their sample axis", code: "array.descriptor", make: (b) => b.index((i) => (i.arrays["shaft-phase-values"].index_maps.sample = Array.from({ length: i.arrays["shaft-phase-values"].shape[0] }, (_, k) => `t${k}`))) },
  // Bricks are a field's on a grid (step 6): no array of step 4 gives them, so both validators refuse them by name wherever
  // they stand, and require array_bricks@1 by their presence. What of their layout is held now is held by the test below.
  { ...TURNS, name: "an array that gives bricks, its run requiring array_bricks@1", code: "chunk.brick", make: (b) => (b.manifest((m) => m.required_capabilities.push("array_bricks@1")), b.view((v) => v.required_capabilities.push("array_bricks@1")), b.index((i) => (i.arrays["sparse-angle-values"].bricks = [1]))) },
  { ...TURNS, name: "an array that gives bricks, its run not requiring array_bricks@1", code: "chunk.brick", also: ["capability.undeclared"], make: (b) => b.index((i) => (i.arrays["sparse-angle-values"].bricks = [1])) },
  { ...TURNS, name: "a chunk that gives a brick, of an array that gives no bricks", code: "chunk.brick", make: (b) => b.index((i) => (i.arrays["sparse-angle-values"].chunks[0].brick = [0])) },
  // Revision 2.0, step 5: populations (docs/spatial_replay_v2/POPULATIONS.md, with answers 7 to 9 and 12). An epoch's table
  // (population.table): its numbers increasing strictly, its flags 0 and 1, a birth before its death (answer 8), no member
  // its own parent (answer 8), each member alive in its epoch, one life in every table, every member alive in an epoch
  // listed in its table (the lane's choice), a parent of the population; and its columns' form.
  { ...BODIES, name: "a population's numbers that do not increase", code: "population.table", make: (b) => b.array("bodies-p0-numbers", (n) => (n[1] = 0)) },
  { ...BODIES, name: "a population's flag of 2", code: "population.table", make: (b) => b.array("bodies-p0-born", (f) => (f[0] = 2)) },
  { ...BODIES, name: "a member born and retired at one time", code: "population.table", make: (b) => (b.array("bodies-p0-born", (f) => (f[3] = 1)), b.array("bodies-p0-birth_s", (t) => (t[3] = 0.5))) },
  { ...BODIES, name: "a member that is its own parent", code: "population.table", make: (b) => b.array("bodies-p1-parent", (p) => (p[5] = 13)) },
  { ...BODIES, name: "a member alive at no time of its epoch", code: "population.table", make: (b) => (b.array("bodies-p1-retired", (f) => (f[0] = 1)), b.array("bodies-p1-death_s", (t) => (t[0] = 0.25))) },
  { ...BODIES, name: "a member with another death in another epoch's table", code: "population.table", make: (b) => b.array("bodies-p1-death_s", (t) => (t[1] = 0.875)) },
  { ...BODIES, name: "a member alive in an epoch whose table does not list it", code: "population.table", make: (b) => b.array("bodies-p0-retired", (f) => (f[3] = 0)) },
  { ...BODIES, name: "a parent that is no number of the population", code: "population.table", make: (b) => b.array("bodies-p1-parent", (p) => (p[5] = 7)) },
  { ...BODIES, name: "a column of a table without the one it pairs with", code: "population.table", make: (b) => b.view((v) => delete tableOf(v, "p0").born) },
  { ...BODIES, name: "a table with no numbers", code: "population.table", make: (b) => b.view((v) => delete tableOf(v, "p0").numbers) },
  { ...BODIES, name: "a column of a table of no name", code: "population.table", make: (b) => b.view((v) => (tableOf(v, "p0").weight = "bodies-p0-born")) },
  { ...BODIES, name: "two epochs' numbers of the other's rows", code: "population.table", make: (b) => b.view((v) => ([tableOf(v, "p0").numbers, tableOf(v, "p1").numbers] = [tableOf(v, "p1").numbers, tableOf(v, "p0").numbers])) },
  // A large sheet (revision 2.0, step 5; POPULATIONS.md, "A large sheet", with answer 10). Its junctions (population.table):
  // their columns in a population that joins another, which the view declares and which is not itself; each end given
  // exactly one way, its column or a constant that names a declared entity; the two ends in one population two members (the
  // lead's check); an end a number of the population joined; a seam's two places not one, its flag 0 or 1, with it.
  { ...COMPACT, name: "a junction's column in a population that joins none", code: "population.table", make: (b) => b.view((v) => ((joinsOf(v, "cells").from = joinsOf(v, "joins").from), delete joinsOf(v, "joins").from)) },
  { ...BODIES, name: "a constant end in a population that joins none", code: "population.table", make: (b) => b.view((v) => (domainOf(v, "bodies").from_entity_id = "all-bodies")) },
  { ...COMPACT, name: "a population that joins itself", code: "population.table", make: (b) => b.view((v) => (domainOf(v, "joins").joins = "joins")) },
  { ...COMPACT, name: "a population that joins one the view does not declare", code: "population.table", make: (b) => b.view((v) => (domainOf(v, "bath-joins").joins = "elsewhere")) },
  { ...COMPACT, name: "a junction's end given both by its column and by its constant", code: "population.table", make: (b) => b.view((v) => (domainOf(v, "bath-joins").to_entity_id = "node-0")) },
  { ...COMPACT, name: "a junction's end given neither by its column nor by its constant", code: "population.table", make: (b) => b.view((v) => delete domainOf(v, "bath-joins").from_entity_id) },
  { ...COMPACT, name: "a constant end that is no declared entity", code: "population.table", make: (b) => b.view((v) => (domainOf(v, "bath-joins").from_entity_id = "bath-9")) },
  { ...COMPACT, name: "a constant end that is a member", code: "population.table", make: (b) => b.view((v) => (domainOf(v, "bath-joins").from_entity_id = "cells:1")) },
  { ...COMPACT, name: "a junction with both its ends at one member", code: "population.table", make: (b) => b.array("joins-j0-to", (t) => (t[0] = 0)) },
  { ...COMPACT, name: "a junction with both its ends at one member, the junctions listed before the cells", code: "population.table", make: (b) => (b.view((v) => v.domains.reverse()), b.array("joins-j0-to", (t) => (t[0] = 0))) },
  { ...COMPACT, name: "a junction's end that is no number of the population it joins", code: "population.table", make: (b) => b.array("node-joins-j0-from", (f) => (f[0] = 9)) },
  { ...COMPACT, name: "a junction's end that is no number of the population it joins, the junctions listed before the cells", code: "population.table", make: (b) => (b.view((v) => v.domains.reverse()), b.array("node-joins-j0-from", (f) => (f[0] = 9))) },
  { ...COMPACT, name: "a seam whose two places are one", code: "population.table", make: (b) => b.array("joins-j0-seam", (s) => s.copyWithin(27, 24, 27)) },
  { ...COMPACT, name: "a seam's flag of 2", code: "population.table", make: (b) => b.array("joins-j0-has_seam", (f) => (f[4] = 2)) },
  { ...COMPACT, name: "a seam without its flag", code: "population.table", make: (b) => b.view((v) => delete joinsOf(v, "joins").has_seam) },
  { ...COMPACT, name: "a seam over another axis", code: "population.table", make: (b) => b.index((i) => (i.arrays["joins-j0-seam"].axes = ["entity", "ends", "xyz"])) },
  // Its faces (surface.entities): one way at most; face_population of its form, naming a population and one of its epochs
  // that the view declares; of as many members as faces, and its time inside the epoch's (the lead's check); each member
  // alive throughout the surface's epoch, as a face's declared entity is (the lane's choice).
  { ...COMPACT, name: "a surface's epoch that names its faces both ways", code: "surface.entities", make: (b) => b.view((v) => (facesOf(v).face_entity_ids = ["bath-0", "node-0", "sheet-0", "junctions-0"])) },
  { ...COMPACT, name: "a face_population of another form", code: "surface.entities", make: (b) => b.view((v) => delete facesOf(v).face_population.epoch_id) },
  { ...COMPACT, name: "a face_population that names no population the view declares", code: "surface.entities", make: (b) => b.view((v) => (facesOf(v).face_population.domain_id = "others")) },
  { ...COMPACT, name: "a face_population that names no epoch of its population", code: "surface.entities", make: (b) => b.view((v) => (facesOf(v).face_population.epoch_id = "c9")) },
  { ...COMPACT, name: "a surface's epoch whose population's epoch has another number of members", code: "surface.entities", make: (b) => b.view((v) => (facesOf(v).face_population = { domain_id: "joins", epoch_id: "j0" })) },
  { ...COMPACT, name: "a surface's epoch whose population's epoch has another number of members, the surface listed last", code: "surface.entities", make: (b) => b.view((v) => ((facesOf(v).face_population = { domain_id: "joins", epoch_id: "j0" }), v.domains.reverse())) },
  { ...COMPACT, name: "a surface's epoch outside the epoch of its population", code: "surface.entities", also: ["population.track"], make: (b) => b.view((v) => (domainOf(v, "cells").epochs[0].end_s = 0.5)) },
  { ...COMPACT, name: "a face's member that is not alive throughout its epoch", code: "surface.entities", also: ["lifetime.sample", "capability.undeclared"], make: (b) => (b.array("cells-c0-retired", (f) => (f[2] = 1)), b.array("cells-c0-death_s", (t) => (t[2] = 0.5))) },
  // What a large sheet needs: junctions@1 where a population joins another; and how a quantity is signed only where it is
  // of junctions (quantity.field).
  { ...COMPACT, name: "a population that joins another, in a run that does not require junctions@1", code: "capability.undeclared", make: withoutJunctions },
  { ...BODIES, name: "a quantity of a population of no junctions that says how it is signed", code: "quantity.field", make: (b) => (b.manifest((m) => m.required_capabilities.push("junctions@1")), b.view((v) => (v.required_capabilities.push("junctions@1"), (trackOf(v, "sizes").quantity.directed = "from_to")))) },
  { ...COMPACT, name: "a member of no junctions on a track that says how it is signed", code: "quantity.field", make: (b) => b.view((v) => Object.assign(trackOf(v, "node-content"), { entity_ids: ["cells:0"], quantity: { ...trackOf(v, "node-content").quantity, directed: "from_to" } })) },
  // A summary recorded over a population (quantity.summary; revision 2.0, step 5, with answer 11): an object of its keys,
  // of a declared population, a quantity of its own entity alone, a statistic of the table, of a quantity of one number for
  // each member where the statistic needs one, q a quantile's alone, from 0 to 1, a where of its kind (a box of a declared
  // frame, its low below its high; a category a categorical quantity of the population names), a distribution's bins half
  // open, in order and not overlapping, any other statistic one number; and a bin's edges on no distribution.
  { ...BODIES, name: "a summary with a key of no name", code: "quantity.summary", make: (b) => b.view((v) => (trackOf(v, "mean-size").quantity.summary.weight = 1)) },
  { ...BODIES, name: "a summary of a population the view does not declare", code: "quantity.summary", make: (b) => b.view((v) => (trackOf(v, "mean-size").quantity.summary.population_id = "others")) },
  { ...BODIES, name: "a summary on a track of a member, not of the population's own entity", code: "quantity.summary", make: (b) => b.view((v) => (trackOf(v, "mean-size").entity_ids = ["bodies:4"])) },
  // A population that gives no entity, and every summary over it on [null] (the final pass): the missing entity and the
  // null are said as such by both validators, and the summaries are not said again (the reader said quantity.summary
  // too until it read the absent entity as null, as the tools' validator does).
  { ...BODIES, name: "a population with no entity, its summaries on [null]", code: "domain.field", also: ["track.array", "track.entity"], make: (b) => b.view((v) => {
    delete v.domains.find((domain) => domain.domain_id === "bodies").entity_id;
    for (const id of ["count-in-box", "mean-size", "size-bins"]) trackOf(v, id).entity_ids = [null];
  }) },
  { ...BODIES, name: "a summary of a statistic not in the table", code: "quantity.summary", make: (b) => b.view((v) => (trackOf(v, "mean-size").quantity.summary.statistic = "median")) },
  { ...BODIES, name: "a count that names a quantity it is of", code: "quantity.summary", make: (b) => b.view((v) => (trackOf(v, "count-in-box").quantity.summary.of_track_id = "sizes")) },
  { ...BODIES, name: "a mean that names no quantity it is of", code: "quantity.summary", make: (b) => b.view((v) => delete trackOf(v, "mean-size").quantity.summary.of_track_id) },
  { ...BODIES, name: "a mean of a quantity that is not one number for each member", code: "quantity.summary", make: (b) => b.view((v) => (trackOf(v, "mean-size").quantity.summary.of_track_id = "places")) },
  { ...BODIES, name: "a quantile without its q", code: "quantity.summary", make: (b) => b.view((v) => (trackOf(v, "mean-size").quantity.summary.statistic = "quantile")) },
  { ...BODIES, name: "a quantile whose q is past 1", code: "quantity.summary", make: (b) => b.view((v) => Object.assign(trackOf(v, "mean-size").quantity.summary, { statistic: "quantile", q: 1.5 })) },
  { ...BODIES, name: "a mean that gives q", code: "quantity.summary", make: (b) => b.view((v) => (trackOf(v, "mean-size").quantity.summary.q = 0.5)) },
  { ...BODIES, name: "a where of another kind", code: "quantity.summary", make: (b) => b.view((v) => (trackOf(v, "count-in-box").quantity.summary.where = { kind: "sphere", frame_id: "world" })) },
  { ...BODIES, name: "a box in a frame the view does not declare", code: "quantity.summary", make: (b) => b.view((v) => (trackOf(v, "count-in-box").quantity.summary.where.frame_id = "elsewhere")) },
  { ...BODIES, name: "a box whose low is not below its high", code: "quantity.summary", make: (b) => b.view((v) => (trackOf(v, "count-in-box").quantity.summary.where.low[0] = 1)) },
  { ...BODIES, name: "a category of a quantity that is no category of the population", code: "quantity.summary", make: (b) => b.view((v) => (trackOf(v, "count-in-box").quantity.summary.where = { kind: "category", track_id: "sizes", value: 1 })) },
  { of: "junctions-compact-category", run: "junctions-a", name: "a category its quantity does not name", code: "quantity.summary", make: (b) => b.view((v) => (trackOf(v, "bath-level").quantity.summary.where.value = 7)) },
  { ...BODIES, name: "a distribution whose bins overlap", code: "quantity.summary", make: (b) => b.view((v) => (trackOf(v, "size-bins").quantity.members[1].low = 1.5)) },
  { ...BODIES, name: "a distribution with a bin of no low", code: "quantity.summary", make: (b) => b.view((v) => delete trackOf(v, "size-bins").quantity.members[0].low) },
  { ...BODIES, name: "a distribution whose bin's low is its high", code: "quantity.summary", make: (b) => b.view((v) => (trackOf(v, "size-bins").quantity.members[2].high = 3)) },
  // A summary's number that is not finite is value.finite alone, as a rule's is; a summary on a field's quantity is a
  // field's no more than a vector is (field.field).
  { ...BODIES, name: "a quantile's q that is not finite", code: "value.finite", make: (b) => (b.view((v) => Object.assign(trackOf(v, "mean-size").quantity.summary, { statistic: "quantile", q: "BIG" })), writeFileSync(b.viewFile(), readFileSync(b.viewFile(), "utf8").replace('"BIG"', "1e400"))) },
  { ...BODIES, name: "a box's corner of a summary that is not finite", code: "value.finite", make: (b) => (b.view((v) => (trackOf(v, "count-in-box").quantity.summary.where.low[1] = "BIG")), writeFileSync(b.viewFile(), readFileSync(b.viewFile(), "utf8").replace('"BIG"', "-1e400"))) },
  { ...BODIES, name: "a bin's edge that is not finite", code: "value.finite", make: (b) => (b.view((v) => (trackOf(v, "size-bins").quantity.members[4].high = "BIG")), writeFileSync(b.viewFile(), readFileSync(b.viewFile(), "utf8").replace('"BIG"', "1e400"))) },
  { ...RISING, name: "a summary on a field's quantity", code: "field.field", make: (b) => b.view((v) => (v.fields[0].quantity.summary = { population_id: "bodies", statistic: "count" })) },
  { ...COMPACT, name: "a bin's edge on a member of a quantity that is no distribution", code: "quantity.summary", make: (b) => b.view((v) => (trackOf(v, "cell-amount").quantity.members[0].low = 0)) },
  // Each column is an array of the table (rule 14), with no least and most, never NaN.
  { ...BODIES, name: "a table's column named by another column too", code: "array.shared", make: (b) => b.view((v) => (tableOf(v, "p0").born = "bodies-p0-retired")) },
  { ...BODIES, name: "a least and a most on a table's column", code: "chunk.range", make: (b) => b.index((i) => Object.assign(i.arrays["bodies-p0-birth_s"].chunks[0], { value_min: 0, value_max: 0.25 })) },
  { ...BODIES, name: "a birth that is not a number, where its member is not born within the run", code: "value.finite", make: (b) => b.array("bodies-p0-birth_s", (t) => (t[0] = Number.NaN)) },
  // A population's declaration: its entity, of the instance kind context; what each member is; its epochs' counts, from 1 to
  // the limit (answer 12); and its id of the id form, with no colon (answer 7).
  { ...BODIES, name: "an epoch of more members than the limit", code: "domain.field", make: (b) => b.view((v) => (domainOf(v, "bodies").epochs[0].member_count = NAMES.population_limit + 1)) },
  { ...BODIES, name: "an epoch of no member", code: "domain.field", make: (b) => b.view((v) => (domainOf(v, "bodies").epochs[0].member_count = 0)) },
  { ...BODIES, name: "a population whose entity is not of the instance kind context", code: "domain.field", make: (b) => b.view((v) => (v.entities[0].instance_kind = "individual")) },
  { ...BODIES, name: "a population that does not say what a member is called", code: "domain.field", make: (b) => b.view((v) => delete domainOf(v, "bodies").of.label) },
  { ...BODIES, name: "a population whose id has a colon", code: "domain.field", make: (b) => b.view((v) => v.domains.push({ ...domainOf(v, "bodies"), domain_id: "other:bodies", epochs: [] })) },
  { ...BODIES, name: "a population whose members are of a type in the engine's own namespace, in an example", code: "name.reserved", make: (b) => b.view((v) => (domainOf(v, "bodies").of.type = "cells.body")) },
  // A track of a population (population.track): exactly one of entity_ids and population_id, a declared population, a kind
  // a population's track may be, a pose that drives no frame (answer 9), and each entry in an epoch of it, its places the
  // epoch's members.
  { ...BODIES, name: "a track that names both its entities and a population", code: "population.track", make: (b) => b.view((v) => (trackOf(v, "sizes").entity_ids = ["all-bodies"])) },
  // (The two summaries of the sizes, of the population `bodies`, are then of no quantity of it: quantity.summary too.)
  { ...BODIES, name: "a track of a population the view does not declare", code: "population.track", also: ["quantity.summary"], make: (b) => b.view((v) => (trackOf(v, "sizes").population_id = "others")) },
  { ...BODIES, name: "a quantity of a population on faces", code: "population.track", make: (b) => b.view((v) => (Object.assign(trackOf(v, "sizes"), { association: "face" }), v.required_capabilities.push("surface_quantity@1"))) },
  { ...BODIES, name: "a population's pose that gives frames", code: "population.track", make: (b) => b.view((v) => v.tracks.push({ ...POSE_OF_BODIES, frame_ids: ["body-4-frame"] })) },
  { ...BODIES, name: "a population's pose that gives no parent frame", code: "population.track", make: (b) => b.view((v) => v.tracks.push((({ parent_frame_id, ...rest }) => rest)(POSE_OF_BODIES))) },
  { ...BODIES, name: "a population's entry that names no epoch of it", code: "population.track", make: (b) => b.view((v) => (trackOf(v, "sizes").segments[0].topology_epoch = "p9")) },
  { ...BODIES, name: "a population's entry outside the epoch it names", code: "population.track", make: (b) => b.view((v) => (trackOf(v, "sizes").segments[0].topology_epoch = "p1")) },
  // An epoch said to have one member more than its table and its tracks' entries have: both are held to it.
  { ...BODIES, name: "a population's entries of another number of members than their epoch", code: "population.track", also: ["population.table"], make: (b) => b.view((v) => (domainOf(v, "bodies").epochs[0].member_count = 7)) },
  { ...BODIES, name: "a frame driven by a population's pose", code: "frame.track", make: (b) => b.view((v) => (v.tracks.push(POSE_OF_BODIES), (v.frames[0].pose_track_id = "bodies-poses"))) },
  // A shape of a population (population.shape): exactly one of entity_id and population_id, a declared population, a kind
  // drawn for each member, placed by exactly one track of the population in its frame, and turned only where it can be.
  { ...BODIES, name: "a shape that names both an entity and a population", code: "population.shape", make: (b) => b.view((v) => (v.representations[0].entity_id = "all-bodies")) },
  { ...BODIES, name: "a shape of a population the view does not declare", code: "population.shape", make: (b) => b.view((v) => (v.representations[0].population_id = "others")) },
  { ...BODIES, name: "a population's shape of a kind not drawn for each member", code: "population.shape", make: (b) => b.view((v) => (v.representations[0].kind = "polyline")) },
  { ...BODIES, name: "a population's shape at a static position", code: "population.shape", make: (b) => b.view((v) => (v.representations[0].position = [0, 0, 0])) },
  { ...BODIES, name: "a population's shape placed by a position track and a pose track", code: "population.shape", make: (b) => b.view((v) => (v.representations[0].pose_track_id = "followed-poses")) },
  { ...BODIES, name: "a population's shape placed by a track that is no position of it", code: "population.shape", make: (b) => b.view((v) => (v.representations[0].position_track_id = "sizes")) },
  { ...BODIES, name: "a population's heading glyph with no direction track", code: "population.shape", make: (b) => b.view((v) => delete v.representations[0].direction_track_id) },
  { ...BODIES, name: "a population's sphere turned by a direction track", code: "population.shape", make: (b) => b.view((v) => Object.assign(v.representations[0], { kind: "sphere" })) },
  { ...BODIES, name: "a population's shape turned by a track that is no direction of it", code: "population.shape", make: (b) => b.view((v) => (v.representations[0].direction_track_id = "places")) },
  { ...BODIES, name: "a population's shape without its dimensions", code: "representation.field", make: (b) => b.view((v) => delete v.representations[0].radius) },
  // A member's id (answer 7): derived, never a declared entity's, its number written the one way, standing in a table.
  { ...BODIES, name: "a declared entity with a member's id", code: "entity.id", make: (b) => b.view((v) => v.entities.push({ ...v.entities[0], id: "bodies:99" })) },
  { ...BODIES, name: "a member's id written with a leading zero, on a track", code: "entity.id", make: (b) => b.view((v) => (trackOf(v, "followed-poses").entity_ids[0] = "bodies:04")) },
  { ...BODIES, name: "a member's id written with a sign, where a declaration of detail applies", code: "entity.id", make: (b) => b.view((v) => (v.detail.recording_reduction[0].applies_to.entities[0] = "bodies:+4")) },
  { ...BODIES, name: "a member's id of a number past a uint32, on a shape", code: "entity.id", make: (b) => b.view((v) => (shapeOf(v, "body-4-capsule").entity_id = "bodies:4294967296")) },
  // Found by the search the lead's review asked for (10 December 2026): a member's number of 5,000 digits, which made the
  // tools' validator throw (int() past 4,300 digits), entity.id in both, as the reader said it.
  { ...BODIES, name: "a member's id of 5,000 digits, on a track", code: "entity.id", make: (b) => b.view((v) => (trackOf(v, "followed-poses").entity_ids[1] = `bodies:${"1".repeat(5000)}`)) },
  { ...BODIES, name: "a member's id that stands in no table, at a relationship's end", code: "entity.id", make: (b) => b.view((v) => (v.relationships[0].from = "bodies:99")) },
  { ...BODIES, name: "a member's id that stands in no table, among an event's entities", code: "entity.id", make: (b) => b.view((v) => (v.events[0].entity_ids[1] = "bodies:99")) },
  // No state outside a life (rule 5), read from the table: on the population's tracks and on a followed member's own.
  { ...BODIES, name: "a population's sample of a member before its birth", code: "lifetime.sample", make: (b) => b.array("places-valid-s0", (m) => (m[5] = 1)) },
  { ...BODIES, name: "a followed member's own sample before its birth", code: "lifetime.sample", make: (b) => b.array("followed-valid", (m) => (m[1] = 1)) },
  // No row of an entry is read until its counts are held against its epoch (D490): a mask one member wider than its
  // epoch's 6, a sound array whose member more holds a 2 at every row and whose chunk's first time is wrong. Neither is
  // said, as neither is read (the tools' validator read both before the entry was held, found by this row).
  { ...BODIES, name: "a population's mask wider than its epoch, a 2 and a wrong time in it", code: "population.track", make: (b) => b.index((i) => {
    const d = i.arrays["sizes-valid-s0"], [chunk] = d.chunks, [rows, places] = d.shape;
    const file = path.join(path.dirname(b.viewFile()), chunk.resource), raw = readFileSync(file), old = raw.subarray(chunk.byte_offset, chunk.byte_offset + chunk.byte_length);
    const grown = Buffer.concat(Array.from({ length: rows }, (_, r) => Buffer.concat([old.subarray(r * places, (r + 1) * places), Buffer.from([2])])));
    const more = Buffer.concat([raw, grown]);
    writeFileSync(file, more);
    i.resources[chunk.resource] = { byte_length: more.length, sha256: digest(more) };
    d.shape = [rows, places + 1];
    Object.assign(chunk, { byte_offset: raw.length, byte_length: grown.length, time_min_s: chunk.time_min_s + 0.001 });
  }) },
  // populations@1 by presence; lifetimes@1 where a member is born or retired within the run.
  { ...BODIES, name: "a population in a run that does not require populations@1", code: "capability.undeclared", make: dropped("populations@1") },
  { ...BODIES, name: "a population with births in a run that does not require lifetimes@1", code: "capability.undeclared", make: dropped("lifetimes@1") },
  // ---- a field given on a grid (revision 2.0, step 6: FIELDS.md, "What the validators would hold"). The fixture
  // field-grid, packed with bricks of 4 cells (PACKED_WITH): in the run `solved` the field solved-level on a grid of 10
  // by 7 by 5 cells with a present mask, its track's values, mask and present cut into bricks, with levels of factors 2
  // and 4; node-level at the nodes of a grid of 5 by 4 by 3, with two members and one level. In the run `switching` the
  // field level is a rule until 0.5 s and a grid from then on.
  // A grid: its keys, its shape, its corner, its spacing, where its values are, how it goes between nodes, its arrays.
  // Epochs that are not a list, read by no pass that asks for arrays that may give bricks (found by the sweep of values).
  { ...GRID, name: "a field's epochs that are true", code: "field.epoch", make: (b) => b.view((v) => (v.fields[0].epochs = true)) },
  { ...GRID, name: "a grid that gives a key a grid does not give", code: "field.grid", make: (b) => b.view((v) => (gridOf(v).origin = {})) },
  { ...GRID, name: "a grid whose shape is not three whole numbers", code: "field.grid", make: (b) => b.view((v) => (gridOf(v).shape = [10, 7])) },
  { ...GRID, name: "a grid of 2**32 values", code: "field.grid", make: (b) => b.view((v) => (gridOf(v).shape = [65536, 65536, 1])) },
  { ...GRID, name: "a grid whose low corner is not three numbers", code: "field.grid", make: (b) => b.view((v) => (gridOf(v).low = [0, 0])) },
  // value.finite wherever a number of JSON is checked for being finite (the lead, 9 December 2026): a time, a count and a
  // dimension too large for a 64-bit number, written as text, are value.finite alone, and no longer their fields' codes.
  { ...SHAFT, name: "an event's time too large for a 64-bit number", code: "value.finite", make: (b) => (b.events((e) => (e.events[1].timing.time_s = "BIG")), writeFileSync(path.join(b.viewFile(), "..", "events.json"), readFileSync(path.join(b.viewFile(), "..", "events.json"), "utf8").replace('"BIG"', "1e400"))) },
  { ...BODIES, name: "a population's count of members too large for a 64-bit number", code: "value.finite", make: (b) => (b.view((v) => (domainOf(v, "bodies").epochs[0].member_count = "BIG")), writeFileSync(b.viewFile(), readFileSync(b.viewFile(), "utf8").replace('"BIG"', BIG))) },
  { ...GRID, name: "a grid's spacing too large for a 64-bit number", code: "value.finite", make: (b) => (b.view((v) => (gridOf(v).spacing[2] = "BIG")), writeFileSync(b.viewFile(), readFileSync(b.viewFile(), "utf8").replace('"BIG"', "1e400"))) },
  { ...GRID, name: "a field's samples' largest gap too large for a 64-bit number", code: "value.finite", make: (b) => (b.view((v) => (trackOf(v, "solved-level-samples").segments[0].interpolation.max_gap_s = "BIG")), writeFileSync(b.viewFile(), readFileSync(b.viewFile(), "utf8").replace('"BIG"', "1e400"))) },
  { ...GRID, name: "a grid's corner of a number that is not finite", code: "value.finite", make: (b) => (b.view((v) => (gridOf(v).low[1] = "BIG")), writeFileSync(b.viewFile(), readFileSync(b.viewFile(), "utf8").replace('"BIG"', "1e400"))) },
  { ...GRID, name: "a grid whose spacing is not above 0 along every axis", code: "field.grid", make: (b) => b.view((v) => (gridOf(v).spacing = [10, 0, 10])) },
  { ...GRID, name: "a grid whose values are neither a cell's nor a node's", code: "field.grid", make: (b) => b.view((v) => (gridOf(v).values_at = "edge")) },
  { ...GRID, name: "a grid of cells that says what lies between nodes", code: "field.grid", make: (b) => b.view((v) => (gridOf(v).between = "sample_only")) },
  { ...GRID, name: "a grid of nodes that does not say what lies between them", code: "field.grid", make: (b) => b.view((v) => delete gridOf(v, 1).between) },
  { ...GRID, name: "a grid linear between its nodes with no basis", code: "field.grid", make: (b) => b.view((v) => delete gridOf(v, 1).basis) },
  { ...GRID, name: "a grid of cells that gives a basis", code: "field.grid", make: (b) => b.view((v) => (gridOf(v).basis = "Invented")) },
  { ...GRID, name: "a grid that gives an array other than present", code: "field.grid", make: (b) => b.view((v) => (gridOf(v).arrays.edges = "solved-level-present")) },
  // Its present mask (answer 1: the one static array that may give bricks): declared, static uint8 over z, y and x, 0 and 1.
  { ...GRID, name: "a present mask that is not declared", code: "field.grid", make: (b) => b.view((v) => (gridOf(v).arrays.present = "nowhere")) },
  { ...GRID, name: "a present mask that holds a value other than 0 and 1", code: "field.grid", make: (b) => firstChunk(b, "solved-level-present", (p) => (p[0] = 2)) },
  { ...GRID, name: "a present mask with time bounds", code: "field.grid", make: (b) => b.index((i) => Object.assign(i.arrays["solved-level-present"].chunks[0], { time_min_s: 0, time_max_s: 0 })) },
  { ...GRID, name: "a present mask that maps an axis", code: "field.grid", make: (b) => b.index((i) => (i.arrays["solved-level-present"].index_maps = { x: Array.from({ length: 10 }, (_, k) => `x${k}`) })) },
  { ...GRID, name: "a present mask's chunk that gives a least and a most", code: "chunk.range", make: (b) => b.index((i) => Object.assign(i.arrays["solved-level-present"].chunks[0], { value_min: 0, value_max: 1 })) },
  // A field's quantity: a vector field is field_vector@1's, not designed; members are a grid's alone.
  { ...GRID, name: "a field's quantity that is a vector", code: "field.field", make: (b) => b.view((v) => Object.assign(v.fields[0].quantity, { components: ["x", "y", "z"], basis_frame_id: "world" })) },
  { ...SWITCH, name: "a field with members and an epoch given by a rule", code: "field.field", also: ["track.array"], make: (b) => b.view((v) => (v.fields[0].quantity.members = [{ member_id: "m0", label: "First" }])) },
  { ...GRID, name: "a grid in a run that does not require field_grid@1", code: "capability.undeclared", make: dropped("field_grid@1") },
  // A field's track: its field, its one entity, no population, one track for each field, its entries' epochs and arrays.
  { ...GRID, name: "a field's track that names a field not declared", code: "track.field", make: (b) => b.view((v) => (trackOf(v, "solved-level-samples").field_id = "nowhere")) },
  { ...GRID, name: "a field's track that names no field by an id", code: "track.field", make: (b) => b.view((v) => (trackOf(v, "solved-level-samples").field_id = "")) },
  { ...GRID, name: "a field's track of another entity than its medium", code: "track.field", make: (b) => b.view((v) => (trackOf(v, "solved-level-samples").entity_ids = ["body-0"])) },
  { ...GRID, name: "a second track of one field", code: "track.field", make: (b) => b.view((v) => v.tracks.push({ ...trackOf(v, "solved-level-samples"), track_id: "solved-level-again", segments: [] })) },
  { ...GRID, name: "a field's track of a population", code: "population.track", also: ["capability.undeclared"], make: (b) => b.view((v) => (trackOf(v, "solved-level-samples").population_id = "bodies")) },
  { ...GRID, name: "a field's entry that names an epoch its field does not give on a grid", code: "track.epoch", make: (b) => b.view((v) => (trackOf(v, "solved-level-samples").segments[0].topology_epoch = "g9")) },
  { ...SWITCH, name: "a field's entry outside its grid epoch", code: "track.epoch", make: (b) => b.view((v) => ((v.fields[0].epochs[0].end_s = 0.75), (v.fields[0].epochs[1].start_s = 0.75))) },
  { ...GRID, name: "a field's values that are not of its grid's shape", code: "track.array", make: (b) => b.view((v) => (gridOf(v, 1).shape = [5, 4, 2])) },
  { ...GRID, name: "a field's value that is not a number", code: "value.finite", make: (b) => firstChunk(b, "solved-level-s0", (p) => (p[0] = Number.NaN)) },
  { ...GRID, name: "a field's mask that holds a value other than 0 and 1", code: "mask.values", make: (b) => firstChunk(b, "solved-level-valid-s0", (p) => (p[0] = 2)) },
  { ...GRID, name: "a field's samples blended by an arc", code: "track.interpolation", make: (b) => b.view((v) => (trackOf(v, "solved-level-samples").segments[0].interpolation.value = "slerp")) },
  { ...GRID, name: "a field's medium retired while its field is saved", code: "lifetime.sample", make: (b) => (b.view((v) => ((v.entities.find((entity) => entity.id === "medium").lifetime = { birth_s: null, death_s: 0.5 }), v.required_capabilities.push("lifetimes@1")))) },
  // Each chunk's least and most (answer 4), over the values read where the mask and present are both 1.
  { ...GRID, name: "a field's chunk whose most is not its values' most", code: "chunk.range", make: (b) => b.index((i) => (i.arrays["solved-level-s0"].chunks[0].value_max += 1)) },
  { ...GRID, name: "a field's mask's chunk that gives a least and a most", code: "chunk.range", make: (b) => b.index((i) => Object.assign(i.arrays["solved-level-valid-s0"].chunks[0], { value_min: 0, value_max: 1 })) },
  // Bricks (array_bricks@1): each brick of each run of rows once, in order, each with the bytes of its cells.
  { ...GRID, name: "two bricks out of their order", code: "chunk.brick", make: (b) => b.index((i) => { const chunks = i.arrays["solved-level-s0"].chunks; [chunks[0].brick, chunks[1].brick] = [chunks[1].brick, chunks[0].brick]; }) },
  { ...GRID, name: "a brick left out", code: "chunk.brick", make: (b) => b.index((i) => i.arrays["solved-level-s0"].chunks.splice(1, 1)) },
  { ...GRID, name: "a brick given twice", code: "chunk.brick", make: (b) => b.index((i) => i.arrays["solved-level-s0"].chunks.splice(1, 0, { ...i.arrays["solved-level-s0"].chunks[0] })) },
  { ...GRID, name: "bricks along two axes of three", code: "chunk.brick", make: (b) => b.index((i) => (i.arrays["solved-level-s0"].bricks = [4, 4])) },
  { ...GRID, name: "a brick that does not give its run's rows", code: "chunk.rows", make: (b) => b.index((i) => (i.arrays["solved-level-s0"].chunks[1].row_count = 2)) },
  // A layout that holds (one brick of the level's 2 by 2 by 3 cells for each row) with bricks of 1024 cells an axis: 4 GiB a brick.
  { ...GRID, name: "a brick over 4 MiB", code: "chunk.brick", make: (b) => b.index((i) => { const d = i.arrays["solved-level-s0-l4"]; d.bricks = [1024, 1024, 1024]; for (const chunk of d.chunks) chunk.brick = [0, 0, 0]; }) },
  // A grid of 10**12 cells along z: more bricks than chunks, said without listing the bricks (found by the sweep of
  // whole numbers, where the tools' validator ran out of memory listing them).
  { ...GRID, name: "an array cut into bricks whose grid is 10**12 cells along z", code: "chunk.brick", make: (b) => b.index((i) => (i.arrays["solved-level-s0-l2"].shape[1] = 1e12)) },
  { ...GRID, name: "a brick whose bytes are not its cells'", code: "chunk.length", make: (b) => b.index((i) => (i.arrays["solved-level-s0"].chunks[0].byte_length -= 4)) },
  // A present mask's chunk its index does not locate: the reader's whole check reads none of that grid's values, as the
  // tools' reads none (found by the sweep of every value, where the reader read it and said more, and threw at 10**12).
  { ...GRID, name: "a present mask's chunk at an offset past its resource", code: "chunk.bounds", make: (b) => b.index((i) => (i.arrays["solved-level-present"].chunks[0].byte_offset = 1e12)) },
  { ...GRID, name: "a present mask's chunk at an offset that is not a number", code: "chunk.source", make: (b) => b.index((i) => (i.arrays["solved-level-present"].chunks[0].byte_offset = "x")) },
  // No row of an entry is read until its counts are held against its epoch (D490): the grid made one cell shorter along x
  // than the track's arrays and the present mask, a 2 in the track's mask and a wrong first time in its values' first
  // chunk. Neither is said, as neither is read (both validators read them before the entry was held, found by this row).
  { ...GRID, name: "a grid shorter than its track's arrays, a 2 and a wrong time in them", code: "track.array", also: ["field.grid"], make: (b) => {
    b.view((v) => (gridOf(v).shape[0] -= 1));
    firstChunk(b, "solved-level-valid-s0", (p) => (p[0] = 2));
    b.index((i) => (i.arrays["solved-level-s0"].chunks[0].time_min_s += 0.001));
  } },
  // Levels (answer 4), the packager's: their list, their factors, their arrays' form, their values against level 0.
  { ...GRID, name: "levels that are not a list", code: "field.level", make: (b) => b.view((v) => (trackOf(v, "solved-level-samples").segments[0].levels = {})) },
  { ...GRID, name: "a level of the factor 3", code: "field.level", make: (b) => b.view((v) => (trackOf(v, "solved-level-samples").segments[0].levels[0].factor = 3)) },
  { ...GRID, name: "a level that gives another key", code: "field.level", make: (b) => b.view((v) => (trackOf(v, "solved-level-samples").segments[0].levels[0].level = 1)) },
  { ...GRID, name: "a level's values of another level's shape", code: "track.array", make: (b) => b.view((v) => Object.assign(trackOf(v, "solved-level-samples").segments[0].levels[0], { value: "solved-level-s0-l4", validity: "solved-level-s0-l4-valid" })) },
  { ...GRID, name: "a level's value that is not the mean of its fine cells", code: "field.level", make: (b) => firstChunk(b, "solved-level-s0-l2", (p) => (p[0] += 0.5)) },
  { ...GRID, name: "a level's mask that says a value read is missing", code: "field.level", make: (b) => firstChunk(b, "solved-level-s0-l4-valid", (p) => (p[0] = 0)) },
  { ...GRID, name: "a node level's value that is not its node's", code: "field.level", make: (b) => firstChunk(b, "node-level-s0-l2", (p) => (p[2] += 1)) },
  { ...GRID, name: "a level's mask that holds a value other than 0 and 1", code: "mask.values", make: (b) => firstChunk(b, "solved-level-s0-l2-valid", (p) => (p[0] = 2)) },
  { ...GRID, name: "a level's chunk whose least is not its values' least", code: "chunk.range", make: (b) => b.index((i) => (i.arrays["solved-level-s0-l2"].chunks[0].value_min -= 1)) },
  // ---- an exchange between bodies and a field (revision 2.0, step 6: FIELDS.md, "An exchange between bodies and a
  // field"). The fixture field-exchange: in the run `taken`, level-exchange of seven bodies over 12 slots on the grid of
  // 10 by 7 by 5 cells (its present mask 0 where i >= 8 and j >= 5), every 1/8 s from 0 to 1 s, flat over [row, body,
  // slot], body-1's slots not used naming the cell (8, 5, 1), where the medium is not, and body-3 born at 0.375 s;
  // two-levels-exchange of body-0 with the two members of a grid of nodes; in the run `crowd`, swarm-exchange of the
  // population swarm's members (q0: 0, 1, 2; q1: 0, 2, 3), an entry for each of its epochs (population_epoch).
  { ...TAKEN, name: "an exchange that names no field", code: "field.exchange", make: (b) => b.view((v) => delete trackOf(v, "level-exchange").field_id) },
  { ...TAKEN, name: "an exchange of a field that is not declared", code: "field.exchange", make: (b) => b.view((v) => (trackOf(v, "level-exchange").field_id = "elsewhere")) },
  { ...TAKEN, name: "an exchange's amount that does not say which way is positive", code: "field.exchange", make: (b) => b.view((v) => delete trackOf(v, "level-exchange").amount.positive) },
  { ...TAKEN, name: "an exchange's amount positive a third way", code: "field.exchange", make: (b) => b.view((v) => (trackOf(v, "level-exchange").amount.positive = "both")) },
  { ...TAKEN, name: "an exchange's amount that gives another key", code: "field.exchange", make: (b) => b.view((v) => (trackOf(v, "level-exchange").amount.role = "rate")) },
  { ...TAKEN, name: "an exchange's amount whose unit is not words", code: "field.exchange", make: (b) => b.view((v) => (trackOf(v, "level-exchange").amount.unit = " ")) },
  { ...TAKEN, name: "an exchange's entry that names no epoch of its field", code: "field.exchange", make: (b) => b.view((v) => (trackOf(v, "level-exchange").segments[0].topology_epoch = "g9")) },
  // A field given by a rule has no cells: an exchange with it is refused.
  { ...TAKEN, name: "an exchange with a field given by a rule", code: "field.exchange", make: (b) => b.view((v) => {
    v.fields.push({ field_id: "set-level", label: "A level set by a rule", entity_id: "medium", frame_id: "world", quantity: { meaning: "A level", unit: "uM", role: "state" }, epochs: [{ epoch_id: "r0", start_s: 0, end_s: null, rule: { form: "uniform", value: 1, region: { kind: "everywhere" }, origin: { kind: "prescribed", provider_ref: "fixture", says: "Invented: a level set." } } }] });
    v.required_capabilities.push("field_rule@1");
    Object.assign(trackOf(v, "level-exchange"), { field_id: "set-level" });
    trackOf(v, "level-exchange").segments[0].topology_epoch = "r0";
  }) },
  { ...TAKEN, name: "an exchange's entry outside its epoch", code: "track.epoch", make: (b) => b.view((v) => (v.fields[0].epochs[0].start_s = 0.5)) },
  { ...TAKEN, name: "an exchange's entry that gives no mask", code: "field.exchange", make: (b) => b.view((v) => delete trackOf(v, "level-exchange").segments[0].arrays.validity) },
  // What a row's slots hold (the lead's rule of 9 December 2026): the first row of a segment is masked; every slot of every
  // row names a cell of the grid, a slot not used and a masked row's too; a slot not used gives the amount 0, so that an
  // amount read and not 0 on a cell where the medium is not is refused; the number of slots is the track's own, 1 or more.
  { ...TAKEN, name: "an exchange whose segment's first row is not masked", code: "field.exchange", make: (b) => b.array("level-exchange-valid-s0", (m) => (m[2] = 1)) },
  { ...TAKEN, name: "a cell that is not a cell of the grid, in a slot of a masked row", code: "field.exchange", make: (b) => b.array("level-exchange-cell-s0", (c) => (c[0] = 350)) },
  { ...TAKEN, name: "a slot not used whose amount read is not 0, on a cell where the medium is not", code: "field.exchange", make: (b) => b.array("level-exchange-amount-s0", (a) => (a[(1 * 7 + 1) * 12 + 8] = 0.5)) },
  { ...TAKEN, name: "an exchange's amounts blended between rows: an amount over an interval is never interpolated", code: "track.interpolation", make: (b) => b.view((v) => (trackOf(v, "level-exchange").segments[0].interpolation.amount = "linear")) },
  { ...TAKEN, name: "an exchange of no slot", code: "track.array", make: (b) => b.index((i) => {
    for (const key of ["level-exchange-cell-s0", "level-exchange-amount-s0"]) {
      const d = i.arrays[key];
      d.shape[2] = 0;
      d.chunks[0].byte_length = 0;
      delete d.chunks[0].value_min;
      delete d.chunks[0].value_max;
    }
  }) },
  // A field whose quantity lists members: the exchange's amount carries them last, and its cells none (the lane's choice).
  { ...TAKEN, name: "a field's members that an exchange's amount does not carry", code: "track.array", make: (b) => b.view((v) => (v.fields[0].quantity.members = [{ member_id: "m0", label: "First" }])) },
  { ...TAKEN, name: "an exchange's mask that holds a value other than 0 and 1", code: "mask.values", make: (b) => b.array("level-exchange-valid-s0", (m) => (m[7] = 2)) },
  { ...TAKEN, name: "an exchange's chunk whose most is not its amounts' most", code: "chunk.range", make: (b) => b.index((i) => (i.arrays["level-exchange-amount-s0"].chunks[0].value_max += 1)) },
  { ...TAKEN, name: "an exchange's amount that is not a number", code: "value.finite", make: (b) => b.array("level-exchange-amount-s0", (a) => (a[7 * 12] = Number.NaN)) },
  { ...TAKEN, name: "an exchange's body read before its birth", code: "lifetime.sample", make: (b) => b.array("level-exchange-valid-s0", (m) => (m[1 * 7 + 3] = 1)) },
  { ...TAKEN, name: "an exchange in a run that does not require field_exchange@1", code: "capability.undeclared", make: dropped("field_exchange@1") },
  // A population's members (revision 2.0, step 6): each entry names its population's epoch, and holds as many members.
  { ...CROWD, name: "a population's exchange whose entry names no epoch of its population", code: "population.track", make: (b) => b.view((v) => delete trackOf(v, "swarm-exchange").segments[0].population_epoch) },
  { ...CROWD, name: "a population's exchange whose entry lies outside its population's epoch", code: "population.track", make: (b) => b.view((v) => (trackOf(v, "swarm-exchange").segments[0].population_epoch = "q1")) },
  { ...CROWD, name: "a population's exchange of another number of members than its epoch", code: "population.track", also: ["population.table"], make: (b) => b.view((v) => (domainOf(v, "swarm").epochs[0].member_count = 4)) },
  { ...CROWD, name: "a population's member's exchange read before its birth", code: "lifetime.sample", make: (b) => {
    b.array("swarm-q0-born", (f) => (f[2] = 1));
    b.array("swarm-q0-birth_s", (s) => (s[2] = 0.3));
    b.array("swarm-q1-born", (f) => (f[1] = 1));
    b.array("swarm-q1-birth_s", (s) => (s[1] = 0.3));
  } },
  // Two entries of a track whose arrays are swapped: each holds another epoch's count and the other segment's times. The
  // count alone is said, as neither validator reads the rows of an entry it has not held (D490; until 9 December 2026 the
  // tools' validator said chunk.time as well).
  { ...CURVE, name: "two entries of a curve's track whose arrays are swapped", code: "track.epoch", make: (b) => b.view((v) => {
    const s = trackOf(v, "curve-0-centerline").segments;
    [s[0].arrays, s[1].arrays] = [s[1].arrays, s[0].arrays];
  }) },
  { ...BODIES, name: "two entries of a population's track whose arrays are swapped", code: "population.track", make: (b) => b.view((v) => {
    const s = trackOf(v, "sizes").segments;
    [s[0].arrays, s[1].arrays] = [s[1].arrays, s[0].arrays];
  }) },
  // A large sheet's seams (revision 2.0, step 6): their places in the frame of the surface whose faces are the members
  // their junctions join (the lead, 9 December 2026), carrying the origin their population states (seam_origin).
  { ...COMPACT, name: "a population's seams that carry no origin", code: "population.table", make: (b) => b.view((v) => delete domainOf(v, "joins").seam_origin) },
  { ...COMPACT, name: "a seam's origin on a population that gives no seam", code: "population.table", make: (b) => b.view((v) => (domainOf(v, "bath-joins").seam_origin = { kind: "simulated", says: "Invented." })) },
  { ...COMPACT, name: "a seam's origin of no kind of the contract", code: "origin.kind", make: (b) => b.view((v) => (domainOf(v, "joins").seam_origin = { kind: "guessed", says: "Invented." })) },
  { ...COMPACT, name: "seams of junctions between members no surface's faces are", code: "population.table", make: (b) => b.view((v) => delete domainOf(v, "sheet-0-surface").epochs[0].face_population) },
  { ...COMPACT, name: "seams of junctions between members of a population other than the one a sound surface's faces are", code: "population.table", make: (b) => {
    // Another population of four cells, its tables copies of the cells' own under ids of their own, names the sheet's faces.
    b.index((i) => {
      for (const id of Object.keys(i.arrays).filter((id) => id.startsWith("cells-c0-"))) {
        i.arrays[`other-${id}`] = { ...structuredClone(i.arrays[id]), array_id: `other-${id}` };
        ownBytes(b, i, `other-${id}`);
      }
    });
    b.view((v) => {
      const other = structuredClone(domainOf(v, "cells"));
      other.domain_id = "other-cells";
      for (const epoch of other.epochs) for (const role of Object.keys(epoch.arrays)) epoch.arrays[role] = `other-${epoch.arrays[role]}`;
      v.domains.push(other);
      domainOf(v, "sheet-0-surface").epochs[0].face_population.domain_id = "other-cells";
    });
  } },
  { ...COMPACT, name: "a seam_origin on a population that joins none", code: "population.table", make: (b) => b.view((v) => (domainOf(v, "cells").seam_origin = { kind: "simulated", says: "Invented." })) },
  // Body models (revision 2.0, step 8; BODY_MODELS.md, "What a validator would hold"), each under one code.
  { ...ROD, name: "body models in a run that does not require body_model@1", code: "capability.undeclared", make: dropped("body_model@1") },
  { ...ROD, name: "body models that are not a list", code: "body.model", make: (b) => b.view((v) => (v.body_models = { model: modelOf(v) })) },
  { ...ROD, name: "a body model with a field of no body model", code: "body.model", make: (b) => b.view((v) => (modelOf(v).colour = "red")) },
  { ...ROD, name: "a body model with no origin", code: "body.model", make: (b) => b.view((v) => delete modelOf(v).origin) },
  { ...ROD, name: "a body model of an entity the view does not declare", code: "body.model", make: (b) => b.view((v) => (modelOf(v).entity_id = "rod-9")) },
  { ...ROD, name: "two body models of one entity", code: "body.model", make: (b) => b.view((v) => v.body_models.push({ ...structuredClone(modelOf(v)), body_model_id: "rod-0-again" })) },
  { ...ROD, name: "a body model of a kind the registry does not name", code: "body.model", make: (b) => b.view((v) => (modelOf(v).kind = "coccus")) },
  // Found by step 8's sweeps, where the tools' validator stopped with a TypeError: a kind that is a list (a lookup in the
  // registry by an unhashable key), and a place's or a state's track whose entities are not a list of ids.
  { ...ROD, name: "a body model whose kind is a list", code: "body.model", make: (b) => b.view((v) => (modelOf(v).kind = ["rod_bacterium"])) },
  { ...ROD, name: "a place's track whose entities are not a list", code: "body.model", also: ["track.array", "track.entity"], make: (b) => b.view((v) => (v.tracks.find((track) => track.track_id === "rod-level").entity_ids = 7)) },
  { ...ROD, name: "a state's track whose entities are an object", code: "body.model", also: ["track.array", "track.entity"], make: (b) => b.view((v) => (v.tracks.find((track) => track.track_id === "part-state").entity_ids = { x: 1 })) },
  { ...ROD, name: "a body model with a port its kind does not have (centreline)", code: "body.model", make: (b) => b.view((v) => (modelOf(v).ports.centreline = { track_id: "rod-path" })) },
  { ...ROD, name: "a body model with no shape, which every kind requires", code: "body.model", make: (b) => b.view((v) => delete modelOf(v).ports.shape) },
  { ...ROD, name: "a body model with no pose, which its kind requires", code: "body.model", make: (b) => b.view((v) => delete modelOf(v).ports.pose) },
  { ...ROD, name: "a pose bound to a frame that is not the body's", code: "body.model", make: (b) => b.view((v) => (modelOf(v).ports.pose.frame_id = "part-0-frame")) },
  { ...ROD, name: "a shape bound to a shape of another entity", code: "body.model", make: (b) => b.view((v) => (modelOf(v).ports.shape.representation_id = "part-0-pointer")) },
  { ...ROD, name: "a shape bound to a form the kind does not accept", code: "body.model", make: (b) => b.view((v) => (modelOf(v).ports.shape.representation_id = "rod-mark")) },
  { ...ROD, name: "a shape that stands for a surface the kind does not list", code: "body.model", make: (b) => b.view((v) => (modelOf(v).ports.shape.stands_for = "cell_wall")) },
  { ...ROD, name: "a turning part bound to a frame that does not hang from the body's by a phase", code: "body.model", make: (b) => b.view((v) => (modelOf(v).ports.turning[0].frame_id = "rod-frame")) },
  { ...ROD, name: "a turning part bound to an entity that is not its frame's", code: "body.model", make: (b) => b.view((v) => (modelOf(v).ports.turning[0].entity_id = "part-1")) },
  { ...ROD, name: "a turning part of a role the kind does not name", code: "body.model", make: (b) => b.view((v) => (modelOf(v).ports.turning[0].role = "pilus")) },
  { ...ROD, name: "a turning part that leaves by neither end of its axis", code: "body.model", make: (b) => b.view((v) => (modelOf(v).ports.turning[0].leaves = "sideways")) },
  { ...ROD, name: "a turning part with a foot of no kind", code: "body.model", make: (b) => b.view((v) => (modelOf(v).ports.turning[0].foot = "floating")) },
  { ...PLACED, name: "a foot on a mount the run declares an illustration", code: "body.model", make: (b) => b.view((v) => (modelOf(v).ports.turning[0].foot = "mount")) },
  { ...ROD, name: "a turning part's state that is no quantity with categories", code: "body.model", make: (b) => b.view((v) => (modelOf(v).ports.turning[0].state_track_id = "rod-level")) },
  { ...ROD, name: "one frame bound twice", code: "body.model", make: (b) => b.view((v) => (modelOf(v).ports.turning[1] = { ...modelOf(v).ports.turning[0] })) },
  { ...ROD, name: "a place of the body shown with a quantity of the turning parts", code: "body.model", make: (b) => b.view((v) => (modelOf(v).ports.places[0].track_id = "part-state")) },
  { ...ROD, name: "a place the kind does not name", code: "body.model", make: (b) => b.view((v) => (modelOf(v).ports.places[0].place = "flagellum")) },
  { ...ROD, name: "a display the place does not take", code: "body.model", make: (b) => b.view((v) => (modelOf(v).ports.places[0].display = "beads")) },
  { ...ROD, name: "a tint of a quantity of a role a tint does not take (a rate)", code: "body.model", make: (b) => b.view((v) => (modelOf(v).ports.places[0].track_id = "rod-speed")) },
  { ...ROD, name: "beads of a rate that is neither signed nor directed", code: "body.model", make: (b) => b.view((v) => {
    // The rod's speed, a rate with no sign, made a quantity of part 0, at the motor of the parts.
    trackOf(v, "rod-speed").entity_ids = ["part-0"];
    modelOf(v).ports.places = [{ track_id: "rod-speed", place: "motor", display: "beads" }];
  }) },
  // The same rate made directed, one of the three words (the final pass): beads take a rate that is signed or directed
  // (the lead, 9 December 2026), so the display is not refused; only `directed` on a part that is no junction's end is,
  // with the junctions@1 it needs. Both validators had read `directed` as `true`, which is never one of its words, so
  // they refused it as body.model too.
  { ...ROD, name: "beads of a rate that is directed and has no sign", code: "quantity.field", also: ["capability.undeclared"], make: (b) => b.view((v) => {
    Object.assign(trackOf(v, "rod-speed"), { entity_ids: ["part-0"] }).quantity.directed = "from_to";
    modelOf(v).ports.places = [{ track_id: "rod-speed", place: "motor", display: "beads" }];
  }) },
  { ...ROD, name: "a body model whose origin is not illustrative", code: "body.model", make: (b) => b.view((v) => (modelOf(v).origin.kind = "simulated")) },
  { ...ROD, name: "a body model whose origin is of no kind of the contract", code: "origin.kind", make: (b) => b.view((v) => (modelOf(v).origin.kind = "guessed")) },
  { ...ROD, name: "a body model's taxon that is true", code: "body.model", make: (b) => b.view((v) => (modelOf(v).taxon = true)) },
  { ...ROD, name: "a body model's taxon in words", code: "body.model", make: (b) => b.view((v) => (modelOf(v).taxon = "83333")) },
  { ...ROD, name: "a body model's taxon with a fraction part", code: "body.model", make: (b) => b.view((v) => (modelOf(v).taxon = 83333.5)) },
  { ...ROD, name: "a body model's taxon of 0", code: "body.model", make: (b) => b.view((v) => (modelOf(v).taxon = 0)) },
  { ...ROD, name: "a body model's taxon too large for a 64-bit number", code: "value.finite", make: (b) => (b.view((v) => (modelOf(v).taxon = "BIG")), asText(b.viewFile(), "1e400")) },
  { ...ROD, name: "an entity's taxon that is true", code: "entity.field", make: (b) => b.view((v) => (v.entities[0].taxon = true)) },
  { ...ROD, name: "a subject's taxon in words", code: "manifest.field", make: (b) => b.manifest((m) => (m.subjects[0].taxon = "83333")) },
  // What models a part (revision 2.0, step 8; MODELLED_PARTS.md, "What the validators would hold" and the component's).
  { ...SHAFT, name: "pieces on a recording reduction", code: "detail.field", make: (b) => b.view((v) => (v.detail.recording_reduction[0].pieces = [{ id: "example.model.driven_shaft@1", role: "model" }])) },
  { ...SHAFT, name: "a label on a rendering representation", code: "detail.field", make: (b) => b.view((v) => (v.detail.rendering_representation[0].label = "The body")) },
  { ...SHAFT, name: "reads on a recording reduction", code: "detail.field", make: (b) => b.view((v) => (v.detail.recording_reduction[0].reads = { tracks: ["shaft-phase"] })) },
  { ...SHAFT, name: "pieces that are an empty list", code: "detail.field", make: (b) => b.view((v) => (entryOf(v, "speed-rule").pieces = [])) },
  { ...SHAFT, name: "a piece with a field of no piece", code: "detail.field", make: (b) => b.view((v) => (entryOf(v, "speed-rule").pieces[0].link = "https://example.org/")) },
  { ...SHAFT, name: "a piece whose id has no @", code: "detail.field", make: (b) => b.view((v) => (entryOf(v, "speed-rule").pieces[0].id = "example.model.driven_shaft")) },
  { ...SHAFT, name: "a piece whose namespace has a capital", code: "detail.field", make: (b) => b.view((v) => (entryOf(v, "speed-rule").pieces[0].id = "Example.model.driven_shaft@1")) },
  { ...SHAFT, name: "a piece whose version has a leading zero", code: "detail.field", make: (b) => b.view((v) => (entryOf(v, "speed-rule").pieces[0].id = "example.model.driven_shaft@01")) },
  { ...SHAFT, name: "a piece whose id is one word alone", code: "detail.field", make: (b) => b.view((v) => (entryOf(v, "speed-rule").pieces[0].id = "driven_shaft@1")) },
  { ...SHAFT, name: "a piece of a role there is not", code: "detail.field", make: (b) => b.view((v) => (entryOf(v, "speed-rule").pieces[0].role = "solver")) },
  { ...SHAFT, name: "one piece named twice in an entry", code: "detail.field", make: (b) => b.view((v) => entryOf(v, "speed-rule").pieces.push({ ...entryOf(v, "speed-rule").pieces[0] })) },
  { ...SHAFT, name: "a piece in the engine's namespace in a package of invented numbers", code: "name.reserved", make: (b) => b.view((v) => (entryOf(v, "speed-rule").pieces[0].id = "cells.model.resolved_pump_tissue@3")) },
  { ...SHAFT, name: "numbers as it ran that are an empty list", code: "detail.field", make: (b) => b.view((v) => (entryOf(v, "speed-rule").parameters = [])) },
  { ...SHAFT, name: "a number as it ran with no source", code: "detail.field", make: (b) => b.view((v) => delete entryOf(v, "speed-rule").parameters[0].source) },
  { ...SHAFT, name: "a number as it ran of a parameter the manifest does not declare", code: "run.parameters", make: (b) => b.view((v) => (entryOf(v, "speed-rule").parameters[0].parameter_id = "stiffness")) },
  { ...SHAFT, name: "one parameter given twice in an entry", code: "detail.field", make: (b) => b.view((v) => entryOf(v, "speed-rule").parameters.push({ ...entryOf(v, "speed-rule").parameters[0] })) },
  { ...SHAFT, name: "a number as it ran of no kind a parameter may have", code: "run.parameters", make: (b) => b.view((v) => (entryOf(v, "speed-rule").parameters[1].value = null)) },
  { ...SHAFT, name: "a number as it ran too large for a 64-bit number", code: "value.finite", make: (b) => (b.view((v) => (entryOf(v, "speed-rule").parameters[1].value = "BIG")), asText(b.viewFile(), "1e400")) },
  { ...SHAFT, name: "a number as it ran whose source is no words", code: "detail.field", make: (b) => b.view((v) => (entryOf(v, "speed-rule").parameters[0].source = " ")) },
  { ...SHAFT, name: "a number as it ran other than its run's", code: "detail.field", make: (b) => b.view((v) => (entryOf(v, "speed-rule").parameters[0].value = 2)) },
  // The kind before the value (answer 4), both ways: true is not the run's 1 (drag-1's drag), and 0 is not the run's false.
  { ...SHAFT, name: "a number as it ran that is true where its run gives 1", code: "detail.field", make: (b) => b.view((v) => (entryOf(v, "speed-rule").parameters[0].value = true)) },
  { ...COMPARED, name: "a number as it ran that is 0 where its run gives false", code: "detail.field", make: (b) => b.view((v) => (entryOf(v, "shaft-model").parameters = [{ parameter_id: "setting_held", value: 0, source: "Invented" }])) },
  { ...SHAFT, name: "a label that is empty", code: "detail.field", make: (b) => b.view((v) => (entryOf(v, "invented").label = "")) },
  { ...SHAFT, name: "a label that is not words", code: "detail.field", make: (b) => b.view((v) => (entryOf(v, "invented").label = 7)) },
  { ...SHAFT, name: "reads that is an empty object", code: "detail.field", make: (b) => b.view((v) => (entryOf(v, "invented").reads = {})) },
  { ...SHAFT, name: "reads with a key it does not have", code: "detail.field", make: (b) => b.view((v) => (entryOf(v, "invented").reads.event_kinds = ["example.torque_set"])) },
  { ...SHAFT, name: "sets with a key it does not have", code: "detail.field", make: (b) => b.view((v) => (entryOf(v, "invented").sets.fields = ["level"])) },
  { ...SHAFT, name: "reads of an empty list of tracks", code: "detail.field", make: (b) => b.view((v) => (entryOf(v, "invented").reads.tracks = [])) },
  { ...SHAFT, name: "reads of a track the view does not declare", code: "detail.field", make: (b) => b.view((v) => (entryOf(v, "invented").reads.tracks = ["shaft-pressure"])) },
  { ...SHAFT, name: "reads of one track twice", code: "detail.field", make: (b) => b.view((v) => (entryOf(v, "invented").reads.tracks = ["shaft-phase", "shaft-phase"])) },
  { ...SHAFT, name: "reads of a field the view does not declare", code: "detail.field", make: (b) => b.view((v) => (entryOf(v, "invented").reads.fields = ["level"])) },
  { ...SHAFT, name: "sets of a track the view does not declare", code: "detail.field", make: (b) => b.view((v) => entryOf(v, "invented").sets.tracks.push("shaft-pressure")) },
  { ...SHAFT, name: "sets of a kind of event not written <namespace>.<word>", code: "detail.field", make: (b) => b.view((v) => (entryOf(v, "invented").sets.event_kinds = ["torque set"])) },
  { ...SHAFT, name: "sets of a kind of event in the engine's namespace in a package of invented numbers", code: "name.reserved", make: (b) => b.view((v) => (entryOf(v, "invented").sets.event_kinds = ["cells.control_set"])) },
  // Revision 2.0, step 7 (PRESENTATION.md): what is wrong with the file of the document of hints is a problem, and fatal
  // (answer 19), each as it is of every document; what is wrong in its meaning is a note (DROPPED, below).
  { ...COMPARED, name: "a presentation that is no object", code: "manifest.field", make: (b) => b.manifest((m) => (m.presentation = NAMES.presentation.file)) },
  { ...COMPARED, name: "a presentation whose file leaves the package", code: "path.form", make: (b) => b.manifest((m) => (m.presentation.file = "../presentation.json")) },
  { ...COMPARED, name: "a presentation whose file is not there", code: "path.missing", also: ["document.missing"], make: (b) => b.manifest((m) => (m.presentation.file = "hints.json")) },
  { ...COMPARED, name: "a presentation whose file is a folder", code: "path.kind", make: (b) => (rmSync(b.hintsFile()), mkdirSync(b.hintsFile())) },
  { ...COMPARED, name: "a presentation over its cap of 256 KiB", code: "size.cap", make: (b) => b.hints((d) => (d.says = "words ".repeat(50000))) },
  { ...COMPARED, name: "a presentation that is not JSON", code: "json.invalid", make: (b) => writeFileSync(b.hintsFile(), "{ not JSON\n") },
  { ...COMPARED, name: "a path of a machine in a presentation", code: "machine.path", make: (b) => b.hints((d) => (d.says = "Written at /srv/runs/abc.")) },
  { ...COMPARED, name: "a presentation whose length and digest the manifest does not give", code: "document.missing", make: (b) => b.manifest((m) => (m.presentation.documents = {})) },
  { ...COMPARED, name: "a presentation changed under the manifest's digest", code: "document.digest", stamp: false, make: (b) => b.hints((d) => (d.says = "Other words.")) },
  // The lead's review of 10 December 2026. B1: an exchange's entity_ids that are not its bodies' ids, its arrays over no
  // places so that they fit; each stopped one validator or both (a KeyError or a TypeError) or the two said different
  // codes. Now track.entity in both, and its entries not read.
  ...[["left out", undefined], ["null", null], ["a number", 5], ["true", true], ["an empty string", ""], ["an object", {}]].map(([kind, ids]) => ({ ...TAKEN, name: `an exchange's entity_ids ${kind}, its arrays over no places (B1)`, code: "track.entity", make: unheldExchange(ids) })),
  // B4: a path with a part of 300 characters, which the system cannot reach (ENAMETOOLONG, out of the tools' validator):
  // a file that is not there, as the reader says it.
  { ...TURNS, name: "a view's path with a part of 300 characters (B4)", code: "path.missing", also: ["document.missing", "index.field"], make: (b) => b.manifest((m) => (m.runs[0].view = `runs/${"a".repeat(300)}/view.json`)) },
  // F2 of the search, agreed by the lead: an array has at most NAMES.limits.axes (8) axes, said before any product of its
  // shape is taken.
  { ...TURNS, name: "an array of 9 axes (F2 of the search)", code: "array.descriptor", make: (b) => b.index((i) => (i.arrays.nine = { array_id: "nine", dtype: "uint8", byte_order: "little", order: "C", shape: Array(9).fill(1), axes: Array.from({ length: 9 }, (_, k) => `a${k}`), index_maps: {}, chunks: [{ resource: "data/segment-0000-0000.bin", row_start: 0, row_count: 1, byte_offset: 0, byte_length: 1 }] })) },
  // F3 of the search, agreed by the lead on 10 December 2026: no chunk shares bytes of a data file with another, every
  // chunk of an overlap chunk.bounds, said from the descriptors before any byte is read, and its array not read on: a
  // twin of an array; a play chunk that says it is a member of a .npz over another's bytes, refused as its bytes are
  // read (B1 of the bounds round's search: a kind passed around the sweep); and, below, an array named "0" over
  // another's bytes whose time bound is wrong, both refused in both validators whatever their order (A2: the two took
  // different arrays of the tie). And the bytes a run's fields declare said from their descriptors alone (size.cap),
  // before any mask or row of them is read.
  { ...TURNS, name: "an array over the bytes of another (F3 of the search)", code: "chunk.bounds", make: (b) => b.index((i) => (i.arrays.twin = { ...structuredClone(i.arrays["shaft-phase-values"]), array_id: "twin" })) },
  { ...TURNS, name: "a play chunk of kind npz_member over the bytes of another (B1 of the bounds round's search)", code: "chunk.bounds", make: (b) => b.index((i) => {
    i.arrays.twin = { ...structuredClone(i.arrays["shaft-phase-values"]), array_id: "twin" };
    i.arrays.twin.chunks[0].kind = "npz_member";
  }) },
  // A3 of the bounds round's search: past NAMES.limits.places, the paths of a machine said are those the reader walks
  // first (an array index first): "/home/x" holding a number not finite, written before keys 0 to 15 that each hold a
  // path, is in the last line, and so is not value.finite (the tools said their own first 16, and value.finite alone).
  { ...TURNS, name: "17 paths of a machine, an array index after one holding a number not finite (A3 of the bounds round's search)", code: "machine.path", make: (b) => {
    const file = b.viewFile(), text = readFileSync(file, "utf8").trimEnd(), paths = Array.from({ length: 16 }, (_, k) => `"${k}":"/home/y"`).join(",");
    writeFileSync(file, `${text.slice(0, -1)},"z":{"/home/x":1e400,${paths}}}\n`);
  } },
  { ...TURNS, name: "an array named 0 over the bytes of another whose time bound is wrong (A2 of the bounds round's search)", code: "chunk.bounds", make: (b) => b.index((i) => {
    i.arrays["0"] = { ...structuredClone(i.arrays["shaft-phase-values"]), array_id: "0" };
    i.arrays["shaft-phase-values"].chunks[0].time_max_s += 1;
  }) },
  { ...TAKEN, name: "a field's samples declared past the limit of a run's fields (F3 of the search)", code: "size.cap", also: ["chunk.length"], make: (b) => b.index((i) => { const d = i.arrays["level-s0"]; d.shape = [d.shape[0], ...d.shape.slice(1).map(() => 4096)]; }) },
  // NB1: a pair's member whose number a uint32 does not hold, taken by its form before. NB2: an integer of 4,301 digits,
  // more than Python's int() reads (json.invalid in the tools' validator before, value.finite in the reader).
  { of: "field-exchange-paired", run: "taken", name: "a pair's member whose number a uint32 does not hold (NB1)", code: "comparison.pair", make: (b) => b.manifest((m) => (m.comparisons.at(-1).pairs.entities[0].crowd = "swarm:4294967296")) },
  // The D3 round: a comparison that pairs entities, looked up in a run whose view declares an entity whose id is a list
  // (the tools' look-up, declares, took every id into a set, and a list is no key of one: TypeError at bc7debf7f).
  { of: "field-exchange-paired", run: "taken", name: "a pair looked up in a view with an entity whose id is a list", code: "entity.id", make: (b) => b.view((v) => v.entities.push({ ...v.entities[0], id: [] })) },
  { ...GRID, name: "a grid's spacing of 4,301 digits (NB2)", code: "value.finite", make: (b) => (b.view((v) => (gridOf(v).spacing[2] = "BIG")), asText(b.viewFile(), `1${"0".repeat(4300)}`)) },
];
// Breaches of a source package, which only the tools' validator reads.
const SOURCE_BREACHES = [
  { of: "comparisons", name: "a comparison of a case that no run and no pick has, in a source package", code: "comparison.case", make: (folder) => edit(path.join(folder, NAMES.manifest_file), (m) => m.comparisons[1].cases.push("nowhere")) },
  { of: "driven-shaft", name: "an .npz member that is not there", code: "npz.member", make: (folder) => edit(path.join(folder, "runs", "drag-2", "source_arrays.json"), (i) => (i.arrays["phase-s0"].chunks[0].source.member = "another")) },
  { of: "driven-shaft", name: "a source chunk located as a play chunk is", code: "chunk.source", make: (folder) => edit(path.join(folder, "runs", "drag-1", "source_arrays.json"), (i) => (i.arrays["phase-s0"].chunks[0] = { resource: "data/native-0000.bin", byte_offset: 0, byte_length: 1032, row_start: 0, row_count: 129, time_min_s: 0, time_max_s: 2 })) },
  { of: "gaps", name: "a run with both a source index and a play index", code: "run.entry", make: (folder) => edit(path.join(folder, NAMES.manifest_file), (m) => (m.runs[0].replay = "runs/masked/replay.json")) },
  { of: "driven-shaft", name: "a source array that maps its sample axis (O29)", code: "array.descriptor", make: (folder) => edit(path.join(folder, "runs", "drag-1", "source_arrays.json"), (i) => (i.arrays["phase-s0"].index_maps.sample = Array.from({ length: i.arrays["phase-s0"].shape[0] }, (_, k) => `t${k}`))) },
  { of: "gaps", name: "a refused pick whose source document gives no reason", code: "refused.file", make: (folder) => edit(path.join(folder, "runs", "refused", "REFUSED.json"), (d) => (d.reason = "")) },
  // A source package states no reduction of the packaging: no packager has made one yet.
  { of: "driven-shaft", name: "a recording reduction of the packaging in a source package", code: "detail.field", make: (folder) => edit(path.join(folder, "runs", "drag-1", "view.json"), (v) => (v.detail.recording_reduction[0].stage = "packaging")) },
  // A source package is read for a path of a machine as a play package is: every JSON document of it.
  { of: "many-turns", name: "a path of a machine in a source manifest", code: "machine.path", make: (folder) => edit(path.join(folder, NAMES.manifest_file), (m) => (m.provenance.says = "written at /srv/runs/abc")) },
  { of: "many-turns", name: "a path of a machine in a source view", code: "machine.path", make: (folder) => edit(path.join(folder, "runs", "turns-a", "view.json"), (v) => v.unavailable.push({ quantity: "heat", reason: "kept at /mnt/somewhere/run" })) },
  { of: "many-turns", name: "a path of a machine in the document a source view's provenance names", code: "machine.path", make: (folder) => edit(path.join(folder, "runs", "turns-a", "evidence.json"), (d) => d.references.push("/srv/runs/abc")) },
  { of: "many-turns", name: "a document a source view's provenance names that is not JSON", code: "json.invalid", make: (folder) => writeFileSync(path.join(folder, "runs", "turns-a", "evidence.json"), "{ not JSON\n") },
  // A surface at the source level, held as at the play level.
  { of: "sheet", name: "a face whose entity is not declared, in a source package", code: "surface.entities", make: (folder) => edit(path.join(folder, "runs", "sheet-a", "view.json"), (v) => (v.domains[0].epochs[0].face_entity_ids[3] = "cell-9")) },
  { of: "surface", name: "a moving surface's epoch with no track of its vertices, in a source package", code: "surface.vertices", make: (folder) => edit(path.join(folder, "runs", "surface-b", "view.json"), withoutVertices) },
  // Storage (revision 2.0, step 4), at the source level as at the play level: a raw chunk and an .npz member's.
  { of: "driven-shaft", name: "a source chunk whose most is below the most of its values read", code: "chunk.range", make: (folder) => edit(path.join(folder, "runs", "drag-1", "source_arrays.json"), (i) => (i.arrays["work-s0"].chunks[0].value_max = 8191)) },
  { of: "driven-shaft", name: "an .npz member's chunk whose least is above the least of its values read", code: "chunk.range", make: (folder) => edit(path.join(folder, "runs", "drag-2", "source_arrays.json"), (i) => (i.arrays["work-s0"].chunks[0].value_min = 1)) },
  { of: "many-turns", name: "a source array that still maps its entity axis", code: "array.descriptor", make: (folder) => edit(path.join(folder, "runs", "turns-a", "source_arrays.json"), (i) => (i.arrays["shaft-phase-values"].index_maps.entity = ["shaft-0"])) },
  // A population (revision 2.0, step 5) at the source level, held as at the play level.
  { of: "junctions-compact", name: "a junction's end given both by its column and by its constant, in a source package", code: "population.table", make: (folder) => edit(path.join(folder, "runs", "junctions-a", "view.json"), (v) => (domainOf(v, "node-joins").from_entity_id = "bath-0")) },
  { of: "field-grid", name: "a field's levels in a source package, which only a packager makes", code: "field.level", make: (folder) => edit(path.join(folder, "runs", "solved", "view.json"), (v) => (v.tracks.find((track) => track.track_id === "solved-level-samples").segments[0].levels = [{ factor: 2, value: "solved-level-s0", validity: "solved-level-valid-s0" }])) },
  { of: "many-turns", name: "a source array that gives bricks, which only a packager would cut", code: "chunk.brick", make: (folder) => (["experiment_package.json", "runs/turns-a/view.json"].forEach((name) => edit(path.join(folder, name), (d) => d.required_capabilities.push("array_bricks@1"))), edit(path.join(folder, "runs", "turns-a", "source_arrays.json"), (i) => (i.arrays["sparse-angle-values"].bricks = [1]))) },
];

/**
 * What each run of a package says when checked whole, asked for nothing first and then asked for its first field's rows
 * at its end and its start first (RunView.fieldRowsFirst): [plain, asked], each a list of each run's state, problems
 * and notes, every code, place and word in order. The order a page asks for rows in changes nothing said.
 */
async function saidBothWays(folder) {
  const out = [];
  for (const asking of [false, true]) {
    const pkg = await openPackage(folderResolver(folder)), said = [];
    for (const entry of pkg.runs) {
      const run = await pkg.openRun(entry.run_id).catch((error) => error);
      if (!run?.verify) {
        said.push(String(run?.code ?? run));
        continue;
      }
      const field = run.read?.grids?.entries?.[0]?.field;
      if (asking && field) run.fieldRowsFirst([{ fieldId: field, time: run.end }, { fieldId: field, time: run.start }]);
      await run.verify();
      said.push(JSON.stringify([run.id, run.check?.state ?? null, ...[run.problems, run.notes].map((list) => list.map((item) => [item.code, item.file, item.field, item.says]))]));
    }
    out.push(said);
  }
  return out;
}

test("the two validators pass the sound packages and give the same code for each breach", async () => {
  const sound = [...FIXTURES, "many-turns-small", "body-with-part-flipped", "curve-indexed", "body-with-part-held", "sheet-whole-counts", "forms-other", "driven-shaft-negative-zero", "driven-shaft-float32", "junctions-compact-reordered", "junctions-compact-category", "field-exchange-paired"].map((name) => path.join(play, name));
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
  // The packages with a field on a grid, whose whole check a page may ask for rows first: each said word for word and in
  // order whether asked or not, sound and broken (the rows asked first held before the tracks' rows, 12 December 2026).
  const gridded = new Set();
  for (const name of FIXTURES) {
    const pkg = await openPackage(folderResolver(path.join(play, name)));
    for (const entry of pkg.runs) if ((await pkg.openRun(entry.run_id)).read?.grids?.entries?.length) gridded.add(name);
  }
  assert.ok(gridded.has("field-grid") && gridded.has("bodies-in-medium"), [...gridded].join(", "));
  for (const name of gridded) {
    const [plain, asked] = await saidBothWays(path.join(play, name));
    assert.deepEqual(asked, plain, `${name}, asked for rows first`);
  }
  const known = new Set(Object.keys(JSON.parse(tool("check_replay_package.py", "--codes", "--json").stdout)));
  // Every row is held before the test says what is wrong, so that one run names every row that fails.
  const wrong = [];
  for (const [k, breach] of BREACHES.entries()) {
    // A row's one code, and what else its one fault cannot help breaking where it says so (`also`).
    const wanted = [breach.code, ...(breach.also ?? [])].sort();
    const theirs = codesOf(reports[clean + k]), ours = codesOf(await checkPackage(folderResolver(folders[k])));
    if (JSON.stringify(theirs) !== JSON.stringify(wanted)) wrong.push(`the tools' validator on ${breach.name}: ${JSON.stringify(theirs)}, ${JSON.stringify(reports[clean + k].problems.map((item) => item.says))}`);
    if (JSON.stringify(ours) !== JSON.stringify(wanted)) wrong.push(`the reader's validator on ${breach.name}: ${JSON.stringify(ours)}`);
    if (gridded.has(breach.of)) {
      const [plain, asked] = await saidBothWays(folders[k]);
      if (JSON.stringify(asked) !== JSON.stringify(plain)) wrong.push(`the reader's words on ${breach.name}, asked for rows first: ${JSON.stringify(asked).slice(0, 300)} where asked for none: ${JSON.stringify(plain).slice(0, 300)}`);
    }
    for (const code of wanted) assert.ok(known.has(code));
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
  // A package of an earlier revision is named as one by both validators, and the reader says so of the whole package.
  const earlier = BREACHES.findIndex((breach) => breach.name === "a manifest of an earlier revision of this contract");
  const older = / That is a format of an earlier revision of the spatial replay \(revision 1\.6 or 1\.7\), which this reader no longer reads\.$/;
  assert.match(reports[clean + earlier].problems[0].says, older);
  assert.match((await checkPackage(folderResolver(folders[earlier]))).problems[0].says, older);
  assert.equal((await openPackage(folderResolver(folders[earlier]))).blocked, "This is a package of an earlier revision of the spatial replay (cells.experiment_package@2, of revision 1.6 or 1.7), which this viewer no longer reads.");
  // A source package is not played: the reader names the packager.
  assert.deepEqual(codesOf(await checkPackage(folderResolver(sources[0]))), ["manifest.level"]);
});

// The lead's review of 10 December 2026, B2 and B3: work that a package's numbers ask for past its bytes, each validator
// held to a time limit the old walks run far past. B2: an array of no rows whose bricks are 2000 along each of three axes
// (a play package otherwise sound), where the tools' validator made each of 8,000,000,000 bricks' places and the
// reader's ran out of stack. B3: a level of the factor 4096 of a grid of one cell, which a valid package may give and
// the tools' validator made by walking 4096**3 offsets; and each level the tools' validator makes is the reader's
// levelMade bit for bit, on a grid whose high edges leave partial coarse cells, at factors 2 to 16 (past the grid), with
// 1 and 3 members, in 32 and 64 bits.
const LEVEL_ROWS = `
import json, sys
from array import array
sys.path.insert(0, sys.argv[1])
from cells.records import spatial_replay_validate as V
out = []
for cells, per, factor, dtype, values in json.load(sys.stdin):
    made, valid = V.level_row(array("d" if dtype == "float64" else "f", values), None, cells, per, factor, "cell", dtype)
    out.append([list(made), list(valid)])
json.dump(out, sys.stdout)
`;
// Its timeout: thirty minutes flat, not the sum of its 40 caps (two for the bricks, two for the levels, two for each of the
// 17 planted packages and two for the one kept whole: 80 minutes), so that a walk that never ends is ended within a
// gate's patience. Whole, it took 42 to 76 s on a machine at a load of 35 to 50 and 327 s at a load of 60.
test("work a package's numbers ask for past its bytes is bounded in both validators (B2, B3 of the lead's review)", { timeout: 1_800_000 }, async (t) => {
  const folder = path.join(scratch, "bounded", "bricks");
  cpSync(path.join(play, GRID.of), folder, { recursive: true });
  const unused = { array_id: "no-rows-bricked", dtype: "float32", byte_order: "little", order: "C", shape: [0, 2000, 2000, 2000], axes: ["sample", "z", "y", "x"], index_maps: {}, bricks: [1, 1, 1], chunks: [] };
  breaker(folder, GRID.run).index((i) => (i.arrays[unused.array_id] = unused));
  restamp(folder);
  const said = python([path.join(TOOLS, "check_replay_package.py"), "--json", folder], { timeout: TOOLS_CAP });
  assert.equal(said.signal, null, `the tools' validator ran past ${TOOLS_CAP / 1000} s on bricks of no rows`);
  assert.deepEqual([JSON.parse(said.stdout)].flat()[0].problems, []);
  // The measure can fail: a walk of the test's own that takes a known 0.3 s of the process's processor time is past a
  // bound of 0.1 s (so a bound that never trips is found).
  {
    const start = process.cpuUsage(), until = start.user + 300_000;
    while (process.cpuUsage().user < until);
    assert.throws(() => withinCpu(start, 0.1, "the planted walk"), assert.AssertionError);
  }
  let started = performance.now(), cpu = process.cpuUsage();
  assert.deepEqual(await checkPackage(folderResolver(folder)), { readable: true, problems: [], notes: [] });
  const bricks = withinCpu(cpu, CPU_BOUND.bricks, "the reader's validator on bricks of no rows");
  assert.ok(performance.now() - started < READER_CAP, `the reader's validator ran past ${READER_CAP / 1000} s on bricks of no rows`);
  const rows = [[[1, 1, 1], 1, 4096, "float64"]];
  for (const per of [1, 3]) for (const dtype of ["float32", "float64"]) for (const factor of [2, 4, 8, 16]) rows.push([[3, 5, 7], per, factor, dtype]);
  const given = rows.map(([cells, per, factor, dtype]) => {
    const size = cells[0] * cells[1] * cells[2] * per;
    const values = Array.from({ length: size }, (_, k) => Math.sin(k * 0.37) * 10 ** (k % 5));
    return [cells, per, factor, dtype, dtype === "float32" ? values.map(Math.fround) : values];
  });
  const made = spawnSync("python3", ["-I", "-B", "-c", LEVEL_ROWS, path.join(ROOT, "..", "src")], { input: JSON.stringify(given), encoding: "utf8", timeout: TOOLS_CAP, maxBuffer: 64 << 20 });
  assert.equal(made.signal, null, `the tools' level_row ran past ${TOOLS_CAP / 1000} s`);
  assert.equal(made.status, 0, made.stderr);
  started = performance.now();
  cpu = process.cpuUsage();
  const ours = given.map(([cells, per, factor, dtype, values]) => {
    const level = levelMade(TYPED[dtype].from(values), null, cells, per, 1, factor, "cell", dtype);
    return [Array.from(level.values), Array.from(level.valid)];
  });
  const levels = withinCpu(cpu, CPU_BOUND.levels, "the reader's levelMade");
  t.diagnostic(`bricks and levels: the reader's own processor time ${bricks.toFixed(2)} s of ${CPU_BOUND.bricks} and ${levels.toFixed(2)} s of ${CPU_BOUND.levels}`);
  assert.ok(performance.now() - started < READER_CAP, `the reader's levelMade ran past ${READER_CAP / 1000} s`);
  assert.deepStrictEqual(JSON.parse(made.stdout), ours);
  // The search the review asked for. F4: a run of 300,000 problems (an index of 300,000 arrays that are no descriptors)
  // spread into one call passed the reader's stack. F12: an array of 30,000 axes of one place, each but the first mapped,
  // cost the axes times the maps in both validators. Each now answers in both within the limits, with the same codes.
  const widened = ["sample", ...Array.from({ length: 29999 }, (_, k) => `a${k}`)];
  const wide = { array_id: "wide", dtype: "uint8", byte_order: "little", order: "C", shape: widened.map(() => 1), axes: widened, index_maps: Object.fromEntries(widened.slice(1).map((axis) => [axis, ["x"]])), chunks: [{ resource: "data/segment-0000-0000.bin", row_start: 0, row_count: 1, byte_offset: 0, byte_length: 1 }] };
  // F13: 60,000 arrays that are no descriptors and, under another key of the index, 60,000 numbers too large for 64 bits:
  // each problem was held against each place not finite (the reader 35 s). F11: 40,000 events of the shaft's, each
  // breaking a track where nothing breaks it, each said once (event.boundary): the reader held each new problem against
  // every one before it (past 20 s).
  const finite = (b) => {
    b.index((i) => Array.from({ length: 60000 }, (_, k) => (i.arrays[`j${k}`] = 0)));
    const file = path.join(b.viewFile(), "..", "replay.json"), text = readFileSync(file, "utf8").trimEnd();
    writeFileSync(file, `${text.slice(0, -1)},"zz":[${Array(60000).fill("1e400").join(",")}]}\n`);
  };
  // F5: a chain of 15,000 frames, each the child of the one before: each frame walked the whole chain (the reader past
  // 10 s); one walk now settles every frame on it.
  const chain = (b) => b.view((v) => {
    const still = { position: [0, 0, 0], orientation: [0, 0, 0, 1] }, origin = v.frames[0].origin;
    v.frames = [...v.frames, ...Array.from({ length: 15000 }, (_, k) => ({ frame_id: `c${k}`, parent_frame_id: k ? `c${k - 1}` : "world", static: still, origin }))];
  });
  // F6, agreed by the lead: a key of a million characters over 7,000 paths of a machine and another over 7,000 numbers
  // too large for 64 bits; places carried as their parts, at most NAMES.limits.places of a code written (the tools'
  // validator ran out of memory writing each place whole).
  const places = (b) => {
    const file = b.viewFile(), text = readFileSync(file, "utf8").trimEnd(), long = "x".repeat(1000000);
    writeFileSync(file, `${text.slice(0, -1)},"a${long}":[${Array(7000).fill('"/home/u"').join(",")}],"b${long}":[${Array(7000).fill("1e400").join(",")}]}\n`);
  };
  // And every place of a number not finite is kept, as its parts, and held against the fields said part by part: 20 arrays
  // of the index that are each a list of one such number, and one of 7,000 under a key of a million characters, each
  // value.finite where it is declared (at most NAMES.limits.places kept left the rest their own code, alike in both).
  const over = (b) => {
    b.index((i) => Object.assign(i.arrays, Object.fromEntries(Array.from({ length: 20 }, (_, k) => [`j${k}`, "@"])), { [`k${"x".repeat(1000000)}`]: "@@" }));
    const file = path.join(b.viewFile(), "..", "replay.json"), text = readFileSync(file, "utf8");
    writeFileSync(file, text.replace('"@@"', `[${Array(7000).fill("1e400").join(",")}]`).replaceAll('"@"', "[1e400]"));
  };
  // The bounds round's own search. B5: 20,000 tiny starts and an event at 1e299 that breaks a track 20,000 times, every
  // distance rounded to one (each break walked every start: the reader 12 s at 12,000). B6: 25,000 more entries of the
  // track naming no segment and 25,000 breaks where it has no sample (each break walked every entry). A4: a segment of
  // 2**24 + 16 times, a held track on it and an event between two samples (a Set of more than 2**24 values threw). B7: a
  // chain of 2,000 frames whose first names a parent of 3 MB that is not declared (each frame wrote the stop's words).
  const breaking = (b, count, time) => {
    const file = path.join(b.viewFile(), "..", "events.json"), events = readJson(file);
    events.events = [{ ...events.events[0], timing: { kind: "exact", time_s: time, sequence: 0 }, continuity: Array(count).fill({ track_id: "shaft-speed", continuous: false }) }];
    writeFileSync(file, JSON.stringify(events));
  };
  const ties = (b) => {
    b.view((v) => {
      Object.assign(v.time, { end_s: 1e300 });
      v.completion.valid_intervals = [{ start_s: 0, end_s: 1e300 }];
      const track = v.tracks.find((t) => t.track_id === "shaft-speed");
      v.streams.find((s) => s.stream_id === track.stream_id).segments.push(...Array.from({ length: 20000 }, (_, k) => ({ segment_id: `j${k}`, support: { start_s: (k + 1) * 1e-6 } })));
    });
    breaking(b, 20000, 1e299);
  };
  const entries = (b) => {
    b.view((v) => v.tracks.find((t) => t.track_id === "shaft-speed").segments.push(...Array(25000).fill({ segment_id: "zz" })));
    breaking(b, 25000, 0.123456789);
  };
  const timesMany = (b) => {
    const n = 2 ** 24 + 16, end = (n - 1) / 64, times = new Float64Array(n);
    for (let k = 0; k < n; k += 1) times[k] = k / 64;
    const raw = Buffer.from(times.buffer);
    writeFileSync(path.join(path.dirname(b.viewFile()), "data", "times.bin"), raw);
    b.index((i) => {
      i.resources["data/times.bin"] = { byte_length: raw.length, sha256: digest(raw) };
      Object.assign(i.arrays["motion-time"], { shape: [n], chunks: [{ resource: "data/times.bin", row_start: 0, row_count: n, byte_offset: 0, byte_length: raw.length, time_min_s: 0, time_max_s: end }] });
    });
    b.view((v) => {
      v.time.end_s = end;
      v.completion.valid_intervals = [{ start_s: 0, end_s: end }];
      v.streams[0].segments[0].support.end_s = end;
      v.tracks[0].segments[0].interpolation = { value: "hold" };
      v.events = [{ event_id: "e0", kind: "example.switch", timing: { kind: "exact", time_s: 1 / 128, sequence: 0 }, continuity: [{ track_id: v.tracks[0].track_id, continuous: false }], origin: { kind: "simulated" } }];
    });
  };
  const stop = (b) => b.view((v) => {
    const still = { position: [0, 0, 0], orientation: [0, 0, 0, 1] }, origin = v.frames[0].origin, far = "p".repeat(3_000_000);
    v.frames = [...v.frames, ...Array.from({ length: 2000 }, (_, k) => ({ frame_id: `s${k}`, parent_frame_id: k ? `s${k - 1}` : far, static: still, origin }))];
  });
  // An id is at most NAMES.limits.id characters (agreed by the lead on 11 December 2026; found by the bounds round's final
  // sweep): a track named by a million characters with 16,000 entries naming no segment, each of whose sentences quoted
  // the id (the tools 47 s, the reader out of memory), is that track's id refused once.
  const longId = (b) => b.view((v) => {
    v.tracks[0].track_id = "s".repeat(1_000_000);
    v.tracks[0].segments.push(...Array(16000).fill({ segment_id: "zz" }));
    delete v.events;
  });
  // D1 of the lead's review of the combined head, 11 December 2026: an array's id and an entity's id are held to
  // NAMES.limits.id characters too, and past it are refused once, the id written nowhere. An array whose id is a megabyte
  // over 4,000 chunks that locate nothing; an entity whose id is a megabyte, a track's 4,000 entries sampling it outside its
  // life (the reviewer's D1a and D1d: each chunk's or entry's place and sentence held the id, and both validators ran out
  // of memory).
  const arrayId = (b) => b.index((i) => {
    const key = "a".repeat(1_000_000);
    i.arrays[key] = { array_id: key, dtype: "uint8", byte_order: "little", order: "C", shape: [4000], axes: ["x"], index_maps: {}, chunks: Array.from({ length: 4000 }, (_, k) => ({ row_start: k, row_count: 1 })) };
  });
  // D3 of the lead's check of af190ff14, 11 December 2026: nor does such an entity stand among those a track is held
  // against, so a track on it is track.entity once, which quotes no entity, and its rows are not read; each of its
  // entries is held to a track of no entities, as for any track that names no declared entity (track.array). The track of
  // the row above, a quantity sampled outside the entity's life; and a direction track whose 4,000 rows are each
  // [2, 0, 0], not of unit length (each row's sentence quoted the id: the reader past 10 s at af190ff14).
  const entityId = (kind) => (b) => {
    const named = "e".repeat(1_000_000), direction = kind === "direction", width = direction ? 3 : 1;
    const data = Buffer.alloc(8 * (1 + width) * 4000), segments = [], entries = [];
    b.index((i) => {
      for (let k = 0; k < 4000; k += 1) {
        const time = k * 1e-4, at = 8 * (1 + width) * k;
        data.writeDoubleLE(time, at);
        data.writeDoubleLE(direction ? 2 : 1, at + 8);
        const chunk = (from, length) => ({ resource: "data/e.bin", byte_offset: from, byte_length: length, row_start: 0, row_count: 1, time_min_s: time, time_max_s: time });
        i.arrays[`et${k}`] = { array_id: `et${k}`, dtype: "float64", byte_order: "little", order: "C", shape: [1], axes: ["sample"], index_maps: {}, chunks: [chunk(at, 8)] };
        i.arrays[`ev${k}`] = direction
          ? { array_id: `ev${k}`, dtype: "float64", byte_order: "little", order: "C", shape: [1, 1, 3], axes: ["sample", "entity", "xyz"], index_maps: { xyz: ["x", "y", "z"] }, chunks: [chunk(at + 8, 24)] }
          : { array_id: `ev${k}`, dtype: "float64", byte_order: "little", order: "C", shape: [1, 1], axes: ["sample", "entity"], index_maps: {}, chunks: [{ ...chunk(at + 8, 8), value_min: 1, value_max: 1 }] };
        segments.push({ segment_id: `es${k}`, support: { start_s: time, end_s: time, end_inclusive: true }, time: `et${k}` });
        entries.push({ segment_id: `es${k}`, arrays: { value: `ev${k}` }, interpolation: { value: "hold" } });
      }
      writeFileSync(path.join(path.dirname(b.viewFile()), "data", "e.bin"), data);
      i.resources["data/e.bin"] = { byte_length: data.length, sha256: digest(data) };
    });
    b.view((v) => {
      v.entities.push({ id: named, label: "Big", type: "example.body", instance_kind: "individual", lifetime: direction ? { birth_s: null, death_s: null } : { birth_s: 0.9, death_s: 1 } });
      const needs = direction ? "direction@1" : "lifetimes@1";
      if (!v.required_capabilities.includes(needs)) v.required_capabilities.push(needs);
      v.streams.push({ stream_id: "es", segments });
      const track = { track_id: "et", kind, label: "E", stream_id: "es", entity_ids: [named], origin: v.tracks[0].origin, segments: entries };
      v.tracks.push(direction ? { ...track, frame_id: "world" } : { ...track, quantity: { meaning: "m", unit: "1", role: "state" } });
    });
  };
  // The root of D1 of the lead's review of the combined head: what a problem holds is bounded where it is made, in both
  // validators alike. A key that is a path of a machine, 300 characters outside the basic plane and then a megabyte of
  // dots: its place cut to its first and last 448 characters with its length said, counted alike (a megabyte in both
  // before), its sentence cut at 2,000 characters alike; each problem the same in both, word for word.
  const root = (b) => b.view((v) => (v[`/home/${"\u{1F600}".repeat(300)}${"x.".repeat(500_000)}`] = 1));
  // The pairs of the D3 round: a stream refused for an id of a megabyte (stream.id), named by the track the first event
  // breaks, whose entries are 400 (each a segment of its own), and by every track on it: the reader made a key of the
  // stream's words for each entry where it looked for a held sample at the event (past 10 s at 69fb90eab); a track on no
  // declared stream holds none, as in the tools' validator.
  const streamId = (b) => {
    let name = null;
    b.events((e) => (name = e.events[0].continuity.find((item) => item.continuous === false).track_id));
    b.view((v) => {
      const track = v.tracks.find((item) => item.track_id === name), stream = track.stream_id, long = `${stream}${".x".repeat(500_000)}`;
      for (const item of [...v.streams, ...v.tracks]) if (item.stream_id === stream) item.stream_id = long;
      track.segments = Array.from({ length: 400 }, (_, k) => ({ ...track.segments[0], segment_id: `${track.segments[0].segment_id}-${k}` }));
    });
  };
  const noted = (b) => {
    // Each as small as an event is (an id, its kind, its time, its origin, one break), so that 40,000 fit the cap of 8 MiB.
    const file = path.join(b.viewFile(), "..", "events.json"), events = readJson(file);
    const small = (k) => ({ event_id: `n${k}`, kind: "example.torque_set", timing: { kind: "exact", time_s: 0.1234567 + k * 1e-6, sequence: 0 }, origin: { kind: "prescribed" }, continuity: [{ track_id: "shaft-speed", continuous: false }] });
    events.events = Array.from({ length: 40000 }, (_, k) => small(k));
    writeFileSync(file, JSON.stringify(events));
  };
  // The problems at most that a package whose fault was one problem for each planted entry or chunk says now, said once:
  // the track named by a million characters over 16,000 entries naming no segment, and the array of that id over 4,000
  // chunks (each said once for each before, quoting the id).
  const MOST = { longid: 16, arrayid: 16 };
  const planted = [["many", TURNS, (b) => b.index((i) => Array.from({ length: 300000 }, (_, k) => (i.arrays[`j${k}`] = 0)))], ["wide", TURNS, (b) => b.index((i) => (i.arrays.wide = wide))], ["finite", TURNS, finite], ["noted", SHAFT, noted], ["chain", TURNS, chain], ["places", TURNS, places], ["over", TURNS, over, ["value.finite"]], ["ties", SHAFT, ties], ["entries", SHAFT, entries], ["times", HEADING, timesMany], ["stop", TURNS, stop, ["frame.parent"]], ["longid", HEADING, longId], ["arrayid", TURNS, arrayId, ["array.descriptor"]], ["entityid", TURNS, entityId("quantity"), ["entity.id", "track.array", "track.entity"]], ["directionid", TURNS, entityId("direction"), ["entity.id", "track.array", "track.entity"]], ["streamid", SHAFT, streamId], ["root", TURNS, root, null, true]];
  for (const [name, row, change, expected, whole] of planted) {
    const at = path.join(scratch, "bounded", name);
    cpSync(path.join(play, row.of), at, { recursive: true });
    change(breaker(at, row.run));
    restamp(at);
    const theirs = python([path.join(TOOLS, "check_replay_package.py"), "--json", at], { timeout: TOOLS_CAP, maxBuffer: 512 << 20 });
    assert.equal(theirs.signal, null, `the tools' validator ran past ${TOOLS_CAP / 1000} s on ${name}`);
    started = performance.now();
    cpu = process.cpuUsage();
    const ours = await checkPackage(folderResolver(at));
    const spent = withinCpu(cpu, CPU_BOUND[name], `the reader's validator on ${name}`);
    assert.ok(performance.now() - started < READER_CAP, `the reader's validator ran past ${READER_CAP / 1000} s on ${name}`);
    const report = [JSON.parse(theirs.stdout)].flat()[0], written = JSON.stringify(ours).length;
    // Its report can be written whole (B7: 2,000 sentences each quoting a stop of 3 MB could not be).
    assert.ok(written < 256 << 20, `the reader's report of ${name} is past 256 MiB`);
    assert.deepEqual(codesOf(ours), codesOf(report), name);
    // The counts. Both say as many problems; each report holds at most its words' bound (wordsBound); and where the fault
    // was a problem for each planted entry, at most MOST.
    assert.equal(ours.problems.length, report.problems.length, `${name}: the problems said by the reader and by the tools`);
    assert.ok(written <= wordsBound(ours.problems.length + ours.notes.length), `${name}: the reader's report is ${written} characters for ${ours.problems.length + ours.notes.length} problems and notes`);
    assert.ok(theirs.stdout.length <= wordsBound(report.problems.length + (report.notes?.length ?? 0)), `${name}: the tools' report is ${theirs.stdout.length} characters for ${report.problems.length} problems`);
    if (MOST[name] !== undefined) assert.ok(ours.problems.length <= MOST[name], `${name}: ${ours.problems.length} problems, more than ${MOST[name]}`);
    t.diagnostic(`${name}: ${ours.problems.length} problems said by both; reports of ${written} and ${theirs.stdout.length} characters; the reader's own processor time ${spent.toFixed(2)} s of ${CPU_BOUND[name]}`);
    if (expected) assert.deepEqual(codesOf(ours), expected, name);
    if (whole) assert.deepEqual(ours.problems, [JSON.parse(theirs.stdout)].flat()[0].problems, name);
    if (whole) assert.ok(JSON.stringify(ours.problems).length < 16_000, `${name}: ${JSON.stringify(ours.problems).length} characters`);
  }
  // C1 of the bounds round's search: only a document that holds a number not finite is kept, its places found where a
  // problem is said of it. The view, the index and the evidence each given 1.3 million such numbers under a key read by
  // nothing, sound in both, the reader in a child of a heap of 256 MiB (every place kept for the whole check: past it).
  const kept = path.join(scratch, "bounded", "kept"), many = Array(1_300_000).fill("1e400").join(",");
  cpSync(path.join(play, TURNS.of), kept, { recursive: true });
  const run = path.dirname(breaker(kept, TURNS.run).viewFile());
  for (const name of ["view.json", "replay.json", "evidence.json"]) {
    const text = readFileSync(path.join(run, name), "utf8").trimEnd();
    writeFileSync(path.join(run, name), `${text.slice(0, -1)},"zz":[${many}]}\n`);
  }
  restamp(kept);
  const reader = `const [root, folder] = process.argv.slice(1); const { checkPackage } = await import(new URL("src/spatial/package.js", root)); const { folderResolver } = await import(new URL("tools/lib/package_folder.mjs", root)); const report = await checkPackage(folderResolver(folder)); console.log(JSON.stringify(report.problems.map((item) => item.code)));`;
  const child = spawnSync(process.execPath, ["--max-old-space-size=256", "--input-type=module", "-e", reader, pathToFileURL(`${ROOT}/`).href, kept], { encoding: "utf8", timeout: READER_CAP });
  assert.equal(child.stdout.trim(), "[]", child.stderr.slice(-400));
  const tools = python([path.join(TOOLS, "check_replay_package.py"), "--json", kept], { timeout: TOOLS_CAP });
  assert.deepEqual([JSON.parse(tools.stdout)].flat()[0].problems, []);
});

// F9 of the search the review asked for: a view this user may not read (EACCES, thrown out of the reader's folder resolver
// before), a file that is not there in both validators. A process that is root reads a file of mode 000, so there the row
// cannot hold, and it says it is skipped.
const ROOT_PROCESS = typeof process.getuid === "function" && process.getuid() === 0;
test("a view that may not be read is a file that is not there, in both validators (F9 of the search)", { skip: ROOT_PROCESS ? "skipped: this process is root, which reads a file of mode 000, so a view that may not be read cannot be made" : false }, async () => {
  const at = path.join(scratch, "unreadable", "view");
  cpSync(path.join(play, TURNS.of), at, { recursive: true });
  chmodSync(breaker(at, TURNS.run).viewFile(), 0);
  const theirs = codesOf([JSON.parse(tool("check_replay_package.py", "--json", at).stdout)].flat()[0]);
  assert.deepEqual(theirs, ["path.missing"]);
  assert.deepEqual(codesOf(await checkPackage(folderResolver(at))), theirs);
});

// ---------------------------------------------------------------- how a package is first shown (revision 2.0, step 7)

// The fixture comparisons' document of hints opens on its comparison two-models at 0.5 s before, from the side, with the
// speed charted (as-set's alone) and the shaft's turns a second. Each row below breaks one sentence of the note
// presentation.dropped (PRESENTATION.md, "What the validators would hold"): both validators give the note, and nothing
// else, and the package stays sound. The four additions of 9 December 2026 are open with the lead, and drop the
// document as any field it does not name.
const presetOf = (d) => d.camera_presets[0];
const DROPPED = [
  { ...COMPARED, name: "a document of another format", make: (b) => b.hints((d) => (d.format = "cells.presentation@2")) },
  { ...COMPARED, name: "a document of another major version", make: (b) => b.hints((d) => (d.schema_version = "2.0.0")) },
  { ...COMPARED, name: "a field the document does not name", make: (b) => b.hints((d) => (d.window = [0, 1])) },
  { ...COMPARED, name: "a field of the wrong type", make: (b) => b.hints((d) => (d.says = 7)) },
  { ...COMPARED, name: "an opening that is no object", make: (b) => b.hints((d) => (d.opening = [])) },
  { ...COMPARED, name: "a chart's id used twice", make: (b) => b.hints((d) => (d.charts[1].chart_id = "speed")) },
  { ...COMPARED, name: "a preset's id used twice", make: (b) => b.hints((d) => d.camera_presets.push({ ...presetOf(d) })) },
  { ...COMPARED, name: "both run_ids and comparison_id", make: (b) => b.hints((d) => (d.opening.run_ids = ["as-set-0"])) },
  { ...COMPARED, name: "a run that is not declared", make: (b) => b.hints((d) => (delete d.opening.comparison_id, (d.opening.run_ids = ["nowhere"]))) },
  { ...COMPARED, name: "a comparison that is not declared", make: (b) => b.hints((d) => (d.opening.comparison_id = "nowhere")) },
  { ...COMPARED, name: "a preset that is not declared", make: (b) => b.hints((d) => (d.opening.camera_preset_id = "top")) },
  { ...COMPARED, name: "a time outside the valid intervals of its run", make: (b) => b.hints((d) => (d.opening.time_s = 1.5)) },
  { ...COMPARED, name: "a time just before the start of its run", make: (b) => b.hints((d) => (d.opening.time_s = 0)) },
  { ...COMPARED, name: "a time with no run that is not refused to hold it against", make: (b) => b.hints((d) => (delete d.opening.comparison_id, (d.opening.run_ids = ["drag-quadrupled"]))) },
  { ...COMPARED, name: "a side that is not one", make: (b) => b.hints((d) => (d.opening.side = "after")) },
  { ...COMPARED, name: "a preset whose position is its target", make: (b) => b.hints((d) => (presetOf(d).target = [...presetOf(d).position])) },
  { ...COMPARED, name: "a preset whose up is not a unit vector", make: (b) => b.hints((d) => (presetOf(d).up = [0, 0, 2])) },
  { ...COMPARED, name: "a preset whose up lies along its line of sight", make: (b) => b.hints((d) => (presetOf(d).up = [1, 0, 0])) },
  { ...COMPARED, name: "a chart with no series", make: (b) => b.hints((d) => (d.charts[1].series = [])) },
  { ...COMPARED, name: "a worked other than rate or turns", make: (b) => b.hints((d) => (d.charts[1].series[0].worked = "mean")) },
  { ...COMPARED, name: "a pair of other than two series", make: (b) => b.hints((d) => (d.charts[0].kind = "pair")) },
  { ...COMPARED, name: "a chart that gives a scale", make: (b) => b.hints((d) => (d.charts[0].scale = [0, 40])) },
  // The four additions to an opening (approved 10 December 2026), wrong in the document itself; and what stays out of
  // the hints (a stretch of time, a trail's length, an opacity): fields the document does not name.
  { ...COMPARED, name: "a field's drawn that is not a list of words", make: (b) => b.hints((d) => (d.opening.fields = [{ field_id: "level", drawn: "volume" }])) },
  { ...COMPARED, name: "a field's drawn with a number among its words", make: (b) => b.hints((d) => (d.opening.fields = [{ field_id: "level", drawn: ["volume", 3] }])) },
  { ...COMPARED, name: "a field shown first with an opacity", make: (b) => b.hints((d) => (d.opening.fields = [{ field_id: "level", drawn: ["volume"], opacity: 0.5 }])) },
  { ...COMPARED, name: "a field shown first twice, by its id and as an object", make: (b) => b.hints((d) => (d.opening.fields = ["level", { field_id: "level", drawn: ["slice"] }])) },
  { ...COMPARED, name: "an exchange that is not an object", make: (b) => b.hints((d) => (d.opening.exchange = "speed")) },
  { ...COMPARED, name: "an exchange with no track", make: (b) => b.hints((d) => (d.opening.exchange = { entity_id: "shaft-0" })) },
  { ...COMPARED, name: "an exchange with a stretch of time", make: (b) => b.hints((d) => (d.opening.exchange = { track_id: "speed", window: [0, 1] })) },
  { ...COMPARED, name: "an exchange's entity of no id's form", make: (b) => b.hints((d) => (d.opening.exchange = { track_id: "speed", entity_id: "shaft 0" })) },
  { ...COMPARED, name: "trails of a member written with a leading zero", make: (b) => b.hints((d) => (d.opening.trails_of = "bodies:07")) },
  { ...COMPARED, name: "a trail's length in the opening", make: (b) => b.hints((d) => (d.opening.trail_s = 2)) },
  { ...COMPARED, name: "a part selected by a number", make: (b) => b.hints((d) => (d.opening.select = 7)) },
  // O25's ninth choice, in the lead's words (10 December 2026): a JSON number too large for a 64-bit float inside the
  // document of hints drops the document (presentation.dropped), a stated exception to value.finite, so that a bad hint
  // never refuses a package that is otherwise sound.
  { ...COMPARED, name: "a hinted time too large for a 64-bit float (O25's ninth choice)", make: (b) => (b.hints((d) => (d.opening.time_s = "BIG")), asText(b.hintsFile(), "1e400")) },
  // The lead's review of 10 December 2026. NB1: a member whose number a uint32 does not hold, taken by its form before.
  // NB2: an integer of 4,301 digits, more than Python's int() reads, the same (json.invalid in the tools' validator, and
  // the package refused, before).
  { ...COMPARED, name: "trails of a member whose number a uint32 does not hold (NB1)", make: (b) => b.hints((d) => (d.opening.trails_of = "bodies:4294967296")) },
  { ...COMPARED, name: "a series' member of 20 digits (NB1)", make: (b) => b.hints((d) => (d.charts[0].series[0].entity_id = `bodies:${"9".repeat(20)}`)) },
  { ...COMPARED, name: "a hinted time of 4,301 digits (NB2)", make: (b) => (b.hints((d) => (d.opening.time_s = "BIG")), asText(b.hintsFile(), `1${"0".repeat(4300)}`)) },
];
// No breach: what is wrong only against a run, a kind of chart no reader knows yet, and charts past the ones opened
// first. Both validators pass these with nothing said; the reader says each where it stands (hint).
const NOT_DROPPED = [
  { ...COMPARED, name: "a chart of a track no run records", make: (b) => b.hints((d) => (d.charts[0].series[0].track_id = "pressure")) },
  { ...COMPARED, name: "a kind of chart that is no word of the table", make: (b) => b.hints((d) => (d.charts[0].kind = "bars")) },
  { ...COMPARED, name: "a rate of a state", make: (b) => b.hints((d) => d.charts.push({ chart_id: "setting", series: [{ track_id: "setting", worked: "rate" }] })) },
  { ...COMPARED, name: "a strip of a number", make: (b) => b.hints((d) => (d.charts[0].kind = "strip")) },
  { ...COMPARED, name: "an entity no run declares, kept in the middle", make: (b) => b.hints((d) => (d.opening.centre_on = "nobody")) },
  { ...COMPARED, name: "a field no run gives", make: (b) => b.hints((d) => (d.opening.fields = ["level"])) },
  { ...COMPARED, name: "a field no run gives, seen through", make: (b) => b.hints((d) => (d.opening.fields = [{ field_id: "level", drawn: ["volume"] }])) },
  { ...COMPARED, name: "a preset in a frame no run declares", make: (b) => b.hints((d) => (presetOf(d).frame_id = "rig")) },
  { ...COMPARED, name: "nine charts, one past the first eight opened", make: (b) => b.hints((d) => d.charts.push(...Array.from({ length: 7 }, (_, k) => ({ chart_id: `more-${k}`, series: [{ track_id: "angle" }] })))) },
  { ...COMPARED, name: "a time at the end of its run", make: (b) => b.hints((d) => Object.assign(d.opening, { time_s: 1, side: "at" })) },
  // The lane's choices: a refused pick named first and a run second, its time held against the run; and a refused pick
  // alone with no time, which drops nothing.
  { ...COMPARED, name: "a refused pick named first and a run second, with a time", make: (b) => b.hints((d) => (delete d.opening.comparison_id, (d.opening.run_ids = ["drag-quadrupled", "as-set-0"]))) },
  { ...COMPARED, name: "a refused pick alone, with no time", make: (b) => b.hints((d) => (delete d.opening.comparison_id, delete d.opening.time_s, delete d.opening.side, (d.opening.run_ids = ["drag-quadrupled"]))) },
  { of: "populations", run: "bodies-a", name: "a population's track with no member named", make: (b) => b.hints((d) => (d.charts = [{ chart_id: "sizes", series: [{ track_id: "sizes" }] }])) },
  // The four additions wrong only against a run, or a word no reader knows: the fixture comparisons is wrong against its
  // runs in three of the four as it is (the speed as an exchange, the trails of a body whose place no run records, a part
  // no run declares; "a field no run gives", above, is the fourth); and these.
  { ...COMPARED, name: "a way of drawing a field that no reader knows", make: (b) => b.hints((d) => (d.opening.fields = [{ field_id: "level", drawn: ["cutaway"] }])) },
  { of: "field-rule", run: "rising", name: "a volume of a field given by a rule", make: (b) => b.hints((d) => (d.opening = { fields: [{ field_id: "level", drawn: ["volume", "level"] }] })) },
  { of: "bodies-in-medium", run: "swimming", name: "an exchange of an entity that is none of its bodies", make: (b) => b.hints((d) => (d.opening.exchange = { track_id: "uptake", entity_id: "medium" })) },
  { of: "junctions-compact", run: "junctions-a", name: "the trails of a member whose population has no place recorded", make: (b) => b.hints((d) => (d.opening = { trails_of: "cells:0", select: "cells:0" })) },
];

test("a document of hints: what is wrong with its file is a problem, what is wrong in its meaning drops it with a note, in both validators", async () => {
  const copy = (row, k, kind) => {
    const folder = path.join(scratch, kind, String(k).padStart(2, "0"));
    cpSync(path.join(play, row.of), folder, { recursive: true });
    row.make(breaker(folder, row.run));
    restamp(folder);
    return folder;
  };
  const dropped = DROPPED.map((row, k) => copy(row, k, "hints-dropped")), passed = NOT_DROPPED.map((row, k) => copy(row, k, "hints-passed"));
  const said = tool("check_replay_package.py", "--json", ...dropped, ...passed);
  assert.equal(said.status, 0, said.stderr);
  const reports = JSON.parse(said.stdout), wrong = [];
  const codes = (report) => [report.readable, report.problems.map((item) => item.code), report.notes.map((item) => item.code)];
  for (const [k, row] of [...DROPPED, ...NOT_DROPPED].entries()) {
    const wanted = [true, [], k < DROPPED.length ? ["presentation.dropped"] : []];
    const folder = [...dropped, ...passed][k], ours = await checkPackage(folderResolver(folder));
    if (JSON.stringify(codes(reports[k])) !== JSON.stringify(wanted)) wrong.push(`the tools' validator on ${row.name}: ${JSON.stringify(codes(reports[k]))} ${JSON.stringify(reports[k].problems.map((item) => item.says))}`);
    if (JSON.stringify(codes(ours)) !== JSON.stringify(wanted)) wrong.push(`the reader's validator on ${row.name}: ${JSON.stringify(codes(ours))} ${JSON.stringify(ours.problems.map((item) => item.says))}`);
    // The reader drops the document it notes, and gives no hint of it: two calls made at once answer alike.
    const opened = await openPackage(folderResolver(folder)), both = await Promise.all([opened.hint(), opened.hint()]);
    if (both.some((hint) => hint.status !== (k < DROPPED.length ? "dropped" : "read"))) wrong.push(`the reader's hint on ${row.name}: ${both.map((hint) => hint.status)}`);
    if (row.name.startsWith("a refused pick named first") && both[0].opening.run_id !== "as-set-0") wrong.push(`the reader's hint on ${row.name} holds its time against ${both[0].opening.run_id}`);
  }
  assert.deepEqual(wrong, []);
});

test("the reader's hint: what a package opens on, its charts in order with what each run shown cannot give, and none where the manifest names no document", async () => {
  // Its seconds: about 0.5 (four packages opened). Its reason: the reader's call the view reads in its next round.
  // bodies-in-medium, by its fixture's numbers: its one run at 1 s, from above, body-0 in the middle and coloured by the
  // level it met, the level shown, and two charts of body-0 that its run gives whole.
  const medium = await (await openPackage(folderResolver(path.join(play, "bodies-in-medium")))).hint();
  assert.deepEqual([medium.status, medium.opening.arms, medium.opening.run_id, medium.opening.time_s, medium.opening.side, medium.opening.preset.preset_id, medium.opening.centre_on, medium.opening.colour_by, medium.opening.fields, medium.opening.left], ["read", [{ case_id: "swimming", run_id: "swimming", refused: false }], "swimming", 1, "at", "above", "body-0", { track_id: "level-met" }, ["level"], []]);
  assert.deepEqual(medium.charts.map((chart) => [chart.chart_id, chart.kind, chart.known, chart.opened, chart.series, chart.left]), [
    ["level-met", "line", true, true, [{ track_id: "level-met", entity_id: "body-0", member_id: null, worked: null }], []],
    ["stock", null, true, true, [{ track_id: "stock", entity_id: "body-0", member_id: null, worked: null }], []],
  ]);
  // The four additions to an opening (approved 10 December 2026): its level seen through as a volume, what every body
  // took, every body's trail with body-0's standing out, and body-0's card open; its one run gives them all.
  assert.deepEqual([medium.opening.fields_drawn, medium.opening.exchange, medium.opening.trails_of, medium.opening.select], [
    [{ field_id: "level", drawn: ["volume"], said: [], left: [] }], { track_id: "uptake", entity_id: null, left: [] }, { entity_id: "body-0", left: [] }, { entity_id: "body-0", left: [] },
  ]);
  // comparisons: two-models, its time held against as-set's first repeat; the speed is that run's alone, and the reader
  // says of with-inertia that it records no such track, for the chart and for the colour; and of each of the four what
  // each run cannot give, in the opening's left and in each one's own.
  const compared = await (await openPackage(folderResolver(path.join(play, "comparisons")))).hint();
  assert.deepEqual([compared.opening.comparison_id, compared.opening.arms.map((arm) => arm.run_id), compared.opening.run_id, compared.opening.side], ["two-models", ["as-set-0", "with-inertia"], "as-set-0", "before"]);
  const three = (runId, noTrack) => [noTrack ? "the run records no track 'speed' to show what moved" : "the track 'speed' is not an exchange", "the run records no place of 'body-0' in the world for a trail", "the run declares no entity 'shaft-9' to open the card of"].map((says) => ({ run_id: runId, says }));
  assert.deepEqual(compared.opening.left, [...three("as-set-0", false), { run_id: "with-inertia", says: "the run records no track 'speed' to colour by" }, ...three("with-inertia", true)]);
  assert.deepEqual([compared.opening.fields_drawn, compared.opening.exchange.left, compared.opening.trails_of.left, compared.opening.select.left], [
    [], [three("as-set-0", false)[0], three("with-inertia", true)[0]], [three("as-set-0")[1], three("with-inertia")[1]], [three("as-set-0")[2], three("with-inertia")[2]],
  ]);
  assert.deepEqual(compared.charts.map((chart) => chart.left), [[{ run_id: "with-inertia", series: 0, says: "the run records no track 'speed'" }], []]);
  // A document that uses none of the four answers as before, key for key: comparisons with the four taken out.
  const before = path.join(scratch, "hints-before-four");
  cpSync(path.join(play, "comparisons"), before, { recursive: true });
  breaker(before, "as-set-0").hints((d) => ["fields", "exchange", "trails_of", "select"].forEach((key) => delete d.opening[key]));
  restamp(before);
  const plainHint = await (await openPackage(folderResolver(before))).hint();
  assert.deepEqual([Object.keys(plainHint.opening), plainHint.opening.fields, plainHint.opening.left], [["comparison_id", "arms", "run_id", "time_s", "side", "camera_preset_id", "preset", "centre_on", "colour_by", "fields", "left"], [], [{ run_id: "with-inertia", says: "the run records no track 'speed' to colour by" }]]);
  // What one run cannot give, planted: a volume and a level surface of a field given by a rule (the volume falls back, a
  // word no reader knows is said), a body an exchange does not record, and trails of a member whose population has no
  // place recorded (its card opens: every member a run declares has one).
  const planted = async (of, run, change) => {
    const folder = path.join(scratch, "hints-four", of);
    cpSync(path.join(play, of), folder, { recursive: true });
    breaker(folder, run).hints(change);
    restamp(folder);
    return (await (await openPackage(folderResolver(folder))).hint()).opening;
  };
  const rule = await planted("field-rule", "rising", (d) => (d.opening = { run_ids: ["rising"], fields: [{ field_id: "level", drawn: ["volume", "cutaway", "level"] }] }));
  assert.deepEqual(rule.fields_drawn, [{ field_id: "level", drawn: ["level", "volume"], said: [`"cutaway" is no way of drawing a field this reader knows (slice, level, volume): the field is drawn as the viewer's default.`], left: [{ run_id: "rising", ways: ["volume"], says: "the field 'level' cannot be drawn as volume in the run: it is drawn as the viewer's default" }] }]);
  const bodies = await planted("bodies-in-medium", "swimming", (d) => (d.opening.exchange = { track_id: "uptake", entity_id: "medium" }));
  assert.deepEqual(bodies.exchange, { track_id: "uptake", entity_id: "medium", left: [{ run_id: "swimming", says: "the exchange 'uptake' records nothing of 'medium'" }] });
  const cells = await planted("junctions-compact", "junctions-a", (d) => (d.opening = { trails_of: "cells:0", select: "cells:0" }));
  assert.deepEqual([cells.fields_drawn, cells.exchange, cells.trails_of, cells.select], [[], null, { entity_id: "cells:0", left: [{ run_id: "junctions-a", says: "the run records no place of 'cells:0' in the world for a trail" }] }, { entity_id: "cells:0", left: [] }]);
  // A package whose manifest names no document answers as before: no hint, and its opening unchanged.
  const plain = await openPackage(folderResolver(path.join(play, "driven-shaft")));
  assert.deepEqual([await plain.hint(), plain.presentation, plain.opening.run_id], [{ status: "none" }, null, "drag-1"]);
  // A kind of chart no reader knows yet is drawn as the default, and said; a ninth chart is listed and not opened.
  const folder = path.join(scratch, "hints-read");
  cpSync(path.join(play, "comparisons"), folder, { recursive: true });
  breaker(folder, "as-set-0").hints((d) => (d.charts[0].kind = "bars", d.charts.push(...Array.from({ length: 7 }, (_, k) => ({ chart_id: `more-${k}`, series: [{ track_id: "angle" }] })))));
  restamp(folder);
  const more = await (await openPackage(folderResolver(folder))).hint();
  assert.deepEqual([more.charts[0].kind, more.charts[0].known, more.charts.map((chart) => chart.opened)], [null, false, [true, true, true, true, true, true, true, true, false]]);
  assert.match(more.charts[0].said[0], /"bars" is no kind of chart this reader knows/);
});

test("the opening is worked out in Python as the reader works it out, on every fixture and on a sweep of manifests", () => {
  // Its seconds: about 0.3 (one Python process). Its reason: the tools' validator holds a hinted time against the run the
  // reader opens on (spatial_replay_contract.opening_of, presentation_wrong; comparisons.js, presentation.js).
  const cases = [];
  const entries = (list) => (Array.isArray(list) ? list.filter((item) => item && typeof item === "object" && typeof item.run_id === "string") : []);
  const hintsOf = (opening) => ({ format: NAMES.presentation.format, schema_version: NAMES.schema_version, opening });
  for (const name of FIXTURES) {
    const manifest = readJson(path.join(play, name, NAMES.manifest_file)), runs = entries(manifest.runs), refused = entries(manifest.refused);
    const comparisons = Array.isArray(manifest.comparisons) ? manifest.comparisons : [];
    const variants = [
      manifest,
      { ...manifest, comparisons: [] },
      { ...manifest, comparisons: [...comparisons].reverse() },
      { ...manifest, comparisons: [5, ...comparisons] },
      ...comparisons.map((c) => ({ ...manifest, comparisons: [{ ...c, control: "nowhere" }] })),
      ...comparisons.map((c) => ({ ...manifest, comparisons: [{ ...c, kind: "control", control: undefined }] })),
      ...comparisons.map((c) => ({ ...manifest, comparisons: [{ ...c, cases: [c.cases?.[0], ...(c.cases ?? [])] }] })),
      ...comparisons.map((c) => ({ ...manifest, comparisons: [{ ...c, cases: [...(c.cases ?? [])].reverse() }] })),
    ];
    for (const variant of variants) {
      for (const [r, f] of [[runs, refused], [[...runs].reverse(), refused], [runs.slice(0, 1), refused], [runs.slice(1, 3), []], [[], refused], [runs, [...refused].reverse()]]) {
        cases.push({ manifest: JSON.parse(JSON.stringify(variant)), runs: r, refused: f });
      }
    }
    // A document's opening: each run named (a run, or a refused pick), each comparison, and none.
    const named = [...runs.slice(0, 3), ...refused].map((entry) => entry.run_id);
    const twos = named.flatMap((a) => named.filter((b) => b !== a).map((b) => ({ run_ids: [a, b] })));
    for (const opening of [{}, ...named.map((id) => ({ run_ids: [id] })), ...twos, ...comparisons.filter((c) => typeof c?.comparison_id === "string").map((c) => ({ comparison_id: c.comparison_id }))]) {
      cases.push({ manifest, runs, refused, document: hintsOf(opening) });
    }
  }
  // Refused picks alone in the first arm, the second and both, and nought to three runs with no comparison.
  const run = (id, caseId) => ({ run_id: id, case_id: caseId }), pick = run;
  const control = (cases, controlId) => ({ comparisons: [{ comparison_id: "c", kind: "control", control: controlId, cases }] });
  for (const [manifest, runs, refused] of [
    [control(["p", "a"], "p"), [run("a0", "a")], [pick("p0", "p")]],
    [control(["a", "p"], "a"), [run("a0", "a")], [pick("p0", "p")]],
    [control(["p", "q"], "p"), [], [pick("p0", "p"), pick("q0", "q")]],
    [{ comparisons: [{ comparison_id: "s", kind: "sweep", cases: ["q", "a", "p"] }] }, [run("a0", "a")], [pick("p0", "p"), pick("q0", "q")]],
    ...[0, 1, 2, 3].map((n) => [{ comparisons: [] }, Array.from({ length: n }, (_, k) => run(`r${k}`, `c${k}`)), [pick("p0", "p")]]),
  ]) {
    cases.push({ manifest, runs, refused });
    cases.push({ manifest, runs, refused, document: hintsOf({ time_s: 0 }) });
  }
  const said = python(["-c", `import json, sys\nsys.path.insert(0, ${JSON.stringify(TOOLS)})\nfrom lib import replay_contract as C\nout = []\nfor case in json.load(sys.stdin):\n    if "document" in case:\n        out.append(list(C.presentation_wrong(case["document"], case["manifest"], case["runs"], case["refused"])))\n    else:\n        out.append(C.opening_of(case["manifest"], case["runs"], case["refused"]))\nprint(json.dumps(out))`], { input: JSON.stringify(cases) });
  assert.equal(said.status, 0, said.stderr);
  const theirs = JSON.parse(said.stdout);
  assert.ok(cases.length > 400, String(cases.length));
  const differ = [];
  for (const [k, item] of cases.entries()) {
    // A document's verdict as whether it is sound (its words are each language's own), and what it opens on.
    const ours = item.document ? Object.values(presentationWrong(item.document, item.manifest, item.runs, item.refused)).map((value, n) => (n === 0 ? value === null : value)) : openingOf(item.manifest, item.runs, item.refused);
    if (item.document) theirs[k][0] = theirs[k][0] === null;
    if (JSON.stringify(ours) !== JSON.stringify(theirs[k])) differ.push(`${JSON.stringify(item).slice(0, 300)}: ${JSON.stringify(ours)} and ${JSON.stringify(theirs[k])}`);
  }
  assert.deepEqual(differ.slice(0, 5), []);
});

test("a chart of a hint: its rules are one in both validators", () => {
  // Its seconds: about 0.2 (one Python process). Its reason: the form is the charts' one form, held alike by the engine's
  // table and the reader. That the reader holds it as the viewer's one reader of charts does (src/charts/request.js,
  // readCharts) is held in tests/spatial_replay_view_parity.test.mjs, on the same charts: the view is not laid out in
  // the tree main's gate runs this file in.
  const form = { chart_id: "c", label: "Words", kind: "line", series: [{ track_id: "t", entity_id: "e", member_id: "m", worked: "rate" }] };
  const charts = [
    form, { ...form, label: null }, { ...form, label: "" }, { ...form, kind: null }, { ...form, kind: "bars" }, { ...form, kind: "" },
    { ...form, chart_id: undefined }, { ...form, chart_id: null }, { ...form, chart_id: "a b" }, { ...form, scale: [0, 1] }, { ...form, scale: null },
    { ...form, series: [] }, { ...form, series: {} }, { ...form, series: [5] }, { ...form, series: [{}] }, { ...form, series: [{ track_id: "t", worked: "mean" }] },
    { ...form, series: [{ track_id: "t", entity_id: "bodies:17" }] }, { ...form, series: [{ track_id: "t", entity_id: "bodies:017" }] }, { ...form, series: [{ track_id: "t", entity_id: null, member_id: null, worked: null }] },
    { ...form, series: [{ track_id: "t", member_id: 3 }] }, { ...form, label: 7 }, { ...form, kind: 7 }, { ...form, kind: "pair" }, { ...form, kind: "pair", series: [form.series[0], form.series[0]] },
    5, null, [], { ...form, window: [0, 1] }, { ...form, series: [{ track_id: "t", window: 2 }] },
  ].map((chart) => JSON.parse(JSON.stringify(chart ?? null)));
  const said = python(["-c", `import json, sys\nsys.path.insert(0, ${JSON.stringify(TOOLS)})\nfrom lib import replay_contract as C\nprint(json.dumps([C.chart_wrong(chart, set()) is not None for chart in json.load(sys.stdin)]))`], { input: JSON.stringify(charts) });
  assert.equal(said.status, 0, said.stderr);
  const theirs = JSON.parse(said.stdout), wrong = [];
  for (const [k, chart] of charts.entries()) {
    const ours = chartWrong(chart, new Set()) !== null;
    if (ours !== theirs[k]) wrong.push(`${JSON.stringify(chart)}: the reader ${ours}, the tools ${theirs[k]}`);
  }
  assert.deepEqual(wrong, []);
});

test("a document nests at most 64 deep: 64 is read, 65 and far past it are json.invalid in both validators, and neither stops", async () => {
  // Its seconds: about 2 (65 copies of comparisons and driven-shaft, each read by the tools' validator and the packed ones
  // by the reader's). Its reason: O28, the lead's cap of 10 December 2026. Every JSON document a validator reads, at the
  // source level and packed, is given a list as its first field, so that the document nests 2, 64, 65, 3,000 and 20,000
  // deep (its own object counted: {} 1 deep, [[1]] 2). At 64 each validator says what it says at 2; from 65, json.invalid
  // of that document. The tools' validator stopped at 497 before (a walk that recursed) and the reader at about 2,022: the
  // depth is now found on the text before it is parsed (nests_past, nestsPast).
  const DEPTHS = [2, 64, 65, 3000, 20000], compared = ["comparisons", "runs/as-set-0"], events = ["driven-shaft", "runs/drag-1"];
  const levels = {
    source: [fixtures, [[compared, NAMES.manifest_file], [compared, NAMES.presentation.file], [compared, "view.json"], [compared, "source_arrays.json"], [compared, "evidence.json"], [events, "events.json"]]],
    play: [play, [[compared, NAMES.manifest_file], [compared, NAMES.presentation.file], [compared, NAMES.report_file], [compared, "view.json"], [compared, "replay.json"], [compared, "evidence.json"], [events, "events.json"]]],
  };
  const made = [];
  for (const [level, [root, documents]] of Object.entries(levels)) {
    for (const [[name, run], file] of documents) {
      const document = file.endsWith(".json") && !file.includes("/") && [NAMES.manifest_file, NAMES.presentation.file, NAMES.report_file].includes(file) ? file : `${run}/${file}`;
      for (const depth of DEPTHS) {
        const folder = path.join(scratch, "deep", `${made.length}`.padStart(3, "0")), base = path.join(root, name);
        cpSync(base, folder, { recursive: true });
        const file = path.join(folder, document), text = readFileSync(file, "utf8");
        assert.ok(text.startsWith("{"), document);
        writeFileSync(file, `{"deep": ${"[".repeat(depth - 1)}${"]".repeat(depth - 1)}, ${text.slice(1)}`);
        if (level === "play" && document !== NAMES.manifest_file) restamp(folder); // the manifest gives no digest of its own
        made.push({ level, document, depth, folder });
      }
    }
  }
  const said = tool("check_replay_package.py", "--json", ...made.map((item) => item.folder));
  assert.equal(said.status, 1, said.stderr);
  const theirs = JSON.parse(said.stdout), codes = (report) => [...new Set(report.problems.map((item) => item.code))].sort();
  const found = new Map(), wrong = [];
  for (const [k, item] of made.entries()) {
    const tools = codes(theirs[k]), reader = item.level === "play" ? codes(await checkPackage(folderResolver(item.folder))) : tools;
    found.set(`${item.level} ${item.document} ${item.depth}`, tools);
    if (JSON.stringify(tools) !== JSON.stringify(reader)) wrong.push(`${item.level} ${item.document} ${item.depth}: the tools ${tools}, the reader ${reader}`);
    const named = theirs[k].problems.some((problem) => problem.code === "json.invalid" && problem.file === item.document && /nests deeper than 64/.test(problem.says));
    if ((item.depth > 64) !== named) wrong.push(`${item.level} ${item.document} ${item.depth}: json.invalid of it ${named}`);
  }
  for (const { level, document } of made.filter((item) => item.depth === 2)) if (JSON.stringify(found.get(`${level} ${document} 64`)) !== JSON.stringify(found.get(`${level} ${document} 2`))) wrong.push(`${level} ${document}: 64 deep is not read as 2 deep is`);
  assert.deepEqual(wrong, []);
  // The tools' validator on one document 20,000 deep alone answers as for any problem: exit 1 and its report.
  const alone = tool("check_replay_package.py", "--json", made.find((item) => item.depth === 20000).folder);
  assert.deepEqual([alone.status, JSON.parse(alone.stdout).readable], [1, false]);
});

test("the four additions to an opening: one rule in both languages, in the document and against each run of every fixture", () => {
  // Its seconds: about 0.4 (one Python process; every fixture's views read). Its reason: the four additions the lead
  // approved on 10 December 2026 (PRESENTATION.md, "Added on 9 December 2026"). What is wrong in the document drops it, in
  // the same words in both languages (opening_wrong, openingWrong); what one run cannot give of them is said in the same
  // words (added_left, addedLeft: the recorder refuses it, the reader says it); the ways a run's field can take, as the
  // view offers them (field_ways); and a place for a trail, as the view's trails find one (has_place, held against the
  // view's own rule in tests/spatial_replay_view_parity.test.mjs, which the gate's tree does not lay out).
  const openings = [
    {}, { fields: ["f"] }, { fields: [{ field_id: "f", drawn: ["volume"] }] }, { fields: [{ field_id: "f" }] }, { fields: [{ field_id: "f", drawn: null }] }, { fields: [{ field_id: "f", drawn: [] }] },
    { fields: [{ field_id: "f", drawn: ["cutaway", "slice"] }] }, { fields: [{ field_id: "f", drawn: ["volume", "volume"] }] }, { fields: [{ field_id: "f", drawn: "volume" }] }, { fields: [{ field_id: "f", drawn: ["volume", 3] }] },
    { fields: [{ field_id: "f", drawn: [" "] }] }, { fields: [{ field_id: "f", drawn: ["volume"], opacity: 0.5 }] }, { fields: [{ drawn: ["volume"] }] }, { fields: [{ field_id: "a b", drawn: ["volume"] }] },
    { fields: ["f", { field_id: "f", drawn: ["slice"] }] }, { fields: ["f", "f"] }, { fields: [5, { field_id: "f", drawn: 5 }] }, { fields: [[]] }, { fields: {} }, { fields: [null] },
    { exchange: { track_id: "t" } }, { exchange: { track_id: "t", entity_id: "e" } }, { exchange: { track_id: "t", entity_id: "pop:17" } }, { exchange: { track_id: "t", entity_id: null } },
    { exchange: "t" }, { exchange: { entity_id: "e" } }, { exchange: { track_id: "t", entity_id: "pop:017" } }, { exchange: { track_id: "t", window: [0, 1] } }, { exchange: null }, { exchange: [] },
    { trails_of: "e" }, { trails_of: "pop:3" }, { trails_of: "pop:03" }, { trails_of: 7 }, { trails_of: null }, { trails_of: "a b" },
    { select: "e" }, { select: "pop:0" }, { select: "" }, { select: ["e"] }, { trail_length_s: 2 }, { opacity: 0.5 }, { slice_at: 0 },
  ].map((more) => ({ run_ids: ["r"], ...more }));
  // Every fixture run's view, and against each: the ways of each field and of one it does not give; a place of each
  // entity and of members 0 and 1 of each population; and an opening of each addition, of each id the view declares and
  // of some it does not.
  const views = {}, ways = [], places = [], left = [];
  for (const name of FIXTURES) {
    const manifest = readJson(path.join(play, name, NAMES.manifest_file));
    for (const entry of manifest.runs) {
      const key = `${name}/${entry.run_id}`, view = (views[key] = readJson(path.join(play, name, "runs", entry.run_id, "view.json")));
      const fields = (view.fields ?? []).map((field) => field.field_id), entities = (view.entities ?? []).map((entity) => entity.id);
      const members = (view.domains ?? []).filter((domain) => domain.kind === "population").flatMap((domain) => [`${domain.domain_id}:0`, `${domain.domain_id}:1`]);
      for (const field of [...fields, "nowhere"]) {
        ways.push([key, field]);
        left.push([key, { fields: [{ field_id: field, drawn: ["slice", "level", "volume"] }, { field_id: `${field}-too`, drawn: ["volume"] }] }]);
      }
      for (const id of [...entities, ...members, "nobody", "nobody:0"]) {
        places.push([key, id]);
        left.push([key, { trails_of: id }], [key, { select: id }]);
      }
      for (const track of view.tracks ?? []) {
        const bodies = [...(track.entity_ids ?? []).slice(0, 1), ...(track.population_id ? [`${track.population_id}:0`, `${track.population_id}:x`] : []), "medium", "nobody:2"];
        left.push([key, { exchange: { track_id: track.track_id } }], ...bodies.map((entity) => [key, { exchange: { track_id: track.track_id, entity_id: entity } }]));
      }
      left.push([key, { exchange: { track_id: "nothing" } }]);
    }
  }
  const program = `import json, sys\nsys.path.insert(0, ${JSON.stringify(TOOLS)})\nfrom lib import replay_contract as C\nd = json.load(sys.stdin)\nv = d["views"]\nruns = [{"run_id": "r", "case_id": "r"}]\nprint(json.dumps({"wrong": [C.opening_wrong(o, {}, runs, [], set())[0] for o in d["openings"]], "ways": [C.field_ways(v[k], f) for k, f in d["ways"]], "places": [C.has_place(v[k], e) for k, e in d["places"]], "left": [C.added_left(o, v[k]) for k, o in d["left"]]}))`;
  const said = python(["-c", program], { input: JSON.stringify({ openings, views, ways, places, left }) });
  assert.equal(said.status, 0, said.stderr);
  const theirs = JSON.parse(said.stdout), runs = [{ run_id: "r", case_id: "r" }];
  const ours = {
    wrong: openings.map((opening) => openingWrong(opening, {}, runs, [], new Set()).wrong),
    ways: ways.map(([key, field]) => fieldWays(views[key], field)),
    places: places.map(([key, id]) => hasPlace(views[key], id)),
    left: left.map(([key, opening]) => addedLeft(opening, views[key])),
  };
  const differ = Object.keys(ours).flatMap((part) => ours[part].map((value, k) => [part, k, value, theirs[part][k]]).filter(([, , a, b]) => JSON.stringify(a) !== JSON.stringify(b)));
  assert.deepEqual(differ.slice(0, 5), []);
  // Not held vacuously: the document's verdicts (the first breach of each opening, in order), and on the fixtures, fields
  // that are and are not seen through, places found and not, and words said against a run of each kind.
  assert.deepEqual(ours.wrong.map((words) => words?.replace(/^the opening's /, "") ?? null), [
    null, null, null, null, null, null, null, null, ...Array(6).fill("field at 0 is not {field_id, drawn}: a field's id, and drawn a list of words"),
    ...Array(6).fill("fields are not a list of field ids, each once"),
    null, null, null, null, ...Array(6).fill("exchange is not {track_id}, with an entity_id where given, of ids"),
    null, null, ...Array(4).fill("trails_of is not an entity's id"), null, null, ...Array(2).fill("select is not an entity's id"),
    "opening gives 'trail_length_s', which an opening has not", "opening gives 'opacity', which an opening has not", "opening gives 'slice_at', which an opening has not",
  ].map((words) => (words?.startsWith("opening gives") ? `the ${words}` : words)));
  assert.ok(ours.ways.some((found) => found?.includes("volume")) && ours.ways.some((found) => found && !found.includes("volume")) && ours.ways.includes(null));
  assert.ok(ours.places.includes(true) && ours.places.includes(false));
  const words = new Set(ours.left.flat().map((says) => says.replace(/'[^']*'/g, "X")));
  assert.deepEqual([...words].sort(), [
    "the exchange X records nothing of X", "the field X cannot be drawn as volume in the run: it is drawn as the viewer's default", "the run declares no entity X to draw the trails of", "the run declares no entity X to open the card of",
    "the run records no place of X in the world for a trail", "the run records no track X to show what moved", "the track X is not an exchange",
  ]);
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
  // Every entity's heading at once (`entitiesAt`) is blended in place (`arcInto`, src/spatial/math.js), and gives the 64
  // bits that `arc` gives one heading, and `slerp` one turn: on pairs of directions and of quaternions, equal, opposite,
  // nearly opposite, near, with signed zeros and of no length, and made of a linear congruential sequence, the same every
  // time; as the reader reads them, the entity's numbers in the middle of a row of three. A planted fault is caught.
  const math = path.join(ROOT, "src", "spatial", "math.js"), { arc, slerp, arcInto } = await import(pathToFileURL(math).href);
  const bits = (value) => {
    const view = new DataView(new ArrayBuffer(8));
    view.setFloat64(0, value);
    return view.getBigUint64(0).toString(16);
  };
  let seed = 12345;
  const next = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648) * 2 - 1;
  const unit = (width) => {
    const drawn = Array.from({ length: width }, next), length = Math.hypot(...drawn);
    return drawn.map((value) => value / length);
  };
  const PAIRS = [];
  for (const width of [3, 4]) {
    const one = width === 3 ? [1, 0, 0] : [0, 0, 0, 1], none = Array(width).fill(0), minus = one.map((value) => -value);
    PAIRS.push([`equal (${width})`, one, one, 0.5], [`opposite (${width})`, one, minus, 0.5], [`of no length (${width})`, none, one, 0.5], [`both of no length (${width})`, none, none, 0.25]);
    PAIRS.push([`signed zeros (${width})`, one.map((value) => (value ? value : -0)), one, 0.25], [`at either end (${width})`, unit(width), unit(width), 1]);
    for (let k = 0; k < 300; k += 1) {
      const a = unit(width), u = [0, 1, 0.5, Math.abs(next()), 1e-17, 1 - 1e-16][k % 6];
      const [name, b] = k % 5 === 0 ? ["near", a.map((value) => value + 1e-12 * next())] : k % 7 === 0 ? ["nearly opposite", a.map((value) => -value + 1e-10 * next())] : ["made", unit(width)];
      PAIRS.push([`${name} ${k} (${width})`, a, b, u]);
    }
  }
  const whole = (a, b, u) => {
    const found = a.length === 4 ? slerp(Float64Array.from(a), Float64Array.from(b), u) : arc(Float64Array.from(a), Float64Array.from(b), u);
    return found ? Array.from(found, bits) : null;
  };
  const inPlace = (into, a, b, u) => {
    const width = a.length, rowA = new Float64Array(3 * width), rowB = new Float64Array(3 * width), out = new Float64Array(3 * width).fill(7);
    rowA.set(a, width);
    rowB.set(b, width);
    const wrote = into(rowA, width, rowB, width, width, u, out, width), untouched = [...out.subarray(0, width), ...out.subarray(2 * width)].every((value) => value === 7);
    return !untouched ? "written outside its place" : wrote ? Array.from(out.subarray(width, 2 * width), bits) : out.every((value) => value === 7) ? null : "written though no arc joins them";
  };
  const differ = (into) => PAIRS.filter(([, a, b, u]) => JSON.stringify(inPlace(into, a, b, u)) !== JSON.stringify(whole(a, b, u))).map(([name]) => name);
  assert.deepEqual(differ(arcInto), []);
  // By hand: two opposite directions, and two of no length, have no arc; a direction of no length and +x half way give
  // +x times sin(pi/4) (a stored direction is never of no length: unit.norm); q and -q are one turn, given as q.
  assert.deepEqual(["opposite (3)", "of no length (3)", "both of no length (4)", "opposite (4)"].map((name) => whole(...PAIRS.find(([pair]) => pair === name).slice(1))), [null, [bits(Math.sin(Math.PI / 4)), "0", "0"], null, ["0", "0", "0", "3ff0000000000000"]]);
  let planted = 0;
  const plantedWith = async (old, replacement) => {
    const source = readFileSync(math, "utf8");
    assert.equal(source.split(old).length, 2, `the planted text stands once in math.js: ${old}`);
    const file = path.join(scratch, `math-planted-${(planted += 1)}.mjs`);
    writeFileSync(file, source.replace(old, replacement));
    return (await import(pathToFileURL(file).href)).arcInto;
  };
  const noTurn = differ(await plantedWith("flip = -1;", "flip = 1;"));
  assert.ok(noTurn.includes("opposite (4)") && noTurn.some((name) => name.startsWith("nearly opposite") && name.endsWith("(4)")), `a turn not taken to the first's side: ${JSON.stringify(noTurn.slice(0, 5))}`);
  const bySine = differ(await plantedWith("const angle = 2 * Math.atan2(Math.sqrt(apart), together);", "const angle = 2 * Math.asin(Math.sqrt(apart) / 2);"));
  assert.ok(bySine.length > 0, "the angle worked out by its sine is caught");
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
  // Every entity of the track at once, typed (RunView.entitiesAt): three numbers for each of the six, in the track's order,
  // and given only where its sample is unmasked and it is alive then. On sample 1, 1/8 s: entity-0 at (1, 0, 0), entity-2
  // at (1, 20, 0) and entity-3 at (1, 30, 0); entity-1 is not born yet, and entity-4 and entity-5 are not either.
  const every = async (time, side = "at") => {
    await run.prepare(time, { side });
    const found = run.entitiesAt("positions", time, side);
    return { status: found.status, sampleTime: found.sampleTime, valid: found.valid && Array.from(found.valid), given: found.values && Array.from(found.valid, (ok, k) => (ok ? Array.from(found.values.subarray(3 * k, 3 * k + 3)) : null)) };
  };
  const early = await every(1 / 8);
  assert.deepEqual(early, { status: "saved", sampleTime: 0.125, valid: [1, 0, 1, 1, 0, 0], given: [[1, 0, 0], null, [1, 20, 0], [1, 30, 0], null, null] });
  // At the division, both sides of it: just before, the first segment's left-limit sample, entity-3 at (4, 30, 0) and its
  // two not yet there; at it, entity-3 gone and its two at (4, 30, 0), where it ended.
  assert.deepEqual((await every(0.5, "before")).given, [[4, 0, 0], [4, 10, 0], [4, 20, 0], [4, 30, 0], null, null]);
  assert.deepEqual((await every(0.5)).given, [[4, 0, 0], [4, 10, 0], [4, 20, 0], null, [4, 30, 0], [4, 30, 0]]);
  // Half way to 5/8 s, linear: entity-0 at (4.5, 0, 0), ..., entity-4 at (4, 30.5, 0) and entity-5 at (4, 29.5, 0).
  await run.prepare(0.5625);
  const between = run.entitiesAt("positions", 0.5625);
  assert.deepEqual([between.status, between.sampleTime, between.nextTime, between.policy, between.count, between.width, between.ids], ["interpolated", 0.5, 0.625, "linear", 6, 3, ["entity-0", "entity-1", "entity-2", "entity-3", "entity-4", "entity-5"]]);
  assert.deepEqual(Array.from(between.values.subarray(12, 18)), [4, 30.5, 0, 4, 29.5, 0]);
  assert.ok(between.values instanceof Float64Array && between.valid instanceof Uint8Array);
  // Half way to 3/4 s entity-2's next sample is masked (it is retired then): it is given no place beside it. The values are
  // the track's own buffers, the same as half way to 5/8 s, written anew: nothing that grows with the entities is made.
  await run.prepare(0.6875);
  const later = run.entitiesAt("positions", 0.6875);
  assert.ok(later.values === between.values && later.valid === between.valid);
  assert.deepEqual([Array.from(later.valid), Array.from(later.values.subarray(0, 3)), Array.from(later.values.subarray(12, 15))], [[1, 1, 0, 0, 1, 1], [5.5, 0, 0], [4, 31.5, 0]]);
  // Outside what was recorded, and a track that does not lie on entities: unavailable, with the reason.
  assert.deepEqual([run.entitiesAt("positions", 1.25).status, run.entitiesAt("positions", 1.25).reason], ["unavailable", "Nothing was recorded at this time."]);
  assert.equal(run.entitiesAt("no-such-track", 0.5).status, "unavailable");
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

// The sheet once more, read by no validator: its first face names the vertex 0 twice (its face_vertices start 0, 0, 2 in
// place of 0, 1, 2). Its data file has its new digest, so only what joins what is wrong.
const sheetUnchecked = path.join(play, "sheet-twice-unchecked");
cpSync(path.join(play, "sheet"), sheetUnchecked, { recursive: true });
breaker(sheetUnchecked, "sheet-a").array("e0-face-vertices", (f) => (f[1] = f[0]));
restamp(sheetUnchecked);

test("a sheet's faces are its cells: seven six-sided cells sharing their corners, read whole once, each cell with its own value", async () => {
  // By hand (make_replay_fixtures.py, sheet): cell k is centred at c_k, (0, 0), (3, 2), (0, 4), (-3, 2), (-3, -2), (0, -4),
  // (3, -2), with its corners c_k + (2, 0), (1, 2), (-1, 2), (-2, 0), (-1, -2), (1, -2), counter-clockwise, at z = 0. The
  // vertices are listed in the order the cells first name them: the middle cell's six (v0 to v5), then the corners no
  // cell before named, 4, 3, 3, 3, 3 and 2 of them: 24. Each face has six vertices, so the offsets are 0, 6, ..., 42.
  const CENTRES = [[0, 0], [3, 2], [0, 4], [-3, 2], [-3, -2], [0, -4], [3, -2]], CORNERS = [[2, 0], [1, 2], [-1, 2], [-2, 0], [-1, -2], [1, -2]];
  const CELLS = CENTRES.map((_, k) => `cell-${k}`);
  const run = await open("sheet", "sheet-a");
  assert.equal(run.blocked, null);
  // Nothing is read until a time is asked for.
  assert.deepEqual(run.surface("sheet-0-surface", 0.25), { status: "loading" });
  await run.prepare(0.25);
  const surface = run.surface("sheet-0-surface", 0.25);
  assert.deepEqual([surface.status, surface.epoch, surface.vertexCount, surface.faceCount, surface.valid], ["static", "e0", 24, 7, null]);
  assert.deepEqual(Array.from(surface.faceOffsets), [0, 6, 12, 18, 24, 30, 36, 42]);
  assert.ok(surface.faceOffsets instanceof Uint32Array && surface.faceVertices instanceof Uint32Array && surface.vertices instanceof Float64Array);
  // Each face's k-th vertex is its cell's k-th corner.
  for (const [face, [cx, cy]] of CENTRES.entries()) {
    for (const [k, [x, y]] of CORNERS.entries()) {
      const vertex = surface.faceVertices[surface.faceOffsets[face] + k];
      assert.deepEqual(Array.from(surface.vertices.subarray(3 * vertex, 3 * vertex + 3)), [cx + x, cy + y, 0], `face ${face}, corner ${k}`);
    }
  }
  // The cells share their corners: (2, 0) is the middle cell's corner 0, cell 1's corner 4, (3, 2) + (-1, -2), and cell 6's
  // corner 2, (3, -2) + (-1, 2): one vertex, v0, the first named.
  assert.deepEqual([surface.faceVertices[0], surface.faceVertices[6 + 4], surface.faceVertices[36 + 2]], [0, 0, 0]);
  assert.deepEqual([surface.vertexIds.length, surface.vertexIds[0], surface.vertexIds[23], surface.faceIds, surface.faceEntityIds], [24, "v0", "v23", CELLS.map((_, k) => `f${k}`), CELLS]);
  // A surface that does not move is the same object at every call within its epoch, and nothing more is read for it.
  const fetched = run.store.held().fetched;
  assert.equal(run.surface("sheet-0-surface", 0.375), surface);
  assert.equal(run.store.held().fetched, fetched);
  // The epoch in force: e0 from the run's start to 0.5 s, e1 from it to the run's end; on the side `before` of 0.5 s, e0;
  // none before the start or after the end.
  assert.deepEqual(["at", "before"].map((side) => run.epoch("sheet-0-surface", 0.5, side)?.epoch_id), ["e1", "e0"]);
  assert.deepEqual([run.epoch("sheet-0-surface", 0)?.epoch_id, run.epoch("sheet-0-surface", 1)?.epoch_id, run.epoch("sheet-0-surface", 0, "before"), run.epoch("sheet-0-surface", 1.25)], ["e0", "e1", null, null]);
  assert.equal(run.surface("sheet-0-surface", 1.25).status, "unavailable");
  // At 0.5 s cell 3, centred at (-3, 2), divides along its middle: cell-7 its upper half, (-1, 2), (-2, 4), (-4, 4),
  // (-5, 2), cell-8 its lower half, (-5, 2), (-4, 0), (-2, 0), (-1, 2). e1 has the same 24 vertices with the same ids and
  // eight faces: the cells 0, 1, 2, 4, 5, 6, 7 and 8; six faces of six, then two of four: offsets 0, 6, ..., 36, 40, 44.
  await run.prepare(0.5);
  const divided = run.surface("sheet-0-surface", 0.5), before = run.surface("sheet-0-surface", 0.5, "before");
  assert.deepEqual([before.epoch, before.faceCount, before.faceEntityIds[3]], ["e0", 7, "cell-3"]);
  // Each face's id is the number of its cell, so a cell that is in both epochs keeps its face's id (f4 is cell 4 in both),
  // and the two halves have ids no earlier epoch used, f7 and f8; f3, cell 3's, is not used again.
  assert.deepEqual([divided.epoch, divided.vertexCount, divided.faceCount, Array.from(divided.faceOffsets), divided.faceEntityIds, divided.faceIds], ["e1", 24, 8, [0, 6, 12, 18, 24, 30, 36, 40, 44], ["cell-0", "cell-1", "cell-2", "cell-4", "cell-5", "cell-6", "cell-7", "cell-8"], ["f0", "f1", "f2", "f4", "f5", "f6", "f7", "f8"]]);
  assert.deepEqual([before.faceIds[3], before.faceIds[4], before.faceEntityIds[4], divided.faceIds[3], divided.faceEntityIds[3]], ["f3", "f4", "cell-4", "f4", "cell-4"]);
  const cornersOf = (found, face) => Array.from(found.faceVertices.subarray(found.faceOffsets[face], found.faceOffsets[face + 1]), (vertex) => Array.from(found.vertices.subarray(3 * vertex, 3 * vertex + 2)));
  assert.deepEqual([cornersOf(divided, 6), cornersOf(divided, 7)], [[[-1, 2], [-2, 4], [-4, 4], [-5, 2]], [[-5, 2], [-4, 0], [-2, 0], [-1, 2]]]);
  // A corner keeps its id across the division: (-1, 2), the middle cell's corner 2, is v2 in both epochs.
  assert.deepEqual([before.faceVertices[2], divided.faceVertices[36], before.vertexIds[2], divided.vertexIds[2]], [2, 2, "v2", "v2"]);
  // The parent is alive just before the division and not at it; its halves from it on, with their own values: k + t.
  assert.deepEqual([run.alive("cell-3", 0.5, "before"), run.alive("cell-3", 0.5), run.alive("cell-7", 0.5, "before"), run.alive("cell-7", 0.5)], [true, false, false, true]);
  assert.deepEqual([run.sample("cell-value", 0.5, "before", { entity: "cell-3" }).value, run.sample("cell-value", 0.5, "at", { entity: "cell-3" }).status, run.sample("cell-value", 0.5, "at", { entity: "cell-8" }).value], [3.5, "unavailable", 8.5]);
  assert.deepEqual(run.events.map((event) => [event.event_id, event.time, event.entity_ids]), [["cell-3-divided", 0.5, ["cell-3", "cell-7", "cell-8"]]]);
  // A cell's value is an ordinary quantity of the cell, k + t: cell 3 half way from 1/4 s to 1/2 s is 3.375.
  await run.prepare(0.375);
  near([run.sample("cell-value", 0.375, "at", { entity: "cell-3" }).value], [3.375]);
  // The shape draws the sheet's domain, in its frame.
  assert.deepEqual([run.shapes.get("sheet-0-faces").kind, run.shapes.get("sheet-0-faces").domain_id, run.domains.get("sheet-0-surface").frame], ["surface", "sheet-0-surface", "world"]);
  assert.equal(run.surface("no-such-surface", 0.5).status, "unavailable");
  // A package no validator read, whose first face names the vertex 0 twice: the reader holds what joins what when it reads
  // it, gives no surface, and says why.
  const unchecked = await open("sheet-twice-unchecked", "sheet-a");
  await unchecked.prepare(0.25);
  const refused = unchecked.surface("sheet-0-surface", 0.25);
  assert.equal(refused.status, "unavailable");
  assert.match(refused.reason, /its face 0 names the vertex 0 twice/);
  assert.deepEqual(unchecked.problems.map((problem) => problem.code), ["surface.faces"]);
  assert.equal(unchecked.surface("sheet-0-surface", 0.375).status, "unavailable", "and it stays so");
});

test("a value on a surface's faces and one on its vertices keep to their faces and vertices, typed, and a missing one stays missing", async () => {
  // By hand (make_replay_fixtures.py, surface): one body whose surface is a flat fan, the middle vertex v0 at (0, 0, 0) and
  // the ring v1 to v6 at (2, 0), (1, 2), (-1, 2), (-2, 0), (-1, -2), (1, -2); face f is (v0, v(f + 1), v(f + 2)), the last
  // (v0, v6, v1). Samples every 1/4 s. The value on face f is f + 4t, linear between samples, with face 2 masked at 0.5 s;
  // the value on vertex j is j + 8t, held from each sample to the next.
  const run = await open("surface", "surface-a");
  assert.equal(run.blocked, null);
  await run.prepare(0.25);
  const surface = run.surface("body-0-surface", 0.25);
  assert.deepEqual([surface.status, surface.vertexCount, surface.faceCount, Array.from(surface.faceOffsets), Array.from(surface.faceVertices), surface.vertexIds, surface.faceIds, surface.faceEntityIds], ["static", 7, 6, [0, 3, 6, 9, 12, 15, 18], [0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 5, 0, 5, 6, 0, 6, 1], null, null, null]);
  assert.deepEqual(Array.from(surface.vertices), [0, 0, 0, 2, 0, 0, 1, 2, 0, -1, 2, 0, -2, 0, 0, -1, -2, 0, 1, -2, 0]);
  // On a sample, 1/4 s: face f has f + 1, vertex j has j + 2. Typed views, every face or vertex at once; no ids (each is
  // known by its place).
  const faces = run.onSurface("face-value", 0.25), vertices = run.onSurface("vertex-value", 0.25);
  assert.deepEqual([faces.status, faces.association, faces.epoch, faces.count, faces.ids, faces.sampleTime], ["saved", "face", "e0", 6, null, 0.25]);
  assert.ok(faces.values instanceof Float64Array && faces.valid instanceof Uint8Array);
  assert.deepEqual([Array.from(faces.values.subarray(0, 6)), Array.from(faces.valid.subarray(0, 6))], [[1, 2, 3, 4, 5, 6], [1, 1, 1, 1, 1, 1]]);
  assert.deepEqual([vertices.status, vertices.association, vertices.count, Array.from(vertices.values)], ["saved", "vertex", 7, [2, 3, 4, 5, 6, 7, 8]]);
  // Half way to 1/2 s, 3/8 s: face f has f + 1.5 by its linear policy, but face 2, masked at 1/2 s, has none; vertex j keeps
  // j + 2, held from 1/4 s.
  await run.prepare(0.375);
  const between = run.onSurface("face-value", 0.375);
  assert.deepEqual([between.status, between.sampleTime, between.nextTime, between.policy], ["interpolated", 0.25, 0.5, "linear"]);
  assert.deepEqual(Array.from(between.valid), [1, 1, 0, 1, 1, 1]);
  assert.deepEqual([0, 1, 3, 4, 5].map((f) => between.values[f]), [1.5, 2.5, 4.5, 5.5, 6.5]);
  const held = run.onSurface("vertex-value", 0.375);
  assert.deepEqual([held.status, held.sampleTime, Array.from(held.values)], ["held", 0.25, [2, 3, 4, 5, 6, 7, 8]]);
  // At 1/2 s face 2 is missing and the others are f + 2.
  await run.prepare(0.5);
  const masked = run.onSurface("face-value", 0.5);
  assert.deepEqual([masked.status, Array.from(masked.valid), [0, 1, 3].map((f) => masked.values[f])], ["saved", [1, 1, 0, 1, 1, 1], [2, 3, 5]]);
  // Between two samples the values are the track's own buffers, written anew at each call: nothing that grows with the
  // faces is made for a call. On a sample they are views over the store's chunks.
  await run.prepare(0.625);
  const once = run.onSurface("face-value", 0.625), again = run.onSurface("face-value", 0.625);
  assert.equal(once.values, again.values);
  assert.deepEqual([once.values[0], once.values[5]], [2.5, 7.5]);
  // A value on a surface is read by onSurface(); the reader of entities gives none of it, nor along() of a curve.
  assert.equal(run.sample("face-value", 0.25).status, "unavailable");
  assert.equal(run.along("face-value", 0.25).status, "unavailable");
  assert.equal(run.onSurface("no-such-track", 0.25).status, "unavailable");
  assert.equal(run.tracks.get("face-value").frame, "world");
});

// The body at rest once more, read by no validator: v2 stores 7 at 1/4 s on its category track, a number its categories
// do not name. Its data file has its new digest, so only that is wrong.
const surfaceStray = path.join(play, "surface-stray-unchecked");
cpSync(path.join(play, "surface"), surfaceStray, { recursive: true });
breaker(surfaceStray, "surface-a").array("vertex-state", (c) => (c[9] = 7));
restamp(surfaceStray);

test("a vector on a surface's faces, a category on its vertices and a mask on its moving vertices are read as declared", async () => {
  // By hand (make_replay_fixtures.py, surface). At rest: the vector on face f is (f, 2f, 4t) in the world, linear between
  // samples 1/4 s apart; the category of vertex j is held: v0 "middle" (1) throughout, v1 "rim" (0) until 0.5 s and
  // "pinned" (2) from it on, the others "rim".
  const rest = await open("surface", "surface-a");
  await rest.prepare(0.25);
  const push = rest.onSurface("face-push", 0.25); // (f, 2f, 1) on its sample at 1/4 s
  assert.deepEqual([push.status, push.association, push.width, push.count, Array.from(push.values)], ["saved", "face", 3, 6, [0, 0, 1, 1, 2, 1, 2, 4, 1, 3, 6, 1, 4, 8, 1, 5, 10, 1]]);
  await rest.prepare(0.375);
  const between = rest.onSurface("face-push", 0.375); // half way to 1/2 s: (f, 2f, 1.5)
  assert.deepEqual([between.status, Array.from(between.values)], ["interpolated", [0, 0, 1.5, 1, 2, 1.5, 2, 4, 1.5, 3, 6, 1.5, 4, 8, 1.5, 5, 10, 1.5]]);
  const state = (time, side = "at") => rest.onSurface("vertex-state", time, side);
  const held = state(0.375);
  assert.deepEqual([held.status, held.sampleTime, Array.from(held.values), held.categories], ["held", 0.25, [1, 0, 0, 0, 0, 0, 0], { 0: "rim", 1: "middle", 2: "pinned" }]);
  await rest.prepare(0.5);
  const pinned = state(0.5);
  assert.deepEqual([pinned.status, Array.from(pinned.values), pinned.categories[String(pinned.values[1])]], ["saved", [1, 2, 0, 0, 0, 0, 0], "pinned"]);
  // Just before 0.5 s, a held category's limit from the left is the sample before: v1 still "rim".
  await rest.prepare(0.5, { side: "before" });
  assert.deepEqual([state(0.5, "before").status, Array.from(state(0.5, "before").values)], ["held", [1, 0, 0, 0, 0, 0, 0]]);
  // A category is held to its names when it is read: a package no validator read, whose v2 stores 7 at 1/4 s, gives no
  // values there, and says why.
  const stray = await open("surface-stray-unchecked", "surface-a");
  await stray.prepare(0.25);
  const refused = stray.onSurface("vertex-state", 0.25);
  assert.equal(refused.status, "unavailable");
  assert.match(refused.reason, /stores 7, which its categories \(0, 1, 2\) do not name/);
  assert.deepEqual(stray.problems.map((problem) => problem.code), ["quantity.category"]);
  // Growing: from 0.5 s each vertex of e1 is at 1 + t times its place, the ring and then the middles of the outer edges;
  // v3, the ring's (-1, 2), is masked in the sample at 1 s.
  const PLACES = [[0, 0], [2, 0], [1, 2], [-1, 2], [-2, 0], [-1, -2], [1, -2], [1.5, 1], [0, 2], [-1.5, 1], [-1.5, -1], [0, -2], [1.5, -1]];
  const growing = await open("surface", "surface-b");
  const given = (found, t) => PLACES.forEach(([x, y], j) => j !== 3 && assert.deepEqual(Array.from(found.vertices.subarray(3 * j, 3 * j + 3)), [x * (1 + t), y * (1 + t), 0], `v${j} at ${t}`));
  await growing.prepare(1);
  const last = growing.surface("body-0-surface", 1);
  assert.deepEqual([last.status, last.epoch, Array.from(last.valid)], ["saved", "e1", [1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]]);
  given(last, 1);
  // Half way from 0.75 s, v3 has no place (missing beside this time); the others are at 1.875 times theirs.
  await growing.prepare(0.875);
  const late = growing.surface("body-0-surface", 0.875);
  assert.deepEqual([late.status, Array.from(late.valid)], ["interpolated", [1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]]);
  given(late, 0.875);
});

test("a surface that moves gives its vertices by its track's policy, with what joins them its epoch's", async () => {
  // By hand (make_replay_fixtures.py, surface, the run surface-b): the middle vertex stays at (0, 0, 0) and each ring vertex
  // moves outward from it at a constant rate, from its place p at 0 s, (2, 0), (1, 2), (-1, 2), (-2, 0), (-1, -2), (1, -2),
  // to p (1 + t) at t; samples every 1/4 s, linear between them. The faces are the fan's, as at rest.
  const RING = [[2, 0], [1, 2], [-1, 2], [-2, 0], [-1, -2], [1, -2]];
  const at = (t) => [0, 0, 0, ...RING.flatMap(([x, y]) => [x * (1 + t), y * (1 + t), 0])];
  const run = await open("surface", "surface-b");
  assert.equal(run.blocked, null);
  await run.prepare(0.25);
  const saved = run.surface("body-0-surface", 0.25);
  assert.deepEqual([saved.status, saved.epoch, saved.track, saved.sampleTime, saved.vertexCount, saved.faceCount, Array.from(saved.faceOffsets), Array.from(saved.valid)], ["saved", "e0", "body-0-vertices", 0.25, 7, 6, [0, 3, 6, 9, 12, 15, 18], [1, 1, 1, 1, 1, 1, 1]]);
  assert.deepEqual(Array.from(saved.vertices), at(0.25)); // v1 at (2.5, 0, 0), v2 at (1.25, 2.5, 0), ...
  assert.ok(saved.vertices instanceof Float64Array);
  // Half way from 1/4 s to 1/2 s, 3/8 s: each ring vertex at p (1 + 3/8), by the track's linear policy (exact in 64 bits).
  await run.prepare(0.375);
  const between = run.surface("body-0-surface", 0.375);
  assert.deepEqual([between.status, between.sampleTime, between.nextTime, between.policy], ["interpolated", 0.25, 0.5, "linear"]);
  assert.deepEqual(Array.from(between.vertices), at(0.375));
  // Between two samples the vertices are the track's own buffer, written anew at each call: nothing that grows with the
  // vertices is made for a call.
  assert.equal(run.surface("body-0-surface", 0.375).vertices, between.vertices);
  // The face value lies on the moving faces as on the still ones: f + 4t, f + 1.5 at 3/8 s.
  assert.deepEqual(Array.from(run.onSurface("face-value", 0.375).values), [1.5, 2.5, 3.5, 4.5, 5.5, 6.5]);
  // A track of kind surface is read by surface(), not as a quantity on its vertices.
  assert.equal(run.onSurface("body-0-vertices", 0.375).status, "unavailable");
  assert.equal(run.sample("body-0-vertices", 0.375).status, "unavailable");
  assert.equal(run.surface("body-0-surface", 1.25).status, "unavailable", "nothing past the run's end");
  // At 0.5 s the surface is described anew. On the side `before`, the first epoch's left limit: seven vertices at 1.5 p.
  // At it, e1: the same seven, then the middles of the outer edges, (1.5, 1), (0, 2), (-1.5, 1), (-1.5, -1), (0, -2),
  // (1.5, -1), all at 1.5 times their place; twelve faces, (v0, v1, v7), (v0, v7, v2), ... (v0, v12, v1).
  const MIDDLES = [[1.5, 1], [0, 2], [-1.5, 1], [-1.5, -1], [0, -2], [1.5, -1]];
  const anew = (t) => [...at(t), ...MIDDLES.flatMap(([x, y]) => [x * (1 + t), y * (1 + t), 0])];
  await run.prepare(0.5, { side: "before" });
  const limit = run.surface("body-0-surface", 0.5, "before");
  assert.deepEqual([limit.status, limit.epoch, limit.vertexCount, Array.from(limit.vertices)], ["saved", "e0", 7, at(0.5)]);
  await run.prepare(0.5);
  const described = run.surface("body-0-surface", 0.5);
  assert.deepEqual([described.status, described.epoch, described.vertexCount, described.faceCount, Array.from(described.faceOffsets).at(-1), Array.from(described.faceVertices.subarray(0, 6)), Array.from(described.faceVertices.subarray(33, 36))], ["saved", "e1", 13, 12, 36, [0, 1, 7, 0, 7, 2], [0, 12, 1]]);
  assert.deepEqual(Array.from(described.vertices), anew(0.5));
  // Nothing is blended across the change: half way to 0.75 s, the new mesh by its own samples, 1.625 times each place.
  await run.prepare(0.625);
  const later = run.surface("body-0-surface", 0.625);
  assert.deepEqual([later.status, later.epoch, later.sampleTime], ["interpolated", "e1", 0.5]);
  assert.deepEqual(Array.from(later.vertices), anew(0.625));
  // The value on the faces follows the mesh: six faces at f + 2 just before 0.5 s, twelve at f + 2 from it.
  assert.deepEqual(Array.from(run.onSurface("face-value", 0.5, "before").values), [2, 3, 4, 5, 6, 7]);
  assert.deepEqual(Array.from(run.onSurface("face-value", 0.5).values), [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]);
  assert.deepEqual(run.events.map((event) => [event.event_id, event.time]), [["surface-described-anew", 0.5]]);
});

test("a body in the six forms is read as declared: its shapes in their frames, and the filament turned with its wheel", async () => {
  // By hand (make_replay_fixtures.py, forms): the wheel turns an eighth of a turn each sample, n pi/4 at n/8 s, about the
  // +z of its mount at (0, 0, 4) in the body's frame, which is the world's.
  const pkg = await openPackage(folderResolver(path.join(play, "forms")));
  assert.equal(pkg.blocked, null, "the reader reads shape_forms@1");
  const run = await pkg.openRun("forms-a");
  assert.equal(run.blocked, null);
  assert.deepEqual([...run.shapes.values()].map((shape) => [shape.representation_id, shape.kind, shape.frame_id, shape.see_through ?? null]), [
    ["body-shape", "ellipsoid", "body-frame", true],
    ["core-shape", "box", "body-frame", null],
    ["collar-shape", "cylinder", "body-frame", null],
    ["tip-shape", "cone", "body-frame", null],
    ["wheel-shape", "ring", "wheel-frame", null],
    ["filament-shape", "helix", "wheel-frame", null],
  ]);
  assert.deepEqual([run.shapes.get("body-shape").radii, run.shapes.get("core-shape").size], [[6, 4, 3], [2, 2, 2]]);
  const helix = run.shapes.get("filament-shape");
  assert.deepEqual([helix.radius, helix.pitch, helix.length, helix.tube_radius, helix.hand, helix.start, helix.position], [0.5, 1, 4, 0.125, "right", [1, 0, 0], [2, 0, 2]]);
  // The filament's low end, from its axis towards its start: (2, 0, 2) - (0, 0, 4) / 2 + 0.5 (1, 0, 0) = (2.5, 0, 0) in the
  // wheel's frame. A quarter turn at 0.25 s takes it to (0, 2.5, 4); half a turn at 0.5 s to (-2.5, 0, 4); a whole turn
  // at 1 s back to (2.5, 0, 4).
  for (const [time, wanted] of [[0, [2.5, 0, 4]], [0.25, [0, 2.5, 4]], [0.5, [-2.5, 0, 4]], [1, [2.5, 0, 4]]]) {
    await run.prepare(time);
    near(apply(run.frame("wheel-frame", time), [2.5, 0, 0]), wanted, 1e-12);
  }
  // Between samples the angle follows its policy, a constant rate: at 3/16 s, three sixteenths of a turn.
  await run.prepare(3 / 16);
  near(apply(run.frame("wheel-frame", 3 / 16), [1, 0, 0]), [Math.cos((3 * Math.PI) / 8), Math.sin((3 * Math.PI) / 8), 4]);
  // The body's frame does not move: the core stays where it is drawn, inside the body seen through.
  near(apply(run.frame("body-frame", 0.5), [-2, 0, 0]), [-2, 0, 0]);
  assert.deepEqual(run.view.relationships.find((item) => item.from === "core-0"), { kind: "located_in", from: "core-0", to: "body-0", intervals: [{ start_s: 0, end_s: null }] });
});

test("a flat sheet of cells joined by junctions: each cell's members, each junction's two ends and its sign, and one height", async () => {
  // By hand (make_replay_fixtures.py, junctions), samples every 1/4 s. Member m0 of a cell: 4 - t/4 in cell-0, 2 in cell-1
  // and cell-2, and in cell-3 1, 0.8125, 0.625, 1.4375, 2.25 at the five samples; m1 is k + t in cell-k and m2 is 10 + k;
  // linear between samples. The junctions run from their first end to their second; the flow of m0 is held from each
  // sample to the next, through j-node 2 until 0.5 s and -2 from it.
  const run = await open("junctions", "junctions-a");
  assert.equal(run.blocked, null);
  const ids = (found) => found.members.map((member) => member.member_id);
  // A member of a cell on a sample, 1/4 s: cell-3's three, and one of them by its id or its place; one it does not list
  // is none.
  await run.prepare(0.25);
  const saved = run.sample("cell-amount", 0.25, "at", { entity: "cell-3" });
  assert.deepEqual([saved.status, saved.values, ids(saved), saved.members[1].label], ["saved", [0.8125, 3.25, 13], ["m0", "m1", "m2"], "Second"]);
  assert.deepEqual(["m1", 2].map((member) => { const one = run.sample("cell-amount", 0.25, "at", { entity: "cell-3", member }); return [one.member, one.value]; }), [["m1", 3.25], ["m2", 13]]);
  assert.equal(run.sample("cell-amount", 0.25, "at", { entity: "cell-3", member: "m9" }).status, "unavailable");
  // Between two samples, 3/8 s, each member by the track's linear policy: cell-3's m0 half way from 0.8125 to 0.625.
  await run.prepare(0.375);
  const between = run.sample("cell-amount", 0.375, "at", { entity: "cell-3", member: "m0" });
  assert.deepEqual([between.status, between.value, between.values, between.sampleTime, between.nextTime], ["interpolated", 0.71875, [0.71875, 3.375, 13], 0.25, 0.5]);
  // Every cell's members at once, typed: three numbers for each cell, its members in the list's order.
  const all = run.entitiesAt("cell-amount", 0.375);
  assert.deepEqual([all.status, all.count, all.width, all.ids, ids(all), Array.from(all.valid)], ["interpolated", 4, 3, ["cell-0", "cell-1", "cell-2", "cell-3"], ["m0", "m1", "m2"], [1, 1, 1, 1]]);
  assert.ok(all.values instanceof Float64Array);
  assert.deepEqual(Array.from(all.values), [3.90625, 0.375, 10, 2, 1.375, 11, 2, 2.375, 12, 0.71875, 3.375, 13]);
  // A quantity of members is read by sample() and entitiesAt(), never as a vector; one of one number has no member.
  assert.equal(run.vector("cell-amount", 0.375).status, "unavailable");
  assert.equal(run.sample("node-content", 0.375, "at", { member: "m0" }).status, "unavailable");
  // The junctions: seven, each its two ends and when it holds. j-0-3 joins cell-0 and cell-3, which share no edge: its
  // seam is the segment from the middle of the one to the middle of the other. A cell is no junction.
  assert.deepEqual([...run.junctions.keys()], ["j-0-1", "j-0-2", "j-1-3", "j-2-3", "j-0-3", "j-bath", "j-node"]);
  assert.deepEqual(run.junction("j-0-3"), { id: "j-0-3", from: "cell-0", to: "cell-3", intervals: [{ start_s: 0, end_s: null }] });
  assert.deepEqual(["j-bath", "j-node"].map((id) => [run.junction(id).from, run.junction(id).to]), [["bath-0", "cell-0"], ["cell-3", "node-0"]]);
  assert.equal(run.junction("cell-0"), null);
  assert.deepEqual(run.shapes.get("j-0-3-seam").ends, [[1, 1, 0.5], [3, 3, 0.5]]);
  // The flow is signed from each junction's first end to its second; how open a junction is has no direction.
  assert.deepEqual([run.tracks.get("junction-flow").directed, run.tracks.get("junction-open").directed], ["from_to", null]);
  const flow = (id, time) => run.sample("junction-flow", time, "at", { entity: id }).value;
  assert.deepEqual([flow("j-0-1", 0.375), flow("j-0-3", 0.375), flow("j-bath", 0.375), flow("j-node", 0.375), run.sample("junction-open", 0.375, "at", { entity: "j-0-3" }).value], [0.5, 0.25, 1, 2, 0.625]);
  await run.prepare(0.5);
  assert.equal(flow("j-node", 0.5), -2);
  // The bath is held at 4 (prescribed); the node fills to 2 at 1/2 s and empties (simulated). The cells' and the node's
  // m0 add up to 10 + t and the bath has given t: the total on the sheet stays 10, and the residual is 0.
  const origins = ["bath-level", "node-content"].map((id) => run.tracks.get(id).declared.origin.kind);
  assert.deepEqual([origins, run.sample("bath-level", 0.5).value, run.sample("node-content", 0.5).value], [["prescribed", "simulated"], 4, 2]);
  await run.prepare(0.375);
  assert.deepEqual([run.sample("node-content", 0.375).value, run.sample("sheet-total", 0.375).value, run.sample("sheet-residual", 0.375).value, run.entities.get("sheet-0").instance_kind], [1.75, 10, 0, "context"]);
  // The sheet says it is flat, and every vertex lies at z = 0.5.
  const sheet = run.surface("sheet-0-surface", 0.375);
  assert.deepEqual([sheet.status, sheet.flat, sheet.vertexCount, Array.from(sheet.vertices).filter((_, k) => k % 3 === 2)], ["static", true, 9, Array(9).fill(0.5)]);
  // The same sheet stated as tables (make_replay_fixtures.py, junctions-compact; revision 2.0, step 5): its cells the
  // population `cells`, cell-k its member cells:k, its faces named by the population; its seven junctions three populations
  // that join it, the bath's and the node's ends their constants. The reader gives the same geometry, the same two ends and
  // seam of each junction, and the same values, at each saved sample and between two, the two forms read side by side.
  const compact = await open("junctions-compact", "junctions-a");
  assert.equal(compact.blocked, null);
  const cellOf = (id) => (id.startsWith("cell-") ? `cells:${id.slice(5)}` : id);
  const JOINS = [["j-0-1", "joins:0"], ["j-0-2", "joins:1"], ["j-1-3", "joins:2"], ["j-2-3", "joins:3"], ["j-0-3", "joins:4"], ["j-bath", "bath-joins:0"], ["j-node", "node-joins:0"]];
  const read = (found) => [found.status, found.value ?? null, found.values ? Array.from(found.values) : null];
  for (const time of [0, 0.25, 0.375, 0.5, 0.875, 1]) {
    await run.prepare(time);
    await compact.prepare(time);
    const [stated, tabled] = [run.surface("sheet-0-surface", time), compact.surface("sheet-0-surface", time)];
    assert.deepEqual(["vertices", "faceOffsets", "faceVertices"].map((key) => Array.from(tabled[key])), ["vertices", "faceOffsets", "faceVertices"].map((key) => Array.from(stated[key])));
    assert.deepEqual([tabled.facePopulation, Array.from(tabled.faceNumbers, (n) => `cells:${n}`), tabled.faceEntityIds, tabled.flat], [{ population: "cells", epoch: "c0" }, stated.faceEntityIds.map(cellOf), null, stated.flat]);
    for (const [id, member] of JOINS) {
      const [one, other] = [run.junction(id), compact.member(member, time)];
      const seam = run.shapes.get(`${id}-seam`)?.ends ?? null;
      assert.deepEqual([other.status, other.from, other.to, other.seam], ["read", cellOf(one.from), cellOf(one.to), seam], `${id} and ${member} at ${time}`);
      assert.deepEqual(read(compact.sample(`${member.split(":")[0]}-flow`, time, "at", { entity: member })), read(run.sample("junction-flow", time, "at", { entity: id })), `the flow of ${id} at ${time}`);
    }
    for (const [id, member] of JOINS.slice(0, 5)) {
      for (const [ours, theirs] of [["joins-difference", "junction-difference"], ["joins-member-flow", "junction-member-flow"], ["joins-heading", "junction-heading"], ["joins-state", "junction-state"]]) assert.deepEqual(read(compact.sample(ours, time, "at", { entity: member })), read(run.sample(theirs, time, "at", { entity: id })), `${theirs} of ${id} at ${time}`);
    }
    for (let k = 0; k < 4; k += 1) assert.deepEqual(read(compact.sample("cell-amount", time, "at", { entity: `cells:${k}` })), read(run.sample("cell-amount", time, "at", { entity: `cell-${k}` })), `cell ${k} at ${time}`);
    for (const id of ["bath-level", "node-content", "sheet-total"]) assert.deepEqual(read(compact.sample(id, time)), read(run.sample(id, time)), `${id} at ${time}`);
  }
  assert.deepEqual(["joins-flow", "bath-joins-flow", "joins-difference", "joins-heading"].map((id) => compact.tracks.get(id).directed), ["from_to", "from_to", "to_minus_from", null]);
  const ends = compact.population("bath-joins", 0.5);
  assert.deepEqual([ends.joins, ends.fromEntity, ends.toEntity, ends.from, Array.from(ends.to)], ["cells", "bath-0", null, null, [0]]);
  // The flat body: on face f, m0 is f + 4t and m1 10 + f - 4t, linear; face 2 is masked at 1/2 s, both members at once.
  const body = await open("junctions", "members-b");
  assert.equal(body.blocked, null);
  await body.prepare(0.5);
  const faces = body.onSurface("face-amount", 0.5);
  assert.deepEqual([faces.status, faces.association, faces.count, faces.width, ids(faces), Array.from(faces.valid)], ["saved", "face", 6, 2, ["m0", "m1"], [1, 1, 0, 1, 1, 1]]);
  assert.deepEqual([0, 1, 3, 4, 5].map((f) => [faces.values[2 * f], faces.values[2 * f + 1]]), [[2, 8], [3, 9], [5, 11], [6, 12], [7, 13]]);
  await body.prepare(0.375);
  const late = body.onSurface("face-amount", 0.375);
  assert.deepEqual([late.status, Array.from(late.valid), late.values[0], late.values[1], late.values[2], late.values[3]], ["interpolated", [1, 1, 0, 1, 1, 1], 1.5, 8.5, 2.5, 9.5]);
  // It moves in its own plane, z = -1, and says it is flat: at 1 s each ring vertex at twice its place, v3 masked.
  await body.prepare(1);
  const grown = body.surface("body-0-surface", 1);
  assert.deepEqual([grown.status, grown.flat, Array.from(grown.valid), Array.from(grown.vertices.subarray(3, 9))], ["saved", true, [1, 1, 1, 0, 1, 1, 1], [4, 0, -1, 2, 4, -1]]);
});

test("a sign is what its word says against the two ends' own values; members on a curve's points and a surface's vertices; flat over three epochs, and a plate that is not", async () => {
  // By hand (make_replay_fixtures.py, junctions, its paragraph of what lies across each junction): m0 at the ends at 1/4
  // s is 3.9375 in cell-0, 2 in cell-1 and cell-2, 0.8125 in cell-3, 4 in the bath and 1.5 in the node.
  const run = await open("junctions", "junctions-a");
  await run.prepare(0.25);
  const atEnd = (end, time) => (end.startsWith("cell-") ? run.sample("cell-amount", time, "at", { entity: end, member: "m0" }).value : run.sample(end === "bath-0" ? "bath-level" : "node-content", time).value);
  const across = (id, time) => Array.from(run.entitiesAt(id, time).values);
  assert.deepEqual([run.tracks.get("junction-difference").directed, run.tracks.get("junction-drop").directed], ["to_minus_from", "from_minus_to"]);
  assert.deepEqual(across("junction-difference", 0.25), [-1.9375, -1.9375, -1.1875, -1.1875, -3.125, -0.0625, 0.6875]);
  // The word against the ends' own values: to_minus_from is the second end's less the first's, from_minus_to the first's
  // less the second's, for each junction by its own two ends, on a sample and half way to the next.
  for (const time of [0.25, 0.375]) {
    await run.prepare(time);
    const ends = [...run.junctions.values()].map(({ from, to }) => [atEnd(from, time), atEnd(to, time)]);
    assert.deepEqual(across("junction-difference", time), ends.map(([first, second]) => second - first), `at ${time}`);
    assert.deepEqual(across("junction-drop", time), ends.map(([first, second]) => first - second), `at ${time}`);
  }
  // Across j-node half way to 1/2 s: the node's 1.75 less cell-3's 0.71875.
  assert.equal(run.sample("junction-difference", 0.375, "at", { entity: "j-node" }).value, 1.03125);
  // A sign on a quantity of members: each member's flow from the first end to the second, only m0 moving; a vector and a
  // category of the junctions say none.
  await run.prepare(0.5);
  const flows = run.sample("junction-member-flow", 0.5, "at", { entity: "j-node" });
  assert.deepEqual([run.tracks.get("junction-member-flow").directed, flows.values, flows.members.length], ["from_to", [-2, 0, 0], 3]);
  assert.deepEqual([run.tracks.get("junction-heading").directed, run.vector("junction-heading", 0.5, "at", { entity: "j-0-3" }).value, run.tracks.get("junction-state").directed, run.sample("junction-state", 0.5).label], [null, [4, 0, 1], null, "open"]);

  // By hand (make_replay_fixtures.py, flat-epochs): samples every 1/4 s from 0 to 1.5 s. On filament-0's point i, m0 is
  // i + t and m1 10 + i - t; on body-0's vertex j, m0 is j + t and m1 2j - t, in each of its three epochs; linear.
  const flat = await open("flat-epochs", "flat-a");
  assert.equal(flat.blocked, null);
  const read = async (time, side = "at") => {
    await flat.prepare(time, { side });
    return { along: flat.along("filament-amount", time, side), on: flat.onSurface("vertex-amount", time, side), surface: flat.surface("body-0-surface", time, side) };
  };
  // Members on a curve's points: each point's members as a list, on a sample and between two.
  const early = await read(0.25);
  assert.deepEqual([early.along.status, early.along.ids, early.along.members.map((member) => member.member_id), early.along.values], ["saved", ["p0", "p1", "p2"], ["m0", "m1"], [[0.25, 9.75], [1.25, 10.75], [2.25, 11.75]]]);
  // Members on a surface's vertices, typed: two numbers for each vertex.
  assert.deepEqual([early.on.status, early.on.association, early.on.epoch, early.on.width, Array.from(early.on.values)], ["saved", "vertex", "e0", 2, [0.25, -0.25, 1.25, 1.75, 2.25, 3.75, 3.25, 5.75]]);
  const between = await read(0.375);
  assert.deepEqual([between.along.status, between.along.values, between.on.status, Array.from(between.on.values)], ["interpolated", [[0.375, 9.625], [1.375, 10.625], [2.375, 11.625]], "interpolated", [0.375, -0.375, 1.375, 1.625, 2.375, 3.625, 3.375, 5.625]]);
  // Flat over three epochs: at rest in e0 and e1 (the square described across its other diagonal), then moving in its own
  // plane in e2 (each vertex at p t), at z = 0.25 throughout. At 1/2 s, e0's row on the side before and e1's at it.
  const heights = (surface) => Array.from(surface.vertices).filter((_, k) => k % 3 === 2);
  assert.deepEqual([early.surface.status, early.surface.epoch, early.surface.flat, Array.from(early.surface.faceVertices), heights(early.surface)], ["static", "e0", true, [0, 1, 2, 0, 2, 3], [0.25, 0.25, 0.25, 0.25]]);
  const before = await read(0.5, "before"), at = await read(0.5);
  assert.deepEqual([before.on.epoch, at.on.epoch, Array.from(at.on.values), at.surface.epoch, Array.from(at.surface.faceVertices)], ["e0", "e1", [0.5, -0.5, 1.5, 1.5, 2.5, 3.5, 3.5, 5.5], "e1", [0, 1, 3, 1, 2, 3]]);
  const moving = await read(1.125);
  assert.deepEqual([moving.surface.status, moving.surface.epoch, moving.surface.flat, Array.from(moving.surface.vertices)], ["interpolated", "e2", true, [0, 0, 0.25, 2.25, 0, 0.25, 2.25, 2.25, 0.25, 0, 2.25, 0.25]]);
  assert.deepEqual([moving.on.epoch, Array.from(moving.on.values)], ["e2", [1.125, -1.125, 2.125, 0.875, 3.125, 2.875, 4.125, 4.875]]);
  // A plate that says it is not flat, at two heights: sound, and said so.
  const plate = flat.surface("plate-0-surface", 1.125);
  assert.deepEqual([plate.status, plate.flat, heights(plate)], ["static", false, [0, 0, 1, 1]]);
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

// A field given by a rule (revision 2.0, step 3), on the fixture field-rule, by hand (its maker's docstring): the bodies
// at (-32 + 64 t, 8, 0), (16, -40 + 80 t, 4) and (48 + 64 t, 0, -8) nm; in `rising` a gradient 2 + x/32 in the box
// (-64, -64, -16) to (64, 64, 16) until 0.5 s, then a step through the origin with the normal (0.6, -0.8, 0), 3 on its
// side and 1 on the other; in `level`, 2 everywhere. Each body's level met, sample by sample from 0 to 1 s every 1/8 s,
// with the side `before` at 0.5 s (null: masked, where the rule gave the body's place no value).
// Its seconds: under 0.1 (two runs of a package of 2 kB opened, no world, no browser). Its reason: the reader's one call
// on a field, and a fixture's recorded values, held to numbers written down by hand and not to the maker's own evaluation.
const MET_BY_HAND = {
  rising: {
    "body-0": [1, 1.25, 1.5, 1.75, 2, 1, 1, 3, 3, 3],
    "body-1": [2.5, 2.5, 2.5, 2.5, 2.5, 3, 3, 1, 1, 1],
    "body-2": [3.5, 3.75, 4, null, null, 3, 3, 3, 3, 3],
  },
  level: { "body-0": Array(10).fill(2), "body-1": Array(10).fill(2), "body-2": Array(10).fill(2) },
};
const BODY_AT = { "body-0": (t) => [-32 + 64 * t, 8, 0], "body-1": (t) => [16, -40 + 80 * t, 4], "body-2": (t) => [48 + 64 * t, 0, -8] };
const MET_TIMES = [[0, "at"], [0.125, "at"], [0.25, "at"], [0.375, "at"], [0.5, "before"], [0.5, "at"], [0.625, "at"], [0.75, "at"], [0.875, "at"], [1, "at"]];

test("a field given by a rule: the reader's call gives the rule's own value at a place, and each body's level met is that value, by hand", async () => {
  const pkg = await openPackage(folderResolver(path.join(play, "field-rule")));
  // The package opens on its control: the level medium, then the rising one.
  assert.deepEqual([pkg.blocked, pkg.opening.comparison.comparison_id, pkg.opening.arms.map((arm) => arm.run_id), pkg.opening.run_id], [null, "rising-against-level", ["level", "rising"], "level"]);
  for (const [runId, bodies] of Object.entries(MET_BY_HAND)) {
    const run = await pkg.openRun(runId);
    assert.deepEqual([run.blocked, [...run.fields.keys()], run.view.required_capabilities.includes("field_rule@1")], [null, ["level"], true], runId);
    for (const [body, wanted] of Object.entries(bodies)) {
      for (const [k, [time, side]] of MET_TIMES.entries()) {
        await run.prepare(time, { side });
        const met = run.sample("level-met", time, side, { entity: body }), field = run.field("level", BODY_AT[body](time), time, side);
        const at = `${runId}: ${body} at ${time} (${side})`;
        if (wanted[k] === null) {
          // No value: the sample is masked, and the rule gives none at the body's place, outside its box.
          assert.deepEqual([met.status, field.status, field.why, field.epoch_id], ["unavailable", "unavailable", "outside_region", "gradient"], at);
          continue;
        }
        // The value recorded is the number written down by hand, and the rule's own at the body's place, as bits.
        assert.deepEqual([met.status, met.value, field.status, field.unit], ["saved", wanted[k], "stated", "1"], at);
        assert.equal(bitsOf(field.value), bitsOf(met.value), at);
      }
    }
  }
  // The epoch and the form, on both sides of the change, and what the call says where there is no value.
  const rising = await pkg.openRun("rising"), origin = [0, 0, 0];
  assert.deepEqual([rising.field("level", origin, 0.5, "before"), rising.field("level", origin, 0.5)].map((got) => [got.epoch_id, got.form, got.value, got.origin.kind]), [["gradient", "gradient", 2, "prescribed"], ["step", "step", 3, "prescribed"]]);
  assert.deepEqual([rising.field("nowhere", origin, 0.5).why, rising.field("level", origin, 1.5).why, rising.field("level", origin, 0, "before").why, rising.field("level", [0, 0], 0.5).why, rising.field("level", origin, 0.5, "after").why], ["no_field", "outside_run", "outside_run", "malformed", "malformed"]);
});

// The fixture `populations` (revision 2.0, step 5), by hand from its rule: member n at (2n - 16 + 16t, 2 (n mod 5), 0), each
// daughter of member 6 from (4, 2, 0) at 0.5 s, the first moving +8 along y a second and the second -8; a size of 1 + (n
// mod 4) + t.
const placeOf = (n, t) => (n === 13 || n === 15 ? [4, 2 + (n === 13 ? 8 : -8) * (t - 0.5), 0] : [2 * n - 16 + 16 * t, 2 * (n % 5), 0]);
test("a population: its table at a time, every member's state as one typed array, and one member's by its id, by hand", async () => {
  const run = await open("populations", "bodies-a");
  assert.equal(run.blocked, null);
  // Its values and its mask are the store's views or the entry's own buffers, written anew at each call: kept, they are copied.
  const at = async (track, time, side = "at") => {
    await run.prepare(time, { side });
    const found = run.entitiesAt(track, time, side);
    return { ...found, values: found.values && Float64Array.from(found.values), valid: found.valid && Uint8Array.from(found.valid), shared: found.values };
  };
  // The table of the epoch in force, as typed arrays over the store's bytes: p0 until 0.5 s, p1 from it.
  await run.prepare(0.25);
  const p0 = run.population("bodies", 0.25);
  assert.deepEqual([p0.status, p0.epoch, p0.count, [...p0.numbers], [...p0.born], p0.birth_s[5], [...p0.retired], p0.death_s[1], p0.death_s[3], p0.of], ["read", "p0", 6, [0, 2, 4, 6, 8, 10], [0, 0, 0, 0, 0, 1], 0.25, [0, 1, 0, 1, 0, 0], 0.75, 0.5, { type: "example.body", label: "Body" }]);
  assert.ok(p0.numbers instanceof Uint32Array && p0.birth_s instanceof Float64Array);
  // Every member's place at a time as one typed array, its number the table's own column: no object made for a member.
  const first = await at("places", 0.125);
  assert.ok(first.shared instanceof Float64Array && first.ids === null);
  assert.equal(first.numbers, run.population("bodies", 0.125).numbers);
  assert.deepEqual([first.status, first.population, first.epoch, first.count, first.width, [...first.valid]], ["saved", "bodies", "p0", 6, 3, [1, 1, 1, 1, 1, 0]]);
  near([...first.values].slice(0, 15), [0, 2, 4, 6, 8].flatMap((n) => placeOf(n, 0.125)));
  // Between two samples, every member at once by the track's policy; member 10, born at 0.25 s, from its first sample.
  const between = await at("places", 0.3125);
  assert.deepEqual([between.status, [...between.valid]], ["interpolated", [1, 1, 1, 1, 1, 1]]);
  near([...between.values], [0, 2, 4, 6, 8, 10].flatMap((n) => placeOf(n, 0.3125)));
  // Just before the division the six of p0, member 6 among them; at it the eight of p1, its daughters where it was, 17 not
  // born yet; at 0.75 s member 2 retired and 17 born.
  const before = await at("places", 0.5, "before"), after = await at("places", 0.5), late = await at("places", 0.75);
  assert.deepEqual([before.epoch, [...before.valid], after.epoch, [...after.numbers], [...after.valid], [...late.valid]], ["p0", [1, 1, 1, 1, 1, 1], "p1", [0, 2, 4, 8, 10, 13, 15, 17], [1, 1, 1, 1, 1, 1, 1, 0], [1, 0, 1, 1, 1, 1, 1, 1]]);
  near([...after.values].slice(15, 21), [...placeOf(13, 0.5), ...placeOf(15, 0.5)]);
  // A quantity and a heading of every member, the same way.
  const sizes = await at("sizes", 0.75), headings = await at("headings", 0.75);
  near([...sizes.values].filter((_, k) => sizes.valid[k]), [0, 4, 8, 10, 13, 15, 17].map((n) => 1 + (n % 4) + 0.75));
  near([...headings.values].slice(15, 21), [0, 1, 0, 0, -1, 0]);
  // One member by its id, as an entity is answered: its value, its place, and its life and parent from the table.
  await run.prepare(0.75);
  assert.deepEqual([run.sample("sizes", 0.75, "at", { entity: "bodies:17" }).value, run.sample("sizes", 0.625, "at", { entity: "bodies:17" }).status, run.sample("sizes", 0.75, "at", { entity: "bodies:017" }).status], [2.75, "unavailable", "unavailable"]);
  await run.prepare(0.875);
  near(Array.from(run.vector("places", 0.875, "at", { entity: "bodies:13" }).value), placeOf(13, 0.875));
  const thirteen = run.member("bodies:13", 0.875);
  assert.deepEqual([thirteen.label, thirteen.epoch, thirteen.alive, thirteen.birth_s, thirteen.death_s, thirteen.parent], ["Body 13", "p1", true, 0.5, null, "bodies:6"]);
  assert.deepEqual([run.member("bodies:6", 0.875).status, run.alive("bodies:2", 0.75), run.alive("bodies:2", 0.74)], ["unavailable", false, true]);
  // A member followed at a finer step: its own pose, masked until its birth, drives its own frame.
  await run.prepare(0.25);
  assert.equal(run.pose("followed-poses", 0.25, "at", { entity: 1 }).status, "unavailable");
  await run.prepare(0.75);
  const S = Math.SQRT1_2, pose = run.pose("followed-poses", 0.75, "at", { entity: 1 }), frame = run.frame("body-13-frame", 0.75);
  near([...pose.position, ...pose.orientation, ...frame.position], [4, 4, 0, 0, 0, S, S, 4, 4, 0]);
  // Three summaries recorded over the population (revision 2.0, step 5), read as the quantities they are, each with what it
  // summarises beside it, by hand. At 0 s bodies 0, 2, 4, 6 and 8 are given: their sizes 1, 3, 1, 3, 1 (mean 1.8; three in
  // [1, 2), two in [3, 4)), all five in the box (x from -16 to 0). At 0.25 s body 10 is born: sizes 1.25, 3.25, 1.25, 3.25,
  // 1.25, 3.25 (mean 2.25), and four in the box (bodies 8 and 10 have left it, at x = 4 and 8). Between two samples none is
  // given: a summary is read at its samples only.
  const told = async (time) => {
    await run.prepare(time);
    const [count, mean, bins] = ["count-in-box", "mean-size", "size-bins"].map((id) => run.sample(id, time));
    return [count.value ?? count.status, mean.value ?? mean.status, bins.values ? Array.from(bins.values) : bins.status];
  };
  assert.deepEqual(await told(0), [5, 1.8, [3, 0, 2, 0, 0]]);
  assert.deepEqual(await told(0.25), [4, 2.25, [3, 0, 3, 0, 0]]);
  assert.deepEqual(await told(0.3125), ["unavailable", "unavailable", "unavailable"]);
  const [count, mean, bins] = ["count-in-box", "mean-size", "size-bins"].map((id) => run.tracks.get(id));
  assert.deepEqual([count.summary.statistic, count.summary.where.kind, mean.summary.of_track_id, bins.summary.statistic, bins.members.map((bin) => [bin.low, bin.high])], ["count", "box", "sizes", "distribution", [[1, 2], [2, 3], [3, 4], [4, 5], [5, 6]]]);
  assert.deepEqual([run.tracks.get("sizes").summary, Object.isFrozen(mean.summary)], [null, true]);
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

// ---------------------------------------------------------------- storage (revision 2.0, step 4)
//
// Each chunk of a quantity's values that are numbers gives the least and the most of its values read
// (docs/spatial_replay_v2/FIELDS.md, "Storage"; the lead's answer 4), which the fixtures' tool, the recorder and the
// packager write and both validators hold. The reader's colour scale (src/spatial/range.js) reads a quantity of one
// number's from them, and from no resource; one member's own range it reads from the arrays, since the pair is
// chunk-wide. Held here against the values themselves, read whole through the reader's store and worked out here, apart
// from every writer and validator: on every fixture's play package, and on the moving rod packed again into resources of
// 2,048 bytes, so that each of its segments is cut into several chunks with a pair each. A masked value is no value read;
// with members, the pair is over the whole chunk, and each member's scale is its own. Its seconds: about one (one pack
// and three openings of every run of nineteen packages). Its reason: the one claim of point 2 of the step, that the
// scale's ends are the values' own and that nothing is fetched to find those of a quantity of one number.
test("each chunk's least and most are those of its values read, and a scale of one number is read from them alone; a member's is its own", async () => {
  const cut = tool("pack_replay.py", path.join(fixtures, "moving-rod"), path.join(play, "moving-rod-cut"), "--target", "2048");
  assert.equal(cut.status, 0, cut.stdout + cut.stderr);
  assert.deepEqual(await checkPackage(folderResolver(path.join(play, "moving-rod-cut"))), { readable: true, problems: [], notes: [] });
  let chunks = 0, cutUp = 0, scales = 0, members = 0;
  const wrong = [];
  for (const name of [...FIXTURES, "moving-rod-cut"]) {
    const pkg = await openPackage(folderResolver(path.join(play, name)));
    for (const entry of pkg.runs) {
      // The scales of quantities of one number first, of a run that has read nothing: they fetch nothing.
      const fresh = await pkg.openRun(entry.run_id), numbers = (run) => [...run.tracks.values()].filter((track) => track.kind === "quantity" && !track.categories && !track.declared.quantity.components);
      const ranges = new Map();
      for (const track of numbers(fresh).filter((one) => !one.members)) ranges.set(track.id, await rangeOf(fresh, track.id));
      assert.equal(fresh.store.held().fetched, 0, `${name}, ${entry.run_id}: a scale of one number fetched a resource`);
      // Each member's own, read from the arrays of another opening.
      const reading = await pkg.openRun(entry.run_id);
      for (const track of numbers(reading).filter((one) => one.members)) for (const [k] of track.members.entries()) ranges.set(`${track.id}, member ${k}`, await rangeOf(reading, track.id, { member: k }));
      // Then the values whole, through the store of a third opening, and their least and most worked out here.
      const run = await pkg.openRun(entry.run_id);
      for (const resource of Object.keys(run.store.index.resources)) await run.store.read(resource);
      for (const track of numbers(run)) {
        const per = track.members?.length ?? 1, own = Array.from({ length: per }, () => ({ low: Infinity, high: -Infinity, count: 0 }));
        let low = Infinity, high = -Infinity;
        for (const segment of run.streams.get(track.stream).segments) {
          const found = track.entries.get(segment.id);
          if (!found) continue;
          const id = found.arrays.value, mask = found.arrays.validity, d = run.store.descriptor(id), places = d.shape[1];
          if (d.chunks.length > 1) cutUp += 1;
          for (const [k, chunk] of d.chunks.entries()) {
            let least = Infinity, most = -Infinity;
            for (let row = chunk.row_start; row < chunk.row_start + chunk.row_count; row += 1) {
              const at = run.store.row(id, row), flags = mask ? run.store.row(mask, row) : null;
              for (let place = 0; place < places; place += 1) {
                if (flags && flags.values[flags.offset + place] === 0) continue;
                for (let m = 0; m < per; m += 1) {
                  const value = at.values[at.offset + place * per + m];
                  least = Math.min(least, value);
                  most = Math.max(most, value);
                  own[m].low = Math.min(own[m].low, value);
                  own[m].high = Math.max(own[m].high, value);
                  own[m].count += 1;
                }
              }
            }
            const read = least !== Infinity, said = NAMES.range_keys.map((key) => chunk[key]);
            // Compared as numbers: -0 and 0 are one.
            if (read ? !(said[0] === least && said[1] === most) : said.some((value) => value !== undefined)) wrong.push(`${name}, ${entry.run_id}: ${id}, chunk ${k} gives ${JSON.stringify(said)}, and its values read run from ${least} to ${most}`);
            chunks += 1;
            low = Math.min(low, least);
            high = Math.max(high, most);
          }
        }
        // One number: the chunks' ends, and no value read. A member: its own ends, and its values read.
        const wanted = track.members ? own.map((item, k) => [`${track.id}, member ${k}`, item]) : [[track.id, { low, high, count: 0 }]];
        for (const [key, item] of wanted) {
          const range = ranges.get(key);
          if (!(range.low === item.low && range.high === item.high && range.count === item.count && range.note === null)) wrong.push(`${name}, ${entry.run_id}: the scale of ${key} is ${range.low} to ${range.high} (${range.count} read), and its values run from ${item.low} to ${item.high} (${item.count})`);
          scales += 1;
        }
        members += track.members ? 1 : 0;
      }
    }
  }
  assert.deepEqual(wrong, []);
  assert.ok(chunks > 150 && cutUp >= 3 && scales > 60 && members >= 4, `${chunks} chunks, ${cutUp} arrays of several chunks, ${scales} scales, ${members} quantities of members`);
  // A category's scale is its named numbers, and a vector has none; neither is fetched for either.
  const clocks = await open("two-clocks", "clocks-a"), state = await rangeOf(clocks, "slow-state"), vector = await rangeOf(clocks, "slow-vector");
  assert.deepEqual([[...state.codes].sort(), hasEnds(state), vector.count, vector.note, clocks.store.held().fetched], [[0, 1], true, 0, "Its values are not one number, and no scale is read of them.", 0]);
});

// One member's scale is its own, as at revision 1.7: a visitor who colours by one member sees that member's own range,
// which the chunk-wide pair cannot give (answer 4). The junctions' amounts once more, made here: the third member,
// 10 + k in cell-k, made a thousandfold, 1000 (10 + k), so that the members differ a thousandfold; the chunk's pair is
// then 0 to 13,000, and both validators pass it. By hand: the second member, k + t over four cells and five samples,
// runs from 0 to 4, twenty values read; the third from 10,000 to 13,000; the flow through the junctions, a quantity of
// one number, from -2 to 2, read from the index with nothing fetched. Past the limit of bytes (0 here) a member's range
// is its quantity's, 0 to 13,000, from the index, and its note says so (that the view's scale legend gives the note is
// held in tests/spatial_replay_view_parity.test.mjs, on the same package). Its seconds: under one. Its reason: the
// member's own path, which the sweep of the fixtures above reaches only on members of one size.
test("a member's scale is its own, read from the arrays; past the limit its quantity's from the index, with a note", async () => {
  const folder = path.join(play, "junctions-thousandfold");
  cpSync(path.join(play, "junctions"), folder, { recursive: true });
  const b = breaker(folder, "junctions-a");
  b.array("cell-amount-values", (v) => {
    for (let n = 2; n < v.length; n += 3) v[n] *= 1000;
  });
  b.index((i) => (i.arrays["cell-amount-values"].chunks[0].value_max = 13000));
  restamp(folder);
  const checked = await checkPackage(folderResolver(folder));
  assert.deepEqual([checked.readable, checked.problems], [true, []]);
  const python = tool("check_replay_package.py", folder);
  assert.equal(python.status, 0, python.stdout + python.stderr);
  const run = await (await openPackage(folderResolver(folder))).openRun("junctions-a");
  const flow = await rangeOf(run, "junction-flow");
  assert.deepEqual([flow.low, flow.high, flow.count, flow.note, run.store.held().fetched], [-2, 2, 0, null, 0]);
  const second = await rangeOf(run, "cell-amount", { member: 1 }), third = await rangeOf(run, "cell-amount", { member: 2 });
  assert.deepEqual([second, third].map((range) => [range.low, range.high, range.count, range.note]), [[0, 4, 20, null], [10000, 13000, 20, null]]);
  assert.ok(run.store.held().fetched > 0);
  const bounded = await rangeOf(run, "cell-amount", { member: 1, limit: 0 });
  assert.deepEqual([bounded.low, bounded.high, bounded.count, bounded.note, hasEnds(bounded)], [0, 13000, 0, BOUNDED, true]);
});

// Bricks are a field's on a grid (step 6): no array of step 4 may give them, so their layout is built as functions step 6
// calls, and held here by calling them directly (FIELDS.md, "Storage", with answers 1, 4 and 6). The packager's cut
// (tools/pack_replay.py, cut_bricks) of an invented array, seven rows over a grid of 5 by 3 by 4 cells with two members to
// a cell, in bricks of 2 by 2 by 3, so that every axis ends in a part of a brick, the rows in runs of three: both
// validators' checks of the layout (bricks_wrong and bricksWrong) pass it, the reader's addressing (brickPlace) finds
// every value where the cut put it, and the tools' validator's unbricked gives the array back whole. Then each planted
// fault, a brick twice, a brick missing, a padded edge, a brick outside the grid, a brick of no cells and a run whose
// chunks give other rows, is named alike by both validators. Its seconds: under one (two Python processes). Its reason:
// the layout step 6 will call, held before a grid exists, as the brief of the step asks.
test("bricks, built for step 6: the packager's cut read back through the reader's addressing, and each planted fault named alike by both validators", () => {
  const rows = 7, grid = [5, 3, 4], bricks = [2, 2, 3], per = 2, step = 3, cellBytes = 8 * per;
  const values = [];
  for (let r = 0; r < rows; r += 1) for (let z = 0; z < grid[0]; z += 1) for (let y = 0; y < grid[1]; y += 1) for (let x = 0; x < grid[2]; x += 1) for (let m = 0; m < per; m += 1) values.push(r * 1000 + z * 100 + y * 10 + x + m / 2);
  const head = `import json, sys\nsys.path.insert(0, ${JSON.stringify(TOOLS)})\nimport pack_replay as P\nimport check_replay_package as V\na = json.load(sys.stdin)\n`;
  const cutting = python(["-c", `${head}cut = P.cut_bricks(a["values"], a["rows"], a["grid"], a["bricks"], a["per"], a["step"])\nchunks = [{"row_start": s, "row_count": n, "brick": b, "byte_length": len(part) * 8} for s, n, b, part in cut]\nparts = [part for *_, part in cut]\nprint(json.dumps({"chunks": chunks, "parts": parts, "whole": V.unbricked(a["rows"], a["grid"], a["bricks"], a["per"], chunks, parts) == a["values"]}))`], { input: JSON.stringify({ rows, grid, bricks, per, step, values }) });
  assert.equal(cutting.status, 0, cutting.stderr);
  const { chunks, parts, whole } = JSON.parse(cutting.stdout);
  // Three runs of rows (3, 3 and 1), each every one of the 3 by 2 by 2 bricks, in C order; and the array back whole.
  assert.deepEqual([chunks.length, chunks.slice(0, 3).map((chunk) => chunk.brick), chunks.map((chunk) => chunk.row_start).filter((n, k) => k % 12 === 0), whole], [36, [[0, 0, 0], [0, 0, 1], [0, 1, 0]], [0, 3, 6], true]);
  // The reader's addressing finds every value, of every member, where the cut put it; and nothing outside the array.
  for (let r = 0, n = 0; r < rows; r += 1) for (let z = 0; z < grid[0]; z += 1) for (let y = 0; y < grid[1]; y += 1) for (let x = 0; x < grid[2]; x += 1, n += per) {
    const place = brickPlace({ grid, bricks, per, chunks }, r, [z, y, x]);
    assert.ok(parts[place.chunk][place.at] === values[n] && parts[place.chunk][place.at + 1] === values[n + 1], `row ${r}, cell ${[z, y, x]}`);
  }
  assert.deepEqual([brickPlace({ grid, bricks, per, chunks }, rows, [0, 0, 0]), brickPlace({ grid, bricks, per, chunks }, 0, [0, 3, 0])], [null, null]);
  // Each fault planted in a copy of the layout, and the sound one; the edge brick [0, 0, 1] holds 2 by 2 by 1 cells.
  const copy = () => chunks.map((chunk) => ({ ...chunk, brick: [...chunk.brick] }));
  const plants = {
    sound: { bricks, chunks: copy() },
    twice: { bricks, chunks: copy().map((chunk, k) => (k === 1 ? { ...chunk, brick: [0, 0, 0] } : chunk)) },
    missing: { bricks, chunks: copy().filter((_, k) => k !== 1) },
    bytes: { bricks, chunks: copy().map((chunk, k) => (k === 1 ? { ...chunk, byte_length: 3 * 2 * 2 * 3 * cellBytes } : chunk)) },
    outside: { bricks, chunks: copy().map((chunk, k) => (k === 0 ? { ...chunk, brick: [3, 0, 0] } : chunk)) },
    bricks: { bricks: [2, 0, 3], chunks: copy() },
    rows: { bricks, chunks: copy().map((chunk, k) => (k === 1 ? { ...chunk, row_count: 2 } : chunk)) },
  };
  assert.equal(chunks[1].byte_length, 3 * 2 * 2 * 1 * cellBytes); // the cut pads nothing at the high edge
  const judged = python(["-c", `${head}print(json.dumps({name: V.bricks_wrong(a["rows"], a["grid"], plant["bricks"], a["cell_bytes"], plant["chunks"]) for name, plant in a["plants"].items()}))`], { input: JSON.stringify({ rows, grid, cell_bytes: cellBytes, plants }) });
  assert.equal(judged.status, 0, judged.stderr);
  const theirs = JSON.parse(judged.stdout);
  for (const [name, plant] of Object.entries(plants)) {
    const ours = bricksWrong(rows, grid, plant.bricks, cellBytes, plant.chunks), wanted = name === "sound" ? null : name;
    assert.deepEqual([ours?.[0] ?? null, theirs[name]?.[0] ?? null], [wanted, wanted], `${name}: ${JSON.stringify([ours, theirs[name]])}`);
  }
});

const SCHEMAS = path.join(ROOT, "schema", "spatial_replay");
const SCHEMA_NAMES = ["experiment_package", "run_view", "source_arrays", "replay", "events", "refused", "presentation"];
const schemaOf = (name) => readJson(path.join(SCHEMAS, `${name}.schema.json`));
const KEYWORDS = new Set(["$schema", "$comment", "$defs", "title", "description", "$ref", "type", "const", "enum", "pattern", "minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum", "items", "minItems", "maxItems", "uniqueItems", "required", "properties", "additionalProperties", "propertyNames", "minProperties", "allOf", "anyOf", "oneOf", "not", "if", "then", "else"]);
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
    if ("maxLength" in schema && [...value].length > schema.maxLength) fail(`maxLength ${schema.maxLength}`);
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
  if (manifest.presentation) found.push(["presentation", manifest.presentation.file]);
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
  "a required capability at a major the contract does not define": "manifest",
  "a required capability with no major version": "manifest",
  "a required capability whose major version is 0": "manifest",
  "camera_presets@1 required": "manifest",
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
  "a surface's vertex ids with one twice": "view",
  "an epoch of a surface with no arrays": "view",
  "an epoch of a surface with no face": "view",
  "a quantity on a surface's faces that names no domain": "view",
  "a quantity on a surface's faces with no unit": "view",
  "a surface's vertices interpolated as quaternions": "view",
  "an ellipsoid with no radii": "view",
  "an ellipsoid with a radius of 0": "view",
  "an ellipsoid whose radii are one number": "view",
  "a box with no size": "view",
  "a box with a size below 0": "view",
  "a box whose size is an object": "view",
  "a cylinder with no radius": "view",
  "a cylinder of length 0": "view",
  "a cylinder whose axis is a word": "view",
  "a cone with no axis": "view",
  "a cone of a length below 0": "view",
  "a cone whose radius is a string": "view",
  "a ring with no tube radius": "view",
  "a ring of a radius below 0": "view",
  "a ring whose tube radius is true": "view",
  "a helix with no start": "view",
  "a helix of pitch 0": "view",
  "a helix whose length is a string": "view",
  "a helix of another hand": "view",
  "see_through on a marker": "view",
  "see_through as a number": "view",
  "a quantity whose list of members is empty": "view",
  "a member whose label is no words": "view",
  "members on a vector": "view",
  "members on a category": "view",
  "a quantity signed in another way": "view",
  "a segment with a position": "view",
  "a surface that says whether it is flat in another word": "view",
  "a quantity signed on a vector of junctions": "view",
  "a quantity signed on a category of junctions": "view",
  // Parameters and comparisons (revision 2.0, step 2).
  "a manifest with no comparisons": "manifest",
  "a run with no parameters": "manifest",
  "a parameter's value that is a list": "manifest",
  "a replicate that is true": "manifest",
  "a comparison of a kind that is not in the table": "manifest",
  "a sweep that gives a control's field": "manifest",
  "same_world in words": "manifest",
  "a comparison of one case": "manifest",
  "pairs of a kind that is neither tracks nor entities": "manifest",
  // A field given by a rule (revision 2.0, step 3).
  "a view with no fields": "view",
  "fields that are not a list": "view",
  "a field with no label": "view",
  "a field's quantity with no unit": "view",
  "a field's quantity that is a vector": "view",
  "a field's quantity of a category": "view",
  "a field's quantity that is itself sampled_from a field": "view",
  "a field with no epochs": "view",
  "an epoch with both rule and grid": "view",
  "an epoch with neither rule nor grid": "view",
  "a rule that is not an object": "view",
  "a rule of a form not in the table": "view",
  "a uniform rule that gives a field of another form": "view",
  "a gradient of two numbers": "view",
  "a step with no value above": "view",
  "a box with no high": "view",
  "a region of a kind not known": "view",
  "a region everywhere that gives a box's corner": "view",
  "a rule whose origin is not one of the six": "view",
  "a quantity sampled_from that is no object": "view",
  // Storage (revision 2.0, step 4): what a schema can see of it, in one document.
  "a chunk that gives its least alone": "index",
  "a chunk that gives its most alone": "index",
  "a chunk whose least is words": "index",
  "an array that still maps its entity axis": "index",
  "an array that gives bricks, its run requiring array_bricks@1": "index",
  "a chunk that gives a brick, of an array that gives no bricks": "index",
  // Populations (revision 2.0, step 5): what a schema can see of them, in the view alone.
  "a table with no numbers": "view",
  "a constant end in a population that joins none": "view",
  "a surface's epoch that names its faces both ways": "view",
  "a face_population of another form": "view",
  "a summary with a key of no name": "view",
  "a summary of a statistic not in the table": "view",
  "a quantile whose q is past 1": "view",
  "a where of another kind": "view",
  "a distribution with a bin of no low": "view",
  "an epoch of more members than the limit": "view",
  "an epoch of no member": "view",
  "a population that does not say what a member is called": "view",
  "a population whose id has a colon": "view",
  "a population whose members are of a type in the engine's own namespace, in an example": "view",
  "a track that names both its entities and a population": "view",
  "a quantity of a population on faces": "view",
  "a population's pose that gives frames": "view",
  "a population's pose that gives no parent frame": "view",
  "a shape that names both an entity and a population": "view",
  "a population's shape of a kind not drawn for each member": "view",
  "a population's shape at a static position": "view",
  "a population's shape placed by a position track and a pose track": "view",
  "a population's heading glyph with no direction track": "view",
  "a population's shape without its dimensions": "view",
};
const SOURCE_SCHEMA_BREACHES = {
  "a source chunk located as a play chunk is": ["source_arrays", "runs/drag-1/source_arrays.json"],
  "a run with both a source index and a play index": ["experiment_package", NAMES.manifest_file],
  "a refused pick whose source document gives no reason": ["refused", "runs/refused/REFUSED.json"],
  "a source array that still maps its entity axis": ["source_arrays", "runs/turns-a/source_arrays.json"],
  "a source array that gives bricks, which only a packager would cut": ["source_arrays", "runs/turns-a/source_arrays.json"],
};

// D2 of the lead's review of the combined head, 11 December 2026: the schema of the hints builds a member's id by joining
// the id's pattern to the member's number, and its lookahead counted to the end of the whole; it counts to the member's
// mark now. At the edge, 256 and 257 characters of a population's id before the mark (and an entity's id of the id's form
// of 256 and 257), the schema takes what both validators take and refuses what both refuse.
test("a member's id at the limit of an id is taken by the schema of the hints as by both validators (D2)", () => {
  const schema = schemaOf("presentation"), values = ["p".repeat(256) + ":1", "p".repeat(257) + ":1", "p".repeat(256), "p".repeat(257)];
  const tools = python(["-c", `import sys; sys.path.insert(0, ${JSON.stringify(TOOLS)}); from lib import replay_contract as C; print([C.is_entity_id(v) for v in ${JSON.stringify(values)}])`]);
  assert.equal(tools.status, 0, tools.stderr);
  const taken = values.map((value) => schemaErrors(schema.$defs.entity, value, schema).length === 0);
  assert.deepEqual(taken, [true, false, true, false]);
  assert.deepEqual(values.map(isEntityId), taken);
  assert.equal(tools.stdout.trim(), JSON.stringify(taken).replaceAll("true", "True").replaceAll("false", "False").replaceAll(",", ", "));
});

test("every document of every sound package fits its schema at both levels, and a structural breach does not", () => {
  // The sound packages: the fixtures at the source level, their play packages, and the sound variants made above.
  const sources = [...FIXTURES.map((name) => path.join(fixtures, name)), engineSource];
  const plays = [...FIXTURES, "many-turns-small", "body-with-part-flipped", "curve-indexed", "body-with-part-held", "driven-shaft-engine", "sheet-whole-counts", "forms-other", "driven-shaft-negative-zero", "driven-shaft-float32"].map((name) => path.join(play, name));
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
  assert.deepEqual([...used.keys()].sort(), ["events play", "events source", "experiment_package play", "experiment_package source", "presentation play", "presentation source", "refused play", "refused source", "replay play", "run_view play", "run_view source", "source_arrays source"]);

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
// The documents are those of nine sound packages, at both levels, but for the ones that repeat another's form: the
// second arm of the driven shaft (its view, index, events and evidence are the first arm's in form), the gaps' runs
// stopped and failed (the run masked's, but for their completion), the junctions' second run's evidence, and at the
// source level the views, events and evidence (the play level's, byte for byte). Sampled deterministically: the (node,
// wrong value) pairs are listed in document order and every STRIDE-th is made (for the sheet's, the surface's, the
// forms', the junctions' and the flat epochs' documents, every THIN-th); each stride is prime, so the wrong value turns
// over from node to node. With the flat epochs, that is 1,634 play and 755 source packages (of 82,730 and 35,277
// pairs), 66 to 68 seconds on eight CPUs at a load of about 45 on 32 (2 December 2026); with the junctions as they were,
// 1,494 and 693 took 66 seconds. Every pair of the first four packages, 48,514 packages, was run once outside the suite
// (2 December 2026), every pair of the sheet's and of the surface's documents, 11,684 and 15,193 packages, and every
// pair of the forms' documents, 4,426 play and 859 source packages (both 1 December 2026), and every pair of the
// junctions' documents as they are now, 16,630 play and 5,899 source packages, and of the flat epochs', 10,158 and
// 4,644, in 880 seconds (2 December 2026), each with no difference: so the sheet, the surface, the forms, the
// junctions and the flat epochs are sampled more thinly here.
const STRIDE = 29;
const THIN = Object.freeze({ stride: 97, packages: ["sheet", "surface", "forms", "junctions", "flat-epochs"] });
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
    sheet: [NAMES.manifest_file, NAMES.report_file, ...["view", "replay", "evidence"].map((name) => `runs/sheet-a/${name}.json`)],
    surface: [NAMES.manifest_file, NAMES.report_file, ...["view", "replay", "evidence"].map((name) => `runs/surface-a/${name}.json`), ...["view", "replay"].map((name) => `runs/surface-b/${name}.json`)],
    forms: [NAMES.manifest_file, NAMES.report_file, ...["view", "replay", "evidence"].map((name) => `runs/forms-a/${name}.json`)],
    junctions: [NAMES.manifest_file, NAMES.report_file, ...["view", "replay", "evidence"].map((name) => `runs/junctions-a/${name}.json`), ...["view", "replay"].map((name) => `runs/members-b/${name}.json`)],
    "flat-epochs": [NAMES.manifest_file, NAMES.report_file, ...["view", "replay", "evidence"].map((name) => `runs/flat-a/${name}.json`)],
  },
  source: {
    "driven-shaft": [NAMES.manifest_file, "runs/drag-1/source_arrays.json", "runs/drag-2/source_arrays.json"],
    curve: [NAMES.manifest_file, "runs/curve-a/source_arrays.json"],
    gaps: [NAMES.manifest_file, "runs/masked/source_arrays.json", "runs/no-state/source_arrays.json", "runs/refused/REFUSED.json"],
    lives: [NAMES.manifest_file, "runs/lives-a/source_arrays.json"],
    sheet: [NAMES.manifest_file, "runs/sheet-a/source_arrays.json"],
    surface: [NAMES.manifest_file, "runs/surface-a/source_arrays.json", "runs/surface-b/source_arrays.json"],
    forms: [NAMES.manifest_file, "runs/forms-a/source_arrays.json"],
    junctions: [NAMES.manifest_file, "runs/junctions-a/source_arrays.json", "runs/members-b/source_arrays.json"],
    "flat-epochs": [NAMES.manifest_file, "runs/flat-a/source_arrays.json"],
  },
};
// Where the two validators cannot give the same codes after honest work: each with its reason. None today.
const MUTATION_EXCEPTIONS = [];
// At least this share of the packages made wrong cannot be read, at each level (a wrong value in a field no validator
// reads, such as a report's, leaves its package readable).
const MUTATION_FLOOR = 0.5;

/**
 * A copy of a sound package in `folder`, its files hard links to the sound one's, with `document` written anew as `raw`;
 * at the play level the manifest gives that document its new length and digest, so that one thing is wrong. A hard link
 * shares its bytes with the sound package: the link is removed before its new bytes are written.
 */
function variant(base, folder, every, document, raw, level) {
  for (const file of every) {
    mkdirSync(path.dirname(path.join(folder, file)), { recursive: true });
    linkSync(path.join(base, file), path.join(folder, file));
  }
  unlinkSync(path.join(folder, document));
  writeFileSync(path.join(folder, document), raw);
  if (level === "play" && document !== NAMES.manifest_file) {
    const file = path.join(folder, NAMES.manifest_file), manifest = readJson(file);
    for (const entry of [...manifest.runs, ...(manifest.refused ?? [])]) if (entry.documents?.[document]) entry.documents[document] = { byte_length: Buffer.byteLength(raw), sha256: digest(raw) };
    unlinkSync(file);
    writeJson(file, manifest);
  }
}

/** Every node of a JSON value as its path (a list of keys), the value itself first, in document order. */
const nodesOf = (value, at = []) => [at, ...(Array.isArray(value) ? value.flatMap((item, k) => nodesOf(item, [...at, k])) : isPlain(value) ? Object.entries(value).flatMap(([key, item]) => nodesOf(item, [...at, key])) : [])];
const valueAt = (value, at) => at.reduce((here, key) => here[key], value);
function replaced(value, at, wrong) {
  if (!at.length) return wrong;
  const copy = structuredClone(value);
  valueAt(copy, at.slice(0, -1))[at.at(-1)] = wrong;
  return copy;
}

test("every value of every document of nine packages, made wrong in turn, gives one verdict and one set of codes from both validators", async (t) => {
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
            if (sameJson(here, wrong) || pair++ % (THIN.packages.includes(name) ? THIN.stride : STRIDE) !== 0) continue;
            const relative = path.join(level, String(made[level].length).padStart(5, "0")), folder = path.join(out, relative);
            const raw = `${JSON.stringify(replaced(data, at, wrong), null, 1).replaceAll(JSON.stringify(BIG_MARK), BIG)}\n`;
            variant(base, folder, every, document, raw, level);
            assert.ok(!readFileSync(path.join(folder, document)).equals(readFileSync(path.join(base, document))), `${relative}: ${document} is not made wrong`);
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

// Every NUMBER_STRIDE-th whole number of the same documents (document order), in two forms. Written as n.0 in the JSON
// text it is the same number (a whole number is judged by its value), and both validators must give the sound
// package's verdict: readable, with nothing said. Made 10**12, a whole number larger than any count a package holds,
// both must give one verdict and one set of codes, and neither may stop or throw: nothing is made the size of a
// number a package only declares. The first form reaches only the tools' validator's reading (JavaScript's JSON reader
// reads n.0 as n); the second reaches both. With the flat epochs, 876 packages, 572 of them play packages, in 25 seconds
// (2 December 2026); with the junctions as they were, 802 in 23. Every whole number of the forms' documents, 268
// packages, was run once outside the suite (1 December 2026), and every whole number of the junctions' documents as they
// are now and of the flat epochs', 992 and 754 packages (2 December 2026), each with no difference: so the junctions'
// and the flat epochs' are sampled more thinly here (NUMBER_THIN).
const NUMBER_STRIDE = 5;
const NUMBER_THIN = Object.freeze({ stride: 13, packages: ["junctions", "flat-epochs"] });
const WHOLE_MARK = "\u0000whole\u0000"; // stands for the whole number written n.0 until it is written as text

test("a whole number written with a fraction part changes no verdict, and one made 10**12 gives one verdict and one set of codes from both validators", async (t) => {
  const out = path.join(scratch, "numbers"), made = [];
  let node = 0;
  for (const [level, root] of [["play", play], ["source", fixtures]]) {
    for (const [name, documents] of Object.entries(MUTATED[level])) {
      const base = path.join(root, name), every = files(base);
      for (const document of documents) {
        const data = readJson(path.join(base, document));
        for (const at of nodesOf(data)) {
          const here = valueAt(data, at);
          if (!Number.isInteger(here) || node++ % (NUMBER_THIN.packages.includes(name) ? NUMBER_THIN.stride : NUMBER_STRIDE) !== 0) continue;
          for (const form of ["fraction", "huge"]) {
            const relative = path.join(level, String(made.length).padStart(5, "0")), folder = path.join(out, relative);
            const raw = form === "fraction" ? `${JSON.stringify(replaced(data, at, WHOLE_MARK), null, 1).replace(JSON.stringify(WHOLE_MARK), `${here}.0`)}\n` : `${JSON.stringify(replaced(data, at, 1e12), null, 1)}\n`;
            variant(base, folder, every, document, raw, level);
            made.push({ level, form, relative, folder, what: `${name} (${level}) ${document} ${JSON.stringify(at)}: ${here} ${form === "fraction" ? `written ${here}.0` : "made 10**12"}` });
          }
        }
      }
    }
  }
  const said = python([path.join(TOOLS, "check_replay_package.py"), "--json", ...made.map((item) => item.relative)], { cwd: out });
  assert.ok(said.status === 0 || said.status === 1, `the tools' validator stopped: ${said.stderr.split("\n").slice(-4).join(" ")}`);
  const reports = JSON.parse(said.stdout), codes = (report, kind) => [...new Set(report[kind].map((item) => item.code))].sort();
  assert.equal(reports.length, made.length);
  t.diagnostic(`${made.length} packages, ${made.filter((item) => item.level === "play").length} of them play packages`);
  const wrong = [];
  for (const [k, item] of made.entries()) {
    const theirs = reports[k];
    if (item.form === "fraction" && !(theirs.readable && theirs.problems.length === 0 && theirs.notes.length === 0)) wrong.push(`${item.what}: the tools' validator gives ${JSON.stringify(codes(theirs, "problems"))}`);
    if (item.level !== "play") continue;
    let ours;
    try {
      ours = await checkPackage(folderResolver(item.folder));
    } catch (error) {
      wrong.push(`${item.what}: the reader's validator throws ${error?.name}: ${error?.message}`);
      continue;
    }
    if (item.form === "fraction" && !(ours.readable && ours.problems.length === 0 && ours.notes.length === 0)) wrong.push(`${item.what}: the reader's validator gives ${JSON.stringify(codes(ours, "problems"))}`);
    if (theirs.readable !== ours.readable || JSON.stringify([codes(theirs, "problems"), codes(theirs, "notes")]) !== JSON.stringify([codes(ours, "problems"), codes(ours, "notes")])) wrong.push(`${item.what}: ${JSON.stringify(codes(theirs, "problems"))} from the tools' validator, ${JSON.stringify(codes(ours, "problems"))} from the reader's`);
  }
  assert.deepEqual(wrong, []);
});

// ---------------------------------------------------------------- a field given by a rule: one evaluation, two languages
//
// The engine's evaluation of a rule (field_value, src/cells/records/spatial_replay_contract.py) and the reader's
// (valueAt, src/spatial/fields.js) must give the same 64 bits for the same rule at the same place and time
// (docs/spatial_replay_v2/FIELDS.md, answer 3), compared as bits and never as printed numbers. Every number crosses from
// here to Python as its 16 hexadecimal digits: JSON.stringify writes -0 as 0. The plants, each named: a uniform -0.0; a
// gradient whose three terms cancel, ((1 + 1e16) - 1e16) + 1, which is 1 from the left and 2 or 0 in another order; a
// gradient of -0.0; a step's sum of -0.0 and of 0.0, both above, and of the smallest numbers either side of 0; a step whose
// three terms cancel, below from the left and above in another order; places on a box's faces and corners and one step of
// a 64-bit number outside them; an epoch's first instant and its end, on both sides, -0.0 among the times. Then 400 rules
// at places made deterministically of awkward numbers (no sum or product overflows, so no NaN, whose bits no language
// fixes). Planted faults, each in a copy of the module's own source, and each must change the bits of the plant named
// for it: in the reader's, the gradient's sums in another order, the step's sums in another order, and `>` in place of
// `>=`; in the engine's, `>` in place of `>=`.
// Its seconds: under one (two Python processes of the standard library, three modules imported). Its reason: the one
// claim answer 3 makes of the two readers, which no other test reaches.
const bitsOf = (value) => {
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, value);
  return [...new Uint8Array(view.buffer)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
};
/** The next 64-bit number after `value` toward `toward`. */
const stepFrom = (value, toward) => {
  if (value === toward) return toward;
  if (value === 0) return toward > 0 ? 5e-324 : -5e-324;
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, value);
  const bits = view.getBigUint64(0);
  view.setBigUint64(0, toward > value === value > 0 ? bits + 1n : bits - 1n); // its bits grow where its size does
  return view.getFloat64(0);
};
/** A JSON value with each number as { bits }: its own 64 bits, for the way to Python. */
const asBits = (value) => (typeof value === "number" ? { bits: bitsOf(value) } : Array.isArray(value) ? value.map(asBits) : isPlain(value) ? Object.fromEntries(Object.entries(value).map(([key, item]) => [key, asBits(item)])) : value);
const RULED = { kind: "prescribed", says: "Invented." }, EVERYWHERE = { kind: "everywhere" };
const fieldOf = (...epochs) => ({ epochs: epochs.map(([epoch_id, start_s, end_s, rule]) => ({ epoch_id, start_s, end_s, rule: { region: EVERYWHERE, ...rule, origin: RULED } })) });
const once = (rule) => fieldOf(["e0", 0, null, rule]);
const SIGNS = once({ form: "step", below: 1, above: 2, at: [0, 0, 0], normal: [1, 0, 0] });
const BOXED = once({ form: "uniform", value: 3, region: { kind: "box", low: [-2, -2, -2], high: [2, 2, 2] } });
const TWO = fieldOf(["first", 0, 0.5, { form: "gradient", value: 5, at: [0, 0, 0], gradient: [1, 0, 0] }], ["second", 0.5, 1, { form: "step", below: -1, above: 1, at: [0, 0, 0], normal: [0, 1, 0] }]);
const PLANTS = [
  ["a uniform -0.0", once({ form: "uniform", value: -0 }), [1, 2, 3], 0, "at"],
  ["a gradient whose terms cancel", once({ form: "gradient", value: 1, at: [0, 0, 0], gradient: [1, 1, 1] }), [1e16, -1e16, 1], 0, "at"],
  ["a gradient of -0.0", once({ form: "gradient", value: -0, at: [0, 0, 0], gradient: [-1, -1, -1] }), [0, 0, 0], 0, "at"],
  ["a step's sum of -0.0", SIGNS, [-0, -0, -0], 0, "at"],
  ["a step's sum of 0.0", SIGNS, [0, 0, 0], 0, "at"],
  ["a step's sum the smallest above 0", SIGNS, [5e-324, 0, 0], 0, "at"],
  ["a step's sum the smallest below 0", SIGNS, [-5e-324, 0, 0], 0, "at"],
  ["a step whose terms cancel", once({ form: "step", below: 1, above: 2, at: [0, 0, 0], normal: [2 / 3, 2 / 3, 1 / 3] }), [1.5e16, -1.5e16, -3], 0, "at"],
  ["on a box's face", BOXED, [2, 0, 0], 0, "at"],
  ["one step past a box's face", BOXED, [stepFrom(2, 3), 0, 0], 0, "at"],
  ["on a box's low corner", BOXED, [-2, -2, -2], 0, "at"],
  ["one step past a box's low face", BOXED, [0, stepFrom(-2, -3), 0], 0, "at"],
  ["on a box's top face", BOXED, [0, 0, 2], 0, "at"],
  ["one step past a box's top face", BOXED, [0, 0, stepFrom(2, 3)], 0, "at"],
  ["an epoch's first instant", TWO, [0.25, 0.75, 0], 0, "at"],
  ["an epoch's first instant at -0.0", TWO, [0.25, 0.75, 0], -0, "at"],
  ["before the first epoch's first instant", TWO, [0.25, 0.75, 0], 0, "before"],
  ["one step before an epoch's end", TWO, [0.25, 0.75, 0], stepFrom(0.5, 0), "at"],
  ["an epoch's end, after it", TWO, [0.25, 0.75, 0], 0.5, "at"],
  ["an epoch's end, before it", TWO, [0.25, 0.75, 0], 0.5, "before"],
  ["the last epoch's end, after it", TWO, [0.25, 0.75, 0], 1, "at"],
  ["the last epoch's end, before it", TWO, [0.25, 0.75, 0], 1, "before"],
];
// The bits each of these must have, by hand (the others are held between the two languages).
const BY_HAND = { "a uniform -0.0": bitsOf(-0), "a gradient whose terms cancel": bitsOf(1), "a gradient of -0.0": bitsOf(-0), "a step's sum of -0.0": bitsOf(2), "a step's sum of 0.0": bitsOf(2), "a step's sum the smallest above 0": bitsOf(2), "a step's sum the smallest below 0": bitsOf(1), "a step whose terms cancel": bitsOf(1), "on a box's face": bitsOf(3), "one step past a box's face": null, "an epoch's first instant": bitsOf(5.25), "an epoch's first instant at -0.0": bitsOf(5.25), "before the first epoch's first instant": null, "an epoch's end, after it": bitsOf(1), "an epoch's end, before it": bitsOf(5.25), "the last epoch's end, after it": null, "the last epoch's end, before it": bitsOf(1) };
{
  // 400 rules at places made of awkward numbers, the same every time (a linear congruential sequence).
  const AWKWARD = [0, -0, 1, -1, 0.1, -0.1, 1 / 3, -2 / 3, 0.5, 3, 1e16, -1e16, 1e-300, -1e-300, 5e-324, -5e-324, 2 ** 53, -(2 ** 53 + 2), 123.456, -7.25, 1e15 + 0.5];
  const UNITS = [[1, 0, 0], [0, 1, 0], [0, 0, -1], [0.6, 0.8, 0], [2 / 3, 2 / 3, 1 / 3], [-0.6, 0, 0.8], [Math.SQRT1_2, -Math.SQRT1_2, 0]];
  let seed = 12345;
  const next = (n) => ((seed = (seed * 1103515245 + 12345) % 2147483648), seed % n);
  const pick = () => AWKWARD[next(AWKWARD.length)], three = () => [pick(), pick(), pick()];
  for (let k = 0; k < 400; k += 1) {
    const form = ["uniform", "gradient", "step"][next(3)];
    const rule = form === "uniform" ? { form, value: pick() } : form === "gradient" ? { form, value: pick(), at: three(), gradient: three() } : { form, below: pick(), above: pick(), at: three(), normal: UNITS[next(UNITS.length)] };
    if (next(3) === 0) {
      const [a, b] = [three(), three()];
      rule.region = { kind: "box", low: a.map((x, i) => Math.min(x, b[i])), high: a.map((x, i) => Math.max(x, b[i])) };
    }
    PLANTS.push([`made ${k}`, once(rule), three(), 0, "at"]);
  }
}
// The engine's evaluation, run over the plants in Python: the contract module's own source, read and run as it is or with
// one text of it replaced (a planted fault), and, of JSON's integer -0, the 64 bits Python's json reader gives it as it
// is and with parse_int=float.
const FIELD_VALUES = `
import json, struct, sys, types
path, old, new = sys.argv[1:4]
source = open(path, encoding="utf-8").read()
if old:
    assert source.count(old) == 1, f"the planted text stands {source.count(old)} times"
    source = source.replace(old, new)
module = types.ModuleType("contract")
exec(compile(source, path, "exec"), module.__dict__)
bits = lambda value: struct.pack(">d", value).hex()
def numbers(value):
    if isinstance(value, dict) and set(value) == {"bits"}:
        return struct.unpack(">d", bytes.fromhex(value["bits"]))[0]
    if isinstance(value, dict):
        return {key: numbers(item) for key, item in value.items()}
    return [numbers(item) for item in value] if isinstance(value, list) else value
out = []
for case in json.load(sys.stdin):
    field, place, time, side = numbers(case)
    found = module.field_value(field, place, time, side)
    out.append([found["status"], found.get("why"), found.get("epoch_id"), found.get("form"), bits(found["value"]) if "value" in found else None])
zero = [bits(float(json.loads("-0"))), bits(json.loads("-0", parse_int=float))]
print(json.dumps({"found": out, "integer_zero": zero}))
`;

test("a rule's value is the same 64 bits from the engine's evaluation and the reader's, and a planted fault in either is caught", async (t) => {
  const contract = path.join(ROOT, "..", "src", "cells", "records", "spatial_replay_contract.py"), module = path.join(ROOT, "src", "spatial", "fields.js");
  const engine = (old = "", replacement = "") => {
    const said = python(["-c", FIELD_VALUES, contract, old, replacement], { input: JSON.stringify(PLANTS.map(([, ...asked]) => asBits(asked))) });
    assert.equal(said.status, 0, said.stderr);
    return JSON.parse(said.stdout);
  };
  const reader = (valueAt) => PLANTS.map(([, field, place, time, side]) => {
    const got = valueAt(field, place, time, side);
    return [got.status, got.why ?? null, got.epoch_id ?? null, got.form ?? null, "value" in got ? bitsOf(got.value) : null];
  });
  /** The reader's module with one text of its source replaced, written beside this test's packages and imported. */
  let planted = 0;
  const readerWith = async (old, replacement) => {
    const source = readFileSync(module, "utf8");
    assert.equal(source.split(old).length, 2, `the planted text stands once in fields.js: ${old}`);
    const file = path.join(scratch, `fields-planted-${(planted += 1)}.mjs`);
    writeFileSync(file, source.replace(old, replacement).replace('from "./contract.js"', `from ${JSON.stringify(pathToFileURL(path.join(ROOT, "src", "spatial", "contract.js")).href)}`));
    return (await import(pathToFileURL(file).href)).valueAt;
  };
  const differ = (ours, theirs) => PLANTS.filter((_, k) => JSON.stringify(ours[k]) !== JSON.stringify(theirs[k])).map(([name]) => name);
  const { valueAt } = await import(pathToFileURL(module).href);
  const { found: theirs, integer_zero: zero } = engine();
  const ours = reader(valueAt);
  // One evaluation: every plant the same in both, as bits, and the named ones as written down by hand.
  assert.equal(theirs.length, PLANTS.length);
  assert.deepEqual(differ(ours, theirs), []);
  for (const [name, wanted] of Object.entries(BY_HAND)) assert.equal(ours[PLANTS.findIndex(([plant]) => plant === name)][4], wanted, name);
  const stated = ours.filter((found) => found[0] === "stated").length;
  t.diagnostic(`${PLANTS.length} plants, ${stated} of them with a value, the same bits from both`);
  assert.ok(stated > PLANTS.length / 2, "most of the plants have a value");
  // Each planted fault changes the bits of the plant named for it, and so fails the comparison.
  const faults = [
    ["the gradient's sums in another order", "return ((value + gx * (px - ax)) + gy * (py - ay)) + gz * (pz - az);", "return value + ((gx * (px - ax) + gy * (py - ay)) + gz * (pz - az));", ["a gradient whose terms cancel"]],
    ["the step's sums in another order", "const total = (nx * (px - ax) + ny * (py - ay)) + nz * (pz - az);", "const total = nx * (px - ax) + (ny * (py - ay) + nz * (pz - az));", ["a step whose terms cancel"]],
    ["> in place of >=", "return total >= 0.0 ? above : below;", "return total > 0.0 ? above : below;", ["a step's sum of -0.0", "a step's sum of 0.0"]],
  ];
  for (const [what, old, replacement, caught] of faults) {
    const found = differ(reader(await readerWith(old, replacement)), theirs);
    t.diagnostic(`the reader with ${what}: ${found.length} of ${PLANTS.length} plants differ`);
    for (const name of caught) assert.ok(found.includes(name), `the reader with ${what}: ${JSON.stringify(found)}`);
  }
  const engineFault = differ(ours, engine("return above if total >= 0.0 else below", "return above if total > 0.0 else below").found);
  t.diagnostic(`the engine with > in place of >=: ${engineFault.length} of ${PLANTS.length} plants differ`);
  for (const name of ["a step's sum of -0.0", "a step's sum of 0.0"]) assert.ok(engineFault.includes(name), `the engine with > in place of >=: ${JSON.stringify(engineFault)}`);
  // JSON's integer -0: JavaScript reads -0.0; Python's json reader the integer 0, and -0.0 with parse_int=float, which is
  // how a Python reader that evaluates a package's rules reads its numbers (the recorder and the fixtures write -0.0).
  assert.deepEqual([bitsOf(JSON.parse("-0")), ...zero], ["8000000000000000", "0000000000000000", "8000000000000000"]);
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
// A second run, `shapes`, lies on two domains, each with the epoch e0 until 0.5 s and e1 from it: five samples 1/4 s
// apart from 0 to 1 s, cut at 0.5 s. A rod (a curve) has two points p0, p1 at (i, t, 0) in e0, 1 nm apart, and three
// q0 to q2 at (j, 0, t) in e1; both its rows at 0.5 s are kept (`same`). A cap (a surface) moves, each vertex at its
// place times 1 + t: in e0 three vertices at (0, 0), (1, 0), (0, 1) and one face (v0, v1, v2); in e1 four at (0, 0),
// (1, 0), (1, 1), (0, 1) and two faces (v0, v1, v2), (v0, v2, v3); both its rows at 0.5 s are kept (`same`). The value
// on face f is f + 10 t, linear, its row saved at 0.5 s e1's (`after`), and e0's is not handed in at all: the recorder
// writes it masked. The value on vertex j, j + 10 t, held, is recorded in e1 only, its row at 0.5 s e1's (`after`).
// A third run, `joined`, on the same five samples: two cells c0 and c1, and the junction j0 from c0 to c1 (its two
// relationships). Member m (m0, m1) of cell k holds 10 k + m + t, and the flow through j0, directed from_to, is 2 - 2 t,
// both linear.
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
quarter = np.arange(5) / 4.0
early, late = quarter[:3], quarter[2:]
def line(rows, count, along):
    points = np.zeros((len(rows), count, 3))
    points[:, :, 0], points[:, :, along] = np.arange(count), rows[:, None]
    return points
def u32(*values):
    return np.array(values, dtype=np.uint32)
corners = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
rod = rec.Domain({"domain_id": "rod-domain", "kind": "material_curve", "entity_id": "rod", "frame_id": "world", "epochs": [{"epoch_id": "e0", "start_s": 0.0, "end_s": 0.5, "point_count": 2}, {"epoch_id": "e1", "start_s": 0.5, "end_s": None, "point_count": 3}]}, ids={"e0": {"point": ["p0", "p1"]}, "e1": {"point": ["q0", "q1", "q2"]}})
cap = rec.Domain({"domain_id": "cap-surface", "kind": "surface", "entity_id": "cap", "frame_id": "world", "epochs": [{"epoch_id": "e0", "start_s": 0.0, "end_s": 0.5, "vertex_count": 3, "face_count": 1}, {"epoch_id": "e1", "start_s": 0.5, "end_s": None, "vertex_count": 4, "face_count": 2}]}, {"e0": {"face_offsets": u32(0, 3), "face_vertices": u32(0, 1, 2)}, "e1": {"face_offsets": u32(0, 3, 6), "face_vertices": u32(0, 1, 2, 0, 2, 3)}})
linear = {"max_gap_s": 0.25, "basis": "Invented: a constant rate between samples"}
on_rod = {"entity_ids": ["rod"], "domain_id": "rod-domain", "stream_id": "shape", "origin": made}
on_cap = {"entity_ids": ["cap"], "domain_id": "cap-surface", "stream_id": "shape", "origin": made}
def meaning(where):
    return {"meaning": "An invented value on each " + where, "unit": "1", "role": "state"}
shape_tracks = (
    rec.Track({"track_id": "rod-line", "kind": "curve", **on_rod, "material": {"coordinate": "reference_arc_length", "unit": "nm"}}, {"points": {"e0": line(early, 2, 1), "e1": line(late, 3, 2)}, "material": {"e0": np.arange(2.0), "e1": np.arange(3.0)}}, {"points": "linear", **linear}, "same"),
    rec.Track({"track_id": "cap-mesh", "kind": "surface", **on_cap}, {"vertices": {"e0": (1 + early[:, None, None]) * corners[[0, 1, 3]], "e1": (1 + late[:, None, None]) * corners}}, {"vertices": "linear", **linear}, "same"),
    rec.Track({"track_id": "cap-face", "kind": "quantity", "association": "face", "quantity": meaning("face"), **on_cap}, {"value": {"e0": 10 * early[:2, None], "e1": np.arange(2.0) + 10 * late[:, None]}}, {"value": "linear", **linear}, "after"),
    rec.Track({"track_id": "cap-vertex", "kind": "quantity", "association": "vertex", "quantity": meaning("vertex"), **on_cap}, {"value": {"e1": np.arange(4.0) + 10 * late[:, None]}}, {"value": "hold", "basis": "Invented: set at each sample"}, "after"),
)
lasting = {"instance_kind": "individual", "lifetime": {"birth_s": None, "death_s": None}}
shape_view = {**view, "time": {"origin": "The first sample", "start_s": 0.0, "end_s": 1.0}, "completion": {"status": "complete", "valid_intervals": [{"start_s": 0.0, "end_s": 1.0}]}, "frames": [], "entities": [{"id": "rod", "label": "A rod", "type": "example.rod", **lasting}, {"id": "cap", "label": "A cap", "type": "example.cap", **lasting}]}
shapes = rec.Run("shapes", "shapes", "A rod and a cap", shape_view, (rec.Stream("shape", "Every quarter second", quarter, (0.5,)),), shape_tracks, domains=(rod, cap))
members = [{"member_id": "m0", "label": "First"}, {"member_id": "m1", "label": "Second"}]
cells = [{"id": name, "label": "An invented " + name, "type": "example." + kind, **lasting} for name, kind in (("c0", "cell"), ("c1", "cell"), ("j0", "junction"))]
always = [{"start_s": 0.0, "end_s": None}]
ends = [{"kind": "junction_from", "from": "j0", "to": "c0", "intervals": always}, {"kind": "junction_to", "from": "j0", "to": "c1", "intervals": always}]
joined_view = {**shape_view, "entities": cells, "relationships": ends}
amount = 10.0 * np.arange(2.0)[None, :, None] + np.arange(2.0)[None, None, :] + quarter[:, None, None]
joined_tracks = (
    rec.Track({"track_id": "amount", "kind": "quantity", "entity_ids": ["c0", "c1"], "stream_id": "joined", "quantity": {**meaning("cell's member"), "members": members}, "origin": made}, {"value": amount}, {"value": "linear", **linear}),
    rec.Track({"track_id": "flow", "kind": "quantity", "entity_ids": ["j0"], "stream_id": "joined", "quantity": {"meaning": "An invented flow through the junction", "unit": "amol/s", "role": "rate", "directed": "from_to"}, "origin": made}, {"value": (2.0 - 2.0 * quarter)[:, None]}, {"value": "linear", **linear}),
)
joined = rec.Run("joined", "joined", "Two cells joined", joined_view, (rec.Stream("joined", "Every quarter second", quarter),), joined_tracks)
words = {"id": "recorder-toy", "title": "A toy", "question": "Is a cut recorded right?", "description": "Invented numbers.", "status": "A test's toy with invented numbers", "judgement": {"judged": False}}
rec.write(sys.argv[2], experiment=words, subjects=[{"id": "toy", "label": "A toy"}], runs=[run, shapes, joined], provenance={"says": "Written by a test of the viewer."}, created_utc="2026-12-01T00:00:00Z", licence="MIT", visibility="public", example={"says": C.EXAMPLE_SAYS, "made_by": "visualizer/tests/spatial_replay.test.mjs"})
print("jax" in sys.modules)
`;

// F10 of the search the lead's review asked for (10 December 2026): 20,000 exact events, each breaking a held track at
// one of its 1,200,000 samples, written by the engine's recorder and packed (about 14 s in all). Each validator makes a
// segment's times a set once, where it scanned them for each event (the reader 12 s, past its 10 s, before the mend).
const EVENTS_RECORD = `
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from cells.records import spatial_replay as rec
from cells.records import spatial_replay_contract as C
n, count = 1200000, 20000
times = np.linspace(0.0, 1.0, n)
made = {"kind": "simulated", "says": "Invented numbers, as a model's output would be."}
view = {
    "time": {"origin": "The first sample", "start_s": 0.0, "end_s": 1.0},
    "completion": {"status": "complete", "valid_intervals": [{"start_s": 0.0, "end_s": 1.0}]},
    "coordinates": {"handedness": "right", "length_unit": "nm", "quaternion_order": "xyzw"},
    "frames": [], "relationships": [], "representations": [], "unavailable": [],
    "entities": [{"id": "toy", "label": "A toy", "type": "example.toy", "instance_kind": "individual", "lifetime": {"birth_s": None, "death_s": None}}],
    "detail": {"physical_approximation": [{"id": "invented", "applies_to": "run", "says": "Invented numbers: no model was solved."}], "recording_reduction": [], "rendering_representation": []},
}
quantity = {"meaning": "The toy's setting", "unit": "1", "role": "state"}
setting = rec.Track({"track_id": "setting", "kind": "quantity", "entity_ids": ["toy"], "stream_id": "set", "quantity": quantity, "origin": made}, {"value": np.ones((n, 1))}, {"value": "hold", "basis": "Invented: held between samples"})
events = tuple({"event_id": f"e{k}", "kind": "example.setting_set", "label": "Set", "timing": {"kind": "exact", "time_s": float(times[50 * k + 7]), "sequence": 0}, "entity_ids": ["toy"], "origin": {"kind": "prescribed"}, "continuity": [{"track_id": "setting", "continuous": False}]} for k in range(count))
run = rec.Run("toy", "toy", "A toy", view, (rec.Stream("set", "Every sample", times),), (setting,), events)
words = {"id": "events-toy", "title": "A toy", "question": "Is an event's sample found?", "description": "Invented numbers.", "status": "A test's toy with invented numbers", "judgement": {"judged": False}}
rec.write(sys.argv[2], experiment=words, subjects=[{"id": "toy", "label": "A toy"}], runs=[run], provenance={"says": "Written by a test of the viewer."}, created_utc="2026-12-01T00:00:00Z", licence="MIT", visibility="public", example={"says": C.EXAMPLE_SAYS, "made_by": "visualizer/tests/spatial_replay.test.mjs"})
`;

// Its timeout: its two caps, and as much again for the engine's recorder and the packager, which have none of their own.
test("an event's held sample is found once for every event, in both validators (F10 of the search)", { skip: engineSkip, timeout: 2 * (READER_CAP + TOOLS_CAP) }, async (t) => {
  const written = path.join(scratch, "events-many", "written"), played = path.join(scratch, "events-many", "played");
  const wrote = spawnSync(ENGINE_PYTHON, ["-I", "-B", "-c", EVENTS_RECORD, path.join(ROOT, "..", "src"), written], { encoding: "utf8" });
  assert.equal(wrote.status, 0, wrote.stderr);
  const pack = tool("pack_replay.py", written, played);
  assert.equal(pack.status, 0, pack.stdout + pack.stderr);
  const theirs = python([path.join(TOOLS, "check_replay_package.py"), "--json", played], { timeout: TOOLS_CAP });
  assert.equal(theirs.signal, null, `the tools' validator ran past ${TOOLS_CAP / 1000} s`);
  assert.deepEqual([JSON.parse(theirs.stdout)].flat()[0].problems, []);
  const started = performance.now(), cpu = process.cpuUsage();
  assert.deepEqual(await checkPackage(folderResolver(played)), { readable: true, problems: [], notes: [] });
  const spent = withinCpu(cpu, CPU_BOUND.events, "the reader's validator on the many events");
  t.diagnostic(`the reader's own processor time ${spent.toFixed(2)} s of ${CPU_BOUND.events}`);
  assert.ok(performance.now() - started < READER_CAP, `the reader's validator ran past ${READER_CAP / 1000} s`);
});

test("a package the engine's recorder writes packs, passes the reader's validator, and reads by hand at its cuts on both sides, on entities, a curve and a surface", { skip: engineSkip }, async () => {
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
  // The run on domains. The rod: at 1/4 s p0 and p1 at (i, 1/4, 0); half way to 1/2 s at (i, 3/8, 0); at 1/2 s on the
  // side `before` e0's own row, (i, 1/2, 0), and at 1/2 s e1's, q0 to q2 at (j, 0, 1/2); at 7/8 s at (j, 0, 7/8).
  const shapes = await (await openPackage(folderResolver(packed))).openRun("shapes");
  assert.equal(shapes.blocked, null);
  const rod = async (time, side = "at") => (await shapes.prepare(time, { side }), shapes.curve("rod-line", time, side));
  const early = await rod(0.25);
  assert.deepEqual([early.status, early.epoch, early.ids, early.s, early.points], ["saved", "e0", ["p0", "p1"], [0, 1], [[0, 0.25, 0], [1, 0.25, 0]]]);
  const between = await rod(0.375);
  assert.deepEqual([between.status, between.epoch, between.points], ["interpolated", "e0", [[0, 0.375, 0], [1, 0.375, 0]]]);
  const limit = await rod(0.5, "before");
  assert.deepEqual([limit.status, limit.epoch, limit.ids, limit.points], ["saved", "e0", ["p0", "p1"], [[0, 0.5, 0], [1, 0.5, 0]]]);
  const changed = await rod(0.5);
  assert.deepEqual([changed.status, changed.epoch, changed.ids, changed.s, changed.points], ["saved", "e1", ["q0", "q1", "q2"], [0, 1, 2], [[0, 0, 0.5], [1, 0, 0.5], [2, 0, 0.5]]]);
  const late = await rod(0.875);
  assert.deepEqual([late.status, late.epoch, late.points], ["interpolated", "e1", [[0, 0, 0.875], [1, 0, 0.875], [2, 0, 0.875]]]);
  // The cap: at 1/4 s its one face, its three vertices at 5/4 of their places; at 1/2 s on the side `before` e0's
  // own, at 3/2; at 1/2 s e1's two faces and four vertices at 3/2; at 7/8 s at 15/8.
  const cap = async (time, side = "at") => (await shapes.prepare(time, { side }), shapes.surface("cap-surface", time, side));
  const one = await cap(0.25);
  assert.deepEqual([one.status, one.epoch, one.vertexCount, one.faceCount, Array.from(one.faceOffsets), Array.from(one.faceVertices), Array.from(one.vertices)], ["saved", "e0", 3, 1, [0, 3], [0, 1, 2], [0, 0, 0, 1.25, 0, 0, 0, 1.25, 0]]);
  const last = await cap(0.5, "before");
  assert.deepEqual([last.status, last.epoch, Array.from(last.vertices)], ["saved", "e0", [0, 0, 0, 1.5, 0, 0, 0, 1.5, 0]]);
  const two = await cap(0.5);
  assert.deepEqual([two.status, two.epoch, two.vertexCount, two.faceCount, Array.from(two.faceOffsets), Array.from(two.faceVertices), Array.from(two.vertices)], ["saved", "e1", 4, 2, [0, 3, 6], [0, 1, 2, 0, 2, 3], [0, 0, 0, 1.5, 0, 0, 1.5, 1.5, 0, 0, 1.5, 0]]);
  const grown = await cap(0.875);
  assert.deepEqual([grown.status, grown.epoch, Array.from(grown.vertices)], ["interpolated", "e1", [0, 0, 0, 1.875, 0, 0, 1.875, 1.875, 0, 0, 1.875, 0]]);
  // The values on it: on its face at 1/4 s, 2.5; at 1/2 s on the side `before` none (e0's row there, never handed in,
  // is the recorder's masked one); half way from 1/2 s to 3/4 s, f + 6.25 on each of e1's faces. On its vertices nothing
  // in e0, and from 1/2 s j + 5, held to 5/8 s.
  await shapes.prepare(0.25);
  const face = shapes.onSurface("cap-face", 0.25);
  assert.deepEqual([face.status, face.association, face.epoch, face.count, Array.from(face.values), Array.from(face.valid)], ["saved", "face", "e0", 1, [2.5], [1]]);
  assert.equal(shapes.onSurface("cap-vertex", 0.25).status, "unavailable");
  await shapes.prepare(0.5, { side: "before" });
  assert.equal(shapes.onSurface("cap-face", 0.5, "before").status, "unavailable");
  await shapes.prepare(0.625);
  const faces = shapes.onSurface("cap-face", 0.625), vertices = shapes.onSurface("cap-vertex", 0.625);
  assert.deepEqual([faces.status, faces.epoch, faces.count, Array.from(faces.values)], ["interpolated", "e1", 2, [6.25, 7.25]]);
  assert.deepEqual([vertices.status, vertices.association, vertices.epoch, vertices.count, Array.from(vertices.values)], ["held", "vertex", "e1", 4, [5, 6, 7, 8]]);
  // The run joined: the capabilities its members and its junction need, worked out by the recorder. Half way from 1/4 s to
  // 1/2 s, c1's members are 10.375 and 11.375, every cell's at once 0.375, 1.375, 10.375, 11.375, and the flow from c0 to
  // c1 is 1.25; on a sample, 1/2 s, 1.
  const joined = await (await openPackage(folderResolver(packed))).openRun("joined");
  assert.deepEqual([joined.blocked, joined.view.required_capabilities], [null, ["entity_quantity@1", "junctions@1", "quantity_members@1", "raw_binary@1"]]);
  await joined.prepare(0.375);
  const cell = joined.sample("amount", 0.375, "at", { entity: "c1" }), cells = joined.entitiesAt("amount", 0.375);
  assert.deepEqual([cell.status, cell.values, cell.members.map((member) => member.member_id), cells.width, Array.from(cells.values)], ["interpolated", [10.375, 11.375], ["m0", "m1"], 2, [0.375, 1.375, 10.375, 11.375]]);
  assert.deepEqual([joined.junction("j0"), joined.tracks.get("flow").directed, joined.sample("flow", 0.375).value], [{ id: "j0", from: "c0", to: "c1", intervals: [{ start_s: 0, end_s: null }] }, "from_to", 1.25]);
  await joined.prepare(0.5);
  assert.deepEqual([joined.sample("flow", 0.5).status, joined.sample("flow", 0.5).value, joined.sample("amount", 0.5, "at", { entity: "c0", member: "m1" }).value], ["saved", 1, 1.5]);
});

// ---------------------------------------------------------------- the engine's real run: Milestone 0's package

// The engine's first real run for the spatial replay (docs/spatial_replay_v2/MILESTONE_0.md): one free overdamped rotor
// under an outside torque, in two arms, recorded by the engine's recorder and committed byte for byte as its source
// package: since the promotion of revision 2.0 (D499) the lead's recording, from a clean frozen snapshot of the promotion
// head, in the place of the lane's checkout stand-in (tests/engine-packages/README.md, which names its revision and
// snapshot). Its numbers are the engine's. What it must read is derived here by hand from its
// manifest's parameters and the schedule its driver sets (validation/spatial_replay/m0_rotor.py), never read back from
// this reader:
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
// Confirmed against the engine's own arrays of these runs (their trajectory.npz, read with NumPy) for the lane's
// recordings before it, by the test's builder and again at its merge: the package's angle, work and heat are those
// arrays' bytes, its times are their accepted steps, and its speed their observed speed, with the row at each change
// moved to the later segment (tests/engine-packages/README.md). The lead's recording is held by the same rows, derived by
// hand, as those were.
// Its seconds: under one (0.7 to 1 s here: two packs and three validations of 74 KB; no world, no browser). Its reason: the
// first package of a real run, where every other package of this file holds invented numbers.
const M0 = path.join(ROOT, "tests", "engine-packages", "m0-free-rotor"); // the recording that stands there (its README)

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
    // Each chunk's least and most (revision 2.0, step 4), as the recorder wrote them and as the packager wrote them again:
    // the speed is the torque over the drag in each segment, its masked left-limit row not read (32, -32 and 0 rad/s at
    // the first drag, half that at twice it); the torque's schedule runs from -8 to 8; no array maps an entity axis.
    const speed = 8 / (run === "drag-1x" ? 0.25 : 0.5);
    for (const [root, file] of [[M0, "source_arrays.json"], [packed, "replay.json"]]) {
      const index = readJson(path.join(root, "runs", run, file)), scale = (id) => NAMES.range_keys.map((key) => index.arrays[id].chunks[0][key]);
      assert.deepEqual([0, 1, 2].map((k) => scale(`rotor-speed-value-s${k}`)).concat([scale("rotor-torque-value-s0"), scale("rotor-angle-value-s0"), scale("rotor-speed-validity-s0")]), [[speed, speed], [-speed, -speed], [0, 0], [-8, 8], [undefined, undefined], [undefined, undefined]]);
      assert.ok(Object.values(index.arrays).every((d) => !Object.hasOwn(d.index_maps, "entity")), `${root}: ${run}`);
    }
  }

  // The reader opens both runs: the engine's own numbers, with no word that they are invented, for development, not judged.
  const pkg = await openPackage(folderResolver(packed));
  assert.deepEqual([pkg.blocked, pkg.example, pkg.experiment.judgement.judged, pkg.experiment.status], [null, null, false, "Development run of spatial replay v2, Milestone 0: for development only, not judged"]);
  // What the package says of its arms (revision 2.0, step 2): its parameters, and a sweep over the drag, on which it opens.
  assert.deepEqual([pkg.manifest.parameters.map((item) => item.parameter_id), pkg.manifest.runs.map((run) => run.parameters.drag_pN_nm_s_per_rad)], [["drag_pN_nm_s_per_rad", "step_s", "end_s"], [0.25, 0.5]]);
  assert.deepEqual([pkg.opening.comparison.kind, pkg.opening.comparison.parameter_ids, pkg.opening.arms.map((arm) => arm.run_id), pkg.opening.run_id], ["sweep", ["drag_pN_nm_s_per_rad"], ["drag-1x", "drag-2x"], "drag-1x"]);
  const TORQUE = 8, PJ = 1e-9; // pN nm; the pJ in a pN nm
  const within = (found, wanted) => Math.abs(found - wanted) <= 1e-13 * Math.abs(wanted);
  for (const [id, drag] of [["drag-1x", 0.25], ["drag-2x", 0.5]]) {
    const run = await pkg.openRun(id), speed = TORQUE / drag, power = TORQUE * speed; // 32 or 16 rad/s; 256 or 128 pN nm a second
    assert.equal(run.blocked, null);
    assert.deepEqual([run.start, run.end, run.entities.get("rotor").type], [0, 3.5, "cells.rotor"]);
    // What models the rotor (revision 2.0, step 8): the model and the kind its sentence names, no law, and its drag as it
    // ran, the run's own parameter, with the manifest's unit.
    assert.deepEqual(run.physical().map((item) => [item.id, item.pieces, item.parameters.map((p) => [p.parameter_id, p.value, p.declaration?.unit])]), [["overdamped-rotor", [{ id: "cells.model.resolved_pump_tissue@3", role: "model" }, { id: "cells.kind.transporter@1", role: "kind" }], [["drag_pN_nm_s_per_rad", drag, "pN nm s/rad"]]]]);
    // It states no field (revision 2.0, step 3): its view's fields are there, and empty.
    assert.deepEqual([run.view.fields, run.fields.size], [[], 0]);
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
// Each example needs one of eight things of the recorder, read from its own text: nothing beyond tracks on entities
// (version 0.1.0); curves (it gives a domain: version 0.2.0); what revision 1.7 added (it gives a surface: version
// 0.3.0); or, of revision 2.0 on the lane's branch, a field given by a rule (it gives a Field), a field on a grid, an
// exchange, a population, or a body model. What this tree's recorder has is read from its source (`needs` and `has`
// below): curves where it has the class `Domain`, surfaces where the contract's module
// lists `surface` among its kinds of domain, fields where it has the class `Field`; and a body model (it gives
// body_models: revision 2.0's step 8) where the recorder reads a view's body_models. Which ran is held, by name, and on
// this branch that is every one: none is left out. Three things the guide tells a producer to look at are read by hand:
//   - the turning part's cut at 0.5 s, as set up (drag 0.25): the speed is 8 / 0.25 = 32 rad/s before it and
//     -4 / 0.25 = -16 after, saved after the change (`after`), so there is no speed just before it; the angle,
//     32 x 0.5 = 16 rad, is continuous (`same`) and is read on both sides; with twice the drag the speed is 16;
//   - the particle's heading, (1, 0, 0) while it moves and missing at 1 s, where it rests;
//   - the medium's level: 2 at the origin at 0.25 s, by the gradient, and none at x = 5, outside its box; at 0.5 s the
//     gradient's 2 just before and the step's 1 after it, the origin being before the plane x = 1; and the level each
//     body met: body A 2 at 0.25 s (x = 0), none just before 0.5 s (its saved row is the step's: `after`) and 3 at it
//     (x = 2, past the plane); body B none at 0.25 s, where it has left the box (x = 5).
//   - the rod drawn by a model (step 8): its model's bindings as handed in, and what models its parts, with the drag
//     as it ran, the run's own.
// Its reason: a guide whose examples no longer run misleads every producer who copies one. Its seconds: 6.8 s with
// all ten in the whole suite, the test files running side by side (the recorder ten times, the packager ten times, on
// packages of a few hundred bytes).
test("the producer's guide's examples run as printed: each records, packs, passes the reader's validator and opens", { skip: engineSkip }, async () => {
  const guide = readFileSync(path.join(ROOT, "docs", "spatial_replay_v2", "PRODUCER_GUIDE.md"), "utf8");
  const [shared, ...examples] = [...guide.matchAll(/^```python\n([\s\S]*?)^```$/gm)].map((found) => found[1]);
  assert.equal(examples.length, 10, "the guide prints a shared part and ten examples");
  const records = path.join(ROOT, "..", "src", "cells", "records");
  const kinds = /^DOMAIN_KINDS = \(([^)]*)\)/m.exec(readFileSync(path.join(records, "spatial_replay_contract.py"), "utf8"))?.[1] ?? "";
  const has = {
    entities: true,
    curves: /^class Domain\b/m.test(readFileSync(path.join(records, "spatial_replay.py"), "utf8")),
    surfaces: /"surface"/.test(kinds),
    fields: /^class Field\b/m.test(readFileSync(path.join(records, "spatial_replay.py"), "utf8")),
    grids: /^def field_track_written\b/m.test(readFileSync(path.join(records, "spatial_replay.py"), "utf8")),
    exchanges: /^class Exchange\b/m.test(readFileSync(path.join(records, "spatial_replay.py"), "utf8")),
    populations: /"population"/.test(kinds),
    bodies: /^VIEW_READ = \("body_models",\)/m.test(readFileSync(path.join(records, "spatial_replay.py"), "utf8")),
  };
  const needs = (example) => (/\bbody_models=/.test(example) ? "bodies" : /\brec\.Exchange\(/.test(example) ? "exchanges" : /\bgrid=\{/.test(example) ? "grids" : /\brec\.Field\(/.test(example) ? "fields" : /"kind": "population"/.test(example) ? "populations" : /"kind": "surface"/.test(example) ? "surfaces" : /\brec\.Domain\(/.test(example) ? "curves" : "entities");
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
  const NEEDS = { "turning-part-example": "entities", "moving-body-example": "entities", "growing-filament-example": "curves", "joined-cells-example": "surfaces", "medium-by-rule-example": "fields", "medium-on-grid-example": "grids", "exchange-example": "exchanges", "many-bodies-example": "populations", "sheet-tables-example": "populations", "rod-model-example": "bodies" };
  assert.deepEqual(needed, NEEDS, "what each of the guide's examples needs of the recorder");
  const names = Object.keys(NEEDS);
  assert.deepEqual([[...opened.keys()], left], [names, []], "every example of the guide records with this tree's recorder");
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
  // Its document of hints (revision 2.0, step 7): it opens on as-set just before the change, from the side.
  const hinted = await (await openPackage(folderResolver(path.join(folder, "packages", "turning-part-example")))).hint();
  assert.deepEqual([hinted.status, hinted.opening.run_id, hinted.opening.time_s, hinted.opening.side, hinted.opening.preset.preset_id, hinted.charts.map((chart) => chart.chart_id)], ["read", "as-set", 0.5, "before", "from-the-side", ["speed-and-setting", "turns"]]);
  // The bodies that take from a level open with the four additions to an opening (approved 10 December 2026), which its
  // one run gives whole: the level seen through, every body's exchange, A's trail among the bodies' and A's card.
  const taking = (await (await openPackage(folderResolver(path.join(folder, "packages", "exchange-example")))).hint()).opening;
  assert.deepEqual([taking.fields_drawn, taking.exchange, taking.trails_of, taking.select, taking.left], [[{ field_id: "level", drawn: ["volume"], said: [], left: [] }], { track_id: "uptake", entity_id: null, left: [] }, { entity_id: "body-a", left: [] }, { entity_id: "body-a", left: [] }, []]);
  // The particle's heading, by hand.
  const moving = opened.get("moving-body-example").get("moving");
  const heading = async (time) => {
    await moving.prepare(time);
    const found = moving.vector("particle-heading", time);
    return [found.status, found.value ? Array.from(found.value) : null];
  };
  assert.deepEqual([await heading(0.75), await heading(1)], [["saved", [1, 0, 0]], ["unavailable", null]]);
  // The level solved on a grid, by hand (1 + i + 0.5 j + 0.25 k + t in cell (i, j, k)): at the middle of cell (0, 0, 0)
  // 1.5 at 0.5 s, saved; 1.25 at 0.25 s, half way between 1 and 1.5; and no value in the cells along y = 2.
  const solved = opened.get("medium-on-grid-example").get("solved");
  for (const name of Object.keys(solved.store.index.resources)) await solved.store.read(name);
  const onGrid = (place, time) => {
    const found = solved.field("level", place, time);
    return [found.status, found.value ?? found.why];
  };
  assert.deepEqual([onGrid([0.5, 0.5, 0.5], 0.5), onGrid([0.5, 0.5, 0.5], 0.25), onGrid([0.5, 2.5, 0.5], 0.5)], [["saved", 1.5], ["interpolated", 1.25], ["unavailable", "not_present"]]);
  // The exchange, by hand: over (0, 1], two rows, body A took 0.5 and 0.25 from the cells 0 and 1 in each, 1.5 in all;
  // body B gave 0.25 to the cell 5 in each, -0.5; every body's cells, 0, 1 and 5, with 1, 0.5 and -0.5.
  const taken = opened.get("exchange-example").get("taken");
  await taken.prepareExchange("uptake", 0, 1);
  const moved = taken.exchangeCells("uptake", 0, 1), each = taken.exchangeTotals("uptake", 0, 1);
  assert.deepEqual([[...moved.cells], [...moved.amounts], each.bodies, [...each.totals], moved.positive], [[0, 1, 5], [1, 0.5, -0.5], ["body-a", "body-b"], [1.5, -0.5], "from_field"]);
  // The medium's level, by hand: the rule's own value at a place, read with no array, and the level each body met.
  const rising = opened.get("medium-by-rule-example").get("rising");
  const level = (place, time, side = "at") => {
    const found = rising.field("level", place, time, side);
    return [found.status, found.value ?? found.why];
  };
  assert.deepEqual([level([0, 0, 0], 0.25), level([5, 0, 0], 0.25), level([0, 0, 0], 0.5, "before"), level([0, 0, 0], 0.5)], [["stated", 2], ["unavailable", "outside_region"], ["stated", 2], ["stated", 1]]);
  const met = async (body, time, side) => {
    await rising.prepare(time, { side });
    const found = rising.sample("level-met", time, side, { entity: body });
    return [found.status, found.value ?? null];
  };
  assert.deepEqual([await met("body-a", 0.25, "at"), await met("body-a", 0.5, "before"), await met("body-a", 0.5, "at"), await met("body-b", 0.25, "at")], [["saved", 2], ["unavailable", null], ["saved", 3], ["unavailable", null]]);
  // The two thousand bodies, by hand: body n at (n/2 + 2t, 0, 0); body 3 born at 0.25 s; body 7 divided at 0.5 s into 2000
  // and 2001, from (4.5, 0, 0) along +y and -y; the pull on the followed 2000, 1 + t, from its birth.
  const many = opened.get("many-bodies-example").get("many");
  // Two thousand bodies are one declaration and one shape, and the view the recorder wrote lists none of them.
  const manyView = readFileSync(path.join(folder, "source", "many-bodies-example", "runs", "many", "view.json"));
  assert.deepEqual([many.view.entities.length, many.view.domains.length, many.view.representations.length, many.view.domains[0].epochs.map((epoch) => epoch.member_count), manyView.byteLength < 16384], [1, 1, 1, [2000, 2001], true], `the view is ${manyView.byteLength} bytes`);
  await many.prepare(0.75);
  const late = many.entitiesAt("places", 0.75), last = late.count - 1;
  assert.deepEqual([late.epoch, late.count, late.numbers[last], Array.from(late.values.subarray(3 * last, 3 * last + 3)), Array.from(late.values.subarray(9, 12)), late.valid.every((flag) => flag === 1)], ["e1", 2001, 2001, [4.5, -0.5, 0], [3, 0, 0], true]);
  const daughter = many.member("bodies:2000", 0.75);
  assert.deepEqual([daughter.parent, daughter.birth_s, many.sample("pull", 0.75, "at", { entity: "bodies:2000" }).value], ["bodies:7", 0.5, 1.75]);
  await many.prepare(0.125);
  const early = many.entitiesAt("places", 0.125);
  assert.deepEqual([early.epoch, early.count, early.valid[3], early.valid[7], many.sample("pull", 0.125, "at", { entity: "bodies:2000" }).status], ["e0", 2000, 0, 1, "unavailable"]);
  // The sheet stated as tables, by hand: face f is the cell cells:f; the wall walls:2 runs from cells:0 to cells:2; cell n
  // holds n + t; the mean recorded over the cells is 1.5 + t, a summary of the amounts.
  const tabled = opened.get("sheet-tables-example").get("tabled");
  await tabled.prepare(0.5);
  const sheet = tabled.surface("sheet-surface", 0.5), wall = tabled.member("walls:2", 0.5);
  assert.deepEqual([sheet.facePopulation, Array.from(sheet.faceNumbers), wall.from, wall.to, tabled.sample("amounts", 0.5, "at", { entity: "cells:3" }).value, tabled.sample("mean-amount", 0.5).value, tabled.tracks.get("mean-amount").summary.of_track_id], [{ population: "cells", epoch: "c0" }, [0, 1, 2, 3], "cells:0", "cells:2", 3.5, 2, "amounts"]);
  // The rod drawn by a model, by hand (revision 2.0, step 8): the model binds the rod and its two parts as handed in, each
  // part standing on its mount with its state, and three places, the cytoplasm of the body and the filaments and motors of
  // the parts; the parts' entry names a model and a law, and the drag as it ran, the run's own 0.25, with its unit.
  const swimming = opened.get("rod-model-example").get("swimming");
  const rodModel = swimming.bodyModel("rod"), parts = swimming.modelledEntry("parts-turning");
  assert.deepEqual([swimming.view.required_capabilities.includes("body_model@1"), rodModel.kind, rodModel.taxon, rodModel.turning.map((p) => [p.entity, p.frame, p.foot, p.state]), rodModel.places.map((p) => [p.track, p.place, p.of, p.display])], [true, "rod_bacterium", null, [["part-0", "part-0-frame", "mount", "turning-way"], ["part-1", "part-1-frame", "mount", "turning-way"]], [["level", "cytoplasm", "body", "level"], ["turning-way", "filament", "turning", "tint"], ["part-speed", "motor", "turning", "beads"]]]);
  assert.deepEqual([parts.label, parts.pieces.map((p) => p.role), parts.parameters.map((p) => [p.parameter_id, p.value, p.declaration.unit]), parts.reads, swimming.modelledBy("part-1").map((item) => [item.entry.id, item.entity])], ["The turning parts", ["model", "law"], [["drag", 0.25, "pN nm s/rad"]], { tracks: ["turning-way"], fields: [] }, [["invented", false], ["parts-turning", true]]]);
});

// ---------------------------------------------------------------- a field given on a grid (revision 2.0, step 6)
//
// The engine's evaluation of a grid (grid_value in src/cells/records/spatial_replay_contract.py) and the reader's
// (gridValue in src/spatial/fields.js) give the same 64 bits, or the same reason for none, at every place: compared as
// bits on three grids made here (cells with a present mask and a mask; nodes linear between them; nodes known at the
// nodes alone), at their faces, edges and nodes, a whole number of spacings out and one step past it, and 400 places of
// awkward numbers. A fault planted in either module's own source is caught by the plant named for it.
const GRID_VALUES = `
import json, struct, sys, types
path, old, new = sys.argv[1:4]
source = open(path, encoding="utf-8").read()
if old:
    assert source.count(old) == 1, f"the planted text stands {source.count(old)} times"
    source = source.replace(old, new)
module = types.ModuleType("contract")
exec(compile(source, path, "exec"), module.__dict__)
bits = lambda value: struct.pack(">d", value).hex()
read = lambda text: struct.unpack(">d", bytes.fromhex(text))[0]
data = json.load(sys.stdin)
out = []
for grid, values, valid, present, places in data:
    values = [read(value) for value in values]
    for place in places:
        value, why = module.grid_value(grid, values, valid, present, [read(n) for n in place])
        out.append([why, None if value is None else bits(value)])
print(json.dumps(out))
`;

/** Three grids made here, each with its values (awkward numbers), its masks, and the places it is asked at. */
function gridCases() {
  let seed = 7;
  const next = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
  const awkward = () => (next() - 0.5) * 10 ** Math.floor(next() * 6 - 3);
  const cases = [];
  const make = (grid, masks) => {
    const [nx, ny, nz] = grid.shape, count = nx * ny * nz, values = Array.from({ length: count }, awkward);
    const present = masks ? Array.from({ length: count }, (_, k) => (k % 7 === 3 ? 0 : 1)) : null, valid = masks ? Array.from({ length: count }, (_, k) => (k % 5 === 1 ? 0 : 1)) : null;
    const top = grid.values_at === "node" ? grid.shape.map((n) => n - 1) : grid.shape;
    const places = [];
    for (let k = 0; k < 400; k += 1) places.push([0, 1, 2].map((a) => grid.low[a] + (next() * (top[a] + 0.4) - 0.2) * grid.spacing[a]));
    // The faces, the edges, the nodes, and one step past the high face along each axis.
    for (const fx of [0, 0.5, 1]) for (const fy of [0, 0.5, 1]) for (const fz of [0, 0.5, 1]) places.push([fx, fy, fz].map((f, a) => grid.low[a] + f * top[a] * grid.spacing[a]));
    for (let a = 0; a < 3; a += 1) {
      const high = [0, 1, 2].map((b) => grid.low[b] + top[b] * grid.spacing[b] * 0.5);
      high[a] = grid.low[a] + top[a] * grid.spacing[a];
      places.push([...high], high.map((n, b) => (b === a ? n + Math.abs(n) * Number.EPSILON + Number.MIN_VALUE : n)));
    }
    cases.push([grid, values, valid, present, places]);
  };
  make({ shape: [5, 4, 3], low: [-12.5, 0.1, -3], spacing: [5, 0.3, 2.25], values_at: "cell" }, true);
  make({ shape: [4, 3, 3], low: [1e-3, -7, 0], spacing: [0.7, 3.5, 1.1], values_at: "node", between: "linear", basis: "Invented" }, false);
  make({ shape: [3, 1, 2], low: [0, 0, 0], spacing: [2, 2, 2], values_at: "node", between: "sample_only" }, false);
  return cases;
}

test("a grid's value at a place is the same 64 bits from the engine's evaluation and the reader's, and a planted fault in either is caught", async (t) => {
  const contract = path.join(ROOT, "..", "src", "cells", "records", "spatial_replay_contract.py"), module = path.join(ROOT, "src", "spatial", "fields.js");
  const cases = gridCases(), input = JSON.stringify(cases.map(([grid, values, valid, present, places]) => [grid, values.map(bitsOf), valid, present, places.map((place) => place.map(bitsOf))]));
  const engine = (old = "", replacement = "") => {
    const said = python(["-c", GRID_VALUES, contract, old, replacement], { input });
    assert.equal(said.status, 0, said.stderr);
    return JSON.parse(said.stdout);
  };
  const reader = (gridValue) => cases.flatMap(([grid, values, valid, present, places]) => places.map((place) => {
    const got = gridValue(grid, place, (z, y, x) => {
      const k = (z * grid.shape[1] + y) * grid.shape[0] + x;
      return { value: values[k], present: present ? present[k] : 1, valid: valid ? valid[k] : 1 };
    });
    return [got.why ?? null, "value" in got ? bitsOf(got.value) : null];
  }));
  let planted = 0;
  const readerWith = async (old, replacement) => {
    const source = readFileSync(module, "utf8");
    assert.equal(source.split(old).length, 2, `the planted text stands once: ${old}`);
    const copy = path.join(scratch, `fields-grid-planted-${(planted += 1)}.mjs`);
    writeFileSync(copy, source.replace(old, replacement).replace('from "./contract.js"', `from ${JSON.stringify(pathToFileURL(path.join(ROOT, "src", "spatial", "contract.js")).href)}`));
    return (await import(pathToFileURL(copy).href)).gridValue;
  };
  const { gridValue } = await import(pathToFileURL(module).href);
  const theirs = engine(), ours = reader(gridValue), asked = theirs.length;
  assert.equal(asked, cases.reduce((sum, item) => sum + item[4].length, 0));
  assert.deepEqual(ours, theirs);
  // Every way of having no value is met, and values both between nodes and in cells.
  const whys = new Set(theirs.map(([why]) => why));
  assert.deepEqual([...whys].sort(), [null, "between_nodes", "masked", "not_present", "outside_grid"].sort((a, b) => String(a).localeCompare(String(b))));
  assert.ok(theirs.filter(([why]) => why === null).length > 300, `${theirs.filter(([why]) => why === null).length} values`);
  // Each plant breaks the agreement it is named for.
  const plants = [
    ["the reader blends along z before x", "across(zs, () => across(ys, () => across(xs, () => got[n++].value)))", "across(xs, () => across(ys, () => across(zs, () => got[n++].value)))", "reader"],
    ["the reader rounds to the nearest cell", "axes.push([[Math.min(Math.floor(t), n - 1), null]]);", "axes.push([[Math.min(Math.round(t), n - 1), null]]);", "reader"],
    ["the reader's grid is open at its high face", "if (!(0 <= t && t <= top)) return { why: \"outside_grid\" };", "if (!(0 <= t && t < top)) return { why: \"outside_grid\" };", "reader"],
    ["the engine blends as b - u * (b - a)", "    return a + u * (b - a)", "    return b - (1 - u) * (b - a)", "engine"],
    ["the engine asks the mask before present", 'if present is not None and any(not present[k] for k in indices):\n        return None, "not_present"\n    if valid is not None and any(not valid[k] for k in indices):\n        return None, "masked"', 'if valid is not None and any(not valid[k] for k in indices):\n        return None, "masked"\n    if present is not None and any(not present[k] for k in indices):\n        return None, "not_present"', "engine"],
  ];
  for (const [name, old, replacement, side] of plants) {
    await t.test(name, async () => {
      const got = side === "reader" ? reader(await readerWith(old, replacement)) : engine(old, replacement);
      assert.notDeepEqual(got, theirs, `${name}: not caught`);
    });
  }
});

// The reader's call on a field given on a grid, and the calls a drawing needs, on the fixture field-grid (packed with
// bricks of 4 cells and levels of factors 2 and 4): numbers by hand from its rule (make_replay_fixtures.py, field_grid),
// each body's level met as the reader's own value at its place, a slice as one typed array, what it needs, a budget, and a
// coarser level. Its seconds: under one. Its reason: the reader's calls on a grid, which no other test reaches.
test("a field given on a grid: the reader's call by hand, each body met its value, and a slice read as one typed array within a budget", async () => {
  const pkg = await openPackage(folderResolver(path.join(play, "field-grid")));
  const solved = await pkg.openRun("solved"), switching = await pkg.openRun("switching");
  assert.deepEqual([solved.tracks.has("solved-level-samples"), [...solved.grids.keys()].sort()], [false, ["node-level", "solved-level"]]);
  // Nothing of a field is fetched before it is asked for; a value asked for first is loading. Its scale's ends are read
  // from the index alone: the least value read is cell (0, 0, 0) at 0 s, 1; the most cell (9, 4, 4) at 1 s (the cells
  // with i >= 8 and j >= 5 are not present), 1 + 0.9 + 0.04 + 0.004 + 0.25.
  const f32 = (i, j, k, t) => Math.fround(1 + 0.1 * i + 0.01 * j + 0.001 * k + 0.25 * t);
  const ends = solved.fieldRange("solved-level");
  assert.deepEqual([ends.low, ends.high, ends.chunks, solved.store.held().fetched], [f32(0, 0, 0, 0), f32(9, 4, 4, 1), 60, 0]);
  assert.deepEqual([solved.store.held().fetched, solved.field("solved-level", [-25, 0, -10], 0.25).status], [0, "loading"]);
  const center = (i, j, k) => [-50 + 10 * i + 5, -35 + 10 * j + 5, -25 + 10 * k + 5];
  // What a slice across z at k = 2 needs at 0.25 s, level 0: its bricks along z from 0 (the values', the mask's and the
  // present mask's), in resources; within a budget too small it is not read, and within the reader's it is.
  const slice = { low: [0, 0, 2], high: [10, 7, 3] };
  const need = solved.fieldNeeds("solved-level", 0.25, { box: slice });
  assert.ok(need.status === "loading" || (need.status === "grid" && need.bytes > 0), JSON.stringify(need));
  assert.deepEqual((await solved.prepareField("solved-level", 0.25, { box: slice, budget: 16 })).status, "over_budget");
  const read = await solved.prepareField("solved-level", 0.25, { box: slice });
  assert.equal(read.status, "read", JSON.stringify(read));
  const box = solved.fieldBox("solved-level", 0.25, { box: slice });
  assert.deepEqual([box.status, box.size, box.low, box.values.length, box.level], ["saved", [10, 7, 1], [0, 0, 2], 70, 1]);
  for (let j = 0; j < 7; j += 1) {
    for (let i = 0; i < 10; i += 1) {
      const n = j * 10 + i, here = solved.field("solved-level", center(i, j, 2), 0.25);
      const gone = i >= 8 && j >= 5;
      assert.deepEqual([box.valid[n], gone ? null : box.values[n]], [gone ? 0 : 1, gone ? null : f32(i, j, 2, 0.25)], `cell ${i}, ${j}`);
      assert.deepEqual(gone ? [here.status, here.why] : [here.status, here.value, here.form, here.cells], gone ? ["unavailable", "not_present"] : ["saved", f32(i, j, 2, 0.25), "grid", [[2, j, i]]]);
    }
  }
  // Everything read, by hand: between two saved times the blend; the missing cell (5, 3, 2) at 0.5 s and beside it; the
  // grid's high face, which holds the last cell; outside it; a node's own value; the blend between nodes; a held node.
  for (const name of Object.keys(solved.store.index.resources)) await solved.store.read(name);
  for (const name of Object.keys(switching.store.index.resources)) await switching.store.read(name);
  const value = (run, id, place, time, options) => {
    const got = run.field(id, place, time, "at", options);
    return got.status === "unavailable" ? got.why : [got.status, got.value];
  };
  assert.deepEqual(value(solved, "solved-level", center(2, 3, 1), 0.375), ["interpolated", f32(2, 3, 1, 0.25) + 0.5 * (f32(2, 3, 1, 0.5) - f32(2, 3, 1, 0.25))]);
  assert.deepEqual([0.5, 0.375, 0.625, 0.75].map((time) => value(solved, "solved-level", center(5, 3, 2), time)), ["masked", "masked", "masked", ["saved", f32(5, 3, 2, 0.75)]]);
  assert.deepEqual([value(solved, "solved-level", [50, -35, -25], 0), value(solved, "solved-level", [50.000001, 0, 0], 0)], [["saved", f32(9, 0, 0, 0)], "outside_grid"]);
  assert.deepEqual([value(solved, "node-level", [-20, -10, 0], 0, { member: 1 }), value(solved, "node-level", [-30, -10, -20], 0), value(solved, "node-level", [-20, -10, 0], 0.375)], [["saved", 100], ["saved", 0.5], ["held", 3]]);
  // A rule until 0.5 s, then the grid: the reader's one call answers both ways.
  assert.deepEqual([switching.field("level", [-5, -5, -5], 0.25).form, value(switching, "level", [-5, -5, -5], 0.5)], ["uniform", ["saved", 2 + 0.5 + 0.25 - 0 + 0]]);
  // Each body's level met is the reader's own value at its place, to the bit, or missing where the reader has none.
  for (const run of [solved, switching]) {
    const field = run === solved ? "solved-level" : "level", bodies = run.tracks.get("level-met").entities;
    for (const time of Array.from({ length: 9 }, (_, n) => n / 8)) {
      for (const [k] of bodies.entries()) {
        const met = run.sample("level-met", time, "at", { entity: k }), place = run.evaluate("places", time, "at", { entity: k }).values.value;
        const found = run.field(field, place, time);
        assert.deepEqual(met.status === "saved" ? bitsOf(met.value) : met.status, "value" in found ? bitsOf(found.value) : "unavailable", `${run.id}, body ${k} at ${time}`);
      }
    }
  }
  // The coarsest level of a time is one brick: a picture at a distance; level 1 is the packager's mean of 8 fine cells.
  const coarse = solved.fieldBox("solved-level", 0, { level: 2 }), half = solved.fieldBox("solved-level", 0, { level: 1, box: { low: [0, 0, 0], high: [1, 1, 1] } });
  let total = 0;
  for (let k = 0; k < 2; k += 1) for (let j = 0; j < 2; j += 1) for (let i = 0; i < 2; i += 1) total += f32(i, j, k, 0);
  assert.deepEqual([coarse.size, coarse.level, half.level, half.values[0]], [[3, 2, 2], 4, 2, Math.fround(total / 8)]);
  assert.equal(solved.fieldNeeds("solved-level", 0, { level: 2 }).resources.length, 1);
  solved.releaseField("solved-level");
  assert.equal(solved.store.budget, 64 << 20);
  // A field's reading and a seek of the run's own, asked together, the first not awaited: neither cancels the other.
  const again = await (await openPackage(folderResolver(path.join(play, "field-grid")))).openRun("solved");
  const [prepared, sought] = await Promise.all([again.prepareField("solved-level", 0.5), again.prepare(0.5), again.prepare(0.75)]);
  const whole = again.fieldBox("solved-level", 0.5);
  assert.deepEqual([prepared.status, sought.seek > 0, whole.status, whole.values.length, whole.valid.reduce((sum, flag) => sum + flag, 0)], ["read", true, "saved", 350, 350 - 2 * 2 * 5 - 1]); // not present: i 8 and 9, j 5 and 6; missing: (5, 3, 2)
});

// ---------------------------------------------------------------- an exchange, read (revision 2.0, step 6)

test("an exchange is read over a stretch of time as typed arrays: each cell's sum, each body's total, as written down by hand", async () => {
  // Its seconds: about 0.3 (the fixture field-exchange opened twice and one copy of it checked by both validators). Its
  // reason: the reader's exchange (exchange_reader.js), which no other test reaches. By hand, from the maker's words:
  // body-2 at (-20, -10, 0) is in the cell (3, 2, 2), 3 + 10 (2 + 7 2) = 163, and takes 0.5 and 0.25 there in two slots
  // and 0.125 from the cell below, 93, each row after the first: over (0, 1], eight rows, 6 and 1; over (0.5, 1], four,
  // 3 and 0.5. Each body's total over (0, 1]: body-0 0.125 from each cell of its block every 1/32 s, 0.125 8 4 8 = 32;
  // body-1 gives 0.25 to each of its block's 8 cells each row, -16; body-2 7; body-3, born at 0.375 s, its rows from 0.5
  // s, five, 0.875 each, 4.375; body-4, retired at 0.625 s, its rows to 0.5 s, four, 3.5; each part of the pair 0.25 8 = 2.
  const taken = await open("field-exchange", "taken");
  assert.equal(taken.exchangeCells("level-exchange", 0, 1).status, "loading"); // nothing is read until it is prepared
  assert.equal((await taken.prepareExchange("level-exchange", 0, 1)).status, "read");
  const two = taken.exchangeCells("level-exchange", 0, 1, { entity: "body-2" }), late = taken.exchangeCells("level-exchange", 0.5, 1, { entity: "body-2" });
  assert.deepEqual([two.status, two.cells instanceof Uint32Array, two.amounts instanceof Float64Array, [...two.cells], [...two.amounts], two.positive, two.unit, two.epoch_id, two.rows], ["summed", true, true, [93, 163], [1, 6], "from_field", "amol", "g0", 8]);
  assert.deepEqual([[...late.cells], [...late.amounts], late.rows], [[93, 163], [0.5, 3], 4]);
  const totals = taken.exchangeTotals("level-exchange", 0, 1);
  assert.deepEqual([totals.bodies, [...totals.totals]], [["body-0", "body-1", "body-2", "body-3", "body-4", "pair-front", "pair-back"], [32, -16, 7, 4.375, 3.5, 2, 2]]);
  assert.equal(taken.exchangeTotals("level-exchange", 0, 1, { entity: "body-3" }).total, 4.375);
  // Every body at once: the cells in increasing order, each once, their sums adding to the bodies' totals.
  const all = taken.exchangeCells("level-exchange", 0, 1);
  assert.deepEqual([all.cells.every((cell, k) => k === 0 || all.cells[k - 1] < cell), all.amounts.reduce((sum, amount) => sum + amount, 0)], [true, 34.875]);
  // Two bodies on one cell in one row (the lead, 9 December 2026): over (0.5, 0.625], one row, body-0 at x = -45 + 90 t
  // has the cell (6, 4, 2), 186, in its block at three of its four steps, 0.375 taken, and body-1 gives it 0.25. Every
  // body's answer adds the two, 0.125; each body's stays its own.
  const onCell = (entity) => {
    const found = taken.exchangeCells("level-exchange", 0.5, 0.625, entity ? { entity } : {});
    return [found.rows, found.amounts[found.cells.indexOf(186)]];
  };
  assert.deepEqual([onCell(null), onCell("body-0"), onCell("body-1")], [[1, 0.125], [1, 0.375], [1, -0.25]]);
  // A field that lists members: one member's amounts. body-0 gives 0.25 of m0 and 0.5 of m1 to each of the 8 nodes of
  // its block each row after the first, to the field (positive to_field): 16 and 32.
  await taken.prepareExchange("two-levels-exchange", 0, 1);
  assert.deepEqual([0, "m1"].map((member) => taken.exchangeTotals("two-levels-exchange", 0, 1, { entity: "body-0", member }).total), [16, 32]);
  assert.deepEqual([taken.exchangeTotals("two-levels-exchange", 0, 1, { member: "m9" }).why, taken.exchangeCells("nowhere", 0, 1).why], ["no_member", "no_exchange"]);
  // A population's members: member n takes 0.1 (n + 1) each row it lives after its segment's first, read from its
  // epoch's table: 0 and 2 all eight rows, 1 the four of q0, 3 the four of q1; the cell of member 2 at (5, 10, -5), 10.
  const crowd = await open("field-exchange", "crowd");
  await crowd.prepareExchange("swarm-exchange", 0, 1);
  const members = crowd.exchangeTotals("swarm-exchange", 0, 1), two2 = crowd.exchangeCells("swarm-exchange", 0, 1, { entity: "swarm:2" });
  assert.deepEqual([[...members.bodies], [...members.totals].map((total) => Math.round(total * 1e12) / 1e12)], [[0, 1, 2, 3], [0.8, 0.8, 2.4, 1.6]]);
  assert.deepEqual([[...two2.cells], Math.round(two2.amounts[0] * 1e12) / 1e12], [[10], 2.4]);
  // A row whose mask is 0 says nothing of its body, whatever its slots hold: body-3's row at 1/8 s given 9 on the cell
  // (8, 5, 1), 58, where the medium is not. Both validators pass it, and the reader reads nothing of it.
  const quiet = path.join(scratch, "exchange-masked");
  cpSync(path.join(play, "field-exchange"), quiet, { recursive: true });
  breaker(quiet, "taken").array("level-exchange-cell-s0", (c) => (c[(1 * 7 + 3) * 12] = 58));
  breaker(quiet, "taken").array("level-exchange-amount-s0", (a) => (a[(1 * 7 + 3) * 12] = 9));
  restamp(quiet);
  const tools = JSON.parse(tool("check_replay_package.py", "--json", quiet).stdout), reader = await checkPackage(folderResolver(quiet));
  assert.deepEqual([tools.readable, reader.readable, reader.problems], [true, true, []]);
  const masked = await (await openPackage(folderResolver(quiet))).openRun("taken");
  await masked.prepareExchange("level-exchange", 0, 1);
  const three = masked.exchangeCells("level-exchange", 0, 1, { entity: "body-3" });
  assert.deepEqual([[...three.cells], [...three.amounts]], [[113, 183], [0.625, 3.75]]);
});

test("a body's model and what models a part, as the reader keeps them: a binding, a part's entries and numbers, the source, and two models paired", async () => {
  // Its seconds: 0.15 in the whole suite (three runs opened). Its reason: the reader's calls of revision 2.0's step 8
  // (modelled.js), which no other test reaches. By hand from the makers' words: the moving rod's model binds rod-0 and
  // its five parts as flagella standing on their mounts, rod-level on the envelope and part-state on the filaments.
  // What the view works out of the same runs (the convention's guesses, src/bodies/binding.js; the card's calls and its
  // words of a source, src/lenses/spatial_modelled.js) is held to these answers in
  // tests/spatial_replay_view_parity.test.mjs: the view is not laid out in the tree main's gate runs this file in.
  const rod = await open("moving-rod", "rates-1");
  const model = rod.bodyModel("rod-0"), parts = [0, 1, 2, 3, 4].map((k) => `part-${k}`);
  assert.deepEqual([model.kind, model.taxon, model.pose, model.shape, model.turning.map((part) => [part.entity, part.frame, part.role, part.leaves, part.foot, part.state]), model.places], ["rod_bacterium", null, { frame: "rod-frame" }, { representation: "rod-shape", standsFor: "cell_membrane" }, parts.map((part) => [part, `${part}-frame`, "flagellum", "+axis", "mount", "part-state"]), [{ track: "rod-level", place: "envelope", of: "body", display: "tint" }, { track: "part-state", place: "filament", of: "turning", display: "tint" }]]);
  assert.deepEqual([rod.bodyModel("part-0"), rod.bodyModels().length, rod.entitiesOfType("example.turning_part")], [null, 1, parts]);
  // What models a part: the driven shaft's rule names its pieces and its numbers as it ran, each with its declaration;
  // its run-wide entry, the drive, reads the angle and sets the torque the rule reads.
  const shaft = await open("driven-shaft", "drag-1");
  const rule = shaft.modelledEntry("speed-rule"), drive = shaft.modelledEntry("invented");
  assert.deepEqual([rule.pieces, rule.parameters.map((item) => [item.parameter_id, item.value, item.declaration?.unit]), rule.reads, rule.sets], [[{ id: "example.model.driven_shaft@1", role: "model" }, { id: "example.law.linearDrag@2", role: "law" }], [["drag_pN_nm_s_per_rad", 1, "pN nm s/rad"], ["torque_pN_nm", 64, "pN nm"]], { tracks: ["shaft-torque"], fields: [] }, { tracks: ["shaft-speed", "shaft-heat"], event_kinds: [] }]);
  assert.deepEqual([drive.label, drive.reads.tracks, drive.sets, shaft.physical().map((item) => item.id), shaft.modelledEntry("nothing")], ["The invented drive", ["shaft-phase"], { tracks: ["shaft-torque", "shaft-work"], event_kinds: ["example.torque_set"] }, ["invented", "speed-rule"], null]);
  assert.deepEqual(shaft.modelledBy("shaft-0").map((item) => [item.entry.id, item.run, item.entity, item.tracks, item.shapes]), [["invented", true, false, [], []], ["speed-rule", false, false, ["shaft-speed", "shaft-work", "shaft-heat"], []]]);
  assert.deepEqual([shaft.modelledBy("body-0").map((item) => item.entry.id), shaft.parameterOf("torque_pN_nm")?.label], [["invented"], "The size of the torque set"]);
  // The source: the fixtures' package names none of the recorder's three forms; a snapshot's, a checkout's and a
  // producer's, set in a copy, are answered by their fields, and anything else is passed over.
  const pkg = await openPackage(folderResolver(path.join(play, "driven-shaft")));
  const sourced = (source) => Object.assign(Object.create(Object.getPrototypeOf(pkg)), pkg, { manifest: { ...pkg.manifest, provenance: { source } } }).source();
  const sha = "0".repeat(64), revision = "a".repeat(40);
  assert.deepEqual([pkg.source(), sourced({ frozen_snapshot: false, says: "A checkout." }), sourced({ frozen_snapshot: true, git_revision: revision, clean: true, patch_sha256: sha, snapshot_manifest_sha256: sha, snapshot_name: "one" }).form, sourced({ engine: false, name: "a tool", revision: "1", clean: false, says: "Made elsewhere." }).name, sourced({ frozen_snapshot: true })], [null, { form: "checkout", says: "A checkout." }, "snapshot", "a tool", null]);
  // Two models paired: the comparison two-models pairs the entries of one id of its two cases' first runs (as-set-0 and
  // with-inertia), and says which only one run has.
  const compared = await openPackage(folderResolver(path.join(play, "comparisons")));
  const pairs = await compared.modelPairs("two-models");
  assert.deepEqual([pairs.runs, pairs.paired.map((item) => [item.id, item.a.pieces?.[0]?.id ?? null, item.b.pieces?.[0]?.id ?? null]), pairs.only.map((item) => [item.id, item.run])], [["as-set-0", "with-inertia"], [["invented", null, null], ["shaft-model", "example.model.shaft@1", "example.model.shaft_with_inertia@1"]], [["inertia", "b"]]]);
  assert.equal(await compared.modelPairs("held-against-changed"), null);
  // The two cases named, the other way round: the entry only the run with inertia has is the first run's; a case named
  // twice, or one not of the comparison, has no pairing.
  const [first, second] = compared.manifest.comparisons.find((item) => item.comparison_id === "two-models").cases;
  const turned = await compared.modelPairs("two-models", [second, first]);
  assert.deepEqual([turned.cases, turned.runs, turned.only.map((item) => [item.id, item.run]), await compared.modelPairs("two-models", [first, first]), await compared.modelPairs("two-models", [first, "nothing"])], [[second, first], ["with-inertia", "as-set-0"], [["inertia", "a"]], null, null]);
});

test("many bodies read without waste (the scale round): every frame in the world at once, the same 64 bits as frame(); every phase at once as sample() reads it; nothing made for a frame", async () => {
  // Its seconds: about 1 (two runs, 33 times on both sides). Its reason: the reader's typed calls for many bodies, which
  // the view's builder draws 32 bodies of five turning parts with. framesAt composes each frame once along its parents,
  // each parent's world used by its children; it is held bit for bit to frame(), which composes each frame alone.
  const bits = (x) => new BigUint64Array(new Float64Array([x]).buffer)[0];
  for (const [name, runId] of [["moving-rod", "rates-1"], ["bodies-in-medium", "swimming"]]) {
    const run = await open(name, runId);
    let compared = 0;
    for (let k = 0; k <= 32; k += 1) {
      const time = run.start + ((run.end - run.start) * k) / 32;
      for (const side of ["at", "before"]) {
        await run.prepare(time, { side });
        const typed = run.framesAt(time, side);
        for (const [n, id] of typed.ids.entries()) {
          const one = run.frame(id, time, side);
          assert.equal(Boolean(typed.valid[n]), one.available, `${name} ${id} at ${time} (${side})`);
          if (!one.available) continue;
          for (let c = 0; c < 3; c += 1) assert.equal(bits(typed.positions[3 * n + c]), bits(one.position[c]), `${name} ${id}`);
          for (let c = 0; c < 4; c += 1) assert.equal(bits(typed.orientations[4 * n + c]), bits(one.orientation[c]), `${name} ${id}`);
          compared += 1;
        }
        // Every phase track's every entity at once, as sample() reads each.
        const phases = run.phasesAt(time, side);
        for (const [m, id] of phases.ids.entries()) {
          for (let n = phases.starts[m]; n < phases.starts[m + 1]; n += 1) {
            const one = run.sample(id, time, side, { entity: n - phases.starts[m] });
            assert.deepEqual([Boolean(phases.valid[n]), phases.valid[n] ? phases.values[n] : null], [one.status !== "unavailable" && one.status !== "loading", one.value ?? null], `${name} ${id}`);
          }
        }
      }
    }
    assert.ok(compared > (name === "moving-rod" ? 300 : 10000), `${name}: ${compared}`);
    // The run's own buffers at every call, and the ids, the same list; or the caller's own arrays where given. Nothing
    // in the answer grows with the frames but those typed arrays.
    const once = run.framesAt(run.start), again = run.framesAt(run.end);
    assert.deepEqual([once.positions === again.positions, once.orientations === again.orientations, once.valid === again.valid, once.ids === again.ids, Object.keys(once).sort()], [true, true, true, true, ["count", "ids", "orientations", "positions", "status", "valid"]]);
    const mine = { positions: new Float64Array(3 * once.count), orientations: new Float64Array(4 * once.count), valid: new Uint8Array(once.count) };
    const written = run.framesAt(run.start, "at", mine);
    assert.deepEqual([written.positions === mine.positions, written.orientations === mine.orientations, written.valid === mine.valid], [true, true, true]);
    assert.deepEqual([run.phasesAt(run.start).values === run.phasesAt(run.end).values, run.phasesAt(run.start).ids === run.phasesAt(run.end).ids], [true, true]);
  }
  // The frames a caller wants (the polish round: a picture of the run's own shapes on its bodies alone): only those, and
  // what they hang from, read and composed, bit for bit frame(); every other frame not given. Counted by the reader's own
  // calls inside one call: every frame reads the pose track once and each of the 160 parts' phase tracks once; the 32
  // bodies' frames, the pose track alone.
  const medium = await open("bodies-in-medium", "swimming"), bodyFrames = medium.view.entities.filter((entity) => entity.type === "example.body").map((entity) => entity.frame_id);
  const calls = { posesAt: 0, entitiesAt: 0 };
  for (const name of Object.keys(calls)) {
    const own = medium[name].bind(medium);
    medium[name] = (...args) => ((calls[name] += 1), own(...args));
  }
  const counts = [];
  for (const k of [3, 17, 29]) {
    const time = medium.start + ((medium.end - medium.start) * k) / 32;
    await medium.prepare(time);
    for (const frames of [null, bodyFrames]) {
      calls.posesAt = calls.entitiesAt = 0;
      const typed = medium.framesAt(time, "at", { frames });
      counts.push([calls.posesAt, calls.entitiesAt]);
      for (const [n, id] of typed.ids.entries()) {
        if (frames && !bodyFrames.includes(id)) {
          assert.equal(typed.valid[n], 0, id);
          continue;
        }
        const one = medium.frame(id, time, "at");
        assert.equal(Boolean(typed.valid[n]), one.available, id);
        for (let c = 0; c < 3 && one.available; c += 1) assert.equal(bits(typed.positions[3 * n + c]), bits(one.position[c]), id);
        for (let c = 0; c < 4 && one.available; c += 1) assert.equal(bits(typed.orientations[4 * n + c]), bits(one.orientation[c]), id);
      }
    }
  }
  assert.deepEqual([bodyFrames.length, counts], [32, Array(3).fill([[1, 160], [1, 0]]).flat()]);
  // Nothing read yet: loading, with what it needs.
  const fresh = await open("moving-rod", "rates-1"), needs = new Set();
  assert.deepEqual([fresh.framesAt(0.5, "at", { needs }).status, needs.size > 0], ["loading", true]);
});

test("an exchange's totals tell a row masked from a row that moved nothing: the rows read of each body, beside its total", async () => {
  // Its seconds: under one. Its reason: the view's chart of a body's rows drew both at 0. Each body's rows read over a
  // stretch, counted here again from the arrays themselves (its mask's 1s in the rows the stretch holds), is the answer's
  // `read`; a body asked for alone gives `rows_read`.
  const taken = await open("field-exchange", "taken");
  await taken.prepareExchange("level-exchange", 0, 1);
  const track = taken.view.tracks.find((item) => item.track_id === "level-exchange"), bodies = track.entity_ids;
  const counted = new Array(bodies.length).fill(0);
  for (const entry of track.segments) {
    const segment = taken.streams.get(track.stream_id).segments.find((one) => one.id === entry.segment_id);
    const times = taken.store.chunk(segment.timeId, 0), mask = taken.store.descriptor(entry.arrays.validity);
    for (let row = 0; row < times.length; row += 1) {
      if (!(times[row] > 0 && times[row] <= 1)) continue;
      const at = taken.store.row(entry.arrays.validity, row);
      for (let k = 0; k < bodies.length; k += 1) counted[k] += at.values[at.offset + k];
    }
    assert.equal(mask.dtype, "uint8");
  }
  const totals = taken.exchangeTotals("level-exchange", 0, 1);
  assert.deepEqual([totals.read instanceof Uint32Array, [...totals.read], [...totals.totals]], [true, counted, [32, -16, 7, 4.375, 3.5, 2, 2]]);
  assert.equal(taken.exchangeTotals("level-exchange", 0, 1, { entity: "body-3" }).rows_read, counted[3]);
  // A stretch with no row read of a body: its total 0 and none read (masked, nothing said), never a 0 that moved nothing.
  const early = taken.exchangeTotals("level-exchange", 0, 0.125);
  for (const [k, total] of [...early.totals].entries()) if (early.read[k] === 0) assert.equal(total, 0);
});

test("the whole check, paced (the scale round): the same verdict, the page given back between its steps, each row of a field held, and stopped by a signal", async () => {
  // Its seconds: about 1 (field-grid and bodies-in-medium checked twelve times each; 0.9 s in the whole suite). Its
  // reason: the reader's check of a field a row at a time, run as a page would run it, which no other test reaches with
  // a slice; and since the polish round, what a page asks of it: the rows it looks at first, its budget kept, a data file
  // let go read again, each data file read once.
  for (const name of ["field-grid", "bodies-in-medium"]) {
    const folder = path.join(play, name);
    let pauses = 0;
    const plain = await checkPackage(folderResolver(folder));
    const paced = await checkPackage(folderResolver(folder), { slice: 0, pause: async () => (pauses += 1) });
    assert.deepEqual([paced, plain.readable], [plain, true]);
    assert.ok(pauses > 10, `${name}: ${pauses}`);
    const run = await open(name, name === "field-grid" ? "solved" : "swimming");
    const told = [];
    await run.verify({ slice: 0, pause: async () => {}, onProgress: (step) => told.push(step.done) });
    const rows = run.read.grids.entries.reduce((sum, item) => sum + run.store.descriptor(item.arrays.value).shape[0], 0);
    assert.deepEqual([run.check.state, [...run.check.held.values()].reduce((sum, held) => sum + held.size, 0), told.length > 0, told.every((n, k) => k === 0 || n >= told[k - 1])], ["sound", rows, true, true]);
    // Before its check a run's field rows are not held; while it runs, only those it has reached; once sound, every one.
    const field = run.read.grids.entries[0].field, before = await open(name, name === "field-grid" ? "solved" : "swimming");
    assert.deepEqual([before.fieldRowsHeld(field, before.start), run.fieldRowsHeld(field, run.start)], [false, true]);
    let midway = null;
    const watched = await open(name, name === "field-grid" ? "solved" : "swimming");
    await watched.verify({ slice: 0, pause: async () => {
      if (midway === null && watched.check.held.size) midway = [watched.check.state, watched.fieldRowsHeld(field, watched.end)];
    } });
    assert.deepEqual(midway, ["checking", false]);
    // A run is refused from the moment its check finds a field's row failing, before the words are said once the field's
    // rows are all read: a level's value made wrong in a copy (its data file and its digest written anew), and the state
    // and the problems seen at each pause.
    if (name === "field-grid") {
      const copy = path.join(scratch, "refused-at-once", name);
      cpSync(folder, copy, { recursive: true });
      const index = JSON.parse(readFileSync(path.join(copy, "runs", "solved", "replay.json"), "utf8"));
      const level = Object.entries(index.arrays).find(([id]) => /-l2$/.test(id))[1], chunk = level.chunks[0];
      const file = path.join(copy, "runs", "solved", chunk.resource), bytes = readFileSync(file);
      bytes.writeFloatLE(bytes.readFloatLE(chunk.byte_offset) + 0.5, chunk.byte_offset);
      writeFileSync(file, bytes);
      index.resources[chunk.resource].sha256 = createHash("sha256").update(bytes).digest("hex");
      const indexText = `${JSON.stringify(index, null, 1)}\n`;
      writeFileSync(path.join(copy, "runs", "solved", "replay.json"), indexText);
      const manifest = JSON.parse(readFileSync(path.join(copy, "experiment_package.json"), "utf8"));
      for (const entry of manifest.runs) if (entry.documents?.["runs/solved/replay.json"]) entry.documents["runs/solved/replay.json"] = { byte_length: Buffer.byteLength(indexText), sha256: createHash("sha256").update(indexText).digest("hex") };
      writeFileSync(path.join(copy, "experiment_package.json"), `${JSON.stringify(manifest, null, 1)}\n`);
      const opened = await (await openPackage(folderResolver(copy))).openRun("solved"), seen = new Set();
      await opened.verify({ slice: 0, pause: async () => seen.add(`${opened.check.state} ${opened.problems.length}`) });
      assert.deepEqual([opened.check.state, opened.problems.map((problem) => problem.code), opened.fieldRowsHeld(field, opened.start)], ["refused", ["field.level"], false]);
      assert.ok(seen.has("checking 0") && seen.has("refused 0"), [...seen].join(", "));
      // A page asking for rows first, and whether they are held, at every pause, on a run whose field's saved times are not
      // as its index says (a chunk's time_min_s made 1.5 in a copy: chunk.time): the plain check's problems, in its words
      // and order, and nothing thrown (the polish round's sweep found the asking calls throwing it, the check stopped).
      const timed = path.join(scratch, "asked-on-wrong-times", name);
      cpSync(folder, timed, { recursive: true });
      const timedIndex = JSON.parse(readFileSync(path.join(timed, "runs", "solved", "replay.json"), "utf8"));
      timedIndex.arrays["medium-steps-time-s0"].chunks[0].time_min_s = 1.5;
      const timedText = `${JSON.stringify(timedIndex, null, 1)}\n`;
      writeFileSync(path.join(timed, "runs", "solved", "replay.json"), timedText);
      const timedManifest = JSON.parse(readFileSync(path.join(timed, "experiment_package.json"), "utf8"));
      for (const entry of timedManifest.runs) if (entry.documents?.["runs/solved/replay.json"]) entry.documents["runs/solved/replay.json"] = { byte_length: Buffer.byteLength(timedText), sha256: createHash("sha256").update(timedText).digest("hex") };
      writeFileSync(path.join(timed, "experiment_package.json"), `${JSON.stringify(timedManifest, null, 1)}\n`);
      const timedPlain = await checkPackage(folderResolver(timed)), asked = await (await openPackage(folderResolver(timed))).openRun("solved");
      asked.fieldRowsFirst({ fieldId: field, time: asked.end });
      await asked.verify({ slice: 0, pause: async () => {
        asked.fieldRowsHeld(field, asked.end);
        asked.fieldRowsFirst({ fieldId: field, time: asked.end });
      } });
      const words = (problems) => problems.map((problem) => [problem.code, problem.says]);
      assert.deepEqual([timedPlain.problems.map((problem) => problem.code), asked.check.state, words(asked.problems)], [["chunk.time"], "refused", words(timedPlain.problems)]);
    }
    // The polish round: each data file is read once by the check (those of fields' rows with their rows), a row's files
    // let go once no row left needs them. One that is not a field's rows let go all the same while the check reads on (a
    // page let go of it, at the first pause) is read again before the arrays in it are read: as at first, the same
    // verdict, once read again; no longer as its index says (each data file given with one byte changed from its second
    // read on), said where it is read again, as the tools' validator says it, and the run refused, none of its rows held.
    const runId = name === "field-grid" ? "solved" : "swimming";
    for (const change of [false, true]) {
      const reads = new Map(), resolver = folderResolver(folder), readFirst = resolver.read.bind(resolver);
      resolver.read = async (file, options) => {
        const raw = await readFirst(file, options);
        reads.set(file, (reads.get(file) ?? 0) + 1);
        if (!change || reads.get(file) < 2 || !file.endsWith(".bin")) return raw;
        const bytes = new Uint8Array(raw.slice(0));
        bytes[0] ^= 1;
        return bytes.buffer;
      };
      const reread = await (await openPackage(resolver)).openRun(runId);
      const rows = new Set([...reread.read.grids.entries].flatMap((item) => [item.arrays.value, item.arrays.validity, ...item.levels.flatMap((level) => [level.value, level.validity])]).filter(Boolean).flatMap((id) => reread.store.descriptor(id).chunks.map((chunk) => chunk.resource)));
      const other = Object.keys(reread.store.index.resources).find((resource) => !rows.has(resource) && reread.store.index.arrays[reread.streams.values().next().value.segments[0].timeId].chunks.some((chunk) => chunk.resource === resource));
      let letGo = null;
      await reread.verify({ slice: 0, pause: async () => {
        if (letGo === null && reread.store.isRead(other)) reread.store.release((letGo = other));
      } });
      const again = [...reads].filter(([, n]) => n > 1).map(([file]) => Object.keys(reread.store.index.resources).find((resource) => file.endsWith(`/${resource}`)));
      assert.deepEqual([letGo, again, reread.check.state, reread.problems.some((problem) => problem.code === "resource.digest"), reread.fieldRowsHeld(field, reread.start)], change ? [other, [other], "refused", true, false] : [other, [other], "sound", false, true], `${name}${change ? ", changed" : ""}`);
    }
    // Each data file read once by the check, and the row a page asks for first read once for the check and the picture
    // together: counted by the resolver's own calls, the check's and then the picture's (prepareField, as the view
    // prepares a row it draws). Before the polish round field-grid's run solved fetched 67 in its check (2 of its 28 data
    // files once, 15 twice, 5 three times, 5 four times) and 1 more for the picture.
    {
      const counted = new Map(), resolver = folderResolver(folder), readFirst = resolver.read.bind(resolver);
      let phase = "open";
      resolver.read = async (file, options) => {
        counted.set(`${phase}\n${file}`, (counted.get(`${phase}\n${file}`) ?? 0) + 1);
        return readFirst(file, options);
      };
      const looked = await (await openPackage(resolver)).openRun(runId), item = looked.read.grids.entries[0];
      const middle = looked.start + (looked.end - looked.start) / 2;
      looked.fieldRowsFirst([{ fieldId: item.field, time: middle }]); // its saved times not read yet: found once they are
      phase = "check";
      let turns = 0; // the check asks for its turn as each data file it waited for comes
      await looked.verify({ turn: () => ((turns += 1) % 2 ? null : Promise.resolve()) });
      phase = "picture";
      // (And no other row is read again for the picture, while the run is within the store's budget.)
      for (const time of looked.fieldTimes(item.field).times) await looked.prepareField(item.field, time, { level: 0 });
      const picture = await looked.prepareField(item.field, middle, { level: 0 });
      assert.equal(turns, Object.keys(looked.store.index.resources).length, `${name}: the turns asked for`);
      const of = (wanted) => [...counted].filter(([key]) => key.startsWith(`${wanted}\n`) && key.endsWith(".bin"));
      assert.deepEqual([picture.status, of("open").length, of("check").length, of("check").every(([, n]) => n === 1), of("picture").length], ["read", 0, Object.keys(looked.store.index.resources).length, true, 0], name);
      // The rows asked for first are held first, then the rest in order: the order the rows are held in, counted. Asked
      // for again once the first is held (the playhead moved to the last saved time): that row next. The verdict and the
      // problems are the plain check's.
      const order = [...looked.check.held.get(item.field)], asked = looked.fieldRows(item.field, middle);
      const moved = await (await openPackage(folderResolver(folder))).openRun(runId), last = moved.end;
      moved.fieldRowsFirst({ fieldId: item.field, time: middle });
      let turned = false;
      await moved.verify({ slice: 0, pause: async () => {
        if (!turned && moved.check.held.size) [turned] = [true, moved.fieldRowsFirst([{ fieldId: item.field, time: last }])];
      } });
      const lastRows = moved.fieldRows(item.field, last), movedOrder = [...moved.check.held.get(item.field)];
      const inOrder = [...run.check.held.get(item.field)];
      assert.deepEqual([order.slice(0, asked.rows.length), [...order].sort(), movedOrder.slice(asked.rows.length, asked.rows.length + lastRows.rows.length), moved.check.state, moved.problems], [asked.rows.map((row) => `${asked.segment}\n${row}`), [...inOrder].sort(), lastRows.rows.map((row) => `${lastRows.segment}\n${row}`), "sound", []], name);
      assert.ok(inOrder.indexOf(order[0]) > 0, `${name}: the row asked for comes after ${inOrder.indexOf(order[0])} in order`);
    }
    // Several data files on their way at once (`atOnce`), and come in any order: what the check says, in its words and its
    // order, what it holds and how often it reads each file are what they are one by one, on a run as it is and with files
    // changed, missing, short and long among the tracks' and among the fields' rows.
    {
      const names = Object.keys(run.store.index.resources), middle = names.length >> 1;
      const faults = { byte: (raw) => ((new Uint8Array(raw)[raw.byteLength >> 1] ^= 1), raw), short: (raw) => raw.slice(0, -8), long: (raw) => { const more = new Uint8Array(raw.byteLength + 8); return more.set(new Uint8Array(raw)), more.buffer; }, gone: () => { throw new ReplayProblem("path.missing", "It is not there."); } };
      const plans = [{}, { [names[1]]: "byte", [names[middle]]: "gone", [names.at(-1)]: "short" }, { [names[middle - 2]]: "long" }, Object.fromEntries(names.filter((_, k) => k % 5 === 4).map((file) => [file, "byte"]))];
      for (const [k, plan] of plans.entries()) {
        const read = async (atOnce) => {
          const resolver = folderResolver(folder), readFirst = resolver.read.bind(resolver), counted = new Map();
          let coming = 0, most = 0;
          resolver.read = async (file, options) => {
            const resource = names.find((one) => file.endsWith(`/${one}`));
            if (!resource) return readFirst(file, options);
            counted.set(resource, (counted.get(resource) ?? 0) + 1);
            most = Math.max(most, (coming += 1));
            if (atOnce > 1) await new Promise((resolve) => setTimeout(resolve, (counted.size * 7) % 5));
            coming -= 1;
            const raw = await readFirst(file, options);
            return plan[resource] ? faults[plan[resource]](raw.slice(0)) : raw;
          };
          const checked = await (await openPackage(resolver)).openRun(runId);
          await checked.verify({ atOnce, slice: 0, pause: async () => {} });
          return { most, left: checked.store.pinned.size, said: { state: checked.check.state, problems: checked.problems.map((problem) => [problem.code, problem.says]), held: [...checked.check.held].map(([of, rows]) => [of, [...rows]]), counted: names.map((file) => counted.get(file)) } };
        };
        const one = await read(1), several = await read(4);
        assert.deepEqual([several.said, several.left, one.most, several.most], [one.said, 0, 1, 4], `${name}: files at once, plan ${k}`);
        assert.equal(one.said.state, k ? "refused" : "sound");
      }
    }
    // The store's budget is the page's while the check runs, and after it ends, is stopped or fails; what the check
    // pinned is let go, and it holds no more than the budget after it, but what the page asked for first; nor once what was
    // on its way as it stopped has come, where it reads several files at once.
    for (const [end, atOnce] of ["ends", "stopped", "fails"].flatMap((end) => [[end, 1], [end, 4]])) {
      const resolver = folderResolver(folder), readFirst = resolver.read.bind(resolver);
      let reads = 0;
      resolver.read = async (file, options) => {
        if (file.endsWith(".bin")) reads += 1;
        if (end === "fails" && reads > 3) throw new Error("the network went away");
        if (atOnce > 1 && file.endsWith(".bin")) await new Promise((resolve) => setTimeout(resolve, reads % 3));
        return readFirst(file, options);
      };
      const budgeted = await (await openPackage(resolver)).openRun(runId), budget = atOnce > 1 ? 512 : 4096, stop = new AbortController(), seen = new Set();
      budgeted.store.budget = budget;
      let pauses = 0;
      const checking = budgeted.verify({ slice: 0, atOnce, signal: stop.signal, pause: async () => {
        seen.add(budgeted.store.budget);
        if (end === "stopped" && (atOnce > 1 ? budgeted.store.loading.size > 1 : (pauses += 1) === 5)) stop.abort(new Error("the page left"));
      } });
      if (end === "ends") await checking;
      else await assert.rejects(checking, end === "stopped" ? /the page left/ : /the network went away/);
      const { pinned } = budgeted.store, left = pinned.size;
      for (let n = 0; n < 200 && budgeted.store.loading.size; n += 1) await new Promise((resolve) => setTimeout(resolve, 1));
      assert.deepEqual([[...seen], budgeted.store.budget, left, pinned.size, budgeted.store.held().bytes <= budget], [[budget], budget, 0, 0, true], `${name}: ${end}, ${atOnce} at once`);
    }
    // Asked for first anew once the rows asked for are held (a playhead that jumps over the saved times once it draws):
    // no data file of fields' rows stays pinned once every row it holds is held, those of a row asked for first neither
    // (left held for the page, which its budget lets go of: after the check, a page's evict holds the store to its budget).
    // Before this was mended (in the polish round itself), such files stayed pinned until the check ended: 15 of
    // field-grid's and 27 of bodies-in-medium's.
    {
      const walked = await (await openPackage(folderResolver(folder))).openRun(runId), budget = 4096, rowsOf = new Map();
      walked.store.budget = budget;
      for (const item of walked.read.grids.entries) {
        for (const id of [item.arrays.value, item.arrays.validity, ...item.levels.flatMap((level) => [level.value, level.validity])].filter(Boolean)) {
          for (const chunk of walked.store.descriptor(id).chunks) for (let row = chunk.row_start; row < chunk.row_start + chunk.row_count; row += 1) rowsOf.set(chunk.resource, [...(rowsOf.get(chunk.resource) ?? []), [item.field, `${item.segment}\n${row}`]]);
        }
      }
      const field = walked.read.grids.entries[0].field, finished = new Set();
      let k = 0, time = walked.start;
      walked.fieldRowsFirst({ fieldId: field, time });
      await walked.verify({ slice: 0, pause: async () => {
        for (const name of walked.store.pinned) if (rowsOf.get(name)?.every(([of, row]) => walked.check.held.get(of)?.has(row))) finished.add(name);
        if (walked.fieldRowsHeld(field, time)) walked.fieldRowsFirst({ fieldId: field, time: (time = walked.start + (((k += 1) * 0.37) % 1) * (walked.end - walked.start)) });
      } });
      walked.store.evict();
      assert.deepEqual([[...finished], walked.check.state, walked.store.pinned.size, walked.store.held().bytes <= budget], [[], "sound", 0, true], `${name}: asked for first at each pause`);
    }
    // The rows asked for first are held before the tracks' rows (12 December 2026: a page that shows a field waited for
    // every track's rows before): the row at the run's start, asked for before the check, is held before any track's step;
    // asked for anew between the tracks' steps, the row at its end is held at the next. Counted by the tracks' steps the
    // check has taken (checkRows, which each is), and the step names (Pacer's) in order.
    {
      const field = run.read.grids.entries[0].field;
      // A check counted by its steps' names (Pacer's), and the tracks' steps it has taken so far.
      const counted = async (work) => {
        const seen = { tracks: 0, names: [] }, step = Pacer.prototype.step;
        Pacer.prototype.step = function (done, where) {
          seen.names.push(where);
          if (where === "a track's rows") seen.tracks += 1;
          return step.call(this, done, where);
        };
        try {
          await work(seen);
        } finally {
          Pacer.prototype.step = step;
        }
        return seen;
      };
      const stepsOf = (asking) => counted(async () => {
        const one = await (await openPackage(folderResolver(folder))).openRun(runId);
        if (asking) one.fieldRowsFirst({ fieldId: field, time: one.end });
        await one.verify({ slice: 0, pause: async () => {} });
      });
      const plain = await stepsOf(false), total = plain.tracks;
      // Planted for the rule (`old`): the rows asked for first named only once every track's step is taken, as before.
      const heldAt = async (old) => {
        let at = null, state = null;
        await counted(async (seen) => {
          const first = await (await openPackage(folderResolver(folder))).openRun(runId);
          if (old) {
            const now = first.firstRowsNow.bind(first);
            first.firstRowsNow = () => (seen.tracks >= total ? now() : []);
          }
          first.fieldRowsFirst({ fieldId: field, time: first.start });
          await first.verify({ slice: 0, pause: async () => {
            if (at === null && first.fieldRowsHeld(field, first.start)) at = seen.tracks;
          } });
          state = first.check.state;
        });
        return { at, state };
      };
      const asked = await heldAt(false), old = await heldAt(true);
      assert.deepEqual([asked.at, asked.state, total > 0], [0, "sound", true], `${name}: the row asked for first, held before any track's step`);
      assert.equal(old.at, total, `${name}: the planted old order (the rows asked for taken after the tracks) is found by the row above`);
      // Asked anew at a pause after a track's step: the row at the run's end, held before the next track's step.
      let askedAt = null, heldEnd = null;
      await counted(async (seen) => {
        const moved = await (await openPackage(folderResolver(folder))).openRun(runId);
        await moved.verify({ slice: 0, pause: async () => {
          if (askedAt === null && seen.tracks >= 1 && seen.names.at(-1) === "a track's rows") [askedAt] = [seen.tracks, moved.fieldRowsFirst({ fieldId: field, time: moved.end })];
          else if (askedAt !== null && heldEnd === null && moved.fieldRowsHeld(field, moved.end)) heldEnd = seen.tracks;
        } });
      });
      assert.ok(askedAt !== null && askedAt < total && heldEnd === askedAt, `${name}: asked after the track's step ${askedAt} of ${total}, held after ${heldEnd}`);
      // Nothing asked: the check's steps are as they were, every track's step before any step of a field's rows (step
      // names counted at c376a1231: bodies-in-medium 720, field-grid 585, and since then one before each array of a track); asked,
      // the same steps, in another order.
      const askedSteps = await stepsOf(true), lastTrack = plain.names.lastIndexOf("a track's rows");
      const opening = new Set(["a data file read", "a population's tables", "a track's array", "a track's rows"]);
      assert.deepEqual([plain.names.filter((step) => step !== "a track's array").length, plain.names.slice(0, lastTrack + 1).every((step) => opening.has(step)), [...askedSteps.names].sort(), askedSteps.names.indexOf("a row held") < askedSteps.names.indexOf("a track's rows")], [name === "field-grid" ? 585 : 720, true, [...plain.names].sort(), true], `${name}: the steps asked nothing, and asked`);
    }
    // A row asked for first that is bad (a value not finite in it; a mask's value 2 in it): not said held, and the run
    // refused in the words of the check asked for nothing. In a copy, its data file and its digest written anew.
    if (name === "field-grid") {
      const item = run.read.grids.entries[0];
      for (const [label, id, write] of [["a value not finite", item.arrays.value, (bytes, at) => bytes.writeFloatLE(Number.NaN, at)], ["a mask's value 2", item.arrays.validity, (bytes, at) => bytes.writeUInt8(2, at)]]) {
        const copy = path.join(scratch, "asked-bad-row", label.replace(/\W+/g, "-"));
        cpSync(folder, copy, { recursive: true });
        const indexFile = path.join(copy, "runs", runId, "replay.json"), index = JSON.parse(readFileSync(indexFile, "utf8")), chunk = index.arrays[id].chunks[0];
        const file = path.join(copy, "runs", runId, chunk.resource), bytes = readFileSync(file);
        write(bytes, chunk.byte_offset);
        writeFileSync(file, bytes);
        index.resources[chunk.resource].sha256 = createHash("sha256").update(bytes).digest("hex");
        writeFileSync(indexFile, `${JSON.stringify(index, null, 1)}\n`);
        restamp(copy);
        const plainBad = await checkPackage(folderResolver(copy)), bad = await (await openPackage(folderResolver(copy))).openRun(runId);
        bad.fieldRowsFirst({ fieldId: item.field, time: bad.start });
        let everHeld = false;
        await bad.verify({ slice: 0, pause: async () => {
          everHeld ||= bad.fieldRowsHeld(item.field, bad.start);
        } });
        const words = (problems) => problems.map((problem) => [problem.code, problem.says]);
        assert.deepEqual([everHeld, bad.check.state, plainBad.problems.length > 0, words(bad.problems)], [false, "refused", true, words(plainBad.problems)], `${name}: ${label} in the row asked for first`);
      }
    }
    const stop = new AbortController();
    stop.abort(new Error("stopped by the page"));
    await assert.rejects(checkPackage(folderResolver(folder), { signal: stop.signal }), /stopped by the page/);
  }
});

test("what the views asked of the reader: a population's poses at once, a member's rows, life, places and series, and a grid's calls in the view's spelling, a read a seek cancels among them", async () => {
  // Its seconds: about 0.3 (four runs opened). Its reason: the reader's calls the views asked for (VIEWER_AND_PACKAGER.md,
  // section 13.1, and step 6's first half), which no other test reaches. By hand: in the fixture field-exchange's run
  // crowd, member n stands at (-15 + 10 (n mod 4) + t, -10 + 10 (n mod 3), -5), not turned; at 3/16 s, between its rows at
  // 1/8 and 1/4 s, its place is blended: member 0 at x = -15 + 0.1875.
  const crowd = await open("field-exchange", "crowd");
  await crowd.prepare(0.1875);
  const poses = crowd.entitiesAt("swarm-poses", 0.1875);
  assert.deepEqual([poses.status, poses.population, poses.epoch, [...poses.numbers], poses.positions instanceof Float64Array, [...poses.positions], [...poses.orientations], [...poses.valid], poses.frame], ["interpolated", "swarm", "q0", [0, 1, 2], true, [-14.8125, -10, -5, -4.8125, 0, -5, 5.1875, 10, -5], [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1], [1, 1, 1], "world"]);
  assert.deepEqual(await crowd.memberRows("swarm:2", "swarm-poses"), [{ segment: "s0", epoch: "q0", row: 2 }, { segment: "s1", epoch: "q1", row: 1 }]);
  assert.deepEqual(await crowd.memberRows("swarm:1", "swarm-poses"), [{ segment: "s0", epoch: "q0", row: 1 }, { segment: "s1", epoch: "q1", row: -1 }]);
  assert.deepEqual(await Promise.all(["swarm:1", "swarm:3", "swarm:0", "swarm:9"].map((id) => crowd.lifeOf(id))), [{ birth_s: null, death_s: 0.5 }, { birth_s: 0.5, death_s: null }, { birth_s: null, death_s: null }, null]);
  // A member's places and series on its population's tracks (the fixture populations): member 6 of p0 (numbers 0, 2, 4,
  // 6, 8, 10: its row 3) at (2 6 - 16 + 16 t, 2, 0), retired at 0.5 s and in no row of p1; its size 1 + (6 mod 4) + t.
  const bodies = await open("populations", "bodies-a");
  const source = placeSource(bodies, "bodies:6");
  assert.deepEqual([source.track?.id, source.role, source.member, source.entity], ["places", "value", 6, "bodies:6"]);
  const places = await readPlaces(bodies, source);
  assert.deepEqual([places.n, [...places.ok], [0, 1, 2, 3, 4].map((row) => places.xyz[3 * row])], [10, [1, 1, 1, 1, 1, 0, 0, 0, 0, 0], [-4, -2, 0, 2, 4]]);
  const kept = new Series(), sizes = await kept.read(bodies, "sizes", "bodies:6");
  assert.deepEqual([sizes.note, [...sizes.ok], [...sizes.v.subarray(0, 5)], kept.keyOf(bodies, "sizes", "bodies:6").endsWith("bodies:6")], [null, [1, 1, 1, 1, 1, 0, 0, 0, 0, 0], [3, 3.125, 3.25, 3.375, 3.5], true]);
  // A grid's calls in the view's spelling (VIEWER_AND_PACKAGER.md, "What the view still needs of the reader"), by hand from
  // field-grid's level, cell (i, j, k) at t holding 1 + 0.1 i + 0.01 j + 0.001 k + 0.25 t, saved every 1/4 s (32 bits),
  // the medium not where i >= 8 and j >= 5: at 1/8 s the rows 0 and 1 of its segment, the weight 0.5; row 1 of the slice
  // z = 0 written into the view's own Float32Array, its cell (0, 0, 0) 1.0625 and the cell (8, 5, 0), place 58, `none`.
  const grid = await open("field-grid", "solved"), box = { low: [0, 0, 0], high: [10, 7, 1] };
  const loadingRows = grid.fieldRows("solved-level", 0.125, "at");
  assert.deepEqual([loadingRows.status, loadingRows.resources.length > 0], ["loading", true]);
  const cut = new AbortController();
  cut.abort();
  assert.equal((await grid.prepareField("solved-level", 0.125, { box, signal: cut.signal })).status, "cancelled");
  assert.equal((await grid.prepareField("solved-level", 0.125, { box })).status, "read");
  const need = grid.fieldNeeds("solved-level", 0.125, { box }); // all held: nothing more to fetch, and what it all is
  assert.deepEqual([need.status, need.bytes, need.total > 0], ["grid", 0, true]);
  const rows = grid.fieldRows("solved-level", 0.125, "at");
  assert.deepEqual([rows.status, rows.epoch_id, rows.rows, rows.how, rows.u, rows.sampleTime, rows.nextTime, typeof rows.segment], ["grid", "g0", [0, 1], "interpolated", 0.5, 0, 0.25, "string"]);
  assert.deepEqual([grid.fieldRows("solved-level", 0.25, "at").rows, grid.fieldRows("solved-level", 0.25, "at").u], [[1], 0]);
  const into = new Float32Array(70).fill(-1), wrote = grid.fieldRow("solved-level", rows.segment, 1, { box, into, none: -9 });
  assert.deepEqual([wrote.status, wrote.size, wrote.low, wrote.level, wrote.sampleTime, into[0], into[58], into[57]], ["read", [10, 7, 1], [0, 0, 0], 1, 0.25, 1.0625, -9, Math.fround(1 + 0.1 * 7 + 0.01 * 5 + 0.001 * 0 + 0.25 * 0.25)]);
  assert.equal(grid.fieldRow("solved-level", rows.segment, 1, { box, into: new Float64Array(70) }).why, "target");
  // At level 1 (factor 2, 5 by 4 by 3 cells), where the view mostly reads: its cell (0, 0, 0) at row 1 the mean of the
  // eight 32-bit values of the fine cells i, j, k in {0, 1}, added in 64 bits in C order and rounded once to 32.
  assert.equal((await grid.prepareField("solved-level", 0.25, { level: 1 })).status, "read");
  const coarse = new Float32Array(60), atOne = grid.fieldRow("solved-level", rows.segment, 1, { level: 1, into: coarse });
  let fine = 0;
  for (const k of [0, 1]) for (const j of [0, 1]) for (const i of [0, 1]) fine += Math.fround(1 + 0.1 * i + 0.01 * j + 0.001 * k + 0.25 * 0.25);
  assert.deepEqual([atOne.status, atOne.size, atOne.level, coarse[0]], ["read", [5, 4, 3], 2, Math.fround(fine / 8)]);
  assert.deepEqual(grid.fieldLevels("solved-level"), [{ level: 0, factor: 1, shape: [10, 7, 5] }, { level: 1, factor: 2, shape: [5, 4, 3] }, { level: 2, factor: 4, shape: [3, 2, 2] }]);
  const times = grid.fieldTimes("solved-level");
  assert.deepEqual([times.status, [...times.times], times.segments.map((one) => one.rows)], ["times", [0, 0.25, 0.5, 0.75, 1], [5]]);
  // What the field keeps, kept exactly as asked with the store's budget left alone; and a read slowed by the store's own
  // hook, cancelled while it is out: it resolves cancelled and its late reads are not kept.
  const holding = grid.fieldHeld("solved-level"), budget = grid.store.budget;
  assert.ok(holding.resources.length > 0 && holding.bytes > 0);
  grid.releaseField("solved-level", { keep: holding.resources.slice(0, 1) });
  assert.deepEqual([grid.fieldHeld("solved-level").resources, grid.store.budget], [holding.resources.slice(0, 1), budget]);
  const slow = await open("field-grid", "solved"), late = new AbortController();
  let open_, asked = 0;
  const gate = new Promise((resolve) => (open_ = resolve));
  slow.store.delay = () => ((asked += 1), gate);
  const pending = slow.prepareField("solved-level", 0.75, { box, signal: late.signal });
  while (!asked) await new Promise((resolve) => setTimeout(resolve, 1));
  late.abort();
  slow.store.delay = null;
  open_();
  assert.deepEqual([(await pending).status, slow.fieldHeld("solved-level").resources], ["cancelled", []]);
});
