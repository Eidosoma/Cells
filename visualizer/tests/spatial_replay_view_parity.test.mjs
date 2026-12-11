// The spatial replay's reader held to the view's own code: what the view works out of a package is what the reader
// says of it. These checks were parts of tests/spatial_replay.test.mjs, moved here unchanged in what they assert, so
// that the parity file imports nothing of the view: main's gate runs that file in a tree that holds, of the viewer, only
// its parity lists (scripts/gates/freeze_snapshot.py) and no node_modules, while this file needs the view's modules and
// three. npm test runs both.
//
//   - a chart of a hint is held as the viewer's one reader of charts holds it (src/charts/request.js, readCharts);
//   - a member's scale past the limit, the view's colour scale (src/lenses/spatial_colour.js, scaleOf), says the note;
//   - a body's model and what models a part: the view's convention (src/bodies/binding.js) and its card
//     (src/lenses/spatial_modelled.js) work out what the reader answers, and the card names a package's source alike.
//
// No world is compiled, no engine is run and no browser is started. The packages are written under out/, in this test's
// own scratch folder: the fixtures it needs, written and packed as tests/spatial_replay.test.mjs writes them.
//
//   node --test tests/spatial_replay_view_parity.test.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { cpSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { NAMES, TYPED } from "../src/spatial/contract.js";
import { openPackage } from "../src/spatial/package.js";
import { chartWrong, hasPlace } from "../src/spatial/presentation.js";
import { sourceOf as readerSource } from "../src/spatial/modelled.js";
import { sourceOf as placeOf } from "../src/lenses/spatial_path.js";
import { BOUNDED, rangeOf } from "../src/spatial/range.js";
import { readCharts } from "../src/charts/request.js";
import { scaleOf } from "../src/lenses/spatial_colour.js";
import { applying, sourceOf } from "../src/lenses/spatial_modelled.js";
import { bindByConvention } from "../src/bodies/binding.js";
import { folderResolver } from "../tools/lib/package_folder.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const TOOLS = path.join(ROOT, "tools");
mkdirSync(path.join(ROOT, "out"), { recursive: true });
const scratch = mkdtempSync(path.join(ROOT, "out", "spatial-replay-view-"));
test.after(() => rmSync(scratch, { recursive: true, force: true }));

const python = (args, options = {}) => spawnSync("python3", ["-I", ...args], { encoding: "utf8", maxBuffer: 64 << 20, ...options });
const tool = (name, ...args) => python([path.join(TOOLS, name), ...args]);
const readJson = (file) => JSON.parse(readFileSync(file, "utf8"));
const writeJson = (file, data) => writeFileSync(file, `${JSON.stringify(data, null, 1)}\n`);
const digest = (raw) => createHash("sha256").update(raw).digest("hex");

// The fixtures these checks read, written and packed as the parity file writes them (none of them with bricks); since the
// four additions to an opening, those with a field, a population or an exchange too (a place for a trail, below).
const FIXTURES = ["driven-shaft", "junctions", "moving-rod", "schematic-mounts", "populations", "junctions-compact", "field-rule", "field-grid", "field-exchange", "bodies-in-medium"];
const fixtures = path.join(scratch, "fixtures"), play = path.join(scratch, "play");
const made = tool("make_replay_fixtures.py", fixtures, "--only", ...FIXTURES);
assert.equal(made.status, 0, made.stderr);
for (const name of FIXTURES) {
  const packed = tool("pack_replay.py", path.join(fixtures, name), path.join(play, name));
  assert.equal(packed.status, 0, packed.stdout + packed.stderr);
}
const open = async (name, run, options) => (await openPackage(folderResolver(path.join(play, name), options))).openRun(run);
// Milestone 0's committed recording (tests/engine-packages/README.md says what stands there), as the parity file's M0.
const M0 = path.join(ROOT, "tests", "engine-packages", "m0-free-rotor");

/** Give each run's documents their own lengths and digests again, after an edit (as the parity file's restamp). */
function restamp(folder) {
  const file = path.join(folder, NAMES.manifest_file), manifest = readJson(file);
  const stamp = (entry, name) => (entry.documents[name] = { byte_length: statSync(path.join(folder, name)).size, sha256: digest(readFileSync(path.join(folder, name))) });
  for (const entry of [...manifest.runs, ...(Array.isArray(manifest.refused) ? manifest.refused : [])]) {
    for (const name of Object.keys(entry?.documents ?? {})) stamp(entry, name);
  }
  writeJson(file, manifest);
}
const edit = (file, change) => {
  const data = readJson(file);
  change(data);
  writeJson(file, data);
};
/** The two tools of the parity file's breaker these checks use: a run's index, and one array's values. */
const breaker = (folder, run) => ({
  index: (change) => edit(path.join(folder, "runs", run, "replay.json"), change),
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

test("a chart of a hint is held as the viewer's one reader of charts holds it", () => {
  // Its seconds: under 0.1. Its reason: the form is the charts' (src/charts/request.js, readCharts with a hint asking); a
  // document is closed, so a field the form does not name drops it, which readCharts passes over. The same charts as
  // the parity file's "a chart of a hint: its rules are one in both validators", which holds the two validators alike.
  const form = { chart_id: "c", label: "Words", kind: "line", series: [{ track_id: "t", entity_id: "e", member_id: "m", worked: "rate" }] };
  const charts = [
    form, { ...form, label: null }, { ...form, label: "" }, { ...form, kind: null }, { ...form, kind: "bars" }, { ...form, kind: "" },
    { ...form, chart_id: undefined }, { ...form, chart_id: null }, { ...form, chart_id: "a b" }, { ...form, scale: [0, 1] }, { ...form, scale: null },
    { ...form, series: [] }, { ...form, series: {} }, { ...form, series: [5] }, { ...form, series: [{}] }, { ...form, series: [{ track_id: "t", worked: "mean" }] },
    { ...form, series: [{ track_id: "t", entity_id: "bodies:17" }] }, { ...form, series: [{ track_id: "t", entity_id: "bodies:017" }] }, { ...form, series: [{ track_id: "t", entity_id: null, member_id: null, worked: null }] },
    { ...form, series: [{ track_id: "t", member_id: 3 }] }, { ...form, label: 7 }, { ...form, kind: 7 }, { ...form, kind: "pair" }, { ...form, kind: "pair", series: [form.series[0], form.series[0]] },
    5, null, [], { ...form, window: [0, 1] }, { ...form, series: [{ track_id: "t", window: 2 }] },
  ].map((chart) => JSON.parse(JSON.stringify(chart ?? null)));
  const unnamed = (chart) => chart !== null && typeof chart === "object" && !Array.isArray(chart) && (Object.keys(chart).some((key) => !NAMES.presentation.chart_keys.includes(key) && key !== "scale") || (Array.isArray(chart.series) && chart.series.some((one) => one && typeof one === "object" && Object.keys(one).some((key) => !NAMES.presentation.series_keys.includes(key)))));
  const wrong = [];
  for (const chart of charts) {
    const ours = chartWrong(chart, new Set()) !== null, one = readCharts([chart], { asks: "hint" }).breaches.length > 0;
    if (ours !== (one || unnamed(chart))) wrong.push(`${JSON.stringify(chart)}: the reader ${ours}, readCharts ${one}`);
  }
  assert.deepEqual(wrong, []);
});

// The junctions' amounts made a thousandfold in their third member, as the parity file's "a member's scale is its own"
// makes them: past the limit of bytes (0 here) a member's range is its quantity's, 0 to 13,000, from the index, with
// the note BOUNDED. Its seconds: under one. Its reason: the view's colour scale of that member gives the note in its
// legend, beside the run's label.
test("a member's scale past the limit: the view's colour scale gives the note in its legend", async () => {
  const folder = path.join(play, "junctions-thousandfold");
  cpSync(path.join(play, "junctions"), folder, { recursive: true });
  const b = breaker(folder, "junctions-a");
  b.array("cell-amount-values", (v) => {
    for (let n = 2; n < v.length; n += 3) v[n] *= 1000;
  });
  b.index((i) => (i.arrays["cell-amount-values"].chunks[0].value_max = 13000));
  restamp(folder);
  const run = await (await openPackage(folderResolver(folder))).openRun("junctions-a");
  const bounded = await rangeOf(run, "cell-amount", { member: 1, limit: 0 });
  const track = run.tracks.get("cell-amount"), scale = scaleOf(track, [bounded], { arms: [{ run, label: "Thousandfold" }], member: track.members[1] });
  assert.deepEqual([scale.kind, scale.low, scale.high], ["sequential", 0, 13000]);
  assert.ok(scale.legend.said.includes(`Thousandfold: ${BOUNDED}`), scale.legend.said);
});

test("a body's model and what models a part, as the view works them out: the convention's guesses each answered by a binding, the card's entries, and a package's source", async () => {
  // Its seconds: 0.15 (three runs opened, Milestone 0's recording packed once). Its reason: the view's own code reads
  // what the reader answers of revision 2.0's step 8, and the parity file holds those answers by hand. Each binding is
  // held to what the view's convention (src/bodies/binding.js) works out where it guesses; the schematic mounts' stand
  // placed.
  const rod = await open("moving-rod", "rates-1"), placed = await open("schematic-mounts", "rates-1");
  const model = rod.bodyModel("rod-0");
  const convention = bindByConvention(rod);
  assert.deepEqual([convention.body.entity, convention.body.frame, convention.body.capsule.representation_id, convention.turning.map((part) => [part.entity, part.frame, part.state, part.schematic])], [model.entity, model.pose.frame, model.shape.representation, model.turning.map((part) => [part.entity, part.frame, part.state, part.foot === "placed"])]);
  assert.deepEqual([placed.bodyModel("rod-0").turning.map((part) => part.foot), bindByConvention(placed).turning.map((part) => part.schematic)], [Array(5).fill("placed"), Array(5).fill(true)]);
  // Held equal to what the view's card works out from the same run (src/lenses/spatial_modelled.js, applying), for every
  // entity of the driven shaft and of the moving rod: the same entries, in the same order, for the same reasons.
  const shaft = await open("driven-shaft", "drag-1");
  for (const run of [shaft, rod]) {
    for (const entity of run.view.entities.map((item) => item.id)) {
      const part = { entityId: entity, trackIds: run.view.tracks.filter((track) => track.entity_ids?.includes(entity)).map((track) => track.track_id), shapeIds: run.view.representations.filter((shape) => shape.entity_id === entity).map((shape) => shape.representation_id) };
      const theirs = applying(run, part).map(({ entry, why }) => [entry.id, why.run, why.run ? false : why.entity, why.run ? [] : why.tracks, why.run ? [] : why.shapes]);
      assert.deepEqual(run.modelledBy(entity).map((item) => [item.entry.id, item.run, item.entity, item.tracks, item.shapes]), theirs, `${run.id}: ${entity}`);
    }
  }
  // The source: Milestone 0's recording names one of the two forms the recorder writes of a run of the engine, a checkout
  // (the lane's stand-in) or a frozen snapshot (the lead's recording at promotion), with that form's own fields in full
  // (a checkout: frozen_snapshot false and its words; a snapshot: git_revision, clean, patch_sha256,
  // snapshot_manifest_sha256 and snapshot_name), to the reader and to the card alike. Planted, each failing it: a source
  // of neither form, a producer's (no run of the engine), a snapshot without its revision, a checkout without its words.
  // A snapshot's, a checkout's and a producer's, set in a copy of the fixtures' package, are named alike by both.
  const pkg = await openPackage(folderResolver(path.join(play, "driven-shaft")));
  const sourced = (source) => Object.assign(Object.create(Object.getPrototypeOf(pkg)), pkg, { manifest: { ...pkg.manifest, provenance: { source } } }).source();
  const FIELDS = { checkout: ["frozen_snapshot", "says"], snapshot: ["frozen_snapshot", "git_revision", "clean", "patch_sha256", "snapshot_manifest_sha256", "snapshot_name"] };
  const engineSource = (manifest) => {
    const raw = manifest?.provenance?.source, ours = readerSource(manifest), fields = FIELDS[ours?.form];
    if (!fields || sourceOf(manifest)?.form !== ours.form || JSON.stringify(Object.keys(raw).sort()) !== JSON.stringify([...fields].sort())) return null;
    return fields.every((key) => key === "frozen_snapshot" || ours[key] === raw[key]) ? ours.form : null;
  };
  const m0Play = path.join(scratch, "reader-m0", "m0-free-rotor"), m0Pack = tool("pack_replay.py", M0, m0Play);
  assert.equal(m0Pack.status, 0, m0Pack.stdout + m0Pack.stderr);
  const m0 = await openPackage(folderResolver(m0Play));
  assert.ok(["checkout", "snapshot"].includes(engineSource(m0.manifest)), JSON.stringify(m0.manifest.provenance.source));
  const snapshot = { frozen_snapshot: true, git_revision: "0123456789abcdef0123456789abcdef01234567", clean: true, patch_sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", snapshot_manifest_sha256: "a".repeat(64), snapshot_name: "an-invented-snapshot" };
  const { git_revision: _, ...unnamed } = snapshot;
  assert.deepEqual([{ frozen_snapshot: false, says: "Made from a checkout." }, snapshot, { frozen_snapshot: "maybe" }, { engine: false, name: "a tool", revision: "1", clean: true }, unnamed, { frozen_snapshot: false }].map((source) => engineSource({ provenance: { source } })), ["checkout", "snapshot", null, null, null, null]);
  for (const source of [{ frozen_snapshot: false, says: "A checkout." }, { engine: false, name: "a tool", revision: "1", clean: true }, { frozen_snapshot: true }]) assert.equal(sourced(source)?.form ?? null, sourceOf({ provenance: { source } })?.form ?? null);
});

test("a place for a trail: the rule both validators judge from a view's JSON is the view's trails' own, on every part of every run", async () => {
  // Its seconds: about 0.3, beside the six more fixtures packed for it (about 3 s). Its reason: an opening's trails_of (the
  // four additions, approved by the lead on 10 December 2026) is wrong against a run that records no place of the part
  // for a trail; the validators, the reader's hint and the recorder judge it from the view alone (has_place, hasPlace),
  // and the view's trails find a place with sourceOf (src/lenses/spatial_path.js): the two must be one rule. Every entity
  // and members 0 and 1 of every population, in every run of every fixture here.
  const differ = [], seen = { found: 0, none: 0 };
  for (const name of FIXTURES) {
    for (const entry of readJson(path.join(play, name, NAMES.manifest_file)).runs) {
      const run = await open(name, entry.run_id);
      const ids = [...run.entities.keys(), ...[...(run.populations?.keys() ?? [])].flatMap((population) => [`${population}:0`, `${population}:1`])];
      for (const id of ids) {
        const ours = hasPlace(run.view, id), theirs = !placeOf(run, id).none;
        seen[theirs ? "found" : "none"] += 1;
        if (ours !== theirs) differ.push(`${name}/${entry.run_id} ${id}: the reader's rule ${ours}, the view's ${theirs}`);
      }
    }
  }
  assert.deepEqual(differ, []);
  assert.ok(seen.found > 10 && seen.none > 10, JSON.stringify(seen));
});
