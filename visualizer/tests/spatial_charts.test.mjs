// The spatial replay's charts without a browser (docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md, section 8): the
// kernels that turn saved samples into what a chart draws (src/spatial/series.js), each kind of chart
// (src/charts/kinds.js), the address's grammar (src/charts/request.js), the sheet the page and the command line both
// write (src/charts/sheet.js, tools/chart_replay.mjs), and the timeline's steps to a change of state
// (src/spatial/changes.js, src/lenses/spatial_workbench_steps.js).
//
// What a chart must draw is written down by hand from the samples, never read back from the code under test. The
// samples are either a few numbers written here, or the charts' own package (tools/make_chart_fixture.py), whose
// numbers are invented and follow rules its tool states; it and two conformance fixtures are written and packed here,
// under out/. No engine is run and no browser is started.
//
//   node --test tests/spatial_charts.test.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { KINDS, ARM_WIDTHS, GUTTER, MARK_RADII, PAD, defaultKind, markRadius, niceTicks } from "../src/charts/kinds.js";
import { formatCharts, parseCharts, readCharts, renumbered } from "../src/charts/request.js";
import { DASHES, THEMES, svgOf, treeOf, wrap, writeSvg } from "../src/charts/scene.js";
import { contextOf, csvOf, drawAxis, drawChart, drawSheet, envOf, offered, offeredMembers, sheetSvg, specOf, workedOf } from "../src/charts/sheet.js";
import { MEMBER_LIMIT, memberBytes, memberFits } from "../src/charts/members.js";
import { SpatialLens } from "../src/lenses/spatial.js";
import { CARD_STYLES } from "../src/lenses/spatial_card.js";
import { EAGER } from "../src/lenses/spatial_chart.js";
import { CATEGORY } from "../src/lenses/spatial_colour.js";
import { Saver, insideFrame } from "../src/lenses/spatial_workbench_save.js";
import { changesOf, neighbourChange, sidesAt } from "../src/spatial/changes.js";
import { Lineup } from "../src/spatial/lineup.js";
import { openPackage } from "../src/spatial/package.js";
import { Series, changeRows, extentOf, matchesOf, rateOf, strip, trace } from "../src/spatial/series.js";
import { chartSheet, listOffered, openRuns } from "../tools/chart_replay.mjs";
import { THRESHOLDS as TH, distance, leastDeficient } from "../tools/lib/colour_vision.mjs";
import { folderResolver } from "../tools/lib/package_folder.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
mkdirSync(path.join(ROOT, "out"), { recursive: true });
const scratch = mkdtempSync(path.join(ROOT, "out", "spatial-charts-"));
test.after(() => rmSync(scratch, { recursive: true, force: true }));
const python = (...args) => spawnSync("python3", ["-I", ...args], { encoding: "utf8" });
const fixtures = path.join(scratch, "fixtures"), packages = path.join(scratch, "packages");
// The packages: four conformance fixtures (two for a quantity's members and a surface's faces), the charts' own
// (2,049 fast samples), and the charts' own with a stock (65 fast samples; tools/make_chart_fixture.py, --stock): two
// parts with a held quantity of three members, and a second run that keeps its total at its saved samples only. No
// other package here has a held quantity with members, a cumulative quantity kept at its samples only, or a number
// of exactly two parts, which the rules of a member's steps, of what is worked out and of a pair are each held on.
// Written and packed once: about 1 s as measured with the stock's package, which is about 0.2 s of it.
assert.equal(python(path.join(ROOT, "tools", "make_replay_fixtures.py"), fixtures, "--only", "driven-shaft", "two-clocks", "junctions", "surface", "field-rule", "populations").status, 0);
assert.equal(python(path.join(ROOT, "tools", "make_chart_fixture.py"), fixtures).status, 0);
assert.equal(python(path.join(ROOT, "tools", "make_chart_fixture.py"), fixtures, "--stock", "--samples", "65").status, 0);
for (const name of ["driven-shaft", "two-clocks", "junctions", "surface", "field-rule", "populations", "busy-parts", "busy-stock"]) assert.equal(python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, name), path.join(packages, name)).status, 0, name);
const BUSY = path.join(packages, "busy-parts");

/** A series written by hand: times, values, and where given which samples are there (1) or missing (0), where segments start, whether held, and which segments (by place) are kept at their samples only. */
function series(t, v, { ok = null, segs = [0], held = false, limits = null, sampled = [] } = {}) {
  return { runId: "run", trackId: "track", entity: "entity", place: 0, n: t.length, t: Float64Array.from(t), v: Float64Array.from(v), ok: ok ? Uint8Array.from(ok) : null, segs: Int32Array.from([...segs, t.length]), limits: Uint8Array.from(limits ?? segs.map(() => 0)), policies: segs.map((_, g) => (sampled.includes(g) ? "sample_only" : held ? "hold" : "linear")), held, sampleOnly: sampled.length > 0, note: null };
}
const lines = (found) => found.lines.map((line) => [...line]);
/** The runs of a package opened, with what the charts of them share: the context of src/charts/sheet.js. */
async function contextFor(name, ids = null, { lineup = null, width = GUTTER + PAD + 640, plotHeight = 100, theme = "light", window = null } = {}) {
  const pkg = await openPackage(folderResolver(path.join(packages, name)));
  const runs = await Promise.all((ids ?? pkg.runs.slice(0, 2).map((entry) => entry.run_id)).map((id) => pkg.openRun(id)));
  return { ...contextOf({ pkg, runs, lining: new Lineup(lineup, runs.length), series: new Series() }), window, width, plotHeight, theme: THEMES[theme] };
}
const chartOf = (text) => parseCharts(text).charts[0];
/**
 * The worked example of docs/spatial_replay_v2/PRESENTATION.md, read from the document itself: the first block of JSON
 * under its heading "A worked example", the document a package would hold. No copy of it stands in this file.
 */
function workedExample() {
  const text = readFileSync(path.join(ROOT, "docs", "spatial_replay_v2", "PRESENTATION.md"), "utf8");
  const under = /^### A worked example$([\s\S]*?)^#{2,3} /m.exec(text), block = under && /^```json\n([\s\S]*?)^```$/m.exec(under[1]);
  assert.ok(block, 'PRESENTATION.md has a block of JSON under "A worked example"');
  return JSON.parse(block[1]);
}
/**
 * The examples of the charts' own section of docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md (section 8), read from the
 * document itself: { form, fixture, address, commands }, its chart given in the form, the fixture its address names
 * with the value of that address's `charts`, and what its commands ask for with `--charts`.
 */
function sectionExamples() {
  const text = readFileSync(path.join(ROOT, "docs", "spatial_replay_v2", "VIEWER_AND_PACKAGER.md"), "utf8");
  const section = /^## 8\. The charts$([\s\S]*?)^## /m.exec(text)?.[1] ?? "";
  const form = /^```json\n([\s\S]*?)^```$/m.exec(section), address = /^\?lens=experiments&package=([a-z0-9-]+)&charts=(\S+)$/m.exec(section);
  const commands = [...section.matchAll(/--charts '([^']+)'/g)].map((found) => found[1]);
  assert.ok(form && address && commands.length, "section 8 has a chart in the form, an address and a command's request");
  return { form: JSON.parse(form[1]), fixture: address[1], address: address[2], commands };
}
/** Every mark of a chart as built, the marks inside its plots among them, each with the plot it lies in. */
function marksOf(items, inside = null) {
  return items.flatMap((item) => (item.kind === "view" || item.kind === "group" ? marksOf(item.items, item.kind === "view" ? item : inside) : [{ ...item, inside }]));
}
const built = async (lens) => {
  await lens.ready;
  for (let k = 0; k < 200 && !lens.built; k += 1) await new Promise((resolve) => setTimeout(resolve, 10));
  assert.ok(lens.built, "the view is built");
  return lens;
};

test("a number over time: saved samples joined, a held value as steps, and a line broken where a sample is missing or a segment ends", () => {
  // Four samples, 0, 2, 1 and 3 at 0, 1, 2 and 3 s, on 30 pixels (10 a second), with y = 10 - value. By hand: the
  // samples stand at (0, 10), (10, 8), (20, 9) and (30, 7).
  const scale = { from: 0, to: 3, width: 30, yAt: 10, yPer: -1 };
  assert.deepEqual(lines(trace(series([0, 1, 2, 3], [0, 2, 1, 3]), scale)), [[0, 10, 10, 8, 20, 9, 30, 7]]);
  // Held, each value stays until the next sample's time and then steps: across at the old value, then up or down.
  assert.deepEqual(lines(trace(series([0, 1, 2, 3], [0, 2, 1, 3], { held: true }), scale)), [[0, 10, 10, 10, 10, 8, 20, 8, 20, 9, 30, 9, 30, 7]]);
  // The third sample missing: the line ends at the second, and the fourth, with nothing to join it to, is a dot.
  let found = trace(series([0, 1, 2, 3], [0, 2, 1, 3], { ok: [1, 1, 0, 1] }), scale);
  assert.deepEqual([lines(found), [...found.dots]], [[[0, 10, 10, 8]], [30, 7]]);
  // Held, the second value holds up to the missing sample's time, which is as far as the reader holds it, and no further.
  found = trace(series([0, 1, 2, 3], [0, 2, 1, 3], { ok: [1, 1, 0, 1], held: true }), scale);
  assert.deepEqual([lines(found), [...found.dots]], [[[0, 10, 10, 10, 10, 8, 20, 8]], [30, 7]]);
  // Two segments of two samples: nothing is drawn across the boundary between them.
  assert.deepEqual(lines(trace(series([0, 1, 2, 3], [0, 2, 1, 3], { segs: [0, 2] }), scale)), [[0, 10, 10, 8], [20, 9, 30, 7]]);
  // A stretch of time from 1 s to 2 s on 10 pixels: the samples at its two ends are in it, and the line is drawn on to
  // the sample beyond each end, off the picture (-10 and 20), so that it reaches the picture's edges.
  assert.deepEqual(lines(trace(series([0, 1, 2, 3], [0, 2, 1, 3]), { from: 1, to: 2, width: 10, yAt: 10, yPer: -1 })), [[-10, 10, 0, 8, 10, 9, 20, 7]]);
  // Between two samples of a held value, with none in the stretch: the value held is drawn across it.
  assert.deepEqual(lines(trace(series([0, 1, 2, 3], [0, 2, 1, 3], { held: true }), { from: 1.25, to: 1.75, width: 10, yAt: 10, yPer: -1 })), [[-5, 8, 15, 8, 15, 9]]);
  // A run's own times moved onto the chart's (two runs lined up at an event): half a second later, 5 pixels on.
  assert.deepEqual(lines(trace(series([0, 1, 2, 3], [0, 2, 1, 3]), { ...scale, shift: 0.5 }))[0].slice(0, 4), [5, 10, 15, 8]);
  assert.deepEqual(extentOf(series([0, 1, 2, 3], [0, 2, 1, 3], { ok: [1, 0, 1, 0] })), { low: 0, high: 1, count: 2 });

  // Kept at its saved samples only (sample_only), a series has no value between two samples: a line between them
  // would be made up. Each saved sample is a mark at its time, and nothing joins two of them. The same four samples:
  // marks at (0, 10), (10, 8), (20, 9) and (30, 7), and no line.
  let only = trace(series([0, 1, 2, 3], [0, 2, 1, 3], { sampled: [0] }), scale);
  assert.deepEqual([lines(only), [...only.dots], only.sampled, only.partly, only.dense, only.samples], [[], [0, 10, 10, 8, 20, 9, 30, 7], true, false, false, 4]);
  // A series that joins or holds its samples says that it is not drawn so.
  assert.deepEqual([trace(series([0, 1, 2, 3], [0, 2, 1, 3]), scale).sampled, trace(series([0, 1, 2, 3], [0, 2, 1, 3], { held: true }), scale).sampled], [false, false]);
  // A missing sample is no mark, and takes no other mark with it.
  only = trace(series([0, 1, 2, 3], [0, 2, 1, 3], { ok: [1, 1, 0, 1], sampled: [0] }), scale);
  assert.deepEqual([lines(only), [...only.dots]], [[], [0, 10, 10, 8, 30, 7]]);
  // One segment kept so is enough (a track is kept at its samples only where any of its entries says so): the samples
  // of the segment that joins its own are marks too. That draws less than the track declares, and nothing it does
  // not; and the trace says that the series is kept so in part.
  only = trace(series([0, 1, 2, 3], [0, 2, 1, 3], { segs: [0, 2], sampled: [1] }), scale);
  assert.deepEqual([lines(only), [...only.dots], only.sampled, only.partly], [[], [0, 10, 10, 8, 20, 9, 30, 7], true, true]);
  // A stretch of time from 1 s to 2 s shows the two samples in it, each at its place, and is joined to none beyond it.
  only = trace(series([0, 1, 2, 3], [0, 2, 1, 3], { sampled: [0] }), { from: 1, to: 2, width: 10, yAt: 10, yPer: -1 });
  assert.deepEqual([lines(only), [...only.dots]], [[], [0, 8, 10, 9]]);
  // A stretch with no sample in it shows nothing: no value is held or joined across it.
  only = trace(series([0, 1, 2, 3], [0, 2, 1, 3], { sampled: [0] }), { from: 1.25, to: 1.75, width: 10, yAt: 10, yPer: -1 });
  assert.deepEqual([lines(only), [...only.dots], only.samples], [[], [], 0]);
  // Where the samples outnumber the pixel columns, a column that holds samples is one upright mark from the least to
  // the greatest saved value in it, a dot where they are one value, and no column is joined to the next. Eight
  // samples half a second apart on two columns of a pixel each: 1, 3, 2 and 2 in the first, a mark at its middle
  // (0.5) from y = 10 - 3 = 7 to y = 10 - 1 = 9; four fives in the second, a dot at (1.5, 5).
  only = trace(series([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5], [1, 3, 2, 2, 5, 5, 5, 5], { sampled: [0] }), { from: 0, to: 4, width: 2, yAt: 10, yPer: -1 });
  assert.deepEqual([lines(only), [...only.dots], only.sampled, only.dense, only.samples, only.columns], [[[0.5, 7, 0.5, 9]], [1.5, 5], true, true, 8, 2]);
  // The same samples joined by their policy are one line through both columns, the second entered from the first.
  assert.equal(lines(trace(series([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5], [1, 3, 2, 2, 5, 5, 5, 5]), { from: 0, to: 4, width: 2, yAt: 10, yPer: -1 })).length, 1);
  // The events' numbers over the time axis never overlap (shots 01 and 17 of the demonstration: 21 events in 30 s,
  // numbered 11 to 21 written over one another): one too close to the one before it stands a row higher, over its own
  // time; a run too close for three rows is numbered once, as a range at its middle; every event is numbered, alone or
  // in a range, and marked. Six events half a second apart (rows), then eleven 0.3 s apart (a range), on a chart 335
  // pixels wide over 30 s. Planted: every number on one row, found.
  const close = Array.from({ length: 17 }, (_, k) => ({ time: k < 6 ? 5 + k * 0.5 : 20 + (k - 6) * 0.3, label: `event ${k + 1}` }));
  const numbersOf = (axis) => axis.items.filter((item) => item.cls === "ch-event-number").map((item) => ({ x: item.x, y: item.y, words: item.text, half: (item.text.length * 10.5 * 0.62) / 2 }));
  const overlapping = (numbers) => numbers.filter((one, k) => numbers.some((other, m) => m !== k && other.y === one.y && Math.abs(other.x - one.x) < one.half + other.half)).length;
  const covered = (numbers) => numbers.flatMap((one) => (one.words.includes("–") ? (([a, b]) => Array.from({ length: b - a + 1 }, (_, n) => a + n))(one.words.split("–").map(Number)) : [Number(one.words)]));
  const axisDrawn = drawAxis(envOf({ arms: [], start: 0, end: 30, events: close, width: 335, theme: THEMES.light }));
  const stacked = numbersOf(axisDrawn);
  assert.deepEqual([overlapping(stacked), new Set(stacked.slice(0, 6).map((one) => one.y)).size > 1, stacked.at(-1).words, covered(stacked), axisDrawn.items.filter((item) => item.cls === "ch-event").length], [0, true, "7–17", Array.from({ length: 17 }, (_, n) => n + 1), 17]);
  assert.ok(overlapping(stacked.map((one) => ({ ...one, y: 0 }))) > 0, "planted: every number on one row, found");
});

test("where samples outnumber the pixels, each column draws its least and its greatest saved value: a spike of one sample is drawn, and the chart says so", () => {
  // 200,000 samples of a slow wave between -1 and 1 over 4 s, with one sample, number 123,457, planted at 7.
  const N = 200_000, SPIKE = 123_457, COLUMNS = 500;
  const t = new Float64Array(N), v = new Float64Array(N);
  for (let n = 0; n < N; n += 1) (t[n] = (4 * n) / (N - 1)), (v[n] = Math.sin(n / 5000));
  v[SPIKE] = 7;
  const one = { ...series([], []), n: N, t, v, segs: Int32Array.from([0, N]) };
  const found = trace(one, { from: 0, to: 4, width: COLUMNS, yAt: 0, yPer: 1 });
  assert.deepEqual([found.dense, found.samples, found.columns, found.lines.length], [true, N, COLUMNS, 1]);
  // By hand, sample by sample: the least, the greatest, the first and the last value of every column.
  const low = new Float64Array(COLUMNS).fill(Infinity), high = new Float64Array(COLUMNS).fill(-Infinity), first = new Float64Array(COLUMNS), last = new Float64Array(COLUMNS), seen = new Uint8Array(COLUMNS);
  for (let n = 0; n < N; n += 1) {
    const column = Math.min(COLUMNS - 1, Math.floor((t[n] / 4) * COLUMNS));
    if (!seen[column]) (seen[column] = 1), (first[column] = v[n]);
    low[column] = Math.min(low[column], v[n]);
    high[column] = Math.max(high[column], v[n]);
    last[column] = v[n];
  }
  // What is drawn: for each column, at its middle, the points the line passes through.
  const drawn = Array.from({ length: COLUMNS }, () => []), line = found.lines[0];
  for (let k = 0; k < line.length; k += 2) drawn[Math.round(line[k] - 0.5)].push(line[k + 1]);
  for (let column = 0; column < COLUMNS; column += 1) {
    assert.equal(Math.min(...drawn[column]), low[column], `the least of column ${column}`);
    assert.equal(Math.max(...drawn[column]), high[column], `the greatest of column ${column}`);
    assert.deepEqual([drawn[column][0], drawn[column].at(-1)], [first[column], last[column]], `column ${column} is entered at its first value and left at its last`);
  }
  const spikeColumn = Math.floor((t[SPIKE] / 4) * COLUMNS);
  assert.equal(high[spikeColumn], 7);
  assert.ok(drawn[spikeColumn].includes(7), "the planted spike is drawn");
  // With the spike taken out, nothing drawn reaches above the wave: the 7 was the spike's and no artefact.
  v[SPIKE] = Math.sin(SPIKE / 5000);
  assert.ok(Math.max(...trace(one, { from: 0, to: 4, width: COLUMNS, yAt: 0, yPer: 1 }).lines[0].filter((_, k) => k % 2)) <= 1);
  v[SPIKE] = 7;
  // As few samples as columns are drawn each where it is, with nothing put together.
  assert.equal(trace(one, { from: 0, to: (4 * 499) / (N - 1), width: COLUMNS, yAt: 0, yPer: 1 }).dense, false);
  // A chart of it says what it did, and its line passes through the spike's own height: 7 on a scale from -1 to 7.
  const part = { arm: 0, run: "run", series: one, shift: 0, extent: extentOf(one) };
  const spec = { chart_id: "chart-1", label: null, kind: "line", rows: [{ track_id: "track", entity_id: "entity", worked: null, name: "A level", label: "A level", unit: "pN", categories: null, said: null, lacking: [], parts: [part] }], scale: null, problems: [], notes: [] };
  const made = drawChart(spec, envOf({ arms: [{ label: "A run" }], start: 0, end: 4, width: GUTTER + PAD + COLUMNS, plotHeight: 100, theme: THEMES.light }));
  assert.match(made.notes.join(" "), /More saved samples than pixel columns \(up to 200,000 in 500\): each column draws the least and the greatest saved value in it, so no extreme is lost\./);
  assert.match(made.says, /^A level · -1 to 7 pN\./);
  const path_ = marksOf(made.items).find((item) => item.kind === "path" && item.cls?.startsWith("ch-line"));
  // The plot is 100 tall with 5 clear at each end: -1 at 95 and 7 at 5.
  assert.ok([...path_.lines[0]].some((value, k) => k % 2 === 1 && Math.abs(value - 5) < 1e-9 && Math.round(path_.lines[0][k - 1] - 0.5) === spikeColumn), "the chart's line reaches the spike's height in the spike's column");
});

test("a category over time is a strip of its states: each stretch from the sample that sets it, a short one a tick, and a column of several states said to be so", () => {
  const eighths = [0, 1, 2, 3, 4, 5, 6, 7, 8].map((n) => n / 8), scale = { from: 0, to: 1, width: 80 };
  // State 0 from 0 s, state 1 from 5/8 s to the last sample at 1 s: 50 pixels of the one, then 30 of the other.
  let found = strip(series(eighths, [0, 0, 0, 0, 0, 1, 1, 1, 1], { held: true }), scale);
  assert.deepEqual([[...found.spans], [...found.ticks], found.mixed], [[0, 50, 0, 50, 30, 1], [], 0]);
  // On 4 pixels (a quarter second each), one sample of state 1 at 1/2 s lasts an eighth of a second, half a pixel: it is
  // not lost, but drawn as a tick of its own state in its column, the third.
  found = strip(series(eighths, [0, 0, 0, 0, 1, 0, 0, 0, 0], { held: true }), { from: 0, to: 1, width: 4 });
  assert.deepEqual([[...found.spans], [...found.ticks], found.mixed], [[0, 2, 0, 2.5, 1.5, 0], [2, 1, 1], 0]);
  // On one pixel, states 0, 1, 2 and 0 again each last less than it: the column holds several, and is no one state's.
  found = strip(series(eighths, [0, 1, 2, 0, 0, 0, 0, 0, 0], { held: true }), { from: 0, to: 1, width: 1 });
  assert.deepEqual([[...found.spans], [found.ticks[0], found.ticks[1], Number.isNaN(found.ticks[2])], found.mixed], [[], [0, 1, true], 1]);
  // A missing sample is no state: the state before it holds up to it, and nothing is drawn from it to the next sample.
  found = strip(series(eighths, [0, 0, 0, 0, 0, 1, 1, 1, 1], { held: true, ok: [1, 1, 0, 1, 1, 1, 1, 1, 1] }), scale);
  assert.deepEqual([...found.spans], [0, 20, 0, 30, 20, 0, 50, 30, 1]);
  // A state kept at its samples only is a tick at each sample, and nothing between.
  found = strip(series([0, 0.5, 1], [0, 1, 1]), scale);
  assert.deepEqual([[...found.spans], [...found.ticks]], [[], [0, 1, 0, 40, 1, 1, 79, 1, 1]]);
  // A state does not hold across a boundary between segments: to its segment's last sample, and no further.
  found = strip(series([0, 0.25, 0.5, 0.75, 1], [0, 0, 1, 1, 1], { held: true, segs: [0, 2] }), scale);
  assert.deepEqual([...found.spans], [0, 20, 0, 40, 40, 1]);
  assert.deepEqual([...changeRows(series(eighths, [0, 0, 0, 0, 0, 1, 1, 1, 1]))], [5]);
  assert.deepEqual([...changeRows(series(eighths, [0, 0, 1, 1, 1, 1, 1, 1, 1], { ok: [1, 1, 1, 0, 1, 1, 1, 1, 1] }))], [2, 3, 4]);
});

test("a strip names its states in the package's own words; five parts' states stand one above the other, each run's strip marked as its own", async () => {
  // The charts' own package: part p (0 to 4) is in state ((n + p) // (4 + p)) % 3 at sample n, 1/16 s apart, of idle,
  // busy and spent. One run, on a plot 640 pixels wide over 4 s: 160 pixels a second, 10 a sample.
  const one = await contextFor("busy-parts", ["slow-wheel"]);
  const spec = await specOf(chartOf("strip(part-state)"), one);
  assert.deepEqual(spec.rows.map((row) => [row.label, row.entity_id, row.parts.length]), [["State · Part 1", "part-0", 1], ["State · Part 2", "part-1", 1], ["State · Part 3", "part-2", 1], ["State · Part 4", "part-3", 1], ["State · Part 5", "part-4", 1]]);
  // By hand: part 0 changes every 4 samples (40 pixels): idle, busy, spent, idle. Part 4 is idle for 4 samples, then
  // busy for 8 (80 pixels), then spent for 8.
  const spans = (row) => [...strip(spec.rows[row].parts[0].series, { from: 0, to: 4, width: 640 }).spans];
  assert.deepEqual(spans(0).slice(0, 12), [0, 40, 0, 40, 40, 1, 80, 40, 2, 120, 40, 0]);
  assert.deepEqual(spans(4).slice(0, 9), [0, 40, 0, 40, 80, 1, 120, 80, 2]);
  const made = drawChart(spec, envOf(one)), marks = marksOf(made.items);
  assert.equal(made.title, "State (5 parts)");
  // Five strips, one above the other, in the parts' order, each under its part's name; the words of the states beside
  // their tones, in the order the package names them.
  const strips = marks.filter((item) => item.kind === "rect" && item.cls === "ch-state" && item.inside?.cls === "ch-plot ch-strip").map((item) => item.inside);
  const tops = [...new Set(strips)].map((plot) => plot.y);
  assert.equal(tops.length, 5);
  assert.deepEqual(tops, [...tops].sort((a, b) => a - b));
  assert.deepEqual(marks.filter((item) => item.cls === "ch-row-name").map((item) => item.text), ["State · Part 1", "State · Part 2", "State · Part 3", "State · Part 4", "State · Part 5"]);
  assert.deepEqual(marks.filter((item) => item.cls === "ch-key-words").map((item) => item.text), ["idle", "busy", "spent"]);
  assert.deepEqual(marks.filter((item) => item.cls === "ch-key").map((item) => item.fill), THEMES.light.tones.slice(0, 3));
  // The first strip's first stretch: idle, in the first tone, 40 pixels less the gap that parts it from the next.
  const first = marks.find((item) => item.cls === "ch-state" && item.inside === strips[0]);
  assert.deepEqual([first.x, first.w, first.fill], [0, 38.5, THEMES.light.tones[0]]);
  assert.ok(marks.some((item) => item.cls === "ch-state-word" && item.text === "busy"), "a state wide enough carries its word");
  // Two runs: ten strips, two for each part, each with a mark of its run's own tone at its left.
  const two = await contextFor("busy-parts"), both = drawChart(await specOf(chartOf("strip(part-state)"), two), envOf(two)), all = marksOf(both.items);
  assert.equal(new Set(all.filter((item) => item.cls === "ch-state").map((item) => item.inside)).size, 10);
  assert.deepEqual(all.filter((item) => item.cls?.startsWith("ch-arm-key")).map((item) => item.fill), Array.from({ length: 5 }, () => THEMES.light.arms).flat());
  // A number is no category: asked as a strip, the chart says why and draws nothing; as rows, each row has its own scale.
  assert.equal(drawChart(await specOf(chartOf("strip(part-load)"), one), envOf(one)).refused, "Not a category: a number is drawn as a line, or as a row.");
  const rows = drawChart(await specOf(chartOf("rows(part-load,gate-state)"), one), envOf(one)), rowMarks = marksOf(rows.items);
  // The load is n // 6 at sample n: 0 to 10 over 65 samples, held, so drawn as steps.
  assert.deepEqual(rowMarks.filter((item) => item.cls === "ch-row-name").map((item) => item.text), ["Load of the first part · 0 to 10", "The gate"]);
  assert.deepEqual(rowMarks.filter((item) => item.cls === "ch-tick").map((item) => item.text), ["0", "10"]);
  assert.equal(rows.refused, null);
});

test("several quantities of one unit share an axis, told apart by tone in one run and by dash in two; of different units they do not", async () => {
  // The driven shaft's work and heat are both in pN nm; its speed is in rad/s.
  const one = await contextFor("driven-shaft", ["drag-1"]), two = await contextFor("driven-shaft");
  const lineOf = async (context, text) => drawChart(await specOf(chartOf(text), context), envOf(context));
  const strokes = (made) => marksOf(made.items).filter((item) => item.kind === "path" && item.cls?.startsWith("ch-line")).map((item) => [item.stroke, item.dash ?? null, item.width]);
  let made = await lineOf(one, "line(shaft-work,shaft-heat)");
  // One run: each quantity in a tone of its own, the first and the second of the tones.
  assert.deepEqual(strokes(made), [[THEMES.light.tones[0], null, ARM_WIDTHS[0]], [THEMES.light.tones[1], null, ARM_WIDTHS[0]]]);
  assert.match(made.says, /^Work done on the shaft, Heat given to the surroundings · 0 to 12,288 pN nm\./); // 64 x 64 x 2 = 8,192 at 2 s, and 4,096 more by 3 s
  // Two runs: tone is the run's, as on the card, and the quantities are told apart by dash; the second run's line is the finer.
  made = await lineOf(two, "line(shaft-work,shaft-heat)");
  assert.deepEqual(strokes(made), [[THEMES.light.arms[0], DASHES[0], ARM_WIDTHS[0]], [THEMES.light.arms[1], DASHES[0], ARM_WIDTHS[1]], [THEMES.light.arms[0], DASHES[1], ARM_WIDTHS[0]], [THEMES.light.arms[1], DASHES[1], ARM_WIDTHS[1]]]);
  assert.deepEqual(marksOf(made.items).filter((item) => item.cls === "ch-key-words").map((item) => item.text), ["Work done on the shaft", "Heat given to the surroundings"]);
  // Of different units: one axis would be two scales, so the chart says what to do and draws no line.
  made = await lineOf(one, "line(shaft-work,shaft-speed)");
  assert.equal(made.refused, "Of different units (pN nm, rad/s): they stand in charts of their own under the one time axis, or as rows.");
  assert.deepEqual(strokes(made), []);
  // More than can be told apart on one axis are not overlaid.
  assert.match(KINDS.line.refuses(Array.from({ length: 4 }, () => ({ unit: "pN", categories: null })), 2), /4 quantities on one axis of two runs cannot be told apart: no more than 3 are overlaid/);
  assert.equal(KINDS.line.refuses(Array.from({ length: 5 }, () => ({ unit: "pN", categories: null })), 1), null);
  // The user's scale is the chart's where it is given, and the head says that it is.
  const context = { ...one }, scaled = drawChart(await specOf(chartOf("line(shaft-speed)!y(-100,100)"), context), envOf(context));
  assert.match(scaled.says, /^Angular speed · -64 to 64 rad\/s · drawn on a scale set by hand, -100 to 100 rad\/s\./);
  // Its numbers are round steps, three at most: from -100 to 100, a hundred apart.
  assert.deepEqual(marksOf(scaled.items).filter((item) => item.cls === "ch-tick").map((item) => item.text), ["-100", "0", "100"]);
  // A run that did not save a quantity says so under the chart; a track no run has is named.
  const missing = await specOf(chartOf("line(no-such-track)"), one);
  assert.deepEqual([missing.rows.length, missing.problems], [0, ['No run shown has a track "no-such-track".']]);
  assert.match(drawChart(missing, envOf(one)).says, /No run shown has a track "no-such-track"\./);
  assert.deepEqual(niceTicks(-64, 64, 3), [-50, 0, 50]);
  assert.deepEqual(niceTicks(0, 3.5, 7), [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5]);
  // The charts' own section of the document is held to its own table of kinds. Its examples (a chart in the form, an
  // address and the commands' requests, each of the fixture it names) are read from the document itself and drawn
  // of that fixture: none is refused by its kind, and none names a kind the table has not. (Its chart in the form
  // once put two units on one line, which the table beside it refuses.)
  const examples = sectionExamples(), shaft = await openRuns(path.join(packages, examples.fixture)), formed = readCharts([examples.form]);
  assert.deepEqual([examples.fixture, formed.problems], ["driven-shaft", []]);
  for (const charts of [formatCharts(formed), examples.address, ...examples.commands]) {
    const drawn = await chartSheet({ ...shaft, charts }).catch((error) => ({ refused: error.lines ?? String(error) }));
    assert.deepEqual([drawn.refused ?? null, drawn.notes], [null, []], charts);
  }
  // That chart in the form gives a scale, as an address may: asked by a hint it is a breach, and with no scale none.
  const { scale: itsScale, ...unscaled } = examples.form;
  assert.deepEqual([Array.isArray(itsScale), readCharts([examples.form], { asks: "hint" }).breaches.length, readCharts([unscaled], { asks: "hint" }).breaches], [true, 1, []]);

  // A quantity kept at its saved samples only is drawn as its samples, and the chart says so under itself. The
  // stock's package: its second run keeps the total so, 65 samples a sixteenth of a second apart, sample n being
  // n / 2 pN nm. With that run alone, on 640 pixels (10 a sample) and a scale from 0 to 32 over 90 of the plot's 100
  // pixels: 65 marks and no line, sample 16 at (160, 95 - 8 * 90 / 32) and the last at (640, 5).
  const kept = await contextFor("busy-stock", ["fast-wheel"]), ofKept = async (context, text = "line(wheel-total)") => { const made = drawChart(await specOf(chartOf(text), context), envOf(context)); return { made, marks: marksOf(made.items) }; };
  const joinedOf = (marks, arm) => marks.filter((item) => item.kind === "path" && item.cls === `ch-line ch-arm-${arm}`).flatMap((item) => item.lines), marksIn = (marks, kind, arm) => marks.filter((item) => item.kind === kind && item.cls === `${kind === "dots" ? "ch-dots" : "ch-marks"} ch-sampled ch-arm-${arm}`);
  const alone = await ofKept(kept), spots = marksIn(alone.marks, "dots", 0);
  assert.deepEqual([joinedOf(alone.marks, 0), marksIn(alone.marks, "path", 0), spots.length, spots[0].points.length / 2, [...spots[0].points.slice(32, 34)], [...spots[0].points.slice(-2)], spots[0].r, alone.made.refused], [[], [], 1, 65, [160, 72.5], [640, 5], 2.2, null]);
  const KEPT = "kept at its saved samples only: each saved sample is drawn as a mark at its time, and nothing is drawn between two of them.";
  assert.ok(alone.made.notes.includes(`A total is ${KEPT}`), alone.made.notes.join(" | "));
  // With both runs shown, the first run's total, which its policy joins, is a line, and the second run's is marks,
  // the smaller of the two sizes; the chart says which run's.
  const both = await ofKept(await contextFor("busy-stock"));
  assert.deepEqual([joinedOf(both.marks, 0).length, joinedOf(both.marks, 1), marksIn(both.marks, "dots", 0), marksIn(both.marks, "dots", 1).map((item) => [item.points.length / 2, item.r])], [1, [], [], [[65, 1.4]]]);
  assert.ok(both.made.notes.includes(`A total (Five turns a second) is ${KEPT}`), both.made.notes.join(" | "));
  // On 32 pixels the 65 samples outnumber the columns: column c holds samples 2 c and 2 c + 1 (the last also the
  // 65th), and is one upright mark from its least to its greatest, c to c + 1/2 pN nm; no column is joined to the next.
  const narrow = await ofKept(await contextFor("busy-stock", ["fast-wheel"], { width: GUTTER + PAD + 32 })), upright = marksIn(narrow.marks, "path", 0);
  assert.deepEqual([joinedOf(narrow.marks, 0), marksIn(narrow.marks, "dots", 0), upright.length, upright[0].lines.length, [...upright[0].lines[0]], [...upright[0].lines[31]]], [[], [], 1, 32, [0.5, 95 - 0.5 * (90 / 32), 0.5, 95], [31.5, 5, 31.5, 95 - 31 * (90 / 32)]]);
  assert.ok(narrow.made.notes.includes(`A total is ${KEPT} More saved samples than pixel columns (up to 65 in 32): each column that holds samples draws one upright mark from the least to the greatest saved value in it, so no extreme is lost, and no column is joined to the next.`), narrow.made.notes.join(" | "));
  // As a row among rows it is marks too, and says so.
  const asRow = await ofKept(kept, "rows(wheel-total,wheel-level)");
  assert.deepEqual([joinedOf(asRow.marks, 0).length, marksIn(asRow.marks, "dots", 0).map((item) => item.points.length / 2), asRow.made.notes.includes(`A total is ${KEPT}`)], [1, [65], true]);
  // A mark's size: the first run's the larger, under the second's, so that where two runs' samples are at one place
  // both are seen; and smaller where the samples stand close, a pixel left between two (six across 30 pixels are 5
  // apart: a radius of 2), and never finer than the run's own line, 2.6 and 1.4 pixels wide.
  assert.deepEqual([markRadius(0, 640, 65), markRadius(1, 640, 65), markRadius(0, 30, 6), markRadius(0, 30, 10), markRadius(0, 30, 30), markRadius(1, 30, 30), MARK_RADII[0] > MARK_RADII[1]], [2.2, 1.4, 2, 1.3, 1.3, 0.7, true]);
  // Where the marks then stand less than a pixel apart, they run together to the eye, and the chart says so: ten
  // samples a second apart across 30 pixels, 3 apart, each 2.6 across.
  const ten = series([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [0, 2, 1, 3, 0, 2, 1, 3, 0, 2], { sampled: [0] });
  const crowded = new KINDS.line({ kind: "line", label: null, asked: 1, scale: null, rows: [{ of: 0, name: "A value", label: "A value", unit: "1", categories: null, said: null, lacking: [], parts: [{ arm: 0, series: ten, shift: 0, extent: extentOf(ten) }] }] }).build(envOf({ arms: [{ label: "One" }], start: 0, end: 9, width: GUTTER + PAD + 30, theme: THEMES.light }));
  assert.deepEqual([marksOf(crowded.items).filter((item) => item.kind === "dots").map((item) => [item.r, item.points.length / 2]), crowded.notes], [[[1.3, 10]], ["A value is kept at its saved samples only: each saved sample is drawn as a mark at its time, and nothing is drawn between two of them. The marks stand less than a pixel apart here (up to 10 across 30 pixels) and run together to the eye: a shorter stretch of time shows each of them."]]);
  // By hand, two runs with the same four samples kept so: the first run's marks are drawn first and larger, the
  // second's over them and smaller, at the same places.
  const same4 = series([0, 1, 2, 3], [0, 2, 1, 3], { sampled: [0] }), twoRuns = { ...envOf({ arms: [{ label: "One" }, { label: "Two" }], start: 0, end: 3, width: GUTTER + PAD + 30, theme: THEMES.light }) };
  const twice = new KINDS.line({ kind: "line", label: null, asked: 1, scale: null, rows: [{ of: 0, name: "A value", label: "A value", unit: "1", categories: null, said: null, lacking: [], parts: [0, 1].map((arm) => ({ arm, series: same4, shift: 0, extent: extentOf(same4) })) }] }).build(twoRuns);
  const twiceDots = marksOf(twice.items).filter((item) => item.kind === "dots");
  assert.deepEqual(twiceDots.map((item) => [item.cls, item.r, [...item.points].filter((_, k) => k % 2 === 0)]), [["ch-dots ch-sampled ch-arm-0", 2.2, [0, 10, 20, 30]], ["ch-dots ch-sampled ch-arm-1", 1.4, [0, 10, 20, 30]]]);
  assert.ok(twice.notes.includes(`A value (One); A value (Two) are kept at their saved samples only: each saved sample is drawn as a mark at its time, and nothing is drawn between two of them.`), twice.notes.join(" | "));
  // A track kept so in part is said to be: its joined segment's samples are marks too.
  const partly = series([0, 1, 2, 3], [0, 2, 1, 3], { segs: [0, 2], sampled: [1] });
  const inPart = new KINDS.line({ kind: "line", label: null, asked: 1, scale: null, rows: [{ of: 0, name: "A value", label: "A value", unit: "1", categories: null, said: null, lacking: [], parts: [{ arm: 0, series: partly, shift: 0, extent: extentOf(partly) }] }] }).build({ ...twoRuns, arms: [{ label: "One" }] });
  assert.ok(inPart.notes.includes("A value, in part of the run and drawn so throughout, is kept at its saved samples only: each saved sample is drawn as a mark at its time, and nothing is drawn between two of them."), inPart.notes.join(" | "));
  // A mark carries no dash. With two runs, where the tone is the run's, one quantity drawn as marks among lines is
  // told by that; two are not, and are drawn as rows. In one run each has its own tone.
  const markedRow = { unit: "pN", categories: null, parts: [{ series: same4 }] }, joinedRow = { unit: "pN", categories: null, parts: [{ series: series([0, 1], [0, 1]) }] };
  assert.deepEqual([KINDS.line.refuses([markedRow, markedRow], 2), KINDS.line.refuses([markedRow, joinedRow], 2), KINDS.line.refuses([markedRow, markedRow], 1), defaultKind([markedRow, markedRow], 2)], ["2 quantities kept at their saved samples only are drawn as marks, which carry no dash to tell them apart on one axis of two runs. Chart them as rows, or in charts of their own.", null, null, "rows"]);
});

test("one quantity against another is drawn at the times both were saved, compared exactly, and says how many those are", async () => {
  // By hand: times 0, 1, 2 and 3 s against 0, 1.5, 2 and 3 s share 0, 2 and 3 s.
  let found = matchesOf(series([0, 1, 2, 3], [10, 11, 12, 13]), series([0, 1.5, 2, 3], [20, 21, 22, 23]));
  assert.deepEqual([[...found.a], [...found.b], found.ofA, found.ofB], [[0, 2, 3], [0, 2, 3], 4, 4]);
  // A sample missing from either is no pair.
  found = matchesOf(series([0, 1, 2], [1, 2, 3], { ok: [1, 0, 1] }), series([0, 1, 2], [4, 5, 6], { ok: [1, 1, 0] }));
  assert.deepEqual([[...found.a], [...found.b], found.ofA, found.ofB], [[0], [0], 2, 2]);
  // A cut saves a time twice, just before and at: both saved twice, the two states are matched each to each; saved
  // twice in one only, the state at the time is the one matched.
  found = matchesOf(series([0, 1, 1, 2], [1, 2, 3, 4], { segs: [0, 2] }), series([0, 1, 1, 2], [5, 6, 7, 8], { segs: [0, 2] }));
  assert.deepEqual([[...found.a], [...found.b]], [[0, 1, 2, 3], [0, 1, 2, 3]]);
  found = matchesOf(series([0, 1, 1, 2], [1, 2, 3, 4], { segs: [0, 2] }), series([0, 1, 2], [5, 6, 7]));
  assert.deepEqual([[...found.a], [...found.b]], [[0, 2, 3], [0, 1, 2]]);
  // No time in common: no pair, whatever lies between.
  assert.equal(matchesOf(series([0, 1], [1, 2]), series([0.5, 1.5], [1, 2])).a.length, 0);
  // The package: the first part's load is saved 65 times, 1/16 s apart, and the total 2,049 times, 1/512 s apart. Every
  // time of the first is a time of the second (n / 16 = 32 n / 512), so 65 pairs: the load n // 6 against the total 4 t.
  const one = await contextFor("busy-parts", ["slow-wheel"]), spec = await specOf(chartOf("pair(part-load,wheel-total)"), one), made = drawChart(spec, envOf(one));
  assert.equal(made.title, "A total (pN nm) against Load of the first part");
  assert.match(made.notes.join(" "), /^65 times are saved in both \(Load of the first part has 65 saved samples, A total 2,049\), compared exactly\. A sample with no sample of the other at its own time is not drawn, and nothing is read between samples\.$/);
  assert.equal(made.timed, false);
  // The pair saved last at or before 1 s is the one at 1 s (sample 16 of the load, 16 // 6 = 2, the total 4): where the
  // load is 2 of 0 to 10 across and the total 4 of 0 to 16 up.
  const at = made.markerAt(0, 1), plot = made.plot;
  assert.equal(at.time, 1);
  assert.ok(Math.abs(at.x - (plot.x + 5 + (2 / 10) * (plot.w - 10))) < 1e-9 && Math.abs(at.y - (plot.y + plot.h - 5 - (4 / 16) * (plot.h - 10))) < 1e-9, JSON.stringify(at));
  assert.equal(made.timeNear(at.x + 1, at.y - 1), 1);
  assert.equal(made.markerAt(0, -1), null);
  // A stretch of time shown keeps only the pairs in it, and says how many: 1 s to 2 s holds samples 16 to 32, 17 pairs.
  const zoomed = await contextFor("busy-parts", ["slow-wheel"], { window: [1, 2] });
  assert.match(drawChart(await specOf(chartOf("pair(part-load,wheel-total)"), zoomed), envOf(zoomed)).notes.join(" "), /65 times are saved in both .*; 17 of them lie in the stretch of time shown\./);
  // A pair takes exactly two series, the first across and the second up (docs/spatial_replay_v2/PRESENTATION.md, "A
  // chart"). The stock is one quantity of two parts: one series of it is two rows, and is one series still. It is
  // refused in words where the chart would stand, and nothing is drawn of it.
  const stocked = await contextFor("busy-stock", ["slow-wheel"]);
  const asPair = async (text) => {
    const asked = await specOf(chartOf(text), stocked), drawn = drawChart(asked, envOf(stocked));
    return [asked.asked, asked.rows.map((row) => row.of), drawn.refused, drawn.plot ? drawn.title : null];
  };
  const TWO = "One quantity against another takes exactly two series, the first across and the second up";
  assert.deepEqual(await asPair("pair(part-stock/bolts)"), [1, [0, 0], `${TWO}: this chart asks for 1. A series that names no part is every part of its track, and is still one series.`, null]);
  assert.deepEqual(await asPair("pair(part-load)"), [1, [0], `${TWO}: this chart asks for 1.`, null]);
  assert.deepEqual(await asPair("pair(part-load,wheel-total,wheel-level)"), [3, [0, 1, 2], `${TWO}: this chart asks for 3.`, null]);
  // Three asked for, of which one cannot be charted: two rows, and no pair for that.
  assert.deepEqual(await asPair("pair(part-load,no-such-track,wheel-total)"), [3, [0, 2], `${TWO}: this chart asks for 3.`, null]);
  // Two asked for: one of them of two parts, and one that cannot be charted. No pair either.
  assert.deepEqual(await asPair("pair(part-stock/bolts,part-load)"), [2, [0, 0, 1], "One quantity against another takes one part of each of its two series: a series that names no part is every part of its track. Name the part (track@part).", null]);
  assert.deepEqual(await asPair("pair(part-load,no-such-track)"), [2, [0], "One quantity against another needs both of its two series, and one of them cannot be charted here.", null]);
  // Each of the two parts named: a pair, the first across and the second up.
  assert.deepEqual(await asPair("pair(part-stock@part-1/bolts,part-stock@part-0/bolts)"), [2, [0, 1], null, "Stock: Bolts · Part 1 against Stock: Bolts · Part 2"]);
  // Asked with no word of how many series the chart names, the rule refuses: two rows alone are no pair.
  assert.equal(KINDS.pair.refuses([{ of: 0 }, { of: 1 }]), `${TWO}.`);
  assert.equal(KINDS.pair.refuses([{ of: 0 }, { of: 1 }], 1, 2), null);
  // The table of a pair refused is no table of pairs: every saved sample of each row, the load's 65 and the total's 2,049.
  const loose = csvOf([await specOf(chartOf("pair(part-load,no-such-track,wheel-total)"), one)], one).join("").split("\n").filter((line) => line && !line.startsWith("#"));
  assert.equal(loose.length - 1, 65 + 2049);
  // Where either of the two is kept at its saved samples only, it has no value between two samples, so no pair is
  // joined to the next: each is a mark of its own, and the chart says so. The stock's package: the load against the
  // total, 65 pairs in each run. The first run joins its total, and its pairs are one line; the second keeps it at
  // its samples only, and its pairs are 65 marks with no line.
  const pairsOf = async (id) => {
    const context = await contextFor("busy-stock", [id]), drawn = drawChart(await specOf(chartOf("pair(part-load,wheel-total)"), context), envOf(context)), marks = marksOf(drawn.items);
    return [marks.filter((item) => item.kind === "path" && item.cls?.startsWith("ch-line")).flatMap((item) => item.lines).map((line) => line.length / 2), marks.filter((item) => item.kind === "dots").map((item) => item.points.length / 2), drawn.notes[0].endsWith(" A total is kept at its saved samples only: each pair is a mark of its own, and none is joined to the next.")];
  };
  assert.deepEqual([await pairsOf("slow-wheel"), await pairsOf("fast-wheel")], [[[65], [], false], [[], [65], true]]);
});

test("a rate is the difference between saved samples that follow one another, by hand, and is said to be the viewer's", async () => {
  // 0, 1, 4 and 4 at 0, 0.5, 1 and 2 s: (1 - 0) / 0.5 = 2, (4 - 1) / 0.5 = 6, (4 - 4) / 1 = 0. The last sample starts no
  // difference: it closes the last step, at the rate before it.
  let rate = rateOf(series([0, 0.5, 1, 2], [0, 1, 4, 4]));
  assert.deepEqual([[...rate.v], [...rate.ok], [...rate.closes], rate.held], [[2, 6, 0, 0], [1, 1, 1, 1], [0, 0, 0, 1], true]);
  // The second sample missing: no difference reaches it or leaves it; the third to the fourth still gives one.
  rate = rateOf(series([0, 0.5, 1, 2], [0, 1, 4, 4], { ok: [1, 0, 1, 1] }));
  assert.deepEqual([[...rate.ok], rate.v[2], [...rate.closes]], [[0, 0, 1, 1], 0, [0, 0, 0, 1]]);
  // Two segments: no difference is taken across the boundary between them.
  rate = rateOf(series([0, 0.5, 1, 2], [0, 1, 4, 4], { segs: [0, 2] }));
  assert.deepEqual([[...rate.v], [...rate.ok], [...rate.closes]], [[2, 2, 0, 0], [1, 1, 1, 1], [0, 1, 0, 1]]);
  // Turns from an angle: a whole turn, 2 pi, in one second is one turn a second.
  assert.deepEqual([...rateOf(series([0, 1], [0, 2 * Math.PI]), { per: 2 * Math.PI }).v], [1, 1]);
  // Drawn as what it is: held from the earlier sample to the later, and the last step closed.
  assert.deepEqual(lines(trace(rateOf(series([0, 0.5, 1, 2], [0, 1, 4, 4])), { from: 0, to: 2, width: 20, yAt: 10, yPer: -1 })), [[0, 8, 5, 8, 5, 4, 10, 4, 10, 10, 20, 10]]);
  // Nothing is worked out of a series kept at its saved samples only (sample_only): it has no value between two of
  // them, so a difference over the time between them is of nothing. One segment kept so is enough: no sample, and why.
  rate = rateOf(series([0, 0.5, 1, 2], [0, 1, 4, 4], { segs: [0, 2], sampled: [1] }));
  assert.deepEqual([rate.n, rate.t.length, rate.v.length, extentOf(rate).count, rate.note], [0, 0, 0, 0, "It is kept at its saved samples only: nothing is worked out between them."]);
  // So of a track: what can be worked out of it is nothing where any of its entries says so.
  const entries = (...policies) => new Map(policies.map((value, g) => [`s${g}`, { policy: { value } }]));
  const tally = (...policies) => ({ kind: "quantity", declared: { quantity: { role: "cumulative" } }, entries: entries(...policies) });
  assert.deepEqual([workedOf({ kind: "phase", entries: entries("phase_linear", "hold") }), workedOf({ kind: "phase", entries: entries("phase_linear", "sample_only") }), workedOf(tally("linear")), workedOf(tally("sample_only")), workedOf(tally("linear", "sample_only", "hold"))], [["rate", "turns"], [], ["rate"], [], []]);
  // The stock's package: its second run keeps the total at its saved samples only, and its first joins them. With the
  // second run alone no rate is charted, it is said why where the chart would stand, and the lists offer none.
  const kept = await contextFor("busy-stock", ["fast-wheel"]), mixed = await contextFor("busy-stock");
  const none = await specOf(chartOf("line(wheel-total~rate)"), kept);
  assert.deepEqual([none.rows.length, none.problems], [0, ["A rate is never worked out of a quantity kept at its saved samples only: A total has no value between two of them."]]);
  assert.equal(drawChart(none, envOf(kept)).refused, none.problems[0]);
  assert.deepEqual([offered(kept.runs).find((item) => item.track_id === "wheel-total").worked, offered(kept.runs).find((item) => item.track_id === "wheel-angle").worked], [[], ["rate", "turns"]]);
  // The total itself is still charted there, its 65 saved samples as saved.
  const plain = await specOf(chartOf("line(wheel-total)"), kept);
  assert.deepEqual([plain.problems, plain.rows[0].parts[0].series.n, plain.rows[0].parts[0].series.sampleOnly, drawChart(plain, envOf(kept)).refused], [[], 65, true, null]);
  // With both runs shown the rate is the first run's, 4 pN nm a second; the second run is left out of it, and named under the chart with why.
  const half = await specOf(chartOf("line(wheel-total~rate)"), mixed), halfDrawn = drawChart(half, envOf(mixed));
  assert.deepEqual([half.problems, half.rows[0].parts.map((part) => [part.run, part.extent.low, part.extent.high]), half.rows[0].lacking], [[], [["slow-wheel", 4, 4]], ["Five turns a second: this run keeps A total at its saved samples only, and nothing is worked out of it."]]);
  assert.ok(halfDrawn.refused === null && halfDrawn.notes.includes(half.rows[0].lacking[0]), halfDrawn.notes.join(" | "));
  // The same with the runs the other way about, the run that keeps its samples only first: the rate is the second
  // run's, drawn as the second run, and the first is named under the chart. The lists offer the rate in either order,
  // since one of the runs shown can have it worked out.
  const turned = await contextFor("busy-stock", ["fast-wheel", "slow-wheel"]), other = await specOf(chartOf("line(wheel-total~rate)"), turned);
  assert.deepEqual([other.problems, other.rows[0].parts.map((part) => [part.arm, part.run, part.extent.low, part.extent.high]), other.rows[0].lacking, drawChart(other, envOf(turned)).refused], [[], [[1, "slow-wheel", 4, 4]], ["Five turns a second: this run keeps A total at its saved samples only, and nothing is worked out of it."], null]);
  assert.deepEqual([mixed, turned].map((shown) => offered(shown.runs).find((item) => item.track_id === "wheel-total").worked), [["rate"], ["rate"]]);
  // The package's wheel makes 3 turns a second until 2 s and 6 from then on, and its total rises by 4 pN nm a second.
  const one = await contextFor("busy-parts", ["slow-wheel"]);
  const turns = await specOf(chartOf("line(wheel-angle~turns)"), one), total = await specOf(chartOf("line(wheel-total~rate)"), one);
  const found = turns.rows[0].parts[0].series, middle = 1024;
  assert.deepEqual([turns.rows[0].label, turns.rows[0].unit, total.rows[0].label, total.rows[0].unit], ["Shaft angle: turns a second", "turns/s", "A total: rate of change", "pN nm/s"]);
  for (let n = 0; n < found.n - 1; n += 1) assert.ok(Math.abs(found.v[n] - (n < middle ? 3 : 6)) < 1e-9, `the turns a second from sample ${n}: ${found.v[n]}`);
  for (let n = 0; n < found.n - 1; n += 1) assert.ok(Math.abs(total.rows[0].parts[0].series.v[n] - 4) < 1e-9);
  // By hand from the saved samples themselves, at one place: the angle of samples 10 and 11, 1/512 s apart.
  const angle = await one.series.read(one.runs[0], "wheel-angle");
  assert.equal(found.v[10], (angle.v[11] - angle.v[10]) / (angle.t[11] - angle.t[10]) / (2 * Math.PI));
  assert.match(turns.rows[0].said, /^Shaft angle: turns a second is worked out by the viewer from saved samples: between two saved samples that follow one another, the later value less the earlier, over the time between them, over 2π \(one turn\)\. It is held from the earlier sample to the later\. Nothing is smoothed\.$/);
  const made = drawChart(turns, envOf(one));
  assert.match(made.notes.join(" "), /worked out by the viewer from saved samples/);
  assert.match(made.says, /^Shaft angle: turns a second · 3 to 6 turns\/s\./);
  // A rate is offered of a cumulative quantity and of an angle, and of nothing else.
  assert.deepEqual((await specOf(chartOf("line(wheel-level~rate)"), one)).problems, ["A rate is worked out of a cumulative quantity or an unwrapped angle: A level is not one."]);
  assert.deepEqual((await specOf(chartOf("line(wheel-total~turns)"), one)).problems, ["Turns a second are worked out of an unwrapped angle: A total is not one."]);
  assert.deepEqual(offered(one.runs).map((item) => [item.track_id, item.entity_id, item.category, item.held, item.worked.join("+")]).filter((item) => !item[0].startsWith("part-state")), [["wheel-angle", "shaft-0", false, false, "rate+turns"], ["wheel-level", "shaft-0", false, false, ""], ["wheel-total", "shaft-0", false, false, "rate"], ["wheel-mode", "shaft-0", true, true, ""], ["part-load", "part-0", false, true, ""], ["gate-state", "body-0", true, true, ""]]);
});

test("the address's grammar: charts, entities, what is worked out, a scale and a stretch of time are read back as written", () => {
  const text = "line(wheel-level);line(wheel-angle~turns,wheel-angle~rate)!y(-2.5,1e-7);strip(part-state@part-0,part-state@part-4)!id(two-parts);(part-load,gate-state)!label(Load%2C%20and%20the%20gate%20%28both%29);pair(wheel-angle,wheel-total);t(0.5,2)";
  const one = (track_id, more = {}) => ({ track_id, entity_id: null, member_id: null, worked: null, ...more });
  const read = parseCharts(text);
  // Each chart is in the one form for what is charted. With no id written it has the id of its place; with no kind, none.
  assert.deepEqual(read, {
    charts: [
      { chart_id: "chart-1", label: null, kind: "line", series: [one("wheel-level")], scale: null },
      { chart_id: "chart-2", label: null, kind: "line", series: [one("wheel-angle", { worked: "turns" }), one("wheel-angle", { worked: "rate" })], scale: [-2.5, 1e-7] },
      { chart_id: "two-parts", label: null, kind: "strip", series: [one("part-state", { entity_id: "part-0" }), one("part-state", { entity_id: "part-4" })], scale: null },
      { chart_id: "chart-4", label: "Load, and the gate (both)", kind: null, series: [one("part-load"), one("gate-state")], scale: null },
      { chart_id: "chart-5", label: null, kind: "pair", series: [one("wheel-angle"), one("wheel-total")], scale: null },
    ],
    window: [0.5, 2],
    problems: [],
  });
  // Written again it is the same text, and read again the same charts.
  assert.equal(formatCharts(read), text);
  assert.deepEqual(parseCharts(formatCharts(read)), read);
  // Through an address: what a page writes into its query is read back as the same.
  const url = new URL("http://localhost/");
  url.searchParams.set("charts", text);
  assert.deepEqual(parseCharts(new URL(url.href).searchParams.get("charts")), read);
  // A hint and an address are two spellings of one thing. The charts of the worked example of
  // docs/spatial_replay_v2/PRESENTATION.md are read here from the document itself (`workedExample`, above), so that
  // the document and this test cannot part: given as a package would give them, a hint, they are read by the one
  // reader with no breach, into what the document says and nothing more; and the same charts spelled as an address
  // are read into the same charts.
  const hinted = workedExample().charts, fromHint = readCharts(hinted, { asks: "hint" });
  assert.ok(Array.isArray(hinted) && hinted.length > 0, "the worked example has charts");
  assert.deepEqual(fromHint, { charts: hinted.map((chart) => ({ chart_id: chart.chart_id, label: chart.label ?? null, kind: chart.kind ?? null, series: chart.series.map((series) => one(series.track_id, { entity_id: series.entity_id ?? null, member_id: series.member_id ?? null, worked: series.worked ?? null })), scale: null })), problems: [], breaches: [] });
  // The reader forgives a word that is no kind, and draws its default; a recorder would refuse the word, and the
  // document's own example is held as a recorder would hold it: every kind it names is one of the table's.
  for (const chart of hinted) assert.ok(chart.kind === undefined || Object.hasOwn(KINDS, chart.kind), `${chart.chart_id}: ${JSON.stringify(chart.kind)} is a kind of the table (${Object.keys(KINDS).join(", ")})`);
  const spelled = formatCharts(fromHint);
  assert.deepEqual(parseCharts(spelled), { charts: fromHint.charts, window: null, problems: [] });
  url.searchParams.set("charts", spelled);
  assert.deepEqual(parseCharts(new URL(url.href).searchParams.get("charts")).charts, fromHint.charts);
  // The form also names one entity of a track of several, and one member of a quantity with members; an entity may be
  // a member of a population, whose id holds a colon (docs/spatial_replay_v2/POPULATIONS.md): the grammar keeps no
  // colon for itself, and none of the three marks an id holds.
  const members = "line(amount@cells:17/atp~rate,a.b_c-d@e.f)";
  assert.deepEqual(parseCharts(members).charts[0].series, [{ track_id: "amount", entity_id: "cells:17", member_id: "atp", worked: "rate" }, one("a.b_c-d", { entity_id: "e.f" })]);
  assert.equal(formatCharts(parseCharts(members)), members);
  assert.deepEqual(readCharts([{ series: [{ track_id: "amount", entity_id: "cells:17", member_id: "atp" }] }]).charts[0].series, [{ track_id: "amount", entity_id: "cells:17", member_id: "atp", worked: null }]);
  for (const mark of [":", ".", "_", "-", "?", "&", "=", "#", "+", "%"]) assert.ok(!formatCharts(read).replace(/%[0-9A-F]{2}/g, "").replace(/-?\d+(\.\d+)?(e-?\d+)?/g, "").replace(/[A-Za-z0-9]+([._-][A-Za-z0-9]+)*/g, "").includes(mark), `the grammar uses no "${mark}" of its own`); // with the escapes, the numbers and the ids taken out, what is left is the grammar's own marks
  // Every 64-bit number reads back as itself: a time is compared exactly, so it may not change on the way. No "+" is
  // written in an exponent, which an address would read as a space.
  for (const pair of [[0.1, 0.30000000000000004], [-1e21, 1e21], [5e-324, 1.7976931348623157e308], [1 / 3, 2 / 3]]) {
    const written = formatCharts({ charts: [{ chart_id: "chart-1", kind: "line", series: [one("a")], scale: pair }], window: pair });
    assert.ok(!written.includes("+"), written);
    assert.deepEqual([parseCharts(written).charts[0].scale, parseCharts(written).window], [pair, pair]);
  }
  // A label's words hold none of the grammar's marks once written, whatever they are.
  const awkward = "a;b(c),d@e/f~g!h and 100% «so»";
  assert.equal(parseCharts(formatCharts({ charts: [{ chart_id: "chart-1", label: awkward, kind: null, series: [one("a")] }] })).charts[0].label, awkward);
  assert.equal(formatCharts({ charts: [], window: null }), "");
  assert.deepEqual(parseCharts(""), { charts: [], window: null, problems: [] });
  // The charts closed (`none`, the whole value): no chart and no problem, read back as written; never a chart, whose
  // words are in brackets; beside other parts it is a part not read, said in the words any such part has.
  assert.deepEqual([parseCharts("none"), formatCharts({ closed: true }), formatCharts(parseCharts("none"))], [{ charts: [], window: null, problems: [], closed: true }, "none", "none"]);
  assert.deepEqual(parseCharts("none;line(a)"), { charts: [{ chart_id: "chart-1", label: null, kind: "line", series: [one("a")], scale: null }], window: null, problems: ['"none" is not a chart: a kind, then in brackets what is charted, as in line(a-track).'] });
  // The ids the viewer gives follow the charts' places again when one is taken away; an id that was given is kept.
  assert.deepEqual(renumbered(read.charts.slice(1)).map((chart) => chart.chart_id), ["chart-1", "two-parts", "chart-3", "chart-4"]);
  // What cannot be read is left out and said, each in words, in the order written; the rest is read. A kind the viewer
  // has not is no fault of the spelling: the chart is read, and drawn as the default for what it charts.
  const bad = parseCharts("line(a);bars(a);line();strip(a@);line(a~speed);line(a)!y(2,1);t(3,1);line:a;line(a)!z(1);line(b)!id(chart-1);pair(a,b)");
  assert.deepEqual(bad.charts.map((chart) => [chart.chart_id, chart.kind]), [["chart-1", "line"], ["chart-2", "bars"], ["chart-3", "pair"]]);
  assert.equal(bad.window, null);
  assert.deepEqual(bad.problems, [
    '"line()" charts nothing: it names at least one track.',
    '"strip(a@)" names a series that is not a track, a track of one entity (@), a member of a quantity (/), or one of them worked out (~rate or ~turns): "a@".',
    '"line(a~speed)" names a series that is not a track, a track of one entity (@), a member of a quantity (/), or one of them worked out (~rate or ~turns): "a~speed".',
    '"!y(2,1)" in "line(a)!y(2,1)" is not a scale: two numbers, the lesser first, as in !y(0,64).',
    '"t(3,1)" is not a stretch of time: two numbers, the earlier first, as in t(0.5,2).',
    '"line:a" is not a chart: a kind, then in brackets what is charted, as in line(a-track).',
    '"!z(1)" in "line(a)!z(1)" is no option of a chart: one of !id(), !label() and !y().',
    '"line(b)!id(chart-1)" has the id "chart-1", which a chart before it has: it is left out.',
  ]);
  assert.deepEqual(readCharts([null, { series: [] }, { chart_id: "a b", series: [{ track_id: "a" }] }, { series: [{ track_id: "a" }], scale: [2, 1] }]).problems, ["Chart 1 is not a chart: an object with what it charts.", "Chart 2 charts nothing: it names at least one track.", 'Chart 3 has an id that is not one ("a b"): letters and digits joined by ".", "_" or "-".', "Chart 4 has a scale that is not one: two numbers, the lesser first."]);

  // Who asks. The one reader is told whether an address or a package's hint asks. A scale's range is the address's
  // and the visitor's alone (docs/spatial_replay_v2/PRESENTATION.md, "A chart"): an address's is read; a hint's is a
  // breach of its document's meaning, for which the document is dropped whole, so the reader gives no chart of it.
  const speed = { chart_id: "speed", series: [{ track_id: "speed" }] }, hint = (...forms) => readCharts(forms, { asks: "hint" });
  assert.deepEqual(readCharts([{ ...speed, scale: [0, 64] }], { asks: "address" }), { charts: [{ chart_id: "speed", label: null, kind: null, series: [one("speed")], scale: [0, 64] }], problems: [], breaches: [] });
  assert.deepEqual(hint(speed, { ...speed, chart_id: "scaled", scale: [0, 64] }), { charts: [], problems: [], breaches: ["Chart 2 gives a scale: a scale's range is the address's and the visitor's, never a package's."] });
  // Whatever the scale holds: the field is not a hint's to give.
  assert.deepEqual(hint({ ...speed, scale: null }).breaches, ["Chart 1 gives a scale: a scale's range is the address's and the visitor's, never a package's."]);
  // With no breach a hint's charts are read as an address's are, and have no scale.
  assert.deepEqual(hint(speed, { chart_id: "both", kind: "pair", series: [{ track_id: "a" }, { track_id: "b", entity_id: "cells:17", worked: "rate" }] }), { charts: [{ chart_id: "speed", label: null, kind: null, series: [one("speed")], scale: null }, { chart_id: "both", label: null, kind: "pair", series: [one("a"), one("b", { entity_id: "cells:17", worked: "rate" })], scale: null }], problems: [], breaches: [] });
  // What else is wrong in the document itself is a breach too: a chart with no id of its own, an id used twice, a
  // pair of other than two series, a word of `worked` that is not one of the two, no series, a field of another type.
  const three = [{ track_id: "a" }, { track_id: "b" }, { track_id: "c" }];
  for (const [forms, says] of [
    [[{ series: [{ track_id: "speed" }] }], "Chart 1 has no id: a chart of a hint names its own (chart_id)."],
    [[speed, speed], 'Chart 2 has the id "speed", which a chart before it has.'],
    [[{ chart_id: "one", kind: "pair", series: three.slice(0, 1) }], "Chart 1 is a pair of 1 series: one quantity against another takes exactly two, the first across and the second up."],
    [[{ chart_id: "one", kind: "pair", series: three }], "Chart 1 is a pair of 3 series: one quantity against another takes exactly two, the first across and the second up."],
    [[{ chart_id: "one", series: [{ track_id: "a", worked: "speed" }] }], 'Chart 1 names a series that is not a track, a track of one entity (@), a member of a quantity (/), or one of them worked out (~rate or ~turns): {"track_id":"a","worked":"speed"}.'],
    [[{ chart_id: "one", series: [] }], "Chart 1 charts nothing: it names at least one track."],
    [[{ chart_id: "one", label: 5, series: three }], "Chart 1 has a label that is not words."],
    [[{ chart_id: "one", kind: ["line"], series: three }], "Chart 1 has a kind that is not a word."],
    [["line(speed)"], "Chart 1 is not a chart: an object with what it charts."],
  ]) assert.deepEqual(readCharts(forms, { asks: "hint" }), { charts: [], problems: [], breaches: [says] }, says);
  assert.deepEqual(readCharts({ charts: [speed] }, { asks: "hint" }), { charts: [], problems: [], breaches: ["The charts are not a list."] });
  // A word that is no kind of the table is no breach (it is drawn as the viewer's default, and the chart says so).
  assert.deepEqual([hint({ ...speed, kind: "bars" }).charts[0].kind, hint({ ...speed, kind: "bars" }).breaches], ["bars", []]);
  // An address is held to none of the three: a chart with no id has its place's, and a pair of one series is read,
  // to stand refused in words where it would be drawn (the test of a pair, above).
  assert.deepEqual([readCharts([{ kind: "pair", series: three.slice(0, 1) }]).charts.map((chart) => [chart.chart_id, chart.kind, chart.series.length]), parseCharts("pair(a)").problems], [[["chart-1", "pair", 1]], []]);
  // Who asks is one of the two, and nobody else.
  assert.throws(() => readCharts([speed], { asks: "package" }), /who asks is one of address, hint, not "package"/);
});

test("a chart with no kind, or one the viewer has not, is drawn as the default for what it charts; a heading stands over the quantities' own names", async () => {
  const one = await contextFor("busy-parts", ["slow-wheel"]);
  const drawn = async (text) => {
    const spec = await specOf(chartOf(text), one);
    return [spec.kind, spec.notes, drawChart(spec, envOf(one))];
  };
  // Categories alone are a strip; numbers of one unit a line; a number and a category, or two units, rows.
  assert.deepEqual((await drawn("(part-state)")).slice(0, 2), ["strip", []]);
  assert.deepEqual((await drawn("(wheel-level)")).slice(0, 2), ["line", []]);
  assert.deepEqual((await drawn("(wheel-level,wheel-total)")).slice(0, 2), ["rows", []]);
  assert.deepEqual((await drawn("(part-load,gate-state)")).slice(0, 2), ["rows", []]);
  // A word the table does not have (the proposal's example writes "lines") is drawn as the default, and the chart says so.
  const [kind, notes, made] = await drawn("lines(wheel-level)!label(The%20level%2C%20with%20its%20one%20leap)");
  assert.deepEqual([kind, notes], ["line", ['"lines" is no kind of chart this viewer has (line, strip, rows, pair): it is drawn as the viewer\'s default for what it charts.']]);
  assert.equal(made.refused, null);
  assert.match(made.notes.join(" "), /"lines" is no kind of chart this viewer has/);
  // The heading is the chart's; what is charted keeps its own name and range under it.
  const marks = marksOf(made.items);
  assert.deepEqual([marks.find((item) => item.cls === "ch-chart-label").text, marks.find((item) => item.cls === "ch-chart-title").text, made.title], ["The level, with its one leap", "A level · -1 to 50 pN", "The level, with its one leap"]);
  // A member is asked for of a quantity that lists none: said, not drawn. (A quantity that lists members is charted
  // one member at a time: the test of a member below.)
  assert.deepEqual((await specOf(chartOf("line(wheel-level/atp)"), one)).problems, ['A level: a member is asked for ("atp"), and the quantity lists no members.']);
  // A population's track names its population in place of its entities (docs/spatial_replay_v2/POPULATIONS.md), and
  // a population may have twenty thousand members and more. Here the track is made by hand, as its declaration alone
  // would give it, with no population the reader holds behind it (a member read from the fixture `populations` is the
  // next test's). A series of it that names no member is never spread over the population: it is said, and is no row.
  // One that names a member is said not to be charted, and why; one whose id is not a member's written the one way is
  // said to be none. And the lists do not offer a population's members one by one.
  const crowd = { id: "crowd", label: "A crowd", entities: new Map(), tracks: new Map([["body-speed", { id: "body-speed", kind: "quantity", label: "Speed of each body", unit: "um/s", stream: "steps", declared: { population_id: "bodies", quantity: { role: "state" } }, layout: { value: 1 }, axis: "entity", onPoints: false, members: null, categories: null, entries: new Map() }]]) };
  const ofCrowd = async (text) => {
    const asked = await specOf(chartOf(text), { runs: [crowd], arms: [{ label: "A crowd" }], shifts: [0], series: new Series() });
    return [asked.rows.length, asked.problems];
  };
  assert.deepEqual(await ofCrowd("line(body-speed)"), [0, ['Speed of each body is a track of the population "bodies": a series of it names one member of the population, by the member\'s id after the track\'s (body-speed@bodies:…). It is never spread over a population\'s members.']]);
  assert.deepEqual(await ofCrowd("line(body-speed@bodies:17)"), [0, ['Speed of each body is a track of the population "bodies", which the reader does not hold: "bodies:17" is not charted.']]);
  // An id of another population's form is no member of this one; one written another way is refused by the address itself.
  assert.deepEqual(await ofCrowd("line(body-speed@cells:17)"), [0, ['Speed of each body is a track of the population "bodies": "cells:17" is no member\'s id of it, written the one way (as bodies:17).']]);
  assert.deepEqual(parseCharts("line(body-speed@bodies:017)").problems, ['"line(body-speed@bodies:017)" names a series that is not a track, a track of one entity (@), a member of a quantity (/), or one of them worked out (~rate or ~turns): "body-speed@bodies:017".']);
  assert.deepEqual(offered([crowd]), []);
  // The same track with its entities listed is spread over them, as any track is: the rule is of a population alone.
  const listed = { ...crowd, tracks: new Map([["body-speed", { ...crowd.tracks.get("body-speed"), declared: { quantity: { role: "state" } }, entities: ["body-0", "body-1"] }]]) };
  assert.deepEqual(offered([listed]).map((item) => item.entity_id), ["body-0", "body-1"]);
});

test("a member of a population is charted by its id: at its row of each epoch's table, with no value outside its life or where no table lists it, never spread over the members", async () => {
  // By hand (make_replay_fixtures.py, populations): sizes 1 + (n mod 4) + t, sampled every 1/8 s on a stream cut at 0.5 s,
  // whose first segment ends on the state just before it; p0 lists 0, 2, 4, 6, 8, 10 and p1 0, 2, 4, 8, 10, 13, 15, 17.
  // Body 13 is born at 0.5 s into p1 alone; body 2 is retired at 0.75 s and stands in both tables; body 6 divides at 0.5 s
  // and stands in p0 alone. Its seconds: well under one (one fixture packed, three series read); its reason: point 8 of
  // the population's view (a chart of a member's quantity names the member, `track@bodies:17`).
  const one = await contextFor("populations", ["bodies-a"]);
  const rows = async (text) => {
    const spec = await specOf(chartOf(text), one);
    return { problems: spec.problems, rows: spec.rows.map((row) => ({ label: row.label, part: row.part, values: [...row.parts[0].series.v].map((value, k) => (row.parts[0].series.ok[k] ? value : null)), note: row.parts[0].series.note })) };
  };
  const none = [null, null, null, null, null];
  assert.deepEqual(await rows("line(sizes@bodies:13)"), { problems: [], rows: [{ label: "The bodies' sizes · Body 13", part: "Body 13", values: [...none, 2.5, 2.625, 2.75, 2.875, 3], note: null }] });
  assert.deepEqual((await rows("line(sizes@bodies:2)")).rows[0].values, [3, 3.125, 3.25, 3.375, 3.5, 3.5, 3.625, null, null, null]);
  assert.deepEqual((await rows("line(sizes@bodies:6)")).rows[0].values, [3, 3.125, 3.25, 3.375, 3.5, ...none]);
  // A member no table lists, one written another way, and a series that names none: no row, each said in words.
  assert.deepEqual(await rows("line(sizes@bodies:99)"), { problems: [], rows: [{ label: "The bodies' sizes · Body 99", part: "Body 99", values: [], note: 'No table of the population "bodies" in this run lists bodies:99.' }] });
  assert.deepEqual((await rows("line(sizes@cells:13)")).problems, ['The bodies\' sizes is a track of the population "bodies": "cells:13" is no member\'s id of it, written the one way (as bodies:17).']);
  assert.deepEqual((await rows("line(sizes)")).problems, ['The bodies\' sizes is a track of the population "bodies": a series of it names one member of the population, by the member\'s id after the track\'s (sizes@bodies:…). It is never spread over a population\'s members.']);
  // The address keeps the member's id whole, through its spelling and back.
  assert.equal(formatCharts(parseCharts("line(sizes@bodies:13)")), "line(sizes@bodies:13)");
  // And the lists offer no member of a population one by one.
  assert.ok(!offered(one.runs).some((item) => item.track_id === "sizes"));
  // A member's series is one place of every row of its track: charted where that fits what a chart of one member reads
  // (32 MiB, the bound of one member's own range), here 8,624 bytes; a track of 40 MB of resources (a stand-in's index) does not.
  const big = { tracks: new Map([["sizes", { entries: new Map([["s0", { arrays: { value: "v", validity: "m" } }]]) }]]), store: { descriptor: (id) => ({ chunks: [{ resource: id === "v" ? "r0" : "r1" }] }), index: { resources: { r0: { byte_length: 40e6 }, r1: { byte_length: 1e6 } } } } };
  assert.deepEqual([memberFits(one.runs[0], "sizes"), memberBytes(big, "sizes"), memberFits(big, "sizes"), MEMBER_LIMIT], [true, 41e6, false, 32 << 20]);
  // A chart of a summary the run records over the population needs no member: it is a quantity of the population's own
  // entity (count-in-box), and a distribution is charted a bin at a time (size-bins/b2), each value the reader's own.
  // At a time saved twice (the end of one segment and the start of the next), the first is the state just before it.
  const run = one.runs[0], readAt = (trackId, time, side) => run.sample(trackId, time, side).values?.[1] ?? run.sample(trackId, time, side).value;
  for (const text of ["line(count-in-box)", "line(size-bins/b2)"]) {
    const asked = await specOf(chartOf(text), one), series = asked.rows[0]?.parts[0].series, trackId = text.slice(5, -1).split("/")[0];
    assert.deepEqual([asked.problems, asked.rows.length, series.note, series.n > 0], [[], 1, null, true], text);
    for (let k = 0; k < series.n; k += 1) if (!series.ok || series.ok[k]) assert.equal(series.v[k], readAt(trackId, series.t[k], series.t[k + 1] === series.t[k] ? "before" : "at"), `${text} at ${series.t[k]}`);
  }
});

test("the command line writes what the page draws: the same SVG and the same CSV for the same request, in both themes and lined up", async () => {
  const CHARTS = "line(wheel-level);line(wheel-angle~turns);strip(part-state);rows(part-load,gate-state);pair(part-load,wheel-total);t(0.5,3)";
  // The page's way: the view, the charts its address asks for, and the sheet its "Save all" hands on.
  const lens = await built(new SpatialLens(null, null, { resolver: folderResolver(BUSY), document: null }));
  lens.setCharts(CHARTS);
  // The view's address carries its charts, and under keys of their own the body model its runs are drawn with, a path and a field: none here.
  // And of its populations' choices (`population`): none here, a package with no population. And the part kept in the
  // middle (`centre`) and the runs where no other word gives them (`runs`: spatial_link.js): none here either.
  assert.deepEqual([lens.workbench.open, lens.address()], [true, { body: null, colour: null, path: null, field: null, exchange: null, trails: null, charts: CHARTS, population: null, centre: null, runs: null, select: null }]);
  // The command line's way: the package's folder, the runs it opens by itself (the first two, as the page), the same text.
  const { pkg, runs } = await openRuns(BUSY);
  for (const [theme, width, plotHeight] of [["light", 720, 110], ["dark", 390, 80]]) {
    const page = await lens.workbench.sheet({ width, plotHeight, theme }), tool = await chartSheet({ pkg, runs, charts: CHARTS, size: { width, plotHeight }, theme });
    assert.equal(page.svg, tool.svg, `the SVG, ${theme}`);
    assert.equal(page.csv().join(""), tool.csv().join(""), `the CSV, ${theme}`);
    assert.equal(tool.charts, CHARTS);
  }
  // As a command, as its own words give it: the file it writes is the page's text, byte for byte.
  const out = path.join(scratch, "tool", "busy.svg"), csv = path.join(scratch, "tool", "busy.csv");
  const ran = spawnSync(process.execPath, [path.join(ROOT, "tools", "chart_replay.mjs"), BUSY, "--charts", CHARTS, "--size", "720x110", "--out", out, "--csv", csv], { encoding: "utf8" });
  assert.equal(ran.status, 0, ran.stderr);
  const page = await lens.workbench.sheet({ width: 720, plotHeight: 110, theme: "light" });
  assert.equal(readFileSync(out, "utf8"), page.svg);
  assert.equal(readFileSync(csv, "utf8"), page.csv().join(""));
  assert.match(ran.stdout, /^wrote .*busy\.svg: 5 charts of slow-wheel and fast-wheel, 720 by \d+ pixels\nwrote .*busy\.csv: [\d,]+ lines\n$/);
  // One chart saved alone is that chart's sheet, as the tool writes it for that chart alone.
  const alone = await lens.workbench.sheet({ only: 2, width: 720, plotHeight: 110 });
  assert.equal(alone.svg, (await chartSheet({ pkg, runs, charts: "strip(part-state);t(0.5,3)", size: { width: 720, plotHeight: 110 } })).svg);
  // The sheet says what it is of: the experiment, its standing as the card gives it, that its numbers are invented, the
  // runs by name and id, and the stretch of time; and it carries no cursor.
  for (const words of ["Busy parts (a test&apos;s own package for the charts)", "Conformance fixture with invented numbers: not a run of any experiment · Not judged", "Invented numbers · no run of Cells&apos; engine", "Three turns a second (run slow-wheel)", "Five turns a second (run fast-wheel)", "The stretch of time shown: 0.5 s to 3 s, of 0 s to 4 s."]) assert.ok(page.svg.replaceAll("'", "&apos;").includes(words), words);
  assert.ok(!/cursor/.test(page.svg));
  assert.match(page.svg, /^<svg xmlns="http:\/\/www\.w3\.org\/2000\/svg" width="720" height="[\d.]+" viewBox="0 0 720 [\d.]+" font-family="[^"]+" role="img">\n <title>Busy parts/);
  // Lined up at the gate's opening (1.5 s in the first run, 2 s in the second), the second run is drawn half a second
  // earlier on the first's clock; the page and the command line say so in the same words, and draw the same.
  lens.setLineup("example.gate_opened#1");
  const lined = await lens.workbench.sheet({ width: 720, plotHeight: 110 }), toolLined = await chartSheet({ pkg, runs, charts: CHARTS, size: { width: 720, plotHeight: 110 }, lineup: "example.gate_opened#1" });
  assert.equal(lined.svg, toolLined.svg);
  assert.notEqual(lined.svg, page.svg);
  assert.match(lined.svg, /Lined up at “The gate opens”: Three turns a second is read at the playhead/);
  assert.match(lined.svg, /Time, s: the playhead&apos;s, the runs lined up|Time, s: the playhead's, the runs lined up/);
  // The CSV: what the file is, then one line a saved sample, at the run's own time, with the package's own names.
  const table = (await chartSheet({ pkg, runs: [runs[0]], charts: "strip(gate-state)", size: { width: 720, plotHeight: 110 } })).csv().join("").split("\n");
  assert.deepEqual(table.slice(0, 6), [
    "# Busy parts (a test's own package for the charts)",
    "# Conformance fixture with invented numbers: not a run of any experiment · Not judged",
    "# Invented numbers · no run of Cells' engine",
    "# Runs: slow-wheel (Three turns a second)",
    "# Time shown: 0 s to 4 s. Each line is one saved sample at its run's own time; a missing sample has no line.",
    "run_id,run,track_id,quantity,part_id,part,unit,worked_out,time_s,value,state",
  ]);
  // The gate is saved 25 times to its opening at 1.5 s (the last the state just before it) and 41 times from it.
  assert.equal(table.length - 7, 66);
  assert.equal(table[6], '"slow-wheel","Three turns a second","gate-state","The gate","body-0","Body","1","",0,0,"shut"');
  assert.deepEqual([table[30], table[31]], ['"slow-wheel","Three turns a second","gate-state","The gate","body-0","Body","1","",1.5,0,"shut"', '"slow-wheel","Three turns a second","gate-state","The gate","body-0","Body","1","",1.5,1,"open"']);
  // A package's hint hands the bench its charts in the form itself, and says that it is a hint that asks. One of them
  // with a scale is a breach: the bench opens none of them, and gives the breach back for the document's reader.
  const level = { chart_id: "level", series: [{ track_id: "wheel-level" }] }, turning = { chart_id: "turns", series: [{ track_id: "wheel-angle", worked: "turns" }] };
  const dropped = lens.setCharts([level, { ...turning, scale: [0, 8] }], "hint");
  assert.deepEqual([dropped.breaches, lens.workbench.charts, lens.workbench.open, lens.address().charts], [["Chart 2 gives a scale: a scale's range is the address's and the visitor's, never a package's."], [], false, null]);
  // With no breach the bench opens with the hint's charts, as it does with an address's; the scale is then the
  // visitor's to set, and the address carries what the visitor set.
  assert.deepEqual([lens.setCharts([level, turning], "hint").breaches, lens.workbench.open, lens.address().charts], [[], true, "(wheel-level)!id(level);(wheel-angle~turns)!id(turns)"]);
  lens.workbench.change(1, { scale: [0, 8] });
  assert.equal(lens.address().charts, "(wheel-level)!id(level);(wheel-angle~turns)!id(turns)!y(0,8)");
  lens.dispose();
});

test("the command line refuses what the reader refuses, and says what it cannot draw", async () => {
  const run = (...args) => spawnSync(process.execPath, [path.join(ROOT, "tools", "chart_replay.mjs"), ...args], { encoding: "utf8" });
  const out = path.join(scratch, "refused", "out.svg");
  // What is asked for that cannot be drawn: each said, the file not written, the command ended with 2.
  let ran = run(BUSY, "--charts", "line(no-such-track);line(wheel-level~rate)", "--out", out);
  assert.deepEqual([ran.status, ran.stderr], [2, 'No run shown has a track "no-such-track".\nA rate is worked out of a cumulative quantity or an unwrapped angle: A level is not one.\n']);
  ran = run(BUSY, "--charts", "line:wheel-level", "--out", out);
  assert.deepEqual([ran.status, ran.stderr], [2, '"line:wheel-level" is not a chart: a kind, then in brackets what is charted, as in line(a-track).\n']);
  // A kind the viewer has not is no refusal: the chart is drawn as the default, the sheet says so, and so does the command.
  const other = path.join(scratch, "refused", "default.svg");
  ran = run(BUSY, "--charts", "bars(wheel-level)", "--out", other);
  assert.deepEqual([ran.status, ran.stderr], [0, 'note: "bars" is no kind of chart this viewer has (line, strip, rows, pair): it is drawn as the viewer\'s default for what it charts.\n']);
  assert.match(readFileSync(other, "utf8"), /&quot;bars&quot; is no kind of chart this viewer has|"bars" is no kind of chart this viewer has/);
  ran = run(BUSY, "--charts", "line(wheel-level,wheel-total)", "--out", out);
  assert.deepEqual([ran.status, ran.stderr], [2, "Of different units (pN, pN nm): they stand in charts of their own under the one time axis, or as rows.\n"]);
  ran = run(BUSY, "--charts", "line(wheel-level)", "--runs", "no-such-run", "--out", out);
  assert.deepEqual([ran.status, ran.stderr], [2, 'The package has no run "no-such-run": its runs are slow-wheel, fast-wheel.\n']);
  ran = run(BUSY, "--charts", "line(wheel-level)", "--lineup", "example.no_such#1", "--out", out);
  assert.deepEqual([ran.status, ran.stderr], [2, 'The runs cannot be lined up at "example.no_such#1": they can at example.gate_opened#1, example.wheel_quickened#1.\n']);
  // A rate of a total that the one run shown keeps at its saved samples only (the stock's package, its second run).
  ran = run(path.join(packages, "busy-stock"), "--charts", "line(wheel-total~rate)", "--runs", "fast-wheel", "--out", out);
  assert.deepEqual([ran.status, ran.stderr], [2, "A rate is never worked out of a quantity kept at its saved samples only: A total has no value between two of them.\n"]);
  // The level three bodies met in a field, in two runs, as one line: in the rising run it is kept at its saved samples
  // only once the level steps (a body's level jumps where it crosses the step's plane), so each is drawn as marks,
  // which no dash tells apart. Refused in words that say what to ask for, never that something was drawn; as rows, it
  // is drawn, each row named with the field it was sampled from.
  const met = "level-met@body-0,level-met@body-1,level-met@body-2";
  ran = run(path.join(packages, "field-rule"), "--charts", `line(${met})`, "--runs", "rising,level", "--out", out);
  assert.deepEqual([ran.status, ran.stderr], [2, "3 quantities kept at their saved samples only are drawn as marks, which carry no dash to tell them apart on one axis of two runs. Chart them as rows, or in charts of their own.\n"]);
  assert.throws(() => readFileSync(out));
  const rowsOut = path.join(scratch, "refused", "met-rows.svg");
  ran = run(path.join(packages, "field-rule"), "--charts", `rows(${met})`, "--runs", "rising,level", "--out", rowsOut);
  assert.equal(ran.status, 0, ran.stderr);
  assert.equal(readFileSync(rowsOut, "utf8").match(/The level each body met, sampled from The level of the medium · Body [0-2]/g)?.length >= 3, true);
  // A folder that holds no package, and a package whose data is not the bytes its index gives: the reader's own
  // refusals, in the reader's own words, and the command ended with 1.
  ran = run(path.join(scratch, "no-such-folder"), "--charts", "line(wheel-level)", "--out", out);
  assert.deepEqual([ran.status, ran.stderr.split("\n")[0]], [1, "The package cannot be read."]);
  const spoilt = path.join(scratch, "spoilt");
  cpSync(BUSY, spoilt, { recursive: true });
  const data = path.join(spoilt, "runs", "slow-wheel", "data"), file = path.join(data, readdirSync(data).sort()[0]), bytes = readFileSync(file);
  bytes[bytes.length - 1] ^= 1;
  writeFileSync(file, bytes);
  ran = run(spoilt, "--charts", "line(wheel-angle);line(wheel-level);line(wheel-total);strip(wheel-mode);strip(part-state);line(part-load);strip(gate-state)", "--runs", "slow-wheel", "--out", out);
  assert.equal(ran.status, 1);
  assert.match(ran.stderr, /does not have the SHA-256 that runs\/slow-wheel\/replay\.json gives\./);
  assert.throws(() => readFileSync(out));
  // What a package offers, as the command lists it: each quantity with what to write for it.
  const { runs } = await openRuns(BUSY);
  assert.deepEqual(listOffered(runs).slice(0, 4), ["Runs: slow-wheel (Three turns a second), fast-wheel (Five turns a second)", "line(wheel-angle)  Shaft angle (rad); worked out by the viewer: line(wheel-angle~rate), line(wheel-angle~turns)", "line(wheel-level)  A level (pN)", "line(wheel-total)  A total (pN nm); worked out by the viewer: line(wheel-total~rate)"]);
  assert.deepEqual(listOffered(runs).filter((line) => line.startsWith("strip(part-state@part-4)") || line.startsWith("--lineup")), ["strip(part-state@part-4)  State · Part 5, a category", "--lineup example.gate_opened#1  at 1.5 s and 2 s", "--lineup example.wheel_quickened#1  at 2 s and 2 s"]);
  // A quantity that lists members is listed once for each of its parts, with its first member to write and its
  // members' names; and with its second run alone, the stock's package is offered no rate of the total that run
  // keeps at its saved samples only.
  const stock = path.join(packages, "busy-stock"), listed = async (ids) => listOffered((await openRuns(stock, ids)).runs);
  assert.deepEqual((await listed(null)).filter((line) => line.includes("part-stock")), ["line(part-stock@part-0/bolts)  Stock · Part 1, held; one member at a time, of 3: bolts (Bolts), nuts (Nuts), washers (Washers)", "line(part-stock@part-1/bolts)  Stock · Part 2, held; one member at a time, of 3: bolts (Bolts), nuts (Nuts), washers (Washers)"]);
  assert.deepEqual([(await listed(null)).find((line) => line.startsWith("line(wheel-total)")), (await listed(["fast-wheel"])).find((line) => line.startsWith("line(wheel-total)"))], ["line(wheel-total)  A total (pN nm); worked out by the viewer: line(wheel-total~rate)", "line(wheel-total)  A total (pN nm)"]);
});

test("the timeline's steps stop exactly on each change of a state, just before it and at it, and the reader gives another state on each side", async () => {
  // The places of a step, by hand: changes at 1 s and 2 s, the first with another state just before it, the second not.
  const changes = [{ time: 1, sides: async () => true }, { time: 2, sides: async () => false }];
  const walk = async (from, direction, steps, list = changes) => {
    const seen = [];
    for (let place = from, k = 0; k < steps && place; k += 1) {
      place = await neighbourChange(list, place.time, direction, place.side);
      seen.push(place && [place.time, place.side]);
    }
    return seen;
  };
  assert.deepEqual(await walk({ time: 0, side: "at" }, 1, 4), [[1, "before"], [1, "at"], [2, "at"], null]);
  assert.deepEqual(await walk({ time: 3, side: "at" }, -1, 4), [[2, "at"], [1, "at"], [1, "before"], null]);
  // From between two changes, and from a change's own time on either side: nothing is skipped and nothing met twice.
  assert.deepEqual([await neighbourChange(changes, 1.5, 1), await neighbourChange(changes, 1.5, -1), await neighbourChange(changes, 1, 1, "before"), await neighbourChange(changes, 1, -1, "before")], [{ time: 2, side: "at" }, { time: 1, side: "at" }, { time: 1, side: "at" }, null]);
  // Times are compared exactly: a change a last digit later than the playhead is the next one, not the one it stands on.
  const close = [{ time: 0.1 + 0.2, sides: async () => true }];
  assert.deepEqual(await neighbourChange(close, 0.3, 1), { time: 0.30000000000000004, side: "before" });
  assert.deepEqual(await neighbourChange(close, 0.30000000000000004, 1), null);
  // From saved samples alone: a state changes at the time of each sample that is not the sample before; a cut's two
  // samples at one time are one change.
  assert.deepEqual([...changesOf(series([0, 1, 2, 2, 3], [0, 0, 0, 1, 1], { segs: [0, 3], held: true }))], [2]);
  assert.deepEqual([...changesOf(series([0, 1, 2, 3], [0, 1, 1, 0], { held: true }))], [1, 3]);

  // The package, through the view as the page drives it. The gate opens at 1.5 s in the first run and at 2 s in the
  // second; both are on the playhead's clock, at equal time from each run's start.
  const lens = await built(new SpatialLens(null, null, { resolver: folderResolver(BUSY), document: null }));
  const steps = lens.workbench.steps;
  assert.deepEqual(steps.choices().map((choice) => choice.id), ["wheel-mode@shaft-0", "part-state@part-0", "part-state@part-1", "part-state@part-2", "part-state@part-3", "part-state@part-4", "part-load@part-0", "gate-state@body-0", "part:part-0"]);
  assert.deepEqual([steps.words().before, await steps.said()], ["Sample before", null]);
  const stepped = async (direction, count) => {
    const seen = [];
    for (let k = 0; k < count; k += 1) {
      await lens.player.step(direction);
      seen.push([lens.player.time, lens.player.side]);
    }
    return seen;
  };
  /** What the reader itself gives of a state in a run at the playhead, on the playhead's side. */
  const state = async (arm, track, entity) => {
    const run = lens.arms[arm].run, time = lens.timeOf(lens.arms[arm]), side = lens.player.side;
    await run.prepare(time, { side, tracks: [track] });
    const sample = run.sample(track, time, side, { entity });
    return sample.label ?? sample.value;
  };
  steps.set("gate-state@body-0");
  assert.deepEqual([steps.words().before, steps.words().after, await steps.said()], ["Change before", "Change after", "2 changes are saved. A step rests just before a change, then at it."]);
  lens.seek(0);
  // Forward from the start: just before the first run's opening, then at it; just before the second run's, then at it;
  // then no further. At each rest the run whose gate it is has another state on each side, by the reader's own word.
  await stepped(1, 1);
  assert.deepEqual([lens.player.time, lens.player.side, await state(0, "gate-state", "body-0")], [1.5, "before", "shut"]);
  await stepped(1, 1);
  assert.deepEqual([lens.player.time, lens.player.side, await state(0, "gate-state", "body-0"), await state(1, "gate-state", "body-0")], [1.5, "at", "open", "shut"]);
  await stepped(1, 1);
  assert.deepEqual([lens.player.time, lens.player.side, await state(1, "gate-state", "body-0")], [2, "before", "shut"]);
  await stepped(1, 1);
  assert.deepEqual([lens.player.time, lens.player.side, await state(1, "gate-state", "body-0")], [2, "at", "open"]);
  assert.deepEqual(await stepped(1, 1), [[2, "at"]]);
  // And back from the end, the same four places in the other order.
  lens.seek(4);
  assert.deepEqual(await stepped(-1, 5), [[2, "at"], [2, "before"], [1.5, "at"], [1.5, "before"], [1.5, "before"]]);
  // Lined up at the gate's opening, both runs' openings are one place of the playhead, 1.5 s, where the second run is
  // read at its own 2 s exactly; a step rests before it and at it, and there is no other.
  lens.setLineup("example.gate_opened#1");
  lens.seek(lens.player.start);
  assert.deepEqual(await stepped(1, 3), [[1.5, "before"], [1.5, "at"], [1.5, "at"]]);
  assert.deepEqual([lens.timeOf(lens.arms[1]), await state(1, "gate-state", "body-0"), await steps.said()], [2, "open", "1 change is saved. A step rests just before a change, then at it."]);
  lens.setLineup(null);
  // One part's state: part 0 changes every 4 samples, at 0.25 s, 0.5 s and so on, in both runs alike. By hand: idle to
  // 0.25 s, then busy, then spent from 0.5 s.
  steps.set("part-state@part-0");
  lens.seek(0);
  await stepped(1, 1);
  assert.deepEqual([lens.player.time, lens.player.side, await state(0, "part-state", "part-0")], [0.25, "before", "idle"]);
  await stepped(1, 1);
  assert.deepEqual([lens.player.time, lens.player.side, await state(0, "part-state", "part-0")], [0.25, "at", "busy"]);
  assert.deepEqual(await stepped(1, 2), [[0.5, "before"], [0.5, "at"]]);
  assert.equal(await state(0, "part-state", "part-0"), "spent");
  // Every state of a part: part 0's state changes at samples 4, 8, 12, ... and its load at samples 6, 12, 18, ...: the
  // steps stop at 4, 6, 8, 12, 16 and 18 sixteenths of a second, each before and at.
  steps.set("part:part-0");
  lens.seek(0);
  assert.deepEqual((await stepped(1, 12)).map(([time, side]) => `${time * 16} ${side}`), ["4 before", "4 at", "6 before", "6 at", "8 before", "8 at", "12 before", "12 at", "16 before", "16 at", "18 before", "18 at"]);
  // The reader, asked directly at a change of the load (sample 6, 0.375 s): 0 just before, 1 at.
  const load = await lens.series.read(lens.arms[0].run, "part-load", "part-0"), sides = await sidesAt(lens.arms[0].run, load, 0.375);
  assert.deepEqual([sides.before.value, sides.at.value, sides.differ, (await sidesAt(lens.arms[0].run, load, 0.3125)).differ], [0, 1, true, false]);
  // Back at saved samples, a step is a saved sample of the stream again.
  steps.set(null);
  lens.seek(0);
  assert.deepEqual(await stepped(1, 1), [[1 / 512, "at"]]);
  lens.dispose();

  // One member of a held quantity that lists members is a state too. The stock's package: each of the first two parts
  // has a stock of bolts, nuts and washers, part p's member m being (n + 4 p) // (8 (m + 1)) at slow sample n, 1/16 s
  // apart, the same in both runs. The steps offer the quantity once for each part, with the member the view has
  // chosen of it, its first until another is chosen: never a choice for each member.
  const stocked = await built(new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "busy-stock")), document: null })), ofStock = stocked.workbench.steps;
  const stocks = () => ofStock.choices().filter((choice) => choice.id.startsWith("part-stock")).map((choice) => [choice.id, choice.label]);
  assert.deepEqual(stocks(), [["part-stock@part-0", "Changes of Stock · Part 1: Bolts"], ["part-stock@part-1", "Changes of Stock · Part 2: Bolts"]]);
  // The second part's bolts are (n + 4) // 8: one more at samples 4, 12, 20 and so on to 60, at 0.25 s, 0.75 s and so
  // on, 8 changes. A step rests just before the first, where the reader gives 0 bolts, and then at it, where it gives 1.
  ofStock.set("part-stock@part-1");
  assert.equal(await ofStock.said(), "8 changes are saved. A step rests just before a change, then at it.");
  const rest = async () => {
    await stocked.player.step(1);
    const run = stocked.arms[0].run, time = stocked.timeOf(stocked.arms[0]), side = stocked.player.side;
    await run.prepare(time, { side, tracks: ["part-stock"] });
    return [stocked.player.time, side, run.sample("part-stock", time, side, { entity: "part-1", member: stocked.memberOf("part-stock").member_id }).value];
  };
  stocked.seek(0);
  assert.deepEqual([await rest(), await rest(), await rest(), await rest()], [[0.25, "before", 0], [0.25, "at", 1], [0.75, "before", 1], [0.75, "at", 2]]);
  // Another member chosen of the quantity, the steps follow it: the second part's nuts are (n + 4) // 16, one more at
  // samples 12, 28, 44 and 60, which is at 0.75 s, 1.75 s, 2.75 s and 3.75 s.
  await stocked.setMember("part-stock", "nuts");
  assert.deepEqual([stocks()[1], await ofStock.said()], [["part-stock@part-1", "Changes of Stock · Part 2: Nuts"], "4 changes are saved. A step rests just before a change, then at it."]);
  stocked.seek(0);
  assert.deepEqual([await rest(), await rest(), await rest()], [[0.75, "before", 0], [0.75, "at", 1], [1.75, "before", 1]]);
  // The reader, asked directly at a change of the first part's washers (n // 24: sample 24, 1.5 s): none just before
  // and one at it; and at 1 s, where no washer comes, the same on both sides.
  const washers = await stocked.series.read(stocked.arms[0].run, "part-stock", "part-0", "washers"), came = await sidesAt(stocked.arms[0].run, washers, 1.5);
  assert.deepEqual([washers.member, came.before.value, came.at.value, came.differ, (await sidesAt(stocked.arms[0].run, washers, 1)).differ], ["washers", 0, 1, true, false]);
  // A state that lists no members is asked of the reader with no member named, as before: the first part's load there.
  const loadThere = await stocked.series.read(stocked.arms[0].run, "part-load", "part-0"), loaded = await sidesAt(stocked.arms[0].run, loadThere, 0.375);
  assert.deepEqual([loadThere.member ?? null, loaded.before.value, loaded.at.value, loaded.differ], [null, 0, 1, true]);
  stocked.dispose();
});

test("a series is read whole through the reader: as many samples as were saved, missing ones missing, and nothing of an entity outside its life", async () => {
  // The driven shaft's speed is saved at every step, 129 + 65 + 33 samples in three segments, and is missing just
  // before each change of the torque: the last sample of the first two segments.
  const pkg = await openPackage(folderResolver(path.join(packages, "driven-shaft"))), run = await pkg.openRun("drag-1"), kept = new Series();
  const speed = await kept.read(run, "shaft-speed");
  assert.deepEqual([speed.n, [...speed.segs], [...speed.limits], speed.held, speed.note], [227, [0, 129, 194, 227], [1, 1, 0], true, null]);
  assert.deepEqual([speed.ok[128], speed.ok[193], speed.ok[226], speed.v[0], speed.v[129], speed.v[194], speed.t[128], speed.t[129]], [0, 0, 1, 64, -64, 0, 2, 2]);
  assert.deepEqual(extentOf(speed), { low: -64, high: 64, count: 225 });
  // Read once: asked again, by the entity's place or by its id, it is the same reading, and the tracks of one stream
  // share its times. What has been read is known without reading: the card charts a long series at once only then.
  assert.equal(kept.has([run], "shaft-work"), false);
  assert.equal(await kept.read(run, "shaft-speed"), speed);
  assert.equal(await kept.read(run, "shaft-speed", "shaft-0"), speed);
  assert.equal((await kept.read(run, "shaft-work")).t, speed.t);
  assert.deepEqual([kept.has([run], "shaft-speed"), kept.has([run], "shaft-work"), kept.has([run], "shaft-heat"), EAGER], [true, true, false, 200_000]);
  // What cannot be charted says why, and has no sample.
  assert.deepEqual([(await kept.read(run, "no-such-track")).note, (await kept.read(run, "shaft-speed", "no-such-part")).note], ["This run did not save it.", 'The track records no part "no-such-part".']);
  // A track of five parts is read part by part: part 4 of the charts' package is busy from sample 4.
  const busy = await (await openPackage(folderResolver(BUSY))).openRun("slow-wheel"), part = await kept.read(busy, "part-state", "part-4");
  assert.deepEqual([part.n, part.entity, part.place, [...part.v.slice(0, 6)]], [65, "part-4", 4, [0, 0, 0, 0, 1, 1]]);
  // The fixture of two clocks: a category's samples, and what it says of itself for the charts.
  const clocks = await (await openPackage(folderResolver(path.join(packages, "two-clocks")))).openRun("clocks-a");
  assert.deepEqual([...(await kept.read(clocks, "slow-state")).v], [0, 0, 0, 0, 0, 1, 1, 1, 1]);
  assert.deepEqual((await kept.read(clocks, "slow-vector")).note, "Not one number for each part: it is not charted.");
});

test("one member of a quantity that lists members is charted: that member's own samples of each part, named with its label; what lies on a surface's faces is not charted", async () => {
  // The fixture's own rule (tools/make_replay_fixtures.py, junctions): four cells, each with an amount of three members
  // (m0 "First", m1 "Second", m2 "Third"), saved at 0, 0.25, 0.5, 0.75 and 1 s. In cell-k, m1 is k + t and m2 is 10 + k;
  // m0 of cell-3 is 1, 0.8125, 0.625, 1.4375 and 2.25. Four parts and three members: a member read at another part's
  // place, or a part at another member's, gives other numbers than these. About 0.2 s; no world is run.
  const pkg = await openPackage(folderResolver(path.join(packages, "junctions"))), run = await pkg.openRun("junctions-a"), kept = new Series();
  const read = async (entity, member) => { const found = await kept.read(run, "cell-amount", entity, member); return [found.note, found.member, [...found.t], [...found.v]]; };
  const T5 = [0, 0.25, 0.5, 0.75, 1];
  assert.deepEqual(await read("cell-2", "m1"), [null, "m1", T5, [2, 2.25, 2.5, 2.75, 3]]);
  assert.deepEqual(await read("cell-3", "m0"), [null, "m0", T5, [1, 0.8125, 0.625, 1.4375, 2.25]]);
  assert.deepEqual(await read("cell-1", "m2"), [null, "m2", T5, [11, 11, 11, 11, 11]]);
  assert.deepEqual(await read(3, "m1"), [null, "m1", T5, [3, 3.25, 3.5, 3.75, 4]]);
  // And it is what the reader's own `sample` gives of that member, for every part and member at every saved time.
  for (const time of T5) await run.prepare(time);
  for (const entity of run.tracks.get("cell-amount").entities) {
    for (const member of ["m0", "m1", "m2"]) {
      const found = await kept.read(run, "cell-amount", entity, member);
      assert.deepEqual([...found.v], T5.map((time) => run.sample("cell-amount", time, "at", { entity, member }).value), `${entity}/${member}`);
    }
  }
  // Read once for each member: another member is another reading, and what was read is known by its member.
  assert.equal(await kept.read(run, "cell-amount", "cell-2", "m1"), await kept.read(run, "cell-amount", 2, "m1"));
  assert.notEqual(await kept.read(run, "cell-amount", "cell-2", "m1"), await kept.read(run, "cell-amount", "cell-2", "m2"));
  assert.deepEqual([kept.has([run], "cell-amount", "m0"), kept.has([run], "cell-amount", "m9"), kept.has([run], "cell-amount")], [true, false, false]);
  // What is not one member's series is said in words, and is no numbers.
  const said = async (...asked) => { const found = await kept.read(run, ...asked); return [found.n, found.note]; };
  assert.deepEqual(await said("cell-amount", "cell-0"), [0, "It has 3 members (First, Second, Third): one of them is charted, named by its id."]);
  assert.deepEqual(await said("cell-amount", "cell-0", "m9"), [0, 'This run\'s quantity lists no member "m9".']);
  assert.deepEqual(await said("bath-level", 0, "m0"), [0, "It lists no members: it is charted whole."]);

  // The sheet, as the page and the command line write it: each row named with its member's label, the request read
  // back as written, and the table's lines ending with the member's id and label.
  const sheet = await chartSheet({ pkg, runs: [run], charts: "line(cell-amount@cell-3/m0,cell-amount@cell-2/m1)", size: { width: 720, plotHeight: 110 } });
  assert.deepEqual(sheet.specs[0].rows.map((row) => [row.label, row.member_id, row.member, row.unit, [...row.parts[0].series.v]]), [
    [`Amounts in each cell: First · ${run.entities.get("cell-3").label}`, "m0", "First", "amol", [1, 0.8125, 0.625, 1.4375, 2.25]],
    [`Amounts in each cell: Second · ${run.entities.get("cell-2").label}`, "m1", "Second", "amol", [2, 2.25, 2.5, 2.75, 3]],
  ]);
  assert.equal(sheet.charts, "line(cell-amount@cell-3/m0,cell-amount@cell-2/m1)");
  assert.match(sheet.svg, /Amounts in each cell: First/);
  const table = sheet.csv().join("").split("\n").filter((line) => line && !line.startsWith("#"));
  assert.equal(table[0], "run_id,run,track_id,quantity,part_id,part,unit,worked_out,time_s,value,state,member_id,member");
  assert.deepEqual([table.length - 1, table[2], table[8]], [10, `"junctions-a",${JSON.stringify(run.label)},"cell-amount","Amounts in each cell","cell-3",${JSON.stringify(run.entities.get("cell-3").label)},"amol","",0.25,0.8125,,"m0","First"`, `"junctions-a",${JSON.stringify(run.label)},"cell-amount","Amounts in each cell","cell-2",${JSON.stringify(run.entities.get("cell-2").label)},"amol","",0.5,2.5,,"m1","Second"`]);
  // A member beside a quantity of one number: the same columns, the member's two empty where there is none.
  const mixed = (await chartSheet({ pkg, runs: [run], charts: "rows(bath-level,cell-amount@cell-0/m2)", size: { width: 720, plotHeight: 110 } })).csv().join("").split("\n").filter((line) => line && !line.startsWith("#"));
  assert.deepEqual([mixed[1].split(",").slice(-3), mixed.at(-1).split(",").slice(-3)], [["", "", ""], ["", '"m2"', '"Third"']]);
  // With no member named, with one the quantity does not list, and with one named of a quantity that lists none: said, and not drawn.
  const refused = async (charts) => chartSheet({ pkg, runs: [run], charts, size: { width: 720, plotHeight: 110 } }).then(() => null, (error) => error.lines ?? error.says ?? String(error.message));
  assert.deepEqual(await refused("line(cell-amount@cell-0)"), ["Amounts in each cell has 3 members, and one is charted at a time: name one after the quantity, as cell-amount/m0. Its members: m0 (First), m1 (Second), m2 (Third)."]);
  assert.deepEqual(await refused("line(cell-amount@cell-0/m9)"), ['Amounts in each cell lists no member "m9". Its members: m0 (First), m1 (Second), m2 (Third).']);
  assert.deepEqual(await refused("line(bath-level/m0)"), [`${run.tracks.get("bath-level").label}: a member is asked for ("m0"), and the quantity lists no members.`]);
  // The list of the quantities of one number has no quantity with members, by any member.
  assert.deepEqual(offered([run]).filter((item) => run.tracks.get(item.track_id).members), []);
  // Such a quantity is offered apart, once for each of its parts however many members it has, with the quantity's own
  // list of them: here the cells' amounts, of four cells, and the flow of each member through each junction, held, of
  // seven junctions. Eleven lines for the two quantities, where their members by part would be thirty-three.
  const withMembers = offeredMembers([run]), three = [{ member_id: "m0", label: "First" }, { member_id: "m1", label: "Second" }, { member_id: "m2", label: "Third" }];
  assert.deepEqual(withMembers.filter((item) => item.track_id === "cell-amount").map((item) => [item.entity_id, item.series, item.label, item.unit, item.category, item.held, item.worked, item.parts, item.members]), ["cell-0", "cell-1", "cell-2", "cell-3"].map((cell) => [cell, { track_id: "cell-amount", entity_id: cell, member_id: null, worked: null }, `Amounts in each cell · ${run.entities.get(cell).label}`, "amol", false, false, [], 4, three]));
  assert.deepEqual(withMembers.filter((item) => item.track_id !== "cell-amount").map((item) => [item.track_id, item.entity_id, item.unit, item.held, item.parts, item.members]), ["j-0-1", "j-0-2", "j-1-3", "j-2-3", "j-0-3", "j-bath", "j-node"].map((junction) => ["junction-member-flow", junction, "amol/s", true, 7, three]));

  // The workbench's own lists, on the stock's package (a stock of bolts, nuts and washers on each of two parts). "Add
  // a chart" offers the stock once for each part, with the member the view has chosen of it, its first until another
  // is chosen, and how many members there are; no other line of the list is of the stock, and none is of a member.
  const lens = await built(new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "busy-stock")), document: null })), bench = lens.workbench;
  const ofStock = (series) => series.track_id === "part-stock", spelled = (form) => formatCharts({ charts: readCharts([form]).charts });
  const stockOffers = () => bench.addable().flatMap((group) => group.options.filter((offer) => offer.form.series.some(ofStock)).map((offer) => [group.label, offer.label, spelled(offer.form), offer.edit]));
  assert.deepEqual(stockOffers(), [["One member of a quantity, chosen under Change", "Stock · Part 1: Bolts · one of 3 members", "line(part-stock@part-0/bolts)", true], ["One member of a quantity, chosen under Change", "Stock · Part 2: Bolts · one of 3 members", "line(part-stock@part-1/bolts)", true]]);
  // Added, the chart stands last with its own controls open, where its member is chosen among all of the quantity's.
  lens.setCharts("line(wheel-level)");
  const offer = bench.addable().flatMap((group) => group.options).find((found) => found.label.startsWith("Stock · Part 2"));
  bench.add(offer.form, { edit: offer.edit });
  assert.deepEqual([lens.address().charts, bench.editing, bench.listed(1)], ["line(wheel-level);line(part-stock@part-1/bolts)", 1, [{ track_id: "part-stock", entity_id: "part-1", member_id: "bolts", worked: null }]]);
  bench.setMember(1, 0, "washers");
  assert.equal(lens.address().charts, "line(wheel-level);line(part-stock@part-1/washers)");
  // The washers of the second part are (n + 4) // 24: none, then one from sample 20 and two from sample 44.
  const washersOf = (await specOf(bench.charts[1], bench.context())).rows[0];
  assert.deepEqual([washersOf.label, washersOf.parts[0].series.v[19], washersOf.parts[0].series.v[20], washersOf.parts[0].series.v[44]], ["Stock: Washers · Part 2", 0, 1, 2]);
  // A member the quantity does not list changes nothing.
  bench.setMember(1, 0, "rivets");
  assert.equal(lens.address().charts, "line(wheel-level);line(part-stock@part-1/washers)");
  // "Add a quantity…" offers the stock once for each part too, with the member the view has chosen where the chart
  // has it not, else the first the chart has not; and no more of a part once the chart has every member of it.
  const more = () => bench.addableTo(1).filter((found) => ofStock(found.series)).map((found) => [found.label, found.series.entity_id, found.series.member_id]);
  const take = (label) => bench.change(1, { series: [...bench.listed(1), bench.addableTo(1).find((found) => found.label.startsWith(label)).series] });
  assert.deepEqual(more(), [["Stock · Part 1: Bolts · one of 3 members", "part-0", "bolts"], ["Stock · Part 2: Bolts · one of 3 members", "part-1", "bolts"]]);
  take("Stock · Part 2");
  assert.deepEqual([lens.address().charts, more()[1]], ["line(wheel-level);line(part-stock@part-1/washers,part-stock@part-1/bolts)", ["Stock · Part 2: Nuts · one of 3 members", "part-1", "nuts"]]);
  take("Stock · Part 2");
  assert.deepEqual([lens.address().charts, more()], ["line(wheel-level);line(part-stock@part-1/washers,part-stock@part-1/bolts,part-stock@part-1/nuts)", [["Stock · Part 1: Bolts · one of 3 members", "part-0", "bolts"]]]);
  // The member the view has chosen of the quantity (the card's choice) is the one a new chart of it starts with.
  await lens.setMember("part-stock", "nuts");
  assert.deepEqual(stockOffers().map((found) => found[2]), ["line(part-stock@part-0/nuts)", "line(part-stock@part-1/nuts)"]);
  // A series that names no part is every part of its track, each listed apart with its member. So the bolts of the
  // two parts, one series as an address may ask for them, can be drawn as a pair on the bench, which then writes the
  // two parts as the two series a pair takes; the address's own pair of the one series stands refused (above).
  lens.setCharts("rows(part-stock/bolts)");
  const asPairThere = async () => bench.kindsFor(await specOf(bench.charts[0], bench.context()), 0).find((kind) => kind.id === "pair").why;
  assert.deepEqual([bench.listed(0).map((one) => `${one.entity_id}/${one.member_id}`), await asPairThere()], [["part-0/bolts", "part-1/bolts"], null]);
  bench.setKind(0, "pair");
  assert.equal(lens.address().charts, "pair(part-stock@part-0/bolts,part-stock@part-1/bolts)");
  // Of three listed, the bench offers no pair, in the kind's own words.
  lens.setCharts("rows(part-stock/bolts,part-load)");
  assert.equal(await asPairThere(), "One quantity against another takes exactly two series, the first across and the second up: this chart asks for 3.");
  // A series of a track no run shown has is listed as it was asked, so that it can be taken out.
  lens.setCharts("rows(no-such-track,part-load)");
  assert.deepEqual(bench.listed(0).map((one) => one.track_id), ["no-such-track", "part-load"]);
  lens.dispose();

  // A quantity on a surface's faces or vertices has an entity and one number in its layout, and is no number of that
  // entity: it is not offered, not read as the entity's column, and refused in words.
  const faces = await openPackage(folderResolver(path.join(packages, "surface"))), body = await faces.openRun("surface-a");
  assert.deepEqual([body.tracks.get("face-value").axis, body.tracks.get("face-value").entities.length, body.tracks.get("face-value").layout.value], ["face", 1, 1]);
  assert.deepEqual(offered([body]).filter((item) => ["face", "vertex"].includes(body.tracks.get(item.track_id).axis)), []);
  assert.deepEqual(await new Series().read(body, "face-value").then((found) => [found.n, found.note]), [0, "Not one number for each part: it is not charted."]);
  assert.deepEqual(await chartSheet({ pkg: faces, runs: [body], charts: "line(face-value)", size: { width: 720, plotHeight: 110 } }).then(() => null, (error) => error.lines ?? error.says ?? String(error.message)), [`${body.tracks.get("face-value").label} is not one number for each part: it is not charted.`]);
});

test("a chart's colours are the page's own, written out, and told apart for every kind of sight; its words are escaped", () => {
  // The page's tokens, read from its stylesheet, and the spatial replay's own tones.
  const css = readFileSync(path.join(ROOT, "src", "page.css"), "utf8");
  const tokens = (theme) => Object.fromEntries([...(theme === "light" ? /:root\s*\{([^}]*)\}/.exec(css)[1] : /:root\[data-theme="dark"\]\s*\{([^}]*)\}/.exec(css)[1]).matchAll(/--([a-z0-9-]+):\s*(#[0-9a-fA-F]{6})/g)].map(([, name, value]) => [name, value.toLowerCase()]));
  const second = /--sp-arm-1:(#[0-9a-f]{6})/.exec(CARD_STYLES)[1];
  for (const id of ["light", "dark"]) {
    const t = tokens(id), theme = THEMES[id];
    assert.deepEqual([theme.surface, theme.ink, theme.muted, theme.line, theme.arms, theme.tones], [t["bg-raised"], t.fg, t.muted, t.line, [t.accent, second], CATEGORY[id]], id);
    // The two runs' tones from one another and from the card they stand on; the grey of a column of several states and
    // of a state past the tones from the card.
    assert.ok(distance(theme.arms[0], theme.arms[1]) >= TH.pairNormal && leastDeficient(theme.arms[0], theme.arms[1]) >= TH.pairDeficient, `${id}: the two runs`);
    for (const tone of [...theme.arms, theme.mixed, theme.other]) assert.ok(distance(tone, theme.surface) >= TH.surfaceNormal && leastDeficient(tone, theme.surface) >= TH.surfaceDeficient, `${id}: ${tone} on ${theme.surface}`);
  }
  // A package's words are data: whatever they hold, they are written as words, never as markup.
  const scene = { width: 100, height: 20, items: [{ kind: "text", x: 1, y: 2, text: 'a <b>&"quoted"</b> name', fill: "#000", size: 11 }] };
  const written = svgOf(scene, { title: "<script>alert(1)</script>" });
  assert.ok(written.includes("<title>&lt;script&gt;alert(1)&lt;/script&gt;</title>") && written.includes('>a &lt;b&gt;&amp;"quoted"&lt;/b&gt; name</text>') && !written.includes("<script>"), written);
  assert.equal(writeSvg(treeOf(scene)), svgOf(scene));
  assert.deepEqual(wrap("one two three four", 60, 10), ["one two", "three", "four"]);
  // Saving: a page that is its own window saves; one shown inside another page cannot know, and a window that may not
  // look at its top is inside another.
  assert.deepEqual([insideFrame({ self: 1, top: 1 }), insideFrame({ self: 1, top: 2 }), insideFrame({ get self() { return 1; }, get top() { throw new Error("no"); } })], [false, true, true]);
  // Where the browser gives a page no way to make a file, the page says so and offers the text itself.
  const given = new Saver({ document: null, win: {} }).give("a.svg", "image/svg+xml", ["<svg/>"]);
  assert.deepEqual([given.saved, given.says, given.copy], [false, "a.svg cannot be saved here: this browser gives a page no way to make a file.", "<svg/>"]);
});

// The producer's guide (docs/spatial_replay_v2/PRODUCER_GUIDE.md, "Chart it, with no browser") prints two commands for
// its first example. They are run here as printed, in a shell, on the package the guide's own example records: the
// guide's shared part and its first example are written to a file and run with the engine's recorder, as the guide's
// first command block does, and the source package is packed where the printed commands look for it. The commands
// run from a folder that stands for visualizer/: its `tools` are this checkout's own, through a link, and its `out`
// is the test's. What the guide says each command prints is held to what it prints.
// Its reason: a guide whose example no longer runs, or prints something else, misleads every producer who copies it.
// Its seconds: about 1 (the recorder once, the packager once, the tool twice, on a package of a few hundred bytes).
const ENGINE_PYTHON = process.env.CELLS_ENGINE_PYTHON || "";
const engineSkip = ENGINE_PYTHON && existsSync(ENGINE_PYTHON) ? false : "set CELLS_ENGINE_PYTHON to the engine's Python (with NumPy) to record the guide's example with the engine's recorder";
test("the producer's guide's chart example runs as printed, and prints what the guide says it prints", { skip: engineSkip }, async () => {
  const guide = readFileSync(path.join(ROOT, "docs", "spatial_replay_v2", "PRODUCER_GUIDE.md"), "utf8");
  const [shared, first] = [...guide.matchAll(/^```python\n([\s\S]*?)^```$/gm)].map((found) => found[1]);
  const commands = [...guide.matchAll(/^```sh\n([\s\S]*?)^```$/gm)].map((found) => found[1]).find((text) => text.includes("tools/chart_replay.mjs")).trim().split("\n");
  assert.equal(commands.length, 2, "the guide prints two commands for the tool");
  const stand = path.join(scratch, "guide"), source = path.join(stand, "out", "source", "turning-part"), program = path.join(stand, "turning_part.py");
  mkdirSync(stand, { recursive: true });
  writeFileSync(program, `${shared}\n\n${first}`);
  const recorded = spawnSync(ENGINE_PYTHON, ["-B", program, source], { encoding: "utf8", env: { ...process.env, PYTHONPATH: path.join(ROOT, "..", "src") } });
  assert.equal(recorded.status, 0, recorded.stderr);
  assert.equal(python(path.join(ROOT, "tools", "pack_replay.py"), source, path.join(stand, "out", "packages", "turning-part")).status, 0);
  symlinkSync(path.join(ROOT, "tools"), path.join(stand, "tools"));
  const env = { ...process.env, PATH: `${path.dirname(process.execPath)}${path.delimiter}${process.env.PATH ?? ""}` };
  const [listed, charted] = commands.map((command) => spawnSync("sh", ["-c", command], { cwd: stand, encoding: "utf8", env }));
  assert.deepEqual([listed.status, listed.stderr, charted.status, charted.stderr], [0, "", 0, ""]);
  // What the guide says the first prints of the speed and of the angle, and what it says the second prints, word for word.
  const quoted = [...guide.slice(guide.indexOf("### Chart it, with no browser")).matchAll(/`((?:line\(speed\)  |worked out by the viewer: |wrote out\/charts\/)[^`]*)`/g)].map((found) => found[1]);
  assert.equal(quoted.length, 4, "the guide quotes two lines of each command's output");
  for (const line of quoted.slice(0, 2)) assert.ok(listed.stdout.includes(line), `${line}\nis not in\n${listed.stdout}`);
  assert.equal(charted.stdout, `${quoted[2]}\n${quoted[3]}\n`);
  // The file is the sheet the page draws for the same charts, and the address the guide prints asks for those charts.
  const { pkg, runs } = await openRuns(path.join(stand, "out", "packages", "turning-part")), asked = /--charts '([^']+)'/.exec(commands[1])[1];
  const sheet = await chartSheet({ pkg, runs, charts: asked });
  assert.equal(readFileSync(path.join(stand, "out", "charts", "turning-part.svg"), "utf8"), sheet.svg);
  assert.equal(new URL(`http://localhost/${/`(\?lens=experiments&package=turning-part&charts=[^`]+)`/.exec(guide)[1]}`).searchParams.get("charts"), asked);
  // By hand, from the example: the speed is the setting over the drag, 8 / 0.25 = 32 rad/s until the change at 0.5 s and
  // -4 / 0.25 = -16 from it; with twice the drag, 16 and -8. The setting itself is 8 and then -4 pN nm.
  assert.deepEqual([sheet.sheet.placed[0].built.title, sheet.sheet.placed[2].built.title], ["Angular speed · -16 to 32 rad/s", "The drive's setting · -4 to 8 pN nm"]);
  // The worked example of docs/spatial_replay_v2/PRESENTATION.md is of this run ("the turning part of the producer's
  // guide"). Its charts, read from the document itself as a hint, are drawn of the guide's own package: each track it
  // names is recorded, no kind refuses what it is given (the command's sheet throws where one does), what is worked
  // out can be, and no word is one the viewer did not know.
  const hinted = readCharts(workedExample().charts, { asks: "hint" }), example = await chartSheet({ pkg, runs, charts: formatCharts(hinted) });
  assert.deepEqual([hinted.breaches, example.notes, example.specs.flatMap((spec) => spec.problems), example.specs.length, example.sheet.placed.map((item) => item.built.refused)], [[], [], [], workedExample().charts.length, workedExample().charts.map(() => null)]);
});
