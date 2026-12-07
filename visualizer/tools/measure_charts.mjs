#!/usr/bin/env node
// Measures the spatial replay's charts on this machine (docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md, section 8): what
// drawing a long series costs, and what the workbench costs the page. It is not a check: it holds no bound, passes
// and fails nothing, and tools/check_all.mjs does not run it. It prints one JSON object, and writes it to FILE where
// --out names one.
//
//   node tools/measure_charts.mjs [--out FILE] [--samples N] [--repeats N] [--no-browser]
//
// --samples: the fast samples of a run of the package the page is measured on, an odd number (2,000,001 unless
// given); --repeats: how often each timing is taken, for a median (7); --no-browser: the first two parts only.
//
// Three parts:
//   1. With no package and no page: one series of 200,000 samples and one of 2,000,000, invented here, each put
//      through the kernels a chart draws with (src/spatial/series.js) on 1,000 pixel columns, and through a whole
//      chart to the text of its SVG.
//   2. With no page: the charts' own package (tools/make_chart_fixture.py) written and packed at --samples into a
//      scratch folder under out/, a series of it read whole through the reader, and a sheet of six charts written as
//      the command line writes it (tools/chart_replay.mjs).
//   3. In the browser the checks use (tools/lib/browser_page.mjs, in a place of tools/lib/browser_lock.mjs, with what
//      CHROME names: tools/chrome_gpu.sh puts it on the graphics card where it may, and the renderer the page reports
//      says which drew): the page opened on that package with six charts in its address; the time from the
//      navigation's start to the workbench standing drawn; one drawing of it again (a change of the stretch of time
//      shown); and, while the run plays with the workbench open, the time between animation frames and the time the
//      workbench's own work takes at each move of the playhead. Every time is taken inside the page, on its own clock.
// The machine's load average is taken as it starts and as it ends: the numbers say as much of the machine then as of
// the code.

import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { GUTTER, PAD } from "../src/charts/kinds.js";
import { THEMES, svgOf } from "../src/charts/scene.js";
import { drawChart, envOf } from "../src/charts/sheet.js";
import { openPackage } from "../src/spatial/package.js";
import { Series, extentOf, rateOf, strip, trace } from "../src/spatial/series.js";
import { chartSheet, openRuns } from "./chart_replay.mjs";
import { acquireBrowser } from "./lib/browser_lock.mjs";
import { launchPage } from "./lib/browser_page.mjs";
import { folderResolver } from "./lib/package_folder.mjs";
import { VIEWER, pageWaits, sleep } from "./lib/page_waits.mjs";
import { createServer } from "./serve.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const option = (name, fallback = null) => (args.includes(name) ? args[args.indexOf(name) + 1] : fallback);
const outFile = option("--out") ? path.resolve(option("--out")) : null;
const SAMPLES = Math.max(9, Math.round(Number(option("--samples", 2_000_001))) | 1);
const REPEATS = Math.max(3, Math.round(Number(option("--repeats", 7))) || 7);
const WIDTH = Number(process.env.WIDTH || 1440), HEIGHT = Number(process.env.HEIGHT || 900);
const SIX = "line(wheel-level);line(wheel-angle~turns);line(wheel-total~rate);strip(wheel-mode);strip(part-state);pair(part-load,wheel-total)";
const say = (words) => process.stderr.write(`${new Date().toISOString().slice(11, 19)}  ${words}\n`);
const loadAtStart = os.loadavg(), startedUtc = new Date().toISOString();
const median = (list) => [...list].sort((a, b) => a - b)[Math.floor(list.length / 2)];
const spread = (list) => ({ median: Number(median(list).toFixed(3)), least: Number(Math.min(...list).toFixed(3)), most: Number(Math.max(...list).toFixed(3)) });
const timed = (work) => {
  const times = [];
  let result;
  for (let k = 0; k < REPEATS; k += 1) {
    const began = performance.now();
    result = work();
    times.push(performance.now() - began);
  }
  return { ms: spread(times), result };
};

// ---------------------------------------------------------------- 1. the kernels, on series invented here
const kernels = {};
for (const count of [200_000, 2_000_000]) {
  say(`the kernels on ${count.toLocaleString("en-US")} samples`);
  const t = new Float64Array(count), v = new Float64Array(count), state = new Float64Array(count);
  for (let n = 0; n < count; n += 1) (t[n] = (4 * n) / (count - 1)), (v[n] = Math.sin(n / 5000) + (n % 977 === 0 ? 3 : 0)), (state[n] = Math.floor(n / 3) % 2);
  const one = { runId: "run", trackId: "track", entity: "entity", place: 0, n: count, t, v, ok: null, segs: Int32Array.from([0, count]), limits: Uint8Array.from([0]), policies: ["linear"], held: false, sampleOnly: false, note: null };
  const states = { ...one, v: state, policies: ["hold"], held: true };
  const scale = { from: 0, to: 4, width: 1000, yAt: 100, yPer: -20 };
  const part = { arm: 0, run: "run", series: one, shift: 0, extent: extentOf(one) };
  const spec = { chart_id: "chart-1", label: null, kind: "line", rows: [{ track_id: "track", entity_id: "entity", worked: null, name: "A value", label: "A value", unit: "1", categories: null, said: null, lacking: [], parts: [part] }], scale: null, problems: [], notes: [] };
  const env = envOf({ arms: [{ label: "A run" }], start: 0, end: 4, width: GUTTER + PAD + 1000, plotHeight: 120, theme: THEMES.light });
  const drawn = timed(() => trace(one, scale)), chart = timed(() => svgOf({ width: env.width, height: 200, items: drawChart(spec, env).items }));
  kernels[count] = {
    columns: 1000,
    trace_ms: drawn.ms,
    points_drawn: drawn.result.lines.reduce((sum, line) => sum + line.length / 2, 0),
    extent_ms: timed(() => extentOf(one)).ms,
    rate_ms: timed(() => rateOf(one)).ms,
    strip_ms: timed(() => strip(states, { from: 0, to: 4, width: 1000 })).ms,
    chart_to_svg_ms: chart.ms,
    svg_bytes: Buffer.byteLength(chart.result),
    // A stretch of a hundredth of the run: what a chart costs once the visitor has come close.
    trace_of_a_hundredth_ms: timed(() => trace(one, { ...scale, from: 2, to: 2.04 })).ms,
    held_bytes: t.byteLength + v.byteLength,
  };
}

// ---------------------------------------------------------------- 2. the package, read through the reader
mkdirSync(path.join(ROOT, "out"), { recursive: true });
const scratch = mkdtempSync(path.join(ROOT, "out", "measure-charts-")); // on disk, never under the machine's memory
const NAME = "busy-parts", packages = path.join(scratch, "packages"), folder = path.join(packages, NAME);
const python = (...words) => spawnSync("python3", ["-I", ...words], { encoding: "utf8", maxBuffer: 1 << 26 });
let result;
try {
  say(`writing and packing the charts' package at ${SAMPLES.toLocaleString("en-US")} samples a run`);
  const began = performance.now();
  if (python(path.join(ROOT, "tools", "make_chart_fixture.py"), path.join(scratch, "fixtures"), "--samples", String(SAMPLES)).status !== 0) throw new Error("the package could not be written");
  const written = performance.now();
  if (python(path.join(ROOT, "tools", "pack_replay.py"), path.join(scratch, "fixtures", NAME), folder).status !== 0) throw new Error("the package could not be packed");
  const packedAt = performance.now();
  const walk = (dir, under = "") => readdirSync(path.join(dir, under), { withFileTypes: true }).flatMap((item) => (item.isDirectory() ? walk(dir, path.join(under, item.name)) : [path.join(under, item.name)]));
  const files = walk(folder), sizeOf = (list) => list.reduce((sum, file) => sum + statSync(path.join(folder, file)).size, 0);
  const pack = { samples_a_run: SAMPLES, runs: 2, files: files.length, bytes: sizeOf(files), resources: files.filter((file) => file.endsWith(".bin")).length, written_s: Number(((written - began) / 1000).toFixed(1)), packed_s: Number(((packedAt - written) / 1000).toFixed(1)) };
  say("reading one series whole through the reader");
  const reads = [];
  for (let k = 0; k < 3; k += 1) {
    const run = await (await openPackage(folderResolver(folder))).openRun("slow-wheel"), kept = new Series(), start = performance.now();
    const one = await kept.read(run, "wheel-level");
    reads.push(performance.now() - start);
    if (one.note || one.n !== SAMPLES) throw new Error(`the series was not read whole: ${one.note ?? one.n}`);
  }
  say("a sheet of six charts, as the command line writes it");
  const sheets = [];
  let sheetBytes = 0;
  for (let k = 0; k < 3; k += 1) {
    const { pkg, runs } = await openRuns(folder), start = performance.now();
    const made = await chartSheet({ pkg, runs, charts: SIX, size: { width: 960, plotHeight: 120 } });
    sheets.push(performance.now() - start);
    sheetBytes = Buffer.byteLength(made.svg);
  }
  const reader = { one_series_read_whole_ms: spread(reads), six_charts_sheet_ms: spread(sheets), six_charts_svg_bytes: sheetBytes, charts: SIX };

  // ---------------------------------------------------------------- 3. the page
  let pageResult = null;
  if (!args.includes("--no-browser")) {
    say("the page: opening the workbench of six charts");
    const log = [];
    const server = createServer({ offline: true, packages, runs: path.join(scratch, "no-runs"), log: (line) => log.push(line) });
    await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
    const release = await acquireBrowser();
    const browser = await launchPage({ profile: release.profile, width: WIDTH, height: HEIGHT });
    const { page, evaluate } = browser, { until, settled } = pageWaits({ evaluate });
    const LENS = `${VIEWER}.current`, BENCH = `${LENS}.workbench`;
    try {
      await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
      const address = `http://127.0.0.1:${server.address().port}/`;
      // A fresh browser's first page is loaded and never judged: its first graphics context is lost and made again.
      await page("Page.navigate", { url: `${address}?still=1` });
      await until(`Boolean(${VIEWER} && ${VIEWER}.current)`, 60000);
      await sleep(5000);
      const openings = [], pictures = [];
      for (let k = 0; k < Math.min(REPEATS, 5); k += 1) {
        await page("Page.navigate", { url: `${address}?lens=experiments&package=${NAME}&still=1&charts=${encodeURIComponent(SIX)}` });
        if (!(await until(`Boolean(${VIEWER} && ${VIEWER}.current && ${LENS}.workbench)`, 120000))) throw new Error("the page did not open the package");
        // On the page's own clock, from the navigation's start: when the workbench first stands drawn with all six.
        const at = await evaluate(`new Promise((resolve) => { const look = () => { const b = ${BENCH}; if (${LENS}.built && b.drawn.length === 6 && !b.busy) return resolve({ bench: performance.now(), shown: ${LENS}.shown.time !== null }); requestAnimationFrame(look); }; look(); })`);
        openings.push(at.bench);
        await settled({ moving: "auto", most: 120000 }).catch(() => {});
        pictures.push(await evaluate("performance.now()"));
      }
      const renderer = await evaluate(`(() => { const gl = ${VIEWER}.stage.renderer.getContext(), info = gl.getExtension("WEBGL_debug_renderer_info"); return info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER); })()`);
      const held = await evaluate(`(() => { const b = ${BENCH}; let bytes = 0; const seen = new Set(); for (const spec of b.specs) for (const row of spec.rows) for (const part of row.parts) for (const array of [part.series.t, part.series.v, part.series.ok, part.series.closes]) if (array && !seen.has(array)) { seen.add(array); bytes += array.byteLength; } return { series_bytes: bytes, bench_width: b.width(), charts: b.drawn.map((d) => d.built.kind), store_bytes: ${LENS}.arms.map((arm) => arm.run.store.held().bytes) }; })()`);
      // One drawing of the bench again: the stretch of time shown halved, then the whole, each timed around the call that draws.
      const redraws = await evaluate(`(() => { const b = ${BENCH}, times = []; for (let k = 0; k < ${REPEATS}; k += 1) { let began = performance.now(); b.setWindow([1, 3]); times.push(performance.now() - began); began = performance.now(); b.setWindow(null); times.push(performance.now() - began); } return times; })()`);
      say("the page: playing with the workbench open");
      // While it plays: the gaps between animation frames, and the workbench's own work at each move of the playhead.
      const playing = await evaluate(`new Promise((resolve) => {
        // The bench's own listener calls its \`follow\`: timed in place, once for each move of the playhead.
        const lens = ${LENS}, b = lens.workbench, gaps = [], own = [], follow = b.follow.bind(b);
        b.follow = (now) => { const began = performance.now(); follow(now); own.push(performance.now() - began); };
        lens.seek(0);
        lens.player.play();
        let last = null, began = performance.now();
        const frame = (now) => {
          if (last !== null) gaps.push(now - last);
          last = now;
          if (lens.player.playing && now - began < 20000) return requestAnimationFrame(frame);
          b.follow = follow;
          // How finely the page's clock tells time: the least step between two readings that differ.
          let step = Infinity;
          for (let k = 0, last = performance.now(); k < 20000; k += 1) { const at = performance.now(); if (at !== last) (step = Math.min(step, at - last)), (last = at); }
          resolve({ gaps, own, moves: own.length, sum: own.reduce((a, c) => a + c, 0), clock: step, reached: lens.player.time, playing: lens.player.playing });
        };
        requestAnimationFrame(frame);
      })`);
      // The same play with the workbench closed, for what it adds to a frame.
      const without = await evaluate(`new Promise((resolve) => {
        const lens = ${LENS}, gaps = [];
        lens.workbench.toggle(false);
        lens.seek(0);
        lens.player.play();
        let last = null, began = performance.now();
        const frame = (now) => {
          if (last !== null) gaps.push(now - last);
          last = now;
          if (lens.player.playing && now - began < 20000) return requestAnimationFrame(frame);
          resolve({ gaps, reached: lens.player.time });
        };
        requestAnimationFrame(frame);
      })`);
      const tail = (list) => [...list].sort((a, b) => a - b)[Math.min(list.length - 1, Math.floor(list.length * 0.95))];
      pageResult = {
        window: [WIDTH, HEIGHT],
        renderer,
        openings: openings.length,
        bench_drawn_from_navigation_ms: spread(openings),
        page_at_rest_from_navigation_ms: spread(pictures),
        ...held,
        one_drawing_again_ms: spread(redraws),
        playing_with_the_bench: { frames: playing.gaps.length, between_frames_ms: { median: Number(median(playing.gaps).toFixed(2)), under_95_in_100: Number(tail(playing.gaps).toFixed(2)) }, bench_work_a_move_ms: { median: Number(median(playing.own).toFixed(4)), under_95_in_100: Number(tail(playing.own).toFixed(4)), mean: Number((playing.sum / playing.moves).toFixed(4)), moves: playing.moves, clock_step_ms: Number(playing.clock.toFixed(4)) }, reached_s: playing.reached },
        playing_without_it: { frames: without.gaps.length, between_frames_ms: { median: Number(median(without.gaps).toFixed(2)), under_95_in_100: Number(tail(without.gaps).toFixed(2)) }, reached_s: without.reached },
        page_log: log.filter((line) => /error|rejection|blocked/i.test(line)).slice(0, 5),
      };
    } finally {
      browser.close();
      server.close();
      await release();
    }
  }
  const git = (...words) => spawnSync("git", ["-C", ROOT, ...words], { encoding: "utf8" }).stdout?.trim() ?? null;
  result = { measured: "the spatial replay's charts", started_utc: startedUtc, revision: git("rev-parse", "--short=9", "HEAD"), node: process.version, processors: os.cpus().length, load_average: { start: loadAtStart.map((value) => Number(value.toFixed(2))), end: os.loadavg().map((value) => Number(value.toFixed(2))) }, repeats: REPEATS, kernels, package: pack, reader, page: pageResult };
} finally {
  rmSync(scratch, { recursive: true, force: true });
}
const text = `${JSON.stringify(result, null, 1)}\n`;
if (outFile) {
  mkdirSync(path.dirname(outFile), { recursive: true });
  writeFileSync(outFile, text);
}
process.stdout.write(text);
