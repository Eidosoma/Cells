#!/usr/bin/env node
// Checks the quantity layers of a replay (schema/QUANTITY_LAYERS.md) with real pointer
// input, through the DevTools protocol, in the manner of tools/check_shelves.mjs: that the
// replay opens as it always did (layer zero), that the legend's switch puts one layer on a
// channel, that a record in a file of its own is fetched only when its layer is switched
// on, and that the legend says what stands behind each layer.
//
//   node tools/check_layers.mjs [SCENARIO] [RUNS_DIR] [OUT_DIR]
//
// SCENARIO is zero (the default), switch, closeup, flow, example or picture. `example` checks
// a run with invented numbers (RUN names it): that the picture, the legend and the run's card
// say that it is an example, and that a real press on a cell draws beads through its channel
// populations and its pump on the close-up. `flow` checks what flows
// on a run with a secreted species (the engine's development run of one cell and its
// surroundings): that it opens coloured by the species, with the spaces outside as flat
// tiles; that pressing Transfers puts beads on the borders and the picture then states what
// one bead stands for and at what speed the replay runs; that the glow stands where energy is
// dissipated; that the timeline offers speeds slower and faster than true speed, each in
// words, and that a slower one changes what a bead stands for and not how many pass; and
// that the beads keep the replay's clock: they stand while it is paused and travel while it plays.
// With REFERENCE set to a JSON file of numbers worked out from the run's own 64-bit arrays
// ({ run, time, interval, lanes: { face_0: { before, now, mean, from, to } }, busiest, token,
// glow: { face_0: { before, now, mean } }, full, amounts: { cell_0, bath, ecs_0 } }), it holds
// the page's numbers to those. `closeup` checks the layers
// that are drawn on a chosen cell's membrane: that the close-up comes with a cell and a
// layer and goes with either, that it says what it is, and that the page's own numbers are
// the two declared rules applied to the run's saved arrays. With REFERENCE set to a JSON
// file of numbers worked out outside the viewer ({ run, time, cells: { "63": { vm_mV,
// terms: { Na: { concentration_mV, concentration, voltage_mV, voltage, left_mV, left } },
// charge_pC, charges, per_um2, on_piece } } }), it also holds the page to those, to within
// what storing the records in 32 bits allows. `picture` writes into OUT_DIR a
// picture of the page at QUERY (the page's query string), named NAME, once the page has
// settled; or the few pictures that PICTURES lists as JSON, [{ name, query, size, do }], at
// most four a call, so that the one browser is held as briefly as can be.
// RUNS_DIR is the folder of replays to serve (default: out/runs). WIDTH, HEIGHT and RUN
// (a run's id) may be set. One browser at a time: it takes the lock in
// tools/lib/browser_lock.mjs, whose profile folder is on disk and removed afterwards.

import { spawn } from "node:child_process";
import { readFile, writeFile, mkdir } from "node:fs/promises";
import path from "node:path";
import { createServer } from "./serve.mjs";
import { acquireBrowser } from "./lib/browser_lock.mjs";
import { DEFAULT_RUNS, DEFAULT_SCENE } from "./lib/build_page.mjs";
import { pageWaits } from "./lib/page_waits.mjs";
import { seenRow } from "./lib/seen_text.mjs";

const scenario = process.argv[2] || "zero";
const runs = path.resolve(process.argv[3] || DEFAULT_RUNS);
const outDir = process.argv[4] ? path.resolve(process.argv[4]) : null;
if (outDir) await mkdir(outDir, { recursive: true });

// The words a run of invented numbers keeps on the picture and in the legend (schema/QUANTITY_LAYERS.md, rule 6): the run's own, from the run-fixture tool.
const INVENTED = "Invented numbers · no run of Cells' engine";
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const results = [];
const check = (name, ok, detail = "") => {
  results.push(Boolean(ok));
  console.log(`${ok ? "pass" : "FAIL"}  ${name}${detail ? `  (${detail})` : ""}`);
};
const note = (text) => console.log(`note  ${text}`);
const pageLog = [];
const release = await acquireBrowser({ wait: 60 * 60 * 1000 });
const server = createServer({ offline: true, scene: DEFAULT_SCENE, runs, log: (line) => pageLog.push(line) });
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const base = `http://127.0.0.1:${server.address().port}/`;
const WIDTH = Number(process.env.WIDTH || 1400), HEIGHT = Number(process.env.HEIGHT || 900);
const chrome = spawn(
  process.env.CHROME || "google-chrome",
  ["--headless=new", `--user-data-dir=${release.profile}`, "--disable-breakpad", "--no-first-run", "--no-sandbox", "--mute-audio", "--hide-scrollbars", "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", `--window-size=${WIDTH},${HEIGHT}`, "--remote-debugging-port=0", "about:blank"],
  { stdio: ["ignore", "ignore", "pipe"] }
);
const endpoint = await new Promise((resolve, reject) => {
  let text = "";
  chrome.stderr.on("data", (chunk) => {
    text += chunk;
    const match = text.match(/DevTools listening on (ws:\/\/\S+)/);
    if (match) resolve(match[1]);
  });
  setTimeout(() => reject(new Error("Chrome did not report a DevTools address")), 30000);
});
const socket = new WebSocket(endpoint);
await new Promise((resolve, reject) => {
  socket.onopen = resolve;
  socket.onerror = reject;
});
let nextId = 1;
const waiting = new Map();
socket.onmessage = (event) => {
  const message = JSON.parse(event.data);
  const entry = waiting.get(message.id);
  if (!entry) return;
  waiting.delete(message.id);
  if (message.error) entry.reject(new Error(message.error.message));
  else entry.resolve(message.result);
};
const send = (method, params = {}, sessionId) =>
  new Promise((resolve, reject) => {
    const id = nextId++;
    waiting.set(id, { resolve, reject });
    socket.send(JSON.stringify({ id, method, params, sessionId }));
  });
const { targetId } = await send("Target.createTarget", { url: "about:blank" });
const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
const page = (method, params) => send(method, params, sessionId);
await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
const evaluate = async (expression) => {
  const reply = await page("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
  if (reply.exceptionDetails) throw new Error(reply.exceptionDetails.exception?.description || reply.exceptionDetails.text);
  return reply.result.value;
};
const V = "document.querySelector('cells-viewer')";
const L = `${V}.current`;
// Before a reading or a press, the page at rest by its own word (its busy(), src/core/busy.js), never a fixed time; a pause
// kept is a window a check watches over, said where it stands (tools/lib/page_waits.mjs). `rest` (the camera and the stage
// held still) is kept.
const { settled } = pageWaits({ evaluate, viewer: V });

/** The view holds still: three looks in a row with the camera and the stage where they were (at most 8 s). */
const rest = async () => {
  let before = null, same = 0;
  for (let tries = 0; tries < 80 && same < 3; tries++) {
    const now = await evaluate(`(() => { const s = ${V}.stage, c = s.camera; return JSON.stringify([c.position.toArray(), c.quaternion.toArray(), s.width, s.height].flat().map((n) => Math.round(n * 1000) / 1000)); })()`).catch(() => null);
    same = now !== null && now === before ? same + 1 : 0;
    before = now;
    await sleep(100);
  }
};
/** Open the page on the replay and wait until its run is drawn and the view holds still. */
const open = async (query) => {
  await page("Page.navigate", { url: `${base}?lens=experiments&still=1${query ? `&${query}` : ""}` });
  // On a busy machine the page and its run can take a long while: wait up to six minutes, and say so if they do not come.
  let drawn = false;
  for (let tries = 0; tries < 1440 && !drawn; tries++) {
    await sleep(250);
    drawn = await evaluate(`Boolean(${V} && ${V}.current && ${V}.stage && ${V}.state.lens === "experiments" && ${L}.run && ${L}.sheet && ${L}.run.id === ${L}.runId)`).catch(() => false);
  }
  if (!drawn) throw new Error("the replay's run was not drawn within six minutes of opening the page");
  await evaluate(`Promise.resolve(${L}.ready)`);
  // Layers asked for in the address may still be fetching their records.
  for (let tries = 0; tries < 160; tries++) {
    if (await evaluate(`${L}.fetching.size === 0`).catch(() => false)) break;
    await sleep(250);
  }
  await evaluate(`${L}.player.pause()`);
  await rest();
  // A close-up just built waits a moment for the window to settle and may then move the view to make room: wait for that too.
  for (let tries = 0; tries < 240; tries++) {
    if (await evaluate(`!(${L}.closeup && ${L}.roomIn > 0)`).catch(() => true)) break;
    await sleep(250);
  }
  await rest();
  await settled({ moving: "auto", most: 360000 }); // (a) the page opened and at rest; was 400 ms
};
const mouse = (type, x, y, extra = {}) => page("Input.dispatchMouseEvent", { type, x, y, button: "left", buttons: 1, clickCount: 1, ...extra });
const click = async (x, y, wait = 400) => { // `wait`: the pause it once took, kept for its callers
  await mouse("mouseMoved", x, y, { button: "none", buttons: 0 });
  await mouse("mousePressed", x, y);
  await mouse("mouseReleased", x, y, { buttons: 0 });
  await settled({ moving: "auto" }); // (a) the page's answer to the press, at rest
};
const middle = (selector) =>
  evaluate(`(() => { const el = ${V}.shadowRoot.querySelector(${JSON.stringify(selector)}); if (!el) return null; el.scrollIntoView({ block: "nearest" }); const r = el.getBoundingClientRect(); return { x: r.left + r.width / 2, y: r.top + r.height / 2, text: el.textContent, pressed: el.getAttribute("aria-pressed") }; })()`);
const press = async (selector, wait = 500) => {
  const at = await middle(selector);
  if (!at) throw new Error(`nothing matches ${selector}`);
  await click(at.x, at.y, wait);
};
const option = (channel, layer) => `cells-legend .layer-row[data-channel="${channel}"] button[data-layer="${layer}"]`;
/** Where a cell of the sheet can be pressed: the middle of its top, if nothing lies over it and a press there picks it. */
const cellAt = (number) =>
  evaluate(`(() => {
    const viewer = ${V}, lens = viewer.current, cell = lens.sheet.cells[${number}];
    if (!cell) return null;
    const out = cell.top.clone();
    viewer.stage.project(cell.top, out);
    const hit = viewer.stage.pick(out.x, out.y, lens.pickRoots);
    return hit && hit.id === "cell:${number}" && viewer.shadowRoot.elementFromPoint(out.x, out.y) === viewer.canvas ? { x: out.x, y: out.y } : null;
  })()`);
/** Wait until no layer is fetching its records (at most two minutes). */
const fetched = async () => {
  for (let tries = 0; tries < 480; tries++) {
    if (await evaluate(`${L}.fetching.size === 0`).catch(() => false)) return;
    await sleep(250);
  }
};
const shot = async (name) => {
  if (!outDir) return;
  const { data } = await page("Page.captureScreenshot", { format: "png" });
  await writeFile(path.join(outDir, `${name}.png`), Buffer.from(data, "base64"));
  note(`wrote ${path.join(outDir, `${name}.png`)}`);
};
/** What the replay shows now, as the page itself has it. */
const state = () =>
  evaluate(`(() => {
    const v = ${V}, root = v.shadowRoot, lens = v.current, sheet = lens.sheet;
    const heights = sheet.cells.map((cell) => cell.height);
    const drops = lens.drawn.get("junction-drops")?.mark;
    return {
      run: lens.runId, on: lens.switch.on, strength: lens.switch.strength, time: lens.player.time,
      low: lens.low, pitch: lens.pitch, lowest: Math.min(...heights), tallest: Math.max(...heights),
      rows: [...root.querySelectorAll("cells-legend .layer-row")].map((row) => row.dataset.channel + ": " + [...row.querySelectorAll("button")].map((b) => b.textContent + (b.getAttribute("aria-pressed") === "true" ? "*" : "")).join(" | ")),
      cannot: [...root.querySelectorAll("cells-legend .layer-cannot")].map((p) => p.textContent),
      keys: [...root.querySelectorAll("cells-legend .legend-key .key")].map((k) => k.className.replace("key key-", "")),
      note: root.querySelector("cells-legend .legend-note")?.textContent ?? root.querySelector("cells-legend .legend-key-note")?.textContent ?? null,
      scale: root.querySelector("cells-legend .legend-scale-title")?.textContent ?? null,
      panel: (() => { const panel = root.querySelector("cells-panel"); return !panel || panel.hidden ? null : { title: panel.querySelector("h2")?.textContent ?? null, text: panel.textContent }; })(),
      // The legend as drawn and as reached. In a wide window's column (styles.js, .cards-left) its box reaches up behind the
      // view's card (--cards-lift) and the column scrolls: its top as drawn with the column at its head, its foot with the
      // column scrolled to its end, and what it holds at the column's foot, each read in the window; the column then put
      // back where it stood. On a phone, its own box.
      legendBox: (() => {
        const legend = root.querySelector("cells-legend"), column = legend.parentElement, style = column && getComputedStyle(column);
        if (!column?.classList.contains("cards-left") || style.display === "contents") { const box = legend.getBoundingClientRect(); return [Math.round(box.top), Math.round(box.bottom)]; }
        const kept = column.scrollTop, lift = parseFloat(style.getPropertyValue("--cards-lift")) || 0;
        const held = () => [...legend.querySelectorAll("*")].filter((el) => getComputedStyle(el).position === "sticky" && el.getClientRects().length).map((el) => el.getBoundingClientRect());
        column.scrollTop = 0;
        const top = legend.getBoundingClientRect().top + lift, atHead = held();
        column.scrollTop = column.scrollHeight;
        const bottom = legend.getBoundingClientRect().bottom;
        column.scrollTop = kept;
        return [Math.round(Math.min(top, ...atHead.map((box) => box.top))), Math.round(Math.max(bottom, ...atHead.map((box) => box.bottom)))];
      })(),
      drops: drops ? { ...drops.counts, full: drops.full } : null,
      bar: [...root.querySelectorAll(".label")].filter((el) => !el.classList.contains("is-off") && /^[\\d.]+ m?V$/.test(el.textContent)).map((el) => el.textContent),
      fetched: performance.getEntriesByType("resource").filter((entry) => /\\.junction-gate\\.json$/.test(entry.name)).length,
      // What the page holds behind a layer that did not come on (the switch scenario's row on the drops says it where it
      // fails): the layer's error, whether the run drawn is the one that stood at the press, how many times the run's own
      // file was fetched, each fetch of the gate (when it began, how long it took, its bytes and its answer), what is still
      // on its way and what the layer is offered as.
      behind: { error: lens.layerError?.text ?? null, opened: lens.token, sameRun: globalThis.runAtPress ? lens.run === globalThis.runAtPress : null, runFiles: performance.getEntriesByType("resource").filter((entry) => /--seed\\d+\\.json$/.test(entry.name)).length, gates: performance.getEntriesByType("resource").filter((entry) => /\\.junction-gate\\.json$/.test(entry.name)).map((entry) => [Math.round(entry.startTime), Math.round(entry.duration), entry.transferSize, entry.responseStatus]), fetching: [...lens.fetching], wanted: [...lens.wanted], offer: (() => { const offer = lens.offer("junction-drops"); return offer ? { ok: offer.ok, parts: offer.parts } : null; })(), at: Math.round(performance.now()) },
      ions: performance.getEntriesByType("resource").filter((entry) => /\\.concentration-[a-z0-9-]+\\.json$/.test(entry.name)).length,
      hint: root.querySelector("cells-legend .layer-hint")?.textContent ?? null,
      // What flows: the spaces outside, the picture's own statements, and the page's numbers behind each bead and each glow.
      flow: (() => {
        const words = (name) => [...root.querySelectorAll("." + name)].filter((el) => !el.classList.contains("is-off")).map((el) => el.textContent);
        const stream = lens.drawn.get("transfers")?.mark, glow = lens.drawn.get("energy-glow")?.mark, fog = lens.drawn.get("signal-fog")?.mark;
        return {
          speed: lens.player.speed, playing: lens.player.playing, example: words("label-example"), statement: words("label-flow"),
          tiles: lens.surface.outside ? lens.surface.outside.tiles.map((tile, n) => ({ name: lens.surface.outside.set.ids[n], held: tile.held, level: lens.surface.outside.level })) : null,
          regions: words("label-region"),
          time: [...root.querySelectorAll('cells-legend .layer-row[data-channel="time"] button')].map((b) => b.textContent + (b.getAttribute("aria-pressed") === "true" ? "*" : "")),
          // The timeline's speed: its button, and the steps its list offers (each with its words), the one in use starred.
          speedButton: (() => { const b = root.querySelector("cells-timeline .tl-speed"); return b ? { text: b.textContent, title: b.title, expanded: b.getAttribute("aria-expanded") } : null; })(),
          speeds: [...root.querySelectorAll("cells-timeline .tl-speed-step")].map((b) => b.textContent + (b.getAttribute("aria-pressed") === "true" ? "*" : "")),
          speedsOpen: (() => { const list = root.querySelector("cells-timeline .tl-speeds"); return Boolean(list && !list.hidden && list.getBoundingClientRect().height > 0); })(),
          legendExample: root.querySelector("cells-legend .layer-example")?.textContent ?? null,
          lanes: stream ? { token: stream.token, what: stream.what, busiest: stream.busiest, beads: stream.lanes.map((lane) => lane.beads.length), crossing: stream.lanes[0]?.crossing ?? null, drawn: stream.drawn, readings: stream.readings() } : null,
          glow: glow ? { full: glow.full, unit: glow.shown.unit, readings: glow.readings() } : null,
          amounts: fog ? { unit: fog.domain.shown.unit, high: fog.domain.high, cells: lens.cells.ids.map((_, n) => fog.record.at(lens.player.index, n)), outside: fog.outside && lens.surface.outside ? lens.surface.outside.set.ids.map((_, n) => fog.outside.at(lens.player.index, n)) : null } : null,
          keys: [...root.querySelectorAll("cells-legend .legend-layers .legend-key")].map((p) => p.textContent),
          headings: [...root.querySelectorAll(".eyebrow")].map((el) => el.textContent),
          through: (() => { const mark = lens.onMembrane.get("ion-traffic")?.mark; return mark ? { token: mark.token, forms: mark.forms.map((form) => form.name), beads: mark.streams.map((stream) => stream.beads.length), drawn: mark.drawn, readings: mark.readings() } : null; })(),
        };
      })(),
      chips: [...root.querySelectorAll("cells-legend .key-chip")].map((chip) => chip.textContent + " " + chip.querySelector("i").style.background),
      selected: v.state.selected,
      // The close-up of a chosen cell's membrane: where it stands, what it says, and the page's own numbers.
      closeup: lens.closeup ? {
        cell: lens.closeup.cell, membrane: lens.closeup.membrane.id, layers: [...lens.onMembrane.keys()],
        placed: lens.closeup.placed ? Object.fromEntries(Object.entries(lens.closeup.placed).map(([key, value]) => [key, typeof value === "number" ? Math.round(value * 10) / 10 : value])) : null,
        words: [...root.querySelectorAll(".label-closeup")].filter((el) => !el.classList.contains("is-off")).map((el) => el.textContent),
        arrows: (() => { const mark = lens.onMembrane.get("ion-push-pull")?.mark; return mark && mark.readings ? { full: mark.full, terms: mark.readings.map((term) => term && { id: term.id, valence: term.valence, inside: term.inside, outside: term.outside, voltage: term.voltage, size: term.size, drives: term.drives, volts: term.volts }) } : null; })(),
        charge: (() => { const mark = lens.onMembrane.get("membrane-charge")?.mark; return mark && mark.readings ? { ...mark.readings, piece: mark.piece } : null; })(),
      } : null,
      frame: (() => { const times = []; for (let i = 0; i < 5; i++) { const t = performance.now(); v.stage.renderer.render(v.stage.scene, v.stage.camera); v.stage.renderer.getContext().finish(); times.push(performance.now() - t); } times.sort((a, b) => a - b); return Math.round(times[2] * 10) / 10; })(),
    };
  })()`);

/**
 * Wait until the page shows what a step leads to: look every 150 ms until `test` holds for
 * the page's state, for at most `limit` ms, and give back the state last seen. A label or
 * a mark may come a frame or two after the press that asks for it; a fixed wait would
 * sometimes read the page too early. The limit is generous: the browser runs at the lowest
 * priority on one processor (tools/lib/browser_lock.mjs), beside the engine's own jobs.
 */
const until = async (test, limit = 45000) => {
  let seen = await state();
  for (const started = Date.now(); !test(seen) && Date.now() - started < limit; ) {
    await sleep(150);
    seen = await state();
  }
  return seen;
};

try {
  const run = process.env.RUN ? `run=${process.env.RUN}&` : "";
  if (scenario === "zero") {
    // Layer zero: the replay as it always opened, now drawn by two layers.
    await open(`${run}time=1170`);
    await sleep(400); // (b) a window: "no record ... has been fetched" below watches over it (open's pause was it)
    const s = await state();
    check("the replay opens with its colouring and its quiet relief on, and nothing else", JSON.stringify(s.on) === JSON.stringify(["voltage-tint", "voltage-relief"]) && s.strength === "quiet", JSON.stringify([s.on, s.strength]));
    // The sheet's own arrays against the replay's loop as it stood before layers.
    const same = await evaluate(`(() => {
      const lens = ${L}, sheet = lens.sheet, record = lens.record, step = lens.player.index, valid = lens.run.isValid(step);
      const { low, high, steps } = lens.scaleOf(record);
      const position = sheet.geometry.attributes.position.array, colour = sheet.geometry.attributes.color.array;
      const rgb = [0, 0, 0], linear = new (lens.ink.constructor)();
      let heights = 0, colours = 0, cells = 0;
      sheet.cells.forEach((cell, number_) => {
        let share = (record.at(step, number_) - low) / (high - low);
        if (steps) share = Math.round(share * steps) / steps;
        share = Math.min(1, Math.max(0, share));
        if (valid) lens.ramp.at(share, rgb); else rgb.splice(0, 3, ...lens.neutral);
        const height = valid ? lens.low + (lens.high - lens.low) * share : lens.low;
        linear.setRGB(rgb[0], rgb[1], rgb[2], "srgb");
        cells += 1;
        if (position[cell.start * 3 + 1] === Math.fround(height) && cell.height === height) heights += 1;
        if (colour[cell.start * 3] === Math.fround(linear.r) && colour[cell.start * 3 + 1] === Math.fround(linear.g) && colour[cell.start * 3 + 2] === Math.fround(linear.b)) colours += 1;
      });
      return { record: record.id, step, valid, cells, heights, colours };
    })()`);
    check("every cell has the colour and the height the replay gave it before layers", same.cells > 0 && same.heights === same.cells && same.colours === same.cells, JSON.stringify(same));
    check("the legend reads as before: the scale of the voltage, and that height repeats the colour", /Membrane voltage/.test(s.scale || "") && /Height repeats the colour\. Every step is a saved record\./.test(s.note || ""), JSON.stringify([s.scale, s.note]));
    const row = (channel) => s.rows.find((item) => item.startsWith(`${channel}:`)) || "";
    check("the switch offers a row for the height and one for the junctions, and no record of its own has been fetched", /^height: Off \| Voltage\*/.test(row("height")) && /^links: Off\* \| Voltage drops \| Coupling$/.test(row("links")) && /^strength: Quiet\* \| Bold$/.test(row("strength")) && s.fetched === 0 && s.ions === 0, JSON.stringify([s.rows, s.fetched, s.ions]));
    // The layers of a chosen cell's membrane: offered and off where the run can feed them, named with the reason where it cannot.
    const offered = /^surface: Off\* \| Charge$/.test(row("surface")) && /^arrows: Off\* \| Push and pull on ions$/.test(row("arrows"));
    const named = s.cannot.some((text) => /^Arrows: push and pull on ions /.test(text)) && s.cannot.some((text) => /^Membrane: membrane charge |^Membrane: charge /i.test(text));
    check("the layers of a membrane are off as the replay opens: offered in the switch, or named as ones this run cannot feed", (offered || named) && s.closeup === null, JSON.stringify([s.rows, s.cannot]));
    note(`a frame at rest: ${s.frame} ms`);
    // The card's choice of colour still moves the height with it.
    const records = await evaluate(`${L}.offers.filter((item) => item.ok && item.layer.mark === "tint").map((item) => item.source.id)`);
    if (records.includes("generation")) {
      await evaluate(`${L}.setRecord("generation")`);
      const g = await state();
      check("colouring by another record moves the height with it, as it always did", JSON.stringify(g.on) === JSON.stringify(["generation-tint", "generation-relief"]) && /Height repeats the colour/.test(g.note || ""), JSON.stringify([g.on, g.note]));
      await evaluate(`${L}.setRecord("vm")`);
    }
    await shot("zero");
  }

  if (scenario === "switch") {
    await open(`${run}time=1170`);
    let s = await state();
    // Height off, with a real press on the legend's switch: the sheet lies flat.
    await press(option("height", ""));
    s = await until((seen) => !seen.on.includes("voltage-relief") && seen.tallest === seen.low);
    check("Off on the height row lays the sheet flat", JSON.stringify(s.on) === JSON.stringify(["voltage-tint"]) && s.tallest === s.low && s.lowest === s.low && /The sheet is flat/.test(s.note || ""), JSON.stringify([s.on, s.lowest, s.tallest, s.note]));
    await press(option("height", "voltage-relief"));
    s = await until((seen) => seen.on.includes("voltage-relief") && seen.tallest > seen.low);
    check("Voltage on the height row raises it again", s.on.includes("voltage-relief") && s.tallest > s.low && /Height repeats the colour/.test(s.note || ""), JSON.stringify([s.on, s.tallest]));
    // The drops: their gate comes in a file of its own, fetched now and not before.
    await sleep(400); // (b) a window: "no record ... has been fetched" below watches over it (the press's pause was it)
    s = await state();
    check("before the drops are switched on, no record of their own has been fetched", s.fetched === 0, String(s.fetched));
    await evaluate(`(globalThis.runAtPress = ${L}.run, true)`);
    await press(option("links", "junction-drops"));
    for (let tries = 0; tries < 120; tries++) {
      if (await evaluate(`${L}.switch.isOn("junction-drops") && ${L}.fetching.size === 0`)) break;
      await sleep(250);
    }
    s = await state();
    // 14 December 2026: in two of six runs through the whole check's runner (at loads of 27 and of 10) the gate was fetched
    // and its layer never came on, and in none of 44 runs after; where the row fails it now says what the page held behind
    // the layer (`behind`, above).
    const dropsOn = Boolean(s.on.includes("junction-drops") && s.fetched === 1 && s.drops && s.drops.solid + s.drops.hollow + s.drops.break > 0);
    check("Voltage drops on the junctions row fetches the junctions' gate and draws a sign on each junction that carries a drop", dropsOn, JSON.stringify(dropsOn ? [s.on, s.fetched, s.drops] : [s.on, s.fetched, s.drops, s.behind]));
    check("the other layers stay on beside it: one layer on each channel", s.on.includes("voltage-tint") && s.on.includes("voltage-relief"), JSON.stringify(s.on));
    check("the legend shows the wedge, with what a hollow one and two bars mean", s.keys.includes("wedge") && s.keys.includes("wedge-hollow") && s.keys.includes("break"), JSON.stringify(s.keys));
    note(`drops at ${s.time.toFixed(0)} s: ${JSON.stringify(s.drops)}; a frame: ${s.frame} ms`);
    check("the legend stays within the window with the drops' signs listed", s.legendBox[0] >= 0 && s.legendBox[1] <= HEIGHT, JSON.stringify(s.legendBox));
    // What stands behind them, opened with a real press: the panel says it.
    await press("cells-legend .layer-details");
    s = await until((seen) => seen.panel?.title === "What the layers show");
    const said = s.panel?.text || "";
    check("the panel says the drops are worked out by the viewer, from what, and what that rests on", s.panel?.title === "What the layers show" && /Worked out by the viewer from the saved membrane voltage/.test(said) && /held bath at 0 V/.test(said) && /not a current/.test(said), `${s.panel?.title}: ${said.slice(0, 300)}`);
    check("and of the voltage that it is saved by the run, with the model that computed it", /Its numbers: saved by the run.*Saved by the run; computed by resolved_pump_replacement@1/i.test(said), said.slice(0, 300));
    await evaluate(`${V}.select(null)`);
    // Bold: the same values stand higher, and a bar says how much one stretch of height is.
    const before = s.tallest;
    await press(option("strength", "bold"));
    s = await until((seen) => seen.strength === "bold" && seen.tallest > 3 * before && seen.bar.length === 1);
    check("Bold raises the same values higher and stands a bar beside the sheet", s.strength === "bold" && s.tallest > 3 * before && s.bar.length === 1, JSON.stringify([s.strength, before, s.tallest, s.bar]));
    note(`bold: tallest ${(s.tallest / s.pitch).toFixed(2)} cells across; bar ${s.bar[0]}; a frame: ${s.frame} ms`);
    await shot("switch-bold");
    // A cell can still be picked with the drops over the sheet: they take no clicks.
    await rest();
    const cell = await evaluate(`(() => {
      const viewer = ${V}, lens = viewer.current, cells = lens.sheet.cells;
      for (let index = 0; index < cells.length; index++) {
        const out = cells[index].top.clone();
        viewer.stage.project(cells[index].top, out);
        if (out.x < 330 || out.x > 980 || out.y < 140 || out.y > 600) continue;
        const hit = viewer.stage.pick(out.x, out.y, lens.pickRoots);
        if (hit && hit.id === "cell:" + index && viewer.shadowRoot.elementFromPoint(out.x, out.y) === viewer.canvas) return { id: "cell:" + index, x: out.x, y: out.y };
      }
      return null;
    })()`);
    await click(cell.x, cell.y);
    s = await until((seen) => seen.selected === cell.id);
    check("a click on a cell still picks it with the drops drawn over the sheet", s.selected === cell.id, `${cell.id} -> ${s.selected}`);
    await evaluate(`${V}.select(null)`);
    await press(option("strength", "quiet"));
    await press(option("links", ""));
    s = await until((seen) => !seen.on.includes("junction-drops") && seen.strength === "quiet" && !seen.keys.includes("wedge"));
    check("Off on the junctions row takes the drops away, and Quiet brings the heights back", !s.on.includes("junction-drops") && s.drops === null && s.strength === "quiet" && Math.abs(s.tallest - before) < 1e-9 && !s.keys.includes("wedge"), JSON.stringify([s.on, s.strength, s.tallest, s.keys]));
    // Another run: a layer that was on is fetched for it too.
    await press(option("links", "junction-drops"));
    const other = await evaluate(`(() => { const lens = ${L}; const next = lens.catalogue.runs.find((item) => item.id !== lens.runId && item.experiment === lens.catalogue.byId.get(lens.runId).experiment); if (next) lens.show(next.id); return next ? next.id : null; })()`);
    if (other) {
      for (let tries = 0; tries < 160; tries++) {
        if (await evaluate(`${L}.run && ${L}.run.id === ${JSON.stringify(other)} && ${L}.switch.isOn("junction-drops") && ${L}.fetching.size === 0`)) break;
        await sleep(250);
      }
      s = await state();
      check("in another run the drops stay on: its own gate is fetched", s.run === other && s.on.includes("junction-drops") && s.fetched === 2, JSON.stringify([s.run, s.on, s.fetched]));
    }
  }

  if (scenario === "closeup") {
    const reference = process.env.REFERENCE ? JSON.parse(await readFile(path.resolve(process.env.REFERENCE), "utf8")) : null;
    const time = reference?.time ?? 1170;
    await open(`${reference ? `run=${reference.run}&` : run}time=${time}`);
    await sleep(400); // (b) a window: "no record ... has been fetched" below watches over it (open's pause was it)
    let s = await state();
    check("the switch offers a row for the marks on a membrane and one for the arrows through it, both off; no ion's record has been fetched", s.rows.some((row) => /^surface: Off\* \| Charge$/.test(row)) && s.rows.some((row) => /^arrows: Off\* \| Push and pull on ions$/.test(row)) && s.ions === 0 && s.closeup === null, JSON.stringify([s.rows, s.ions]));
    // The arrows, switched on with a real press and no cell chosen: the ions' records are fetched, nothing is drawn, and the switch says how to see it.
    await press(option("arrows", "ion-push-pull"));
    await fetched();
    s = await until((seen) => seen.on.includes("ion-push-pull") && seen.ions === 3 && /Choose a cell/.test(seen.hint || ""));
    check("Push and pull fetches one record for each ion; with no cell chosen nothing is drawn and the switch says to choose a cell", s.on.includes("ion-push-pull") && s.ions === 3 && s.closeup === null && /Choose a cell of the sheet/.test(s.hint || ""), JSON.stringify([s.on, s.ions, s.hint]));
    check("the sheet is as it was: its colouring and relief stay on", s.on.includes("voltage-tint") && s.on.includes("voltage-relief"), JSON.stringify(s.on));
    // A cell chosen with a real press on the sheet: the close-up comes for it.
    const wanted = reference ? Object.keys(reference.cells).map(Number) : [];
    let first = null;
    for (const number of [...wanted, ...Array.from({ length: 127 }, (_, k) => k)]) {
      const at = await cellAt(number);
      if (at) {
        first = { number, ...at };
        break;
      }
    }
    await click(first.x, first.y, 700);
    s = await until((seen) => seen.selected === `cell:${first.number}` && seen.closeup?.cell === first.number && (seen.closeup.words || []).some((text) => text.startsWith("Membrane of")) && seen.closeup.placed?.fits !== false);
    await rest();
    s = await state();
    check("a press on a cell chooses it, and a piece of its membrane is drawn beside the sheet with the arrows on it", s.selected === `cell:${first.number}` && s.closeup?.cell === first.number && JSON.stringify(s.closeup.layers) === '["ion-push-pull"]' && s.hint === null, JSON.stringify([s.selected, s.closeup && [s.closeup.cell, s.closeup.layers]]));
    const caption = (s.closeup?.words || []).find((text) => text.startsWith("Membrane of")) || "";
    check("the close-up says what it is: the membrane and its cell, the time, the run, and what its numbers are worked out from", new RegExp(`^Membrane of cell_${first.number} at 19 min 30 s`).test(caption) && /Worked out by the viewer from the saved membrane voltage and ion concentrations, with the composition outside, temperature and valences of the run's definition\./.test(caption) && s.closeup.words.includes("Outside") && s.closeup.words.includes("Inside"), JSON.stringify(s.closeup?.words));
    check("it stands in the window, clear of the cards and the panel", s.closeup.placed && s.closeup.placed.x - s.closeup.placed.width / 2 >= 0 && s.closeup.placed.x + s.closeup.placed.width / 2 <= WIDTH && s.closeup.placed.y - s.closeup.placed.height / 2 >= 56 && s.closeup.placed.y + s.closeup.placed.height / 2 <= HEIGHT, JSON.stringify(s.closeup?.placed));
    check("each ion's colour stands beside its name in the legend", s.chips.length >= 3 && s.chips.every((chip) => /^\S+ rgb\(/.test(chip)) && new Set(s.chips.map((chip) => chip.split(" ").slice(1).join(" "))).size >= Math.min(3, s.chips.length), JSON.stringify(s.chips));
    // The page's own numbers against the rule applied to the page's own arrays, with nothing rounded.
    const consistent = () =>
      evaluate(`(() => {
        const lens = ${L}, run = lens.run, step = lens.player.index, cell = lens.closeup.cell, membrane = lens.closeup.membrane.index;
        const F = 6.02214076e23 * 1.602176634e-19, R = 6.02214076e23 * 1.380649e-23, e = 1.602176634e-19;
        const species = run.sets.get("species").ids, voltage = run.records.get("vm").at(step, cell);
        const temperature = run.constants.get("temperature").at(), out = { arrows: null, charge: null };
        const arrows = lens.onMembrane.get("ion-push-pull")?.mark;
        if (arrows) {
          out.arrows = arrows.readings.map((term) => {
            const row = species.indexOf(term.id), z = run.constants.get("valence").at(0, row);
            const inside = run.records.get("concentration_mM." + term.id).at(step, cell), outside = run.constants.get("extracellular_concentration_mM").at(membrane, row);
            const push = R * temperature * (Math.log(inside) - Math.log(outside)), pull = z * F * voltage;
            const way = (x) => (x > 0 ? "out" : x < 0 ? "in" : null);
            return term.concentration === push && term.electrical === pull && term.sum === push + pull && term.size.concentration === Math.abs(push) / Math.abs(z * F) && term.size.sum === Math.abs(push + pull) / Math.abs(z * F) && term.drives.concentration === way(push) && term.drives.electrical === way(pull) && term.drives.sum === way(push + pull);
          });
        }
        const charge = lens.onMembrane.get("membrane-charge")?.mark;
        if (charge) {
          const C = run.constants.get("membrane_capacitance").at(membrane), A = run.constants.get("membrane_area").at(membrane), reading = charge.readings;
          const count = Math.abs(C * voltage) / e, piece = charge.piece.width_nm * charge.piece.depth_nm * 1e-6;
          out.charge = reading.coulombs === C * voltage && reading.charges === count && reading.per_um2 === count / (A * 1e12) && reading.marks === Math.min(160, Math.round((count / (A * 1e12)) * piece / charge.worth)) && reading.inside === (C * voltage < 0 ? "minus" : "plus");
          out.marks = [reading.marks, lens.closeup.piece.children.filter((child) => child.isInstancedMesh).map((mesh) => mesh.count)];
        }
        return out;
      })()`);
    let same = await consistent();
    check("every arrow's number is the rule applied to the run's saved arrays: R T ln(c inside / c outside), z F V and their sum, each ion driven the way of its own term", Array.isArray(same.arrows) && same.arrows.length >= 1 && same.arrows.every(Boolean), JSON.stringify(same.arrows));
    /** The page's numbers for the cell shown, against numbers worked out outside the viewer. */
    const against = (state_, number) => {
      const told = reference?.cells?.[String(number)];
      if (!told) return null;
      const near = (a, b, slack) => Math.abs(a - b) <= slack;
      const problems = [];
      for (const term of state_.closeup.arrows?.terms || []) {
        const want = told.terms[term.id];
        if (!want) continue;
        // Stored in 32 bits: a voltage to about 4e-6 mV, a concentration to 1 part in 10 million.
        if (!near(term.size.concentration * 1000, want.concentration_mV, 2e-4) || term.drives.concentration !== want.concentration) problems.push(`${term.id} concentration ${term.size.concentration * 1000} ${term.drives.concentration}`);
        if (!near(term.size.electrical * 1000, want.voltage_mV, 2e-4) || term.drives.electrical !== want.voltage) problems.push(`${term.id} voltage ${term.size.electrical * 1000} ${term.drives.electrical}`);
        if (!near(term.size.sum * 1000, want.left_mV, 4e-4) || term.drives.sum !== want.left) problems.push(`${term.id} left ${term.size.sum * 1000} ${term.drives.sum}`);
        if (!near(term.inside, want.inside, 2e-5)) problems.push(`${term.id} inside ${term.inside}`);
      }
      const charge = state_.closeup.charge;
      if (charge) {
        if (!near(charge.coulombs * 1e12, told.charge_pC, 2e-6) || !near(charge.charges, told.charges, 2) || !near(charge.per_um2, told.per_um2, 0.01) || charge.marks !== Math.round(told.on_piece)) problems.push(`charge ${charge.coulombs * 1e12} pC, ${charge.charges}, ${charge.per_um2}, ${charge.marks} marks`);
      }
      return problems;
    };
    const report = (state_) => {
      const terms = (state_.closeup.arrows?.terms || []).map((term) => `${term.id} (z ${term.valence}, ${term.inside.toFixed(4)} mM in, ${term.outside} mM out): concentration ${(term.size.concentration * 1000).toFixed(3)} mV ${term.drives.concentration}, voltage ${(term.size.electrical * 1000).toFixed(3)} mV ${term.drives.electrical}, left ${(term.size.sum * 1000).toFixed(3)} mV ${term.drives.sum}`);
      const charge = state_.closeup.charge;
      return `cell_${state_.closeup.cell} at ${state_.time.toFixed(0)} s, ${(state_.closeup.arrows ? state_.closeup.arrows.terms[0].voltage * 1000 : charge.voltage * 1000).toFixed(3)} mV: ${terms.join("; ")}${charge ? `; charge ${(charge.coulombs * 1e12).toFixed(4)} pC, ${Math.round(charge.charges).toLocaleString("en-US")} charges, ${Math.round(charge.per_um2).toLocaleString("en-US")} per square micrometre, ${charge.on_piece.toFixed(2)} on the piece, ${charge.marks} marks of ${charge.worth} at each face, ${charge.inside} inside` : ""}`;
    };
    // The charge beside the arrows, with a real press: its own channel.
    await press(option("surface", "membrane-charge"));
    s = await until((seen) => JSON.stringify(seen.closeup?.layers) === '["membrane-charge","ion-push-pull"]' && Boolean(seen.closeup.charge) && seen.keys.includes("charges") && /marks stand at the inner face/.test(seen.panel?.text || ""));
    await rest();
    s = await state();
    same = await consistent();
    check("Charge on the membrane row shows beside the arrows: capacitance times voltage, as many marks at each face as charges on the piece", JSON.stringify(s.closeup?.layers) === '["membrane-charge","ion-push-pull"]' && same.charge === true && same.marks[1].length === 2 && same.marks[1].every((count) => count === same.marks[0]), JSON.stringify([s.closeup?.layers, same.charge, same.marks]));
    note(report(s));
    if (reference?.cells?.[String(first.number)]) {
      const problems = against(s, first.number);
      check(`the numbers of cell_${first.number} are those worked out outside the viewer in 64 bits`, problems.length === 0, problems.join("; ") || "all within what 32-bit storage allows");
    }
    check("the legend names the marks and the arrows, and stays within the window", s.keys.includes("charges") && s.keys.includes("arrow-hollow") && s.keys.includes("arrow-faint") && s.keys.includes("arrow-solid") && s.legendBox[0] >= 0 && s.legendBox[1] <= HEIGHT, JSON.stringify([s.keys, s.legendBox]));
    check("the chosen cell's panel gives the numbers of the moment, each with the way it drives the ion", /On its membrane at 19 min 30 s/.test(s.panel?.text || "") && /Push of the concentration difference: [\d.]+ mV (into|out of) the cell/.test(s.panel.text) && /marks stand at the inner face/.test(s.panel.text), (s.panel?.text || "").slice(0, 400));
    note(`a frame with the close-up: ${s.frame} ms`);
    await shot("closeup");
    await seenRow({ check, evaluate, where: "a sheet, a cell chosen, its close-up and its panel" });
    // What stands behind them: the panel opens, and the cell stays chosen.
    await press("cells-legend .layer-details");
    s = await until((seen) => seen.panel?.title === "What the layers show");
    const said = s.panel?.text || "";
    check("the panel on what the layers show leaves the close-up where it is, and says the rule and each input", s.closeup?.cell === first.number && s.panel?.title === "What the layers show" && /Worked out by the viewer from the saved membrane voltage and concentration of each ion in the cell, with the concentration of each ion outside, the temperature and each ion's valence as the run's definition gives them/.test(said) && /capacitance times voltage/.test(said) && /the viewer's reading of the run's own files, not a declaration by the run/.test(said) && /A held bath keeps its composition/.test(said), `${s.closeup?.cell}; ${said.slice(0, 300)}`);
    // Another cell: the close-up is for that one. Chosen as the page's list would choose it, so that any cell can be reached.
    const second = wanted.find((number) => number !== first.number) ?? (first.number === 0 ? 1 : 0);
    await evaluate(`${V}.select("cell:${second}", { fly: true })`);
    s = await until((seen) => seen.closeup?.cell === second && (seen.closeup.words || []).some((text) => text.startsWith(`Membrane of cell_${second} at`)) && Boolean(seen.closeup.arrows) && Boolean(seen.closeup.charge));
    await rest();
    s = await state();
    same = await consistent();
    check("another cell chosen: the close-up is that cell's, with that cell's numbers", s.closeup?.cell === second && same.arrows.every(Boolean) && same.charge === true && new RegExp(`^Membrane of cell_${second} at`).test((s.closeup.words || []).find((text) => text.startsWith("Membrane of")) || ""), JSON.stringify([s.closeup?.cell, same]));
    note(report(s));
    if (reference?.cells?.[String(second)]) {
      const problems = against(s, second);
      check(`the numbers of cell_${second} are those worked out outside the viewer in 64 bits`, problems.length === 0, problems.join("; ") || "all within what 32-bit storage allows");
    }
    // Bold draws the same numbers more strongly.
    const quiet = JSON.stringify([s.closeup.arrows.terms.map((term) => term.size), s.closeup.charge.marks]);
    await press(option("strength", "bold"));
    s = await until((seen) => seen.strength === "bold" && (seen.closeup?.words || []).filter((text) => /^\d+$/.test(text)).length >= 2);
    check("Bold draws the same numbers more strongly, with a number at each part's tip", s.strength === "bold" && JSON.stringify([s.closeup.arrows.terms.map((term) => term.size), s.closeup.charge.marks]) === quiet && s.closeup.words.filter((text) => /^\d+$/.test(text)).length >= 2, JSON.stringify([s.strength, s.closeup.words]));
    await shot("closeup-bold");
    await press(option("strength", "quiet"));
    await until((seen) => seen.strength === "quiet");
    // The time moves: the close-up follows the record shown.
    const beforeTime = s.closeup.arrows.terms[0].voltage;
    await evaluate(`${L}.seek(0)`);
    s = await until((seen) => (seen.closeup?.words || []).some((text) => /^Membrane of .* at 0\.0 s/.test(text)) && seen.closeup.arrows?.terms[0].voltage !== beforeTime);
    same = await consistent();
    check("moved to the first record, the close-up shows that record's numbers and says its time", s.closeup.arrows.terms[0].voltage !== beforeTime && same.arrows.every(Boolean) && same.charge === true && /at 0\.0 s/.test((s.closeup.words || []).find((text) => text.startsWith("Membrane of")) || ""), JSON.stringify([s.closeup.arrows.terms[0].voltage, s.closeup.words[0]]));
    note(report(s));
    // No cell chosen: the close-up goes; the layers stay on and wait.
    await evaluate(`${V}.select(null)`);
    s = await until((seen) => seen.closeup === null && /Choose a cell/.test(seen.hint || ""));
    check("with no cell chosen the close-up is gone, and the layers wait for a cell", s.closeup === null && s.on.includes("ion-push-pull") && s.on.includes("membrane-charge") && /Choose a cell/.test(s.hint || ""), JSON.stringify([s.closeup, s.on, s.hint]));
    // A cell chosen again, and the layers switched off with real presses: the close-up goes with the last of them.
    await evaluate(`${V}.select("cell:${first.number}", { fly: true })`);
    await until((seen) => seen.closeup?.cell === first.number);
    await press(option("arrows", ""));
    s = await until((seen) => JSON.stringify(seen.closeup?.layers) === '["membrane-charge"]' && !seen.keys.includes("arrow-solid"));
    check("Off on the arrows row leaves the marks of the charge on the close-up", JSON.stringify(s.closeup?.layers) === '["membrane-charge"]' && !s.keys.includes("arrow-solid"), JSON.stringify([s.closeup?.layers, s.keys]));
    await press(option("surface", ""));
    s = await until((seen) => seen.closeup === null && !seen.on.includes("membrane-charge"));
    check("Off on the membrane row takes the close-up away; the cell stays chosen and the sheet is as it always was", s.closeup === null && s.selected === `cell:${first.number}` && JSON.stringify(s.on) === JSON.stringify(["voltage-tint", "voltage-relief"]), JSON.stringify([s.closeup, s.selected, s.on]));
  }

  if (scenario === "example") {
    // A run of invented numbers, said to be so on the picture, in the legend and in the run's card, never called an example
    // (18 November 2026: "Examples" are the landing's two experiments to start with).
    await open(`${run}time=1`);
    // The picture's own labels come a frame or two after the run is drawn: wait for them (a poll with a limit, never a fixed sleep).
    let s = await until((now) => now.flow.example.length > 0 && now.flow.legendExample);
    check(
      "a run of invented numbers says so: on the picture, in the legend, and under a heading of its own in the run's card, and none of them says example",
      s.flow.example.includes(INVENTED) && s.flow.legendExample === INVENTED && s.flow.headings.some((text) => /^Invented numbers$/i.test(text)) && !s.flow.headings.some((text) => /example/i.test(text)),
      JSON.stringify([s.flow.example, s.flow.legendExample, s.flow.headings])
    );
    // Ion traffic, with a real press: it waits for a cell, and offers the slow-down beside the true speed.
    await press(option("motion", "ion-traffic"));
    await fetched();
    s = await until((now) => now.on.includes("ion-traffic") && /Choose a cell/.test(now.hint || ""));
    check("Ion traffic waits for a cell to be chosen; the legend keeps no clock of its own, and the timeline gives the replay's speed", s.on.includes("ion-traffic") && s.closeup === null && /Choose a cell of the sheet/.test(s.hint || "") && s.flow.time.length === 0 && s.flow.speedButton?.text === "1×", JSON.stringify([s.on, s.hint, s.flow.time, s.flow.speedButton]));
    // A cell chosen with a real press on the sheet.
    let first = null;
    for (let number = 0; number < 19 && !first; number++) {
      const at = await cellAt(number);
      if (at) first = { number, ...at };
    }
    await click(first.x, first.y, 700);
    s = await until((now) => now.closeup?.cell === first.number && now.flow.through && now.closeup.placed?.fits !== false);
    await rest();
    s = await state();
    const through = s.flow.through, words = s.closeup?.words || [];
    const caption = words.find((text) => /Membrane of/.test(text)) || "";
    check(
      "a press on a cell draws a form for each of its channel populations and one for its pump, a lane through each, and the bare membrane's own lanes beside them: at true speed each a stream with its chevrons, no bead to count",
      s.selected === `cell:${first.number}` && through?.forms.length === 4 && through.forms[2] === "pump" && through.forms[3] === "membrane itself" && through.readings.length === 6 && through.drawn.streams === 6 && through.drawn.beads === 0 && through.drawn.chevrons >= 6 && through.drawn.chevrons <= 18,
      JSON.stringify([s.selected, through?.forms, through?.beads, through?.drawn])
    );
    check("the close-up says that its numbers are invented, and states what full width carries, the time it keeps and the interval", caption.startsWith(INVENTED) && /Streams as wide as their rates: full width is [\d,]+ ions a second · true speed, shown still\nmean of 0\.5 s to 1\.0 s/.test(caption), caption.slice(0, 260));
    const ways = Object.fromEntries((through?.readings || []).map((reading) => [`${reading.kind} ${reading.species}`, reading.way]));
    check("potassium leaves through its channels and sodium enters through its own; the pump carries three sodium out and two potassium in for each cycle", ways["channel K"] === "out of the cell" && ways["channel Na"] === "into the cell" && ways["pump Na"] === "out of the cell" && ways["pump K"] === "into the cell" && through.readings.filter((reading) => reading.kind === "pump").map((reading) => reading.per).join() === "-3,2", JSON.stringify(ways));
    check("each stream's beads a second are its ions a second over the token", through.readings.every((reading) => Math.abs(reading.beads - (Math.abs(reading.mean) * 6.02214076e8) / through.token) <= 1e-6 * reading.beads), JSON.stringify(through.readings.map((reading) => [reading.name, reading.species, reading.mean, reading.beads])));
    await shot("example-closeup");
    // Transfers takes the motion channel: the close-up goes, and beads cross the junctions.
    await press(option("motion", "transfers"));
    await fetched();
    s = await until((now) => now.on.includes("transfers") && now.closeup === null && now.flow.lanes && now.flow.statement.length === 1);
    check("Transfers takes the motion channel from Ion traffic: the close-up goes, and streams cross the junctions between cells", s.on.includes("transfers") && !s.on.includes("ion-traffic") && s.closeup === null && s.flow.lanes?.readings.length > 0 && /^Streams as wide as their rates: full width is [\d,]+ ions a second · true speed, shown still/.test(s.flow.statement[0] || ""), JSON.stringify([s.on, s.flow.statement, s.flow.lanes?.readings.length]));
    note(`example: ${JSON.stringify({ run: s.run, on: s.on, statement: s.flow.statement, token: s.flow.lanes?.token, moving: s.flow.lanes?.readings.filter((reading) => reading.beads > 0.5).length, frame_ms: s.frame, legend: s.legendBox })}`);
    await shot("example-transfers");
  }

  if (scenario === "flow") {
    const reference = process.env.REFERENCE ? JSON.parse(await readFile(path.resolve(process.env.REFERENCE), "utf8")) : null;
    const time = reference?.time ?? 0.4;
    const close = (actual, wanted, share = 2e-5) => Number.isFinite(actual) && Math.abs(actual - wanted) <= Math.abs(wanted) * share + 1e-30;
    await open(`${reference?.run ? `run=${reference.run}&` : run}time=${time}`);
    let s = await until((now) => now.on.includes("signal-fog") && now.flow.amounts && now.flow.tiles?.every((tile) => now.flow.regions.some((text) => text.startsWith(tile.name))));
    check("the run opens coloured by its secreted species, and nothing holds its height", JSON.stringify(s.on) === JSON.stringify(["signal-fog"]) && /^Amount of /.test(s.scale || ""), JSON.stringify([s.on, s.scale]));
    check("each space outside the cells is a flat tile with its name on it; a held bath is called one", s.flow.tiles?.length > 0 && s.flow.tiles.every((tile) => tile.level < s.low / 4) && s.flow.tiles.every((tile) => s.flow.regions.some((text) => text.startsWith(tile.name + (tile.held ? " (held bath)" : "")))), JSON.stringify([s.flow.tiles, s.flow.regions]));
    check("nothing moves and nothing is stated of beads before a layer on the motion channel is on", s.flow.statement.length === 0 && s.flow.time.length === 0, JSON.stringify([s.flow.statement, s.flow.time]));
    if (reference) {
      const names = Object.keys(reference.amounts);
      const page = Object.fromEntries([...(await evaluate(`${L}.cells.ids`)).map((name, n) => [name, s.flow.amounts.cells[n]]), ...(s.flow.tiles || []).map((tile, n) => [tile.name, s.flow.amounts.outside?.[n]])]);
      check("the amounts it colours by are the run's own, at the record shown", names.every((name) => close(page[name], reference.amounts[name], 1e-6)), JSON.stringify(page));
    }

    // Transfers: a real press on the legend's row for motion.
    await press(option("motion", "transfers"));
    await fetched();
    s = await until((now) => now.on.includes("transfers") && now.flow.lanes && now.flow.statement.length === 1);
    const lanes = Object.fromEntries((s.flow.lanes?.readings || []).map((reading) => [reading.name, reading]));
    const trueToken = s.flow.lanes?.token;
    check("pressing Transfers puts a lane on each border a saved total crosses, a stream at true speed, and the picture states what full width carries, the time and the interval", s.flow.lanes?.readings.length > 0 && /^Streams as wide as their rates: full width is [\d,]+ (molecule|ion)s? a second · true speed, shown still · mean of [\d.]+ s to [\d.]+ s$/.test(s.flow.statement[0] || ""), JSON.stringify([Object.keys(lanes), s.flow.statement]));
    check("the legend keeps no clock of its own: the replay's speed is the timeline's, true speed as this short run opens", s.flow.time.length === 0 && s.flow.speed === 1 && s.flow.speedButton?.text === "1×" && /^True speed: one second here is one second of the run$/.test(s.flow.speedButton.title), JSON.stringify([s.flow.time, s.flow.speed, s.flow.speedButton]));
    // A real press on the timeline's speed: the steps the run is offered, slower and faster, each in words.
    await press("cells-timeline .tl-speed");
    s = await until((now) => now.flow.speedsOpen);
    check(
      "a press on the timeline's speed lists the steps below true speed and above it, each saying what a second here is in the run",
      s.flow.speedsOpen && s.flow.speeds.length >= 4 && s.flow.speeds.some((text) => /^1\/1,000,000×slowed 1,000,000 times: one second here is one microsecond of the run$/.test(text)) && s.flow.speeds.some((text) => /^1\/1,000×slowed 1,000 times: one second here is one millisecond of the run$/.test(text)) && s.flow.speeds.some((text) => /^1×true speed: one second here is one second of the run\*$/.test(text)) && s.flow.speeds.every((text) => /: one second here is .* of the run\*?$/.test(text)),
      JSON.stringify(s.flow.speeds)
    );
    await shot("flow-speeds");
    await press("cells-timeline .tl-speed");
    s = await until((now) => !now.flow.speedsOpen);
    const carrying = s.flow.lanes.readings.filter((reading) => reading.mean).length;
    check("where nothing may move (a still picture) at true speed each lane that carries something is a stream, standing, with its chevrons for its way, and no bead to count", s.flow.lanes.beads.every((count) => count === 0) && s.flow.lanes.drawn.beads === 0 && s.flow.lanes.drawn.streams === carrying && s.flow.lanes.drawn.chevrons >= carrying && s.flow.lanes.drawn.chevrons <= 3 * carrying && s.flow.lanes.drawn.heads === 0, JSON.stringify([s.flow.lanes.beads, s.flow.lanes.drawn]));
    if (reference) {
      for (const [name, wanted] of Object.entries(reference.lanes)) {
        const got = lanes[name];
        check(`${name}: the page's mean rate is the growth of the run's saved total over the interval, and the bead goes from ${wanted.from} to ${wanted.to}`, got && close(got.before, wanted.before) && close(got.now, wanted.now) && close(got.mean, wanted.mean) && got.from === wanted.from && got.to === wanted.to, JSON.stringify(got));
        check(`${name}: beads a second are its particles a second over the token`, got && close(got.particles, Math.abs(wanted.mean) * 6.02214076e8) && close(got.beads, (Math.abs(wanted.mean) * 6.02214076e8) / reference.token), JSON.stringify([got?.particles, got?.beads]));
      }
      check("one token for the run, sized by its busiest lane over all its intervals", s.flow.lanes.token === reference.token && close(s.flow.lanes.busiest, reference.busiest), JSON.stringify([s.flow.lanes.token, s.flow.lanes.busiest]));
    }

    // The glow: a real press on its row.
    await press(option("glow", "energy-glow"));
    await fetched();
    s = await until((now) => now.on.includes("energy-glow") && now.flow.glow);
    const glows = Object.fromEntries((s.flow.glow?.readings || []).map((reading) => [reading.name, reading]));
    check("pressing Energy dissipated puts a glow where a ledger grows, and the legend gives its scale and says it is no temperature", s.flow.glow?.readings.length > 0 && s.flow.keys.some((text) => /The brightest stands for [\d.]+ [pfa]W; .*A magnitude, not a temperature/.test(text)), JSON.stringify([Object.keys(glows), s.flow.keys.filter((text) => /glow/i.test(text))]));
    if (reference) {
      for (const [name, wanted] of Object.entries(reference.glow)) {
        const got = glows[name];
        check(`${name}: the power is the growth of the run's ledger over the interval`, got && close(got.before, wanted.before) && close(got.now, wanted.now) && close(got.mean, wanted.mean) && close(got.share, wanted.mean / reference.full, 1e-4), JSON.stringify(got));
      }
      check("the glow's scale ends on a round number at or above the largest power of the run", close(s.flow.glow.full, reference.full, 1e-9), String(s.flow.glow.full));
    }

    // Slowed on the timeline, with real presses: a bead stands for fewer, and as many pass.
    const step = (speed) => `cells-timeline .tl-speed-step[data-speed="${speed}"]`;
    await press("cells-timeline .tl-speed");
    await until((now) => now.flow.speedsOpen);
    await press(step("0.001"));
    s = await until((now) => now.flow.speed === 0.001 && /slowed 1,000 times/.test(now.flow.statement[0] || ""));
    const slowed = Object.fromEntries((s.flow.lanes?.readings || []).map((reading) => [reading.name, reading]));
    // Slowed, fewer beads pass and each crosses more slowly (17 November 2026): the arithmetic holds against the token.
    const fewer = Object.keys(lanes).every((name) => !lanes[name].beads || (slowed[name].beads < lanes[name].beads && close(slowed[name].beads * s.flow.lanes.token, slowed[name].particles * 0.001, 1e-6)));
    check(
      "slowed a thousand times on the timeline, the stream resolves into packets: a packet stands for fewer and fewer pass, each crossing more slowly, standing as many as would be crossing; the picture, the legend and the timeline say so",
      s.flow.lanes.token < trueToken && s.flow.lanes.token >= 1 && /^[125]0*$/.test(String(s.flow.lanes.token)) && fewer && /^One packet is [\d,]+ (molecule|ion)s? · slowed 1,000 times, shown still/.test(s.flow.statement[0] || "") && s.flow.lanes.drawn.streams === 0 && s.flow.lanes.beads.every((count, n) => count === Math.min(18, Math.round(s.flow.lanes.readings[n].beads * s.flow.lanes.crossing))) && s.flow.keys.some((text) => text.startsWith("Slowed 1,000 times: one second here is one millisecond of the run") && /Slowed, the stream resolves into packets/.test(text)) && s.flow.speedButton?.text === "1/1,000×" && !s.flow.speedsOpen,
      JSON.stringify([trueToken, s.flow.lanes.token, s.flow.statement, s.flow.lanes.beads, s.flow.lanes.drawn, s.flow.speedButton])
    );
    await press("cells-timeline .tl-speed");
    await until((now) => now.flow.speedsOpen);
    await press(step("1"));
    s = await until((now) => now.flow.speed === 1 && !now.flow.speedsOpen);

    // Where things may move, what flows keeps the replay's clock. Every other step here looks at a still picture (the page
    // is opened with still=1, and paused at a time): this one lets the view move for a moment, first paused and then
    // playing (slowed a thousand times, so that the playhead stays in this interval, and its packets can be followed), then
    // at true speed (a stream), and puts the stillness back.
    const moving = await evaluate(`(async () => {
      const viewer = ${V}, lens = viewer.current, player = lens.player, mark = lens.drawn.get("transfers").mark;
      const lane = mark.lanes.reduce((most, item) => (item.perSecond > most.perSecond ? item : most), mark.lanes[0]);
      const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
      player.setSpeed(0.001);
      viewer.stage.rig.instant = false;
      lens.draw();
      viewer.stage.invalidate();
      await wait(1200);
      // Paused, nothing may be still on account of the view, yet the packets stand: the replay's clock does not run.
      const paused = { playing: player.playing, still: lens.still(), beads: lane.beads.slice(), statement: lens.tags.flow.text };
      await wait(1200);
      paused.later = lane.beads.slice();
      // What the stage hands each frame while the replay plays: its step for what glides (at most a tenth of a
      // second) and the time that really passed. The playhead keeps the second, so that the speed stated holds.
      const handed = [], began = player.time;
      const unhook = viewer.stage.onTick((dt, at, real) => { if (player.playing) handed.push([dt, real]); return false; });
      const wall = performance.now();
      player.play();
      await wait(600);
      // One long frame, made here: the page is kept busy for a third of a second, as a slow device would be.
      for (const until = performance.now() + 330; performance.now() < until; );
      await wait(1700);
      const first = lane.beads.slice(), drawn = mark.drawn, statement = lens.tags.flow.text, time = player.time;
      // A later look, once a frame has come (the browser of a check draws few frames a second): at most twenty seconds.
      let later = first;
      for (let tries = 0; tries < 100 && JSON.stringify(later) === JSON.stringify(first); tries++) {
        await wait(200);
        later = lane.beads.slice();
      }
      player.pause();
      unhook();
      const covered = player.time - time;
      const clock = { watched: (player.time - began) / player.speed, real: handed.reduce((sum, [, real]) => sum + real, 0) / 1000, steps: handed.reduce((sum, [dt]) => sum + dt, 0) / 1000, frames: handed.length, longest: Math.max(0, ...handed.map(([, real]) => real)), wall: (performance.now() - wall) / 1000, gaps: handed.map(([, real]) => Math.round(real)) };
      const rate = mark.readings()[mark.lanes.indexOf(lane)].beads, crossing = lane.crossing;
      // Put back to a still picture, slowed: the packets stand again as many as would be crossing.
      viewer.stage.rig.instant = true;
      lens.draw();
      viewer.stage.invalidate();
      const standing = lane.beads.length;
      // At true speed, played: a stream whose streaks run on with the replay's clock, and no bead to count.
      player.setSpeed(1);
      viewer.stage.rig.instant = false;
      lens.draw();
      const streaks = mark.tokens.flow.time;
      player.play();
      let stream = null;
      for (let tries = 0; tries < 100 && !stream; tries++) {
        await wait(200);
        if (mark.tokens.flow.time !== streaks) stream = { ran: mark.tokens.flow.time - streaks, drawn: mark.drawn, mode: mark.tokens.mode, statement: lens.tags.flow.text };
      }
      player.pause();
      viewer.stage.rig.instant = true;
      lens.draw();
      viewer.stage.invalidate();
      return { paused, first, later, drawn, statement, covered, clock, rate, crossing, still: lens.still(), standing, stream };
    })()`);
    check(
      "paused, the packets stand although the view may move, as many as would be crossing, and the picture says it is paused",
      moving.paused.playing === false && moving.paused.still === false && JSON.stringify(moving.paused.beads) === JSON.stringify(moving.paused.later) && moving.paused.beads.length === Math.min(18, Math.round(moving.rate * moving.crossing)) && /, paused · /.test(moving.paused.statement || ""),
      JSON.stringify(moving.paused)
    );
    check(
      "played slowed, packets set out one after another and travel in the replay's time: a lane holds about its rate times the crossing time, and its packets have moved a moment later",
      moving.first.length >= 1 && moving.first.length <= Math.ceil(moving.rate * moving.crossing) + 1 && moving.first.every((share) => share > 0 && share < 1) && JSON.stringify(moving.first) !== JSON.stringify(moving.later) && moving.drawn.chevrons >= 1 && moving.drawn.streams === 0 && /^One packet is [\d,]+ .* · slowed 1,000 times(: packets, crossing more slowly)? · /.test(moving.statement || "") && moving.covered > 0 && moving.covered < 0.05,
      JSON.stringify({ rate: moving.rate, first: moving.first.map((share) => Number(share.toFixed(2))), later: moving.later.map((share) => Number(share.toFixed(2))), drawn: moving.drawn, statement: moving.statement, covered: moving.covered })
    );
    // From the stage through the viewer to the playhead: a frame longer than a tenth of a second counts in full. Were
    // the time that really passed dropped on the way, the playhead would have covered the steps only.
    check(
      "the playhead covers the time that really passed, a long frame in full, so the speed stated holds on a slow device",
      moving.clock.frames >= 2 && moving.clock.longest > 150 && moving.clock.real - moving.clock.steps > 0.05 && Math.abs(moving.clock.watched - moving.clock.real) < 1e-6,
      JSON.stringify(moving.clock)
    );
    check("put back to a still picture, the packets stand again as many as would be crossing", moving.still === true && moving.standing === Math.min(18, Math.round(moving.rate * moving.crossing)), JSON.stringify([moving.still, moving.standing]));
    check("played at true speed, each lane is a stream whose streaks run on with the replay's clock, with no bead to count", Boolean(moving.stream) && moving.stream.ran > 0 && moving.stream.mode === "stream" && moving.stream.drawn.beads === 0 && moving.stream.drawn.streams >= 1 && /^Streams as wide as their rates/.test(moving.stream.statement || ""), JSON.stringify(moving.stream));

    // The panel: the numbers behind each bead and each glow, as the page gives them to be checked by hand.
    await press("cells-legend .layer-details");
    s = await until((now) => now.panel && /Transfers, a mean from/.test(now.panel.text) && /Energy dissipated, a mean from/.test(now.panel.text));
    check("the panel gives, for each lane and each glow, the two saved totals, the time between and the mean rate", Boolean(s.panel) && /the difference over [\d.]+ s/.test(s.panel.text) && /drawn as a stream: \d+ in a hundred of the rate at full width/.test(s.panel.text) && /in a hundred of the brightest glow/.test(s.panel.text) && /Worked out by the viewer from the saved totals/.test(s.panel.text), s.panel ? s.panel.text.slice(0, 200) : "no panel");
    note(`flow: ${JSON.stringify({ run: s.run, time: s.time, on: s.on, statement: s.flow.statement, token: s.flow.lanes?.token, lanes: s.flow.lanes?.readings.map((reading) => [reading.name, reading.mean, reading.beads, reading.from, reading.to]), glow: s.flow.glow?.readings.map((reading) => [reading.name, reading.mean, reading.share]), frame_ms: s.frame, legend: s.legendBox })}`);
    await shot("flow");
  }

  if (scenario === "picture") {
    // Pictures of the page as its address asks for it: one, or the few that PICTURES lists
    // ([{ name, query, size: [width, height] }]). At most four a call, so the browser is held briefly.
    const list = process.env.PICTURES ? JSON.parse(process.env.PICTURES) : [{ name: process.env.NAME || "picture", query: process.env.QUERY || `${run}time=1170` }];
    if (list.length > 4) throw new Error("at most four pictures a call: the one browser is shared");
    for (const item of list) {
      const [width, height] = item.size || [WIDTH, HEIGHT];
      await page("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });
      await open(item.query);
      // `do` is a script for the page once it has settled, with `viewer` and `lens` at hand (to open the legend on a phone, say).
      if (item.do) {
        await evaluate(`(async () => { const viewer = ${V}, lens = viewer.current; ${item.do} })()`);
        await rest();
        await settled({ moving: "auto" }); // (a) at rest; was 500 ms
      }
      const s = await state();
      note(`${item.name}: ${JSON.stringify({ flow: { statement: s.flow.statement, example: s.flow.example, legendExample: s.flow.legendExample, token: s.flow.lanes?.token, lanes: s.flow.lanes?.readings.length, glow: s.flow.glow?.readings.length }, size: [width, height], run: s.run, on: s.on, strength: s.strength, time: s.time, drops: s.drops, bar: s.bar, tallest_cells: Number((s.tallest / s.pitch).toFixed(2)), frame_ms: s.frame, rows: s.rows, cannot: s.cannot, legend: s.legendBox, closeup: s.closeup && { cell: s.closeup.cell, layers: s.closeup.layers, placed: s.closeup.placed, words: s.closeup.words } })}`);
      await shot(item.name);
    }
  }
} catch (error) {
  check("the run completed", false, error.stack || error.message);
} finally {
  await sleep(500); // (b) a window: "no script errors or blocked loads" watches the run through it (as long as the longest pause it stands for)
  for (const line of pageLog) console.log(line);
  // Whether the page's own font had arrived by the end: with the stand-in, words run longer and cards stand
  // taller, and a miss is read against that.
  note(`the page's own font: ${await evaluate(`document.fonts.status === "loaded" && ["Inter", "Space Grotesk"].every((family) => [...document.fonts].some((face) => face.family.includes(family) && face.status === "loaded")) ? "arrived" : "not arrived: the stand-in was shown, whose words run longer"`).catch(() => "not known")}`);
  check("no script errors or blocked loads were reported by the page", pageLog.length === 0, `${pageLog.length} messages`);
  socket.close();
  {
    const closed = new Promise((resolve) => chrome.once("close", resolve));
    chrome.kill();
    await Promise.race([closed, new Promise((resolve) => setTimeout(resolve, 4000))]);
    if (chrome.exitCode === null && chrome.signalCode === null) chrome.kill("SIGKILL");
    await Promise.race([closed, new Promise((resolve) => setTimeout(resolve, 2000))]);
  }
  server.close();
  release();
}
const failed = results.filter((ok) => !ok).length;
console.log(`${results.length - failed} of ${results.length} checks passed`);
process.exit(failed ? 1 : 0);
