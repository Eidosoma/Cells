// Checks of the replay view that need no browser: a run file is read as the contract
// says (schema/RUN_VIEW.md), the playhead behaves, and the colour ramp reads one way.
//
//   node --test tests/replay.test.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { syntheticRun, syntheticIndex } from "./helpers/synthetic_replay.mjs";
import { validateReplay, Run } from "../src/replay/run.js";
import { openReplay, loadRun, loadPart, decodeBase64 } from "../src/replay/source.js";
import { Player, SPEEDS } from "../src/replay/player.js";
import { Catalogue, RUN } from "../src/replay/catalogue.js";
import { Ramp, luminance, parse } from "../src/replay/ramp.js";
import { clock, duration, niceDomain, number, reading } from "../src/replay/format.js";
import { DEFAULT_RUNS, RUN_FILE_LIMIT } from "../tools/lib/build_page.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const overlay = JSON.parse(await readFile(path.join(ROOT, "data", "replays", "overlay.json"), "utf8"));
const { file, entry } = syntheticRun();
const copy = () => JSON.parse(JSON.stringify(file));

test("the synthetic run follows the replay format and says it is synthetic", () => {
  assert.deepEqual(validateReplay(file), []);
  assert.match(file.view.derivation[0], /synthetic/i);
  assert.match(file.view.run.label, /synthetic/i);
  assert.match(file.view.run.id, /^[a-z0-9.-]+$/);
  for (const record of file.view.records) assert.equal(record.offset % 4, 0, `${record.id} is not aligned`);
});

test("a run file that breaks the contract is refused with the reason", () => {
  const cases = [
    [(bad) => (bad.format = "something else"), /format is/],
    [(bad) => (bad.view.records[1].offset = 3), /multiple of 4/],
    [(bad) => (bad.view.records[1].shape = [9999, 127]), /past the end|times, the run has/],
    [(bad) => (bad.view.records = bad.view.records.filter((record) => record.id !== "t")), /no record of the times/],
    [(bad) => (bad.view.events[0].at.index = 9999), /unknown set or index/],
    [(bad) => (bad.view.sets[1].geometry.ends[0] = [0, 9999]), /does not exist/],
    [(bad) => delete bad.view.records.find((record) => record.id === "junction_abundance").quantised, /must be marked quantised/],
    [(bad) => (bad.view.derivation = []), /must list its derivation/],
    [(bad) => (bad.view.run.note = "see /home/someone/runs"), /machine path/],
  ];
  for (const [damage, expected] of cases) {
    const bad = copy();
    damage(bad);
    const problems = validateReplay(bad);
    assert.ok(problems.some((problem) => expected.test(problem)), `expected ${expected}, got ${JSON.stringify(problems)}`);
    assert.throws(() => openReplay(bad), /does not follow the replay format/);
  }
  const short = copy();
  short.payload.byte_length += 4;
  assert.throws(() => openReplay(short));
});

test("an opened run gives back what was saved, at the right place and time", () => {
  const run = openReplay(file, entry);
  assert.ok(run instanceof Run);
  assert.equal(run.sets.get("cell").ids.length, 127);
  assert.equal(run.sets.get("junction").ids.length, 342);
  assert.equal(run.events.length, 85);
  assert.equal(run.start, 0);
  assert.equal(run.end, 2340);
  const vm = run.records.get("vm");
  // The payload's own bytes, read independently.
  const bytes = decodeBase64(file.payload.data);
  const direct = new Float32Array(bytes, vm.offset, vm.shape[0] * vm.shape[1]);
  assert.equal(vm.at(7, 30), direct[7 * 127 + 30]);
  const disc = run.regions[0].indices;
  assert.equal(disc.length, 37);
  assert.ok(vm.at(0, disc[0]) > -0.03 && vm.at(0, 0) < -0.07, "the disc starts depolarised and the rest at rest");
  assert.deepEqual(run.recordsOn("cell").map((record) => record.id), ["vm", "generation"]);
});

test("the record shown at a time is the last one saved at or before it, for uneven times", () => {
  const run = openReplay(file, entry);
  assert.equal(run.indexAt(-5), 0);
  assert.equal(run.indexAt(0), 0);
  assert.equal(run.indexAt(9.99), 0);
  assert.equal(run.indexAt(10), 1);
  // An event's own time finds the record taken at it, though times are stored as 32-bit floats.
  const first = run.events[0];
  const at = run.indexAt(first.time);
  assert.ok(Math.abs(run.t[at] - first.time) < 1e-3, `record ${at} is at ${run.t[at]}, the event at ${first.time}`);
  assert.equal(run.indexAt(1e9), run.count - 1);
  for (let k = 1; k < run.count; k++) assert.ok(run.t[k] >= run.t[k - 1], "times are in order");
  assert.equal(run.eventsBy(first.time - 0.01), 0);
  assert.equal(run.eventsBy(first.time), 1);
  assert.equal(run.eventsBy(1e9), 85);
  assert.equal(run.eventsBetween(first.time - 1, first.time).length, 1);
  const slot = first.at.index;
  assert.ok(run.eventsOf("cell", slot).some((event) => event === first));
  assert.equal(run.t[run.indexFrom(2020)], 2020);
});

test("a quantised record is drawn but never printed, and an invalid record is flagged", () => {
  const run = openReplay(file, entry);
  const formed = run.records.get("junction_abundance");
  assert.equal(formed.quantised, true);
  assert.ok(formed.at(0, 0) > 0.99 && formed.at(0, 0) <= 1);
  assert.equal(formed.text(0, 0), null);
  assert.equal(reading({ unit: "1", quantised: true }, 0.4), null);
  assert.equal(run.records.get("vm").text(0, 0).endsWith(" mV"), true);

  const flagged = openReplay(syntheticRun({ invalidFrom: 2000 }).file);
  assert.equal(flagged.isValid(0), true);
  assert.equal(flagged.isValid(flagged.indexAt(2100)), false);
  const plain = copy();
  plain.view.records = plain.view.records.filter((record) => record.id !== "valid");
  assert.equal(openReplay(plain).isValid(5), true, "a run that saves no flag has only valid records");
});

test("a run is found inline in the page first, then fetched from beside it", async () => {
  const text = JSON.stringify(file);
  const page = { querySelector: (selector) => (selector.includes(`data-replay="${entry.id}"`) ? { textContent: text } : null) };
  const inline = await loadRun(entry, { root: page, fetcher: () => assert.fail("an inline run must not be fetched") });
  assert.equal(inline.id, entry.id);

  const asked = [];
  const fetcher = async (url) => {
    asked.push(url);
    return { ok: true, json: async () => JSON.parse(text) };
  };
  const fetched = await loadRun(entry, { root: { querySelector: () => null }, fetcher });
  assert.deepEqual(asked, [entry.file]);
  assert.equal(fetched.count, inline.count);

  await assert.rejects(loadRun(entry, { root: null, fetcher: async () => ({ ok: false, status: 404 }) }), /404/);
  await assert.rejects(loadRun({ ...entry, id: "e07-v1--another--seed9" }, { root: null, fetcher }), /holds run/);

  // A request that gets no answer is made again, twice at most; an answer, "not there" included, is taken at its word (22
  // December 2026: one request the network dropped left a whole view empty).
  const dropping = (drops, status = 200) => {
    const counted = { asked: 0 };
    counted.fetcher = async () => {
      counted.asked += 1;
      if (counted.asked <= drops) throw new TypeError("Failed to fetch");
      return { ok: status === 200, status, json: async () => JSON.parse(text) };
    };
    return counted;
  };
  const [once, never, missing] = [dropping(1), dropping(Infinity), dropping(0, 404)], from = (counted) => loadRun(entry, { root: null, fetcher: counted.fetcher });
  await Promise.all([from(once).then((run) => assert.equal(run.id, entry.id)), assert.rejects(from(never), /^TypeError: Failed to fetch$/), assert.rejects(from(missing), /answered 404$/)]);
  assert.deepEqual([once.asked, never.asked, missing.asked], [2, 3, 1]);
});

test("the playhead plays at its speed, stops at the end and steps by saved records", () => {
  const run = openReplay(file, entry);
  const player = new Player();
  const heard = [];
  player.addEventListener("time", () => heard.push("time"));
  player.addEventListener("state", () => heard.push("state"));
  player.load(run);
  assert.equal(player.time, 0);
  assert.equal(player.tick(1000), false, "paused: no movement");
  player.play();
  assert.equal(player.tick(500), true);
  assert.equal(player.time, 30);
  assert.equal(player.index, run.indexAt(30));
  player.setSpeed(SPEEDS[2]);
  player.tick(1000);
  assert.equal(player.time, 30 + SPEEDS[2]);
  player.seek(1e9);
  assert.equal(player.time, run.end);
  assert.equal(player.tick(1000), false);
  assert.equal(player.playing, false, "it stops at the end");
  player.play();
  assert.equal(player.time, run.start, "playing from the end starts over");
  player.pause();
  player.seek(12);
  player.step(1);
  assert.ok(Math.abs(player.time - run.events[0].time) < 1e-3, "one step forward lands on the next saved record");
  player.step(-1);
  assert.equal(player.time, 10);
  player.seek(-50);
  assert.equal(player.time, 0);
  assert.ok(heard.includes("time") && heard.includes("state"));
});

test("the ramp is one hue that reads in one direction, in both themes", () => {
  const light = new Ramp(["#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]);
  const dark = new Ramp(["#1c5cab", "#2a78d6", "#5598e7", "#86b6ef", "#b7d3f6"]);
  for (const [ramp, direction] of [[light, -1], [dark, 1]]) {
    let last = luminance(ramp.at(0));
    for (let k = 1; k <= 20; k++) {
      const next = luminance(ramp.at(k / 20));
      assert.ok((next - last) * direction > 0, "lightness changes one way along the ramp");
      last = next;
    }
    assert.deepEqual(ramp.at(0), parse(ramp.hex[0]));
    assert.deepEqual(ramp.at(1), parse(ramp.hex[4]));
    assert.deepEqual(ramp.at(NaN), parse(ramp.hex[0]));
    assert.match(ramp.css(), /^linear-gradient\(to right, #/);
  }
  // The page's tokens are these same stops.
  return readFile(path.join(ROOT, "src", "page.css"), "utf8").then((css) => {
    assert.equal(css.match(/--seq-0: #6da7ec; --seq-1: #3987e5; --seq-2: #256abf; --seq-3: #184f95; --seq-4: #0d366b;/g)?.length, 1);
    assert.equal(css.match(/--seq-0: #1c5cab; --seq-1: #2a78d6; --seq-2: #5598e7; --seq-3: #86b6ef; --seq-4: #b7d3f6;/g)?.length, 2);
  });
});

test("times and values are written in plain units", () => {
  assert.equal(clock(13.785, { precise: true }), "13.8 s");
  assert.equal(clock(750), "12 min 30 s");
  assert.equal(clock(2340), "39 min");
  assert.equal(clock(3900), "1 h 5 min");
  assert.equal(duration(2340), "39 min");
  assert.equal(number(-21.74, 1), "−21.7");
  assert.equal(number(-0.01, 1), "0.0");
  assert.equal(reading({ unit: "V", dtype: "float32" }, -0.0217), "−21.7 mV");
  assert.deepEqual(niceDomain(-78.7, -18.5), { low: -80, high: -10, step: 10 });
  assert.deepEqual(niceDomain(0, 3), { low: 0, high: 3, step: 0.5 });
});

test("the catalogue describes a run in the experiment's own words and judges nothing", () => {
  const index = syntheticIndex(overlay.experiments["e07-v1"], [entry]);
  const catalogue = new Catalogue(index);
  assert.equal(catalogue.sections().length, 1);
  const before = catalogue.describe(RUN + entry.id);
  assert.equal(before.id, RUN + entry.id);
  assert.ok(before.chips.some((chip) => chip.label === "Recorded class: Erosion"));
  assert.match(before.note, /experiment's own summary/);
  assert.deepEqual(before.related[0].ids, overlay.experiments["e07-v1"].engine_entities);
  assert.equal(before.sections.length, 0, "before the file is in, only the catalogue's facts");

  const after = catalogue.describe(RUN + entry.id, openReplay(file, entry));
  const facts = Object.fromEntries(after.facts);
  assert.equal(facts["Disc size"], "37 cells");
  assert.equal(facts["Residence time R"], "1020 s (17 min)");
  const readouts = after.sections.find((section) => section.title === "What the run recorded").items;
  const supplementary = readouts.find((item) => item.label === "ΔJ over the records, mean");
  assert.equal(supplementary.tag, "Supplementary");
  assert.match(supplementary.note, /not judged/);
  assert.equal(readouts.find((item) => item.label === "ΔJ").tag, null);
  assert.match(after.disclosures[0].lines[0], /synthetic/i);

  // A value the run did not record is said to be missing, never shown as zero.
  const missing = copy();
  missing.view.run.readouts.push({ id: "recruitment_fraction", value: null, supplementary: false, status: null });
  const told = catalogue.describe(RUN + entry.id, openReplay(missing, entry)).sections[0].items.find((item) => item.label === "Recruitment fraction");
  assert.equal(told.detail, "none recorded");
  assert.equal(catalogue.describe("run:no-such-run"), null);
});

// The adapter's real output, where the README's steps made it (out/runs; "From a fresh checkout", step 2): the loader must
// take every file of it as it is, and every run must hold what the contract (schema/RUN_VIEW.md) asks of each.
const adapted = DEFAULT_RUNS;
const unmade = existsSync(path.join(adapted, "index.json")) ? false : "no out/runs/index.json: the README's steps make it (From a fresh checkout, step 2: npm run adapt:runs -- --evidence PATH, then the call that adds the test sheet)";
test("adapted runs, when present, are read by the loader", { skip: unmade }, async () => {
  const index = JSON.parse(await readFile(path.join(adapted, "index.json"), "utf8"));
  assert.equal(index.format, "cells.visualizer.replay_index@1");
  assert.ok(index.runs.length > 0);
  const catalogue = new Catalogue(index);
  // Each file is read as the page fetches it, from beside the page, and is under the limit of a run's file (RUN_FILE_LIMIT,
  // the adapter's LIMIT_BYTES), a part's file as much as the run's own.
  const read = async (file) => {
    const text = await readFile(path.join(adapted, path.basename(file)), "utf8");
    assert.ok(Buffer.byteLength(text) < RUN_FILE_LIMIT, `${path.basename(file)} is ${Buffer.byteLength(text)} bytes, not under ${RUN_FILE_LIMIT}`);
    return text;
  };
  const fetcher = async (file) => {
    const text = await read(file);
    return { ok: true, json: async () => JSON.parse(text) };
  };
  for (const item of index.runs) {
    const data = JSON.parse(await read(item.file));
    assert.deepEqual(validateReplay(data), [], item.id);
    const run = openReplay(data, item);
    assert.equal(run.id, item.id);
    assert.equal(run.count, item.records);
    // Every part the run lists is fetched and taken in by the loader, from the file the catalogue names; then no record waits.
    for (const part of run.parts.keys()) await loadPart(run, part, { root: null, fetcher });
    assert.equal(run.pending.size, 0, `${item.id}: a record waits for a file the run does not list`);

    // Its card: the catalogue's arm, seed, length and saved records, and the engine models that a run of the engine names
    // (RUN_VIEW.md, `run`); a run of invented numbers names none (`view.example`). A run of the engine's card has more than
    // four facts, as before; the test sheet of invented numbers has three (no seed, label, engine model or revision).
    const facts = new Map(catalogue.describe(RUN + item.id, run).facts);
    const seed = item.seed === null || item.seed === undefined ? undefined : String(item.seed);
    assert.deepEqual([facts.get("Arm"), facts.get("Seed"), facts.get("Length of the run"), facts.get("Saved records")], [item.arm, seed, clock(item.end_s), String(item.records)], item.id);
    assert.equal(facts.has("Engine models"), !data.view.example, `${item.id}: a run of the engine names its engine models, and a run of invented numbers none`);
    if (!data.view.example) assert.ok(facts.size > 4, `${item.id}: ${facts.size} facts`);

    // Something to colour its cells by, as the replay view opens a run (src/lenses/replay.js, open): a record over the cells
    // in the run's own file, neither quantised nor of states; or, where its experiment opens on a record (opens.record),
    // parts that bring it.
    const entry = overlay.experiments[item.experiment] || {};
    const colours = data.view.records.filter((record) => record.set === "cell" && record.axes.length === 2 && record.part === undefined && !record.quantised && !record.words);
    assert.ok(colours.length || (entry.opens?.record && run.parts.size), `${item.id}: nothing over its cells to colour them by`);

    // The voltage, where the run records one: there once its parts are in, in volts, and not quantised. It is in the run's
    // own file, except in a part of an example whose picture opens on a quantity its driver states (`part_of` and
    // `opens.record`), which has its voltages in a file of their own (RUN_VIEW.md). A cell's voltage and its membrane's are
    // one array, declared twice, exactly where every cell has one membrane, in the cells' order (RUN_VIEW.md, `same_as`,
    // and "A voltage for a cell"): no voltage is dropped, and none is averaged.
    const cells = run.sets.get("cell"), membranes = run.sets.get("membrane");
    const one = Boolean(cells && membranes?.geometry?.kind === "on" && membranes.geometry.set === "cell" && membranes.ids.length === cells.ids.length && membranes.geometry.index.every((cell, k) => cell === k));
    const apart = Boolean(entry.part_of && entry.opens?.record);
    const voltages = ["vm", "membrane_voltage_V"].filter((id) => data.view.records.some((record) => record.id === id));
    for (const id of voltages) {
      const voltage = run.records.get(id);
      assert.ok(voltage, `${item.id}: ${id} is declared and not there`);
      assert.deepEqual([voltage.set, voltage.dtype, voltage.unit, Boolean(voltage.quantised), voltage.scale], [id === "vm" ? "cell" : "membrane", "float32", "V", false, undefined], `${item.id}: ${id}`);
      assert.equal(voltage.part !== undefined, apart, `${item.id}: ${id} is ${voltage.part ? `in its part ${voltage.part}` : "in the run's own file"}`);
    }
    if (voltages.length) {
      assert.equal(voltages.length, one ? 2 : 1, `${item.id}: ${voltages.join(" and ")} declared, and ${one ? "" : "not "}one membrane on each cell`);
      if (one) assert.ok(run.records.get("vm").same_as === "membrane_voltage_V" || run.records.get("membrane_voltage_V").same_as === "vm", `${item.id}: the cells' and the membranes' voltage are two arrays`);
    }

    for (const event of run.events) {
      const k = run.indexAt(event.time);
      assert.ok(Math.abs(run.t[k] - event.time) < 1e-3, `${item.id}: no record at the event of ${event.time} s`);
    }
  }
});

test("what an experiment found is two facts from the record, and a run's class is not one of them", () => {
  const catalogue = new Catalogue({
    experiments: [
      { id: "a", label: "A", outcome: { judged: true, status: "Judged", answer: "no", label: "It did not hold", text: "The record's line.", sources: [{ path: "PROGRESS.md" }] }, stops: { "planned end": { label: "Ran to its planned end" }, halted: { label: "Stopped early", early: true } } },
      { id: "b", label: "B", outcome: { judged: false, status: "Development runs", answer: "yes", label: "ignored", text: "Nothing is judged." } },
      { id: "c", label: "C" },
    ],
    runs: [
      { id: "a--x--seed1", experiment: "a", arm: "x", seed: 1, class: "erosion", stop: "planned end" },
      { id: "a--x--seed2", experiment: "a", arm: "x", seed: 2, stop: "halted", refusal: "a refusal the run records" },
      { id: "b--y--seed1", experiment: "b", arm: "y", seed: 1, stop: "something else" },
    ],
  });
  const judged = catalogue.outcomeOf(catalogue.experiments.get("a"));
  assert.deepEqual([judged.judgedMark, judged.judgedLabel, judged.answerMark, judged.label], ["yes", "Judged", "no", "It did not hold"]);
  assert.equal(judged.spoken, "Judged. It did not hold");
  // Nothing judged means no answer, whatever the entry says.
  const open = catalogue.outcomeOf(catalogue.experiments.get("b"));
  assert.deepEqual([open.judgedMark, open.answer, open.answerMark, open.label], ["none", null, "none", ""]);
  assert.equal(catalogue.outcomeOf(catalogue.experiments.get("c")), null);
  // A run says how it ended; its class stays a class.
  assert.deepEqual(catalogue.endOf(catalogue.byId.get("a--x--seed1")), { label: "Ran to its planned end", early: false, refusal: null });
  assert.deepEqual(catalogue.endOf(catalogue.byId.get("a--x--seed2")), { label: "Stopped early", early: true, refusal: "a refusal the run records" });
  assert.equal(catalogue.endOf(catalogue.byId.get("b--y--seed1")).label, "Stopped: something else");
  assert.equal(catalogue.classOf(catalogue.byId.get("a--x--seed2")), null, "a run without a class shows none");
});


test("the timeline says a time with what it lies in: a run's length, or, where its records start later, its first and last record", async () => {
  const { whereWords, SECONDS } = await import("../src/replay/player.js");
  // A run from nought: its own time of its length, as always.
  assert.deepEqual(whereWords({ time: 0.4, start: 0, end: 4 }), { now: "0.4 s", of: " of 4 s" });
  // One period of a longer run, packaged to loop (its records run from 8 s to 10 s): the run's own time, between its two ends,
  // and never "10 s of 2 s".
  assert.deepEqual(whereWords({ time: 9.2, start: 8, end: 10 }), { now: "9.2 s", of: ", between 8 s and 10 s" });
  assert.deepEqual(whereWords({ time: 10, start: 8, end: 10, base: SECONDS }), { now: "10 s", of: ", between 8 s and 10 s" });
  // A time base of its own (counted steps) keeps its own words for both.
  const counted = { clock: (value) => `step ${value}`, length: (value) => `${value} steps` };
  assert.deepEqual(whereWords({ time: 3, start: 0, end: 12, base: counted }), { now: "step 3", of: " of 12 steps" });
  assert.deepEqual(whereWords({ time: 5, start: 2, end: 12, base: counted }), { now: "step 5", of: ", between step 2 and step 12" });
});
