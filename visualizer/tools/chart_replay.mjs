#!/usr/bin/env node
// Charts of a play package of the spatial replay, written to a file with no browser: the SVG the page's workbench
// draws for the same request (src/charts/sheet.js is what both call), and the samples it plots as CSV.
//
//   node tools/chart_replay.mjs PACKAGE --charts CHARTS --out FILE.svg
//        [--runs RUN[,RUN]] [--lineup ID] [--size WIDTHxHEIGHT] [--theme light|dark] [--csv FILE.csv] [--list]
//
//   PACKAGE   a play package's folder (the one tools/pack_replay.py writes), with experiment_package.json at its top
//   --charts  what is charted, in the grammar of the page's address (src/charts/request.js): each chart a kind and, in
//             brackets, its tracks, with semicolons between charts, as in 'line(shaft-speed);strip(slow-state);t(0.5,2)'.
//             A shell reads brackets and semicolons as its own: write the value between single quotes.
//   --runs    one run's id, or two with a comma between: the runs shown, in that order. Without it, the runs the page
//             opens on (src/spatial/comparisons.js: the opening): the two arms of the package's first comparison, an arm
//             that is a refused pick alone left out and said; the first two runs where the package states none
//   --compare one of the package's comparisons, by its id: its two arms by the same rule, in place of the opening's
//   --lineup  line two runs up at an exact event of a kind both have, by its id as --list prints it. Without it the
//             runs are at equal time from each run's own start
//   --size    the sheet's width and the height of one chart's plot, in pixels (960x120 unless said)
//   --theme   light (unless said) or dark: the page's two
//   --csv     also write the samples the charts plot
//   --list    print what the package's runs offer to chart, each with what to write for it, and stop
//
// It reads the package through the viewer's own reader (src/spatial/package.js) and refuses what the reader refuses:
// a package or a run that cannot be read, a resource that is not the bytes its index gives, a category its quantity
// does not name. It ends with 0 where the file was written, with 2 where what was asked for cannot be drawn (each
// reason said), and with 1 where the package cannot be read.

import { createWriteStream, realpathSync } from "node:fs";
import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { formatCharts, parseCharts } from "../src/charts/request.js";
import { THEMES } from "../src/charts/scene.js";
import { contextOf, csvOf, drawSheet, offered, offeredMembers, sheetSvg, specOf } from "../src/charts/sheet.js";
import { casesOf, comparisonsOf } from "../src/spatial/comparisons.js";
import { Lineup, lineupsOf } from "../src/spatial/lineup.js";
import { openPackage } from "../src/spatial/package.js";
import { Series } from "../src/spatial/series.js";
import { folderResolver } from "./lib/package_folder.mjs";

/** The size a sheet has where none is asked for: its width, and the height of one chart's plot. */
export const DEFAULT_SIZE = Object.freeze({ width: 960, plotHeight: 120 });

class Refusal extends Error {
  constructor(code, lines) {
    super(lines.join("\n"));
    this.code = code;
    this.lines = lines;
  }
}

/**
 * The run ids a package is charted with where none are asked for, by the page's own rule (src/spatial/comparisons.js):
 * the arms of the comparison named (`compare`, its id), or of the opening. { ids, notes }: `notes` says what it opened
 * on and names an arm that is a refused pick alone, which is no run and is left out. Refuses a comparison the package
 * does not state, and one, or an opening, of which neither arm is a run.
 */
export function armsAsked(pkg, compare = null) {
  const cases = casesOf(pkg.runs, pkg.refused), named = (arm) => `${arm.case_id}${arm.run_id ? ` (run ${arm.run_id})` : ", a pick a check refused before it ran: it is no run, and is not charted"}`;
  let comparison = null, arms;
  if (compare !== null) {
    const found = comparisonsOf(pkg.manifest, pkg.runs, pkg.refused).find((item) => item.comparison.comparison_id === compare);
    if (!found) throw new Refusal(2, [`The package states no comparison ${JSON.stringify(compare)}${pkg.manifest.comparisons?.length ? `: its comparisons are ${comparisonsOf(pkg.manifest, pkg.runs, pkg.refused).map((item) => item.comparison.comparison_id).join(", ")}` : ""}.`]);
    ({ comparison, arms } = found);
  } else {
    if (pkg.opening.unread) throw new Refusal(2, ["The package's first comparison cannot be read as one, so it opens on no run: name the runs (--runs) or a comparison (--compare).", ...pkg.problems.filter((problem) => problem.code.startsWith("comparison.")).slice(0, 12).map((problem) => `${problem.code}: ${problem.says}`)]);
    ({ comparison, arms } = pkg.opening);
  }
  const ids = arms.map((arm) => arm.run_id).filter((id) => id !== null);
  const which = comparison ? `the comparison ${JSON.stringify(comparison.comparison_id)} (${comparison.kind}), ${compare === null ? "the package's first, as the page opens it" : "as asked"}` : null;
  if (!ids.length) throw new Refusal(2, [`Neither arm of ${which}, is a run: ${arms.map(named).join("; ")}. Name the runs to chart (--runs).`]);
  // Said only where the runs charted are not simply the arms: an arm that is a refused pick, or a case with repeats.
  const notes = arms.filter((arm) => arm.run_id === null).map((arm) => `Of the arms of ${which}, ${named(arm)}.`);
  if (arms.some((arm) => (cases.get(arm.case_id)?.runs.length ?? 0) > 1)) notes.push(`A case of an arm of ${which ?? "the opening"} has repeats: its first run in the manifest is charted, as the page shows it in space (--runs names another).`);
  return { ids, notes };
}

/** A package's runs opened through the reader: { pkg, runs, notes }, the runs asked for (their ids), or those of a comparison (its id), or the opening's. */
export async function openRuns(folder, ids = null, compare = null) {
  const pkg = await openPackage(folderResolver(folder));
  if (!pkg.level || pkg.blocked) throw new Refusal(1, [pkg.blocked || "The package cannot be read.", ...pkg.problems.slice(0, 12).map((problem) => `${problem.code}: ${problem.says}`)]);
  if (ids && compare !== null) throw new Refusal(2, ["Name the runs (--runs) or a comparison (--compare), not both."]);
  const asked = ids ? { ids, notes: [] } : armsAsked(pkg, compare);
  const wanted = asked.ids;
  const unknown = wanted.filter((id) => !pkg.runs.some((entry) => entry.run_id === id));
  if (unknown.length || !wanted.length || wanted.length > 2 || new Set(wanted).size !== wanted.length) throw new Refusal(2, [unknown.length ? `The package has no run ${unknown.map((id) => JSON.stringify(id)).join(" or ")}: its runs are ${pkg.runs.map((entry) => entry.run_id).join(", ")}.` : "One run, or two different ones, are charted at a time."]);
  const runs = await Promise.all(wanted.map((id) => pkg.openRun(id)));
  const unread = runs.find((run) => run.blocked);
  if (unread) throw new Refusal(1, [`${unread.label}: ${unread.blocked}`, ...unread.problems.slice(0, 12).map((problem) => `${problem.code}: ${problem.says}`)]);
  return { pkg, runs, notes: asked.notes };
}

/**
 * The sheet a request gives of a package's runs: { svg, csv, specs, charts }. `charts` is the value of the address's
 * parameter, `size` { width, plotHeight }, `theme` "light" or "dark", `lineup` the id of a way to line two runs up
 * (src/spatial/lineup.js) or null. Throws a Refusal (its `code` 1 or 2, its `lines` the reasons) where it cannot.
 */
export async function chartSheet({ pkg, runs, charts, size = DEFAULT_SIZE, theme = "light", lineup = null }) {
  const request = parseCharts(charts);
  if (request.problems.length) throw new Refusal(2, request.problems);
  if (!request.charts.length) throw new Refusal(2, ["Nothing is charted: --charts names at least one chart, as in 'line(a-track)'."]);
  if (!THEMES[theme]) throw new Refusal(2, [`${JSON.stringify(theme)} is not a theme: light or dark.`]);
  const choices = lineupsOf(runs), choice = lineup ? choices.find((item) => item.id === lineup) : null;
  if (lineup && !choice) throw new Refusal(2, [`The runs cannot be lined up at ${JSON.stringify(lineup)}: ${choices.length ? `they can at ${choices.map((item) => item.id).join(", ")}` : "they share no exact event of one kind"}.`]);
  const series = new Series(), lining = new Lineup(choice, runs.length);
  const context = { ...contextOf({ pkg, runs, lining, series }), window: request.window, width: size.width, plotHeight: size.plotHeight, theme: THEMES[theme] };
  const specs = [];
  for (const chart of request.charts) {
    specs.push(await specOf(chart, context));
    for (const run of runs) run.store.evict(); // no picture needs the store's chunks here: it keeps to its budget
  }
  const problems = specs.flatMap((spec) => spec.problems);
  if (problems.length) throw new Refusal(2, problems);
  // What the reader refused of a series (a resource that is not its bytes, a category with no name) is refused here.
  const unread = specs.flatMap((spec) => spec.rows.flatMap((row) => row.parts.filter((part) => part.series.note).map((part) => `${row.label}, ${part.run}: ${part.series.note}`)));
  if (unread.length) throw new Refusal(1, unread);
  const sheet = drawSheet(specs, context);
  const refused = sheet.placed.map((item) => item.built.refused).filter(Boolean);
  if (refused.length) throw new Refusal(2, refused);
  // What was drawn otherwise than asked (a kind the viewer has not, drawn as its default) is said on the sheet, and here.
  return { svg: sheetSvg(sheet), csv: () => csvOf(specs, context), specs, charts: formatCharts(request), notes: specs.flatMap((spec) => spec.notes), sheet, context };
}

/** What a package's runs offer to chart, as lines to print: each quantity with what to write for it; and, given the package, the comparisons it states. */
export function listOffered(runs, pkg = null) {
  const lines = [`Runs: ${runs.map((run) => `${run.id} (${run.label})`).join(", ")}`];
  for (const { comparison, arms } of pkg ? comparisonsOf(pkg.manifest, pkg.runs, pkg.refused) : []) lines.push(`--compare ${comparison.comparison_id}  ${comparison.label} (${comparison.kind}): ${arms.map((arm) => (arm.run_id ? `${arm.case_id} (run ${arm.run_id})` : `${arm.case_id} (a refused pick: no run)`)).join(" and ")}`);
  for (const item of offered(runs)) {
    const series = item.parts > 1 ? `${item.track_id}@${item.entity_id}` : item.track_id;
    lines.push(`${item.category ? "strip" : "line"}(${series})  ${item.label}${item.unit && item.unit !== "1" ? ` (${item.unit})` : ""}${item.category ? ", a category" : item.held ? ", held" : ""}${item.worked.length ? `; worked out by the viewer: ${item.worked.map((worked) => `line(${series}~${worked})`).join(", ")}` : ""}`);
  }
  // A quantity that lists members is charted one member at a time: once for each part, with its first member to
  // write, and the members named (the first six, and how many more).
  for (const item of offeredMembers(runs)) {
    const series = item.parts > 1 ? `${item.track_id}@${item.entity_id}` : item.track_id, named = item.members.slice(0, 6).map((member) => `${member.member_id} (${member.label})`).join(", ");
    lines.push(`line(${series}/${item.members[0].member_id})  ${item.label}${item.unit && item.unit !== "1" ? ` (${item.unit})` : ""}${item.held ? ", held" : ""}; one member at a time, of ${item.members.length}: ${named}${item.members.length > 6 ? `, and ${item.members.length - 6} more` : ""}`);
  }
  // A quantity of a population (populations@1) is charted one member at a time, named by its id: once, with the way its
  // members' ids are written, never every member.
  const crowds = new Set();
  for (const run of runs) {
    for (const track of run.tracks.values()) {
      if (!track.population || crowds.has(track.id) || track.kind !== "quantity" || track.members || !(track.layout?.value === 1 && Object.keys(track.layout).length === 1)) continue;
      crowds.add(track.id);
      lines.push(`line(${track.id}@${track.population.id}:<number>)  ${track.label}${track.unit && track.unit !== "1" ? ` (${track.unit})` : ""}; one ${track.population.of.label.toLowerCase()} of the population ${track.population.id} at a time, by its id, never every one`);
    }
  }
  for (const choice of lineupsOf(runs)) lines.push(`--lineup ${choice.id}  at ${choice.events.map((event) => `${event.time} s`).join(" and ")}`);
  return lines;
}

// Run as a command (by its own path, or through a link to it), and not read by another module.
const asCommand = (() => {
  try {
    return Boolean(process.argv[1]) && realpathSync(process.argv[1]) === fileURLToPath(import.meta.url);
  } catch {
    return false;
  }
})();
if (asCommand) {
  const args = process.argv.slice(2);
  const FLAGS = ["--charts", "--out", "--runs", "--compare", "--lineup", "--size", "--theme", "--csv"];
  const value = (name) => (args.includes(name) ? args[args.indexOf(name) + 1] : null);
  const folder = args.find((arg, k) => !arg.startsWith("--") && !FLAGS.includes(args[k - 1]));
  const usage = "node tools/chart_replay.mjs PACKAGE --charts CHARTS --out FILE.svg [--runs RUN[,RUN] | --compare ID] [--lineup ID] [--size WIDTHxHEIGHT] [--theme light|dark] [--csv FILE.csv] [--list]";
  try {
    if (!folder || (!args.includes("--list") && (!value("--charts") || !value("--out")))) throw new Refusal(2, [usage]);
    const { pkg, runs, notes } = await openRuns(path.resolve(folder), value("--runs")?.split(",").filter(Boolean) ?? null, value("--compare"));
    for (const note of notes) console.error(`note: ${note}`);
    if (args.includes("--list")) {
      for (const line of listOffered(runs, pkg)) console.log(line);
      process.exit(0);
    }
    const size = /^(\d+)x(\d+)$/.exec(value("--size") ?? `${DEFAULT_SIZE.width}x${DEFAULT_SIZE.plotHeight}`);
    if (!size || Number(size[1]) < 200 || Number(size[1]) > 8000 || Number(size[2]) < 40 || Number(size[2]) > 2000) throw new Refusal(2, ["--size is the sheet's width and one plot's height in pixels, as in 960x120: a width from 200 to 8000, a height from 40 to 2000."]);
    const made = await chartSheet({ pkg, runs, charts: value("--charts"), size: { width: Number(size[1]), plotHeight: Number(size[2]) }, theme: value("--theme") ?? "light", lineup: value("--lineup") });
    const out = path.resolve(value("--out"));
    await mkdir(path.dirname(out), { recursive: true });
    await writeFile(out, made.svg);
    for (const note of made.notes) console.error(`note: ${note}`);
    console.log(`wrote ${value("--out")}: ${made.sheet.placed.length} ${made.sheet.placed.length === 1 ? "chart" : "charts"} of ${runs.map((run) => run.id).join(" and ")}, ${made.sheet.scene.width} by ${Math.round(made.sheet.scene.height)} pixels`);
    if (value("--csv")) {
      const file = path.resolve(value("--csv"));
      await mkdir(path.dirname(file), { recursive: true });
      const stream = createWriteStream(file);
      let lines = 0;
      for (const piece of made.csv()) {
        lines += piece.split("\n").length - 1;
        if (!stream.write(piece)) await new Promise((resolve) => stream.once("drain", resolve));
      }
      await new Promise((resolve, reject) => stream.end((error) => (error ? reject(error) : resolve())));
      console.log(`wrote ${value("--csv")}: ${lines.toLocaleString("en-US")} lines`);
    }
  } catch (error) {
    if (!(error instanceof Refusal)) throw error;
    for (const line of error.lines) console.error(line);
    process.exit(error.code);
  }
}
