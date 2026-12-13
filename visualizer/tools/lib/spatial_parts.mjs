// The browser check of the spatial replay's view (tools/check_spatial.mjs) in parts that the whole browser check
// (tools/check_all.mjs) runs side by side, each its own scenario `spatial-<part>` with its own browser, on packages made
// once before them all (tools/check_spatial.mjs --packages; SPATIAL_PACKAGES). Alone, the check had reached its scenario's
// limit of 40 minutes (the view's third speed round, 12 December 2026).
//
// A part is a list of the check's sections, each a group its rows already fall into: `section(name)` in
// tools/check_spatial.mjs, in the order the whole runs them. The rows that need the package of 256 bodies (CELLS_MEDIUM_256)
// are in a part of their own (`many`): the modules' rows run at the sizes their part asks (`sizes`).
//
// The rows the whole had at a known head are tools/references/spatial_rows.json, each with its part, and each change made
// to the rows since, said row by row with why (`since`: a row renamed, added or taken away): when the parts have run,
// tools/check_all.mjs holds their rows against those (rowsAccount): every row in exactly one part, none twice and none
// lost. A row the reference does not hold is said as new, never as a fault; a row taken away without its word in
// `since` is lost. The reference is written again whole from a run of every part with node tools/check_all.mjs
// --spatial-rows LOG_FOLDER.

/** The check's sections, in the order the whole runs them. */
export const SECTIONS = Object.freeze([
  "pages", // the landing, the values at a time and at an event, playing, the look, a press, many seeks, the middle, the way back, the address, poses and lives, colour by value, measuring, two runs lined up, the engine's run
  "models", // a body drawn by the viewer's model, a slow speed, following and the chart with the model, schematic mounts, a part's path, marks and the trace view on a phone
  "charts", // the charts' workbench
  "shapes", // surfaces, the forms, a slab, junctions and members, a member's chart, a model among every kind of shape, comparisons
  "fields", // a field given by a rule (tools/lib/spatial_field_rows.mjs)
  "populations", // a population (tools/lib/spatial_population_rows.mjs)
  "sheets", // a large sheet and a recorded summary (tools/lib/spatial_sheet_rows.mjs)
  "grids", // a field given on a grid (tools/lib/spatial_grid_rows.mjs)
  "modelled", // how a part is modelled (tools/lib/spatial_modelled_rows.mjs)
  "bodies", // each body drawn by its model at 32 bodies, and the machines (tools/lib/spatial_bodies_rows.mjs)
  "bodies-256", // the same rows' frames read at once at 256 bodies, and the bodies a few pixels on the screen
  "reads", // reads that never hold the bodies, at 32 bodies (tools/lib/spatial_reads_rows.mjs)
  "reads-256", // the same at 256
  "exchanges", // an exchange's marks, every body's trail, a body's card among many (tools/lib/spatial_exchange_rows.mjs)
  "hints", // a package's hints, the whole picture at 32 bodies (tools/lib/spatial_hints_rows.mjs)
  "hints-256", // the whole picture by its hint against its address, at 256
  "fetches", // a fetch that did not arrive (tools/lib/spatial_fetch_rows.mjs)
  "speed", // the whole picture's speed at 32 bodies (tools/lib/spatial_speed_rows.mjs)
  "speed-256", // the same at 256
]);

/** The parts: each a scenario `spatial-<part>`, with the sections it runs; every section in exactly one part. */
export const PARTS = Object.freeze({
  pages: ["pages"],
  models: ["models"],
  charts: ["charts"],
  shapes: ["shapes"],
  fields: ["fields", "populations", "sheets"],
  grids: ["grids", "fetches"],
  modelled: ["modelled", "exchanges"],
  bodies: ["bodies", "reads"],
  hints: ["hints", "speed"],
  many: ["bodies-256", "reads-256", "hints-256", "speed-256"],
});

/**
 * A rough length of each part, in minutes, used only to start the longest first (tools/check_all.mjs): each part's time
 * in the round's first run of them, four at a time at a load of about 35 (12 December 2026: modelled 577 s, grids 333,
 * fields 310, hints 277, many 257, bodies 186, models 156, pages 120, shapes 118, charts 44), rounded up.
 */
export const PART_MINUTES = Object.freeze({ modelled: 10, grids: 6, fields: 6, hints: 5, many: 5, bodies: 4, models: 3, pages: 2, shapes: 2, charts: 1 });

/** The rows every part says of its own page at its end (or where it stops): one in the whole, one in each part. */
export const CLOSING = Object.freeze(["no script error and nothing blocked", "nothing was fetched from outside the page's own server", "the check ran to its end"]);

/** The part a section is in, or null. */
export function partOf(section) {
  for (const [part, sections] of Object.entries(PARTS)) if (sections.includes(section)) return part;
  return null;
}

/**
 * Whether the parts are the sections, each once: every section in exactly one part, every part's sections known, and
 * the sections a check names (`named`, in the order it names them) the same as SECTIONS. Returns the faults, or [].
 */
export function partsFaults(parts = PARTS, named = SECTIONS) {
  const faults = [], seen = new Map();
  for (const [part, sections] of Object.entries(parts)) {
    if (!sections.length) faults.push(`the part ${part} runs no section`);
    for (const section of sections) {
      if (!SECTIONS.includes(section)) faults.push(`the part ${part} names a section the check has not: ${section}`);
      if (seen.has(section)) faults.push(`the section ${section} is in two parts: ${seen.get(section)} and ${part}`);
      seen.set(section, part);
    }
  }
  for (const section of SECTIONS) if (!seen.has(section)) faults.push(`the section ${section} is in no part`);
  if (JSON.stringify(named) !== JSON.stringify(SECTIONS)) faults.push(`the check names its sections otherwise: ${named.join(", ")}`);
  return faults;
}

/** The rows a check's log says, in order: each line `pass  <row>` or `FAIL  <row>`, the row's own words without its detail. */
export function rowsOf(text) {
  const rows = [];
  for (const line of String(text).split("\n")) {
    const found = /^(pass|FAIL)  (.*)$/.exec(line);
    if (!found) continue;
    const words = found[2], detail = words.lastIndexOf("  (");
    rows.push(detail > 0 && words.endsWith(")") ? words.slice(0, detail) : words);
  }
  return rows;
}

/** The rows the reference holds now: its rows at its head with each change since applied, in order: [[part, row], ...]. */
export function expectedRows(reference) {
  let rows = reference.rows.map(([part, row]) => [part, row]);
  for (const change of reference.since ?? []) {
    if (change.renamed) {
      const [part, from, to] = change.renamed, k = rows.findIndex(([one, row]) => one === part && row === from);
      if (k < 0) throw new Error(`spatial_rows.json: no row ${JSON.stringify(from).slice(0, 80)} of ${part} to rename`);
      rows[k] = [part, to];
    } else if (change.added) rows.push([...change.added]);
    else if (change.removed) {
      const [part, row] = change.removed, k = rows.findIndex(([one, found]) => one === part && found === row);
      if (k < 0) throw new Error(`spatial_rows.json: no row ${JSON.stringify(row).slice(0, 80)} of ${part} to take away`);
      rows.splice(k, 1);
    }
  }
  return rows;
}

/**
 * The parts' rows held against the whole's: `reference` is { revision, rows: [[part, row], ...], since }; `byPart` maps each
 * part that ran to the rows its log says. Only the parts that ran are held (a part not run is said as such). Returns
 * { lost: [[part, row]], twice: [row], new: [[part, row]], counts: { [part]: [said, expected] }, notRun: [part] }: lost,
 * a row the reference gives the part that its log does not say (or says fewer times); twice, a row said by more parts, or
 * more times, than the reference gives it to the parts that ran; new, a row the reference does not hold at all. The
 * closing rows (CLOSING) are each part's own and are left out.
 */
export function rowsAccount(reference, byPart) {
  const ran = Object.keys(byPart), closing = new Set(CLOSING), rows = expectedRows(reference);
  const count = (list) => list.reduce((map, row) => map.set(row, (map.get(row) ?? 0) + 1), new Map());
  const expected = new Map(ran.map((part) => [part, count(rows.filter(([one, row]) => one === part && !closing.has(row)).map(([, row]) => row))]));
  const said = new Map(ran.map((part) => [part, count(byPart[part].filter((row) => !closing.has(row)))]));
  const everywhere = count(rows.map(([, row]) => row));
  const lost = [], twice = new Set(), found = [], counts = {};
  for (const part of ran) {
    for (const [row, n] of expected.get(part)) for (let k = said.get(part).get(row) ?? 0; k < n; k += 1) lost.push([part, row]);
    for (const [row, n] of said.get(part)) {
      if (!everywhere.has(row)) found.push([part, row]);
      else if (n > (expected.get(part).get(row) ?? 0)) twice.add(row);
    }
    counts[part] = [[...said.get(part).values()].reduce((sum, n) => sum + n, 0), [...expected.get(part).values()].reduce((sum, n) => sum + n, 0)];
  }
  const notRun = [...new Set(rows.map(([part]) => part))].filter((part) => !ran.includes(part));
  return { lost, twice: [...twice], new: found, counts, notRun };
}
