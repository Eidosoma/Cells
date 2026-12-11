// Play packages the view's fetch is checked on (tools/lib/spatial_fetch_rows.mjs; src/lenses/spatial_fetch.js), each made
// here from the packed fixture `field-grid` (tools/make_replay_fixtures.py, packed with bricks of 4 cells, as
// tools/check_spatial.mjs packs it). The file each touches is ROW_FILE's: the data file of the first brick of the run
// `solved`'s level that is solved at its saved row 1 (0.25 s), a file of a field's rows, which the run's whole check reads
// (and reads again row by row) and the opening does not need. Their numbers are invented, as the fixture's are.
//
//   file-gone    that data file taken away (the copy made without it): the server answers 404, and the reader refuses
//                the run at once, `path.missing`
//   bytes-wrong  that data file's first byte changed, the index's digest left as it was: the reader refuses the run,
//                `resource.digest`
//
// Each is made in a folder of its own that is not there yet (nothing is written over and nothing is taken away: the file
// gone is left out of the copy). Written for the checks only, and never committed.

import { cpSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";

export const FETCH_SOURCE = "field-grid";
export const FETCH_VARIANTS = Object.freeze(["file-gone", "bytes-wrong"]);
export const fetchPackage = (variant) => `${FETCH_SOURCE}-${variant}`;
/** Whose row's file the variants touch, and the rows drop: the run, its field, the saved row. */
export const ROW_FILE = Object.freeze({ run: "solved", field: "solved-level", row: 1 });
const MANIFEST = "experiment_package.json";

/**
 * The path in the package of ROW_FILE's data file, from the package's own documents (its manifest, the run's view and
 * its index), read from a folder or over the page's server alike: the resource of the first chunk of the field's value
 * array that holds the row, in the run's folder.
 */
export function rowFileOf(manifest, view, index, { run = ROW_FILE.run, field = ROW_FILE.field, row = ROW_FILE.row } = {}) {
  const entry = manifest.runs.find((item) => item.run_id === run);
  const track = view.tracks.find((item) => item.kind === "field" && item.field_id === field);
  const id = track?.segments?.[0]?.arrays?.value;
  const chunk = index.arrays[id]?.chunks.find((item) => item.row_start <= row && row < item.row_start + item.row_count);
  if (!entry || !chunk) throw new Error(`no data file holds row ${row} of the field ${field} of the run ${run}`);
  const folder = entry.replay.includes("/") ? entry.replay.slice(0, entry.replay.lastIndexOf("/")) : "";
  return folder ? `${folder}/${chunk.resource}` : chunk.resource;
}

/** The same, read from a package's folder. */
export function rowFileIn(folder) {
  const read = (file) => JSON.parse(readFileSync(path.join(folder, file), "utf8"));
  const manifest = read(MANIFEST), entry = manifest.runs.find((item) => item.run_id === ROW_FILE.run);
  return rowFileOf(manifest, read(entry.view), read(entry.replay));
}

/** Write the variants `names` of the packed fixture `packed` (field-grid) under `out`/<name>. Returns the file they touch. */
export function writeFetchPackages(packed, out, names = FETCH_VARIANTS) {
  const file = rowFileIn(packed), source = path.resolve(packed, file);
  for (const name of names) {
    if (!FETCH_VARIANTS.includes(name)) throw new Error(`no fetch package ${JSON.stringify(name)}: ${FETCH_VARIANTS.join(", ")}`);
    const folder = path.join(out, name);
    if (existsSync(folder)) throw new Error(`${folder} is there already: each variant is made in a folder of its own`);
    mkdirSync(out, { recursive: true });
    cpSync(packed, folder, { recursive: true, filter: (from) => !(name === "file-gone" && path.resolve(from) === source) });
    if (name === "bytes-wrong") {
      const target = path.join(folder, file), bytes = readFileSync(target);
      bytes[0] ^= 0xff;
      writeFileSync(target, bytes);
    }
  }
  return { file };
}
