// A check's own package, never committed: the demonstration full tank (tools/make_demo_full_tank.py, packed by
// tools/pack_replay.py) opened on a camera preset that frames the whole tank from the front across the window, with two
// charts on the workbench, so that the page's cards (the card and the legend at the left, the charts' bench at the right)
// stand beside what the preset frames: the rows of a preset's picture drawn into the room the cards leave
// (tools/lib/spatial_drawn_rows.mjs; VIEWER_AND_PACKAGER.md, section 18.28). Made from the packed demonstration by writing
// its document of hints anew (docs/spatial_replay_v2/PRESENTATION.md) and giving the manifest's `presentation` the new
// document's length and digest, as the packager does (tools/lib/spatial_hints_packages.mjs does the same for the checks'
// own). No array and no run's view is touched; its numbers are the demonstration's, invented, and it keeps the
// demonstration's `example`.
//
//   node tools/lib/spatial_tank_front.mjs PACKED_FOLDER OUT_FOLDER
//
// writes OUT_FOLDER/demo-full-tank-front from PACKED_FOLDER/demo-full-tank.

import { createHash } from "node:crypto";
import { cpSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const TANK_FRONT = "demo-full-tank-front";
const MANIFEST = "experiment_package.json";
const readJson = (file) => JSON.parse(readFileSync(file, "utf8"));

/**
 * The preset: from the front (the -y side), a little above, looking at a point 2.5 µm under the tank's middle so that the
 * tank stands clear of the timeline; at the page's field of view (34° high) on a window of 16 by 9 the tank's corners reach
 * about 94% of the way to the window's left and right edges.
 */
export const FRONT = Object.freeze({ preset_id: "front", label: "The whole tank, from the front", frame_id: "world", position: [0.0, -64200.0, 7700.0], target: [0.0, 0.0, -2500.0], up: [0.0, 0.0, 1.0] });
export const OPENED_AT = 20.0; // seconds into the run: the swimmers' tracks are eaten into the glucose by then

/** The document of hints: the demonstration's own, opened on FRONT at OPENED_AT with two charts of the medium. */
export function frontHints(before) {
  return {
    format: before.format,
    schema_version: before.schema_version,
    says: "Opens 20 s into the run on the whole tank from the front, its glucose seen through as a volume, with the glucose left in the medium and the swimmers tumbling charted on the workbench. Invented numbers: an illustration, not a result.",
    opening: { ...before.opening, time_s: OPENED_AT, camera_preset_id: FRONT.preset_id },
    charts: [
      { chart_id: "glucose-left", label: "Glucose left in the medium", series: [{ track_id: "glucose-left", entity_id: "medium" }] },
      { chart_id: "tumbling", label: "Swimmers tumbling", series: [{ track_id: "tumbling", entity_id: "medium" }] },
    ],
    camera_presets: [FRONT, ...(before.camera_presets ?? []).filter((preset) => preset.preset_id !== FRONT.preset_id)],
  };
}

/** Write OUT/demo-full-tank-front from PACKED/demo-full-tank (left as it is where it is there already); returns its folder. */
export function writeTankFront(packed, out) {
  const folder = path.join(out, TANK_FRONT);
  if (existsSync(folder)) return folder;
  mkdirSync(out, { recursive: true });
  cpSync(path.join(packed, "demo-full-tank"), folder, { recursive: true });
  const manifest = readJson(path.join(folder, MANIFEST)), file = manifest.presentation?.file ?? "presentation.json";
  const bytes = Buffer.from(`${JSON.stringify(frontHints(readJson(path.join(folder, file))), null, 1)}\n`);
  writeFileSync(path.join(folder, file), bytes);
  manifest.presentation = { file, documents: { [file]: { byte_length: bytes.length, sha256: createHash("sha256").update(bytes).digest("hex") } } };
  manifest.experiment = { ...manifest.experiment, id: `${manifest.experiment.id}-front`, title: `${manifest.experiment.title}, opened from the front with two charts (a check's own package)` };
  writeFileSync(path.join(folder, MANIFEST), `${JSON.stringify(manifest, null, 1)}\n`);
  return folder;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [packed, out] = process.argv.slice(2);
  if (!packed || !out) {
    console.error("usage: node tools/lib/spatial_tank_front.mjs PACKED_FOLDER OUT_FOLDER");
    process.exit(2);
  }
  console.log(writeTankFront(path.resolve(packed), path.resolve(out)));
}
