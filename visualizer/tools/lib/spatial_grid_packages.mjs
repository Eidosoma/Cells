// Play packages a field given on a grid is checked on (tools/check_spatial.mjs, tests/spatial_view.test.mjs), each made
// here from the packed fixture `field-grid` (tools/make_replay_fixtures.py, packed with bricks of 4 cells) by rewriting
// the run `solved`'s view and giving the manifest's entry its new length and digest, as spatial_field_packages.mjs makes
// a rule's. No array is touched, so every resource stays the packager's bytes. Their numbers are invented, as the
// fixture's are, and they say so: each keeps the fixture's `example`.
//
//   sampled   the level that is solved is kept at its saved samples only (`sample_only`): between two saved times the
//             picture keeps the earlier one, said with its saved time, and nothing is blended
//   gapped    its saved times are 0.25 s apart and its largest gap is said to be 0.2 s: between two of them it has no value
//   apart     the two levels at the nodes are known at their nodes only (`between: sample_only`): nothing is blended
//             between nodes
//
// Written for the checks only, and never committed: each is made in a scratch folder.

import { createHash } from "node:crypto";
import { cpSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";

export const GRID_PACKAGE = "field-grid";
export const GRID_VARIANTS = Object.freeze(["sampled", "gapped", "apart"]);
export const gridPackage = (variant) => `${GRID_PACKAGE}-${variant}`;
const MANIFEST = "experiment_package.json";

const readJson = (file) => JSON.parse(readFileSync(file, "utf8"));
/** Write a JSON document of the package and give the manifest's entry its new length and digest. */
function writeDocument(folder, entry, relative, data) {
  const bytes = Buffer.from(`${JSON.stringify(data, null, 1)}\n`);
  writeFileSync(path.join(folder, relative), bytes);
  entry.documents[relative] = { byte_length: bytes.length, sha256: createHash("sha256").update(bytes).digest("hex") };
}

/** A run's view rewritten by `edit` (it changes the view in place), its length and digest given anew. */
function editView(folder, manifest, runId, edit) {
  const entry = manifest.runs.find((run) => run.run_id === runId), view = readJson(path.join(folder, entry.view));
  edit(view);
  writeDocument(folder, entry, entry.view, view);
}

const trackOf = (view, fieldId) => view.tracks.find((track) => track.kind === "field" && track.field_id === fieldId);
const fieldOf = (view, fieldId) => view.fields.find((field) => field.field_id === fieldId);

/** Write the variants `names` of the packed fixture `packed` (field-grid) under `out`/<name>. */
export function writeGridPackages(packed, out, names = GRID_VARIANTS) {
  for (const name of names) {
    if (!GRID_VARIANTS.includes(name)) throw new Error(`no grid package ${JSON.stringify(name)}: ${GRID_VARIANTS.join(", ")}`);
    const folder = path.join(out, name);
    rmSync(folder, { recursive: true, force: true });
    mkdirSync(out, { recursive: true });
    cpSync(packed, folder, { recursive: true });
    const manifest = readJson(path.join(folder, MANIFEST));
    if (name === "sampled") editView(folder, manifest, "solved", (view) => trackOf(view, "solved-level").segments.forEach((segment) => (segment.interpolation = { value: "sample_only" })));
    if (name === "gapped") editView(folder, manifest, "solved", (view) => trackOf(view, "solved-level").segments.forEach((segment) => (segment.interpolation.max_gap_s = 0.2)));
    if (name === "apart")
      editView(folder, manifest, "solved", (view) => {
        const grid = fieldOf(view, "node-level").epochs[0].grid;
        grid.between = "sample_only";
        delete grid.basis;
      });
    writeFileSync(path.join(folder, MANIFEST), `${JSON.stringify(manifest, null, 1)}\n`);
  }
}
