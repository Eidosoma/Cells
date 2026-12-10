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
//   level-wrong  a fault planted in a level, as the reader's own test plants it (tests/spatial_replay.test.mjs, "the whole
//             check, paced"): the first value of the first chunk of the level of factor 4 (`-l2`) of the run `solved`'s
//             level that is solved made 0.5 more, its data file's digest written anew in the index, and the index's in the
//             manifest. The recipe is the reader test's, aimed at the saved row of 0.75 s (row 3) where the test aims at
//             row 0, so that the rows before it are held and drawn first: the reader's whole check refuses the run at
//             that row, `field.level`. This variant alone touches a data file.
//
// And one made from two packed fixtures (writeLevelPair):
//   level-pair  field-rule's two runs, which give the field `level` by a rule, with bodies-in-medium's run `swimming`,
//             which gives a field of the same id on a grid of more than one value along each axis, beside them (its run
//             folder copied whole, its manifest entry, parameters and capabilities added; its document of hints left out):
//             two arms shown with a volume chosen, one can take it and one cannot (VIEWER_AND_PACKAGER.md, section 18.21)
//
// Written for the checks only, and never committed: each is made in a scratch folder.

import { createHash } from "node:crypto";
import { cpSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";

export const GRID_PACKAGE = "field-grid";
export const GRID_VARIANTS = Object.freeze(["sampled", "gapped", "apart", "level-wrong"]);
/** The saved row of the run `solved` the variant `level-wrong` makes wrong: its row 3, saved at 0.75 s. */
export const WRONG_ROW = Object.freeze({ run: "solved", field: "solved-level", row: 3, time: 0.75 });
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
    if (name === "level-wrong") plantLevel(folder, manifest);
    writeFileSync(path.join(folder, MANIFEST), `${JSON.stringify(manifest, null, 1)}\n`);
  }
}

/**
 * The reader test's planted fault in a level (tests/spatial_replay.test.mjs), at WRONG_ROW: in the level of factor 4 of the
 * run's field, the first chunk of that saved row has its first 32-bit value made 0.5 more; its data file's SHA-256 is
 * written anew in the run's index, and the index's length and digest in the manifest (the manifest is written by the caller).
 */
function plantLevel(folder, manifest) {
  const entry = manifest.runs.find((run) => run.run_id === WRONG_ROW.run), indexPath = `runs/${WRONG_ROW.run}/replay.json`;
  const index = readJson(path.join(folder, indexPath));
  const level = Object.entries(index.arrays).find(([id]) => id.startsWith(`${WRONG_ROW.field}-`) && /-l2$/.test(id))[1];
  const chunk = level.chunks.find((one) => one.row_start === WRONG_ROW.row);
  const file = path.join(folder, "runs", WRONG_ROW.run, chunk.resource), bytes = readFileSync(file);
  bytes.writeFloatLE(bytes.readFloatLE(chunk.byte_offset) + 0.5, chunk.byte_offset);
  writeFileSync(file, bytes);
  index.resources[chunk.resource].sha256 = createHash("sha256").update(bytes).digest("hex");
  writeDocument(folder, entry, indexPath, index);
}

/** The package made of two packed fixtures' runs (`level-pair`, above): `rulePacked` field-rule's, `mediumPacked` bodies-in-medium's, written to `out`. */
export function writeLevelPair(rulePacked, mediumPacked, out) {
  rmSync(out, { recursive: true, force: true });
  cpSync(rulePacked, out, { recursive: true });
  const manifest = readJson(path.join(out, MANIFEST)), medium = readJson(path.join(mediumPacked, MANIFEST));
  const entry = medium.runs.find((run) => run.run_id === "swimming");
  cpSync(path.join(mediumPacked, "runs", "swimming"), path.join(out, "runs", "swimming"), { recursive: true });
  manifest.runs.push(entry);
  const known = new Set(manifest.parameters.map((item) => item.parameter_id));
  for (const item of medium.parameters) if (!known.has(item.parameter_id)) manifest.parameters.push(item);
  // A package requires only what every run requires: what both require; what one alone requires, or either offers, optional.
  const required = new Set(manifest.required_capabilities ?? []), both = (medium.required_capabilities ?? []).filter((name) => required.has(name));
  manifest.optional_capabilities = [...new Set([...(manifest.optional_capabilities ?? []), ...(medium.optional_capabilities ?? []), ...(manifest.required_capabilities ?? []), ...(medium.required_capabilities ?? [])])].filter((name) => !both.includes(name));
  manifest.required_capabilities = both;
  manifest.experiment = { ...manifest.experiment, id: `${manifest.experiment.id}-level-pair`, title: `${manifest.experiment.title}: level-pair (a check's own package)` };
  writeFileSync(path.join(out, MANIFEST), `${JSON.stringify(manifest, null, 1)}\n`);
  return out;
}
