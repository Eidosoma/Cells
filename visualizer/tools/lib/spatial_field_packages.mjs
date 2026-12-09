// Play packages a field's view is checked on (tests/spatial_view.test.mjs, tools/check_spatial.mjs), each made here
// from the packed fixture `field-rule` (tools/make_replay_fixtures.py) by rewriting a run's view and giving the manifest's
// entry its new length and digest, as tools/lib/spatial_compare_packages.mjs makes the comparison's. No array is
// touched, so every resource stays the packager's bytes; the level each body met stays as the fixture recorded it. Their
// numbers are invented, as the fixture's are, and they say so: each keeps the fixture's `example`.
//
//   late         the rising run's gradient begins at 0.25 s and its step ends at 0.875 s: no epoch holds the run's
//                first quarter second or its last eighth, where the field has no value anywhere (epochs have no gap
//                between them, but need not reach the run's ends)
//   everywhere   the rising run's gradient holds everywhere, not in its box: a gradient with no edge
//   flat         the rising run's gradient is zero: a field the same all through its epoch, with no level surface
//   framed       the rising run's field is given in a frame of its own, 10 nm along x and turned a quarter turn about z
//                from the world's: a place of the field's frame is not the same place of the world
//   unsampled    neither run says that the level its bodies met is sampled from the field
//
// Written for the checks only, and never committed: each is made in a scratch folder.

import { createHash } from "node:crypto";
import { cpSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";

export const FIELD_VARIANTS = Object.freeze(["late", "everywhere", "flat", "framed", "unsampled"]);
const MANIFEST = "experiment_package.json";
const S = Math.SQRT1_2;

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

const fieldOf = (view) => view.fields.find((field) => field.field_id === "level");

/** Write the variants `names` of the packed fixture `packed` (field-rule) under `out`/<name>. */
export function writeFieldPackages(packed, out, names = FIELD_VARIANTS) {
  for (const name of names) {
    if (!FIELD_VARIANTS.includes(name)) throw new Error(`no field package ${JSON.stringify(name)}: ${FIELD_VARIANTS.join(", ")}`);
    const folder = path.join(out, name);
    rmSync(folder, { recursive: true, force: true });
    mkdirSync(out, { recursive: true });
    cpSync(packed, folder, { recursive: true });
    const manifest = readJson(path.join(folder, MANIFEST));
    if (name === "late")
      editView(folder, manifest, "rising", (view) => {
        const [gradient, step] = fieldOf(view).epochs;
        gradient.start_s = 0.25;
        step.end_s = 0.875;
      });
    if (name === "everywhere") editView(folder, manifest, "rising", (view) => (fieldOf(view).epochs[0].rule.region = { kind: "everywhere" }));
    if (name === "flat") editView(folder, manifest, "rising", (view) => (fieldOf(view).epochs[0].rule.gradient = [0, 0, 0]));
    if (name === "framed")
      editView(folder, manifest, "rising", (view) => {
        view.frames.push({ frame_id: "medium-frame", parent_frame_id: "world", static: { position: [10, 0, 0], orientation: [0, 0, S, S] }, origin: view.tracks[0].origin });
        fieldOf(view).frame_id = "medium-frame";
      });
    if (name === "unsampled")
      for (const runId of ["rising", "level"])
        editView(folder, manifest, runId, (view) => {
          delete view.tracks.find((track) => track.track_id === "level-met").quantity.sampled_from;
        });
    writeFileSync(path.join(folder, MANIFEST), `${JSON.stringify(manifest, null, 1)}\n`);
  }
}
