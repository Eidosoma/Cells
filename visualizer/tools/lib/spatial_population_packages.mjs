// Play packages a population's view is checked on (tests/spatial_view.test.mjs, tools/check_spatial.mjs), each made here
// from the packed fixture `populations` (tools/make_replay_fixtures.py) by rewriting its run's view and giving the
// manifest's entry its new length and digest, as tools/lib/spatial_field_packages.mjs makes a field's. No array is
// touched, so every resource stays the packager's bytes. Their numbers are invented, as the fixture's are, and they say
// so: each keeps the fixture's `example`.
//
//   every-form  beside the heading glyph, a shape of the population of every other kind a population's shape may be
//               (the contract's table: a marker, a sphere, a capsule, an ellipsoid, a cylinder, a ring, a cone, a box and
//               a helix), each placed by the population's places, and those with an axis turned to its headings
//   gap         the places allow a value between two saved samples only where they are under 1/16 s apart (their
//               max_gap_s), and they are 1/8 s apart: between two saved samples no body has a place
//   samples     the places are kept at their saved samples only (sample_only): no body has a place between two
//   thinned     the run says, of the bodies as a whole, that it saved only some of them (a recording reduction): the
//               viewer's count is of those it saved
//   glass       the population's shape is a sphere the package says is see-through, which this viewer does not draw yet
//
// Written for the checks only, and never committed: each is made in a scratch folder.

import { createHash } from "node:crypto";
import { cpSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";

export const POPULATION_PACKAGE = "populations";
export const POPULATION_VARIANTS = Object.freeze(["every-form", "gap", "samples", "thinned", "glass"]);
export const populationPackage = (variant) => `${POPULATION_PACKAGE}-${variant}`;
const MANIFEST = "experiment_package.json";
const DRAWN = Object.freeze({ kind: "illustrative", says: "Drawn for the picture: each body's place and heading are recorded, and the shape's size is the picture's." });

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

/** The shapes of the variant `every-form`: one of each kind a population's shape may be, but the heading the fixture has. */
export const EVERY_FORM = Object.freeze([
  { representation_id: "body-marks", kind: "marker" },
  { representation_id: "body-balls", kind: "sphere", radius: 0.4 },
  { representation_id: "body-capsules", kind: "capsule", axis: [1, 0, 0], length: 1.2, radius: 0.3, direction_track_id: "headings" },
  { representation_id: "body-ellipsoids", kind: "ellipsoid", radii: [0.6, 0.3, 0.3] },
  { representation_id: "body-cylinders", kind: "cylinder", axis: [1, 0, 0], length: 1.0, radius: 0.25, direction_track_id: "headings" },
  { representation_id: "body-rings", kind: "ring", axis: [1, 0, 0], radius: 0.5, tube_radius: 0.1, direction_track_id: "headings" },
  { representation_id: "body-cones", kind: "cone", axis: [1, 0, 0], length: 1.0, radius: 0.3, direction_track_id: "headings" },
  { representation_id: "body-boxes", kind: "box", size: [0.8, 0.4, 0.4] },
  { representation_id: "body-helices", kind: "helix", axis: [1, 0, 0], start: [0, 1, 0], radius: 0.3, pitch: 0.3, length: 1.2, tube_radius: 0.06, hand: "right", direction_track_id: "headings" },
]);

/** Write the variants `names` of the packed fixture `packed` (populations) under `out`/<name>. */
export function writePopulationPackages(packed, out, names = POPULATION_VARIANTS) {
  for (const name of names) {
    if (!POPULATION_VARIANTS.includes(name)) throw new Error(`no population package ${JSON.stringify(name)}: ${POPULATION_VARIANTS.join(", ")}`);
    const folder = path.join(out, name);
    rmSync(folder, { recursive: true, force: true });
    mkdirSync(out, { recursive: true });
    cpSync(packed, folder, { recursive: true });
    const manifest = readJson(path.join(folder, MANIFEST));
    const places = (view) => view.tracks.find((track) => track.track_id === "places");
    // A sphere, an ellipsoid, a cylinder, a ring, a cone, a box and a helix are drawn with shape_forms@1, which the run then requires.
    const forms = (view) => {
      for (const list of [view.required_capabilities, manifest.required_capabilities]) if (!list.includes("shape_forms@1")) list.push("shape_forms@1");
    };
    if (name === "every-form")
      editView(folder, manifest, "bodies-a", (view) => {
        view.representations.push(...EVERY_FORM.map((shape) => ({ ...shape, population_id: "bodies", frame_id: "world", position_track_id: "places", origin: DRAWN })));
        forms(view);
      });
    if (name === "gap") editView(folder, manifest, "bodies-a", (view) => places(view).segments.forEach((segment) => (segment.interpolation.max_gap_s = 0.0625)));
    if (name === "samples") editView(folder, manifest, "bodies-a", (view) => places(view).segments.forEach((segment) => (segment.interpolation = { value: "sample_only" })));
    if (name === "thinned")
      editView(folder, manifest, "bodies-a", (view) => {
        const detail = (view.detail ??= {});
        (detail.recording_reduction ??= []).push({ id: "every-other-body", applies_to: { entities: ["all-bodies"] }, says: "Only every other body of the run is saved", selection: "Every other body, by its number" });
      });
    if (name === "glass")
      editView(folder, manifest, "bodies-a", (view) => {
        const shape = view.representations.find((item) => item.population_id === "bodies");
        for (const key of ["length", "direction_track_id"]) delete shape[key];
        Object.assign(shape, { kind: "sphere", radius: 0.5, see_through: true });
        forms(view);
      });
    writeFileSync(path.join(folder, MANIFEST), `${JSON.stringify(manifest, null, 1)}\n`);
  }
}
