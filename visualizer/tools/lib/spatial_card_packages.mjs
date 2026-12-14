// The experiments card's own package (tools/lib/spatial_card_rows.mjs; VIEWER_AND_PACKAGER.md, section 20.13): the whole
// picture's medium (the fixture bodies-in-medium of tools/make_replay_fixtures.py, a source package: one field drawn as
// a volume, 32 whole cells by their model, every body's trail, what moved, a part's card, its camera's presets) in two
// runs under a comparison, which the package opens on, so that the card offers every choice at once: the comparison, its
// two runs, where the camera looks from, the field and its ways, the colour, the bodies, the trails, what moved and its
// stretch and whose, the path and what is kept in the middle. The second run is the first's run copied under its own id;
// the comparison says so. Invented numbers, as the fixture's; packed by tools/pack_replay.py.

import { spawnSync } from "node:child_process";
import { cpSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";

/** The package's name, as the check serves it. */
export const COMPARED_MEDIUM = "medium-compared";
/**
 * The same with each body drawn by the viewer's model with its turning threads (each entry naming the organism of the
 * viewer's own file, taxon 83333, as tools/lib/spatial_body_packages.mjs's medium-taxon) and the medium's walls drawn for
 * context (a see-through box about its whole field, an illustration), so that the legend has the model's key and the key
 * of a shape drawn for context to hold at a wide column's foot, and the card the Threads choice (section 20.14).
 */
export const COMPARED_MODELS = "medium-compared-models";
const FIRST = "swimming", SECOND = "swimming-again";

const readJson = (file) => JSON.parse(readFileSync(file, "utf8"));
const writeJson = (file, value) => writeFileSync(file, `${JSON.stringify(value, null, 1)}\n`);

/**
 * Write the package from the fixture's source folder (`source`, its bodies-in-medium) into `work`, and pack it into
 * `packages`. `root` is the visualizer's folder. Returns the packed folder.
 */
export function writeComparedMedium(root, source, work, packages, { models = false } = {}) {
  const name = models ? COMPARED_MODELS : COMPARED_MEDIUM, folder = path.join(work, name), packed = path.join(packages, name);
  rmSync(folder, { recursive: true, force: true });
  cpSync(source, folder, { recursive: true });
  if (models) {
    const file = path.join(folder, "runs", FIRST, "view.json"), view = readJson(file);
    // Each body's level met drawn as a level of its cytoplasm (a display, as medium-displays draws it): the legend's note
    // then says a mark that stands nowhere else in view, and is held, or let go where it would cover a choice.
    for (const model of view.body_models) {
      model.taxon = 83333;
      model.ports.places = model.ports.places.map((item) => (item.track_id === "level-met" ? { ...item, place: "cytoplasm", display: "level" } : item));
    }
    // The medium's walls, drawn for context: an illustration, not recorded by the run.
    const grid = view.fields.find((field) => field.entity_id === "medium").epochs[0].grid, high = grid.low.map((low, k) => low + grid.shape[k] * grid.spacing[k]);
    view.representations.push({ representation_id: "medium-walls", entity_id: "medium", frame_id: "world", kind: "box", size: high.map((h, k) => h - grid.low[k]), position: high.map((h, k) => (h + grid.low[k]) / 2), see_through: true, origin: { kind: "illustrative", provider_ref: "fixture", says: "Invented: the walls of a chamber, drawn for context." } });
    if (!view.required_capabilities.includes("shape_forms@1")) view.required_capabilities.push("shape_forms@1");
    writeJson(file, view);
  }
  // The second run: the first's files under its own id.
  cpSync(path.join(folder, "runs", FIRST), path.join(folder, "runs", SECOND), { recursive: true });
  for (const name of ["view.json", "events.json", "evidence.json", "source_arrays.json"]) {
    const file = path.join(folder, "runs", SECOND, name), text = readFileSync(file, "utf8"), said = `"run_id": "${FIRST}"`;
    if (!text.includes(said)) throw new Error(`the fixture's ${name} names its run otherwise than ${said}`);
    writeFileSync(file, text.replace(said, `"run_id": "${SECOND}"`));
  }
  const manifest = readJson(path.join(folder, "experiment_package.json")), first = manifest.runs.find((run) => run.run_id === FIRST);
  if (!first) throw new Error(`the fixture has no run ${FIRST}`);
  const second = JSON.parse(JSON.stringify(first).replaceAll(`runs/${FIRST}/`, `runs/${SECOND}/`));
  Object.assign(second, { run_id: SECOND, case_id: SECOND, label: `${first.label}, its copy` });
  manifest.runs = [first, second];
  manifest.comparisons = [
    {
      comparison_id: "twice",
      kind: "control",
      label: "The same bodies twice",
      says: "The same invented bodies in the same medium, in two runs: the second is the first copied, a check's own comparison for the card.",
      cases: [FIRST, SECOND],
      control: FIRST,
      same_world: true,
      changes: [{ case_id: SECOND, says: "Nothing: this case's run is the control's run copied under its own id." }],
    },
  ];
  if (models && !manifest.required_capabilities.includes("shape_forms@1")) manifest.required_capabilities.push("shape_forms@1");
  manifest.experiment = { ...manifest.experiment, id: `${manifest.experiment.id}-compared${models ? "-models" : ""}`, title: `${manifest.experiment.title}: in two runs compared${models ? ", drawn by the viewer's model" : ""} (a check's own package)` };
  writeJson(path.join(folder, "experiment_package.json"), manifest);
  // It opens on the comparison, with the rest of the fixture's hint as it is.
  const file = path.join(folder, manifest.presentation?.file ?? "presentation.json"), presentation = readJson(file), { run_ids: _runs, ...opening } = presentation.opening ?? {};
  presentation.opening = { ...opening, comparison_id: "twice" };
  writeJson(file, presentation);
  rmSync(packed, { recursive: true, force: true });
  const made = spawnSync("python3", ["-I", path.join(root, "tools", "pack_replay.py"), folder, packed], { encoding: "utf8" });
  if (made.status !== 0) throw new Error(`the package ${name} could not be packed: ${(made.stderr || made.stdout).slice(0, 400)}`);
  return packed;
}
