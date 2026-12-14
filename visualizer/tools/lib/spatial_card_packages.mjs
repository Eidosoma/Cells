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
const FIRST = "swimming", SECOND = "swimming-again";

const readJson = (file) => JSON.parse(readFileSync(file, "utf8"));
const writeJson = (file, value) => writeFileSync(file, `${JSON.stringify(value, null, 1)}\n`);

/**
 * Write the package from the fixture's source folder (`source`, its bodies-in-medium) into `work`, and pack it into
 * `packages`. `root` is the visualizer's folder. Returns the packed folder.
 */
export function writeComparedMedium(root, source, work, packages) {
  const folder = path.join(work, COMPARED_MEDIUM), packed = path.join(packages, COMPARED_MEDIUM);
  rmSync(folder, { recursive: true, force: true });
  cpSync(source, folder, { recursive: true });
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
  manifest.experiment = { ...manifest.experiment, id: `${manifest.experiment.id}-compared`, title: `${manifest.experiment.title}: in two runs compared (a check's own package)` };
  writeJson(path.join(folder, "experiment_package.json"), manifest);
  // It opens on the comparison, with the rest of the fixture's hint as it is.
  const file = path.join(folder, manifest.presentation?.file ?? "presentation.json"), presentation = readJson(file), { run_ids: _runs, ...opening } = presentation.opening ?? {};
  presentation.opening = { ...opening, comparison_id: "twice" };
  writeJson(file, presentation);
  rmSync(packed, { recursive: true, force: true });
  const made = spawnSync("python3", ["-I", path.join(root, "tools", "pack_replay.py"), folder, packed], { encoding: "utf8" });
  if (made.status !== 0) throw new Error(`the package ${COMPARED_MEDIUM} could not be packed: ${(made.stderr || made.stdout).slice(0, 400)}`);
  return packed;
}
