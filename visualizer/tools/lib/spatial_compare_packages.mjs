// Play packages the comparison's view is checked on (tests/spatial_view.test.mjs, tools/check_spatial.mjs), each made
// here from the packed fixture `comparisons` (tools/make_replay_fixtures.py) by rewriting its JSON documents and giving
// each document rewritten its new length and digest in the manifest. No array is touched, so every resource stays the
// packager's bytes. Their numbers are invented, as the fixture's are, and they say so: each keeps the fixture's `example`.
//
//   neither   a second refused pick (with-friction) and, first among the comparisons, two models that are both refused
//             picks: neither arm of the opening is a run. Both validators pass it.
//   unread    the first comparison of a kind the table has not ("pairing"): a breach both validators refuse, which the
//             reader still opens (a comparison's problem blocks nothing else)
//   apart     the runs of as-set, the control's second arm, stand 12 nm further along x in the world than the control's:
//             in one space they must be drawn 12 nm apart, never on top of one another
//   in-um     the runs of as-set give their lengths in um, every length a thousandth of the fixture's: the same places
//             of the world, which one space draws at one scale with the control's in nm
//   many      the case as-set in 40 repeats (as-set-0 to as-set-39, the second fixture's run copied under new ids):
//             more runs than one chart holds, on the card's chart and on the sweep's
//
// Written for the checks only, and never committed: each is made in a scratch folder.

import { createHash } from "node:crypto";
import { cpSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";

export const VARIANTS = Object.freeze(["neither", "unread", "apart", "in-um", "many"]);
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

/** Every length of the fixture's view, a thousandth of itself (um for nm): frames' places, shapes' sizes and places. */
function inMicrometres(view) {
  const scale = (list) => list.map((value) => value / 1000);
  view.coordinates.length_unit = "um";
  for (const frame of view.frames) {
    if (frame.static) frame.static.position = scale(frame.static.position);
    if (frame.phase_attachment) for (const key of ["mount", "rest"]) frame.phase_attachment[key].position = scale(frame.phase_attachment[key].position);
  }
  for (const shape of view.representations) {
    for (const key of ["radius", "length"]) if (typeof shape[key] === "number") shape[key] /= 1000;
    if (Array.isArray(shape.position)) shape.position = scale(shape.position);
  }
}

/** Write the variants `names` of the packed fixture `packed` under `out`/<name>. */
export function writeComparisonPackages(packed, out, names = VARIANTS) {
  for (const name of names) {
    if (!VARIANTS.includes(name)) throw new Error(`no comparison package ${JSON.stringify(name)}: ${VARIANTS.join(", ")}`);
    const folder = path.join(out, name);
    rmSync(folder, { recursive: true, force: true });
    mkdirSync(out, { recursive: true });
    cpSync(packed, folder, { recursive: true });
    const manifest = readJson(path.join(folder, MANIFEST));
    if (name === "neither") {
      const pick = { run_id: "with-friction", case_id: "with-friction", file: "refused/with-friction.json", parameters: { drag: 0.25, model: "with friction", setting_held: false }, documents: {} };
      writeDocument(folder, pick, pick.file, { run_id: "with-friction", status: "refused", reason: "An invented check refused this pick: its friction is past the range it allows." });
      manifest.refused.push(pick);
      manifest.comparisons.unshift({ comparison_id: "both-refused", kind: "models", label: "Two models, both refused", says: "Four times the drag, and a model with friction: an invented check refused both before they ran.", cases: ["drag-quadrupled", "with-friction"], same: "The same schedule of the drive's setting." });
    }
    if (name === "unread") manifest.comparisons.unshift({ comparison_id: "of-no-kind", kind: "pairing", label: "A comparison of no kind", says: "Of a kind the table does not have.", cases: ["setting-held", "as-set"] });
    if (name === "apart") for (const runId of ["as-set-0", "as-set-1"]) editView(folder, manifest, runId, (view) => (view.frames.find((frame) => frame.frame_id === "body-frame").static.position = [12, 0, 0]));
    if (name === "in-um") for (const runId of ["as-set-0", "as-set-1"]) editView(folder, manifest, runId, inMicrometres);
    if (name === "many") {
      const model = manifest.runs.find((run) => run.run_id === "as-set-1");
      for (let k = 2; k < 40; k += 1) {
        const runId = `as-set-${k}`, from = path.join(folder, "runs", "as-set-1"), to = path.join(folder, "runs", runId);
        cpSync(from, to, { recursive: true });
        const entry = { ...model, run_id: runId, replicate: k, label: `As set up, repeat ${k + 1}`, view: `runs/${runId}/view.json`, replay: `runs/${runId}/replay.json`, documents: {} };
        for (const file of readdirSync(to).filter((one) => one.endsWith(".json"))) {
          const data = readJson(path.join(to, file));
          data.run_id = runId;
          writeDocument(folder, entry, `runs/${runId}/${file}`, data);
        }
        manifest.runs.splice(manifest.runs.indexOf(model) + k - 1, 0, entry);
      }
    }
    writeFileSync(path.join(folder, MANIFEST), `${JSON.stringify(manifest, null, 1)}\n`);
  }
}
