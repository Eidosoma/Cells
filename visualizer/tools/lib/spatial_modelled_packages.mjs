// Play packages the card "How it is modelled" is checked on (tools/check_spatial.mjs, tests/spatial_view.test.mjs), each
// made here from the packed fixture `driven-shaft` (tools/make_replay_fixtures.py: two runs, drag-1 and drag-2) by
// rewriting a run's view, or the manifest's `provenance`, and giving a view's entry its new length and digest, as
// spatial_field_packages.mjs makes the field's. No array is touched. Their numbers are invented, as the fixture's are,
// and they say so: each keeps the fixture's `example`.
//
//   unmodelled  drag-1's entry for the whole run speaks of its shaft's speed alone: its body has no entry of how it is
//               modelled
//   apart       the two runs model the shaft at different detail: drag-2's `speed-rule` resolves the shaft's inertia
//               and eliminates nothing, and each run has an entry the other has not (`one-only` in drag-1, of its body,
//               which gives no pieces, no numbers and nothing it reads or sets, and whose `model` names in words alone a
//               piece the viewer's Laws library holds; `two-only` in drag-2, of its shaft, whose `model` names one in
//               words that no library holds)
//   snapshot    the manifest says the package was made from a frozen snapshot, by its identity
//   checkout    the manifest says the package was made from a checkout, in the recorder's own words (the engine's
//               rotor, tests/engine-packages/m0-free-rotor, was a checkout's while the lane's stand-in stood, and is a
//               frozen snapshot's since the lead recorded it at revision 2.0's promotion: this keeps the form's example)
//   producer    the manifest says the package was made by a producer that ran no Cells engine, by its code's name
//   odd         the manifest's source is of none of the recorder's three forms: passed over
//
// Written for the checks only, and never committed: each is made in a scratch folder. The fixture bodies-in-medium is
// served to the card's rows as MEDIUM_PACKAGE: the browser check has a package of its own named bodies-in-medium.

import { createHash } from "node:crypto";
import { cpSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";

export const MODELLED_PACKAGE = "driven-shaft";
export const MODELLED_VARIANTS = Object.freeze(["unmodelled", "apart", "snapshot", "checkout", "producer", "odd"]);
export const modelledPackage = (variant) => `${MODELLED_PACKAGE}-${variant}`;
/** The name the fixture bodies-in-medium (tools/make_replay_fixtures.py) is served under to the card's rows, packed as it is. */
export const MEDIUM_PACKAGE = "medium-models";
/** A piece of the engine the viewer's Laws library holds, named by `one-only` (apart) in its `model`'s words alone. */
export const WORDED_PIECE = "cells.kind.transporter@1";
const MANIFEST = "experiment_package.json";
const HEX = (seed, n) => createHash("sha256").update(seed).digest("hex").slice(0, n).padEnd(n, "0");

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

const modelOf = (view) => view.detail.physical_approximation;

/** The three forms the recorder writes (src/cells/records/spatial_replay.py, source_statement), and one of none. */
const SOURCES = {
  snapshot: { frozen_snapshot: true, git_revision: HEX("revision", 40), clean: true, patch_sha256: createHash("sha256").update("").digest("hex"), snapshot_manifest_sha256: HEX("snapshot", 64), snapshot_name: "an-invented-snapshot" },
  checkout: { frozen_snapshot: false, says: "Made from a checkout, not from a frozen snapshot: the engine's source is not named by a snapshot's identity, and the run is for development only." },
  producer: { engine: false, name: "an invented producer", revision: "v0.1.2", clean: false, patch_sha256: HEX("patch", 64), says: "Invented words of a producer that ran no Cells engine" },
  odd: { frozen_snapshot: "maybe", url: "https://example.org/never-fetched" },
};

/** Write the variants `names` of the packed fixture `packed` (driven-shaft) under `out`/<name>. */
export function writeModelledPackages(packed, out, names = MODELLED_VARIANTS) {
  for (const name of names) {
    if (!MODELLED_VARIANTS.includes(name)) throw new Error(`no modelled package ${JSON.stringify(name)}: ${MODELLED_VARIANTS.join(", ")}`);
    const folder = path.join(out, name);
    rmSync(folder, { recursive: true, force: true });
    mkdirSync(out, { recursive: true });
    cpSync(packed, folder, { recursive: true });
    const manifest = readJson(path.join(folder, MANIFEST));
    if (name === "unmodelled") editView(folder, manifest, "drag-1", (view) => (modelOf(view).find((entry) => entry.id === "invented").applies_to = { tracks: ["shaft-speed"] }));
    if (name === "apart") {
      editView(folder, manifest, "drag-1", (view) => modelOf(view).push({ id: "one-only", applies_to: { entities: ["body-0"] }, says: "Invented words of drag-1 alone: the body is held still.", model: `Named here in words alone, as a sentence may name one: ${WORDED_PIECE}` }));
      editView(folder, manifest, "drag-2", (view) => {
        const rule = modelOf(view).find((entry) => entry.id === "speed-rule");
        rule.says = "The rule drag-2's invented numbers follow: a shaft with inertia, whose speed lags the torque.";
        rule.resolved = ["The shaft's angle", "The shaft's angular speed", "The shaft's inertia"];
        delete rule.eliminated;
        modelOf(view).push({ id: "two-only", applies_to: { entities: ["shaft-0"] }, says: "Invented words of drag-2 alone: the shaft's bearing is modelled.", model: "An invented bearing, named here as words: example.law.bearing@1" });
      });
    }
    if (SOURCES[name]) manifest.provenance = { ...(manifest.provenance ?? {}), source: SOURCES[name] };
    manifest.experiment = { ...manifest.experiment, title: `${manifest.experiment.title} (${name}: a check's own package)` };
    writeFileSync(path.join(folder, MANIFEST), `${JSON.stringify(manifest, null, 1)}\n`);
  }
}
