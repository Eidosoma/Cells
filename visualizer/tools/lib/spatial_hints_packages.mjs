// Play packages a package's hints are checked on (tests/spatial_hints.test.mjs, tools/lib/spatial_hints_rows.mjs), each
// made here from a packed fixture (tools/make_replay_fixtures.py, packed by tools/pack_replay.py) by writing its
// document of hints anew (docs/spatial_replay_v2/PRESENTATION.md) and giving the manifest's `presentation` the new
// document's length and digest, as the packager does. No array and no run's view is touched. Their numbers are invented,
// as the fixtures' are, and they say so: each keeps its fixture's `example`.
//
//   medium-dropped     bodies-in-medium, its first chart given a scale: a breach of the document's meaning (answer 22,
//                      item 5), the note presentation.dropped, and the document dropped whole
//   medium-unread      bodies-in-medium, the manifest giving its document a digest that is not its bytes': a problem
//                      of the package's files (document.digest), and no hint read from it
//   medium-listed      bodies-in-medium with ten charts, of a kind no table has ("bars") first: eight opened, two listed
//                      and not opened (answer 22, item 8), and the unknown word said
//   populations-hinted populations, its first run opened on, with a chart of a population's quantity that names no
//                      member (left out for the run, and said: never spread over the members) and one of member 4
//   comparisons-no-run comparisons, opened on its refused pick alone, with no time (no breach): no run is open, and
//                      what else the hint names is spent with it, never applied to the runs the visitor chooses
//   rule-drawn         field-rule (which names no document), its level shown first as a volume and as "glow": a way the
//                      field cannot take (a volume of a rule) and a word no reader knows, each falling back to the
//                      viewer's default and said where the field's line stands (the four additions of 9 December 2026)
//   exchange-pair      field-exchange (which names no document), both its runs shown, the swarm's first: what moved
//                      of body-1 (an exchange of the second run alone), the trails of the swarm's member 0 (placed in
//                      the first run alone) and the card of its member 1 (declared in the first run alone): each applied
//                      where a run shown gives it, and left out for the other run and said where its line stands
//
// Written for the checks only, and never committed: each is made in a scratch folder from a packed fixture there.

import { createHash } from "node:crypto";
import { cpSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";

const MANIFEST = "experiment_package.json";
const readJson = (file) => JSON.parse(readFileSync(file, "utf8"));

/** Each variant: the fixture it is made from, and what it does to the fixture's document of hints and manifest. */
export const HINT_VARIANTS = Object.freeze({
  "medium-dropped": "bodies-in-medium",
  "medium-unread": "bodies-in-medium",
  "medium-listed": "bodies-in-medium",
  "populations-hinted": "populations",
  "comparisons-no-run": "comparisons",
  "rule-drawn": "field-rule",
  "exchange-pair": "field-exchange",
});

const HINTED = {
  "medium-dropped": (hints) => {
    hints.charts[0].scale = [0, 1];
    return hints;
  },
  "medium-unread": (hints) => hints,
  "medium-listed": (hints) => {
    hints.charts = Array.from({ length: 10 }, (_, k) => ({ chart_id: `level-met-${k}`, ...(k === 0 ? { kind: "bars" } : {}), series: [{ track_id: "level-met", entity_id: `body-${k}` }] }));
    return hints;
  },
  "populations-hinted": () => ({
    format: "cells.presentation@3",
    schema_version: "3.0.0",
    says: "Opens on the first run, with the size of every body and of body 4.",
    opening: { run_ids: ["bodies-a"] },
    charts: [
      { chart_id: "every-size", label: "The size of every body", series: [{ track_id: "sizes" }] },
      { chart_id: "size-of-4", label: "The size of body 4", series: [{ track_id: "sizes", entity_id: "bodies:4" }] },
    ],
  }),
  "comparisons-no-run": (hints) => ({
    format: hints.format,
    schema_version: hints.schema_version,
    says: "Opens on the pick a check refused, with the shaft kept in the middle and coloured by its speed.",
    opening: { run_ids: ["drag-quadrupled"], centre_on: "shaft-0", colour_by: { track_id: "speed" } },
  }),
  "rule-drawn": () => ({
    format: "cells.presentation@3",
    schema_version: "3.0.0",
    says: "Opens on the level, seen through and glowing.",
    opening: { run_ids: ["level"], fields: [{ field_id: "level", drawn: ["volume", "glow"] }] },
  }),
  "exchange-pair": () => ({
    format: "cells.presentation@3",
    schema_version: "3.0.0",
    says: "Opens on both runs: what body-1 took, the swarm's trails and a member's card.",
    opening: { run_ids: ["crowd", "taken"], exchange: { track_id: "level-exchange", entity_id: "body-1" }, trails_of: "swarm:0", select: "swarm:1" },
  }),
};

/**
 * Write the variants `names` under `out`/<name>, each from its fixture packed under `packed`/<fixture>, or from the
 * folder `sources` names for that fixture (the browser check packs bodies-in-medium under another name). A variant whose
 * folder is there already is taken as it is. Returns each variant's folder.
 */
export function writeHintPackages(packed, out, names = Object.keys(HINT_VARIANTS), { sources = {} } = {}) {
  const made = {};
  for (const name of names) {
    const base = HINT_VARIANTS[name];
    if (!base) throw new Error(`no hinted package ${JSON.stringify(name)}: ${Object.keys(HINT_VARIANTS).join(", ")}`);
    const folder = path.join(out, name);
    made[name] = folder;
    if (existsSync(folder)) continue;
    mkdirSync(out, { recursive: true });
    cpSync(sources[base] ?? path.join(packed, base), folder, { recursive: true });
    const manifest = readJson(path.join(folder, MANIFEST)), file = manifest.presentation?.file ?? "presentation.json";
    const before = existsSync(path.join(folder, file)) ? readJson(path.join(folder, file)) : {};
    const bytes = Buffer.from(`${JSON.stringify(HINTED[name](before), null, 1)}\n`);
    writeFileSync(path.join(folder, file), bytes);
    const digest = createHash("sha256").update(bytes).digest("hex");
    manifest.presentation = { file, documents: { [file]: { byte_length: bytes.length, sha256: name === "medium-unread" ? digest.replace(/^./, (first) => (first === "0" ? "1" : "0")) : digest } } };
    manifest.experiment = { ...manifest.experiment, id: `${manifest.experiment.id}-${name}`, title: `${manifest.experiment.title}: ${name} (a check's own package)` };
    writeFileSync(path.join(folder, MANIFEST), `${JSON.stringify(manifest, null, 1)}\n`);
  }
  return made;
}
