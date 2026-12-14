// The run adapter on packages the engine wrote before and after its second source move (D188's
// move 2, on main before b5d3faf0: `cells.run_view`, `cells.io` and `cells.window_io` became
// `cells.records.run_view`, `cells.records.io` and `cells.records.window_io`). Both are real
// views of the same five unit-test worlds, made by tools/make_engine_view_fixture.sh:
// tests/engine-views/run-view-050aa741 (written at 050aa741, before the move) and
// tests/engine-views/run-view-b5d3faf0 (at b5d3faf0, after it). Nothing here runs the engine or
// makes a fixture: the adapter reads the kept files only.
//
//   node --test tests/adapt_run_layouts.test.mjs
//
// What the adapter's own names of the engine decide is the format's ID of a view
// (`cells.run_view@1`, VIEW_FORMAT), which the move did not change; its comments name the
// writer's functions. It checks no module path of a package. A folder of neither shape is refused
// at both revisions, as before. Both folders are adapted whole by tests/adapt_run_formats.test.mjs
// and tests/adapt_run.test.mjs; the two one-time checks of the move itself (the writer's files the
// same before and after, and packaged alike) were removed on 14 December 2026 with the test-time
// audit's removal list, the move being long landed and its fixtures frozen.

import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const TOOL = path.join(ROOT, "tools", "adapt_run.py");
const VIEWS = path.join(ROOT, "tests", "engine-views");
const BEFORE = "050aa741", AFTER = "b5d3faf0";
const EXPERIMENT = "engine-views";

// On disk under out/, as the laws tests keep theirs: /tmp is memory on the project's machine.
mkdirSync(path.join(ROOT, "out"), { recursive: true });
const scratch = mkdtempSync(path.join(ROOT, "out", "adapt-layouts-"));
test.after(() => rmSync(scratch, { recursive: true, force: true }));
const readJson = (file) => JSON.parse(readFileSync(file, "utf8"));
const folderOf = (revision) => path.join(VIEWS, `run-view-${revision}`);

const OVERLAY = path.join(scratch, "overlay.json");
writeFileSync(OVERLAY, JSON.stringify({ format: "cells.visualizer.replay_overlay@1", experiments: { [EXPERIMENT]: { adapter: "standard-history", development: true, label: "The run view's writer (test fixture)", plain: "Unit-test worlds the engine's run-view writer wrote, before and after a source move.", sources: [], engine_entities: [], outcome: { judged: false, status: "A development run: not judged" }, parameters: {}, readouts: {}, events: { current: { label: "Electrode current", plain: "The electrode's current changes." } }, stops: { complete: { label: "Ran to its end" } } } } }));

/** Adapt the named worlds of one folder of views into `out`; the adapter's result. */
function adapt(root, worlds, out) {
  const selection = path.join(scratch, `selection-${path.basename(out)}.json`);
  writeFileSync(selection, JSON.stringify({ [EXPERIMENT]: { evidence_folder: path.basename(root), runs: worlds } }));
  return spawnSync("python3", ["-I", TOOL, "--experiment", EXPERIMENT, "--root", root, ...worlds.flatMap((world) => ["--run", world]), "--overlay", OVERLAY, "--selection", selection, "--out", out], { encoding: "utf8" });
}


test("a folder of neither shape is refused at both revisions, as before: a view of another format, or no view and no history", () => {
  for (const revision of [BEFORE, AFTER]) {
    const copy = path.join(scratch, `neither-${revision}`);
    cpSync(folderOf(revision), copy, { recursive: true });
    // A view.json that is not the writer's format.
    const file = path.join(copy, "secretion", "view.json");
    const view = readJson(file);
    view.format = "cells.run_view@2";
    writeFileSync(file, JSON.stringify(view));
    const other = adapt(copy, ["secretion"], path.join(scratch, `neither-${revision}-format`));
    assert.notEqual(other.status, 0, `${revision}: another format`);
    assert.match(other.stderr, /secretion: its view\.json is not a run view \(cells\.run_view@1\)/);
    assert.ok(!existsSync(path.join(scratch, `neither-${revision}-format`, "index.json")), "nothing is catalogued");
    // No view and none of the shared output path's files.
    rmSync(file);
    rmSync(path.join(copy, "secretion", "trajectory.npz"));
    const none = adapt(copy, ["secretion"], path.join(scratch, `neither-${revision}-none`));
    assert.notEqual(none.status, 0, `${revision}: neither shape`);
    assert.match(none.stderr, /secretion: neither trajectory\.npz nor windows\.jsonl is in the run's folder/);
    assert.ok(!existsSync(path.join(scratch, `neither-${revision}-none`, "index.json")), "nothing is catalogued");
  }
});
