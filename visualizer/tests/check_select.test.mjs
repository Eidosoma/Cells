// The selection by change (tools/check_select.mjs): every file under src/ and tools/ has a rule in both layers, no rule
// names a scenario or a file that is gone, a file no rule knows runs everything of its kind, and the selections the
// builders lean on (a spatial file, the Machines tab's data, the site's staging, a file every view goes through) are what
// they say. About 3 s: the map is read from the tests once, and the runner lists its scenarios once.
import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { AREAS, NEVER_READ, NO_BROWSER, WIDE, matches } from "../tools/lib/check_areas.mjs";
import { ROOT, testMap } from "../tools/lib/test_map.mjs";
import { commands, scenarios, select } from "../tools/check_select.mjs";

const map = testMap(), listed = scenarios();
// The files of this folder: tracked, and new ones not yet added (a rule lands with its file).
const tracked = execFileSync("git", ["-C", ROOT, "ls-files", "--cached", "--others", "--exclude-standard", "--", "."], { encoding: "utf8" }).split("\n").filter(Boolean);
const run = (...files) => select(files, { map, listed });

test("every file under src/ and tools/ has a rule for the Node tests and for the browser check", () => {
  const files = tracked.filter((file) => /^(src|tools)\//.test(file) && !file.includes("__pycache__"));
  assert.ok(files.length > 300, `${files.length} files`);
  const selection = run(...files);
  const unknown = selection.why.filter((one) => one.browser.some((word) => word.startsWith("no rule knows")) || one.node.some((word) => word.startsWith("no test is found")));
  assert.deepEqual(unknown.map((one) => one.file), [], "give each a rule in tools/lib/check_areas.mjs (an area, WIDE or NO_BROWSER)");
});

test("no rule names a scenario or a file that is gone", () => {
  const names = listed.map((one) => one.name);
  for (const area of AREAS) {
    for (const rx of area.scenarios) assert.ok(names.some((name) => new RegExp(rx).test(name)), `${area.area}: ${rx} names no scenario`);
    for (const glob of area.files) assert.ok(tracked.some((file) => matches(glob, file)), `${area.area}: ${glob} names no file`);
  }
  for (const glob of [...WIDE, ...NO_BROWSER.flatMap((one) => one.files)]) assert.ok(tracked.some((file) => matches(glob, file)), `${glob} names no file`);
  for (const glob of NEVER_READ) assert.ok(tracked.some((file) => matches(glob, file)), `${glob} names no file`);
  for (const one of listed) assert.ok(tracked.includes(one.tool), `${one.name}: ${one.tool} is not a tracked tool`);
});

test("a file no rule knows runs everything of its kind", () => {
  const selection = select(["src/a-view-not-yet-mapped.js"], { map: {}, listed });
  assert.equal(selection.node, "all");
  assert.equal(selection.browser, "routine");
  assert.deepEqual(commands(selection), ["npm test", "node tools/check_all.mjs"]);
});

test("a file every view goes through runs the routine set; the docs run no scenario", () => {
  assert.equal(run("src/ui/viewer.js").browser, "routine");
  assert.equal(run("src/core/stage.js").browser, "routine");
  const docs = run("docs/HOSTING_AND_API.md");
  assert.deepEqual(docs.browser, []);
});

test("the selections the builders lean on", () => {
  // A field on a grid: its parts and the pages part, nothing outside the spatial view.
  const grid = run("src/lenses/spatial_field_grid.js");
  assert.deepEqual(grid.browser, ["spatial-pages", "spatial-grids", "spatial-hints", "spatial-many"]);
  assert.ok(grid.node.includes("tests/spatial_view.test.mjs"));
  // A spatial file no narrower area names: every part.
  const scene = run("src/lenses/spatial_scene.js");
  assert.deepEqual(scene.browser, listed.filter((one) => one.name.startsWith("spatial-") && !one.release).map((one) => one.name));
  // The Machines tab's data: its scenarios, none of the spatial view's or the origin's.
  const bench = run("data/catalogue/benches/human.json");
  assert.ok(bench.browser.includes("catalogue-main") && bench.browser.includes("catalogue-benches"), bench.browser.join(" "));
  assert.ok(!bench.browser.some((name) => /^(spatial|origin|laws|landing)-/.test(name)), bench.browser.join(" "));
  assert.ok(bench.node.includes("tests/machine_catalogue.test.mjs"));
  // The site's staging: its Node tests and no scenario.
  const staging = run("tools/stage_site.mjs");
  assert.deepEqual(staging.browser, []);
  assert.ok(staging.node.includes("tests/stage_site.test.mjs"));
  // A check tool's own fixture runs that tool's scenarios.
  assert.deepEqual(run("tests/fixtures/stages/species/dewkin.json").browser, ["stages-wide", "stages-phone"]);
});

test("the map reads what each test rests on from the test itself", () => {
  for (const [test, deps] of Object.entries(map)) assert.ok(deps.includes(test), `${test} rests on itself`);
  assert.ok(map["tests/machine_gather.test.mjs"].includes("tools/gather_machines.py"), "a tool it starts");
  assert.ok(map["tests/palette.test.mjs"].includes("src/page.css"), "a file it reads by its written path");
  assert.ok(map["tests/spatial_view.test.mjs"].includes("src"), "the whole page where it builds the page");
  // A package's own paths ("data/segment-0001.bin" in a packer) are not this folder's data.
  assert.ok(!map["tests/spatial_path.test.mjs"].includes("data"), map["tests/spatial_path.test.mjs"].filter((one) => one.startsWith("data")).join(" "));
});
