// The click runner's list of scenarios (tools/check_all.mjs --list): each named once, and the scenarios that hold a
// time bound marked to run alone, after the others (a frame's cost measured beside other browsers says more of them
// than of the page); the release set every scenario, and the routine set the release set less what is declared kept for a
// release, scenarios and rows (tools/lib/check_tiers.mjs). Nothing is started: --list runs no scenario.
//
//   node --test tests/check_all_list.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { ROWS, forRelease } from "../tools/lib/check_tiers.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const listed = spawnSync(process.execPath, [path.join(ROOT, "tools", "check_all.mjs"), "--list", "--release"], { cwd: ROOT, encoding: "utf8" });
const routine = spawnSync(process.execPath, [path.join(ROOT, "tools", "check_all.mjs"), "--list"], { cwd: ROOT, encoding: "utf8" });
const namesOf = (text) => text.trim().split("\n").map((line) => line.split(/\s+/)[0]);

test("--list names every scenario once and runs none", () => {
  assert.equal(listed.status, 0, listed.stderr);
  const names = listed.stdout.trim().split("\n").map((line) => line.split(/\s+/)[0]);
  assert.ok(names.length >= 100, `${names.length} scenarios`);
  assert.equal(new Set(names).size, names.length, "no name twice");
  assert.ok(!/scenarios on /.test(listed.stdout), "nothing was started");
});

test("a scenario that holds a frame's time bound runs alone, after the others", () => {
  const lines = listed.stdout.trim().split("\n");
  const frame = lines.filter((line) => /^[a-z0-9-]*-frame\s/.test(line));
  assert.ok(frame.length >= 1);
  for (const line of frame) assert.match(line, /\[alone, after the others\]/, line);
  // The runner starts them only when the others have ended, one at a time, and its summary names them.
  const text = readFileSync(path.join(ROOT, "tools", "check_all.mjs"), "utf8");
  assert.match(text, /const waiting = chosen\.filter\(\(item\) => !item\.alone\)/);
  assert.match(text, /await Promise\.all\(Array\.from\(\{ length: jobs \}, worker\)\);\nif \(apart\.length\) \{[\s\S]*?waiting\.push\(\.\.\.apart\);\n  await worker\(\);/);
  assert.match(text, /alone: apart\.map/);
});

test("the release set is every scenario; the routine set is the release set less those declared kept for a release", () => {
  assert.equal(routine.status, 0, routine.stderr);
  const all = namesOf(listed.stdout), every = namesOf(routine.stdout);
  const text = readFileSync(path.join(ROOT, "tools", "check_all.mjs"), "utf8");
  // Declared as `{ name: "x", ..., release: "why" }`, or for a flux variant `{ ...flux("x", ...), release: "why" }`.
  const declared = [...text.matchAll(/\{ (?:name: "([^"]+)"|\.\.\.flux\("([^"]+)")[^\n]*\brelease: "((?:[^"\\]|\\.)+)"/g)].map((match) => [match[1] || `flux-${match[2]}`, match[3]]);
  assert.ok(declared.every(([, why]) => why.length > 20), "each says why");
  const marked = listed.stdout.trim().split("\n").filter((line) => /\[release only\]/.test(line)).map((line) => line.split(/\s+/)[0]);
  assert.deepEqual(marked.sort(), declared.map(([name]) => name).sort(), "the list marks exactly those declared");
  assert.deepEqual(every, all.filter((name) => !marked.includes(name)), "the routine set is the release set less them, in its order");
  assert.ok(!/\[release only\]/.test(routine.stdout));
});

test("each row kept for a release is declared once, stands in its tool, and names scenarios of the list", () => {
  const all = namesOf(listed.stdout);
  const tools = readdirSync(path.join(ROOT, "tools")).filter((name) => /^check_.*\.mjs$/.test(name)).map((name) => readFileSync(path.join(ROOT, "tools", name), "utf8")).join("\n");
  const called = [...tools.matchAll(/forRelease\("([^"]+)"\)/g)].map((match) => match[1]);
  assert.deepEqual([...new Set(called)].sort(), ROWS.map((one) => one.row).sort(), "every forRelease() is declared in check_tiers.mjs, and every declaration is used");
  assert.equal(new Set(ROWS.map((one) => one.row)).size, ROWS.length);
  for (const one of ROWS) {
    assert.ok(one.why.length > 20, one.row);
    for (const name of one.scenarios) assert.ok(all.includes(name), `${one.row}: ${name} is no scenario`);
  }
  // In the routine set a row runs in every scenario its declaration does not name; in the release set, everywhere.
  const [first] = ROWS;
  assert.equal(forRelease(first.row, { set: "routine", scenario: first.scenarios[0] }), false);
  assert.equal(forRelease(first.row, { set: "routine", scenario: "a-scenario-it-does-not-name" }), true);
  assert.equal(forRelease(first.row, { set: "release", scenario: first.scenarios[0] }), true);
  assert.throws(() => forRelease("a row nobody declared"));
});
