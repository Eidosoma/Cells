#!/usr/bin/env node
// What to run after a change: the Node test files and the browser check's scenarios that the changed files can break, as
// commands to paste. Before anything leaves the lane the whole of both still runs (npm test; node tools/check_all.mjs); this
// is the run a builder makes while working.
//
//   node tools/check_select.mjs                  what is changed against HEAD (staged, unstaged and untracked)
//   node tools/check_select.mjs A..B             what changed between two revisions (or A alone: A against HEAD)
//   node tools/check_select.mjs -- PATH ...      the paths named (from this folder, or from the repository's top)
//   add --why to say which rule took each file, --json for the selection as data
//
// The Node files are those whose imports, named files and started tools reach a changed file (tools/lib/test_map.mjs,
// read from the tests each time). The scenarios are those of the view a changed file belongs to, or of the check tool it is
// part of (tools/lib/check_areas.mjs). A file no rule knows runs everything of its kind: `npm test`, or the routine set of
// the browser check; so does a file every view goes through (check_areas.mjs, WIDE). A file no test and no scenario reads
// (the docs, the schema's words) runs nothing, and is said.

import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import { AREAS, NEVER_READ, NO_BROWSER, WIDE, matches } from "./lib/check_areas.mjs";
import { ROOT, importClosure, namedPaths, pythonClosure, reaches, testMap } from "./lib/test_map.mjs";

const rel = (file) => path.relative(ROOT, file).split(path.sep).join("/");

/** The browser check's scenarios as its runner lists the release set (every scenario): [{ name, tool, release }]. */
export function scenarios() {
  const listed = spawnSync(process.execPath, [path.join(ROOT, "tools", "check_all.mjs"), "--list", "--release"], { cwd: ROOT, encoding: "utf8" });
  if (listed.status !== 0) throw new Error(`tools/check_all.mjs --list --release failed: ${listed.stderr}`);
  return listed.stdout.trim().split("\n").filter(Boolean).map((line) => {
    const [, name, marks, tool] = /^(\S+)\s+((?:\[[^\]]*\]\s*)*)\(([^\s;)]+)/.exec(line) || [];
    return { name, tool: `tools/${tool}`, release: /\[release only\]/.test(marks || "") };
  }).filter((one) => one.name);
}

/** What each check tool rests on: the tool, what it imports under tools/, and the files they name (a lone top folder left out). */
function toolFiles(tools) {
  const out = new Map();
  for (const tool of tools) {
    const own = new Set([tool]);
    const full = path.join(ROOT, tool);
    for (const file of [full, ...importClosure(full)]) {
      const at = rel(file);
      // What every view goes through is the routine set's already (WIDE); what the page's builder names is the page's
      // data, which the areas map to their views.
      if (!at.startsWith("tools/") || WIDE.some((glob) => matches(glob, at))) continue;
      own.add(at);
      for (const named of namedPaths(file)) if (named.includes("/")) own.add(named);
    }
    // A Python tool it starts, with what that imports.
    for (const one of [...own]) if (/^tools\/.*\.py$/.test(one)) for (const module of pythonClosure(one)) own.add(module);
    out.set(tool, [...own]);
  }
  return out;
}

/** Paths changed, from this folder: by a range, by the paths named, or against HEAD. */
export function changedPaths(args) {
  const git = (...words) => {
    const run = spawnSync("git", ["-C", ROOT, ...words], { encoding: "utf8" });
    if (run.status !== 0) throw new Error(`git ${words.join(" ")}: ${run.stderr.trim()}`);
    return run.stdout.split("\n").filter(Boolean);
  };
  const named = args.includes("--") ? args.slice(args.indexOf("--") + 1) : null;
  if (named) {
    const top = git("rev-parse", "--show-toplevel")[0];
    const here = path.relative(top, ROOT).split(path.sep).join("/");
    return named.map((one) => one.replace(/^\.\//, "")).map((one) => (here && one.startsWith(`${here}/`) ? one.slice(here.length + 1) : one));
  }
  const range = args.find((one) => !one.startsWith("--"));
  if (range) return git("diff", "--name-only", "--relative", ...(range.includes("..") ? [range] : [range, "HEAD"]), "--", ".");
  return [...new Set([...git("diff", "--name-only", "--relative", "HEAD", "--", "."), ...git("ls-files", "--others", "--exclude-standard", "--", ".")])];
}

/** The selection for `changed` (paths from this folder). */
export function select(changed, { map = testMap(), listed = scenarios() } = {}) {
  const tools = toolFiles([...new Set(listed.map((one) => one.tool))]);
  const routine = listed.filter((one) => !one.release).map((one) => one.name);
  const node = new Set(), browser = new Set(), why = [];
  let allNode = false, allBrowser = false;
  for (const file of changed) {
    const said = { file, node: [], browser: [] };
    // Node: the tests that rest on it.
    const tests = Object.entries(map).filter(([test, deps]) => test === file || reaches(deps, file)).map(([test]) => test);
    if (tests.length) {
      tests.forEach((one) => node.add(one));
      said.node.push(`${tests.length} test file${tests.length === 1 ? "" : "s"} rest on it`);
    } else if (/^(src|tools|data|tests\/(lib|helpers))\//.test(file) || /^package(-lock)?\.json$/.test(file)) {
      allNode = true;
      said.node.push("no test is found to rest on it: npm test");
    } else said.node.push("no test reads it");
    // Browser: a file every view goes through, the views it belongs to, the check tools it is part of.
    if (WIDE.some((glob) => matches(glob, file))) {
      allBrowser = true;
      said.browser.push("every view goes through it: the routine set");
    } else {
      // An area marked `otherwise` is taken only where no other area names the file.
      let areas = AREAS.filter((one) => !one.otherwise && one.files.some((glob) => matches(glob, file)));
      if (!areas.length) areas = AREAS.filter((one) => one.otherwise && one.files.some((glob) => matches(glob, file)));
      for (const one of areas) {
        const names = routine.filter((name) => one.scenarios.some((rx) => new RegExp(rx).test(name)));
        names.forEach((name) => browser.add(name));
        said.browser.push(`${one.area}: ${names.length} scenario${names.length === 1 ? "" : "s"}`);
      }
      for (const [tool, own] of tools) {
        if (!own.some((one) => file === one || file.startsWith(`${one}/`))) continue;
        const names = listed.filter((one) => one.tool === tool && !one.release).map((one) => one.name);
        names.forEach((name) => browser.add(name));
        said.browser.push(`part of ${tool}: ${names.length} scenario${names.length === 1 ? "" : "s"}`);
      }
      if (!said.browser.length) {
        const no = NO_BROWSER.find((one) => one.files.some((glob) => matches(glob, file)));
        if (no) said.browser.push(`no scenario: ${no.why}`);
        else if (NEVER_READ.some((glob) => matches(glob, file))) said.browser.push("no scenario reads it");
        else {
          allBrowser = true;
          said.browser.push("no rule knows it: the routine set");
        }
      }
    }
    why.push(said);
  }
  return {
    changed,
    node: allNode ? "all" : [...node].sort(),
    browser: allBrowser ? "routine" : routine.filter((name) => browser.has(name)),
    release_only: listed.filter((one) => one.release).map((one) => one.name),
    why,
  };
}

/** The commands a builder pastes. */
export function commands(selection) {
  const lines = [];
  if (selection.node === "all") lines.push("npm test");
  else if (selection.node.length) lines.push(`node --test ${selection.node.join(" ")}`);
  if (selection.browser === "routine") lines.push("node tools/check_all.mjs");
  else if (selection.browser.length) lines.push(`node tools/check_all.mjs --only '^(${selection.browser.join("|")})$'`);
  return lines;
}

if (process.argv[1] && path.resolve(process.argv[1]) === path.resolve(ROOT, "tools", "check_select.mjs")) {
  const args = process.argv.slice(2);
  const changed = changedPaths(args.filter((one) => one !== "--why" && one !== "--json"));
  const selection = select(changed);
  if (args.includes("--json")) {
    console.log(JSON.stringify(selection, null, 1));
    process.exit(0);
  }
  const count = (list, word) => (list === "all" ? "every test file" : list === "routine" ? "the routine set" : `${list.length} ${word}${list.length === 1 ? "" : "s"}`);
  console.log(`# ${changed.length} changed file${changed.length === 1 ? "" : "s"}: ${count(selection.node, "Node test file")}, ${count(selection.browser, "scenario")}`);
  if (args.includes("--why")) for (const one of selection.why) console.log(`#   ${one.file}: ${one.node.join("; ")} | ${one.browser.join("; ")}`);
  const run = commands(selection);
  if (!run.length) console.log("# nothing to run: no test and no scenario reads what changed");
  for (const line of run) console.log(line);
  if (!existsSync(path.join(ROOT, "node_modules"))) console.log("# (node_modules is not here: npm ci first)");
}
