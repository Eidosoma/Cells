// What a head is held to before a release is made of it (tools/release.mjs, check): every Node test file, the files that read
// the engine on main with the head merged on trial, and the browser's release set. Each part leaves what it found in a
// folder of its own under the head's, so that a call that was stopped, or one that found a fault of the machine's and not of
// the page's, goes on where the last one ended: what has a good result is not run again, and what was run twice is said.

import { existsSync } from "node:fs";
import { mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { atOnce, browserEnv, git, onCard, readJson, start } from "./release_run.mjs";
import { rowsAccount, rowsOf } from "./spatial_parts.mjs";
import { dropTree, treeAt } from "./release_site.mjs";

/** The test files that read something of the repository outside the viewer's folder: these are run again on main as the merge will make it. */
const READ_THE_ENGINE = ["adapt_run", "engine_declarations", "entries", "git_state", "laws_library", "machine_catalogue", "protein_shelves", "replay", "spatial_charts", "spatial_part_card", "spatial_replay", "spatial_replay_view_parity", "spatial_view", "species_switch", "stage_site", "test_cache", "visualizer"];

/** Node test files, each a process of its own under its own limits, a few at once: what each found, by its name. */
async function testFiles(settings, { tree, folder, files, engine }) {
  await mkdir(folder, { recursive: true });
  const env = { ...settings.inputs, CELLS_ENGINE_REPO: engine, CELLS_ENGINE_PYTHON: settings.python, CELLS_TEST_RELEASE: "1" };
  const found = {};
  await atOnce(files, settings.tests_at_once, async (name) => {
    const file = path.join(folder, `${name}.json`), before = await readJson(file);
    if (before?.ok) return void (found[name] = before);
    const tries = (before?.tries ?? 0) + 1, log = path.join(folder, `${name}.${tries}.log`);
    const { code, seconds } = await start(settings, [process.execPath, "--test", "--test-reporter=spec", `tests/${name}.test.mjs`], { cwd: tree, env, log }).over;
    const text = await readFile(log, "utf8"), count = (word) => Number(new RegExp(`^ℹ ${word} (\\d+)$`, "m").exec(text)?.[1] ?? 0);
    const rows = (mark) => [...new Set([...text.matchAll(new RegExp(`^\\s*${mark} (.*)$`, "gm"))].map((row) => row[1].replace(/ \([\d.]+ms\)/, "").slice(0, 300)))];
    found[name] = { ok: code === 0 && count("tests") > 0, code, tests: count("tests"), failed: rows("✖").filter((row) => row !== "failing tests:"), skipped: rows("﹣"), seconds, tries, log };
    await writeFile(file, JSON.stringify(found[name], null, 1));
  });
  return partOf(Object.entries(found), { kind: "files", rows: (one) => one.tests });
}

/** A part as the page of results says it. */
function partOf(entries, { kind, rows, more = [] }) {
  const sum = (of) => entries.reduce((total, [, one]) => total + of(one), 0);
  const bad = entries.filter(([, one]) => !one.ok);
  return {
    ok: entries.length > 0 && !bad.length && !more.length,
    says: `${entries.length} ${kind}, ${sum(rows)} rows${bad.length ? `, ${bad.length} ${kind} with a fault` : ""}, ${(sum((one) => one.seconds) / 60).toFixed(0)} min of work`,
    faults: [...more, ...bad.map(([name, one]) => `${name}: ${one.failed.slice(0, 3).join("; ") || `ended with ${one.code}`}`)],
    passed_over: entries.flatMap(([name, one]) => one.skipped.map((row) => `${name}: ${row}`)),
    twice: entries.filter(([, one]) => one.tries > 1).map(([name, one]) => `${name} (${one.tries} times)`),
  };
}

export async function nodeTests(settings, { tree, work }) {
  const map = (await readJson(path.join(tree, "data", "architecture", "architecture.scene.json")))?.meta?.revision, stands = git(settings.engine, ["rev-parse", "HEAD"]);
  if (!map || !stands.startsWith(map)) throw new Error(`the settings' engine is a checkout at ${stands.slice(0, 12)}, and the head's map states ${map}`);
  const files = (await readdir(path.join(tree, "tests"))).filter((name) => name.endsWith(".test.mjs")).map((name) => name.slice(0, -9));
  return testFiles(settings, { tree, folder: path.join(work, "node"), files, engine: settings.engine });
}

/** The files that read the engine, on the remote's main with the head merged on trial, in a worktree that nothing else sees. */
export async function engineTests(settings, { commit, work }) {
  const { repository, remote, main } = settings, trial = path.join(work, "trial");
  git(repository, ["fetch", "--quiet", remote, main]);
  const onto = git(repository, ["rev-parse", "FETCH_HEAD"]);
  const folder = path.join(work, "engine", onto.slice(0, 12)); // another main has a folder of its own: what was found on the one before says nothing of it
  await dropTree(settings, trial);
  await treeAt(settings, trial, onto);
  if (git(trial, ["merge", "--quiet", "--no-edit", commit], { may: true }) === null) return { ok: false, says: `does not merge with ${remote}/${main} at ${onto.slice(0, 12)}`, faults: [git(trial, ["status", "--short"]).split("\n").filter((line) => /^(.U|U.|AA|DD)/.test(line)).join(", ")], passed_over: [], twice: [] };
  const part = await testFiles(settings, { tree: path.join(trial, "visualizer"), folder, files: READ_THE_ENGINE, engine: trial });
  if (part.ok) await dropTree(settings, trial);
  return { ...part, says: `${part.says}, on ${remote}/${main} at ${onto.slice(0, 12)} with the head merged` };
}

/** The browser's release set, in as many rounds as the card allows: a round that gave way leaves what it has, and the next runs the rest. */
export async function browserSet(settings, { tree, work, profiles }, say) {
  const folder = path.join(work, "browser"), env = { ...settings.inputs, ...browserEnv(tree, profiles), CELLS_PAGE_SCRIPT: "served" };
  const listed = path.join(work, "browser.names");
  await mkdir(folder, { recursive: true });
  if (!existsSync(listed)) {
    const { code } = await start(settings, [process.execPath, "tools/check_all.mjs", "--release", "--list"], { cwd: tree, env, log: `${listed}.new` }).over;
    if (code !== 0) throw new Error(`the list of scenarios could not be made: ${listed}.new`);
    await writeFile(listed, (await readFile(`${listed}.new`, "utf8")).split("\n").map((line) => /^(\S+)  /.exec(line)?.[1]).filter(Boolean).join("\n"));
  }
  const names = (await readFile(listed, "utf8")).split("\n");
  const rounds = async () => (await readdir(folder)).filter((name) => /^r\d+$/.test(name) && existsSync(path.join(folder, name, "summary.json"))).sort((a, b) => a.slice(1) - b.slice(1));
  const results = async () => {
    const all = new Map();
    for (const round of await rounds()) {
      for (const one of (await readJson(path.join(folder, round, "summary.json")))?.scenarios ?? []) {
        const ok = one.exit === 0 && one.checks !== null && one.passed === one.checks;
        all.set(one.name, { ok, code: one.exit, rows: one.passed ?? 0, of: one.checks ?? 0, failed: one.failed, skipped: [one.skipped, ...one.passed_over].filter(Boolean), seconds: one.seconds, tries: (all.get(one.name)?.tries ?? 0) + 1, log: path.join(folder, round, one.log) });
      }
    }
    return all;
  };
  const had = await results();
  let left = names.filter((name) => !had.get(name)?.ok);
  while (left.length) {
    const round = path.join(folder, `r${(await rounds()).length + 1}`);
    say(`  ${left.length} of ${names.length} scenarios to run`);
    await mkdir(round, { recursive: true });
    const { gave } = await onCard(settings, [process.execPath, "tools/check_all.mjs", "--release", "--jobs", String(settings.browsers_at_once), "--only", `^(${left.join("|")})$`, "--out", round], { cwd: tree, env, log: path.join(round, "check.log") }, { say });
    const ran = new Set(((await readJson(path.join(round, "summary.json")))?.scenarios ?? []).map((one) => one.name));
    if (!gave && !ran.size) throw new Error(`a whole round gave no result: ${path.join(round, "check.log")}`);
    left = left.filter((name) => !ran.has(name));
    if (!gave && left.length) throw new Error(`a round ended by itself without ${left.slice(0, 5).join(", ")}: ${path.join(round, "check.log")}`);
  }
  const all = await results(), entries = names.map((name) => [name, all.get(name)]);
  // The spatial check's rows, over all rounds: each in one part, none twice and none lost. A round holds it of its own parts only.
  const reference = await readJson(path.join(tree, "tools", "references", "spatial_rows.json")), byPart = {};
  for (const [name, one] of entries) if (name.startsWith("spatial-")) byPart[name.slice(8)] = rowsOf(await readFile(one.log, "utf8"));
  const { lost, twice } = rowsAccount(reference, byPart);
  const part = partOf(entries, { kind: "scenarios", rows: (one) => one.rows, more: [...lost.map(([of, row]) => `the spatial check lost a row in ${of}: ${row}`), ...twice.map((row) => `the spatial check said a row twice: ${row}`)] });
  return { ...part, says: `${part.says}, ${(await rounds()).length} round(s)` };
}
