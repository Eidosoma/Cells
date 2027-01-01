// The click runner's rule for a bound on time (tools/check_all.mjs, tools/lib/measures.mjs), held on made-up scenarios
// through the runner itself (--suite: no page is built and no browser is started): a scenario whose measures stand
// within their bounds beside others passes there and is not run again; one with a measure over its bound beside others
// is run again alone, after the others, and passes or fails by what it measures alone; a scenario that fails a check
// beside others stays failed and is not run again; one of the `alone` class is judged on its first run, alone. Each
// made-up scenario is a small node script; about two seconds in all. And the script the runner makes once for all the pages
// of a run (tools/lib/build_page.mjs, keepScript), which enters no page it was not made for.
//
//   node --test tests/check_all_measures.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { appendFileSync, cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
mkdirSync(path.join(ROOT, "out"), { recursive: true });
const HOME = mkdtempSync(path.join(ROOT, "out", ".check-all-measures-"));
test.after(() => rmSync(HOME, { recursive: true, force: true }));

// A made-up scenario: one measure of a time against its bound (its value beside others and alone given by the
// scenario), a check that holds it, and a check that fails where MADE_FAIL is set. Each run is counted in a file.
const TOOL = path.join(HOME, "made_scenario.mjs");
writeFileSync(TOOL, [
  `import { appendFileSync } from "node:fs";`,
  `import { within } from ${JSON.stringify(pathToFileURL(path.join(ROOT, "tools", "lib", "measures.mjs")).href)};`,
  "const beside = process.env.CELLS_MEASURES === \"beside\";",
  "appendFileSync(process.env.MADE_RUNS, `${process.env.MADE_NAME} ${beside ? \"beside\" : \"alone\"}\\n`);",
  "const value = Number(beside ? process.env.MADE_BESIDE : process.env.MADE_ALONE);",
  "const results = [];",
  "const check = (name, ok) => { results.push(Boolean(ok)); console.log(`${ok ? \"pass\" : \"FAIL\"}  ${name}`); };",
  "check(\"a count that is pass or fail everywhere\", !process.env.MADE_FAIL);",
  "check(\"a frame leaves room at 60 frames a second\", within(\"a frame's work\", value, 8));",
  "console.log(`${results.filter(Boolean).length} of ${results.length} checks passed`);",
  "process.exit(results.every(Boolean) ? 0 : 1);",
  "",
].join("\n"));
// Two more: one that finds nothing at hand and counts no check, and one that passes over a part of its work.
const BARE = path.join(HOME, "bare_scenario.mjs");
writeFileSync(BARE, "console.log(`note  the runs are not on this machine: ${process.env.MADE_PART}`);\nconsole.log(`${process.env.MADE_CHECKS} of ${process.env.MADE_CHECKS} checks passed`);\n");
const bare = (name, part, checks) => ({ name, tool: BARE, env: { MADE_PART: part, MADE_CHECKS: String(checks) }, minutes: 1 });
const RUNS = path.join(HOME, "runs.txt");
const made = (name, beside, alone, more = {}) => ({ name, tool: TOOL, env: { MADE_NAME: name, MADE_RUNS: RUNS, MADE_BESIDE: String(beside), MADE_ALONE: String(alone), ...more.env }, minutes: 1, ...(more.alone ? { alone: true } : {}) });
const SUITE = [
  made("within-beside", 3, 3),
  made("over-beside-within-alone", 12, 3),
  made("over-beside-over-alone", 12, 12),
  made("fails-beside", 12, 3, { env: { MADE_FAIL: "1" } }),
  made("alone-class-over", 12, 12, { alone: true }),
  bare("nothing-at-hand", "the check is skipped", 0),
  bare("part-at-hand", "its part is skipped", 2),
];
writeFileSync(path.join(HOME, "suite.json"), JSON.stringify(SUITE));
const OUT = path.join(HOME, "out");
const env = { ...process.env, CELLS_BROWSER_CPU: "any", CELLS_BROWSER_SLOTS: "4" };
delete env.CELLS_MEASURES;
const ran = spawnSync(process.execPath, [path.join(ROOT, "tools", "check_all.mjs"), "--suite", path.join(HOME, "suite.json"), "--jobs", "3", "--out", OUT], { cwd: ROOT, env, encoding: "utf8", timeout: 120000 });
const summary = existsSync(path.join(OUT, "summary.json")) ? JSON.parse(readFileSync(path.join(OUT, "summary.json"), "utf8")) : null;
const runsOf = (name) => (existsSync(RUNS) ? readFileSync(RUNS, "utf8").trim().split("\n").filter((line) => line.split(" ")[0] === name).map((line) => line.split(" ")[1]) : []);
const result = (name) => summary.scenarios.find((item) => item.name === name);
const ok = (item) => item.exit === 0 && item.checks !== null && item.passed === item.checks;

test("the runner ran the made-up suite and wrote its summary, ending in failure where a scenario failed", () => {
  assert.ok(summary, ran.stdout + ran.stderr);
  assert.equal(ran.status, 1, ran.stdout + ran.stderr);
  assert.match(ran.stdout, /^7 scenarios on /m, ran.stdout);
  assert.equal(summary.scenarios.length, 7);
});

test("within its bound beside others, a scenario passes there and is not run again", () => {
  assert.deepEqual(runsOf("within-beside"), ["beside"]);
  const item = result("within-beside");
  assert.ok(ok(item), JSON.stringify(item));
  assert.ok(!summary.sent_alone.some((sent) => sent.name === "within-beside"));
  assert.deepEqual(item.measures.map((one) => [one.name, one.value, one.bound, one.within]), [["a frame's work", 3, 8, true]], "its measure is in the summary");
});

test("over its bound beside others, a scenario is run again alone, and passes or fails by what it measures alone", () => {
  assert.deepEqual(runsOf("over-beside-within-alone"), ["beside", "alone"]);
  assert.deepEqual(runsOf("over-beside-over-alone"), ["beside", "alone"]);
  const good = result("over-beside-within-alone"), bad = result("over-beside-over-alone");
  assert.ok(ok(good), JSON.stringify(good));
  assert.ok(!ok(bad), JSON.stringify(bad));
  assert.ok(summary.failed.includes("over-beside-over-alone") && !summary.failed.includes("over-beside-within-alone"));
  // The summary says which were sent there, with each measure's value both times.
  const sent = Object.fromEntries(summary.sent_alone.map((item) => [item.name, item]));
  assert.deepEqual(Object.keys(sent).sort(), ["over-beside-over-alone", "over-beside-within-alone"]);
  assert.deepEqual(sent["over-beside-within-alone"].measures.map((one) => [one.name, one.beside, one.alone, one.bound]), [["a frame's work", 12, 3, 8]]);
  assert.deepEqual(sent["over-beside-over-alone"].measures.map((one) => [one.name, one.beside, one.alone, one.bound]), [["a frame's work", 12, 12, 8]]);
  assert.equal(sent["over-beside-within-alone"].passed, true);
  assert.equal(sent["over-beside-over-alone"].passed, false);
  // Alone, after the others: every run alone was started once every run beside others had ended.
  assert.match(ran.stdout, /run again alone, after the others/);
  const order = readFileSync(RUNS, "utf8").trim().split("\n").map((line) => line.split(" ")[1]);
  assert.ok(order.lastIndexOf("beside") < order.indexOf("alone"), order.join(","));
});

test("a scenario that fails a check beside others stays failed, and is not run again", () => {
  assert.deepEqual(runsOf("fails-beside"), ["beside"]);
  assert.ok(!ok(result("fails-beside")));
  assert.ok(summary.failed.includes("fails-beside"));
  assert.ok(!summary.sent_alone.some((sent) => sent.name === "fails-beside"));
});

test("a scenario of the alone class is judged on its first run, alone, as before", () => {
  assert.deepEqual(runsOf("alone-class-over"), ["alone"]);
  assert.ok(!ok(result("alone-class-over")));
  assert.deepEqual(summary.alone.filter((name) => name === "alone-class-over"), ["alone-class-over"]);
  assert.ok(!summary.sent_alone.some((sent) => sent.name === "alone-class-over"));
});

// On a small tree of its own, with what the page's script is made of. About five seconds: each page that does not take the
// kept script bundles its own.
test("a run that is asked to stop ends what it started and writes the results it has; the scenario it stopped has none", async () => {
  const LONG = path.join(HOME, "long_scenario.mjs"), at = path.join(HOME, "stopped");
  writeFileSync(LONG, 'import { writeFileSync } from "node:fs";\nwriteFileSync(process.env.MADE_PID, String(process.pid));\nsetTimeout(() => {}, 60000);\n');
  writeFileSync(path.join(HOME, "long.json"), JSON.stringify([bare("short", "its part is skipped", 2), { name: "long", tool: LONG, env: { MADE_PID: path.join(HOME, "pid") }, minutes: 1 }]));
  const run = spawn(process.execPath, [path.join(ROOT, "tools", "check_all.mjs"), "--suite", path.join(HOME, "long.json"), "--jobs", "2", "--out", at], { cwd: ROOT, env, stdio: ["ignore", "pipe", "ignore"] });
  const over = new Promise((done) => run.on("close", done));
  let said = "";
  run.stdout.on("data", (chunk) => (said += chunk));
  while (!(/pass  short/.test(said) && existsSync(path.join(HOME, "pid")))) await new Promise((done) => setTimeout(done, 50));
  run.kill("SIGTERM");
  assert.equal(await over, 130);
  const left = JSON.parse(readFileSync(path.join(at, "summary.json"), "utf8"));
  assert.deepEqual([left.stopped, left.scenarios.map((one) => one.name), left.checks], [true, ["short"], { passed: 2, of: 2 }]);
  assert.throws(() => process.kill(Number(readFileSync(path.join(HOME, "pid"), "utf8")), 0), /ESRCH/);
});

test("a run's kept script gives the same page byte for byte, and one of other sources, or for another page, enters none", async () => {
  const tree = path.join(HOME, "tree"), main = path.join(tree, "src", "main.js"), file = path.join(HOME, "kept.json"), MARK = "\n// the kept one";
  const was = [process.env.CELLS_PAGE_KEPT, process.env.CELLS_PAGE_SCRIPT];
  const set = (kept, as) => [["CELLS_PAGE_KEPT", kept], ["CELLS_PAGE_SCRIPT", as]].forEach(([name, value]) => (value === undefined ? delete process.env[name] : (process.env[name] = value)));
  for (const part of ["src", "tools/lib", "data/parts", "data/species", "data/layers", "data/origin", "package.json"]) cpSync(path.join(ROOT, part), path.join(tree, part), { recursive: true });
  symlinkSync(path.join(ROOT, "node_modules"), path.join(tree, "node_modules"));
  const { buildPage, keepScript, THREE_CDN, THREE_LOCAL } = await import(pathToFileURL(path.join(tree, "tools", "lib", "build_page.mjs")).href);
  const page = (three = THREE_LOCAL) => buildPage({ three, preparedScene: { scene: {}, files: [] }, runsDir: HOME, cardsPath: HOME, lawsPath: null, lawPortPath: null, cataloguePath: null, aboutPath: null });
  try {
    set();
    const plain = await page(), source = readFileSync(main, "utf8");
    assert.equal(await keepScript(file), true);
    set(file);
    assert.equal(await page(), plain, "the same page, byte for byte");
    const kept = JSON.parse(readFileSync(file, "utf8"));
    writeFileSync(file, JSON.stringify({ ...kept, script: kept.script + MARK }));
    assert.ok((await page()).includes(MARK), "and the kept script is what stands in it");
    assert.ok(!(await page(THREE_CDN)).includes(MARK), "planted: a page that asks for another three.js");
    set(file, "served");
    assert.ok(!(await page()).includes(MARK), "planted: a page with its script as the site's visitors get it");
    set(file);
    const making = keepScript(path.join(HOME, "late.json"));
    appendFileSync(main, "\nglobalThis.otherSource = true;\n");
    assert.equal(await making, false, "planted: a source changed while the script was made: none is kept");
    const changed = await page();
    assert.ok(!changed.includes(MARK) && changed.includes("otherSource"), "planted: a source changed since the script was kept");
    assert.equal(await keepScript(file), true);
    assert.ok((await page()).includes("otherSource"));
    writeFileSync(main, source);
    assert.equal(await page(), plain, "planted: a script kept from other sources than the tree's own");
  } finally {
    set(...was);
  }
});

// The browser check's spatial scenario in parts (tools/lib/spatial_parts.mjs; tools/check_spatial.mjs; 12 December 2026):
// every section of the check in exactly one part, the check naming its sections as the parts know them; and the parts'
// rows held against the whole's at a known head (tools/references/spatial_rows.json, 675 rows at dcd728f08), none twice and
// none lost, with a row dropped from every part, and a row said by a second part, planted. Nothing is run in a browser:
// about a second (the runner is asked for its list).
test("the spatial check in parts: every section in exactly one part, and the parts' rows the whole's, none twice and none lost (planted: a row dropped from every part, a row said twice, a section in no part or in two)", async () => {
  const { PARTS, SECTIONS, partsFaults, rowsAccount, rowsOf, expectedRows, CLOSING } = await import(pathToFileURL(path.join(ROOT, "tools", "lib", "spatial_parts.mjs")).href);
  // The sections the check names, in its order: section(name), and sizesOf(name) for a module's rows at 32 and at 256.
  const source = readFileSync(path.join(ROOT, "tools", "check_spatial.mjs"), "utf8");
  const body = source.slice(source.indexOf("\ntry {"), source.indexOf("\n} catch (error) {"));
  const named = [...body.matchAll(/\b(section|sizesOf)\("([a-z-]+)"\)/g)].flatMap(([, kind, name]) => (kind === "sizesOf" ? [name, `${name}-256`] : [name]));
  assert.deepEqual(partsFaults(PARTS, [...new Set(named)]), []);
  assert.equal(new Set(named).size, SECTIONS.length);
  // Planted: a section dropped from its part; a section in two parts; a check that names a section of its own.
  const dropped = { ...PARTS, grids: PARTS.grids.filter((one) => one !== "fetches") };
  assert.ok(partsFaults(dropped).some((fault) => fault.includes("fetches is in no part")));
  assert.ok(partsFaults({ ...PARTS, many: [...PARTS.many, "speed"] }).some((fault) => fault.includes("speed is in two parts")));
  assert.ok(partsFaults(PARTS, [...SECTIONS, "extra"]).length > 0);
  // The rows: the reference's own, each part's as its log would say them, account for every row once.
  const reference = JSON.parse(readFileSync(path.join(ROOT, "tools", "references", "spatial_rows.json"), "utf8"));
  assert.equal(reference.rows.length, 675);
  // And the rows as they stand now: each change since dcd728f08 said, row by row, with why (renamed, added).
  const rows = expectedRows(reference), changes = reference.since ?? [];
  assert.equal(rows.length, 675 + changes.filter((one) => one.added).length - changes.filter((one) => one.removed).length);
  assert.ok(changes.every((one) => typeof one.why === "string" && one.why.length > 0));
  const byPart = Object.fromEntries(Object.keys(PARTS).map((part) => [part, [...rows.filter(([one]) => one === part).map(([, row]) => row), ...CLOSING.slice(0, 2)]]));
  assert.deepEqual(new Set(reference.rows.map(([part]) => part)), new Set([...Object.keys(PARTS), "*"]));
  const held = rowsAccount(reference, byPart);
  assert.deepEqual([held.lost, held.twice, held.new, held.notRun], [[], [], [], ["*"]]);
  assert.equal(Object.values(held.counts).reduce((sum, [said]) => sum + said, 0), rows.length - 2);
  // A renamed row's old words, said by its part, are new and its new words lost: the change said in `since` is what holds.
  const renamed = changes.find((one) => one.renamed).renamed;
  const unsaid = rowsAccount({ ...reference, since: [] }, byPart);
  assert.ok(unsaid.lost.some(([, row]) => row === renamed[1]) && unsaid.new.some(([, row]) => row === renamed[2]));
  // Planted: a row of every part dropped is found lost, once in each part; a row of one part said again by another is
  // found twice; a row the reference has not is said as new (no fault: a row added since).
  const less = Object.fromEntries(Object.entries(byPart).map(([part, rows]) => [part, rows.filter((row, k) => k !== rows.length - 3)]));
  const lost = rowsAccount(reference, less).lost;
  assert.deepEqual(lost.map(([part]) => part).sort(), Object.keys(PARTS).sort());
  const again = rowsAccount(reference, { ...byPart, pages: [...byPart.pages, byPart.charts[0]] });
  assert.deepEqual(again.twice, [byPart.charts[0]]);
  assert.deepEqual(rowsAccount(reference, { ...byPart, pages: [...byPart.pages, "a row added since"] }).new, [["pages", "a row added since"]]);
  // The rows a log says: each row's own words, its detail left off.
  assert.deepEqual(rowsOf("pass  a row  (its detail)\nFAIL  another  ([1, 2])\n  a note\npass  a row (said so) of its own\n3 of 3 checks passed"), ["a row", "another", "a row (said so) of its own"]);
  // The whole browser check runs every part as its own scenario, all under --only '^spatial'.
  const listed = spawnSync(process.execPath, [path.join(ROOT, "tools", "check_all.mjs"), "--list", "--only", "^spatial", "--out", path.join(HOME, "listed")], { encoding: "utf8" });
  assert.equal(listed.status, 0, listed.stderr);
  assert.deepEqual(listed.stdout.trim().split("\n").map((line) => line.split(/\s+/)[0]), Object.keys(PARTS).map((part) => `spatial-${part}`));
});

test("a scenario that checked nothing is no pass, and one that passed over a part of its work says so", () => {
  assert.deepEqual(summary.skipped, ["nothing-at-hand"]);
  assert.equal(summary.passed, 3, "within-beside, over-beside-within-alone and part-at-hand");
  assert.match(ran.stdout, /^skip  nothing-at-hand: the runs are not on this machine: the check is skipped/m, ran.stdout);
  assert.match(ran.stdout, /^pass  part-at-hand: 2 of 2.*\n      passed over: the runs are not on this machine: its part is skipped$/m, ran.stdout);
  assert.deepEqual(result("part-at-hand").passed_over, ["the runs are not on this machine: its part is skipped"]);
});
