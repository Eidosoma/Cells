// The release command (tools/release.mjs): what it refuses before anything moves, and how a browser run gives way. The steps
// themselves are the staging's and the site check's, which have tests of their own; the whole way was rehearsed on 2 January 2027.

import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import { onCard, settingsFrom } from "../tools/lib/release_run.mjs";
import { candidateOf, checkOf, headOf } from "../tools/lib/release_site.mjs";
import { CHECK_FORMAT, sha256Of } from "../tools/lib/site_passed.mjs";

const TOOL = fileURLToPath(new URL("../tools/release.mjs", import.meta.url)), EXAMPLE = fileURLToPath(new URL("../tools/release.settings.example.json", import.meta.url));
const HOME = await mkdtemp(path.join(tmpdir(), "release-"));
after(() => rm(HOME, { recursive: true, force: true }));
const json = (file, value) => writeFile(file, JSON.stringify(value));
const refused = (why) => (error) => error.refused && why.test(error.message);

// A repository of two commits with a bare remote, and a site that holds v8 public and v9 staged.
const at = (name) => path.join(HOME, name), git = (...words) => execFileSync("git", ["-C", at("repository"), "-c", "user.name=t", "-c", "user.email=t@example.org", ...words], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim();
for (const name of ["repository/visualizer", "site/r/v8", "site/r/v9", "modules", "runs", "work"]) await mkdir(at(name), { recursive: true });
execFileSync("git", ["init", "--quiet", "--bare", at("remote")]);
git("init", "--quiet", "--initial-branch", "main");
await json(at("repository/visualizer/artifacts.json"), { artifacts: { site: { versions: [{ id: "v7" }] } } });
git("add", "visualizer/artifacts.json");
git("commit", "--quiet", "-m", "one");
git("branch", "before");
git("commit", "--quiet", "--allow-empty", "-m", "two");
git("tag", "viewer-v6");
git("remote", "add", "origin", at("remote"));
const settings = { ...JSON.parse(await readFile(EXAMPLE, "utf8")), repository: at("repository"), site: at("site"), work: at("work"), node_modules: at("modules"), runs: at("runs"), limits: [] };
const SETTINGS = at("settings.json");
await json(SETTINGS, settings);
const names = (id) => `<script type="application/json" id="cells-host">{"release": "${id}"}</script>`;
await writeFile(at("site/index.html"), names("v8"));
const tool = (...words) => spawnSync(process.execPath, [TOOL, ...words], { encoding: "utf8", env: { ...process.env, CELLS_RELEASE_SETTINGS: SETTINGS } });

test("the settings are the example's, each of them and none more, and the example names no machine", async () => {
  assert.deepEqual(settingsFrom(SETTINGS, EXAMPLE), settings);
  const given = async (change) => (await json(at("odd.json"), { ...settings, ...change }), () => settingsFrom(at("odd.json"), EXAMPLE));
  assert.throws(await given({ site: undefined }), refused(/nothing fit under site/));
  assert.throws(await given({ card: { reserved: "x", load: 1 } }), refused(/card\.quiet_seconds/));
  assert.throws(await given({ sight: "x" }), refused(/sight, which nothing reads/));
  assert.throws(await given({ site: at("nowhere") }), refused(/site is not there/));
  assert.throws(() => settingsFrom(undefined, EXAMPLE), refused(/names no file/));
  assert.ok(!/"\/(?!path\/)/.test(await readFile(EXAMPLE, "utf8")));
});

test("an id is used once, and its commit is asked of Git", async () => {
  await assert.rejects(headOf(settings, "v8", "main"), refused(/stands in the site/));
  await assert.rejects(headOf(settings, "v7", "main"), refused(/on record/));
  await assert.rejects(headOf(settings, "v6", "main"), refused(/its tag is there/));
  await assert.rejects(headOf(settings, "v7-c3", "main"), refused(/v7 was used before/));
  await assert.rejects(headOf(settings, "v10-c1", git("rev-parse", "HEAD").slice(0, 12)), refused(/typed by hand/));
  assert.ok(!existsSync(at("work/v8")) && !existsSync(at("work/v10-c1")), "nothing is left of a refused id");
  const head = await headOf(settings, "v10-c1", "main");
  assert.equal(head.commit, git("rev-parse", "main"));
  await assert.rejects(headOf(settings, "v10-c1", "before"), refused(/another commit takes another id/));
  assert.equal((await headOf(settings, "v10-c1")).commit, head.commit);
});

test("a release is public only with the owner's day, its own check and the pointer where it was", async () => {
  const release = Buffer.from(JSON.stringify({ viewer: {} })), day = "2027-01-05", later = "2999-01-01";
  await writeFile(at("site/r/v9/release.json"), release);
  await mkdir(at("work/v9/site-check"), { recursive: true });
  await json(at("work/v9/head.json"), { id: "v9", commit: git("rev-parse", "main") });
  const publish = (why, ...words) => {
    const { status, stderr } = tool("publish", "v9", ...words);
    assert.ok(status === 2 && why.test(stderr), `${why}: ${stderr}`);
  };
  const say = ["--what", "a line"];
  publish(/not staged/, "--agreed", day, ...say);
  await json(at("work/v9/ready.json"), { id: "v9", commit: git("rev-parse", "main"), candidate: "v9-c1", pointer: "v8", seen: "v9", since: day });
  publish(/the day the owner agreed/, ...say);
  publish(/no agreement to this release/, "--agreed", "2027-01-04", ...say);
  publish(/still to come/, "--agreed", later, ...say);
  const today = new Date().toISOString().slice(0, 10);
  await json(at("work/v9/ready.json"), { id: "v9", commit: git("rev-parse", "main"), candidate: "v9-c1", pointer: "v8", seen: "v9", since: today });
  publish(/what the release brings/, "--agreed", today);
  publish(/no path of a machine/, "--agreed", today, "--what", `from /${"home"}/someone`);
  publish(/no check that it passed/, "--agreed", today, ...say);

  const record = { format: CHECK_FORMAT, release: "v9", release_sha256: sha256Of(release), whole: true, ended: true, rows: [{ name: "one", ok: true }] }, write = (change) => json(at("work/v9/site-check/site-check.json"), { ...record, ...change });
  for (const change of [{ rows: [{ name: "one", ok: false }] }, { ended: false }, { rows: [] }, { release_sha256: "0" }, { release: "v8" }]) {
    await write(change);
    assert.equal(await checkOf(settings, "v9"), null, JSON.stringify(change));
  }
  await write({});
  assert.ok(await checkOf(settings, "v9"));
  await writeFile(at("site/index.html"), names("v5"));
  publish(/the pointer names v5, and not v8/, "--agreed", today, ...say);
  await writeFile(at("site/index.html"), names("v8"));
  git("remote", "set-url", "origin", at("gone"));
  publish(/does not answer: the tag could not be pushed/, "--agreed", today, ...say);
  git("remote", "set-url", "origin", at("remote"));
  git("push", "--quiet", "origin", "main:refs/tags/viewer-v9");
  publish(/the remote has a tag viewer-v9 already/, "--agreed", today, ...say);
  assert.equal(await readFile(at("site/index.html"), "utf8"), names("v8"), "and the page a visitor gets is as it was");
  assert.match(tool("back").stderr, /no release on record here that v8 took the place of/);
});

test("the newest candidate with a whole check of its own stands for the release", async () => {
  const release = Buffer.from("{}");
  for (const [id, whole, good] of [["v11-c2", true, true], ["v11-c10", true, true], ["v11-c11", false, true], ["v11-c12", true, false], ["v1-c12", true, true]]) {
    await mkdir(at(`site/r/${id}`), { recursive: true });
    await writeFile(at(`site/r/${id}/release.json`), release);
    await mkdir(at(`work/${id}/site-check`), { recursive: true });
    await json(at(`work/${id}/site-check/site-check.json`), { format: CHECK_FORMAT, release: id, release_sha256: sha256Of(release), whole, ended: true, rows: [{ name: "one", ok: true }] });
    await json(at(`work/${id}/results.json`), { good });
  }
  assert.equal(await candidateOf(settings, "v11"), "v11-c10");
  assert.equal(await candidateOf(settings, "v12"), null);

  // And main's viewer must be that candidate's: another was never tested. The id stays free.
  await json(at("work/v11-c10/head.json"), { id: "v11-c10", commit: git("rev-parse", "main") });
  await writeFile(at("repository/visualizer/other"), "");
  git("add", "visualizer/other");
  git("commit", "--quiet", "-m", "three");
  git("push", "--quiet", "origin", "main");
  assert.match(tool("stage", "v11").stderr, /main is not v11-c10's.*check v11-c11 origin\/main/);
  assert.ok(!existsSync(at("work/v11")));
});

test("a browser run gives way to another's work on the card, and is not a result", async () => {
  const calm = { ...settings, card: { reserved: at("reserved"), quiet_seconds: 0, load: 1e6 } }, profiles = at("profiles");
  const go = (answers, command) => onCard(calm, [process.execPath, "-e", command], { cwd: HOME, env: { CELLS_BROWSER_PROFILE_HOME: profiles }, log: at("run.log") }, { others: () => answers.shift() ?? [], step: 200, say: () => {} });
  const ended = await go([], "process.exit(3)");
  assert.deepEqual([ended.code, ended.gave], [3, false]);
  const gave = await go([["7, other"], ["7, other"]], "process.on('SIGTERM', () => process.exit(130)); setTimeout(() => {}, 60000); console.log('up')");
  assert.ok(gave.gave && gave.seconds < 30);
  const passing = await go([["7, other"], []], "setTimeout(() => process.exit(0), 1500)");
  assert.deepEqual([passing.code, passing.gave], [0, false], "one look at another's work, gone at the next, stops nothing");
});
