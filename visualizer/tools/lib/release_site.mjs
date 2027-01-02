// What a release does to the site's folder, its tag and its record (tools/release.mjs). Each step asks the folder what
// is true and holds afterwards that nothing moved but what it was to move.
//
// An id is used once: a candidate's (v78-c1) and a release's (v78) alike. The commit of an id is asked of Git once, kept in
// the id's folder (WORK/<id>/head.json) and read from there by every later step: a commit typed by hand is refused.

import { existsSync } from "node:fs";
import { copyFile, lstat, mkdir, readFile, readdir, rm, symlink, unlink, writeFile } from "node:fs/promises";
import path from "node:path";
import { UNLISTED_POINTER, movePointerTo } from "../stage_site.mjs";
import { CHECK_FORMAT, sha256Of } from "./site_passed.mjs";
import { browserEnv, git, onCard, readJson, refuse, run } from "./release_run.mjs";

export const CANDIDATE = /^(v\d+)-c\d+$/, RELEASE = /^v\d+$/;
export const workOf = (settings, id) => path.join(settings.work, id);
const folderOf = (settings, id) => path.join(settings.site, "r", id);
export const releaseOf = (settings, id) => readJson(path.join(folderOf(settings, id), "release.json"));
const writeJson = (file, value) => writeFile(file, `${JSON.stringify(value, null, 1)}\n`);

/** The release a pointer of the site names, or null. */
export async function pointerOf(settings, name = "index.html") {
  const block = /<script type="application\/json" id="cells-host">([\s\S]*?)<\/script>/.exec(await readFile(path.join(settings.site, name), "utf8").catch(() => ""))?.[1];
  return block ? JSON.parse(block).release ?? null : null;
}

/**
 * The id's commit and its clean tree. An id that was used before keeps its commit; a new one takes that of `branch`, or of
 * `otherwise` where no branch is given, as Git knows it now. The tree is a worktree of the settings' repository, with the
 * machine's node_modules and run files linked in.
 */
export async function headOf(settings, id, branch, otherwise) {
  const work = workOf(settings, id), file = path.join(work, "head.json"), { repository } = settings;
  if (/^[0-9a-f]{7,40}$/.test(branch ?? "")) refuse(`${branch} looks like a commit typed by hand: give a branch or a tag`);
  let head = await readJson(file);
  const revision = branch ?? (head ? head.commit : otherwise);
  const commit = git(repository, ["rev-parse", "--verify", `${revision}^{commit}`], { may: true }) ?? refuse(`Git knows no ${revision}`);
  if (head && head.commit !== commit) refuse(`${id} is of ${head.commit.slice(0, 12)}, and ${branch} is ${commit.slice(0, 12)}: another commit takes another id`);
  if (!head) {
    for (const one of new Set([id, CANDIDATE.exec(id)?.[1] ?? id])) { // a candidate's own, and that of the release it is for
      const used = existsSync(folderOf(settings, one)) ? "it stands in the site's r/" : git(repository, ["rev-parse", "-q", "--verify", `refs/tags/viewer-${one}`], { may: true }) ? "its tag is there" : (await recordOf(settings)).site.versions.some((version) => version.id === one) ? "it is on record in artifacts.json" : null;
      if (used) refuse(`${one} was used before (${used}): an id is used once`);
    }
    await mkdir(work, { recursive: true });
    head = { id, commit, of: revision, began: new Date().toISOString() };
    await writeJson(file, head);
  }
  const tree = await treeAt(settings, path.join(work, "tree"), commit);
  return { ...head, work, tree, profiles: path.join(work, "profiles") };
}

/** A worktree of the repository at a commit, made where none stands; its viewer's folder. */
export async function treeAt(settings, at, commit) {
  if (!existsSync(at)) git(settings.repository, ["worktree", "add", "--quiet", "--detach", at, commit]);
  if (git(at, ["rev-parse", "HEAD"]) !== commit) refuse(`the tree at ${at} is not at ${commit.slice(0, 12)}`);
  const viewer = path.join(at, "visualizer");
  await mkdir(path.join(viewer, "out"), { recursive: true });
  for (const [name, target] of [["node_modules", settings.node_modules], [path.join("out", "runs"), settings.runs]]) if (!existsSync(path.join(viewer, name))) await symlink(target, path.join(viewer, name));
  return viewer;
}

/** A worktree taken away again, its links first, so that nothing is removed through them. */
export async function dropTree(settings, at) {
  if (!existsSync(at)) return;
  for (const name of ["node_modules", path.join("out", "runs")]) await unlink(path.join(at, "visualizer", name)).catch(() => null);
  git(settings.repository, ["worktree", "remove", "--force", at]);
}

/** Every file of the site's folder: its size, its time and its place on the disk; those of the root with their bytes' hash. */
async function standing(site) {
  const found = new Map();
  const walk = async (folder, prefix) => {
    for (const entry of await readdir(folder, { withFileTypes: true })) {
      const name = `${prefix}${entry.name}`, at = path.join(folder, entry.name);
      if (entry.isDirectory()) await walk(at, `${name}/`);
      else {
        const { size, mtimeMs, ino } = await lstat(at);
        found.set(name, `${size} ${mtimeMs} ${ino}${prefix === "" ? ` ${sha256Of(await readFile(at))}` : ""}`);
      }
    }
  };
  await walk(site, "");
  return found;
}
/** What changed in the site's folder since `before` and was not to change: everything that stood stands, and what is new is the release's or the store's. */
async function movedSince(settings, id, before) {
  const now = await standing(settings.site);
  return [...[...before].filter(([name, one]) => now.get(name) !== one).map(([name]) => `${name} changed`), ...[...now.keys()].filter((name) => !before.has(name) && !name.startsWith(`r/${id}/`) && !name.startsWith("r/store/")).map((name) => `${name} is new`)];
}

/** The release SITE/r/<id>/ made from the head's tree and nothing else of the site touched: the page exported, its packages made, both staged. */
export async function stageHead(settings, head) {
  const { id, tree, work } = head, folder = path.join(work, "staging"), { cache, site } = settings;
  const stands = await releaseOf(settings, id);
  if (stands) return stands.viewer.commit === head.commit ? undefined : refuse(`${id} stands in the site's r/ and is of ${stands.viewer.commit?.slice(0, 12)}`);
  const before = await standing(site), node = process.execPath, step = (name, command) => run(settings, name, command, { cwd: tree, folder });
  const staged = path.join(folder, `publish-${id}`), packages = path.join(folder, "packages");
  await step("export", [node, "tools/export_page.mjs", "--runs", settings.runs]);
  await step("publish-folder", ["python3", "-I", "tools/stage_publish.py", "--new", staged]);
  if (!existsSync(packages)) await step("packages", [node, "tools/make_site_packages.mjs", "--out", packages, "--cache", path.join(cache, "packages")]);
  await step("release", [node, "tools/stage_site.mjs", "--staged", staged, "--site", site, "--id", id, "--compress", "--compress-cache", path.join(cache, "compressed"), "--bodies", path.join(cache, "bodies"), "--files", "out/cells-architecture.files.json", "--packages", packages]);
  const moved = await movedSince(settings, id, before);
  if (moved.length) throw new Error(`the staging of ${id} touched what it was not to touch: ${moved.slice(0, 5).join(", ")}`);
  for (const one of [staged, packages]) await rm(one, { recursive: true }); // 430 MB that the site's folder holds now; the logs stay
}

/** The site's check of a release that stands, with a passed candidate's record where there is one; what the check wrote. */
export async function checkSite(settings, head, { passed = null, say } = {}) {
  const { id, tree, work, profiles } = head, out = path.join(work, "site-check"), before = await standing(settings.site);
  await mkdir(out, { recursive: true });
  const command = [process.execPath, "tools/check_site.mjs", "--site", settings.site, "--id", id, "--out", out, ...(passed ? ["--passed", passed] : [])];
  let result;
  do result = await onCard(settings, command, { cwd: tree, env: browserEnv(tree, profiles), log: path.join(out, "site-check.log") }, { say });
  while (result.gave);
  const moved = await movedSince(settings, id, before);
  if (moved.length) throw new Error(`the site's check of ${id} touched the site: ${moved.slice(0, 5).join(", ")}`);
  const record = await readJson(path.join(out, "site-check.json"));
  if (!record) throw new Error(`the site's check of ${id} wrote no record (it ended with ${result.code}): ${path.join(out, "site-check.log")}`);
  return record;
}

/** The release's views photographed beside those of the release the pointer names, for the eye (tools/check_pictures.mjs): as a part says it. */
export async function picturesBeside(settings, { id, tree, work, profiles }, say) {
  const beside = await pointerOf(settings), out = path.join(work, "pictures");
  if (!beside) return { ok: true, says: "none: no release is public yet to lay them beside", faults: [], passed_over: [], twice: [] };
  await mkdir(out, { recursive: true });
  const log = path.join(out, "pictures.log");
  let result;
  do {
    await writeFile(log, "");
    result = await onCard(settings, [process.execPath, "tools/check_pictures.mjs", "--site", settings.site, "--id", id, "--beside", beside, "--out", out], { cwd: tree, env: browserEnv(tree, profiles), log }, { say });
  } while (result.gave);
  const lines = (await readFile(log, "utf8")).trim().split("\n");
  return { ok: result.code === 0, says: `beside ${beside}: ${lines.at(-1)}`, faults: lines.filter((line) => line.startsWith("FAIL")).map((line) => line.slice(6)), passed_over: [], twice: [] };
}

/** The record of a check that holds for the release as it stands now: run to its end, no row failed, of this very release.json; else null. */
export async function checkOf(settings, id) {
  const record = await readJson(path.join(workOf(settings, id), "site-check", "site-check.json"));
  const stands = await readFile(path.join(folderOf(settings, id), "release.json")).catch(() => null);
  return record?.format === CHECK_FORMAT && record.release === id && record.ended && record.rows.length && record.rows.every((row) => row.ok) && stands && sha256Of(stands) === record.release_sha256 ? record : null;
}

/** The newest candidate of a release that was found good in everything, by the site's whole check too, and stands as it was checked. */
export async function candidateOf(settings, id) {
  const found = (await readdir(settings.work).catch(() => [])).filter((name) => CANDIDATE.exec(name)?.[1] === id).sort((a, b) => b.localeCompare(a, "en", { numeric: true }));
  for (const name of found) if ((await readJson(path.join(workOf(settings, name), "results.json")))?.good && (await checkOf(settings, name))?.whole) return name;
  return null;
}

/** The pointer moved to a release that stands: the files of the root kept first (`kept`), the unlisted page's pointer held to be as it was. */
export async function movePointer(settings, id, kept, say) {
  const { site } = settings, unlisted = () => readFile(path.join(site, UNLISTED_POINTER)).then(sha256Of, () => null);
  await mkdir(kept, { recursive: true });
  for (const entry of await readdir(site, { withFileTypes: true })) if (entry.isFile()) await copyFile(path.join(site, entry.name), path.join(kept, entry.name));
  const before = await unlisted();
  await movePointerTo({ site, id, log: (line) => say(`  ${line}`) });
  if ((await unlisted()) !== before) throw new Error("the unlisted page's pointer changed");
  if (!(await readFile(path.join(site, "index.html"))).equals(await readFile(path.join(folderOf(settings, id), "root.html")))) throw new Error(`the root page is not ${id}'s root.html`);
}

/** The public address asked whether it answers with the release (tools/check_public.mjs): its last words. */
export async function askPublic(settings, id, tree, folder) {
  await mkdir(folder, { recursive: true });
  const { log } = await run(settings, `public-${id}-${Date.now()}`, [process.execPath, "tools/check_public.mjs", "--site", settings.site, "--id", id, "--public", settings.public], { cwd: tree, env: browserEnv(tree, path.join(folder, "profiles")), folder });
  return (await readFile(log, "utf8")).trim().split("\n").at(-1);
}

// ---------------------------------------------------------------- the tag and the record
const recordFile = (settings) => path.join(settings.repository, "visualizer", "artifacts.json");
export async function recordOf(settings) {
  const whole = await readJson(recordFile(settings));
  return { whole, site: whole?.artifacts?.site ?? refuse("the repository's artifacts.json holds no record of the site") };
}
/** The record written again with one change of its site's versions; to be committed by who runs the release. */
export async function writeRecord(settings, change) {
  const { whole, site } = await recordOf(settings);
  site.versions = change(site.versions);
  await writeFile(recordFile(settings), `${JSON.stringify(whole, null, 2)}\n`);
}

/** Whether the tag is free here and at the remote: asked before anything moves, so that an unreachable remote stops a release before it is public. */
export function holdTagFree(settings, tag) {
  const { repository, remote } = settings;
  if (git(repository, ["rev-parse", "-q", "--verify", `refs/tags/${tag}`], { may: true })) refuse(`the tag ${tag} is there already`);
  const there = git(repository, ["ls-remote", "--tags", remote, `refs/tags/${tag}`], { may: true }) ?? refuse(`the remote ${remote} does not answer: the tag could not be pushed`);
  if (there) refuse(`the remote has a tag ${tag} already`);
}

/** The annotated tag on the release's commit, and that tag alone pushed. */
export function tagRelease(settings, tag, commit, message) {
  const { repository, remote } = settings;
  if (!git(repository, ["rev-parse", "-q", "--verify", `refs/tags/${tag}`], { may: true })) git(repository, ["tag", "-a", tag, commit, "-m", message]);
  if (git(repository, ["rev-parse", `${tag}^{commit}`]) !== commit) throw new Error(`the tag ${tag} is on another commit`);
  git(repository, ["push", "--quiet", remote, `refs/tags/${tag}`]);
}
