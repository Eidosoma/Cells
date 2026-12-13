// The play packages of the spatial replay that the site carries (docs/HOSTING_AND_API.md, section 11): the tracked list
// that names them (data/site/packages.json), the step that makes them with the packager (makeSitePackages, the command
// tools/make_site_packages.mjs), and what the site's staging holds of a folder of them before it carries them into a
// release (sitePackages, called by tools/stage_site.mjs --packages).
//
// A package enters a release by the list, never by standing in a folder. Each is the packager's own play package, made
// from the checkout (a source package in the tree, a fixture by the fixtures' maker's name, or the one source package a
// tool of the checkout writes, `{ "maker": "tools/<name>.py" }`), with nothing computed and nothing filled in here. An
// entry may say `"listed": false`: its package is made, held and carried as every other, and plays by its address, but
// is listed nowhere a visitor or a reader of the site is led (the landing, llms.txt, the sitemap); release.json and the
// release's packages/index.json say it as carried and not listed. Before it is carried, each is held to:
//   - its place on the list: a folder of the packages that the list does not name, or any other entry beside them, is
//     refused by name; a package the list names that was not made is refused too;
//   - its manifest's terms (src/spatial/staging.js, stagingRefusal: marked public, a licence stated) and its level (play);
//   - the cap: PACKAGE_CAP_BYTES a package (its files' bytes, as they stand), RELEASE_PACKAGES_CAP_BYTES for all of a
//     release's packages together;
//   - the tools' validator (tools/check_replay_package.py) and the reader's whole check (src/spatial/package.js,
//     checkPackage), both of which must find it sound;
//   - its files: exactly the files the reader's whole check reads, so that a file under a package's folder that belongs
//     to no package (no reader reads it) is refused by name, and nothing is carried that the page would never fetch.

import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { copyFile, mkdir, readFile, readdir, rename, rm, stat, writeFile } from "node:fs/promises";
import path from "node:path";
import { MANIFEST_FILE } from "../../src/spatial/contract.js";
import { checkPackage } from "../../src/spatial/package.js";
import { stagingRefusal } from "../../src/spatial/staging.js";
import { ROOT } from "./build_page.mjs";
import { folderResolver } from "./package_folder.mjs";

/** The tracked list of the site's packages, and its format. */
export const PACKAGE_LIST = path.join(ROOT, "data", "site", "packages.json");
export const LIST_FORMAT = "cells.visualizer.site_packages@1";
/** The most one package may hold on the site, in bytes: 256 MiB (the round that put packages on the site, 11 December 2026; for the owner to confirm). */
export const PACKAGE_CAP_BYTES = 256 * 1024 * 1024;
/** The most all of one release's packages may hold together, in bytes: 1 GiB, four packages at the cap (the site keeps three releases, each with its own copy). */
export const RELEASE_PACKAGES_CAP_BYTES = 1024 * 1024 * 1024;
/** Where a release holds its packages, relative to its page: the address the host profile names (src/core/host.js). */
export const PACKAGES_FOLDER = "packages";
/** A package's id on the site: a folder's name, as the local server takes one (tools/serve.mjs). */
export const PACKAGE_ID = /^[A-Za-z0-9]+([._-][A-Za-z0-9]+)*$/;
const FIXTURE = /^[a-z0-9]+(-[a-z0-9]+)*$/;
const CHECKER = path.join(ROOT, "tools", "check_replay_package.py");
const PACKER = path.join(ROOT, "tools", "pack_replay.py");
const MAKER = path.join(ROOT, "tools", "make_replay_fixtures.py");
const TRACED = path.join(ROOT, "tools", "lib", "traced_run.py");
/** The form of a kept package's record in the cache of made packages (makeSitePackages, `cache`). */
export const CACHE_FORMAT = "cells.visualizer.site_package_kept@1";

/** Whether a list's entry is listed: true unless it says `"listed": false`. */
export const listedOf = (item) => item.listed !== false;

const fail = (message) => {
  throw Object.assign(new Error(message), { refused: true });
};
const sha256 = (bytes) => createHash("sha256").update(bytes).digest("hex");
const bytesOf = (n) => `${n.toLocaleString("en-US")} bytes`;

/** A source package's place in the checkout: a relative path of plain names under tests/engine-packages/, or null. */
const sourcePlace = (text) => (typeof text === "string" && /^tests\/engine-packages\/[A-Za-z0-9]+([._-][A-Za-z0-9]+)*$/.test(text) ? text : null);
/** A maker's place in the checkout: a Python tool of the viewer's directly under tools/, by a plain name, or null. */
const makerPlace = (text) => (typeof text === "string" && /^tools\/[A-Za-z0-9]+([_-][A-Za-z0-9]+)*\.py$/.test(text) ? text : null);

/**
 * The tracked list, read and held to its form: { format, packages: [{ id, from: { source } | { fixture } | { maker },
 * listed?, why }] }, each id a folder's name and given once, each from one of the three places, `listed` true or false
 * where it is given (absent: listed). Returns the list with `sha256`, its bytes' digest.
 */
export function readPackageList(file = PACKAGE_LIST) {
  let raw, list;
  try {
    raw = readFileSync(file);
    list = JSON.parse(raw.toString("utf8"));
  } catch {
    fail(`the site's list of packages (${path.relative(ROOT, file) || file}) cannot be read as JSON`);
  }
  if (list?.format !== LIST_FORMAT) fail(`the site's list of packages is not ${LIST_FORMAT}`);
  if (!Array.isArray(list.packages)) fail("the site's list of packages names no packages (a list under `packages`)");
  const seen = new Set();
  for (const [k, item] of list.packages.entries()) {
    if (!PACKAGE_ID.test(item?.id ?? "")) fail(`the list's package ${k} has no id that is a folder's name (${JSON.stringify(item?.id)})`);
    if (seen.has(item.id)) fail(`the list names ${item.id} twice`);
    seen.add(item.id);
    const from = item.from ?? {}, keys = Object.keys(from);
    if (keys.length !== 1 || !((keys[0] === "source" && sourcePlace(from.source)) || (keys[0] === "fixture" && FIXTURE.test(from.fixture ?? "")) || (keys[0] === "maker" && makerPlace(from.maker)))) fail(`the list's ${item.id} is made from neither a source package under tests/engine-packages/, a fixture by its name, nor a tool directly under tools/ by a plain name (${JSON.stringify(from)})`);
    if ("listed" in item && typeof item.listed !== "boolean") fail(`the list's ${item.id} says it is listed as ${JSON.stringify(item.listed)}: \`listed\` is true or false, and absent it is true`);
  }
  return { ...list, sha256: sha256(raw) };
}

/**
 * Run a Python tool of the viewer's, isolated, and return its result; a tool that fails is refused with its own last
 * words. With `record`, it runs through tools/lib/traced_run.py, which writes there every file it read or imported.
 */
function python(args, { python: command = "python3", what, record = null }) {
  const done = spawnSync(command, ["-I", ...(record ? [TRACED, record] : []), ...args], { encoding: "utf8", maxBuffer: 1 << 28 });
  if (done.status !== 0) fail(`${what}: ${(done.stderr || done.stdout || String(done.error ?? "")).trim().split("\n").slice(-3).join(" ").slice(0, 600)}`);
  return done;
}

/**
 * The new step: each package the list names, made into `out/<id>/` by the packager (tools/pack_replay.py) from a source
 * package of the checkout, from a fixture the fixtures' maker writes (tools/make_replay_fixtures.py) into `work`, or from
 * the one source package a maker of the checkout writes: run as the fixtures' maker is (`python3 -I <tool> <folder>`),
 * given a folder of its own under `work`, into which it writes exactly one package, in a folder of its own; anything
 * else it leaves there (no package, two, a file beside it) is refused in words. `makers` is the folder that stands for
 * the checkout's tools/ (the checkout's own, but for a test's maker in its scratch). `out` must not exist yet, or be
 * empty: it then holds exactly the list's packages. Nothing is computed or filled in here. Returns [{ id, from, listed,
 * files, bytes, kept }].
 *
 * `cache`, a folder the caller names (outside the tree), keeps each package once made, by what it was made from, so
 * that a staging does not make again what nothing has changed: every file the maker, the fixtures' maker and the
 * packager read or imported as they made it (each run through tools/lib/traced_run.py, which records them), with the
 * source folder's files where the entry is made from one, each by its SHA-256, and the Python that ran them. Where every
 * one of those files stands with the same bytes (and the source folder holds the same files), the package kept is copied
 * into `out/<id>/` (`kept: true`); anything changed, added to the source folder or gone, and the package is made anew and
 * kept in its place. Only the making is kept: what the staging holds a package to (sitePackages: its terms, the cap,
 * both validators, its files) is held on every package each time, a kept one as a made one.
 */
export async function makeSitePackages({ list = readPackageList(), out, work = `${out}.work`, root = ROOT, makers = path.join(root, "tools"), python: command = "python3", cache = null, log = console.log }) {
  if (existsSync(out) && (await readdir(out)).length) fail(`${path.basename(out)} is not empty: the packages are made into a folder of their own, which then holds exactly the list's`);
  if (existsSync(work) && (await readdir(work)).length) fail(`${path.basename(work)} is not empty: the fixtures are written into a folder of their own`);
  await mkdir(out, { recursive: true });
  // What a kept package is made from is named relative to the folders it stands in, so that a clean tree of another
  // revision, wherever it is, finds what an earlier one kept: the makers' folder, the root, the checkout's visualizer/,
  // the checkout. A file read anywhere else (Python's own library) stands for the Python that ran, which is recorded.
  const keeping = cache ? { cache: path.resolve(cache), bases: [["makers", makers], ["root", root], ["viewer", ROOT], ["checkout", path.dirname(ROOT)]], python: pythonOf(command), skip: [out, work, path.resolve(cache)] } : null;
  if (keeping) await mkdir(keeping.cache, { recursive: true });
  const made = [];
  for (const item of list.packages) {
    const target = path.join(out, item.id);
    const records = [];
    const record = () => {
      if (!keeping) return null;
      const file = path.join(work, `${item.id}.read-${records.length}.json`);
      records.push(file);
      return file;
    };
    let source = null, kept = false;
    if (item.from.source) {
      source = path.join(root, item.from.source);
      if (!existsSync(path.join(source, MANIFEST_FILE))) fail(`the list's ${item.id} is made from ${item.from.source}, which holds no ${MANIFEST_FILE}`);
    }
    if (keeping && (await keptInto(item, target, source, keeping))) kept = true;
    else {
      if (keeping) await mkdir(work, { recursive: true });
      if (item.from.maker) {
        source = await madeBy(item, { makers, work, command, record: record() });
      } else if (item.from.fixture) {
        python([MAKER, work, "--only", item.from.fixture], { python: command, what: `the fixtures' maker could not write ${item.from.fixture}`, record: record() });
        source = path.join(work, item.from.fixture);
      }
      python([PACKER, source, target], { python: command, what: `the packager could not pack ${item.id}`, record: record() });
      if (keeping) await keep(item, target, item.from.source ? source : null, records, keeping);
    }
    const files = await filesOf(target);
    const bytes = (await Promise.all(files.map(async (name) => (await stat(path.join(target, name))).size))).reduce((a, b) => a + b, 0);
    made.push({ id: item.id, from: item.from, listed: listedOf(item), files: files.length, bytes, kept });
    log(`made ${item.id}: ${files.length} files, ${bytesOf(bytes)}, from ${item.from.source ?? (item.from.maker ? `what ${item.from.maker} wrote` : `the fixture ${item.from.fixture}`)}${listedOf(item) ? "" : " (carried and not listed)"}${kept ? " (kept from an earlier make: nothing it is made from has changed)" : ""}`);
  }
  await rm(work, { recursive: true, force: true });
  return made;
}

/** The Python that runs the tools, as it says itself: its version and its program. */
function pythonOf(command) {
  const done = spawnSync(command, ["-I", "-c", "import sys; print(sys.version); print(sys.executable)"], { encoding: "utf8" });
  if (done.status !== 0) fail(`${command} does not run: ${(done.stderr || "").trim().slice(0, 300)}`);
  return done.stdout.trim();
}

/** The cache's place for a list's entry: its id, and the digest of what the entry says it is made from. */
const keptPlace = (cache, item) => path.join(cache, `${item.id}.${sha256(JSON.stringify(item.from)).slice(0, 16)}`);

/** A file's place as kept: { base, path } relative to the first base that holds it, or null where none does. */
function placeOf(file, bases) {
  for (const [base, folder] of bases) {
    const relative = path.relative(folder, file);
    if (relative && !relative.startsWith("..") && !path.isAbsolute(relative)) return { base, path: relative.split(path.sep).join("/") };
  }
  return null;
}

/**
 * Keep a package just made: its folder copied into the cache, with a record of every file it was made from (each
 * tool's own reads, the source folder's files) and the Python that ran. Written beside under another name and moved
 * into place, so that a kept package is there whole or not at all.
 */
async function keep(item, target, source, records, keeping) {
  const read = new Set();
  for (const file of records) for (const name of JSON.parse(await readFile(file, "utf8")).read) read.add(name);
  if (source) for (const name of await filesOf(source)) read.add(path.join(source, name));
  const inside = (file, folder) => !path.relative(folder, file).startsWith("..") && !path.isAbsolute(path.relative(folder, file));
  const from = [];
  for (const file of [...read].sort()) {
    if (keeping.skip.some((folder) => inside(file, folder))) continue;
    const place = placeOf(file, keeping.bases);
    if (place) from.push({ ...place, sha256: sha256(await readFile(file)) });
  }
  const place = keptPlace(keeping.cache, item), writing = `${place}.writing-${process.pid}`;
  await rm(writing, { recursive: true, force: true });
  await copyFolder(target, path.join(writing, "package"));
  const record = { format: CACHE_FORMAT, id: item.id, from: item.from, python: keeping.python, source_files: source ? await filesOf(source) : null, made_from: from };
  await writeFile(path.join(writing, "kept.json"), `${JSON.stringify(record, null, 1)}\n`);
  await rm(place, { recursive: true, force: true });
  await rename(writing, place);
}

/**
 * Copy into `target` the package the cache keeps for `item`, where every file it was made from stands with the bytes it
 * had, the source folder (where there is one) holds the same files, and the same Python runs; returns whether it did.
 */
async function keptInto(item, target, source, keeping) {
  const place = keptPlace(keeping.cache, item);
  let record = null;
  try {
    record = JSON.parse(await readFile(path.join(place, "kept.json"), "utf8"));
  } catch {
    return false;
  }
  if (record?.format !== CACHE_FORMAT || record.id !== item.id || JSON.stringify(record.from) !== JSON.stringify(item.from) || record.python !== keeping.python || !Array.isArray(record.made_from) || !record.made_from.length) return false;
  if (source && JSON.stringify(record.source_files) !== JSON.stringify(await filesOf(source))) return false;
  const bases = new Map(keeping.bases);
  for (const one of record.made_from) {
    const folder = bases.get(one.base);
    if (!folder || typeof one.path !== "string" || one.path.split("/").includes("..")) return false;
    const file = path.join(folder, ...one.path.split("/"));
    if (!existsSync(file)) return false;
    if (sha256(await readFile(file)) !== one.sha256) return false;
  }
  if (!existsSync(path.join(place, "package", MANIFEST_FILE))) return false;
  await copyFolder(path.join(place, "package"), target);
  return true;
}

/** Copy a folder's regular files, each written anew. */
async function copyFolder(from, to) {
  for (const name of await filesOf(from)) {
    await mkdir(path.dirname(path.join(to, name)), { recursive: true });
    await copyFile(path.join(from, name), path.join(to, name));
  }
}

/**
 * The one source package a maker of the checkout writes for a list's entry: the maker is run isolated on a folder of its
 * own under `work` (`<id>.made`, empty), and must leave there exactly one folder that holds a manifest, and nothing else.
 * Returns that folder.
 */
async function madeBy(item, { makers, work, command, record = null }) {
  const tool = path.join(makers, item.from.maker.slice("tools/".length));
  if (!existsSync(tool)) fail(`the list's ${item.id} is made by ${item.from.maker}, which is not there`);
  const into = path.join(work, `${item.id}.made`);
  if (existsSync(into) && (await readdir(into)).length) fail(`${path.basename(into)} is not empty: a maker writes into a folder of its own`);
  await mkdir(into, { recursive: true });
  python([tool, into], { python: command, what: `${item.from.maker} could not make ${item.id}`, record });
  const left = (await readdir(into, { withFileTypes: true })).sort((a, b) => (a.name < b.name ? -1 : 1));
  const named = left.map((entry) => entry.name).join(", ");
  if (!left.length) fail(`${item.from.maker} wrote no package for ${item.id}: a maker writes exactly one source package, in a folder of its own, into the folder it is given`);
  if (left.length > 1) fail(`${item.from.maker} left ${left.length} things for ${item.id} (${named}): a maker writes exactly one source package, in a folder of its own, into the folder it is given, and nothing else`);
  const [only] = left, folder = path.join(into, only.name);
  if (!only.isDirectory() || !existsSync(path.join(folder, MANIFEST_FILE))) fail(`${item.from.maker} left ${only.name} for ${item.id}, which is no folder holding a ${MANIFEST_FILE}: a maker writes exactly one source package, in a folder of its own`);
  return folder;
}

/** Every regular file under `folder`, as paths relative to it with "/"; a link or anything that is not a file or a folder is refused. */
async function filesOf(folder, prefix = "", where = path.basename(folder)) {
  const found = [];
  for (const entry of (await readdir(path.join(folder, prefix), { withFileTypes: true })).sort((a, b) => (a.name < b.name ? -1 : 1))) {
    const name = prefix ? `${prefix}/${entry.name}` : entry.name;
    if (entry.isDirectory()) found.push(...(await filesOf(folder, name, where)));
    else if (entry.isFile()) found.push(name);
    else fail(`${where}/${name} is neither a file nor a folder (a link?): a package holds its files itself`);
  }
  return found;
}

/** The codes of the tools' validator's report (one folder's report, or a list of them). */
const codesOf = (stdout) => {
  try {
    const reports = [JSON.parse(stdout)].flat();
    return [...new Set(reports.flatMap((report) => (report.problems ?? []).map((item) => item.code)))].sort();
  } catch {
    return [];
  }
};

/**
 * What the site's staging holds of the folder `dir` of packages before it carries them (the module's head says what):
 * returns [{ id, from, title, level, example, visibility, licence, manifest_sha256, files: [path], bytes }], in the
 * list's order, each package's files exactly those its whole check read. Anything refused stops the staging, by name.
 * `cap` and `total` are the caps (the named numbers above, unless a test gives smaller ones).
 */
export async function sitePackages({ dir, list = readPackageList(), cap = PACKAGE_CAP_BYTES, total = RELEASE_PACKAGES_CAP_BYTES, python: command = "python3" }) {
  if (!existsSync(dir)) fail(`no folder of packages at ${path.basename(dir)}: make them first (tools/make_site_packages.mjs)`);
  const listed = new Set(list.packages.map((item) => item.id));
  // What stands in the folder: each entry a folder the list names. Anything else is refused by name, wherever it came from.
  for (const entry of (await readdir(dir, { withFileTypes: true })).sort((a, b) => (a.name < b.name ? -1 : 1))) {
    const at = `${PACKAGES_FOLDER}/${entry.name}`;
    if (!entry.isDirectory()) fail(`${at} belongs to no package on the site's list (data/site/packages.json): a release's ${PACKAGES_FOLDER}/ holds the listed packages' folders and nothing else`);
    if (!listed.has(entry.name)) fail(`${at} is not on the site's list of packages (data/site/packages.json): a package enters a release by the list, never by standing in the folder`);
  }
  const carried = [];
  let sum = 0;
  for (const item of list.packages) {
    const folder = path.join(dir, item.id), at = `${PACKAGES_FOLDER}/${item.id}`;
    if (!existsSync(folder)) fail(`the site's list names ${item.id}, and the folder of packages holds no such package: make the packages first (tools/make_site_packages.mjs)`);
    const files = await filesOf(folder, "", at);
    // Its terms and its level, from its manifest, before anything else is read.
    let manifest = null;
    try {
      manifest = JSON.parse(await readFile(path.join(folder, MANIFEST_FILE), "utf8"));
    } catch {
      manifest = null;
    }
    const refusal = stagingRefusal(manifest, at);
    if (refusal) fail(refusal);
    if (manifest.level !== "play") fail(`${at} is a package of the level ${JSON.stringify(manifest.level ?? null)}: the site carries play packages as the packager writes them (tools/make_site_packages.mjs)`);
    // The cap, on the bytes as they stand, before the checks read them.
    const bytes = (await Promise.all(files.map(async (name) => (await stat(path.join(folder, name))).size))).reduce((a, b) => a + b, 0);
    if (bytes > cap) fail(`${at} is ${bytesOf(bytes)}, over the cap of ${bytesOf(cap)} a package may have on the site (PACKAGE_CAP_BYTES in tools/lib/site_packages.mjs)`);
    if (sum + bytes > total) fail(`the release's packages would hold ${bytesOf(sum + bytes)} with ${at}, over the cap of ${bytesOf(total)} for one release's packages together (RELEASE_PACKAGES_CAP_BYTES in tools/lib/site_packages.mjs)`);
    // The two validators: both must find it sound.
    const tools = spawnSync(command, ["-I", CHECKER, folder, "--json"], { encoding: "utf8", maxBuffer: 1 << 28 });
    if (tools.status !== 0) fail(`the tools' validator does not find ${at} sound (${codesOf(tools.stdout).join(", ") || (tools.stderr || "").trim().split("\n").pop()})`);
    const read = [];
    const whole = await checkPackage(folderResolver(folder, { log: read }));
    if (!whole.readable) fail(`the reader's whole check does not find ${at} sound (${[...new Set(whole.problems.map((problem) => problem.code))].sort().slice(0, 6).join(", ")})`);
    // Its files: exactly what the whole check read. Any other file under its folder belongs to no package.
    const reads = new Set(read), stray = files.filter((name) => !reads.has(name));
    if (stray.length) fail(`${at}/${stray[0]} belongs to no package: the reader's whole check of ${item.id} reads no such file (${stray.length} such file${stray.length === 1 ? "" : "s"} in all)`);
    const unread = [...reads].filter((name) => !files.includes(name));
    if (unread.length) fail(`${at}: the whole check read ${unread[0]}, which is not a file of the folder`);
    sum += bytes;
    carried.push({
      id: item.id,
      from: item.from,
      listed: listedOf(item),
      title: typeof manifest.experiment?.title === "string" ? manifest.experiment.title : item.id,
      level: manifest.level,
      example: typeof manifest.example?.says === "string" ? manifest.example.says : null,
      visibility: manifest.visibility,
      licence: manifest.licence,
      manifest_sha256: sha256(await readFile(path.join(folder, MANIFEST_FILE))),
      files,
      bytes,
    });
  }
  return carried;
}
