// Builds the one page that every delivery mode uses: the local server, the
// standalone file and the artifact all get this same HTML.

import { build, transform, version as esbuildVersion } from "esbuild";
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readdir, readFile, rename, rm, stat, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { PARTS_FORMAT, validatePart } from "../../src/replay/run.js";
import { UNIT_EVIDENCE_FORMAT } from "../../src/scene/model.js";
import { BODIES_FORMAT, codeOf } from "../../src/lenses/protein_bodies.js";

import { canonicalAddress } from "../../src/lenses/laws_data.js";

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
export const THREE_VERSION = "0.188.0";
/** The files three.js comes in: the one the page imports, and the one that one imports beside it, by the name it imports it by (cdnjs's too). */
export const THREE_FILES = ["three.module.min.js", "three.core.js"];
/** The addresses of all of three.js's files, from the address of the first. */
export const threeBeside = (address) => THREE_FILES.map((name) => address.slice(0, -THREE_FILES[0].length) + name);
// Published pages may load scripts only from a short list of CDNs; cdnjs is the preferred one.
export const THREE_CDN = `https://cdnjs.cloudflare.com/ajax/libs/three.js/${THREE_VERSION}/${THREE_FILES[0]}`;
export const THREE_LOCAL = `/vendor/${THREE_FILES[0]}`;

const shortened = new Map();
/**
 * three.js's files out of its package in `folder`, each written short, under the names cdnjs has them by: { name: text }. The package
 * itself has held none written short since 0.186.1. three.js's licence stays at the head of each.
 */
export function threeFiles(folder = path.join(ROOT, "node_modules", "three")) {
  if (!shortened.has(folder)) {
    const short = async (name) => {
      const plain = await readFile(path.join(folder, "build", name.replace(".min.js", ".js")), "utf8");
      const { code } = await transform(plain, { format: "esm", target: "es2022", minify: true, legalComments: "inline" });
      return [name, code];
    };
    shortened.set(folder, Promise.all(THREE_FILES.map(short)).then(Object.fromEntries));
  }
  return shortened.get(folder);
}
export const DEFAULT_SCENE = path.join(ROOT, "data", "architecture", "architecture.scene.json");
// Generated replays (schema/RUN_VIEW.md, "Packaged for the viewer"). Never committed.
export const DEFAULT_RUNS = path.join(ROOT, "out", "runs");

// Each species' own proteins (schema/SPECIES_PROTEINS.md): its shelves are committed there, in a
// folder of its own; the files of a large catalogue's members are cut from its table into out/.
export const DEFAULT_PROTEINS = path.join(ROOT, "data", "proteins");
export const DEFAULT_MEMBERS = path.join(ROOT, "out", "proteins");
const SHELVES_PATH = /^proteins\/([a-z0-9][a-z0-9_-]*)\/shelves\.json$/;
const MEMBERS_NAME = /^members-\d+\.json$/;
// How a catalogue says its members' files are written: a step of one of the repository's own tools.
const MEMBERS_STEP = /^python3 (tools\/[a-z0-9_]+\.py) members --out DIR\b/;

const modified = (file) => stat(file).then((found) => found.mtimeMs, () => null);

/** Keep the fields the atlas draws and searches in the scene. A unit's detailed evidence
 * is read on selection, one file per species, shared by the Proteins and Machines views. */
export function splitUnitEvidence(scene) {
  if (!scene.proteins || !scene.entities) return { scene, files: [] };
  const bySpecies = new Map();
  const entities = scene.entities.map((entity) => {
    if (entity.kind !== "unit" || !entity.species) return entity;
    const species = { ...entity.species };
    for (const [id, record] of Object.entries(species)) {
      if (!Array.isArray(record?.items)) continue;
      if (!/^[a-z0-9][a-z0-9_-]*$/.test(id)) throw new Error("Invalid unit evidence species: " + id);
      const { items, note, ...summary } = record;
      if (!bySpecies.has(id)) bySpecies.set(id, {});
      bySpecies.get(id)[entity.id] = { items, note };
      species[id] = summary;
    }
    return { ...entity, species };
  });
  if (!bySpecies.size) return { scene, files: [] };
  const evidence_files = {};
  const files = [];
  for (const [species, units] of bySpecies) {
    const path = `proteins/${species}/unit-evidence.json`;
    evidence_files[species] = path;
    files.push({ path, text: JSON.stringify({ format: UNIT_EVIDENCE_FORMAT, species, units }) });
  }
  return { scene: { ...scene, entities, proteins: { ...scene.proteins, evidence_files } }, files };
}

/**
 * The files of the species' own proteins that are published beside the page: for every
 * species the scene names, its shelves, and for a large catalogue the files of its families'
 * members. Those are not kept in the repository: they are written here, by the step the
 * catalogue itself names, when they are missing or older than the catalogue.
 * Returns { files: [{ path, source, species }], problems: [text] }; `path` is the address the
 * page fetches, `source` the file on disk; `species` is null for what is of no species. A species whose files are not there is left out
 * and said in `problems`: the page then shows the atlas without its own proteins.
 */
export async function proteinFiles(scene, { proteinsDir = DEFAULT_PROTEINS, membersDir = DEFAULT_MEMBERS, make = true } = {}) {
  const files = [], problems = [];
  // The published shapes that the units of the law inventory wear (tools/shape_units.py), one file for them all, where the scene has units.
  const worn = path.join(ROOT, "data", "proteins", "shapes", "units.json");
  if (scene?.entities?.some((entity) => entity.kind === "unit") && (await modified(worn)) !== null) files.push({ path: "proteins/units/shapes.json", source: worn, species: null });
  for (const summary of scene?.proteins?.shelves || []) {
    const id = SHELVES_PATH.exec(summary.file || "")?.[1];
    if (!id || id !== summary.id) {
      problems.push(`${summary.id}: the scene names no file of proteins for it`);
      continue;
    }
    const shelves = path.join(proteinsDir, id, "shelves.json");
    const written = await modified(shelves);
    if (written === null) {
      problems.push(`${id}: ${path.relative(ROOT, shelves)} is not there`);
      continue;
    }
    const own = [{ path: summary.file, source: shelves, species: id }];
    const names = (summary.members || []).filter((name) => MEMBERS_NAME.test(name));
    if (names.length !== (summary.members || []).length) {
      problems.push(`${id}: the scene names a file of members that is not one`);
      continue;
    }
    if (names.length) {
      const folder = path.join(membersDir, id);
      const stale = async () => (await Promise.all(names.map((name) => modified(path.join(folder, name))))).some((time) => time === null || time < written);
      if (make && (await stale())) {
        const failure = await writeMembers(shelves, folder);
        if (failure) problems.push(`${id}: ${failure}`);
      }
      if (await stale()) {
        problems.push(`${id}: the files of its families' members are not in ${path.relative(ROOT, folder)}, or are older than its catalogue`);
        continue;
      }
      for (const name of names) own.push({ path: `proteins/${id}/${name}`, source: path.join(folder, name), species: id });
      // Every protein's name, beside its members (schema/SPECIES_PROTEINS.md, "The names file"): so that the page's
      // search finds a protein whose family is not open. Written from the members' files whenever they are newer.
      // A names file older than the members is left out (and, where the builder may write, made again): the search
      // then finds the families and not their members, and the page says so.
      const list = path.join(folder, NAMES_FILE);
      const newest = Math.max(...(await Promise.all(names.map((name) => modified(path.join(folder, name))))));
      if (make && !((await modified(list)) >= newest)) {
        const failure = await writeNames(id, folder, names, await searchedMarks(shelves)).catch((error) => error.message);
        if (failure) problems.push(`${id}: its proteins' names could not be written (${failure})`);
      }
      if ((await modified(list)) >= newest) own.push({ path: `proteins/${id}/${NAMES_FILE}`, source: list, species: id });
      // How large each protein is drawn, and on which side, in two characters each (src/lenses/protein_bodies.js): so that a
      // family stands as its members before any of their files is fetched. They are published in the shelves' own file, whose
      // copy with them is written by the same rule as the names; without it the catalogue's file goes out as it is.
      const whole = path.join(folder, SHELVES_WITH_BODIES);
      if (make && !((await modified(whole)) >= newest)) {
        const failure = await writeBodies(shelves, folder, names).catch((error) => error.message);
        if (failure) problems.push(`${id}: its proteins' sizes could not be written (${failure})`);
      }
      if ((await modified(whole)) >= newest) own[0].source = whole;
    }
    files.push(...own);
  }
  return { files, problems };
}

// The machines a species' cell can show closer (schema/MACHINES.md): each file is committed under data/machines/
// and published beside the page, at the address the scene names: machines/<species>.<machine>.json.
export const DEFAULT_MACHINES = path.join(ROOT, "data", "machines");
const MACHINE_PATH = /^machines\/([a-z0-9][a-z0-9_-]*\.[a-z0-9][a-z0-9_-]*\.json)$/;

/**
 * The machine files published beside the page: for every species the scene names, each
 * machine its entry lists. Returns { files: [{ path, source, species }], problems: [text] }.
 * A machine whose file is not there is left out and said in `problems`: its foot then offers
 * no closer view.
 */
export async function machineFiles(scene, { machinesDir = DEFAULT_MACHINES } = {}) {
  const files = [], problems = [];
  for (const species of scene?.species || []) {
    for (const entry of species.machines || []) {
      const name = MACHINE_PATH.exec(entry.file || "")?.[1];
      if (!name) {
        problems.push(`${species.id}: the machine ${entry.id} names no file of the form machines/<species>.<machine>.json`);
        continue;
      }
      const source = path.join(machinesDir, name);
      if ((await modified(source)) === null) problems.push(`${species.id}: ${path.relative(ROOT, source)} is not there`);
      else files.push({ path: entry.file, source, species: species.id });
    }
  }
  return { files, problems };
}

// A machine's shape (schema/MACHINE_SHAPES.md): one file a machine under data/catalogue/shapes/, named by its path in the
// catalogue, shapes/<species>.<machine>.json, and published in packs (shapePacks, below). Returns { files: [{ path, source }],
// problems: [] }.
export const DEFAULT_SHAPES = path.join(ROOT, "data", "catalogue", "shapes");
const SHAPE_FILE = /^[a-z0-9][a-z0-9_-]*\.[a-z0-9][a-z0-9_-]*\.json$/;
export async function shapeFiles({ shapesDir = DEFAULT_SHAPES } = {}) {
  const names = (await readdir(shapesDir).catch(() => [])).filter((name) => SHAPE_FILE.test(name)).sort();
  return { files: names.map((name) => ({ path: `shapes/${name}`, source: path.join(shapesDir, name) })), problems: [] };
}

// The shapes as they are published (schema/MACHINE_SHAPES.md, "Published in packs", 13 December 2026). One file a machine
// was one published file a machine, and an artifact's version holds at most 511 files (tools/stage_publish.py): the bench's
// 104 shapes took the page's count from 497 to 552. So the shape files stay one a machine in the tree (each its tool's,
// byte for byte), and are gathered here into packs. Which shape stands in which pack is written down
// (data/catalogue/shape_packs.json, 29 December 2026) and no longer worked out from the bench: a rule cut standing packs
// anew where a shape came to them, and a published pack is kept for a year by whoever fetched it. A view asks for the pack
// the page's map names (`catalogue.shape_packs`: a shape's path to its pack's) the first time a machine of it is drawn at
// Shape, and keeps it. The export writes the packs beside the page, the local server answers them, and a page for the disk
// carries them.
export const SHAPE_PACK_FORMAT = "cells.visualizer.machine-shapes@1";
export const SHAPE_PACK_LIMIT = 1_500_000; // what one machine's shape may bring with it; the packs of 13 December are under 400,000
export const SHAPE_PACK = /^shapes\/pack-[a-z0-9]+(?:-[a-z0-9]+)*\.json$/;
export const DEFAULT_PACKING = path.join(ROOT, "data", "catalogue", "shape_packs.json");

/**
 * The shapes gathered into packs, as the packing says. Returns { files: [{ path, text, members: [shape paths] }], map: { shape
 * path: pack path }, problems: [] }. A pack is `{"format":…,"shapes":{"shapes/<name>.json":<that file as it is>,…}}`, each
 * member's text as its file holds it, so that a member read from a pack is its file's own. A shape with no place in the
 * packing, or with two, is refused, and so is a place whose shape is not there.
 */
export async function shapePacks({ shapesDir = DEFAULT_SHAPES, packingPath = DEFAULT_PACKING } = {}) {
  const sources = new Map((await shapeFiles({ shapesDir })).files.map((file) => [file.path, file.source]));
  const head = `{"format":${JSON.stringify(SHAPE_PACK_FORMAT)},"shapes":{`, tail = "}}\n";
  const packs = [], map = {};
  for (const { path: name, shapes } of JSON.parse(await readFile(packingPath, "utf8")).packs) {
    if (!SHAPE_PACK.test(name)) throw new Error(`shapes: ${name} is no pack's name`);
    const members = shapes.map((shape) => `shapes/${shape}.json`);
    for (const member of members) {
      if (map[member]) throw new Error(`shapes: ${member} has two places in the packs, ${map[member]} and ${name}`);
      if (!sources.has(member)) throw new Error(`shapes: ${name} is to hold ${member}, which is not there`);
      map[member] = name;
    }
    const texts = await Promise.all(members.map(async (member) => `${JSON.stringify(member)}:${(await readFile(sources.get(member), "utf8")).trim()}`));
    packs.push({ path: name, text: `${head}${texts.join(",")}${tail}`, members });
  }
  const left = [...sources.keys()].filter((member) => !map[member]);
  if (left.length) throw new Error(`shapes: no pack holds ${left.join(", ")}: give each a place in data/catalogue/shape_packs.json`);
  return { files: packs, map, problems: [] };
}

// The finer shapes (schema/MACHINE_SHAPES.md, "Drawn finer"): the same surfaces on a finer grid, one file a machine, made by
// tools/shape_particle.py --finer into a folder of their own. They are the site's alone: the artifact has no room for them
// (511 files), and they are not in the tree. The site's staging is given the folder (tools/stage_site.mjs, --fine-shapes);
// the page finds them by the files block that staging writes, and asks for none where no block names it. Returns
// { files: [{ path, source }], problems: [text] }: each held to the shape it stands for.
export const FINE_SHAPES = "shapes-fine";
export const FINE_BUDGET = { triangles: 48_000, bytes: 1_250_000 }; // the tool's (FINER)
export async function fineShapeFiles({ fineDir, shapesDir = DEFAULT_SHAPES } = {}) {
  const files = [], problems = [];
  for (const name of (await readdir(fineDir)).sort()) {
    const source = path.join(fineDir, name), plain = path.join(shapesDir, name);
    if (!SHAPE_FILE.test(name) || (await modified(plain)) === null) {
      problems.push(`${name} is no finer copy of a shape in the tree`);
      continue;
    }
    const text = await readFile(source, "utf8"), [fine, was] = [JSON.parse(text), JSON.parse(await readFile(plain, "utf8"))];
    const listed = (shape) => JSON.stringify([shape.format, shape.entry, shape.assembly ?? null, shape.frame, shape.parameters.width_nm, shape.parameters.by, shape.meshes.map((mesh) => [mesh.id, mesh.residues])]);
    const triangles = Math.max(fine.counts.triangles, fine.counts.tones?.triangles ?? 0);
    if (fine.finer?.of !== name || listed(fine) !== listed(was)) problems.push(`${name} is not the same surfaces as the shape in the tree`);
    else if (triangles > FINE_BUDGET.triangles || Buffer.byteLength(text) > FINE_BUDGET.bytes) problems.push(`${name} is above the finer budget: ${triangles} triangles, ${Buffer.byteLength(text)} bytes`);
    else files.push({ path: `${FINE_SHAPES}/${name}`, source });
  }
  return { files, problems };
}

// Each species' bench of the Machines catalogue (schema/MACHINE_CATALOGUE.md): one file a species under
// data/catalogue/benches/, published beside the page at catalogue/<species>.json and read when that bench is shown; the
// page carries the catalogue's core (data/catalogue/catalogue.json). Returns { files: [{ path, source }], problems: [] }.
export const DEFAULT_BENCHES = path.join(ROOT, "data", "catalogue", "benches");
const BENCH_FILE = /^[a-z0-9][a-z0-9_-]*\.json$/;
export async function benchFiles({ benchesDir = DEFAULT_BENCHES } = {}) {
  const names = (await readdir(benchesDir).catch(() => [])).filter((name) => BENCH_FILE.test(name)).sort();
  return { files: names.map((name) => ({ path: `catalogue/${name}`, source: path.join(benchesDir, name) })), problems: [] };
}

// The Lean project's claims as the Laws library reads them (schema/LAWS_LIBRARY.md, "The Lean project's claims"): made by
// tools/extract_lean_claims.py, published beside the page at laws/claims.json and read the first time a card of the
// library asks for it (src/lenses/laws_claims.js); the page does not carry it. Returns { files: [{ path, source }], problems: [] }.
export const DEFAULT_CLAIMS = path.join(ROOT, "data", "laws", "claims.json");
export async function claimsFiles({ claimsPath = DEFAULT_CLAIMS } = {}) {
  return { files: (await modified(claimsPath)) === null ? [] : [{ path: "laws/claims.json", source: claimsPath }], problems: [] };
}

export const NAMES_FILE = "names.json";
export const NAMES_FORMAT = "cells.visualizer.species_protein_names@1";

/** The marks a catalogue declares the page's search finds its members by (`search: true`, schema/SPECIES_PROTEINS.md), in its order. */
async function searchedMarks(shelves) {
  try {
    return Object.entries(JSON.parse(await readFile(shelves, "utf8")).marks || {}).filter(([, mark]) => mark?.search === true).map(([name]) => name);
  } catch {
    return [];
  }
}

/**
 * The names file of a large catalogue: one row for each member, in the members' own order, with
 * its identifier, its gene, its name and its side, in the members' files' order (`files`, with how
 * many each holds in `counts`), so that the page knows each row's file and its place there and finds
 * its line by the same `file` and `at` as the shelves give. `searched`: the marks the catalogue says the
 * search finds a member by, each a column more after the four, with the mark's values joined by ", "
 * (none for a catalogue that declares none, whose file is as before). Returns what went wrong, or null.
 */
export async function writeNames(species, folder, files, searched = []) {
  const columns = ["id", "gene", "label", "side", ...searched];
  const rows = [], counts = [];
  for (const name of files) {
    const file = JSON.parse(await readFile(path.join(folder, name), "utf8"));
    const at = Object.fromEntries((file.columns || []).map((column, i) => [column, i]));
    if (!("id" in at) || !("label" in at)) return `${name} has no column of identifiers or names`;
    const more = (member) => searched.map((mark) => [].concat(member[at.marks]?.[mark] ?? []).join(", "));
    for (const member of file.members) rows.push([member[at.id], member[at.gene] || "", member[at.label] || "", member[at.side] || "not known", ...more(member)]);
    counts.push(file.members.length);
  }
  // The rows are the members in their files' order: `counts` says how many each file holds, so where a row is needs no column.
  const text = JSON.stringify({ format: NAMES_FORMAT, species, files, counts, columns, names: rows });
  // Moved into place whole, as the members are.
  const writing = path.join(folder, `.${NAMES_FILE}.${process.pid}`);
  await writeFile(writing, text);
  await rename(writing, path.join(folder, NAMES_FILE));
  return null;
}

/** A large catalogue's shelves as they are published: the catalogue's own file, and the bodies of its proteins (writeBodies). */
export const SHELVES_WITH_BODIES = "shelves.published.json";

/**
 * A large catalogue's shelves with the bodies of its proteins in them, under `bodies`: for each file of members, two characters
 * a member in the file's own order (codeOf, src/lenses/protein_bodies.js: how large it is drawn, its side, and which shape its
 * identifier deals it), so that a line finds its own by the same `file` and `at` as the shelves give. The rest is the
 * catalogue's file, byte for byte. Returns what went wrong, or null.
 */
export async function writeBodies(shelves, folder, files) {
  const bodies = {};
  for (const name of files) {
    const file = JSON.parse(await readFile(path.join(folder, name), "utf8"));
    const at = Object.fromEntries((file.columns || []).map((column, i) => [column, i]));
    if (!("id" in at) || !("side" in at)) return `${name} has no column of identifiers or sides`;
    bodies[name] = file.members.map((member) => codeOf({ id: member[at.id], length: member[at.length], side: member[at.side] })).join("");
  }
  const text = (await readFile(shelves, "utf8")).trimEnd();
  if (!text.endsWith("}") || "bodies" in JSON.parse(text)) return `${path.basename(shelves)} is not a catalogue's own file`;
  const writing = path.join(folder, `.${SHELVES_WITH_BODIES}.${process.pid}`);
  await writeFile(writing, `${text.slice(0, -1)},"bodies":${JSON.stringify({ format: BODIES_FORMAT, bodies })}}\n`);
  await rename(writing, path.join(folder, SHELVES_WITH_BODIES));
  return null;
}

/**
 * The run files of the model systems the scene names (schema/MODEL_SYSTEMS.md, `runs`), published beside the
 * page at the path the scene gives each (models/<id>/<name>), from its file under the viewer's folder.
 * Returns { files: [{ path, source, model }], problems: [text] }; a run whose file is not there is left out.
 */
export async function modelFiles(scene, { root = ROOT } = {}) {
  const files = [], problems = [];
  for (const model of scene?.models || []) {
    for (const run of model.runs || []) {
      const source = path.join(root, run.file || "");
      if (!/^models\/[a-z0-9-]+\/[a-z0-9_.-]+\.json$/.test(run.path || "") || !String(run.file || "").startsWith("data/")) problems.push(`${model.id}: the run ${run.label} names no file of the form models/<id>/<name>.json`);
      else if ((await modified(source)) === null) problems.push(`${model.id}: ${run.file} is not there`);
      else files.push({ path: run.path, source, model: model.id });
    }
  }
  return { files, problems };
}

/** Write a large catalogue's members into `folder`, by the step its shelves name. Returns what went wrong, or null. */
async function writeMembers(shelves, folder) {
  let step = null;
  try {
    step = JSON.parse(await readFile(shelves, "utf8")).members_from?.step;
  } catch {
    return "its shelves could not be read";
  }
  const tool = MEMBERS_STEP.exec(step || "")?.[1];
  if (!tool) return "its shelves do not say how the files of members are written";
  await mkdir(folder, { recursive: true });
  // Written into a folder of their own beside, then each moved into place whole: a page that fetches a file while it
  // is being written reads the old one or the new one, never half of one. (Until 16 November 2026 several checkouts
  // shared one folder of members and rewrote it in place; that is the likeliest cause, not confirmed, of a press on a
  // family that sometimes did not open it while a second press did.)
  const writing = await mkdtemp(`${folder}.writing-`);
  const failure = await new Promise((resolve) => {
    const child = spawn("python3", [path.join(ROOT, tool), "members", "--out", writing], { cwd: ROOT, stdio: ["ignore", "ignore", "pipe"] });
    let said = "";
    child.stderr.on("data", (chunk) => (said += chunk));
    child.on("error", (error) => resolve(`${tool} could not be started (${error.message})`));
    child.on("close", (code) => resolve(code === 0 ? null : `${tool} members ended with ${code}: ${said.trim().split("\n").at(-1) || "no message"}`));
  });
  if (!failure) for (const name of await readdir(writing)) await rename(path.join(writing, name), path.join(folder, name));
  await rm(writing, { recursive: true, force: true });
  return failure;
}

/** The catalogue of adapted runs, or null when there is none. */
export async function readReplays(runsDir = DEFAULT_RUNS) {
  try {
    const index = JSON.parse(await readFile(path.join(runsDir, "index.json"), "utf8"));
    return index.runs?.length ? index : null;
  } catch {
    return null;
  }
}

// The document the artifact service wraps around a published page (read back from a
// published artifact on 14 November 2026). Local previews use the same wrapper.
const SKELETON_HEAD =
  '<meta charset=utf8><meta name=viewport content="width=device-width,initial-scale=1,viewport-fit=cover">' +
  "<style>:root{color-scheme:light;box-sizing:border-box;padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}" +
  "html{scroll-padding-top:env(safe-area-inset-top,0px)}body{margin:0;padding:0;font:14px -apple-system,BlinkMacSystemFont,sans-serif;background:#fff;color:#000}" +
  "img{max-width:100%}[hidden]:not([hidden=until-found i]){display:none!important}</style>";

/**
 * One script for a page, bundled from `entry` with everything it imports, as the page carries
 * it inline; "three" is `three` (the pinned file on cdnjs, or the local copy). The map's page
 * and a view standing alone (tools/build_view_page.mjs) are both made by it. It imports the file that three.js's own
 * asks for as well, and takes nothing from it: the browser then asks for both at once and not for one after the other.
 */
export async function bundle(entry, options) {
  return (await bundled(entry, options)).text;
}

/** The same with the files it was made of (`inputs`, by their paths from this folder). */
async function bundled(entry, { three = THREE_CDN } = {}) {
  const made = await build({
    entryPoints: [entry],
    // Each module's path is written from this folder, wherever the build is started from: the same script from the same files.
    absWorkingDir: ROOT,
    bundle: true,
    format: "esm",
    target: "es2022",
    write: false,
    metafile: true,
    minify: false,
    banner: { js: threeBeside(three).slice(1).map((address) => `import ${JSON.stringify(address)};`).join("\n") },
    legalComments: "inline", // what a module says of its licence (`/*!`, `@license`) stays where it says it; none did on 28 December 2026
    // A checkout whose node_modules is a link to another folder's: a module is named by the path it is reached by, inside
    // this folder, never by the folder the link leads to. The bundler writes each module's path above it as a comment, and
    // by the link's target that comment held a path of the machine the page was built on (found on 19 November 2026).
    preserveSymlinks: true,
    plugins: [
      {
        name: "three-from-url",
        setup(api) {
          api.onResolve({ filter: /^three$/ }, () => ({ path: three, external: true }));
        },
      },
    ],
  });
  const text = made.outputFiles[0].text;
  // No module of the page is named by a path that leaves the folder it is built in, or by a path from the machine's root.
  const outside = text.match(/^\/\/ (?:\.\.\/|\/|[A-Za-z]:[\\/]).*$/m);
  if (outside) throw new Error(`the page's script names a file outside the folder it is built in: ${outside[0].slice(0, 200)}`);
  return { text: text.replaceAll("</script", "<\\/script"), inputs: Object.keys(made.metafile.inputs) };
}

/**
 * The page's script (`bundle`) as a visitor of the site gets it: the same code written short, a little over half the bytes. What it says stays as it is:
 * its words, its shaders, and the names of what an object holds; only the names of variables, functions and classes go, and nothing in src/ goes
 * by one (a surface's hook, which three.js knows by its own text where the surface gives no key, holds its shader's words). `notice` is
 * put before it in a comment that stays: the licence of what it holds of others. The checks above are of the plain script,
 * whose comments name each module; so this is made from a script that has passed them.
 */
export async function minified(script, { notice = "" } = {}) {
  if (notice.includes("*/")) throw new Error("the notice before the page's script would end its own comment");
  const { code } = await transform(script, { format: "esm", target: "es2022", minify: true, legalComments: "inline" });
  return `${notice ? `/*!\n${notice.trim()}\n*/\n` : ""}${code}`.replaceAll("</script", "<\\/script");
}
/** The bundler that wrote a page's script, by its version: another may write the same code in other bytes. */
export const BUNDLER = `esbuild ${esbuildVersion}`;

// The page's script, and the one kept for a run of the browser check. The local server builds its page at every opening, and four
// fifths of that is this script, the same each time: a run of the check (check_all.mjs) makes it once (keepScript) and names its file
// to the scenarios it starts (CELLS_PAGE_KEPT). The kept script goes into a page only where it is what this tree would make now: every
// file it was made of holds the same bytes here, it asks for the same three.js, is written as short, and by the same bundler. Anything
// else is made anew. Scene, cards, runs and data are read at every opening as ever.
/** What else says which files the script is made of: three.js's package names the add-on files its imports lead to. */
const NAMES_FILES = ["package.json", "node_modules/three/package.json"];
/** One hash over files of this folder: their paths and their bytes. */
async function hashOf(names) {
  const hash = createHash("sha256");
  for (const [k, bytes] of (await Promise.all(names.map((name) => readFile(path.join(ROOT, name)).catch(() => null)))).entries()) hash.update(`${names[k]}\0${bytes ? bytes.length : "not there"}\0`).update(bytes ?? "");
  return hash.digest("hex");
}
/** How the script of a page is asked for: its three.js, whether as the site's visitors get it, and its bundler. */
const askedFor = (three) => JSON.stringify([three, process.env.CELLS_PAGE_SCRIPT === "served", BUNDLER]);
async function makeScript(three) {
  const { text, inputs } = await bundled(path.join(ROOT, "src", "main.js"), { three });
  // CELLS_PAGE_SCRIPT=served: the script as the site's visitors get it, so that any check of the local page can be run on that (docs/HOSTING_AND_API.md, section 12).
  return { script: process.env.CELLS_PAGE_SCRIPT === "served" ? await minified(text) : text, inputs: [...NAMES_FILES, ...inputs] };
}
/** Make the page's script into `file`, for the pages other processes build while CELLS_PAGE_KEPT names it. A file changed while it was made: none is kept. */
export async function keepScript(file, { three = THREE_LOCAL } = {}) {
  const began = Date.now(), { script, inputs } = await makeScript(three);
  const files = await hashOf(inputs), changed = await Promise.all(inputs.map((name) => stat(path.join(ROOT, name)).then((found) => found.ctimeMs, () => 0)));
  if (Math.max(...changed) > began - 50) return false;
  await writeFile(file, JSON.stringify({ asked: askedFor(three), inputs, files, script }));
  return true;
}
/** How often this process took the kept script, and how often it made one: said at its end, so that a run that never takes it is seen. */
let taken = null;
async function pageScript(three) {
  if (!process.env.CELLS_PAGE_KEPT) return (await makeScript(three)).script;
  if (!taken) process.once("exit", () => console.log(`script  the run's own ${taken.kept}, made anew ${taken.anew}`));
  taken ??= { kept: 0, anew: 0 };
  const kept = await readFile(process.env.CELLS_PAGE_KEPT, "utf8").then(JSON.parse).catch(() => null);
  const same = kept !== null && kept.asked === askedFor(three) && kept.files === (await hashOf(kept.inputs));
  taken[same ? "kept" : "anew"]++;
  return same ? kept.script : (await makeScript(three)).script;
}

/** The Laws library's list (schema/LAWS_LIBRARY.md), carried in the scene as `laws`: the view is offered only with it. */
export const DEFAULT_LAWS = path.join(ROOT, "data", "laws", "pieces.json");
/** The law-port inventory's table (schema/LAWS_LIBRARY.md), carried in the scene as `law_port`: what a unit says of a law no active model declares. */
export const DEFAULT_LAW_PORT = path.join(ROOT, "data", "laws", "law_port.json");
/** The Machines catalogue (schema/MACHINE_CATALOGUE.md), carried in the scene as `catalogue`: the view is offered only with it. */
export const DEFAULT_CATALOGUE = path.join(ROOT, "data", "catalogue", "catalogue.json");
/** The About words (cells.visualizer.about@1, src/ui/about.js), carried in the scene as `about`: the page's About and first-visit line, and the site's words (tools/stage_site.mjs). */
export const DEFAULT_ABOUT = path.join(ROOT, "data", "site", "about.json");

// The catalogue's overlay, where an experiment's entry may say that the parts of each of its runs are published together
// (`parts_together`, read by the export: packageParts).
export const DEFAULT_OVERLAY = path.join(ROOT, "data", "replays", "overlay.json");
// A published file of a run stays under 1 MB, as the adapter keeps each one it writes (tools/adapt_run.py, LIMIT_BYTES).
export const RUN_FILE_LIMIT = 1_000_000;

/** The experiments whose overlay entry says that their runs' parts are published together. A word that is not true or false is refused. */
export function partsTogether(overlay) {
  const together = new Set();
  for (const [id, entry] of Object.entries(overlay?.experiments || {})) {
    if (entry?.parts_together === undefined) continue;
    if (typeof entry.parts_together !== "boolean") throw new Error(`the overlay's ${id}: parts_together is true or false, not ${JSON.stringify(entry.parts_together)}`);
    if (entry.parts_together) together.add(id);
  }
  return together;
}

/**
 * Where to cut a run's parts, kept in their order, into files that each stay under `limit` (a file is `overhead` bytes, its
 * parts' sizes, and one byte between two): as few files as can hold them, and of those cuts the one whose largest file is
 * the smallest, so that the first part asked for brings as little else with it as can be. Returns the files as lists of
 * the parts' places in the order; null where one part alone would reach the limit.
 */
export function cutInOrder(sizes, { overhead = 0, limit = RUN_FILE_LIMIT } = {}) {
  const size = (from, to) => overhead + sizes.slice(from, to).reduce((sum, bytes) => sum + bytes, 0) + (to - from - 1);
  if (!sizes.length || sizes.some((_, k) => size(k, k + 1) >= limit)) return null;
  // The fewest files: each filled in order as far as it holds.
  let fewest = 0;
  for (let from = 0; from < sizes.length; fewest++) {
    let to = from + 1;
    while (to < sizes.length && size(from, to + 1) < limit) to++;
    from = to;
  }
  // Of the cuts into that many files, the one whose largest file is the smallest (the first such, where several are).
  const memo = new Map();
  const best = (from, left) => {
    const key = `${from}/${left}`;
    if (memo.has(key)) return memo.get(key);
    let found = null;
    if (left === 1) found = size(from, sizes.length) < limit ? { largest: size(from, sizes.length), cuts: [[from, sizes.length]] } : null;
    else {
      for (let to = from + 1; to <= sizes.length - (left - 1) && size(from, to) < limit; to++) {
        const rest = best(to, left - 1);
        const largest = rest ? Math.max(size(from, to), rest.largest) : Infinity;
        if (rest && (!found || largest < found.largest)) found = { largest, cuts: [[from, to], ...rest.cuts] };
      }
    }
    memo.set(key, found);
    return found;
  };
  return best(0, fewest).cuts.map(([from, to]) => Array.from({ length: to - from }, (_, k) => from + k));
}

/**
 * The published layout of the runs' parts (schema/RUN_VIEW.md, "Parts published together"). The runs folder holds a run's
 * own file and one file a part, as the adapter writes them, and is only read. For each run of an experiment in `together`,
 * its parts are published in files of several parts (cells.visualizer.replay_parts@1), each part file in it as it is, in
 * the run's order of parts: one file for the run, `runs/<run-id>.parts.json`, or where that would reach `limit`, as few as
 * stay under it (`.parts-2.json` and on), cut where the largest of them is the smallest (cutInOrder). The runs of other
 * experiments keep one file a part.
 * Returns { replays, files }: the catalogue with, for each part so published, `file` the file that holds it and `bytes`
 * that file's size; and the files to write beside the page, [{ path, run, parts: [part ids], text }].
 */
export async function packageParts(replays, { runsDir = DEFAULT_RUNS, together = new Set(), limit = RUN_FILE_LIMIT } = {}) {
  if (!replays?.runs) return { replays, files: [] };
  const files = [];
  const runs = [];
  for (const run of replays.runs) {
    if (!together.has(run.experiment) || !(run.parts || []).length) {
      runs.push(run);
      continue;
    }
    const head = `{"format":${JSON.stringify(PARTS_FORMAT)},"run":${JSON.stringify(run.id)},"parts":[`, tail = "]}\n";
    const texts = [];
    for (const part of run.parts) {
      if (/^parts(-\d+)?$/.test(part.id)) throw new Error(`${run.id}: its part ${part.id} would have the name of the file of its parts`);
      const text = (await readFile(path.join(runsDir, path.basename(part.file)), "utf8")).trim();
      const problems = validatePart(JSON.parse(text), run.id, part.id);
      if (problems.length) throw new Error(`${path.basename(part.file)}: ${problems[0]}`);
      texts.push(text);
    }
    const sizes = texts.map((text) => Buffer.byteLength(text));
    const cuts = cutInOrder(sizes, { overhead: Buffer.byteLength(head) + Buffer.byteLength(tail), limit });
    if (!cuts) throw new Error(`${run.id}: one of its parts alone would reach ${limit} bytes in a file of its parts; a file of a run stays under it`);
    const placed = new Map();
    cuts.forEach((places, k) => {
      const name = `runs/${run.id}.${k === 0 ? "parts" : `parts-${k + 1}`}.json`;
      const text = `${head}${places.map((at) => texts[at]).join(",")}${tail}`;
      files.push({ path: name, run: run.id, parts: places.map((at) => run.parts[at].id), text });
      for (const at of places) placed.set(run.parts[at].id, { file: name, bytes: Buffer.byteLength(text) });
    });
    runs.push({ ...run, parts: run.parts.map((part) => ({ ...part, ...placed.get(part.id) })) });
  }
  return { replays: { ...replays, runs }, files };
}

// The Experiments landing's cards (schema/EXPERIMENT_CARDS.md) and their stills, published beside the page as cards.json (the
// cards' faces, fetched when the landing first opens), cards.details.json (each card whole, fetched the first time a card's
// detail is asked for) and stills/<name>. The cards' `listing` is what the page lists and publishes.
export const DEFAULT_CARDS = path.join(ROOT, "data", "replays", "cards.json");
export const CARD_DETAILS = "cards.details.json"; // beside the cards, in the data folder as beside the page
export const DEFAULT_STILLS = path.join(ROOT, "data", "replays", "stills");
const STILL_PATH = /^stills\/([a-z0-9][a-z0-9._-]*\.(jpg|jpeg|png|webp))$/;

/** The cards' file as read, or null where there is none. */
export async function readCards(cardsPath = DEFAULT_CARDS) {
  try {
    return JSON.parse(await readFile(cardsPath, "utf8"));
  } catch {
    return null;
  }
}

/**
 * The landing's files beside the page: the cards' faces, their details (the file beside the faces that they name), and every
 * still a card names (for each theme). Returns { files: [{ path, source }], problems: [text] }; a still whose file is not there
 * is left out and said (its card then stands without a picture), and so are details that are not there (a card's detail
 * then says what its face says, and that its detail could not be fetched).
 */
export async function landingFiles({ cardsPath = DEFAULT_CARDS, stillsDir = DEFAULT_STILLS } = {}) {
  const cards = await readCards(cardsPath);
  if (!cards) return { files: [], problems: [`${path.relative(ROOT, cardsPath)} could not be read: the landing says so and offers to try again`] };
  const files = [{ path: "cards.json", source: cardsPath }], problems = [], named = new Set();
  const details = path.join(path.dirname(cardsPath), CARD_DETAILS);
  if ((await modified(details)) !== null) files.push({ path: CARD_DETAILS, source: details });
  else problems.push(`${path.relative(ROOT, details)} is not there: a card's detail then says what its face says`);
  for (const card of cards.cards || []) {
    const still = card?.replay?.still;
    if (!still || typeof still !== "object") continue;
    for (const theme of ["light", "dark"]) {
      const name = STILL_PATH.exec(still[theme] || "")?.[1];
      if (!still[theme]) continue;
      if (!name) problems.push(`${card.id}: its ${theme} still is not of the form stills/<name>`);
      else if (!named.has(name)) {
        named.add(name);
        const source = path.join(stillsDir, name);
        if ((await modified(source)) === null) problems.push(`${card.id}: ${path.relative(ROOT, source)} is not there`);
        else files.push({ path: `stills/${name}`, source });
      }
    }
  }
  return { files, problems };
}

/** The page content, as published: no doctype, html, head or body tags of its own. */
/** Model replays ship with the scene. A saved run index can predate the model links on today's experiment cards. */
export function withModelDoors(index, scene, listing) {
  if (!index || !listing?.entries?.length) return index;
  const existing = new Set((index.doors || []).map((door) => door.entry));
  const available = new Set((scene.models || []).filter((model) => model.view && model.runs?.length).map((model) => model.id));
  const additions = listing.entries.filter((id) => available.has(id) && !existing.has(id));
  return additions.length ? { ...index, doors: [...(index.doors || []), ...additions.map((entry) => ({ entry }))] } : index;
}

/**
 * The replays a published page carries: the experiments the landing lists (`listing.experiments` of the cards' file:
 * schema/EXPERIMENT_CARDS.md, since 18 November 2026) and their parts, and the runs the scene itself names (a species'
 * looping run, which its flux reads), with their experiments' entries. Everything else the folder holds is packaged for
 * the checks and never exported. Without a listing, the catalogue's own `listed` says which, as before; a catalogue that
 * says nothing of listing is then carried whole.
 */
export function publishedReplays(index, scene, listing = null) {
  index = withModelDoors(index, scene, listing);
  const byCards = Array.isArray(listing?.experiments);
  if (!index || (!byCards && !index.experiments?.some((item) => "listed" in item))) return index;
  const text = JSON.stringify(scene);
  const listed = new Set(byCards ? listing.experiments : index.experiments.filter((item) => item.listed === true).map((item) => item.id));
  // A part of a listed example (its tissue line: `part_of`) is published with it, though it is not listed itself.
  for (const item of index.experiments) if (listed.has(item.part_of)) listed.add(item.id);
  const runs = index.runs.filter((run) => listed.has(run.experiment) || text.includes(`"${run.id}"`));
  const kept = new Set(runs.map((run) => run.experiment));
  return { ...index, experiments: index.experiments.filter((item) => listed.has(item.id) || kept.has(item.id)), runs };
}

/**
 * `replays` is the catalogue the page carries where the caller has made it (the export, which packages the parts first:
 * packageParts); else it is read from `runsDir`, as `published` says.
 */
export async function buildPage({ scenePath = DEFAULT_SCENE, preparedScene, three = THREE_CDN, runsDir = DEFAULT_RUNS, inlineRuns = false, published = false, hideExperiments = false, proteinsDir = DEFAULT_PROTEINS, membersDir = DEFAULT_MEMBERS, machinesDir = DEFAULT_MACHINES, lawsPath = DEFAULT_LAWS, lawPortPath = DEFAULT_LAW_PORT, cataloguePath = DEFAULT_CATALOGUE, aboutPath = DEFAULT_ABOUT, cardsPath = DEFAULT_CARDS, stillsDir = DEFAULT_STILLS, replays: made = undefined } = {}) {
  const script = await pageScript(three);
  const prepared = preparedScene ?? splitUnitEvidence(JSON.parse(await readFile(scenePath, "utf8")));
  const data = { ...prepared.scene };
  if (lawsPath && !data.laws && (await modified(lawsPath)) !== null) data.laws = JSON.parse(await readFile(lawsPath, "utf8"));
  if (lawPortPath && !data.law_port && (await modified(lawPortPath)) !== null) data.law_port = JSON.parse(await readFile(lawPortPath, "utf8"));
  if (cataloguePath && !data.catalogue && (await modified(cataloguePath)) !== null) data.catalogue = JSON.parse(await readFile(cataloguePath, "utf8"));
  // The page's map of its shapes to the packs they are published in (shapePacks): asked for by that path, beside the page or in it.
  const packed = data.catalogue ? await shapePacks() : { files: [], map: {} };
  if (packed.files.length) data.catalogue = { ...data.catalogue, shape_packs: packed.map };
  if (aboutPath && !data.about && (await modified(aboutPath)) !== null) data.about = JSON.parse(await readFile(aboutPath, "utf8"));
  const listing = (await readCards(cardsPath))?.listing;
  const index = made !== undefined ? made : await readReplays(runsDir);
  const replays = published && made === undefined ? publishedReplays(index, data, listing) : withModelDoors(index, data, listing);
  // A page without the Experiments view (hideExperiments) keeps its replays and says the view is hidden: the cell view's flux
  // finds a species' looping run among them.
  if (replays) {
    const aliases = data.laws?.viewer_ids?.aliases;
    const experiments = replays.experiments?.map(experiment => experiment.engine_entities?.length ? {
      ...experiment,
      engine_entities: experiment.engine_entities.map(id => canonicalAddress(id, aliases)),
    } : experiment);
    data.replays = { ...replays, experiments, ...(hideExperiments ? { hidden: true } : {}) };
  }
  const scene = JSON.stringify(data).replaceAll("<", "\\u003c");
  // A page that cannot fetch (a file opened from disk) carries its runs inline.
  let inline = "";
  if (replays && inlineRuns) {
    for (const run of replays.runs) {
      const text = (await readFile(path.join(runsDir, path.basename(run.file)), "utf8")).replaceAll("<", "\\u003c");
      inline += `\n<script type="application/json" data-replay="${run.id}">${text}</script>`;
      // Its records that come in files of their own (schema/QUANTITY_LAYERS.md, rule 10) go in with it.
      for (const part of run.parts || []) {
        const more = (await readFile(path.join(runsDir, path.basename(part.file)), "utf8")).replaceAll("<", "\\u003c");
        inline += `\n<script type="application/json" data-replay-part="${run.id}/${part.id}">${more}</script>`;
      }
    }
  }
  // The landing's cards and stills, for a file on disk: the cards as they are, each still as a data address (a JSON string).
  if (inlineRuns && replays && !hideExperiments) {
    for (const file of (await landingFiles({ cardsPath, stillsDir })).files) {
      const raw = await readFile(file.source);
      const text = file.path.endsWith(".json") ? raw.toString("utf8") : JSON.stringify(`data:image/${file.path.endsWith(".png") ? "png" : file.path.endsWith(".webp") ? "webp" : "jpeg"};base64,${raw.toString("base64")}`);
      inline += `\n<script type="application/json" data-file="${file.path}">${text.replaceAll("<", "\\u003c")}</script>`;
    }
  }
  // The same for the species' own proteins: beside the page by default, inside it for a file on disk.
  if (inlineRuns) {
    for (const file of prepared.files) {
      inline += `\n<script type="application/json" data-file="${file.path}">${file.text.replaceAll("<", "\\u003c")}</script>`;
    }
    for (const file of [...(await proteinFiles(data, { proteinsDir, membersDir })).files, ...(await machineFiles(data, { machinesDir })).files, ...(await modelFiles(data)).files, ...packed.files, ...(await benchFiles()).files, ...(await claimsFiles()).files]) {
      const text = (file.text ?? (await readFile(file.source, "utf8"))).replaceAll("<", "\\u003c");
      inline += `\n<script type="application/json" data-file="${file.path}">${text}</script>`;
    }
  }
  const css = await readFile(path.join(ROOT, "src", "page.css"), "utf8");
  const template = await readFile(path.join(ROOT, "src", "page.html"), "utf8");
  return template
    .replace("/*__PAGE_CSS__*/", () => css.trim())
    .replace("__SCENE__", () => scene)
    .replace("<!--__RUNS__-->", () => inline)
    .replace("/*__BUNDLE__*/", () => script.trim());
}

/**
 * The page as a complete document, for a file on disk, the local server or the site's release (`lang`, and `before`, what
 * stands in the body ahead of the page: the site's text without script, tools/stage_site.mjs).
 */
export function wrap(content, { theme = null, head = "", lang = null, before = "" } = {}) {
  const attribute = `${lang ? ` lang="${lang}"` : ""}${theme ? ` data-theme="${theme}"` : ""}`;
  return `<!doctype html><html${attribute}><head>${SKELETON_HEAD}${head}</head><body>\n${before ? `${before}\n` : ""}${content}\n</body></html>\n`;
}

/** A Content-Security-Policy close to the artifact frame's, so a blocked load shows up locally. */
export function contentSecurityPolicy({ local = false } = {}) {
  const scripts = ["'unsafe-inline'", "https://cdnjs.cloudflare.com", "https://cdn.jsdelivr.net/npm/", "https://unpkg.com", "https://cdn.tailwindcss.com", "https://code.jquery.com"];
  if (local) scripts.push("'self'");
  return [
    "default-src 'none'",
    `script-src ${scripts.join(" ")}`,
    "style-src 'unsafe-inline' https://fonts.googleapis.com",
    "font-src https://fonts.gstatic.com data:",
    "img-src 'self' data: blob:",
    "connect-src 'self'",
    "worker-src 'self' blob:",
  ].join("; ");
}
