#!/usr/bin/env node
// For the owner: an unlisted experiment's folder on the site's server (docs/HOSTING_AND_API.md, section 11; the owner's
// decision of 11 December 2026). An unlisted experiment is a play package the owner puts, as the packager writes it, in a
// folder of its own under a folder of unlisted experiments outside the site's folder; the site answers
// https://cells.eidosoma.ai/experiments/<UUID>/ with a page that plays it. It is an unlisted link, not a login: whoever has
// the address can open the experiment and pass it on.
//
//   node tools/unlisted_experiment.mjs new --root DIR               a fresh UUID and its empty folder, DIR/<UUID>/
//   node tools/unlisted_experiment.mjs check --root DIR --id UUID   whether the page would play what stands there
//
// `new` makes a version 4 UUID from the system's randomness (crypto.randomUUID) and the empty folder, and prints the
// address and where the package's files go. `check` runs both validators (the tools' validator and the reader's whole
// check) on DIR/<UUID>/ and says in words whether the page would play it, and what its manifest says of its visibility
// and its licence. An unlisted page plays a package marked private as well as one marked public, and one whose manifest
// states no licence: both validators say that much of it (the contract asks every manifest to state one, and the public
// staging refuses it), and the page plays it all the same, saying so on its card. It copies nothing
// and reads nothing but that folder. A root inside the checkout, inside a release or inside a site's folder is refused;
// no path of a machine is written into any file.

import { spawnSync } from "node:child_process";
import { randomUUID } from "node:crypto";
import { existsSync } from "node:fs";
import { lstat, mkdir, readFile, readdir } from "node:fs/promises";
import path from "node:path";
import { UUID_V4 } from "../src/core/host.js";
import { MANIFEST_FILE } from "../src/spatial/contract.js";
import { checkPackage } from "../src/spatial/package.js";
import { ROOT } from "./lib/build_page.mjs";
import { folderResolver } from "./lib/package_folder.mjs";
import { RELEASE_FORMAT, SITE, UNLISTED_POINTER } from "./stage_site.mjs";

const CHECKER = path.join(ROOT, "tools", "check_replay_package.py");
/** The checkout: the repository the viewer's folder stands in. */
const CHECKOUT = path.resolve(ROOT, "..");
const fail = (message) => {
  throw Object.assign(new Error(message), { refused: true });
};
const inside = (folder, place) => folder === place || folder.startsWith(`${place}${path.sep}`);

/** Why a folder of unlisted experiments may not stand where `root` is, or null: never in the checkout, a release or a site's folder. */
export async function rootRefusal(root) {
  const at = path.resolve(root);
  if (inside(at, CHECKOUT)) return "the folder of unlisted experiments is inside the checkout: it stands outside the repository, on the server";
  for (let here = at; ; here = path.dirname(here)) {
    // A release (its release.json), or a site's folder (its releases and its pointers): the public folder serves those.
    try {
      if (JSON.parse(await readFile(path.join(here, "release.json"), "utf8"))?.format === RELEASE_FORMAT) return "the folder of unlisted experiments is inside a release: it stands outside the site's folder";
    } catch {}
    if (existsSync(path.join(here, "r")) && (existsSync(path.join(here, "index.html")) || existsSync(path.join(here, UNLISTED_POINTER)))) return "the folder of unlisted experiments is inside a site's folder: it stands beside it, never in it";
    if (path.dirname(here) === here) return null;
  }
}

/** A fresh unlisted experiment: { id, folder, address }; the folder made empty. */
export async function newUnlisted({ root }) {
  const refused = await rootRefusal(root);
  if (refused) fail(refused);
  const id = randomUUID();
  if (!UUID_V4.test(id)) fail("the system gave no version 4 UUID");
  const folder = path.join(path.resolve(root), id);
  if (existsSync(folder)) fail(`${id} exists already`);
  await mkdir(folder, { recursive: true });
  return { id, folder, address: `${SITE}experiments/${id}/` };
}

/**
 * Whether an unlisted experiment's page would play what stands in root/<id>/: { plays, says, visibility, licence }, `says`
 * the words of each finding. Both validators must find it sound, and it must be a play package.
 */
export async function checkUnlisted({ root, id, python = "python3" }) {
  const refused = await rootRefusal(root);
  if (refused) fail(refused);
  if (!UUID_V4.test(id || "")) fail(`${JSON.stringify(id)} is not a version 4 UUID in lower case: no unlisted page opens it`);
  const folder = path.join(path.resolve(root), id);
  const found = await lstat(folder).catch(() => null);
  if (!found?.isDirectory() || found.isSymbolicLink()) fail(`no folder ${id} stands under the root: the page's address would answer as a missing page`);
  const says = [];
  if (!(await readdir(folder)).length) return { plays: false, says: ["the folder is empty: put the package's files in it, as the packager writes them (experiment_package.json at its top)"], visibility: null, licence: null };
  let manifest = null;
  try {
    manifest = JSON.parse(await readFile(path.join(folder, MANIFEST_FILE), "utf8"));
  } catch {
    says.push(`it holds no ${MANIFEST_FILE} that can be read`);
  }
  const tools = spawnSync(python, ["-I", CHECKER, folder, "--json"], { encoding: "utf8", maxBuffer: 1 << 28 });
  let codes = [];
  try {
    codes = [...new Set([JSON.parse(tools.stdout)].flat().flatMap((report) => (report.problems ?? []).map((item) => item.code)))].sort();
  } catch {}
  says.push(tools.status === 0 ? "the tools' validator finds it sound" : `the tools' validator does not find it sound (${codes.join(", ") || "it could not run"})`);
  const whole = await checkPackage(folderResolver(folder)), wholeCodes = [...new Set(whole.problems.map((problem) => problem.code))].sort();
  says.push(whole.readable ? "the reader's whole check finds it sound" : `the reader's whole check does not find it sound (${wholeCodes.slice(0, 6).join(", ")})`);
  // A manifest that states no licence is all either says: the unlisted page plays it (its terms are the public staging's
  // concern, and the owner's here).
  const termsAlone = (list) => list.length > 0 && list.every((code) => code === "manifest.licence");
  const sound = (tools.status === 0 || termsAlone(codes)) && (whole.readable || termsAlone(wholeCodes));
  const level = manifest?.level ?? null;
  if (manifest && level !== "play") says.push(`it is a package of the level ${JSON.stringify(level)}: the page plays a play package (tools/pack_replay.py makes one)`);
  const visibility = typeof manifest?.visibility === "string" ? manifest.visibility : null, licence = typeof manifest?.licence === "string" && manifest.licence.trim() ? manifest.licence : null;
  if (manifest) says.push(`its manifest marks it ${visibility ?? "with no visibility"}, and ${licence ? `states the licence ${licence}` : "states no licence (the contract asks every manifest to state one: both validators say so, and the public staging refuses such a package)"}: an unlisted page plays it${licence ? "" : " all the same"}, and says so on its card`);
  return { plays: Boolean(manifest) && sound && level === "play", says, visibility, licence };
}

if (process.argv[1]?.endsWith("unlisted_experiment.mjs")) {
  const args = process.argv.slice(2);
  const value = (name) => (args.includes(name) ? args[args.indexOf(name) + 1] : undefined);
  try {
    if (!value("--root")) fail("--root names the folder of unlisted experiments");
    if (args[0] === "new") {
      const made = await newUnlisted({ root: value("--root") });
      console.log(`a new unlisted experiment: ${made.id}`);
      console.log(`  its address: ${made.address}`);
      console.log(`  its package's files go in: ${made.folder}${path.sep} (experiment_package.json at its top, as the packager writes a play package)`);
      console.log(`  then: node tools/unlisted_experiment.mjs check --root ${value("--root")} --id ${made.id}`);
      console.log("  It is an unlisted link, not a login: whoever has the address can open the experiment and pass it on. Take the folder away to withdraw it.");
    } else if (args[0] === "check") {
      const checked = await checkUnlisted({ root: value("--root"), id: value("--id") });
      for (const words of checked.says) console.log(`  ${words}`);
      console.log(checked.plays ? `The page would play it, at ${SITE}experiments/${value("--id")}/` : "The page would not play it.");
      process.exit(checked.plays ? 0 : 1);
    } else fail("the commands are `new --root DIR` and `check --root DIR --id UUID`");
  } catch (error) {
    console.error(error.refused ? `refused: ${error.message}` : error.stack || String(error));
    process.exit(2);
  }
}
