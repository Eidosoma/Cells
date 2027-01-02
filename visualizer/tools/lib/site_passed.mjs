// Whether a release of the site has to have its whole check again (tools/check_site.mjs, --passed RECORD), or is a
// candidate that passed it, staged again under its own name after the merge on main.
//
// RECORD is the candidate's own site-check.json. Nothing in it is believed that the site's folder can say itself: the
// candidate must still stand there as the release the record was made on, file by file, and the release's pages and its
// list of the store's objects are read and held to the candidate's. The record is asked only what no folder can say:
// that every row was run on it, none failed, and by which files of the viewer.

import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { verifyRelease } from "../stage_site.mjs";

/** The record of a site's check, with what this rule asks of it. */
export const CHECK_FORMAT = "cells.visualizer.site_check@2";

export const sha256Of = (bytes) => createHash("sha256").update(bytes).digest("hex");

/** A release's list of the store's objects, less which staging wrote each: that is the one thing in it that is not of the object. */
const objectsOf = (release) => (release.store?.objects ?? []).map(({ written, ...object }) => JSON.stringify(object)).sort();

/** One of a release's own pages with its id and its date (the sitemap's) set aside: what is left is the same in two stagings of one page. */
const setAside = (bytes, { release, date }) => bytes.toString("latin1").replace(new RegExp(`(?<![\\w.-])${release.replaceAll(".", "\\.")}(?![\\w-])`, "g"), "<the release>").replaceAll(`<lastmod>${date}</lastmod>`, "<lastmod>the date</lastmod>");

/**
 * Why the release SITE/r/<id>/ must have the whole check; null where the short one is enough. `record` is the parsed
 * site-check.json of a candidate in the same site, `tree` the viewer's files of the check that asks (git_state.mjs, treeOf).
 */
export async function wholeCheckNeeded({ site, id, record, tree }) {
  const folderOf = (name) => path.join(site, "r", name);
  if (record?.format !== CHECK_FORMAT) return `the record given is no ${CHECK_FORMAT}: it does not say which release it was made on and with which rows`;
  const before = record.release;
  if (before === id) return `the record given is of ${id} itself`;
  if (!record.whole || !record.ended) return `the check of ${before} did not run every row to its end`;
  const failed = (record.rows ?? []).filter((row) => !row.ok);
  if (!record.rows?.length || failed.length) return `the check of ${before} had ${failed.length || "no"} row${failed.length === 1 ? "" : "s"}${failed.length ? ` that failed (${failed[0].name.slice(0, 120)})` : ""}`;

  if (!existsSync(path.join(folderOf(before), "release.json"))) return `${before} no longer stands in the site's r/`;
  const [oldBytes, newBytes] = [await readFile(path.join(folderOf(before), "release.json")), await readFile(path.join(folderOf(id), "release.json"))];
  if (sha256Of(oldBytes) !== record.release_sha256) return `${before} is not the release that was checked: its release.json is another`;
  const [old, now] = [JSON.parse(oldBytes), JSON.parse(newBytes)];
  for (const name of [before, id]) {
    const problems = await verifyRelease(folderOf(name));
    if (problems.length) return `${name} is not what its release.json lists: ${problems[0]}`;
  }

  const [theirs, mine] = [objectsOf(old), objectsOf(now)];
  const other = mine.filter((object) => !theirs.includes(object));
  if (!mine.length || other.length || theirs.length !== mine.length) {
    const one = other.length ? JSON.parse(other[0]) : null;
    return `the store's objects are not ${before}'s: ${mine.length} beside ${theirs.length}, ${other.length} of them other${one ? ` (${one.key ?? one.role})` : ""}`;
  }
  const names = (release) => release.files.map((file) => file.path).sort();
  if (names(old).join() !== names(now).join()) return `the release's own files are not ${before}'s: ${names(now).join(", ")} beside ${names(old).join(", ")}`;
  for (const name of names(now)) {
    const [then, here] = [await readFile(path.join(folderOf(before), name)), await readFile(path.join(folderOf(id), name))];
    if (!then.equals(here) && setAside(then, old) !== setAside(here, now)) return `${name} differs from ${before}'s in more than the release's name and date`;
  }

  // The viewer's files: the candidate's, the release's, those the candidate was checked with and those of this check.
  for (const [whose, one] of [["the release's", now.viewer?.tree], [`those ${before} was checked with`, record.viewer_tree], ["this check's own", tree]]) {
    if (!old.viewer?.tree || one !== old.viewer.tree) return `the viewer's files are not the same: ${before} was staged from ${old.viewer?.tree?.slice(0, 12) ?? "a tree it does not name"}, and ${whose} are ${one?.slice(0, 12) ?? "not named (a checkout with changes, or a staging before this rule)"}`;
  }
  return null;
}
