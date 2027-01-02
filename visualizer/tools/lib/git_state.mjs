// What `git status --porcelain` says of a checkout, read for the page's tools (the click runner's record of a run, the
// stills' record): the lines that are changes of the page. A checkout whose node_modules is a link shows it as
// untracked, because the ignore rule names a folder; that line is no change of the page, wherever the folder stands.
// And the one name of a folder's files that is the same in a checkout and in a clean tree made by `git archive`: Git's own
// id of the folder's tree.

import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFile, readdir, readlink, stat } from "node:fs/promises";
import path from "node:path";

/** The lines of a porcelain status that are changes: every line but an untracked node_modules. Null in, null out. */
export function changedLines(status) {
  if (status === null || status === undefined) return null;
  return String(status)
    .split("\n")
    .filter((line) => line.trim() && !/(^|[ /])node_modules\/?$/.test(line));
}

/** Whether a porcelain status shows uncommitted changes of the page; null where the status could not be read. */
export function hasChanges(status) {
  const lines = changedLines(status);
  return lines === null ? null : lines.length > 0;
}

/** The id Git gives a folder's files, made from the files themselves: for a tree that is no repository. Left out: what Python and the tools leave in it. */
async function treeOfFiles(folder, skip = []) {
  const sha1 = (kind, bytes) => createHash("sha1").update(`${kind} ${bytes.length}\0`).update(bytes).digest();
  const rows = [];
  for (const entry of await readdir(folder, { withFileTypes: true })) {
    if (skip.includes(entry.name) || entry.name === "__pycache__") continue;
    const at = path.join(folder, entry.name);
    if (entry.isDirectory()) {
      const inside = await treeOfFiles(at);
      if (inside) rows.push({ mode: "40000", name: entry.name, order: `${entry.name}/`, hash: inside });
    } else if (entry.isSymbolicLink()) rows.push({ mode: "120000", name: entry.name, order: entry.name, hash: sha1("blob", Buffer.from(await readlink(at))) });
    else rows.push({ mode: (await stat(at)).mode & 0o100 ? "100755" : "100644", name: entry.name, order: entry.name, hash: sha1("blob", await readFile(at)) });
  }
  rows.sort((a, b) => Buffer.compare(Buffer.from(a.order), Buffer.from(b.order)));
  return rows.length ? sha1("tree", Buffer.concat(rows.flatMap((row) => [Buffer.from(`${row.mode} ${row.name}\0`), row.hash]))) : null;
}

/** Git's id of a folder's files: a checkout's own, or null where it holds changes; in a clean tree with no repository, made from the files. */
export async function treeOf(folder) {
  const git = (...args) => execFileSync("git", ["-C", folder, ...args], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] });
  let tree;
  try {
    tree = git("rev-parse", "HEAD:./").trim();
  } catch {
    return (await treeOfFiles(folder, ["node_modules", "out"]))?.toString("hex") ?? null;
  }
  return hasChanges(git("status", "--porcelain", "--", ".")) ? null : tree;
}
