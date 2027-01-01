// What the page's tools take as an uncommitted change (tools/lib/git_state.mjs): every line of `git status --porcelain`
// but an untracked node_modules, which a checkout that links the folder shows though the ignore rule names it.
//
//   node --test tests/git_state.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { changedLines, hasChanges, treeOf } from "../tools/lib/git_state.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

test("an untracked node_modules is no change of the page, wherever the folder stands; anything else is", () => {
  assert.equal(hasChanges(""), false);
  assert.equal(hasChanges("?? visualizer/node_modules\n"), false);
  assert.equal(hasChanges("?? node_modules"), false);
  assert.equal(hasChanges("?? visualizer/node_modules/"), false);
  assert.equal(hasChanges(" M visualizer/src/ui/viewer.js\n?? visualizer/node_modules"), true);
  assert.deepEqual(changedLines(" M visualizer/src/ui/viewer.js\n?? visualizer/node_modules\n"), [" M visualizer/src/ui/viewer.js"]);
  // A file that only ends like the folder's name is a change.
  assert.equal(hasChanges("?? visualizer/notes_node_modules"), true);
  assert.equal(hasChanges("?? visualizer/node_modules.txt"), true);
});

test("a status that could not be read is not called clean", () => {
  assert.equal(hasChanges(null), null);
  assert.equal(changedLines(undefined), null);
});

test("the tools that record whether a checkout was clean read it through this one rule", () => {
  for (const tool of ["tools/check_all.mjs", "tools/make_stills.mjs"]) {
    const text = readFileSync(path.join(ROOT, tool), "utf8");
    assert.match(text, /from "\.\/lib\/git_state\.mjs"/, tool);
    assert.doesNotMatch(text, /node_modules\\?\/\?\$/, `${tool} keeps no rule of its own`);
  }
});

test("a folder's files have one name in a checkout and in a clean tree made of it, whatever Python and the tools leave there; a change gives another, and a checkout with a change has none", async () => {
  const at = await mkdtemp(path.join(os.tmpdir(), "tree-of-"));
  try {
    const git = (...args) => execFileSync("git", ["-C", path.join(at, "repo"), "-c", "user.name=A", "-c", "user.email=a@example.org", ...args], { encoding: "utf8" });
    const put = async (name, text, mode = 0o644) => {
      await mkdir(path.dirname(path.join(at, name)), { recursive: true });
      await writeFile(path.join(at, name), text, { mode });
    };
    // Names whose order in a tree is not the order of their letters (a folder sorts as if its name ended in a slash), and a file that is run.
    for (const top of ["repo", "tree"]) for (const [name, text, mode] of [["page/a.js", "1"], ["page/a/b.js", "2"], ["page/a-b.js", "3"], ["page/run.sh", "4", 0o755], ["page/é.txt", "5"], ["other.txt", "6"]]) await put(`${top}/${name}`, text, mode);
    git("init", "-q");
    git("add", ".");
    git("commit", "-q", "-m", "one");
    const tree = git("rev-parse", "HEAD:page").trim();
    await put("tree/page/out/left.json", "{}");
    await put("tree/page/tools/__pycache__/left.pyc", "x");
    assert.equal(await treeOf(path.join(at, "repo/page")), tree);
    assert.equal(await treeOf(path.join(at, "tree/page")), tree);
    await put("tree/page/a/b.js", "3");
    assert.notEqual(await treeOf(path.join(at, "tree/page")), tree);
    await put("repo/page/a/b.js", "3");
    assert.equal(await treeOf(path.join(at, "repo/page")), null);
  } finally {
    await rm(at, { recursive: true, force: true });
  }
});
