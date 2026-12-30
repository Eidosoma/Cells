// What each Node test file rests on, read from the files themselves each time it is asked (never a list kept by hand), for
// the selection by change (tools/check_select.mjs) and for the rebuilds' fingerprints (tests/lib/test_cache.mjs):
//   - the modules it imports, statically or by a dynamic import of a written path, followed through every module of this
//     folder they import in turn;
//   - the files it names: a path.join or path.resolve whose first written part is one of this folder's top folders (data,
//     tools, schema, docs, src, tests, deploy, vendor), a new URL(..., import.meta.url), and a written path that starts with
//     one; each cut back to the longest part that stands (a name made at run time reads as its folder), in the test and
//     in each helper of tests/ and tools/ it imports;
//   - the tools it starts: a tools/*.py it names, with the tools/lib modules that tool imports and the data it names, and
//     a tools/*.mjs it names, with what that imports and names;
//   - the whole page (src/ and vendor/) where it builds the page (buildPage, wrap or bundle from tools/lib/build_page.mjs, or
//     the exported page or the local server started).
// What it cannot see: a path made only at run time from words not written in the file. Such a read is seen as the folder
// its written part names, or not at all; a change that no test is found to rest on runs every test (tools/check_select.mjs).

import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const TOPS = new Set(["data", "tools", "schema", "docs", "src", "tests", "deploy", "vendor"]);
// Modules whose written paths are not what a test that imports them reads: the page's builder (what it reads is the page's,
// counted where a test builds the page) and the quick sweep's cache (whose fingerprint reads every tree by design).
const HUBS = new Set(["tools/lib/build_page.mjs", "tests/lib/test_cache.mjs", "tests/lib/quick_summary.mjs", "tools/lib/test_map.mjs"]);
const PAGE_BUILDERS = new Set(["buildPage", "wrap", "bundle"]);
// What a test may take from the page's builder and read nothing by: its constants.
const CONSTANTS = new Set(["", "ROOT", "THREE_CDN", "THREE_VERSION", "THREE_LOCAL", "THREE_FILES", "threeBeside", "NAMES_FILE", "NAMES_FORMAT", "RUN_FILE_LIMIT", "DEFAULT_RUNS", "DEFAULT_SCENE",
  "SHAPE_PACK_FORMAT", "SHAPE_PACK_LIMIT", "SHAPE_PACK"]);

/**
 * The map's readers for the folder `root` (this folder unless given: tests/test_cache.test.mjs reads a made-up one): what a
 * test file rests on, and the pieces it is read with.
 */
export function mapAt(root = ROOT) {
  const rel = (file) => path.relative(root, file).split(path.sep).join("/");
  const read = (file) => {
    try {
      return readFileSync(file, "utf8");
    } catch {
      return "";
    }
  };
  const exists = (relative) => existsSync(path.join(root, relative));

  const IMPORT = /(?:^|[\s;])import\s+(?:[^'"()]*?\s+from\s+)?["']([^"']+)["']|import\(\s*["']([^"']+)["']\s*\)|export\s+[^'"]*?\s+from\s+["']([^"']+)["']/gm;

  /** The modules of this folder that `file` imports by a relative path. */
  function importsOf(file) {
    const out = [];
    for (const match of read(file).matchAll(IMPORT)) {
      const spec = match[1] || match[2] || match[3];
      if (!spec || !spec.startsWith(".")) continue;
      let target = path.resolve(path.dirname(file), spec);
      if (existsSync(target) && statSync(target).isDirectory()) target = path.join(target, "index.js");
      if (existsSync(target)) out.push(target);
    }
    return out;
  }

  /** Every module `start` reaches through imports, itself left out. */
  function importClosure(start) {
    const seen = new Set(), todo = importsOf(start);
    while (todo.length) {
      const file = todo.pop();
      if (seen.has(file)) continue;
      seen.add(file);
      if (/\.m?js$/.test(file)) todo.push(...importsOf(file));
    }
    return seen;
  }

  /** The arguments of a call written from `from` (the index after its opening parenthesis), split at the top level. */
  function argumentsAt(text, from) {
    const args = [];
    let depth = 0, quote = null, start = from;
    for (let k = from; k < text.length; k += 1) {
      const ch = text[k];
      if (quote) {
        if (ch === "\\") k += 1;
        else if (ch === quote) quote = null;
        continue;
      }
      if (ch === '"' || ch === "'" || ch === "`") quote = ch;
      else if (ch === "(" || ch === "[" || ch === "{") depth += 1;
      else if (ch === ")" || ch === "]" || ch === "}") {
        if (depth === 0) {
          args.push(text.slice(start, k).trim());
          return args;
        }
        depth -= 1;
      } else if (ch === "," && depth === 0) {
        args.push(text.slice(start, k).trim());
        start = k + 1;
      }
    }
    return args;
  }

  const LITERAL = /^(?:"([^"\\\n]*)"|'([^'\\\n]*)'|`([^`$\\\n]*)`)$/;
  /**
   * A written path cut back to the longest part that stands in this folder, or null. A path written whole (`strict`) whose
   * first folder under the top one does not stand is another namespace's ("data/segment-0001.bin" inside a package) and
   * names nothing here.
   */
  function standing(written, strict = false) {
    let parts = written.replace(/^\.\.\//, "").replace(/^\.\//, "").split("/").filter((part) => part && part !== ".");
    if (!parts.length || !TOPS.has(parts[0])) return null;
    if (strict && parts.length > 1 && !exists(parts.slice(0, 2).join("/"))) return null;
    while (parts.length && !exists(parts.join("/"))) parts = parts.slice(0, -1);
    return parts.length ? parts.join("/") : null;
  }

  /** The paths `file` names (see the head of this file). */
  function namedPaths(file) {
    const text = read(file), found = new Set();
    for (const match of text.matchAll(/path\.(?:join|resolve)\(/g)) {
      const pieces = [];
      for (const arg of argumentsAt(text, match.index + match[0].length)) {
        const literal = LITERAL.exec(arg);
        if (literal) pieces.push(literal[1] ?? literal[2] ?? literal[3]);
        else if (pieces.length) break; // a name made at run time: what is written before it stands for its folder
      }
      const joined = pieces.join("/").split("/").filter((part) => part && part !== "." && part !== "..");
      if (joined.length && TOPS.has(joined[0])) {
        const at = standing(joined.join("/"));
        if (at) found.add(at);
      }
    }
    for (const match of text.matchAll(/new URL\(\s*["']([^"']+)["']\s*,\s*import\.meta\.url\s*\)/g)) {
      const target = rel(path.resolve(path.dirname(file), match[1]));
      if (!target.startsWith("..") && exists(target)) found.add(target);
    }
    for (const match of text.matchAll(/["'`]((?:\.\.\/)?(?:data|tools|schema|docs|src|tests|deploy|vendor)\/[^"'`\s$]+)["'`]/g)) {
      const at = standing(match[1], true);
      if (at) found.add(at);
    }
    return found;
  }

  /** A Python tool's own imports under tools/ (each tools/lib module and each sibling tool it imports), itself among them. */
  function pythonClosure(tool) {
    const seen = new Set(), todo = [path.join(root, tool)];
    while (todo.length) {
      const file = todo.pop();
      if (seen.has(file) || !existsSync(file)) continue;
      seen.add(file);
      const text = read(file);
      for (const match of text.matchAll(/^\s*from\s+((?:tools\.)?lib(?:\.\w+)?)\s+import\s+([\w, ()]+)|^\s*import\s+((?:tools\.)?lib\.\w+)/gm)) {
        const module = (match[1] || match[3]).replace(/^tools\./, "");
        const base = path.join(root, "tools", ...module.split("."));
        if (existsSync(`${base}.py`)) todo.push(`${base}.py`);
        for (const name of (match[2] || "").replace(/[()]/g, "").split(",").map((one) => one.trim()).filter(Boolean)) {
          if (existsSync(path.join(base, `${name}.py`))) todo.push(path.join(base, `${name}.py`));
        }
      }
      for (const match of text.matchAll(/^\s*(?:from\s+(\w+)\s+import|import\s+(\w+))/gm)) {
        const name = match[1] || match[2];
        for (const candidate of [path.join(root, "tools", `${name}.py`), path.join(root, "tools", "lib", `${name}.py`)]) if (existsSync(candidate)) todo.push(candidate);
      }
    }
    return [...seen].map(rel);
  }

  /** The data, schema and test files a Python tool names by a written path. */
  function pythonNamed(tool) {
    const found = new Set(), text = read(path.join(root, tool));
    for (const match of text.matchAll(/["']((?:data|schema|tests|docs)\/[^"'\s]+)["']/g)) {
      const at = standing(match[1], true);
      if (at) found.add(at);
    }
    for (const match of text.matchAll(/(?:ROOT|HERE|VIS|VISUALIZER|BASE|root)\s*\/\s*((?:["'][^"']+["']\s*\/?\s*)+)/g)) {
      const parts = [...match[1].matchAll(/["']([^"']+)["']/g)].map((one) => one[1]);
      const at = parts.length && TOPS.has(parts[0].split("/")[0]) ? standing(parts.join("/")) : null;
      if (at) found.add(at);
    }
    return found;
  }

  /** What one test file rests on: a sorted list of paths from this folder (files, or folders standing for every file in them). */
  function testRestsOn(testFile) {
    const full = path.resolve(root, testFile), text = read(full), name = rel(full);
    const closure = [...importClosure(full)];
    const deps = new Set([name, ...closure.map(rel)]);
    const helpers = [full, ...closure.filter((file) => /\.m?js$/.test(file) && /^(tests|tools)\//.test(rel(file)) && !HUBS.has(rel(file)))];
    for (const helper of helpers) for (const named of namedPaths(helper)) deps.add(named);
    // The tools it starts, with what they rest on in turn.
    const tools = new Set([...deps].filter((one) => /^tools\/[^/]+\.(py|mjs|sh)$/.test(one) || /^tools\/lib\/[^/]+\.py$/.test(one)));
    for (const match of text.matchAll(/["']([\w.-]+\.(?:py|mjs|sh))["']/g)) if (exists(`tools/${match[1]}`)) tools.add(`tools/${match[1]}`);
    // A Python script written in the test, with tools/ on its path: the modules it imports.
    for (const match of text.matchAll(/(?:^|[\s;"'`[,])(?:import\s+(\w+)|from\s+(\w+)\s+import)\b/g)) {
      const module = match[1] || match[2];
      for (const candidate of [`tools/${module}.py`, `tools/lib/${module}.py`]) if (exists(candidate)) tools.add(candidate);
    }
    for (const tool of tools) {
      deps.add(tool);
      if (tool.endsWith(".py")) {
        for (const one of pythonClosure(tool)) {
          deps.add(one);
          for (const named of pythonNamed(one)) deps.add(named);
        }
      } else if (tool.endsWith(".mjs") && !HUBS.has(tool)) {
        for (const one of importClosure(path.join(root, tool))) {
          deps.add(rel(one));
          if (!HUBS.has(rel(one))) for (const named of namedPaths(one)) deps.add(named);
        }
        for (const named of namedPaths(path.join(root, tool))) deps.add(named);
      }
    }
    // A test that names tools/ as a whole to reach the tools it names rests on those tools, not on every tool.
    if (tools.size) deps.delete("tools");
    // The whole page, where the test builds it or starts what does.
    const took = new Set();
    const own = helpers.map((file) => read(file)).join("\n");
    for (const match of own.matchAll(/\{([^{}]*)\}\s*(?:from\s*["'][./]*tools\/lib\/build_page\.mjs["']|=\s*await\s+import\(\s*["'][./]*tools\/lib\/build_page\.mjs["']\s*\))/g)) {
      for (const one of match[1].split(",")) took.add(one.trim().split(/\s+as\s+|:/)[0].trim());
    }
    const startsPage = [...tools].some((tool) => /^tools\/(export_page|serve|stage_site|build_view_page)\.mjs$/.test(tool));
    if ([...took].some((one) => PAGE_BUILDERS.has(one)) || startsPage) {
      for (const one of ["src", "vendor", "tools/lib/build_page.mjs"]) deps.add(one);
      for (const named of namedPaths(path.join(root, "tools", "lib", "build_page.mjs"))) deps.add(named);
    } else if ([...took].some((one) => !CONSTANTS.has(one))) {
      // Its readers of the page's data (the shapes' packs, the benches, the replays): the data folders it names.
      for (const named of namedPaths(path.join(root, "tools", "lib", "build_page.mjs"))) if (named.startsWith("data/")) deps.add(named);
    }
    return [...deps].filter((one) => one && one !== ".").sort();
  }

  /** Every Node test file of tests/, by its path from this folder. */
  function testFiles() {
    return readdirSync(path.join(root, "tests")).filter((one) => one.endsWith(".test.mjs")).sort().map((one) => `tests/${one}`);
  }

  /** The whole map: each test file and what it rests on. */
  function testMap() {
    return Object.fromEntries(testFiles().map((file) => [file, testRestsOn(file)]));
  }

  /** Whether a change to `file` reaches something a test rests on (`deps`): the file itself, or a folder holding it. */
  function reaches(deps, file) {
    return deps.some((one) => file === one || file.startsWith(`${one}/`));
  }

  return { importClosure, namedPaths, pythonClosure, pythonNamed, testRestsOn, testFiles, testMap, reaches };
}

const here = mapAt(ROOT);
export const { importClosure, namedPaths, pythonClosure, pythonNamed, testRestsOn, testFiles, testMap, reaches } = here;
