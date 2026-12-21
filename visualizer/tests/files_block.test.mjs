// The files block (src/core/files.js): where a release keeps the files its page fetches, in the site's store. Held without
// a browser, on blocks of the test's own: each rule of the address (an exact file key, then the longest folder key, else
// the path as it is), the one form a path is looked up in, a query and a fragment carried over, a path that is no path
// relative to the base left as it is, a block read once for a document, and each way a block is refused (as no block,
// with its problem, nothing thrown). Then the loaders the page forms addresses with (loadBeside, loadRun, loadPart),
// which ask for a file at its block's address and name it by its path, and ask exactly as before where a page has no
// block. Last, the page's links to itself: formed from its own location, so that a page with a base address (a site's
// root page, whose base is its release's folder) does not send them into that folder; no script under src/ (but
// src/spatial/) forms an address as a bare "?…" or "#…". About a third of a second, most of it importing the vesicle view
// and reading the scripts under src/.
//
//   node --test tests/files_block.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { FILES_ELEMENT, FILES_FORMAT, FILES_NONE, addressOf, entryOf, filesBlock, readFiles } from "../src/core/files.js";
import { loadBeside } from "../src/lenses/protein_shelves.js";
import { loadPart, loadRun } from "../src/replay/source.js";
import { entryAddress } from "../src/lenses/vesicle.js";
import { readFileSync, readdirSync } from "node:fs";

const A = "0123456789abcdef0123456789abcdef", B = "fedcba9876543210fedcba9876543210", C = "00112233445566778899aabbccddeeff";
const block = (files, more = {}) => JSON.stringify({ format: FILES_FORMAT, store: "/r/store/", files, ...more });
const BLOCK = filesBlock(block({ "shapes/pack-animals-ions-2.json": A, "packages/demo-patch/": B, "packages/demo-patch/runs/one/replay.json": C, "runs/": A }));
/** A document of the test's own: its head's elements by id (its files block where given), and no page-carried file. */
const pageWith = (text, type = "application/json") => {
  let asked = 0;
  const element = text === null ? null : { getAttribute: (name) => (name === "type" ? type : null), textContent: text };
  return { getElementById: (id) => (asked++, id === FILES_ELEMENT ? element : null), querySelector: () => null, asked: () => asked };
};

test("an address through the block: an exact file key, then the longest folder key, else the path as it is", () => {
  assert.equal(BLOCK.problem, null);
  // A file key: the store, its hash, and the file's own last segment.
  assert.equal(addressOf("shapes/pack-animals-ions-2.json", BLOCK), `/r/store/${A}/pack-animals-ions-2.json`);
  // A path under a folder key: the folder's own last segment, then the rest of the path.
  assert.equal(addressOf("packages/demo-patch/experiment_package.json", BLOCK), `/r/store/${B}/demo-patch/experiment_package.json`);
  assert.equal(addressOf("packages/demo-patch/runs/two/data/a.bin", BLOCK), `/r/store/${B}/demo-patch/runs/two/data/a.bin`);
  // The folder itself (the base a package's resolver is given).
  assert.equal(addressOf("packages/demo-patch/", BLOCK), `/r/store/${B}/demo-patch/`);
  // An exact file key first, under a folder key too.
  assert.equal(addressOf("packages/demo-patch/runs/one/replay.json", BLOCK), `/r/store/${C}/replay.json`);
  // The longest folder key the path begins with.
  const nested = filesBlock(block({ "runs/": A, "runs/deep/": B }));
  assert.equal(addressOf("runs/deep/x.json", nested), `/r/store/${B}/deep/x.json`);
  assert.equal(addressOf("runs/other/x.json", nested), `/r/store/${A}/runs/other/x.json`);
  assert.deepEqual(entryOf("runs/deep/", nested), { key: "runs/deep/", hash: B, address: `/r/store/${B}/deep/` });
  // A path with no entry is asked as it is; so is a folder key's name without its slash, and a path above a folder key.
  for (const path of ["packages/index.json", "cards.json", "packages/demo-patch", "packages/other/x.json"]) assert.equal(addressOf(path, BLOCK), path, path);
  // Two files of the same bytes and different names: one hash's folder, each under its own name.
  const same = filesBlock(block({ "a/one.json": A, "b/two.json": A }));
  assert.deepEqual([addressOf("a/one.json", same), addressOf("b/two.json", same)], [`/r/store/${A}/one.json`, `/r/store/${A}/two.json`]);
  // A store at the site's root is a store.
  assert.equal(addressOf("cards.json", filesBlock(block({ "cards.json": A }, { store: "/" }))), `/${A}/cards.json`);
});

test("an asked path is brought to the block's one form before it is looked up, and a query or fragment is carried over", () => {
  assert.equal(addressOf("./shapes/pack-animals-ions-2.json", BLOCK), `/r/store/${A}/pack-animals-ions-2.json`);
  assert.equal(addressOf("shapes/./pack-animals-ions-2.json", BLOCK), `/r/store/${A}/pack-animals-ions-2.json`);
  assert.equal(addressOf("shapes/x/../pack-animals-ions-2.json", BLOCK), `/r/store/${A}/pack-animals-ions-2.json`);
  assert.equal(addressOf("shapes/pack-animals-ions-2.json?v=2#top", BLOCK), `/r/store/${A}/pack-animals-ions-2.json?v=2#top`);
  assert.equal(addressOf("packages/demo-patch/a.bin#x", BLOCK), `/r/store/${B}/demo-patch/a.bin#x`);
  // No path relative to the base, or the base itself: never looked up, asked exactly as given.
  for (const path of ["/shapes/pack-animals-ions-2.json", "//cdn.example/x.json", "https://cells.example/shapes/pack-animals-ions-2.json", "data:application/json,{}", "blob:x", "../shapes/pack-animals-ions-2.json", "shapes/../../shapes/pack-animals-ions-2.json", "shapes//pack-animals-ions-2.json", "shapes\\pack-animals-ions-2.json", "", "./", "?x=1", "shapes/x/.."]) {
    assert.equal(addressOf(path, BLOCK), path, JSON.stringify(path));
  }
  // A key no longer than a name of an object's own is a key like any other: no inherited name is an entry.
  assert.equal(addressOf("constructor", BLOCK), "constructor");
  assert.equal(addressOf("__proto__/x.json", BLOCK), "__proto__/x.json");
});

test("a page with no block, and a block the page cannot read, ask every path as it is: the problem kept, nothing thrown", () => {
  // No block: the artifact, the local server, a file on disk, and Node with no document.
  assert.equal(readFiles(pageWith(null)), FILES_NONE);
  assert.equal(readFiles(undefined), FILES_NONE);
  assert.equal(readFiles({ querySelector: () => null }), FILES_NONE, "a document of a test's own with no getElementById");
  assert.equal(readFiles({ getElementById() { throw new Error("no"); } }), FILES_NONE);
  assert.equal(addressOf("shapes/pack-animals-ions-2.json", FILES_NONE), "shapes/pack-animals-ions-2.json");
  assert.equal(addressOf("shapes/pack-animals-ions-2.json"), "shapes/pack-animals-ions-2.json", "Node's own: no document, no block");
  // Each way a block is refused: as no block, with what was wrong.
  const refused = {
    "not JSON": ["{", /is not JSON/],
    "not an object": ["[1]", /is not an object/],
    "null": ["null", /is not an object/],
    "another format": [JSON.stringify({ format: "cells.visualizer.files@2", store: "/r/store/", files: {} }), /format is not cells\.visualizer\.files@1/],
    "no format": [JSON.stringify({ store: "/r/store/", files: {} }), /format is not/],
    "a store that is not absolute": [block({}, { store: "r/store/" }), /store is not an absolute path/],
    "a store of another site": [block({}, { store: "//other.example/store/" }), /store is not/],
    "a store with a scheme": [block({}, { store: "https://other.example/store/" }), /store is not/],
    "a store with no closing slash": [block({}, { store: "/r/store" }), /store is not/],
    "a store that climbs": [block({}, { store: "/r/../store/" }), /store is not/],
    "a store with a query": [block({}, { store: "/r/store?/" }), /store is not/],
    "a store with a backslash": [block({}, { store: "/r\\store/" }), /store is not/],
    "no store": [JSON.stringify({ format: FILES_FORMAT, files: {} }), /store is not/],
    "files not an object": [block([]), /files is not an object/],
    "no files": [JSON.stringify({ format: FILES_FORMAT, store: "/r/store/" }), /files is not an object/],
    "a hash too short": [block({ "a.json": A.slice(1) }), /hash for "a\.json" is not 32 lower-case hex/],
    "a hash in capitals": [block({ "a.json": A.toUpperCase() }), /is not 32 lower-case hex/],
    "a hash not a string": [block({ "a.json": 7 }), /is not 32 lower-case hex/],
    "a key with a leading ./": [block({ "./a.json": A }), /key "\.\/a\.json" is not a safe relative path/],
    "a key with a leading /": [block({ "/a.json": A }), /is not a safe relative path/],
    "a key with ..": [block({ "a/../b.json": A }), /is not a safe relative path/],
    "a key with an empty segment": [block({ "a//b.json": A }), /is not a safe relative path/],
    "a key with a query": [block({ "a.json?x": A }), /is not a safe relative path/],
    "a key with a fragment": [block({ "a.json#x": A }), /is not a safe relative path/],
    "a key with a percent sign": [block({ "a%2e%2e/b.json": A }), /is not a safe relative path/],
    "a key with a backslash": [block({ "a\\..\\b.json": A }), /is not a safe relative path/],
    "a key with a space": [block({ "a b.json": A }), /is not a safe relative path/],
    "a key with a colon": [block({ "javascript:x": A }), /is not a safe relative path/],
    "an empty key": [block({ "": A }), /is not a safe relative path/],
    "a folder key of the base": [block({ "/": A }), /is not a safe relative path/],
  };
  for (const [what, [text, says]] of Object.entries(refused)) {
    let read;
    assert.doesNotThrow(() => (read = filesBlock(text)), what);
    assert.equal(read.format, null, what);
    assert.equal(read.files, null, what);
    assert.match(read.problem, says, what);
    assert.equal(addressOf("a.json", read), "a.json", what);
    // Read from a page: the same, as no block.
    assert.match(readFiles(pageWith(text)).problem, says, what);
  }
  assert.match(readFiles(pageWith(block({ "a.json": A }), "text/plain")).problem, /not a JSON block/);
  // Within the format's major, what a reader does not know is left aside.
  const more = filesBlock(JSON.stringify({ format: FILES_FORMAT, store: "/r/store/", files: { "a.json": A }, written: "by a later staging", sizes: {} }));
  assert.equal(more.problem, null);
  assert.equal(addressOf("a.json", more), `/r/store/${A}/a.json`);
  // An empty block is a block: every path asked as it is.
  assert.equal(filesBlock(block({})).problem, null);
  assert.equal(addressOf("a.json", filesBlock(block({}))), "a.json");
});

test("a block is read once for a document", () => {
  const page = pageWith(block({ "a.json": A }));
  const first = readFiles(page), second = readFiles(page);
  assert.equal(first, second);
  assert.equal(page.asked(), 1);
  assert.equal(addressOf("a.json", first), `/r/store/${A}/a.json`);
});

test("the loaders ask for a file at its block's address and name it by its path; with no block they ask exactly as before", async () => {
  const shelves = { format: "x" }, page = pageWith(block({ "proteins/ecoli.json": A, "runs/": B }));
  const asked = [];
  const fetcher = async (url) => (asked.push(url), { ok: !String(url).includes("missing"), status: String(url).includes("missing") ? 404 : 200, json: async () => shelves });
  // loadBeside: every file published beside the page (shelves, members, machines, shapes and their packs, the cards, the
  // laws' claims, a body model's machine) goes through it.
  assert.equal(await loadBeside("proteins/ecoli.json", { root: page, fetcher }), shelves);
  assert.equal(await loadBeside("proteins/ecoli.json", { root: pageWith(null), fetcher }), shelves);
  await assert.rejects(loadBeside("runs/missing.json", { root: page, fetcher }), /^Error: runs\/missing\.json answered 404$/, "named by its path");
  assert.deepEqual(asked.splice(0), [`/r/store/${A}/ecoli.json`, "proteins/ecoli.json", `/r/store/${B}/runs/missing.json`]);
  // A file the page carries is read from the page, by its path, whatever the block says.
  const carried = { ...page, querySelector: (selector) => (selector.includes('data-file="proteins/ecoli.json"') ? { textContent: '{"carried":true}' } : null) };
  assert.deepEqual(await loadBeside("proteins/ecoli.json", { root: carried, fetcher }), { carried: true });
  assert.deepEqual(asked, []);
  // loadRun and loadPart: a run's file and its parts' files, by the block's address, named by their paths.
  const entry = { id: "one", file: "runs/missing-one.json" };
  await assert.rejects(loadRun(entry, { root: page, fetcher }), /^Error: runs\/missing-one\.json answered 404$/);
  await assert.rejects(loadRun(entry, { root: pageWith(null), fetcher }), /^Error: runs\/missing-one\.json answered 404$/);
  const run = { id: "one", entry: { parts: [{ id: "vm", file: "runs/missing-one.vm.json" }] }, parts: new Map([["vm", { file: "runs/missing-one.vm.json" }]]) };
  await assert.rejects(loadPart(run, "vm", { root: page, fetcher }), /^Error: runs\/missing-one\.vm\.json \(the part vm\) answered 404$/);
  await assert.rejects(loadPart(run, "vm", { root: pageWith(null), fetcher }), /answered 404$/);
  assert.deepEqual(asked, [`/r/store/${B}/runs/missing-one.json`, "runs/missing-one.json", `/r/store/${B}/runs/missing-one.vm.json`, "runs/missing-one.vm.json"]);
});

// ---- the page's links to itself

const ROOT = new URL("../", import.meta.url);
/** Every script under src/ but src/spatial/ (the reader's, watched), as [path, text]. */
const SOURCES = readdirSync(new URL("src/", ROOT), { recursive: true })
  .filter((name) => name.endsWith(".js") && !name.startsWith("spatial/"))
  .map((name) => [`src/${name}`, readFileSync(new URL(`src/${name}`, ROOT), "utf8")]);
/**
 * An address formed as a bare query or fragment: an href, src or action given or set as "?…" or "#…", or "?" joined to
 * more. ("#" joined to more is how the page names an element to find, `'#' + id`, not an address.)
 */
const BARE = /\b(?:href|src|action)\s*[:=]\s*["'`][?#]|["'`]\?["'`]\s*\+/;
/** Each place in `sources` ([path, text]) that forms an address as a bare "?…" or "#…", as "path:line". */
const bareAddresses = (sources) => sources.flatMap(([name, text]) => text.split("\n").flatMap((line, k) => (BARE.test(line) ? [`${name}:${k + 1}`] : [])));

/**
 * What is not so of a link formed by `form(query, location)`, on a site's root page (served at /, its base its release's
 * folder) and on a page with no base: each must lead to the page's own address with that query.
 */
function linkFindings(form) {
  const query = { entry: "gard.assembly", scale: "assembly" }, page = "https://cells.test/?lens=origin&entry=vesicle#origin";
  const own = "https://cells.test/?entry=gard.assembly&scale=assembly", found = [];
  for (const [where, base] of [["a page with a base address", "https://cells.test/r/v9/"], ["a page with none", page]]) {
    const led = new URL(form(query, page), base).href;
    if (led !== own) found.push(`${where}: ${led}`);
  }
  return found;
}

test("the page's links to itself are formed from its location: the vesicle view's link to the catalysis entry stays on the page where a base address points into the release's folder, and no script under src/ forms an address as a bare ?… or #… (planted: the bare ?… it was)", () => {
  assert.deepEqual(linkFindings(entryAddress), []);
  // Planted: the link as it was, a bare "?…", which a page with a base address sends into the release's folder.
  assert.deepEqual(linkFindings((query) => "?" + new URLSearchParams(query)), ["a page with a base address: https://cells.test/r/v9/?entry=gard.assembly&scale=assembly"]);
  assert.ok(SOURCES.length > 100, `the scripts read: ${SOURCES.length}`);
  assert.deepEqual(bareAddresses(SOURCES), [], "no script under src/ forms a bare address");
  assert.deepEqual(bareAddresses([["src/lenses/vesicle.js", `h("a", { href: "?" + new URLSearchParams({ entry: id, scale: "assembly" }) }, words)`]]), ["src/lenses/vesicle.js:1"], "the planted bare address is found");
});
