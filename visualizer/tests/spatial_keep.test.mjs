// The keep of a play package's data files in the visitor's browser (src/lenses/spatial_keep.js), and a package's address
// through the page's files block (src/core/files.js), held without a browser: on a Cache Storage of the test's own (each
// match a fresh answer, as the browser's), the bound and the browser's estimate, the order packages are let go in (the
// least lately used, whole, never the one in use), several packages opened in turn in one page's life held to one bound,
// a put refused, a Cache Storage that refuses to open, a kept copy with wrong bytes, and nothing touched before the first
// use. Then through the resolver the page's own `pagePackage`
// (src/ui/viewer.js) returns, read by the reader's own array store: on a site's public page whose block names the
// package, its files are fetched from the store, a data file read twice in a visit is fetched once and a second visit
// fetches none; on the unlisted page and a local page, and for a package the block gives no entry, nothing is kept and
// Cache Storage is never opened. Each is planted a fault its row must find: the page's resolver as it was before this
// head (`stagedOnly` handing on `kind` and `read` alone), and a keep given on every page.
//
// Its seconds: about 1, most of it importing the viewer's page (no browser, no server, no package packed: a run's index of
// the test's own, read by the reader's ArrayStore). Its reason: the keep is a module of its own, and the one place it reaches
// the reader is the page's (pagePackage, stagedOnly), which no other Node test makes.
//
//   node --test tests/spatial_keep.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { HOST_DEFAULTS, HOST_FORMAT, hostProfile } from "../src/core/host.js";
import { FILES_ELEMENT, FILES_FORMAT, readFiles } from "../src/core/files.js";
import { httpResolver } from "../src/spatial/resolver.js";
import { ArrayStore, sha256 } from "../src/spatial/arrays.js";
import { KEEP_FORMAT, KEEP_MOST, KEEP_PREFIX, PACKAGE_MOST, ROOM_SHARE, packageKeep } from "../src/lenses/spatial_keep.js";

// The viewer's element, as the page defines it, with a stand-in for the browser's registry (nothing else of a browser).
const defined = new Map();
globalThis.HTMLElement ??= class {};
globalThis.customElements ??= { define: (name, made) => defined.set(name, made), get: (name) => defined.get(name) ?? null };
await import("../src/ui/viewer.js");
const Viewer = defined.get("cells-viewer");

const H1 = "11111111111111111111111111111111", H2 = "22222222222222222222222222222222", H3 = "33333333333333333333333333333333";
const UUID = "0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d";
const bytesOf = (n, seed = 1) => Uint8Array.from({ length: n }, (_, k) => (k * 31 + seed * 7) % 251);

/**
 * A Cache Storage of the test's own over `store` (name -> Map(address -> { bytes, headers })), shared by every visit made
 * on it: each `match` a fresh answer, as the browser's. `refuse` plants a fault: "open" (a private window), "put" (no room).
 * It counts what was asked of it.
 */
function cacheStorage(store = new Map(), { refuse = null } = {}) {
  const asked = { keys: 0, open: [], put: 0 };
  const cacheOf = (name) => {
    const entries = store.get(name);
    return {
      async match(address) {
        const found = store.get(name) === entries ? entries.get(String(address)) : null;
        return found ? new Response(found.bytes.slice(), { headers: found.headers }) : undefined;
      },
      async put(address, response) {
        asked.put += 1;
        if (refuse === "put" && !String(address).endsWith("/record")) throw new DOMException("The quota has been exceeded.", "QuotaExceededError");
        entries.set(String(address), { bytes: new Uint8Array(await response.arrayBuffer()), headers: [...response.headers] });
      },
      async delete(address) {
        return entries.delete(String(address));
      },
    };
  };
  return {
    store,
    asked,
    async keys() {
      asked.keys += 1;
      return [...store.keys()];
    },
    async open(name) {
      asked.open.push(name);
      if (refuse === "open") throw new DOMException("The operation is insecure.", "SecurityError");
      if (!store.has(name)) store.set(name, new Map());
      return cacheOf(name);
    },
    async delete(name) {
      return store.delete(name);
    },
  };
}

/** The bytes a store holds, files and records, as a browser's estimate counts them. */
const used = (store) => [...store.values()].reduce((sum, entries) => sum + [...entries.values()].reduce((part, found) => part + found.bytes.byteLength, 0), 0);
/** The files (not records) one cache of a store holds. */
const filesIn = (store, hash) => [...(store.get(`${KEEP_PREFIX}${hash}`)?.keys() ?? [])].filter((address) => address.includes("/sha256/")).length;
/** A browser's estimate over a store: `quota`, and what the store uses as `usage`. */
const estimate = (store, quota) => ({ estimate: async () => ({ quota, usage: used(store) }) });

test("the keep: nothing touched before its first use; files kept by digest; the bound, from the browser's estimate; the least lately opened package let go first and whole, never the one open", async () => {
  // Made, and not used: Cache Storage untouched.
  const store = new Map(), untouched = cacheStorage(store);
  const idle = packageKeep(H1, { caches: untouched });
  assert.equal(idle.name, `${KEEP_PREFIX}${H1}`);
  assert.deepEqual(untouched.asked, { keys: 0, open: [], put: 0 }, "a keep made opens nothing");
  assert.equal(packageKeep("not a hash", { caches: untouched }), null);
  assert.equal(packageKeep(H1, { caches: null }), null, "no Cache Storage: no keep");
  assert.equal(packageKeep(H1, { caches: {} }), null);

  // The bound with no estimate: three packages at the cap.
  assert.equal(KEEP_MOST, 3 * PACKAGE_MOST);
  assert.equal(PACKAGE_MOST, 268435456);
  const roomy = packageKeep(H1, { caches: cacheStorage(new Map()) });
  await roomy.get("ab");
  assert.equal(roomy.account().limit, KEEP_MOST);
  // A browser whose estimate leaves the site little room: half of it.
  const small = packageKeep(H1, { caches: cacheStorage(new Map()), storage: { estimate: async () => ({ quota: 10000, usage: 4000 }) } });
  await small.get("ab");
  assert.equal(small.account().limit, ROOM_SHARE * 6000);
  const failing = packageKeep(H1, { caches: cacheStorage(new Map()), storage: { estimate: async () => Promise.reject(new Error("no")) } });
  await failing.get("ab");
  assert.equal(failing.account().limit, KEEP_MOST, "an estimate that fails says nothing");

  // Three packages, each opened on a visit of its own (a page's life each: a Cache Storage of its own over one store), the
  // browser's quota 1,000 bytes.
  const visit = (hash, at) => packageKeep(hash, { caches: cacheStorage(store), storage: estimate(store, 1000), now: () => at });
  const quota = (n) => ({ estimate: async () => ({ quota: n, usage: used(store) }) });
  const one = packageKeep(H1, { caches: cacheStorage(store), storage: quota(1000), now: () => 1 });
  await one.put("d1", bytesOf(200).buffer);
  assert.equal(await one.get("d1").then((found) => found.byteLength), 200, "kept and found by its digest");
  assert.equal(await one.get("other"), undefined, "a digest not kept is not found");
  const two = packageKeep(H2, { caches: cacheStorage(store), storage: quota(1000), now: () => 2 });
  await two.put("d2", bytesOf(200).buffer);
  // The first package opened again later: the second is now the least lately opened.
  const again = packageKeep(H1, { caches: cacheStorage(store), storage: quota(1000), now: () => 3 });
  assert.equal((await again.get("d1")).byteLength, 200, "the second visit finds what the first kept");
  assert.deepEqual(JSON.parse(new TextDecoder().decode(store.get(`${KEEP_PREFIX}${H1}`).get("https://keep.invalid/record").bytes)), { format: KEEP_FORMAT, bytes: 200, opened: 3 });
  // The third: 400 kept, and a bound of half the room (the quota of 1,000 less the site's use, its records too, plus what is
  // kept): a little under 500.
  const three = packageKeep(H3, { caches: cacheStorage(store), storage: quota(1000), now: () => 4 });
  await three.put("d3", bytesOf(200, 3).buffer);
  const bound = three.account().limit;
  assert.ok(bound >= 400 && bound < 500, `the bound ${bound}`);
  assert.deepEqual(three.account().released, [`${KEEP_PREFIX}${H2}`], "the least lately opened package let go first");
  assert.equal(store.has(`${KEEP_PREFIX}${H2}`), false, "whole");
  assert.equal(filesIn(store, H1), 1, "the one opened since stays");
  await three.put("d4", bytesOf(200, 4).buffer);
  assert.deepEqual(three.account().released, [`${KEEP_PREFIX}${H2}`, `${KEEP_PREFIX}${H1}`], "then the next");
  // Over the bound with every other package let go: not kept, and nothing more of it; the one open is never let go.
  await three.put("d5", bytesOf(200, 5).buffer);
  assert.equal(three.account().full, true);
  assert.equal(filesIn(store, H3), 2, "the open package keeps what it kept");
  assert.equal(await three.get("d5"), undefined);
  await three.put("d6", bytesOf(10, 6).buffer);
  assert.equal(await three.get("d6"), undefined, "nothing more of it in this page's life");
  // A cache of the keep's own name with no record is let go at the first use; a cache of another name is never touched.
  store.set(`${KEEP_PREFIX}${H2}`, new Map([["https://keep.invalid/sha256/x", { bytes: bytesOf(5), headers: [] }]]));
  store.set("someone-else", new Map());
  const fresh = visit(H1, 5);
  await fresh.get("x");
  assert.ok(fresh.account().released.includes(`${KEEP_PREFIX}${H2}`));
  assert.equal(store.has("someone-else"), true);
});

test("the keep in one page's life: packages opened in turn share one count, each stamped as it is used again, so the bound holds and the least lately used goes first; one let go and used again begins again", async () => {
  // One page, one Cache Storage, a quota of 1,000 bytes: a bound of 500. A, then B, then A again, then C, then B again.
  const store = new Map(), caches = cacheStorage(store);
  let clock = 0;
  const options = { caches, storage: { estimate: async () => ({ quota: 1000, usage: used(store) }) }, now: () => clock };
  const [a, b, c] = [H1, H2, H3].map((hash) => packageKeep(hash, options));
  const total = () => [H1, H2, H3].reduce((sum, hash) => sum + (store.has(`${KEEP_PREFIX}${hash}`) ? [...store.get(`${KEEP_PREFIX}${hash}`).entries()].filter(([address]) => address.includes("/sha256/")).reduce((part, [, found]) => part + found.bytes.byteLength, 0) : 0), 0);
  clock = 1;
  await a.put("a1", bytesOf(200, 1).buffer);
  const bound = a.account().limit;
  assert.equal(bound, 500);
  clock = 2;
  await b.put("b1", bytesOf(200, 2).buffer);
  // A again, later than B: its put takes the whole over the bound, and B, the least lately used, is let go, whole.
  clock = 3;
  await a.put("a2", bytesOf(150, 3).buffer);
  assert.ok(total() <= bound, `the whole kept, ${total()} bytes, stays within the bound of ${bound}`);
  assert.deepEqual(a.account().released, [`${KEEP_PREFIX}${H2}`], "B let go, not A, which is in use");
  assert.equal(filesIn(store, H1), 2);
  // B used again: what it kept is gone, and it begins again; what it keeps now is counted with the rest.
  clock = 4;
  assert.equal(await b.get("b1"), undefined);
  await b.put("b2", bytesOf(100, 4).buffer);
  assert.equal(filesIn(store, H2), 1);
  assert.ok(total() <= bound);
  // C: A was last used at 3 and B at 4, so A goes first.
  clock = 5;
  await c.put("c1", bytesOf(200, 5).buffer);
  assert.ok(total() <= bound, `${total()} within ${bound}`);
  assert.deepEqual(c.account().released, [`${KEEP_PREFIX}${H2}`, `${KEEP_PREFIX}${H1}`], "then A, the least lately used of the two");
  assert.deepEqual([filesIn(store, H1), filesIn(store, H2), filesIn(store, H3)], [0, 1, 1]);
  // Each package's record says when it was last used.
  const record = (hash) => JSON.parse(new TextDecoder().decode(store.get(`${KEEP_PREFIX}${hash}`).get("https://keep.invalid/record").bytes));
  assert.deepEqual([record(H2).opened, record(H3).opened], [4, 5]);
  assert.deepEqual([record(H2).bytes, record(H3).bytes], [100, 200]);
});

test("the keep refused: a put the browser refuses, a Cache Storage that will not open; and a kept copy with wrong bytes let go and fetched", async () => {
  // A put refused (no room): nothing thrown, nothing more kept of the package in the page's life, the file read all the same.
  const store = new Map(), full = cacheStorage(store, { refuse: "put" });
  const refused = packageKeep(H1, { caches: full });
  await assert.doesNotReject(refused.put("d1", bytesOf(64).buffer));
  assert.equal(refused.account().full, true);
  assert.equal(refused.account().stored, 0);
  assert.equal(filesIn(store, H1), 0);
  // Cache Storage that refuses to open (a private window): no keep, nothing thrown, nothing found.
  const closed = cacheStorage(new Map(), { refuse: "open" });
  const shut = packageKeep(H1, { caches: closed });
  await assert.doesNotReject(shut.put("d1", bytesOf(64).buffer));
  assert.equal(await shut.get("d1"), undefined);
  await assert.doesNotReject(shut.delete("d1"));
  assert.equal(shut.account().off, true);

  // Through the reader's resolver: a kept copy that is not its digest's bytes is let go and the file fetched, then kept
  // as fetched; the next visit is served the right bytes from the keep.
  const right = bytesOf(96), digest = await sha256(right.buffer), fetched = [];
  const fetch = async (url) => (fetched.push(url), new Response(right.slice(), { status: 200, headers: { "content-length": String(right.length) } }));
  const shared = new Map([[`${KEEP_PREFIX}${H1}`, new Map([[`https://keep.invalid/sha256/${digest}`, { bytes: bytesOf(96, 9), headers: [["x-cells-bytes", "96"]] }], ["https://keep.invalid/record", { bytes: new TextEncoder().encode(JSON.stringify({ format: KEEP_FORMAT, bytes: 96, opened: 1 })), headers: [] }]])]]);
  const index = { resources: { "data/a.bin": { byte_length: 96, sha256: digest } }, arrays: {} };
  const first = packageKeep(H1, { caches: cacheStorage(shared) });
  await new ArrayStore({ index, file: "runs/one/replay.json", resolver: httpResolver("/r/store/p/demo", { fetch, keep: first }) }).read("data/a.bin");
  assert.deepEqual(fetched, ["/r/store/p/demo/runs/one/data/a.bin"], "the wrong copy was not given: the file was fetched");
  assert.deepEqual([first.account().found, first.account().letGo, first.account().stored], [1, 1, 1]);
  const second = packageKeep(H1, { caches: cacheStorage(shared) });
  const store2 = new ArrayStore({ index, file: "runs/one/replay.json", resolver: httpResolver("/r/store/p/demo", { fetch, keep: second }) });
  await store2.read("data/a.bin");
  assert.equal(fetched.length, 1, "the next visit fetches nothing");
  assert.deepEqual([...new Uint8Array(store2.resources.get("data/a.bin").buffer)], [...right]);
});

// ---- through the page's own resolver

/** A release of the test's own: its page's files and its store's, answered by a fetch that counts what was asked. */
function site({ entry = true } = {}) {
  const data = { "runs/one/data/a.bin": bytesOf(80, 1), "runs/one/data/b.bin": bytesOf(48, 2) };
  const files = new Map([["packages/index.json", new TextEncoder().encode(JSON.stringify({ format: "cells.visualizer.packages@1", packages: [{ id: "demo", title: "Demo", level: "play" }] }))]]);
  // The same package where each page finds it: beside a release's page (and a local page's), in the store, and at
  // an unlisted experiment's own address.
  for (const [name, bytes] of Object.entries(data)) for (const at of ["packages/demo", `/r/store/${H1}/demo`, `/experiments/${UUID}/package`]) files.set(`${at}/${name}`, bytes);
  const asked = [];
  const fetch = async (url) => {
    asked.push(String(url));
    const bytes = files.get(String(url));
    return bytes ? new Response(bytes.slice(), { status: 200, headers: { "content-length": String(bytes.length) } }) : new Response("not here", { status: 404 });
  };
  const block = { format: FILES_FORMAT, store: "/r/store/", files: entry ? { "packages/demo/": H1, "cards.json": H2 } : { "cards.json": H2 } };
  return { data, asked, fetch, block };
}

/**
 * A page of a kind ("public", "unlisted", "local", or null for the artifact's), its head holding `block`, as the viewer reads
 * it. The local page's server word names its folder relative to the page ("packages/"), so that a block's entry names it:
 * only the keep's own rule (keepFor: a site's public page alone) keeps a local page from a keep.
 */
function pageOf(kind, block) {
  const head = new Map(block ? [[FILES_ELEMENT, { getAttribute: (name) => (name === "type" ? "application/json" : null), textContent: JSON.stringify(block) }]] : []);
  const document = { getElementById: (id) => head.get(id) ?? null, querySelector: (selector) => (kind === "local" && selector === 'meta[name="cells-packages"]' ? { content: "packages/" } : null) };
  const viewer = Object.create(Viewer.prototype);
  Object.defineProperty(viewer, "ownerDocument", { value: document });
  viewer.host = kind === "public" ? hostProfile(JSON.stringify({ format: HOST_FORMAT, release: "v99", links: "query", api: null, packages: "packages/" })) : kind === "unlisted" ? hostProfile(JSON.stringify({ format: HOST_FORMAT, release: "v99", links: "query", api: null, kind: "unlisted" })) : HOST_DEFAULTS;
  viewer.files = readFiles(document);
  return viewer;
}

/** Every data file of the test's run read through a resolver by the reader's own array store, `times` stores one after another (a run read again after its arrays were let go). */
async function readData(resolver, data, times = 1) {
  const resources = {};
  for (const [name, bytes] of Object.entries(data)) resources[name.slice("runs/one/".length)] = { byte_length: bytes.length, sha256: await sha256(bytes.buffer) };
  for (let k = 0; k < times; k += 1) {
    const store = new ArrayStore({ index: { resources, arrays: {} }, file: "runs/one/replay.json", resolver });
    for (const name of Object.keys(resources)) await store.read(name);
    for (const [name, bytes] of Object.entries(data)) assert.deepEqual([...new Uint8Array(store.resources.get(name.slice("runs/one/".length)).buffer)], [...bytes], name);
  }
}

/** With `caches` as the page's Cache Storage, and `fetch` and `location` as its own, run `fn`. */
async function inPage({ caches, fetch, pathname = "/" }, fn) {
  const before = { caches: globalThis.caches, fetch: globalThis.fetch, location: globalThis.location };
  Object.assign(globalThis, { caches, fetch, location: { pathname, search: "", href: `https://cells.test${pathname}` } });
  try {
    return await fn();
  } finally {
    Object.assign(globalThis, before);
  }
}

const dataAsked = (asked) => asked.filter((url) => url.endsWith(".bin"));

/** What a public page's two visits of the package fetch: { first, second } (the data files each fetched), and the keep's account. */
async function publicVisits({ plant = null } = {}) {
  const store = new Map(), { data, asked, fetch, block } = site();
  const visit = async (times) => {
    const caches = cacheStorage(store);
    return inPage({ caches, fetch }, async () => {
      const page = pageOf("public", block);
      if (plant === "before") page.stagedOnly = (id, resolver) => ({ kind: resolver.kind, read: async (file, options) => ((await page.pagePackagesRead()).packages.some((item) => item.id === id) ? resolver.read(file, options) : Promise.reject(new Error("unlisted"))) });
      const pack = page.pagePackage("demo");
      const from = asked.length;
      await readData(pack.resolver, data, times);
      return { fetched: dataAsked(asked.slice(from)), pack };
    });
  };
  const first = await visit(2), second = await visit(1);
  return { first, second, data };
}

test("a site's public page: its package fetched from the store, a data file read twice in a visit fetched once, and a second visit fetches none (planted: the page's resolver as before, which never reaches the keep)", async () => {
  const { first, second, data } = await publicVisits();
  const names = Object.keys(data).map((name) => `/r/store/${H1}/demo/${name}`);
  assert.deepEqual(first.fetched, names, "the first visit fetches each data file once, from the store, though the run read it twice");
  assert.deepEqual(second.fetched, [], "the second visit fetches no data file");
  assert.equal(first.pack.keep.name, `${KEEP_PREFIX}${H1}`, "the package's keep is named by its hash in the store");
  assert.deepEqual([first.pack.keep.account().stored, first.pack.keep.account().found], [2, 2]);
  assert.deepEqual([second.pack.keep.account().found, second.pack.keep.account().stored], [2, 0]);
  // The card names a file by its path inside the package: the waits' own counts are by that path.
  assert.deepEqual([...first.pack.fetches.asked.keys()], Object.keys(data));
  assert.ok([...first.pack.fetches.asked.values()].every((count) => count === 1));
  // Planted: the page's resolver as it was before this head, which hands on `kind` and `read` alone.
  const before = await publicVisits({ plant: "before" });
  assert.notDeepEqual(before.second.fetched, [], "the planted resolver is found: the keep never reached, the second visit fetches again");
  assert.equal(before.first.fetched.length, 4, "and the first fetches each data file each time it is read");
});

test("nothing is kept on the unlisted page, on a local page, on the artifact's page, or for a package the block gives no entry, and Cache Storage is never opened (planted: a keep given on every page)", async () => {
  const twice = async (kind, { entry = true, plant = false } = {}) => {
    const { data, asked, fetch, block } = site({ entry }), caches = cacheStorage(new Map());
    return inPage({ caches, fetch, pathname: kind === "unlisted" ? `/experiments/${UUID}/` : "/" }, async () => {
      const page = pageOf(kind, block);
      // Planted: a keep given on every page.
      if (plant) page.keepFor = () => packageKeep(H1);
      const pack = kind === "unlisted" ? page.unlistedPackage() : page.pagePackage("demo");
      if (!pack) return { pack: null, opened: caches.asked.open.length, keys: caches.asked.keys };
      await readData(pack.resolver, data, 2);
      return { pack, fetched: dataAsked(asked), opened: caches.asked.open.length, keys: caches.asked.keys, keeps: Boolean(pack.resolver.keeps) };
    });
  };
  // The unlisted page: its own package's resolver gives no keep, and it has no package of the release to give one to.
  const unlisted = await twice("unlisted");
  assert.equal(unlisted.keeps, false);
  assert.equal(unlisted.fetched.length, 4, "each read fetched");
  assert.deepEqual([unlisted.opened, unlisted.keys], [0, 0]);
  await inPage({ caches: cacheStorage(new Map()), fetch: site().fetch, pathname: `/experiments/${UUID}/` }, async () => {
    const page = pageOf("unlisted", site().block);
    assert.equal(page.pagePackage("demo"), null);
    assert.equal(page.keepFor("packages/demo/"), null);
  });
  // A local page (its server's word, no host profile), even with a block that names the package: no keep, every read fetched.
  const local = await twice("local");
  assert.equal(local.keeps, false);
  assert.equal(local.fetched.length, 4);
  assert.deepEqual([local.opened, local.keys], [0, 0]);
  // The artifact's page: no package at all.
  assert.equal((await twice(null)).pack, null);
  // A public page of a release staged before the store (no entry for the package): beside the page, as before, and no keep.
  const before = await twice("public", { entry: false });
  assert.equal(before.keeps, false);
  assert.deepEqual(before.fetched, ["packages/demo/runs/one/data/a.bin", "packages/demo/runs/one/data/b.bin", "packages/demo/runs/one/data/a.bin", "packages/demo/runs/one/data/b.bin"]);
  assert.deepEqual([before.opened, before.keys], [0, 0]);
  // No Cache Storage at all (an address that is not secure): no keep, the package plays as before.
  await inPage({ caches: undefined, fetch: site().fetch }, async () => {
    const pack = pageOf("public", site().block).pagePackage("demo");
    assert.equal(pack.keep, null);
    assert.equal(pack.resolver.keeps, false);
  });
  // A package the release's list does not name: refused unread, nothing fetched of it, Cache Storage not opened.
  const { fetch, block, asked } = site(), caches = cacheStorage(new Map());
  await inPage({ caches, fetch }, async () => {
    const pack = pageOf("public", block).pagePackage("other");
    await assert.rejects(pack.resolver.read("experiment_package.json"), /carries no package “other”/);
    await assert.rejects(pack.resolver.read("runs/one/data/a.bin", { sha256: "ab" }), /carries no package “other”/);
  });
  assert.deepEqual(asked, ["packages/index.json"]);
  assert.deepEqual([caches.asked.open.length, caches.asked.keys], [0, 0]);
  // Planted: a keep given on every page. The local page keeps, and the row finds it.
  const planted = await twice("local", { plant: true });
  assert.ok(planted.keeps && planted.opened > 0 && planted.fetched.length < 4, `the planted keep on the local page is found: ${JSON.stringify(planted.fetched)}`);
});
