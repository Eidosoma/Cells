// The keep of a play package's data files in the visitor's browser (src/lenses/spatial_keep.js), a package's address
// through the page's files block (src/core/files.js), and About's part on what the browser keeps (src/ui/about.js,
// KeptPart), held without a browser, on a Cache Storage of the test's own (each match a fresh answer, as the browser's):
// nothing touched before the first use and the bound from the browser's estimate; the order packages are let go in across
// visits (the least lately used, whole, never the one in use); several packages used in turn in one page's life held to
// one bound; a put refused, a Cache Storage that refuses to open, a kept copy with wrong bytes; what is kept summed, and
// forgotten; two pages of one browser held to one bound by what the store holds, and a page that waits for another's lock.
// Then through the resolver the page's own `pagePackage` (src/ui/viewer.js) returns, read by the reader's own
// array store: on a site's public page whose block names the package, its files are fetched from the store, a data file
// read twice in a visit is fetched once and a second visit fetches none; on the unlisted page and a local page, and for a
// package the block gives no entry, nothing is kept and Cache Storage is never opened. Last, About: on a site's public page
// it says how much is kept, read as it opens, and forgets it at a press while the open package goes on playing; on every
// other page it has no such part and asks Cache Storage nothing.
//
// Each row is planted the faults it must find, here in the file: a keep begun as it is made, and a bound that ignores the
// estimate; a lock that holds nobody, records read once, a package off the count before it is gone; the most lately used package let go first, the one in use let go, and a cache with no record kept; a package
// not stamped when used again, a count for each package, and a package let go not begun again at its next use; a sum through the page's count (which lets go), and a forgetting that goes on keeping; the page's resolver as it
// was before the keep (`stagedOnly` handing on `kind` and `read` alone); a keep given on every page; `keepsHere` without
// its public check, and without its block check. A fault inside the keep is planted by putting a method of its exported
// Ledger or Kept in place for the row, and back after.
//
// Its seconds: about 1, most of it importing the viewer's page (no browser, no server, no package packed: a run's index of
// the test's own, read by the reader's ArrayStore, and About's panel made on a document of the test's own). Its reason:
// the keep is a module of its own, and the places it reaches are the page's (pagePackage, stagedOnly, About), which no
// other Node test makes.
//
//   node --test tests/spatial_keep.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { HOST_DEFAULTS, HOST_FORMAT, hostProfile } from "../src/core/host.js";
import { FILES_ELEMENT, FILES_FORMAT, readFiles } from "../src/core/files.js";
import { httpResolver } from "../src/spatial/resolver.js";
import { ArrayStore, sha256 } from "../src/spatial/arrays.js";
import { readFileSync } from "node:fs";
import { KEEP_FORMAT, KEEP_MOST, KEEP_PREFIX, Kept, LOCK, LOCK_WAIT, Ledger, OLD_PREFIX, PACKAGE_MOST, ROOM_SHARE, forgetKept, keepStorage, keptNow, packageKeep } from "../src/lenses/spatial_keep.js";
import { fetchWords } from "../src/lenses/spatial_fetch.js";
import { AboutPart, KEPT_WORDS, aboutOf } from "../src/ui/about.js";

/**
 * A lock manager of the test's own, as far as the keep asks one (Web Locks): `request(name, { signal }, held)`, each name
 * one holder at a time, in the order asked; a signal that aborts before the lock is had takes the asking back.
 */
function lockManager() {
  const last = new Map();
  return {
    request(name, { signal } = {}, held) {
      const before = last.get(name) ?? Promise.resolve();
      let mine;
      const taken = new Promise((resolve, reject) => {
        signal?.addEventListener("abort", () => reject(signal.reason), { once: true });
        before.then(() => (signal?.aborted ? reject(signal.reason) : resolve()));
      });
      const done = taken.then(() => (mine = Promise.resolve(held({ name, mode: "exclusive" }))));
      last.set(name, Promise.allSettled([before, done]));
      return done;
    },
  };
}
// Node 24 has Web Locks; an older one is given the test's own, as every browser the viewer runs in has them.
if (typeof globalThis.navigator?.locks?.request !== "function") Object.defineProperty(globalThis, "navigator", { configurable: true, value: { ...(globalThis.navigator ?? {}), locks: lockManager() } });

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
 * on it: each `match` a fresh answer, as the browser's. `refuse` plants a fault: "open" (a private window), "put" (no room),
 * "keys" (a Cache Storage that will not list), "delete" (a cache the browser will not let go), or a function of a file's
 * address as it is put, true where that one is refused. It counts what was asked of it.
 */
function cacheStorage(store = new Map(), { refuse = null } = {}) {
  const asked = { keys: 0, open: [], put: 0, match: 0 };
  const cacheOf = (name) => {
    const entries = store.get(name);
    return {
      async match(address) {
        const found = store.get(name) === entries ? entries.get(String(address)) : null;
        return found ? new Response(found.bytes.slice(), { headers: found.headers }) : undefined;
      },
      async put(address, response) {
        asked.put += 1;
        if (!String(address).endsWith("/record") && (refuse === "put" || (typeof refuse === "function" && refuse(String(address))))) throw new DOMException("The quota has been exceeded.", "QuotaExceededError");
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
      if (refuse === "keys") throw new DOMException("The operation is insecure.", "SecurityError");
      return [...store.keys()];
    },
    /** A match in one cache by its name, which makes no cache (as the browser's `caches.match` with `cacheName`). */
    async match(address, { cacheName } = {}) {
      asked.match += 1;
      const found = store.get(cacheName)?.get(String(address));
      return found ? new Response(found.bytes.slice(), { headers: found.headers }) : undefined;
    },
    async open(name) {
      asked.open.push(name);
      if (refuse === "open") throw new DOMException("The operation is insecure.", "SecurityError");
      if (!store.has(name)) store.set(name, new Map());
      return cacheOf(name);
    },
    async delete(name) {
      if (refuse === "delete") return false;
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

/** A row's findings: `expect(ok, words)` adds `words` where `ok` is false. */
function findings() {
  const found = [];
  return { found, expect: (ok, words) => ok || found.push(words) };
}

/** `fn` run with `holder[name]` replaced by `make(original)` (a planted fault), and put back after. */
async function planted(holder, name, make, fn) {
  const own = Object.getOwnPropertyDescriptor(holder, name);
  Object.defineProperty(holder, name, { ...own, value: make(own.value) });
  try {
    return await fn();
  } finally {
    Object.defineProperty(holder, name, own);
  }
}

/** Nothing touched before the first use, and the bound from the browser's estimate: what is not so. */
async function boundFindings() {
  const { found, expect } = findings();
  // Made, and not used: Cache Storage untouched.
  const untouched = cacheStorage(new Map());
  const idle = packageKeep(H1, { caches: untouched });
  expect(idle.name === `${KEEP_PREFIX}${H1}`, `named ${idle.name}`);
  await new Promise((resolve) => setTimeout(resolve, 5)); // and not a little later either
  expect(JSON.stringify(untouched.asked) === JSON.stringify({ keys: 0, open: [], put: 0, match: 0 }), `a keep made opens nothing: ${JSON.stringify(untouched.asked)}`);
  expect(packageKeep("not a hash", { caches: untouched }) === null && packageKeep(H1, { caches: null }) === null && packageKeep(H1, { caches: {} }) === null, "no keep for a hash that is none, or with no Cache Storage");
  expect(packageKeep(H1, { caches: untouched, locks: null }) === null && packageKeep(H1, { caches: untouched, locks: {} }) === null, "no keep where the browser has no Web Locks: its bound could not be held");
  // The bound with no estimate: three packages at the cap.
  expect(KEEP_MOST === 3 * PACKAGE_MOST && PACKAGE_MOST === 268435456, "three packages at the cap of 256 MiB");
  const roomy = packageKeep(H1, { caches: cacheStorage(new Map()) });
  await roomy.get("ab");
  expect(roomy.account().limit === KEEP_MOST, `with no estimate, KEEP_MOST: ${roomy.account().limit}`);
  // A browser whose estimate leaves the site little room: half of it.
  const small = packageKeep(H1, { caches: cacheStorage(new Map()), storage: { estimate: async () => ({ quota: 10000, usage: 4000 }) } });
  await small.get("ab");
  expect(small.account().limit === ROOM_SHARE * 6000, `half the room the estimate leaves: ${small.account().limit}`);
  const failing = packageKeep(H1, { caches: cacheStorage(new Map()), storage: { estimate: async () => Promise.reject(new Error("no")) } });
  await failing.get("ab");
  expect(failing.account().limit === KEEP_MOST, "an estimate that fails says nothing");
  return found;
}

test("the keep: nothing touched before its first use; the bound, from the browser's estimate (planted: a keep begun as it is made; a bound that ignores the estimate)", async () => {
  assert.deepEqual(await boundFindings(), []);
  const eager = await planted(Ledger.prototype, "package", (original) => function (name) {
    const kept = original.call(this, name);
    kept.ready();
    return kept;
  }, boundFindings);
  assert.ok(eager.some((words) => words.startsWith("a keep made opens nothing")), `the planted beginning is found: ${eager}`);
  const ignoring = await planted(Ledger.prototype, "measure", () => async function () {
    this.limit = KEEP_MOST;
  }, boundFindings);
  assert.deepEqual(ignoring, ["half the room the estimate leaves: 805306368"], "the planted bound is found");
});

/** Three packages, each on a visit of its own (a page's life each, over one store): what is not so of the order they are let go in. */
async function orderFindings() {
  const { found, expect } = findings();
  const store = new Map();
  const quota = (n) => ({ estimate: async () => ({ quota: n, usage: used(store) }) });
  const visit = (hash, at) => packageKeep(hash, { caches: cacheStorage(store), storage: quota(1000), now: () => at });
  const one = visit(H1, 1);
  await one.put("d1", bytesOf(200).buffer);
  expect((await one.get("d1"))?.byteLength === 200, "kept and found by its digest");
  expect((await one.get("other")) === undefined, "a digest not kept is not found");
  const two = visit(H2, 2);
  await two.put("d2", bytesOf(200).buffer);
  // The first package opened again later: the second is now the least lately opened.
  const again = visit(H1, 3);
  expect((await again.get("d1"))?.byteLength === 200, "the second visit finds what the first kept");
  const record = JSON.parse(new TextDecoder().decode(store.get(`${KEEP_PREFIX}${H1}`).get("https://keep.invalid/record").bytes));
  expect(JSON.stringify(record) === JSON.stringify({ format: KEEP_FORMAT, bytes: 200, opened: 3 }), `its record stamped as opened again: ${JSON.stringify(record)}`);
  // The third: 400 kept, and a bound of half the room (the quota of 1,000 less the site's use, its records too, plus what is
  // kept): a little under 500.
  const three = visit(H3, 4);
  await three.put("d3", bytesOf(200, 3).buffer);
  const bound = three.account().limit;
  expect(bound >= 400 && bound < 500, `the bound ${bound}`);
  expect(JSON.stringify(three.account().released) === JSON.stringify([`${KEEP_PREFIX}${H2}`]), `the least lately opened let go first: ${three.account().released}`);
  expect(!store.has(`${KEEP_PREFIX}${H2}`), "whole");
  expect(filesIn(store, H1) === 1, "the one opened since stays");
  await three.put("d4", bytesOf(200, 4).buffer);
  expect(JSON.stringify(three.account().released) === JSON.stringify([`${KEEP_PREFIX}${H2}`, `${KEEP_PREFIX}${H1}`]), `then the next: ${three.account().released}`);
  // Over the bound with every other package let go: not kept, and nothing more of it; the one open is never let go.
  await three.put("d5", bytesOf(200, 5).buffer);
  expect(three.account().full === true, "full");
  expect(filesIn(store, H3) === 2, `the open package keeps what it kept: ${filesIn(store, H3)}`);
  expect((await three.get("d5")) === undefined, "a file over the bound is not kept");
  await three.put("d6", bytesOf(10, 6).buffer);
  expect((await three.get("d6")) === undefined, "nothing more of it in this page's life");
  // A cache of the keep's own name with no record is let go at the first use; a cache of another name is never touched.
  store.set(`${KEEP_PREFIX}${H2}`, new Map([["https://keep.invalid/sha256/x", { bytes: bytesOf(5), headers: [] }]]));
  store.set("someone-else", new Map());
  const fresh = visit(H1, 5);
  await fresh.get("x");
  expect(fresh.account().released.includes(`${KEEP_PREFIX}${H2}`), "a cache with no record let go");
  expect(store.has("someone-else"), "another name never touched");
  return found;
}

test("the keep across visits: the least lately opened package let go first and whole, then the next, never the one open; a cache with no record let go (planted: the most lately used let go first; the one in use let go; a cache with no record kept)", async () => {
  assert.deepEqual(await orderFindings(), []);
  const recordless = await planted(Ledger.prototype, "unread", () => async function () { return true; }, orderFindings);
  assert.deepEqual(recordless, ["a cache with no record let go"], "the planted keeping of a cache with no record is found");
  const newest = await planted(Ledger.prototype, "leastLately", () => function (name) {
    let newest = null;
    for (const [other, its] of this.entries) if (other !== name && (!newest || its.opened > newest[1].opened)) newest = [other, its];
    return newest?.[0] ?? null;
  }, orderFindings);
  assert.ok(newest.some((words) => words.startsWith("the least lately opened let go first")), `the planted order is found: ${newest}`);
  const itself = await planted(Ledger.prototype, "leastLately", (original) => function (name) {
    return original.call(this, name) ?? (this.entries.has(name) ? name : null);
  }, orderFindings);
  assert.ok(itself.some((words) => words.startsWith("the open package keeps what it kept")), `the planted letting go of the one in use is found: ${itself}`);
});

/** One page, one Cache Storage, a quota of 1,000 bytes (a bound of 500): A, B, A again, C, B again, A again. What is not so. */
async function oneLifeFindings() {
  const { found, expect } = findings();
  const store = new Map(), caches = cacheStorage(store);
  let clock = 0;
  const options = { caches, storage: { estimate: async () => ({ quota: 1000, usage: used(store) }) }, now: () => clock };
  const [a, b, c] = [H1, H2, H3].map((hash) => packageKeep(hash, options));
  const total = () => [H1, H2, H3].reduce((sum, hash) => sum + [...(store.get(`${KEEP_PREFIX}${hash}`)?.entries() ?? [])].filter(([address]) => address.includes("/sha256/")).reduce((part, [, kept]) => part + kept.bytes.byteLength, 0), 0);
  const released = () => c.account().released.map((name) => name.slice(KEEP_PREFIX.length));
  clock = 1;
  await a.put("a1", bytesOf(200, 1).buffer);
  const bound = a.account().limit;
  expect(bound === 500, `the bound ${bound}`);
  clock = 2;
  await b.put("b1", bytesOf(200, 2).buffer);
  // A used again (read, not added to): stamped, so that B is now the least lately used.
  clock = 3;
  expect((await a.get("a1"))?.byteLength === 200, "A finds what it kept");
  // C: its put takes the whole over the bound; B, the least lately used, is let go, whole, not A.
  clock = 4;
  await c.put("c1", bytesOf(200, 3).buffer);
  expect(total() <= bound, `the whole kept, ${total()} bytes, within the bound of ${bound} after C`);
  expect(JSON.stringify(released()) === JSON.stringify([H2]), `B let go, the least lately used: ${released()}`);
  // B used again: what it kept is gone, and it begins again; what it keeps now is counted with the rest.
  clock = 5;
  expect((await b.get("b1")) === undefined, "B's kept file gone with it");
  await b.put("b2", bytesOf(100, 4).buffer);
  expect(filesIn(store, H2) === 1, `B begun again keeps its new file: ${filesIn(store, H2)}`);
  expect(total() <= bound, `${total()} within ${bound} after B again`);
  // A again, adding: C was last used at 4 and B at 5, so C goes.
  clock = 6;
  await a.put("a2", bytesOf(150, 5).buffer);
  expect(total() <= bound, `${total()} within ${bound} after A again`);
  expect(JSON.stringify(released()) === JSON.stringify([H2, H3]), `then C, the least lately used of the two: ${released()}`);
  expect(JSON.stringify([filesIn(store, H1), filesIn(store, H2), filesIn(store, H3)]) === JSON.stringify([2, 1, 0]), "A's two files and B's one kept");
  // Each package's record says its bytes and when it was last used.
  const record = (hash) => JSON.parse(new TextDecoder().decode(store.get(`${KEEP_PREFIX}${hash}`)?.get("https://keep.invalid/record")?.bytes ?? new TextEncoder().encode("null")));
  expect(JSON.stringify([record(H1), record(H2)].map((one) => [one?.bytes, one?.opened])) === JSON.stringify([[350, 6], [100, 5]]), `the records: ${JSON.stringify([record(H1), record(H2)])}`);
  return found;
}

test("the keep in one page's life: packages used in turn share one count, each stamped as it is used again, so the bound holds and the least lately used goes first; one let go and used again begins again (planted: not stamped when used again; a count for each package; a package let go not begun again)", async () => {
  assert.deepEqual(await oneLifeFindings(), []);
  const unbegun = await planted(Kept.prototype, "reset", (original) => function () {
    if (this.made) return;
    this.made = true;
    original.call(this);
  }, oneLifeFindings);
  assert.ok(unbegun.some((words) => words.startsWith("B begun again keeps its new file")), `the planted package not begun again is found: ${unbegun}`);
  const unstamped = await planted(Kept.prototype, "use", () => function () {
    return undefined;
  }, oneLifeFindings);
  assert.ok(unstamped.some((words) => words.startsWith("B let go, the least lately used")), `the planted stamp is found: ${unstamped}`);
  const apart = await planted(Ledger.prototype, "package", (original) => function (name) {
    return original.call(new Ledger(this.caches, { storage: this.storage, now: this.now }), name);
  }, oneLifeFindings);
  assert.ok(apart.some((words) => words.startsWith("B begun again keeps its new file")), `the planted count for each package is found: ${apart}`);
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
  const store1 = new ArrayStore({ index, file: "runs/one/replay.json", resolver: httpResolver("/r/store/p/demo", { fetch, keep: first }) });
  await store1.read("data/a.bin");
  assert.equal(store1.keeping, 96, "handed on while it is being kept");
  await allKept(store1);
  assert.deepEqual(fetched, ["/r/store/p/demo/runs/one/data/a.bin"], "the wrong copy was not given: the file was fetched");
  assert.deepEqual([first.account().found, first.account().letGo, first.account().stored], [1, 1, 1]);
  const second = packageKeep(H1, { caches: cacheStorage(shared) });
  const store2 = new ArrayStore({ index, file: "runs/one/replay.json", resolver: httpResolver("/r/store/p/demo", { fetch, keep: second }) });
  await store2.read("data/a.bin");
  assert.equal(fetched.length, 1, "the next visit fetches nothing");
  assert.deepEqual([...new Uint8Array(store2.resources.get("data/a.bin").buffer)], [...right]);
  // A browser slow to keep: a read waits for it once more than 16 MiB are on their way there, and is given then.
  const nine = new Uint8Array(9 << 20), large = { byte_length: nine.length, sha256: await sha256(nine.buffer) }, slow = [], had = [];
  const resolver = { keeps: true, read: async () => nine.slice().buffer, kept: () => new Promise((resolve) => slow.push(resolve)) };
  const store3 = new ArrayStore({ index: { resources: { a: large, b: large }, arrays: {} }, file: "runs/one/replay.json", resolver });
  const reads = ["a", "b"].map((name) => store3.read(name).then(() => had.push(name)));
  for (let k = 0; k < 200 && slow.length < 2; k += 1) await new Promise((resolve) => setTimeout(resolve, 5));
  assert.deepEqual([had.length, slow.length], [1, 2], "the first given, the second waits");
  for (const done of slow) done();
  await Promise.all(reads);
  await allKept(store3);
});

/** Until the page's keep has every file a store handed it. */
async function allKept(store) {
  for (let k = 0; k < 400 && store.keeping; k += 1) await new Promise((resolve) => setTimeout(resolve, 5));
  assert.equal(store.keeping, 0);
}

/** The bytes of the files (not the records) a store holds under a prefix: what is there, whatever any page says of it. */
const heldBytes = (store, prefix = KEEP_PREFIX) => [...store].filter(([name]) => name.startsWith(prefix)).reduce((sum, [, entries]) => sum + [...entries].filter(([address]) => address.includes("/sha256/")).reduce((part, [, found]) => part + found.bytes.byteLength, 0), 0);
/** The bytes the records of a store say. */
const saidBytes = (store) => [...store].filter(([name]) => name.startsWith(KEEP_PREFIX)).reduce((sum, [, entries]) => sum + (JSON.parse(new TextDecoder().decode(entries.get("https://keep.invalid/record")?.bytes ?? new TextEncoder().encode("{}"))).bytes ?? NaN), 0);

/**
 * Files asked for together, kept in one turn: a file that does not fit, and a file the browser refuses, each among others that
 * are kept. What the store holds against what its record says, as each file is put and after. What is not so.
 */
async function togetherFindings() {
  const { found, expect } = findings();
  for (const [what, quota, sizes, refused, kept] of [
    ["all fit", 2000, [300, 200, 100], [], 600],
    ["one does not fit", 2000, [300, 300, 600, 100], [], 600],
    ["one is refused", 2000, [300, 200, 100], [1], 400],
    ["all are refused", 2000, [300, 200, 100], [0, 1, 2], 0],
  ]) {
    const store = new Map(), locks = lockManager(), turns = [], short = [];
    const counting = { request: (...asked) => (turns.push(asked[0]), locks.request(...asked)) };
    const refuse = (address) => {
      if (saidBytes(store) < heldBytes(store) + sizes[Number(address.at(-1))]) short.push(address);
      return refused.includes(Number(address.at(-1)));
    };
    const keep = packageKeep(H1, { caches: cacheStorage(store, { refuse }), locks: counting, storage: { estimate: async () => ({ quota, usage: 0 }) } });
    await keep.get("none"); // begun, so that what is counted is the files' own turns
    turns.length = 0;
    await Promise.all(sizes.map((size, k) => keep.put(`f${k}`, bytesOf(size, k).buffer)));
    expect(turns.length === 1, `${what}: ${sizes.length} files asked for together took ${turns.length} turns`);
    expect(heldBytes(store) === kept, `${what}: ${heldBytes(store)} bytes of files kept, not ${kept}`);
    expect(saidBytes(store) === heldBytes(store), `${what}: the record says ${saidBytes(store)}, the files are ${heldBytes(store)}`);
    expect(!short.length, `${what}: a file put before its record counted it`);
    const { stored, full } = keep.account();
    expect(stored === filesIn(store, H1), `${what}: ${stored} said to be stored, ${filesIn(store, H1)} there`);
    expect(full === (what !== "all fit"), `${what}: ${full ? "nothing more" : "more"} kept after it`);
  }
  return found;
}

test("files asked for together are kept in one turn; where one does not fit or is refused the others stay, and the record says what is there (planted: a turn for each file; the refused not taken off the record; counted after they are put)", async () => {
  assert.deepEqual(await togetherFindings(), []);
  const each = await planted(Kept.prototype, "put", (original) => function (...file) {
    return (this.line = (this.line ?? Promise.resolve()).then(() => original.call(this, ...file)));
  }, togetherFindings);
  assert.ok(each.includes("all fit: 3 files asked for together took 3 turns"), `the planted turn for each file is found: ${each}`);
  const kept = await planted(Ledger.prototype, "write", (original) => async function (name, cache, entry) {
    if (entry.bytes >= (this.entries.get(name)?.bytes ?? 0)) await original.call(this, name, cache, entry);
  }, togetherFindings);
  assert.deepEqual(kept, ["one is refused: the record says 600, the files are 400", "all are refused: the record says 600, the files are 0"], "the planted count of refused files is found");
  const after = await planted(Ledger.prototype, "write", (original) => function (...record) {
    if (!this.entries.get(record[0])) return original.call(this, ...record);
    setTimeout(() => original.call(this, ...record), 2);
    return undefined;
  }, togetherFindings);
  assert.ok(after.includes("all fit: a file put before its record counted it"), `the planted late count is found: ${after}`);
});

/**
 * Pages of one browser, open at once: one store, one lock manager, a Cache Storage object and so a count of each page's own.
 * A review's finding of 23 December 2026, by its own numbers: a bound of 10,000 bytes, two pages that each keep 8,000 bytes
 * of one package in files of their own; and a package that will not be let go. What is there is read from the store, never
 * from what a page says. What is not so.
 */
async function pagesFindings({ locks = lockManager() } = {}) {
  const { found, expect } = findings();
  let clock = 0;
  const pageOn = (store, options = {}) => { const caches = cacheStorage(store, options); return { caches, keep: (hash) => packageKeep(hash, { caches, storage: { estimate: async () => ({ quota: 20000, usage: heldBytes(store) }) }, locks, now: () => (clock += 1) }) }; };
  const files = (letter, n = 8) => Array.from({ length: n }, (_, k) => [`${letter}${k}`, bytesOf(1000, k + 1).buffer]);
  const putAll = (keep, list) => Promise.all(list.map(([digest, buffer]) => keep.put(digest, buffer)));
  const level = async (store, words) => {
    const held = heldBytes(store), now = await keptNow({ caches: cacheStorage(store) });
    expect(held <= 10000, `${words}: ${held} bytes kept, over the bound of 10000`);
    expect(saidBytes(store) === held && now.bytes === held, `${words}: ${held} bytes kept, and the records say ${saidBytes(store)}`);
  };
  // One package, two pages at once, each its own files: together within the bound, and counted.
  const one = new Map(), [a, b] = [pageOn(one).keep(H1), pageOn(one).keep(H1)];
  await Promise.all([putAll(a, files("a")), putAll(b, files("b"))]);
  await level(one, "one package in two pages");
  expect(heldBytes(one) === 10000, `the bound used: ${heldBytes(one)}`);
  // The same files in two pages at once: kept once, counted once.
  const same = new Map();
  await Promise.all([pageOn(same).keep(H1), pageOn(same).keep(H1)].map((keep) => putAll(keep, files("a", 4))));
  await level(same, "the same files in two pages");
  expect(heldBytes(same) === 4000, `the same four files kept once: ${heldBytes(same)}`);
  // Two packages in two pages, more than the bound together: the one is let go for the other, and the page whose package
  // went keeps nothing more, so that the two never let go of each other's in turn; its reads go on and find nothing.
  const two = new Map(), [c, d] = [pageOn(two).keep(H1), pageOn(two).keep(H2)];
  await putAll(c, files("c"));
  await putAll(d, files("d"));
  await level(two, "two packages in two pages");
  expect(JSON.stringify([filesIn(two, H1), filesIn(two, H2)]) === "[0,8]", `the least lately used let go for the other: ${[filesIn(two, H1), filesIn(two, H2)]}`);
  await putAll(c, files("e"));
  await level(two, "the page whose package went, reading on");
  expect(filesIn(two, H1) === 0 && c.account().full === true && (await c.get("c1")) === undefined, "it keeps nothing more, and finds nothing");
  expect(filesIn(two, H2) === 8, "the other's stays");
  // A package the browser will not let go: still counted, never said to be let go, and the put ends.
  const stuck = new Map([[`${KEEP_PREFIX}${H1}`, new Map([...files("s").map(([digest, buffer]) => [`https://keep.invalid/sha256/${digest}`, { bytes: new Uint8Array(buffer), headers: [["x-cells-bytes", "1000"]] }]), ["https://keep.invalid/record", recordEntry(8000, 0)]])]]);
  const e = pageOn(stuck, { refuse: "delete" }).keep(H2);
  await putAll(e, files("e"));
  await level(stuck, "a package the browser will not let go");
  expect(filesIn(stuck, H1) === 8 && filesIn(stuck, H2) === 2 && e.account().released.length === 0 && e.account().full, `it stays, counted: ${JSON.stringify([filesIn(stuck, H1), filesIn(stuck, H2), e.account().released])}`);
  // A file the browser refuses, counted before it was put: taken off again.
  const refused = new Map(), f = pageOn(refused, { refuse: "put" }).keep(H1);
  await putAll(f, files("f", 2));
  await level(refused, "a file the browser refuses");
  // The keep's first form: its caches let go at the first use; where the browser will not, nothing is kept. Its bytes are in the sum until then.
  const before = () => new Map([[`${OLD_PREFIX}${H1}`, new Map([["https://keep.invalid/sha256/x", { bytes: bytesOf(9000), headers: [] }], ["https://keep.invalid/record", recordEntry(8000)]])]]);
  const old = before();
  expect((await keptNow({ caches: cacheStorage(old) })).bytes === 8000, "the first form's caches are in the sum");
  await putAll(pageOn(old).keep(H1), files("g", 2));
  expect(!old.has(`${OLD_PREFIX}${H1}`) && heldBytes(old) === 2000, `the first form's caches let go: ${[...old.keys()]}`);
  const held = before(), g = pageOn(held, { refuse: "delete" }).keep(H1);
  await putAll(g, files("g", 2));
  expect(heldBytes(held) === 0 && g.account().off, "where they will not go, nothing is kept beside them");
  const all = before(), done = await forgetKept({ caches: cacheStorage(all), locks });
  expect(all.size === 0 && done.left === 0, "and a forgetting lets them go");
  return found;
}

test("two pages of one browser at once: one bound and one count between them, by what the store holds; a package that will not go stays counted; the keep's first form let go (planted: no lock; the records read once in a page's life; a package off the count before it is gone)", async () => {
  assert.deepEqual(await pagesFindings(), []);
  assert.deepEqual(await pagesFindings({ locks: globalThis.navigator.locks }), [], "with the platform's own lock");
  const unlocked = await pagesFindings({ locks: { request: async (name, options, held) => held() } });
  assert.ok(unlocked.some((words) => words.startsWith("one package in two pages: 16000 bytes kept, over the bound")), `the planted lock that holds nobody is found: ${unlocked}`);
  const once = await planted(Ledger.prototype, "read", (original) => async function () {
    if (!this.planted) await original.call(this);
    this.planted = true;
  }, pagesFindings);
  assert.ok(once.some((words) => words.startsWith("one package in two pages: 16000 bytes kept, over the bound")), `the planted count of each page's own is found: ${once}`);
  const early = await planted(Ledger.prototype, "letGo", () => async function (name) {
    this.entries.delete(name);
    this.released.push(name);
    await this.caches.delete(name).catch(() => false);
    return true;
  }, pagesFindings);
  assert.ok(early.some((words) => words.startsWith("a package the browser will not let go: 16000 bytes kept, over the bound")), `the planted letting go is found: ${early}`);
});

/** A page whose lock another holds and does not let go: eight files of the package it plays, and a second package begun. What is not so. */
async function heldFindings() {
  const { found, expect } = findings();
  const store = new Map(), locks = lockManager(), caches = cacheStorage(store), wait = 40;
  let asked = 0;
  const counted = { request: (...args) => ((asked += 1), locks.request(...args)) };
  const keep = packageKeep(H1, { caches, locks: counted, wait });
  await keep.put("a", bytesOf(100).buffer);
  let free;
  const other = locks.request(LOCK, {}, () => new Promise((resolve) => (free = resolve)));
  await new Promise((resolve) => setTimeout(resolve, 0));
  asked = 0;
  expect((await keep.get("a"))?.byteLength === 100 && asked === 0, "a kept copy is read without the lock");
  // As the reader does: every file waits for its put. One wait for all of them, by how often the lock is asked for.
  await Promise.all([...Array.from({ length: 8 }, (_, k) => keep.put(`b${k}`, bytesOf(100, k).buffer)), packageKeep(H2, { caches }).get("x")]);
  await keep.put("c", bytesOf(100).buffer);
  await packageKeep(H3, { caches }).put("d", bytesOf(100).buffer);
  await keep.delete("b1");
  expect(asked === 1, `the lock asked for once while another page holds it, not once for each file: ${asked}`);
  expect(keep.account().late === true && filesIn(store, H1) === 1 && !store.has(`${KEEP_PREFIX}${H2}`), "nothing more kept");
  expect((await keep.get("a"))?.byteLength === 100, "what was kept before is read still");
  expect(JSON.stringify(await forgetKept({ caches })) === JSON.stringify({ released: [`${KEEP_PREFIX}${H1}`], left: 0 }), "a forgetting is done all the same");
  free();
  await other;
  return found;
}

test("another page that holds the lock: this one waits for it once, not once for each file, then plays on and keeps nothing more; a forgetting is done all the same (planted: a wait for each)", async () => {
  assert.deepEqual(await heldFindings(), []);
  const each = await planted(Ledger.prototype, "locked", (original) => async function (change) {
    try {
      return await original.call(this, change);
    } finally {
      this.late = false;
    }
  }, heldFindings);
  assert.ok(each.some((words) => /not once for each file: ([2-9]|\d\d)$/.test(words)), `the planted wait for each file is found: ${each}`);
  assert.ok(LOCK_WAIT >= 1000 && LOCK_WAIT <= 5000, "seconds, not minutes: the reader waits for each file it hands on");
});

/** A record of the keep's, as a package's cache holds it. */
const recordEntry = (bytes, opened = 1) => ({ bytes: new TextEncoder().encode(JSON.stringify({ format: KEEP_FORMAT, bytes, opened })), headers: [] });

/** What is kept, summed, and then forgotten, over a store of two packages, a cache of the keep's with no record and another's: what is not so. */
async function sumFindings() {
  const { found, expect } = findings();
  const store = new Map([
    [`${KEEP_PREFIX}${H1}`, new Map([["https://keep.invalid/sha256/a", { bytes: bytesOf(200), headers: [["x-cells-bytes", "200"]] }], ["https://keep.invalid/record", recordEntry(200)]])],
    [`${KEEP_PREFIX}${H2}`, new Map([["https://keep.invalid/record", recordEntry(100, 2)]])],
    [`${KEEP_PREFIX}${H3}`, new Map([["https://keep.invalid/sha256/b", { bytes: bytesOf(50), headers: [] }]])],
    ["someone-else", new Map()],
  ]);
  const caches = cacheStorage(store);
  // The sum: every package's record, read by name; nothing let go, no cache opened or made.
  const now = await keptNow({ caches });
  expect(JSON.stringify(now) === JSON.stringify({ bytes: 300, packages: 2 }), `the sum of the records: ${JSON.stringify(now)}`);
  expect(caches.asked.open.length === 0, `no cache opened for the sum: ${caches.asked.open}`);
  expect(store.size === 4, `nothing let go by the sum: ${[...store.keys()]}`);
  expect((await keptNow({ caches: null })) === null && (await keptNow({ caches: cacheStorage(new Map(), { refuse: "keys" }) })) === null, "no sum with no Cache Storage, or one that will not list");
  // A package of this page in use, then everything forgotten: every cache of the keep let go and no other, and nothing
  // more kept in this page's life, by that package or any made later.
  const open = packageKeep(H1, { caches });
  expect((await open.get("a"))?.byteLength === 200, "the open package finds what it kept");
  expect(!store.has(`${KEEP_PREFIX}${H3}`), "its first use let go of the cache with no record, as the keep does");
  const done = await forgetKept({ caches });
  expect(JSON.stringify(done) === JSON.stringify({ released: [H1, H2].map((hash) => `${KEEP_PREFIX}${hash}`), left: 0 }), `forgotten: ${JSON.stringify(done)}`);
  expect(JSON.stringify([...store.keys()]) === JSON.stringify(["someone-else"]), `another's cache never touched: ${[...store.keys()]}`);
  expect((await open.get("a")) === undefined, "the open package finds nothing kept: it fetches");
  await open.put("c", bytesOf(30).buffer);
  await packageKeep(H2, { caches }).put("d", bytesOf(30).buffer);
  expect(JSON.stringify([...store.keys()]) === JSON.stringify(["someone-else"]), `nothing more kept in this page's life: ${[...store.keys()]}`);
  expect(open.account().forgotten === true && open.account().off === false, "the account says forgotten, not refused");
  expect(JSON.stringify(await keptNow({ caches })) === JSON.stringify({ bytes: 0, packages: 0 }), "the sum then says nothing is kept");
  // A browser that will not let a cache go: said, not hidden.
  const stuck = cacheStorage(new Map([[`${KEEP_PREFIX}${H1}`, new Map([["https://keep.invalid/record", recordEntry(10)]])]]), { refuse: "delete" });
  expect(JSON.stringify(await forgetKept({ caches: stuck })) === JSON.stringify({ released: [], left: 1 }), "a cache the browser kept is counted as left");
  expect((await forgetKept({ caches: undefined })) === null, "no forgetting with no Cache Storage");
  return found;
}

test("what is kept, summed and forgotten: every package's record summed, no cache opened and nothing let go; then every cache of the keep let go and no other, the open package finding nothing kept, and nothing more kept in the page's life (planted: a sum through the page's count, which lets go; a forgetting that goes on keeping)", async () => {
  assert.deepEqual(await sumFindings(), []);
  const counted = await planted(Ledger.prototype, "sum", () => async function () {
    if (!(await this.ready())) return null;
    return { bytes: this.total(), packages: this.entries.size };
  }, sumFindings);
  assert.ok(counted.some((words) => words.startsWith("nothing let go by the sum")), `the planted sum is found: ${counted}`);
  const going = await planted(Ledger.prototype, "forget", () => async function () {
    const released = [];
    for (const name of await this.names()) if (await this.caches.delete(name)) released.push(name);
    this.entries.clear();
    for (const kept of this.packages.values()) kept.reset();
    return { released, left: 0 };
  }, sumFindings);
  assert.ok(going.some((words) => words.startsWith("nothing more kept in this page's life")), `the planted forgetting is found: ${going}`);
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
    await allKept(store);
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
  // The page's list, which says that the release carries the package, is asked for through the same waits, before any file of it.
  assert.deepEqual([...first.pack.fetches.asked.keys()], ["packages/index.json", ...Object.keys(data)]);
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

/**
 * A public page's package asked for its first data file while the page's list is answered as `steps` say, one step an ask:
 * "drop" (the browser's own failure, a TypeError), "cut" (a body that stops part way), a status, or "list" (the list; so is
 * every ask past the steps). `fn` is given the page, the package, the read, and what was asked for.
 */
async function listAnswered(steps, fn, { id = "demo", plant = null } = {}) {
  const { fetch: whole, block, asked, data } = site(), name = Object.keys(data)[0];
  const fetch = async (url, init) => {
    const step = String(url) === "packages/index.json" ? (steps.shift() ?? "list") : "list";
    if (step === "list") return whole(url, init);
    asked.push(String(url));
    if (step === "drop") throw new TypeError("Failed to fetch");
    if (step === "cut") {
      let pulls = 0;
      return new Response(new ReadableStream({ pull: (controller) => (pulls++ ? controller.error(new TypeError("network error")) : controller.enqueue(new TextEncoder().encode('{"format"'))) }), { status: 200 });
    }
    return new Response("not the list", { status: step });
  };
  return inPage({ caches: cacheStorage(new Map()), fetch }, async () => {
    const page = pageOf("public", block);
    // Planted: the list asked for once, through no waits, as before this head.
    if (plant === "asked once") page.pagePackagesRead = () => Viewer.prototype.pagePackagesRead.call(page);
    const pack = page.pagePackage(id), read = { settled: false, value: null, error: null };
    read.promise = pack.resolver.read(name).then((value) => Object.assign(read, { settled: true, value }), (error) => Object.assign(read, { settled: true, error }));
    await turns();
    return fn({ page, pack, read, asked, bytes: data[name], name });
  });
}
const turns = async () => {
  for (let k = 0; k < 25; k += 1) await new Promise((resolve) => setImmediate(resolve));
};
const listAsks = (asked) => asked.filter((url) => url === "packages/index.json").length;

test("a public page's list of its packages that did not arrive is asked for again, and the package read once it has: dropped, cut off part way, a 503 and a 429 (planted: the list asked for once)", async () => {
  const arrives = (step, plant) =>
    listAnswered([step], async ({ page, pack, read, asked, bytes }) => {
      const wait = pack.fetches.list()[0] ?? null, waited = { settled: read.settled, state: wait?.state, words: fetchWords(pack.fetches.list(), wait?.due - 1000), asked: [...asked] };
      pack.fetches.retry(); // its pause of a second, cut short
      await read.promise;
      const before = asked.length;
      await page.pagePackages();
      return { waited, value: read.value && [...new Uint8Array(read.value)], bytes: [...bytes], error: read.error, asks: listAsks(asked), again: asked.length - before, size: pack.fetches.size };
    }, { plant });
  for (const [step, reason] of [["drop", "Failed to fetch"], ["cut", "its bytes stopped arriving (network error)"], [503, "the server answered 503"], [429, "the server answered 429"]]) {
    const found = await arrives(step);
    assert.deepEqual(found.waited, { settled: false, state: "paused", words: `The page's list of replays could not be fetched (packages/index.json: ${reason}): tried 1 time; tried again in 1 s. Nothing is refused for it while it is waited for.`, asked: ["packages/index.json"] }, `${step}: waited for, nothing of the package asked for before it`);
    assert.equal(found.error, null, `${step}`);
    assert.deepEqual(found.value, found.bytes);
    assert.deepEqual([found.asks, found.again, found.size], [2, 0, 0], `${step}: asked twice, then kept for the page's life`);
  }
  const planted = await arrives("drop", "asked once");
  assert.match(planted.error?.says ?? "", /could not be read, so “demo” is not opened/, "the planted single ask is found: the package refused for a list that only failed to arrive");
});

test("a list dropped at every try is waited for and never refused; let go of meanwhile, it ends in an abort, and the next package asks afresh", async () => {
  await listAnswered(["drop", "drop", "drop", "drop", "drop"], async ({ page, pack, read, asked, bytes, name }) => {
    for (let k = 0; k < 3; k += 1) {
      pack.fetches.retry();
      await turns();
    }
    assert.deepEqual([read.settled, pack.fetches.held, pack.fetches.list()[0].tries], [false, true, 4], "past its pauses it waits for the visitor");
    // A second read of the package meanwhile waits on the same ask.
    const second = pack.resolver.read(name).catch((error) => error);
    await turns();
    assert.equal(listAsks(asked), 4);
    pack.fetches.end(); // the package's view let go (src/lenses/spatial.js, dispose)
    await read.promise;
    assert.equal(read.error?.name, "AbortError", "an abort, never a list that is not there");
    assert.equal((await second).name, "AbortError");
    // The next package has waits of its own: one drop more, then the list.
    const next = page.pagePackage("demo"), again = next.resolver.read(name);
    await turns();
    assert.equal(next.fetches.size, 1);
    next.fetches.retry();
    assert.deepEqual([...new Uint8Array(await again)], [...bytes]);
    assert.equal(listAsks(asked), 6);
  });
});

test("a list that is not there or is no list refuses the package at once, asked for once; a package it does not name is refused unread after a wait too", async () => {
  await listAnswered([404], async ({ pack, read, asked }) => {
    assert.match(read.error?.says ?? "", /could not be read, so “demo” is not opened: load the page again/);
    assert.deepEqual([read.error.code, pack.fetches.made, asked], ["path.missing", 0, ["packages/index.json"]]);
  });
  await listAnswered([200], async ({ pack, read, asked }) => {
    assert.match(read.error?.says ?? "", /could not be read/);
    assert.deepEqual([pack.fetches.made, asked], [0, ["packages/index.json"]]);
  });
  await listAnswered(["drop"], async ({ pack, read, asked }) => {
    pack.fetches.retry();
    await read.promise;
    assert.match(read.error?.says ?? "", /carries no package “other”/);
    assert.deepEqual(asked, ["packages/index.json", "packages/index.json"], "nothing of it fetched");
  }, { id: "other" });
});

// ---- the page's own data (src/ui/viewer.js, loadScene): asked for once, and again where that one request was lost

/** The page as it opens on its data file, whose asks are answered as `steps` say ("drop", "cut", a status; the data past them). */
async function sceneAnswered(steps, fn, { plant = null } = {}) {
  const asked = [], fetch = async (url, init) => {
    asked.push(String(url));
    const step = steps.shift() ?? "scene";
    if (init?.signal?.aborted) throw init.signal.reason;
    if (step === "drop") throw new TypeError("Failed to fetch");
    if (step === "cut") return new Response(new ReadableStream({ pulls: 0, pull(controller) { this.pulls++ ? controller.error(new TypeError("network error")) : controller.enqueue(new TextEncoder().encode('{"meta"')); } }), { status: 200 });
    return step === "scene" ? new Response(JSON.stringify({ meta: { of: "the map" } }), { status: 200 }) : new Response("", { status: step });
  };
  return inPage({ caches: cacheStorage(new Map()), fetch }, () => withDocument(async () => {
    const page = Object.assign(Object.create(Viewer.prototype), { querySelector: () => null, getAttribute: () => "scene.json", uncovered: 0 });
    page.about = { uncover: () => (page.uncovered += 1) }; // the site's cover, which stands over the page until it is put away
    for (const name of ["fallback", "hint"]) page[name] = Object.assign(document.createElement("p"), { hidden: name === "fallback", replaceChildren(...nodes) { this.children = nodes; } });
    const stop = new AbortController(), read = { scene: null, error: null };
    // Planted: asked for once, as before this head.
    if (plant === "asked once") page.loadScene = async (signal) => (await fetch("scene.json", { signal })).json();
    read.promise = page.loadScene(stop.signal).then((scene) => (read.scene = scene), (error) => (read.error = error));
    await turns();
    const says = () => (page.fallback.hidden ? "" : page.fallback.children[0].textContent);
    return fn({ page, read, asked, stop, says, offered: () => Boolean(byClass(page.fallback, "fallback-again") && !byClass(page.fallback, "fallback-again").hidden), press: () => byClass(page.fallback, "fallback-again").click() });
  }));
}

test("the page's data: an ordinary opening asks for it once and says nothing; dropped once, or cut part way, it is asked for again by itself; dropped every time, the page says so and “Try again” brings it; a file not there, and an abort, are what they were (planted: asked for once)", async () => {
  const scene = { meta: { of: "the map" } }, lost = "The map's data did not arrive.";
  await sceneAnswered([], ({ page, read, asked, says }) => assert.deepEqual([read.scene, asked, says(), page.hint.hidden, page.uncovered], [scene, ["scene.json"], "", false, 0]));
  for (const step of ["drop", "cut", 503])
    await sceneAnswered([step], async ({ page, read, asked, says, offered }) => {
      assert.deepEqual([read.scene, says(), offered(), page.hint.hidden, page.uncovered], [null, `${lost} Asking for it again…`, false, true, 1], String(step));
      page.sceneWaits.retry(); // the pause cut short
      await read.promise;
      assert.deepEqual([read.scene, asked.length, says(), page.hint.hidden], [scene, 2, "", false], String(step));
    });
  await sceneAnswered(["drop", "drop", "drop", "drop"], async ({ page, read, asked, says, offered, press }) => {
    for (let k = 0; k < 3; k += 1) {
      page.sceneWaits.retry();
      await turns();
    }
    assert.deepEqual([read.scene, read.error, asked.length, says(), offered()], [null, null, 4, lost, true]);
    press();
    await read.promise;
    assert.deepEqual([read.scene, asked.length, says()], [scene, 5, ""]);
    // Its work done, it says nothing more: words the page puts in the note later stay.
    Object.assign(page.fallback, { hidden: false }).replaceChildren(document.createTextNode("another's words"));
    page.sceneWaits.retry();
    page.sceneWaits.end();
    assert.deepEqual([says(), page.sceneWaits.listening], ["another's words", null]);
  });
  await sceneAnswered([404], ({ read, asked, says }) => assert.deepEqual([read.error?.message, asked.length, says()], ["scene.json: 404", 1, ""]));
  await sceneAnswered(["drop"], async ({ page, read, asked, stop }) => {
    stop.abort();
    await read.promise;
    assert.deepEqual([read.error?.name, asked.length, page.sceneWaits.size], ["AbortError", 1, 0]);
  });
  await sceneAnswered(["drop"], ({ read, says }) => assert.deepEqual([read.error?.message, says()], ["Failed to fetch", ""], "the planted ask is found"), { plant: "asked once" });
});

// ---- About's part on what this browser keeps (src/ui/about.js, KeptPart)

const WORDS = JSON.parse(readFileSync(new URL("../data/site/about.json", import.meta.url), "utf8"));

/** As much of a document as About's panel needs (src/ui/dom.js, `h` and `svg`), its elements found by class. */
function aboutDocument() {
  const element = (tag) => {
    const listeners = new Map();
    return {
      nodeType: 1,
      tagName: String(tag).toUpperCase(),
      className: "",
      dataset: {},
      children: [],
      attributes: {},
      hidden: false,
      disabled: false,
      type: "",
      tabIndex: 0,
      own: "",
      addEventListener: (name, fn) => listeners.set(name, fn),
      click() {
        return listeners.get("click")?.();
      },
      setAttribute(name, value) {
        this.attributes[name] = value;
      },
      append(...nodes) {
        this.children.push(...nodes);
      },
      get textContent() {
        return this.own + this.children.map((child) => child.textContent).join("");
      },
      set textContent(value) {
        this.own = String(value);
        this.children = [];
      },
    };
  };
  return { createElement: element, createElementNS: (_, tag) => element(tag), createTextNode: (text) => ({ nodeType: 3, textContent: text }) };
}

/** The first element under `node` (itself too) with the class `name`, or null. */
const byClass = (node, name) => (String(node?.className || "").split(" ").includes(name) ? node : (node?.children || []).map((child) => byClass(child, name)).find(Boolean) ?? null);

/** About opened on `page` (a viewer made by pageOf): its part on what is kept, or null; with the page's own document planted. */
function openAbout(page) {
  page.views = [];
  page.model = { meta: {}, raw: { about: WORDS } };
  const about = new AboutPart(page);
  about.about = aboutOf({ about: WORDS });
  const [, body] = about.panel();
  return { about, part: about.kept, element: byClass(body, "about-kept") };
}

/** With a planted document as the page's, run `fn`. */
async function withDocument(fn) {
  const before = globalThis.document;
  globalThis.document = aboutDocument();
  try {
    return await fn();
  } finally {
    globalThis.document = before;
  }
}

/** About on a site's public page, after an earlier visit kept the package: what is not so of its part on what is kept. */
async function aboutFindings() {
  const { found, expect } = findings();
  const store = new Map(), { data, asked, fetch, block } = site();
  // An earlier visit, which kept the package's two data files (128 bytes).
  await inPage({ caches: cacheStorage(store), fetch }, () => readData(pageOf("public", block).pagePackage("demo").resolver, data));
  const caches = cacheStorage(store);
  await inPage({ caches, fetch }, () =>
    withDocument(async () => {
      const page = pageOf("public", block);
      const pack = page.pagePackage("demo");
      expect(JSON.stringify(caches.asked) === JSON.stringify({ keys: 0, open: [], put: 0, match: 0 }), `nothing asked of Cache Storage before About opens: ${JSON.stringify(caches.asked)}`);
      const { part, element } = openAbout(page);
      expect(Boolean(part && element), "About has the part on what is kept");
      if (!part) return;
      expect(element.textContent.includes(WORDS.kept.text) && element.textContent.includes(KEPT_WORDS.heading), "its heading and the About words' sentence");
      expect(part.line.textContent === KEPT_WORDS.reading, `read as About opens: ${part.line.textContent}`);
      await part.busy;
      expect(part.line.textContent === "Kept now: 128 bytes of replay data.", `how much is kept now: ${part.line.textContent}`);
      expect(!part.button.hidden && part.button.textContent === KEPT_WORDS.button, "the button stands, in its words");
      expect(caches.asked.open.length === 0, `About opened no cache: ${caches.asked.open}`);
      // The package plays from the keep; then the button is pressed, and it goes on playing, its files fetched.
      let from = asked.length;
      await readData(pack.resolver, data);
      expect(dataAsked(asked.slice(from)).length === 0, "read from the keep before it is forgotten");
      part.button.click();
      await part.busy;
      expect(part.line.textContent === KEPT_WORDS.forgotten, `then the line says nothing is kept: ${part.line.textContent}`);
      expect(part.button.hidden, "and the button goes");
      expect(![...store.keys()].some((name) => name.startsWith(KEEP_PREFIX)), `every cache of the keep let go: ${[...store.keys()]}`);
      from = asked.length;
      await readData(pack.resolver, data, 2);
      expect(JSON.stringify(dataAsked(asked.slice(from))) === JSON.stringify([...Object.keys(data), ...Object.keys(data)].map((name) => `/r/store/${H1}/demo/${name}`)), `the open package goes on playing, each read fetched: ${dataAsked(asked.slice(from))}`);
      expect(![...store.keys()].some((name) => name.startsWith(KEEP_PREFIX)), `nothing kept again: ${[...store.keys()]}`);
      // About opened again: nothing is kept.
      const again = openAbout(page);
      await again.part.busy;
      expect(again.part.line.textContent === KEPT_WORDS.none && again.part.button.hidden, `About again: ${again.part.line.textContent}`);
    })
  );
  // A browser that will not let the keep go: the line says so, and the button stays.
  const stuck = cacheStorage(new Map([[`${KEEP_PREFIX}${H1}`, new Map([["https://keep.invalid/record", recordEntry(10)]])]]), { refuse: "delete" });
  await inPage({ caches: stuck, fetch }, () =>
    withDocument(async () => {
      const { part } = openAbout(pageOf("public", block));
      await part.busy;
      part.button.click();
      await part.busy;
      expect(part.line.textContent === KEPT_WORDS.left && !part.button.hidden, `a cache the browser kept is said: ${part.line.textContent}`);
    })
  );
  return found;
}

test("About on a site's public page: how much is kept, read as About opens and not before, and a button that forgets it all; the package open then goes on playing, fetched again, and nothing more is kept (planted: a forgetting that goes on keeping)", async () => {
  assert.deepEqual(await aboutFindings(), []);
  const going = await planted(Ledger.prototype, "forget", () => async function () {
    const released = [];
    for (const name of await this.names()) if (await this.caches.delete(name)) released.push(name);
    this.entries.clear();
    for (const kept of this.packages.values()) kept.reset();
    return { released, left: 0 };
  }, aboutFindings);
  assert.ok(going.some((words) => words.startsWith("the open package goes on playing, each read fetched")) && going.some((words) => words.startsWith("nothing kept again")), `the planted forgetting is found: ${going}`);
});

/** About on every page where no keep can stand: what is not so (a part on what is kept, or Cache Storage asked). */
async function noPartFindings() {
  const { found, expect } = findings();
  const { fetch, block } = site();
  const pages = [
    ["the unlisted page", "unlisted", block, `/experiments/${UUID}/`],
    ["a local page", "local", block, "/"],
    ["the artifact's page", null, null, "/"],
    ["a release staged before the store", "public", null, "/"],
    ["a site's public page with no Cache Storage", "public", block, "/", false],
  ];
  for (const [where, kind, has, pathname, storage = true] of pages) {
    const caches = storage ? cacheStorage(new Map([[`${KEEP_PREFIX}${H1}`, new Map([["https://keep.invalid/record", recordEntry(10)]])]])) : undefined;
    await inPage({ caches, fetch, pathname }, () =>
      withDocument(async () => {
        const page = pageOf(kind, has);
        const { part, element } = openAbout(page);
        expect(!part && !element && !page.keepsHere(), `${where}: no part on what is kept`);
        if (caches) expect(JSON.stringify(caches.asked) === JSON.stringify({ keys: 0, open: [], put: 0, match: 0 }), `${where}: Cache Storage asked nothing (${JSON.stringify(caches.asked)})`);
      })
    );
  }
  return found;
}

test("no part on what is kept in About on the unlisted page, a local page, the artifact's page, a release staged before the store, or with no Cache Storage, and Cache Storage is asked nothing (planted: keepsHere without its public check; without its block check)", async () => {
  assert.deepEqual(await noPartFindings(), []);
  const anyPage = await planted(Viewer.prototype, "keepsHere", () => function () {
    return this.files?.files instanceof Map && this.files.files.size > 0 && keepStorage() !== null;
  }, noPartFindings);
  assert.ok(anyPage.some((words) => words.startsWith("the unlisted page: no part")) && anyPage.some((words) => words.startsWith("a local page: no part")), `the planted public check is found: ${anyPage}`);
  const noBlock = await planted(Viewer.prototype, "keepsHere", () => function () {
    return this.pageKind() === "public" && keepStorage() !== null;
  }, noPartFindings);
  assert.ok(noBlock.some((words) => words.startsWith("a release staged before the store: no part")), `the planted block check is found: ${noBlock}`);
});
