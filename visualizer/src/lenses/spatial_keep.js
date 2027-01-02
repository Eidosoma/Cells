// The keep of a play package's data files in the visitor's browser (src/spatial/resolver.js, its head, "Kept files"), so
// that a package opened again in the same browser is not fetched again. The page gives it to the reader's `httpResolver`
// on a site's public page alone (src/ui/viewer.js, pagePackage, keepFor): never on an unlisted page, never on a local
// page, never for a folder the visitor chose, and never for a package the page's files block (src/core/files.js) gives
// no entry (a release staged before the store). It has the interface the resolver's head describes: `get`, `put` and
// `delete` by a file's SHA-256, each answering a promise, none ever throwing. The resolver holds each kept copy to its
// digest before it gives it, and lets go of one that is not that digest's bytes and fetches the file, as before.
//
// Where it keeps. The browser's Cache Storage, one cache for each package, named by the package's hash in the store
// (KEEP_PREFIX + the block's hash for `packages/<id>/`): what is kept is let go of a whole package at a time, and outlives
// a release that carries the same package. Each file stands under an address made of its digest alone, never fetched
// (keep.invalid is no host), as `cacheKeep` has it; beside them, the package's record (KEEP_FORMAT): the bytes it keeps
// and when it was last used. Cache Storage says no sizes, so the records are what the bound is held by. A cache of this
// page's own name with no readable record is let go.
//
// The bound (KEEP_MOST, ROOM_SHARE). All the packages kept together hold at most three public packages at their cap
// (PACKAGE_MOST, 256 MiB each: 768 MiB), and at most half of the room the browser's own estimate gives the site
// (`navigator.storage.estimate()`: its quota, less what the site uses, plus what is kept already), read once at the
// first use in a page's life. A file that would take the whole over the bound first lets go of the package least
// lately used, whole, then the next, never the one in use in this page; where it still does not fit, it is not kept, and
// nothing more of that package is in this page's life. A put the browser refuses (no room, a private window) is the same.
// Where Cache Storage is not there at all, or refuses to open (a private window), there is no keep: the page plays as
// before, and says nothing.
//
// One count for every page of the browser (23 December 2026, after a review: each page had counted by itself, so that two
// open at once kept more than the bound, and the last to write a record wrote over the other's). The records in Cache
// Storage are the count, and what a page remembers of them is only what it read last. Every change of them (the first use,
// a file kept or let go, a package let go, a stamp, a forgetting) is made alone, under one Web Lock that every page of the
// site takes (LOCK), and begins by reading the records again. The files a page asks to keep while it waits for its turn are
// kept in that turn together. A file is counted in its record before it is put, and taken off after it is gone, so that a page closed half way leaves a record that says too much, never too little. A package is
// taken off the count only once its cache is gone: a cache the browser will not let go stays counted, and the next is
// tried. A page waits for another's lock at most LOCK_WAIT, once in its life, for what is to be kept is held in memory
// until then: past it the page asks for the lock no more, keeps nothing more, and plays, reading what it kept before. A browser with no Web Locks has no keep, for its bound could not be held.
//
// A package another page let go (for room, or forgotten there) is not kept again by a page that had it open: that page
// fetches from then on, so that two pages never let go of each other's packages in turn. Its reads take no lock.
//
// The keep's first form (OLD_PREFIX, the release v66) had no lock, and its records may say less than its caches hold: its
// caches are let go at the first use, and where the browser will not, nothing is kept. A page of such a release opened
// later keeps by itself again, under that prefix and its own bound, until a page of this form is next used.
//
// In a page's life (Ledger): packages opened in turn in one page (one, another, the first again) are held to the one bound
// together, and a package is stamped as used each time it becomes the one in use. Nothing is done as a keep is made: Cache
// Storage is first touched at the first `get` or `put`, so that a page that makes a package's resolver and reads no data
// file (a package not on the release's list, refused unread) opens no cache. One package's state is shared by every keep
// made for it in a page's life.
//
// What a visitor is told, and can undo (src/ui/about.js, KeptPart; the About words' `kept`). On a page where a keep can
// stand (`keepStorage`, and the viewer's `keepsHere`), About says how much is kept now (`keptNow`: the packages' records
// summed, read as About opens and never before, letting go of nothing and making no cache), and a button forgets it
// all (`forgetKept`): every cache of the keep's let go, of either form, and nothing more kept in this page's life. A package open then
// goes on playing: the reader finds no kept copy and fetches the file, as on a page with no keep.

/** The name of each package's cache begins so; the rest is the package's hash in the store. */
export const KEEP_PREFIX = "cells-keep-2-";
/** The names of the caches of the keep's first form (v66), counted by each page alone: let go at the first use. */
export const OLD_PREFIX = "cells-keep-1-";
/** The one Web Lock every page of the site changes the count under. */
export const LOCK = "cells-keep";
/** How long a page waits for another to let go of the lock, in milliseconds: past it, it keeps nothing more. */
export const LOCK_WAIT = 2000;
/** A public package's cap, as the site's staging holds it (docs/HOSTING_AND_API.md, section 11): 256 MiB. */
export const PACKAGE_MOST = 256 * 1024 * 1024;
/** What all the packages kept may hold together at most: three packages at the cap. */
export const KEEP_MOST = 3 * PACKAGE_MOST;
/** The share of the room the browser's estimate gives the site that the keep may take at most. */
export const ROOM_SHARE = 0.5;
/** The form of a package's record in its cache. */
export const KEEP_FORMAT = "cells.visualizer.keep@1";

const FILE = (digest) => `https://keep.invalid/sha256/${digest}`;
const RECORD = "https://keep.invalid/record";
const HASH = /^[0-9a-f]{32}$/;
const BYTES = "x-cells-bytes";

/** The page's Cache Storage, or null where it has none or may not reach it. */
function cachesOf() {
  try {
    return globalThis.caches ?? null;
  } catch {
    return null;
  }
}

/** The page's storage manager, or null. */
function storageOf() {
  try {
    return globalThis.navigator?.storage ?? null;
  } catch {
    return null;
  }
}

/** The page's lock manager (Web Locks), or null. */
function locksOf() {
  try {
    return globalThis.navigator?.locks ?? null;
  } catch {
    return null;
  }
}

/** The page's Cache Storage where a keep can stand in it (it can list its caches and open one), else null. Asks it nothing. */
export function keepStorage(caches = cachesOf()) {
  return typeof caches?.open === "function" && typeof caches?.keys === "function" ? caches : null;
}

/** A package's record, read from its cache's answer for it: { bytes, opened }, or null where it has none that can be read. */
async function recordOf(found) {
  try {
    const record = found ? await found.json() : null;
    return record?.format === KEEP_FORMAT && Number.isFinite(record.bytes) && record.bytes >= 0 && Number.isFinite(record.opened) ? { bytes: record.bytes, opened: record.opened } : null;
  } catch {
    return null;
  }
}

/** The bound for this page's life: KEEP_MOST, or less where the browser's estimate of the site's room says so. */
async function limitOf(storage, kept) {
  try {
    const { quota, usage } = (await storage?.estimate?.()) ?? {};
    if (Number.isFinite(quota) && Number.isFinite(usage)) return Math.min(KEEP_MOST, Math.floor(ROOM_SHARE * Math.max(0, quota - usage + kept)));
  } catch {}
  return KEEP_MOST;
}

// Each Cache Storage's count in this page's life: caches -> Ledger.
const LEDGERS = new WeakMap();

/**
 * The keep of the package whose hash in the store is `hash`, or null where there is none to be had (no such hash, no
 * Cache Storage, no Web Locks). Options, for the Node test: `caches` (the browser's own by default), `storage` (its
 * estimate), `locks` (its lock manager), `now` and `wait` (LOCK_WAIT); the first keep made on a Cache Storage in a page's
 * life gives its count these.
 */
export function packageKeep(hash, { caches = cachesOf(), storage = storageOf(), locks = locksOf(), now = () => Date.now(), wait = LOCK_WAIT } = {}) {
  if (!HASH.test(String(hash ?? "")) || !keepStorage(caches) || typeof locks?.request !== "function") return null;
  const kept = ledgerOf(caches, { storage, locks, now, wait }).package(`${KEEP_PREFIX}${hash}`);
  return {
    kind: "cache",
    name: kept.name,
    get: (digest) => kept.get(digest),
    put: (digest, buffer) => kept.put(digest, buffer),
    delete: (digest) => kept.delete(digest),
    /** What it has done in this page's life, for the checks: see Kept.account. */
    account: () => kept.account(),
  };
}

/**
 * How much the keep holds in this browser now, every package's together: { bytes, packages }, from the packages' records;
 * null where there is no Cache Storage, or it refuses. Cache Storage is read when this is asked (About, as it opens) and
 * never before; nothing is let go, and no cache is made.
 */
export function keptNow({ caches = cachesOf() } = {}) {
  return keepStorage(caches) ? ledgerOf(caches).sum() : Promise.resolve(null);
}

/**
 * Forget what the keep holds in this browser: every cache of its two prefixes let go, and nothing more kept in this page's
 * life (a package open now goes on playing, its files fetched where it reads them). Returns { released, left }: the
 * caches let go, and how many of the keep's are there still (a delete the browser refused); null where there is no Cache
 * Storage, or it refuses.
 */
export function forgetKept({ caches = cachesOf(), locks = locksOf() } = {}) {
  return keepStorage(caches) ? ledgerOf(caches, { locks }).forget() : Promise.resolve(null);
}

/** The count of a Cache Storage in this page's life, made at its first keep (which gives it its options) or its first sum or forgetting. */
function ledgerOf(caches, { storage = storageOf(), locks = locksOf(), now = () => Date.now(), wait = LOCK_WAIT } = {}) {
  if (!LEDGERS.has(caches)) LEDGERS.set(caches, new Ledger(caches, { storage, locks, now, wait }));
  return LEDGERS.get(caches);
}

/**
 * What one Cache Storage keeps: every package's bytes and last use as its records give them, read again (`read`) in each
 * turn that changes them (`alone`), one bound for all. Exported, with Kept, for the Node test's planted faults
 * (tests/spatial_keep.test.mjs); the page makes neither.
 */
export class Ledger {
  constructor(caches, { storage = null, locks = null, now = () => Date.now(), wait = LOCK_WAIT } = {}) {
    this.caches = caches;
    this.storage = storage;
    this.locks = typeof locks?.request === "function" ? locks : null;
    this.now = now;
    this.wait = wait;
    this.entries = new Map(); // name -> { bytes, opened }: each package kept, its bytes and when it was last used, as last read
    this.packages = new Map(); // name -> Kept, made in this page's life
    this.limit = KEEP_MOST;
    this.current = null; // the package last used in this page
    this.released = []; // the packages this page let go (for room, and caches with no record)
    this.opening = null;
    this.off = false; // Cache Storage refused: no keep in this page's life
    this.forgotten = false; // the visitor forgot what was kept: nothing more kept in this page's life
    this.late = false; // another page held the lock past `wait`: this one asks for it no more
    this.queue = Promise.resolve();
  }

  package(name) {
    if (!this.packages.has(name)) this.packages.set(name, new Kept(this, name));
    return this.packages.get(name);
  }

  /**
   * `change` made alone: after every change this page asked for before it, and with no other page's at the same time (LOCK).
   * This page's own wait for each other first, so that `wait` measures another page alone. Rejects as `change` does, and
   * where another page holds the lock longer than `wait`: then every change waiting behind it and every later one rejects
   * at once, so that the page waits once, not once for each file. Never asked for inside a change: a lock is not taken twice.
   */
  alone(change) {
    const turn = () => {
      if (this.late) throw new Error("another page held the lock too long");
      return this.locks ? this.locked(change) : change();
    };
    const done = this.queue.then(turn, turn);
    this.queue = done.catch(() => {});
    return done;
  }

  /** `change` under the lock, or a rejection once `wait` has passed with the lock another page's. */
  async locked(change) {
    const waiting = new AbortController();
    const timer = setTimeout(() => {
      this.late = true;
      waiting.abort(new DOMException("another page holds what is kept", "TimeoutError"));
    }, this.wait);
    try {
      return await this.locks.request(LOCK, { signal: waiting.signal }, () => {
        clearTimeout(timer);
        return change();
      });
    } finally {
      clearTimeout(timer);
    }
  }

  /** Whether the keep can be used: begun once (true), or Cache Storage refused or the keep forgotten (false). */
  ready() {
    if (this.off || this.forgotten) return Promise.resolve(false);
    this.opening ??= this.alone(() => this.begin()).then(
      () => true,
      () => {
        this.off = true;
        return false;
      }
    );
    return this.opening;
  }

  /** The first use in a page's life, alone: the caches of the keep's first form let go, every package's record, and the bound. */
  async begin() {
    for (const name of await this.names(OLD_PREFIX)) if (!(await this.unread(name))) throw new Error("a cache of the keep's first form cannot be let go");
    await this.read();
    await this.measure();
  }

  /** Every package's record, read again from Cache Storage; a cache with none let go. Only ever alone. */
  async read() {
    const entries = new Map();
    for (const name of await this.names()) {
      const record = await recordOf(await this.caches.match(RECORD, { cacheName: name }));
      if (record) entries.set(name, record);
      else if (!(await this.unread(name))) throw new Error("a cache whose bytes are not known cannot be let go");
    }
    this.entries = entries;
  }

  /** A cache whose bytes are not known (no record, or the keep's first form): let go, whole. Whether it is gone. */
  async unread(name) {
    if (!(await this.gone(name))) return false;
    this.released.push(name);
    return true;
  }

  /** A cache let go. Whether it is gone: a browser that refuses, and says so or throws, has it still; one let go already is gone. */
  async gone(name) {
    if (await this.caches.delete(name).catch(() => false)) return true;
    return !(await this.caches.keys()).includes(name);
  }

  /** The bound for this page's life, from the browser's estimate (limitOf). */
  async measure() {
    this.limit = await limitOf(this.storage, this.total());
  }

  /** The names of the keep's caches in this Cache Storage: of this form, or of `prefix`. */
  async names(prefix = KEEP_PREFIX) {
    return (await this.caches.keys()).filter((name) => String(name).startsWith(prefix));
  }

  total() {
    let sum = 0;
    for (const entry of this.entries.values()) sum += entry.bytes;
    return sum;
  }

  /**
   * Room for `bytes` more of the package `name`, alone and with the records just read: true where they fit, after the
   * packages least lately used are let go, whole, as far as needed (never `name`); false where they do not fit even with
   * every other package let go that the browser lets go.
   */
  async room(name, bytes) {
    const stays = new Set(); // the packages the browser would not let go
    for (;;) {
      if (!this.entries.has(name)) return false;
      if (this.total() + bytes <= this.limit) return true;
      const oldest = this.leastLately(name, stays);
      if (!oldest) return false;
      if (!(await this.letGo(oldest))) stays.add(oldest);
    }
  }

  /** The package to let go first for room for `name`: the least lately used of the others, never `name` nor one that `stays`; null where there is none. */
  leastLately(name, stays = new Set()) {
    let oldest = null;
    for (const [other, its] of this.entries) if (other !== name && !stays.has(other) && (!oldest || its.opened < oldest[1].opened)) oldest = [other, its];
    return oldest?.[0] ?? null;
  }

  /** A package let go, whole: once its cache is gone it is off the count, and its state in this page begun again at its next use. Whether it is. */
  async letGo(name) {
    if (!(await this.gone(name))) return false;
    this.entries.delete(name);
    this.packages.get(name)?.reset();
    this.released.push(name);
    return true;
  }

  /** A package's record written, and what this page remembers of it: `entry`, { bytes, opened }. Only ever alone. */
  async write(name, cache, entry) {
    await cache.put(RECORD, new Response(JSON.stringify({ format: KEEP_FORMAT, ...entry }), { headers: { "content-type": "application/json" } }));
    this.entries.set(name, entry);
  }

  /** What the keep holds now (keptNow): the records of its caches summed, of either form, read by name so that no cache is made. */
  async sum() {
    try {
      let bytes = 0, packages = 0;
      for (const name of [...(await this.names(OLD_PREFIX)), ...(await this.names())]) {
        const record = await recordOf(await this.caches.match(RECORD, { cacheName: name }));
        if (!record) continue;
        bytes += record.bytes;
        packages += 1;
      }
      return { bytes, packages };
    } catch {
      return null;
    }
  }

  /**
   * Every cache of the keep let go, of either form, and nothing more kept in this page's life (forgetKept). Alone; where
   * another page holds the lock too long it is done all the same, for the visitor asked for it.
   */
  async forget() {
    this.forgotten = true;
    this.current = null;
    for (const kept of this.packages.values()) kept.reset();
    const all = async () => {
      const released = [], every = async () => [...(await this.names(OLD_PREFIX)), ...(await this.names())];
      for (const name of await every()) if (await this.gone(name)) released.push(name);
      this.entries.clear();
      this.released.push(...released);
      return { released, left: (await every()).length };
    };
    let begun = false;
    const once = () => ((begun = true), all());
    return this.alone(once).catch(() => (begun ? null : all().catch(() => null)));
  }
}

/** One package's keep in a page's life, counted in its Cache Storage's Ledger. */
export class Kept {
  constructor(ledger, name) {
    this.ledger = ledger;
    this.name = name;
    // What it has done in this page's life: copies found, copies let go (not their digest's bytes), files kept.
    this.found = 0;
    this.letGo = 0;
    this.stored = 0;
    this.off = false; // its cache refused to open: no keep of it in this page's life
    this.reset();
  }

  /** As before its first use: the next `get` or `put` begins again (its package let go for room by this page). */
  reset() {
    this.opening = null;
    this.cache = null;
    this.full = false; // no more of this package is kept in this page's life
    this.putting = new Set(); // the digests put in this page's life
    this.batch = null; // the files that wait for the next turn, together
  }

  /** Whether the keep can be used, stamped as used where another package was the one in use; never once it is forgotten. */
  async ready() {
    if (this.off || this.ledger.forgotten) return false;
    this.opening ??= this.begin().then(
      () => true,
      () => {
        if (!this.ledger.forgotten) this.off = true;
        return false;
      }
    );
    if (!(await this.opening) || this.ledger.forgotten) return false;
    await this.use();
    return true;
  }

  /** Its first use (or its first after being let go): its cache opened and its record written, stamped, in one turn, so that no page finds the one without the other. */
  async begin() {
    const ledger = this.ledger;
    if (!(await ledger.ready())) throw new Error("Cache Storage refused, or the keep forgotten");
    await ledger.alone(async () => {
      if (ledger.forgotten) throw new Error("the keep forgotten");
      await ledger.read();
      const cache = await ledger.caches.open(this.name);
      try {
        await ledger.write(this.name, cache, { bytes: ledger.entries.get(this.name)?.bytes ?? 0, opened: ledger.now() });
      } catch (error) {
        // A new cache whose record the browser refused: let go, not left with no record.
        if (!ledger.entries.has(this.name)) await ledger.gone(this.name);
        throw error;
      }
      this.cache = cache;
      ledger.current = this.name;
    });
  }

  /** Stamped as used, in its record, where another package was the one in use in this page. */
  use() {
    const ledger = this.ledger;
    if (ledger.current === this.name) return undefined;
    ledger.current = this.name;
    return ledger
      .alone(async () => {
        await ledger.read();
        const entry = ledger.entries.get(this.name);
        if (entry) await ledger.write(this.name, await ledger.caches.open(this.name), { ...entry, opened: ledger.now() });
      })
      .catch(() => {});
  }

  /** A kept copy, or undefined. Past the first use it waits for no other page. */
  async get(digest) {
    if (!(await this.ready())) return undefined;
    try {
      const found = await this.cache.match(FILE(digest));
      if (!found) return undefined;
      const buffer = await found.arrayBuffer();
      this.found += 1;
      return buffer;
    } catch {
      return undefined;
    }
  }

  /** A file kept, if it may be. The files asked for while a turn is waited for go in it together: one reading of the records for all. */
  async put(digest, buffer) {
    const bytes = buffer?.byteLength, ledger = this.ledger;
    if (!Number.isFinite(bytes) || ledger.late || !(await this.ready()) || this.full || this.putting.has(digest)) return;
    this.putting.add(digest);
    const batch = (this.batch ??= { files: [], opening: this.opening, done: null });
    batch.files.push({ digest, buffer, bytes });
    const closed = () => this.batch === batch && (this.batch = null);
    batch.done ??= ledger
      .alone(() => (closed(), this.keep(batch)))
      .catch(() => false)
      .then((on) => {
        closed();
        if (!on && this.opening === batch.opening) this.full = true;
      });
    await batch.done;
  }

  /** A batch's files kept, alone, as far as they fit. Whether the package may go on keeping: false where one does not fit, the browser refused one, or its cache is no more its own. */
  async keep({ files, opening }) {
    const ledger = this.ledger;
    if (ledger.forgotten || this.full || this.opening !== opening) return true;
    await ledger.read();
    if (!ledger.entries.has(this.name)) return false; // another page let it go
    const cache = (this.cache = await ledger.caches.open(this.name));
    const there = await Promise.all(files.map(({ digest }) => cache.match(FILE(digest)))); // another page kept it, and counted it
    const taken = [];
    let sum = 0, fits = true;
    for (const file of files.filter((_, k) => !there[k])) {
      if (!(fits = await ledger.room(this.name, sum + file.bytes))) break;
      taken.push(file);
      sum += file.bytes;
    }
    if (!taken.length) return fits;
    const before = ledger.entries.get(this.name);
    await ledger.write(this.name, cache, { ...before, bytes: before.bytes + sum }); // counted, then put
    const put = await Promise.allSettled(taken.map(({ digest, buffer, bytes }) => cache.put(FILE(digest), new Response(buffer.slice(0), { headers: { "content-type": "application/octet-stream", [BYTES]: String(bytes) } }))));
    const refused = taken.filter((_, k) => put[k].status === "rejected");
    this.stored += taken.length - refused.length;
    if (refused.length) await ledger.write(this.name, cache, { ...before, bytes: before.bytes + sum - refused.reduce((all, { bytes }) => all + bytes, 0) });
    return fits && !refused.length;
  }

  async delete(digest) {
    if (!(await this.ready())) return;
    const ledger = this.ledger;
    await ledger
      .alone(async () => {
        await ledger.read();
        const entry = ledger.entries.get(this.name);
        if (!entry || ledger.forgotten) return;
        const cache = await ledger.caches.open(this.name);
        const bytes = Number((await cache.match(FILE(digest)))?.headers?.get(BYTES));
        if (!(await cache.delete(FILE(digest)))) return; // the browser has it still, or it was let go already
        this.letGo += 1;
        this.putting.delete(digest);
        if (Number.isFinite(bytes)) await ledger.write(this.name, cache, { ...entry, bytes: Math.max(0, entry.bytes - bytes) });
      })
      .catch(() => {});
  }

  /**
   * What the keep has done in this page's life: `found` copies it gave the resolver, `letGo` copies the resolver let go
   * (not their digest's bytes), `stored` files it kept; its bytes, all that its Cache Storage keeps (`total`) and the
   * bound, as this page last read the records; the other packages kept, and the packages this page let go; whether it
   * stopped keeping (`full`), Cache Storage refused it (`off`), another page held the lock too long (`late`), or the
   * visitor forgot what was kept (`forgotten`).
   */
  account() {
    const ledger = this.ledger;
    return { name: this.name, found: this.found, letGo: this.letGo, stored: this.stored, bytes: ledger.entries.get(this.name)?.bytes ?? 0, total: ledger.total(), limit: ledger.limit, others: [...ledger.entries.keys()].filter((name) => name !== this.name), released: [...ledger.released], full: this.full, off: this.off || ledger.off, late: ledger.late, forgotten: ledger.forgotten };
  }
}
