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
// page's own name with no readable record is let go at the first use.
//
// The bound (KEEP_MOST, ROOM_SHARE). All the packages kept together hold at most three public packages at their cap
// (PACKAGE_MOST, 256 MiB each: 768 MiB), and at most half of the room the browser's own estimate gives the site
// (`navigator.storage.estimate()`: its quota, less what the site uses, plus what is kept already), read once at the
// first use in a page's life. A file that would take the whole over the bound first lets go of the package least
// lately used, whole, then the next, never the one in use; where it still does not fit, it is not kept, and nothing
// more of that package is in this page's life. A put the browser refuses (no room, a private window) is the same.
// Where Cache Storage is not there at all, or refuses to open (a private window), there is no keep: the page plays as
// before, and says nothing.
//
// One count for each Cache Storage in a page's life (Ledger): the records read once at the first use, then every
// package's bytes and last use kept there as the page keeps and lets go, so that packages opened in turn in one page
// (one, another, the first again) are held to one bound together. A package is stamped as used each time it becomes the
// one in use, its record written then. Nothing is done as a keep is made: Cache Storage is first touched at the first
// `get` or `put`, so that a page that makes a package's resolver and reads no data file (a package not on the release's
// list, refused unread) opens no cache. One package's state is shared by every keep made for it in a page's life.

/** The name of each package's cache begins so; the rest is the package's hash in the store. */
export const KEEP_PREFIX = "cells-keep-1-";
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

/** A package's record, read from its cache: { bytes, opened }, or null where it has none that can be read. */
async function recordOf(cache) {
  try {
    const found = await cache.match(RECORD);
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
 * Cache Storage). Options, for the Node test: `caches` (the browser's own by default), `storage` (its estimate) and `now`;
 * the first keep made on a Cache Storage in a page's life gives its count these.
 */
export function packageKeep(hash, { caches = cachesOf(), storage = storageOf(), now = () => Date.now() } = {}) {
  if (!HASH.test(String(hash ?? "")) || typeof caches?.open !== "function" || typeof caches?.keys !== "function") return null;
  if (!LEDGERS.has(caches)) LEDGERS.set(caches, new Ledger(caches, { storage, now }));
  const kept = LEDGERS.get(caches).package(`${KEEP_PREFIX}${hash}`);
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

/** What one Cache Storage keeps, as this page counts it: every package's bytes and last use, one bound, one put's turn at a time. */
class Ledger {
  constructor(caches, { storage, now }) {
    this.caches = caches;
    this.storage = storage;
    this.now = now;
    this.entries = new Map(); // name -> { bytes, opened }: each package kept, its bytes and when it was last used
    this.packages = new Map(); // name -> Kept, made in this page's life
    this.limit = KEEP_MOST;
    this.current = null; // the package last used
    this.released = []; // the packages let go in this page's life (for room, and caches with no record)
    this.opening = null;
    this.off = false; // Cache Storage refused: no keep in this page's life
    this.queue = Promise.resolve(true);
  }

  package(name) {
    if (!this.packages.has(name)) this.packages.set(name, new Kept(this, name));
    return this.packages.get(name);
  }

  /** Whether the count can be used: the records read once (true), or Cache Storage refused (false). */
  ready() {
    if (this.off) return Promise.resolve(false);
    this.opening ??= this.begin().then(
      () => true,
      () => {
        this.off = true;
        return false;
      }
    );
    return this.opening;
  }

  /** The first use in a page's life: every package's record, a cache with none let go, and the bound. */
  async begin() {
    const names = (await this.caches.keys()).filter((name) => String(name).startsWith(KEEP_PREFIX));
    for (const name of names) {
      const record = await recordOf(await this.caches.open(name));
      if (record) this.entries.set(name, record);
      else {
        await this.caches.delete(name);
        this.released.push(name);
      }
    }
    this.limit = await limitOf(this.storage, this.total());
  }

  total() {
    let sum = 0;
    for (const entry of this.entries.values()) sum += entry.bytes;
    return sum;
  }

  /**
   * Room for `bytes` more of the package `name`, in turn with every other put: true once they are counted, after the
   * packages least lately used are let go, whole, as far as needed (never `name`); false where they do not fit even with
   * every other package let go, or where `name` itself was let go meanwhile.
   */
  room(name, bytes) {
    const fit = async () => {
      for (;;) {
        const entry = this.entries.get(name);
        if (!entry) return false;
        if (this.total() + bytes <= this.limit) {
          entry.bytes += bytes;
          return true;
        }
        let oldest = null;
        for (const [other, its] of this.entries) if (other !== name && (!oldest || its.opened < oldest[1].opened)) oldest = [other, its];
        if (!oldest) return false;
        await this.letGo(oldest[0]);
      }
    };
    this.queue = this.queue.then(fit, fit);
    return this.queue;
  }

  /** A package let go, whole: its cache deleted, and its state in this page begun again at its next use. */
  async letGo(name) {
    this.entries.delete(name);
    this.packages.get(name)?.reset();
    this.released.push(name);
    await this.caches.delete(name).catch(() => false);
  }
}

/** One package's keep in a page's life, counted in its Cache Storage's Ledger. */
class Kept {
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

  /** As before its first use: the next `get` or `put` begins again (its package let go for room). */
  reset() {
    this.opening = null;
    this.cache = null;
    this.full = false; // no more of this package is kept in this page's life
    this.putting = new Set(); // the digests put in this page's life
    this.saving = null;
    this.again = false;
  }

  /** Whether the keep can be used, stamped as used where another package was the one in use. */
  async ready() {
    if (this.off) return false;
    this.opening ??= this.begin().then(
      () => true,
      () => {
        this.off = true;
        return false;
      }
    );
    if (!(await this.opening)) return false;
    await this.use();
    return true;
  }

  /** Its first use (or its first after being let go): the count read, its cache opened, and its entry in the count. */
  async begin() {
    if (!(await this.ledger.ready())) throw new Error("Cache Storage refused");
    this.cache = await this.ledger.caches.open(this.name);
    if (!this.ledger.entries.has(this.name)) this.ledger.entries.set(this.name, { bytes: 0, opened: this.ledger.now() });
  }

  /** Stamped as used, and its record written, where another package (or none yet in this page's life) was the one in use. */
  use() {
    const ledger = this.ledger, entry = ledger.entries.get(this.name);
    if (!entry || ledger.current === this.name) return undefined;
    ledger.current = this.name;
    entry.opened = ledger.now();
    return this.save();
  }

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

  async put(digest, buffer) {
    const bytes = buffer?.byteLength;
    if (!Number.isFinite(bytes) || !(await this.ready()) || this.full || this.putting.has(digest)) return;
    this.putting.add(digest);
    if (!(await this.ledger.room(this.name, bytes))) {
      this.full = true;
      return;
    }
    try {
      await this.cache.put(FILE(digest), new Response(buffer.slice(0), { headers: { "content-type": "application/octet-stream", [BYTES]: String(bytes) } }));
      this.stored += 1;
    } catch {
      // Refused (no room, a private window): nothing more of this package is kept in this page's life.
      const entry = this.ledger.entries.get(this.name);
      if (entry) entry.bytes = Math.max(0, entry.bytes - bytes);
      this.full = true;
    }
    await this.save();
  }

  async delete(digest) {
    if (!(await this.ready())) return;
    try {
      const found = await this.cache.match(FILE(digest));
      const bytes = Number(found?.headers?.get(BYTES));
      if (!(await this.cache.delete(FILE(digest)))) return;
      this.letGo += 1;
      const entry = this.ledger.entries.get(this.name);
      if (entry && Number.isFinite(bytes)) entry.bytes = Math.max(0, entry.bytes - bytes);
      this.putting.delete(digest);
      await this.save();
    } catch {}
  }

  /** This package's record written from its entry in the count, once for every change made while one is being written. */
  save() {
    if (this.saving) {
      this.again = true;
      return this.saving;
    }
    const cache = this.cache, entries = this.ledger.entries, name = this.name;
    this.saving = (async () => {
      try {
        do {
          this.again = false;
          const entry = entries.get(name);
          if (!entry || !cache) break;
          await cache.put(RECORD, new Response(JSON.stringify({ format: KEEP_FORMAT, bytes: entry.bytes, opened: entry.opened }), { headers: { "content-type": "application/json" } }));
        } while (this.again);
      } catch {
      } finally {
        this.saving = null;
      }
    })();
    return this.saving;
  }

  /**
   * What the keep has done in this page's life: `found` copies it gave the resolver, `letGo` copies the resolver let go
   * (not their digest's bytes), `stored` files it kept; its bytes, all that its Cache Storage keeps (`total`) and the
   * bound; the other packages kept, and the packages let go in this page's life; whether it stopped keeping (`full`) or
   * Cache Storage refused it (`off`).
   */
  account() {
    const ledger = this.ledger;
    return { name: this.name, found: this.found, letGo: this.letGo, stored: this.stored, bytes: ledger.entries.get(this.name)?.bytes ?? 0, total: ledger.total(), limit: ledger.limit, others: [...ledger.entries.keys()].filter((name) => name !== this.name), released: [...ledger.released], full: this.full, off: this.off || ledger.off };
  }
}
