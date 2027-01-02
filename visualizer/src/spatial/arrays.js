// The arrays of one run of a play package: its index (cells.visualizer.replay@3), the resources read so far, and
// typed views of an array's chunks (specification, section 11).
//
// A resource is fetched whole, and held to the length and the SHA-256 its index gives before any array is read from
// it. Resources are kept under a budget of bytes; the least lately used go first, and never one the state shown
// needs. A request no longer wanted is cancelled. Nothing here knows of time or of drawing.

import { DTYPES, LIMITS, ReplayProblem, TYPED, brickCounts, brickExtent, joinPath, folderOf, rowBytes } from "./contract.js";

const LITTLE = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
const hex = (buffer) => [...new Uint8Array(buffer)].map((byte) => byte.toString(16).padStart(2, "0")).join("");

/** The SHA-256 of some bytes, as lower-case hex. */
export async function sha256(buffer) {
  return hex(await globalThis.crypto.subtle.digest("SHA-256", buffer));
}

// The bytes a resolver held to a digest as it gave them (`holdTo`), until the store takes them: bytes -> the digest.
const PASSED = new WeakMap();

/** Whether some bytes have a digest: said by a resolver of the very bytes it gives next, so that the store, which takes them, need not work it out again. */
export async function holdTo(buffer, digest) {
  const same = (await sha256(buffer)) === digest;
  if (same) PASSED.set(buffer, digest);
  return same;
}

/** The bytes on their way to a page's keep that a read does not wait for; past them it waits until its own file is kept. */
const KEEPING = 16 << 20;

/**
 * Where one value of an array cut into bricks lies (revision 2.0, step 4, built for step 6's grid; FIELDS.md,
 * "Storage"): { chunk, at }, the chunk that holds row `row` and the cell `cell` (one whole number along each axis of the
 * grid), and the place of the cell's first number among the chunk's numbers, which are in C order over [the chunk's rows,
 * its brick's cells, per]. `layout` is { grid, bricks, per, chunks }: the cells along each axis the array bricks, its
 * bricks, the numbers of one cell (1, or a quantity's members), and its chunks, as bricksWrong (check.js) holds them:
 * runs of rows, each run every brick once in C order, a brick at the grid's high edge holding only the cells there are.
 * Null where the row or the cell is outside the array. No array of step 4 gives bricks: step 6's reader reads a field's
 * values through it, and the test reads back, through it, what the packager cuts (tools/pack_replay.py, cut_bricks).
 */
export function brickPlace({ grid, bricks, per = 1, chunks }, row, cell) {
  if (!(Array.isArray(cell) && cell.length === grid.length && cell.every((n, a) => Number.isInteger(n) && n >= 0 && n < grid[a]))) return null;
  const counts = brickCounts(grid, bricks), each = counts.reduce((product, n) => product * n, 1), runs = chunks.length / each;
  // The run that holds the row: the runs' first chunks start at increasing rows.
  let low = 0, high = runs - 1;
  while (low < high) {
    const middle = (low + high + 1) >> 1;
    if (chunks[middle * each].row_start <= row) low = middle;
    else high = middle - 1;
  }
  const first = chunks[low * each];
  if (!(row >= first.row_start && row < first.row_start + first.row_count)) return null;
  const brick = cell.map((n, a) => Math.floor(n / bricks[a])), extent = brickExtent(grid, bricks, brick);
  const k = low * each + brick.reduce((place, n, a) => place * counts[a] + n, 0);
  const at = cell.reduce((place, n, a) => place * extent[a] + (n - brick[a] * bricks[a]), row - first.row_start);
  return { chunk: k, at: at * per };
}

/**
 * The values of an array cut into bricks as one typed array in C order over [rows, ...grid, per], from its chunks (their
 * rows and bricks, as bricksWrong holds them) and each chunk's values (`parts`: C order over [its rows, its brick's cells,
 * per]). The reader's whole check reads a field's arrays through it; the tools' validator has the same (unbricked).
 */
export function unbricked({ rows, grid, per = 1 }, bricks, chunks, parts, Typed) {
  const cells = grid.reduce((product, n) => product * n, 1), out = new Typed(rows * cells * per);
  const strides = grid.map((_, a) => grid.slice(a + 1).reduce((product, n) => product * n, 1));
  for (const [k, chunk] of chunks.entries()) {
    const part = parts[k], extent = brickExtent(grid, bricks, chunk.brick), low = chunk.brick.map((n, a) => n * bricks[a]);
    const run = extent[extent.length - 1] * per, lead = extent.slice(0, -1);
    // Each run of cells along the last axis lies whole in the brick and in the grid: copied at once.
    const places = lead.reduce((list, e) => list.flatMap((place) => Array.from({ length: e }, (_, i) => [...place, i])), [[]]);
    let n = 0;
    for (let row = chunk.row_start; row < chunk.row_start + chunk.row_count; row += 1) {
      for (const place of places) {
        const cell = place.reduce((sum, i, a) => sum + (low[a] + i) * strides[a], 0) + low[low.length - 1];
        out.set(part.subarray(n, n + run), (row * cells + cell) * per);
        n += run;
      }
    }
  }
  return out;
}

export class ArrayStore {
  /**
   * `index` is a run's replay index, already checked (check.js); `file` its path in the package; `budget` the bytes
   * of resources kept. `checks` maps an array id to a function (k, values) called once for each of its chunks when
   * the chunk is first read: it throws a ReplayProblem where the values break the contract.
   */
  constructor({ index, file, resolver, budget = 64 << 20 }) {
    if (!LITTLE) throw new ReplayProblem("array.descriptor", "This machine is not little-endian: the reader reads little-endian arrays in place.", file);
    this.index = index;
    this.file = file;
    this.base = folderOf(file);
    this.resolver = resolver;
    this.budget = budget;
    this.resources = new Map(); // name -> { buffer, used }
    this.loading = new Map(); // name -> { promise, controller }
    this.views = new Map(); // "<array>\n<chunk>" -> typed array
    this.viewsOf = new Map(); // a resource's name -> the keys of its views, so that they go with it
    this.keeping = 0; // the bytes on their way to the page's keep
    this.failed = new Map(); // name -> the ReplayProblem that reading it gave
    this.checks = new Map();
    this.bytes = 0;
    this.tick = 0;
    this.fetched = 0; // resources fetched so far (a re-fetch after eviction counts again)
    this.pinned = new Set(); // resources the budget never evicts while pinned (the whole check's, while it reads them)
    // A test's hook to slow the store's reads (VIEWER_AND_PACKAGER.md, section 13.1): a function of a resource's name,
    // awaited once its bytes are read and checked and before they are held. Null: none.
    this.delay = null;
  }

  descriptor(id) {
    return this.index.arrays[id];
  }

  /** The chunk that holds a row of an array. */
  chunkOf(id, row) {
    const chunks = this.index.arrays[id].chunks;
    let low = 0, high = chunks.length - 1;
    while (low < high) {
      const middle = (low + high + 1) >> 1;
      if (chunks[middle].row_start <= row) low = middle;
      else high = middle - 1;
    }
    return low;
  }

  resourceOf(id, k) {
    return this.index.arrays[id].chunks[k].resource;
  }

  /** A chunk's values as a typed array over its resource, or null while the resource is not read. */
  chunk(id, k) {
    const key = `${id}\n${k}`;
    const descriptor = this.index.arrays[id], chunk = descriptor.chunks[k];
    const held = this.resources.get(chunk.resource);
    if (!held) return null;
    held.used = ++this.tick;
    let view = this.views.get(key);
    if (view) return view;
    const Typed = TYPED[descriptor.dtype], size = DTYPES[descriptor.dtype], count = chunk.byte_length / size;
    // A typed view needs its offset to be a multiple of the element's size; a packager aligns to 8, and another's is copied.
    view = chunk.byte_offset % size === 0 ? new Typed(held.buffer, chunk.byte_offset, count) : new Typed(held.buffer.slice(chunk.byte_offset, chunk.byte_offset + chunk.byte_length));
    if (descriptor.dtype.startsWith("float")) for (let n = 0; n < view.length; n += 1) if (!Number.isFinite(view[n])) throw new ReplayProblem("value.finite", `${this.file}: the array ${JSON.stringify(id)} holds a value that is not finite.`, this.file, `arrays.${id}`);
    this.checks.get(id)?.(k, view);
    this.views.set(key, view);
    const beside = this.viewsOf.get(chunk.resource);
    if (beside) beside.push(key);
    else this.viewsOf.set(chunk.resource, [key]);
    return view;
  }

  /** One row of an array as { values, offset, width }: `values[offset + n]` is its n-th number. Null while not read. */
  row(id, row) {
    const descriptor = this.index.arrays[id], k = this.chunkOf(id, row), values = this.chunk(id, k);
    if (!values) return null;
    const width = rowBytes(descriptor.dtype, descriptor.shape) / DTYPES[descriptor.dtype];
    return { values, offset: (row - descriptor.chunks[k].row_start) * width, width };
  }

  isRead(name) {
    return this.resources.has(name);
  }

  /**
   * Read the named resources that are not held yet, for a seek. Requests an earlier seek started, for resources outside
   * `names` and outside `keep`, are cancelled: no seek waits for them any more. A request anyone else made (`read`: a
   * chart, a step, what is read ahead) is never cancelled by a seek. Resolves when every named resource is held, and
   * rejects with the ReplayProblem of the first that cannot be read.
   */
  async load(names, { keep = new Set() } = {}) {
    const wanted = new Set(names);
    for (const [name, pending] of this.loading) if (pending.seek && !wanted.has(name) && !keep.has(name)) pending.controller.abort();
    this.evict(new Set([...wanted, ...keep]));
    await Promise.all([...wanted].map((name) => this.read(name, { seek: true })));
  }

  /** Read one resource, unless it is held or being read. `seek` marks a request a later seek may cancel. */
  read(name, { seek = false } = {}) {
    if (this.resources.has(name)) return Promise.resolve();
    if (this.failed.has(name)) return Promise.reject(this.failed.get(name));
    const under = this.loading.get(name);
    if (under) {
      if (!seek) under.seek = false; // someone else waits for it now: a seek no longer cancels it
      return under.promise;
    }
    const controller = new AbortController();
    const entry = this.index.resources[name];
    const path = joinPath(this.base, name);
    const promise = (async () => {
      try {
        // A length its index gives over the cap of a data file is not read; a file is read no further than its stated length.
        if (entry.byte_length > LIMITS.resource) throw new ReplayProblem("size.cap", `${this.file} gives ${path} the length ${entry.byte_length.toLocaleString("en-US")}, over this reader's cap of ${LIMITS.resource.toLocaleString("en-US")} bytes for a data file: it is not read.`, path, `resources.${name}`);
        this.fetched += 1;
        // The digest the index gives goes with the read: a resolver given a keep by its page may give a file kept under it
        // (src/spatial/resolver.js), which it has held to it already (holdTo); one held to it here is handed back to be kept
        // (`kept`), where the page asked for that, while whoever asked for the file has it.
        const buffer = await this.resolver.read(path, { limit: entry.byte_length, signal: controller.signal, sha256: entry.sha256 });
        if (buffer.byteLength !== entry.byte_length) throw new ReplayProblem("resource.length", `${path} is ${buffer.byteLength.toLocaleString("en-US")} bytes; ${this.file} gives ${entry.byte_length.toLocaleString("en-US")}.`, path, `resources.${name}`);
        const passed = PASSED.get(buffer) === entry.sha256;
        PASSED.delete(buffer); // once: what is done with the bytes later is not the resolver's word
        if (!passed && (await sha256(buffer)) !== entry.sha256) throw new ReplayProblem("resource.digest", `${path} does not have the SHA-256 that ${this.file} gives.`, path, `resources.${name}`);
        if (this.resolver.keeps) await this.keep(entry.sha256, buffer);
        if (this.delay) await this.delay(name);
        if (controller.signal.aborted) throw controller.signal.reason ?? new DOMException("aborted", "AbortError");
        this.resources.set(name, { buffer, used: ++this.tick });
        this.bytes += buffer.byteLength;
      } catch (error) {
        // A file longer than the length its index gives (the limit it is read to) is said as the length it is.
        const problem = error instanceof ReplayProblem && error.code === "size.cap" && entry.byte_length <= LIMITS.resource ? new ReplayProblem("resource.length", `${path} is larger than the ${entry.byte_length.toLocaleString("en-US")} bytes ${this.file} gives.`, path, `resources.${name}`) : error;
        if (problem instanceof ReplayProblem) this.failed.set(name, problem);
        throw problem;
      } finally {
        this.loading.delete(name);
      }
    })();
    this.loading.set(name, { promise, controller, seek });
    return promise;
  }

  /** Hand a file to the page's keep: not waited for, but where more than KEEPING bytes are on their way there. */
  keep(digest, buffer) {
    this.keeping += buffer.byteLength;
    const kept = Promise.resolve(this.resolver.kept(digest, buffer)).catch(() => {}).then(() => void (this.keeping -= buffer.byteLength));
    return this.keeping > KEEPING ? kept : undefined;
  }

  /**
   * Keep a resource from being evicted under the budget until it is unpinned: the whole check's (RunView.verify), while
   * it reads on in it. Only `release` lets go of a pinned resource.
   */
  pin(name) {
    this.pinned.add(name);
  }

  unpin(name) {
    this.pinned.delete(name);
  }

  /** Let go of the least lately used resources while more than the budget is held, never of one in `keep` nor a pinned one. */
  evict(keep = new Set()) {
    if (this.bytes <= this.budget) return;
    const idle = [...this.resources].filter(([name]) => !keep.has(name) && !this.pinned.has(name)).sort((a, b) => a[1].used - b[1].used);
    for (const [name, held] of idle) {
      if (this.bytes <= this.budget) break;
      this.letGo(name, held);
    }
  }

  /**
   * Let go of one resource now, and of every view of it (the whole check, a row at a time: the scale round). It is read,
   * and held to its length and digest, again where it is asked for again. One that is being read is left alone.
   */
  release(name) {
    const held = this.resources.get(name);
    if (held) this.letGo(name, held);
  }

  /** One resource and every view of it, gone. */
  letGo(name, held) {
    this.resources.delete(name);
    this.bytes -= held.buffer.byteLength;
    for (const key of this.viewsOf.get(name) ?? []) this.views.delete(key);
    this.viewsOf.delete(name);
  }

  /** What is held now, for the measurements and the tests. */
  held() {
    return { resources: this.resources.size, bytes: this.bytes, views: this.views.size, loading: this.loading.size, fetched: this.fetched };
  }
}
