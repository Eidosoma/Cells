// Where a play package's files come from. A resolver gives one file by its path in the package:
//
//   read(path, { limit, signal }) -> Promise<ArrayBuffer>
//
// It refuses a path that is not inside the package, and a file over `limit` bytes before reading it where it can
// tell the size first. A file that is not there is a ReplayProblem with the code "path.missing". Two are here: over
// HTTP beside the page, and over the files of a folder the visitor chose. A package is untrusted input
// (specification, section 5.7): a resolver follows no link and reads nothing a package's document did not name.
//
// Kept files (the reader's speed round, point 8). Nothing is kept unless the page asks: the HTTP resolver fetches every
// file with `cache: "no-store"`, so that a visit fetches the whole package again. A page may give it a `keep` (a store of
// files by their SHA-256: `memoryKeep()` for one visit, `cacheKeep(name)` in the browser's Cache Storage across visits).
// Then the data files, and they only, are kept: the array store reads each with the SHA-256 its index gives
// (`sha256`), and once it has held a file to that digest it hands it to `kept`. A file read with a digest is first looked
// for in the keep, and given only if it is that digest's bytes (held again here: a kept copy that is not is let go and the
// file fetched); else it is fetched as before. Every document (the manifest, the hints, a run's view, index, events and
// evidence) is read with no digest, so always fetched: the index read fresh at each visit names its data files by their
// digests, and a changed data file has another. The one thing a keep changes: a data file whose bytes changed while its
// index did not is refused (resource.digest) when fetched, and played from the copy kept under the digest the index
// still gives. So a keep is for a package its owner publishes, never for one that is not public (a local page, an unlisted
// page), and the public page has one only on the owner's word.

import { ReplayProblem, safePath } from "./contract.js";
import { sha256 } from "./arrays.js";

/** A keep of files by their SHA-256 for one visit, in memory: { get, put, delete }, each answering a promise. */
export function memoryKeep() {
  const files = new Map();
  return {
    kind: "memory",
    files,
    get: async (digest) => files.get(digest),
    put: async (digest, buffer) => void files.set(digest, buffer.slice(0)),
    delete: async (digest) => void files.delete(digest),
  };
}

/**
 * A keep of files by their SHA-256 across visits, in the browser's Cache Storage (`caches`, given, or the page's own) under
 * the name `name`: each file under an address made of its digest alone, never fetched (keep.invalid is no host).
 */
export function cacheKeep(name, { caches = globalThis.caches } = {}) {
  const address = (digest) => `https://keep.invalid/sha256/${digest}`;
  const open = () => caches.open(name);
  return {
    kind: "cache",
    async get(digest) {
      const found = await (await open()).match(address(digest));
      return found ? found.arrayBuffer() : undefined;
    },
    async put(digest, buffer) {
      await (await open()).put(address(digest), new Response(buffer.slice(0), { headers: { "content-type": "application/octet-stream" } }));
    },
    async delete(digest) {
      await (await open()).delete(address(digest));
    },
  };
}

function refuseUnsafe(path) {
  if (!safePath(path)) throw new ReplayProblem("path.form", `${JSON.stringify(path)} is not a path inside the package.`, String(path));
}

function refuseLarge(path, bytes, limit) {
  if (limit != null && bytes > limit) throw new ReplayProblem("size.cap", `${path} is ${bytes.toLocaleString("en-US")} bytes, over this reader's cap of ${limit.toLocaleString("en-US")}: it is not read.`, path);
}

/**
 * A package served under `base` (an address that ends at the package's folder). A redirect is an error: a package's
 * files are where its documents say they are.
 */
export function httpResolver(base, { fetch = globalThis.fetch, keep = null } = {}) {
  const root = String(base).replace(/\/+$/, ""), served = new WeakSet();
  return {
    kind: "http",
    keeps: Boolean(keep),
    async read(path, { limit = null, signal, sha256: digest = null } = {}) {
      refuseUnsafe(path);
      // A data file kept under the digest its index gives, held to that digest before it is given.
      if (keep && typeof digest === "string") {
        const found = await keep.get(digest).catch(() => undefined);
        if (found && (limit == null || found.byteLength <= limit) && (await sha256(found)) === digest) {
          served.add(found);
          return found;
        }
        if (found) await keep.delete(digest).catch(() => {});
      }
      let response;
      try {
        response = await fetch(`${root}/${path}`, { signal, redirect: "error", cache: "no-store" });
      } catch (error) {
        if (error?.name === "AbortError") throw error;
        throw new ReplayProblem("path.missing", `${path} could not be fetched (${String(error?.message || error).slice(0, 120)}).`, path);
      }
      if (!response.ok) throw new ReplayProblem("path.missing", `${path} is not there (the server answered ${response.status}).`, path);
      const stated = Number(response.headers.get("content-length"));
      if (Number.isFinite(stated)) refuseLarge(path, stated, limit);
      const buffer = await response.arrayBuffer();
      refuseLarge(path, buffer.byteLength, limit);
      return buffer;
    },
    /** A data file the store has held to its digest (`sha256`), kept where the page gave a keep; else nothing. */
    async kept(digest, buffer) {
      if (!keep || typeof digest !== "string" || served.has(buffer)) return;
      await keep.put(digest, buffer).catch(() => {});
    },
  };
}

/**
 * The files of a folder the visitor chose: `files` maps each path in the package to its File (or Blob). See
 * `filesOfFolder` for the list a folder input gives.
 */
export function filesResolver(files) {
  return {
    kind: "files",
    async read(path, { limit = null, signal } = {}) {
      refuseUnsafe(path);
      const file = files.get(path);
      if (!file) throw new ReplayProblem("path.missing", `${path} is not there.`, path);
      refuseLarge(path, file.size, limit);
      const buffer = await file.arrayBuffer();
      if (signal?.aborted) throw signal.reason ?? new DOMException("aborted", "AbortError");
      return buffer;
    },
  };
}

/**
 * The map `filesResolver` reads, from the files a folder input lists (each with `webkitRelativePath`, which begins
 * with the chosen folder's own name): the package's folder is the one that holds `manifestFile`, nearest the top.
 */
export function filesOfFolder(list, manifestFile) {
  const entries = [...list].map((file) => ({ file, parts: String(file.webkitRelativePath || file.name).split("/") }));
  const tops = entries.filter((entry) => entry.parts[entry.parts.length - 1] === manifestFile).sort((a, b) => a.parts.length - b.parts.length);
  if (!tops.length) return new Map();
  const prefix = tops[0].parts.slice(0, -1);
  const files = new Map();
  for (const { file, parts } of entries) if (prefix.every((part, k) => parts[k] === part)) files.set(parts.slice(prefix.length).join("/"), file);
  return files;
}
