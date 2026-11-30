// Where a play package's files come from. A resolver gives one file by its path in the package:
//
//   read(path, { limit, signal }) -> Promise<ArrayBuffer>
//
// It refuses a path that is not inside the package, and a file over `limit` bytes before reading it where it can
// tell the size first. A file that is not there is a ReplayProblem with the code "path.missing". Two are here: over
// HTTP beside the page, and over the files of a folder the visitor chose. A package is untrusted input
// (specification, section 5.7): a resolver follows no link and reads nothing a package's document did not name.

import { ReplayProblem, safePath } from "./contract.js";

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
export function httpResolver(base, { fetch = globalThis.fetch } = {}) {
  const root = String(base).replace(/\/+$/, "");
  return {
    kind: "http",
    async read(path, { limit = null, signal } = {}) {
      refuseUnsafe(path);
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
