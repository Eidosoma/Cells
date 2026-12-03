// A play package's files read from a folder on disk, for the tests and the tools: the reader's resolver
// (src/spatial/resolver.js) over node:fs. It follows no link and reads nothing over the limit it is given.

import { lstat, readFile } from "node:fs/promises";
import path from "node:path";
import { ReplayProblem, safePath } from "../../src/spatial/contract.js";

/** `delay` (milliseconds, or a function of the path) holds each read back: a slow answer, for the tests of seeking. */
export function folderResolver(folder, { delay = 0, log = null } = {}) {
  return {
    kind: "folder",
    async read(file, { limit = null, signal } = {}) {
      if (!safePath(file)) throw new ReplayProblem("path.form", `${JSON.stringify(file)} is not a path inside the package.`, String(file));
      let here = folder, found = null;
      for (const part of file.split("/")) {
        here = path.join(here, part);
        found = await lstat(here).catch(() => null);
        if (!found) throw new ReplayProblem("path.missing", `${file} is not there.`, file);
        if (found.isSymbolicLink()) throw new ReplayProblem("path.link", `${file} is reached through a link: a package holds its files itself, and no link is followed.`, file);
      }
      if (!found.isFile()) throw new ReplayProblem("path.kind", `${file} is not a file.`, file);
      if (limit != null && found.size > limit) throw new ReplayProblem("size.cap", `${file} is ${found.size.toLocaleString("en-US")} bytes, over this reader's cap of ${limit.toLocaleString("en-US")}: it is not read.`, file);
      log?.push(file);
      const wait = typeof delay === "function" ? delay(file) : delay;
      if (wait) await new Promise((resolve) => setTimeout(resolve, wait));
      if (signal?.aborted) throw signal.reason ?? new DOMException("aborted", "AbortError");
      const raw = await readFile(here);
      return raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
    },
  };
}
