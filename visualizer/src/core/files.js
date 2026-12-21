// The files block (docs/HOSTING_AND_API.md, section 12, the site's store, from the nineteenth head): where a release keeps
// the files its page fetches. A release of the site puts each such file in a store shared by its releases, at an address
// made of its content, so that a file that does not change between releases keeps its address and stays in the
// browser's cache. The site's staging writes one block into the head of each page a release writes, after its host
// profile (src/core/host.js), and never inside <cells-viewer>:
//
//   <script type="application/json" id="cells-files">{"format": "cells.visualizer.files@1", "store": "/r/store/", "files": {"shapes/pack-animals-ions-2.json": "<hash>", "packages/demo-patch/": "<hash>"}}</script>
//
// `store` is an absolute path of the page's own site, beginning and ending with "/". Each key of `files` is a path
// relative to the page's base, as the page asks for it; its hash is the first 32 characters, in lower-case hex, of a
// SHA-256 the staging worked out (the page never works one out). A key that does not end in "/" is a file: its address is
// store + hash + "/" + the key's last segment. A key that ends in "/" is a folder kept whole: a path under it has the
// address store + hash + "/" + the folder's own last segment + "/" + the rest of the path. An exact file key is looked
// for first, then the longest folder key the path begins with. A path with no entry is asked as it is, relative to the
// page's base, as before.
//
// Keys are written, and asked paths looked up, in one form: no leading "./" or "/", no "..", no empty segment, no query
// and no fragment. The page brings a path it asks for to that form before it looks (a "." segment taken out, a ".." taking
// the one before it), and carries a query or fragment over to the address. A path with a scheme or a leading "/", one
// that climbs above the base, and one with an empty segment or a backslash, is no path relative to the base: it is never
// looked up, and is asked exactly as given. So is every path on a page with no block (the artifact, the local server, a
// file on disk, every release staged before the store), and every path with no entry.
//
// A block that cannot be read (not JSON, not an object, another format, a `store` that is not such a path, a hash that
// is not 32 lower-case hex characters, a key that is not a safe relative path) is as no block, with what was wrong in
// `problem`; nothing is thrown or logged. A safe segment, of a key or of the store, is one or more of the characters a
// path's segment holds as themselves in an address (letters, digits and - . _ ~ ! $ & ' ( ) * + , ; = @), and neither "."
// nor "..": no "%", no "\", no ":" and no space. Within the format's major, what a reader does not know is left aside.

export const FILES_FORMAT = "cells.visualizer.files@1";
export const FILES_ELEMENT = "cells-files";
/** What a page with no block has: every path asked as it is. */
export const FILES_NONE = Object.freeze({ format: null, store: null, files: null, problem: null });

const SEGMENT = /^[A-Za-z0-9._~!$&'()*+,;=@-]+$/;
const HASH = /^[0-9a-f]{32}$/;
const safeSegment = (segment) => SEGMENT.test(segment) && segment !== "." && segment !== "..";

/** Whether `key` is a key in the block's one form: a file's path, or a folder's with its "/". */
function safeKey(key) {
  if (typeof key !== "string" || !key) return false;
  const segments = (key.endsWith("/") ? key.slice(0, -1) : key).split("/");
  return segments.every(safeSegment);
}

/** Whether `store` is an absolute path of the page's own site, beginning and ending with "/". */
function safeStore(store) {
  if (typeof store !== "string" || !store.startsWith("/") || !store.endsWith("/")) return false;
  if (store === "/") return true;
  return store.slice(1, -1).split("/").every(safeSegment);
}

/** The block a text gives: FILES_NONE where there is no text, and where the text is not a block (with its problem). */
export function filesBlock(text) {
  if (text === null || text === undefined) return FILES_NONE;
  const wrong = (problem) => Object.freeze({ ...FILES_NONE, problem });
  let block;
  try {
    block = JSON.parse(text);
  } catch {
    return wrong("the files block is not JSON");
  }
  if (!block || typeof block !== "object" || Array.isArray(block)) return wrong("the files block is not an object");
  if (block.format !== FILES_FORMAT) return wrong(`the files block's format is not ${FILES_FORMAT}`);
  if (!safeStore(block.store)) return wrong("the files block's store is not an absolute path of the page's own site, beginning and ending with /");
  if (!block.files || typeof block.files !== "object" || Array.isArray(block.files)) return wrong("the files block's files is not an object");
  const files = new Map();
  for (const [key, hash] of Object.entries(block.files)) {
    if (!safeKey(key)) return wrong(`the files block's key ${JSON.stringify(key).slice(0, 80)} is not a safe relative path`);
    if (typeof hash !== "string" || !HASH.test(hash)) return wrong(`the files block's hash for ${JSON.stringify(key).slice(0, 80)} is not 32 lower-case hex characters`);
    files.set(key, hash);
  }
  return Object.freeze({ format: FILES_FORMAT, store: block.store, files, problem: null });
}

// The block of each document, read once.
const READ = new WeakMap();

/** The block of the page `root` belongs to (a document): read once, or FILES_NONE where it has none. */
export function readFiles(root = globalThis.document) {
  if (!root || (typeof root !== "object" && typeof root !== "function")) return FILES_NONE;
  if (READ.has(root)) return READ.get(root);
  let element = null;
  try {
    element = root.getElementById?.(FILES_ELEMENT) ?? null;
  } catch {
    element = null;
  }
  let block = FILES_NONE;
  if (element) block = String(element.getAttribute?.("type") || "").toLowerCase() !== "application/json" ? Object.freeze({ ...FILES_NONE, problem: "the files block is not a JSON block" }) : filesBlock(element.textContent);
  READ.set(root, block);
  return block;
}

/**
 * An asked path in the block's form: { form, last, tail } (`form` the path, a folder's with its "/"; `tail` its query and
 * fragment), or null where it is no path relative to the base, or is the base itself.
 */
function formOf(path) {
  const text = String(path);
  if (!text || /^[A-Za-z][A-Za-z0-9+.-]*:/.test(text) || text.startsWith("/") || text.includes("\\")) return null;
  const cut = text.search(/[?#]/);
  const body = cut < 0 ? text : text.slice(0, cut), tail = cut < 0 ? "" : text.slice(cut);
  const given = body.split("/"), segments = [];
  let folder = false;
  for (const [n, segment] of given.entries()) {
    const last = n === given.length - 1;
    folder = last && (segment === "" || segment === "." || segment === "..");
    if (segment === "." || (last && segment === "")) continue;
    if (segment === "") return null;
    if (segment === "..") {
      if (!segments.length) return null;
      segments.pop();
    } else segments.push(segment);
  }
  if (!segments.length) return null;
  return { form: segments.join("/") + (folder ? "/" : ""), segments, folder, tail };
}

/**
 * The entry a path has in a block: { key, hash, address } (the address with the path's query and fragment), or null
 * where the block has none for it (or the page no block, or the path is not one the block's keys can name).
 */
export function entryOf(path, block = readFiles()) {
  if (!block?.files?.size) return null;
  const asked = formOf(path);
  if (!asked) return null;
  const { form, segments, folder, tail } = asked;
  if (!folder && block.files.has(form)) {
    const hash = block.files.get(form);
    return { key: form, hash, address: `${block.store}${hash}/${segments[segments.length - 1]}${tail}` };
  }
  // The longest folder key the path begins with: its own form first where it is a folder, then each folder above it.
  for (let n = folder ? segments.length : segments.length - 1; n > 0; n -= 1) {
    const key = `${segments.slice(0, n).join("/")}/`;
    if (!block.files.has(key)) continue;
    const hash = block.files.get(key);
    return { key, hash, address: `${block.store}${hash}/${segments[n - 1]}/${form.slice(key.length)}${tail}` };
  }
  return null;
}

/** The address the page asks for a path relative to its base: its entry's in the block, else the path exactly as given. */
export function addressOf(path, block = readFiles()) {
  return entryOf(path, block)?.address ?? path;
}
