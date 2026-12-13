// The host profile (docs/HOSTING_AND_API.md, section 3): what the page's host allows, as one small JSON block that the
// site's staging writes into each release's page (tools/stage_site.mjs):
//
//   <script type="application/json" id="cells-host">{"format": "cells.visualizer.host@1", "release": "v49", "links": "query", "api": null, "packages": "packages/"}</script>
//
// The page learns its host from it and never from its own address. A page with no block (the artifact, the local server,
// a file on disk) has the defaults, which are the artifact's: no release named, only the outer link's #name is a link,
// no API, and no packages. A block that cannot be read gives the defaults too, with what was wrong in `problem`; nothing
// is thrown or logged. `packages` (docs/HOSTING_AND_API.md, section 11) is where a release holds the play packages of the
// spatial replay it carries, a folder's name relative to its page (`packages/`): the page lists and plays those alone. A
// page that carries a block is never the local server's page (src/ui/viewer.js, localPage), whatever else its head says.
// `kind` says which of a release's pages it is: "public" (its page and its root page; a block that names no kind is one),
// or "unlisted", the page a release writes for an unlisted experiment (the owner's decision of 11 December 2026), which
// plays the one package at its own address, `/experiments/<UUID>/` (unlistedIdOf), and nothing else.

export const HOST_FORMAT = "cells.visualizer.host@1";
export const HOST_ELEMENT = "cells-host";
/** What a page with no profile has: as on the artifact. */
export const HOST_DEFAULTS = Object.freeze({ format: null, release: null, links: "hash", api: null, packages: null, kind: null, problem: null });
const KINDS = new Set(["public", "unlisted"]);
/** Where an unlisted experiment's page stands on the site, and its package beside it (the page's own address alone). */
export const UNLISTED_PREFIX = "/experiments/";
/** A version 4 UUID, in lower case: the one form an unlisted experiment's id has. */
export const UUID_V4 = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
/** The id of the unlisted experiment a page's path names (`/experiments/<UUID>/`, exactly), or null. */
export function unlistedIdOf(pathname) {
  const found = /^\/experiments\/([^/]+)\/$/.exec(String(pathname ?? ""));
  return found && UUID_V4.test(found[1]) ? found[1] : null;
}
/** Where a release's packages stand: one folder's name inside the release, relative to its page, with its slash. */
const PACKAGES_PLACE = /^[a-z0-9]+([._-][a-z0-9]+)*\/$/;
const LINKS = new Set(["hash", "query"]);

/** The profile a block's text gives: the defaults where there is no text, and where the text is not a profile. */
export function hostProfile(text) {
  if (text === null || text === undefined) return HOST_DEFAULTS;
  const wrong = (problem) => Object.freeze({ ...HOST_DEFAULTS, problem });
  let block;
  try {
    block = JSON.parse(text);
  } catch {
    return wrong("the host profile is not JSON");
  }
  if (!block || typeof block !== "object" || Array.isArray(block)) return wrong("the host profile is not an object");
  if (block.format !== HOST_FORMAT) return wrong(`the host profile's format is not ${HOST_FORMAT}`);
  if (block.release !== null && block.release !== undefined && typeof block.release !== "string") return wrong("the host profile's release is not a name");
  if (block.links !== undefined && !LINKS.has(block.links)) return wrong("the host profile's links is neither hash nor query");
  if (block.api !== null && block.api !== undefined && typeof block.api !== "string") return wrong("the host profile's api is not an address");
  if (block.packages !== null && block.packages !== undefined && !(typeof block.packages === "string" && PACKAGES_PLACE.test(block.packages))) return wrong("the host profile's packages is not a folder of the release (packages/)");
  if (block.kind !== undefined && !KINDS.has(block.kind)) return wrong("the host profile's kind is neither public nor unlisted");
  // An unlisted page lists nothing: a profile that names both is no profile.
  if (block.kind === "unlisted" && block.packages) return wrong("the host profile of an unlisted page names a folder of packages");
  // Within the format's major, what a reader does not know is left aside.
  return Object.freeze({ format: HOST_FORMAT, release: block.release ?? null, links: block.links ?? HOST_DEFAULTS.links, api: block.api ?? null, packages: block.packages ?? null, kind: block.kind ?? "public", problem: null });
}

/** The profile of the page `root` belongs to (a document): its block, read once, or the defaults. */
export function readHost(root = globalThis.document) {
  let element = null;
  try {
    element = root?.getElementById?.(HOST_ELEMENT) ?? null;
  } catch {
    element = null;
  }
  if (!element) return HOST_DEFAULTS;
  if (String(element.getAttribute?.("type") || "").toLowerCase() !== "application/json") return Object.freeze({ ...HOST_DEFAULTS, problem: "the host profile is not a JSON block" });
  return hostProfile(element.textContent);
}
