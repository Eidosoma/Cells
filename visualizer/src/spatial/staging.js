// Whether a package of the spatial replay may be staged for a public page, as far as its manifest says
// (docs/spatial_replay_v2/SPECIFICATION.md, section 14; DECISIONS.md, decision 5).
//
// A package marked private is played through the local server only, and one that states no licence has no terms to
// be published under: a staging tool refuses both, and says which. The rule is here once, for the tool that stages the
// site (tools/stage_site.mjs) and for any reader that stands on a public page.

import { FORMATS } from "./contract.js";

/** Whether a parsed JSON document is a manifest of the spatial replay. */
export const isSpatialManifest = (data) => data !== null && typeof data === "object" && data.format === FORMATS.package;

/**
 * Why a package must not be staged for a public page, in words; null where its manifest gives no reason.
 * `name` is what to call the package (its folder).
 */
export function stagingRefusal(manifest, name = "The package") {
  if (!isSpatialManifest(manifest)) return `${name} holds no manifest of the spatial replay.`;
  if (manifest.visibility !== "public") return `${name} is marked ${typeof manifest.visibility === "string" ? manifest.visibility : "with no visibility"}: only a package marked public is staged, and a private one is played through the local server only.`;
  if (typeof manifest.licence !== "string" || !manifest.licence.trim()) return `${name} states no licence: a package is staged under the terms it states, and this one states none.`;
  return null;
}
