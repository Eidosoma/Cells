// A richer surface over a plain one, above the Standard quality level (src/core/quality.js): what the Machines shelves'
// organelles (lenses/machines_levels.js) and the Cell view's parts (lenses/cell_levels.js) wear there.

import * as THREE from "../three.js";

/** The rim's soft light: a pale one, the same for all, so that no surface takes another's hue from it. */
export const SHEEN = 0xdfe9f2;

/** What a richer surface takes over from the plain one as it is: how it is cut, seen through and coloured never changes. */
const KEPT = ["side", "transparent", "opacity", "depthWrite", "depthTest", "vertexColors", "flatShading", "clippingPlanes", "clipIntersection", "toneMapped", "alphaTest", "blending", "polygonOffset", "polygonOffsetFactor", "polygonOffsetUnits", "visible", "name"];
/** What a view changes from frame to frame as its things fade. */
export const FADING = ["transparent", "opacity", "depthWrite", "toneMapped", "visible"];

/** The named properties of `rich` are the plain surface's own from here on, whatever becomes of them. */
export function readThrough(rich, plain, names = FADING) {
  for (const name of names) if (name in plain) Object.defineProperty(rich, name, { get: () => plain[name], set() {}, configurable: true, enumerable: true });
  return rich;
}

/**
 * A richer surface over a plain one: its colour is the plain one's own (the same object, so that a change of theme paints
 * both), and so are its marks (`userData`), its opacity and its cuts. A shadow is cut where the part is (`clipShadows`).
 */
export function wornOver(plain, surface) {
  const rich = new THREE.MeshPhysicalMaterial({ metalness: 0, sheenColor: SHEEN, clipShadows: true, ...surface });
  for (const key of KEPT) rich[key] = plain[key];
  rich.color = plain.color;
  rich.userData = plain.userData;
  return rich;
}
