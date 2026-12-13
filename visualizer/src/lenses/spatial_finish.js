// The finishes of the spatial replay's view (src/lenses/spatial_scene.js): how a shape the run records, a shape drawn
// as illustration, and a mark are told apart by more than their tone (docs/spatial_replay_v2/SPECIFICATION.md,
// sections 8.1 and 10.2; schema/QUANTITY_LAYERS.md, rules 8 and 11).
//
//   recorded     glazed: smooth and glossy, with a clear coat that takes the studio's reflections
//   illustrated  unglazed: matte, with fine rings engraved across the shape's own axis, so that it reads as a drawing
//                in any colour, in both themes and to every kind of sight. The rings are the same all the way round
//                that axis (a ring is no mark that could show a turn about it, nor a roll a heading has not), and they
//                are fixed on the shape: nothing about them moves but the shape.
//   mark         a bright bead on a frame, outside filmic light, so that its colour stays the legend's
//   ink          the arrow of a junction's way (src/lenses/spatial_junctions.js): matte, outside filmic light and with
//                little of the studio's reflections, so that its tone, the page's ink, reads at any angle
//   faded        while colour carries a quantity, a part it is not recorded for: faint glass in its own tone
//
// And one look for a shape whose quantity has no value at the time shown: broad bands of two neutral greys along the
// shape's axis, which no colour of a scale is (colour by value, src/lenses/spatial_colour.js).
//
// Each finish is a standard physical material of three.js with the viewer's resting look added by core/materials.js
// (`enrich`: its soft rim and the switches the look's guard steps down), and this view's own few lines after it. Every
// finish is opaque and writes depth, so that contact shade (core/passes.js) and the shadows between parts take it;
// but a shape a package says is see-through (`see_through`, docs/spatial_replay_v2/SHAPES.md) is drawn in its finish
// as glass, so that what lies inside it can be seen, and still reads as a solid of that finish:
//   - its far side (`see` "back") and its near side ("front") are drawn in two passes after everything opaque, the far
//     side first, each blended over what is behind it and writing no depth; so whatever is opaque inside it, behind it or
//     in front of it is in its right place from every direction, by the depth of what is opaque;
//   - it is clear where it faces the eye and more opaque at its rim, as glass is, so that its outline stays; it keeps
//     its finish's gloss and clear coat (recorded), or its matte and its engraved rings, which are drawn more opaque than
//     the glass so that they still read (an illustration); its colour by value tints the glass; and the bands of no
//     value are drawn opaque enough to read;
//   - it casts no shadow, which would darken what it is drawn to show, and takes no part in contact shade; it takes the
//     shadows of what is inside it and round it.
// The order of two see-through shapes, one inside the other, is the scene's (spatial_scene.js).

import * as T from "../three.js";
import { enrich } from "../core/materials.js";

/**
 * The spacing of an illustration's engraved rings on a shape, in the picture's units: a share of the shape's own
 * thickness, so that a thin shaft and a large body each carry rings that read as a finish and not as stripes. The bands
 * of no value are four rings wide.
 */
export function ringSpacing(thickness) {
  return Math.min(0.22, Math.max(0.03, 0.3 * thickness));
}
export const BANDS = 4;

/** The tones of the look of no value, in each theme (sRGB): broad bands of the two. */
export const BLANK = { light: ["#5f666d", "#8e959c"], dark: ["#7a828a", "#a7aeb5"] };

const FINISH = {
  recorded: { roughness: 0.3, clearcoat: 0.6, clearcoatRoughness: 0.18, env: 1.0, rim: 0.2 },
  illustrated: { roughness: 0.82, clearcoat: 0, clearcoatRoughness: 1, env: 0.42, rim: 0.12, engraved: true },
  mark: { roughness: 0.28, clearcoat: 0.9, clearcoatRoughness: 0.12, env: 0.9, rim: 0.3, mark: true },
  ink: { roughness: 0.7, clearcoat: 0, clearcoatRoughness: 1, env: 0.2, rim: 0.15, mark: true },
  // While colour carries a quantity, a part it is not recorded for: faint glass in its own tone, no colour of a scale.
  faded: { roughness: 0.35, clearcoat: 0, clearcoatRoughness: 1, env: 0.6, rim: 0.25, glass: 0.2 },
};

/**
 * A see-through shape's glass, by its pass: how opaque it is where it faces the eye, and how much more at its rim. Its
 * far side is fainter than its near side, so that it reads as the inside of the far wall; "both" is a swept form's
 * glass, drawn on both sides in one pass. An illustration's engraved ring is drawn `line` opaque on glass, fainter on
 * the far side, and the bands of no value at least SEE_BLANK.
 */
export const SEE = Object.freeze({ back: { opacity: 0.16, rim: 0.3, line: 0.24, side: T.BackSide }, front: { opacity: 0.24, rim: 0.5, line: 0.34, side: T.FrontSide }, tint: { opacity: 0.45, rim: 0.5, line: 0.34, side: T.FrontSide }, both: { opacity: 0.22, rim: 0.45, line: 0.3, side: T.DoubleSide } });
const SEE_BLANK = 0.6;
/**
 * Where see-through glass stands in the order of what is drawn over the opaque picture (three.js's renderOrder): far
 * sides from 1, the largest first; faint glass, and a see-through shape's swept form, at 1.9; near sides from 2, the
 * smallest first; a tube's or a surface's glass outermost, its far side first of all and its near side last. The marks
 * seen through the parts stay last (10).
 */
export const SEE_ORDER = Object.freeze({ back: 1, faded: 1.9, front: 2, outerBack: 0.999, outerFront: 2.999 });

const VERTEX_COMMON = /* glsl */ `
attribute vec4 aSpLook;
varying float vSpAxial;
varying float vSpBlank;
varying float vSpRing;
`;
// Along the shape's own axis (a unit form's +y, at its true length), from where the piece stands on the shape: one
// coordinate across the pieces of a capsule, and a tube's own length along its centreline.
const VERTEX_AXIAL = /* glsl */ `
#ifdef USE_INSTANCING
float spLong = length(instanceMatrix[1].xyz);
#else
float spLong = 1.0;
#endif
vSpAxial = aSpLook.x + aSpLook.y * position.y * spLong;
vSpBlank = aSpLook.z;
vSpRing = max(aSpLook.w, 1e-3);
`;
const FRAGMENT_COMMON = /* glsl */ `
varying float vSpAxial;
varying float vSpBlank;
varying float vSpRing;
uniform float uSpEdge;
uniform vec3 uSpBlankA;
uniform vec3 uSpBlankB;
// How much of a pattern of this spacing shows where one pixel covers \`foot\`: all of it while the pattern is wide on the
// screen, none once a pixel covers most of a step, so that it never breaks up into speckle; its mean stands in.
float spShows(float spacing, float foot) { return 1.0 - smoothstep(0.22 * spacing, 0.55 * spacing, foot); }
`;
const FRAGMENT_TINT = /* glsl */ `
{
  float spFoot = max(fwidth(vSpAxial), 1e-6);
  #ifdef SP_ENGRAVED
  // An engraved ring: a thin line across the axis, a little darker, its edge smoothed over one pixel.
  float spAway = abs(fract(vSpAxial / vSpRing + 0.5) - 0.5) * vSpRing;
  float spLine = 1.0 - smoothstep(0.11 * vSpRing - spFoot, 0.11 * vSpRing + spFoot, spAway);
  diffuseColor.rgb *= 1.0 - 0.2 * mix(0.22, spLine, spShows(vSpRing, spFoot));
  #ifdef SP_SEE
  // On glass, a ring is drawn more opaque than the glass, so that the illustration's finish still reads.
  diffuseColor.a = mix(diffuseColor.a, SP_SEE_LINE, spLine * spShows(vSpRing, spFoot));
  #endif
  #endif
  if (vSpBlank > 0.5) {
    // No value: bands of two greys along the axis, in place of any colour.
    float spBand = ${BANDS.toFixed(1)} * vSpRing;
    float spSide = smoothstep(0.25 - spFoot / spBand, 0.25 + spFoot / spBand, abs(fract(vSpAxial / spBand) - 0.5));
    diffuseColor.rgb = mix(uSpBlankA, uSpBlankB, mix(0.5, spSide, spShows(spBand, spFoot)));
    #ifdef SP_SEE
    diffuseColor.a = max(diffuseColor.a, ${SEE_BLANK.toFixed(2)});
    #endif
  }
}
`;
const FRAGMENT_EDGE = /* glsl */ `
// An edge that reads on a light page: a little darker where the surface turns away from the eye.
outgoingLight *= 1.0 - uSpEdge * pow(1.0 - clamp(abs(dot(normalize(vViewPosition), normal)), 0.0, 1.0), 2.6);
`;

/**
 * A finish's material: "recorded", "illustrated" or "mark". `numbers` is the stage's shared set of the resting look
 * (null without a stage: the material is then drawn as it is, with this view's lines alone); `vertexColours` for a
 * tube, whose colour is in its vertices (an instanced form's is in its instances); `see` for a see-through shape's
 * glass, by its pass (SEE: "back", "front" or "both"), or null. Faded glass is glass already: it takes no `see`.
 */
export function finishMaterial(finish, { numbers = null, vertexColours = false, dark = false, see = null } = {}) {
  const spec = FINISH[finish], glass = see && !spec.glass && !spec.mark ? SEE[see] : null;
  const material = new T.MeshPhysicalMaterial({ color: 0xffffff, roughness: spec.roughness, metalness: 0, clearcoat: spec.clearcoat, clearcoatRoughness: spec.clearcoatRoughness, envMapIntensity: spec.env, vertexColors: vertexColours });
  if (spec.glass) {
    // Glass: see-through, its rim a little more opaque, and no part of contact shade or of a shadow.
    Object.assign(material, { transparent: true, opacity: spec.glass, depthWrite: false });
    material.userData.noContact = true;
  }
  if (glass) {
    // A see-through shape's glass, one of its two sides (or both): in its finish, over what is behind it, writing no depth.
    Object.assign(material, { transparent: true, opacity: glass.opacity, depthWrite: false, side: glass.side });
    material.userData.noContact = true;
    material.userData.see = see;
  }
  if (numbers) enrich(material, numbers, { rim: spec.rim, power: 2.4, alphaRim: spec.glass ? 0.35 : glass ? glass.rim : 0 });
  const uniforms = { uSpEdge: { value: 0 }, uSpBlankA: { value: new T.Color() }, uSpBlankB: { value: new T.Color() } };
  material.userData.finish = finish;
  material.userData.spatial = uniforms;
  const before = Object.prototype.hasOwnProperty.call(material, "onBeforeCompile") ? material.onBeforeCompile : null;
  const key = Object.prototype.hasOwnProperty.call(material, "customProgramCacheKey") ? material.customProgramCacheKey() : "";
  material.onBeforeCompile = (shader, renderer) => {
    before?.call(material, shader, renderer);
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader.replace("#include <common>", `#include <common>\n${VERTEX_COMMON}`).replace("#include <begin_vertex>", `#include <begin_vertex>\n${VERTEX_AXIAL}`);
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", `#include <common>\n${spec.engraved ? "#define SP_ENGRAVED\n" : ""}${glass ? `#define SP_SEE\n#define SP_SEE_LINE ${glass.line.toFixed(2)}\n` : ""}${FRAGMENT_COMMON}`)
      .replace("#include <color_fragment>", `#include <color_fragment>\n${FRAGMENT_TINT}`)
      .replace("#include <opaque_fragment>", `${FRAGMENT_EDGE}\n#include <opaque_fragment>`);
  };
  material.customProgramCacheKey = () => `${key}|cells-spatial-${finish}${vertexColours ? "-v" : ""}${glass ? `-see-${see}` : ""}`;
  // A mark's colour is what the legend shows: it stays out of filmic light and casts no contact shade.
  if (spec.mark) {
    material.toneMapped = false;
    material.userData.noContact = true;
  }
  setTheme(material, dark);
  return material;
}

/**
 * A mark seen through what stands in front of it: faint, and drawn over the parts, so that a mark that turns behind
 * its own shaft or body can still be followed. It shares the marks' instances and their colours.
 */
export function ghostMaterial() {
  const material = new T.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.4, depthTest: false, depthWrite: false, toneMapped: false });
  material.userData.noContact = true;
  return material;
}

/** The theme's part of a finish: how dark its edges are drawn, and the greys of no value. */
export function setTheme(material, dark) {
  const uniforms = material.userData.spatial;
  if (!uniforms) return;
  uniforms.uSpEdge.value = dark ? 0.1 : material.userData.finish === "mark" ? 0.45 : 0.3;
  const [a, b] = BLANK[dark ? "dark" : "light"];
  uniforms.uSpBlankA.value.set(a);
  uniforms.uSpBlankB.value.set(b);
}
