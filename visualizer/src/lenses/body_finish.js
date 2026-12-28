// The surfaces of an organ and a body: what lies round the organ is clear, as of glass, and the organ stands solid in it, as of
// unglazed porcelain. What stands where, how large it is and how clear a clear part is are the same at every level; a level adds light,
// shadow, gloss and depth.
//
// Every surface reads what its mesh was made with (body_file.js): how shut in a place is, how thin the body is there, and on a blade how far along
// and across it a place lies. None of it is a measurement, no colour here is one of the legend's, and the light says nothing.
//
// A surface is made once for a level. The page's light and dark differ in numbers alone (`dress`), and so do the organ's stop and the body's (`uNear`),
// so that no shader is made again on the way between them.

import * as THREE from "../three.js";
import { KEY_SHADE_HEAD } from "../core/key_shade.js";

/**
 * What a level gives a figure:
 *   light     per theme, how much falls from the sky, from the lamp (`sun`), from the weak one behind (`back`) and from the studio its gloss mirrors
 *             (`studio`), and how much of the studio's light comes from all round (`round`);
 *   lamp      how much of the lamps a solid part takes: a pale one takes less of a strong light, or it is burnt out;
 *   shut      how much being shut in darkens: the light from all round, the lamps'; how warm the dark is; how much light comes through what is thin;
 *   shadow    how much of the lamp a shadow takes;
 *   takes     how much of what lies behind it the inside of the glass takes, at the organ's stop and at the body's, by the way the eye looks through it (`Span`, body_parts.js);
 *   ground    the ground behind it, where it is another than the view's own (ui/styles.js);
 *   mirrors   how far the far side of the glass mirrors its surroundings too; `cast`: how dark the organ's shadow lies on it.
 */
export const FINISH = {
  standard: { light: { light: { sky: 0.45, sun: 2.9, back: 0.6, studio: 0.4, round: 1 }, dark: { sky: 0.4, sun: 2.5, back: 1, studio: 0.36, round: 1 } }, lamp: 0.92, shut: [1.4, 0.4, 0.8, 0.3], mirrors: 0.25, cast: 0 },
  high: { light: { light: { sky: 0.34, sun: 3.7, back: 0.8, studio: 0.42, round: 0.55 }, dark: { sky: 0.16, sun: 3.7, back: 1.4, studio: 0.42, round: 0.35 } }, lamp: 0.72, shut: [1.4, 0.5, 1, 0.3], shadow: 0.8, mirrors: 0.25, cast: 0 },
  film: { light: { light: { sky: 0.08, sun: 5.4, back: 4, studio: 0.45, round: 0.12 }, dark: { sky: 0.04, sun: 5.2, back: 4, studio: 0.42, round: 0.08 } }, lamp: 0.68, shut: [2, 0.8, 1.3, 0.6], shadow: 0.95, takes: [5.5, 13], mirrors: 0.8, cast: 0.75, ground: "deeper" },
};
/** The lamps' pictures (core/key_shade.js), one set for every level that has shadows. */
export const SHADOWS = { lamps: 7, soft: 0.006, apart: 0.12, map: 1024 };

const SOLID = {
  organ: [0xe6e2d9, 0xdfdcd4], inside: [0x7ba6b3, 0x7fb2be], eye: [0x3a4f5b, 0x31444e], horn: [0x9fb0b8, 0x9fb0b8],
};
/** The glass: its body, its edge and what the eye sees where it looks far through it, by day (at Standard, and on the deep ground above it) and by night. */
const GLASS = { day: [0x6d93a4, 0x355c6e, 0x355c6e], deep: [0x9ccbd6, 0xffffff, 0x0a3f50], night: [0x5fa6b8, 0xdcf6fb, 0x0f5264] };

/**
 * A figure is lit by lamps of its own, whatever else the view is lit by: one key light and a weak one behind. Nothing of the cell's or the sheet's light is
 * touched, and what a level gives a figure is the same in every view.
 */
export const lampsOf = () => ({ uKey: { value: new THREE.Vector3(-0.6, 0.75, 0.2) }, uKeyColour: { value: new THREE.Color(1, 1, 1) }, uFill: { value: new THREE.Vector3(0.7, 0.2, -0.6) }, uFillColour: { value: new THREE.Color(0, 0, 0) }, uSky: { value: 1 }, uRound: { value: 1 }, uNear: { value: 0 }, uHot: { value: new THREE.Vector2() }, uOrgan: { value: new THREE.Vector4(0, 0, 0, 1) } });
const OWN_LAMPS = THREE.ShaderChunk.lights_fragment_begin.replace("getDirectionalLightInfo( directionalLight, directLight );", "getDirectionalLightInfo( directionalLight, directLight );\n#if UNROLLED_LOOP_INDEX == 0\n\t\tdirectLight.direction = uKey; directLight.color = uKeyColour * keyShade;\n#elif UNROLLED_LOOP_INDEX == 1\n\t\tdirectLight.direction = uFill; directLight.color = uFillColour;\n#else\n\t\tdirectLight.color = vec3(0.0);\n#endif") + "\nirradiance *= uSky;\n";

const VERTEX_HEAD = /* glsl */ `
attribute vec4 marks; varying vec4 vMarks;
#ifdef BODY_VEINS
attribute vec2 along; varying vec2 vAlong;
#endif
`;
const VERTEX = /* glsl */ `
vMarks = marks;
#ifdef BODY_VEINS
vAlong = along;
#endif
`;
const FRAGMENT_HEAD = /* glsl */ `
varying vec4 vMarks; // how open to the light a place is; how thin the body is there
uniform vec4 uShut; // how much being shut in darkens: the light from all round, the lamps'; how warm the dark is; how much light comes through what is thin
uniform vec3 uThrough, uKey, uKeyColour, uFill, uFillColour; uniform float uVein, uSky, uLamp, uRound, uNear; uniform vec2 uHot; // uHot: the body and the organ, chosen or under the pointer
#ifdef BODY_VEINS
varying vec2 vAlong; uniform sampler2D uVeins; uniform float uVeinHigh; // a blade's veins; how high they stand, in the view's units
#define VEIN texture2D(uVeins, vAlong).r
#else
#define VEIN 0.0
#endif
`;

/** Lit surfaces' own additions, after three.js has summed the light. */
const SHUT = /* glsl */ `
#include <aomap_fragment>
{
  vec3 shut = pow(vec3(max(vMarks.x, 0.02)), vec3(1.0, 1.0 + 0.25 * uShut.z, 1.0 + 0.4 * uShut.z) * uShut.x);
  reflectedLight.indirectDiffuse *= shut; reflectedLight.indirectSpecular *= shut.g * shut.g;
  reflectedLight.directDiffuse *= mix(vec3(1.0), shut, uShut.y); reflectedLight.directSpecular *= mix(1.0, shut.g, 0.7);
  reflectedLight.directDiffuse *= uLamp;
  #ifdef USE_CLEARCOAT
  clearcoatSpecularIndirect *= shut.g;
  #endif
}
{
  // Light that soaks past the edge of the lit side, and through what is thin.
  vec3 soak = vec3(0.0), thru = vec3(0.0);
  for (int k = 0; k < 2; k++) {
    vec3 way = k == 0 ? uKey : uFill, colour = k == 0 ? uKeyColour : uFillColour; float side = dot(normal, way), eye = pow(clamp(dot(normalize(vViewPosition), -normalize(way + 0.35 * normal)), 0.0, 1.0), 3.0);
    soak += colour * (max(0.0, (side + 0.5) / 1.5) - max(0.0, side));
    thru += colour * (max(0.0, 0.35 - 0.65 * side) + 1.6 * eye);
  }
  reflectedLight.directDiffuse += uLamp * RECIPROCAL_PI * diffuseColor.rgb * uShut.w * (0.30 * soak * uThrough + thru * uThrough * vMarks.y * vMarks.y * (1.0 - 0.7 * veinHere));
}
`;

/** A blade's veins stand out: only the way its surface faces is changed. */
const VEINS = /* glsl */ `
#include <normal_fragment_maps>
#ifdef BODY_VEINS
{
  vec2 stepX = dFdx(vAlong), stepY = dFdy(vAlong), rise = uVeinHigh * (vec2(texture2D(uVeins, vAlong + stepX).r, texture2D(uVeins, vAlong + stepY).r) - veinHere); vec3 px = dFdx(-vViewPosition), py = dFdy(-vViewPosition), r1 = cross(py, normal), r2 = cross(normal, px); float det = dot(px, r1);
  normal = normalize(abs(det) * normal - sign(det) * (rise.x * r1 + rise.y * r2) * (gl_FrontFacing ? 1.0 : -1.0));
}
#endif
`;

/** A lit surface with the body's own marks. `more`: further replacements in its fragment shader, [what, with what]. `key`: what tells its shader from the others'. */
function lit(material, { lamps, lamp = 1, shade = null, shut = [1, 0.3, 0, 0], through = 0xffffff, key, veins = null, vein = 0.3, more = [], uniforms = {}, head = "" }) {
  const own = { ...lamps, uLamp: { value: lamp }, uShut: { value: new THREE.Vector4(...shut) }, uThrough: { value: new THREE.Color(through) }, uVein: { value: vein }, ...uniforms, ...(veins ?? {}) };
  material.userData.own = own;
  material.defines = { ...material.defines, ...(veins ? { BODY_VEINS: 1 } : {}), ...(shade?.defines ?? {}) };
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, own, shade?.uniforms ?? {});
    shader.vertexShader = shader.vertexShader.replace("#include <common>", `#include <common>\n${VERTEX_HEAD}`).replace("#include <begin_vertex>", `#include <begin_vertex>\n${VERTEX}`);
    let text = shader.fragmentShader
      .replace("#include <common>", `#include <common>\n${FRAGMENT_HEAD}\n${head}\n${shade ? KEY_SHADE_HEAD : ""}`)
      .replace("#include <color_fragment>", "#include <color_fragment>\nfloat veinHere = VEIN; diffuseColor.rgb *= 1.0 - uVein * veinHere;")
      .replace("#include <normal_fragment_maps>", VEINS)
      .replace("#include <aomap_fragment>", SHUT)
      .replace("#include <lights_fragment_begin>", `float keyShade = ${shade ? "dot(normal, uKey) > 0.0 ? keyLit(-vViewPosition, nonPerturbedNormal) : 1.0" : "1.0"};\n${OWN_LAMPS}`)
      .replace("#include <lights_fragment_maps>", "#include <lights_fragment_maps>\niblIrradiance *= uRound;");
    for (const [what, into] of more) text = text.replace(what, into);
    shader.fragmentShader = text;
  };
  material.customProgramCacheKey = () => `body|${key}|${shade ? 1 : 0}|${veins ? 1 : 0}`;
  return material;
}

/**
 * A blade is a thin, folded body, open at its rim, whose two faces look outward. What is seen of a face from behind is lit as what is beside it, towards the eye. And the steep side
 * of a fold, seen edge-on, is narrower than a pixel: lit as a cliff it is a row of dark dots along the fold, so it is lit as one that leans to the eye by at least `LEAN`.
 */
const LEAN = 0.35, FOLDED = ["#include <normal_fragment_begin>", `#include <normal_fragment_begin>
vec3 toEye = normalize(vViewPosition);
if (!gl_FrontFacing && dot(normal, toEye) < 0.0) normal = -normal;
normal = normalize(normal + toEye * max(0.0, ${LEAN} - dot(normal, toEye)));
nonPerturbedNormal = normal;`];

/** Porcelain, and what else is solid. `dress(dark)`: its colour by day and by night. */
function solid(level, { lamps, shade, kind, leaf, veins }) {
  const { lamp, shut } = FINISH[level], rich = level !== "standard", film = level === "film", inside = kind === "inside";
  const material = new THREE.MeshPhysicalMaterial({ roughness: inside ? 0.6 : 0.42, clearcoat: rich && !inside ? 0.55 : 0, clearcoatRoughness: film ? 0.14 : 0.2, transparent: true, opacity: inside ? 0.62 : 1, side: leaf ? THREE.DoubleSide : THREE.FrontSide });
  material.forceSinglePass = true;
  material.userData = { base: material.opacity, solidDepth: !inside, dress: (dark) => material.color.set((SOLID[kind] ?? SOLID.organ)[dark ? 1 : 0]) };
  return { material: lit(material, { lamps, shade, veins, vein: film ? 0.5 : 0.34, key: `solid${level}${leaf ? "leaf" : ""}`, shut, through: film ? (leaf ? 0xffe2c8 : 0xffc79a) : 0xfff0e4, lamp: lamp * (leaf ? (film ? 0.9 : 1.05) : 1), more: [["#include <opaque_fragment>", "outgoingLight *= 1.0 + 0.16 * max(uHot.x, uHot.y);\n#include <opaque_fragment>"], ...(leaf ? [FOLDED] : [])] }), order: inside ? 1 : 0, casts: !inside, solid: !inside };
}

/** How far through the body the eye looks, at most to what stands in it: near and far faces summed (`Span`, body_parts.js). In the body's own size. */
const THROUGH = "texelFetch(uSpan, ivec2(gl_FragCoord.xy), 0).r";

/**
 * The clear body. Its near face: clear where the eye looks straight at it, and the more a face the more aslant it is seen, with the lamps mirrored in it. Its far
 * face shows through that, brightest away from the lamp; at Film the organ's shadow lies on it, and it mirrors the studio once more. There the eye also
 * looks through what fills it: the longer the way, the more it takes the tint. Near the organ (`uNear`) all of it steps back, so that it hides nothing.
 */
function glass(level, { lamps, shade, blade, veins }) {
  const { takes = null, mirrors, cast } = FINISH[level], rich = level !== "standard", film = level === "film";
  const uniforms = {
    uTint: { value: new THREE.Color() }, uEdge: { value: new THREE.Color() }, uDeep: { value: new THREE.Color() }, uSpan: { value: null },
    uClear: { value: new THREE.Vector4(blade ? 0.24 : 0.13, blade ? 0.24 : 0.08, blade ? 0.62 : 0.96, 1.7) }, // how much of it is seen straight on, at the body's stop and at the organ's; at its edge; how fast between
    uTakes: { value: new THREE.Vector3(takes?.[1] ?? 0, takes?.[0] ?? 0, cast) }, uGleam: { value: new THREE.Vector2(blade ? 0.4 : 1, blade ? 0.4 : rich ? 0.28 : 0.15) },
  };
  const head = "uniform vec3 uTint, uEdge, uDeep, uTakes; uniform vec4 uClear, uOrgan; uniform vec2 uGleam; uniform highp sampler2D uSpan;";
  const face = (back) => /* glsl */ `
  {
    float nv = clamp(abs(dot(normalize(vViewPosition), normal)), 0.0, 1.0), rim = pow(1.0 - nv, uClear.w);
    // The lamps themselves, mirrored beside the organ, would outshine it.
    vec3 lamps = reflectedLight.directSpecular, gleam = reflectedLight.indirectSpecular;
    #ifdef USE_CLEARCOAT
    lamps += clearcoatSpecularDirect * material.clearcoat; gleam += clearcoatSpecularIndirect * material.clearcoat;
    #endif
    gleam += lamps * (1.0 - 0.75 * uNear);
    gleam *= mix(uGleam.x, uGleam.y, uNear);
    float fold = 1.0 - vMarks.x, lamp = max(0.0, dot(normal, uKey)), veil = mix(uClear.x, uClear.y, uNear);
    float cover = clamp(veil + (uClear.z - veil) * rim + 0.35 * fold * fold + 0.18 * vMarks.y + 0.4 * veinHere + 0.08 * uHot.x, 0.0, 0.97);
    vec3 body = mix(uTint, uEdge, clamp(rim * 1.2 + 0.7 * veinHere, 0.0, 1.0)) * (0.55 + 0.45 * vMarks.x);
    ${back ? /* glsl */ `
    float far = pow(max(0.0, dot(-normal, uKey)), 1.4);
    #ifdef BODY_CAST
    float there = keyLit(-vViewPosition, vec3(0.0)); far *= there; body *= mix(1.0, there, uTakes.z);
    float dim = uTakes.z * (1.0 - there); 
    #else
    float dim = 0.0;
    #endif
    cover *= 0.45; cover = clamp(cover + 0.22 * far + 0.4 * dim, 0.0, 1.0); body = mix(body, uEdge * 1.15, far) * (1.0 - 0.6 * dim); gleam *= ${mirrors.toFixed(2)};` : /* glsl */ `
    body *= 0.78 + 0.34 * lamp;
    #ifdef BODY_CAST
    float side = dot(nonPerturbedNormal, uKey), there = keyLit(-vViewPosition, 3.0 * (side > 0.0 ? nonPerturbedNormal : -nonPerturbedNormal)), thru = max(0.0, -side); // a leaf in another's shadow; and light through one that stands before the lamp
    body = mix(uDeep, body, 0.25 + 0.75 * there) * (1.0 + 0.5 * thru * there); cover = clamp(cover + 0.3 * (1.0 - there), 0.0, 0.97); gleam *= 0.2 + 0.8 * there;
    #endif`}
    #ifdef BODY_SPAN
    float way = ${THROUGH}, hid = 1.0 - exp(-mix(uTakes.x, uTakes.y, uNear) * way); vec3 deep = mix(uDeep, uTint, 0.75 * exp(-14.0 * way)) * (0.75 + 0.7 * lamp); float both = 1.0 - (1.0 - cover) * (1.0 - hid); body = (body * cover + deep * hid * (1.0 - cover)) / max(both, 1e-4); cover = both;
    #endif
    float shine = clamp(max(gleam.r, max(gleam.g, gleam.b)), 0.0, 1.0), all = 1.0 - (1.0 - cover) * (1.0 - shine * 0.9);
    outgoingLight = (body * cover + gleam) / max(all, 1e-4);
    // At the organ's stop the body is what lies round it: the farther from the organ, the less of its edges, which would else cross the picture's own.
    float beside = 1.0 - 0.85 * uNear * smoothstep(1.0, 2.0, distance(-vViewPosition, uOrgan.xyz) / uOrgan.w);
    diffuseColor.a = all * beside * opacity;
  }
  #include <opaque_fragment>`;
  const make = (back) => {
    const spans = film && !blade && !back, throws = film && (back || blade);
    const material = new THREE.MeshPhysicalMaterial({ color: 0xffffff, roughness: blade ? 0.35 : 0.22, clearcoat: rich ? 1 : 0, clearcoatRoughness: film ? (blade ? 0.16 : 0.04) : 0.22, transparent: true, depthWrite: false, side: back ? THREE.BackSide : blade ? THREE.DoubleSide : THREE.FrontSide });
    material.forceSinglePass = true;
    material.defines = { ...material.defines, ...(spans ? { BODY_SPAN: 1 } : {}), ...(throws ? { BODY_CAST: 1 } : {}) };
    material.userData = { base: 1, dress: (dark) => { const [tint, edge, deep] = GLASS[dark ? "night" : rich ? "deep" : "day"]; uniforms.uTint.value.set(tint); uniforms.uEdge.value.set(edge); uniforms.uDeep.value.set(deep); } };
    const made = lit(material, { lamps, veins, uniforms, head: `${head}${throws ? KEY_SHADE_HEAD : ""}`, key: `glass${level}${back ? "b" : "f"}${blade ? "s" : ""}`, more: [["#include <opaque_fragment>", face(back)]] });
    if (throws) {
      const before = made.onBeforeCompile;
      Object.assign(made.defines, shade.defines);
      made.onBeforeCompile = (shader) => (before(shader), Object.assign(shader.uniforms, shade.uniforms));
    }
    return { material: made, spans };
  };
  if (blade) return [{ ...make(false), order: 5 }];
  // Of the near faces only the nearest is drawn: what lies behind it in a fold would else show through as a second skin.
  const first = new THREE.MeshBasicMaterial({ colorWrite: false, transparent: true, polygonOffset: true, polygonOffsetFactor: 0.5, polygonOffsetUnits: 4 }); // a hair farther than it is: another shader's rounding would else hide specks of the face itself
  first.userData = { base: 1 };
  return [{ ...make(true), order: 2 }, { material: first, order: 3 }, { ...make(false), order: 4 }];
}

/** The surfaces a piece of a figure is drawn with, one after another: { material, order, casts, solid, spans }. */
export function surfacesOf(level, { kind, of, lamps, shade = null, veins = null }) {
  const blade = kind === "blade", clear = of === "body" && (kind === "skin" || blade);
  return clear ? glass(level, { lamps, shade, blade, veins }) : [solid(level, { lamps, shade, kind: kind === "skin" || blade ? "organ" : kind, leaf: blade, veins })];
}
