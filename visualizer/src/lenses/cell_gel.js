// The cell's inside as a clear gel, at Film (src/lenses/cell_levels.js; docs/FLUX_AND_LOOK.md, "Quality levels"): what
// lies deeper is seen through more of it, and less light reaches down to it. It is a look and stands for nothing: no
// crowd, no fluid and no concentration is modelled, and nothing moves in it.
//
// The gel fills the cell's membrane up to the cut. Before each picture its near and far side are drawn, as seen by the
// camera, into one small-numbered picture (`Gel.follow`); each surface of the cell then reads from it how much gel lies
// between itself and the eye. What takes the gel is what the cell wears (cell_levels.js): solid and glassy parts, dots
// and thin lines.

import * as THREE from "../three.js";
import { shadersOf, together } from "../core/making.js";
import { EVEN_HASH } from "../core/materials.js";
import { fan } from "./parts/geometry.js";
import { CUT } from "./cell_layout.js";

/** The GLSL every surface seen in the gel needs before its own. Lengths are in the units of the cell's frame, whatever the cell's size. */
const HEAD = /* glsl */ `
uniform sampler2D uGelSpan; uniform vec2 uGelSize; uniform mat4 uGelEye; uniform vec4 uGel, uGelUp; uniform vec3 uGelTint, uGelTake;
// uGel: how much a unit of it hides, how fast light dies with depth, how much of its own hue a part keeps, one over the frame's unit.
// uGelUp: how high above the cut a place seen by the camera lies.
#define GEL_LIGHT vec3(0.2126, 0.7152, 0.0722)
vec3 gelEye() {
  vec4 at = uGelEye * vec4(vec3(gl_FragCoord.xy / uGelSize, gl_FragCoord.z) * 2.0 - 1.0, 1.0);
  return at.xyz / at.w;
}
float gelUnder(vec3 at) { return max(0.0, -(dot(uGelUp.xyz, at) + uGelUp.w)); }
// How much of each colour comes through the gel before a place, and how bright that gel is; and how much of the light reaches the place itself.
// wall: 0 for a part, which may stand inside, outside or in the wall; 1 the outer face of the cell's own wall, 2 its inner face.
vec4 gelAt(vec3 here, int wall, out float reaches) {
  vec2 span = texelFetch(uGelSpan, ivec2(gl_FragCoord.xy), 0).rg;
  reaches = 1.0;
  if (span.g <= 0.0) return vec4(1.0, 1.0, 1.0, 0.0);
  float z = -here.z * uGel.w, from = 1.0 / span.r, to = wall == 1 ? from : wall == 2 ? span.g : min(z, span.g);
  float low = gelUnder(here * (to / z)), high = gelUnder(here * (from / z));
  // A part that stands through the wall is in the gel by degrees, not from one pixel to the next.
  float within = wall > 0 ? 1.0 : smoothstep(0.0, 0.5, z - from) * (1.0 - smoothstep(0.0, 0.5, z - span.g));
  reaches = mix(1.0, exp(-uGel.y * low), within);
  float through = max(0.0, to - from) * length(here) / -here.z;
  return vec4(exp(-uGel.x * uGelTake * through), exp(-uGel.y * 0.5 * (low + high)));
}
`;

/** A colour seen through the gel. A part's hue is what its name in the legend is known by, so of that it keeps a share: it grows as dark or as pale as the gel makes it, and less grey. */
const seen = (here, wall, holds) => /* glsl */ `
{
  float gelReaches; vec4 gel = gelAt(${here}, ${wall}, gelReaches);
  vec3 gelOwn = outgoingLight * mix(1.0, gelReaches, 0.75), gelSeen = gelOwn * gel.rgb + (vec3(1.0) - gel.rgb) * uGelTint * gel.a;
  outgoingLight = ${holds ? "mix(gelSeen, gelOwn * min(2.0, dot(gelSeen, GEL_LIGHT) / max(1e-4, dot(gelOwn, GEL_LIGHT))), uGel.z)" : "gelSeen"};
}
`;

/** Light through what is thin, and light that soaks a little way past the edge of the lit side, in the part's own colour. */
const THROUGH = /* glsl */ `
#if NUM_DIR_LIGHTS > 0
{
  vec3 thruSum = vec3(0.0), soakSum = vec3(0.0);
  for (int k = 0; k < NUM_DIR_LIGHTS; k++) {
    float side = dot(normal, directionalLights[k].direction);
    thruSum += directionalLights[k].color * pow2(0.5 - 0.5 * side);
    soakSum += directionalLights[k].color * (max(0.0, (side + 0.45) / 1.45) - max(0.0, side));
  }
  outgoingLight += diffuseColor.rgb * RECIPROCAL_PI * (uThrough.x * thruSum + uThrough.y * soakSum * diffuseColor.rgb);
}
#endif
`;

/** The heads of a membrane's lipids as low bumps, as large as those drawn along its cut edge: gone before a pixel is as large as one, and in the close-up, where they would show for the few flat bumps they are. */
const HEADS = /* glsl */ `
uniform float uHeads, uWall;
${EVEN_HASH.replace("lookHash", "headOne")}
vec3 headHash(vec3 p) { return vec3(headOne(p), headOne(p + 13.1), headOne(p + 31.7)); }
// Which way the surface falls off from the nearest head, and how high it stands there.
vec4 headsAt(vec3 p) {
  vec3 q = p / 0.43, i = floor(q - 0.5), nearest = vec3(1.0); float near = 1.0;
  for (int k = 0; k < 8; k++) {
    vec3 c = i + vec3(float(k & 1), float((k >> 1) & 1), float(k >> 2)), way = q - c - 0.5 - 0.4 * (headHash(c) - 0.5); float far = dot(way, way);
    if (far < near) near = far, nearest = way;
  }
  float high = sqrt(max(0.0, 1.0 - near * 1.55));
  return vec4(-1.55 * nearest / max(high, 0.35), high);
}
`;
const HEADS_BUMP = /* glsl */ `
float headsPixel = length(fwidth(vLookPos)), headsFade = uHeads * (1.0 - smoothstep(0.1, 0.24, headsPixel)) * smoothstep(0.004, 0.014, headsPixel);
if (headsFade > 0.0) {
  vec4 heads = headsAt(vLookPos);
  vec3 slope = (viewMatrix * vec4(heads.xyz, 0.0)).xyz * (0.3 / 0.43) * headsFade;
  normal = normalize(normal - faceDirection * (slope - dot(slope, normal) * normal));
  diffuseColor.rgb *= mix(1.0, 0.62 + 0.5 * heads.w, headsFade);
}
`;

/**
 * The inner face of the cell's wall lies against the cell's inside and is wet on both sides, so it has no shine of its own: the
 * wall's far side showed as white glints and streaks, the lamps mirrored in it through the cell. At every level above Standard.
 */
const WALL = /* glsl */ `
#ifdef FLIP_SIDED
  bool inner = gl_FrontFacing;
#else
  bool inner = !gl_FrontFacing;
#endif
`;
/** Where the two faces are drawn in turn, the inner one's shader is made without the wet coat it would only throw away. */
const NO_COAT = "#ifdef FLIP_SIDED\n#undef USE_CLEARCOAT\n#endif\n";
const NO_SHINE = /* glsl */ `
if (inner) {
  reflectedLight.directSpecular = reflectedLight.indirectSpecular = vec3(0.0);
  #ifdef USE_CLEARCOAT
  clearcoatSpecularDirect = clearcoatSpecularIndirect = vec3(0.0);
  #endif
}
`;
/** The cell's wall is one sheet: seen aslant it is seen through more of itself, and where it shines it is not clear. */
const SHEET = /* glsl */ `
{
  float facing = clamp(abs(dot(normalize(vViewPosition), normal)), 0.16, 1.0);
  diffuseColor.a = 1.0 - pow(1.0 - clamp(diffuseColor.a * (inner ? 1.0 : uWall), 0.0, 0.995), mix(1.0, 1.0 / facing, 0.6));
  vec3 shine = totalSpecular;
  #ifdef USE_CLEARCOAT
  shine += clearcoatSpecularDirect + clearcoatSpecularIndirect;
  #endif
  diffuseColor.a = clamp(diffuseColor.a + opacity * 1.2 * dot(shine, vec3(0.3333)), 0.0, 1.0);
}
`;

/** Puts `lines` in a fragment shader before, or instead of, one of three.js's own pieces. */
const insert = (shader, piece, lines, { instead = false } = {}) => (shader.fragmentShader = shader.fragmentShader.replace(`#include <${piece}>`, `${lines}\n${instead ? "" : `#include <${piece}>`}`));

/** The wall's shader told its inner face from its outer one (`inner`), and that face its shine taken. The gel's own lines read `inner` after it. */
export function mattInside(shader) {
  shader.fragmentShader = NO_COAT + shader.fragmentShader;
  insert(shader, "lights_physical_fragment", WALL);
  insert(shader, "lights_fragment_end", `#include <lights_fragment_end>\n${NO_SHINE}`, { instead: true });
}

export class Gel {
  constructor(stage) {
    this.stage = stage;
    this.uniforms = {
      uGelSpan: { value: null }, uGelSize: { value: new THREE.Vector2(1, 1) }, uGelEye: { value: new THREE.Matrix4() }, uGelUp: { value: new THREE.Vector4() },
      uGel: { value: new THREE.Vector4() }, uGelTint: { value: new THREE.Color() }, uGelTake: { value: new THREE.Color(1, 1, 1) }, uThrough: { value: new THREE.Vector2() }, uHeads: { value: 0 }, uWall: { value: 1 },
    };
    this.body = this.inside = null; // the gel's own body in the cell and its surface, and the two sides of it the camera sees
    this.sides = null;
  }

  /** Whether this browser can hold the gel's near and far side: numbers past one, mixed as they are drawn. Without it the cell is drawn as at High, whole. */
  static possible(renderer) {
    const gl = renderer.getContext();
    return Boolean(gl.getExtension("EXT_color_buffer_float") || gl.getExtension("EXT_color_buffer_half_float"));
  }

  /** Dots, lines and plain surfaces, seen through the gel. */
  through(shader) {
    Object.assign(shader.uniforms, this.uniforms);
    insert(shader, "common", "#include <common>\n" + HEAD, { instead: true });
    insert(shader, "opaque_fragment", seen("gelEye()", 0, true));
  }

  /** A lit part's shader, seen through the gel, with light through what is thin; `wall`: the cell's own wall (after `mattInside`). */
  part(shader, wall) {
    Object.assign(shader.uniforms, this.uniforms);
    insert(shader, "common", `#include <common>\nuniform vec2 uThrough;\n${HEAD}${wall ? HEADS : ""}`, { instead: true });
    if (wall) insert(shader, "lights_physical_fragment", HEADS_BUMP);
    insert(shader, "opaque_fragment", `${THROUGH}${wall ? SHEET : ""}${seen("-vViewPosition", wall ? "(inner ? 2 : 1)" : 0, !wall)}`);
  }

  /** The gel for the cell whose wall is `shell`, in a zone of the scene that holds the cell's frame; `row` is what the level says of it. It is not in the scene yet (`show`). */
  fill(shell, { zone, frame, unit, row }) {
    this.empty();
    this.unit = unit;
    this.zone = zone;
    this.row = row;
    const { clippingPlanes } = shell.material;
    // The near and the far side: the wall and the cut, each pixel keeping the largest of one over its depth, and of its depth.
    const side = new THREE.ShaderMaterial({
      clipping: true, clippingPlanes, side: THREE.DoubleSide, depthTest: false, depthWrite: false, transparent: true, uniforms: { uUnit: { value: 1 / unit } },
      blending: THREE.CustomBlending, blendEquation: THREE.MaxEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor,
      vertexShader: "#include <clipping_planes_pars_vertex>\nvarying float vDepth;\nvoid main() {\n  vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);\n  vDepth = -mvPosition.z;\n  gl_Position = projectionMatrix * mvPosition;\n  #include <clipping_planes_vertex>\n}",
      fragmentShader: "#include <clipping_planes_pars_fragment>\nuniform float uUnit;\nvarying float vDepth;\nvoid main() {\n  #include <clipping_planes_fragment>\n  float depth = max(1e-3, vDepth * uUnit);\n  gl_FragColor = vec4(1.0 / depth, depth, 0.0, 1.0);\n}",
    });
    const lid = fan(frame.outline.ring(0, CUT - 0.002, 16)), whole = new THREE.Group();
    whole.scale.setScalar(unit);
    whole.add(new THREE.Mesh(shell.geometry, side), new THREE.Mesh(lid, side));
    this.sides = { scene: new THREE.Scene().add(whole), material: side, lid };
    this.target = new THREE.WebGLRenderTarget(2, 2, { type: THREE.HalfFloatType, format: THREE.RGFormat, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, generateMipmaps: false, depthBuffer: false });
    this.uniforms.uGelSpan.value = this.target.texture;
    // The gel itself, seen where nothing solid stands before the cell's far side.
    const body = new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide, clippingPlanes });
    body.forceSinglePass = true;
    body.onBeforeCompile = (shader) => {
      Object.assign(shader.uniforms, this.uniforms);
      insert(shader, "common", "#include <common>\n" + HEAD, { instead: true });
      insert(shader, "opaque_fragment", /* glsl */ `
        vec3 here = gelEye();
        if (-here.z * uGel.w < texelFetch(uGelSpan, ivec2(gl_FragCoord.xy), 0).g * 0.995) discard;
        float gelReaches; vec4 gel = gelAt(here, 2, gelReaches);
        float cover = 1.0 - dot(gel.rgb, vec3(0.3333));
        outgoingLight = (vec3(1.0) - gel.rgb) * uGelTint * gel.a / max(cover, 1e-4);
        diffuseColor.a = cover * opacity;`);
    };
    body.customProgramCacheKey = () => "cell-gel";
    this.body = new THREE.Group();
    for (const geometry of [shell.geometry, lid]) this.body.add(Object.assign(new THREE.Mesh(geometry, body), { renderOrder: -1 }));
    this.body.userData.unpickable = true;
    this.inside = body;
  }

  /** In the cell, or out of it: what was made is kept, so that it is there at once when it is wanted again. */
  show(on = true) {
    if (!this.sides) return;
    if (on) this.zone.root.add(this.body);
    else this.body.removeFromParent();
  }

  /** The gel's own shaders, as pieces (core/making.js): its two sides, drawn into their picture, and its body in the scene. */
  *making() {
    if (!this.sides) return;
    const { renderer, scene, camera } = this.stage, { scene: apart } = this.sides;
    yield* together(shadersOf(renderer, apart.children[0].children, { scene: apart, camera, target: this.target }), shadersOf(renderer, this.body.children, { scene, camera }));
  }

  /** The gel's colours, by the theme: the membrane's own, with a little of the cytoplasm's; it takes most of what that has least of. */
  tint(palette, row) {
    const { uGelTint, uGelTake, uGel, uThrough, uHeads, uWall } = this.uniforms, { gel } = row, tint = new THREE.Color(palette.bioMembrane).lerp(new THREE.Color(palette.bioCyto), 0.3);
    uGelTint.value.copy(tint).multiplyScalar(palette.dark ? 0.62 : 1.05);
    uGelTake.value.setRGB(2.1 - 1.9 * tint.r, 2.1 - 1.9 * tint.g, 2.1 - 1.9 * tint.b).multiplyScalar(0.75);
    uGel.value.set(gel.thick, gel.fall, gel.hold, 1 / this.unit);
    uThrough.value.set(row.through, row.soak);
    uHeads.value = row.heads;
    uWall.value = row.wall;
  }

  /** Before each picture: where the gel begins and ends for the camera as it stands. */
  follow() {
    if (!this.sides) return;
    const { renderer, camera } = this.stage, { uGelSize, uGelEye, uGelUp } = this.uniforms, size = renderer.getDrawingBufferSize(uGelSize.value);
    if (this.target.width !== size.x || this.target.height !== size.y) this.target.setSize(size.x, size.y);
    camera.updateMatrixWorld();
    const kept = { target: renderer.getRenderTarget(), colour: renderer.getClearColor(new THREE.Color()), alpha: renderer.getClearAlpha() };
    renderer.setRenderTarget(this.target);
    renderer.setClearColor(0x000000, 0);
    renderer.render(this.sides.scene, camera);
    renderer.setRenderTarget(kept.target);
    renderer.setClearColor(kept.colour, kept.alpha);
    uGelEye.value.copy(camera.projectionMatrixInverse);
    const { elements: e } = camera.matrixWorld, unit = this.unit;
    uGelUp.value.set(e[1] / unit, e[5] / unit, e[9] / unit, e[13] / unit - CUT);
    this.inside.opacity = Math.max(0, this.zone.fade);
    this.body.visible = this.zone.fade > 0.01;
  }

  /** The picture of its two sides let go, as large as the canvas: `follow` makes it that again. */
  drop() {
    if (this.sides) this.target.setSize(2, 2);
  }

  empty() {
    if (!this.sides) return;
    this.body.removeFromParent();
    this.inside.dispose();
    this.sides.material.dispose();
    this.sides.lid.dispose();
    this.target.dispose();
    this.body = this.inside = this.sides = this.target = this.uniforms.uGelSpan.value = null;
  }
}
