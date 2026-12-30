// Contact shade on the benches and shelves above Standard: the same shade as core/settled/contact.js works out (ground-truth ambient
// occlusion: the same formula, reach and strength), for well under half of what it asked of the graphics card (30 December 2026).
//
// There solid things fill the picture. Each of its pixels looked at 48 places round it and was then smoothed over 24 more; and where the shade
// reaches far on the screen, those places lie so far apart that the card finds few of them in its texture memory (measured: 4.5 ms with a
// reach of 92 pixels, 1.9 with the same reads of a small picture). So here
//
//   sizes    the solid parts' depth is put once more into one picture, at a quarter, an eighth and a sixteenth of its size side by side, and
//            a place far off is read from a small one, a near one from the whole. Each of its texels is the depth of one true
//            point, never a mean, which would be a surface that is not there (M. McGuire, M. Mara and D. Luebke, "Scalable Ambient
//            Obscurance", High Performance Graphics 2012);
//   shade    every pixel looks along two lines, and sixteen neighbours, four by four, look in ways of their own: 32 lines between them, where
//            each looked along three of its own. It takes as many steps on a line as before: fewer made a whole tray lighter;
//   lay      gives each pixel the mean of those round it on its own surface, by depth and by facing, while it is laid over the picture. The mean
//            is over five by five, the outermost by half: each of the sixteen ways then counts the same, and what differs by the way each
//            looked is gone, not only less. Where the solid parts' picture is coarser than the page's own canvas (High on a screen
//            of two pixels for one, a very large window) this is done in a picture of its own, and that is stretched over the canvas,
//            softly, as Standard's is.
//
// Every pixel is a point of the shade. With one for four pixels it cost a third less again, and still pictures looked right; but a fold one
// pixel wide was then seen by a whole row of points or by none, and came and went while the camera moved.
//
// Standard keeps core/settled/contact.js, to the pixel, and so do the views where little of the picture is solid, which gain little or nothing
// here (core/stage.js, `asked`). Where the browser cannot draw into a picture of whole numbers' precision (`FineShade.can`), so does every view.

import * as THREE from "../three.js";
import { FullScreenQuad } from "three/addons/postprocessing/Pass.js";
import { shadersOf } from "./making.js";

/** How many lines a pixel looks along; how many steps it takes on each, both ways, at a level of so many samples (settled/contact.js, whose lines are three); and how far the mean of its neighbours goes. The pattern of ways comes again after four pixels: ROUND 2 evens out just that. */
const LINES = 2, ROUND = 2, stepsFor = (samples) => Math.floor((samples + 2) / 3);
/** How many smaller sizes of the depth there are, the first being 1 / 2 ** FIRST; and how many of a size's own texels off a place is at least that is read from it (the paper's q': 8 to 32 are alike). */
const SIZES = 3, FIRST = 2, NEAR = 8;

const QUAD = /* glsl */ `void main() { gl_Position = vec4(position.xy, 1.0, 1.0); }`; // as far away as can be

/** Shared: where a pixel of the solids' picture lies in the scene, as the camera sees it, and how a facing is written into two numbers and read again. */
const HEAD = /* glsl */ `
precision highp int;
uniform highp sampler2D tDepth;
uniform vec2 uRoom;   // the camera's near and far
uniform vec4 uSlope;  // from a place in the solids' picture, in its pixels, to the way across and up for each unit of depth: times xy, plus zw
uniform ivec2 uWhole; // the solids' picture's size
uniform float uReach;
/** How far from the camera's plane a depth lies: 0 to 1 as the card keeps it, to the scene's units. */
float awayOf(float depth) { return uRoom.x * uRoom.y / (uRoom.y - (uRoom.y - uRoom.x) * depth); }
vec3 placeOf(vec2 at, float away) { return vec3((at * uSlope.xy + uSlope.zw) * away, -away); }
vec2 folded(vec3 n) {
  vec2 p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
  return n.z >= 0.0 ? p : (1.0 - abs(p.yx)) * vec2(p.x >= 0.0 ? 1.0 : -1.0, p.y >= 0.0 ? 1.0 : -1.0);
}
vec3 unfolded(vec2 p) {
  vec3 n = vec3(p, 1.0 - abs(p.x) - abs(p.y));
  float under = max(-n.z, 0.0);
  n.xy -= vec2(n.x >= 0.0 ? under : -under, n.y >= 0.0 ? under : -under);
  return normalize(n);
}
`;

const sizes = {
  fragmentShader: /* glsl */ `${HEAD}
uniform ivec4 uSizes[SIZES]; // where each smaller size stands in the picture, and how large it is
void main() {
  ivec2 here = ivec2(gl_FragCoord.xy);
  gl_FragColor = vec4(0.0);
  for (int k = 0; k < SIZES; k++) {
    ivec2 at = here - uSizes[k].xy;
    if (at.x < 0 || at.y < 0 || at.x >= uSizes[k].z || at.y >= uSizes[k].w) continue;
    gl_FragColor.r = awayOf(texelFetch(tDepth, min((at << (k + FIRST)) + (1 << (k + FIRST - 1)), uWhole - 1), 0).x);
    return;
  }
}`,
};

/** A pixel's shade as it is kept: how open, how far off in units of the reach (its numbers are of half precision), and its facing in two. Where nothing stands the distance is below nought. */
const shade = {
  fragmentShader: /* glsl */ `${HEAD}
#include <common>
#include <packing>
uniform highp sampler2D tNormal;
uniform highp sampler2D tSizes;
uniform ivec4 uSizes[SIZES]; // where each smaller size stands in their picture, and how large it is
uniform vec2 uPixels; // how many pixels of the solids' picture one of the scene's units is across, one unit from the camera
uniform float uPower;
/** What stands at a place of the solids' picture (at, in its pixels), read from the size that suits how far off it is: 0 is the whole, and else its texels are 2 ** size pixels wide. */
vec3 standsAt(vec2 at, int size) {
  vec2 held = clamp(at, vec2(0.0), vec2(uWhole) - 0.5);
  if (size == 0) return placeOf(at, awayOf(texelFetch(tDepth, ivec2(held), 0).x));
  ivec4 box = uSizes[size - FIRST];
  ivec2 texel = min(ivec2(held) >> size, box.zw - 1);
  return placeOf(vec2((texel << size) + (1 << (size - 1))) + 0.5 + at - held, texelFetch(tSizes, box.xy + texel, 0).x);
}
/** How open the scene is round a place, 0 to 1: settled/contact.js's own formula, along LINES lines, "turn" (0 to 1) of the way from each to the next. */
float openAt(vec2 at, vec3 place, vec3 facing, float turn) {
  vec3 viewDir = normalize(-place);
  float open = 0.0;
  for (int i = 0; i < LINES; i++) {
    float angle = (float(i) + turn) * PI / float(LINES);
    vec3 along = vec3(cos(angle), sin(angle), 0.0);
    vec3 sliceBitangent = normalize(cross(along, viewDir)), sliceTangent = cross(sliceBitangent, viewDir);
    vec3 facingInSlice = normalize(facing - sliceBitangent * dot(facing, sliceBitangent)), rim = cross(facingInSlice, sliceBitangent);
    vec2 horizons = vec2(dot(viewDir, rim), dot(viewDir, -rim));
    vec2 whole = along.xy * uPixels * uReach / -place.z;
    float pixels = length(whole);
    for (int j = 0; j < STEPS; j++) {
      float part = pow(float(j + 1) / float(STEPS), 1.4), far = pixels * part, less = 2.0 / float(j + 2);
      int size = far < NEAR_TEXELS * float(1 << FIRST) ? 0 : min(int(log2(far / NEAR_TEXELS)), FIRST + SIZES - 1);
      vec3 other = standsAt(at + whole * part, size) - place;
      if (abs(other.z) < uReach) horizons.x += max(0.0, (dot(viewDir, normalize(other)) - horizons.x) * less);
      other = standsAt(at - whole * part, size) - place;
      if (abs(other.z) < uReach) horizons.y += max(0.0, (dot(viewDir, normalize(other)) - horizons.y) * less);
    }
    vec2 sines = sqrt(max(1.0 - horizons * horizons, 0.0));
    float across = 0.5 * (acos(horizons.y) - acos(horizons.x) + sines.x * horizons.x - sines.y * horizons.y);
    float toEye = 0.5 * (2.0 - horizons.x * horizons.x - horizons.y * horizons.y);
    open += dot(facingInSlice, sliceTangent) * across + dot(facingInSlice, viewDir) * toEye;
  }
  return pow(clamp(open / float(LINES), 0.0, 1.0), uPower);
}
/** Sixteen neighbours, four by four, look in ways of their own, evenly spread from one line to the next; any two by two of them are spread as evenly as four can be. */
int among(ivec2 p) { return ((p.x ^ p.y) & 1) * 2 + (p.y & 1); }
float turnOf(ivec2 pixel) { return (float(among(pixel) * 4 + among(pixel >> 1)) + 0.5) / 16.0; }
void main() {
  ivec2 pixel = ivec2(gl_FragCoord.xy);
  float depth = texelFetch(tDepth, pixel, 0).x;
  if (depth >= 1.0) { gl_FragColor = vec4(1.0, -1.0, 0.0, 0.0); return; }
  float away = awayOf(depth);
  vec2 at = vec2(pixel) + 0.5;
  vec3 facing = unpackRGBToNormal(texelFetch(tNormal, pixel, 0).rgb);
  gl_FragColor = vec4(openAt(at, placeOf(at, away), facing, turnOf(pixel)), away / uReach, folded(facing));
}`,
};

const lay = {
  fragmentShader: /* glsl */ `${HEAD}
uniform highp sampler2D tShade;
uniform vec2 uPicture; // the size of the picture it is laid over
uniform float uStrength;
/** Which pixels are taken for one surface: how like the facing, and how near the one lies to the other's plane (settled/contact.js, denoiseSample). */
float likeness(vec3 place, vec3 facing, vec3 other, vec3 otherFacing) {
  float alike = max(dot(facing, otherFacing), 0.0);
  return alike * alike * alike * max(1.0 - abs(dot(place - other, facing)) / (2.0 * uReach), 0.0);
}
void main() {
  ivec2 pixel = min(ivec2(gl_FragCoord.xy / uPicture * vec2(uWhole)), uWhole - 1);
  vec4 own = texelFetch(tShade, pixel, 0);
  gl_FragColor = vec4(1.0);
  if (own.y < 0.0) return;
  vec3 facing = unfolded(own.zw), place = placeOf(vec2(pixel) + 0.5, own.y * uReach);
  float sum = own.x, weight = 1.0; // its own counts always: a pixel with none of its surface beside it keeps what it saw itself
  for (int y = -ROUND; y <= ROUND; y++) for (int x = -ROUND; x <= ROUND; x++) {
    if (x == 0 && y == 0) continue;
    ivec2 there = clamp(pixel + ivec2(x, y), ivec2(0), uWhole - 1);
    vec4 other = texelFetch(tShade, there, 0);
    if (other.y < 0.0) continue;
    float w = (abs(x) < ROUND ? 1.0 : 0.5) * (abs(y) < ROUND ? 1.0 : 0.5) * likeness(place, facing, placeOf(vec2(there) + 0.5, other.y * uReach), unfolded(other.zw));
    sum += w * other.x;
    weight += w;
  }
  gl_FragColor.rgb = vec3(mix(1.0, sum / weight, uStrength));
}`,
};

/** What `lay` made in a picture of its own, stretched over the canvas. */
const stretch = {
  fragmentShader: /* glsl */ `
uniform sampler2D tLaid; uniform vec2 uPicture;
void main() { gl_FragColor = vec4(texture2D(tLaid, gl_FragCoord.xy / uPicture).rrr, 1.0); }`,
};

export class FineShade {
  /** Whether this browser can draw into what it needs. */
  static can(renderer) {
    return Boolean(renderer.extensions?.has("EXT_color_buffer_float"));
  }

  /** `solids`: the picture of the solid parts, their facing with their depth, drawn by the caller (core/passes.js). */
  constructor(solids) {
    const own = (type, format) => new THREE.WebGLRenderTarget(1, 1, { type, format, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, depthBuffer: false });
    this.solids = solids;
    this.sizes = own(THREE.FloatType, THREE.RedFormat);
    this.shade = own(THREE.HalfFloatType, THREE.RGBAFormat);
    this.laid = own(THREE.HalfFloatType, THREE.RedFormat); // of the solids' picture's size, once it is needed
    this.laid.texture.minFilter = this.laid.texture.magFilter = THREE.LinearFilter;
    const value = (given) => ({ value: given });
    this.uniforms = {
      tDepth: value(solids.depthTexture), tNormal: value(solids.texture), tSizes: value(this.sizes.texture), tShade: value(this.shade.texture), tLaid: value(this.laid.texture),
      uRoom: value(new THREE.Vector2()), uSlope: value(new THREE.Vector4()), uWhole: value(new THREE.Vector2()), uPicture: value(new THREE.Vector2()),
      uPixels: value(new THREE.Vector2()), uSizes: value(new Int32Array(4 * SIZES)), uReach: value(1), uPower: value(1), uStrength: value(1),
    };
    const surface = ({ fragmentShader, defines }, more = {}) => {
      const made = new THREE.ShaderMaterial({ defines: { SIZES, FIRST, ROUND, LINES, NEAR_TEXELS: NEAR.toFixed(1), ...defines }, vertexShader: QUAD, fragmentShader, blending: THREE.NoBlending, depthTest: false, depthWrite: false, toneMapped: false, ...more });
      made.uniforms = this.uniforms; // one set for all of them
      return made;
    };
    this.sizing = surface(sizes);
    this.shadings = new Map(); // by the steps they take: a level's own, and another's made ahead
    this.shadingFor = (samples) => {
      const { shadings } = this, STEPS = stepsFor(samples);
      if (!shadings.has(STEPS)) shadings.set(STEPS, surface({ ...shade, defines: { STEPS } }));
      return shadings.get(STEPS);
    };
    this.apart = false; // whether the shade was laid on in a picture of its own
    // Laid on, it is the picture times the shade, its cover kept.
    const { DstColorFactor, ZeroFactor, DstAlphaFactor, AddEquation, CustomBlending } = THREE;
    const over = { transparent: true, blending: CustomBlending, blendSrc: DstColorFactor, blendDst: ZeroFactor, blendEquation: AddEquation, blendSrcAlpha: DstAlphaFactor, blendDstAlpha: ZeroFactor, blendEquationAlpha: AddEquation };
    this.laying = surface(lay, { depthFunc: THREE.GreaterDepth, ...over });
    this.layingApart = surface(lay);
    this.stretching = surface(stretch, over);
    this.quad = new FullScreenQuad(null);
  }

  /** `width`, `height`: the solids' picture's. */
  setSize(width, height) {
    const u = this.uniforms;
    u.uWhole.value.set(width, height);
    this.shade.setSize(width, height);
    // The largest on the left, the others one over the other on its right.
    let across = 0, up = 0, most = 0;
    for (let k = 0; k < SIZES; k++) {
      const w = Math.ceil(width / 2 ** (k + FIRST)), h = Math.ceil(height / 2 ** (k + FIRST));
      u.uSizes.value.set([across, up, w, h], 4 * k);
      most = Math.max(most, up + h);
      if (k) up += h;
      else across = w;
    }
    this.sizes.setSize(across + u.uSizes.value[6], most);
  }

  /** What follows the camera and the view's scale. */
  set(camera, { reach, power, samples }) {
    const u = this.uniforms, p = camera.projectionMatrix.elements, { x: width, y: height } = u.uWhole.value;
    u.uRoom.value.set(camera.near, camera.far);
    // From pixels to -1 to 1 across the picture, and from there to the way the camera looks: its middle may lie to one side (a view offset).
    u.uSlope.value.set(2 / (width * p[0]), 2 / (height * p[5]), (p[8] - 1) / p[0], (p[9] - 1) / p[5]);
    u.uPixels.value.set((p[0] * width) / 2, (p[5] * height) / 2);
    u.uReach.value = reach;
    u.uPower.value = power;
    this.shading = this.shadingFor(samples);
  }

  /** The pieces that make its shaders ready for a level of so many samples (core/making.js). */
  *making(renderer, samples, how) {
    for (const [surface, target] of [[this.sizing, this.sizes], [this.shadingFor(samples), this.shade], [this.laying, null], [this.layingApart, this.laid], [this.stretching, null]]) {
      const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), surface);
      yield* shadersOf(renderer, [quad], { ...how, scene: quad, target });
    }
  }

  draw(renderer, surface, target) {
    renderer.setRenderTarget(target);
    this.quad.material = surface;
    this.quad.render(renderer);
  }

  /** Works the shade out, from the solids' picture as it now is, as dark as `strength` says. All that needs a picture of its own is drawn here, before the page's canvas is begun: a card that draws in tiles would have to put the canvas by and fetch it again. */
  render(renderer, strength) {
    const auto = renderer.autoClear, u = this.uniforms;
    u.uStrength.value = strength;
    renderer.autoClear = false; // each covers its whole picture
    this.draw(renderer, this.sizing, this.sizes);
    this.draw(renderer, this.shading, this.shade);
    this.apart = this.coarser(renderer);
    if (this.apart) {
      const { x: width, y: height } = u.uWhole.value;
      this.laid.setSize(width, height);
      u.uPicture.value.set(width, height); // laid on for the pixels of the solids' own picture
      this.draw(renderer, this.layingApart, this.laid);
    }
    renderer.autoClear = auto;
  }

  /** Whether the solids' picture has fewer pixels than the page's own canvas (one more or less each way is the rounding). */
  coarser(renderer, { width, height } = this.solids) {
    const { x, y } = renderer.getDrawingBufferSize(this.uniforms.uPicture.value);
    return width < x - 1 || height < y - 1;
  }

  /** Lays it over the picture on the page's own canvas. `deep`: whether every solid part has left its depth there, so that the card may pass over the empty ground by itself (of no use to the stretch, which reads one place for each pixel). */
  lay(renderer, deep = false) {
    renderer.getDrawingBufferSize(this.uniforms.uPicture.value);
    this.laying.depthTest = deep;
    this.draw(renderer, this.apart ? this.stretching : this.laying, null);
  }

  dispose() {
    for (const thing of [this.sizes, this.shade, this.laid, this.sizing, ...this.shadings.values(), this.laying, this.layingApart, this.stretching, this.quad]) thing.dispose();
  }
}
